"""High-level orchestration logic for prompt-driven segmentation."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw
from scipy import stats

from .biomedparse_inference import BiomedParseSegmenter
from .config import PipelineConfig
from .llm_inference import AnatomyPlan, AnatomyPlanner
from .postprocessing import extract_candidates, mask_from_candidates
from .roi_planning import RoiPlanner, RoiProposal
from .statistical_test import StatisticalTestResult, evaluate_candidates

LOGGER = logging.getLogger(__name__)


@dataclass
class PipelineOutput:
    """Structured result returned by the pipeline."""

    plan: AnatomyPlan
    roi_proposals: List[RoiProposal]
    anchor_masks: Dict[str, np.ndarray]
    candidate_results: List[StatisticalTestResult]
    final_mask: np.ndarray
    probability_maps: Dict[str, np.ndarray]


class PromptedSegmentationPipeline:
    """Integrates planning, segmentation, and statistical validation."""

    def __init__(self, config: Optional[PipelineConfig] = None) -> None:
        self.config = config or PipelineConfig()
        self.planner = AnatomyPlanner(self.config.llm)
        self.segmenter = BiomedParseSegmenter(self.config.biomedparse)
        self.roi_planner = RoiPlanner(self.config.roi)
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

    def run(
        self,
        image: str | np.ndarray | Image.Image,
        target_concept: str,
        modality: str,
        query_prompts: Optional[Sequence[str]] = None,
        pixel_spacing_mm: Tuple[float, float] = (1.0, 1.0),
        enable_tta: bool = True,
        save_intermediates: bool = False,
    ) -> PipelineOutput:
        """Execute the full segmentation pipeline and return structured outputs."""
        # Step 1: let the planner determine anchor organs and ROI heuristics.
        plan = self.planner.plan(
            target_concept=target_concept, modality=modality, study_context=None
        )
        LOGGER.info("Planning complete. Anchor entities: %s", plan.anchor_organs)

        # Step 2: obtain anchor organ masks so we can bound the search region.
        pil_image = self._ensure_pil(image)
        anchor_masks = self._segment_anchors(pil_image, plan)
        image_shape = pil_image.size[::-1]
        has_positive_anchors = anchor_masks and any(mask.any() for mask in anchor_masks.values())
        if has_positive_anchors:
            roi_proposals = self.roi_planner.from_anchor_masks(
                anchor_masks, image_shape=image_shape, pixel_spacing_mm=pixel_spacing_mm
            )
        else:
            LOGGER.warning(
                "Anchor segmentation returned empty masks; using full-frame ROI as fallback."
            )
            fallback_mask = np.ones(image_shape, dtype=np.uint8)
            anchor_masks = {"full_frame": fallback_mask}
            roi_proposals = self.roi_planner.from_anchor_masks(
                anchor_masks, image_shape=image_shape, pixel_spacing_mm=pixel_spacing_mm
            )

        # Step 4: run BiomedParse inside the ROIs using supplied or fallback prompts.
        # if query_prompts:
        #     prompts = list(dict.fromkeys(query_prompts))
        # else:
        #     prompts = self._derive_target_prompts(target_concept, plan.anchor_organs)
        prompts = list(query_prompts) if query_prompts else [target_concept]
        roi_mask = self._roi_mask_from_proposals(roi_proposals, image_shape=image_shape)

        roi_debug: Optional[List[Dict[str, object]]] = [] if save_intermediates else None
        roi_probability_maps = self.segmenter.segment(
            pil_image,
            prompts=prompts,
            rois=[roi.as_tuple() for roi in roi_proposals],
            enable_tta=enable_tta,
            debug_storage=roi_debug,
        )
        full_probability_maps = self.segmenter.segment(
            pil_image,
            prompts=prompts,
            enable_tta=enable_tta,
        )
        probability_maps = self._merge_probability_maps(
            full_probability_maps, roi_probability_maps
        )

        # Step 5: convert probabilistic outputs into connected candidate regions.
        candidates = extract_candidates(
            probability_maps,
            min_pixels=self.config.stats.min_pixels,
            threshold=0.4,
        )

        # Step 6: perform two-sample testing between each candidate and control tissue.
        control_mask = self._select_control_mask(plan, anchor_masks)
        candidate_results = evaluate_candidates(
            np.asarray(pil_image),
            organ_mask=control_mask,
            candidates=candidates,
            config=self.config.stats,
        )

        # Step 7: accept only statistically significant and high-probability candidates.
        significant_candidates = [
            result
            for result in candidate_results
            if result.q_value <= self.config.stats.alpha
        ]

        if self.config.mitigation.enabled:
            significant_candidates = self._apply_false_positive_mitigation(
                probability_maps=probability_maps,
                control_mask=control_mask,
                candidate_results=significant_candidates,
                prompts=prompts,
                roi_mask=roi_mask,
            )

        final_mask = mask_from_candidates(
            (result.candidate for result in significant_candidates),
            image_shape=pil_image.size[::-1],
            min_probability=0.4,
        )

        # Step 8: optionally persist intermediate artefacts.
        if save_intermediates:
            self._save_intermediates(
                base_image=pil_image,
                target_concept=target_concept,
                roi_proposals=roi_proposals,
                roi_debug=roi_debug or [],
            )
            if roi_debug is not None:
                roi_debug.clear()
            if roi_debug is not None:
                roi_debug.clear()

        # Step 9: persist artefacts (plans, maps, stats) for downstream auditing.
        self._persist_outputs(
            plan=plan,
            probability_maps=probability_maps,
            final_mask=final_mask,
            candidate_results=significant_candidates,
            image_id=self._image_id(target_concept),
        )

        return PipelineOutput(
            plan=plan,
            roi_proposals=roi_proposals,
            anchor_masks=anchor_masks,
            candidate_results=significant_candidates,
            final_mask=final_mask,
            probability_maps=probability_maps,
        )

    def run_with_plan(
        self,
        image: str | np.ndarray | Image.Image,
        plan: AnatomyPlan,
        target_concept: str,
        modality: str,
        prompts: Sequence[str],
        pixel_spacing_mm: Tuple[float, float] = (1.0, 1.0),
        enable_tta: bool = True,
        save_intermediates: bool = False,
    ) -> PipelineOutput:
        """Execute the segmentation pipeline using a pre-computed plan and prompts."""
        pil_image = self._ensure_pil(image)
        anchor_masks = self._segment_anchors(pil_image, plan)
        image_shape = pil_image.size[::-1]
        has_positive_anchors = anchor_masks and any(mask.any() for mask in anchor_masks.values())
        if has_positive_anchors:
            roi_proposals = self.roi_planner.from_anchor_masks(
                anchor_masks, image_shape=image_shape, pixel_spacing_mm=pixel_spacing_mm
            )
        else:
            LOGGER.warning(
                "Anchor segmentation returned empty masks; using full-frame ROI as fallback."
            )
            fallback_mask = np.ones(image_shape, dtype=np.uint8)
            anchor_masks = {"full_frame": fallback_mask}
            roi_proposals = self.roi_planner.from_anchor_masks(
                anchor_masks, image_shape=image_shape, pixel_spacing_mm=pixel_spacing_mm
            )

        roi_mask = self._roi_mask_from_proposals(roi_proposals, image_shape=image_shape)

        roi_debug: Optional[List[Dict[str, object]]] = [] if save_intermediates else None
        roi_probability_maps = self.segmenter.segment(
            pil_image,
            prompts=prompts,
            rois=[roi.as_tuple() for roi in roi_proposals],
            enable_tta=enable_tta,
            debug_storage=roi_debug,
        )
        full_probability_maps = self.segmenter.segment(
            pil_image,
            prompts=prompts,
            enable_tta=enable_tta,
        )
        probability_maps = self._merge_probability_maps(
            full_probability_maps, roi_probability_maps
        )

        candidates = extract_candidates(
            probability_maps,
            min_pixels=self.config.stats.min_pixels,
            threshold=0.4,
        )

        control_mask = self._select_control_mask(plan, anchor_masks)
        candidate_results = evaluate_candidates(
            np.asarray(pil_image),
            organ_mask=control_mask,
            candidates=candidates,
            config=self.config.stats,
        )

        significant_candidates = [
            result for result in candidate_results if result.q_value <= self.config.stats.alpha
        ]

        if self.config.mitigation.enabled:
            significant_candidates = self._apply_false_positive_mitigation(
                probability_maps=probability_maps,
                control_mask=control_mask,
                candidate_results=significant_candidates,
                prompts=prompts,
                roi_mask=roi_mask,
            )

        final_mask = mask_from_candidates(
            (result.candidate for result in significant_candidates),
            image_shape=pil_image.size[::-1],
            min_probability=0.4,
        )

        if save_intermediates:
            self._save_intermediates(
                base_image=pil_image,
                target_concept=target_concept,
                roi_proposals=roi_proposals,
                roi_debug=roi_debug or [],
            )

        self._persist_outputs(
            plan=plan,
            probability_maps=probability_maps,
            final_mask=final_mask,
            candidate_results=significant_candidates,
            image_id=self._image_id(target_concept),
        )

        return PipelineOutput(
            plan=plan,
            roi_proposals=roi_proposals,
            anchor_masks=anchor_masks,
            candidate_results=significant_candidates,
            final_mask=final_mask,
            probability_maps=probability_maps,
        )

    @staticmethod
    def _image_id(concept: str) -> str:
        return Path(concept).stem.replace(" ", "_")

    @staticmethod
    def _sanitise_prompt(prompt: str) -> str:
        return prompt.replace(" ", "_").replace("/", "-")

    def _save_intermediates(
        self,
        base_image: Image.Image,
        target_concept: str,
        roi_proposals: Sequence[RoiProposal],
        roi_debug: Sequence[Dict[str, object]],
    ) -> None:
        if not roi_debug:
            LOGGER.warning("Requested intermediate saving but no ROI debug information was collected.")
            return

        base_dir = self.config.output_dir / self._image_id(target_concept) / "intermediates"
        base_dir.mkdir(parents=True, exist_ok=True)

        overlay = base_image.convert("RGB").copy()
        draw = ImageDraw.Draw(overlay)
        metadata = []

        for entry in roi_debug:
            idx = int(entry.get("index", 0))
            left, top, right, bottom = entry["roi"]  # type: ignore[index]
            draw.rectangle((left, top, right, bottom), outline=(255, 0, 0), width=2)
            crop = base_image.crop((left, top, right, bottom))
            crop.save(base_dir / f"roi_{idx}_crop.png")

            masks = entry.get("masks", {})
            prompt_records = []
            for prompt, mask in masks.items():  # type: ignore[assignment]
                mask_array = np.clip(mask, 0.0, 1.0)
                mask_img = Image.fromarray((mask_array * 255).astype(np.uint8))
                mask_img.save(base_dir / f"roi_{idx}_{self._sanitise_prompt(str(prompt))}_mask.png")
                prompt_records.append(str(prompt))

            metadata.append(
                {
                    "index": idx,
                    "roi": [int(left), int(top), int(right), int(bottom)],
                    "prompts": prompt_records,
                }
            )
            if idx < len(roi_proposals):
                proposal = roi_proposals[idx]
                metadata[-1]["proposal_box"] = [
                    int(proposal.left),
                    int(proposal.top),
                    int(proposal.right),
                    int(proposal.bottom),
                ]

        overlay.save(base_dir / "roi_overlay.png")
        with open(base_dir / "roi_metadata.json", "w", encoding="utf-8") as fp:
            json.dump(metadata, fp, indent=2)

    def _segment_anchors(
        self, image: Image.Image, plan: AnatomyPlan
    ) -> Dict[str, np.ndarray]:
        """Segment anchor organs defined by the LLM plan."""
        prompt_map: Dict[str, str] = {}
        prompts: List[str] = []
        for anchor in plan.anchor_organs:
            normalised = anchor.lower().replace(" ", "_")
            prompt_candidates = self.config.biomedparse.prompts_for_anchor.get(
                normalised, [anchor]
            )
            # Prefer curated prompts but fall back to the raw anchor label if unknown.
            prompt = prompt_candidates[0]
            prompt_map[anchor] = prompt
            prompts.append(prompt)

        prompts = list(dict.fromkeys(prompts))  # remove duplicates while preserving order
        LOGGER.info("Running anchor segmentation with prompts: %s", prompts)
        if not prompts:
            LOGGER.info("Planner did not supply anchor prompts; skipping anchor segmentation.")
            return {}
        probability_maps = self.segmenter.segment(image, prompts=prompts, rois=None)

        masks = {}
        for anchor, prompt in prompt_map.items():
            if prompt not in probability_maps:
                LOGGER.warning("Anchor prompt %s not returned by BiomedParse.", prompt)
                continue
            # Anchor masks are binarised with a relaxed threshold to ensure coverage.
            mask = (probability_maps[prompt] >= 0.4).astype(np.uint8)
            masks[anchor] = mask
        return masks

    def _select_control_mask(
        self, plan: AnatomyPlan, anchor_masks: Dict[str, np.ndarray]
    ) -> np.ndarray:
        """Choose a reference organ mask used to sample control tissue."""
        if not anchor_masks:
            raise ValueError("No anchor masks available to derive controls.")
        target_tokens = set(plan.target_concept.split())
        best_match = None
        for anchor_name, mask in anchor_masks.items():
            anchor_tokens = set(anchor_name.split())
            if target_tokens & anchor_tokens:
                # Prefer an anchor whose label overlaps the requested concept (e.g. "bladder").
                best_match = mask
                break
        if best_match is None:
            LOGGER.info(
                "No anchor explicitly matches target; defaulting to largest anchor mask."
            )
            # As a fallback, assume the largest anchor is the host organ (useful for pelvis).
            best_match = max(anchor_masks.values(), key=lambda m: int(m.sum()))
        return best_match

    def _derive_target_prompts(
        self, target_concept: str, anchor_organs: Sequence[str]
    ) -> List[str]:
        """Derive atomic prompts by stripping anchor organ tokens from the target concept."""
        base = target_concept.strip()
        if not base:
            return [target_concept]

        def _tokenise(text: str) -> List[str]:
            cleaned = text.replace("-", " ").replace("/", " ")
            tokens = [tok for tok in cleaned.lower().split() if tok]
            seen: set[str] = set()
            ordered: List[str] = []
            for token in tokens:
                if token not in seen:
                    seen.add(token)
                    ordered.append(token)
            return ordered

        target_tokens = _tokenise(base)
        anchor_tokens = set()
        for anchor in anchor_organs:
            anchor_tokens.update(_tokenise(anchor))

        residual_tokens = [tok for tok in target_tokens if tok not in anchor_tokens]
        residual_prompt = " ".join(residual_tokens).strip()

        prompts: List[str] = []
        if residual_prompt:
            prompts.append(residual_prompt)
        lower_target = " ".join(target_tokens) if target_tokens else base.lower()
        if lower_target and lower_target not in prompts:
            prompts.append(lower_target)
        if base not in prompts:
            prompts.append(base)
        return prompts

    def _apply_false_positive_mitigation(
        self,
        *,
        probability_maps: Dict[str, np.ndarray],
        control_mask: np.ndarray,
        candidate_results: List[StatisticalTestResult],
        prompts: Sequence[str],
        roi_mask: Optional[np.ndarray],
    ) -> List[StatisticalTestResult]:
        cfg = self.config.mitigation
        if not candidate_results:
            return candidate_results

        combined = np.max(np.stack(list(probability_maps.values())), axis=0)
        if not self._passes_existence_gate(combined, control_mask, roi_mask, cfg, prompts):
            LOGGER.info("False-positive mitigation: existence gate rejected candidates.")
            return []

        control_bool = control_mask.astype(bool) if control_mask is not None else None

        filtered: List[StatisticalTestResult] = []
        for result in candidate_results:
            candidate = result.candidate
            if candidate.area < cfg.min_candidate_area:
                continue
            if candidate.mean_probability < cfg.min_candidate_probability:
                continue
            if control_bool is not None and cfg.min_control_intersection > 0:
                intersection = np.logical_and(candidate.mask.astype(bool), control_bool).sum()
                if intersection / max(1, candidate.area) < cfg.min_control_intersection:
                    continue
            filtered.append(result)

        if not filtered:
            LOGGER.info("False-positive mitigation: all candidates pruned by morphology/probability filters.")
            return []

        if cfg.case_score_threshold > 0:
            scores = [
                cand.candidate.mean_probability * math.sqrt(max(1.0, float(cand.candidate.area)))
                for cand in filtered
            ]
            max_score = max(scores)
            if max_score < cfg.case_score_threshold:
                LOGGER.info(
                    "False-positive mitigation: case-level score %.3f below threshold %.3f.",
                    max_score,
                    cfg.case_score_threshold,
                )
                return []

        return filtered

    def _passes_existence_gate(
        self,
        combined_probability: np.ndarray,
        control_mask: Optional[np.ndarray],
        roi_mask: Optional[np.ndarray],
        cfg,
        prompts: Sequence[str],
    ) -> bool:
        max_prob = float(combined_probability.max()) if combined_probability.size else 0.0
        if max_prob < cfg.max_probability_threshold:
            LOGGER.info(
                "Existence gate: max probability %.3f below threshold %.3f for prompts %s.",
                max_prob,
                cfg.max_probability_threshold,
                list(prompts),
            )
            return False

        region_mask = (
            roi_mask.astype(bool)
            if roi_mask is not None
            else np.ones_like(combined_probability, dtype=bool)
        )
        region_pixels = int(region_mask.sum())
        if region_pixels == 0:
            region_mask[:] = True
            region_pixels = int(region_mask.sum())

        positives = np.logical_and(
            combined_probability >= cfg.positive_probability_threshold, region_mask
        )
        positive_ratio = float(positives.sum()) / float(region_pixels)
        if positive_ratio < cfg.positive_ratio_threshold:
            LOGGER.info(
                "Existence gate: positive ratio %.6f below threshold %.6f.",
                positive_ratio,
                cfg.positive_ratio_threshold,
            )
            return False

        if control_mask is not None:
            control_bool = control_mask.astype(bool)
            foreground = combined_probability[control_bool]
            background = combined_probability[np.logical_not(control_bool)]
            if foreground.size and background.size:
                _, p_value = stats.ks_2samp(foreground, background)
                if p_value > cfg.ks_pvalue_threshold:
                    LOGGER.info(
                        "Existence gate: K-S test p-value %.4f exceeds threshold %.4f (prompts %s).",
                        p_value,
                        cfg.ks_pvalue_threshold,
                        list(prompts),
                    )
                    return False

        return True

    def _merge_probability_maps(
        self,
        full_image_maps: Dict[str, np.ndarray],
        roi_maps: Dict[str, np.ndarray],
    ) -> Dict[str, np.ndarray]:
        """Combine full-frame and ROI probability maps without discarding confident peaks."""
        merged: Dict[str, np.ndarray] = {}
        prompts = set(full_image_maps.keys()) | set(roi_maps.keys())
        for prompt in prompts:
            full_map = full_image_maps.get(prompt)
            roi_map = roi_maps.get(prompt)
            if full_map is None and roi_map is None:
                continue
            if full_map is None:
                merged[prompt] = roi_map
                continue
            if roi_map is None:
                merged[prompt] = full_map
                continue
            merged[prompt] = np.maximum(full_map, roi_map)
        return merged

    def _roi_mask_from_proposals(
        self, proposals: Sequence[RoiProposal], image_shape: Tuple[int, int]
    ) -> np.ndarray:
        """Return a boolean mask covering every ROI (used for ROI-scoped statistics)."""
        mask = np.zeros(image_shape, dtype=bool)
        for roi in proposals:
            left, top, right, bottom = roi.as_tuple()
            mask[top:bottom, left:right] = True
        return mask

    def _ensure_pil(self, image: str | np.ndarray | Image.Image) -> Image.Image:
        if isinstance(image, Image.Image):
            return image.convert("RGB")
        if isinstance(image, str):
            return Image.open(image).convert("RGB")
        return Image.fromarray(image).convert("RGB")

    def _persist_outputs(
        self,
        plan: AnatomyPlan,
        probability_maps: Dict[str, np.ndarray],
        final_mask: np.ndarray,
        candidate_results: Sequence[StatisticalTestResult],
        image_id: str,
    ) -> None:
        """Persist intermediate artefacts for debugging and audit purposes."""
        base = self.config.output_dir / image_id
        base.mkdir(parents=True, exist_ok=True)

        # Save final mask and per-prompt probability arrays for later inspection.
        np.save(base / "final_mask.npy", final_mask)
        for prompt, prob in probability_maps.items():
            np.save(base / f"prob_{prompt.replace(' ', '_')}.npy", prob)

        with open(base / "plan.json", "w", encoding="utf-8") as fp:
            json.dump(plan.raw_response, fp, indent=2, ensure_ascii=False)

        # Export statistical evidence for each accepted candidate to aid QA.
        records = [
            {
                "prompt": result.candidate.prompt,
                "area": result.candidate.area,
                "mean_probability": result.candidate.mean_probability,
                "statistic": result.test_statistic,
                "p_value": result.p_value,
                "q_value": result.q_value,
            }
            for result in candidate_results
        ]
        with open(base / "statistics.json", "w", encoding="utf-8") as fp:
            json.dump(records, fp, indent=2)
