"""Prompt normalisation utilities mapping free-form prompts to trained variants."""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Dict, List, Optional

from openai import OpenAI  # type: ignore

from .config import LLMConfig

LOGGER = logging.getLogger(__name__)


@dataclass
class NormalisationResult:
    """Structured output produced by :class:`PromptNormalizer`."""

    selected_prompts: List[str]
    """List of prompts found in the training vocabulary."""

    rationale: str
    """Free-form explanation (from the LLM or heuristic fallback)."""


class PromptNormalizer:
    """Maps free-form prompts to the closest training-time prompts."""

    def __init__(self, config: LLMConfig) -> None:
        self.config = config
        self._prompt_index = self._load_prompt_index()
        self._client: Optional[OpenAI] = None

    def _load_prompt_index(self) -> Dict[str, Dict[str, List[float]]]:
        json_path = Path(__file__).resolve().parents[1] / "inference_utils" / "target_dist.json"
        if not json_path.exists():
            LOGGER.warning("target_dist.json not found at %s; prompt normalisation will be a no-op", json_path)
            return {}
        with open(json_path, "r", encoding="utf-8") as fp:
            data = json.load(fp)
        # Normalise modality keys for case-insensitive lookup.
        return {str(modality).lower(): prompt_map for modality, prompt_map in data.items()}

    def available_prompts(self, modality: str) -> List[str]:
        prompts = self._prompt_index.get(modality.lower())
        return list(prompts.keys()) if prompts else []

    def normalise(
        self,
        target_prompt: str,
        modality: str,
        roi_summary: Optional[str] = None,
        anchor_organs: Optional[List[str]] = None,
    ) -> NormalisationResult:
        """Return the closest training-time prompts for the requested concept."""
        candidates = self.available_prompts(modality)
        if not candidates:
            LOGGER.warning("No trained prompts recorded for modality '%s'; falling back to original prompt", modality)
            return NormalisationResult([target_prompt], rationale="no-trained-prompts")

        llm_result = self._ask_llm(target_prompt, modality, candidates, roi_summary, anchor_organs)
        if llm_result:
            return llm_result

        best = self._fallback_prompt(target_prompt, candidates)
        rationale = "heuristic-similarity"
        LOGGER.debug("Prompt normaliser falling back to heuristic mapping: %s -> %s", target_prompt, best)
        return NormalisationResult(best, rationale=rationale)

    def _ask_llm(
        self,
        target_prompt: str,
        modality: str,
        candidates: List[str],
        roi_summary: Optional[str],
        anchor_organs: Optional[List[str]],
    ) -> Optional[NormalisationResult]:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            LOGGER.debug("OPENAI_API_KEY not set; skipping LLM-based prompt normalisation")
            return None
        if self._client is None:
            self._client = OpenAI(api_key=api_key, base_url=self.config.base_url)

        context_lines = [f"Target prompt: {target_prompt}"]
        context_lines.append(f"Modality: {modality}")
        if anchor_organs:
            context_lines.append(f"Anchor organs: {', '.join(anchor_organs)}")
        if roi_summary:
            context_lines.append(f"ROI analysis: {roi_summary}")
        context_lines.append("Candidate prompts (training vocabulary):")
        for prompt in candidates:
            context_lines.append(f"- {prompt}")

        user_prompt = "\n".join(context_lines)

        try:
            completion = self._client.chat.completions.create(
                model=self.config.model,
                temperature=self.config.temperature,
                max_tokens=256,
                messages=[
                    {"role": "system", "content": "Select the closest training prompts for segmentation."},
                    {
                        "role": "user",
                        "content": (
                            f"{user_prompt}\n\n"
                            "Return a JSON object with keys 'canonical_prompts' (list of up to 3 strings selected from the candidate list) "
                            "and 'rationale' (short explanation)."
                        ),
                    },
                ],
            )
            content = completion.choices[0].message.content or "{}"
            data = json.loads(content)
            selected = [p for p in data.get("canonical_prompts", []) if p in candidates]
            if not selected:
                return None
            rationale = str(data.get("rationale", "llm-selection"))
            return NormalisationResult(selected, rationale)
        except Exception as exc:  # noqa: BLE001
            LOGGER.warning("LLM prompt normalisation failed (%s); using heuristic fallback", exc)
            return None

    @staticmethod
    def _fallback_prompt(target_prompt: str, candidates: List[str]) -> List[str]:
        def score(candidate: str) -> float:
            return SequenceMatcher(None, target_prompt.lower(), candidate.lower()).ratio()

        ranked = sorted(candidates, key=score, reverse=True)
        top_score = score(ranked[0]) if ranked else 0.0
        top_prompts = [p for p in ranked if score(p) >= top_score - 0.05][:3]
        return top_prompts or [target_prompt]
*** End Patch
