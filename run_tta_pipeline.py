"""Hydra entry point for the BiomedParse prompt-driven segmentation pipeline."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Tuple

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

from tta_pipeline.pipeline import PromptedSegmentationPipeline
from tta_pipeline.utils.image_io import load_png, save_mask


LOGGER = logging.getLogger(__name__)


def _parse_pixel_spacing(spacing: Tuple[float, float]) -> Tuple[float, float]:
    """Ensure pixel spacing is expressed as a 2-tuple of floats."""
    if len(spacing) != 2:
        raise ValueError(
            "runtime.pixel_spacing must contain exactly two values (row, col).")
    return float(spacing[0]), float(spacing[1])


@hydra.main(config_path="./conf", config_name="config", version_base=None)
def main(cfg: DictConfig) -> None:
    """Instantiate the pipeline from YAML config and execute a single inference."""
    logging.basicConfig(level=logging.INFO)
    LOGGER.info("Loaded configuration:\n%s",
                OmegaConf.to_yaml(cfg, resolve=True))

    if not cfg.runtime.image:
        raise ValueError(
            "runtime.image must be provided (override via command line).")

    pipeline_cfg = instantiate(cfg.pipeline)
    if "enable_fp_mitigation" in cfg.runtime:
        pipeline_cfg.mitigation.enabled = bool(cfg.runtime.enable_fp_mitigation)
    pipeline = PromptedSegmentationPipeline(pipeline_cfg)

    pixel_spacing = _parse_pixel_spacing(tuple(cfg.runtime.pixel_spacing))

    LOGGER.info("Loading image %s", cfg.runtime.image)
    image = load_png(cfg.runtime.image)

    output = pipeline.run(
        image=image,
        target_concept=cfg.runtime.concept,
        modality=cfg.runtime.modality,
        pixel_spacing_mm=pixel_spacing,
        enable_tta=cfg.runtime.enable_tta,
        save_intermediates=cfg.runtime.save_intermediates,
    )

    output_dir = Path(cfg.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    mask_path = output_dir / "concept_mask.png"
    # Persist the binarised mask for downstream review.
    save_mask(output.final_mask, mask_path)

    summary = {
        "concept": cfg.runtime.concept,
        "modality": cfg.runtime.modality,
        # Store the essential planning metadata so runs are reproducible.
        "plan": {
            "anchor_organs": output.plan.anchor_organs,
            "roi_instructions": output.plan.roi_instructions,
        },
        "candidates": [
            {
                "prompt": result.candidate.prompt,
                "area": result.candidate.area,
                "mean_probability": result.candidate.mean_probability,
                "p_value": result.p_value,
                "q_value": result.q_value,
            }
            for result in output.candidate_results
        ],
        "mask_path": str(mask_path),
    }
    with open(output_dir / "summary.json", "w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)

    LOGGER.info("Pipeline finished. Mask saved to %s", mask_path)


if __name__ == "__main__":
    main()
