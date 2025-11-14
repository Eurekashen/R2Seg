"""Hydra-driven batch inference entry point for the prompt-driven pipeline."""

from __future__ import annotations

import gc
import json
import logging
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import hydra
from hydra.utils import instantiate
from omegaconf import DictConfig, OmegaConf

import torch

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - optional dependency
    tqdm = None

from tta_pipeline.pipeline import PromptedSegmentationPipeline
from tta_pipeline.utils.image_io import load_png, save_mask

LOGGER = logging.getLogger(__name__)


def _collect_images(input_dir: Path, recursive: bool) -> List[Path]:
    pattern = "**/*.png" if recursive else "*.png"
    return sorted(p for p in input_dir.glob(pattern) if p.is_file())


def _iter_with_progress(items: Sequence[Path], description: str):
    if tqdm is None or not items:
        return items
    return tqdm(items, desc=description, unit="img")


def _parse_pixel_spacing(spacing: Iterable[float]) -> Tuple[float, float]:
    values = list(spacing)
    if len(values) != 2:
        raise ValueError("runtime.pixel_spacing must contain exactly two values (row, col).")
    return float(values[0]), float(values[1])


@hydra.main(config_path="./conf", config_name="batch_infer", version_base=None)
def main(cfg: DictConfig) -> None:
    logging.basicConfig(level=logging.INFO)
    LOGGER.info("Loaded configuration:\n%s", OmegaConf.to_yaml(cfg, resolve=True))

    input_dir = Path(cfg.runtime.input_dir).expanduser().resolve()
    output_dir = Path(cfg.runtime.output_dir).expanduser().resolve()

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory '{input_dir}' does not exist.")

    output_dir.mkdir(parents=True, exist_ok=True)

    pipeline_cfg = instantiate(cfg.pipeline)
    if "enable_fp_mitigation" in cfg.runtime:
        pipeline_cfg.mitigation.enabled = bool(cfg.runtime.enable_fp_mitigation)
    pipeline = PromptedSegmentationPipeline(pipeline_cfg)

    pixel_spacing = _parse_pixel_spacing(cfg.runtime.pixel_spacing)

    images = _collect_images(input_dir, cfg.runtime.recursive)
    LOGGER.info("Found %d PNG files under %s", len(images), input_dir)

    summary_records = []
    progress_iter = _iter_with_progress(images, "Inference")
    use_progress = tqdm is not None and len(images) > 0

    for image_path in progress_iter:
        if not use_progress:
            LOGGER.info("Processing %s", image_path)

        image = load_png(image_path)
        output = pipeline.run(
            image=image,
            target_concept=cfg.runtime.concept,
            modality=cfg.runtime.modality,
            pixel_spacing_mm=pixel_spacing,
            enable_tta=cfg.runtime.enable_tta,
            save_intermediates=cfg.runtime.save_intermediates,
        )

        relative = image_path.relative_to(input_dir)
        image_output_dir = output_dir / relative.parent
        image_output_dir.mkdir(parents=True, exist_ok=True)
        mask_path = image_output_dir / f"{relative.stem}_mask.png"
        save_mask(output.final_mask, mask_path)

        if cfg.runtime.summary:
            summary_records.append(
                {
                    "image": str(image_path),
                    "mask_path": str(mask_path),
                    "plan": {
                        "anchor_organs": output.plan.anchor_organs,
                        "roi_instructions": output.plan.roi_instructions,
                    },
                    "num_candidates": len(output.candidate_results),
                }
            )

        # Explicitly release large buffers before the next iteration.
        del output
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if cfg.runtime.summary:
        summary_path = output_dir / "summary.json"
        with open(summary_path, "w", encoding="utf-8") as fp:
            json.dump(summary_records, fp, indent=2)
        LOGGER.info("Summary written to %s", summary_path)


if __name__ == "__main__":
    main()
