"""Wrapper around BiomedParse for prompt-driven segmentation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image

from modeling import build_model  # type: ignore
from modeling.BaseModel import BaseModel  # type: ignore
from utilities.arguments import load_opt_from_config_files  # type: ignore
from utilities.constants import BIOMED_CLASSES  # type: ignore
from utilities.distributed import init_distributed  # type: ignore

from inference_utils.inference import interactive_infer_image  # type: ignore

from .config import BiomedParseConfig

LOGGER = logging.getLogger(__name__)


def _ensure_cuda(device_preference: str) -> torch.device:
    """Return a valid torch.device honouring the config preference."""
    if device_preference == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    if device_preference == "cuda" and not torch.cuda.is_available():
        LOGGER.warning("CUDA requested but unavailable; falling back to CPU.")
    return torch.device("cpu")


def _to_pil(image: Image.Image | np.ndarray | str) -> Image.Image:
    """Normalise input into a RGB PIL image."""
    if isinstance(image, Image.Image):
        rgb_image = image.convert("RGB")
    elif isinstance(image, str):
        rgb_image = Image.open(image).convert("RGB")
    else:
        rgb_image = Image.fromarray(image).convert("RGB")
    return rgb_image


def _stack_masks(
    mask_collections: Sequence[Mapping[str, np.ndarray]],
    strategy: str = "mean",
) -> Dict[str, np.ndarray]:
    """Aggregate a sequence of prompt->mask dictionaries with the requested strategy."""
    if not mask_collections:
        raise ValueError("mask_collections is empty; cannot aggregate.")
    prompts = mask_collections[0].keys()
    aggregated = {}
    for prompt in prompts:
        # Ensemble the probability maps from TTAs or overlapping crops.
        stacked = np.stack([m[prompt] for m in mask_collections], axis=0)
        if strategy == "max":
            aggregated[prompt] = stacked.max(axis=0)
        elif strategy == "median":
            aggregated[prompt] = np.median(stacked, axis=0)
        else:
            aggregated[prompt] = stacked.mean(axis=0)
    return aggregated


def _apply_flip(mask_dict: Mapping[str, np.ndarray], axis: int) -> Dict[str, np.ndarray]:
    """Flip mask dictionary along an axis."""
    return {prompt: np.flip(mask, axis=axis) for prompt, mask in mask_dict.items()}


def _tta_transforms() -> List[Tuple[str, callable, callable]]:
    """Build the list of TTA transforms and their inverses."""
    return [
        ("identity", lambda img: img, lambda masks: masks),
        (
            "flip_lr",
            lambda img: img.transpose(Image.FLIP_LEFT_RIGHT),
            lambda masks: _apply_flip(masks, axis=1),
        ),
        (
            "flip_ud",
            lambda img: img.transpose(Image.FLIP_TOP_BOTTOM),
            lambda masks: _apply_flip(masks, axis=0),
        ),
    ]


class BiomedParseSegmenter:
    """Encapsulates model loading, TTA, and ROI projection."""

    def __init__(self, config: BiomedParseConfig) -> None:
        self.config = config
        self.device = _ensure_cuda(config.device)
        self._model: Optional[BaseModel] = None
        self._prepare_model()

    def _prepare_model(self) -> None:
        """Load BiomedParse weights once and cache the model."""
        if self._model is not None:
            return
        base_dir = Path(__file__).resolve().parents[1]

        config_paths = []
        for cfg_path in self.config.config_files:
            cfg_path = Path(cfg_path)
            candidate = cfg_path if cfg_path.is_absolute() else (base_dir / cfg_path)
            config_paths.append(str(candidate.resolve()))

        weights_path = Path(self.config.weights_path)
        weights_path = weights_path if weights_path.is_absolute() else (base_dir / weights_path)

        LOGGER.info("Initialising BiomedParse from %s", weights_path)
        opt = load_opt_from_config_files(config_paths)
        opt = init_distributed(opt)

        model = BaseModel(opt, build_model(opt)).from_pretrained(
            str(weights_path.resolve())
        )
        model = model.eval()

        if self.device.type == "cuda":
            model = model.cuda()

        with torch.no_grad():
            # Cache the text embeddings so prompt queries stay fast at inference time.
            model.model.sem_seg_head.predictor.lang_encoder.get_text_embeddings(
                BIOMED_CLASSES + ["background"], is_eval=True
            )
        self._model = model

    @property
    def model(self) -> BaseModel:
        if self._model is None:
            raise RuntimeError("Model not initialised.")
        return self._model

    def segment(
        self,
        image: Image.Image | np.ndarray | str,
        prompts: Sequence[str],
        rois: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        enable_tta: bool = True,
        debug_storage: Optional[List[Dict[str, object]]] = None,
    ) -> Dict[str, np.ndarray]:
        """Run prompt-based segmentation on the provided image or ROI crops."""
        pil_image = _to_pil(image)
        with torch.inference_mode():
            if rois:
                return self._segment_rois(
                    pil_image,
                    prompts,
                    rois,
                    enable_tta=enable_tta,
                    debug_storage=debug_storage,
                )
            return self._segment_full_image(pil_image, prompts, enable_tta=enable_tta)

    def _segment_full_image(
        self, image: Image.Image, prompts: Sequence[str], enable_tta: bool
    ) -> Dict[str, np.ndarray]:
        """Infer on the full sized image with optional TTA."""
        predictions: List[Mapping[str, np.ndarray]] = []

        transforms = _tta_transforms() if enable_tta else _tta_transforms()[:1]
        for name, forward, inverse in transforms:
            # Apply spatial augmentation and run a forward pass.
            transformed_image = forward(image)
            raw_masks = self._single_forward(transformed_image, prompts)
            # Map predictions back to the original orientation before averaging.
            restored_masks = inverse(raw_masks)
            predictions.append(restored_masks)
            LOGGER.debug("BiomedParse inference done with TTA view %s", name)

        return _stack_masks(predictions, strategy=self.config.tta_aggregation)

    def _segment_rois(
        self,
        image: Image.Image,
        prompts: Sequence[str],
        rois: Sequence[Tuple[int, int, int, int]],
        enable_tta: bool,
        debug_storage: Optional[List[Dict[str, object]]] = None,
    ) -> Dict[str, np.ndarray]:
        """Run BiomedParse on multiple ROI crops and merge the results."""
        width, height = image.size
        accumulator = {
            prompt: np.zeros((height, width), dtype=np.float32) for prompt in prompts
        }
        counts = {
            prompt: np.zeros((height, width), dtype=np.float32) for prompt in prompts
        }

        for idx, roi in enumerate(rois):
            left, top, right, bottom = roi
            crop = image.crop((left, top, right, bottom))
            # Run inference on the ROI and scatter results back into full-resolution space.
            crop_masks = self._segment_full_image(
                crop, prompts, enable_tta=enable_tta)
            for prompt in prompts:
                mask = crop_masks[prompt]
                accumulator[prompt][top:bottom, left:right] += mask
                counts[prompt][top:bottom, left:right] += 1

            if debug_storage is not None:
                debug_storage.append(
                    {
                        "index": idx,
                        "roi": roi,
                        "masks": {prompt: crop_masks[prompt].copy() for prompt in prompts},
                    }
                )

        merged = {}
        for prompt in prompts:
            count = counts[prompt]
            count[count == 0] = 1  # avoid division by zero
            merged[prompt] = accumulator[prompt] / count
        return merged

    def _single_forward(
        self, image: Image.Image, prompts: Sequence[str]
    ) -> Dict[str, np.ndarray]:
        """Call the official interactive inference helper."""
        if self.device.type != "cuda":
            raise RuntimeError(
                "BiomedParse currently requires CUDA because inference helper always moves tensors to GPU."
            )

        # interactive_infer_image returns a HxW mask or stack depending on prompt count.
        mask_stack = interactive_infer_image(self.model, image, list(prompts))
        if mask_stack.ndim == 2:
            mask_stack = np.expand_dims(mask_stack, axis=0)
        return {
            prompt: mask_stack[idx].astype(np.float32)
            for idx, prompt in enumerate(prompts)
        }
