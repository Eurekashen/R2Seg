"""Helper functions for loading and saving medical images used in the pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image


def load_png(path: str | Path) -> np.ndarray:
    """Load a PNG file into a numpy array in RGB order."""
    image = Image.open(path).convert("RGB")
    return np.asarray(image)


def save_mask(mask: np.ndarray, path: str | Path) -> None:
    """Persist a binary mask as an 8-bit PNG."""
    image = Image.fromarray((mask > 0).astype(np.uint8) * 255)
    image.save(path)
