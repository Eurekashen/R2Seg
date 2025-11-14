"""ROI generation utilities driven by anchor organ masks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .config import ROIConfig


@dataclass
class RoiProposal:
    """Represents a rectangular ROI in image coordinates."""

    left: int
    top: int
    right: int
    bottom: int

    def as_tuple(self) -> Tuple[int, int, int, int]:
        return self.left, self.top, self.right, self.bottom


def _bounding_box(mask: np.ndarray) -> RoiProposal:
    """Compute the tight bounding box of a boolean mask."""
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not rows.any() or not cols.any():
        raise ValueError("Mask is empty; cannot compute bounding box.")
    # Use first/last positive coordinates along each axis to capture the organ extent.
    top = int(np.argmax(rows))
    bottom = int(mask.shape[0] - np.argmax(rows[::-1]))
    left = int(np.argmax(cols))
    right = int(mask.shape[1] - np.argmax(cols[::-1]))
    return RoiProposal(left=left, top=top, right=right, bottom=bottom)


def _apply_padding(
    roi: RoiProposal,
    padding_pixels: Tuple[int, int],
    image_shape: Tuple[int, int],
) -> RoiProposal:
    """Expand an ROI by a fixed padding in pixels."""
    pad_y, pad_x = padding_pixels
    # Clamp to image bounds to avoid negative indices after dilation.
    top = max(0, roi.top - pad_y)
    bottom = min(image_shape[0], roi.bottom + pad_y)
    left = max(0, roi.left - pad_x)
    right = min(image_shape[1], roi.right + pad_x)
    return RoiProposal(left=left, top=top, right=right, bottom=bottom)


def _enforce_square(roi: RoiProposal, image_shape: Tuple[int, int]) -> RoiProposal:
    """Grow the ROI to a square box while staying within image bounds."""
    height = roi.bottom - roi.top
    width = roi.right - roi.left
    if height == width:
        return roi
    size = max(height, width)
    centre_y = (roi.top + roi.bottom) // 2
    centre_x = (roi.left + roi.right) // 2
    half = size // 2
    top = max(0, centre_y - half)
    bottom = min(image_shape[0], centre_y + half)
    left = max(0, centre_x - half)
    right = min(image_shape[1], centre_x + half)
    return RoiProposal(left=left, top=top, right=right, bottom=bottom)


class RoiPlanner:
    """Generates multi-scale ROI proposals based on anchor organ masks."""

    def __init__(self, config: ROIConfig):
        self.config = config

    def from_anchor_masks(
        self,
        anchor_masks: Dict[str, np.ndarray],
        image_shape: Tuple[int, int],
        pixel_spacing_mm: Tuple[float, float] = (1.0, 1.0),
    ) -> List[RoiProposal]:
        """Compute ROI proposals that jointly cover the provided anchor masks."""
        combined_mask = np.zeros(image_shape, dtype=bool)
        for mask in anchor_masks.values():
            # Combine anchor masks because the queried concept may sit near their union boundaries.
            combined_mask |= mask.astype(bool)
        if not combined_mask.any():
            raise ValueError("No anchor mask contains positive pixels.")

        base_roi = _bounding_box(combined_mask)

        # Translate millimetre padding into pixel units using in-plane spacing.
        padding_y = int(round(self.config.padding_mm / pixel_spacing_mm[0]))
        padding_x = int(round(self.config.padding_mm / pixel_spacing_mm[1]))
        padded_roi = _apply_padding(base_roi, (padding_y, padding_x), image_shape)

        proposals = []
        for scale in self.config.scale_jitter:
            # Generate jittered boxes to hedge against localisation error.
            scaled_roi = self._scale_roi(padded_roi, scale, image_shape)
            if self.config.enforce_square:
                scaled_roi = _enforce_square(scaled_roi, image_shape)
            proposals.append(scaled_roi)
        return proposals

    def _scale_roi(
        self, roi: RoiProposal, scale: float, image_shape: Tuple[int, int]
    ) -> RoiProposal:
        """Scale the ROI around its centre by the requested factor."""
        height = roi.bottom - roi.top
        width = roi.right - roi.left
        centre_y = (roi.top + roi.bottom) / 2
        centre_x = (roi.left + roi.right) / 2

        half_height = height * scale / 2
        half_width = width * scale / 2

        # Rescale symmetric around the ROI centre so padding is balanced.
        top = int(round(centre_y - half_height))
        bottom = int(round(centre_y + half_height))
        left = int(round(centre_x - half_width))
        right = int(round(centre_x + half_width))

        top = max(0, top)
        left = max(0, left)
        bottom = min(image_shape[0], bottom)
        right = min(image_shape[1], right)

        return RoiProposal(left=left, top=top, right=right, bottom=bottom)
