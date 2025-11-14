"""Post-processing utilities for probability maps and candidate extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import numpy as np
from scipy import ndimage


@dataclass
class CandidateRegion:
    """Lightweight structure describing a connected component."""

    prompt: str
    label: int
    mask: np.ndarray
    probability_map: np.ndarray
    area: int
    centroid: Tuple[float, float]
    mean_probability: float


def extract_candidates(
    probability_maps: Dict[str, np.ndarray],
    min_pixels: int = 50,
    threshold: float = 0.5,
) -> List[CandidateRegion]:
    """Split probability maps into connected components."""
    candidates: List[CandidateRegion] = []
    for prompt, prob_map in probability_maps.items():
        # `binary` is the raw mask used for connected component labelling.
        binary = prob_map >= threshold
        labels, num_labels = ndimage.label(binary)
        for label_id in range(1, num_labels + 1):
            # Extract the mask corresponding to the current connected component.
            component = labels == label_id
            area = int(component.sum())
            if area < min_pixels:
                continue
            # Pre-compute summary stats that downstream modules (stats, reporting) use.
            mean_probability = float(prob_map[component].mean())
            centroid = ndimage.center_of_mass(component)
            candidate = CandidateRegion(
                prompt=prompt,
                label=label_id,
                mask=component.astype(np.uint8),
                probability_map=prob_map,
                area=area,
                centroid=(float(centroid[1]), float(centroid[0])),
                mean_probability=mean_probability,
            )
            candidates.append(candidate)
    return candidates


def combine_probability_maps(
    maps: Iterable[np.ndarray], strategy: str = "mean"
) -> np.ndarray:
    """Combine probability maps produced by different crops or TTAs."""
    stack = np.stack(list(maps), axis=0)
    if strategy == "mean":
        return stack.mean(axis=0)
    if strategy == "max":
        return stack.max(axis=0)
    raise ValueError(f"Unknown combination strategy: {strategy}")


def mask_from_candidates(
    candidates: Iterable[CandidateRegion],
    image_shape: Tuple[int, int],
    min_probability: float,
) -> np.ndarray:
    """Merge validated candidates into a single binary mask."""
    mask = np.zeros(image_shape, dtype=np.uint8)
    for candidate in candidates:
        if candidate.mean_probability < min_probability:
            continue
        # Merge candidate masks while preserving existing positives.
        mask = np.maximum(mask, candidate.mask.astype(mask.dtype))
    return mask
