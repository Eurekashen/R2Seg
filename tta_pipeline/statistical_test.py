"""Statistical hypothesis testing utilities for candidate filtering."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, List, Sequence, Tuple

import numpy as np
import torch

from .config import StatisticalTestConfig
from .postprocessing import CandidateRegion


@dataclass
class StatisticalTestResult:
    """Outcome of evaluating a candidate region."""

    candidate: CandidateRegion
    test_statistic: float
    p_value: float
    q_value: float
    method: str = "mmd"


def _flatten_samples(image: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Extract pixel intensities under a mask as feature vectors."""
    # For grayscale slices we keep features 1-D; for RGB we flatten to 3-D vectors.
    if image.ndim == 2:
        selected = image[mask.astype(bool)]
        return selected.reshape(-1, 1)
    selected = image[mask.astype(bool)]
    return selected.reshape(-1, image.shape[-1])


def _median_heuristic_bandwidth(x: np.ndarray, y: np.ndarray) -> float:
    """Use the pairwise median distance as kernel bandwidth."""
    # Concatenate both sample sets; sub-sample to cap complexity on large ROIs.
    stack = np.vstack([x, y])
    if stack.shape[0] > 2000:
        idx = np.random.choice(stack.shape[0], size=2000, replace=False)
        stack = stack[idx]
    # Median distance is a robust scale estimate that stabilises the Gaussian kernel.
    pairwise = np.sum((stack[:, None, :] - stack[None, :, :]) ** 2, axis=-1)
    median = np.median(pairwise[pairwise > 0])
    return math.sqrt(max(median, 1e-6))


def _subsample(samples: np.ndarray, max_samples: int) -> np.ndarray:
    """Randomly subsample rows to limit memory usage."""
    if max_samples > 0 and samples.shape[0] > max_samples:
        idx = np.random.choice(samples.shape[0], size=max_samples, replace=False)
        return samples[idx]
    return samples


def _mmd_unbiased_tensor(
    x: torch.Tensor, y: torch.Tensor, bandwidth: float
) -> torch.Tensor:
    """Compute the unbiased squared MMD estimate on tensors."""
    with torch.no_grad():
        gamma = 1.0 / (2.0 * (bandwidth**2))
        dist_xx = torch.cdist(x, x, p=2)
        dist_yy = torch.cdist(y, y, p=2)
        dist_xy = torch.cdist(x, y, p=2)

        k_xx = torch.exp(-gamma * dist_xx**2)
        k_yy = torch.exp(-gamma * dist_yy**2)
        k_xy = torch.exp(-gamma * dist_xy**2)

        k_xx.fill_diagonal_(0.0)
        k_yy.fill_diagonal_(0.0)

        m = x.shape[0]
        n = y.shape[0]

        term_xx = k_xx.sum() / (m * (m - 1))
        term_yy = k_yy.sum() / (n * (n - 1))
        term_xy = (2.0 / (m * n)) * k_xy.sum()
        return term_xx + term_yy - term_xy


def _mmd_unbiased(x: np.ndarray, y: np.ndarray, bandwidth: float) -> float:
    """Wrapper that converts numpy arrays to tensors and calls the tensor implementation."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tensor = torch.from_numpy(x).float().to(device)
    y_tensor = torch.from_numpy(y).float().to(device)
    return float(_mmd_unbiased_tensor(x_tensor, y_tensor, bandwidth).item())


def permutation_test(
    x: np.ndarray,
    y: np.ndarray,
    bandwidth: float,
    permutations: int = 100,
) -> Tuple[float, float]:
    """Estimate the p-value for the MMD statistic via permutation testing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_tensor = torch.from_numpy(x).float().to(device)
    y_tensor = torch.from_numpy(y).float().to(device)

    try:
        observed_tensor = _mmd_unbiased_tensor(x_tensor, y_tensor, bandwidth)
        observed_scalar = float(observed_tensor.item())
        combined = torch.cat([x_tensor, y_tensor], dim=0)
        m = x_tensor.shape[0]
        count = 0
        with torch.no_grad():
            for _ in range(permutations):
                perm = torch.randperm(combined.shape[0], device=device)
                x_perm = combined[perm[:m]]
                y_perm = combined[perm[m:]]
                stat = _mmd_unbiased_tensor(x_perm, y_perm, bandwidth)
                if float(stat.item()) >= observed_scalar:
                    count += 1
        # Add-one smoothing prevents zero p-values with small permutation counts.
        p_value = (count + 1) / (permutations + 1)
        return observed_scalar, float(p_value)
    finally:
        if device.type == "cuda":
            if "observed_tensor" in locals():
                del observed_tensor
            del x_tensor, y_tensor
            if "combined" in locals():
                del combined
            torch.cuda.empty_cache()


def benjamini_hochberg(p_values: Sequence[float]) -> List[float]:
    """Return BH-adjusted q-values keeping the ordering of the input."""
    m = len(p_values)
    indices = np.argsort(p_values)
    q_values = np.empty(m, dtype=float)
    min_q = 1.0
    for rank, idx in enumerate(indices[::-1], start=1):
        p = p_values[idx]
        q = p * m / (m - rank + 1)
        min_q = min(min_q, q)
        q_values[idx] = min_q
    return q_values.tolist()


def evaluate_candidates(
    image: np.ndarray,
    organ_mask: np.ndarray,
    candidates: Iterable[CandidateRegion],
    config: StatisticalTestConfig,
) -> List[StatisticalTestResult]:
    """Perform two-sample testing between candidate regions and organ background."""
    # Normalise intensity range to [0,1] to make the kernel bandwidth scale predictable.
    image_float = image.astype(np.float32) / (255.0 if image.max() > 1 else 1.0)
    results: List[StatisticalTestResult] = []
    p_values: List[float] = []
    candidate_list = list(candidates)

    for candidate in candidate_list:
        # Background mask samples from the same organ but excludes the lesion pixels.
        lesion_mask = candidate.mask.astype(bool)
        background_mask = np.logical_and(organ_mask.astype(bool), np.logical_not(lesion_mask))
        if background_mask.sum() < config.min_pixels:
            continue
        lesion_samples = _flatten_samples(image_float, lesion_mask)
        control_samples = _flatten_samples(image_float, background_mask)

        if config.max_samples > 0:
            lesion_samples = _subsample(lesion_samples, config.max_samples)
            control_samples = _subsample(control_samples, config.max_samples)

        if len(lesion_samples) < config.min_pixels or len(control_samples) < config.min_pixels:
            continue

        # Either use user-specified kernel width or the data-driven median heuristic.
        bandwidth = (
            config.kernel_bandwidth
            if config.kernel_bandwidth
            else _median_heuristic_bandwidth(lesion_samples, control_samples)
        )
        stat, p_value = permutation_test(
            lesion_samples, control_samples, bandwidth=bandwidth
        )
        p_values.append(p_value)
        results.append(
            StatisticalTestResult(
                candidate=candidate,
                test_statistic=stat,
                p_value=p_value,
                q_value=1.0,  # filled in below
            )
        )

    if not results:
        return []

    # Apply BH correction so multiple candidates within the same organ respect FDR.
    q_values = benjamini_hochberg(p_values)
    for result, q in zip(results, q_values):
        result.q_value = q
    return results
