"""Utilities for anatomy-guided prompt-driven segmentation using BiomedParse."""

from __future__ import annotations

__all__ = ["PromptedSegmentationPipeline", "PipelineConfig", "PromptNormalizer", "NormalisationResult"]


def __getattr__(name: str):  # pragma: no cover - thin re-export layer
    if name == "PromptedSegmentationPipeline":
        from .pipeline import PromptedSegmentationPipeline as pipeline_cls

        return pipeline_cls
    if name == "PipelineConfig":
        from .config import PipelineConfig as config_cls

        return config_cls
    if name in {"PromptNormalizer", "NormalisationResult"}:
        from .prompt_normalisation import PromptNormalizer, NormalisationResult

        return {"PromptNormalizer": PromptNormalizer, "NormalisationResult": NormalisationResult}[name]
    raise AttributeError(f"module 'tta_pipeline' has no attribute '{name}'")


def __dir__() -> list[str]:  # pragma: no cover
    return sorted(__all__)
