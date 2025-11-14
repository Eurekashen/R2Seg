"""Centralised configuration objects for the prompt-driven segmentation pipeline."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional


@dataclass
class LLMConfig:
    """Holds parameters required to talk to the planning LLM."""

    model: str = "qwen3-0.6b"
    """Model identifier understood by the OpenAI-compatible API."""

    base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    """Endpoint for the compatible OpenAI API."""

    system_prompt: str = (
        "You are an expert radiologist assisting with anatomy-aware planning.\n"
        "Return a concise JSON object with anchor organs, reasoning steps, and ROI instructions."
    )

    temperature: float = 0.2
    """Low temperature keeps the reasoning deterministic for reproducibility."""

    max_tokens: int = 512
    """Cap on response length to ensure latency stays manageable."""


@dataclass
class BiomedParseConfig:
    """Parameters describing how BiomedParse should be initialised and queried."""

    config_files: List[str] = field(default_factory=lambda: ["configs/biomedparse_inference.yaml"])
    weights_path: str = "pretrained/biomedparse_v1.pt"
    """Either a local checkpoint or a huggingface reference such as hf_hub:...."""

    device: str = "cuda"
    """'cuda' (default) or 'cpu'. The pipeline falls back to CPU if CUDA is unavailable."""

    tta_aggregation: str = "max"
    """How TTA views are fused: 'max', 'median', or 'mean' (default now favours max to preserve peaks)."""

    prompts_for_anchor: dict = field(
        default_factory=lambda: {
            "urinary_bladder": ["urinary bladder"],
            "pancreas": ["pancreas"],
            "stomach": ["stomach"],
            "spleen": ["spleen"],
            "left_kidney": ["left kidney"],
            "right_kidney": ["right kidney"],
        }
    )
    """Default organ prompts used during planning when the LLM proposes an anchor."""


@dataclass
class ROIConfig:
    """Controls how ROIs are cropped from the full image volume."""

    padding_mm: float = 25.0
    """Default isotropic padding around the anchor mask (converted using pixel spacing)."""

    padding_slices: int = 3
    """Number of additional slices added before/after the anchor along the axial axis."""

    scale_jitter: List[float] = field(default_factory=lambda: [0.8, 1.0, 1.2])
    """Scales applied around the base bounding box to create multi-scale crops."""

    enforce_square: bool = True
    """Cropping as squares often stabilises slice-wise BiomedParse inference."""


@dataclass
class StatisticalTestConfig:
    """Thresholds and knobs for statistical hypothesis testing."""

    alpha: float = 0.05
    """Per-hypothesis significance level before Benjamini-Hochberg correction."""

    kernel_bandwidth: Optional[float] = None
    """Gaussian kernel bandwidth for MMD. Auto-estimated if omitted."""

    min_pixels: int = 50
    """Minimum number of positive pixels to treat a connected component as a candidate."""

    max_samples: int = 4000
    """Upper bound on the number of pixels sampled per region/control set to cap memory usage."""


@dataclass
class FalsePositiveMitigationConfig:
    """Controls optional post-segmentation gating to suppress false positives."""

    enabled: bool = False
    ks_pvalue_threshold: float = 0.25
    positive_ratio_threshold: float = 0.0002
    positive_probability_threshold: float = 0.45
    max_probability_threshold: float = 0.45
    min_candidate_area: int = 80
    min_candidate_probability: float = 0.5
    min_control_intersection: float = 0.05
    case_score_threshold: float = 2.0



    max_samples: int = 4000
    """Upper bound on the number of pixels sampled per region/control set to cap memory usage."""


@dataclass
class PipelineConfig:
    """Top-level configuration passed to the prompt-driven segmentation pipeline."""

    llm: LLMConfig = field(default_factory=LLMConfig)
    biomedparse: BiomedParseConfig = field(default_factory=BiomedParseConfig)
    roi: ROIConfig = field(default_factory=ROIConfig)
    stats: StatisticalTestConfig = field(default_factory=StatisticalTestConfig)
    mitigation: FalsePositiveMitigationConfig = field(default_factory=FalsePositiveMitigationConfig)

    output_dir: Path = Path("./pipeline_outputs")
    """Location where intermediate masks, JSON artefacts, and final results are stored."""

    def __post_init__(self) -> None:
        # Hydra/OmegaConf may supply output_dir as a string; normalise to Path.
        if not isinstance(self.output_dir, Path):
            self.output_dir = Path(self.output_dir)
