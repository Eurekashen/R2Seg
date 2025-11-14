# Prompt-Driven Segmentation Pipeline (BiomedParse + Statistical Screening)

This package implements the modular pipeline requested for anatomy-aware segmentation of arbitrary concepts (organs, lesions, cells, etc.) without fine-tuning BiomedParse. The workflow realises the sequence:

1. **LLM-driven anatomical reasoning:** derive anchor structures and ROI instructions from an OpenAI-compatible LLM (`tta_pipeline.llm_inference`).
2. **Anchor segmentation & ROI generation:** segment anchor organs via BiomedParse, then build multi-scale ROI proposals (`tta_pipeline.roi_planning`).
3. **Prompted inference:** run BiomedParse with concise prompts inside each ROI and aggregate TTA/ROI outputs (`tta_pipeline.biomedparse_inference`).
4. **Candidate extraction & statistical filtering:** extract connected components, run two-sample MMD permutation tests against in-organ controls, and apply Benjamini–Hochberg FDR control (`tta_pipeline.postprocessing`, `tta_pipeline.statistical_test`).

The primary orchestration entry point is `tta_pipeline.pipeline.PromptedSegmentationPipeline`.

## File organisation

| Module | Responsibility |
| --- | --- |
| `config.py` | Dataclasses capturing pipeline configuration knobs. |
| `llm_inference.py` | LLM client + `AnatomyPlan` dataclass. |
| `biomedparse_inference.py` | Lazy BiomedParse loader, ROI-aware inference, simple TTA. |
| `roi_planning.py` | Multi-scale ROI proposals with padding/square enforcement. |
| `postprocessing.py` | Connected-component handling and probability aggregation. |
| `statistical_test.py` | MMD permutation testing and BH correction. |
| `pipeline.py` | High-level orchestration (plan → ROI → segmentation → stats). |
| `utils/image_io.py` | Minimal image I/O helpers for CLI demos. |

Hydra/OmegaConf configuration lives under `conf/`. Run the CLI via:

```bash
python run_tta_pipeline.py runtime.image=/path/to.png runtime.concept="bladder tumor"
```

Hydra instantiates the module-backed configs defined in `conf/pipeline/default_pipeline.yaml`, making it easy to override any knob at launch time.

## Extending to other targets

1. **Prompt templates:** extend `BiomedParseConfig.prompts_for_anchor` with new anchor structures. Keep prompts short and within BiomedParse's vocabulary. Provide concept-specific prompts at runtime via `query_prompts`.
2. **LLM planning prompts:** enrich `DEFAULT_PLANS` in `llm_inference.py` with additional fallback heuristics for high-priority concepts (liver, lung, brain, cell types). Optionally swap the LLM with a stronger medical reasoning model (e.g. Qwen2.5-Med on Bailian).
3. **ROI heuristics:** adjust `ROIConfig.padding_mm`, `scale_jitter`, or plug in organ-specific margin logic (e.g. anisotropic padding for long organs like the pancreas).
4. **Control sampling:** for hollow organs (stomach, bowel), update `_select_control_mask` to sample contralateral wall voxels; for parenchymal organs, consider shell-based control masks (erosion of organ mask minus lesion).
5. **Statistical descriptors:** integrate PyRadiomics features or encoder embeddings (BiomedCLIP) by replacing `_flatten_samples` with multi-feature stacks. Update `evaluate_candidates` to combine multiple tests (e.g. MMD + Energy Distance) and fuse p-values via Fisher's method.

## Suggested experimental plan

1. **Sanity (in-distribution):** run the pipeline on publicly available bladder/pancreas slices provided with BiomedParse to validate anchor localisation and statistical filtering.
2. **OOD stress-tests:** curate slices with protocol shifts (different hospitals, sequences) and measure lesion recall before/after ROI + statistics; log candidate p/q-values for analysis.
3. **Ablation:** toggle modules (no TTA, no statistics, single ROI) via `PipelineConfig` to quantify each component's contribution.
4. **Alternative anchors:** compare BiomedParse-only anchors vs. TotalSegmentator fallback to evaluate the robustness of anchor localisation.
5. **Modalities:** evaluate CT vs. MRI by adjusting `modality` and prompt templates; monitor statistical thresholds per modality.

Document each study run in `pipeline_outputs/<study_id>/` (already produced by the pipeline) to track ROI instructions, candidate statistics, and final masks.
