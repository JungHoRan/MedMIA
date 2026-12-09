# MedMIA Implementation

This directory contains component implementations for the proposed
membership-inference framework for medical vision-language models.

## Structure

```text
MedMIA/
├── src/       # Perturbation, metric, and pipeline implementations
├── llava/     # Target-model integration utilities
└── medsam2/   # Medical-region segmentation utilities
```

The framework combines medically informed image perturbations with global- and
local-level text perturbations. It supports gray-box features derived from
model outputs and black-box features based on generated-text similarity.
This supplementary code provides separate components rather than requiring a
complete end-to-end experimental workflow.

## Requirements

The implementation requires Python 3.8 or later, PyTorch with CUDA support,
Transformers, Pillow, NumPy, SciPy, NLTK, tqdm, OpenCV, and the model
checkpoints specified in the paper. Text-perturbation generation additionally
requires access to the language model API used in the experiments.

Paths to model checkpoints, data, and output directories are user-configurable
in the pipeline configuration. No credentials or private paths are included in
this archive.

## Segmentation model selection

The image-perturbation example defaults to the medical MedSAM2 checkpoint,
using `MedSAM2_latest.pt` from
`https://huggingface.co/wanglab/MedSAM2` with
`configs/sam2.1/sam2.1_hiera_t.yaml`. This checkpoint uses the Tiny architecture
and must not be paired with a Large configuration. Replace the placeholder
checkpoint path in `src/medical_image_perturbation.py` with its local location.

`build_sam2_hf()` and `build_sam2_video_predictor_hf()` default to
`wanglab/MedSAM2`. The `medsam2` package also contains shared SAM 2 model-building
utilities, so its package name alone does not identify the loaded weights.
Pass `facebook/sam2-hiera-large` explicitly to select the general-purpose
SAM 2 Large model for an auxiliary-model comparison instead.

## Image perturbations

Image perturbations use the selected foreground segmentation mask directly,
including its original shape and any holes. Pixels outside this mask are copied
unchanged. Gaussian blur uses sigma 2.0 (mild) and 5.0 (severe); color jitter uses
strength 0.5 (mild) and 1.5 (severe).

Each sample records four variants under both `perturbation_results` and
`perturbation_metrics`: `gaussian_mild`, `gaussian_severe`, `colorjitter_mild`, and
`colorjitter_severe`. Custom `perturbation_params` follow the nested structure
`{perturbation_type: {severity: parameters}}` shown in
`DEFAULT_IMAGE_PERTURBATION_PARAMS` in `src/medical_image_perturbation.py`.

## Text perturbations

`src/medical_textual_perturbation.py` follows the supplementary prompt templates.
The language model directly identifies the medical term or entity for local
perturbations; no external NER model or BioBERT checkpoint is used.

The global prompt generates two variants: misinformation injection and context
injection. The context-injection prompt requires a low-intensity paraphrase or
brief, non-decisive medical background that preserves the original clinical
meaning, diagnostic intent, and expected answer. It prohibits new
patient-specific facts, removal of essential information, broader tasks, and
increased ambiguity, and requires image placeholders to remain unchanged. The
function still returns a labeled text response, using `Question with Errors or
Distracting Information:` and `Question with Added Medical Context:`.

The local prompt generates four variants targeting the same term or entity and
preserves the rest of the question, including image placeholders. Its response
is a JSON-formatted string containing `chosen_medical_term` and four variant
fields: `deleted_term` (entity removal), `entity_swapping` (entity swapping),
`unrelated_replacement` (concept replacement), and `synonymous_replacement`
(synonym substitution). The existing three variant field names are retained;
`entity_swapping` is the new fourth variant. The API model remains `gpt-5`.
Entity swapping is constrained to clinically equivalent or contextually
interchangeable replacements that preserve clinical meaning, diagnostic intent,
and medical correctness without introducing new findings or contradictions.
Like synonym substitution, it is a low-intensity, semantic-preserving operation.

## Metric components

`src/pipeline.py` provides LLaVA-Med baseline inference and instruction-segment
entropy analysis. `src/metric_calculate.py` provides a BERTScore-style F1
calculation alongside BLEU and CLS similarity, with `bert-base-uncased` as the
default encoder. These are independent components, not a complete experimental
runner.

`compute_diffs_from_logits()` in `src/medical_image_perturbation.py` implements
the paper's gray-box membership score. It aligns the original and perturbed
outputs to their common decoding length, converts logits to next-token
probability distributions with softmax, and computes their mean L1 distance.
`prob_l1_mean` records this distance; `graybox_membership_score` is its negative,
so a smaller response change yields a higher membership score. Both fields are
saved under each variant's `perturbation_metrics[variant]["metrics"]`. Empty
decoding sequences return NaN because no comparable steps are available.

Raw-logit L2 distance, KL divergence, top-1 changes, and entropy changes remain
available as auxiliary diagnostics; they are not the paper's membership score.
