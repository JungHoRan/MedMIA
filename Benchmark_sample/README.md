# Benchmark Sample

This directory provides image--text examples from the evaluation subsets used
for the two target medical vision-language models in the paper.

## Contents

Each of the following four subsets contains 100 image--text pairs:

| Target model | Member samples | Non-member samples |
| --- | --- | --- |
| LLaVA-Med | `llavamed_member_samples_100/` | `llavamed_nonmember_samples_100/` |
| BiomedGPT | `biomedgpt_member_samples_100/` | `biomedgpt_nonmember_samples_100/` |

The companion JSON files use the same names as their image directories (with
the `.json` suffix) and provide the sample identifier, image filename, input
text, and reference response. The LLaVA-Med records additionally include the
imaging domain when available.

The LLaVA-Med examples span chest X-ray, CT, MRI, histology, and gross
pathology. The BiomedGPT examples are drawn from the PathVQA evaluation
splits. Image files are stored in JPEG format.

## Intended Use

These examples are supplied to document the benchmark composition and support
reproducibility checks. They are not a separate training dataset and should be
used in accordance with the terms of the respective source datasets.
