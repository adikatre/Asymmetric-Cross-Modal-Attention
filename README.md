# Direction-Specific Cross-Modal Attention for VQA v2.0

Code and experiment artifacts for comparing independent directional cross-attention
with a parameter-matched symmetric control. Encoders are 
ViT-B/32 and RoBERTa-base in two settings with frozen and fully fine-tuned
encoders for VQA v2.0. For CLEVR and Flikr30k, the ViT-B/16 vision encoder is used. 

## Key Files

| Setting | Source notebook | Executed experiment record | Primary report | Single-shared baseline |
| --- | --- | --- | --- | --- |
| VQA v2.0: Frozen encoders | [Frozen notebook](notebooks/train_evaluate_visualize_colab_frozen_5_gcp.ipynb) | [Frozen executed notebook](outputs/results/frozen_encoder/train_evaluate_visualize_colab_frozen_5_gcp.executed.ipynb) | [Frozen final report (json)](outputs/results/frozen_encoder/metrics/clipB32_224_frozen_top3000_directional_parallel_v1_8d4983bd4bfe_final_training_report.json) | [Single-shared notebook](notebooks/vqa_v2_single_shared_baseline.ipynb) |
| VQA v2.0: Fully fine-tuned encoders | [Unfrozen notebook](notebooks/train_evaluate_visualize_colab_unfrozen_5_gcp_s7.ipynb) | [Unfrozen executed notebook](outputs/results/unfrozen_encoder/train_evaluate_visualize_colab_unfrozen_5_gcp_s7.continuation.executed.ipynb) | [Unfrozen final report (json)](outputs/results/unfrozen_encoder/metrics/clipB32_224_fullft_top3000_directional_parallel_v1_ccb164279e25_final_training_report.json) | — |
| Flickr30k | [Flickr30k notebook](notebooks/flickr30k_final.ipynb) | — | — | — |

## ## Reproducing the experiments

The notebooks were run on a single NVIDIA A100-40GB, and some were run on a single NVIDIA L4. Full reproduction requires
the VQA v2 images, questions, and annotations; datasets, pretrained model weights, and
training checkpoints are not stored in this repository.

VQA v2.0 dataset: https://visualqa.org/
Flikr30k dataset: https://huggingface.co/datasets/nlphuji/flickr30k
EvalAI result submission: https://eval.ai/web/challenges/challenge-page/830/overview

Arrange the VQA v2.0 files as follows:

```text
data/
├── answers/
│   ├── v2_mscoco_train2014_annotations.json
│   └── v2_mscoco_val2014_annotations.json
├── images/
│   ├── train2014/
│   ├── val2014/
│   └── test2015/                 # optional; required only for test export
└── questions/
    ├── v2_OpenEnded_mscoco_train2014_questions.json
    ├── v2_OpenEnded_mscoco_val2014_questions.json
    └── v2_OpenEnded_mscoco_test2015_questions.json  # optional
```

The frozen notebook caches encoder hidden states once and trains only the projection, fusion, and classifier layers. It may be convenient to generate the cache on a machine that does not have a GPU, then transfer the cache to prevent GPU starvation.
The unfrozen notebook trains both encoders end to end. Each campaign trains the asymmetric and symmetric parameter-matched models with the same recipe for seeds 7, 42, and 123.

## Repository layout

```text
notebooks/           Two source notebooks
outputs/             Curated executed notebooks, metrics, figures, and metadata
archive/notebooks/   Old notebooks & iterations
docs/                Various Documentation and Reports
```

## Artifact guide

[`outputs/README.md`](outputs/README.md) documents the artifacts for VQA v2.0 and the
boundary between full-validation evidence, fixed-subset diagnostics, and selected
EvalAI exports.

