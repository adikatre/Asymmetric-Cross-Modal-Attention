# Local Repository Organization (`adi-dell`)

## Directory Structure

```text
.
├── README.md                              # Project overview & reproduction guide
├── Reviewer_Questions_and_Responses.md    # Reviewer Q&A notes
├── notebooks/                             # Canonical frozen & unfrozen Colab notebooks + truncation check
├── experiments/                           # Experiment specs (reviewer_single_shared_frozen.json)
├── tools/colab/                           # Colab launch, data prep/caching, monitoring & test scripts
├── outputs/                               # Curated metrics, figures, executed notebooks & EvalAI scores
│   ├── evalai_submissions/                # Test2015 submission metadata/scores (large JSONs local-only)
│   └── results/                           # frozen_encoder/ (incl. reviewer_shared_controls/) & unfrozen_encoder/
├── docs/                                  # Planning, implementation review & proposal docs
├── paper/                                 # LaTeX manuscript (sn-article.tex), figures & Editorial Review/
├── archive/                               # Legacy notebooks, PDF reports & requirements.txt
├── data/                                  # [gitignored] VQA v2 zips, JSONs, tokenizer, HDF5/.zst caches
├── runs/colab/                            # [gitignored] Colab launcher logs, staging bundles & run status
├── artifacts/                             # [gitignored] Legacy full-FT run checkpoints (.pt) & predictions
├── venv/                                  # [gitignored] Main local Python virtualenv
├── .venv-colab-data/                      # [gitignored] Virtualenv for Colab data prep scripts
└── .agents/, .aws/, .codex/               # [gitignored] Local agent/cloud dot-directories (currently empty)
```

