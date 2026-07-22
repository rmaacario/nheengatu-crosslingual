# Cross-Lingual Transfer: Portuguese → Nheengatu

**A sentence-aligned Portuguese–Nheengatu parallel corpus and a four-experiment study of
cross-lingual transfer for a low-resource Indigenous language.**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rmaacario/nhengatu-constitution/blob/main/notebooks/colab/finetune_xlmr.ipynb)
[![Python](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](#license)

> Built from the Brazilian Federal Constitution (1988). A fine-tuned XLM-R reaches
> **Precision@1 24.7%** and **MRR 0.371** on cross-lingual sentence retrieval —
> a **22.5× improvement** over zero-shot transfer.

---

## Contents

- [Overview](#overview)
- [Corpus](#corpus)
- [Pipeline](#pipeline)
- [Experiments](#experiments)
- [Results](#results)
- [Quick start](#quick-start)
- [Project structure](#project-structure)
- [Limitations](#limitations)
- [Citation](#citation)
- [License](#license)

---

## Overview

Nheengatu (ISO 639-3: `yrl`) is a Tupian language of the Brazilian Amazon, severely
under-resourced for NLP. This repository provides (1) a clean, sentence-aligned **Portuguese–
Nheengatu parallel corpus** and (2) a reproducible set of experiments probing how well
cross-lingual methods transfer between a high-resource language (Portuguese) and a
low-resource contact language (Nheengatu).

**Sources**

- **Portuguese** — Senado Federal edition (EC 116/2022)
- **Nheengatu** — *Mundu Sa Turusu Waá*, the official translation of the Constitution (CNJ/STF, 2023)

---

## Corpus

| Property               | Value                                                    |
| ---------------------- | -------------------------------------------------------- |
| Sentence pairs         | **5,028** (`data/processed/merged_5028_pairs.json`)      |
| Cleaned for fine-tuning| **4,997** (`data/processed/corpus_clean.json`)           |
| High-confidence subset | ~671 (`sentence_output/`)                                |
| Languages              | Portuguese (`pt`) ↔ Nheengatu (`yrl`)                    |

**Article alignment quality**

| Quality  | Articles | %   |
| -------- | -------- | --- |
| Perfect  | ~202     | 81% |
| Partial  | ~43      | 17% |
| Fallback | ~5       | 2%  |

---

## Pipeline

The corpus is produced by a packaged pipeline (`src/corpus_pipeline/`):

```
PDFs ─▶ extract ─▶ clean ─▶ align ─▶ segment ─▶ filter ─▶ export
                                                        └▶ JSON · TSV · CSV
```

```bash
make run          # run the full pipeline
corpus-pipeline run --pt data/raw/constituicao-pt.pdf --nhe data/raw/constituicao-nhe.pdf
```

Alignment parameters and output formats are configured in `config/config.yaml`.

---

## Experiments

| #  | Folder                     | Method                                                       |
| -- | -------------------------- | ----------------------------------------------------------- |
| 01 | `experiments/01_word2vec`  | Skip-gram embeddings (windows 3 & 10)                       |
| 02 | `experiments/02_fasttext`  | Character n-gram embeddings                                 |
| 03 | `experiments/03_crosslingual` | VecMap (Procrustes) · BM25 baseline · XLM-R (zero-shot & fine-tuned) |
| 05 | `experiments/05_visualization` | Semantic-space plots (PCA, semantic fields)            |
| 06 | `experiments/06_typological_analysis` | Portuguese vs. Nheengatu structural comparison  |

```bash
make exp-word2vec   make exp-fasttext   make exp-crosslingual
make exp-bm25       make exp-xlmr       make exp-viz   make exp-typology
```

---

## Results

Cross-lingual sentence retrieval, fine-tuned `xlm-roberta-base` (3 epochs, batch 16, lr 2e-5),
evaluated on a 1,000-pair held-out test set:

| Metric        | Score |
| ------------- | ----- |
| Precision@1   | 0.247 |
| Precision@5   | 0.504 |
| Precision@10  | 0.621 |
| MRR           | 0.371 |

**By domain (P@1):** Tycho corpus 0.387 · Constitution 0.252 · Navarro textbook 0.218 · Casasnovas 0.057

**Key findings**

1. Fine-tuning improves Precision@1 by **22.5×** over zero-shot XLM-R.
2. A **60.6% hapax rate** reflects Nheengatu's agglutinative morphology.
3. The model learns construction-level patterns (e.g. existential *há* → *aikué*).
4. Performance varies strongly by domain (0.057–0.387), so domain adaptation matters.

---

## Quick start

```bash
# Prerequisites: poppler for PDF extraction
sudo apt install poppler-utils      # Ubuntu/Debian
brew install poppler                # macOS

git clone https://github.com/rmaacario/nhengatu-constitution.git
cd nhengatu-constitution
python -m venv venv && source venv/bin/activate
make install                        # installs requirements.txt

make run                            # build the corpus
make test                           # run tests
```

XLM-R fine-tuning runs on the included Colab notebook
(`notebooks/colab/finetune_xlmr.ipynb`, GPU recommended).

---

## Project structure

```
nhengatu-constitution/
├── src/corpus_pipeline/   # extract · clean · align · segment · filter · export
├── data/processed/        # aligned corpora (5,028 / 4,997 pairs)
├── sentence_output/       # high-confidence sentence pairs (~671)
├── experiments/           # 01_word2vec · 02_fasttext · 03_crosslingual · 05_visualization · 06_typological_analysis
├── notebooks/colab/       # finetune_xlmr.ipynb
├── config/config.yaml     # pipeline configuration
├── scripts/ · tests/      # utilities and unit/integration tests
└── Makefile               # build automation
```

---

## Limitations

- Incisos are not separately aligned; ADCT is not included.
- Some soft hyphens may remain after cleaning.
- The translation is not word-for-word, which bounds exact-match alignment.

---

## Citation

```bibtex
@misc{fernandes2025nheengatu,
  author = {Fernandes, Rafael Macário},
  title  = {Cross-Lingual Transfer: A Portuguese–Nheengatu Parallel Corpus},
  year   = {2025},
  url    = {https://github.com/rmaacario/nhengatu-constitution}
}
```

---

## License

MIT License — Copyright (c) 2024 Rafael Macário Fernandes.

## Author

**Rafael Macário Fernandes** — NLP Engineer & PhD candidate in Computational Linguistics,
University of São Paulo.
[Portfolio](https://rmaacario.github.io/portfolio) ·
[GitHub](https://github.com/rmaacario) ·
[rafael.macario@usp.br](mailto:rafael.macario@usp.br)
