# Cross-Lingual Transfer: Portuguese → Nheengatu

**A sentence-aligned Portuguese–Nheengatu parallel corpus and a study of
cross-lingual transfer for a low-resource Indigenous language.**

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rmaacario/nhengatu-constitution/blob/main/notebooks/colab/finetune_xlmr.ipynb)
[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](#license)

> A fine-tuned XLM-R reaches **Precision@1 24.7%** and **MRR 0.371** on
> cross-lingual sentence retrieval — a **22.5× improvement** over zero-shot.
> In a controlled comparison, Portuguese outperforms Spanish as a transfer
> source on every metric across 5 seeds.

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

Nheengatu (ISO 639-3: `yrl`) is a Tupian language of the Brazilian Amazon,
severely under-resourced for NLP. This repository provides (1) a clean,
sentence-aligned **Portuguese–Nheengatu parallel corpus** and (2) a reproducible
set of experiments probing how well cross-lingual methods transfer between a
high-resource language (Portuguese) and a low-resource contact language
(Nheengatu).

The project began as an alignment of the Brazilian Federal Constitution (hence
the repository name) and has since grown into a **four-source corpus** and a
broader study of cross-lingual transfer, including a source-language control.

---

## Corpus

The corpus comprises 4,997 cleaned Portuguese–Nheengatu sentence pairs (5,028
before filtering) spanning legal, historical, pedagogical, and grammatical
registers, drawn from four sources:

| Source | Register | Pairs |
| ------ | -------- | ----- |
| Brazilian Constitution translated into Nheengatu | legal | 2,020 |
| Navarro, *Curso de Língua Geral* | pedagogical | 2,139 |
| Tycho Brahe historical fragments | historical | 597 |
| Casasnovas, *Noções de língua geral* | grammatical | 241 |
| **Total (cleaned)** | | **4,997** |

Navarro's pedagogical grammar and Casasnovas's grammatical notes were both
obtained via the CompLin/nheengatu repository (Alencar, 2023). The Tycho Brahe
fragments come from the Tycho Brahe corpus (Veronesi, 2026). Quality filtering
removed 31 misaligned pairs via length-ratio outlier detection (±3σ) followed by
manual verification.

| Property                | Value                                               |
| ----------------------- | --------------------------------------------------- |
| Sentence pairs (raw)    | 5,028 (`data/processed/merged_5028_pairs.json`)     |
| Cleaned for fine-tuning | 4,997 (`data/processed/corpus_clean.json`)          |
| Spanish control set     | 4,997 (`data/processed/corpus_clean_es.json`)       |
| Languages               | Portuguese (`pt`) ↔ Nheengatu (`yrl`)               |

---

## Pipeline

The Constitution portion is produced by a packaged pipeline
(`src/corpus_pipeline/`):

```
PDFs -> extract -> clean -> align -> segment -> filter -> export
                                                       -> JSON / TSV / CSV
```

```bash
make run          # run the full pipeline
corpus-pipeline run --pt data/raw/constituicao-pt.pdf --nhe data/raw/constituicao-nhe.pdf
```

Alignment parameters and output formats are configured in `config/config.yaml`.

---

## Loanword inventory

`scripts/` builds the Portuguese-loanword inventory for the corpus:

- `parse_avila.py` — parse the Avila (2021) dictionary (headwords, etymologies, native list).
- `finalize_loanwords.py` — Avila-confirmed loans → `final_loanwords.tsv`.
- `find_corpus_loanwords_aligned.py` — match each Nheengatu type against the Portuguese
  words co-occurring in its aligned sentence, under Cruz (2011) adaptation rules →
  `corpus_loanwords_aligned.tsv`.
- `curate_corpus_loanwords.py` — flag names/numerals and report the count →
  `corpus_loanwords_final.tsv` (the final inventory).

An automatic, high-recall candidate inventory (~6% of Nheengatu types); proper-noun
filtering is heuristic, so the list is intended for manual review.

---

## Experiments

| #  | Folder | Method |
| -- | ------ | ------ |
| 01 | `experiments/01_word2vec` | Skip-gram embeddings (windows 3 & 10) |
| 02 | `experiments/02_fasttext` | Character n-gram embeddings |
| 03 | `experiments/03_crosslingual` | Procrustes · BM25 baseline · XLM-R (zero-shot, fine-tuned) · PT-vs-ES control |
| 05 | `experiments/05_visualization` | Semantic-space plots (PCA, semantic fields) |
| 06 | `experiments/06_typological_analysis` | Portuguese vs. Nheengatu structural comparison |

---

## Results

Cross-lingual sentence retrieval, fine-tuned `xlm-roberta-base` (3 epochs,
batch 16, lr 2e-5), evaluated on a 1,000-pair held-out test set:

| Metric        | Score |
| ------------- | ----- |
| Precision@1   | 0.247 |
| Precision@5   | 0.504 |
| Precision@10  | 0.621 |
| MRR           | 0.371 |

**By domain (P@1):** Tycho 0.387 · Constitution 0.252 · Navarro 0.218 · Casasnovas 0.057

**Source-language control.** To test whether the transfer advantage is
contact-specific rather than generic multilingual behaviour, Portuguese is
compared against Spanish — typologically near-identical but without comparable
contact history — under identical fine-tuning across 5 seeds. Portuguese wins on
every metric and every seed (P@1 +0.050 ± 0.007). See
`experiments/03_crosslingual/control_multiseed.py` and
`control_multiseed_results.json`.

| Metric | PT (contact) | ES (control) | Gap |
| ------ | ------------ | ------------ | --- |
| P@1    | 0.281 ± 0.012 | 0.232 ± 0.005 | +0.050 |
| P@5    | 0.545 ± 0.034 | 0.453 ± 0.009 | +0.091 |
| P@10   | 0.673 ± 0.030 | 0.568 ± 0.006 | +0.104 |
| MRR    | 0.406 ± 0.018 | 0.340 ± 0.006 | +0.066 |

Portuguese wins on every metric across all 5 seeds. Because the Spanish set is
machine-translated from the Portuguese source, the gap is a conservative estimate.

**Key findings**

1. Fine-tuning improves Precision@1 by **22.5×** over zero-shot XLM-R.
2. A **61.7% hapax rate** reflects Nheengatu's agglutinative morphology.
3. The model learns construction-level patterns (e.g. existential *há* → *aikué*).
4. Performance varies strongly by domain (0.057–0.387), so domain adaptation matters.
5. Portuguese beats Spanish as a transfer source, consistent with contact-driven convergence.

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

XLM-R fine-tuning and the control experiment run on the included Colab notebooks
(`notebooks/colab/`, GPU recommended).

---

## Project structure

```
nhengatu-constitution/
├── src/corpus_pipeline/   # extract · clean · align · segment · filter · export
├── data/processed/        # aligned corpora (5,028 / 4,997 pairs) + Spanish control set
├── sentence_output/       # high-confidence sentence pairs
├── experiments/           # 01_word2vec · 02_fasttext · 03_crosslingual · 05_visualization · 06_typological_analysis
├── notebooks/colab/       # finetune_xlmr · control_pt_vs_es · control_multiseed · sig_test
├── config/config.yaml     # pipeline configuration
├── scripts/ · tests/      # loanword-inventory pipeline, utilities, tests
└── Makefile               # build automation
```

---

## Limitations

- Evaluated on written, formal registers only, and a single low-resource target.
- The control compares Portuguese against Spanish only (within Romance); it does
  not test non-Romance sources or human- (vs. machine-) translated controls.
- The translations are not word-for-word, which bounds exact-match alignment.

---

## Citation

```bibtex
@inproceedings{fernandes2026nheengatu,
  author    = {Fernandes, Rafael Macário},
  title     = {Cross-Lingual Transfer from Portuguese to Nheengatu: Contact-Induced Convergence as a Computational Bridge},
  booktitle = {Proceedings of LaTeLL 2026},
  year      = {2026}
}
```

---

## License

MIT License — Copyright (c) 2026 Rafael Macário Fernandes.

## Author

**Rafael Macário Fernandes** — NLP Engineer & PhD candidate in Computational
Linguistics, University of São Paulo.
[Portfolio](https://rmaacario.github.io/portfolio) ·
[GitHub](https://github.com/rmaacario) ·
[rafael.macario@usp.br](mailto:rafael.macario@usp.br)
