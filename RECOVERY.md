# Nhengatu Constitution — Research Recovery Guide
**Project:** PhD research on Nhengatu (Língua Geral Amazônica)  
**Author:** Rafael Macário  
**Date written:** May 2026

---

## Where everything lives

| What | Where | URL |
|---|---|---|
| Source code, scripts, notebooks | GitHub | https://github.com/rmaacario/nhengatu-constitution |
| Fine-tuned XLM-R model | HuggingFace | https://huggingface.co/rmacario/nhengatu-xlmr |
| All experiment outputs + large models | HuggingFace | https://huggingface.co/rmacario/nhengatu-experiments |

---

## Step 1 — Prerequisites

Install the required tools if not already present:

```bash
# Homebrew (if missing)
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"

# Git (usually pre-installed on Mac)
git --version

# Conda (if missing) — download from https://www.anaconda.com
conda --version

# HuggingFace CLI
pip install huggingface_hub
```

---

## Step 2 — Clone the source code from GitHub

```bash
cd ~/Documents   # or wherever you want the project
git clone https://github.com/rmaacario/nhengatu-constitution.git
cd nhengatu-constitution
```

---

## Step 3 — Recreate the Python environment

```bash
# Create a fresh virtual environment
python -m venv venv
source venv/bin/activate

# Install all dependencies
pip install -r requirements.txt
```

---

## Step 4 — Log in to HuggingFace

```bash
hf auth login
# Enter your HuggingFace token from: https://huggingface.co/settings/tokens
# Use a token with Write access (token name: mac-upload or create a new one)
```

---

## Step 5 — Restore the fine-tuned XLM-R model

```bash
# Create the results folder
mkdir -p experiments/03_crosslingual/results/

# Download the fine-tuned model
hf download rmacario/nhengatu-xlmr --local-dir experiments/03_crosslingual/results/xlmr_finetuned_clean/
```

---

## Step 6 — Restore all experiment files (large models + outputs)

```bash
# Download everything from the experiments backup
hf download rmacario/nhengatu-experiments --local-dir experiments/ --repo-type model
```

This restores:
- `experiments/03_crosslingual/cc.pt.300.bin` (6.7 GB — Portuguese FastText vectors)
- `experiments/02_fasttext/results/model_clean.pt.bin` (FastText model)
- `experiments/02_fasttext/results/model_clean.nhe.bin` (FastText model)
- `experiments/03_crosslingual/results/procrustes_W.npy`
- `experiments/03_crosslingual/results/final_results.txt`
- `experiments/03_crosslingual/results/seed_dict_clean.json`
- All plots and visualizations

---

## Step 7 — Verify everything is in place

```bash
# Check folder sizes match expectations
du -sh experiments/02_fasttext/
du -sh experiments/03_crosslingual/

# Expected output:
# ~4.5G  experiments/02_fasttext/
# ~7.8G  experiments/03_crosslingual/

# Run the test suite
python -m pytest tests/
```

---

## Step 8 — Re-run experiments from scratch (optional)

If you want to retrain instead of downloading, use the Makefile:

```bash
source venv/bin/activate

# Word2Vec experiment
make word2vec

# FastText experiment  
make fasttext

# XLM-R cross-lingual experiment
make xlmr

# Visualizations
make viz
```

Check `README.md` and the Makefile for full command details.

---

## Alternative: download cc.pt.300.bin directly from Meta

The Portuguese FastText vectors are a public file from Meta — if HuggingFace is slow:

```bash
# Download directly from fasttext.cc (~4GB)
cd experiments/03_crosslingual/
wget https://dl.fbaipublicfiles.com/fasttext/vectors-crawl/cc.pt.300.bin.gz
gunzip cc.pt.300.bin.gz
```

---

## Quick reference — useful commands

```bash
# Activate environment
source venv/bin/activate

# Check git status
git status
git log --oneline -10

# Push any new changes to GitHub
git add .
git commit -m "your message"
git push

# Update HuggingFace model after retraining
hf upload rmacario/nhengatu-xlmr experiments/03_crosslingual/results/xlmr_finetuned_clean/ .
hf upload rmacario/nhengatu-experiments experiments/ .
```

---

## Notes

- The `venv/` folder is never backed up — always recreate with `pip install -r requirements.txt`
- Large model files (`.bin`, `.safetensors`, `.npy`) are gitignored by design — they live on HuggingFace only
- Your HuggingFace token is saved in `~/.cache/huggingface/token` — keep it safe
- If your token expires, create a new one at https://huggingface.co/settings/tokens

---

*Written May 2026 — keep this file somewhere safe (email it to yourself, add to Notion, print it out)*
