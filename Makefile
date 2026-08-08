# ============================================================
# Constitution Corpus Pipeline — Makefile
# ============================================================
.DEFAULT_GOAL := help
.PHONY: help install install-dev run check test test-unit test-integration
.PHONY: lint clean distclean exp-word2vec exp-fasttext exp-crosslingual
.PHONY: exp-xlmr exp-viz exp-typology exp-all download-pdfs

# Paths
PYTHON     := python3
PIP        := $(PYTHON) -m pip
SRC        := src/corpus_pipeline
CFG        := config/config.yaml
PT_PDF     := data/raw/constituicao-pt.pdf
NHE_PDF    := data/raw/constituicao-nhe.pdf
OUT_DIR    := output

# Help
help:
	@echo ""
	@echo "  Constitution Corpus Pipeline"
	@echo ""
	@echo "  MAIN PIPELINE:"
	@echo "  make install          Install dependencies"
	@echo "  make run              Run full pipeline"
	@echo "  make check            Validate PDFs"
	@echo ""
	@echo "  TESTING:"
	@echo "  make test             Run all tests"
	@echo "  make test-unit        Run unit tests"
	@echo ""
	@echo "  EXPERIMENTS:"
	@echo "  make exp-word2vec     Train Word2Vec models + analysis"
	@echo "  make exp-fasttext     Train FastText models + analysis"
	@echo "  make exp-crosslingual Procrustes alignment"
	@echo "  make exp-bm25         BM25 retrieval baseline"
	@echo "  make exp-xlmr-base    XLM-R zero-shot retrieval"
	@echo "  make exp-xlmr         XLM-R fine-tuning (Colab)"
	@echo "  make exp-viz          Generate visualizations"
	@echo "  make exp-typology     Typological analysis"
	@echo "  make exp-all          Run all local experiments"
	@echo ""
	@echo "  MAINTENANCE:"
	@echo "  make clean            Remove output files"
	@echo ""

# Installation
install:
	$(PIP) install -r requirements.txt

install-dev:
	$(PIP) install -r requirements.txt
	$(PIP) install -e .

# Pipeline
run: $(PT_PDF) $(NHE_PDF)
	$(PYTHON) scripts/run_pipeline.py run \
		--pt $(PT_PDF) --nhe $(NHE_PDF) \
		--out $(OUT_DIR) --config $(CFG)

check: $(PT_PDF) $(NHE_PDF)
	$(PYTHON) scripts/run_pipeline.py check \
		--pt $(PT_PDF) --nhe $(NHE_PDF) --config $(CFG)

download-pdfs:
	@mkdir -p data/raw
	curl -L -A "Mozilla/5.0" -o $(PT_PDF) \
	  "https://www.gov.br/defesa/pt-br/acesso-a-informacao/governanca/governanca-do-setor-de-defesa/legislacao-basica-1/arquivos/2022/constituicao-da-republica-federativa-do-brasil.pdf/@@download/file"
	curl -L -o $(NHE_PDF) \
	  "https://bibliotecadigital.mdh.gov.br/jspui/bitstream/192/12153/1/constituicao-nheengatu-web.pdf"

$(PT_PDF):
	@echo "ERROR: Portuguese PDF not found. Run 'make download-pdfs'"
	@exit 1

$(NHE_PDF):
	@echo "ERROR: Nheengatu PDF not found. Run 'make download-pdfs'"
	@exit 1

# Testing
test:
	PYTHONPATH=src $(PYTHON) -m pytest tests/ -v --tb=short

test-unit:
	PYTHONPATH=src $(PYTHON) -m pytest tests/test_clean.py tests/test_frontmatter.py -v

# Cleanup
clean:
	rm -rf $(OUT_DIR)/*.json $(OUT_DIR)/*.tsv $(OUT_DIR)/*.csv $(OUT_DIR)/corpus.*

distclean: clean
	rm -rf __pycache__ src/**/__pycache__ tests/__pycache__ .pytest_cache

# ============================================================
# EXPERIMENTS
# ============================================================

exp-word2vec:
	@echo "=== Training Word2Vec ==="
	$(PYTHON) experiments/01_word2vec/train_word2vec.py
	@echo ""
	@echo "=== Word2Vec Analysis ==="
	$(PYTHON) experiments/01_word2vec/analyze_results.py

exp-crosslingual:
	@echo "=== Cross-lingual Alignment ==="
	$(PYTHON) experiments/03_crosslingual/align_vecmap.py

exp-xlmr:
	@echo "=== XLM-R Fine-tuning ==="
	@echo "Run on Colab: https://colab.research.google.com/github/rmaacario/nhengatu-constitution/blob/main/notebooks/colab/finetune_xlmr.ipynb"

exp-viz:
	@echo "=== Visualizations ==="
	cd experiments/05_visualization && python plot_semantic_spaces.py

exp-typology:
	@echo "=== Typological Analysis ==="
	cd experiments/06_typological_analysis && python compare_por_yrl.py

exp-all: exp-word2vec exp-fasttext exp-bm25 exp-viz exp-typology
	@echo "✅ All compatible experiments done!"

# ============================================================
# DATA PREPARATION for FastText
# ============================================================

prepare-fasttext:
	@echo "=== Preparing FastText corpora ==="
	@for lang in pt nhe; do \
		if [ ! -f data/processed/corpus_clean.$$lang ]; then \
			echo "Creating corpus_clean.$$lang from corpus_clean.json..."; \
			$(PYTHON) -c "import json; d=json.load(open('data/processed/corpus_clean.json')); open('data/processed/corpus_clean.$$lang','w').write('\n'.join(x['$$lang'] for x in d))"; \
		fi; \
	done
	@echo "✅ FastText data ready"

exp-fasttext: prepare-fasttext
	@echo ""
	@echo "=== FastText Training ==="
	cd experiments/02_fasttext && $(PYTHON) train.py
	@echo ""
	@echo "=== Exploring FastText Models ==="
	cd experiments/02_fasttext && $(PYTHON) explore_clean.py

exp-bm25:
	@echo "=== BM25 Baseline ==="
	cd experiments/03_crosslingual && python sentence_retrieval.py

exp-xlmr-base:
	@echo "=== XLM-R Base (zero-shot) ==="
	cd experiments/03_crosslingual && python sentence_retrieval_xlmr.py

exp-xlmr-finetuned:
	@echo "=== XLM-R Fine-tuned ==="
	@echo "⚠️ First run Colab notebook to get fine-tuned model"
	cd experiments/03_crosslingual && python sentence_retrieval_xlmr_clean.py
