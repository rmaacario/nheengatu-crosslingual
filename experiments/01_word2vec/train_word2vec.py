#!/usr/bin/env python3
"""Word2Vec baseline for Portuguese-Nheengatu parallel corpus."""

import json
import re
import sys
from pathlib import Path
from gensim.models import Word2Vec
from collections import Counter

# Get project root (4 levels up from this file)
PROJECT_ROOT = Path(__file__).parent.parent.parent
corpus_path = PROJECT_ROOT / "data/processed/corpus_clean.json"

RESULTS = PROJECT_ROOT / "experiments/01_word2vec/results"
RESULTS.mkdir(parents=True, exist_ok=True)

SEED = 42

with open(corpus_path, 'r') as f:
    data = json.load(f)

print("="*60)
print("WORD2VEC BASELINE - Portuguese/Nheengatu")
print("="*60)
print(f"Corpus: {len(data)} sentence pairs")
print(f"Source: {corpus_path}")

# Prepare sentences
pt_sentences = [item['pt'].lower().split() for item in data]
nhe_sentences = [item['nhe'].lower().split() for item in data]

HAS_LETTER = re.compile(r'[a-zà-ÿĀ-ỿ]')


def vocab_breakdown(wv):
    """Split the vocabulary into words vs punctuation/hyphen fragments."""
    v = list(wv.key_to_index)
    punct = [w for w in v if not HAS_LETTER.search(w)]
    hyphen = [w for w in v if w.startswith('-') or w.endswith('-')]
    words = len(v) - len(set(punct) | set(hyphen))
    return len(v), len(punct), len(hyphen), words


# Train models
for lang, sents in [('pt', pt_sentences), ('nhe', nhe_sentences)]:
    print(f"\n🔧 Training {lang} model...")

    # Small window (syntactic)
    m_small = Word2Vec(sents, vector_size=100, window=3, min_count=3,
                       epochs=10, workers=1, seed=SEED)
    m_small.save(str(RESULTS / f"{lang}_w2v_small.model"))

    # Large window (semantic)
    m_large = Word2Vec(sents, vector_size=100, window=10, min_count=3,
                       epochs=10, workers=1, seed=SEED)
    m_large.save(str(RESULTS / f"{lang}_w2v_large.model"))

    total_types = len(Counter(w for s in sents for w in s))
    n, punct, hyphen, words = vocab_breakdown(m_large.wv)
    print(f"   Vocabulary (window 3 / window 10): {len(m_small.wv)} / {len(m_large.wv)}")
    print(f"   Corpus types: {total_types}  →  {n} kept at min_count=3 "
          f"({n / total_types * 100:.1f}%)")
    print(f"   Of those {n}: {words} words, {punct} punctuation, {hyphen} hyphen fragments")
    print(f"   Words only: {words}/{total_types} = {words / total_types * 100:.1f}%")

print("\n✅ Models saved to experiments/01_word2vec/results/")
