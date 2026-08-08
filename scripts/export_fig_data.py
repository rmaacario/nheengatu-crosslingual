#!/usr/bin/env python3
"""Export the coordinates/counts behind two report figures as CSV.

Follows the pattern already used by fig_embed.R: Python does the numerics and
writes a tidy CSV; R does the drawing, so that every figure shares one visual
grammar. Replaces the matplotlib plotting in
experiments/05_visualization/plot_semantic_spaces.py, which hard-codes titles
and default colours.

Outputs (into scripts/):
  semantic_fields.csv  — PCA coordinates per semantic field, per language
  plural_dist.csv      — realisations of the plural marker itá, by spelling

Usage:
    python scripts/export_fig_data.py
"""

import csv
import json
import re
import unicodedata as ud
from collections import Counter
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent

# Fields as defined in the original plotting script, kept verbatim so the
# figure continues to show the same items.
FIELDS = {
    "direito": (
        ["direito", "lei", "justiça", "poder", "estado"],
        ["direitu", "suãtisá", "supĩtu", "kirĩbawasá", "tetãma"],
    ),
    "povo": (
        ["povo", "cidadão", "nação", "sociedade", "comunidade"],
        ["miíra", "sidadãu", "tetãma", "payẽ", "yumuatiri"],
    ),
}


def semantic_fields() -> None:
    pt = Word2Vec.load(str(ROOT / "experiments/01_word2vec/results/pt_w2v_large.model"))
    nhe = Word2Vec.load(str(ROOT / "experiments/01_word2vec/results/nhe_w2v_large.model"))

    rows = []
    for field, (pt_words, nhe_words) in FIELDS.items():
        for lang, model, words in (("PT", pt, pt_words), ("NHE", nhe, nhe_words)):
            present = [w for w in words if w in model.wv]
            missing = [w for w in words if w not in model.wv]
            if missing:
                print(f"  [{field}/{lang}] fora do vocabulário: {missing}")
            if len(present) < 3:
                print(f"  [{field}/{lang}] itens insuficientes para PCA, ignorado")
                continue
            # One PCA per panel: the axes of different panels are NOT comparable,
            # so panels must never be overlaid on shared axes.
            xy = PCA(n_components=2).fit_transform(
                np.array([model.wv[w] for w in present])
            )
            for w, (x, y) in zip(present, xy):
                rows.append(
                    {"field": field, "lang": lang, "word": w,
                     "x": round(float(x), 5), "y": round(float(y), 5)}
                )

    path = OUT / "semantic_fields.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["field", "lang", "word", "x", "y"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"gravado {path.name}: {len(rows)} pontos")


def plural_distribution() -> None:
    """Count the two realisations of the plural marker, by spelling.

    Agglutinated: the marker closes a longer word (mira-itá, istaduita).
    Autonomous:   the marker is a standalone token following the noun.
    """
    corpus = json.loads(
        (ROOT / "data/processed/corpus_clean.json").read_text(encoding="utf-8")
    )
    free = {"itá", "ita", "itaá"}
    agg, aut = Counter(), Counter()
    for pair in corpus:
        for tok in pair["nhe"].split():
            w = tok.lower().strip('.,;:!?"()[]')
            if not w:
                continue
            if w in free:
                aut[w] += 1
            elif len(w) > 4 and re.search(r"it[aáà]$", w):
                agg[re.search(r"(-?it[aáà])$", w).group(1)] += 1

    rows = [{"realisation": "aglutinado", "spelling": k, "n": v}
            for k, v in sorted(agg.items(), key=lambda kv: -kv[1])]
    rows += [{"realisation": "autônomo", "spelling": k, "n": v}
             for k, v in sorted(aut.items(), key=lambda kv: -kv[1])]

    path = OUT / "plural_dist.csv"
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=["realisation", "spelling", "n"])
        wr.writeheader()
        wr.writerows(rows)
    print(f"gravado {path.name}: aglutinado {sum(agg.values())} tokens "
          f"em {len(agg)} grafias; autônomo {sum(aut.values())} em {len(aut)}")


if __name__ == "__main__":
    import sys

    # A figura de campos semânticos foi retirada do relatório (a inferência de
    # não-isomorfismo a partir de PCAs independentes não se sustenta), por isso
    # o seu export só corre a pedido: python export_fig_data.py --semantic
    if "--semantic" in sys.argv or "--all" in sys.argv:
        semantic_fields()
    plural_distribution()
