#!/usr/bin/env python3
"""Alignment properties of the parallel corpus, by source.

Computes the three measures reported in the Corpus chapter, all from
data/processed/corpus_clean.json and with no third-party dependencies:

  1. Extension correspondence -- Pearson r between the token counts of the
     two sides of each pair, plus |delta| statistics. Measures whether the
     Portuguese side preserves the *number* of units.

  2. Order preservation -- Kendall tau over alignments induced by IBM
     Model 1 trained on the corpus itself, reported by sentence-length band
     because tau degrades with length. Measures whether the Portuguese side
     preserves the *order* of units. Also reports the proportion of
     crossing links.

  3. Confusability -- for each test-set sentence, character-3gram Jaccard
     similarity to its nearest other candidate. Lower means more
     distinctive, hence easier to retrieve.

Two caveats apply to measure 2 and are stated in the chapter:
  - IBM-1 is estimated on the same material it evaluates, so a highly
    literal source partly bootstraps its own alignment quality;
  - alignment failures lower tau, which penalises long sentences beyond
    what length banding removes.

Result (2026-08): Tycho is exceptional on (1) but *not* on (2) -- at every
matched length band it is level with Navarro. The outlier on (2) is the
Constitution, at roughly half the tau of every other source. Verified
stable across 3/6/10 EM iterations and under a posterior-confidence filter.

Usage:
    python scripts/alignment_properties.py [--iters 6] [--seed 42]
"""

import argparse
import json
import random
import statistics as st
import unicodedata as ud
from collections import defaultdict
from itertools import combinations
from pathlib import Path

CORPUS = Path("data/processed/corpus_clean.json")
SOURCES = ["Tycho", "Constituição", "Navarro", "Casasnovas"]
BANDS = [("4-7", 4, 7), ("8-12", 8, 12), ("13-20", 13, 20), ("21+", 21, 10**6)]


def source_of(raw):
    """Normalise the heterogeneous `source` field into one of four labels."""
    s = str(raw)
    if s == "constitution":
        return "Constituição"
    if "tycho" in s.lower():
        return "Tycho"
    if "NAVARRO" in s:
        return "Navarro"
    if "CASASNOVAS" in s:
        return "Casasnovas"
    return "?"


def tokens(text):
    """Whitespace split, lowercased, diacritics stripped, punctuation dropped."""
    out = []
    for w in text.split():
        w = "".join(c for c in ud.normalize("NFD", w.lower())
                    if not ud.combining(c) and c.isalnum())
        if w:
            out.append(w)
    return out


def pearson(xs, ys):
    mx, my = st.mean(xs), st.mean(ys)
    cov = st.mean((a - mx) * (b - my) for a, b in zip(xs, ys))
    sx, sy = st.pstdev(xs), st.pstdev(ys)
    return cov / (sx * sy) if sx and sy else float("nan")


def kendall_tau(seq):
    """Tau over a sequence of target positions; None when undefined."""
    conc = disc = 0
    for (i, a), (j, b) in combinations(list(enumerate(seq)), 2):
        d = (a - b) * (i - j)
        if d > 0:
            conc += 1
        elif d < 0:
            disc += 1
    total = conc + disc
    return ((conc - disc) / total, disc / total) if total else (None, None)


def train_ibm1(pairs, iters):
    """Standard IBM Model 1 EM. t[(e, f)] = P(e | f), e = Nheengatu."""
    t = defaultdict(lambda: 1.0)
    for it in range(iters):
        count = defaultdict(float)
        total = defaultdict(float)
        for nhe, pt, _ in pairs:
            for e in nhe:
                z = sum(t[(e, f)] for f in pt)
                if not z:
                    continue
                for f in pt:
                    c = t[(e, f)] / z
                    count[(e, f)] += c
                    total[f] += c
        for k in count:
            t[k] = count[k] / total[k[1]]
        print(f"  IBM-1 iteration {it + 1}/{iters}", flush=True)
    return t


def measure_extension(rows):
    print("\n=== 1. Extension correspondence (token counts) ===")
    print(f"{'source':14s} {'pairs':>6s} {'|d|=0':>7s} {'mean |d|':>9s} {'r':>7s}")
    print("-" * 48)
    for name in SOURCES:
        sub = [r for r in rows if source_of(r["source"]) == name]
        ln = [len(r["nhe"].split()) for r in sub]
        lp = [len(r["pt"].split()) for r in sub]
        eq = sum(1 for a, b in zip(ln, lp) if a == b) / len(sub) * 100
        ad = st.mean(abs(a - b) for a, b in zip(ln, lp))
        print(f"{name:14s} {len(sub):6d} {eq:6.1f}% {ad:9.2f} {pearson(ln, lp):7.3f}")


def measure_order(rows, iters, min_conf):
    print(f"\n=== 2. Order preservation (IBM-1, {iters} iterations) ===")
    pairs = [(tokens(r["nhe"]), tokens(r["pt"]), source_of(r["source"])) for r in rows]
    pairs = [p for p in pairs if p[0] and p[1]]
    t = train_ibm1(pairs, iters)

    by_band = defaultdict(lambda: defaultdict(list))
    crossings = defaultdict(list)
    for nhe, pt, name in pairs:
        if len(nhe) < 4:
            continue
        aligned = []
        for e in nhe:
            j = max(range(len(pt)), key=lambda j: t[(e, pt[j])])
            z = sum(t[(e, f)] for f in pt)
            if z and t[(e, pt[j])] / z >= min_conf:
                aligned.append(j)
        if len(aligned) < 4:
            continue
        tau, cross = kendall_tau(aligned)
        if tau is None:
            continue
        crossings[name].append(cross)
        for label, lo, hi in BANDS:
            if lo <= len(nhe) <= hi:
                by_band[label][name].append(tau)
                break

    print(f"\n{'band':8s}" + "".join(f"{s:>18s}" for s in SOURCES))
    print("-" * 80)
    for label, _, _ in BANDS:
        row = f"{label:8s}"
        for name in SOURCES:
            v = by_band[label][name]
            cell = f"{st.mean(v):.3f} (n={len(v)})" if len(v) >= 15 else (
                f"n={len(v)}" if v else "--")
            row += f"{cell:>18s}"
        print(row)
    row = f"{'crossing':8s}"
    for name in SOURCES:
        v = crossings[name]
        row += f"{(f'{st.mean(v) * 100:.1f}%' if v else '--'):>18s}"
    print(row)


def measure_confusability(rows, seed):
    """Nearest-neighbour similarity inside the held-out candidate pool."""
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    test = [rows[i] for i in idx[int(len(rows) * 0.8):]]

    def grams(text):
        text = " ".join(text.lower().split())
        return {text[i:i + 3] for i in range(max(1, len(text) - 2))}

    G = [grams(r["nhe"]) for r in test]
    inverted = defaultdict(list)
    for i, gs in enumerate(G):
        for g in gs:
            inverted[g].append(i)

    res = defaultdict(list)
    for i, r in enumerate(test):
        overlap = defaultdict(int)
        for g in G[i]:
            for j in inverted[g]:
                if j != i:
                    overlap[j] += 1
        best = max((ov / len(G[i] | G[j]) for j, ov in overlap.items()), default=0.0)
        res[source_of(r["source"])].append(best)

    print(f"\n=== 3. Confusability in the test pool (n={len(test)}, seed={seed}) ===")
    print("lower = more distinctive = easier to retrieve\n")
    print(f"{'source':14s} {'test pairs':>11s} {'nearest neighbour':>18s}")
    print("-" * 46)
    for name in SOURCES:
        v = res[name]
        if v:
            print(f"{name:14s} {len(v):11d} {st.mean(v):18.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--iters", type=int, default=6, help="IBM-1 EM iterations")
    ap.add_argument("--min-conf", type=float, default=0.0,
                    help="keep a link only above this posterior (0 = keep all)")
    ap.add_argument("--seed", type=int, default=42,
                    help="split seed; must match the experiments (random.Random)")
    ap.add_argument("--corpus", type=Path, default=CORPUS)
    args = ap.parse_args()

    rows = json.loads(args.corpus.read_text(encoding="utf-8"))
    print(f"{len(rows)} pairs from {args.corpus}")

    measure_extension(rows)
    measure_order(rows, args.iters, args.min_conf)
    measure_confusability(rows, args.seed)


if __name__ == "__main__":
    main()
