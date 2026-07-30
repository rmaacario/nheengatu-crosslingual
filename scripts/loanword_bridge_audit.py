#!/usr/bin/env python3
"""Does the Portuguese loanword bridge survive translation into Spanish?

For each validated Nheengatu loanword and its Portuguese source, locate the
Spanish rendering produced by NLLB-200 in the aligned sentence, then compare
how close the Nheengatu form is to each of the two source-language forms.

If Spanish stays as close to the Nheengatu loanword as Portuguese does, the
lexical channel is equalised across the two source conditions, and the
Portuguese advantage in Experiment 5 cannot be lexical.

Run from anywhere:  python3 scripts/loanword_bridge_audit.py
"""

import json
import os
import re
import sys
import unicodedata
from difflib import SequenceMatcher

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
LOANWORDS = os.path.join(HERE, "corpus_loanwords_final.tsv")
CORPUS_ES = os.path.join(REPO_ROOT, "data", "processed", "corpus_clean_es.json")

TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)


def strip_accents(s):
    nfd = unicodedata.normalize("NFD", s.lower())
    return "".join(c for c in nfd if unicodedata.category(c) != "Mn")


def sim(a, b):
    """Character-level similarity on accent-stripped lowercase forms."""
    return SequenceMatcher(None, strip_accents(a), strip_accents(b)).ratio()


def tokens(text):
    return TOKEN_RE.findall(text)


def token_set(text):
    return {strip_accents(t) for t in tokens(text)}


def best_match(text, word, floor=0.75):
    """Token in `text` most similar to `word` (the MT's rendering of it)."""
    best, best_s = None, 0.0
    for t in tokens(text):
        s = sim(t, word)
        if s > best_s:
            best, best_s = t, s
    return (best, best_s) if best_s >= floor else (None, best_s)


def main():
    for path in (LOANWORDS, CORPUS_ES):
        if not os.path.exists(path):
            sys.exit(f"missing: {path}")

    pairs = json.load(open(CORPUS_ES, encoding="utf-8"))
    pairs = [p for p in pairs if p.get("es")]
    print(f"corpus pairs with a Spanish side: {len(pairs)}")

    # corpus-mined inventory: nheengatu, freq, portugues, cooc, tier, flags, keep
    loans = []
    with open(LOANWORDS, encoding="utf-8") as f:
        next(f)  # header
        for line in f:
            parts = [c.strip() for c in line.rstrip("\r\n").split("\t")]
            if len(parts) >= 7 and parts[6] == "yes" and parts[0] and parts[2]:
                loans.append((parts[0], parts[2]))
    print(f"validated loanword types (keep=yes): {len(loans)}")

    # normalise each side once, then index by token so lookups are set ops
    nhe_index, pt_index = {}, {}
    for i, p in enumerate(pairs):
        for t in token_set(p["nhe"]):
            nhe_index.setdefault(t, []).append(i)
        for t in token_set(p["pt"]):
            pt_index.setdefault(t, []).append(i)

    rows, unattested = [], []
    for nhe, pt in loans:
        in_nhe = set(nhe_index.get(strip_accents(nhe), ()))
        in_pt = set(pt_index.get(strip_accents(pt), ()))
        hits = [pairs[i] for i in sorted(in_nhe & in_pt)]
        if not hits:
            unattested.append((nhe, pt))
            continue
        es_form, _ = best_match(hits[0]["es"], pt)
        if es_form is None:
            unattested.append((nhe, pt))
            continue
        rows.append({
            "nhe": nhe, "pt": pt, "es": es_form,
            "sim_pt": sim(nhe, pt), "sim_es": sim(nhe, es_form),
            "es_eq_pt": strip_accents(es_form) == strip_accents(pt),
            "n_sent": len(hits),
        })

    if not rows:
        sys.exit("no loanword occurrences aligned to a Spanish rendering")

    n = len(rows)
    mean_pt = sum(r["sim_pt"] for r in rows) / n
    mean_es = sum(r["sim_es"] for r in rows) / n
    es_closer = sum(r["sim_es"] > r["sim_pt"] for r in rows)
    pt_closer = sum(r["sim_pt"] > r["sim_es"] for r in rows)
    tie = n - es_closer - pt_closer
    unchanged = sum(r["es_eq_pt"] for r in rows)

    print()
    print("=" * 62)
    print(f"loanwords attested in aligned PT/NHE sentences : {n}")
    print(f"  not attested in the corpus / no ES match     : {len(unattested)}")
    print()
    print(f"mean similarity  Nheengatu <-> Portuguese      : {mean_pt:.3f}")
    print(f"mean similarity  Nheengatu <-> Spanish (NLLB)  : {mean_es:.3f}")
    print(f"  difference (PT - ES)                         : {mean_pt - mean_es:+.3f}")
    print()
    print(f"Spanish form identical to Portuguese source    : {unchanged}/{n}"
          f"  ({100 * unchanged / n:.1f}%)")
    print(f"Spanish closer to the Nheengatu form           : {es_closer}/{n}")
    print(f"Portuguese closer                              : {pt_closer}/{n}")
    print(f"equally close                                  : {tie}/{n}")
    print("=" * 62)

    rows.sort(key=lambda r: r["sim_pt"] - r["sim_es"])
    print("\nlargest Portuguese advantage (bridge weakened in Spanish):")
    for r in rows[-10:][::-1]:
        print(f"  {r['nhe']:<18} pt={r['pt']:<16} ({r['sim_pt']:.2f})   "
              f"es={r['es']:<16} ({r['sim_es']:.2f})")
    print("\nlargest Spanish advantage:")
    for r in rows[:10]:
        print(f"  {r['nhe']:<18} pt={r['pt']:<16} ({r['sim_pt']:.2f})   "
              f"es={r['es']:<16} ({r['sim_es']:.2f})")

    out = os.path.join(HERE, "loanword_bridge_audit.tsv")
    with open(out, "w", encoding="utf-8") as f:
        f.write("nheengatu\tportugues\tespanol\tsim_pt\tsim_es\tes_eq_pt\tn_sent\n")
        for r in sorted(rows, key=lambda r: r["nhe"]):
            f.write(f"{r['nhe']}\t{r['pt']}\t{r['es']}\t{r['sim_pt']:.4f}\t"
                    f"{r['sim_es']:.4f}\t{int(r['es_eq_pt'])}\t{r['n_sent']}\n")
    print(f"\nper-loanword table written to {out}")


if __name__ == "__main__":
    main()
