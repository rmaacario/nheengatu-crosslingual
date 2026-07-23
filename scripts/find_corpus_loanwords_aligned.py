"""Alignment-based Portuguese loanword detection in the parallel corpus.

It's a PARALLEL corpus, so a real loanword's Portuguese source co-occurs
in its own aligned sentence (istadu appears where the PT side has 'estado'), whereas
a native word and an accidental look-alike do NOT co-occur. So we match each
Nheengatu word ONLY against Portuguese words in its aligned sentences, using the
Cruz (2011) adaptation correspondences (fold + borrowed-verb rule). Avila's native
list is an extra exclusion; Avila's loan list confirms.

This removes the global-lexicon false positives (asui<-assoe, ruka<-loca, ...).

Output: scripts/corpus_loanwords_aligned.tsv (nheengatu, freq, portugues, cooc, tier)
"""
import os, re, json, csv, collections
from find_loanword_candidates import fold, norm
from find_corpus_loanwords import base, verb_cands, load_avila

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(REPO, "data", "processed", "corpus_clean.json")
OUT = os.path.join(REPO, "scripts", "corpus_loanwords_aligned.tsv")

def toks(side):
    out = []
    for w in side.split():
        w = norm(w)
        if len(w) >= 3 and re.fullmatch(r"[a-zà-ÿãõ]+", w):
            out.append(w)
    return out

def main():
    avila_loans, avila_native = load_avila()
    data = json.load(open(CORPUS, encoding="utf-8"))

    cooc = collections.defaultdict(collections.Counter)   # nhe_type -> Counter(pt_type)
    freq = collections.Counter()
    for d in data:
        nt, pt = toks(d["nhe"]), toks(d["pt"])
        pts = set(pt)
        for a in nt:
            freq[a] += 1
        for a in set(nt):
            for p in pts:
                cooc[a][p] += 1
    print(f"corpus Nheengatu types (len>=3): {len(freq)}")

    # index PT fold within each Nheengatu word's co-occurring set (small, precise)
    rows = []
    for w, n in freq.items():
        bw = base(w)
        if bw in avila_native:
            continue                                   # native -> excluded
        fw = fold(w)
        vset = {fold(c) for c in verb_cands(w)}
        best_p, best_c, how = None, 0, None
        for p, cc in cooc[w].items():
            fp = fold(p)
            if fp == fw and cc > best_c:
                best_p, best_c, how = p, cc, "aligned-seg"
            elif fp in vset and cc > best_c:
                best_p, best_c, how = p, cc, "aligned-verb"
        if bw in avila_loans:                     # dictionary-confirmed: always count
            rows.append((w, n, avila_loans[bw][0], best_c, "confirmed"))
        elif best_p:                              # else count if aligned rule-match
            rows.append((w, n, best_p, best_c, how))

    rows.sort(key=lambda r: -r[1])
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f, delimiter="\t")
        wr.writerow(["nheengatu", "freq", "portugues", "cooc", "tier"]); wr.writerows(rows)

    c = collections.Counter(r[4] for r in rows)
    print("\n=== aligned corpus loanwords ===")
    for k in ("confirmed", "aligned-seg", "aligned-verb"):
        print(f"  {k:<12} {c.get(k,0)}")
    print(f"  TOTAL loanword types: {len(rows)}  = {100*len(rows)/len(freq):.1f}% of corpus types")
    print(f"written -> {OUT}")
    print("\nTop matches by frequency:")
    for r in rows[:30]:
        print(f"  {r[0]:<16} <- {r[2]:<14} (freq {r[1]}, co-occur {r[3]}, {r[4]})")

if __name__ == "__main__":
    main()
