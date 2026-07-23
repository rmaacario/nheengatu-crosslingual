"""Find Portuguese loanwords IN THE CORPUS, combining both resources:

  1. Avila (2021) dictionary  = ground truth
       - corpus word in Avila's Portuguese-loan list  -> CONFIRMED loanword
       - corpus word in Avila's Tupi/native list       -> NATIVE (excluded; protects
                                                           aikue, acuti, igara, kurupira)
  2. Cruz (2011) adaptation rules + a Portuguese lexicon = recall for words Avila lacks
       (recovers the legal/administrative loans: estado->istadu, federal->federau, ...)
       - fold-exact match to a real Portuguese word  -> rule-exact  (high confidence)
       - fold fuzzy match (>=0.85)                    -> rule-fuzzy (needs your review)

Output: scripts/corpus_loanwords_review.tsv  (nheengatu, freq, tier, portugues, avila_class)
Run:  python3 scripts/find_corpus_loanwords.py   (pip3 install pyspellchecker)
"""
import os, re, csv, json, collections, difflib
from find_loanword_candidates import fold, norm   # Cruz-grounded fold, reused

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(REPO, "scripts")
CORPUS = os.path.join(REPO, "data", "processed", "corpus_clean.json")

def base(s):
    import unicodedata
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))

def verb_cands(w):
    """Cruz (2011) sec.2.6.1.2: PT infinitive -r -> epenthetic -i -> r-deletion diphthong.
    Reconstruct the candidate Portuguese infinitive from a Nheengatu borrowed verb."""
    out = []
    for suf, inf in [("ari", "ar"), ("eri", "er"), ("iri", "ir"),  # epenthetic -i kept
                     ("ai", "ar"), ("ei", "er"), ("ii", "ir")]:     # r-deleted diphthong
        if w.endswith(suf) and len(w) - len(suf) >= 2:
            out.append(w[:-len(suf)] + inf)
    return out

def load_avila():
    loans, native = {}, set()
    fp = os.path.join(S, "final_loanwords.tsv")
    if os.path.exists(fp):
        for r in csv.DictReader(open(fp), delimiter="\t"):
            loans[base(r["nheengatu"])] = (r["portugues"], r["class"])
    fn = os.path.join(S, "avila_native.tsv")
    if os.path.exists(fn):
        for r in csv.DictReader(open(fn), delimiter="\t"):
            native.add(base(r["nheengatu"]))
    return loans, native

def main():
    avila_loans, avila_native = load_avila()
    print(f"Avila: {len(avila_loans)} loans, {len(avila_native)} native")

    data = json.load(open(CORPUS, encoding="utf-8"))
    freq = collections.Counter()
    for d in data:
        for w in d["nhe"].split():
            w = norm(w)
            if len(w) >= 4 and re.fullmatch(r"[a-zà-ÿãõ]+", w): freq[w] += 1
    print(f"corpus Nheengatu types: {len(freq)}")

    # Portuguese lexicon indexed by Cruz-fold (for rule matching)
    fold_map, block = {}, collections.defaultdict(list)
    try:
        from spellchecker import SpellChecker
        pt = [w for w in SpellChecker(language="pt").word_frequency.dictionary
              if w.isalpha() and len(w) >= 4]
    except Exception:
        print("!! pip3 install pyspellchecker"); pt = []
    for p in pt:
        f = fold(p)
        if f:
            fold_map.setdefault(f, p)
            block[f[:3]].append((f, p))

    rows = []
    for w, n in freq.items():
        bw = base(w)
        if bw in avila_loans:
            pt_src, cls = avila_loans[bw]
            rows.append((w, n, "confirmed", pt_src, cls)); continue
        if bw in avila_native:
            continue                                   # native -> excluded
        f = fold(w)
        if f in fold_map:
            rows.append((w, n, "rule-exact", fold_map[f], "")); continue
        vhit = next((fold_map[fold(c)] for c in verb_cands(w) if fold(c) in fold_map), None)
        if vhit:
            rows.append((w, n, "rule-verb", vhit, "verb")); continue
        best, bs = None, 0.0
        for pf, p in block.get(f[:3], []):
            if abs(len(pf) - len(f)) > 3: continue
            s = difflib.SequenceMatcher(None, f, pf).ratio()
            if s > bs: bs, best = s, p
        if best and bs >= 0.85:
            rows.append((w, n, "rule-fuzzy", best, f"sim={bs:.2f}"))

    order = {"confirmed": 0, "rule-exact": 1, "rule-verb": 2, "rule-fuzzy": 3}
    rows.sort(key=lambda r: (order[r[2]], -r[1]))
    out = os.path.join(S, "corpus_loanwords_review.tsv")
    with open(out, "w", newline="", encoding="utf-8") as fo:
        w = csv.writer(fo, delimiter="\t")
        w.writerow(["nheengatu", "freq", "tier", "portugues", "note"]); w.writerows(rows)

    c = collections.Counter(r[2] for r in rows)
    solid = c["confirmed"] + c["rule-exact"] + c["rule-verb"]
    print("\n=== corpus loanword candidates ===")
    print(f"  confirmed (Avila) : {c['confirmed']}")
    print(f"  rule-exact        : {c['rule-exact']}")
    print(f"  rule-verb         : {c['rule-verb']}")
    print(f"  rule-fuzzy(review): {c['rule-fuzzy']}")
    print(f"  solid (confirmed+rule-exact+rule-verb): {solid}  = {100*solid/len(freq):.1f}% of corpus types")
    print(f"  incl. fuzzy: {len(rows)} = {100*len(rows)/len(freq):.1f}%")
    print(f"written -> {out}")
    print("\nSample rule-exact (should include legal loans):")
    for r in [x for x in rows if x[2] == "rule-exact"][:25]:
        print(f"  {r[0]:<16} <- {r[3]}   (freq {r[1]})")

if __name__ == "__main__":
    main()
