"""Recall-oriented Portuguese->Nheengatu loanword candidate finder.

For every Nheengatu type it proposes the closest Portuguese word by a symmetric
phonological fold (+ fuzzy match for near misses), then ranks candidates for
MANUAL verification. Precision comes from human review, not the script.

Portuguese pool = a broad PT lexicon (pyspellchecker) UNION the corpus PT types,
so loanwords whose source isn't in our own PT sentences are still found.

Run:  python3 scripts/find_loanword_candidates.py
Optional (better recall): pip3 install pyspellchecker
"""
import json, os, re, csv, unicodedata, difflib, collections

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(REPO, "data", "processed", "corpus_clean.json")
OUT = os.path.join(REPO, "scripts", "loanword_candidates.tsv")

def strip_acc(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))

def fold(w):
    """Shared PT<->NHE skeleton using the correspondences documented in
    Cruz (2011, Fonologia e Gramatica do Nheengatu, sec. 3.5, pp. 117-121):
      lh/nh handled; sibilants s/z/ç/x(ʃ)/ch neutralised (camisa->camixa, p.118);
      /l/->/r/ (p.118 fn.61: papel->papera, limao->rimao, cavalo->cabaru);
      /v/->/b/ (cavalo->cabaru, fn.61); vowel raising o->u, e->i (3-vowel a,i,u).
    """
    w = w.lower()
    w = w.replace("lh", "y").replace("nh", "n").replace("ch", "x")
    w = strip_acc(w)                                  # a~, e', o^ ...
    w = re.sub(r"qu", "k", w)
    w = re.sub(r"c([ei])", r"s\1", w)                 # ce/ci -> se/si
    w = w.replace("ç", "s").replace("c", "k")
    w = w.replace("x", "s").replace("z", "s")         # sibilant neutralisation (Cruz p.118)
    w = re.sub(r"s+", "s", w)
    w = w.replace("l", "r")                           # /l/ -> /r/  (Cruz fn.61)
    w = w.replace("v", "b")                           # /v/ -> /b/  (Cruz fn.61)
    w = w.replace("w", "u").replace("y", "i")
    w = w.replace("o", "u").replace("e", "i")         # vowel raising (Cruz sec.3.5)
    w = re.sub(r"(.)\1+", r"\1", w)                   # collapse doubles
    w = re.sub(r"[^a-z]", "", w)
    return w

def norm(tok):
    t = re.sub(r"^[^0-9a-zà-ÿãõ]+|[^0-9a-zà-ÿãõ]+$", "", tok.lower())
    return t

def types(data, key):
    s = set()
    for d in data:
        for w in d[key].split():
            w = norm(w)
            if len(w) >= 4 and re.fullmatch(r"[a-zà-ÿãõ]+", w):
                s.add(w)
    return s

def main():
    data = json.load(open(CORPUS, encoding="utf-8"))
    nhe = types(data, "nhe"); pt_corpus = types(data, "pt")
    pt_pool = set(pt_corpus)
    try:
        from spellchecker import SpellChecker
        pt_pool |= {w for w in SpellChecker(language="pt").word_frequency.dictionary
                    if w.isalpha() and len(w) >= 4}
        print(f"PT pool = corpus + pyspellchecker lexicon ({len(pt_pool)} words)")
    except Exception:
        print(f"PT pool = corpus types only ({len(pt_pool)}); pip3 install pyspellchecker for more recall")

    # index PT pool by folded form and by first-2 folded chars (blocking for fuzzy)
    fold_map = collections.defaultdict(list)          # folded -> [pt words]
    block = collections.defaultdict(list)             # first2 -> [(folded, pt)]
    for p in pt_pool:
        fp = fold(p)
        if fp:
            fold_map[fp].append(p)
            block[fp[:2]].append((fp, p))

    rows = []
    for n in nhe:
        fn = fold(n)
        if not fn:
            continue
        if fn in fold_map and n not in fold_map[fn]:          # exact folded match (strong)
            pt = min(fold_map[fn], key=len)
            rows.append((n, pt, 1.00, "fold-exact"))
        else:                                                 # fuzzy near-match
            best, bs = None, 0.0
            for fp, p in block.get(fn[:2], []):
                r = difflib.SequenceMatcher(None, fn, fp).ratio()
                if r > bs: bs, best = r, p
            if best and bs >= 0.85 and best != n:
                rows.append((n, best, round(bs, 3), "fuzzy"))

    rows.sort(key=lambda x: (-x[2], x[0]))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["nheengatu", "portuguese_candidate", "score", "type"])
        for r in rows: w.writerow(r)

    exact = sum(1 for r in rows if r[3] == "fold-exact")
    fuzzy = len(rows) - exact
    print(f"\nCandidates: {len(rows)}  (fold-exact={exact}, fuzzy>=0.85={fuzzy})")
    print(f"as %% of {len(nhe)} Nheengatu types: {100*len(rows)/len(nhe):.1f}%")
    print(f"written -> {OUT}\n")
    print("Sample fold-exact (high confidence):")
    for r in [x for x in rows if x[3] == "fold-exact"][:30]:
        print(f"  {r[0]:<18} <- {r[1]}")

if __name__ == "__main__":
    main()
