"""Curate the aligned loanword candidates: flag proper nouns, numerals/abbreviations,
identity matches and low-confidence (co-occur=1) rows, then report the clean count/%.

Proper-noun detection: a Portuguese etymon that appears capitalised mid-sentence in
the corpus (Maria, Pedro, Gabriel, Sao, Brasil...) is flagged 'proper'.

Output: scripts/corpus_loanwords_final.tsv  (adds flags + keep column for your review)
"""
import os, re, json, csv, collections, unicodedata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = os.path.join(REPO, "scripts")
CORPUS = os.path.join(REPO, "data", "processed", "corpus_clean.json")
IN = os.path.join(S, "corpus_loanwords_aligned.tsv")
OUT = os.path.join(S, "corpus_loanwords_final.tsv")

ROMAN = re.compile(r"^[ivxlcdm]+$")
ABBREV = {"art", "inc", "par", "cf", "cap", "nº", "pag"}

def bstrip(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))

def main():
    data = json.load(open(CORPUS, encoding="utf-8"))
    # A true proper noun is PREDOMINANTLY capitalised mid-sentence; a common loan
    # that appears in an institutional name (Congresso, Capital, Assembleia) also
    # occurs lowercase, so we require cap-count > lowercase-count.
    cap, low = collections.Counter(), collections.Counter()
    for d in data:
        for sent in re.split(r"[.;:!?]", d["pt"]):
            ws = sent.split()
            for i, w in enumerate(ws):
                wl = re.sub(r"[^A-Za-zÀ-ÿãõ]", "", w)
                if not wl.isalpha():
                    continue
                b = bstrip(wl)
                if i > 0 and wl[:1].isupper():
                    cap[b] += 1
                elif wl == wl.lower():
                    low[b] += 1
    proper = {w for w, c in cap.items() if c >= 2 and c > low.get(w, 0)}

    # corpus type denominator (len>=3, same as aligned script)
    types = set()
    for d in data:
        for w in d["nhe"].split():
            w = re.sub(r"^[^0-9a-zà-ÿãõ]+|[^0-9a-zà-ÿãõ]+$", "", w.lower())
            if len(w) >= 3 and re.fullmatch(r"[a-zà-ÿãõ]+", w): types.add(w)
    ntypes = len(types)

    rows = list(csv.DictReader(open(IN), delimiter="\t"))
    out = []
    for r in rows:
        nh, et, cooc = r["nheengatu"], r["portugues"], int(r["cooc"])
        flags = []
        if bstrip(et) in proper or bstrip(nh) in proper: flags.append("proper")
        if ROMAN.match(bstrip(nh)) or bstrip(nh) in ABBREV or bstrip(et) in ABBREV: flags.append("numeral")
        if bstrip(nh) == bstrip(et): flags.append("identity")
        if cooc <= 1: flags.append("low-cooc")
        keep = "yes" if not ({"proper", "numeral"} & set(flags)) else "no"
        out.append({**r, "flags": ",".join(flags), "keep": keep})

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()) + ["flags", "keep"], delimiter="\t")
        w.writeheader(); w.writerows(out)

    clean = [r for r in out if r["keep"] == "yes"]
    high = [r for r in clean if int(r["cooc"]) >= 2]
    fc = collections.Counter(x for r in out for x in r["flags"].split(",") if x)
    print(f"corpus types (denominator): {ntypes}")
    print(f"raw candidates: {len(out)}")
    print(f"flagged: proper={fc['proper']}  numeral={fc['numeral']}  identity={fc['identity']}  low-cooc={fc['low-cooc']}")
    print(f"\nCLEAN (not proper/numeral): {len(clean)}  = {100*len(clean)/ntypes:.1f}% of types")
    print(f"CLEAN & high-confidence (co-occur>=2): {len(high)}  = {100*len(high)/ntypes:.1f}%")
    print(f"\nwritten -> {OUT}  (review 'flags'; flip 'keep' as you see fit)")
    print("\nProper nouns flagged out (sample):", sorted({r['nheengatu'] for r in out if 'proper' in r['flags']})[:12])

if __name__ == "__main__":
    main()
