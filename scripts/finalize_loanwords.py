"""Classify the Avila-extracted loanwords into transparent classes, drop only the
parse-error rows, and cross-reference the inventory against the study corpus.

Classes (Cruz 2011 two strata + honesty tags):
  adapted    phonologically changed, confident         (abensuari <- abencoar)
  unadapted  identical form, confident                 (laranja  <- laranja)
  probable   Avila hedged: 'talvez/provavelmente'      (abu <- avo)
  toponym    proper noun / place name (reported apart) (Surimau <- Solimoes)
  compound   calque / hyphenated compound              (waimi-mirapara <- arco-da-velha)
  error      bad 1-2 char etymon = extraction noise    (DROPPED)

Outputs (scripts/): final_loanwords.tsv  (+ printed class counts and corpus %)
"""
import os, re, json, csv, unicodedata

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENTRIES = os.path.join(REPO, "scripts", "avila_entries.json")
CORPUS = os.path.join(REPO, "data", "processed", "corpus_clean.json")
OUT = os.path.join(REPO, "scripts", "final_loanwords.tsv")

def base(s):
    return "".join(c for c in unicodedata.normalize("NFKD", s.lower()) if not unicodedata.combining(c))

def classify(hw, et, body):
    if len(et) < 3:                                             return "error"
    if hw[:1].isupper() or et[:1].isupper():                    return "toponym"
    if "-" in hw:                                               return "compound"
    if re.search(r"(talvez|provavelmente)\s+do portugu", body, re.I): return "probable"
    return "unadapted" if base(hw) == base(et) else "adapted"

def main():
    E = json.load(open(ENTRIES, encoding="utf-8"))
    seen, rows = set(), []
    for e in E:
        ets = e["etymology"]["pt_all"]
        if not ets:
            continue
        hw, et = e["headword"], ets[0]
        key = (hw.lower(), et.lower())
        if key in seen:
            continue
        seen.add(key)
        rows.append((hw, et, classify(hw, et, e["body"])))

    from collections import Counter
    counts = Counter(r[2] for r in rows)
    kept = [r for r in rows if r[2] != "error"]
    kept.sort(key=lambda r: (r[2], r[0]))
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t"); w.writerow(["nheengatu", "portugues", "class"])
        w.writerows(kept)

    print("=== class counts ===")
    for c in ("adapted", "unadapted", "probable", "toponym", "compound", "error"):
        print(f"  {c:<10} {counts.get(c,0)}")
    lexical = [r for r in kept if r[2] in ("adapted", "unadapted")]
    print(f"\ncore lexical loanwords (adapted+unadapted): {len(lexical)}")
    print(f"+ probable: {counts.get('probable',0)}  | toponym: {counts.get('toponym',0)}  | compound: {counts.get('compound',0)}")
    print(f"written -> {OUT}")

    # ---- cross-reference with study corpus ----
    data = json.load(open(CORPUS, encoding="utf-8"))
    corpus_types = set()
    for d in data:
        for w in d["nhe"].split():
            w = re.sub(r"^[^0-9a-zà-ÿãõ]+|[^0-9a-zà-ÿãõ]+$", "", w.lower())
            if len(w) >= 2 and re.fullmatch(r"[a-zà-ÿãõ]+", w): corpus_types.add(w)
    loan_forms = {r[0].lower() for r in lexical}
    loan_base = {base(r[0]) for r in lexical}
    exact = {t for t in corpus_types if t in loan_forms}
    approx = {t for t in corpus_types if base(t) in loan_base}
    print(f"\n=== corpus cross-reference (corpus has {len(corpus_types)} Nheengatu types) ===")
    print(f"corpus types that are Avila-documented loanwords: exact={len(exact)}  accent-insensitive={len(approx)}")
    print(f"  -> {100*len(exact)/len(corpus_types):.1f}% (exact)  /  {100*len(approx)/len(corpus_types):.1f}% (accent-insensitive)")
    print("  sample corpus loanwords:", sorted(approx)[:20])

if __name__ == "__main__":
    main()
