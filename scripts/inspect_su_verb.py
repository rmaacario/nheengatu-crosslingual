#!/usr/bin/env python3
"""Dump every sú + Verb candidate for manual validation.

    python3 scripts/inspect_su_verb.py            # readable listing
    python3 scripts/inspect_su_verb.py --tsv      # TSV to stdout, for a spreadsheet

Finds Portuguese periphrastic "ir + infinitive" aligned with a form of sú in
Nheengatu, then reports for each candidate everything needed to judge it:
the segmentation, whether the person prefix agrees on both verbs, whether the
main verb denotes movement, the source, and whether the pair is an orthographic
duplicate of another.

Finbow & O'Neill (2022) distinguish six functions of sú + Verb and count only
"future intention without movement" as the grammaticalized future -- 4.3% of
their 19th-century tokens. The MOVEMENT column is the one that matters: mark
the rows you accept and the script's TOTALS line tells you the gold count.
"""
import argparse
import json
import re
import sys
import unicodedata as ud
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/processed/corpus_clean.json"

# Portuguese periphrastic future / prospective with ir
PT_IR = re.compile(
    r"\b(vou|vais|vai|vamos|vão|ia|ias|íamos|iam|irei|irás|irá|iremos|irão"
    r"|iria|irias|iríamos|iriam)\s+(?:[a-zà-ÿ]+\s+)?([a-zà-ÿ]+(?:ar|er|ir))\b",
    re.I)

# A form of sú, optionally carrying a person prefix
SU = re.compile(r"\b(a|u|ya|ia|pe|ta)?(s[úu])\b", re.I)

# sú + optional future particle kurí + a prefixed main verb
SU_VERB = re.compile(
    r"\b(a|u|ya|ia)(s[úu])\b\s+(?:(kur[íi])\s+)?(a|u|ya|ia)([a-zà-ÿ\-]+)", re.I)

PREFIX_GLOSS = {"a": "1sg", "u": "3sg", "ya": "1pl", "ia": "1pl"}

# Main verbs whose lexical content is motion. Used only to flag rows for
# review -- the judgement is the annotator's, not the script's.
MOVEMENT_ROOTS = {
    "watá", "uatá", "wata", "uata",          # andar, passear
    "yari", "iari",                           # encostar
    "ruári", "uruári",                        # embarcar
    "sika", "usika",                          # chegar
    "yumwasuka", "iumuasuka",                 # tomar banho (ir ao porto)
    "pinaitika", "apinaitika",                # pescar (ir pescar)
    "kapíri", "ukapíri",                      # carpir (ir à roça)
    "sasí",
}


def source_name(s):
    if s == "constitution":
        return "Constitution"
    if s.startswith("NAVARRO"):
        return "Navarro"
    if s.startswith("CASASNOVAS"):
        return "Casasnovas"
    return "Tycho"


def skeleton(t):
    """Orthography-insensitive key, to group duplicate sentence pairs."""
    t = ud.normalize("NFD", t.lower())
    t = "".join(c for c in t if not ud.combining(c))
    t = t.replace("w", "u").replace("y", "i")
    return " ".join(re.sub(r"[^a-z ]", "", t).split())


def analyse(pair):
    nhe, pt = pair["nhe"], pair["pt"]
    trig = PT_IR.search(pt)
    m = SU_VERB.search(nhe)
    row = {
        "source": source_name(pair["source"]),
        "pt_trigger": trig.group(0) if trig else "",
        "pt_main_verb": trig.group(2).lower() if trig else "",
        "aux": "", "aux_person": "", "kuri": "no",
        "main": "", "main_person": "", "agrees": "",
        "movement": "", "verdict": "",
        "nhe": nhe, "pt": pt,
    }
    if not m:
        row["verdict"] = "NO SECOND VERB -- lexical 'go', reject"
        su = SU.search(nhe)
        row["aux"] = su.group(0) if su else ""
        return row
    ap, aux, kuri, mp, main = m.groups()
    row["aux"] = f"{ap}-{aux}"
    row["aux_person"] = PREFIX_GLOSS.get(ap.lower(), ap)
    row["kuri"] = "yes" if kuri else "no"
    row["main"] = f"{mp}-{main}"
    row["main_person"] = PREFIX_GLOSS.get(mp.lower(), mp)
    row["agrees"] = "yes" if row["aux_person"] == row["main_person"] else "NO"
    root = main.lower().strip("-")
    row["movement"] = "likely" if root in MOVEMENT_ROOTS else "?"
    row["verdict"] = "review" if row["movement"] == "likely" else "future?"
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", action="store_true", help="emit TSV instead of a listing")
    args = ap.parse_args()

    data = json.loads(CORPUS.read_text(encoding="utf-8"))
    cands = [p for p in data if PT_IR.search(p["pt"]) and SU.search(p["nhe"])]
    rows = [analyse(p) for p in cands]

    groups = defaultdict(list)
    for i, p in enumerate(cands):
        groups[skeleton(p["pt"])].append(i)
    dup_of = {}
    for idxs in groups.values():
        for j in idxs[1:]:
            dup_of[j] = idxs[0] + 1

    cols = ["n", "dup_of", "source", "pt_trigger", "aux", "main", "agrees",
            "kuri", "movement", "verdict", "nhe", "pt"]
    if args.tsv:
        print("\t".join(cols))
        for i, r in enumerate(rows, 1):
            r["n"] = i
            r["dup_of"] = dup_of.get(i - 1, "")
            print("\t".join(str(r.get(c, "")).replace("\t", " ") for c in cols))
        return

    print("=" * 78)
    print("sú + Verb CANDIDATES  (Portuguese ir + infinitive, aligned)")
    print("=" * 78)
    for i, r in enumerate(rows, 1):
        d = dup_of.get(i - 1)
        tag = f"  [duplicate of #{d}]" if d else ""
        print(f"\n#{i:2d}  {r['source']}{tag}")
        print(f"    PT  {r['pt'][:88]}")
        print(f"    NHE {r['nhe'][:88]}")
        if r["main"]:
            print(f"    aux {r['aux']} ({r['aux_person']})   main {r['main']} "
                  f"({r['main_person']})   agreement: {r['agrees']}"
                  f"{'   +kurí' if r['kuri'] == 'yes' else ''}")
        print(f"    trigger '{r['pt_trigger']}'   movement: {r['movement']}"
              f"   -> {r['verdict']}")

    n = len(rows)
    dups = len(dup_of)
    noverb = sum(1 for r in rows if "NO SECOND VERB" in r["verdict"])
    move = sum(1 for r in rows if r["movement"] == "likely")
    disagree = sum(1 for r in rows if r["agrees"] == "NO")
    print("\n" + "=" * 78)
    print("TOTALS")
    print("=" * 78)
    print(f"  candidates matched                        {n}")
    print(f"  orthographic duplicates                   {dups}")
    print(f"  unique constructions                      {n - dups}")
    print(f"  no second verb (lexical 'go', reject)     {noverb}")
    print(f"  main verb flagged as motion (review)      {move}")
    print(f"  person disagreement between aux and verb  {disagree}")
    print()
    print(f"  paper reports 35. Raw match = {n}; minus duplicates = {n - dups};")
    print(f"  minus the lexical 'go' = {n - noverb}. The gold count depends on which")
    print(f"  motion readings you accept -- that judgement is yours, not the script's.")
    print()
    print("  Finbow & O'Neill (2022, Table 14.19) on 19th-century Yẽgatú:")
    print("    su alone (movement)                  313   53.2%")
    print("    su+V movement + subsequent action    149   25.3%")
    print("    su+V exhortative + movement           80   13.6%")
    print("    su+V FUTURE WITHOUT MOVEMENT          25    4.3%")
    print("    su+V exhortative without movement     18    3.1%")
    print("    Verb + kuri (dedicated future)       151   20.4%")
    print()
    print("  Re-run with --tsv to annotate in a spreadsheet.")


if __name__ == "__main__":
    main()
