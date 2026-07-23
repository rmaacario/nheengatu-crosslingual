"""Validate the Avila loanword extraction: measure recall + precision, and emit a
human-review sheet. Run after parse_avila.py.

RECALL   : every '(...do portugues X...)' tag in the raw PDF text is collected
           independently; any etymon not captured by the parser is reported as MISSED.
PRECISION: each captured Portuguese-loan entry is written with its full etymon,
           a certainty flag (definite / 'talvez'/'provavelmente'), an auto-flag for
           suspicious rows, and a source snippet -- for manual verification.

Run:  python3 scripts/validate_avila.py
Outputs (scripts/): avila_loanwords_review.tsv , avila_missed.tsv
"""
import os, re, csv
from parse_avila import load_spans, segment, parse_fields

OUT = os.path.dirname(os.path.abspath(__file__))
RX_PT = re.compile(r"\((?:talvez\s+|provavelmente\s+)?do\s+portugu[eê]s\b([^)]*)\)", re.I)

def first_word(s):
    m = re.search(r"[a-zà-ÿãõ'\-]+", s.lower())
    return m.group(0) if m else ""

def main():
    spans = load_spans()
    fulltext = " ".join(s[0] for s in spans)
    entries = [parse_fields(e) for e in segment(spans)]

    # ---- RECALL: all Portuguese-etymology tags in the raw text ----
    raw = []
    for m in RX_PT.finditer(fulltext):
        ety = m.group(1).strip(" :,")
        raw.append((first_word(ety), ety, fulltext[max(0, m.start()-90):m.start()]))
    raw_etymons = {r[0] for r in raw if r[0]}

    port = [e for e in entries if e["etymology"]["pt_all"]]
    captured_etymons = {w.lower() for e in entries for w in e["etymology"]["pt_all"]}
    missed = [r for r in raw if r[0] and r[0] not in captured_etymons]

    print(f"raw '(do portugues X)' tags in text : {len(raw)}  (distinct etymons {len(raw_etymons)})")
    print(f"entries captured as Portuguese loans : {len(port)}")
    print(f"recall gap (distinct etymons MISSED) : {len(raw_etymons - captured_etymons)}")

    # ---- PRECISION: review sheet with flags + snippet ----
    rows = []
    for e in port:
        hw, ety = e["headword"], e["etymology"]["etymon"]
        body = e["body"]
        cert = "uncertain" if re.search(r"(talvez|provavelmente)\s+do portugu", body, re.I) else "definite"
        flags = []
        if len(ety) < 3: flags.append("short-etymon")
        if hw.lower() == ety.lower(): flags.append("identity")
        if hw[:1].isupper() or ety[:1].isupper(): flags.append("proper?")
        if not re.fullmatch(r"[a-zà-ÿãõ'\-]+", hw): flags.append("nonword-hw")
        i = body.find("do portugu")
        snip = re.sub(r"\s+", " ", body[max(0, i-60):i+40]) if i >= 0 else ""
        rows.append((hw, ety, cert, ",".join(flags), snip))

    rows.sort(key=lambda r: (r[3] == "", r[0]))   # flagged rows first
    with open(os.path.join(OUT, "avila_loanwords_review.tsv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["nheengatu", "etymon", "certainty", "autoflag", "source_snippet"])
        w.writerows(rows)
    with open(os.path.join(OUT, "avila_missed.tsv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, delimiter="\t")
        w.writerow(["missed_etymon", "full", "left_context"])
        for r in sorted(set(missed)):
            w.writerow([r[0], r[1], re.sub(r"\s+", " ", r[2])])

    flagged = sum(1 for r in rows if r[3])
    print(f"auto-flagged rows (review first)     : {flagged}")
    print(f"uncertain ('talvez/provavelmente')   : {sum(1 for r in rows if r[2]=='uncertain')}")
    print("\n-> review: scripts/avila_loanwords_review.tsv  (flagged rows on top)")
    print("-> missed: scripts/avila_missed.tsv")
    if missed:
        print("\nSample MISSED etymons (parser didn't capture these):")
        for r in sorted(set(missed))[:15]:
            print(f"  {r[0]:<16} | ...{re.sub(r'[^A-Za-zà-ÿãõ ]',' ', r[2])[-45:].strip()}")

if __name__ == "__main__":
    main()
