"""Structured parser for Avila (2021), 'Proposta de dicionario nheengatu-portugues'.

Uses PyMuPDF (font/colour aware): dark-red spans are headwords, blue spans are
sub-entries; fields are delimited by the glyphs the dictionary uses:
  * (U+25CF)  etymology            -> (do portugues X) / (do tupi X ...)
  # (U+25A0)  historical register  -> Reg. hist.: [Author [spelling], pages; ...]
  * (U+25C6)  composition/sub-entry-> [composta de X, Y]  /  blue compound headword

Outputs (to scripts/):
  avila_entries.json   all entries with all fields
  avila_loanwords.tsv  headword <- Portuguese etymon   (etymology 'do portugues')
  avila_native.tsv     headwords with Tupi etymology    (native-word exclusion list)
  avila_examples.tsv   parallel example sentences with source citation

Run:  pip3 install pymupdf ; python3 scripts/parse_avila.py
Input PDF expected at ~/Downloads/avila_2021.pdf
"""
import os, re, json, csv, statistics, unicodedata

PDF = os.path.expanduser("~/Downloads/avila_2021.pdf")
OUTDIR = os.path.dirname(os.path.abspath(__file__))

DOT, SQUARE, DIAMOND = "●", "■", "◆"   # ● ■ ◆
RUNNING = ("FONOLOGIA", "GRAMÁTICA", "GRAMATICA", "MORFOLOGIA", "SINTAXE", "APÊNDICE", "REFERÊNCIAS")
POS_RE = re.compile(r"^\((s\.|s\. topôn\.|v\.[^)]*|adj\.|adv\.|pref\.[^)]*|num\.|posp\.|conj\.|interj\.|part\.)\)")

def rgb(c):
    return ((c >> 16) & 255, (c >> 8) & 255, c & 255)
def is_red(c):
    r, g, b = rgb(c); return r >= 100 and r - g >= 45 and r - b >= 45
def is_blue(c):
    r, g, b = rgb(c); return b >= 100 and b - r >= 45 and b - g >= 45

def load_spans():
    import fitz
    doc = fitz.open(PDF)
    spans = []
    for pg in doc:
        d = pg.get_text("dict")
        for blk in d.get("blocks", []):
            for ln in blk.get("lines", []):
                for sp in ln.get("spans", []):
                    t = sp["text"]
                    if t.strip():
                        spans.append((t, sp["color"], sp["size"],
                                      bool(sp["flags"] & 16) or "bold" in sp["font"].lower()))
    return spans

def skip(t, size, med):
    s = t.strip()
    if any(k in s for k in RUNNING): return True
    if re.fullmatch(r"\d{1,4}", s): return True                # page number
    if size > 1.4 * med and len(s) <= 4: return True           # letter divider "A a"
    return False

def segment(spans):
    med = statistics.median(s[2] for s in spans)
    entries, cur, hw, in_hw = [], None, [], False
    def flush():
        if cur and cur["headword"]:
            entries.append(cur)
    for t, color, size, bold in spans:
        if skip(t, size, med):
            continue
        red = is_red(color) and bold
        if red:
            # start new entry unless this continues an immediately-preceding headword
            if in_hw and cur is not None:
                cur["headword"] += t
            else:
                flush()
                cur = {"headword": t.strip(), "body": "", "sub": []}
                in_hw = True
            continue
        in_hw = False
        if cur is None:
            continue
        if is_blue(color) and bold:
            cur["sub"].append(t.strip())
        cur["body"] += t + " "     # space-join spans (avoids gluing tag+etymon across style changes)
    flush()
    for e in entries:
        e["headword"] = re.sub(r"\s+", "", e["headword"])
        e["body"] = re.sub(r"[ \t]+", " ", e["body"]).strip()
    return entries

def parse_fields(e):
    b = e["body"]
    reg = "hist. adap." if "[hist. adap.]" in b else ("hist." if "[hist.]" in b else "current")
    pos = (POS_RE.search(b.lstrip()) or [None])[0] if POS_RE.search(b.lstrip()) else None
    m = re.search(r"var\. de\s+([a-zà-ÿãõ'\-]+)", b)
    variant_of = m.group(1) if m else None
    # etymology (first ● … origin + etymon)
    ety = {"origin": None, "etymon": None, "pt_all": []}
    em = re.search(r"do\s+(portugu[eê]s|tupi|nheengatu|l[ií]ngua geral|espanhol|franc[eê]s|geral)\s+([a-zà-ÿãõ'\-]+)", b, re.I)
    if em:
        o = em.group(1).lower()
        ety["origin"] = "portugues" if o.startswith("portugu") else o
        ety["etymon"] = em.group(2)
    # capture EVERY Portuguese etymon in the entry (main headword + sub-entries)
    ety["pt_all"] = [w.lower() for w in
                     re.findall(r"do\s+portugu[eê]s\s*([a-zà-ÿãõ'\-]+)", b, re.I)]
    # historical register block (raw)
    rh = re.search(re.escape(SQUARE) + r"\s*Reg\. hist\.:?(.*?)(?=" + re.escape(DOT) + r"|" + re.escape(DIAMOND) + r"|$)", b)
    reg_hist = rh.group(1).strip(" []") if rh else None
    # examples: pre-Reg.hist region, split on ';', capture "(Source, loc[, adap.])" then " - PT"
    pre = b.split(SQUARE)[0]
    examples = []
    for chunk in re.split(r";", pre):
        cm = re.search(r"\(([A-ZÀ-Ý][^()]{2,80}?)\)\s*[-–]\s*(.+)", chunk)
        if cm:
            nhe = chunk[:cm.start()].strip(" :,-–")
            src = cm.group(1).strip(); pt = cm.group(2).strip()
            if len(nhe) >= 3 and len(pt) >= 3:
                examples.append({"nhe": nhe, "pt": pt, "source": src})
    e.update({"register": reg, "pos": pos, "variant_of": variant_of,
              "etymology": ety, "reg_hist": reg_hist, "examples": examples})
    return e

def main():
    if not os.path.exists(PDF):
        print(f"PDF not found at {PDF} - download it first."); return
    try:
        import fitz  # noqa
    except Exception:
        print("PyMuPDF missing -> run: pip3 install pymupdf"); return
    spans = load_spans(); print(f"spans: {len(spans)}")
    entries = [parse_fields(e) for e in segment(spans)]
    print(f"entries detected: {len(entries)}")

    loans, multi = [], []
    for e in entries:
        ets = e["etymology"]["pt_all"]
        if ets:
            loans.append((e["headword"], ets[0]))     # primary etymology -> this headword only
        if len(ets) > 1:                              # extra (do portugues) tags: likely sub-entry loans
            multi.append((e["headword"],
                          "|".join(re.sub(r"\s+", "", s) for s in e.get("sub", [])),
                          "|".join(ets[1:])))          # flag for manual assignment, never auto-guessed
    native = [e["headword"] for e in entries if e["etymology"]["origin"] == "tupi"]
    exs = [(x["nhe"], x["pt"], x["source"]) for e in entries for x in e["examples"]]

    json.dump(entries, open(os.path.join(OUTDIR, "avila_entries.json"), "w"),
              ensure_ascii=False, indent=1)
    def wtsv(name, header, rows):
        with open(os.path.join(OUTDIR, name), "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f, delimiter="\t"); w.writerow(header); w.writerows(rows)
    wtsv("avila_loanwords.tsv", ["nheengatu", "portugues_etymon"], sorted(set(loans)))
    wtsv("avila_native.tsv", ["nheengatu"], [[n] for n in sorted(set(native))])
    wtsv("avila_examples.tsv", ["nheengatu", "portugues", "source"], exs)

    print(f"\nPortuguese loanword entries: {len(set(loans))}")
    print(f"Tupi (native) entries:       {len(set(native))}")
    print(f"example sentences harvested: {len(exs)}")
    print("\nSample loanwords:")
    for hw, et in sorted(set(loans))[:20]: print(f"  {hw:<16} <- {et}")
    print("\nSample examples:")
    for nhe, pt, src in exs[:6]: print(f"  [{src}] {nhe[:45]} = {pt[:45]}")

if __name__ == "__main__":
    main()
