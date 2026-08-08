#!/usr/bin/env python3
"""Word2Vec analysis: Portuguese / Nheengatu.

Every measurement is reported against a control, because the Nheengatu space is
strongly anisotropic and raw cosines are not interpretable on their own.
"""
import json
import math
import re
import unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from gensim.models import Word2Vec

np.seterr(divide="ignore", over="ignore", invalid="ignore")

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/01_word2vec/results"
CORPUS = ROOT / "data/processed/corpus_clean.json"
SEED = 42
N_CONTROL = 20000
MIN_PAIRS = 8

HAS_LETTER = re.compile(r"[a-zà-ÿĀ-ỿῖ]")
GRAPHEMES = ("ã", "ẽ", "ῖ", "ũ", "w", "y", "k", "á", "é", "í", "-")

report = {}
rng = np.random.default_rng(SEED)

data = json.loads(CORPUS.read_text(encoding="utf-8"))
pt_model = Word2Vec.load(str(RESULTS / "pt_w2v_large.model"))
nhe_model = Word2Vec.load(str(RESULTS / "nhe_w2v_large.model"))
pt_wv, nhe_wv = pt_model.wv, nhe_model.wv


def rule(title):
    print(f"\n{title}")
    print("-" * 72)


def cohens_d(a, b):
    return (a.mean() - b.mean()) / math.sqrt((a.var() + b.var()) / 2)


def random_pairs(wv, n=N_CONTROL):
    vocab = list(wv.key_to_index)
    idx = rng.integers(0, len(vocab), size=(n, 2))
    return np.array([float(wv.similarity(vocab[i], vocab[j]))
                     for i, j in idx if i != j])


print("=" * 72)
print("WORD2VEC — Portuguese / Nheengatu")
print("=" * 72)
print(f"corpus     {CORPUS.name}  ({len(data)} sentence pairs)")
print(f"vocabulary PT {len(pt_wv)}   NHE {len(nhe_wv)}   (skip-gram, dim 100, "
      f"window 10, min_count 3, seed {SEED})")

# ---------------------------------------------------------------- 1. geometry
rule("1. SPACE GEOMETRY — is the space usable?")

geometry = {}
for label, wv in (("PT", pt_wv), ("NHE", nhe_wv)):
    M = np.asarray(wv.vectors, dtype=np.float64)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    S = M @ M.T
    iu = np.triu_indices(len(M), 1)
    geometry[label] = (float(S[iu].mean()), float(S[iu].std()))

R = rng.normal(size=(2000, 100))
R /= np.linalg.norm(R, axis=1, keepdims=True)
S = R @ R.T
iu = np.triu_indices(len(R), 1)
geometry["random"] = (float(S[iu].mean()), float(S[iu].std()))

print(f"  mean cosine between any two vectors")
for k in ("PT", "NHE", "random"):
    m, s = geometry[k]
    print(f"    {k:8s} {m:6.3f}  (SD {s:.3f})")
nhe_base = geometry["NHE"][0]
print(f"\n  An isotropic space sits at 0.000. Both languages are far from it,")
print(f"  so a raw cosine of 0.9 in this space means nothing on its own.")
print(f"  All comparisons below use the NHE baseline {nhe_base:.3f}.")

report["geometry"] = {k: {"mean": round(v[0], 4), "sd": round(v[1], 4)}
                      for k, v in geometry.items()}

# ---------------------------------------------------------------- 2. morphology
rule("2. MORPHOLOGY — do morphologically related forms converge?")

vocab = set(nhe_wv.key_to_index)
control = random_pairs(nhe_wv)

# Word2Vec has no subword access, so this measures distributional convergence
# of forms that a grammar independently analyses as related -- not morphological
# encoding. The inventory is taken from Cruz (2011) and Ávila (2021); affixes
# discovered by string matching alone are excluded, since substring overlap
# produces spurious candidates (e.g. -ára, which is the tail of -sara/-wara).
INVENTORY = [
    ("itá",    "suffix", ("-itá", "-ita", "itá", "ita"), "plural (Cruz: particle; Ávila: suffix)"),
    ("sa(wa)", "suffix", ("sawa", "sá", "sa"),           "event nominaliser (Cruz)"),
    ("sa(ra)", "suffix", ("sara",),                      "agentive nominaliser (Cruz)"),
    ("wara",   "suffix", ("wara", "wára", "waára"),      "provenance deriver, Cruz DNP"),
    ("wasú",   "suffix", ("wasú", "asú", "usú"),         "augmentative (Ávila)"),
    ("arã",    "suffix", ("arã", "rã"),                  "prospective dative (Cruz)"),
    ("te",     "suffix", ("te", "té"),                   "focus, Cruz FOC"),
    ("yu-",    "prefix", ("yu",),                        "reflexive/reciprocal, Cruz R/R"),
    ("ta-",    "prefix", ("ta", "tau"),                  "3pl dynamic series A, Cruz 3plA"),
]

print(f"  control: {len(control)} random word pairs, mean {control.mean():.3f} "
      f"(SD {control.std():.3f})")
print(f"  Inventory from Cruz (2011) and Ávila (2021); no string-mined affixes.")
print(f"\n  {'morpheme':9s} {'kind':7s} {'n':>4s} {'mean':>7s} {'vs base':>8s} "
      f"{'d':>6s}  {'verdict':9s} example")

rows = []
for name, kind, forms, gloss in INVENTORY:
    seen, pairs = set(), []
    for f in sorted(forms, key=len, reverse=True):
        for w in sorted(vocab):
            if kind == "suffix":
                if not w.endswith(f) or len(w) <= len(f) + 2:
                    continue
                stem = w[:-len(f)]
            else:
                if not w.startswith(f) or len(w) <= len(f) + 2:
                    continue
                stem = w[len(f):]
            if stem not in vocab or stem.startswith("-") or stem.endswith("-"):
                continue
            if (stem, w) in seen:
                continue
            seen.add((stem, w))
            pairs.append((stem, w))
    if len(pairs) < MIN_PAIRS:
        print(f"  {name:9s} {kind:7s} {len(pairs):4d}   too few pairs to score")
        rows.append({"morpheme": name, "gloss": gloss, "kind": kind,
                     "n": len(pairs), "scored": False})
        continue
    sims = np.array([float(nhe_wv.similarity(s, w)) for s, w in pairs])
    d = cohens_d(sims, control)
    d_shown = round(d, 2)
    verdict = ("strong" if d_shown >= 0.5 else "weak" if d_shown >= 0.2 else
               "none" if d > -0.2 else "negative")
    print(f"  {name:9s} {kind:7s} {len(pairs):4d} {sims.mean():7.3f} "
          f"{sims.mean() - control.mean():+8.3f} {d:6.2f}  {verdict:9s} "
          f"{pairs[0][0]}→{pairs[0][1]}")
    rows.append({"morpheme": name, "gloss": gloss, "kind": kind, "n": len(pairs),
                 "scored": True, "mean": round(float(sims.mean()), 4),
                 "median": round(float(np.median(sims)), 4),
                 "delta": round(float(sims.mean() - control.mean()), 4),
                 "d": round(float(d), 3), "verdict": verdict})

scored = [r for r in rows if r.get("scored")]
print(f"\n  {sum(1 for r in scored if r['d'] >= 0.5)}/{len(scored)} scored morphemes "
      f"reach d >= 0.50; largest is "
      f"{max(scored, key=lambda r: r['d'])['morpheme']} at "
      f"d = {max(r['d'] for r in scored):.2f}")

report["morphology"] = {
    "control_mean": round(float(control.mean()), 4),
    "sources": ["Cruz 2011", "Ávila 2021"],
    "morphemes": rows,
}

# ---------------------------------------------------------------- 3. orthography
rule("3. ORTHOGRAPHIC VARIATION — how much of the vocabulary is duplicated?")


def skeleton(w):
    w = ud.normalize("NFD", w.lower())
    w = "".join(c for c in w if not ud.combining(c))
    return re.sub(r"(.)\1+", r"\1", w.replace("ῖ", "i").replace("-", ""))


def source_name(s):
    if s == "constitution":
        return "Constitution"
    if s.startswith("NAVARRO"):
        return "Navarro"
    if s.startswith("CASASNOVAS"):
        return "Casasnovas"
    return "Tycho"


tokens = [(source_name(p["source"]), w.lower())
          for p in data for w in p["nhe"].split()]
words = [w for _, w in tokens if HAS_LETTER.search(w)]
types = set(words)

clusters = defaultdict(set)
for t in sorted(types):
    clusters[skeleton(t)].add(t)
variants = {k: v for k, v in clusters.items() if len(v) > 1}

freq = Counter(words)
skel_freq = Counter(skeleton(w) for w in words)
hapax_raw = sum(1 for t in types if freq[t] == 1) / len(types) * 100
hapax_norm = sum(1 for g in clusters if skel_freq[g] == 1) / len(clusters) * 100

print(f"  types {len(types)} → {len(clusters)} normalised "
      f"({(1 - len(clusters) / len(types)) * 100:.1f}% are duplicates)")
print(f"  groups with 2+ spellings: {len(variants)}")
print(f"  hapax {hapax_raw:.1f}% → {hapax_norm:.1f}%")

same_word = []
for forms in variants.values():
    present = sorted(w for w in forms if w in nhe_wv)
    for i in range(len(present)):
        for j in range(i + 1, len(present)):
            same_word.append(float(nhe_wv.similarity(present[i], present[j])))
same_word = np.array(same_word)

print(f"\n  cosine between two spellings of the SAME word (n={len(same_word)})")
print(f"    mean {same_word.mean():6.3f}   median {np.median(same_word):6.3f}   "
      f"min {same_word.min():6.3f}")
print(f"    random baseline {control.mean():.3f}   →  d = "
      f"{cohens_d(same_word, control):+.2f}")
print(f"    below the random baseline: "
      f"{int((same_word < control.mean()).sum())}/{len(same_word)} "
      f"({(same_word < control.mean()).mean() * 100:.0f}%)")

print(f"\n  worst offenders")
for k, v in sorted(variants.items(),
                   key=lambda x: (-sum(freq[w] for w in x[1]), x[0]))[:6]:
    forms = sorted(v, key=lambda w: (-freq[w], w))
    print(f"    {k:12s} {forms}")

profile, totals = defaultdict(Counter), Counter()
for s, w in tokens:
    if not HAS_LETTER.search(w):
        continue
    totals[s] += 1
    for ch in GRAPHEMES:
        if ch in w:
            profile[s][ch] += 1

print(f"\n  grapheme use by source (% of tokens)")
print("    source        " + "".join(f"{g:>6s}" for g in GRAPHEMES))
for s in ("Constitution", "Navarro", "Casasnovas", "Tycho"):
    if totals[s]:
        print(f"    {s:13s} " +
              "".join(f"{profile[s][g] / totals[s] * 100:6.1f}" for g in GRAPHEMES))

report["orthography"] = {
    "types": len(types),
    "normalised_types": len(clusters),
    "duplicate_pct": round((1 - len(clusters) / len(types)) * 100, 2),
    "variant_groups": len(variants),
    "hapax_raw_pct": round(hapax_raw, 2),
    "hapax_normalised_pct": round(hapax_norm, 2),
    "same_word_cosine_mean": round(float(same_word.mean()), 4),
    "same_word_cosine_d": round(float(cohens_d(same_word, control)), 3),
    "same_word_below_baseline": int((same_word < control.mean()).sum()),
    "grapheme_profile": {s: {g: round(profile[s][g] / totals[s] * 100, 2)
                             for g in GRAPHEMES} for s in totals},
}

# ---------------------------------------------------------------- 4. alignment
rule("4. LEXICAL ALIGNMENT — what does the corpus use for key concepts?")

PROBES = ["direito", "liberdade", "justiça", "povo", "estado", "lei", "poder"]
nhe_df = Counter()
for item in data:
    nhe_df.update(set(item["nhe"].lower().split()))
N = len(data)

MIN_SENTENCES = 20

print(f"  Dice coefficient over aligned sentences; probes with fewer than "
      f"{MIN_SENTENCES} are not scored.")
print(f"\n  {'PT':12s} {'n':>4s}  {'Nheengatu':14s} {'cov':>5s}  alternatives")
report["alignment"] = {}
for pt_w in PROBES:
    hits = [i for i in data if pt_w in i["pt"].lower().split()]
    if not hits:
        print(f"  {pt_w:12s}    -  not in corpus")
        continue
    if len(hits) < MIN_SENTENCES:
        print(f"  {pt_w:12s} {len(hits):4d}  too few sentences to score")
        continue
    co = Counter()
    for item in hits:
        co.update(set(item["nhe"].lower().split()))
    candidates = sorted(
        ((2 * k / (len(hits) + nhe_df[w]), w, k)
         for w, k in co.items()
         if k >= 3 and nhe_df[w] >= 3 and HAS_LETTER.search(w)),
        reverse=True)
    if not candidates:
        print(f"  {pt_w:12s} {len(hits):4d}  no candidate above threshold")
        continue
    _, best, k = candidates[0]
    coverage = k / len(hits)
    alts = ", ".join(f"{w} {c / len(hits) * 100:.0f}%" for _, w, c in candidates[1:4])
    flags = ""
    if best == pt_w:
        flags += "  [untranslated]"
    if coverage < 0.25:
        flags += "  [unreliable]"
    if best not in nhe_wv:
        flags += "  [no vector]"
    print(f"  {pt_w:12s} {len(hits):4d}  {best:14s} {coverage * 100:4.0f}%  "
          f"{alts}{flags}")
    report["alignment"][pt_w] = {
        "nheengatu": best, "sentences": len(hits),
        "coverage": round(coverage, 3),
        "untranslated": best == pt_w,
        "reliable": coverage >= 0.25,
        "alternatives": [w for _, w, _ in candidates[1:4]],
    }

# ---------------------------------------------------------------- summary
rule("SUMMARY")
strong = [r for r in scored if r["d"] >= 0.5]
print(f"  space geometry      NHE {nhe_base:.3f} vs random 0.000 — "
      f"strongly anisotropic")
print(f"  morphology          {len(strong)}/{len(scored)} documented morphemes clear "
      f"d>=0.50 (max {max(r['d'] for r in scored):.2f})")
print(f"  orthography         {report['orthography']['duplicate_pct']:.1f}% of types "
      f"are spelling duplicates; same-word d = "
      f"{report['orthography']['same_word_cosine_d']:+.2f}")
print(f"  alignment           {sum(1 for v in report['alignment'].values() if v['coverage'] >= 0.5)}"
      f"/{len(report['alignment'])} probes have a majority translation")

out = RESULTS / "word2vec_analysis.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n  written to {out.relative_to(ROOT)}")
