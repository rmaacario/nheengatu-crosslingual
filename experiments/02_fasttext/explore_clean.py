#!/usr/bin/env python3
"""fastText analysis: Portuguese / Nheengatu.

fastText builds a word vector by summing its character n-grams, so any two
strings that overlap are close before any learning happens. Every similarity
below is therefore reported against a control that holds character overlap
fixed.
"""
import json
import re
import unicodedata as ud
from collections import Counter, defaultdict
from pathlib import Path

import fasttext
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent.parent
CORPUS = ROOT / "data/processed/corpus_clean.json"
SEED_DICT = ROOT / "experiments/03_crosslingual/results/seed_dict_clean.json"
INVENTORY = ROOT / "scripts/corpus_loanwords_final.tsv"

SEED = 42
NGRAM = 3
rng = np.random.default_rng(SEED)
np.seterr(all="ignore")

report = {}
pt = fasttext.load_model(str(BASE / "results/model_clean.pt.bin"))
nhe = fasttext.load_model(str(BASE / "results/model_clean.nhe.bin"))
data = json.loads(CORPUS.read_text(encoding="utf-8"))


def rule(title):
    print(f"\n{title}")
    print("-" * 72)


def cos(model, a, b):
    u, v = model.get_word_vector(a), model.get_word_vector(b)
    return float(u @ v / (np.linalg.norm(u) * np.linalg.norm(v)))


def trigrams(w):
    w = f"<{w}>"
    return {w[i:i + NGRAM] for i in range(len(w) - NGRAM + 1)}


def jaccard(a, b):
    ta, tb = trigrams(a), trigrams(b)
    return len(ta & tb) / len(ta | tb) if ta | tb else 0.0


def cohens_d(a, b):
    return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)


# Cruz's adaptation rules, as implemented in scripts/find_loanword_candidates.py
def fold(w):
    w = "".join(c for c in ud.normalize("NFD", w.lower()) if not ud.combining(c))
    w = w.replace("lh", "y").replace("nh", "n").replace("ch", "x")
    w = re.sub(r"qu", "k", w)
    w = re.sub(r"c([ei])", r"s\1", w)
    w = w.replace("ç", "s").replace("c", "k")
    w = w.replace("x", "s").replace("z", "s")
    w = re.sub(r"s+", "s", w)
    w = w.replace("l", "r").replace("v", "b")
    w = w.replace("w", "u").replace("y", "i")
    w = w.replace("o", "u").replace("e", "i")
    w = re.sub(r"(.)\1+", r"\1", w)
    return re.sub(r"[^a-z]", "", w)


print("=" * 72)
print("FASTTEXT — Portuguese / Nheengatu")
print("=" * 72)
print(f"corpus     {CORPUS.name}  ({len(data)} sentence pairs)")
print(f"vocabulary PT {len(pt.words)}   NHE {len(nhe.words)}   "
      f"(skipgram, dim 300, minn 3, maxn 6, min_count 1, thread 1)")

# ------------------------------------------------------------- 1. geometry
rule("1. SPACE GEOMETRY")

geometry = {}
for label, model in (("PT", pt), ("NHE", nhe)):
    words = [w for w in model.words if w != "</s>"]
    M = np.array([model.get_word_vector(w) for w in words], dtype=np.float64)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    S = M @ M.T
    iu = np.triu_indices(len(M), 1)
    geometry[label] = (float(S[iu].mean()), float(S[iu].std()))
    print(f"  {label:4s} n={len(M):5d}  mean pairwise cosine {S[iu].mean():.3f} "
          f"(SD {S[iu].std():.3f})")
    del M, S

nhe_base = geometry["NHE"][0]
print(f"\n  Word2Vec on the same corpus gives 0.808 for Nheengatu.")
print(f"  Baseline for everything below: {nhe_base:.3f}")
report["geometry"] = {k: {"mean": round(v[0], 4), "sd": round(v[1], 4)}
                      for k, v in geometry.items()}

# -------------------------------------------- 2. is it just string overlap?
rule("2. MORPHOLOGY — the same inventory as Experiment 1, overlap-controlled")

import sys
sys.path.insert(0, str(ROOT / "experiments"))
from nheengatu_morphemes import MORPHEMES, pairs_for

vocab = [w for w in nhe.words if w != "</s>" and len(w) > 3]
vset = set(nhe.words)

# Controls matched on trigram Jaccard: same character overlap, no morphological
# relation, and neither string a prefix of the other.
buckets = defaultdict(list)
for _ in range(300000):
    a, b = rng.integers(0, len(vocab), 2)
    if a == b:
        continue
    wa, wb = vocab[a], vocab[b]
    if wb.startswith(wa) or wa.startswith(wb) or wb.endswith(wa) or wa.endswith(wb):
        continue
    buckets[round(jaccard(wa, wb), 2)].append((wa, wb))


def matched_control(pair_list):
    out, missed = [], 0
    for r, w in pair_list:
        j = round(jaccard(r, w), 2)
        pool = []
        for delta in (0.0, 0.01, -0.01, 0.02, -0.02, 0.03, -0.03):
            pool = buckets.get(round(j + delta, 2), [])
            if pool:
                break
        if not pool:
            missed += 1
            continue
        out.append(pool[rng.integers(0, len(pool))])
    return out, missed


print(f"  Word2Vec has no subword access, so Experiment 1 measured distributional")
print(f"  convergence. Here a root and its derivative share n-grams and are close")
print(f"  by construction, so each morpheme is compared against pairs matched on")
print(f"  trigram Jaccard. d > 0 means the morpheme adds something beyond overlap.")
print(f"\n  {'morpheme':9s} {'src':4s} {'n':>4s} {'cos':>6s} {'ctrl':>6s} "
      f"{'ovlp':>5s} {'d':>6s}  gloss")

morph_rows = []
all_pairs = {}
for m in MORPHEMES:
    name, kind, forms, gloss, src, contested = m
    pl = sorted(pairs_for(m, vset))
    all_pairs[name] = pl
    if len(pl) < 5:
        print(f"  {name:9s} {src:4s} {len(pl):4d}   too few pairs to score")
        morph_rows.append({"morpheme": name, "source": src, "gloss": gloss,
                           "n": len(pl), "scored": False, "contested": contested})
        continue
    ctl, missed = matched_control(pl)
    a = np.array([cos(nhe, r, w) for r, w in pl])
    b = np.array([cos(nhe, x, y) for x, y in ctl])
    ov = float(np.mean([jaccard(r, w) for r, w in pl]))
    dd = cohens_d(a, b)
    flag = "*" if contested else " "
    print(f"  {name:8s}{flag} {src:4s} {len(pl):4d} {a.mean():6.3f} {b.mean():6.3f} "
          f"{ov:5.2f} {dd:6.2f}  {gloss}")
    morph_rows.append({
        "morpheme": name, "source": src, "gloss": gloss, "n": len(pl),
        "scored": True, "contested": contested,
        "cosine": round(float(a.mean()), 4),
        "control_cosine": round(float(b.mean()), 4),
        "overlap": round(ov, 4), "cohens_d": round(float(dd), 3),
        "unmatched": missed,
    })

scored_m = [r for r in morph_rows if r.get("scored")]
pos = [r for r in scored_m if r["cohens_d"] > 0]
print(f"\n  {len(pos)}/{len(scored_m)} morphemes exceed their overlap-matched control.")
print(f"  * = analysed as a particle by Cruz, as a suffix by Ávila.")

# Overlap-matched controls are two independent words, whereas a root sits
# *inside* its derivative, so length asymmetry confounds the comparison above.
# This control holds the root and the affix length fixed and varies only the
# affix's identity: a documented morpheme against a nonce string. fastText can
# vector nonce forms, since it composes them from character n-grams.
rule("2b. REAL MORPHEME vs NONCE AFFIX OF THE SAME LENGTH")

ALPHABET = "aeiouãẽĩõũáéíóúbdgkmnprstwy"
N_NONCE = 20
print(f"  {'morpheme':9s} {'n':>4s} {'real':>6s} {'nonce':>6s} {'diff':>7s} {'d':>6s}")
nonce_rows = []
for m in MORPHEMES:
    name, kind, forms, gloss, src, contested = m
    pl = all_pairs[name]
    if len(pl) < 5:
        continue
    form = sorted(forms, key=len)[0].strip("-")
    real, nonce = [], []
    for r, w in pl:
        real.append(cos(nhe, r, w))
        for _ in range(N_NONCE):
            fake = "".join(ALPHABET[i] for i in rng.integers(0, len(ALPHABET), len(form)))
            if fake == form:
                continue
            cand = (fake + r) if kind == "prefix" else (r + fake)
            nonce.append(cos(nhe, r, cand))
    a, b = np.array(real), np.array(nonce)
    dd = cohens_d(a, b)
    print(f"  {name:9s} {len(pl):4d} {a.mean():6.3f} {b.mean():6.3f} "
          f"{a.mean() - b.mean():+7.3f} {dd:6.2f}")
    nonce_rows.append({"morpheme": name, "n": len(pl),
                       "real": round(float(a.mean()), 4),
                       "nonce": round(float(b.mean()), 4),
                       "cohens_d": round(float(dd), 3)})

better = [r for r in nonce_rows if r["cohens_d"] > 0.2]
print(f"\n  {len(better)}/{len(nonce_rows)} documented morphemes beat a nonce affix "
      f"of equal length by d > 0.2.")
print(f"  Both controls above are confounded: overlap-matched pairs are two")
print(f"  independent words rather than a containment pair, and nonce forms are")
print(f"  out-of-vocabulary, so they carry no learned vector of their own. Their")
print(f"  shared direction is consistent with real morphemes having learned")
print(f"  content that pulls the derived form off the root, but neither isolates it.")

# Offset coherence avoids both confounds: it uses only real in-vocabulary pairs
# and asks whether derived-minus-root points a consistent way. If a morpheme is
# represented, its offsets cluster; the baseline is offsets from other morphemes.
rule("2c. OFFSET COHERENCE — is the morpheme a consistent direction?")


def offsets(pair_list):
    out = []
    for r, w in pair_list:
        d = nhe.get_word_vector(w) - nhe.get_word_vector(r)
        n = np.linalg.norm(d)
        if n:
            out.append(d / n)
    return np.array(out)


off = {name: offsets(all_pairs[name]) for name, *_ in
       [(m[0],) for m in MORPHEMES] if len(all_pairs[name]) >= 5}

print(f"  {'morpheme':9s} {'n':>4s} {'within':>7s} {'between':>8s} {'d':>6s}")
coh_rows = []
for name, O in off.items():
    iu = np.triu_indices(len(O), 1)
    within = (O @ O.T)[iu]
    other = np.vstack([P for k, P in off.items() if k != name])
    idx = rng.integers(0, len(other), min(len(within), 20000))
    jdx = rng.integers(0, len(O), min(len(within), 20000))
    between = np.einsum("ij,ij->i", other[idx], O[jdx])
    dd = cohens_d(within, between)
    print(f"  {name:9s} {len(O):4d} {within.mean():7.3f} {between.mean():8.3f} "
          f"{dd:6.2f}")
    coh_rows.append({"morpheme": name, "n": len(O),
                     "within": round(float(within.mean()), 4),
                     "between": round(float(between.mean()), 4),
                     "cohens_d": round(float(dd), 3)})

coherent = [r for r in coh_rows if r["cohens_d"] >= 0.5]
print(f"\n  {len(coherent)}/{len(coh_rows)} morphemes form a coherent direction "
      f"(d >= 0.50) distinct from other morphemes' offsets.")

report["morphology"] = {"morphemes": morph_rows, "nonce_control": nonce_rows,
                        "offset_coherence": coh_rows,
                        "sources": ["Cruz 2011", "Ávila 2021"]}

plural_pairs = all_pairs["itá"]
morph = np.array([cos(nhe, r, w) for r, w in plural_pairs])

# ------------------------------------------------------------- 3. plurals
rule("3. THE PLURAL IN DETAIL — what the paper reports")

paper_rule = sorted((w[:-3], w) for w in vset
                    if w.endswith("ita") and len(w) > 4
                    and len(w[:-3]) > 2 and w[:-3] in vset)
paper_cos = np.array([cos(nhe, r, w) for r, w in paper_rule])
print(f"  paper's rule  endswith('ita'), strip 3 chars : {len(paper_rule)} pairs")
print(f"  all four surface forms, hyphen roots dropped : {len(plural_pairs)} pairs")
print(f"\n  Figures below use the paper's rule, for comparability.")
morph = paper_cos
plural_pairs = paper_rule
print(f"\n  cosine  min {morph.min():.3f} | 25% {np.percentile(morph, 25):.3f} | "
      f"median {np.median(morph):.3f} | 75% {np.percentile(morph, 75):.3f} | "
      f"max {morph.max():.3f}")
print(f"  {int(((morph >= 0.88) & (morph <= 0.93)).sum())}/{len(morph)} pairs fall "
      f"in 0.88-0.93; {int((morph < 0.88).sum())} fall below it")

seed_map = json.loads(SEED_DICT.read_text(encoding="utf-8"))
seed_folded = {fold(v) for v in seed_map.values()}
pt_corpus = {w for p in data for w in re.findall(r"[a-zà-ÿ]+", p["pt"].lower())}
pt_folded = {}
for w in pt_corpus:
    pt_folded.setdefault(fold(w), w)

NAMES = {"antônio", "barcelos", "barra", "catarina", "gabriel", "joana", "josé",
         "joão", "lúcia", "madalena", "maria", "miguel", "pedro", "piriripi", "tefé"}
ROMAN = re.compile(r"^[ivxlcdm]+$")
inventory = {r["nheengatu"].lower()
             for r in __import__("csv").DictReader(
                 INVENTORY.open(encoding="utf-8"), delimiter="\t")
             if r["nheengatu"].lower() not in NAMES
             and not ROMAN.match(r["nheengatu"].lower())}

criteria = [
    ("validated inventory", lambda r: r.lower() in inventory),
    ("seed dictionary (literal)", lambda r: r.lower() in
     {v.lower() for v in seed_map.values()}),
    ("phonological fold vs seed", lambda r: fold(r) in seed_folded),
    ("phonological fold vs PT corpus", lambda r: fold(r) in pt_folded),
]
print(f"\n  borrowed roots, by criterion:")
sets = {}
for label, fn in criteria:
    hits = {r.lower() for r, _ in plural_pairs if fn(r)}
    sets[label] = hits
    print(f"    {len(hits):3d}/{len(plural_pairs)} = {len(hits) / len(plural_pairs) * 100:3.0f}%   {label}")
union = set().union(*sets.values())
inter = set.intersection(*sets.values())
print(f"    {len(union):3d}/{len(plural_pairs)} = {len(union) / len(plural_pairs) * 100:3.0f}%   union")
print(f"    {len(inter):3d}/{len(plural_pairs)} = {len(inter) / len(plural_pairs) * 100:3.0f}%   all criteria agree")
print(f"\n  The fold criteria over-count (native amũ folds onto PT 'amo'); the")
print(f"  inventory under-counts. The share is a minority under every criterion.")

ordered = sorted(zip(morph, [r for r, _ in plural_pairs],
                     [w for _, w in plural_pairs]), reverse=True)
print(f"\n  10 highest                              10 lowest")
for (ch, rh, wh), (cl, rl, wl) in zip(ordered[:10], ordered[-10:]):
    mark_h = "*" if rh.lower() in union else " "
    mark_l = "*" if rl.lower() in union else " "
    print(f"  {mark_h}{rh:14s}->{wh:18s}{ch:.3f}   {mark_l}{rl:14s}->{wl:18s}{cl:.3f}")
print(f"  (* = borrowed root under at least one criterion)")

report["plurals"] = {
    "pairs": len(plural_pairs),
    "cosine_min": round(float(morph.min()), 4),
    "cosine_median": round(float(np.median(morph)), 4),
    "cosine_max": round(float(morph.max()), 4),
    "in_paper_band_0.88_0.93": int(((morph >= 0.88) & (morph <= 0.93)).sum()),
    "below_paper_band": int((morph < 0.88).sum()),
    "borrowed": {k: len(v) for k, v in sets.items()},
    "borrowed_union": len(union),
    "borrowed_all_agree": len(inter),
}

# --------------------------------------------------- 4. sentence retrieval
rule("4. DOES SUBWORD SIMILARITY REACH THE SENTENCE LEVEL?")

import random
random.seed(SEED)
shuffled = data[:]
random.shuffle(shuffled)
test = shuffled[int(0.8 * len(shuffled)):]


def sent_vec(model, s):
    ws = [w for w in s.split() if w]
    if not ws:
        return np.zeros(model.get_dimension())
    v = np.mean([model.get_word_vector(w) for w in ws], axis=0)
    n = np.linalg.norm(v)
    return v / n if n else v


Q = np.array([sent_vec(pt, p["pt"]) for p in test])
R = np.array([sent_vec(nhe, p["nhe"]) for p in test])
S = Q @ R.T
ranks = (S > np.diag(S)[:, None]).sum(1) + 1
n = len(test)
H = sum(1 / k for k in range(1, n + 1))
print(f"  test set {n} pairs, mean-pooled fastText vectors")
print(f"    P@1 {(ranks == 1).mean():.3f}   P@5 {(ranks <= 5).mean():.3f}   "
      f"P@10 {(ranks <= 10).mean():.3f}   MRR {(1 / ranks).mean():.3f}")
print(f"  random expectation")
print(f"    P@1 {1 / n:.3f}   P@5 {5 / n:.3f}   P@10 {10 / n:.3f}   MRR {H / n:.3f}")

report["retrieval"] = {
    "n": n,
    "p_at_1": round(float((ranks == 1).mean()), 4),
    "p_at_5": round(float((ranks <= 5).mean()), 4),
    "p_at_10": round(float((ranks <= 10).mean()), 4),
    "mrr": round(float((1 / ranks).mean()), 4),
    "random_mrr": round(H / n, 4),
}

# ------------------------------------------------------------- summary
rule("SUMMARY")
best = max(coh_rows, key=lambda r: r["cohens_d"])
print(f"  geometry          NHE {nhe_base:.3f} (Word2Vec on same corpus: 0.808)")
print(f"  raw cosine        not evidence: {len(pos)}/{len(scored_m)} morphemes beat an")
print(f"                    overlap-matched control, {len(better)}/{len(nonce_rows)} beat a nonce affix")
print(f"  offset coherence  {len(coherent)}/{len(coh_rows)} morphemes are a consistent")
print(f"                    direction; strongest {best['morpheme']} d={best['cohens_d']:.2f}")
print(f"  plural cosines    {morph.min():.3f}-{morph.max():.3f}, median "
      f"{np.median(morph):.3f} over {len(plural_pairs)} pairs")
print(f"  borrowed roots    {len(inter)}-{len(union)} of {len(plural_pairs)} "
      f"({len(inter) / len(plural_pairs) * 100:.0f}-{len(union) / len(plural_pairs) * 100:.0f}%)")
print(f"  retrieval         P@1 {(ranks == 1).mean():.3f} vs random {1 / n:.3f}")

out = BASE / "results/fasttext_analysis.json"
out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
print(f"\n  written to {out.relative_to(ROOT)}")
