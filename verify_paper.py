#!/usr/bin/env python3
"""Check every locally verifiable number in the LaTeLL 2026 camera-ready.

    python3 verify_paper.py

Each line states a claim from the paper, the value recomputed from the data,
and a verdict. Claims that cannot be checked without downloading pretrained
models are listed at the end rather than silently omitted.

Requires the project venv: gensim, fasttext, numpy, scipy, rank-bm25.
Run `make exp-word2vec` and `make exp-fasttext` first so the models exist.
"""
import json
import math
import random
import re
import sys
import unicodedata as ud
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "data/processed/corpus_clean.json"
W2V = ROOT / "experiments/01_word2vec/results"
FT = ROOT / "experiments/02_fasttext/results"
SEED_DICT = ROOT / "experiments/03_crosslingual/results/seed_dict_clean.json"
SEED = 42

results = []
UNCHECKABLE = []


def check(section, claim, paper, got, ok):
    results.append((section, claim, paper, got, ok))


def near(a, b, tol):
    return abs(a - b) <= tol


def banner(t):
    print(f"\n{t}\n{'-' * 74}")


def source_name(s):
    if s == "constitution":
        return "Constitution"
    if s.startswith("NAVARRO"):
        return "Navarro"
    if s.startswith("CASASNOVAS"):
        return "Casasnovas"
    return "Tycho"


if not CORPUS.exists():
    sys.exit(f"corpus not found: {CORPUS}")
data = json.loads(CORPUS.read_text(encoding="utf-8"))

# ------------------------------------------------------------------ corpus
banner("CORPUS  (section 3, Table 1)")
check("Corpus", "4,997 sentence pairs", 4997, len(data), len(data) == 4997)
check("Corpus", "31 pairs removed by filtering", 31, 5028 - len(data), 5028 - len(data) == 31)

src = Counter(source_name(p["source"]) for p in data)
for name, n in (("Constitution", 2020), ("Navarro", 2139), ("Casasnovas", 241)):
    check("Corpus", f"{name} pairs", n, src[name], src[name] == n)
check("Corpus", "Tycho pairs", 597, src["Tycho"], src["Tycho"] == 597)

for field, lang, tok, typ, hap, ttr in (
    ("pt", "PT", 66990, 6653, 45.5, 9.9),
    ("nhe", "NHE", 59334, 8149, 60.6, 13.7),
):
    toks = [w.lower() for p in data for w in p[field].split()]
    c = Counter(toks)
    h = sum(1 for v in c.values() if v == 1) / len(c) * 100
    t = len(c) / len(toks) * 100
    check("Corpus", f"{lang} tokens", tok, len(toks), len(toks) == tok)
    check("Corpus", f"{lang} types", typ, len(c), len(c) == typ)
    check("Corpus", f"{lang} hapax rate", f"{hap}%", f"{h:.1f}%", near(h, hap, 0.05))
    check("Corpus", f"{lang} type/token ratio", f"{ttr}%", f"{t:.1f}%", near(t, ttr, 0.05))

# --------------------------------------------------------- contact counts
banner("CONTACT PHENOMENA  (section 3)")
nhe = Counter(w.lower() for p in data for w in p["nhe"].split())
check("Contact", "adversative 'ma'", 61, nhe["ma"], nhe["ma"] == 61)
aik = nhe["aikué"] + nhe["aikwé"]
check("Contact", "existential aikué/aikwé", 153, aik, aik == 153)
pud = sum(v for k, v in nhe.items() if "puderi" in k) + nhe["pudri"] + nhe["pudei"]
check("Contact", "pudéri family", 408, pud, pud == 408)
dep = nhe["deputadu-ita"] + nhe["deputadu-itá"]
check("Contact", "deputadu-itá (Figure 1)", 38, dep, dep == 38)

# sú + Verb: PT periphrastic ir + infinitive aligned with a form of sú
GO_PT = re.compile(
    r"\b(vou|vais|vai|vamos|vão|ia|iam|irei|irá|irão|iremos|iria|iriam)"
    r"\s+(?:[a-zà-ÿ]+\s+)?[a-zà-ÿ]+(ar|er|ir)\b", re.I)
GO_NHE = re.compile(r"\b(a|u|ya|pe|ta|ia|i)?s[úu]\b", re.I)
go = sum(1 for p in data if GO_PT.search(p["pt"]) and GO_NHE.search(p["nhe"]))
check("Contact", "sú + Verb pairs (31-38 by rule)", 35, go, 31 <= go <= 38)

# ------------------------------------------------------------------ exp 1
banner("EXPERIMENT 1: Word2Vec  (min_count=3, 100d, window 10, seed 42)")
from gensim.models import Word2Vec

sents = [[w.lower() for w in p["nhe"].split()] for p in data]
w2v = Word2Vec(sents, vector_size=100, window=10, min_count=3,
               epochs=10, workers=1, seed=SEED)
V = len(w2v.wv)
check("Exp1", "Nheengatu types retained", 2108, V, V == 2108)
check("Exp1", "share of 8,149 types", "25.9%", f"{V / 8149 * 100:.1f}%",
      near(V / 8149 * 100, 25.9, 0.05))

geo = {}
for lang, s in (("PT", [[w.lower() for w in p["pt"].split()] for p in data]),
                ("NHE", sents)):
    m = Word2Vec(s, vector_size=100, window=10, min_count=3,
                 epochs=10, workers=1, seed=SEED)
    M = np.asarray(m.wv.vectors, dtype=np.float64)
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    S = M @ M.T
    iu = np.triu_indices(len(M), 1)
    geo[lang] = float(S[iu].mean())
    del M, S
check("Exp1", "NHE mean pairwise cosine", 0.81, round(geo["NHE"], 2),
      near(geo["NHE"], 0.81, 0.005))
check("Exp1", "PT mean pairwise cosine", 0.89, round(geo["PT"], 2),
      near(geo["PT"], 0.89, 0.005))
rng = np.random.default_rng(SEED)
R = rng.normal(size=(2000, 100))
R /= np.linalg.norm(R, axis=1, keepdims=True)
S = R @ R.T
iu = np.triu_indices(len(R), 1)
check("Exp1", "random-vector baseline", 0.00, round(float(S[iu].mean()), 2),
      near(float(S[iu].mean()), 0.0, 0.005))

# ------------------------------------------------------------------ exp 2
banner("EXPERIMENT 2: fastText  (minn=3, maxn=6, min_count=1, thread=1)")
if not (FT / "model_clean.nhe.bin").exists():
    print("  models missing -- run `make exp-fasttext` first")
    UNCHECKABLE.append("Experiment 2 entirely (fastText models not built)")
else:
    import fasttext
    sys.path.insert(0, str(ROOT / "experiments"))
    from nheengatu_morphemes import MORPHEMES, pairs_for

    fnhe = fasttext.load_model(str(FT / "model_clean.nhe.bin"))
    fpt = fasttext.load_model(str(FT / "model_clean.pt.bin"))
    vocab = set(fnhe.words)

    def offsets(pl):
        O = np.array([fnhe.get_word_vector(w) - fnhe.get_word_vector(r) for r, w in pl])
        return O / np.linalg.norm(O, axis=1, keepdims=True)

    allp = {m[0]: pairs_for(m, vocab) for m in MORPHEMES}
    scored = {k: v for k, v in allp.items() if len(v) >= 8}
    off = {k: offsets(v) for k, v in scored.items()}
    coh = {}
    r2 = np.random.default_rng(SEED)
    for name, O in off.items():
        iu = np.triu_indices(len(O), 1)
        within = (O @ O.T)[iu]
        other = np.vstack([P for k, P in off.items() if k != name])
        i = r2.integers(0, len(other), 20000)
        j = r2.integers(0, len(O), 20000)
        between = np.einsum("ij,ij->i", other[i], O[j])
        coh[name] = (within.mean() - between.mean()) / math.sqrt(
            (within.var() + between.var()) / 2)

    n_coh = sum(1 for d in coh.values() if d >= 0.50)
    check("Exp2", "morphemes with coherent offsets", "5 of 8",
          f"{n_coh} of {len(coh)}", n_coh == 5 and len(coh) == 8)
    check("Exp2", "plural itá effect size", 2.10, round(coh["itá"], 2),
          near(coh["itá"], 2.10, 0.05))
    check("Exp2", "3pl ta- effect size", 2.37, round(coh["ta-"], 2),
          near(coh["ta-"], 2.37, 0.01))
    check("Exp2", "istadu/istaduita both in vocab", True,
          "istadu" in vocab and "istaduita" in vocab,
          "istadu" in vocab and "istaduita" in vocab)
    check("Exp2", "prupusta/prupustaita both in vocab", True,
          "prupusta" in vocab and "prupustaita" in vocab,
          "prupusta" in vocab and "prupustaita" in vocab)

    random.seed(SEED)
    sh = data[:]
    random.shuffle(sh)
    test = sh[int(0.8 * len(sh)):]

    def sent_vec(model, s):
        ws = [w for w in s.split() if w]
        if not ws:
            return np.zeros(model.get_dimension())
        v = np.mean([model.get_word_vector(w) for w in ws], axis=0)
        n = np.linalg.norm(v)
        return v / n if n else v

    Q = np.array([sent_vec(fpt, p["pt"]) for p in test])
    Rr = np.array([sent_vec(fnhe, p["nhe"]) for p in test])
    S = Q @ Rr.T
    ranks = (S > np.diag(S)[:, None]).sum(1) + 1
    check("Exp2", "fastText P@1", 0.000, round(float((ranks == 1).mean()), 3),
          (ranks == 1).mean() < 0.0005)
    check("Exp2", "fastText P@5", 0.006, round(float((ranks <= 5).mean()), 3),
          near((ranks <= 5).mean(), 0.006, 0.0005))
    check("Exp2", "fastText P@10", 0.013, round(float((ranks <= 10).mean()), 3),
          near((ranks <= 10).mean(), 0.013, 0.0005))
    check("Exp2", "fastText MRR", 0.009, round(float((1 / ranks).mean()), 3),
          near((1 / ranks).mean(), 0.009, 0.0005))

    # -------------------------------------------------------------- exp 3
    banner("EXPERIMENT 3: Orthogonal Procrustes")
    print("  Note: the paper fits Portuguese Common Crawl vectors. This uses the")
    print("  from-scratch Portuguese model, so figures are close but not identical.")
    seed_map = json.loads(SEED_DICT.read_text(encoding="utf-8"))
    check("Exp3", "seed dictionary size", 1237, len(seed_map), len(seed_map) == 1237)

    nv = [w for w in fnhe.words if w != "</s>"]
    M = np.array([fnhe.get_word_vector(w) for w in nv], dtype=np.float64)
    keep = np.linalg.norm(M, axis=1) > 1e-8
    nv = [w for w, k in zip(nv, keep) if k]
    M = M[keep]
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    check("Exp3", "random baseline 1/9,048", 9048, len(nv) + 1,
          abs(len(nv) + 1 - 9048) <= 1)
    idx = {w: i for i, w in enumerate(nv)}
    ps = [(a, b) for a, b in seed_map.items() if b in idx
          and np.linalg.norm(fpt.get_word_vector(a)) > 1e-8]

    def emb(p):
        X = np.array([fpt.get_word_vector(a) for a, _ in p], dtype=np.float64)
        Y = np.array([fnhe.get_word_vector(b) for _, b in p], dtype=np.float64)
        X /= np.linalg.norm(X, axis=1, keepdims=True)
        Y /= np.linalg.norm(Y, axis=1, keepdims=True)
        return X, Y

    r3 = np.random.default_rng(SEED)
    o = r3.permutation(len(ps))
    tr = [ps[i] for i in o[:int(0.8 * len(ps))]]
    te = [ps[i] for i in o[int(0.8 * len(ps)):]]
    X, Y = emb(tr)
    U, _, Vt = np.linalg.svd(X.T @ Y)
    W = U @ Vt
    Xt, _ = emb(te)
    P = Xt @ W
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    Sm = P @ M.T
    rk = np.array([int((Sm[k] > Sm[k, idx[b]]).sum()) + 1
                   for k, (a, b) in enumerate(te)])
    p1 = float((rk == 1).mean())
    check("Exp3", "held-out P@1 (paper 0.012)", 0.012, round(p1, 3),
          near(p1, 0.012, 0.006))
    check("Exp3", "alignment fails (P@1 < 0.05)", "< 0.05", round(p1, 3), p1 < 0.05)

# ------------------------------------------------------------------ exp 4
banner("EXPERIMENT 4: baselines  (Table 2)")
random.seed(SEED)
sh = data[:]
random.shuffle(sh)
test = sh[int(0.8 * len(sh)):]
n = len(test)
check("Exp4", "test set size", 1000, n, n == 1000)
H = sum(1 / k for k in range(1, n + 1))
for lab, got, exp in (("Random P@1", 1 / n, 0.001), ("Random P@5", 5 / n, 0.005),
                      ("Random P@10", 10 / n, 0.010), ("Random MRR", H / n, 0.007)):
    check("Exp4", lab, exp, round(got, 4), near(got, exp, 0.0005))

from rank_bm25 import BM25Okapi

def ngrams(t, k=3):
    t = t.lower()
    return [t[i:i + k] for i in range(len(t) - k + 1)]

bm = BM25Okapi([ngrams(p["nhe"]) for p in test])
rk = []
for i, p in enumerate(test):
    order = np.argsort(bm.get_scores(ngrams(p["pt"])))[::-1]
    rk.append(int(np.where(order == i)[0][0]) + 1)
rk = np.array(rk)
for lab, got, exp in (("BM25 P@1", (rk == 1).mean(), 0.104),
                      ("BM25 P@5", (rk <= 5).mean(), 0.218),
                      ("BM25 P@10", (rk <= 10).mean(), 0.278),
                      ("BM25 MRR", (1 / rk).mean(), 0.165)):
    check("Exp4", lab, exp, round(float(got), 3), near(got, exp, 0.001))

# ----------------------------------------------------------------- domain
banner("DOMAIN ANALYSIS  (Table 4)")
g = defaultdict(list)
for i, p in enumerate(test):
    g[source_name(p["source"])].append(i)
for name, cnt in (("Tycho", 124), ("Constitution", 401),
                  ("Navarro", 440), ("Casasnovas", 35)):
    check("Domain", f"{name} test pairs", cnt, len(g[name]), len(g[name]) == cnt)
dom = [(124, 0.387), (401, 0.252), (440, 0.218), (35, 0.057)]
wavg = sum(k * v for k, v in dom) / sum(k for k, _ in dom)
check("Domain", "weighted average = XLM-R P@1", 0.247, round(wavg, 3),
      near(wavg, 0.247, 0.001))

# ----------------------------------------------------------------- report
UNCHECKABLE += [
    "XLM-R zero-shot row (0.011/0.042/0.062/0.034) -- needs the pretrained model",
    "MiniLM zero-shot row (0.036/0.085/0.116/0.066) -- needs the pretrained model",
    "LaBSE zero-shot row (0.145/0.277/0.346/0.215) -- needs the pretrained model",
    "XLM-R fine-tuned row (0.247/0.504/0.621/0.371) -- needs the fine-tuned checkpoint",
    "the 5-seed control table (0.281 +/- 0.012 etc.) -- needs 10 fine-tuning runs",
    "the 799-query no-loanword ablation (0.233 vs BM25 0.080)",
    "the existential rank table -- needs the fine-tuned model",
    "Experiment 3's 'all 1,237 pairs' figure (0.039) -- paper used Common Crawl vectors",
]

w1 = max(len(c) for _, c, _, _, _ in results)
w2 = max(len(str(p)) for _, _, p, _, _ in results)
print("\n" + "=" * 74)
print("RESULTS")
print("=" * 74)
cur = None
for sec, claim, paper, got, ok in results:
    if sec != cur:
        print(f"\n{sec}")
        cur = sec
    print(f"  {'ok  ' if ok else 'FAIL'} {claim:{w1}}  paper {str(paper):>{w2}}  got {got}")

bad = [r for r in results if not r[4]]
print(f"\n{len(results) - len(bad)}/{len(results)} checks pass")
for sec, claim, paper, got, _ in bad:
    print(f"  FAIL  {sec} / {claim}: paper {paper}, computed {got}")

print(f"\nNOT CHECKED HERE ({len(UNCHECKABLE)} claims):")
for u in UNCHECKABLE:
    print(f"  - {u}")
print("\nThose require ~2 GB of pretrained models or GPU fine-tuning runs.")
sys.exit(1 if bad else 0)
