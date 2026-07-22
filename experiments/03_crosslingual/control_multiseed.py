"""Portuguese vs Spanish transfer source, averaged over several seeds.

The 80/20 test split is fixed (seed 42); the training seed varies so we get
mean/std across runs. Run in Colab after uploading corpus_clean_es.json.
"""
import json, random, statistics
import numpy as np, torch, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel

CORPUS_PATH = "corpus_clean_es.json"
MODEL_NAME = "xlm-roberta-base"
SPLIT_SEED = 42               # FIXED split -> same test set every run
TRAIN_SEEDS = [42, 1, 2, 3, 4]  # training randomness varies across these
BATCH, EPOCHS, LR, MAXLEN, TEMP = 16, 3, 2e-5, 128, 20.0
METRICS = ["P@1", "P@5", "P@10", "MRR"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", DEVICE)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)


# ---- fixed split (never changes) ----
seed_all(SPLIT_SEED)
data = json.load(open(CORPUS_PATH, encoding="utf-8"))
random.shuffle(data)
k = int(0.8 * len(data))
train_data, test_data = data[:k], data[k:]
print(f"Total {len(data)} | train {len(train_data)} | test {len(test_data)}")


class DS(Dataset):
    def __init__(self, pairs, key): self.p, self.key = pairs, key
    def __len__(self): return len(self.p)
    def __getitem__(self, i): return self.p[i][self.key], self.p[i]["nhe"]


def collate(tok):
    def f(b):
        s = [x[0] for x in b]; t = [x[1] for x in b]
        return (tok(s, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt"),
                tok(t, padding=True, truncation=True, max_length=MAXLEN, return_tensors="pt"))
    return f


def pool(o, m):
    m = m.unsqueeze(-1).float()
    return (o.last_hidden_state * m).sum(1) / m.sum(1)


def embed(model, tok, texts, bs=32):
    model.eval(); out = []
    for i in range(0, len(texts), bs):
        e = tok(texts[i:i+bs], padding=True, truncation=True,
                max_length=MAXLEN, return_tensors="pt").to(DEVICE)
        with torch.no_grad(): o = model(**e)
        out.append(F.normalize(pool(o, e["attention_mask"]), p=2, dim=1).cpu().numpy())
    return np.vstack(out)


def evaluate(model, tok, key):
    q = embed(model, tok, [p[key] for p in test_data])
    r = embed(model, tok, [p["nhe"] for p in test_data])
    n = len(q); p1 = p5 = p10 = 0; mrr = 0.0
    for i, v in enumerate(q):
        rank = int(np.where(np.argsort(-np.dot(r, v)) == i)[0][0]) + 1
        mrr += 1/rank; p1 += rank == 1; p5 += rank <= 5; p10 += rank <= 10
    return {"P@1": p1/n, "P@5": p5/n, "P@10": p10/n, "MRR": mrr/n}


def train_eval(key, seed):
    seed_all(seed)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)
    g = torch.Generator(); g.manual_seed(seed)
    dl = DataLoader(DS(train_data, key), batch_size=BATCH, shuffle=True,
                    collate_fn=collate(tok), generator=g)
    opt = AdamW(model.parameters(), lr=LR)
    model.train()
    for ep in range(EPOCHS):
        for se, te in dl:
            se = {k: v.to(DEVICE) for k, v in se.items()}
            te = {k: v.to(DEVICE) for k, v in te.items()}
            a = F.normalize(pool(model(**se), se["attention_mask"]), p=2, dim=1)
            b = F.normalize(pool(model(**te), te["attention_mask"]), p=2, dim=1)
            loss = F.cross_entropy(torch.matmul(a, b.T) * TEMP,
                                   torch.arange(len(a), device=DEVICE))
            opt.zero_grad(); loss.backward(); opt.step()
    return evaluate(model, tok, key)


# ---- run all seeds ----
runs = {"pt": [], "es": []}
for seed in TRAIN_SEEDS:
    for key in ["pt", "es"]:
        m = train_eval(key, seed)
        runs[key].append(m)
        print(f"seed {seed} | {key.upper()} -> " +
              " ".join(f"{k}={m[k]:.4f}" for k in METRICS))

# ---- summary ----
def ms(vals):
    return statistics.mean(vals), (statistics.stdev(vals) if len(vals) > 1 else 0.0)

print("\n" + "=" * 70)
print(f"MULTI-SEED CONTROL  (n_seeds={len(TRAIN_SEEDS)}, test set n={len(test_data)})")
print("=" * 70)
print(f"{'metric':<7}{'PT mean±std':>20}{'ES mean±std':>20}{'gap (PT-ES)':>18}")
summary = {}
for k in METRICS:
    pt_vals = [r[k] for r in runs["pt"]]
    es_vals = [r[k] for r in runs["es"]]
    diffs = [p - e for p, e in zip(pt_vals, es_vals)]
    pm, ps = ms(pt_vals); em, es_ = ms(es_vals); dm, ds = ms(diffs)
    wins = sum(1 for d in diffs if d > 0)
    summary[k] = {"pt_mean": pm, "pt_std": ps, "es_mean": em, "es_std": es_,
                  "gap_mean": dm, "gap_std": ds, "pt_wins": wins,
                  "n_seeds": len(TRAIN_SEEDS)}
    print(f"{k:<7}{pm:>10.4f} ±{ps:.4f}{em:>10.4f} ±{es_:.4f}"
          f"{dm:>+10.4f} ±{ds:.4f}   PT wins {wins}/{len(TRAIN_SEEDS)}")

json.dump({"per_seed": runs, "summary": summary, "train_seeds": TRAIN_SEEDS},
          open("control_multiseed_results.json", "w"), indent=2)
print("\nSaved -> control_multiseed_results.json")
