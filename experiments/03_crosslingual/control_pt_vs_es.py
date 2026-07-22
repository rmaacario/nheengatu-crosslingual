#!/usr/bin/env python3
"""Compare Portuguese and Spanish as the transfer source.

Fine-tunes XLM-R with MNRL twice on the same split (pt->nhe and es->nhe)
and reports retrieval metrics for each. Run from the repo root.
"""

import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW
from transformers import AutoTokenizer, AutoModel

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_PATH = REPO_ROOT / "data" / "processed" / "corpus_clean_es.json"
OUT_PATH = Path(__file__).parent / "results" / "control_pt_vs_es.json"
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "xlm-roberta-base"
SEED = 42
BATCH_SIZE = 16
EPOCHS = 3
LEARNING_RATE = 2e-5
MAX_LENGTH = 128
TEMPERATURE = 20.0

# use MPS if available, else CUDA, else CPU
if torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
elif torch.cuda.is_available():
    DEVICE = torch.device("cuda")
else:
    DEVICE = torch.device("cpu")
print(f"Using device: {DEVICE}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# one split, shared by both sources
set_seed(SEED)
with open(CORPUS_PATH, encoding="utf-8") as f:
    data = json.load(f)
random.shuffle(data)
split_idx = int(0.8 * len(data))
train_data = data[:split_idx]
test_data = data[split_idx:]
print(f"Total pairs: {len(data)} | train: {len(train_data)} | test: {len(test_data)}")


class ParallelDataset(Dataset):
    def __init__(self, pairs, src_key):
        self.pairs = pairs
        self.src_key = src_key

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        return self.pairs[idx][self.src_key], self.pairs[idx]["nhe"]


def make_collate(tokenizer):
    def collate(batch):
        src = [b[0] for b in batch]
        tgt = [b[1] for b in batch]
        src_enc = tokenizer(src, padding=True, truncation=True,
                            max_length=MAX_LENGTH, return_tensors="pt")
        tgt_enc = tokenizer(tgt, padding=True, truncation=True,
                            max_length=MAX_LENGTH, return_tensors="pt")
        return src_enc, tgt_enc
    return collate


def mean_pool(output, attention_mask):
    mask = attention_mask.unsqueeze(-1).float()
    return (output.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1)


def embed_texts(model, tokenizer, texts, batch_size=16):
    model.eval()
    all_embs = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        enc = tokenizer(batch, padding=True, truncation=True,
                        max_length=MAX_LENGTH, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            out = model(**enc)
        embs = mean_pool(out, enc["attention_mask"])
        embs = F.normalize(embs, p=2, dim=1)
        all_embs.append(embs.cpu().numpy())
    return np.vstack(all_embs)


def evaluate(model, tokenizer, src_key):
    src_embs = embed_texts(model, tokenizer, [p[src_key] for p in test_data])
    nhe_embs = embed_texts(model, tokenizer, [p["nhe"] for p in test_data])
    n = len(src_embs)
    p1 = p5 = p10 = 0
    mrr = 0.0
    for i, q in enumerate(src_embs):
        sims = np.dot(nhe_embs, q)
        ranked = np.argsort(-sims)
        rank = int(np.where(ranked == i)[0][0]) + 1
        mrr += 1.0 / rank
        p1 += rank == 1
        p5 += rank <= 5
        p10 += rank <= 10
    return {"P@1": p1 / n, "P@5": p5 / n, "P@10": p10 / n, "MRR": mrr / n, "n": n}


def run_source(src_key):
    """Train a fresh model on src_key and evaluate."""
    print(f"\n{'='*55}\nSOURCE LANGUAGE: {src_key.upper()} -> NHE\n{'='*55}")
    set_seed(SEED)  # same seed for both sources

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(DEVICE)

    g = torch.Generator()
    g.manual_seed(SEED)
    loader = DataLoader(ParallelDataset(train_data, src_key),
                        batch_size=BATCH_SIZE, shuffle=True,
                        collate_fn=make_collate(tokenizer), generator=g)
    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)

    model.train()
    for epoch in range(EPOCHS):
        total = 0.0
        for step, (src_enc, tgt_enc) in enumerate(loader):
            src_enc = {k: v.to(DEVICE) for k, v in src_enc.items()}
            tgt_enc = {k: v.to(DEVICE) for k, v in tgt_enc.items()}
            src_embs = F.normalize(mean_pool(model(**src_enc), src_enc["attention_mask"]), p=2, dim=1)
            tgt_embs = F.normalize(mean_pool(model(**tgt_enc), tgt_enc["attention_mask"]), p=2, dim=1)
            scores = torch.matmul(src_embs, tgt_embs.T) * TEMPERATURE
            labels = torch.arange(len(src_embs), device=DEVICE)
            loss = F.cross_entropy(scores, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item()
            if step % 50 == 0:
                print(f"  epoch {epoch+1} step {step}: loss {loss.item():.4f}")
        print(f"  epoch {epoch+1} avg loss {total/len(loader):.4f}")

    metrics = evaluate(model, tokenizer, src_key)
    print(f"  {src_key.upper()} results: {metrics}")
    return metrics


def main():
    results = {}
    for src_key in ["pt", "es"]:
        results[src_key] = run_source(src_key)

    print(f"\n{'='*55}\nCONTROL COMPARISON (same test set, n={results['pt']['n']})\n{'='*55}")
    print(f"{'metric':<8}{'PT (contact)':>16}{'ES (control)':>16}{'PT-ES':>10}")
    for m in ["P@1", "P@5", "P@10", "MRR"]:
        pt, es = results["pt"][m], results["es"][m]
        print(f"{m:<8}{pt:>16.4f}{es:>16.4f}{pt-es:>+10.4f}")

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nSaved -> {OUT_PATH}")


if __name__ == "__main__":
    main()
