#!/usr/bin/env python3
"""Translate the Portuguese side of the corpus to Spanish with NLLB-200.

Reads data/processed/corpus_clean.json and writes corpus_clean_es.json
with an added "es" field. Run from the repo root.
"""

import json
import os
import sys

from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
import torch

MODEL_NAME = "facebook/nllb-200-distilled-600M"
SRC_LANG = "por_Latn"   # Portuguese
TGT_LANG = "spa_Latn"   # Spanish
BATCH_SIZE = 16

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IN_PATH = os.path.join(REPO_ROOT, "data", "processed", "corpus_clean.json")
OUT_PATH = os.path.join(REPO_ROOT, "data", "processed", "corpus_clean_es.json")


def main():
    print(f"Loading corpus from {IN_PATH} ...")
    with open(IN_PATH, encoding="utf-8") as f:
        data = json.load(f)
    print(f"  {len(data)} pairs loaded.")

    print(f"Loading model {MODEL_NAME} (first run downloads ~2.4 GB) ...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, src_lang=SRC_LANG)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)
    model.eval()
    tgt_id = tokenizer.convert_tokens_to_ids(TGT_LANG)

    # resume: reload output and skip pairs already done
    if os.path.exists(OUT_PATH):
        with open(OUT_PATH, encoding="utf-8") as f:
            data = json.load(f)
        print("  Resuming from existing output file.")

    pt_texts = [d["pt"] for d in data]
    total = len(pt_texts)

    for start in range(0, total, BATCH_SIZE):
        batch_items = data[start:start + BATCH_SIZE]
        if all(d.get("es") for d in batch_items):
            continue
        batch = [d["pt"] for d in batch_items]
        inputs = tokenizer(batch, return_tensors="pt", padding=True,
                           truncation=True, max_length=256)
        with torch.no_grad():
            generated = model.generate(
                **inputs,
                forced_bos_token_id=tgt_id,
                max_length=256,
                num_beams=4,
            )
        outs = tokenizer.batch_decode(generated, skip_special_tokens=True)
        for item, es in zip(batch_items, outs):
            item["es"] = es

        done = min(start + BATCH_SIZE, total)
        print(f"  {done}/{total} translated", flush=True)
        # save every 20 batches
        if (start // BATCH_SIZE) % 20 == 0:
            with open(OUT_PATH, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    print(f"Done. Wrote {OUT_PATH}")

    # print a few samples
    print("\nSample translations:")
    for d in data[:3]:
        print(f"  PT: {d['pt'][:70]}")
        print(f"  ES: {d['es'][:70]}\n")


if __name__ == "__main__":
    sys.exit(main())
