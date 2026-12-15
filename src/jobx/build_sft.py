"""Turn the teacher's valid answers on the training pool into an SFT dataset.

This is distillation: a large model (teacher) labels postings, a small model (student)
learns to copy it. The student is trained without the few-shot example, so at inference
it needs a shorter prompt; run it with `--no-few-shot` in the harness.

    python -m jobx.build_sft --pool data/train_pool.jsonl \\
        --teacher runs/preds/teacher-train.jsonl --gold data/gold.jsonl --out data/sft
"""

from __future__ import annotations

import argparse
import json
import random

from jobx.data import read_jsonl, text_hash, write_jsonl
from jobx.prompts import build_messages


def build_examples(pool: list[dict], teacher: list[dict], gold: list[dict]) -> list[dict]:
    """Prompt-completion chat examples. Gold postings never enter training."""
    gold_ids = {g["id"] for g in gold}
    gold_hashes = {text_hash(g["text"]) for g in gold}
    answers = {r["id"]: r["output"] for r in teacher if r.get("output") is not None}
    examples = []
    for item in pool:
        if item["id"] in gold_ids or text_hash(item["text"]) in gold_hashes:
            continue
        out = answers.get(item["id"])
        if out is None:
            continue
        examples.append(
            {
                "id": item["id"],
                "prompt": build_messages(item["text"], few_shot=False),
                "completion": [
                    {"role": "assistant", "content": json.dumps(out, ensure_ascii=False)}
                ],
            }
        )
    return examples


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pool", default="data/train_pool.jsonl")
    p.add_argument("--teacher", default="runs/preds/teacher-train.jsonl")
    p.add_argument("--gold", default="data/gold.jsonl")
    p.add_argument("--out", default="data/sft")
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    ex = build_examples(read_jsonl(args.pool), read_jsonl(args.teacher), read_jsonl(args.gold))
    random.Random(args.seed).shuffle(ex)
    n_val = max(1, int(len(ex) * args.val_frac))
    write_jsonl(f"{args.out}/val.jsonl", ex[:n_val])
    write_jsonl(f"{args.out}/train.jsonl", ex[n_val:])
    print(f"train {len(ex) - n_val}, val {n_val} -> {args.out}/")


if __name__ == "__main__":
    main()
