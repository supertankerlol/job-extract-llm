"""QLoRA fine-tuning of the student model on the distilled SFT data.

Fits a 1.5B model on a free 16 GB T4 (Kaggle / Colab). Needs `pip install -e .[train]`.

    python -m jobx.train_qlora --base Qwen/Qwen2.5-1.5B-Instruct --data data/sft \\
        --out runs/lora-qwen1.5b

How it works:
- the base model is loaded in 4-bit NF4 (bitsandbytes) and frozen;
- LoRA adapters of rank r are added to every linear layer and trained in 16-bit;
- the loss is computed on the assistant JSON only, not on the prompt
  (TRL does this by default for prompt-completion datasets);
- only the adapter (tens of MB) is saved; vLLM serves it on top of the base model.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser(description="QLoRA SFT for the extraction student.")
    p.add_argument("--base", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--data", default="data/sft")
    p.add_argument("--out", default="runs/lora-qwen1.5b")
    p.add_argument("--epochs", type=float, default=2.0)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.05)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--no-4bit", action="store_true", help="Plain LoRA in 16-bit instead of QLoRA")
    p.add_argument("--seed", type=int, default=13)
    args = p.parse_args()

    # Heavy imports here so the rest of the package works without torch.
    import torch
    from datasets import load_dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    compute_dtype = torch.bfloat16 if bf16 else torch.float16  # T4 has no bf16

    quant = None
    if not args.no_4bit:
        quant = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=compute_dtype,
        )
    tokenizer = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(
        args.base, quantization_config=quant, dtype=compute_dtype, device_map="auto"
    )

    data = load_dataset(
        "json",
        data_files={"train": f"{args.data}/train.jsonl", "validation": f"{args.data}/val.jsonl"},
    )
    data = data.remove_columns(["id"])

    lora = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    cfg = SFTConfig(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=20,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=True,
        max_length=args.max_length,
        bf16=bf16,
        fp16=not bf16,
        logging_steps=10,
        eval_strategy="steps",
        eval_steps=50,
        save_strategy="epoch",
        save_total_limit=1,
        report_to="none",
        seed=args.seed,
    )
    trainer = SFTTrainer(
        model=model,
        args=cfg,
        train_dataset=data["train"],
        eval_dataset=data["validation"],
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.model.print_trainable_parameters()
    trainer.train()
    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)

    metrics = trainer.evaluate()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    meta = {"base": args.base, "args": vars(args), "final_eval": metrics}
    (Path(args.out) / "train_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
