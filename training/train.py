#!/usr/bin/env python3
"""LoRA fine-tune of facebook/nllb-200-distilled-600M for JusTalk pairs.

Usage:
  .venv/bin/python training/train.py --max-examples 480 --out training/output/lora-cpu
  .venv/bin/python training/train.py --max-examples 5200 --epochs 2 --out training/output/lora-full  # GPU run

CPU reality (4 cores, no GPU): a 480-example proof run takes ~15-30 min.
The full 5,200-example run needs a GPU (T4: <2 h for 1 epoch; see TRAINING.md).
Only LoRA adapter weights are trained and saved — the base model stays frozen.
"""
import argparse
import json
import os
import random
import time

import torch
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer,
                          DataCollatorForSeq2Seq, Trainer, TrainingArguments)

BASE = "facebook/nllb-200-distilled-600M"


def load_rows(path, max_examples, seed=13):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    random.Random(seed).shuffle(rows)
    return rows[:max_examples] if max_examples else rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="training/data/train.jsonl")
    ap.add_argument("--out", default="training/output/lora-cpu")
    ap.add_argument("--max-examples", type=int, default=480)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--batch", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=128)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    print(f"threads={torch.get_num_threads()} device=cpu", flush=True)

    rows = load_rows(args.data, args.max_examples)
    print(f"train rows: {len(rows)}", flush=True)
    from collections import Counter
    print("by direction:", dict(Counter((r['src_lang'], r['tgt_lang']) for r in rows)), flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE, torch_dtype=torch.float32)
    model.config.use_cache = False  # required with gradient checkpointing
    model.gradient_checkpointing_enable()

    lora_cfg = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_r * 2, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], task_type="SEQ_2_SEQ_LM",
    )
    model = get_peft_model(model, lora_cfg)
    # Required for PEFT + gradient checkpointing (else "tensors do not
    # require grad" at backward).
    model.enable_input_require_grads()
    model.print_trainable_parameters()

    def tokenize(batch):
        # NLLB needs per-example src/tgt langs: tokenize row by row.
        srcs, tgts = [], []
        for src_lang, tgt_lang, src, tgt in zip(
                batch["src_lang"], batch["tgt_lang"], batch["src"], batch["tgt"]):
            tok.src_lang = src_lang
            srcs.append(tok(src, truncation=True, max_length=args.max_len)["input_ids"])
            tok.tgt_lang = tgt_lang
            tgts.append(tok(text_target=tgt, truncation=True,
                            max_length=args.max_len)["input_ids"])
        return {"input_ids": srcs, "labels": tgts}

    from datasets import Dataset
    ds = Dataset.from_list(rows)
    ds = ds.map(tokenize, batched=True, batch_size=64,
                remove_columns=ds.column_names, desc="tokenize")
    collator = DataCollatorForSeq2Seq(tok, label_pad_token_id=-100, padding=True)

    targs = TrainingArguments(
        output_dir=args.out,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        logging_steps=10,
        # Checkpoints survive a killed run: every 30 optimizer steps the
        # LoRA adapter is saved, so an interrupted run still leaves a
        # usable adapter behind (eval.py accepts any checkpoint dir).
        save_strategy="steps",
        save_steps=30,
        save_total_limit=3,
        optim="adamw_torch",
        report_to=[],
        dataloader_num_workers=0,
        remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=collator)
    t0 = time.time()
    result = trainer.train()
    print(f"train done in {(time.time() - t0) / 60:.1f} min; loss={result.training_loss:.4f}", flush=True)
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"adapter saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
