#!/usr/bin/env python3
"""Evaluate base vs LoRA-adapted NLLB on held-out data.

Usage:
  # base only (Flores devtest, 100/direction)
  .venv/bin/python training/eval.py --eval-file training/data/eval_flores.jsonl --out results/eval-base.json
  # base vs adapter, same file
  .venv/bin/python training/eval.py --eval-file training/data/eval_flores.jsonl \
      --adapter training/output/lora-cpu --out results/eval-vs.json
  # probe sentences (no references — prints side-by-side instead of scoring)
  .venv/bin/python training/eval.py --eval-file training/data/probe.jsonl \
      --adapter training/output/lora-cpu --out results/eval-probe.json

Metrics: chrF and BLEU (sacrebleu), per direction + overall. Greedy
decoding (num_beams=1) for CPU speed; note it in the output.
"""
import argparse
import json
import os
import time
from collections import defaultdict

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer


def load_rows(path, max_per_dir=None):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    if max_per_dir:
        by_dir, out = defaultdict(list), []
        for r in rows:
            k = (r["src_lang"], r["tgt_lang"])
            if len(by_dir[k]) < max_per_dir:
                by_dir[k].append(r)
                out.append(r)
        rows = out
    return rows


@torch.no_grad()
def translate_batch(model, tok, rows, batch=8, max_new_tokens=64):
    outs = []
    for i in range(0, len(rows), batch):
        chunk = rows[i:i + batch]
        tok.src_lang = chunk[0]["src_lang"]
        enc = tok([r["src"] for r in chunk], return_tensors="pt",
                  padding=True, truncation=True, max_length=128)
        bos = tok.convert_tokens_to_ids(chunk[0]["tgt_lang"])
        gen = model.generate(**enc, forced_bos_token_id=bos,
                             max_new_tokens=max_new_tokens, num_beams=1)
        outs.extend(tok.batch_decode(gen, skip_special_tokens=True))
    return outs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="facebook/nllb-200-distilled-600M")
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--eval-file", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-per-dir", type=int, default=None)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    args = ap.parse_args()

    torch.set_num_threads(os.cpu_count() or 4)
    rows = load_rows(args.eval_file, args.max_per_dir)
    print(f"eval rows: {len(rows)} from {args.eval_file}", flush=True)

    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.base, torch_dtype=torch.float32)
    model.eval()

    runs = {}
    t0 = time.time()
    runs["base"] = run_model(model, tok, rows, args.batch, args.max_new_tokens)
    print(f"base pass: {(time.time() - t0) / 60:.1f} min", flush=True)
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
        model.eval()
        t0 = time.time()
        runs["adapter"] = run_model(model, tok, rows, args.batch, args.max_new_tokens)
        print(f"adapter pass: {(time.time() - t0) / 60:.1f} min", flush=True)

    scored = "tgt" in rows[0] and any(r.get("tgt") for r in rows)
    report = {"eval_file": args.eval_file, "rows": len(rows), "runs": {}}
    for name, outs in runs.items():
        for r, o in zip(rows, outs):
            r[f"out_{name}"] = o
        if scored:
            report["runs"][name] = score(rows, outs)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump({"report": report, "rows": rows}, f, ensure_ascii=False, indent=2)
    print(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"wrote {args.out}")


def run_model(model, tok, rows, batch, max_new_tokens=64):
    outs = [""] * len(rows)
    by_dir = defaultdict(list)
    for idx, r in enumerate(rows):
        by_dir[(r["src_lang"], r["tgt_lang"])].append(idx)
    for (sl, tl), idxs in sorted(by_dir.items()):
        t0 = time.time()
        chunk_rows = [rows[i] for i in idxs]
        got = translate_batch(model, tok, chunk_rows, batch, max_new_tokens)
        for i, o in zip(idxs, got):
            outs[i] = o.strip()
        print(f"  {sl}->{tl}: {len(idxs)} rows in {time.time() - t0:.0f}s", flush=True)
    return outs


def score(rows, outs):
    import sacrebleu
    per_dir, all_h, all_r = {}, [], []
    by_dir = defaultdict(lambda: ([], []))
    for r, o in zip(rows, outs):
        by_dir[(r["src_lang"], r["tgt_lang"])][0].append(o)
        by_dir[(r["src_lang"], r["tgt_lang"])][1].append(r["tgt"])
        all_h.append(o)
        all_r.append(r["tgt"])
    for k, (h, refs) in sorted(by_dir.items()):
        per_dir[f"{k[0]}->{k[1]}"] = {
            "chrf": round(sacrebleu.corpus_chrf(h, [refs]).score, 2),
            "bleu": round(sacrebleu.corpus_bleu(h, [refs]).score, 2),
            "n": len(h),
        }
    return {
        "overall": {
            "chrf": round(sacrebleu.corpus_chrf(all_h, [all_r]).score, 2),
            "bleu": round(sacrebleu.corpus_bleu(all_h, [all_r]).score, 2),
        },
        "per_direction": per_dir,
    }


if __name__ == "__main__":
    main()
