#!/usr/bin/env python3
"""Package a trained LoRA adapter into a browser-loadable model.

transformers.js has no PEFT runtime, so the adapter must be merged into the
base weights and exported to ONNX before the browser can use it.

Usage:
  # merge only (needs: peft, transformers — already installed)
  .venv/bin/python training/package.py --adapter training/output/lora-cpu \
      --out training/output/nllb-600M-jusTalk

  # merge + export ONNX + quantize q8 (needs: optimum[onnxruntime])
  .venv/bin/pip install optimum[onnxruntime]
  .venv/bin/python training/package.py --adapter training/output/lora-cpu \
      --out training/output/nllb-600M-jusTalk --export-onnx

Then host the ONNX files (an onnx-community-style HF repo or static hosting)
and point the Local engine at that repo id instead of
Xenova/nllb-200-distilled-600M. Re-run bench-translate.mjs against the
packaged model to confirm the export did not change outputs.
"""
import argparse
import os

import torch
from peft import PeftModel
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

BASE = "facebook/nllb-200-distilled-600M"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-onnx", action="store_true")
    ap.add_argument("--onnx-out", default=None)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForSeq2SeqLM.from_pretrained(BASE, torch_dtype=torch.float32)
    model = PeftModel.from_pretrained(model, args.adapter)
    print("merging adapter into base ...", flush=True)
    model = model.merge_and_unload()
    model.save_pretrained(args.out)
    tok.save_pretrained(args.out)
    print(f"merged model saved -> {args.out}", flush=True)

    if args.export_onnx:
        try:
            from optimum.onnxruntime import ORTModelForSeq2SeqLM, ORTQuantizer
            from optimum.onnxruntime.configuration import AutoQuantizationConfig
        except ImportError as e:
            raise SystemExit(f"optimum[onnxruntime] is required for --export-onnx: {e}")
        onnx_dir = args.onnx_out or (args.out + "-onnx")
        print(f"exporting ONNX -> {onnx_dir} ...", flush=True)
        ort = ORTModelForSeq2SeqLM.from_pretrained(args.out, export=True)
        ort.save_pretrained(onnx_dir)
        q8_dir = onnx_dir + "-q8"
        print(f"quantizing q8 -> {q8_dir} ...", flush=True)
        quantizer = ORTQuantizer.from_pretrained(onnx_dir)
        quantizer.quantize(save_dir=q8_dir,
                           quantization_config=AutoQuantizationConfig.avx512(
                               is_static=False, per_channel=False))
        print(f"q8 ONNX saved -> {q8_dir}", flush=True)


if __name__ == "__main__":
    main()
