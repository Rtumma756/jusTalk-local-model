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
  # on a small box the export can OOM (two fp32 copies); the script frees
  # the merged model before exporting, and --export-dtype fp16 halves the
  # export footprint further (shipped q8 is int8 either way). Disk: the
  # export needs ~8 GB free (fp32 ONNX ~2.4 GB + q8 ~1 GB + temp files);
  # temp files go next to the output dir, never /tmp.

Then host the ONNX files (an onnx-community-style HF repo or static hosting)
and point the Local engine at that repo id instead of
Xenova/nllb-200-distilled-600M. Re-run bench-translate.mjs against the
packaged model to confirm the export did not change outputs.
"""
import argparse
import gc
import os
import shutil
import tempfile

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
    # fp16 export halves the export-time footprint (the merged model is
    # re-loaded for export — without this the process holds two fp32 copies
    # and OOMs on a 7 GB box). The shipped q8 model is int8 either way.
    ap.add_argument("--export-dtype", default="fp32", choices=["fp32", "fp16"])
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
        # Free the merged model first: the export re-loads it, and holding
        # two fp32 copies (~5 GB) OOMs a 7 GB box.
        del model
        gc.collect()
        # optimum exports via a temp dir (tempfile → $TMPDIR, usually /tmp,
        # which is a 512 MB tmpfs here — the fp32 ONNX alone is ~2.4 GB).
        # Point temp files next to the output instead. Removed on success.
        tmpdir = os.path.join(os.path.dirname(os.path.abspath(args.out)),
                              ".package-tmp")
        os.makedirs(tmpdir, exist_ok=True)
        os.environ["TMPDIR"] = tmpdir
        tempfile.tempdir = tmpdir
        try:
            from optimum.onnxruntime import ORTModelForSeq2SeqLM, ORTQuantizer
            from optimum.onnxruntime.configuration import AutoQuantizationConfig
        except ImportError as e:
            raise SystemExit(f"optimum[onnxruntime] is required for --export-onnx: {e}")
        onnx_dir = args.onnx_out or (args.out + "-onnx")
        export_dtype = torch.float16 if args.export_dtype == "fp16" else torch.float32
        print(f"exporting ONNX ({args.export_dtype}) -> {onnx_dir} ...", flush=True)
        ort = ORTModelForSeq2SeqLM.from_pretrained(
            args.out, export=True, dtype=export_dtype)
        ort.save_pretrained(onnx_dir)
        q8_dir = onnx_dir + "-q8"
        print(f"quantizing q8 -> {q8_dir} ...", flush=True)
        quantizer = ORTQuantizer.from_pretrained(onnx_dir)
        quantizer.quantize(save_dir=q8_dir,
                           quantization_config=AutoQuantizationConfig.avx512(
                               is_static=False, per_channel=False))
        print(f"q8 ONNX saved -> {q8_dir}", flush=True)
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
