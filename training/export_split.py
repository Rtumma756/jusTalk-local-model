#!/usr/bin/env python3
"""Split ONNX export for NLLB-200-distilled-600M on small boxes.

The one-shot export in training/package.py (`ORTModelForSeq2SeqLM.from_pretrained
(..., export=True)`) holds the full model + all three traced components in one
process and OOMs on a 6 GB box — in fp32 AND fp16, even after freeing the
merged model first. This script exports ONE component per process, so peak
memory is roughly one fp16 model (1.2 GB) + one traced component.

Components (optimum names, same as the Xenova repo):
  encoder_model, decoder_model, decoder_with_past_model
Post-processing merges decoder + decoder_with_past into
decoder_model_merged.onnx (what transformers.js loads) and deduplicates tied
weights.

Usage (each step is a separate process — run them in order):
  .venv/bin/python training/export_split.py --merged <merged-fp32-dir> \
      --out <onnx-dir> --step encoder_model
  .venv/bin/python training/export_split.py --merged <merged-fp32-dir> \
      --out <onnx-dir> --step decoder_model
  .venv/bin/python training/export_split.py --merged <merged-fp32-dir> \
      --out <onnx-dir> --step decoder_with_past_model
  .venv/bin/python training/export_split.py --merged <merged-fp32-dir> \
      --out <onnx-dir> --step quantize
  .venv/bin/python training/export_split.py --merged <merged-fp32-dir> \
      --out <onnx-dir> --step merge
  .venv/bin/python training/export_split.py --merged <merged-fp32-dir> \
      --out <onnx-dir> --step assemble
  # --step all runs every step in sequence (still one component per process
  # via subprocess, so memory stays bounded). Quantize runs BEFORE merge:
  # merging the ~700 MB int8 files fits easily, while the fp16 pair peaks
  # near the box limit. Tied-weight dedup is deliberately skipped — it OOMs
  # a 6 GB box and once deleted decoder_model.onnx mid-rewrite; it is a
  # size-only optimisation, not correctness.

Then point bench-translate.mjs at the q8 dir:
  LOCAL_MODEL=/path/to/<onnx-dir>-q8 node bench-translate.mjs
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

COMPONENTS = ["encoder_model", "decoder_model", "decoder_with_past_model"]
BASE = "facebook/nllb-200-distilled-600M"


def build_parts(merged_dir, dtype):
    """Load the merged model (fp16) and build optimum's per-component dict."""
    # Import the ONNX exporter first: it registers the model-type -> task
    # mappings in TasksManager. Without it, get_exporter_config_constructor
    # fails with "m2m_100 is not supported yet" (empty mapping).
    import optimum.exporters.onnx.convert  # noqa: F401
    from optimum.exporters.tasks import TasksManager
    from optimum.exporters.utils import get_encoder_decoder_models_for_export
    from transformers import AutoModelForSeq2SeqLM

    model = AutoModelForSeq2SeqLM.from_pretrained(merged_dir, dtype=dtype)
    ctor = TasksManager.get_exporter_config_constructor(
        model=model, exporter="onnx", task="text2text-generation-with-past",
        library_name="transformers")
    # float_dtype must match the loaded weights: the dummy encoder_hidden_states
    # fed to the decoder are generated in float_dtype, and fp32 dummies against
    # an fp16 decoder die with "mat1 and mat2 must have the same dtype".
    float_dtype = "fp16" if dtype == torch.float16 else "fp32"
    config = ctor(model.config, float_dtype=float_dtype)
    parts = get_encoder_decoder_models_for_export(model, config)
    return model, config, parts


def step_export(merged_dir, out_dir, component, dtype):
    from optimum.exporters.onnx.convert import export

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _, _, parts = build_parts(merged_dir, dtype)
    if component not in parts:
        raise SystemExit(f"unknown component {component!r}; parts are {sorted(parts)}")
    submodel, subconfig = parts[component]
    out_path = out_dir / f"{component}.onnx"
    print(f"exporting {component} -> {out_path} ...", flush=True)
    # dtype must match the loaded weights: without it the dummy inputs are
    # fp32 while the model is fp16 and the decoder trace dies with
    # "mat1 and mat2 must have the same dtype".
    export_dtype = "fp16" if dtype == torch.float16 else None
    export(model=submodel, config=subconfig, output=out_path, dtype=export_dtype)
    print(f"saved {out_path} ({out_path.stat().st_size / 1e6:.0f} MB)", flush=True)


def step_merge(out_dir, quantized=True):
    """Merge decoder + decoder_with_past -> decoder_model_merged.onnx.

    This is optimum's TextSeq2Seq post-processing merge, run standalone.
    The full post_process_exported_models is NOT used: its tied-weight dedup
    loads the torch model + full ONNX protos and OOMs a 6 GB box (and it
    once deleted decoder_model.onnx mid-rewrite). Dedup is a size-only
    optimisation, not correctness — skipping it leaves each file carrying
    its own copy of the shared embeddings.

    Merging runs on the QUANTIZED files by default: two ~700 MB int8 files
    merge in ~2 GB of RAM, while the fp16 pair (~1.4 GB each) plus the
    merged output peaks near the box limit.
    """
    from optimum.onnx import merge_decoders

    out_dir = Path(out_dir)
    src_dir = Path(str(out_dir) + "-q8") if quantized else out_dir
    decoder = src_dir / "decoder_model.onnx"
    decoder_with_past = src_dir / "decoder_with_past_model.onnx"
    merged = src_dir / "decoder_model_merged.onnx"
    for p in (decoder, decoder_with_past):
        if not p.is_file():
            raise SystemExit(f"missing {p} — export + quantize first")
    print(f"merging decoders -> {merged} ...", flush=True)
    merge_decoders(decoder=decoder, decoder_with_past=decoder_with_past,
                   save_path=merged, strict=False)
    print(f"merged decoder -> {merged} ({merged.stat().st_size / 1e6:.0f} MB)", flush=True)


def step_assemble(merged_dir, out_dir):
    """Copy config + tokenizer files so the ONNX dirs load as a model."""
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    model = AutoModelForSeq2SeqLM.from_pretrained(merged_dir, dtype=torch.float16)
    tok = AutoTokenizer.from_pretrained(BASE)
    for d in (Path(out_dir), Path(str(out_dir) + "-q8")):
        if not d.is_dir():
            continue
        model.config.save_pretrained(d)
        model.generation_config.save_pretrained(d)
        tok.save_pretrained(d)
        print(f"config + tokenizer saved -> {d}", flush=True)


def step_quantize(out_dir):
    """Quantize each .onnx file to int8, one subprocess per file.

    Uses training/quantize_one.py (onnx + onnxruntime only): optimum's
    ORTQuantizer pulls in torch (~1 GB RSS) on top of the model and OOMs
    this box on the 1.4 GB decoder files. Same weight type (QInt8) and op
    list as optimum's avx512 config, including Gather (embedding matrix).
    """
    out_dir = Path(out_dir)
    q8_dir = Path(str(out_dir) + "-q8")
    q8_dir.mkdir(parents=True, exist_ok=True)
    quantize_script = Path(__file__).parent / "quantize_one.py"
    for onnx_file in sorted(out_dir.glob("*.onnx")):
        cmd = [sys.executable, str(quantize_script),
               "--in", str(onnx_file), "--out", str(q8_dir / onnx_file.name)]
        print(f"$ {' '.join(cmd)}", flush=True)
        subprocess.run(cmd, check=True)
    print(f"q8 ONNX saved -> {q8_dir}", flush=True)


def run_step_in_subprocess(step, merged_dir, out_dir, dtype):
    cmd = [sys.executable, os.path.abspath(__file__),
           "--merged", str(merged_dir), "--out", str(out_dir),
           "--step", step, "--dtype", dtype]
    print(f"$ {' '.join(cmd)}", flush=True)
    subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True, help="merged fp32 model dir")
    ap.add_argument("--out", required=True, help="ONNX output dir")
    ap.add_argument("--step", required=True,
                    choices=COMPONENTS + ["merge", "assemble", "quantize", "all"])
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"],
                    help="dtype to load the merged model in (fp16 halves memory)")
    args = ap.parse_args()

    if args.step == "all":
        # Quantize BEFORE merge: merging the ~700 MB int8 files fits easily,
        # while the fp16 pair peaks near the box limit.
        for step in COMPONENTS + ["quantize", "merge", "assemble"]:
            run_step_in_subprocess(step, args.merged, args.out, args.dtype)
        return
    if args.step in COMPONENTS:
        dtype = torch.float16 if args.dtype == "fp16" else torch.float32
        step_export(args.merged, args.out, args.step, dtype)
    elif args.step == "merge":
        step_merge(args.out, quantized=True)
    elif args.step == "assemble":
        step_assemble(args.merged, args.out)
    elif args.step == "quantize":
        step_quantize(args.out)


if __name__ == "__main__":
    main()
