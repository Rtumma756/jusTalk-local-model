#!/usr/bin/env python3
"""Minimal per-file int8 quantization without torch/optimum.

ORTQuantizer pulls in torch (~1 GB RSS) on top of the ONNX model itself and
OOMs this 6 GB box on the 1.4 GB decoder files. This script imports only
`onnx` + `onnxruntime` and quantizes one file at a time with
quantize_dynamic (QInt8, same weight type as optimum's avx512 config).

Usage:
  python3 training/quantize_one.py --in <model.onnx> --out <model_quantized.onnx>
  # or a whole dir:
  python3 training/quantize_one.py --in <onnx-dir> --out <q8-dir>
"""
import argparse
import os
import shutil
import tempfile
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def quantize_file(src: Path, dst: Path, skip_ops=()):
    # quantize_dynamic writes intermediates via tempfile ($TMPDIR — /tmp is a
    # 512 MB tmpfs here, smaller than one quantized file).
    tmpdir = dst.parent / ".quantize-tmp"
    tmpdir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(tmpdir)
    tempfile.tempdir = str(tmpdir)
    ops = ["MatMul", "Gemm", "Attention", "Gather", "Transpose",
           "EmbedLayerNormalization", "Conv", "LSTM"]
    ops = [o for o in ops if o not in skip_ops]
    print(f"quantizing {src.name} ({src.stat().st_size / 1e6:.0f} MB) ops={ops} ...", flush=True)
    # Same op list as optimum's avx512 config (AutoQuantizationConfig.avx512):
    # Gather matters — it quantizes the embedding matrix, which is half of
    # each file (256k vocab x 1024). Without it the encoder stays ~678 MB
    # instead of ~419 MB like the Xenova build.
    quantize_dynamic(
        model_input=str(src),
        model_output=str(dst),
        weight_type=QuantType.QInt8,
        op_types_to_quantize=ops,
    )
    print(f"  saved {dst} ({dst.stat().st_size / 1e6:.0f} MB)", flush=True)
    shutil.rmtree(tmpdir, ignore_errors=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", dest="out", required=True)
    ap.add_argument("--skip-ops", default="",
                    help="comma-separated op types to leave unquantized, e.g. Gather")
    args = ap.parse_args()
    skip = [s.strip() for s in args.skip_ops.split(",") if s.strip()]
    src, dst = Path(args.inp), Path(args.out)
    if src.is_dir():
        dst.mkdir(parents=True, exist_ok=True)
        for f in sorted(src.glob("*.onnx")):
            quantize_file(f, dst / f.name, skip)
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        quantize_file(src, dst, skip)


if __name__ == "__main__":
    main()
