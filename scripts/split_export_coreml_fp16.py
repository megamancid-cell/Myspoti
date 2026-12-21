#!/usr/bin/env python3
"""
split_export_coreml_fp16.py

Export a sequential PyTorch stem-separation model into Chroma-style 5-part FP16
CoreML bundles (part0_front.mlmodelc ... part4_layers18.mlmodelc), zip them
with the exact folder layout expected by Retrine Fixed15's SGStageRunner, and
print the exact byte size + SHA-256 ready to paste into SGStageModel.m.

Why split + FP16?
  On iPhone 15 (Spotify 9.2.6), a single monolithic Float32 CoreML model
  (separator-balanced.mlmodelc) jumps RAM from 268 MB -> 1,535 MB (+1.27 GB)
  and runs slowly on CPU. Splitting into 5 smaller FP16 .mlmodelc parts lets
  CoreML keep peak RAM low and offload much more cleanly to the Neural Engine.

Requirements (run on macOS):
  pip install torch coremltools
  Xcode command-line tools (for `xcrun coremlcompiler compile`)

Usage:
  1) Self-test the full export -> compile -> zip -> SHA-256 pipeline:
       python3 split_export_coreml_fp16.py --demo --out-zip separator-5part-demo.zip

  2) Convert a real PyTorch checkpoint by editing `build_parts()` below to
     return your 5 sequential nn.Modules and example input tensor:
       python3 split_export_coreml_fp16.py --out-zip separator-balanced-5part.zip
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import List, Tuple

PART_NAMES = [
    "part0_front",
    "part1_layers0",
    "part2_layers6",
    "part3_layers12",
    "part4_layers18",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def build_demo_parts():
    """Tiny 5-part spectrogram->4-stem pass-through model to verify export pipeline."""
    import torch
    import torch.nn as nn

    class Front(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(4, 16, kernel_size=1)

        def forward(self, spectrogram):
            return self.conv(spectrogram)

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(16, 16, kernel_size=1)

        def forward(self, x):
            return self.conv(x)

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = nn.Conv2d(16, 16, kernel_size=1)

        def forward(self, x):
            return self.conv(x)

    example = torch.randn(1, 4, 2049, 476, dtype=torch.float32)
    parts = [
        (PART_NAMES[0], Front(), "spectrogram", "h0"),
        (PART_NAMES[1], Block(), "h0", "h1"),
        (PART_NAMES[2], Block(), "h1", "h2"),
        (PART_NAMES[3], Block(), "h2", "h3"),
        (PART_NAMES[4], Head(), "h3", "separated"),
    ]
    return parts, example


def build_parts():
    """
    Replace this stub with your real PyTorch stem-separation model split
    (e.g., SCNet or HTDemucs) returning:
      parts = [(part_name, nn_module, input_name, output_name), ...]
      example_input = torch.Tensor matching parts[0]'s input shape
    """
    raise NotImplementedError(
        "Edit build_parts() with your SCNet / HTDemucs checkpoint layers, "
        "or run with --demo to verify your macOS CoreML export environment."
    )


def export_and_compile_parts(
    parts: List[Tuple[str, object, str, str]],
    example_input,
    work_dir: Path,
    min_ios: str = "16.0",
) -> List[Path]:
    import coremltools as ct
    import torch

    model_dir = work_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    compiled_paths: List[Path] = []

    target_map = {
        "16.0": ct.target.iOS16,
        "17.0": ct.target.iOS17,
        "18.0": ct.target.iOS18,
    }
    target = target_map.get(min_ios, ct.target.iOS16)

    cur = example_input
    for idx, (name, module, in_name, out_name) in enumerate(parts):
        print(f"[{idx + 1}/{len(parts)}] Tracing {name} ({in_name} -> {out_name}) shape={tuple(cur.shape)}")
        module.eval()
        with torch.no_grad():
            traced = torch.jit.trace(module, cur)
            next_cur = module(cur)

        mlmodel = ct.convert(
            traced,
            inputs=[ct.TensorType(name=in_name, shape=cur.shape)],
            outputs=[ct.TensorType(name=out_name)],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            compute_units=ct.ComputeUnit.CPU_AND_NE,
            minimum_deployment_target=target,
        )

        pkg_path = work_dir / f"{name}.mlpackage"
        mlmodel.save(str(pkg_path))

        out_mlmodelc = model_dir / f"{name}.mlmodelc"
        if out_mlmodelc.exists():
            shutil.rmtree(out_mlmodelc)

        cmd = ["xcrun", "coremlcompiler", "compile", str(pkg_path), str(model_dir)]
        print(f"    Compiling -> {out_mlmodelc.name}")
        subprocess.run(cmd, check=True)
        compiled_paths.append(out_mlmodelc)
        cur = next_cur

    return compiled_paths


def package_zip(model_dir: Path, out_zip: Path) -> None:
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(model_dir.rglob("*")):
            if p.is_file():
                arcname = Path("model") / p.relative_to(model_dir)
                zf.write(p, arcname=arcname)
                count += 1
    size_bytes = out_zip.stat().st_size
    digest = sha256_file(out_zip)
    print("\n=== DONE ===")
    print(f"Zip:      {out_zip} ({count} files)")
    print(f"Bytes:    {size_bytes}LL ({size_bytes / (1024 * 1024):.2f} MB)")
    print(f"SHA-256:  {digest}")
    print("\nPaste Bytes + SHA-256 + Hugging Face URL into SGStageModel.m (kStageTiers).")


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a 5-part FP16 CoreML stem model zip for Retrine.")
    parser.add_argument("--out-zip", required=True, help="Output zip path (e.g. separator-balanced-5part.zip)")
    parser.add_argument("--min-ios", default="16.0", choices=["16.0", "17.0", "18.0"])
    parser.add_argument("--demo", action="store_true", help="Run with a dummy 5-part model to test the pipeline")
    args = parser.parse_args()

    if sys.platform != "darwin":
        print("Warning: `xcrun coremlcompiler compile` requires macOS.", file=sys.stderr)

    parts, example = build_demo_parts() if args.demo else build_parts()
    with tempfile.TemporaryDirectory(prefix="retrine_5part_") as tmp:
        work_dir = Path(tmp)
        export_and_compile_parts(parts, example, work_dir, min_ios=args.min_ios)
        package_zip(work_dir / "model", Path(args.out_zip).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
