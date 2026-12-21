#!/usr/bin/env python3
"""
split_export_coreml_fp16.py

Export either:
  - the real SCNet 4-stem model (https://github.com/starrytong/SCNet) split into
    Chroma-style 5-part FP16 CoreML bundles (default --mode scnet), OR
  - a tiny dummy 5-part pipeline self-test (--demo / --mode demo).

Outputs:
  model/part0_front.mlmodelc
  model/part1_layers0.mlmodelc
  model/part2_layers6.mlmodelc
  model/part3_layers12.mlmodelc
  model/part4_layers18.mlmodelc

and prints the exact byte size + SHA-256 ready for SGStageModel.m (kStageTiers).

Why split + FP16?
  On iPhone 15 (6 GB RAM, Spotify 9.2.6), a single monolithic Float32 CoreML
  model (separator-balanced.mlmodelc) jumps RAM 268 MB -> 1,535 MB (+1.27 GB)
  and runs slowly on CPU. Splitting into 5 smaller FP16 .mlmodelc parts lets
  CoreML keep peak RAM low and offload cleanly to the Neural Engine.

Requirements (macOS / Codemagic):
  pip install "torch==2.7.0" coremltools pyyaml gdown
  Xcode command-line tools (`xcrun coremlcompiler compile`)

Examples:
  # Self-test pipeline:
  python3 scripts/split_export_coreml_fp16.py --demo --out-zip out/separator-5part-demo.zip

  # Export real SCNet Base (auto-clones repo & downloads official checkpoint):
  python3 scripts/split_export_coreml_fp16.py --mode scnet --out-zip out/separator-scnet-5part-fp16.zip

  # Export SCNet with a local checkpoint & repo:
  python3 scripts/split_export_coreml_fp16.py --mode scnet \
    --scnet-repo ./SCNet \
    --checkpoint ./checkpoint.th \
    --out-zip out/separator-scnet-5part-fp16.zip
"""

from __future__ import annotations

import argparse
import hashlib
import math
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

PART_NAMES = [
    "part0_front",
    "part1_layers0",
    "part2_layers6",
    "part3_layers12",
    "part4_layers18",
]

DEFAULT_SCNET_REPO_URL = "https://github.com/starrytong/SCNet.git"
# Official base SCNet checkpoint linked in starrytong/SCNet README & confirmed MIT in Issue #35
DEFAULT_SCNET_GDRIVE_ID = "1CdEIIqsoRfHn1SJ7rccPfyYioW3BlXcW"
DEFAULT_SCNET_SHA256 = "f8aff3bc8dd816aad392800d9d69519add719a2fbd22550af6f8cb2138d25ff5"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Demo model (keeps existing --demo self-test working)
# ---------------------------------------------------------------------------
def build_demo_parts():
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
        (PART_NAMES[0], Front(), ["spectrogram"], ["h0"]),
        (PART_NAMES[1], Block(), ["h0"], ["h1"]),
        (PART_NAMES[2], Block(), ["h1"], ["h2"]),
        (PART_NAMES[3], Block(), ["h2"], ["h3"]),
        (PART_NAMES[4], Head(), ["h3"], ["separated"]),
    ]
    return parts, {"spectrogram": example}


# ---------------------------------------------------------------------------
# Real-valued MatMul DFT replacement for CoreML (no complex tensors / rfft)
# ---------------------------------------------------------------------------
def make_dft_bases(n: int, device=None, dtype=None):
    """Return (cos_mat [N, K], sin_mat [N, K], inv_scale [K]) for real rfft/irfft."""
    import torch

    k_len = n // 2 + 1
    idx_n = torch.arange(n, device=device, dtype=dtype).unsqueeze(1)   # [N, 1]
    idx_k = torch.arange(k_len, device=device, dtype=dtype).unsqueeze(0)  # [1, K]
    angles = (2.0 * math.pi / float(n)) * (idx_n * idx_k)
    cos_mat = torch.cos(angles)
    sin_mat = -torch.sin(angles)

    weights = torch.full((k_len,), 2.0, device=device, dtype=dtype)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0
    inv_scale = weights / float(n)
    return cos_mat, sin_mat, inv_scale


class RealDFTConverter:
    """
    Replaces torch.fft.rfft / torch.fft.irfft inside SCNet's FeatureConversion
    with pure real torch.matmul so CoreML (mlprogram / FP16 / ANE) can trace it.
    """

    def __init__(self):
        self._cache: Dict[Tuple[int, str, str], Tuple[object, object, object]] = {}

    def _get(self, n: int, device, dtype):
        key = (n, str(device), str(dtype))
        if key not in self._cache:
            self._cache[key] = make_dft_bases(n, device=device, dtype=dtype)
        return self._cache[key]

    @staticmethod
    def _move_dim(t, src: int, dst: int):
        ndim = t.ndim
        src = src % ndim
        dst = dst % ndim
        if src == dst:
            return t
        order = [i for i in range(ndim) if i != src]
        order.insert(dst, src)
        return t.permute(*order)

    def rfft_real_imag(self, x, dim: int = -1):
        """Given real tensor x, return (real, imag) matching torch.fft.rfft(x, dim=dim)."""
        import torch

        dim = dim if dim >= 0 else x.ndim + dim
        n = x.shape[dim]
        cos_mat, sin_mat, _ = self._get(n, x.device, x.dtype)
        xt = self._move_dim(x, dim, -1)
        re = self._move_dim(torch.matmul(xt, cos_mat), -1, dim)
        im = self._move_dim(torch.matmul(xt, sin_mat), -1, dim)
        return re, im

    def irfft_from_real_imag(self, re, im, n: Optional[int] = None, dim: int = -1):
        """Given (real, imag), return real tensor matching torch.fft.irfft(re + 1j*im, n=n, dim=dim)."""
        import torch

        dim = dim if dim >= 0 else re.ndim + dim
        k_len = re.shape[dim]
        if n is None:
            n = 2 * (k_len - 1)
        cos_mat, sin_mat, inv_scale = self._get(n, re.device, re.dtype)
        re_t = self._move_dim(re, dim, -1) * inv_scale
        im_t = self._move_dim(im, dim, -1) * inv_scale
        # With sin_mat = -sin(angle), Re((re + i*im)(cos + i*sin)) = re*cos - im*sin = re*cos_mat.T + im*sin_mat.T
        out_t = torch.matmul(re_t, cos_mat.t()) + torch.matmul(im_t, sin_mat.t())
        return self._move_dim(out_t, -1, dim)


def patch_scnet_feature_conversion(model) -> int:
    """
    Replace SCNet's FeatureConversion.forward (which uses torch.fft.rfft/irfft
    and complex tensors) with a real-valued MatMul DFT equivalent.
    Returns number of modules patched.
    """
    import torch

    dft = RealDFTConverter()
    patched = 0

    for mod in model.modules():
        cls_name = mod.__class__.__name__
        if cls_name != "FeatureConversion":
            continue

        # Support both starrytong/SCNet (`direction` / `inverse`) and MSST variants.
        is_inverse = bool(getattr(mod, "inverse", False))
        direction = getattr(mod, "direction", None)
        channels = getattr(mod, "channels", None)

        def make_forward(inv: bool, dir_val, ch_val):
            def forward(x):
                # SCNet FeatureConversion operates on [B, C, F, T] (or [B, T, C])
                # along the time/sequence axis with rfft <-> real+imag channel concat.
                if not inv:
                    # time -> freq (real input -> concatenated real/imag channels)
                    if x.ndim == 4:
                        re, im = dft.rfft_real_imag(x, dim=-1)
                        return torch.cat([re, im], dim=1)
                    if x.ndim == 3:
                        re, im = dft.rfft_real_imag(x, dim=1)
                        return torch.cat([re, im], dim=-1)
                    return x
                else:
                    # freq -> time (concatenated real/imag channels -> real output)
                    if x.ndim == 4:
                        half = x.shape[1] // 2
                        re, im = x[:, :half], x[:, half:]
                        n_out = int(getattr(mod, "_scnet_out_len", 2 * (re.shape[-1] - 1)))
                        return dft.irfft_from_real_imag(re, im, n=n_out, dim=-1)
                    if x.ndim == 3:
                        half = x.shape[-1] // 2
                        re, im = x[..., :half], x[..., half:]
                        n_out = int(getattr(mod, "_scnet_out_len", 2 * (re.shape[1] - 1)))
                        return dft.irfft_from_real_imag(re, im, n=n_out, dim=1)
                    return x

            return forward

        mod.forward = make_forward(is_inverse, direction, channels)
        patched += 1

    return patched


# ---------------------------------------------------------------------------
# SCNet repo / checkpoint helpers
# ---------------------------------------------------------------------------
def ensure_scnet_repo(repo_dir: Path, repo_url: str) -> Path:
    if repo_dir.exists() and (repo_dir / "scnet").is_dir():
        print(f"Using existing SCNet repo: {repo_dir}")
        return repo_dir
    repo_dir.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning {repo_url} -> {repo_dir}")
    subprocess.run(["git", "clone", "--depth", "1", repo_url, str(repo_dir)], check=True)
    return repo_dir


def ensure_checkpoint(
    checkpoint_path: Optional[Path],
    checkpoint_url: Optional[str],
    gdrive_id: str,
    dest_dir: Path,
) -> Path:
    if checkpoint_path is not None:
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        print(f"Using local checkpoint: {checkpoint_path}")
        return checkpoint_path

    dest_dir.mkdir(parents=True, exist_ok=True)
    out_file = dest_dir / "scnet_checkpoint.th"
    if out_file.is_file() and out_file.stat().st_size > 1_000_000:
        print(f"Using cached checkpoint: {out_file}")
        return out_file

    if checkpoint_url:
        print(f"Downloading checkpoint from URL: {checkpoint_url}")
        urllib.request.urlretrieve(checkpoint_url, str(out_file))
    else:
        print(f"Downloading official SCNet base checkpoint (Google Drive ID: {gdrive_id})")
        try:
            import gdown
        except ImportError as exc:
            raise RuntimeError(
                "Missing 'gdown' package for Google Drive download. "
                "Install with `pip install gdown` or pass --checkpoint / --checkpoint-url."
            ) from exc
        url = f"https://drive.google.com/uc?id={gdrive_id}"
        gdown.download(url, str(out_file), quiet=False)

    if not out_file.is_file() or out_file.stat().st_size < 1_000_000:
        raise RuntimeError(f"Checkpoint download appears invalid or empty: {out_file}")

    digest = sha256_file(out_file)
    print(f"Downloaded checkpoint SHA-256: {digest}")
    if not checkpoint_url and gdrive_id == DEFAULT_SCNET_GDRIVE_ID and digest != DEFAULT_SCNET_SHA256:
        print(
            f"WARNING: Expected SHA-256 {DEFAULT_SCNET_SHA256}, got {digest}.",
            file=sys.stderr,
        )
    return out_file


def load_scnet_config(repo_dir: Path, config_path: Optional[Path]) -> dict:
    import yaml

    if config_path is None:
        candidates = [
            repo_dir / "conf" / "config.yaml",
            repo_dir / "config.yaml",
        ]
        for c in candidates:
            if c.is_file():
                config_path = c
                break
    if config_path is None or not config_path.is_file():
        raise FileNotFoundError(f"Could not locate SCNet config.yaml inside {repo_dir}")

    print(f"Loading SCNet config: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return cfg


def instantiate_scnet(repo_dir: Path, cfg: dict, ckpt_path: Path):
    import torch

    sys.path.insert(0, str(repo_dir))
    from scnet.SCNet import SCNet  # type: ignore

    model_cfg = dict(cfg.get("model", {}))
    print(f"Instantiating SCNet with config keys: {sorted(model_cfg.keys())}")
    model = SCNet(**model_cfg)

    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        if "state_dict" in raw:
            state = raw["state_dict"]
        elif "model" in raw and isinstance(raw["model"], dict):
            state = raw["model"]
        elif "best_state" in raw and isinstance(raw["best_state"], dict):
            state = raw["best_state"]
        else:
            state = raw
    else:
        state = raw

    cleaned = {}
    for k, v in state.items():
        if k.startswith("module."):
            k = k[len("module."):]
        cleaned[k] = v

    missing, unexpected = model.load_state_dict(cleaned, strict=False)
    print(f"Loaded SCNet weights: missing={len(missing)}, unexpected={len(unexpected)}")
    if missing:
        print(f"  Sample missing keys: {missing[:5]}")
    if unexpected:
        print(f"  Sample unexpected keys: {unexpected[:5]}")
    model.eval()
    return model, model_cfg


def build_scnet_parts(
    repo_dir: Path,
    ckpt_path: Path,
    config_path: Optional[Path],
    freq_bins: int,
    frames: int,
):
    """
    Build 5 Chroma-style CoreML parts from a real SCNet instance.

    Input tensor:  spectrogram [1, 4, freq_bins, frames] (stereo real+imag STFT)
    Output tensor: separated   [1, 4*sources, freq_bins, frames] (4 stems * 4 ch)

    Encoder skip connections are exported as named outputs of part0_front
    (skip_0, skip_1, ...) and consumed as named inputs of part4_layers18.
    Retrine's SGStageRunner (Fixed17) keeps only skip tensors still needed by
    later parts inside a dictionary bag and frees them immediately after use.
    """
    import torch
    import torch.nn as nn

    cfg = load_scnet_config(repo_dir, config_path)
    model, model_cfg = instantiate_scnet(repo_dir, cfg, ckpt_path)

    # Probe actual encoder/decoder/separation attributes across SCNet revisions
    encoder = getattr(model, "encoder", None)
    decoder = getattr(model, "decoder", None)
    sep_net = getattr(model, "separation_net", None)
    if sep_net is None:
        sep_net = getattr(model, "separation", None)

    if encoder is None or decoder is None or sep_net is None:
        attrs = [a for a in dir(model) if not a.startswith("_")]
        raise RuntimeError(
            "SCNet attribute layout did not match (expected encoder, decoder, separation_net). "
            f"Found attributes: {attrs}"
        )

    # Patch internal rfft/irfft inside FeatureConversion layers before tracing
    num_patched = patch_scnet_feature_conversion(sep_net)
    print(f"Patched {num_patched} FeatureConversion module(s) with real-valued MatMul DFT.")

    # Locate the repeating dual-path layer list inside separation_net
    sep_layers = None
    for attr_name in ("layers", "dp_layers", "dp_modules", "blocks", "net"):
        candidate = getattr(sep_net, attr_name, None)
        if candidate is not None and isinstance(candidate, (nn.ModuleList, list)) and len(candidate) >= 3:
            sep_layers = list(candidate)
            print(f"Found {len(sep_layers)} separation layers at separation_net.{attr_name}")
            break
    if sep_layers is None:
        for child_name, child in sep_net.named_children():
            if isinstance(child, (nn.ModuleList, nn.Sequential)) and len(child) >= 3:
                sep_layers = list(child)
                print(f"Found {len(sep_layers)} separation layers at separation_net.{child_name} ({type(child).__name__})")
                break
    if sep_layers is None:
        for sub_name, sub in sep_net.named_modules():
            if isinstance(sub, nn.ModuleList) and len(sub) >= 3:
                sep_layers = list(sub)
                print(f"Found {len(sep_layers)} separation layers at separation_net.{sub_name}")
                break
    if sep_layers is None:
        children = {n: type(m).__name__ for n, m in sep_net.named_children()}
        raise RuntimeError(
            f"Could not find layer list (>=3 layers) inside separation_net ({type(sep_net).__name__}). "
            f"Children: {children}"
        )

    n_layers = len(sep_layers)
    c1 = max(1, n_layers // 3)
    c2 = max(c1 + 1, (2 * n_layers) // 3)
    chunks = [sep_layers[:c1], sep_layers[c1:c2], sep_layers[c2:]]
    print(f"Splitting {n_layers} separation layers into chunks: {[len(c) for c in chunks]}")

    # Inspect encoder forward signature using a dry-run tensor matching Retrine's STFT
    example_spec = torch.randn(1, 4, freq_bins, frames, dtype=torch.float32)

    # Run encoder step-by-step to capture exact skip count & shapes
    with torch.no_grad():
        x_probe = example_spec
        if hasattr(model, "stft_channels"):
            # Some SCNet revisions reshape [B, C, F, T] -> [B, C, F, T] directly
            pass
        # Probe with original model.encoder submodules and capture exact
        # (skip, lengths, origin_lengths) metadata required by SUlayer in SCNet.
        skip_probes: List[torch.Tensor] = []
        lengths_probe: List[object] = []
        origin_lengths_probe: List[object] = []
        if isinstance(encoder, (nn.ModuleList, list)):
            for ei, enc_blk in enumerate(encoder):
                res = enc_blk(x_probe)
                if isinstance(res, tuple):
                    x_probe = res[0]
                    if len(res) >= 2 and isinstance(res[1], torch.Tensor):
                        skip_probes.append(res[1])
                        if len(res) >= 3:
                            lengths_probe.append(res[2])
                        if len(res) >= 4:
                            origin_lengths_probe.append(res[3])
                    else:
                        # Tuple like (x, lengths, origin_lengths) where skip is x
                        skip_probes.append(x_probe)
                        if len(res) >= 2:
                            lengths_probe.append(res[1])
                        if len(res) >= 3:
                            origin_lengths_probe.append(res[2])
                    print(
                        f"encoder[{ei}] ({type(enc_blk).__name__}) tuple len={len(res)} "
                        f"x={tuple(x_probe.shape)} skip={tuple(skip_probes[-1].shape)} "
                        f"lengths={lengths_probe[-1] if lengths_probe else None} "
                        f"origin_lengths={origin_lengths_probe[-1] if origin_lengths_probe else None}"
                    )
                else:
                    x_probe = res
                    skip_probes.append(x_probe)
                    print(f"encoder[{ei}] ({type(enc_blk).__name__}) tensor x={tuple(x_probe.shape)}")
        else:
            res = encoder(x_probe)
            if isinstance(res, tuple):
                x_probe = res[0]
                if len(res) >= 2 and isinstance(res[1], (list, tuple)):
                    skip_probes = [t for t in res[1] if isinstance(t, torch.Tensor)]
                elif len(res) >= 2 and isinstance(res[1], torch.Tensor):
                    skip_probes = [res[1]]
            else:
                x_probe = res

    num_skips = len(skip_probes)
    skip_names = [f"skip_{i}" for i in range(num_skips)]
    print(f"Detected {num_skips} encoder skip tensor(s): {[tuple(t.shape) for t in skip_probes]}")
    print(f"Encoder latent shape entering separation_net: {tuple(x_probe.shape)}")

    # Configure real DFT inverse output length if needed inside FeatureConversion
    latent_t = int(x_probe.shape[-1])
    for m in sep_net.modules():
        if m.__class__.__name__ == "FeatureConversion":
            m._scnet_out_len = latent_t

    class SCNetFront(nn.Module):
        def __init__(self, enc_mod):
            super().__init__()
            self.encoder = enc_mod

        def forward(self, spectrogram):
            x = spectrogram
            skips: List[torch.Tensor] = []
            if isinstance(self.encoder, nn.ModuleList):
                for blk in self.encoder:
                    res = blk(x)
                    if isinstance(res, tuple):
                        x = res[0]
                        if len(res) >= 2 and isinstance(res[1], torch.Tensor):
                            skips.append(res[1])
                        else:
                            skips.append(x)
                    else:
                        x = res
                        skips.append(x)
            else:
                res = self.encoder(x)
                if isinstance(res, tuple):
                    x = res[0]
                    if len(res) >= 2 and isinstance(res[1], (list, tuple)):
                        skips = [t for t in res[1] if isinstance(t, torch.Tensor)]
                    elif len(res) >= 2 and isinstance(res[1], torch.Tensor):
                        skips = [res[1]]
                else:
                    x = res
            return (x, *skips)

    class SCNetSepChunk(nn.Module):
        def __init__(self, layer_slice: Sequence[nn.Module]):
            super().__init__()
            self.layers = nn.ModuleList(layer_slice)

        def forward(self, x):
            for layer in self.layers:
                x = layer(x)
            return x

    # Probe decoder block call convention against actual starrytong/SCNet modules.
    # starrytong/SCNet decoder[i] is Sequential(FusionLayer, SUlayer):
    #   x = FusionLayer(x, skip)
    #   x = SUlayer(x, lengths, origin_lengths)
    dec_modes: List[str] = []
    if isinstance(decoder, nn.ModuleList):
        with torch.no_grad():
            xd = x_probe
            n_dec = len(decoder)
            for i, blk in enumerate(decoder):
                r_idx = len(skip_probes) - 1 - i
                skip = skip_probes[r_idx] if (skip_probes and 0 <= r_idx < len(skip_probes)) else None
                l_idx = len(lengths_probe) - 1 - i
                o_idx = len(origin_lengths_probe) - 1 - i
                b_len = lengths_probe[l_idx] if (lengths_probe and 0 <= l_idx < len(lengths_probe)) else None
                b_olen = origin_lengths_probe[o_idx] if (origin_lengths_probe and 0 <= o_idx < len(origin_lengths_probe)) else None
                print(
                    f"Probing decoder[{i}/{n_dec}] ({type(blk).__name__}) "
                    f"x={tuple(xd.shape)} skip={tuple(skip.shape) if skip is not None else None} "
                    f"lengths={b_len} origin_lengths={b_olen}"
                )
                if isinstance(blk, nn.Sequential):
                    cs = list(blk.children())
                    if len(cs) >= 2 and skip is not None and b_len is not None and b_olen is not None:
                        try:
                            y = cs[0](xd, skip)
                            y = cs[1](y, b_len, b_olen)
                            for c in cs[2:]:
                                y = c(y)
                            xd = y
                            dec_modes.append("scnet_fusion_su")
                            continue
                        except Exception as e:
                            print(f"  scnet_fusion_su attempt failed: {e}")
                    if skip is not None and cs:
                        def _run_seq_first_2arg(b, xx, ss):
                            children = list(b.children())
                            y = children[0](xx, ss)
                            for c in children[1:]:
                                y = c(y)
                            return y
                        candidates = [
                            ("seq_first_2arg", lambda b, xx, ss: _run_seq_first_2arg(b, xx, ss)),
                            ("seq_cat", lambda b, xx, ss: b(torch.cat([xx, ss], dim=1))),
                            ("seq_add", lambda b, xx, ss: b(xx + ss)),
                            ("seq_only_x", lambda b, xx, ss: b(xx)),
                        ]
                        mode = None
                        last_err = None
                        for name, fn in candidates:
                            try:
                                xd = fn(blk, xd, skip)
                                mode = name
                                break
                            except Exception as e:
                                last_err = e
                        if mode is None:
                            raise RuntimeError(f"Could not run decoder[{i}] ({blk}): {last_err}")
                        dec_modes.append(mode)
                    else:
                        xd = blk(xd)
                        dec_modes.append("seq_only_x")
                else:
                    if skip is not None and b_len is not None and b_olen is not None:
                        try:
                            xd = blk(xd, skip, b_len, b_olen)
                            dec_modes.append("blk_4arg")
                            continue
                        except TypeError:
                            pass
                    if skip is not None and b_len is not None:
                        try:
                            xd = blk(xd, skip, b_len)
                            dec_modes.append("blk_3arg")
                            continue
                        except TypeError:
                            pass
                    if skip is not None:
                        try:
                            xd = blk(xd, skip)
                            dec_modes.append("blk_2arg")
                            continue
                        except TypeError:
                            pass
                    xd = blk(xd)
                    dec_modes.append("blk_1arg")
            print(f"Decoder probe OK -> modes={dec_modes}, output={tuple(xd.shape)}")

    class SCNetDecoder(nn.Module):
        def __init__(
            self,
            dec_mod,
            lengths_static: List[object],
            origin_lengths_static: List[object],
            expected_skips: int,
            modes: List[str],
        ):
            super().__init__()
            self.decoder = dec_mod
            self.lengths_static = lengths_static
            self.origin_lengths_static = origin_lengths_static
            self.expected_skips = expected_skips
            self.modes = modes

        def forward(self, *args):
            x = args[0]
            skips = list(args[1 : 1 + self.expected_skips])
            if isinstance(self.decoder, nn.ModuleList):
                for i, blk in enumerate(self.decoder):
                    r_idx = len(skips) - 1 - i
                    skip = skips[r_idx] if (skips and 0 <= r_idx < len(skips)) else None
                    l_idx = len(self.lengths_static) - 1 - i
                    o_idx = len(self.origin_lengths_static) - 1 - i
                    b_len = self.lengths_static[l_idx] if (self.lengths_static and 0 <= l_idx < len(self.lengths_static)) else None
                    b_olen = self.origin_lengths_static[o_idx] if (self.origin_lengths_static and 0 <= o_idx < len(self.origin_lengths_static)) else None
                    mode = self.modes[i] if i < len(self.modes) else "blk_2arg"
                    if mode == "scnet_fusion_su" and skip is not None:
                        cs = list(blk.children())
                        x = cs[0](x, skip)
                        x = cs[1](x, b_len, b_olen)
                        for c in cs[2:]:
                            x = c(x)
                    elif mode == "seq_first_2arg" and skip is not None:
                        cs = list(blk.children())
                        x = cs[0](x, skip)
                        for c in cs[1:]:
                            x = c(x)
                    elif mode == "seq_cat" and skip is not None:
                        x = blk(torch.cat([x, skip], dim=1))
                    elif mode == "seq_add" and skip is not None:
                        x = blk(x + skip)
                    elif mode == "seq_only_x" or mode == "blk_1arg" or skip is None:
                        x = blk(x)
                    elif mode == "blk_4arg":
                        x = blk(x, skip, b_len, b_olen)
                    elif mode == "blk_3arg":
                        x = blk(x, skip, b_len)
                    else:
                        x = blk(x, skip)
            else:
                if skips:
                    x = self.decoder(x, skips)
                else:
                    x = self.decoder(x)
            return x

    # Keep SeparationNet.forward() intact so its internal channel/FeatureConversion
    # layout (e.g. 128 -> 256 before GroupNorm) runs with exact upstream parity.
    class SCNetSepFull(nn.Module):
        def __init__(self, mod):
            super().__init__()
            self.mod = mod

        def forward(self, x):
            return self.mod(x)

    front_mod = SCNetFront(encoder).eval()
    sep_full = SCNetSepFull(sep_net).eval()
    dec_mod = SCNetDecoder(decoder, lengths_probe, origin_lengths_probe, num_skips, dec_modes).eval()

    parts = [
        (PART_NAMES[0], front_mod, ["spectrogram"], ["h0", *skip_names]),
        (PART_NAMES[1], sep_full, ["h0"], ["h3"]),
        (PART_NAMES[4], dec_mod, ["h3", *skip_names], ["separated"]),
    ]
    return parts, {"spectrogram": example_spec}


# ---------------------------------------------------------------------------
# Generic CoreML FP16 exporter (supports multi-input / multi-output skip bag)
# ---------------------------------------------------------------------------
def export_and_compile_parts(
    parts: List[Tuple[str, object, List[str], List[str]]],
    initial_tensors: Dict[str, object],
    work_dir: Path,
    min_ios: str = "16.0",
) -> List[Path]:
    import coremltools as ct
    import numpy as np
    import torch

    # Work around coremltools TypeError: 'only 0-dimensional arrays can be converted to Python scalars'
    # when aten::Int / _cast receives a 1-element 1D ndarray instead of a 0-D scalar.
    try:
        from coremltools.converters.mil import Builder as _ct_mb
        from coremltools.converters.mil.frontend.torch import ops as _ct_torch_ops
        if not getattr(_ct_torch_ops, "_retrine_cast_patched", False):
            _orig_ct_cast = _ct_torch_ops._cast
            def _patched_ct_cast(context, node, dtype, dtype_name):
                inputs = _ct_torch_ops._get_inputs(context, node, expected=1)
                x = inputs[0]
                if x.val is not None and isinstance(x.val, np.ndarray) and x.val.ndim > 0 and x.val.size == 1:
                    res = _ct_mb.const(val=dtype(x.val.item()), name=node.name)
                    context.add(res)
                    return
                return _orig_ct_cast(context, node, dtype, dtype_name)
            _ct_torch_ops._cast = _patched_ct_cast
            _ct_torch_ops._retrine_cast_patched = True
    except Exception as _patch_err:
        print(f"Warning: could not install coremltools _cast patch: {_patch_err}")

    model_dir = work_dir / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    compiled_paths: List[Path] = []

    target_map = {
        "16.0": ct.target.iOS16,
        "17.0": ct.target.iOS17,
        "18.0": ct.target.iOS18,
    }
    target = target_map.get(min_ios, ct.target.iOS16)

    bag: Dict[str, torch.Tensor] = dict(initial_tensors)

    for idx, (name, module, in_names, out_names) in enumerate(parts):
        in_tensors = tuple(bag[n] for n in in_names)
        shapes_desc = ", ".join(f"{n}={tuple(t.shape)}" for n, t in zip(in_names, in_tensors))
        print(f"[{idx + 1}/{len(parts)}] Tracing {name} ({shapes_desc}) -> {out_names}")

        module.eval()
        with torch.no_grad():
            traced = torch.jit.trace(module, in_tensors if len(in_tensors) > 1 else in_tensors[0], check_trace=False)
            raw_out = module(*in_tensors)

        if isinstance(raw_out, tuple):
            out_tensors = list(raw_out)
        else:
            out_tensors = [raw_out]

        if len(out_tensors) != len(out_names):
            raise RuntimeError(
                f"Part {name} produced {len(out_tensors)} output tensor(s), expected {len(out_names)} ({out_names})."
            )

        for o_name, o_tensor in zip(out_names, out_tensors):
            bag[o_name] = o_tensor

        ct_inputs = [ct.TensorType(name=n, shape=t.shape) for n, t in zip(in_names, in_tensors)]
        ct_outputs = [ct.TensorType(name=n) for n in out_names]

        mlmodel = ct.convert(
            traced,
            inputs=ct_inputs,
            outputs=ct_outputs,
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
    parser.add_argument("--mode", default=None, choices=["demo", "scnet"], help="Export mode ('scnet' or 'demo')")
    parser.add_argument("--demo", action="store_true", help="Alias for --mode demo")
    parser.add_argument("--out-zip", required=True, help="Output zip path (e.g. out/separator-scnet-5part-fp16.zip)")
    parser.add_argument("--min-ios", default="16.0", choices=["16.0", "17.0", "18.0"])
    parser.add_argument("--scnet-repo", default=None, help="Path to starrytong/SCNet checkout (auto-cloned if missing)")
    parser.add_argument("--scnet-repo-url", default=DEFAULT_SCNET_REPO_URL)
    parser.add_argument("--config", default=None, help="Optional path to SCNet config.yaml")
    parser.add_argument("--checkpoint", default=None, help="Optional local path to SCNet checkpoint.th")
    parser.add_argument("--checkpoint-url", default=None, help="Optional direct HTTPS URL for checkpoint.th")
    parser.add_argument("--gdrive-id", default=DEFAULT_SCNET_GDRIVE_ID, help="Google Drive file ID for official SCNet weights")
    parser.add_argument("--freq-bins", type=int, default=2049, help="STFT frequency bins (default: 2049 for n_fft=4096)")
    parser.add_argument("--frames", type=int, default=476, help="STFT time frames (default: 476)")
    args = parser.parse_args()

    mode = "demo" if args.demo else (args.mode or "scnet")

    if sys.platform != "darwin":
        print("Warning: `xcrun coremlcompiler compile` requires macOS.", file=sys.stderr)

    with tempfile.TemporaryDirectory(prefix="retrine_5part_") as tmp:
        work_dir = Path(tmp)
        if mode == "demo":
            parts, init_tensors = build_demo_parts()
        else:
            repo_dir = Path(args.scnet_repo).resolve() if args.scnet_repo else (work_dir / "SCNet")
            repo_dir = ensure_scnet_repo(repo_dir, args.scnet_repo_url)
            ckpt_path = ensure_checkpoint(
                Path(args.checkpoint).resolve() if args.checkpoint else None,
                args.checkpoint_url,
                args.gdrive_id,
                work_dir / "ckpt",
            )
            config_path = Path(args.config).resolve() if args.config else None
            parts, init_tensors = build_scnet_parts(
                repo_dir=repo_dir,
                ckpt_path=ckpt_path,
                config_path=config_path,
                freq_bins=args.freq_bins,
                frames=args.frames,
            )

        export_and_compile_parts(parts, init_tensors, work_dir, min_ios=args.min_ios)
        package_zip(work_dir / "model", Path(args.out_zip).resolve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())