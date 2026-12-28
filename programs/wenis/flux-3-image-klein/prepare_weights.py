#!/usr/bin/env python3
"""Minimal/zero-copy weight preparation for FLUX.3 Image Klein Loom package.

- Keeps text_encoder (8.88 GB) and DiT model.safetensors (11.10 GB) 100% untouched (zero-copy).
- Converts only the FLUX.2 VAE decoder (~198 MB) and encoder (~138 MB) from OIHW
  [Cout, Cin, KH, KW] to channels-last tap-major [KH*KW, Cout, Cin] F32 (and 1x1 convs
  to [Cout, Cin] F32, plus precomputed bn_std / bn_inv_std) in <out-dir>/.
- Pass --skip-encoder to build only vae_decoder_cl.safetensors (text-to-image v1 preset).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file


def convert_conv_weight(w: np.ndarray) -> np.ndarray:
    """[Cout, Cin, KH, KW] -> [KH*KW, Cout, Cin] contiguous F32 (or [Cout, Cin] for 1x1)."""
    w = w.astype(np.float32, copy=False)
    cout, cin, kh, kw = w.shape
    if kh == 1 and kw == 1:
        return np.ascontiguousarray(w.reshape(cout, cin))
    # [Cout, Cin, KH, KW] -> [KH, KW, Cout, Cin] -> [KH*KW, Cout, Cin]
    return np.ascontiguousarray(np.transpose(w, (2, 3, 0, 1)).reshape(kh * kw, cout, cin))


def save_file_atomic(tensors: dict[str, np.ndarray], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    try:
        save_file(tensors, str(tmp))
        tmp.replace(dst)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def prepare_vae_decoder(ae_path: Path, out_path: Path) -> None:
    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(ae_path), framework="numpy") as f:
        bn_mean = f.get_tensor("bn.running_mean").astype(np.float32)
        bn_var = f.get_tensor("bn.running_var").astype(np.float32)
        tensors["bn.running_mean"] = np.ascontiguousarray(bn_mean)
        tensors["bn.running_std"] = np.ascontiguousarray(np.sqrt(bn_var + np.float32(1e-4)).astype(np.float32))

        for k in sorted(f.keys()):
            if not k.startswith("decoder."):
                continue
            arr = f.get_tensor(k).astype(np.float32)
            if arr.ndim == 4:
                tensors[k] = convert_conv_weight(arr)
            else:
                tensors[k] = np.ascontiguousarray(arr)

    # Also store conv_out padded to 4 output channels (RGB + 0) for clean vector<4xf32> output if desired
    save_file_atomic(tensors, out_path)
    total_mb = sum(v.nbytes for v in tensors.values()) / 1e6
    print(f"Wrote {out_path} ({len(tensors)} tensors, {total_mb:.1f} MB)")


def prepare_vae_encoder(ae_path: Path, out_path: Path) -> None:
    tensors: dict[str, np.ndarray] = {}
    with safe_open(str(ae_path), framework="numpy") as f:
        bn_mean = f.get_tensor("bn.running_mean").astype(np.float32)
        bn_var = f.get_tensor("bn.running_var").astype(np.float32)
        tensors["bn.running_mean"] = np.ascontiguousarray(bn_mean)
        tensors["bn.running_inv_std"] = np.ascontiguousarray((1.0 / np.sqrt(bn_var + np.float32(1e-4))).astype(np.float32))
        for k in sorted(f.keys()):
            if not k.startswith("encoder."):
                continue
            arr = f.get_tensor(k).astype(np.float32)
            if arr.ndim == 4:
                tensors[k] = convert_conv_weight(arr)
            else:
                tensors[k] = np.ascontiguousarray(arr)
    save_file_atomic(tensors, out_path)
    total_mb = sum(v.nbytes for v in tensors.values()) / 1e6
    print(f"Wrote {out_path} ({len(tensors)} tensors, {total_mb:.1f} MB)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", type=Path, required=True, help="Downloaded black-forest-labs/flux-3-image-klein directory")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for prepared parameter files (e.g. pkg/parameter)")
    ap.add_argument("--with-encoder", action="store_true", help="Compatibility flag (encoder is prepared by default)")
    ap.add_argument("--skip-encoder", action="store_true", help="Skip vae_encoder_cl.safetensors (text-to-image v1 preset only)")
    args = ap.parse_args()

    ae_path = args.hf_dir / "ae.safetensors"
    if not ae_path.exists():
        raise FileNotFoundError(f"Missing {ae_path}")

    prepare_vae_decoder(ae_path, args.out_dir / "vae_decoder_cl.safetensors")
    if not args.skip_encoder:
        prepare_vae_encoder(ae_path, args.out_dir / "vae_encoder_cl.safetensors")

    # Verify zero-copy shards exist (informational only)
    for rel in [
        "model.safetensors",
        "text_encoder/model-00001-of-00002.safetensors",
        "text_encoder/model-00002-of-00002.safetensors",
        "text_encoder/tokenizer.json",
    ]:
        p = args.hf_dir / rel
        if not p.exists():
            print(f"WARNING: expected zero-copy file missing: {p}")
        else:
            print(f"Verified zero-copy source: {p} ({p.stat().st_size / 1e9:.3f} GB)")


if __name__ == "__main__":
    main()
