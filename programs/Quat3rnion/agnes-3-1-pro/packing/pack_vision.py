#!/usr/bin/env python3
"""Pack Agnes-3.1-Pro / Qwen3.8-Flash-Next vision projector weights into Loom safetensors.

Supports both upstream weight sources:
  1. Hugging Face safetensors checkpoint (--src /path/to/agnes-3.1-pro-source
     or direct path to model-00034-of-00139.safetensors)
  2. Halogen .hgn vision projector (--hgn /path/to/qwen38-flash-next-vision.hgn)

Writes 334 tensors in the exact layout consumed by qwen38_vision_projector:
  - 27 ViT blocks + 2-layer merger linear weights in BF16 (lossless)
  - Patch Conv3d split across temporal slices t=0/t=1 into [1152, 768] F32
  - Position embeddings, LayerNorm weights/biases, and linear biases in F32
"""

import argparse
import json
import os
from pathlib import Path
import struct
import sys

import numpy as np


DEPTH = 27


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32)


def load_from_safetensors(src: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Return {visual.*: (dtype, shape, raw_bytes)} from a HF dir or shard file."""
    if src.is_dir():
        idx_path = src / "model.safetensors.index.json"
        if idx_path.is_file():
            wmap = json.loads(idx_path.read_text())["weight_map"]
            shards = sorted({wmap[k] for k in wmap if "visual." in k})
            files = [src / s for s in shards]
        else:
            files = sorted(src.glob("*.safetensors"))
    else:
        files = [src]
    if not files:
        raise FileNotFoundError(f"No safetensors files found under {src}")

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    for sf_path in files:
        with open(sf_path, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(hlen))
            data_start = 8 + hlen
            for key, info in meta.items():
                if key == "__metadata__":
                    continue
                if key.startswith("model.visual."):
                    norm_key = key[len("model."):]
                elif key.startswith("visual."):
                    norm_key = key
                else:
                    continue
                s0, s1 = info["data_offsets"]
                f.seek(data_start + s0)
                raw = f.read(s1 - s0)
                tensors[norm_key] = (info["dtype"], tuple(info["shape"]), raw)
    return tensors


def load_from_hgn(hgn_path: Path) -> dict[str, tuple[str, tuple[int, ...], bytes]]:
    """Return {visual.*: ('BF16', shape, raw_bytes)} from a Halogen HGN1 v2 file."""
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    with open(hgn_path, "rb") as f:
        hdr = f.read(104)
        magic = hdr[0:4]
        if magic != b"HGN1":
            raise ValueError(f"Expected HGN1 magic in {hgn_path}, got {magic!r}")
        ver, n_tensors, hdr_off, _table_end, _data_size = struct.unpack_from("<IQQQQ", hdr, 4)
        if ver != 2:
            raise ValueError(f"Expected HGN1 version 2 in {hgn_path}, got {ver}")
        f.seek(hdr_off)
        tbl = f.read(n_tensors * 160)
        for i in range(n_tensors):
            e = tbl[i * 160 : (i + 1) * 160]
            name = e[0:96].split(b"\x00", 1)[0].decode("utf-8")
            dtype_code, ndim = struct.unpack_from("<II", e, 96)
            dims = struct.unpack_from("<4Q", e, 104)[:ndim]
            off, nbytes, _crc = struct.unpack_from("<3Q", e, 136)
            if dtype_code != 0:
                raise ValueError(f"Unexpected HGN dtype {dtype_code} for {name} (expected 0=BF16)")
            f.seek(off)
            raw = f.read(nbytes)
            if len(raw) != nbytes:
                raise EOFError(f"Truncated tensor {name} in {hgn_path}")
            norm_key = name[len("model."):] if name.startswith("model.") else name
            tensors[norm_key] = ("BF16", tuple(int(d) for d in dims), raw)
    return tensors


def to_f32_bytes(dtype: str, shape: tuple[int, ...], raw: bytes) -> bytes:
    if dtype == "F32":
        return raw
    if dtype == "BF16":
        return np.ascontiguousarray(bf16_bytes_to_f32(raw, shape), dtype="<f4").tobytes()
    if dtype == "F16":
        arr = np.frombuffer(raw, dtype=np.float16).reshape(shape).astype("<f4")
        return np.ascontiguousarray(arr).tobytes()
    raise ValueError(f"Unsupported source dtype {dtype}")


def to_bf16_bytes(dtype: str, shape: tuple[int, ...], raw: bytes) -> bytes:
    if dtype == "BF16":
        return raw
    if dtype == "F32":
        u32 = np.frombuffer(raw, dtype=np.uint32).reshape(shape)
        # Round-to-nearest-even F32 -> BF16
        lsb = (u32 >> 16) & 1
        rounded = u32 + 0x7FFF + lsb
        u16 = (rounded >> 16).astype(np.uint16)
        return np.ascontiguousarray(u16).tobytes()
    raise ValueError(f"Unsupported source dtype {dtype} for BF16 output")


def convert_tensors(
    src_tensors: dict[str, tuple[str, tuple[int, ...], bytes]],
) -> dict[str, tuple[str, list[int], bytes]]:
    out: dict[str, tuple[str, list[int], bytes]] = {}

    def get(key: str) -> tuple[str, tuple[int, ...], bytes]:
        if key not in src_tensors:
            raise KeyError(f"Missing expected vision tensor: {key}")
        return src_tensors[key]

    # 1. Patch embedding Conv3d [1152, 3, 2, 16, 16] -> two temporal [1152, 768] F32 slices
    p_dt, p_shape, p_raw = get("visual.patch_embed.proj.weight")
    if list(p_shape) != [1152, 3, 2, 16, 16]:
        raise ValueError(
            f"visual.patch_embed.proj.weight: expected shape [1152, 3, 2, 16, 16], got {list(p_shape)}"
        )
    p_5d = np.frombuffer(to_f32_bytes(p_dt, p_shape, p_raw), dtype="<f4").reshape(
        1152, 3, 2, 16, 16
    )
    w0 = np.ascontiguousarray(p_5d[:, :, 0, :, :].reshape(1152, 768), dtype="<f4")
    w1 = np.ascontiguousarray(p_5d[:, :, 1, :, :].reshape(1152, 768), dtype="<f4")
    out["v.patch_embd.weight"] = ("F32", [1152, 768], w0.tobytes())
    out["v.patch_embd.weight.1"] = ("F32", [1152, 768], w1.tobytes())

    def add_f32(src_key: str, dst_key: str, expected_shape: list[int]) -> None:
        dt, sh, raw = get(src_key)
        if list(sh) != expected_shape:
            raise ValueError(f"{src_key}: expected shape {expected_shape}, got {list(sh)}")
        out[dst_key] = ("F32", expected_shape, to_f32_bytes(dt, sh, raw))

    def add_bf16(src_key: str, dst_key: str, expected_shape: list[int]) -> None:
        dt, sh, raw = get(src_key)
        if list(sh) != expected_shape:
            raise ValueError(f"{src_key}: expected shape {expected_shape}, got {list(sh)}")
        out[dst_key] = ("BF16", expected_shape, to_bf16_bytes(dt, sh, raw))

    add_f32("visual.patch_embed.proj.bias", "v.patch_embd.bias", [1152])
    add_f32("visual.pos_embed.weight", "v.position_embd.weight", [2304, 1152])

    for i in range(DEPTH):
        p = f"visual.blocks.{i}"
        q = f"v.blk.{i}"
        add_f32(f"{p}.norm1.weight", f"{q}.ln1.weight", [1152])
        add_f32(f"{p}.norm1.bias", f"{q}.ln1.bias", [1152])
        add_bf16(f"{p}.attn.qkv.weight", f"{q}.attn_qkv.weight", [3456, 1152])
        add_f32(f"{p}.attn.qkv.bias", f"{q}.attn_qkv.bias", [3456])
        add_bf16(f"{p}.attn.proj.weight", f"{q}.attn_out.weight", [1152, 1152])
        add_f32(f"{p}.attn.proj.bias", f"{q}.attn_out.bias", [1152])
        add_f32(f"{p}.norm2.weight", f"{q}.ln2.weight", [1152])
        add_f32(f"{p}.norm2.bias", f"{q}.ln2.bias", [1152])
        add_bf16(f"{p}.mlp.linear_fc1.weight", f"{q}.ffn_up.weight", [4304, 1152])
        add_f32(f"{p}.mlp.linear_fc1.bias", f"{q}.ffn_up.bias", [4304])
        add_bf16(f"{p}.mlp.linear_fc2.weight", f"{q}.ffn_down.weight", [1152, 4304])
        add_f32(f"{p}.mlp.linear_fc2.bias", f"{q}.ffn_down.bias", [1152])

    add_f32("visual.merger.norm.weight", "v.post_ln.weight", [1152])
    add_f32("visual.merger.norm.bias", "v.post_ln.bias", [1152])
    add_bf16("visual.merger.linear_fc1.weight", "mm.0.weight", [4608, 4608])
    add_f32("visual.merger.linear_fc1.bias", "mm.0.bias", [4608])
    add_bf16("visual.merger.linear_fc2.weight", "mm.2.weight", [2560, 4608])
    add_f32("visual.merger.linear_fc2.bias", "mm.2.bias", [2560])

    return out


def write_safetensors(out_path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str]) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {"__metadata__": metadata}
    offset = 0
    ordered_keys = sorted(tensors)
    for key in ordered_keys:
        dtype, shape, raw = tensors[key]
        header[key] = {
            "dtype": dtype,
            "shape": shape,
            "data_offsets": [offset, offset + len(raw)],
        }
        offset += len(raw)

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    tmp_path = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp_path, "wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for key in ordered_keys:
            f.write(tensors[key][2])
    os.chmod(tmp_path, 0o644)
    tmp_path.replace(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    src_group = parser.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--src", type=Path, help="HF checkpoint dir or safetensors shard containing visual.*")
    src_group.add_argument("--hgn", type=Path, help="Halogen HGN1 v2 vision file (qwen38-flash-next-vision.hgn)")
    parser.add_argument("--out", type=Path, required=True, help="Output safetensors path (e.g. parameter/vision.safetensors)")
    args = parser.parse_args()

    if args.hgn is not None:
        raw_tensors = load_from_hgn(args.hgn)
        source_kind = f"hgn:{args.hgn.name}"
    else:
        raw_tensors = load_from_safetensors(args.src)
        source_kind = f"safetensors:{args.src.name}"

    if len(raw_tensors) != 333:
        raise ValueError(f"Expected 333 source visual tensors, found {len(raw_tensors)}")

    converted = convert_tensors(raw_tensors)
    write_safetensors(
        args.out,
        converted,
        metadata={"format": "pt", "source": source_kind, "arch": "qwen3.8-flash-next-vision"},
    )
    total_mb = args.out.stat().st_size / (1024 * 1024)
    print(f"Wrote {len(converted)} tensors to {args.out} ({total_mb:.2f} MiB) from {source_kind}")


if __name__ == "__main__":
    main()
