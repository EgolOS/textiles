#!/usr/bin/env python3
"""
Agnes-3.1-Pro -> Halogen Loom 0.3.0 Weight Packer (W4-N16K16 + Surgical-FP8-Residual).

Produces 14 GPU-ready safetensors files under <out>/parameter/:
  - io.safetensors               (~1.93 GB: embed_tokens BF16, lm_head FP8-blk64, final_hc FP8-blk64, yarn, PLE metadata)
  - dense.safetensors            (~3.09 GB: 56L W4-N16K16 G=256 input projections [GDN.qkv/z, QSA.q/k/v, shared.gu] +
                                            FP8-blk64 residual outputs/mHC4/L1-PLE/QSA-indexer + BF16 routers/a/b/inject + F32 norms/conv)
  - experts_00_06.safetensors .. experts_49_55.safetensors (8 files x 7 layers = ~71.93 GB:
                                            W4-N16K16 Sylvester H_128 + 5-pt MSE INT4 MoE experts: gu G=256, dn G=128)
  - ple_ngram_{0..3}.safetensors (4 files x ~25.60 GB = ~102.40 GB: disk-backed BF16 PLE n-gram tables streamed via read_indirect)

Total resident in GPU pool: ~76.95 GB (71.67 GiB) -> fits stock halogen-flash-server:0.27.0 110 GB pool with +33.05 GB headroom.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

NUM_LAYERS = 56
QSA_LAYERS = {i for i in range(NUM_LAYERS) if i % 4 == 3}
PLE_LAYER = 1
NUM_EXPERTS = 512

MSE_ALPHAS = (1.0, 0.92, 0.85, 0.78, 0.72)


# ---- FP8 E4M3FN block-64 packer ----

def pack_fp8_blk64(W: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise block-64 FP8 E4M3FN quantization: codes [M,K] uint8, scales [M,K//64] float16."""
    Wf = W.detach().to(torch.float32).contiguous()
    M, K = Wf.shape
    assert M % 64 == 0 and K % 64 == 0, f"FP8-blk64 requires M,K % 64 == 0, got {(M, K)}"
    Wb = Wf.view(M, K // 64, 64)
    s_f16 = (Wb.abs().amax(dim=-1) / 448.0).clamp(min=1e-6).to(torch.float16)
    s_f32 = s_f16.to(torch.float32).unsqueeze(-1)
    q_u8 = (Wb / s_f32).nan_to_num(0.0).clamp(-448.0, 448.0).to(torch.float8_e4m3fn).view(torch.uint8).view(M, K).numpy().copy()
    return q_u8, s_f16.numpy().copy()


# ---- NemoChonk W4-N16K16 (Sylvester H_128 + 5-pt MSE INT4 [-7,7]) packer ----

def _h128_matrix_f32() -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float32)
    for _ in range(7):
        H = np.block([[H, H], [H, -H]])
    return H / np.float32(np.sqrt(128.0))


_H128_MAT = None


def pack_w4_n16k16_numpy(W: torch.Tensor, G: int) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy fallback packer for NemoChonk W4-N16K16 (bit-exact with libw4n16_pack_hip.so)."""
    global _H128_MAT
    if _H128_MAT is None:
        _H128_MAT = _h128_matrix_f32()
    is_2d = W.ndim == 2
    W3 = W.unsqueeze(0) if is_2d else W
    E, M, K = W3.shape
    assert M % 16 == 0 and K % G == 0 and G in (128, 256)
    n16 = M // 16
    nkg = K // G
    ksteps = G // 16

    Wf = W3.detach().to(torch.bfloat16).to(torch.float32).numpy()
    W_rot = (Wf.reshape(-1, 128) @ _H128_MAT).reshape(E, M, nkg, G)
    amax = np.max(np.abs(W_rot), axis=-1, keepdims=True)

    best_err = np.full((E, M, nkg), np.inf, dtype=np.float32)
    best_sc_f16 = np.zeros((E, M, nkg), dtype=np.float16)
    for alpha in MSE_ALPHAS:
        sc_f16 = (amax[..., 0] * np.float32(alpha / 7.0)).astype(np.float16)
        sc_f32 = sc_f16.astype(np.float32)[..., None]
        inv = np.where(sc_f32 > 0, 1.0 / np.where(sc_f32 > 0, sc_f32, 1.0), 0.0).astype(np.float32)
        q = np.clip(np.rint(W_rot * inv), -7.0, 7.0)
        err = np.sum((W_rot - q * sc_f32) ** 2, axis=-1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_sc_f16 = np.where(better, sc_f16, best_sc_f16)

    sc_f32 = best_sc_f16.astype(np.float32)[..., None]
    inv = np.where(sc_f32 > 0, 1.0 / np.where(sc_f32 > 0, sc_f32, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.rint(W_rot * inv), -7.0, 7.0).astype(np.int32) & 0xF
    # Pack 8 nibbles -> 1 i32: [E, M, nkg, ksteps, 2, 8] -> [E, M, nkg, ksteps, 2]
    q8 = q.reshape(E, M, nkg, ksteps, 2, 8)
    words = np.zeros((E, M, nkg, ksteps, 2), dtype=np.uint32)
    for b in range(8):
        words |= q8[..., b].astype(np.uint32) << np.uint32(4 * b)
    wq = words.view(np.int32).reshape(E, n16, 16, nkg, ksteps, 2).transpose(0, 1, 3, 4, 2, 5).copy()
    wsc = best_sc_f16.reshape(E, n16, 16, nkg).transpose(0, 1, 3, 2).copy()
    if is_2d:
        return wq[0], wsc[0]
    return wq, wsc


class HipW4Packer:
    def __init__(self, lib_path: Path | None):
        self.lib = None
        if lib_path is not None and lib_path.exists():
            lib = ctypes.CDLL(str(lib_path))
            lib.hip_pack_w4n16.argtypes = [
                ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ]
            lib.hip_pack_w4n16.restype = ctypes.c_int
            self.lib = lib
            print(f"  Loaded HIP W4-N16K16 packer: {lib_path}", flush=True)
        else:
            print("  HIP packer not found; using pure-NumPy W4-N16K16 fallback", flush=True)

    def pack(self, W: torch.Tensor, G: int, chunk_e: int = 64) -> tuple[np.ndarray, np.ndarray]:
        if self.lib is None:
            return pack_w4_n16k16_numpy(W, G)
        is_2d = W.ndim == 2
        W3 = W.unsqueeze(0) if is_2d else W
        E, M, K = W3.shape
        assert M % 16 == 0 and K % G == 0 and G in (128, 256)
        n16 = M // 16
        nkg = K // G
        ksteps = G // 16

        wq_out = np.empty((E, n16, nkg, ksteps, 16, 2), dtype=np.int32)
        wsc_u16 = np.empty((E, n16, nkg, 16), dtype=np.uint16)
        for e0 in range(0, E, chunk_e):
            e1 = min(e0 + chunk_e, E)
            ec = e1 - e0
            bf16_u16 = np.ascontiguousarray(
                W3[e0:e1].detach().to(torch.bfloat16).contiguous().view(torch.uint16).numpy()
            )
            sub_wq = np.empty((ec, n16, nkg, ksteps, 16, 2), dtype=np.int32)
            sub_wsc = np.empty((ec, n16, nkg, 16), dtype=np.uint16)
            rc = self.lib.hip_pack_w4n16(
                bf16_u16.ctypes.data, sub_wq.ctypes.data, sub_wsc.ctypes.data,
                ec, M, K, G,
            )
            if rc != 0:
                raise RuntimeError(f"hip_pack_w4n16 failed with rc={rc} for shape={(ec, M, K)}, G={G}")
            wq_out[e0:e1] = sub_wq
            wsc_u16[e0:e1] = sub_wsc
        wsc_out = wsc_u16.view(np.float16)
        if is_2d:
            return wq_out[0], wsc_out[0]
        return wq_out, wsc_out


def build_yarn_inv_freq(head_dim=256, partial_rotary_factor=0.25, base=10000000.0, factor=4.0, orig_max=262144) -> np.ndarray:
    dim = int(head_dim * partial_rotary_factor)  # 64
    def find_correction_dim(num_rotations):
        return (dim * math.log(orig_max / (num_rotations * 2 * math.pi))) / (2 * math.log(base))
    low = max(math.floor(find_correction_dim(32.0)), 0)
    high = min(math.ceil(find_correction_dim(1.0)), dim - 1)
    if low == high:
        high += 0.001
    pos_freqs = base ** (np.arange(0, dim, 2, dtype=np.float64) / dim)
    inv_freq_extrap = 1.0 / pos_freqs
    inv_freq_interp = 1.0 / (factor * pos_freqs)
    linear_func = (np.arange(dim // 2, dtype=np.float64) - low) / (high - low)
    ramp = 1.0 - np.clip(linear_func, 0.0, 1.0)
    inv_freq = inv_freq_interp * (1.0 - ramp) + inv_freq_extrap * ramp
    return inv_freq.astype(np.float32)


class SourceLoader:
    def __init__(self, src_dir: Path, study_dir: Path | None = None):
        self.src_dir = src_dir
        idx_path = src_dir / "model.safetensors.index.json"
        if not idx_path.exists() and study_dir is not None:
            idx_path = study_dir / "meta" / "model.safetensors.index.json"
        self.idx_map = json.loads(idx_path.read_text())["weight_map"]
        self._handles: dict[str, object] = {}

    def get(self, key: str) -> torch.Tensor:
        fname = self.idx_map[key]
        if fname not in self._handles:
            if len(self._handles) >= 4:
                self.clear()
            self._handles[fname] = safe_open(str(self.src_dir / fname), framework="pt", device="cpu")
        return self._handles[fname].get_tensor(key)

    def clear(self):
        self._handles.clear()


def save_mixed_safetensors(path: Path, tensors: dict[str, torch.Tensor | np.ndarray]):
    """Save dict containing torch.Tensor (including BF16) and/or np.ndarray (u8/f16/f32/i32/i64)."""
    from safetensors.torch import save_file as save_pt_safetensors
    pt_dict = {}
    for k, v in tensors.items():
        if isinstance(v, torch.Tensor):
            pt_dict[k] = v.contiguous()
        else:
            arr = np.ascontiguousarray(v)
            pt_dict[k] = torch.from_numpy(arr)
    tmp = path.with_suffix(".safetensors.tmp")
    save_pt_safetensors(pt_dict, str(tmp))
    os.replace(tmp, path)
    sz = path.stat().st_size
    print(f"  Wrote {path.name} ({sz / 1e9:.3f} GB, {len(pt_dict)} tensors)", flush=True)


def pack_io(loader: SourceLoader, out_dir: Path):
    print("\n=== Stage 1: Packing io.safetensors ===", flush=True)
    t0 = time.time()
    tensors: dict[str, torch.Tensor | np.ndarray] = {}

    emb = loader.get("model.language_model.embed_tokens.weight").to(torch.bfloat16)
    assert tuple(emb.shape) == (248320, 2560)
    tensors["embed_tokens.weight"] = emb

    lm_c, lm_s = pack_fp8_blk64(loader.get("lm_head.weight"))
    tensors["lm_head.codes"] = lm_c
    tensors["lm_head.scales"] = lm_s

    tensors["final_hc.hc_norm"] = loader.get("model.language_model.hyper_connection_mixer.hc_norm.weight").to(torch.float32)
    fc, fs = pack_fp8_blk64(loader.get("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight"))
    tensors["final_hc.down.codes"] = fc
    tensors["final_hc.down.scales"] = fs
    fc, fs = pack_fp8_blk64(loader.get("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight"))
    tensors["final_hc.up.codes"] = fc
    tensors["final_hc.up.scales"] = fs

    tensors["yarn_inv_freq"] = build_yarn_inv_freq()

    ple_pfx = "model.language_model.layers.1.ple.ple_embedding"
    muls = loader.get(f"{ple_pfx}.layer_multipliers").to(torch.int64).numpy()
    primes = loader.get(f"{ple_pfx}.ngram_heads_vocab_sizes").to(torch.int64).numpy()
    offsets = loader.get(f"{ple_pfx}.ngram_heads_offsets").to(torch.int64).numpy()
    local_offsets = np.zeros(16, dtype=np.int64)
    for g in range(4):
        g_start = int(offsets[4 * g])
        for c in range(4):
            h = 4 * g + c
            local_offsets[h] = int(offsets[h]) - g_start
    tensors["ple.multipliers"] = muls
    tensors["ple.primes"] = primes
    tensors["ple.local_offsets"] = local_offsets

    loader.clear()
    save_mixed_safetensors(out_dir / "io.safetensors", tensors)
    print(f"  io.safetensors done in {time.time()-t0:.1f}s", flush=True)


def pack_dense(loader: SourceLoader, out_dir: Path, w4_packer: HipW4Packer):
    print("\n=== Stage 2: Packing dense.safetensors (56L W4-N16K16 inputs + Surgical-FP8 residual outputs) ===", flush=True)
    t0 = time.time()
    tensors: dict[str, torch.Tensor | np.ndarray] = {}

    for l in range(NUM_LAYERS):
        if 24 <= l <= 31:
            # Byte-for-byte identical copies of layers 20..23; llm.loom loops over l20..l23.
            continue
        src_p = f"model.language_model.layers.{l}"
        lp = f"l{l}"

        if l == PLE_LAYER:
            c, s = pack_fp8_blk64(loader.get(f"{src_p}.ple.key_proj.weight"))
            tensors["l1.ple.key_proj.codes"] = c
            tensors["l1.ple.key_proj.scales"] = s
            c, s = pack_fp8_blk64(loader.get(f"{src_p}.ple.value_proj.weight"))
            tensors["l1.ple.value_proj.codes"] = c
            tensors["l1.ple.value_proj.scales"] = s
            tensors["l1.ple.norm_key"] = loader.get(f"{src_p}.ple.norm_key.weight").to(torch.float32).reshape(4, 2560)
            tensors["l1.ple.norm_query"] = loader.get(f"{src_p}.ple.norm_query.weight").to(torch.float32).reshape(4, 2560)
            tensors["l1.ple.norm_conv"] = loader.get(f"{src_p}.ple.norm_conv.weight").to(torch.float32).reshape(4, 2560)
            tensors["l1.ple.conv1d"] = loader.get(f"{src_p}.ple.conv1d.weight").to(torch.float32).reshape(10240, 4)

        for hc_src, hc_dst in [("attn_hyper_connection", "attn_hc"), ("mlp_hyper_connection", "mlp_hc")]:
            tensors[f"{lp}.{hc_dst}.hc_norm"] = loader.get(f"{src_p}.{hc_src}.hc_norm.weight").to(torch.float32)
            c, s = pack_fp8_blk64(loader.get(f"{src_p}.{hc_src}.input_mix_weight_down.weight"))
            tensors[f"{lp}.{hc_dst}.down.codes"] = c
            tensors[f"{lp}.{hc_dst}.down.scales"] = s
            c, s = pack_fp8_blk64(loader.get(f"{src_p}.{hc_src}.input_mix_weight_up.weight"))
            tensors[f"{lp}.{hc_dst}.up.codes"] = c
            tensors[f"{lp}.{hc_dst}.up.scales"] = s
            tensors[f"{lp}.{hc_dst}.inject"] = loader.get(f"{src_p}.{hc_src}.block_inject_weight.weight").to(torch.bfloat16)

        if l not in QSA_LAYERS:
            # GDN input projections -> W4-N16K16 (G=256)
            for src_k, dst_k in [
                ("linear_attn.in_proj_qkv.weight", "gdn.qkv"),
                ("linear_attn.in_proj_z.weight", "gdn.z"),
            ]:
                wq, wsc = w4_packer.pack(loader.get(f"{src_p}.{src_k}"), G=256)
                tensors[f"{lp}.{dst_k}.wq"] = wq
                tensors[f"{lp}.{dst_k}.wsc"] = wsc
            # Residual-injecting GDN.out -> FP8-blk64
            c, s = pack_fp8_blk64(loader.get(f"{src_p}.linear_attn.out_proj.weight"))
            tensors[f"{lp}.gdn.out.codes"] = c
            tensors[f"{lp}.gdn.out.scales"] = s

            tensors[f"{lp}.gdn.a"] = loader.get(f"{src_p}.linear_attn.in_proj_a.weight").to(torch.bfloat16)
            tensors[f"{lp}.gdn.b"] = loader.get(f"{src_p}.linear_attn.in_proj_b.weight").to(torch.bfloat16)
            tensors[f"{lp}.gdn.conv1d"] = loader.get(f"{src_p}.linear_attn.conv1d.weight").to(torch.float32).reshape(10240, 4)
            tensors[f"{lp}.gdn.A_log"] = loader.get(f"{src_p}.linear_attn.A_log").to(torch.float32)
            tensors[f"{lp}.gdn.dt_bias"] = loader.get(f"{src_p}.linear_attn.dt_bias").to(torch.float32)
            tensors[f"{lp}.gdn.norm"] = loader.get(f"{src_p}.linear_attn.norm.weight").to(torch.float32)
        else:
            # QSA input projections -> W4-N16K16 (G=256)
            for src_k, dst_k in [
                ("self_attn.q_proj.weight", "qsa.q"),
                ("self_attn.k_proj.weight", "qsa.k"),
                ("self_attn.v_proj.weight", "qsa.v"),
            ]:
                wq, wsc = w4_packer.pack(loader.get(f"{src_p}.{src_k}"), G=256)
                tensors[f"{lp}.{dst_k}.wq"] = wq
                tensors[f"{lp}.{dst_k}.wsc"] = wsc
            # Indexer + Residual-injecting QSA.o -> FP8-blk64
            for src_k, dst_k in [
                ("self_attn.indexer.index_qk_proj.weight", "qsa.iqk"),
                ("self_attn.o_proj.weight", "qsa.o"),
            ]:
                c, s = pack_fp8_blk64(loader.get(f"{src_p}.{src_k}"))
                tensors[f"{lp}.{dst_k}.codes"] = c
                tensors[f"{lp}.{dst_k}.scales"] = s

            tensors[f"{lp}.qsa.q_norm"] = loader.get(f"{src_p}.self_attn.q_norm.weight").to(torch.float32)
            tensors[f"{lp}.qsa.k_norm"] = loader.get(f"{src_p}.self_attn.k_norm.weight").to(torch.float32)
            tensors[f"{lp}.qsa.iq_norm"] = loader.get(f"{src_p}.self_attn.indexer.q_layernorm.weight").to(torch.float32)
            tensors[f"{lp}.qsa.ik_norm"] = loader.get(f"{src_p}.self_attn.indexer.k_layernorm.weight").to(torch.float32)

        # MoE router (BF16) + Shared expert: fused gate_up -> W4-N16K16 (G=256), down -> FP8-blk64
        tensors[f"{lp}.moe.gate"] = loader.get(f"{src_p}.mlp.gate.weight").to(torch.bfloat16)
        sh_g = loader.get(f"{src_p}.mlp.shared_expert.gate_proj.weight")
        sh_u = loader.get(f"{src_p}.mlp.shared_expert.up_proj.weight")
        sh_gu = torch.cat([sh_g, sh_u], dim=0)
        wq, wsc = w4_packer.pack(sh_gu, G=256)
        tensors[f"{lp}.sh.gu.wq"] = wq
        tensors[f"{lp}.sh.gu.wsc"] = wsc
        c, s = pack_fp8_blk64(loader.get(f"{src_p}.mlp.shared_expert.down_proj.weight"))
        tensors[f"{lp}.sh.dn.codes"] = c
        tensors[f"{lp}.sh.dn.scales"] = s
        tensors[f"{lp}.sh.gate"] = loader.get(f"{src_p}.mlp.shared_expert_gate.weight").to(torch.bfloat16)

        loader.clear()
        if (l + 1) % 8 == 0:
            print(f"  dense packed layer {l+1}/{NUM_LAYERS} ({time.time()-t0:.1f}s)", flush=True)

    save_mixed_safetensors(out_dir / "dense.safetensors", tensors)
    print(f"  dense.safetensors done in {time.time()-t0:.1f}s", flush=True)


def pack_experts_w4(
    loader: SourceLoader,
    out_dir: Path,
    w4_packer: HipW4Packer,
    resume: bool,
    layer_range: tuple[int, int] | None = None,
):
    print("\n=== Stage 3: GPU-Packing NemoChonk W4-N16K16 MoE Experts (56 layers, 8 shards x 7L) ===", flush=True)
    t_all = time.time()
    for shard_idx in range(8):
        l0 = shard_idx * 7
        l1 = l0 + 7
        if layer_range is not None and (l1 <= layer_range[0] or l0 >= layer_range[1]):
            continue
        out_path = out_dir / f"experts_{l0:02d}_{l1-1:02d}.safetensors"
        if resume and out_path.exists():
            print(f"  SKIP existing {out_path.name}", flush=True)
            continue
        tensors: dict[str, np.ndarray] = {}
        for l in range(l0, l1):
            if 24 <= l <= 31:
                continue
            tl = time.time()
            src_p = f"model.language_model.layers.{l}"
            lp = f"l{l}"
            gu_w = loader.get(f"{src_p}.mlp.experts.gate_up_proj")
            gu_wq, gu_wsc = w4_packer.pack(gu_w, G=256, chunk_e=64)
            del gu_w
            loader.clear()

            dn_w = loader.get(f"{src_p}.mlp.experts.down_proj")
            dn_wq, dn_wsc = w4_packer.pack(dn_w, G=128, chunk_e=64)
            del dn_w
            loader.clear()

            tensors[f"{lp}.moe.gu.wq"] = gu_wq
            tensors[f"{lp}.moe.gu.wsc"] = gu_wsc
            tensors[f"{lp}.moe.dn.wq"] = dn_wq
            tensors[f"{lp}.moe.dn.wsc"] = dn_wsc
            print(
                f"  L{l:02d}: gu={gu_wq.nbytes/1e6:.1f}MB+{gu_wsc.nbytes/1e6:.1f}MB, "
                f"dn={dn_wq.nbytes/1e6:.1f}MB+{dn_wsc.nbytes/1e6:.1f}MB "
                f"({time.time()-tl:.1f}s, elapsed {(time.time()-t_all)/60:.1f}m)",
                flush=True,
            )
        save_mixed_safetensors(out_path, tensors)
        del tensors


def pack_ple_streaming(loader: SourceLoader, out_dir: Path, resume: bool):
    """Stream 128 source BF16 PLE shards directly into 4 head-group safetensors files (0 GB bulk RAM)."""
    print("\n=== Stage 4: Streaming 4 disk-backed PLE n-gram shards (102.4 GB BF16) ===", flush=True)
    t0 = time.time()
    src_dir = loader.src_dir
    ple_pfx = "model.language_model.layers.1.ple.ple_embedding"
    primes = loader.get(f"{ple_pfx}.ngram_heads_vocab_sizes").to(torch.int64).numpy()
    offsets = loader.get(f"{ple_pfx}.ngram_heads_offsets").to(torch.int64).numpy()
    loader.clear()

    shard_rows = 2500012
    row_bytes = 160 * 2  # 320 B/row

    shard_locs: list[tuple[Path, int, int]] = []
    for sh in range(128):
        key = f"{ple_pfx}.ngram_embedding.shard_{sh}.weight"
        sf_path = src_dir / loader.idx_map[key]
        with open(sf_path, "rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hdr_len))
        meta = hdr[key]
        assert meta["dtype"] == "BF16" and meta["shape"] == [shard_rows, 160], f"Unexpected shard {sh}: {meta}"
        data_start = 8 + hdr_len + meta["data_offsets"][0]
        shard_locs.append((sf_path, data_start, shard_rows))

    buf_size = 16 * 1024 * 1024
    for g in range(4):
        out_path = out_dir / f"ple_ngram_{g}.safetensors"
        if resume and out_path.exists():
            print(f"  SKIP existing {out_path.name}", flush=True)
            continue
        g_start = int(offsets[4 * g])
        g_end = int(offsets[4 * g + 3]) + int(primes[4 * g + 3])
        n_rows = g_end - g_start
        n_bytes = n_rows * row_bytes
        tkey = f"ple.ngram_table.{g}"
        hdr_obj = {tkey: {"dtype": "BF16", "shape": [n_rows, 160], "data_offsets": [0, n_bytes]}}
        hdr_bytes = json.dumps(hdr_obj, separators=(",", ":")).encode("utf-8")
        pad = (64 - ((8 + len(hdr_bytes)) % 64)) % 64
        hdr_bytes += b" " * pad

        tmp = out_path.with_suffix(".safetensors.tmp")
        tg = time.time()
        written = 0
        with open(tmp, "wb") as fout:
            fout.write(struct.pack("<Q", len(hdr_bytes)))
            fout.write(hdr_bytes)
            cur = g_start
            while cur < g_end:
                sh = cur // shard_rows
                loc = cur % shard_rows
                take = min(g_end - cur, shard_rows - loc)
                sf_path, data_start, _ = shard_locs[sh]
                byte_off = data_start + loc * row_bytes
                byte_len = take * row_bytes
                with open(sf_path, "rb") as fin:
                    fin.seek(byte_off)
                    rem = byte_len
                    while rem > 0:
                        chunk = fin.read(min(rem, buf_size))
                        if not chunk:
                            raise EOFError(f"Short read in {sf_path}")
                        fout.write(chunk)
                        rem -= len(chunk)
                        written += len(chunk)
                cur += take
        assert written == n_bytes
        os.replace(tmp, out_path)
        print(f"  Wrote {out_path.name} ({n_rows:,} rows, {n_bytes/1e9:.3f} GB) in {time.time()-tg:.1f}s", flush=True)

    rng = np.random.default_rng(42)
    for g in range(4):
        g_start = int(offsets[4 * g])
        g_end = int(offsets[4 * g + 3]) + int(primes[4 * g + 3])
        with safe_open(str(out_dir / f"ple_ngram_{g}.safetensors"), framework="pt", device="cpu") as fo:
            sl_out = fo.get_slice(f"ple.ngram_table.{g}")
            for _ in range(4):
                gr = int(rng.integers(g_start, g_end))
                sh = gr // shard_rows
                loc = gr % shard_rows
                key = f"{ple_pfx}.ngram_embedding.shard_{sh}.weight"
                with safe_open(str(src_dir / loader.idx_map[key]), framework="pt", device="cpu") as fs:
                    ref_row = fs.get_slice(key)[loc]
                got_row = sl_out[gr - g_start]
                assert torch.equal(got_row, ref_row), f"PLE spot-check mismatch at g={g}, gr={gr}"
    print(f"  PLE 4-file streaming + 16/16 bit-exact spot-check PASS ({time.time()-t0:.1f}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True, help="Path to Agnes-3.1-Pro HF checkpoint")
    ap.add_argument("--out", type=Path, required=True, help="Output package root (writes into <out>/parameter/)")
    ap.add_argument("--study-dir", type=Path, default=Path("/arboretum/agnes-3.1-pro-study"))
    ap.add_argument("--hip-lib", type=Path, default=Path("/arboretum/agnes-3.1-pro-study/libw4n16_pack_hip.so"))
    ap.add_argument("--only", choices=["all", "io", "dense", "experts", "ple", "io_dense_experts"], default="all")
    ap.add_argument("--resume", action="store_true", help="Skip already-written output shard files")
    args = ap.parse_args()

    param_dir = args.out / "parameter"
    param_dir.mkdir(parents=True, exist_ok=True)
    loader = SourceLoader(args.src, args.study_dir)
    w4_packer = HipW4Packer(args.hip_lib)

    if args.only in ("all", "io", "io_dense_experts"):
        pack_io(loader, param_dir)
    if args.only in ("all", "dense", "io_dense_experts"):
        pack_dense(loader, param_dir, w4_packer)
    if args.only in ("all", "experts", "io_dense_experts"):
        pack_experts_w4(loader, param_dir, w4_packer, args.resume)
    if args.only in ("all", "ple"):
        pack_ple_streaming(loader, param_dir, args.resume)
    print("\nALL REQUESTED PACKING STAGES COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
