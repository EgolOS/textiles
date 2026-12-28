#!/usr/bin/env python3
"""Standalone Loom 0.3.0 hardware parity & microbench suite for kernels/.

Links canonical kernel modules verbatim via `--library=...` (mirroring how
Halogen links `model.json` libraries), validates exact numerical parity against
the coupled Python packers in `kernels/packers/`, and benchmarks cold-DRAM
throughput via `loom-benchmark --measure=dispatch_complete`.

Usage (on a host with Loom 0.3.0 binaries, e.g. frame inside resource-queue):
  python3 kernels/tests/run_kernel_suite.py --loom-bin '/arboretum/zaya-loom.*' --mode opt
  python3 kernels/tests/run_kernel_suite.py --loom-bin '/arboretum/zaya-loom.*' --mode all --target amdgpu:gfx1151
"""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO_ROOT))

from kernels.packers.bf16_n16 import bf16_u16_to_f32, f32_to_bf16_u16
from kernels.packers.lds12_ht5 import (
    decode_ht12_np,
    make_ht12_codebook,
    make_ht12_shared_signs,
    pack_ht_msb_u32,
    wht_block_np,
)
from kernels.packers.q4_0 import dequantize_q4_0_aligned, quantize_q4_0_aligned
from kernels.packers.q4_k import q4k_decode_matrix, q4k_encode_matrix


def gen_bf16_wmma_case(work: Path) -> dict:
    M, K, N = 512, 2048, 2048
    rng = np.random.default_rng(101)
    x_f32 = rng.normal(0.0, 0.25, size=(M, K)).astype(np.float32)
    w_f32 = rng.normal(0.0, 0.25, size=(N, K)).astype(np.float32)
    b_f32 = rng.normal(0.0, 0.1, size=(N,)).astype(np.float32)
    x_u16 = f32_to_bf16_u16(x_f32)
    w_u16 = f32_to_bf16_u16(w_f32)
    b_u16 = f32_to_bf16_u16(b_f32)
    ref_f32 = (bf16_u16_to_f32(x_u16) @ bf16_u16_to_f32(w_u16).T) + bf16_u16_to_f32(b_u16)[None, :]
    ref_bf16_f32 = bf16_u16_to_f32(f32_to_bf16_u16(ref_f32))

    # Store as int32 views (2 BF16 per i32) so tensor<Nxi32> loads cleanly in Loom check.case.
    x_i32 = x_u16.view(np.int32).reshape(-1)
    w_i32 = w_u16.view(np.int32).reshape(-1)
    b_i32 = b_u16.view(np.int32).reshape(-1)
    np.save(work / "bf16_x.npy", x_i32)
    np.save(work / "bf16_w.npy", w_i32)
    np.save(work / "bf16_b.npy", b_i32)

    n_out_i32 = (M * N) // 2
    loom = f"""
amdgpu.target<gfx11-generic> @tensor_projection_tiled_rdna3
amdgpu.target<gfx11-generic> @test_bf16_w32 {{subgroup_size = 32}}

template.decl @linear.bf16_wmma_64x128_k64(%rows: index, %inputs: index, %outputs: index, %group_size: index, %has_bias: i1, %apply_gelu: i1, %output_layout: encoding<layout>, %input: buffer, %weight: buffer, %bias: buffer, %output: buffer)

kernel.def target(@test_bf16_w32) @test_bf16_wmma() {{
  %rt = index.constant {M // 64} : index
  %ot = index.constant {N // 128} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%rt, %ot, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%in: buffer, %w: buffer, %b: buffer, %out: buffer) {{
  %rows = index.constant {M} : index
  %inputs = index.constant {K} : index
  %outputs = index.constant {N} : index
  %grp = index.constant 8 : index
  %has_bias = scalar.constant true : i1
  %gelu = scalar.constant false : i1
  %lay = encoding.layout.dense : encoding<layout>
  template.apply<@linear.bf16_wmma_64x128_k64>(%rows, %inputs, %outputs, %grp, %has_bias, %gelu, %lay, %in, %w, %b, %out) : (index, index, index, index, i1, i1, encoding<layout>, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_bf16_wmma_parity {{
  %x = check.file.read.npy path("{work / 'bf16_x.npy'}") : tensor<{x_i32.size}xi32>
  %w = check.file.read.npy path("{work / 'bf16_w.npy'}") : tensor<{w_i32.size}xi32>
  %b = check.file.read.npy path("{work / 'bf16_b.npy'}") : tensor<{b_i32.size}xi32>
  %out = check.generate.fill value(0) : tensor<{n_out_i32}xi32>
  kernel.launch @test_bf16_wmma(%x, %w, %b, %out) : (tensor<{x_i32.size}xi32>, tensor<{w_i32.size}xi32>, tensor<{b_i32.size}xi32>, tensor<{n_out_i32}xi32>)
  check.file.write.npy value(%out) path("bf16_out.npy") mode(always) : tensor<{n_out_i32}xi32>
  check.return
}}

check.case public @bench_bf16_wmma_case {{
  %x = check.file.read.npy path("{work / 'bf16_x.npy'}") : tensor<{x_i32.size}xi32>
  %w = check.file.read.npy path("{work / 'bf16_w.npy'}") : tensor<{w_i32.size}xi32>
  %b = check.file.read.npy path("{work / 'bf16_b.npy'}") : tensor<{b_i32.size}xi32>
  %out = check.generate.fill value(0) : tensor<{n_out_i32}xi32>
  kernel.launch @test_bf16_wmma(%x, %w, %b, %out) : (tensor<{x_i32.size}xi32>, tensor<{w_i32.size}xi32>, tensor<{b_i32.size}xi32>, tensor<{n_out_i32}xi32>)
  check.return
}}

check.benchmark<@bench_bf16_wmma_case> @bench_bf16_wmma {{}}
"""
    p = work / "test_bf16_wmma.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_u16 = np.load(work / "bf16_out.npy").view(np.uint16).reshape(M, N)
        got_f32 = bf16_u16_to_f32(got_u16)
        diff = np.abs(got_f32 - ref_bf16_f32)
        max_abs = float(diff.max())
        snr = float(10.0 * np.log10(np.mean(ref_bf16_f32 ** 2) / max(np.mean(diff ** 2), 1e-30)))
        assert max_abs <= 0.25 and snr > 40.0, f"bf16_wmma mismatch: max_abs={max_abs}, snr={snr:.1f} dB"
        return f"max_abs={max_abs:.4g}, SNR={snr:.1f} dB"

    return {
        "name": "linear/bf16_wmma (64x128 k64)",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/motif/linear_tiled.loom", REPO_ROOT / "kernels/linear/bf16_wmma.loom"],
        "test_cases": ["@test_bf16_wmma_parity"],
        "verify": verify,
        "flops": 2 * M * K * N,
        "bytes": (M * K + N * K + M * N) * 2,
    }


def gen_q4_0_case(work: Path) -> dict:
    M, K, T = 4096, 4096, 1
    rng = np.random.default_rng(102)
    x = rng.normal(0.0, 0.5, size=(T, K)).astype(np.float32)
    w = rng.normal(0.0, 0.25, size=(M, K)).astype(np.float32)
    codes, scales = quantize_q4_0_aligned(w)
    w_rec = dequantize_q4_0_aligned(codes, scales)
    ref = (x @ w_rec.T).astype(np.float32)

    x_flat = x.reshape(-1)
    c_i8 = codes.view(np.int8).reshape(-1)
    s_i8 = scales.view(np.int8).reshape(-1)
    np.save(work / "q4_0_x.npy", x_flat)
    np.save(work / "q4_0_codes.npy", c_i8)
    np.save(work / "q4_0_scales.npy", s_i8)

    loom = f"""
amdgpu.target<gfx11-generic> @test_q4_0_w32 {{subgroup_size = 32}}

template.decl @linear.q4_0_gemv_mt1(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %out: buffer)

kernel.def target(@test_q4_0_w32) @test_q4_0_gemv() {{
  %rt = index.constant {M // 4} : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%rt, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %codes: buffer, %scales: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.q4_0_gemv_mt1>(%M, %K, %T, %rb, %x, %codes, %scales, %out) : (index, index, index, i1, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_q4_0_parity {{
  %x = check.file.read.npy path("{work / 'q4_0_x.npy'}") : tensor<{x_flat.size}xf32>
  %codes = check.file.read.npy path("{work / 'q4_0_codes.npy'}") : tensor<{c_i8.size}xi8>
  %scales = check.file.read.npy path("{work / 'q4_0_scales.npy'}") : tensor<{s_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_0_gemv(%x, %codes, %scales, %out) : (tensor<{x_flat.size}xf32>, tensor<{c_i8.size}xi8>, tensor<{s_i8.size}xi8>, tensor<{T * M}xf32>)
  check.file.write.npy value(%out) path("q4_0_out.npy") mode(always) : tensor<{T * M}xf32>
  check.return
}}

check.case public @bench_q4_0_case {{
  %x = check.file.read.npy path("{work / 'q4_0_x.npy'}") : tensor<{x_flat.size}xf32>
  %codes = check.file.read.npy path("{work / 'q4_0_codes.npy'}") : tensor<{c_i8.size}xi8>
  %scales = check.file.read.npy path("{work / 'q4_0_scales.npy'}") : tensor<{s_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_0_gemv(%x, %codes, %scales, %out) : (tensor<{x_flat.size}xf32>, tensor<{c_i8.size}xi8>, tensor<{s_i8.size}xi8>, tensor<{T * M}xf32>)
  check.return
}}

check.benchmark<@bench_q4_0_case> @bench_q4_0 {{}}
"""
    p = work / "test_q4_0.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got = np.load(work / "q4_0_out.npy").reshape(T, M)
        max_abs = float(np.max(np.abs(got - ref)))
        assert max_abs < 1.0e-3, f"q4_0 mismatch: max_abs={max_abs}"
        return f"max_abs={max_abs:.2e}"

    return {
        "name": "linear/q4_0 (mt1 GEMV)",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/linear/q4_0.loom"],
        "test_cases": ["@test_q4_0_parity"],
        "verify": verify,
        "bytes": codes.nbytes + scales.nbytes + x.nbytes + ref.nbytes,
    }


def gen_q4_k_case(work: Path) -> dict:
    M, K, T = 4096, 4096, 1
    rng = np.random.default_rng(103)
    x = rng.normal(0.0, 0.5, size=(T, K)).astype(np.float32)
    w = rng.normal(0.0, 0.25, size=(M, K)).astype(np.float32)
    w_q4k = q4k_encode_matrix(w)
    w_rec = q4k_decode_matrix(w_q4k, M, K)
    ref = (x @ w_rec.T).astype(np.float32)

    x_flat = x.reshape(-1)
    w_i8 = w_q4k.view(np.int8).reshape(-1)
    np.save(work / "q4_k_x.npy", x_flat)
    np.save(work / "q4_k_w.npy", w_i8)

    loom = f"""
amdgpu.target<gfx11-generic> @test_q4_k_w32 {{subgroup_size = 32}}

template.decl @linear.q4_k_gemv_ks4_2r(%out_dim: index, %in_dim: index, %tokens: index, %groups: index, %round_bf16: i1, %x: buffer, %w: buffer, %out: buffer)
template.decl @linear.q4_k_gemv_p160_4r(%out_dim: index, %in_dim: index, %tokens: index, %groups: index, %round_bf16: i1, %x: buffer, %w: buffer, %out: buffer)

kernel.def target(@test_q4_k_w32) @test_q4_k_ks4_2r() {{
  %rg = index.constant {M // 2} : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%rg, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  %G = index.constant 1 : index
  %rb = scalar.constant false : i1
  template.apply<@linear.q4_k_gemv_ks4_2r>(%M, %K, %T, %G, %rb, %x, %w, %out) : (index, index, index, index, i1, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_q4_k_w32) @test_q4_k_p160_4r() {{
  %pg = index.constant 160 : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%pg, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %w: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  %G = index.constant 1 : index
  %rb = scalar.constant false : i1
  template.apply<@linear.q4_k_gemv_p160_4r>(%M, %K, %T, %G, %rb, %x, %w, %out) : (index, index, index, index, i1, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_q4_k_ks4_parity {{
  %x = check.file.read.npy path("{work / 'q4_k_x.npy'}") : tensor<{x_flat.size}xf32>
  %w = check.file.read.npy path("{work / 'q4_k_w.npy'}") : tensor<{w_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_k_ks4_2r(%x, %w, %out) : (tensor<{x_flat.size}xf32>, tensor<{w_i8.size}xi8>, tensor<{T * M}xf32>)
  check.file.write.npy value(%out) path("q4_k_ks4_out.npy") mode(always) : tensor<{T * M}xf32>
  check.return
}}

check.case public @test_q4_k_p160_parity {{
  %x = check.file.read.npy path("{work / 'q4_k_x.npy'}") : tensor<{x_flat.size}xf32>
  %w = check.file.read.npy path("{work / 'q4_k_w.npy'}") : tensor<{w_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_k_p160_4r(%x, %w, %out) : (tensor<{x_flat.size}xf32>, tensor<{w_i8.size}xi8>, tensor<{T * M}xf32>)
  check.file.write.npy value(%out) path("q4_k_p160_out.npy") mode(always) : tensor<{T * M}xf32>
  check.return
}}

check.case public @bench_q4_k_ks4_case {{
  %x = check.file.read.npy path("{work / 'q4_k_x.npy'}") : tensor<{x_flat.size}xf32>
  %w = check.file.read.npy path("{work / 'q4_k_w.npy'}") : tensor<{w_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_k_ks4_2r(%x, %w, %out) : (tensor<{x_flat.size}xf32>, tensor<{w_i8.size}xi8>, tensor<{T * M}xf32>)
  check.return
}}

check.case public @bench_q4_k_p160_case {{
  %x = check.file.read.npy path("{work / 'q4_k_x.npy'}") : tensor<{x_flat.size}xf32>
  %w = check.file.read.npy path("{work / 'q4_k_w.npy'}") : tensor<{w_i8.size}xi8>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_q4_k_p160_4r(%x, %w, %out) : (tensor<{x_flat.size}xf32>, tensor<{w_i8.size}xi8>, tensor<{T * M}xf32>)
  check.return
}}

check.benchmark<@bench_q4_k_ks4_case> @bench_q4_k_ks4 {{}}
check.benchmark<@bench_q4_k_p160_case> @bench_q4_k_p160 {{}}
"""
    p = work / "test_q4_k.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_ks4 = np.load(work / "q4_k_ks4_out.npy").reshape(T, M)
        got_p160 = np.load(work / "q4_k_p160_out.npy").reshape(T, M)
        e_ks4 = float(np.max(np.abs(got_ks4 - ref)))
        e_p160 = float(np.max(np.abs(got_p160 - ref)))
        assert e_ks4 < 2.0e-3 and e_p160 < 2.0e-3, f"q4_k mismatch: ks4={e_ks4}, p160={e_p160}"
        return f"ks4 max_abs={e_ks4:.2e}, p160 max_abs={e_p160:.2e}"

    return {
        "name": "linear/q4_k (ks4_2r + p160_4r)",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/linear/q4_k.loom"],
        "test_cases": ["@test_q4_k_ks4_parity", "@test_q4_k_p160_parity"],
        "verify": verify,
        "bytes": w_q4k.nbytes + x.nbytes + ref.nbytes,
    }


def gen_lds12_ht5_wht_case(work: Path) -> dict:
    M, K, T = 4096, 4096, 1
    rng = np.random.default_rng(104)
    cb_f32, _ = make_ht12_codebook()
    su128, _ = make_ht12_shared_signs()
    x_raw = rng.normal(0.0, 0.5, size=(T, K)).astype(np.float32)
    x_wht_ref = wht_block_np(x_raw.reshape(T, K // 128, 128) * su128[None, None, :], 128).reshape(T, K)

    codes_u8 = rng.integers(0, 32, size=(M, K), dtype=np.uint8)
    packed_u32 = pack_ht_msb_u32(codes_u8, bits=5)
    scales = rng.uniform(0.05, 0.25, size=(M,)).astype(np.float32)
    w_rec = decode_ht12_np(codes_u8, cb_f32, bits=5) * scales[:, None]
    y_ref = (x_wht_ref @ w_rec.T).astype(np.float32)

    x_raw_flat = x_raw.reshape(-1)
    x_wht_flat = x_wht_ref.reshape(-1)
    c_i32 = packed_u32.view(np.int32).reshape(-1)
    np.save(work / "ht5_x_raw.npy", x_raw_flat)
    np.save(work / "ht5_su128.npy", su128)
    np.save(work / "ht5_x_wht.npy", x_wht_flat)
    np.save(work / "ht5_codes.npy", c_i32)
    np.save(work / "ht5_scales.npy", scales)
    np.save(work / "ht5_cb.npy", cb_f32)

    loom = f"""
amdgpu.target<gfx11-generic> @test_ht5_w32 {{subgroup_size = 32}}

template.decl @transform.wht128_sign(%K: index, %T: index, %x: buffer, %su: buffer, %out: buffer)
template.decl @linear.lds12_ht5_gemv_mt1(%M: index, %K: index, %T: index, %round_bf16: i1, %x: buffer, %codes: buffer, %scales: buffer, %cb: buffer, %out: buffer)

kernel.def target(@test_ht5_w32) @test_wht128() {{
  %k128 = index.constant {K // 128} : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 128 : index
  kernel.launch.config workgroups(%k128, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %su: buffer, %out: buffer) {{
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  template.apply<@transform.wht128_sign>(%K, %T, %x, %su, %out) : (index, index, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_ht5_w32) @test_ht5_gemv() {{
  %rt = index.constant {M // 8} : index
  %tt = index.constant {T} : index
  %c1 = index.constant 1 : index
  %th = index.constant 256 : index
  kernel.launch.config workgroups(%rt, %tt, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%x: buffer, %codes: buffer, %scales: buffer, %cb: buffer, %out: buffer) {{
  %M = index.constant {M} : index
  %K = index.constant {K} : index
  %T = index.constant {T} : index
  %rb = scalar.constant false : i1
  template.apply<@linear.lds12_ht5_gemv_mt1>(%M, %K, %T, %rb, %x, %codes, %scales, %cb, %out) : (index, index, index, i1, buffer, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_wht128_parity {{
  %x = check.file.read.npy path("{work / 'ht5_x_raw.npy'}") : tensor<{x_raw_flat.size}xf32>
  %su = check.file.read.npy path("{work / 'ht5_su128.npy'}") : tensor<128xf32>
  %out = check.generate.fill value(0.0) : tensor<{x_raw_flat.size}xf32>
  kernel.launch @test_wht128(%x, %su, %out) : (tensor<{x_raw_flat.size}xf32>, tensor<128xf32>, tensor<{x_raw_flat.size}xf32>)
  check.file.write.npy value(%out) path("wht128_out.npy") mode(always) : tensor<{x_raw_flat.size}xf32>
  check.return
}}

check.case public @test_ht5_parity {{
  %x = check.file.read.npy path("{work / 'ht5_x_wht.npy'}") : tensor<{x_wht_flat.size}xf32>
  %codes = check.file.read.npy path("{work / 'ht5_codes.npy'}") : tensor<{c_i32.size}xi32>
  %scales = check.file.read.npy path("{work / 'ht5_scales.npy'}") : tensor<{M}xf32>
  %cb = check.file.read.npy path("{work / 'ht5_cb.npy'}") : tensor<4096xf32>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_ht5_gemv(%x, %codes, %scales, %cb, %out) : (tensor<{x_wht_flat.size}xf32>, tensor<{c_i32.size}xi32>, tensor<{M}xf32>, tensor<4096xf32>, tensor<{T * M}xf32>)
  check.file.write.npy value(%out) path("ht5_out.npy") mode(always) : tensor<{T * M}xf32>
  check.return
}}

check.case public @bench_ht5_case {{
  %x = check.file.read.npy path("{work / 'ht5_x_wht.npy'}") : tensor<{x_wht_flat.size}xf32>
  %codes = check.file.read.npy path("{work / 'ht5_codes.npy'}") : tensor<{c_i32.size}xi32>
  %scales = check.file.read.npy path("{work / 'ht5_scales.npy'}") : tensor<{M}xf32>
  %cb = check.file.read.npy path("{work / 'ht5_cb.npy'}") : tensor<4096xf32>
  %out = check.generate.fill value(0.0) : tensor<{T * M}xf32>
  kernel.launch @test_ht5_gemv(%x, %codes, %scales, %cb, %out) : (tensor<{x_wht_flat.size}xf32>, tensor<{c_i32.size}xi32>, tensor<{M}xf32>, tensor<4096xf32>, tensor<{T * M}xf32>)
  check.return
}}

check.benchmark<@bench_ht5_case> @bench_ht5 {{}}
"""
    p = work / "test_lds12_ht5_wht.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_wht = np.load(work / "wht128_out.npy").reshape(T, K)
        got_ht5 = np.load(work / "ht5_out.npy").reshape(T, M)
        e_wht = float(np.max(np.abs(got_wht - x_wht_ref)))
        e_ht5 = float(np.max(np.abs(got_ht5 - y_ref)))
        assert e_wht < 1.0e-5 and e_ht5 < 2.0e-3, f"ht5/wht mismatch: wht={e_wht}, ht5={e_ht5}"
        return f"wht128 max_abs={e_wht:.2e}, ht5 max_abs={e_ht5:.2e}"

    return {
        "name": "norm_rope/wht + linear/lds12_ht5",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/norm_rope/wht.loom", REPO_ROOT / "kernels/linear/lds12_ht5.loom"],
        "test_cases": ["@test_wht128_parity", "@test_ht5_parity"],
        "verify": verify,
        "bytes": packed_u32.nbytes + scales.nbytes + cb_f32.nbytes + x_wht_ref.nbytes + y_ref.nbytes,
    }


def gen_mhc4_and_fork_case(work: Path) -> dict:
    rows, iters = 16, 20
    rng = np.random.default_rng(105)
    mix = rng.normal(0.0, 0.5, size=(rows, 32)).astype(np.float32)
    mix[:, 24] = rng.uniform(0.5, 1.5, size=(rows,)).astype(np.float32)
    scale = np.array([0.8, 0.9, 1.1], dtype=np.float32)
    base = rng.normal(0.0, 0.2, size=(24,)).astype(np.float32)
    eps = 1.0e-6
    ref = np.zeros((rows, 24), dtype=np.float32)
    for r in range(rows):
        inv = mix[r, 24]
        zp = mix[r, 0:4] * (scale[0] * inv) + base[0:4]
        ref[r, 0:4] = 1.0 / (1.0 + np.exp(-zp)) + eps
        zq = mix[r, 4:8] * (scale[1] * inv) + base[4:8]
        ref[r, 4:8] = 2.0 / (1.0 + np.exp(-zq))
        c = (mix[r, 8:24] * (scale[2] * inv) + base[8:24]).reshape(4, 4)
        c = c - c.max(axis=1, keepdims=True)
        e = np.exp(c)
        m = e / e.sum(axis=1, keepdims=True) + eps
        m = m / (m.sum(axis=0, keepdims=True) + eps)
        for _ in range(1, iters):
            m = m / (m.sum(axis=1, keepdims=True) + eps)
            m = m / (m.sum(axis=0, keepdims=True) + eps)
        ref[r, 8:24] = m.reshape(16)

    mix_flat = mix.reshape(-1)
    np.save(work / "mhc4_mix.npy", mix_flat)
    np.save(work / "mhc4_scale.npy", scale)
    np.save(work / "mhc4_base.npy", base)

    # Recurrent fork test (span 0 non-speculative preserves [16..24); span 1 speculative overwrites all)
    vec4_count = 64
    skip_lo, skip_hi = 16, 24
    slot_bytes = vec4_count * 16
    meta = np.zeros(4 + 2 * 9, dtype=np.int32)
    meta[0] = 2
    meta[4 + 1], meta[4 + 3], meta[4 + 6] = 10, 0, 0
    meta[4 + 9 + 1], meta[4 + 9 + 3], meta[4 + 9 + 6] = 20, 1, 4
    origins = np.zeros((4, 5), dtype=np.int64)
    origins[0] = [0, slot_bytes, 0, 10, 0]
    origins[1] = [2 * slot_bytes, 3 * slot_bytes, 0, 20, 0]
    arena = np.zeros((4, vec4_count, 4), dtype=np.int32)
    arena[0], arena[1], arena[2], arena[3] = 111, 222, 333, 444
    arena_ref = arena.copy()
    arena_ref[1, :skip_lo] = 111
    arena_ref[1, skip_hi:] = 111
    arena_ref[3, :] = 333

    origins_i32 = origins.view(np.int32).reshape(-1)
    arena_flat = arena.reshape(-1)
    np.save(work / "fork_meta.npy", meta)
    np.save(work / "fork_origins.npy", origins_i32)
    np.save(work / "fork_arena.npy", arena_flat)

    loom = f"""
amdgpu.target<gfx11-generic> @test_sys_w32 {{subgroup_size = 32}}

template.decl @mhc4.split_sinkhorn(%rows: index, %iters: index, %mix: buffer, %scale: buffer, %base: buffer, %out: buffer)
template.decl @runtime.recurrent_fork(%spans: index, %max_rows: index, %vec4_count: index, %skip_lo: index, %skip_hi: index, %meta: buffer, %origins: buffer, %arena: buffer)

kernel.def target(@test_sys_w32) @test_mhc4() {{
  %rows = index.constant {rows} : index
  %c1 = index.constant 1 : index
  %th = index.constant 32 : index
  kernel.launch.config workgroups(%rows, %c1, %c1) workgroup_size(%th, %c1, %c1) : index
}} launch(%mix: buffer, %scale: buffer, %base: buffer, %out: buffer) {{
  %rows = index.constant {rows} : index
  %iters = index.constant {iters} : index
  template.apply<@mhc4.split_sinkhorn>(%rows, %iters, %mix, %scale, %base, %out) : (index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

kernel.def target(@test_sys_w32) @test_fork() {{
  %n = index.constant 256 : index
  %sp = index.constant 2 : index
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%n, %sp, %c1) workgroup_size(%n, %c1, %c1) : index
}} launch(%meta: buffer, %origins: buffer, %arena: buffer) {{
  %spans = index.constant 2 : index
  %max_rows = index.constant 4 : index
  %vc = index.constant {vec4_count} : index
  %slo = index.constant {skip_lo} : index
  %shi = index.constant {skip_hi} : index
  template.apply<@runtime.recurrent_fork>(%spans, %max_rows, %vc, %slo, %shi, %meta, %origins, %arena) : (index, index, index, index, index, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_mhc4_parity {{
  %mix = check.file.read.npy path("{work / 'mhc4_mix.npy'}") : tensor<{mix_flat.size}xf32>
  %scale = check.file.read.npy path("{work / 'mhc4_scale.npy'}") : tensor<3xf32>
  %base = check.file.read.npy path("{work / 'mhc4_base.npy'}") : tensor<24xf32>
  %out = check.generate.fill value(0.0) : tensor<{rows * 24}xf32>
  kernel.launch @test_mhc4(%mix, %scale, %base, %out) : (tensor<{mix_flat.size}xf32>, tensor<3xf32>, tensor<24xf32>, tensor<{rows * 24}xf32>)
  check.file.write.npy value(%out) path("mhc4_out.npy") mode(always) : tensor<{rows * 24}xf32>
  check.return
}}

check.case public @test_fork_parity {{
  %meta = check.file.read.npy path("{work / 'fork_meta.npy'}") : tensor<{meta.size}xi32>
  %origins = check.file.read.npy path("{work / 'fork_origins.npy'}") : tensor<{origins_i32.size}xi32>
  %arena = check.file.read.npy path("{work / 'fork_arena.npy'}") : tensor<{arena_flat.size}xi32>
  kernel.launch @test_fork(%meta, %origins, %arena) : (tensor<{meta.size}xi32>, tensor<{origins_i32.size}xi32>, tensor<{arena_flat.size}xi32>)
  check.file.write.npy value(%arena) path("fork_out.npy") mode(always) : tensor<{arena_flat.size}xi32>
  check.return
}}
"""
    p = work / "test_mhc4_fork.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_mhc4 = np.load(work / "mhc4_out.npy").reshape(rows, 24)
        e_mhc4 = float(np.max(np.abs(got_mhc4 - ref)))
        assert e_mhc4 < 1.0e-4, f"mhc4 mismatch: max_abs={e_mhc4}"
        got_arena = np.load(work / "fork_out.npy").reshape(4, vec4_count, 4)
        assert np.array_equal(got_arena, arena_ref), "recurrent_fork bitwise mismatch"
        return f"mhc4 max_abs={e_mhc4:.2e}, recurrent_fork=BITWISE EXACT"

    return {
        "name": "norm_rope/mhc4 + runtime/recurrent_fork",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/norm_rope/mhc4.loom", REPO_ROOT / "kernels/runtime/recurrent_fork.loom"],
        "test_cases": ["@test_mhc4_parity", "@test_fork_parity"],
        "verify": verify,
    }


def gen_moe_route_sort_case(work: Path) -> dict:
    n_experts, tile_m, pairs, ng_cap = 128, 16, 1024, 512
    rng = np.random.default_rng(106)
    ids = rng.integers(0, n_experts, size=(pairs,), dtype=np.int32)
    np.save(work / "moe_ids.npy", ids)

    # Exact CPU reference for groups & group_count
    counts = np.bincount(ids, minlength=n_experts)
    ref_groups = []
    off = 0
    for e in range(n_experts):
        c = int(counts[e])
        for s in range(0, c, tile_m):
            ref_groups.append((e, off + s, min(tile_m, c - s)))
        off += c
    ref_ng = len(ref_groups)
    ref_groups_arr = np.array(ref_groups, dtype=np.int32)

    loom = f"""
amdgpu.target<gfx11-generic> @test_moe_w32 {{subgroup_size = 32}}

template.decl @moe.route_sort_tiled(%n_experts: index, %tile_m: index, %pairs: index, %ng_cap: index, %ids: buffer, %groups: buffer, %group_count: buffer, %route_list: buffer)

kernel.def target(@test_moe_w32) @test_moe_route_sort() {{
  %c1 = index.constant 1 : index
  %c512 = index.constant 512 : index
  kernel.launch.config workgroups(%c1, %c1, %c1) workgroup_size(%c512, %c1, %c1) : index
}} launch(%ids: buffer, %groups: buffer, %group_count: buffer, %route_list: buffer) {{
  %ne = index.constant {n_experts} : index
  %tm = index.constant {tile_m} : index
  %pr = index.constant {pairs} : index
  %nc = index.constant {ng_cap} : index
  template.apply<@moe.route_sort_tiled>(%ne, %tm, %pr, %nc, %ids, %groups, %group_count, %route_list) : (index, index, index, index, buffer, buffer, buffer, buffer)
  kernel.return
}}

check.case public @test_moe_route_sort_parity {{
  %ids = check.file.read.npy path("{work / 'moe_ids.npy'}") : tensor<{pairs}xi32>
  %groups = check.generate.fill value(0) : tensor<{ng_cap * 3}xi32>
  %gcnt = check.generate.fill value(0) : tensor<1xi32>
  %rlist = check.generate.fill value(-1) : tensor<{pairs}xi32>
  kernel.launch @test_moe_route_sort(%ids, %groups, %gcnt, %rlist) : (tensor<{pairs}xi32>, tensor<{ng_cap * 3}xi32>, tensor<1xi32>, tensor<{pairs}xi32>)
  check.file.write.npy value(%groups) path("moe_groups.npy") mode(always) : tensor<{ng_cap * 3}xi32>
  check.file.write.npy value(%gcnt) path("moe_gcnt.npy") mode(always) : tensor<1xi32>
  check.file.write.npy value(%rlist) path("moe_rlist.npy") mode(always) : tensor<{pairs}xi32>
  check.return
}}
"""
    p = work / "test_moe_route_sort.loom"
    p.write_text(loom, encoding="utf-8")

    def verify() -> str:
        got_ng = int(np.load(work / "moe_gcnt.npy")[0])
        got_groups = np.load(work / "moe_groups.npy").reshape(ng_cap, 3)[:got_ng]
        got_rlist = np.load(work / "moe_rlist.npy")
        assert got_ng == ref_ng, f"group_count mismatch: {got_ng} vs {ref_ng}"
        assert np.array_equal(got_groups, ref_groups_arr), "groups table mismatch"
        assert np.array_equal(np.sort(got_rlist), np.arange(pairs, dtype=np.int32)), "route_list not a permutation"
        # Every pair in each group must route to that group's expert
        for e, st, cnt in got_groups:
            assert np.all(ids[got_rlist[st : st + cnt]] == e), f"wrong expert in group {(e, st, cnt)}"
        return f"groups={got_ng}, exact permutation & expert grouping"

    return {
        "name": "moe/route_sort (tiled histogram+scatter)",
        "file": p,
        "libraries": [REPO_ROOT / "kernels/moe/route_sort.loom"],
        "test_cases": ["@test_moe_route_sort_parity"],
        "verify": verify,
    }


def resolve_loom_bin(pattern: str) -> Path:
    matches = sorted(glob.glob(pattern))
    if not matches:
        raise SystemExit(f"No Loom binary directory matches {pattern!r}")
    return Path(matches[-1])


def merge_for_benchmark(harness: Path, libraries: list[Path], out_path: Path) -> Path:
    """Merge libraries + benchmark harness into one module for loom-benchmark (which lacks --library)."""
    import re

    decl_re = re.compile(r"^\s*(?:template\.decl|target\.decl)\s+(@[^\s(]+)")
    defined_targets: set[str] = set()
    harness_txt = harness.read_text(encoding="utf-8")
    for m in re.finditer(r"^\s*amdgpu\.target<[^>]+>\s+(@[^\s{]+)", harness_txt, re.M):
        defined_targets.add(m.group(1))

    seen_decls: set[str] = set()
    chunks: list[str] = []
    for path in [*libraries, harness]:
        kept: list[str] = []
        for line in path.read_text(encoding="utf-8").splitlines():
            m = decl_re.match(line)
            if m:
                sym = m.group(1)
                if line.lstrip().startswith("target.decl") and sym in defined_targets:
                    continue
                if sym in seen_decls:
                    continue
                seen_decls.add(sym)
            kept.append(line)
        chunks.append("\n".join(kept))
    out_path.write_text("\n\n".join(chunks) + "\n", encoding="utf-8")
    return out_path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--loom-bin", default="/arboretum/zaya-loom.*", help="Path or glob to Loom bin dir")
    ap.add_argument("--mode", choices=["opt", "test", "bench", "all"], default="all")
    ap.add_argument("--target", default="amdgpu:gfx1151")
    args = ap.parse_args()

    loom_bin = resolve_loom_bin(args.loom_bin)
    loom_opt = str(loom_bin / "loom-opt")
    loom_test = str(loom_bin / "loom-test")
    loom_bench = str(loom_bin / "loom-benchmark")

    # Always verify each canonical kernel file parses & optimizes cleanly on its own.
    if args.mode in ("opt", "all"):
        for rel in sorted((REPO_ROOT / "kernels").rglob("*.loom")):
            subprocess.run([loom_opt, str(rel), "--output=/dev/null"], check=True)
        print("All canonical kernels/**/*.loom passed standalone loom-opt.")

    with tempfile.TemporaryDirectory(prefix="kernel_kit_suite_") as td:
        work = Path(td)
        cases = [
            gen_bf16_wmma_case(work),
            gen_q4_0_case(work),
            gen_q4_k_case(work),
            gen_lds12_ht5_wht_case(work),
            gen_mhc4_and_fork_case(work),
            gen_moe_route_sort_case(work),
        ]

        for meta in cases:
            print(f"\n=== {meta['name']} ===")
            lib_flags = [f"--library={p}" for p in meta["libraries"]]
            if args.mode in ("opt", "all"):
                subprocess.run([loom_opt, str(meta["file"]), "--output=/dev/null"], check=True)
                print("  loom-opt (harness): PASS")
            if args.mode in ("test", "all"):
                for tc in meta["test_cases"]:
                    subprocess.run(
                        [
                            loom_test,
                            str(meta["file"]),
                            *lib_flags,
                            f"--case={tc}",
                            "--device=amdgpu",
                            f"--target={args.target}",
                            f"--file-output-root={work}",
                        ],
                        check=True,
                        stdout=subprocess.DEVNULL,
                    )
                summary = meta["verify"]()
                print(f"  loom-test (--device=amdgpu): PASS ({summary})")
            if args.mode in ("bench", "all") and "bytes" in meta:
                out_json = work / f"{meta['file'].stem}.bench.json"
                bench_loom = merge_for_benchmark(
                    meta["file"], meta["libraries"], work / f"{meta['file'].stem}.merged.loom"
                )
                subprocess.run(
                    [
                        loom_bench,
                        str(bench_loom),
                        "--device=amdgpu",
                        f"--target={args.target}",
                        "--measure=dispatch_complete",
                        "--batch-size=16",
                        "--input-ring-count=3",
                        f"--output={out_json}",
                    ],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
                data = json.loads(out_json.read_text(encoding="utf-8"))
                for item in data.get("work_items", []):
                    name = item.get("name", "?")
                    p50_us = item["measurement"]["batch_timing_ns"]["p50"] / 1000.0 / 16.0
                    bw_gbs = (meta["bytes"] / 1e9) / (p50_us / 1e6)
                    extra = ""
                    if "flops" in meta:
                        tflops = (meta["flops"] / 1e12) / (p50_us / 1e6)
                        extra = f", {tflops:.2f} TF/s"
                    print(f"  bench {name}: p50={p50_us:.2f} us ({bw_gbs:.1f} GB/s{extra})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
