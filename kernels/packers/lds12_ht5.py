"""LDS12-HT5 (12-bit Viterbi Gaussian codebook + WHT128) packer and exact decoder.

Coupled with:
  - kernels/linear/lds12_ht5.loom (@linear.lds12_ht5_gemv_mt1)
  - kernels/norm_rope/wht.loom (@transform.wht128_sign)
"""
from __future__ import annotations

import math
import numpy as np


def make_ht12_codebook() -> tuple[np.ndarray, np.ndarray]:
    """Deterministic 4096-entry exact inverse-CDF N(0,1) Gaussian codebook (f32 + f16)."""
    n_states = 4096
    qs = np.empty(n_states, dtype=np.float64)
    inv_s2 = 1.0 / math.sqrt(2.0)
    for i in range(n_states):
        u = (i + 0.5) / n_states
        lo, hi = -6.0, 6.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if 0.5 * math.erfc(-mid * inv_s2) < u:
                lo = mid
            else:
                hi = mid
        qs[i] = 0.5 * (lo + hi)
    perm = np.random.default_rng(0x517CC1B7).permutation(n_states)
    cb_f32 = np.ascontiguousarray(qs[perm].astype(np.float32))
    cb_f16 = np.ascontiguousarray(cb_f32.astype(np.float16))
    return cb_f32, cb_f16


def make_ht12_shared_signs() -> tuple[np.ndarray, np.ndarray]:
    """Shared deterministic +-1 signs for 128-point (su128) and 64-point (su64) WHT."""
    su128 = np.random.default_rng(0x48543132).choice(np.array([-1.0, 1.0], dtype=np.float32), size=128)
    su64 = np.random.default_rng(0x48543036).choice(np.array([-1.0, 1.0], dtype=np.float32), size=64)
    return np.ascontiguousarray(su128), np.ascontiguousarray(su64)


def wht_block_np(x: np.ndarray, block: int = 128) -> np.ndarray:
    """Exact orthonormal Walsh-Hadamard transform along the last axis in blocks."""
    orig = x.shape
    y = np.asarray(x, dtype=np.float64).reshape(-1, block).copy()
    step = 1
    while step < block:
        y = y.reshape(-1, block // (2 * step), 2, step)
        a, b = y[:, :, 0, :].copy(), y[:, :, 1, :].copy()
        y[:, :, 0, :], y[:, :, 1, :] = a + b, a - b
        y = y.reshape(-1, block)
        step *= 2
    return np.ascontiguousarray((y * (1.0 / math.sqrt(block))).reshape(orig).astype(np.float32))


def pack_ht_msb_u32(codes_u8: np.ndarray, bits: int = 5) -> np.ndarray:
    """Pack [..., K] symbol indices MSB-first into [..., K * bits // 32] uint32."""
    orig = codes_u8.shape
    k = orig[-1]
    if (k * bits) % 32 != 0:
        raise ValueError(f"K*bits={k * bits} must be divisible by 32")
    flat = np.asarray(codes_u8, dtype=np.uint32).reshape(-1, k)
    n = flat.shape[0]
    n_words = (k * bits) // 32
    mask = np.uint32((1 << bits) - 1)
    if bits == 4:
        g = (flat & mask).reshape(n, n_words, 8)
        words = np.zeros((n, n_words), dtype=np.uint32)
        for j in range(8):
            words |= g[:, :, j] << np.uint32(28 - 4 * j)
    else:
        if k % 32 != 0:
            raise ValueError(f"K={k} must be divisible by 32 for {bits}-bit packing")
        n_blk = k // 32
        g = (flat & mask).reshape(n, n_blk, 32)
        w_blk = np.zeros((n, n_blk, bits), dtype=np.uint32)
        for j in range(32):
            b0 = j * bits
            w0 = b0 >> 5
            rem = b0 & 31
            sym = g[:, :, j]
            if rem + bits <= 32:
                w_blk[:, :, w0] |= sym << np.uint32(32 - rem - bits)
            else:
                hi_bits = 32 - rem
                lo_bits = bits - hi_bits
                w_blk[:, :, w0] |= sym >> np.uint32(lo_bits)
                w_blk[:, :, w0 + 1] |= (sym & np.uint32((1 << lo_bits) - 1)) << np.uint32(32 - lo_bits)
        words = w_blk.reshape(n, n_words)
    return np.ascontiguousarray(words.reshape(*orig[:-1], n_words), dtype=np.uint32)


def decode_ht12_np(codes_u8: np.ndarray, cb_f32: np.ndarray, bits: int = 5) -> np.ndarray:
    """Exact 12-bit shift-register codebook decoder matching @linear.lds12_ht5_gemv_mt1."""
    orig = codes_u8.shape
    k = orig[-1]
    flat = np.asarray(codes_u8, dtype=np.uint32).reshape(-1, k)
    n = flat.shape[0]
    mask = np.uint32((1 << bits) - 1)
    st = np.zeros(n, dtype=np.uint32)
    out = np.empty((n, k), dtype=np.float32)
    for t in range(k):
        st = ((st << np.uint32(bits)) | (flat[:, t] & mask)) & np.uint32(0xFFF)
        out[:, t] = cb_f32[st]
    return np.ascontiguousarray(out.reshape(orig), dtype=np.float32)
