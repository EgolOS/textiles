"""Aligned group-32 Q4_0 packer/dequantizer.

Coupled with: kernels/linear/q4_0.loom (@linear.q4_0_gemv_mt1).
"""
from __future__ import annotations

import numpy as np


def quantize_q4_0_aligned(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 Q4_0 quantization (split-half nibble order, K % 512 == 0).

    Returns:
      codes:  uint8   [M, K // 512, 32, 8]  (lane = blk*4 + part; bytes 0..3 = sub0, 4..7 = sub1)
      scales: float16 [M, K // 512, 8, 2]
    """
    m, k = w_f32.shape
    if k % 512 != 0:
        raise ValueError(f"Q4_0 aligned requires K divisible by 512, got {k}")
    k512 = k // 512
    g = np.asarray(w_f32, dtype=np.float32).reshape(m, k512, 8, 2, 32)
    lo = g.min(axis=-1)
    hi = g.max(axis=-1)
    dom = np.where(-lo > hi, lo, hi)
    d_f16 = (dom / np.float32(-8.0)).astype(np.float16)
    d_f32 = d_f16.astype(np.float32)
    d_safe = np.where(d_f32 != 0.0, d_f32, np.float32(1.0))
    q = np.where(d_f32[..., None] != 0.0, np.clip(np.rint(g / d_safe[..., None]), -8.0, 7.0), 0.0)
    u4 = (q + 8.0).astype(np.uint8).reshape(m, k512, 8, 2, 2, 16)
    packed = (u4[..., 0, :] | (u4[..., 1, :] << np.uint8(4))).reshape(m, k512, 8, 2, 4, 4)
    codes = np.ascontiguousarray(packed.transpose(0, 1, 2, 4, 3, 5).reshape(m, k512, 32, 8))
    return codes, np.ascontiguousarray(d_f16)


def dequantize_q4_0_aligned(codes: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Exact float32 dequantizer matching @linear.q4_0_gemv_mt1."""
    m, k512, _, _ = codes.shape
    packed = codes.astype(np.uint8).reshape(m, k512, 8, 4, 2, 4).transpose(0, 1, 2, 4, 3, 5).reshape(m, k512, 8, 2, 16)
    lo = (packed & np.uint8(15)).astype(np.float32) - np.float32(8.0)
    hi = (packed >> np.uint8(4)).astype(np.float32) - np.float32(8.0)
    vals = np.concatenate([lo, hi], axis=-1)
    sc = scales.astype(np.float32)[..., None]
    return np.ascontiguousarray((vals * sc).reshape(m, k512 * 512), dtype=np.float32)
