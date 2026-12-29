"""FP8 E4M3FN block-128 (128x128 BF16 scales) packer and exact decoder.

Coupled with: kernels/linear/fp8_block.loom (@linear.fp8_blk128_gemv_mt1).
"""
from __future__ import annotations

import numpy as np

from kernels.packers.bf16_n16 import bf16_u16_to_f32, f32_to_bf16_u16


def _build_e4m3_lut() -> np.ndarray:
    lut = np.empty(256, dtype=np.float32)
    for b in range(256):
        sgn = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        mant = b & 0x7
        if exp == 15 and mant == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = sgn * (mant * (2.0 ** -9))
        else:
            lut[b] = sgn * (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
    return lut


_E4M3_LUT = _build_e4m3_lut()
_E4M3_POS_VALS = _E4M3_LUT[:127].copy()  # 0..126 finite non-negative E4M3FN values (max 448.0)


def e4m3fn_to_f32(codes_u8: np.ndarray) -> np.ndarray:
    """Exact FP8 E4M3FN uint8 -> float32 decode matching @codec.e4m3_unpack4_f32."""
    return np.ascontiguousarray(_E4M3_LUT[np.asarray(codes_u8, dtype=np.uint8)], dtype=np.float32)


def f32_to_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Nearest finite FP8 E4M3FN encoder (range [-448, 448])."""
    arr = np.asarray(x, dtype=np.float32)
    neg = arr < 0.0
    mag = np.clip(np.abs(arr), 0.0, 448.0)
    idx = np.searchsorted(_E4M3_POS_VALS, mag, side="left")
    idx_hi = np.minimum(idx, 126)
    idx_lo = np.maximum(idx_hi - 1, 0)
    d_lo = np.abs(mag - _E4M3_POS_VALS[idx_lo])
    d_hi = np.abs(_E4M3_POS_VALS[idx_hi] - mag)
    best = np.where(d_hi < d_lo, idx_hi, idx_lo).astype(np.uint8)
    return np.ascontiguousarray(best | np.where(neg, np.uint8(0x80), np.uint8(0)), dtype=np.uint8)


def quantize_fp8_e4m3_blk128(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Quantize [M, K] float32 into block-128x128 FP8 E4M3FN codes + BF16 scales.

    Returns:
      codes:      uint8  [M, K]
      scales_u16: uint16 [M // 128, K // 128] (BF16 bit patterns)
    """
    m, k = w_f32.shape
    if m % 128 != 0 or k % 128 != 0:
        raise ValueError(f"FP8 blk128 requires M, K divisible by 128, got {m}x{k}")
    bm, bk = m // 128, k // 128
    blocks = np.asarray(w_f32, dtype=np.float32).reshape(bm, 128, bk, 128)
    amax = np.max(np.abs(blocks), axis=(1, 3))
    scales_f32 = np.where(amax > 0.0, amax / np.float32(448.0), np.float32(1.0)).astype(np.float32)
    scales_u16 = f32_to_bf16_u16(scales_f32)
    scales_eff = bf16_u16_to_f32(scales_u16)
    inv_s = np.where(scales_eff > 0.0, 1.0 / np.where(scales_eff > 0.0, scales_eff, 1.0), 0.0)
    scaled = blocks * inv_s[:, None, :, None]
    codes = f32_to_e4m3fn(scaled).reshape(m, k)
    return np.ascontiguousarray(codes, dtype=np.uint8), np.ascontiguousarray(scales_u16, dtype=np.uint16)


def dequantize_fp8_e4m3_blk128(codes: np.ndarray, scales_u16: np.ndarray) -> np.ndarray:
    """Exact float32 dequantizer matching @linear.fp8_blk128_gemv_mt1."""
    m, k = codes.shape
    w = e4m3fn_to_f32(codes)
    s = bf16_u16_to_f32(scales_u16)
    s_exp = np.repeat(np.repeat(s, 128, axis=0), 128, axis=1)
    return np.ascontiguousarray(w * s_exp, dtype=np.float32)
