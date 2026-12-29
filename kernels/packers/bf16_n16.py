"""BF16 RNE conversion and n16 pre-tiled layout packer/unpacker.

Coupled with:
  - kernels/linear/bf16_wmma.loom
  - pre-tiled n16 WMMA prefill kernels (view<[M/16]x[K/16]x16x16xbf16>)
"""
from __future__ import annotations

import numpy as np


def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    """Exact IEEE round-to-nearest-even float32 -> BF16 (stored as uint16)."""
    arr = np.ascontiguousarray(x, dtype=np.float32)
    u32 = arr.view(np.uint32)
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = (u32 + np.uint32(0x7FFF) + lsb) >> np.uint32(16)
    nan_bf16 = (u32 >> np.uint32(16)) | np.uint32(0x0040)
    return np.ascontiguousarray(np.where(is_nan, nan_bf16, rounded).astype(np.uint16))


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    """Convert BF16 (uint16 bit patterns) back to float32."""
    u32 = np.ascontiguousarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32)


def tile_bf16_n16(w_f32: np.ndarray) -> np.ndarray:
    """Pre-tile [M, K] weight into [M // 16, K // 16, 16, 16] BF16 (uint16)."""
    m, k = w_f32.shape
    if m % 16 != 0 or k % 16 != 0:
        raise ValueError(f"n16 tile requires M, K divisible by 16, got {m}x{k}")
    u16 = f32_to_bf16_u16(w_f32)
    return np.ascontiguousarray(u16.reshape(m // 16, 16, k // 16, 16).transpose(0, 2, 1, 3))


def untile_bf16_n16(tiled_u16: np.ndarray) -> np.ndarray:
    """Reverse tile_bf16_n16 back to float32 [M, K]."""
    m16, k16, r16, c16 = tiled_u16.shape
    if r16 != 16 or c16 != 16:
        raise ValueError(f"expected [*, *, 16, 16], got {tiled_u16.shape}")
    u16 = np.ascontiguousarray(tiled_u16.transpose(0, 2, 1, 3).reshape(m16 * 16, k16 * 16))
    return bf16_u16_to_f32(u16)
