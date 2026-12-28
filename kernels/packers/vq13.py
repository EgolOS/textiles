#!/usr/bin/env python3
"""Coupled weight packer for kernels/linear/vq13.loom (@linear.vq13_i8_lds_down_dec).

VQ13 stores 8-element vectors via an 8192x8 signed int8 codebook (64 KiB LDS)
and per-row F16 gains. Every 256-input superblock (4 blocks of 64 = 32 indices)
packs 32 x 13-bit indices into 13 i32 words:
  - words 0..11: 4 sub-blocks x 3 i32 words (each 3 words hold 8 x 12-bit low bits)
  - word  12:    4 x 8-bit bytes holding the 13th (MSB) bit of each sub-block's 8 indices.
"""

from __future__ import annotations

import numpy as np


def pack_vq13_indices(indices: np.ndarray) -> np.ndarray:
    """Pack [..., K_blk64, 8] uint16/int32 indices (0..8191) -> [..., K_blk64/4, 13] int32."""
    idx = np.asarray(indices, dtype=np.uint32)
    if idx.ndim < 2 or idx.shape[-1] != 8:
        raise ValueError(f"Expected [..., K_blk64, 8], got {idx.shape}")
    k_blk64 = idx.shape[-2]
    if k_blk64 % 4 != 0:
        raise ValueError(f"K_blk64 must be a multiple of 4, got {k_blk64}")
    if np.any(idx > 8191):
        raise ValueError("VQ13 indices must be in [0, 8191]")

    lead = idx.shape[:-2]
    sb = k_blk64 // 4
    g = idx.reshape(*lead, sb, 4, 8)
    lo = g & np.uint32(4095)
    hi = (g >> np.uint32(12)) & np.uint32(1)

    out = np.zeros((*lead, sb, 13), dtype=np.uint32)
    for sub in range(4):
        i0, i1, i2, i3, i4, i5, i6, i7 = (lo[..., sub, j] for j in range(8))
        w0 = i0 | (i1 << np.uint32(12)) | ((i2 & np.uint32(0xFF)) << np.uint32(24))
        w1 = (i2 >> np.uint32(8)) | (i3 << np.uint32(4)) | (i4 << np.uint32(16)) | ((i5 & np.uint32(0xF)) << np.uint32(28))
        w2 = (i5 >> np.uint32(4)) | (i6 << np.uint32(8)) | (i7 << np.uint32(20))
        out[..., sub * 3 + 0] = w0
        out[..., sub * 3 + 1] = w1
        out[..., sub * 3 + 2] = w2
        hb = np.zeros((*lead, sb), dtype=np.uint32)
        for j in range(8):
            hb |= hi[..., sub, j] << np.uint32(j)
        out[..., 12] |= hb << np.uint32(sub * 8)

    return out.view(np.int32)


def unpack_vq13_indices(d_idx: np.ndarray) -> np.ndarray:
    """Unpack [..., K_sb256, 13] int32 -> [..., K_sb256 * 4, 8] int32 (0..8191)."""
    u = np.asarray(d_idx, dtype=np.int32).view(np.uint32)
    if u.ndim < 2 or u.shape[-1] != 13:
        raise ValueError(f"Expected [..., K_sb256, 13], got {u.shape}")
    lead = u.shape[:-2]
    sb = u.shape[-2]
    out = np.empty((*lead, sb, 4, 8), dtype=np.uint32)
    m12 = np.uint32(4095)
    for sub in range(4):
        w0 = u[..., sub * 3 + 0]
        w1 = u[..., sub * 3 + 1]
        w2 = u[..., sub * 3 + 2]
        hb = (u[..., 12] >> np.uint32(sub * 8)) & np.uint32(0xFF)
        lo = [
            w0 & m12,
            (w0 >> np.uint32(12)) & m12,
            ((w0 >> np.uint32(24)) | (w1 << np.uint32(8))) & m12,
            (w1 >> np.uint32(4)) & m12,
            (w1 >> np.uint32(16)) & m12,
            ((w1 >> np.uint32(28)) | (w2 << np.uint32(4))) & m12,
            (w2 >> np.uint32(8)) & m12,
            (w2 >> np.uint32(20)) & m12,
        ]
        for j in range(8):
            b = (hb >> np.uint32(j)) & np.uint32(1)
            out[..., sub, j] = lo[j] | (b << np.uint32(12))
    return out.reshape(*lead, sb * 4, 8).astype(np.int32)


def dequantize_vq13(
    d_idx: np.ndarray, codebook_i8: np.ndarray, gains_f16: np.ndarray
) -> np.ndarray:
    """Reconstruct [..., M, K] float32 weights from packed VQ13 indices, [8192,8] int8 codebook, [..., M] f16 gains."""
    cb = np.asarray(codebook_i8, dtype=np.int8)
    if cb.shape != (8192, 8):
        raise ValueError(f"Expected codebook (8192, 8) int8, got {cb.shape}")
    idx = unpack_vq13_indices(d_idx)
    vecs = cb[idx].astype(np.float32)  # [..., M, K_blk64, 8, 8]
    lead = idx.shape[:-2]
    k = idx.shape[-2] * 64
    w = vecs.reshape(*lead, k)
    g = np.asarray(gains_f16, dtype=np.float16).astype(np.float32)[..., None]
    return w * g
