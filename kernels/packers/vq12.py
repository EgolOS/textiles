"""VQ12 (12-bit vector quantization, 4096x8 F16 codebook) index packer & exact decoder.

Coupled with: kernels/linear/vq12.loom (@linear.vq12_down_dec).
"""
from __future__ import annotations

import numpy as np


def pack_vq12_idx8(indices_u16: np.ndarray) -> np.ndarray:
    """Pack [..., 8] 12-bit codebook indices into [..., 3] uint32 words matching @k_vq12_unpack8."""
    idx = np.asarray(indices_u16, dtype=np.uint32)
    if idx.shape[-1] != 8:
        raise ValueError(f"expected last dim == 8, got {idx.shape}")
    if np.any(idx >= 4096):
        raise ValueError("VQ12 indices must be in [0, 4095]")
    w0 = idx[..., 0] | (idx[..., 1] << np.uint32(12)) | ((idx[..., 2] & np.uint32(0xFF)) << np.uint32(24))
    w1 = (idx[..., 2] >> np.uint32(8)) | (idx[..., 3] << np.uint32(4)) | (idx[..., 4] << np.uint32(16)) | ((idx[..., 5] & np.uint32(0xF)) << np.uint32(28))
    w2 = (idx[..., 5] >> np.uint32(4)) | (idx[..., 6] << np.uint32(8)) | (idx[..., 7] << np.uint32(20))
    return np.ascontiguousarray(np.stack([w0, w1, w2], axis=-1), dtype=np.uint32)


def unpack_vq12_idx8(words_u32: np.ndarray) -> np.ndarray:
    """Unpack [..., 3] uint32 words back into [..., 8] uint16 12-bit indices."""
    w = np.asarray(words_u32, dtype=np.uint32)
    if w.shape[-1] != 3:
        raise ValueError(f"expected last dim == 3, got {w.shape}")
    w0, w1, w2 = w[..., 0], w[..., 1], w[..., 2]
    i0 = w0 & np.uint32(0xFFF)
    i1 = (w0 >> np.uint32(12)) & np.uint32(0xFFF)
    i2 = (w0 >> np.uint32(24)) | ((w1 & np.uint32(0xF)) << np.uint32(8))
    i3 = (w1 >> np.uint32(4)) & np.uint32(0xFFF)
    i4 = (w1 >> np.uint32(16)) & np.uint32(0xFFF)
    i5 = (w1 >> np.uint32(28)) | ((w2 & np.uint32(0xFF)) << np.uint32(4))
    i6 = (w2 >> np.uint32(8)) & np.uint32(0xFFF)
    i7 = w2 >> np.uint32(20)
    return np.ascontiguousarray(np.stack([i0, i1, i2, i3, i4, i5, i6, i7], axis=-1), dtype=np.uint16)


def dequantize_vq12_expert(words_u32: np.ndarray, gains_f16: np.ndarray, codebook_f16: np.ndarray) -> np.ndarray:
    """Exact float32 decode for [out_dim, k_blk64, 3] VQ12 weights -> [out_dim, k_blk64 * 64]."""
    idx = unpack_vq12_idx8(words_u32)  # [out_dim, k_blk64, 8]
    cb = np.asarray(codebook_f16, dtype=np.float16).astype(np.float32)
    vals = cb[idx]  # [out_dim, k_blk64, 8, 8]
    out_dim, k_blk64 = idx.shape[0], idx.shape[1]
    g = np.asarray(gains_f16, dtype=np.float16).astype(np.float32)[:, None]
    return np.ascontiguousarray(vals.reshape(out_dim, k_blk64 * 64) * g, dtype=np.float32)
