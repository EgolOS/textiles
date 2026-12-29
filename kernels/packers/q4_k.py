"""GGML Q4_K (superblock-256, 144 B/block) L2-optimal encoder & exact decoder.

Coupled with: kernels/linear/q4_k.loom (@linear.q4_k_gemv_ks4_2r, @linear.q4_k_gemv_p160_4r).
"""
from __future__ import annotations

import numpy as np


def q4k_encode_matrix(w_f32: np.ndarray, chunk_rows: int = 512) -> np.ndarray:
    """Vectorized L2-optimal GGML Q4_K encoder -> [rows, (cols // 256) * 144] uint8."""
    rows, cols = w_f32.shape
    if cols % 256 != 0:
        raise ValueError(f"Q4_K requires cols divisible by 256, got {cols}")
    n_blk = cols // 256
    out = np.empty((rows, n_blk, 144), dtype=np.uint8)
    for r0 in range(0, rows, chunk_rows):
        r1 = min(rows, r0 + chunk_rows)
        rc = r1 - r0
        x = np.asarray(w_f32[r0:r1], dtype=np.float32).reshape(rc, n_blk, 8, 32)
        xmin0 = np.minimum(0.0, x.min(axis=-1))
        xmax0 = np.maximum(0.0, x.max(axis=-1))
        best_err = np.full((rc, n_blk, 8), np.inf, dtype=np.float32)
        best_sc = np.zeros((rc, n_blk, 8), dtype=np.float32)
        best_m = np.zeros((rc, n_blk, 8), dtype=np.float32)
        x_sum = x.sum(axis=-1)
        for alpha in (1.00, 0.94, 0.88, 0.82, 0.76):
            xmin = xmin0 * alpha
            xmax = xmax0 * alpha
            rng_x = xmax - xmin
            inv_step = np.where(rng_x > 0.0, 15.0 / np.where(rng_x > 0.0, rng_x, 1.0), 0.0)
            q = np.clip(np.rint((x - xmin[..., None]) * inv_step[..., None]), 0.0, 15.0)
            sq = q.sum(axis=-1)
            sq2 = (q * q).sum(axis=-1)
            sqx = (q * x).sum(axis=-1)
            det = 32.0 * sq2 - sq * sq
            safe_det = np.where(det > 1e-12, det, 1.0)
            sc_ls = (32.0 * sqx - sq * x_sum) / safe_det
            safe_sq = np.where(sq > 0.0, sq, 1.0)
            sc_const = np.where((sq > 0.0) & (x_sum > 0.0), x_sum / safe_sq, 0.0)
            sc = np.maximum(np.where(det > 1e-12, sc_ls, sc_const), 0.0)
            m = np.maximum((sc * sq - x_sum) / 32.0, 0.0)
            rec = sc[..., None] * q - m[..., None]
            err = ((rec - x) ** 2).sum(axis=-1)
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_sc = np.where(better, sc, best_sc)
            best_m = np.where(better, m, best_m)

        d_f16 = (best_sc.max(axis=-1) / np.float32(63.0)).astype(np.float16)
        dmin_f16 = (best_m.max(axis=-1) / np.float32(63.0)).astype(np.float16)
        d_eff = d_f16.astype(np.float32)[..., None]
        dmin_eff = dmin_f16.astype(np.float32)[..., None]
        inv_d = np.where(d_eff > 0.0, 1.0 / np.where(d_eff > 0.0, d_eff, 1.0), 0.0)
        inv_dm = np.where(dmin_eff > 0.0, 1.0 / np.where(dmin_eff > 0.0, dmin_eff, 1.0), 0.0)
        isc = np.clip(np.rint(best_sc * inv_d), 0, 63).astype(np.uint8)
        im = np.clip(np.rint(best_m * inv_dm), 0, 63).astype(np.uint8)
        dj = d_eff * isc.astype(np.float32)
        mj = dmin_eff * im.astype(np.float32)
        inv_dj = np.where(dj > 0.0, 1.0 / np.where(dj > 0.0, dj, 1.0), 0.0)
        q = np.clip(np.rint((x + mj[..., None]) * inv_dj[..., None]), 0, 15).astype(np.uint8)

        blk_out = out[r0:r1]
        blk_out[:, :, 0:2] = d_f16.view(np.uint8).reshape(rc, n_blk, 2)
        blk_out[:, :, 2:4] = dmin_f16.view(np.uint8).reshape(rc, n_blk, 2)
        blk_out[:, :, 4:8] = (isc[:, :, 0:4] & 63) | ((isc[:, :, 4:8] >> 4) << 6)
        blk_out[:, :, 8:12] = (im[:, :, 0:4] & 63) | ((im[:, :, 4:8] >> 4) << 6)
        blk_out[:, :, 12:16] = (isc[:, :, 4:8] & 15) | ((im[:, :, 4:8] & 15) << 4)
        for g in range(4):
            blk_out[:, :, 16 + g * 32 : 16 + (g + 1) * 32] = q[:, :, 2 * g, :] | (q[:, :, 2 * g + 1, :] << 4)
    return np.ascontiguousarray(out.reshape(rows, n_blk * 144))


def q4k_decode_matrix(raw_u8: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Exact float32 GGML Q4_K decoder matching @k_q4k_dot_row."""
    if cols % 256 != 0:
        raise ValueError(f"Q4_K requires cols divisible by 256, got {cols}")
    n_blk = cols // 256
    b = np.ascontiguousarray(raw_u8, dtype=np.uint8).reshape(rows, n_blk, 144)
    d = b[:, :, 0:2].copy().view(np.float16).astype(np.float32)[..., 0]
    dmin = b[:, :, 2:4].copy().view(np.float16).astype(np.float32)[..., 0]
    sc = b[:, :, 4:16].astype(np.uint32)
    qs = b[:, :, 16:144]
    out = np.empty((rows, n_blk, 8, 32), dtype=np.float32)
    for j in range(8):
        if j < 4:
            scale = sc[:, :, j] & 63
            mn = sc[:, :, j + 4] & 63
        else:
            scale = (sc[:, :, j + 4] & 15) | ((sc[:, :, j - 4] >> 6) << 4)
            mn = (sc[:, :, j + 4] >> 4) | ((sc[:, :, j] >> 6) << 4)
        q = (qs[:, :, (j // 2) * 32 : (j // 2 + 1) * 32] >> (4 * (j & 1))) & 15
        dj = (d * scale.astype(np.float32))[:, :, None]
        mj = (dmin * mn.astype(np.float32))[:, :, None]
        out[:, :, j, :] = dj * q.astype(np.float32) - mj
    return np.ascontiguousarray(out.reshape(rows, cols), dtype=np.float32)
