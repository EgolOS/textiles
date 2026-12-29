#!/usr/bin/env python3
"""Offline unit tests for coupled format packers in kernels/packers/."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from kernels.packers.bf16_n16 import bf16_u16_to_f32, f32_to_bf16_u16, tile_bf16_n16, untile_bf16_n16
from kernels.packers.fp8_blk import dequantize_fp8_e4m3_blk128, quantize_fp8_e4m3_blk128
from kernels.packers.lds12_ht5 import decode_ht12_np, make_ht12_codebook, make_ht12_shared_signs, pack_ht_msb_u32, wht_block_np
from kernels.packers.q4_0 import dequantize_q4_0_aligned, quantize_q4_0_aligned
from kernels.packers.q4_k import q4k_decode_matrix, q4k_encode_matrix
from kernels.packers.vq12 import dequantize_vq12_expert, pack_vq12_idx8, unpack_vq12_idx8
from kernels.packers.vq13 import dequantize_vq13, pack_vq13_indices, unpack_vq13_indices


class TestPackers(unittest.TestCase):
    def test_bf16_n16_roundtrip(self) -> None:
        rng = np.random.default_rng(1)
        w = rng.standard_normal((64, 128), dtype=np.float32)
        tiled = tile_bf16_n16(w)
        self.assertEqual(tiled.shape, (4, 8, 16, 16))
        self.assertEqual(tiled.dtype, np.uint16)
        back = untile_bf16_n16(tiled)
        expected = bf16_u16_to_f32(f32_to_bf16_u16(w))
        np.testing.assert_array_equal(back, expected)

    def test_q4_0_roundtrip_accuracy(self) -> None:
        rng = np.random.default_rng(2)
        w = rng.standard_normal((32, 1024), dtype=np.float32)
        codes, scales = quantize_q4_0_aligned(w)
        self.assertEqual(codes.shape, (32, 2, 32, 8))
        self.assertEqual(scales.shape, (32, 2, 8, 2))
        rec = dequantize_q4_0_aligned(codes, scales)
        snr = 10.0 * np.log10(np.mean(w ** 2) / np.mean((w - rec) ** 2))
        self.assertGreater(snr, 17.0)

    def test_q4_k_roundtrip_accuracy(self) -> None:
        rng = np.random.default_rng(3)
        w = rng.standard_normal((32, 1024), dtype=np.float32)
        raw = q4k_encode_matrix(w)
        self.assertEqual(raw.shape, (32, 4 * 144))
        rec = q4k_decode_matrix(raw, 32, 1024)
        snr = 10.0 * np.log10(np.mean(w ** 2) / np.mean((w - rec) ** 2))
        self.assertGreater(snr, 20.0)

    def test_q4_k_constant_groups(self) -> None:
        ones = np.ones((2, 256), dtype=np.float32)
        rec_ones = q4k_decode_matrix(q4k_encode_matrix(ones), 2, 256)
        np.testing.assert_allclose(rec_ones, 1.0, atol=1e-2)

        negs = np.full((2, 256), -2.5, dtype=np.float32)
        rec_negs = q4k_decode_matrix(q4k_encode_matrix(negs), 2, 256)
        np.testing.assert_allclose(rec_negs, -2.5, atol=2e-2)

        zeros = np.zeros((2, 256), dtype=np.float32)
        rec_zeros = q4k_decode_matrix(q4k_encode_matrix(zeros), 2, 256)
        np.testing.assert_array_equal(rec_zeros, 0.0)

    def test_lds12_ht5_wht_orthogonality_and_packing(self) -> None:
        cb_f32, cb_f16 = make_ht12_codebook()
        self.assertEqual(cb_f32.shape, (4096,))
        self.assertEqual(cb_f16.shape, (4096,))
        su128, su64 = make_ht12_shared_signs()
        self.assertTrue(np.all(np.isin(su128, [-1.0, 1.0])))
        self.assertTrue(np.all(np.isin(su64, [-1.0, 1.0])))

        # WHT is its own inverse (orthonormal)
        rng = np.random.default_rng(4)
        x = rng.standard_normal((4, 256), dtype=np.float32)
        y = wht_block_np(wht_block_np(x, 128), 128)
        np.testing.assert_allclose(y, x, atol=1e-5, rtol=1e-5)

        # MSB-first 5-bit packing shape & decoder sanity
        codes_u8 = rng.integers(0, 32, size=(8, 256), dtype=np.uint8)
        packed = pack_ht_msb_u32(codes_u8, bits=5)
        self.assertEqual(packed.shape, (8, 40))
        dec = decode_ht12_np(codes_u8, cb_f32, bits=5)
        self.assertEqual(dec.shape, (8, 256))
        self.assertTrue(np.all(np.isfinite(dec)))

    def test_fp8_blk128_roundtrip_accuracy(self) -> None:
        rng = np.random.default_rng(5)
        w = rng.standard_normal((256, 256), dtype=np.float32)
        codes, scales = quantize_fp8_e4m3_blk128(w)
        self.assertEqual(codes.shape, (256, 256))
        self.assertEqual(scales.shape, (2, 2))
        rec = dequantize_fp8_e4m3_blk128(codes, scales)
        snr = 10.0 * np.log10(np.mean(w ** 2) / np.mean((w - rec) ** 2))
        self.assertGreater(snr, 28.0)

    def test_vq12_pack_unpack_and_decode(self) -> None:
        rng = np.random.default_rng(6)
        idx = rng.integers(0, 4096, size=(16, 4, 8), dtype=np.uint16)
        words = pack_vq12_idx8(idx)
        self.assertEqual(words.shape, (16, 4, 3))
        back = unpack_vq12_idx8(words)
        np.testing.assert_array_equal(back, idx)
        cb = rng.normal(0.0, 0.5, size=(4096, 8)).astype(np.float16)
        gains = rng.uniform(0.1, 1.0, size=(16,)).astype(np.float16)
        dec = dequantize_vq12_expert(words, gains, cb)
        self.assertEqual(dec.shape, (16, 256))
        self.assertTrue(np.all(np.isfinite(dec)))

    def test_vq13_pack_unpack_and_decode(self) -> None:
        rng = np.random.default_rng(7)
        idx = rng.integers(0, 8192, size=(2, 16, 4, 8), dtype=np.int32)
        d_idx = pack_vq13_indices(idx)
        self.assertEqual(d_idx.shape, (2, 16, 1, 13))
        back = unpack_vq13_indices(d_idx)
        np.testing.assert_array_equal(back, idx)
        cb = rng.integers(-127, 128, size=(8192, 8), dtype=np.int8)
        gains = rng.uniform(0.01, 0.2, size=(2, 16)).astype(np.float16)
        dec = dequantize_vq13(d_idx, cb, gains)
        self.assertEqual(dec.shape, (2, 16, 256))
        self.assertTrue(np.all(np.isfinite(dec)))


if __name__ == "__main__":
    unittest.main()
