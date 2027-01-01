# Packing Agnes-3.1-Pro for Halogen Loom 0.3.0

This directory contains the IR generator (`gen_llm.py`), modular Loom 0.3.0 kernel sources (`kernels/`), the GPU-accelerated weight packer (`pack_agnes.py`), and the optional ROCm HIP packer kernel (`pack_w4n16_hip.cpp`) for `Quat3rnion/agnes-3-1-pro`.

## Quantization & Deduplication Recipe

Empirically chosen on AMD Strix Halo (`gfx1151`, 128 GB UMA, stock `halogen-flash-server:0.27.1` 110 GB GPU pool) via 56-layer end-to-end ablations. Layers `24..31` are byte-identical copies of layers `20..23` in the upstream checkpoint; `pack_agnes.py` skips `24 <= l <= 31` (`-10.73 GB` on disk and in RAM) and `gen_llm.py` binds layers `24..31` directly to `l20..l23` parameters at runtime:

| Parameter Group | Format | Bits/Weight | Resident Size |
|---|---|---:|---:|
| Routed MoE (`48 unique L x 512E`, `gate_up` `G=256`, `down` `G=128`) | NemoChonk `W4-N16K16` (`Sylvester H_128` + 5-pt MSE INT4 `[-7, 7]`, `dot8i4` decode/verify / `iu4` WMMA prefill) | 4.0625 / 4.125 | 61.66 GB |
| Dense Input Projections (`GDN.qkv/z`, `QSA.q/k/v`, `shared.gate_up`) | NemoChonk `W4-N16K16` (`G=256`, `dot8i4` decode / zero-LDS `t4` verify / `iu4` WMMA prefill) | 4.0625 | 1.19 GB |
| Residual Outputs + Mixers + Indexer + LM Head (`GDN.out`, `QSA.o`, `QSA.iqk`, `shared.down`, `mHC4`, `L1 PLE` proj, `lm_head`) | 1D row-wise block-64 `FP8 E4M3FN` (`F16` scales; exact-FP32 `t4` & GEMV / FP16 WMMA) | 8.25 | 2.13 GB |
| Embeddings & small sensitive matrices (`embed_tokens`, routers, `in_proj_a/b`, `block_inject`, `sh_gate`, norms, conv1d, `A_log`, `dt_bias`) | Lossless `BF16` / `F32` | 16 / 32 | 1.39 GB |
| DFlash2 Speculative Drafter (`incoai/Qwen3.8-Flash-Next-DFlash2`, direct HF) | Lossless `BF16` (5 bidirectional layers, remapped taps `[5, 15, 33, 43, 53]`) | 16 | 1.21 GB |
| Layer-1 PLE n-gram table (`320,001,536 x 160`) | Disk-backed `BF16` across 4 shards (`ple_ngram_{0..3}.safetensors`) streamed via 4-way `experimental.hal.file.read_indirect` | 16 (disk) | 0.00 GB (102.40 GB NVMe) |
| **Total Resident in Stock 110 GB GPU Pool** | | | **67.57 GB (62.93 GiB)** |

## Regenerating `program/llm.loom`

```bash
python3 packing/gen_llm.py
```

## Repacking Weights from Upstream Checkpoint

1. Download `Agnes-AI/Agnes-3.1-Pro` at pinned revision `dee00f89ec797912d6edc350e737b75887aa23d1`.
2. Optionally compile the fast ROCm HIP packer on `gfx1151` (packs all 48 unique layers in ~1.2 min; `pack_agnes.py` also includes a bit-exact pure-NumPy fallback):

```bash
hipcc -O3 -shared -fPIC --offload-arch=gfx1151 packing/pack_w4n16_hip.cpp -o libw4n16_pack_hip.so
```

3. Run the packer (zero calibration data required; skips duplicate layers `24..31`; zero-RAM byte streaming for the 102.4 GB PLE tables):

```bash
python3 packing/pack_agnes.py \
  --src /path/to/agnes-3.1-pro-source \
  --out /path/to/agnes-3.1-pro-prepared \
  --hip-lib ./libw4n16_pack_hip.so \
  --resume
```
