# Shared Loom Kernel Kit Benchmarks (`gfx1151`)

Empirical silicon lookup table for reusable Loom 0.3.0 kernel modules in [`kernels/`](README.md) and reference production kernels, measured on **AMD Strix Halo (`gfx1151`, Radeon 8060S, 40 CUs, ~215 GB/s unified DRAM, 32 MB MALL, 54.3 TF/s FP16/BF16 WMMA)**.

Use this lookup table when selecting kernels for new model ports instead of re-benchmarking every candidate from scratch.

## Methodology

- **Toolchain:** Loom 0.3.0 (`loom-benchmark --device=amdgpu --target=amdgpu:gfx1151 --measure=dispatch_complete --batch-size=16`) on a quiet Strix Halo host (`PPT ~12.8 W` baseline, exclusive `resource-queue` GPU hold).
- **Cold DRAM vs Warm MALL separation:** On Strix Halo's 32 MB MALL, a `4096 x 4096` 4-bit weight matrix is only `~9.4 MB` (`3 x 9.4 = 28.3 MB < 32 MB`), so `--input-ring-count=3` hits MALL instead of DRAM. Every linear GEMV/GEMM row below reports **both**:
  - **Cold DRAM:** `--input-ring-count` sized so `ring * working_set > 56 MB` (`r=4..12`, strictly evicting the 32 MB MALL).
  - **Warm MALL:** `--input-ring-count=1` (resident in the 32 MB MALL).
- **Raw data:** Archived in [`data/gfx1151_kernel_benchmarks.json`](data/gfx1151_kernel_benchmarks.json).
- **Reproduce:** `python3 kernels/tests/run_kernel_suite.py --loom-bin '/arboretum/zaya-loom.*' --mode all --target amdgpu:gfx1151`.

---

## 1. Linear Decode GEMV (`T = 1`)

Sorted by **Cold DRAM Bandwidth** (higher is better; Strix Halo DRAM ceiling `~215 GB/s`).

| Module | Kernel / Variant | Format (BPW) | Shape | Cold Ring | Cold `p50` | Cold BW | Warm `p50` | Warm BW | Best Use Case |
|---|---|---|---:|---:|---:|---:|---:|---:|---|
| `linear/q4_k_q8` | `@bench_w7_q4_q8` (`dot4i<s8s8>`) | GGUF `Q4_K x Q8_1` (`4.50`) | `4096 x 4096` | `6` | **`44.70 us`** | **`211.6 GB/s`** | `13.68 us` | `691.5 GB/s` | Fastest GGUF Q4_K decode/verify (`98.4%` DRAM) |
| `linear/q4_k` | `@bench_q4_k_ks4` (`ks4_2r`) | GGUF `Q4_K` (`4.50`) | `4096 x 4096` | `6` | **`45.28 us`** | **`209.2 GB/s`** | `35.76 us` | `264.8 GB/s` | Intra-WG Split-K Q4_K without Q8_1 act quant |
| `agnes/fp8_blk64` | `agnes_fp8_blk64_gemv` (`lm_head`) | 1D `FP8-blk64` (`8.25`) | `248320 x 2560` | `1`* | **`3145.39 us`** | **`208.7 GB/s`** | `3145.39 us` | `208.7 GB/s` | Large-vocab FP8 `lm_head` (`656 MB`, >20x MALL) |
| `linear/lds12_ht5` | `@bench_ht5` (`mt1`) | `LDS12-HT5` (`5.125`) | `4096 x 4096` | `6` | **`56.41 us`** | **`187.1 GB/s`** | `37.94 us` | `278.1 GB/s` | High-fidelity 5b (`24–26 dB`), 16 KiB LDS |
| `linear/fp8_block` | `@bench_fp8_1row` (K-split 1-row) | `FP8-blk128` (`8.125`) | `4096 x 4096` | `4` | **`94.68 us`** | **`177.7 GB/s`** | `43.73 us` | `384.6 GB/s` | High-precision dense decode (`31.7+ dB`) |
| `agnes/fp8_blk64` | `agnes_fp8_blk64_gemv` (QSA Q) | 1D `FP8-blk64` (`8.25`) | `12288 x 2560` | `3` | `192.37 us` | `168.9 GB/s` | `136.18 us` | `238.7 GB/s` | Wide-M FP8 dense decode (0 B LDS) |
| `linear/q4_k` | `@bench_q4_k_p160` (`p160_4r`) | GGUF `Q4_K` (`4.50`) | `4096 x 4096` | `6` | `56.33 us` | `168.1 GB/s` | `38.77 us` | `244.2 GB/s` | Persistent 160-WG `lm_head` |
| `linear/vq13` | `@bench_vq13` (`1024t`, 64 KiB LDS) | `VQ13` (`~1.63`) | MoE down | `6` | `57.79 us` | `166.6 GB/s` | `42.58 us` | `226.0 GB/s` | Ultra-low-bit MoE down-proj |
| `agnes/moe_dp4` | `agnes_moe_dp4_gemv_persist` (dn) | `DualPerm 4b` (`4.0625`) | `10E x 2560 x 640` | `7` | `52.37 us` | `163.3 GB/s` | `37.58 us` | `227.6 GB/s` | 4b MoE (`22.3 dB`, 8 KiB self-synth LDS) |
| `agnes/fp8_blk64` | `agnes_fp8_blk64_gemv` (GDN QKV) | 1D `FP8-blk64` (`8.25`) | `10240 x 2560` | `3` | `177.04 us` | `153.0 GB/s` | `122.62 us` | `220.9 GB/s` | Medium-M FP8 dense decode |
| `linear/q4_0` | `@bench_q4_0` (`mt1`) | `Q4_0` aligned (`4.50`) | `4096 x 4096` | `6` | `76.62 us` | `123.6 GB/s` | `22.52 us` | `420.5 GB/s` | Zero-LDS 4-row/WG (prefer K-split for cold DRAM) |
| `agnes/moe_dp4` | `agnes_moe_dp4_gemv_persist` (gu) | `DualPerm 4b` (`4.0625`) | `10E x 1280 x 2560` | `4` | `166.82 us` | `101.6 GB/s` | `75.22 us` | `225.4 GB/s` | 4b MoE gate_up (candidate for K-split opt) |
| `linear/fp8_block` | `@bench_fp8` (`mt1`, 4-row/WG) | `FP8-blk128` (`8.125`) | `4096 x 4096` | `4` | `182.31 us` | `92.2 GB/s` | `45.47 us` | `369.7 GB/s` | Prefer `@bench_fp8_1row` (`1.93x` faster cold) |
| `agnes/fp8_blk64` | `agnes_fp8_blk64_gemv` (square) | 1D `FP8-blk64` (`8.25`) | `4096 x 4096` | `4` | `221.56 us` | `78.2 GB/s` | `69.29 us` | `250.2 GB/s` | Small-M 4-row/WG (prefer K-split 1-row) |

*\*`lm_head` (`656 MB`) exceeds the 32 MB MALL by `>20x` even at `ring=1`.*

---

## 2. Prefill & Batched WMMA GEMM (`T >= 16`)

| Module | Kernel / Variant | Format | Shape | Cold `p50` | Cold TF/s | Warm `p50` | Warm TF/s | Notes |
|---|---|---|---|---:|---:|---:|---:|---|
| `linear/bf16_wmma` | `@bench_bf16_wmma` (`64x128 K64`) | `BF16` WMMA | `M=512, K=2048, N=2048` | `646.87 us` (`r=5`) | `6.64 TF/s` | **`192.54 us`** | **`22.3 TF/s`** | `13.82 TF/s` at `r=3`; 27 KiB LDS, 2 WGs/CU |
| `agnes/fp8_blk64` | `agnes_fp8_blk64_wmma` | `FP8-blk64` -> `F16` WMMA | `10240 x 2560`, `T=256` | **`1335.76 us`** | **`10.05 TF/s`** | `1144.48 us` | `11.73 TF/s` | `6.20 TF/s` at `T=64` (`541.53 us`) |
| `linear/q4_k_wmma` | `@bench_q4k_wmma` (`M=64`) | GGUF `Q4_K` -> `F16` WMMA | `M=64, K=2048, N=1024` | **`38.38 us`** | **`6.99 TF/s`** | `36.12 us` | `7.43 TF/s` | Dual-target RDNA3/RDNA4 |
| `agnes/moe_dp4` | `agnes_moe_dp4_wmma16_persist` (dn) | `DualPerm 4b` -> `F16` WMMA | `10E x 2560 x 640`, `T=16` | **`81.91 us`** | **`6.40 TF/s`** | `76.34 us` | `6.87 TF/s` | `123.4 GB/s` cold / `132.4 GB/s` warm |
| `agnes/moe_dp4` | `agnes_moe_dp4_wmma16_persist` (gu) | `DualPerm 4b` -> `F16` WMMA | `10E x 1280 x 2560`, `T=16` | `225.95 us` | `4.64 TF/s` | `187.03 us` | `5.61 TF/s` | `78.8 GB/s` cold / `95.2 GB/s` warm |
| *(experimental)* | `W4A4 N16K16` (`1-pass` / `HiLo`) | `iu4` WMMA (`4.06 bpw`) | `10240 x 2560`, `T=2048` | `1881.3` / `3349.5 us` | **`57.07`** / **`32.06 TF/s`** | — | — | Peak RDNA3.5 `iu4` prefill compute ceiling (`59.7 TF/s` on `2560x6144`) |

---

## 3. Attention, MoE Routing, Norms & Runtime Kernels

Measured directly from the canonical harnesses in `kernels/tests/run_kernel_suite.py` (`--batch-size=16 --input-ring-count=3`):

| Module | Kernel | `p50` Latency (`r=3`) | Notes |
|---|---|---:|---|
| `runtime/compact_logits` | `@test_compact_rows` / `@test_cv_rows` | **`1.30 us`** / **`2.09 us`** | Active-row hidden gather before `lm_head` |
| `norm_rope/xielu` | `@test_xielu` | **`1.32 us`** | Vectorized in-place xIELU activation |
| `norm_rope/wht` | `@test_wht128` | **`1.98 us`** | 128-point signed Walsh-Hadamard (wave32 + 512 B LDS) |
| `linear/q8_quant` | `@test_row_scale` / `@test_q8_quant` | **`1.98 us`** / **`2.25 us`** | F32->Q8_1 activation quantizer (`2.18–2.21 us` in wave7) |
| `moe/reduce` | `@test_moe_reduce` (F32) / `@test_moe_red_bf16` (BF16) | **`2.22–2.32 us`** / **`2.46 us`** | Top-k weighted reduction + optional shared sum |
| `runtime/recurrent_fork` | `@test_fork` | **`2.42 us`** | Prefix-cache recurrent arena fork (reader -> writer) |
| `norm_rope/mhc4` | `@test_mhc4` | **`3.55–3.66 us`** | Zero-LDS wave32 Sinkhorn-Knopp 4-stream gate |
| `norm_rope/qk_rope_store` | `@k_w8_qk_rope` | **`3.67 us`** | Fused QK-RMSNorm + RoPE (`D=128`) + paged F16 KV store |
| `attention/gdn_wy` | `@test_gdn_step` | **`4.63 us`** | Gated DeltaNet single-token recurrent update (`D=128`, 1 KiB LDS) |
| `runtime/engram` | `@test_engram_masked` / `@test_engram_f32` | **`4.81 us`** / **`7.72 us`** | File-backed Engram / PLE gating (BF16 masked / F32 cosine) |
| `linear/vq13` | `@test_vq13_gu` | **`7.32 us`** | Fused VQ13 gate+up+SwiGLU (harness shape) |
| `linear/q6_k_wmma` | `@test_q6k_m64` (`M=64`) | **`13.13 us`** | Dual-target RDNA3/RDNA4 GGUF Q6_K WMMA prefill |
| `moe/route_sort` | `@test_moe_route_sort` | **`13.54 us`** | Histogram + prefix-scan + group scatter (`<=512` experts, 4 KiB LDS) |
| `linear/q4_k_wmma` | `@test_q4k_m64` / `m128` / `m256` | **`19.94 / 28.41 / 35.95 us`** | Dual-target RDNA3/RDNA4 GGUF Q4_K WMMA tile sizes |
| `attention/gqa_flash2` | `f2_gqa4` / `f2_partial` / `f2_gqa8` | **`20.04 / 21.16 / 33.77 us`** | Paged-KV GQA FlashAttention-2 (`D=128`, RDNA3/RDNA4) |
| `runtime/ngram6` | `@test_ngram6` | **`22.72 us`** | 6-gram speculative proposer over 65,536-token carry ring (0 B LDS) |
| `linear/vq12` | `@test_vq12_down` | **`22.98 us`** | 4096x8 F16 codebook in 64 KiB LDS MoE down-proj |
| `linear/q4_k` (`mt4`) | `@test_q4_k_ks4_4r` | **`32.27 us`** | 4-row/WG Split-K Q4_K verify GEMV |
| `linear/q4_0` (`mt4`) | `@test_q4_0_mt4` | **`48.08 us`** | 4-token verify Q4_0 GEMV |
| `linear/lds12_ht5` (`mt4`) | `@test_ht5_mt4` | **`58.76 us`** | 4-token verify LDS12-HT5 GEMV |
| `linear/q6_k_q8` | `@k_w7_q6_head_t1` (`lm_head` + argmax) | **`61.67 us`** | Fused Q6_K x Q8_1 LM-head + per-128-chunk argmax (`t1`/`t4` small: `3.43 / 3.66 us`) |
| `attention/gqa_splitk` | `split_listed` + `comb_listed` (`16`-split) | **`5.53 + 2.26 us`** | Active-slot listed decode (`D=128`) |
| `attention/gqa_splitk` | `split_gqa4` + `comb_gqa4` (`64`-split) | **`28.78 + 14.58 us`** | Paged-KV decode (`GQA=4`, `D=128`) |
| `attention/gqa_splitk` | `split_gqa8` + `comb_gqa8` (`64`-split) | **`57.87 + 18.01 us`** | Paged-KV decode (`GQA=8`, `D=128`) |

---

## 4. Quick Selection Guide for New `gfx1151` Ports

1. **Need maximum cold-DRAM decode bandwidth on GGUF weights?** Use `linear/q4_k_q8` (`211.6 GB/s`, `dot4i<s8s8>`) or `linear/q4_k` (`ks4_2r`, `209.2 GB/s`).
2. **Need lossless-grade dense/mHC4/GDN/QSA/`lm_head` precision (`31.7–37.8 dB`)?** Use 1D FP8 block-64/128 (`linear/fp8_block` `@fp8_1row` at `177.7 GB/s` cold, or `agnes_fp8_blk64_gemv` at `208.7 GB/s` on `lm_head` and `10.05 TF/s` WMMA at `T=256`).
3. **Need to fit 100B–200B MoE weights inside 110 GB with better quality than `Q4_0`?** Use `SelfSynth-DualPerm 4b` (`4.0625 bpw`, `22.3 dB`, 8 KiB self-synthesized LDS, `163 GB/s` cold / `228 GB/s` warm) or `linear/lds12_ht5` (`5.125 bpw`, `24–26 dB`, `187.1 GB/s` cold) when memory allows.
4. **Need ultra-compressed 64 GB opt-in MoE tiers?** Use `linear/vq13` (`166.6 GB/s` cold) or `SelfSynth-DualPerm 3b` (`3.0625 bpw`, `168–225 GB/s` cold).
5. **Avoid `4-row/WG` GEMV without K-splitting on cold square matrices (`4096 x 4096`):** Splitting K across workgroup waves (`fp8_1row`, `q4_k_ks4`, `q4_k_q8`) consistently gains **`1.7–1.9x`** cold DRAM bandwidth on `gfx1151`.
