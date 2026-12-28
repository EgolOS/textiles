# Empirical Benchmark Results

All measurements were collected under controlled paired conditions. Raw JSON outputs are archived in [`data/`](data/).

- **Tier 1 (Gaussian Rate-Distortion):** 1,048,576 i.i.d. $\mathcal{N}(0, 1)$ samples (`256 × 4096`), compared against the theoretical Shannon rate-distortion bound $\text{SNR}_{\max}(R) = 6.0206\,R\text{ dB}$.
- **Tier 2 (End-to-End Real LLM Intelligence):** `Qwen/Qwen3-0.6B` (all 196 transformer linear layers = `440.40M` params quantized simultaneously; `lm_head` and embeddings untouched). Calibration strictly on WikiText-2 raw `train`; evaluation strictly on 16,384 held-out WikiText-2 raw `test` tokens (`32 × 512`).
- **Tier 3 (Live `gfx1151` Loom 0.3.0 Silicon):** AMD Strix Halo (`Radeon 8060S`, 40 CUs, ~215 GB/s unified DRAM, 32 MB MALL, 54.3 TF/s FP16 WMMA) via `/arboretum/zaya-loom.*` (`loom-test --device=amdgpu --target=amdgpu:gfx1151` and `loom-benchmark --measure=dispatch_complete --batch-size=16`) on large-model projection scale **`M = 8192 × K = 8192`** (`67.1M` weights). Cold DRAM uses `--input-ring-count=3` (`3 × 13.1 MB = 39.3 MB > 32 MB MALL` even at 1.56 bpw); warm MALL uses `--input-ring-count=1`.

---

## 1. Synthetic i.i.d. Gaussian Rate-Distortion

| Format | Eff. BPW | SNR (dB) | Gap to Shannon |
|---|---:|---:|---:|
| **NOVEL `SP-RIG-2D 1.5b` (L13 V2 g128)** | **1.562** | **8.905** | **0.502 dB** |
| **NOVEL `SP-RIG-2D 1.5b` (L12 V2 g128)** | **1.562** | **8.792** | **0.615 dB** |
| **NOVEL `TriWarp-2D 1.5b` (L13 V2 g128)** | **1.562** | **8.745** | **0.662 dB** |
| `QTIP-1MAD 2b` (L13 V1 g128) | 2.062 | 11.777 | 0.640 dB |
| **NOVEL `SP-RIG-2D 2.0b` (L13 V2 g128)** | **2.062** | **11.742** | **0.675 dB** |
| **NOVEL `SP-RIG-2D 2.0b` (L12 V2 g128)** | **2.062** | **11.608** | **0.810 dB** |
| `QTIP-1MAD 2b` (L12 V1 g128) | 2.062 | 11.574 | 0.844 dB |
| **NOVEL `TriWarp-2D 2.0b` (L13 V2 g128)** | **2.062** | **11.519** | **0.899 dB** |
| **NOVEL `E8-Warp-2` (g64 E4M3)** | **2.125** | **9.901** | **2.893 dB** |
| **NOVEL `Had-Cubic2` (g64 E4M3)** | **2.125** | **9.447** | **3.347 dB** |
| `NF2` (Lloyd-Max g32 E4M3) | 2.250 | 9.624 | 3.923 dB |
| `Q2_0` (INT2 g32 FP16) | 2.500 | 3.654 | 11.397 dB |
| **NOVEL `SP-RIG-2D 2.5b` (L13 V2 g128)** | **2.562** | **14.527** | **0.900 dB** |
| **NOVEL `SP-RIG-2D 2.5b` (L12 V2 g128)** | **2.562** | **14.359** | **1.069 dB** |
| **NOVEL `TriWarp-2D 2.5b` (L13 V2 g128)** | **2.562** | **14.272** | **1.156 dB** |
| **NOVEL `1MAD-Warp 3b` (L13 V1 g=0.04)** | **3.062** | **17.497** | **0.942 dB** |
| `QTIP-1MAD 3b` (L13 V1 g128) | 3.062 | 17.462 | 0.977 dB |
| **NOVEL `SP-RIG-2D 3.0b` (L13 V2 g128)** | **3.062** | **17.276** | **1.162 dB** |
| **NOVEL `E8-Warp-3` (g64 E4M3)** | **3.125** | **15.525** | **3.290 dB** |
| **NOVEL `Had-Cubic3` (g64 E4M3)** | **3.125** | **14.794** | **4.020 dB** |
| `NF3` (Lloyd-Max g32 E4M3) | 3.250 | 15.035 | 4.532 dB |
| `Q3_0` (INT3 g32 FP16) | 3.500 | 12.919 | 8.153 dB |
| **NOVEL `E8-Warp-4` (g64 E4M3)** | **4.125** | **21.180** | **3.655 dB** |
| **NOVEL `Had-Cubic4` (g64 E4M3)** | **4.125** | **20.318** | **4.517 dB** |
| `NF4` (Lloyd-Max g32 E4M3) | 4.250 | 20.562 | 5.026 dB |
| `MXFP4` (E2M1 g32 E8M0) | 4.250 | 18.753 | 6.835 dB |
| `NVFP4` (E2M1 g16 E4M3) | 4.500 | 20.429 | 6.663 dB |
| `Q4_0` (INT4 g32 FP16) | 4.500 | 20.279 | 6.814 dB |

---

## 2. End-to-End `Qwen/Qwen3-0.6B` Quality Results (WikiText-2 Raw Test)

Source JSONs: [`data/qwen3_eval_results.json`](data/qwen3_eval_results.json) (RTN) and [`data/qwen3_gptq_results.json`](data/qwen3_gptq_results.json) (Block-GPTQ). Generated directly from the archived runs via `python3 formats/check_benchmarks.py --update`, sorted by held-out perplexity.

<!-- BEGIN GENERATED: qwen3_quality -->
| Rank | Format | BPW | PPL | `ΔPPL%` | Top-1 | Top-5 | KL med | KL mean | KL p95 | Quant Time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | **BF16 Reference** | 16.0000 | 26.2487 | +0.00% | 100.00% | 100.00% | 0.00000 | 0.00000 | 0.00000 | 0.0s |
| 1 | **GPTQ + Smooth+WHT + `E8-Warp-4`** | **4.1250** | **27.4056** | **+4.41%** | **86.58%** | **99.39%** | **0.02740** | **0.05904** | **0.19946** | 9.1s |
| 2 | RTN + Smooth+WHT + `E8-Warp-4` | 4.1250 | 28.3480 | +8.00% | 83.34% | 98.83% | 0.04672 | 0.08926 | 0.30007 | 2.0s |
| 3 | **GPTQ + Smooth+WHT + `1MAD-Warp 3b`** | **3.0625** | **28.7114** | **+9.38%** | **80.12%** | **97.86%** | **0.07733** | **0.15118** | **0.50366** | 18.6s |
| 4 | RTN + Smooth+WHT + `Had-Cubic4` | 4.1250 | 29.1033 | +10.88% | 81.67% | 98.32% | 0.06622 | 0.11577 | 0.37914 | 1.3s |
| 5 | **GPTQ Hybrid (`Attn E8-4b + MLP E8-3b`)** | **3.5250** | **29.5064** | **+12.41%** | **80.19%** | **97.81%** | **0.07018** | **0.15319** | **0.54971** | 9.0s |
| 6 | *Baseline* `NVFP4` (E2M1 g16 E4M3, raw) | 4.5000 | 29.7301 | +13.26% | 78.22% | 97.60% | 0.10179 | 0.16738 | 0.53223 | 0.8s |
| 7 | RTN + WHT + `E8-Warp-4` *(no Smooth)* | 4.1250 | 29.8064 | +13.55% | 76.72% | 96.95% | 0.12533 | 0.19799 | 0.63611 | 2.0s |
| 8 | Smooth+WHT + `MXFP4` (g32 E8M0) | 4.2500 | 29.9657 | +14.16% | 78.00% | 97.28% | 0.09592 | 0.16754 | 0.54708 | 1.1s |
| 9 | **GPTQ + Smooth+WHT + `E8-Warp-3`** | **3.1250** | **30.0136** | **+14.34%** | **77.45%** | **96.84%** | **0.10655** | **0.20842** | **0.73003** | 8.9s |
| 10 | *Baseline* `Q4_0` (INT4 g32 FP16, raw) | 4.5000 | 31.3208 | +19.32% | 74.64% | 96.32% | 0.16075 | 0.24088 | 0.73802 | 0.1s |
| 11 | RTN + Smooth+WHT + `1MAD-Warp 3b` | 3.0625 | 31.6627 | +20.63% | 75.36% | 96.48% | 0.12549 | 0.22296 | 0.74661 | 13.9s |
| 12 | **GPTQ + Smooth+WHT + `SP-RIG-Poly5 2.5b`** | **2.5625** | **32.7300** | **+24.69%** | **72.85%** | **94.81%** | **0.16043** | **0.30560** | **1.08684** | 13.9s |
| 13 | RTN + Smooth+WHT + `QTIP-1MAD 3b` (L12) | 3.0625 | 32.9474 | +25.52% | 74.66% | 95.96% | 0.13695 | 0.23979 | 0.80872 | 14.0s |
| 14 | RTN + Smooth+WHT + `SP-RIG-2D 3.0b` | 3.0625 | 33.7382 | +28.53% | 74.09% | 95.82% | 0.14303 | 0.25345 | 0.88546 | 22.4s |
| 15 | RTN Hybrid (`Attn E8-4b + MLP E8-3b`) | 3.5250 | 34.7458 | +32.37% | 74.19% | 96.03% | 0.13893 | 0.24641 | 0.83101 | 2.0s |
| 16 | *Baseline* `MXFP4` (E2M1 g32 E8M0, raw) | 4.2500 | 35.2408 | +34.26% | 71.99% | 95.25% | 0.17462 | 0.27859 | 0.87752 | 0.8s |
| 17 | **GPTQ Hybrid (`Attn E8-3b + MLP SP-Poly5 2.0b`)** | **2.4875** | **35.9769** | **+37.06%** | **67.78%** | **91.88%** | **0.24472** | **0.45217** | **1.62540** | 11.7s |
| 18 | RTN + Smooth+WHT + `E8-Warp-3` | 3.1250 | 36.8919 | +40.55% | 69.67% | 93.73% | 0.21952 | 0.36785 | 1.22000 | 2.1s |
| 19 | RTN Hybrid (`Attn E8-3b + MLP SP-RIG 2.5b`) | 2.7875 | 39.4611 | +50.34% | 67.72% | 92.36% | 0.26572 | 0.43704 | 1.42166 | 5.8s |
| 20 | **GPTQ + Smooth+WHT + `SP-RIG-Poly5 2.0b`** | **2.0625** | **40.8636** | **+55.68%** | **62.74%** | **88.69%** | **0.34879** | **0.60988** | **2.13024** | 13.0s |
| 21 | RTN + WHT + `QTIP-1MAD 3b` *(no Smooth)* | 3.0625 | 41.3998 | +57.72% | 63.79% | 90.67% | 0.33387 | 0.50822 | 1.60504 | 13.7s |
| 22 | RTN + Smooth+WHT + `SP-RIG-2D 2.5b` (Rat2) | 2.5625 | 41.8401 | +59.40% | 64.89% | 90.80% | 0.31500 | 0.50568 | 1.66382 | 8.7s |
| 23 | RTN + Smooth+WHT + `SP-RIG-Poly5 2.5b` | 2.5625 | 46.7080 | +77.94% | 62.66% | 89.64% | 0.34965 | 0.55374 | 1.80601 | 9.0s |
| 24 | RTN + Salient2% + Smooth+WHT + `SP-RIG 2.0b` | 2.3719 | 48.9833 | +86.61% | 58.18% | 85.70% | 0.52165 | 0.75829 | 2.30810 | 7.8s |
| 25 | RTN Hybrid (`Attn E8-3b + MLP SP-RIG 2.0b`) | 2.4875 | 50.2177 | +91.31% | 60.18% | 86.16% | 0.45199 | 0.71871 | 2.33250 | 5.3s |
| 26 | RTN + WHT + `E8-Warp-3` *(no Smooth)* | 3.1250 | 59.5956 | +127.04% | 54.66% | 82.91% | 0.60344 | 0.88132 | 2.68530 | 2.0s |
| 27 | RTN + Smooth+WHT + `SP-RIG-2D 2.0b` (Rat2) | 2.0625 | 70.0081 | +166.71% | 51.14% | 78.88% | 0.75002 | 1.10486 | 3.43703 | 8.2s |
| 28 | RTN + Smooth+WHT + `SP-RIG-Poly5 2.0b` | 2.0625 | 78.3960 | +198.67% | 49.23% | 76.13% | 0.82300 | 1.19746 | 3.66623 | 7.8s |
| 29 | RTN + Smooth+WHT + `TriWarp-2D 2.0b` | 2.0625 | 85.2794 | +224.89% | 46.87% | 75.73% | 0.95820 | 1.30144 | 3.76058 | 8.1s |
| 30 | RTN + Smooth+WHT + `QTIP-1MAD 2b` (L12) | 2.0625 | 89.3559 | +240.42% | 48.05% | 75.80% | 0.85091 | 1.25531 | 3.83863 | 14.3s |
| 31 | *Baseline* `Q3_0` (INT3 g32 FP16, raw) | 3.5000 | 98.1514 | +273.93% | 44.22% | 72.85% | 1.06652 | 1.43613 | 4.09407 | 0.1s |
| 32 | **GPTQ + Smooth+WHT + `SP-RIG-Poly5 1.5b`** | **1.5625** | **123.2661** | **+369.61%** | **43.63%** | **69.44%** | **1.06046** | **1.79119** | **6.26103** | 13.2s |
| 33 | RTN + Smooth+WHT + `E8-Warp-2` | 2.1250 | 174.6442 | +565.34% | 35.92% | 62.08% | 1.58175 | 2.05691 | 5.66787 | 2.1s |
| 34 | RTN + Smooth+WHT + `SP-RIG-2D 1.5b` | 1.5625 | 888.4170 | +3284.61% | 22.26% | 41.87% | 2.78227 | 3.59285 | 9.49289 | 8.4s |
| 35 | RTN + WHT + `QTIP-1MAD 2b` *(no Smooth)* | 2.0625 | 2391.3881 | +9010.50% | 18.07% | 37.48% | 3.65259 | 4.35746 | 10.72369 | 14.3s |
| 36 | RTN + WHT + `SP-RIG-2D 2.0b` *(no Smooth)* | 2.0625 | 3462.9929 | +13093.01% | 16.40% | 35.87% | 3.88179 | 4.67626 | 11.43976 | 8.2s |
<!-- END GENERATED: qwen3_quality -->

---

## 3. Live AMD Strix Halo (`gfx1151`) Loom 0.3.0 Silicon Benchmarks

### 3.1 Bit-Exact Verification (`loom-test --device=amdgpu --target=amdgpu:gfx1151`)
Every kernel was verified against its pure-NumPy reference decoder on randomized weights and activations (`M = 64, K = 2048` for GEMV; `T = 16, M = 64, K = 64` for WMMA16):
- `bf16_gemv`: `rel_err = 3.59e-07` (**PASS**)
- `q4_0_gemv`: `rel_err = 2.81e-07` (**PASS**)
- `mxfp4_gemv`: `rel_err = 2.37e-07` (**PASS**)
- `e8_warp4_gemv`: `rel_err = 2.62e-07` (**PASS**)
- `e8_warp3_gemv`: `rel_err = 2.03e-07` (**PASS**)
- `trellis_1mad_2b`: `rel_err = 2.54e-07` (**PASS**)
- `sp_rig_2d_2b`: `rel_err = 3.45e-07` (**PASS**)
- `triwarp_2d_2b`: `rel_err = 4.28e-07` (**PASS**)
- `sp_rig_2d_1p5b_gemv`: `rel_err = 3.73e-07` (**PASS**)
- `wht64_prep`: `max_abs = 0.00e+00` (**PASS**)
- `v2_bf16_wmma16`: `rel_err = 2.17e-07` (**PASS**)

### 3.2 `T = 1` Decode GEMV (`M = 8192 × K = 8192`, Round-1 `w32` vs Round-2 `w128`)

Source JSONs: [`data/loom_bench_results.json`](data/loom_bench_results.json) & [`data/loom_bench_v2_results.json`](data/loom_bench_v2_results.json). Generated directly via `python3 formats/check_benchmarks.py --update`.

<!-- BEGIN GENERATED: loom_gemv -->
| Kernel | BPW | Size (MB) | `w32` Cold us | `w128` Cold us | `w128` Cold GB/s | `w128` Warm us | `w128` vs `Q4_0` | `w128` vs `BF16` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16/FP16` | 16.0000 | 134.22 | 1049.95 | 882.47 | 152.17 | 890.47 | 0.49× | 1.00× |
| `Q4_0` (INT4 g32) | 4.5000 | 37.75 | 608.01 | 436.74 | 86.58 | 296.13 | 1.00× | 2.02× |
| `MXFP4` (E2M1 g32) | 4.2500 | 35.65 | 548.03 | — | 65.17* | 329.79* | 1.11×* | 1.92×* |
| **`E8-Warp-4` (g64 E4M3)** | **4.1250** | **34.60** | 499.60 | **351.06** | 98.75 | 141.93 | **1.24×** | **2.51×** |
| **`E8-Warp-3` (g64 E4M3, SoA)** | **3.1250** | **26.21** | 215.02 | **191.25** | 137.41 | 120.89 | **2.28×** | **4.61×** |
| **`1MAD-Warp 3b` (SoA)** | **3.0625** | **25.69** | — | **227.56** | 113.18 | 201.77 | **1.92×** | **3.88×** |
| `QTIP-1MAD 2b` (L12 V1) | 2.0625 | 17.30 | 374.92 | 227.88 | 76.21 | 157.22 | 1.92× | 3.87× |
| **`SP-RIG-2D 2.0b` (`divf` -> `Poly5`)** | **2.0625** | **17.30** | 466.11 | **324.22** | 53.57 | 234.90 | **1.35×** | **2.72×** |
| **`TriWarp-2D 2.0b` (Zero-SFU)** | **2.0625** | **17.30** | 395.26 | **282.52** | 61.47 | 228.27 | **1.55×** | **3.12×** |
| **`SP-RIG-2D 1.5b` (`divf` -> `Poly5`)** | **1.5625** | **13.11** | 463.40 | **279.60** | 47.11 | 268.69 | **1.56×** | **3.16×** |
| `wht64_prep` (`K = 8192`) | — | 0.03 | — | **1.211 us** | — | 1.211 us | *0.28% of Q4_0; 0.63% of E8-3b* | — |
<!-- END GENERATED: loom_gemv -->

*\*`MXFP4` values marked with `*` are from Round-1 `w32` (`data/loom_bench_results.json`).*

### 3.3 `T = 16` FP16 WMMA16 (`vector.mma`, `M = 8192 × K = 8192`, `w128`)

<!-- BEGIN GENERATED: loom_wmma16 -->
| Loom WMMA16 Kernel | BPW | Cold us (`ring=3`) | Cold GB/s | Eff. TF/s | Warm us (`ring=1`) | vs `Q4_0` | vs `BF16` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16/FP16 WMMA16` | 16.0000 | 1618.58 | 83.41 | 1.33 | 1630.74 | 1.44× | 1.00× |
| `Q4_0 WMMA16` | 4.5000 | 2330.87 | 16.53 | 0.92 | 1338.17 | 1.00× | 0.69× |
| **`E8-Warp-4 WMMA16`** | **4.1250** | **1741.56** | 20.32 | 1.23 | 841.38 | **1.34×** | **0.93×** |
| **`E8-Warp-3 WMMA16`** | **3.1250** | **575.33** | 46.93 | 3.73 | 523.17 | **4.05×** | **2.81×** |
| **`SP-RIG-Poly5 2.0b WMMA16`** | **2.0625** | **730.31** | 24.77 | 2.94 | 650.19 | **3.19×** | **2.22×** |
<!-- END GENERATED: loom_wmma16 -->
