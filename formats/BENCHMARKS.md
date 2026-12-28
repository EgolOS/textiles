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

Source JSONs: [`data/qwen3_eval_results.json`](data/qwen3_eval_results.json) (RTN) and [`data/qwen3_gptq_results.json`](data/qwen3_gptq_results.json) (Block-GPTQ). Sorted by held-out perplexity.

| Rank | Format | BPW | PPL | `ΔPPL%` | Top-1 | Top-5 | KL med | KL mean | KL p95 | Quant Time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | **BF16 Reference** | 16.000 | 26.2487 | +0.00% | 100.00% | 100.00% | 0.0000 | 0.0000 | 0.0000 | 0.0s |
| 1 | **GPTQ + Smooth+WHT + `E8-Warp-4`** | **4.125** | **27.4060** | **+4.41%** | **86.58%** | **99.39%** | **0.0274** | **0.0568** | **0.1995** | 9.1s |
| 2 | RTN + Smooth+WHT + `E8-Warp-4` | 4.125 | 28.3477 | +8.00% | 83.34% | 98.83% | 0.0467 | 0.0884 | 0.3001 | 2.0s |
| 3 | **GPTQ + Smooth+WHT + `1MAD-Warp 3b`** | **3.062** | **28.7114** | **+9.38%** | **80.12%** | **97.86%** | **0.0773** | **0.1404** | **0.5037** | 18.6s |
| 4 | RTN + Smooth+WHT + `Had-Cubic4` | 4.125 | 29.1032 | +10.88% | 81.67% | 98.32% | 0.0662 | 0.1157 | 0.3791 | 1.3s |
| 5 | **GPTQ Hybrid (`Attn E8-4b + MLP E8-3b`)** | **3.520** | **29.5056** | **+12.41%** | **80.19%** | **97.80%** | **0.0702** | **0.1449** | **0.5497** | 9.0s |
| 6 | *Baseline* `NVFP4` (E2M1 g16 E4M3, raw) | 4.500 | 29.7295 | +13.26% | 78.22% | 97.60% | 0.1018 | 0.1680 | 0.5322 | 0.8s |
| 7 | RTN + WHT + `E8-Warp-4` *(no Smooth)* | 4.125 | 29.8055 | +13.55% | 76.72% | 96.95% | 0.1253 | 0.2007 | 0.6361 | 2.0s |
| 8 | Smooth+WHT + `MXFP4` (g32 E8M0) | 4.250 | 29.9659 | +14.16% | 78.00% | 97.28% | 0.0959 | 0.1675 | 0.5471 | 1.1s |
| 9 | **GPTQ + Smooth+WHT + `E8-Warp-3`** | **3.125** | **30.0138** | **+14.34%** | **77.45%** | **96.84%** | **0.1066** | **0.2030** | **0.7300** | 8.9s |
| 10 | *Baseline* `Q4_0` (INT4 g32 FP16, raw) | 4.500 | 31.3208 | +19.32% | 74.64% | 96.32% | 0.1607 | 0.2449 | 0.7380 | 0.1s |
| 11 | RTN + Smooth+WHT + `1MAD-Warp 3b` | 3.062 | 31.6634 | +20.63% | 75.35% | 96.48% | 0.1255 | 0.2236 | 0.7466 | 13.9s |
| 12 | **GPTQ + Smooth+WHT + `SP-RIG-Poly5 2.5b`** | **2.562** | **32.7304** | **+24.69%** | **72.85%** | **94.81%** | **0.1604** | **0.3119** | **1.0868** | 13.9s |
| 13 | RTN + Smooth+WHT + `QTIP-1MAD 3b` | 3.062 | 32.9469 | +25.52% | 74.66% | 95.96% | 0.1370 | 0.2423 | 0.8087 | 14.0s |
| 14 | RTN + Smooth+WHT + `SP-RIG-2D 3.0b` (L13) | 3.062 | 33.7383 | +28.53% | 74.09% | 95.82% | 0.1430 | 0.2587 | 0.8855 | 22.4s |
| 15 | RTN Hybrid (`Attn E8-4b + MLP E8-3b`) | 3.520 | 34.7458 | +32.37% | 74.19% | 96.02% | 0.1389 | 0.2498 | 0.8310 | 2.0s |
| 16 | *Baseline* `MXFP4` (E2M1 g32 E8M0, raw) | 4.250 | 35.2414 | +34.26% | 71.99% | 95.25% | 0.1746 | 0.2814 | 0.8775 | 0.8s |
| 17 | **GPTQ Hybrid (`Attn E8-3b + MLP SP-Poly5 2.0b`)** | **2.490** | **35.9772** | **+37.06%** | **67.78%** | **91.88%** | **0.2447** | **0.4601** | **1.6254** | 11.7s |
| 18 | RTN + Smooth+WHT + `E8-Warp-3` | 3.125 | 36.8923 | +40.55% | 69.67% | 93.73% | 0.2195 | 0.3690 | 1.2200 | 2.1s |
| 19 | RTN Hybrid (`Attn E8-3b + MLP SP-RIG 2.5b`) | 2.790 | 39.4614 | +50.34% | 67.72% | 92.36% | 0.2657 | 0.4366 | 1.4217 | 5.8s |
| 20 | **GPTQ + Smooth+WHT + `SP-RIG-Poly5 2.0b`** | **2.062** | **40.8644** | **+55.68%** | **62.74%** | **88.69%** | **0.3488** | **0.6305** | **2.1302** | 13.0s |
| 21 | RTN + WHT + `QTIP-1MAD 3b` *(no Smooth)* | 3.062 | 41.3999 | +57.72% | 63.79% | 90.67% | 0.3339 | 0.5179 | 1.6050 | 13.7s |
| 22 | RTN + Smooth+WHT + `SP-RIG-2D 2.5b` (Rat2) | 2.562 | 41.8404 | +59.40% | 64.89% | 90.80% | 0.3150 | 0.5067 | 1.6638 | 8.7s |
| 23 | RTN + Smooth+WHT + `SP-RIG-Poly5 2.5b` | 2.562 | 46.7077 | +77.94% | 62.67% | 89.64% | 0.3497 | 0.5666 | 1.8060 | 9.0s |
| 24 | RTN + Salient2% + Smooth+WHT + `SP-RIG 2.0b` | 2.370 | 48.9830 | +86.61% | 58.18% | 85.70% | 0.5217 | 0.7443 | 2.3081 | 7.8s |
| 25 | RTN Hybrid (`Attn E8-3b + MLP SP-RIG 2.0b`) | 2.490 | 50.2184 | +91.32% | 60.18% | 86.15% | 0.4520 | 0.7069 | 2.3325 | 5.3s |
| 26 | RTN + Smooth+WHT + `SP-RIG-2D 2.0b` (Rat2) | 2.062 | 70.0080 | +166.71% | 51.14% | 78.88% | 0.7500 | 1.0764 | 3.4370 | 8.2s |
| 27 | RTN + Smooth+WHT + `SP-RIG-Poly5 2.0b` | 2.062 | 78.3963 | +198.67% | 49.23% | 76.13% | 0.8230 | 1.1815 | 3.6662 | 7.8s |
| 28 | RTN + Smooth+WHT + `TriWarp-2D 2.0b` | 2.062 | 85.2793 | +224.89% | 46.87% | 75.73% | 0.9582 | 1.2738 | 3.7606 | 8.1s |
| 29 | RTN + Smooth+WHT + `QTIP-1MAD 2b` | 2.062 | 89.3555 | +240.42% | 48.06% | 75.80% | 0.8509 | 1.2463 | 3.8386 | 14.3s |
| 30 | *Baseline* `Q3_0` (INT3 g32 FP16, raw) | 3.500 | 98.1514 | +273.93% | 44.21% | 72.85% | 1.0665 | 1.4361 | 4.0941 | 0.1s |
| 31 | **GPTQ + Smooth+WHT + `SP-RIG-Poly5 1.5b`** | **1.562** | **123.2660** | **+369.61%** | **43.63%** | **69.43%** | **1.0605** | **1.7717** | **6.2610** | 13.2s |
| 32 | RTN + Smooth+WHT + `E8-Warp-2` | 2.125 | 174.6435 | +565.34% | 35.92% | 62.08% | 1.5818 | 2.0372 | 5.6679 | 2.1s |
| 33 | RTN + Smooth+WHT + `SP-RIG-2D 1.5b` | 1.562 | 888.4168 | +3284.6% | 22.26% | 41.87% | 2.7823 | 3.5393 | 9.4929 | 8.4s |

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

Source JSONs: [`data/loom_bench_results.json`](data/loom_bench_results.json) & [`data/loom_bench_v2_results.json`](data/loom_bench_v2_results.json).

| Kernel | BPW | Size (MB) | `w32` Cold us | `w128` Cold us | `w128` Cold GB/s | `w128` Warm us | `w128` vs `Q4_0` | `w128` vs `BF16` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `BF16/FP16` | 16.000 | 134.2 | 1050.0 | **882.5** | 152.2 | 890.5 | 0.49× | 1.00× |
| `Q4_0` (INT4 g32) | 4.500 | 37.7 | 608.0 | **436.7** | 86.6 | 296.1 | 1.00× | 2.02× |
| `MXFP4` (E2M1 g32) | 4.250 | 35.7 | 548.0 | — | 65.2* | 329.8* | 1.11×* | 1.92×* |
| **`E8-Warp-4`** (g64 E4M3) | **4.125** | **34.6** | 499.6 | **351.1** | 98.8 | 141.9 | **1.24×** | **2.51×** |
| **`E8-Warp-3`** (g64 E4M3, SoA) | **3.125** | **26.2** | 215.0 | **191.2** | **137.4** | **120.9** | **2.28×** | **4.61×** |
| **`1MAD-Warp 3b`** (SoA) | **3.062** | **25.7** | — | **227.6** | 113.2 | 201.8 | **1.92×** | **3.88×** |
| `QTIP-1MAD 2b` (L12 V1) | 2.062 | 17.3 | 374.9 | **227.9** | 76.2 | 157.2 | 1.92× | 3.87× |
| **`SP-RIG-2D 2.0b`** (`divf` $\to$ `Poly5`) | **2.062** | **17.3** | 466.1 | **324.2** | 53.6 | 234.9 | **1.35×** | **2.72×** |
| **`TriWarp-2D 2.0b`** (Zero-SFU) | **2.062** | **17.3** | 395.3 | **282.5** | 61.5 | 228.3 | **1.55×** | **3.12×** |
| **`SP-RIG-2D 1.5b`** (`divf` $\to$ `Poly5`) | **1.562** | **13.1** | 463.4 | **279.6** | 47.1 | 268.7 | **1.56×** | **3.16×** |
| `wht64_prep` (`K = 8192`) | — | 0.03 | — | **1.21 us** | — | 1.21 us | *<0.3% of GEMV* | — |

### 3.3 `T = 16` FP16 WMMA16 (`vector.mma`, `M = 8192 × K = 8192`, `w128`)

| Loom WMMA16 Kernel | BPW | Cold us (`ring=3`) | Cold GB/s | Eff. TF/s | Warm us (`ring=1`) | vs `Q4_0` | vs `BF16` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `BF16/FP16 WMMA16` | 16.000 | 1618.6 | 83.4 | 1.33 | 1630.7 | 1.44× | 1.00× |
| `Q4_0 WMMA16` | 4.500 | 2330.9 | 16.5 | 0.92 | 1338.2 | 1.00× | 0.69× |
| **`E8-Warp-4 WMMA16`** | **4.125** | **1741.6** | 20.3 | 1.23 | 841.4 | **1.34×** | 0.93× |
| **`E8-Warp-3 WMMA16`** | **3.125** | **575.3** | **46.9** | **3.73** | **523.2** | **4.05×** | **2.81×** |
| **`SP-RIG-Poly5 2.0b WMMA16`** | **2.062** | **730.3** | 24.8 | 2.94 | 650.2 | **3.19×** | **2.22×** |
