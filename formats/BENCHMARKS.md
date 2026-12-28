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

---

## 4. Wave 2: `gfx1151`-Native Peak-Silicon Exploration & Benchmarks

Wave 2 explored 9 novel RDNA 3.5-tailored quantization families across 4 Gaussian rate-distortion rounds, promoted the Pareto winners to full end-to-end `Qwen/Qwen3-0.6B` Block-GPTQ + Diagonal-Hessian-Weighted Viterbi (`HV-Viterbi`) evaluation, verified and benchmarked both zero-LDS and `SelfSynth-LDS` Loom 0.3.0 kernels (`T=1` GEMV and coalesced `T=16` WMMA16) live on `gfx1151`, and audited `HV-Viterbi` on real 551B `DeepSeek-V4.1-Flash-1214` routed MoE experts.

### 4.1 Wave 2 Gaussian Rate-Distortion Pareto Frontier (Rounds 1–4)

Source JSON: [`data/gfx1151_v3_rd_exploration.json`](data/gfx1151_v3_rd_exploration.json) (per-row `eff = R + 0.002` unless `g128` noted).

| Format | Eff. BPW | SNR (dB) | Gap to Shannon | Hardware Decode Primitive |
|---|---:|---:|---:|---|
| **`SP-PermTrellis-16 1.00b`** (`L12 V4`, 1-LUT HiB) | **1.002** | **5.845** | **0.187 dB** | 1× `v_perm_b32` E5M2 HiByte LUT |
| **`SP-PermTrellis-32 1.25b`** (`L13 V4`, FP16) | **1.252** | **7.289** | **0.249 dB** | `SelfSynth-V4` (`32 KiB` LDS) |
| **`SP-BitForge-SWAR 1.25b`** (`L12 V4`) | **1.252** | **7.132** | **0.406 dB** | 5-op SWAR direct FP16 (`0` LUT, `0 B` LDS) |
| **`SP-PermTrellis-32 1.50b`** (`L13 V2`, FP16) | **1.502** | **8.866** | **0.177 dB** | `SelfSynth-LDS` (`16 KiB` LDS) |
| **`SP-BitForge-SWAR 1.50b`** (`L13 V2`) | **1.502** | **8.803** | **0.240 dB** | 5-op SWAR direct FP16 (`0` LUT, `0 B` LDS) |
| **`DualPerm-HiB 2.00b`** (`L13 V2`, tail-stretched) | **2.002** | **11.645** | **0.408 dB** | `SelfSynth-LDS` (`16 KiB`) or 2× `v_perm_b32` |
| **`SP-BitForge-SWAR 2.00b`** (`L13 V2`) | **2.002** | **11.546** | **0.507 dB** | 5-op SWAR direct FP16 (`0` LUT, `0 B` LDS) |
| **`VoroBW16-Rad 2.00b`** (`M=4`, 0-trellis) | **2.002** | **10.515** | **1.538 dB** | 16D Barnes-Wall $\Lambda_{16}$ (`0 B` LDS) |
| **`VoroE8-Rad 2.00b`** (`M=4`, 0-trellis) | **2.002** | **10.109** | **1.944 dB** | 8D Voronoi $E_8$ (`0 B` LDS) |
| **`SymPerm4D 2.00b`** (16 shapes + 4 signs) | **2.002** | **9.905** | **2.148 dB** | 0-trellis 4D `v_perm_b32` (`0 B` LDS) |
| **`DualPerm-HiB 2.50b`** (`L13 V2`) | **2.502** | **14.420** | **0.644 dB** | `SelfSynth-LDS` (`16 KiB`) |
| **`DualPerm-HiB 3.00b`** (`L13 V1`) | **3.002** | **17.501** | **0.572 dB** | `SelfSynth-LDS` (`8 KiB` LDS) |
| **`VoroBW16-Rad 3.00b`** (`M=8`, 0-trellis) | **3.002** | **16.102** | **1.972 dB** | 16D Barnes-Wall $\Lambda_{16}$ (`0 B` LDS) |
| **`VoroE8-Rad 3.00b`** (`M=8`, 0-trellis) | **3.002** | **15.710** | **2.364 dB** | 8D Voronoi $E_8$ (`0 B` LDS) |
| **`DualPerm-HiB 4.00b`** (`L13 V1`) | **4.002** | **22.903** | **1.191 dB** | `SelfSynth-LDS` (`8 KiB` LDS) — `+1.72 dB` > `E8-Warp-4` |
| **`VoroBW16-Rad 4.00b`** (`M=16`, 0-trellis) | **4.002** | **21.883** | **2.211 dB** | 16D Barnes-Wall $\Lambda_{16}$ (`0 B` LDS) |
| **`VoroE8-Rad 4.00b`** (`M=16`, 0-trellis) | **4.002** | **21.436** | **2.659 dB** | 8D Voronoi $E_8$ (`0 B` LDS) |
| **`PermNF4 4.00b`** / **`BitForge-FP4`** | **4.002** | **19.676 / 19.631** | **4.418 / 4.463 dB** | 0-trellis `v_perm_b32` / 1.5-op SWAR (`0 B` LDS) |

#### Negative & Sub-Optimal Explorations (Documented for Reproducibility)

| Abandoned / Sub-Optimal Family | Measured Result | Why Superseded |
|---|---|---|
| `ConvTCQ-1D / 2D / 4D` (`S=16..256`) | `5.32 / 10.75 / 15.96 / 20.81 dB` (`1–4b`) | Linear 4-coset convolutional shaping caps `0.8–2.1 dB` below nonlinear stratified trellises (`DualPerm-HiB`, `SP-PermTrellis`). |
| `HadSum` (Multi-Bit Binary WHT64) | `6.89 / 9.29 / 11.42 / 13.58 dB` (`1.5–3b`) | Multi-plane 1-bit WHT64 superposition trails `DualPerm-HiB` by `2.35–3.92 dB`. |
| `Butterfly-Perm8` (`2.0b` / `2.5b`) | `4.24 / 8.46 dB` | Fixed-magnitude permutation butterflies lack radial freedom (`6.6–7.8 dB` gap to Shannon). |
| `UniAVQ-8D` / `Gosset-1b` / `DualGosset-2b` | `4.96 dB` (`1b`), `9.88–10.22 dB` (`2b`), `15.64 dB` (`3b`) | Zero-trellis 8D additive VQ trails `VoroBW16-Rad` (`10.52 / 16.10 dB`) and `DualPerm-HiB` (`11.65 / 17.50 dB`) while needing `4–12 KiB` disk codebooks. |
| `ZeroMul-SWAR 2.06b` (0-Mul, 0-LUT, 0-LDS) | `318.7 us` cold / `275.1 us` warm (`T=1`) | Replacing `v_mul_lo_u32` with scalar shift-XOR-add chains emitted more total VALU instructions than `SP-BitForge-SWAR` (`265.6 us`) and `SelfSynth-LDS` (`160.6 us`). |
| `DualPerm-HiB 4.0b (per-blk512)` scale | `Qwen3 PPL = 27.910` (`+6.33% ΔPPL`) | Removing `g=128 E4M3FN` micro-scales (`26.719`, `+1.79%`) more than tripled `ΔPPL` under Block-GPTQ for only `0.047 bpw` saved. |

### 4.2 Wave 2 End-to-End `Qwen/Qwen3-0.6B` Quality Suite (Block-GPTQ & `HV-Viterbi`)

Source JSON: [`data/qwen3_gfx1151_v3.json`](data/qwen3_gfx1151_v3.json). Identical 196-layer evaluation protocol (`BF16 Ref PPL = 26.2487`).

| Rank | Format | BPW | PPL | `ΔPPL%` | Top-1 | Top-5 | KL med | KL mean | KL p95 | Quant Time |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| — | **BF16 Reference** | 16.000 | 26.2487 | +0.00% | 100.00% | 100.00% | 0.0000 | 0.0000 | 0.0000 | 0.0s |
| 1 | **`DualPerm-HiB 4.0b` (`L12`, `SW+GPTQ+HV-Viterbi`)** | **4.062** | **26.4320** | **+0.70%** | **88.20%** | — | **0.0216** | — | — | 19.3s |
| 2 | **`DualPerm-HiB 4.0b` (`L12`, `SW+GPTQ`)** | **4.062** | **26.7187** | **+1.79%** | **88.74%** | **99.46%** | **0.0210** | **0.0453** | **0.1551** | 18.4s |
| 3 | **`DualPerm-HiB 4.0b` (`L13`, `SW+GPTQ`)** | **4.062** | **26.8432** | **+2.27%** | **88.77%** | **99.51%** | **0.0204** | **0.0422** | **0.1463** | 40.0s |
| 4 | **`VoroE8-Rad 4.0b` (0-trellis, `SW+GPTQ`)** | **4.062** | **27.1900** | **+3.59%** | **87.22%** | **99.22%** | **0.0302** | **0.0627** | **0.2107** | 11.7s |
| 5 | **`VoroBW16-Rad 4.0b` (0-trellis, `SW+GPTQ`)** | **4.062** | **27.3980** | **+4.38%** | **87.29%** | **99.34%** | **0.0263** | **0.0576** | **0.1946** | 23.4s |
| 6 | **`BitForge-FP4` (0-trellis, 0-LUT, `SW+GPTQ`)** | **4.125** | **27.5804** | **+5.07%** | **85.73%** | **98.94%** | **0.0375** | **0.0773** | **0.2538** | 7.2s |
| 7 | **`Hybrid DualPerm-4b/3b` (`SW+GPTQ`)** | **3.462** | **27.9578** | **+6.51%** | **83.42%** | **98.46%** | **0.0488** | **0.1025** | **0.3591** | 40.1s |
| 8 | **`DualPerm-HiB 3.0b` (`L12`, `SW+GPTQ+HV-Viterbi`)** | **3.062** | **28.1990** | **+7.43%** | **80.63%** | — | **0.0756** | — | — | 19.5s |
| 9 | **`DualPerm-HiB 3.0b` (`L13`, `SW+GPTQ`)** | **3.062** | **28.3815** | **+8.13%** | **80.59%** | **97.84%** | **0.0734** | **0.1427** | **0.4890** | 40.2s |
| 10 | **`Hybrid 0-Trellis VoroBW16 4b/3b` (`SW+GPTQ`)** | **3.462** | **28.5373** | **+8.72%** | **80.99%** | **98.12%** | **0.0639** | **0.1375** | **0.4775** | 23.6s |
| 11 | **`VoroBW16-Rad 3.0b` (0-trellis, `SW+GPTQ`)** | **3.062** | **29.5510** | **+12.58%** | **77.61%** | **96.91%** | **0.1029** | **0.1978** | **0.6573** | 23.8s |
| 12 | **`DualPerm-HiB 2.5b` (`L13`, `SW+GPTQ`)** | **2.562** | **31.6518** | **+20.58%** | **74.24%** | **95.54%** | **0.1456** | **0.2774** | **0.9648** | 24.4s |
| 13 | **`Hybrid Attn DualPerm-3b + MLP SWAR-2b`** | **2.462** | **35.0613** | **+33.57%** | **69.19%** | **93.07%** | **0.2052** | **0.3983** | **1.4367** | 30.7s |
| 14 | **`DualPerm-HiB 2.0b` (`L13`, `SW+GPTQ`)** | **2.062** | **38.8880** | **+48.15%** | **64.70%** | **89.87%** | **0.3285** | **0.5674** | **1.9187** | 24.4s |
| 15 | **`SP-BitForge-SWAR 2.0b` (0-LUT, `SW+GPTQ`)** | **2.062** | **39.6192** | **+50.94%** | **63.80%** | **89.08%** | **0.3307** | **0.5774** | **1.9995** | 24.4s |
| 16 | **`SP-PermTrellis 2.0b` (INT8 `dot4`, `SW+GPTQ`)** | **2.062** | **40.1450** | **+52.94%** | **63.47%** | **89.15%** | **0.3659** | **0.6045** | **2.0366** | 12.9s |
| 17 | **`SymPerm4D 2.0b` (0-trellis, `SW+GPTQ`)** | **2.062** | **66.1925** | **+152.18%** | **53.23%** | **79.69%** | **0.6425** | **1.0971** | **3.7437** | 6.3s |
| 18 | **`SP-PermTrellis 1.5b` (`L13`, `SW+GPTQ`)** | **1.562** | **116.6638** | **+344.46%** | **44.48%** | **70.21%** | **1.0416** | **1.6987** | **5.7455** | 24.6s |
| 19 | **`SP-BitForge-SWAR 1.5b` (0-LUT, `SW+GPTQ`)** | **1.562** | **143.5205** | **+446.77%** | **41.35%** | **66.92%** | **1.1772** | **1.9441** | **6.5810** | 24.6s |

### 4.3 Wave 2 Live `gfx1151` Loom 0.3.0 Silicon Benchmarks (`M = 8192 × K = 8192`)

Source JSON: [`data/loom_bench_gfx1151_v3_v4.json`](data/loom_bench_gfx1151_v3_v4.json). All 12 representative Wave 2 kernels (`v3_*` and `v4_*`) passed bit-exact `loom-test --device=amdgpu --target=amdgpu:gfx1151` verification against pure-NumPy reference decoders (`rel_err = 6.10e-08` to `4.89e-04`, all **PASS**).

#### `T = 1` Decode GEMV (Cold DRAM `ring=3` vs Warm MALL `ring=1`)

| Kernel | BPW | Size (MB) | LDS | Rows/Wave | Cold us | Cold GB/s | Warm us | vs `BF16` (`857.1 us`) | vs `Q4_0` (`436.7 us`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref:* `BF16` (Coalesced) | 16.000 | 134.2 | `0 B` | `2r` | **857.1** | 156.6 | 883.8 | 1.00× | 0.51× |
| **`SelfSynth-V4 1.31b`** (`V=4`) | **1.312** | **11.0** | `32 KiB` | `4r` | **76.9** | **143.3** | **71.4** | **11.15×** | **5.68×** |
| **`SelfSynth-SWAR 1.56b`** | **1.562** | **13.1** | `16 KiB` | `4r` | **117.0** | **112.0** | **74.6** | **7.33×** | **3.73×** |
| **`SelfSynth-DualPerm/SWAR 2.06b`** | **2.062** | **17.3** | `16 KiB` | `2r` | **160.6** | **107.7** | 135.3 (`88.9` `4r`) | **5.34×** | **2.72×** |
| **`SymPerm4D 2.06b`** (0-trellis) | **2.062** | **17.3** | `0 B` | `2r` | **178.9** | **96.7** | **49.6** (`349 GB/s`!) | **4.79×** | **2.44×** |
| **`SelfSynth-DualPerm 3.06b`** | **3.062** | **25.7** | `8 KiB` | `2r` | **181.6** | **141.5** | **136.5** (`124.4` `4r`) | **4.72×** | **2.40×** |
| **`SP-BitForge-SWAR 1.56b`** (0-LUT) | **1.562** | **13.1** | `0 B` | `2r` | **225.7** | 58.1 | 201.6 | **3.80×** | **1.93×** |
| **`SP-PermTrellis-16 1.06b`** (`v_dot4i`) | **1.062** | **8.9** | `0 B` | `2r` | **242.7** | 36.7 | 210.9 | **3.53×** | **1.80×** |
| **`SP-BitForge-SWAR 2.06b`** (0-LUT) | **2.062** | **17.3** | `0 B` | `2r` | **265.6** | 65.1 | 219.6 | **3.23×** | **1.64×** |
| **`SelfSynth-DualPerm 4.06b`** | **4.062** | **34.1** | `8 KiB` | `2r` | **266.2** | **128.0** | **119.2** | **3.22×** | **1.64×** |
| **`PermNF4 4.125b`** (1-LUT) | **4.125** | **34.6** | `0 B` | `2r` | **328.4** | **105.4** | **100.9** (`90.5` `4r`) | **2.61×** | **1.33×** |
| **`BitForge-FP4 4.125b`** (0-LUT) | **4.125** | **34.6** | `0 B` | `2r` | **338.1** | **102.3** | **125.4** | **2.53×** | **1.29×** |
| *Ablation:* `DualPerm 4.06b` (0B LDS) | 4.062 | 34.1 | `0 B` | `2r` | 501.9 | 67.9 | 468.2 | 1.71× | 0.87× |

#### Coalesced `T = 16` FP16 WMMA16 (`[M/16, k_blk, word, 16]`, Cold DRAM `ring=3`)

| Loom WMMA16 Kernel | BPW | LDS | Cold us | Cold GB/s | Eff. TF/s | Warm us | vs `BF16` (`759.3 us`) | vs `Q4_0` (`2330.9 us`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| *Ref:* `BF16 WMMA16` (Coalesced) | 16.000 | `0 B` | **759.3** | 176.8 | 2.83 | 768.2 | 1.00× | 3.07× |
| **`SelfSynth-V4 1.31b WMMA16`** | **1.312** | `32 KiB` | **148.5** | 74.1 | **14.46** | 158.1 | **5.11×** | **15.70×** |
| **`SelfSynth-SWAR 1.56b WMMA16`** | **1.562** | `16 KiB` | **155.3** | 84.4 | **13.83** | 142.4 | **4.89×** | **15.01×** |
| **`SelfSynth-DualPerm/SWAR 2.06b WMMA16`** | **2.062** | `16 KiB` | **158.4** | **109.2** | **13.55** | 143.2 | **4.79×** | **14.71×** |
| **`PermNF4 4.125b WMMA16`** (1-LUT) | **4.125** | `0 B` | **258.1** | **134.1** | **8.32** | 155.5 | **2.94×** | **9.03×** |
| **`SelfSynth-DualPerm 3.06b WMMA16`** | **3.062** | `8 KiB` | **258.7** | 99.3 | **8.30** | 235.0 | **2.94×** | **9.01×** |
| **`BitForge-FP4 4.125b WMMA16`** (0-LUT) | **4.125** | `0 B` | **262.9** | **131.6** | **8.17** | 261.7 | **2.89×** | **8.86×** |
| **`SelfSynth-DualPerm 4.06b WMMA16`** | **4.062** | `8 KiB` | **277.8** | **122.7** | **7.73** | 265.7 | **2.73×** | **8.39×** |
| **`SP-PermTrellis-16 1.06b WMMA16`** | **1.062** | `0 B` | **462.8** | 19.3 | **4.64** | 441.5 | **1.64×** | **5.04×** |
| **`SP-BitForge-SWAR 2.06b WMMA16`** | **2.062** | `0 B` | **468.8** | 36.9 | **4.58** | 485.8 | **1.62×** | **4.97×** |
| *Ablation:* `DualPerm 4.06b WMMA16` (0B LDS) | 4.062 | `0 B` | 985.2 | 34.6 | 2.18 | 985.1 | 0.77× | 2.37× |

### 4.4 Real 551B `DeepSeek-V4.1-Flash-1214` Routed MoE Expert `HV-Viterbi` Audit

Source JSON: [`data/ds41_hv_viterbi_audit.json`](data/ds41_hv_viterbi_audit.json). Evaluated on real `DeepSeek-V4.1-Flash-1214` MXFP4 routed experts (`layers.0.ffn.experts.0..3.w1`, `layers.14.ffn.experts.0..3.w1`, `layers.14.ffn.experts.0..3.w2`) under realistic 50× skewed input channel variances (`0.000 bpw` overhead, identical `SelfSynth-LDS` decode kernel).

| Target `SelfSynth-LDS` Format | BPW | `L0 w1` Unweighted → `HV-Viterbi` | `L14 w1` Unweighted → `HV-Viterbi` | `L14 w2` Unweighted → `HV-Viterbi` | Mean Output SNR Gain |
|---|---:|---:|---:|---:|---:|
| **`SelfSynth-V4 1.31b`** (`76.9 us`) | 1.312 | `7.19` → **`9.76 dB`** (`+2.57`) | `7.19` → **`9.67 dB`** (`+2.48`) | `7.20` → **`9.69 dB`** (`+2.50`) | **`+2.52 dB`** |
| **`SelfSynth-SWAR 1.56b`** (`117.0 us`) | 1.562 | `8.71` → **`11.32 dB`** (`+2.61`) | `8.71` → **`11.22 dB`** (`+2.51`) | `8.71` → **`11.26 dB`** (`+2.55`) | **`+2.56 dB`** |
| **`SelfSynth-DualPerm 2.06b`** (`160.6 us`) | 2.062 | `11.50` → **`14.23 dB`** (`+2.73`) | `11.50` → **`14.12 dB`** (`+2.63`) | `11.51` → **`14.17 dB`** (`+2.67`) | **`+2.68 dB`** |
| **`SelfSynth-DualPerm 3.06b`** (`181.6 us`) | 3.062 | `17.26` → **`19.90 dB`** (`+2.64`) | `17.28` → **`19.81 dB`** (`+2.53`) | `17.27` → **`19.84 dB`** (`+2.57`) | **`+2.58 dB`** |
| **`SelfSynth-DualPerm 4.06b`** (`266.2 us`) | 4.062 | `22.62` → **`25.04 dB`** (`+2.43`) | `22.76` → **`25.12 dB`** (`+2.36`) | `22.71` → **`25.14 dB`** (`+2.43`) | **`+2.41 dB`** |
>>>>>>> bf80628 (docs(formats): add Wave 2 gfx1151-native SelfSynth-LDS, BitForge-SWAR, Voro-Lattice, and HV-Viterbi results)
