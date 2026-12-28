# Loom-Native Quantization Formats (`gfx1151` / RDNA 3.5)

Technical specifications, mathematical derivations, Loom 0.3.0 IR decode kernels, and empirical silicon benchmarks for a family of **zero-LUT, zero-LDS quantization formats** designed to shrink large language models while **preserving BF16-class intelligence and reducing inference latency** on memory-bandwidth-bound GPUs (specifically AMD Strix Halo `gfx1151`, Radeon 8060S, 40 CUs, ~215 GB/s unified DRAM, 32 MB MALL, 54.3 TF/s FP16 WMMA).

---

## Core Design Principles

1. **Zero Lookup Tables & Zero LDS for Weight Decode:** Every format decodes purely in VGPRs via integer bit-ops, hardware `vector.dot4i<u8u8>`, and dual-issue FP32/FP16 FMAs. Leaving 100% of LDS untouched preserves `2 WGs/CU` occupancy and avoids shared-memory contention with MoE/MLA kernels.
2. **Exploit Free VALU Budget Under Memory-Bound Decode:** At 2–4 bpw on `gfx1151` (`215 GB/s` DRAM vs. `27 TF/s` FP32 / `54 TF/s` FP16 VALU), decode provides **30–60+ VALU ops per weight** of headroom. Spending 4–12 ALU ops per weight to close 3–6 dB of the Shannon rate-distortion gap yields strictly smaller models *and* lower wall-clock latency.
3. **Zero-Runtime-Cost Quality Multipliers:** Every format pairs with **RMSNorm-fused Curvature Equalization (`Smooth`, $\gamma = 0.5$)**, **Block Walsh-Hadamard Transform (`WHT B = 64`, `1.21 us` on `K = 8192`)**, and **Exact Block-GPTQ** (Cholesky Hessian error compensation in the rotated basis) — adding zero extra bits and zero kernel changes.

---

## Format Catalogue & Pareto Summary

All LLM metrics are end-to-end on `Qwen/Qwen3-0.6B` (all 196 linear layers quantized simultaneously; 16,384 held-out WikiText-2 raw test tokens; `BF16 PPL = 26.249`). All latency numbers are live `gfx1151` `loom-benchmark --measure=dispatch_complete` cold-DRAM (`--input-ring-count=3`) runs on `M = 8192 × K = 8192` (`67.1M` weights, `workgroup_size = 128`).

| Format | Spec Doc | Eff. BPW | Gaussian SNR | `Qwen3-0.6B` PPL (`ΔPPL%`, GPTQ) | Top-1 / KL med | `T=1` GEMV (`vs Q4_0`) | `T=16` WMMA (`vs Q4_0`) | Decode Class |
|---|---|---:|---:|---:|---:|---:|---:|---|
| *Ref:* `BF16` | — | 16.000 | $\infty$ | 26.249 (`+0.00%`) | 100.0% / 0.0000 | 882.5 us (`0.49×`) | 1618.6 us (`1.44×`) | Dense FP16/BF16 |
| *Base:* `NVFP4` | — | 4.500 | 20.43 dB | 29.730 (`+13.26%`) | 78.22% / 0.1018 | — | — | E2M1 + E4M3/16 |
| *Base:* `Q4_0` | — | 4.500 | 20.28 dB | 31.321 (`+19.32%`) | 74.64% / 0.1607 | 436.7 us (`1.00×`) | 2330.9 us (`1.00×`) | INT4 + FP16/32 |
| *Base:* `MXFP4` | — | 4.250 | 18.75 dB | 35.241 (`+34.26%`) | 71.99% / 0.1746 | 548.0 us* (`1.11×`*) | — | E2M1 + E8M0/32 |
| **`E8-Warp-4`** | [e8-warp.md](e8-warp.md) | **4.1250** | **21.18 dB** | **27.406 (`+4.41%`)** | **86.58% / 0.0274** | **351.1 us (`1.24×`)** | **1741.6 us (`1.34×`)** | Zero-LUT $E_8$ Lattice |
| **`Had-Cubic4`** | [had-cubic.md](had-cubic.md) | **4.1250** | **20.32 dB** | 29.103* (`+10.88%`*) | 81.67% / 0.0662 | — | — | Zero-LUT Cubic Scalar |
| **`Hybrid E8-4b/3b`** | [hybrid-recipes.md](hybrid-recipes.md) | **3.5250** | — | **29.506 (`+12.41%`)** | **80.19% / 0.0702** | **~230 us‡ (`~1.9×`)** | **~850 us‡ (`~2.7×`)** | Attn `E8-4b` + MLP `E8-3b` |
| **`E8-Warp-3`** | [e8-warp.md](e8-warp.md) | **3.1250** | **15.53 dB** | **30.014 (`+14.34%`)** | **77.45% / 0.1066** | **191.3 us (`2.28×`)** | **575.3 us (`4.05×`)** | Zero-LUT $E_8$ Lattice |
| **`1MAD-Warp 3b`** | [1mad-warp.md](1mad-warp.md) | **3.0625** | **17.50 dB** | **28.711 (`+9.38%`)** | **80.12% / 0.0773** | **227.6 us (`1.92×`)** | — | `v_dot4` + 1-FMA Trellis |
| **`SP-RIG-Poly5 2.5b`** | [sp-rig-2d.md](sp-rig-2d.md) | **2.5625** | **14.53 dB**† | **32.730 (`+24.69%`)** | **72.85% / 0.1604** | **~300 us‡ (`~1.45×`)** | — | Kronecker $R_2$ $V=2$ Trellis |
| **`Hybrid E8-3b/SP-2b`** | [hybrid-recipes.md](hybrid-recipes.md) | **2.4875** | — | **35.977 (`+37.06%`)** | **67.78% / 0.2447** | **~285 us‡ (`~1.53×`)** | **~690 us‡ (`~3.4×`)** | Attn `E8-3b` + MLP `SP-2b` |
| **`SP-RIG-Poly5 2.0b`** | [sp-rig-2d.md](sp-rig-2d.md) | **2.0625** | **11.74 dB**† | **40.864 (`+55.68%`)** | **62.74% / 0.3488** | **324.2 us (`1.35×`)** | **730.3 us (`3.19×`)** | Kronecker $R_2$ $V=2$ Trellis |
| **`TriWarp-2D 2.0b`** | [triwarp-2d.md](triwarp-2d.md) | **2.0625** | **11.52 dB** | 85.279* (`+224.89%`*) | 46.87% / 0.9582 | **282.5 us (`1.55×`)** | — | Zero-SFU Byte-Pair Trellis |
| **`SP-RIG-Poly5 1.5b`** | [sp-rig-2d.md](sp-rig-2d.md) | **1.5625** | **8.91 dB**† | **123.266 (`+369.61%`)** | 43.63% / 1.0605 | **279.6 us (`1.56×`)** | — | 0.50 dB from Shannon |

*\*`Had-Cubic4` and `TriWarp-2D` quality rows are RTN (`Smooth+WHT`, no GPTQ); `MXFP4` latency is Round-1 `w32` (`548.0 us` vs `Q4_0` `608.0 us`). †Gaussian SNR shown for `L=13` `SP-RIG-2D`. ‡Estimated weighted averages from measured component kernels (not standalone hybrid kernel dispatches).*

---

## Quick Format Selection Guide

- **Want near-lossless 4-bit quality that crushes `NVFP4`, `Q4_0`, and `MXFP4` at smaller size?**
  Use **[`E8-Warp-4`](e8-warp.md)** (`4.125 bpw`, GPTQ + `Smooth+WHT`). Zero LUTs, zero LDS, zero trellis dependencies, `9.1s` offline quant on 0.6B.
- **Want the fastest possible Loom `T=1` & `T=16` verify kernel that still beats `Q4_0` quality?**
  Use **[`E8-Warp-3`](e8-warp.md)** (`3.125 bpw`, GPTQ + `Smooth+WHT`): `2.28×` faster `T=1` GEMV and `4.05×` faster `T=16` WMMA16 than `Q4_0`, with zero trellis encoding overhead.
- **Want 4.50-bit `NVFP4`-beating intelligence at 3.06 bpw?**
  Use **[`1MAD-Warp 3b`](1mad-warp.md)** (`3.062 bpw`, GPTQ + `Smooth+WHT`): `PPL = 28.711` (`+9.38%`) beats `NVFP4` (`29.730`, `+13.26%`) while cutting model size by 32% and running `1.92×` faster than `Q4_0`.
- **Want extreme 1.56–2.56 bpw compression (e.g., fitting 400B–670B MoE models into Halogen's 110 GB pool)?**
  Use **[`SP-RIG-2D-Poly5`](sp-rig-2d.md)** (`2.56 / 2.06 / 1.56 bpw`) on routed MoE experts combined with `E8-Warp-3` / `E8-Warp-4` on Attention & Shared Experts (see [hybrid-recipes.md](hybrid-recipes.md)).

---

## Documentation Index

- **[DEEPSEEK_V41_STUDY.md](DEEPSEEK_V41_STUDY.md)** — **551B `DeepSeek-V4.1-Flash-1214` End-to-End Study (Phases 1–3):** Real-weight SNR audit, 12-kernel cold-DRAM Loom 0.3.0 microbenchmarks (`dec_p80`/`mt_p80`/`wmma`), **Self-Synthesizing `SP-RIG-LDS 1.25b-V4` & `1.50b-V4`** (`0 B` codebook, `32 KiB` F16 LDS), 6-arm Phase 2 shootout, and full **40-layer (`551B`) 100%-RAM-resident zero-NVMe-streaming** build verified live on `halogen-flash-server:0.25.0` (`~99.1 GB`, `28.96 tok/s` `d=0`, `611.0 tok/s` `d=0` 1K prefill).
- **[PREPROCESSING.md](PREPROCESSING.md)** — `Smooth+WHT` curvature equalization, exact `Block-GPTQ` Cholesky derivation, `Salient-Channel Split`, and `gfx1151` Loom 0.3.0 kernel architecture patterns (`SoA`, `w128`, `vector.fragment<init>`, `wht64_prep`).
- **[BENCHMARKS.md](BENCHMARKS.md)** — Complete empirical tables generated directly from `data/*.json` via [`check_benchmarks.py`](check_benchmarks.py) across Gaussian rate-distortion, `Qwen/Qwen3-0.6B` WikiText-2 held-out evaluations, and `gfx1151` `loom-test` / `loom-benchmark` runs.
- **Format Specifications:**
  - [e8-warp.md](e8-warp.md) — `E8-Warp-4`, `E8-Warp-3`, `E8-Warp-2`
  - [1mad-warp.md](1mad-warp.md) — `1MAD-Warp` (`3b` & `2b`)
  - [sp-rig-2d.md](sp-rig-2d.md) — `SP-RIG-2D`, `SP-RIG-2D-Poly5` (`1.5b`–`3.0b`), and **`SP-RIG-LDS 1.25b-V4` / `1.50b-V4`** (self-synthesizing `32 KiB` F16 LDS MoE)
  - [triwarp-2d.md](triwarp-2d.md) — `TriWarp-2D` (`1.5b`, `2.0b`, `2.5b`)
  - [had-cubic.md](had-cubic.md) — `Had-Cubic4`, `Had-Cubic3`, `Had-Cubic2`
  - [hybrid-recipes.md](hybrid-recipes.md) — Mixed-precision Attention/MLP & MoE packing recipes
- **Raw Data (`data/`):**
  - [data/qwen3_eval_results.json](data/qwen3_eval_results.json)
  - [data/qwen3_gptq_results.json](data/qwen3_gptq_results.json)
  - [data/loom_bench_results.json](data/loom_bench_results.json)
  - [data/loom_bench_v2_results.json](data/loom_bench_v2_results.json)
  - [data/ds41_weight_audit.json](data/ds41_weight_audit.json)
  - [data/ds41_loom_microbench.json](data/ds41_loom_microbench.json)
  - [data/ds41_sprig_lds_results.json](data/ds41_sprig_lds_results.json)
  - [data/ds41_halogen_live_results.json](data/ds41_halogen_live_results.json)
  - [data/ds41_nextgen_microbench.json](data/ds41_nextgen_microbench.json)
  - [data/ds41_phase2_summary.json](data/ds41_phase2_summary.json)
  - [data/ds41_phase3_0250_summary.json](data/ds41_phase3_0250_summary.json)
