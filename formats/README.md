# Loom-Native Quantization Formats (`gfx1151` / RDNA 3.5)

Technical specifications, mathematical derivations, Loom 0.3.0 IR decode kernels, and empirical silicon benchmarks for two complementary families of **`gfx1151`-native quantization formats** — **Zero-LDS VGPR formats** and **Zero-Disk Self-Synthesizing LDS (`SelfSynth-LDS`) trellis formats** — designed to shrink large language models while **preserving BF16-class intelligence and slashing inference latency** on memory-bandwidth-bound GPUs (specifically AMD Strix Halo `gfx1151`, Radeon 8060S, 40 CUs, ~215 GB/s unified DRAM, 32 MB MALL, 54.3 TF/s FP16 WMMA).

---

## Core Design Principles

1. **Exploit `gfx1151` Silicon Truths (Quarter-Rate `v_mul_lo_u32` vs. Full-Rate `v_perm_b32`, `ds_read`, & `WMMA16`):**
   - On RDNA 3.5, 32-bit integer multiply executes at **1/4th VALU rate** (`6.75 TOPS` vs `54 TF/s` packed FP16). Zero-LDS formats (`PermNF4`, `BitForge-FP4`, `VoroE8-Rad`, `VoroBW16-Rad`, `SymPerm4D`, `SP-BitForge-SWAR`, `E8-Warp`) avoid LDS completely using `v_perm_b32` register LUTs or SWAR bit-forging.
   - For high-SNR nonlinear trellises (`DualPerm-HiB`, `SP-BitForge-SWAR`, `SelfSynth-V4`), **Zero-Disk Self-Synthesizing LDS (`SelfSynth-LDS`)** computes the `L=12` (`4096`-entry) FP16 codebook once at workgroup entry (`8–32 KiB` LDS, `0 B` stored on disk, `2–4 WGs/CU`), eliminating every inner-loop integer multiply and running **`3.3×–4.6×` faster** than zero-LDS hashed trellises.
2. **Coalesced SoA Memory & `T=16` FP16 WMMA16 Packing (`[M/16, k_blk, word, 16]`):**
   - Storing weights in 64–128 byte coalesced layouts across lanes unlocks `128–143 GB/s` cold-DRAM GEMV and **`7.73–14.46 TF/s`** coalesced `T=16` FP16 WMMA16 (`2.73×–5.11×` faster than coalesced `BF16`, `8.4×–15.7×` faster than `Q4_0`).
3. **Zero-Runtime-Cost Quality Multipliers:** Every format pairs with **RMSNorm-fused Curvature Equalization (`Smooth`, $\gamma = 0.5$)**, **Block Walsh-Hadamard Transform (`WHT B = 64`, `1.21 us` on `K = 8192`)**, **Exact Block-GPTQ**, and **Diagonal-Hessian-Weighted Viterbi (`HV-Viterbi`)** — adding `0.000 bpw` and zero kernel changes while cutting `DualPerm 4.06b` `ΔPPL` to **`+0.70%`**.

---

## Format Catalogue & Pareto Summary

All LLM metrics are end-to-end on `Qwen/Qwen3-0.6B` (all 196 linear layers quantized simultaneously; 16,384 held-out WikiText-2 raw test tokens; `BF16 PPL = 26.2487`). All latency numbers are live `gfx1151` `loom-benchmark --measure=dispatch_complete` cold-DRAM (`--input-ring-count=3`) runs on `M = 8192 × K = 8192` (`67.1M` weights, `workgroup_size = 128`).

### Wave 2: `gfx1151`-Native Peak-Silicon Champions (Recommended)

| Format | Spec Doc | Eff. BPW | Gaussian SNR | `Qwen3-0.6B` PPL (`ΔPPL%`) | Top-1 / KL med | `T=1` GEMV (`vs BF16`) | `T=16` WMMA (`vs BF16`) | LDS / Decode Class |
|---|---|---:|---:|---:|---:|---:|---:|---|
| *Ref:* `BF16` (Coalesced) | — | 16.000 | $\infty$ | 26.249 (`+0.00%`) | 100.0% / 0.0000 | 857.1 us (`1.00×`) | 759.3 us (`1.00×`) | `0 B` / Dense FP16/BF16 |
| *Base:* `NVFP4` (raw) | — | 4.500 | 20.43 dB | 29.730 (`+13.26%`) | 78.22% / 0.1018 | — | — | `0 B` / E2M1 + E4M3/16 |
| *Base:* `Q4_0` (raw) | — | 4.500 | 20.28 dB | 31.321 (`+19.32%`) | 74.64% / 0.1607 | 436.7 us (`1.96×`) | 2330.9 us (`0.33×`) | `0 B` / INT4 + FP16/32 |
| *Base:* `MXFP4` (raw) | — | 4.250 | 18.75 dB | 35.241 (`+34.26%`) | 71.99% / 0.1746 | 548.0 us* (`1.56×`*) | — | `0 B` / E2M1 + E8M0/32 |
| **`SelfSynth-DualPerm 4.06b`**† | [dualperm-selfsynth.md](dualperm-selfsynth.md) | **4.062** | **22.90 dB** | **26.432 (`+0.70%`)** | **88.20% / 0.0216** | **266.2 us (`3.22×`)** | **277.8 us (`2.73×`)** | `8 KiB` SelfSynth / Dual-LUT Trellis |
| **`VoroE8-Rad 4.06b`** | [voro-lattice.md](voro-lattice.md) | **4.062** | **21.44 dB** | **27.190 (`+3.59%`)** | **87.22% / 0.0302** | — | — | `0 B` / 0-Trellis Voronoi $E_8$ |
| **`VoroBW16-Rad 4.06b`** | [voro-lattice.md](voro-lattice.md) | **4.062** | **21.88 dB** | **27.398 (`+4.38%`)** | **87.29% / 0.0263** | — | — | `0 B` / 0-Trellis Voronoi $\Lambda_{16}$ |
| **`BitForge-FP4`** / **`PermNF4`**‡ | [bitforge-swar.md](bitforge-swar.md) | **4.125** | **19.63 / 19.68 dB** | **27.580 (`+5.07%`)**‡ | **85.73% / 0.0375**‡ | **338.1 / 328.4 us (`2.61×`)** | **262.9 / 258.1 us (`2.94×`)** | `0 B` / 0-Trellis SWAR or `v_perm_b32` |
| **`Hybrid DualPerm-4b/3b`** | [dualperm-selfsynth.md](dualperm-selfsynth.md) | **3.462** | — | **27.958 (`+6.51%`)** | **83.42% / 0.0488** | **~212 us (`~4.0×`)** | **~265 us (`~2.9×`)** | `8 KiB` SelfSynth / Attn 4b + MLP 3b |
| **`SelfSynth-DualPerm 3.06b`**† | [dualperm-selfsynth.md](dualperm-selfsynth.md) | **3.062** | **17.50 dB** | **28.199 (`+7.43%`)** | **80.63% / 0.0756** | **181.6 us (`4.72×`)** | **258.7 us (`2.94×`)** | `8 KiB` SelfSynth / Dual-LUT Trellis |
| **`Hybrid VoroBW16 4b/3b`** | [voro-lattice.md](voro-lattice.md) | **3.462** | — | **28.537 (`+8.72%`)** | **80.99% / 0.0639** | — | — | `0 B` / 0-Trellis Attn 4b + MLP 3b |
| **`VoroBW16-Rad 3.06b`** | [voro-lattice.md](voro-lattice.md) | **3.062** | **16.10 dB** | **29.551 (`+12.58%`)** | **77.61% / 0.1029** | — | — | `0 B` / 0-Trellis Voronoi $\Lambda_{16}$ |
| **`SelfSynth-DualPerm 2.56b`** | [dualperm-selfsynth.md](dualperm-selfsynth.md) | **2.562** | **14.42 dB** | **31.652 (`+20.58%`)** | **74.24% / 0.1456** | — | — | `16 KiB` SelfSynth / $V=2$ Trellis |
| **`Hybrid DualPerm-3b/SWAR-2b`** | [dualperm-selfsynth.md](dualperm-selfsynth.md) | **2.462** | — | **35.061 (`+33.57%`)** | **69.19% / 0.2052** | **~168 us (`~5.1×`)** | **~195 us (`~3.9×`)** | `8–16 KiB` / Attn 3b + MLP 2b |
| **`SelfSynth-DualPerm 2.06b`** | [dualperm-selfsynth.md](dualperm-selfsynth.md) | **2.062** | **11.65 dB** | **38.888 (`+48.15%`)** | **64.70% / 0.3285** | **160.6 us (`5.34×`)** | **158.4 us (`4.79×`)** | `16 KiB` SelfSynth / $V=2$ Trellis |
| **`SP-BitForge-SWAR 2.06b`** | [bitforge-swar.md](bitforge-swar.md) | **2.062** | **11.55 dB** | **39.619 (`+50.94%`)** | **63.80% / 0.3307** | **265.6 us (`3.23×`)** | **468.8 us (`1.62×`)** | `0 B` / 0-LUT Direct FP16 SWAR |
| **`SymPerm4D 2.06b`** | [bitforge-swar.md](bitforge-swar.md) | **2.062** | **9.91 dB** | **66.193 (`+152.2%`)** | **53.23% / 0.6425** | **178.9 us (`4.79×`)** | — | `0 B` / 0-Trellis 4D LUT (`49.6 us` warm!) |
| **`SelfSynth-SWAR 1.56b`** | [dualperm-selfsynth.md](dualperm-selfsynth.md) | **1.562** | **8.87 dB** | **116.66 (`+344.5%`)** | **44.48% / 1.0416** | **117.0 us (`7.33×`)** | **155.3 us (`4.89×`)** | `16 KiB` SelfSynth / $V=2$ (`0 B` disk) |
| **`SelfSynth-V4 1.31b`** | [dualperm-selfsynth.md](dualperm-selfsynth.md) | **1.312** | **7.29 dB** | 1703.3 *(MoE expert target)* | 22.51% / 2.8177 | **76.9 us (`11.15×`)** | **148.5 us (`5.11×`)** | `32 KiB` SelfSynth / $V=4$ (`14.46 TF/s`!) |

*†`SelfSynth-DualPerm 4.06b` & `3.06b` PPL rows use `L=12` `SW+GPTQ+HV-Viterbi` (`19.3–19.5s` quant); unweighted `SW+GPTQ` is `26.719` (`+1.79%`) at `4.06b` and `28.381` (`+8.13%`, `L=13`) at `3.06b`. Gaussian SNR for Wave 2 formats is per-row (`eff = R + 0.002`). ‡`Qwen3-0.6B` quality metrics on the `BitForge-FP4 / PermNF4` row were measured on `BitForge-FP4` (`PermNF4` was evaluated on 551B `DeepSeek-V4.1` in Phase 4).*

### Wave 1: Foundational Zero-LDS Formats

| Format | Spec Doc | Eff. BPW | Gaussian SNR | `Qwen3-0.6B` PPL (`ΔPPL%`, GPTQ) | Top-1 / KL med | `T=1` GEMV (`vs Q4_0`) | `T=16` WMMA (`vs Q4_0`) | Decode Class |
|---|---|---:|---:|---:|---:|---:|---:|---|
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

*\*`Had-Cubic4` and `TriWarp-2D` quality rows are RTN (`Smooth+WHT`, no GPTQ); `MXFP4` latency is Round-1 `w32` (`548.0 us` vs `Q4_0` `608.0 us`). †Gaussian SNR shown for `L=13` `SP-RIG-2D` (`g128`). ‡Estimated weighted averages from measured component kernels (not standalone hybrid kernel dispatches).*

---

## Quick Format Selection Guide

- **Want native RDNA 3.5 `W4A4` (`v_wmma_i32_16x16x16_iu4` + `v_dot8_i32_iu4`) prefill & decode speed (`67.45 TOPS` prefill = `2.16×` vs `Q4_K`, `209.2 GB/s` `T=1` decode, `1.24–1.33×` faster `T=6` verify) from a single `4.0625 bpw` weight file (`0 B` weight LDS)?**
  Use **[`W4-N16K16` & `W4A4-HiLo`](w4-n16k16.md)** (`Had256` + MSE `[-8..+7]` `19.61 dB`, `-334.3 MB` vs `Q4_K` on 551B DeepSeek-V4.1): `W4A4-HiLo` delivers **`29.34 tok/s`** mean `d=5` (`31.45`–`34.82` coding), `100.0%` Top-5, and `+9.33% ΔPPL` (even re-packed 2nd-gen from `Q4_K`), while pairing with `8 KiB`-LDS `W4A4 SelfSynth-V4` MoE prefill pushes 8K/12K prefill up to **`1,489.7 / 1,459.0 tok/s`** on `halogen-flash-server:0.26.0`.
- **Want near-BF16 lossless 4-bit quality *and* `3.2×` faster `T=1` / `2.7×` faster `T=16` than `BF16`?**
  Use **[`SelfSynth-DualPerm 4.06b`](dualperm-selfsynth.md)** (`4.062 bpw`, `SW+GPTQ+HV-Viterbi`, `8 KiB` LDS, `0 B` on disk): **`PPL = 26.432` (`+0.70% ΔPPL`)** — `18.9×` lower ΔPPL than `NVFP4`, `27.6×` lower than `Q4_0`, while running **`266.2 us` `T=1`** (`128.0 GB/s`) and **`277.8 us` `T=16`** (`7.73 TF/s`).
- **Want zero-trellis, zero-LDS 4-bit with instant quantization (`7–12s` on 0.6B) and `8.2–8.3 TF/s` `T=16` WMMA16?**
  Use **[`PermNF4` / `BitForge-FP4`](bitforge-swar.md)** (`4.125 bpw`, `+5.07% ΔPPL`, `258–263 us` `T=16`, `0 B` LDS) for peak zero-LDS speed, or **[`VoroE8-Rad 4.06b` / `VoroBW16-Rad 4.06b`](voro-lattice.md)** (`+3.59%` / `+4.38% ΔPPL`) for peak zero-trellis quality.
- **Want 4-bit-crushing intelligence at 3.06 bpw (`141.5 GB/s` cold DRAM `T=1`, `8.30 TF/s` `T=16`)?**
  Use **[`SelfSynth-DualPerm 3.06b`](dualperm-selfsynth.md)** (`3.062 bpw`, `SW+GPTQ+HV-Viterbi`, `8 KiB` LDS): **`PPL = 28.199` (`+7.43%`)** beats `NVFP4` (`29.730`) and `Q4_0` (`31.321`) at 32% smaller size, executing in **`181.6 us` `T=1`** and **`258.7 us` `T=16`**. For zero-trellis 3-bit, use **[`VoroBW16-Rad 3.06b`](voro-lattice.md)** (`29.551`, `+12.58%`) or **[`E8-Warp-3`](e8-warp.md)**.
- **Want extreme 1.31–2.56 bpw compression (e.g., 551B MoE 100% RAM-resident in Halogen's 110 GB pool) at `13.5–14.5 TF/s` `T=16`?**
  Use **[`SelfSynth-DualPerm 2.56b / 2.06b`](dualperm-selfsynth.md)** (`160.6 us` `T=1`, `158.4 us` `T=16`), **[`SelfSynth-SWAR 1.56b`](dualperm-selfsynth.md)** (`117.0 us` `T=1`, `155.3 us` `T=16`), or **[`SelfSynth-V4 1.31b`](dualperm-selfsynth.md)** (`76.9 us` `T=1`, `148.5 us` `T=16`, `14.46 TF/s`!) on routed MoE experts, paired with `HV-Viterbi` (`+2.4` to `+2.7 dB` expert output SNR). If LDS is completely unavailable, use **[`SP-BitForge-SWAR 2.06b/1.56b`](bitforge-swar.md)** (`0` LUT, `0 B` LDS) or **[`SymPerm4D 2.06b`](bitforge-swar.md)** (`178.9 us` cold, **`49.6 us` warm MALL = `349 GB/s`**).

---

## Documentation Index

- **[DEEPSEEK_V41_STUDY.md](DEEPSEEK_V41_STUDY.md)** — **551B `DeepSeek-V4.1-Flash-1214` End-to-End Study (Phases 1–5):** Real-weight SNR audit, exact-shape cold-DRAM Loom 0.3.0 microbenchmarks across Wave 1 & Wave 2 (`PermNF4`, `DualPerm`, `SelfSynth-V4 1.25b` 4D $\phi_4$, `SP-RIG-LDS`), full **40-layer (`551B`) 100%-RAM-resident zero-NVMe-streaming** build verified live on `halogen-flash-server:0.25.0` (`~99.1 GB`, `28.96 tok/s` `d=0`, `611.0 tok/s` `d=0` 1K prefill), Phase 4 Wave 2 5-arm live shootout (`w2_permnf4` `27.31 tok/s` / `6/6` qual / `+5.87% ΔPPL`; `w2_hybrid_moe` `26.73 tok/s` `d=5` beating stock `26.71 tok/s`), and Phase 5 native `W4A4` (`W4-N16K16` / `W4A4-HiLo` / `v2_qb_shexp`).
- **[PREPROCESSING.md](PREPROCESSING.md)** — `Smooth+WHT` curvature equalization, exact `Block-GPTQ` Cholesky derivation, **Diagonal-Hessian-Weighted Viterbi (`HV-Viterbi`)**, `Salient-Channel Split`, and `gfx1151` Loom 0.3.0 kernel architecture patterns (`SoA`, `w128`, `SelfSynth-LDS`, coalesced `[M/16, k, word, 16]` WMMA16, `2r` vs `4r` occupancy).
- **[BENCHMARKS.md](BENCHMARKS.md)** — Complete empirical tables (Wave 1 generated directly from `data/*.json` via [`check_benchmarks.py`](check_benchmarks.py)) across Wave 1 & Wave 2 Gaussian rate-distortion (including negative/sub-optimal explorations), `Qwen/Qwen3-0.6B` WikiText-2 held-out evaluations, `gfx1151` `loom-test` / `loom-benchmark` silicon runs, and 551B `DeepSeek-V4.1` MoE `HV-Viterbi` audits.
- **Format Specifications (Wave 2 & Native `W4A4` — `gfx1151`-Native Peak-Silicon):**
  - [w4-n16k16.md](w4-n16k16.md) — **`W4-N16K16` (`Had256-W4A4`)**, **`W4A4-HiLo`** (bijective dual-nibble emulated W4A8 on native `v_wmma_i32_16x16x16_iu4` / `v_dot8_i32_iu4`), **`Q4K-N16K16`** (`G=32` negative result), and **`W4A4` / `W8A8` `SelfSynth-V4` MoE Prefill**
  - [dualperm-selfsynth.md](dualperm-selfsynth.md) — `DualPerm-HiB`, `SP-PermTrellis`, and **`SelfSynth-LDS`** (`4.06b`, `3.06b`, `2.56b`, `2.06b`, `1.56b`, `1.31b-V4`)
  - [bitforge-swar.md](bitforge-swar.md) — `SP-BitForge-SWAR` (`2.06b`/`1.56b`), `BitForge-FP4`, `PermNF4`, and `SymPerm4D` (`0 B` LDS)
  - [voro-lattice.md](voro-lattice.md) — `VoroD4-Rad`, `VoroE8-Rad` (incl. half-integer $E_8$ similarity), and `VoroBW16-Rad` (`16D` Barnes-Wall $\Lambda_{16}$)
- **Format Specifications (Wave 1 — Foundational Zero-LDS):**
  - [e8-warp.md](e8-warp.md) — `E8-Warp-4`, `E8-Warp-3`, `E8-Warp-2`
  - [1mad-warp.md](1mad-warp.md) — `1MAD-Warp` (`3b` & `2b`)
  - [sp-rig-2d.md](sp-rig-2d.md) — `SP-RIG-2D`, `SP-RIG-2D-Poly5` (`1.5b`–`3.0b`), and **`SP-RIG-LDS 1.25b-V4` / `1.50b-V4`**
  - [triwarp-2d.md](triwarp-2d.md) — `TriWarp-2D` (`1.5b`, `2.0b`, `2.5b`)
  - [had-cubic.md](had-cubic.md) — `Had-Cubic4`, `Had-Cubic3`, `Had-Cubic2`
  - [hybrid-recipes.md](hybrid-recipes.md) — Mixed-precision Attention/MLP & MoE packing recipes
- **Raw Data (`data/`):**
  - [data/gfx1151_v3_rd_exploration.json](data/gfx1151_v3_rd_exploration.json) — Wave 2 Gaussian RD across 9 novel families (Rounds 1–4)
  - [data/qwen3_gfx1151_v3.json](data/qwen3_gfx1151_v3.json) — Wave 2 `Qwen3-0.6B` 21-format Block-GPTQ + 15-run `HV-Viterbi` suite
  - [data/loom_bench_gfx1151_v3_v4.json](data/loom_bench_gfx1151_v3_v4.json) — Wave 2 live `gfx1151` Loom 0.3.0 `T=1` (`2r`/`4r`) & coalesced `T=16` WMMA16 benchmarks
  - [data/ds41_hv_viterbi_audit.json](data/ds41_hv_viterbi_audit.json) — Real 551B `DeepSeek-V4.1` routed MoE expert `HV-Viterbi` output-SNR audit
  - [data/qwen3_eval_results.json](data/qwen3_eval_results.json) & [data/qwen3_gptq_results.json](data/qwen3_gptq_results.json) — Wave 1 `Qwen3-0.6B` RTN & Block-GPTQ evaluations
  - [data/loom_bench_results.json](data/loom_bench_results.json) & [data/loom_bench_v2_results.json](data/loom_bench_v2_results.json) — Wave 1 `gfx1151` Loom 0.3.0 microbenchmarks
  - [data/ds41_weight_audit.json](data/ds41_weight_audit.json), [data/ds41_loom_microbench.json](data/ds41_loom_microbench.json), [data/ds41_sprig_lds_results.json](data/ds41_sprig_lds_results.json), [data/ds41_halogen_live_results.json](data/ds41_halogen_live_results.json), [data/ds41_nextgen_microbench.json](data/ds41_nextgen_microbench.json), [data/ds41_phase2_summary.json](data/ds41_phase2_summary.json), [data/ds41_phase3_0250_summary.json](data/ds41_phase3_0250_summary.json), [data/ds41_wave2_microbench.json](data/ds41_wave2_microbench.json), [data/ds41_wave2_live_summary.json](data/ds41_wave2_live_summary.json), [data/ds41_w4a4_n16k16_results.json](data/ds41_w4a4_n16k16_results.json) — 551B `DeepSeek-V4.1` Phases 1–5 study data
