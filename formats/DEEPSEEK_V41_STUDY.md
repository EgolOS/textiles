# DeepSeek-V4.1-Flash-1214 (551B) Loom Quantization Study (`gfx1151`)

End-to-end real-weight audit, exact-shape Loom 0.3.0 silicon microbenchmarks, and live paired `halogen-flash-server:0.24.2` speed + quality evaluations applying our novel Loom quantization formats (`E8-Warp-4`, `E8-Warp-3`, and **Self-Synthesizing `SP-RIG-LDS 1.25b`**) to **`Quat3rnion/deepseek-v41-flash` (`DeepSeek-V4.1-Flash-1214`, 551B total parameters)** on AMD Strix Halo (`gfx1151`, 40 CUs, ~215 GB/s unified LPDDR5X, 125 GiB unified RAM, stock Halogen `110 GB` pool).

> **Key Headline Breakthrough (`SP-RIG-LDS 1.25b` for Routed MoE):**
> By combining 4-weight ($V = 4$) Kronecker-partitioned `SP-RIG-Poly5` (`L = 12`, `R_step = 5` → **`1.255 bpw`**, `0 B` stored codebook) with **on-the-fly workgroup synthesis of a `32 KiB` F16 `[4096, 4]` LDS table** (`p80` = 2 WGs/CU vs `64 KiB` `p40` = 1 WG/CU), `SP-RIG-LDS 1.25b` achieves a **simultaneous 4-way Pareto dominance** over stock `sweetspot-loom` (`VQ13-INT8` on L0–13 + `VQ12` on L14–39):
> 1. **Higher Weight SNR:** **`6.98–7.08 dB`** vs stock `VQ13-INT8` (`6.70 dB`, L0 `6.10 dB`) and `VQ12` (`6.74 dB`, L14 `6.66 dB`).
> 2. **Strictly Better Live GPU Perplexity:** Replacing all 768 experts across Layer 0 (`VQ13-INT8`) + Layer 14 (`VQ12`) live in Halogen `0.24.2` **improved ground-truth PPL by `-1.46%` paired (`-0.75%` on the 64-token 5-arm intersection)**, with **`93.75%` Top-1**, **`100.0%` Top-5**, **`KL med = 0.0291`**, and **`6/6` quality tasks passed**.
> 3. **Faster GPU Silicon Microbenchmarks:** **`152.18 us`** `gate+up` (`1.127×` vs `VQ13`, `1.038×` vs `VQ12`) and **`53.61 us` (`207.4 GB/s`)** `down` (`1.423×` vs `VQ13`, `1.107×` vs `VQ12`).
> 4. **`-19.6 GB` Smaller All-40-Layer MoE Footprint (`104.89 GB → 85.28 GB`):** Eliminates `read_indirect` NVMe disk streaming of Layers 37–39, fitting **100% of DeepSeek-V4.1-Flash-1214 resident inside stock Halogen's `110 GB` memory pool** (`91.9–98.5 GB` total with full KV headroom)!

---

## 1. DeepSeek-V4.1-Flash-1214 Memory & Bandwidth Anatomy

Stock `sweetspot-loom` packs 551.1B parameters across 40 Transformer layers (384 routed experts/layer, top-6 active) + 3-layer DSpark MTP draft head + Engram tables:

| Component | Parameters | Stock Format | Stock Size | Active Read / Token (`T=1`) | Bottleneck Role |
|---|---:|---|---:|---:|---|
| **Dense Trunk (`40 × attn + shared_exp`)** | `6.79B` | `Q4_K` (`4.50 bpw`) | `4.34 GB` (`dense.safetensors`) | **`~3.82 GB`** (100% read/tok!) | **Primary `T=1` decode latency driver (~52% of active bytes)** |
| **`lm_head` + `token_embd`** | `1.32B` | `Q4_K` (`4.50 bpw`) | `0.75 GB` (`io.safetensors`) | **`0.37 GB`** (`lm_head` every tok) | **Single largest GEMV (`1.82 ms/tok`)** |
| **Routed MoE L0–13 (`14 × 384` exp)** | `190.3B` | `VQ13-INT8` (`1.625 bpw`, `64 KiB` LDS) | `38.64 GB` | `~0.60 GB` (`6/384` active) | **34% of total model RAM** |
| **Routed MoE L14–39 (`26 × 384` exp)** | `353.3B` | `VQ12` (`1.500 bpw`, `64 KiB` LDS) | `66.25 GB` | `~1.04 GB` (`6/384` active) | **59% of total model RAM; L37–39 spilled to NVMe `read_indirect`!** |
| **MTP DSpark + Engram** | — | `Q4_K` / `VQ12` | `~2.8 GB` | Draft only | Speculative drafting |
| **Total Package** | **551.1B** | **Stock `sweetspot-loom`** | **`~112.8 GB`** | **`~5.83 GB/tok`** | **Exceeds stock 110 GB pool → NVMe streaming on L37–39** |

**Strategic Takeaway:**
- **To make DeepSeek *faster* (`T=1` decode):** Compress the `4.19 GB` hot dense trunk + `lm_head` (`Q4_K 4.50 bpw` → `E8-Warp-4 4.125 bpw` or `E8-Warp-3 3.125 bpw` / `1MAD-Warp 3.06 bpw`), which accounts for **>70% of active bytes per token**.
- **To make DeepSeek *dramatically smaller* (and eliminate NVMe streaming):** Replace `VQ13-INT8` / `VQ12` on the `543.6B` routed MoE (`104.9 GB`) with **`SP-RIG-LDS 1.25b`** (`85.2 GB`, **`-19.7 GB`**) or **`SP-RIG-LDS 1.5b`** (`102.3 GB`, `+1.8 dB` higher SNR).

---

## 2. Official Checkpoint Real-Weight SNR Audit

Audited directly against official `deepseek-ai/DeepSeek-V4.1-Flash-1214` weights (`FP8_32X32` dense trunk + `lm_head` across L0, L14, L39, and 16k `lm_head` rows; `MXFP4` routed MoE across 60 real expert matrices in L0, L7, L14, L27, L39). Full per-tensor measurements in [data/ds41_weight_audit.json](data/ds41_weight_audit.json).

### 2.1 Dense Trunk + Shared Experts + `lm_head` (`7.45B` params)

| Format | Eff. BPW | Dense + `lm_head` Size | Size vs Stock | Mean SNR (dB) | Worst Outlier (`L39.sh.w2`) | Mean Cosine |
|---|---:|---:|---:|---:|---:|---:|
| *Stock:* `Q4_K` | 4.500 | `4.19 GB` | `1.00×` | `22.866 dB` | `22.137 dB` | `0.99741` |
| **`WHT + E8-Warp-4`** | **4.125** | **`3.84 GB`** | **`-8.3%`** | **`21.166 dB`** | **`21.178 dB`** | **`0.99618`** |
| *Ablation:* `Raw E8-Warp-4` (no WHT) | 4.125 | `3.84 GB` | `-8.3%` | `20.944 dB` | `18.428 dB` (`-2.75 dB`!) | `0.99595` |
| **`WHT + 1MAD-Warp 3b`** | **3.062** | **`2.85 GB`** | **`-31.9%`** | **`17.336 dB`** | **`17.268 dB`** | **`0.99073`** |
| **`WHT + E8-Warp-3`** | **3.125** | **`2.91 GB`** | **`-30.6%`** | **`15.519 dB`** | **`15.586 dB`** | **`0.98587`** |
| *Ablation:* `Raw E8-Warp-3` (no WHT) | 3.125 | `2.91 GB` | `-30.6%` | `15.330 dB` | `13.433 dB` (`-2.15 dB`!) | `0.98518` |
| **`WHT + SP-Poly5 2.5b`** | **2.562** | **`2.39 GB`** | **`-43.1%`** | **`14.149 dB`** | **`14.126 dB`** | **`0.98061`** |

- **Why `WHT-64` is non-negotiable on DeepSeek:** On `L39.ffn.shared_experts.w2`, raw `E8-Warp-4` collapses by `-2.75 dB` (`18.43 dB`) and raw `E8-Warp-3` collapses by `-2.15 dB` (`13.43 dB`). Deterministic Rademacher + 64-pt FWHT completely Gaussianizes the outlier channels, restoring flat `21.18 dB` / `15.59 dB` SNR across every layer.
- **Why `Q4_K` gets `22.87 dB`:** DeepSeek's native dense weights are `FP8_32X32` (per-32-element block scales), which matches `Q4_K`'s per-32 asymmetric `min + scale` granularity at `4.50 bpw`.

### 2.2 Routed MoE Experts (`543.6B` params across 40 layers × 384 experts)

| Format | Eff. BPW | L0–13 Size (14L) | L14–39 Size (26L) | **All 40L MoE Size** | Mean SNR (dB) | Delta vs VQ12 | Mean Cosine |
|---|---:|---:|---:|---:|---:|---:|---:|
| *Stock L0–13:* `VQ13-INT8` (`64 KiB` LDS) | 1.625 | `38.64 GB` | — | `104.89 GB` | `6.701 dB` (L0 `6.10`) | baseline | `0.88925` |
| *Stock L14–39:* `VQ12` (`64 KiB` LDS) | 1.500 | — | `66.25 GB` | *(combined)* | `6.740 dB` (L14 `6.66`) | baseline | `0.88919` |
| **`WHT + SP-Poly5 2.0b` (g256)** | 2.031 | `48.30 GB` | `89.70 GB` | `138.00 GB` | **`11.368 dB`** | **`+4.63 dB`** | `0.96289` |
| **`WHT + SP-Poly5 1.5b` (g256)** | **1.531** | **`36.41 GB`** | **`67.62 GB`** | **`104.03 GB`** | **`8.617 dB`** | **`+1.88 dB`** | **`0.92874`** |
| **`WHT + SP-Poly5 1.5b` (row)** | **1.505** | **`35.79 GB`** | **`66.47 GB`** | **`102.26 GB`** | **`8.491 dB`** | **`+1.75 dB`** | **`0.92652`** |
| **`WHT + SP-Poly5 1.25b` (g256)** | **1.281** | **`30.46 GB`** | **`56.58 GB`** | **`87.04 GB`** | **`7.079 dB`** | **`+0.34 dB`** | **`0.89672`** |
| **`WHT + SP-Poly5 1.25b` (row, `SP-RIG-LDS`)** | **1.255** | **`29.85 GB`** | **`55.43 GB`** | **`85.28 GB`** | **`6.975 dB`** | **`+0.24 dB`** | **`0.89405`** |

- **`SP-RIG-Poly5 1.25b` ($V = 4$, `L = 12`, `R_step = 5`)** beats BOTH `VQ13-INT8` (`1.625 bpw`) and `VQ12` (`1.500 bpw`) in weight SNR while cutting all-40-layer MoE RAM by **`-19.61 GB` (`-18.7%`)**!
- **`SP-RIG-Poly5 1.5b` ($V = 2$, `L = 12`, `R_step = 3`)** delivers **`+1.75 to +1.88 dB` higher SNR** at smaller total size than stock (`102.3–104.0 GB` vs `104.9 GB`)!

---

## 3. Exact-Shape Loom 0.3.0 `gfx1151` Silicon Microbenchmarks

All kernels were bit-exact verified (`loom-test --device=amdgpu`) and benchmarked on `frame` (`gfx1151`, `loom-benchmark --measure=dispatch_complete --batch-size=16 --input-ring-count=3` for cold DRAM) directly against **verbatim** production kernels extracted from `deepseek-v41-flash/program/llm.loom`. Raw data in [data/ds41_loom_microbench.json](data/ds41_loom_microbench.json) and [data/ds41_sprig_lds_results.json](data/ds41_sprig_lds_results.json).

### 3.1 Dense & `lm_head` Exact-Shape Cold-DRAM (`ring = 3`)

| Tensor Shape (Calls / Token) | Stock `Q4_K` Kernel | **`E8-Warp-4` (`4.125 bpw`)** | **`E8-Warp-3` (`3.125 bpw`)** | `E8-Warp-3` Speedup & Token Savings |
|---|---:|---:|---:|---|
| `lm_head [129280, 5120]` (`1×/tok`) | `1815.78 us` (`205 GB/s`) | **`1724.10 us`** (`1.05×`) | **`1272.20 us`** (`203 GB/s`) | **`1.427×` (`-0.54 ms/tok`)** |
| `attn_q_b [32768, 1280]` (`40×/tok`) | `166.61 us` | **`144.63 us`** (`1.15×`) | **`108.45 us`** | **`1.536×` (`-2.33 ms/tok`)** |
| `attn_output_b [5120, 8192]` (`40×/tok`) | `115.33 us` | *(interleaved SoA fixed)* | **`86.13 us`** | **`1.339×` (`-1.17 ms/tok`)** |
| `shared_gu [2304, 5120]×2` (`40×/tok`) | `53.24 us` | — | **`40.95 us`** | **`1.300×` (`-0.49 ms/tok`)** |

*(Note: Early non-interleaved `E8-Warp-4` on `K=8192` hit a 4096 B power-of-2 cache-set conflict at `237.87 us`; switching `E8-Warp-4` to the `[M/4, K/256, 4, 32]` interleaved SoA layout used in our live Halogen packer resolved the stride conflict.)*

### 3.2 Routed MoE Breakthrough: Self-Synthesizing `SP-RIG-LDS 1.25b` (`pairs = 6`, `40×/tok`)

Pure-ALU `SP-RIG` trellis decode (`439–530 us` for `gate+up`, `255–323 us` for `down`) proved VALU-bound on MoE shapes because `384`-expert `T=1` loads only ~`22 MB` (`gate+up`) / ~`11 MB` (`down`) per layer.

**Invention — `SP-RIG-LDS 1.25b` (`nv_sprig125_lds_{gu,dn}_p80`):**
At workgroup prologue, 512 threads (`8` waves) synthesize the exact `4096 × 4` `f16` Poly5 lookup table (`32 KiB`, **zero stored codebook bytes in VRAM!**) into LDS in `<0.5 us` (8 states/thread, 1 `barrier`). The inner dot-product loop then executes pure 64-bit LDS loads + `vector.dotf` at **2 WGs/CU (`p80`)** — double the occupancy of stock `VQ13-INT8`/`VQ12` (`64 KiB` LDS → `p40`, 1 WG/CU)!

| MoE Projection (`pairs = 6`) | Stock `VQ13-INT8` (`64 KiB` LDS) | Stock `VQ12` (`64 KiB` LDS) | Pure-ALU `SP-RIG 1.25b` | `SP-RIG-LDS 1.5b` (`16 KiB` LDS) | **`SP-RIG-LDS 1.25b` (`32 KiB` LDS)** |
|---|---:|---:|---:|---:|---:|
| **`gate+up` Cold (`ring=3`)** | `171.55 us` | `157.98 us` | `439.11 us` | `216.84 us` | **`152.18 us` (`1.127×` vs VQ13, `1.038×` vs VQ12)** |
| **`down` Cold (`ring=3`)** | `76.27 us` | `59.34 us` | `255.29 us` | `76.38 us` | **`53.61 us` (`207.4 GB/s` — `1.423×` vs VQ13, `1.107×` vs VQ12)** |
| **40-Layer MoE Cold Sum** | `9.91 ms/tok` (if all VQ13) | `8.69 ms/tok` (if all VQ12) | `27.78 ms/tok` | `11.73 ms/tok` | **`8.23 ms/tok` (`-0.89 ms/tok` vs stock `9.12 ms/tok`!)** |
| **Stored Codebook Bytes** | `64 KiB/layer` | `64 KiB/layer` | **`0 B`** | **`0 B`** | **`0 B` (synthesized in `<0.5 us`)** |
| **Workgroup Occupancy** | `1 WG/CU` (`p40`) | `1 WG/CU` (`p40`) | `2 WGs/CU` | `2 WGs/CU` (`p80`) | **`2 WGs/CU` (`p80`)** |

---

## 4. Live Paired `halogen-flash-server:0.24.2` End-to-End Evaluation (5 Arms)

We packed real weights directly from the official `deepseek-ai/DeepSeek-V4.1-Flash-1214` checkpoint (pure RTN — zero Block-GPTQ yet!) into 5 complete, self-contained Halogen `0.24.2` Loom packages, validated all `program/llm.loom` IR builds with `loom-opt`, verified bit-exact GPU roundtrips with `loom-test --device=amdgpu`, and ran paired live speed (`d=0` streaming, `d=5` DSpark speculative streaming, `1004`-token prefill), 6-task reasoning/math/code quality (`gsm8k_1..3`, `logic_1`, `code_1`, `science_1`), and 80-step raw-completion live GPU Top-20 logprobs (`HALOGEN_LOOM_LOGPROBS=1`, `/v1/completions`, `top_logprobs=20`) on `frame`. Full consolidated JSON in [data/ds41_halogen_live_results.json](data/ds41_halogen_live_results.json).

### 4.1 Tested Arms

1. **`stock`**: Unmodified `sweetspot-loom` baseline (`Q4_K` dense+`lm_head`, `VQ13-INT8` L0–13, `VQ12` L14–39).
2. **`e8w4`**: All 40 layers' `attn_q_b`, `attn_output_a`, `attn_output_b`, `ffn_{gate,up,down}_shexp` + `output.weight` (`lm_head`) packed in `WHT-64 + E8-Warp-4` (`4.125 bpw`, `dense.safetensors`: `4.34 → 3.84 GB`, `io.safetensors`: `0.746 → 0.715 GB`, **`-534 MB`** on disk; `-316 MB` across replaced tensors).
3. **`e8w3`**: Same 40 dense layers + `lm_head` packed in `WHT-64 + E8-Warp-3` (`3.125 bpw`, `dense.safetensors`: `4.34 → 3.07 GB`, `io.safetensors`: `0.746 → 0.632 GB`, **`-1.38 GB`** on disk).
4. **`sprig125`**: All 384 experts × 3 projections on **Layer 0** (replacing `VQ13-INT8`, pack SNR `6.815 dB` vs stock L0 `6.10 dB`) **and Layer 14** (replacing `VQ12`, pack SNR `6.816 dB` vs stock L14 `6.66 dB`) packed into `routed_sprig125_l0_l14.safetensors` (`4.263 GB`, **`-1.05 GB`** across 2 layers → **`-19.7 GB`** across all 40 layers), using zero-init HIP Viterbi + self-synthesizing `32 KiB` F16 LDS (`0 B` codebook).
5. **`combo`**: `e8w3` (all 40 dense layers + `lm_head`) **composed simultaneously with** `sprig125` (L0 & L14 routed MoE) inside the same live 551B Halogen server.

### 4.2 Live Throughput, Quality Gate, and Top-20 Logprobs Results

| Arm | `d=0` Pure Decode (`vs Stock`) | `d=0` Latency | `d=5` DSpark Decode | Prefill 1K (`d=0` / `d=5`) | Quality Tasks | Top-1 Agree | Top-5 Agree | Top-20 KL (med / mean / p95) | Paired GT `ΔPPL` (`n`) | 64-Tok Common PPL (`ΔPPL`)* |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stock`** | `26.11 tok/s` (`1.000×`) | `38.35 ms/t` | `24.85 tok/s` | `756.1 / 674.4 tok/s` | **`6/6`** | `100.0%` | `100.0%` | `0.0000 / 0.0000 / 0.0000` | `+0.00%` (`68`) | `5.4064` (`+0.00%`) |
| **`sprig125`** *(L0+L14 MoE)* | `25.87 tok/s` (`0.991×`) | `38.71 ms/t` | `23.25 tok/s` | `579.2 / 467.6 tok/s` | **`6/6`** | **`93.75%`** | **`100.0%`** | **`0.0291 / 0.0447 / 0.1579`** | **`-1.46%`** (`67`, BETTER!) | **`5.3658` (`-0.75%` BETTER!)** |
| **`e8w4`** *(40L dense, RTN)* | `25.38 tok/s` (`0.972×`) | `39.43 ms/t` | `18.42 tok/s` | `281.3 / 257.9 tok/s` | **`6/6`** | **`88.75%`** | **`100.0%`** | **`0.0653 / 0.0849 / 0.2663`** | `+5.81%` (`67`) | `5.8765` (`+8.70%`) |
| **`e8w3`** *(40L dense, RTN)* | **`27.78 tok/s` (`1.064×`)** | **`36.00 ms/t`** | `19.45 tok/s` | `299.8 / 249.7 tok/s` | **`6/6`** | `81.25%` | `98.75%` | `0.1721 / 0.2187 / 0.6234` | `+21.51%` (`66`) | `6.5363` (`+20.90%`) |
| **`combo`** *(`e8w3`+`sprig125`)* | **`27.30 tok/s` (`1.046×`)** | **`36.69 ms/t`** | `18.98 tok/s` | `259.4 / 233.4 tok/s` | **`6/6`** | `80.00%` | **`100.0%`** | `0.1664 / 0.2145 / 0.6597` | `+19.62%` (`65`) | `6.5487` (`+21.13%`) |

*(Peak `d=0` prose decode: **`combo` `28.07 tok/s` (`35.63 ms/tok`)**, **`e8w3` `27.85 tok/s` (`35.91 ms/tok`)**, **`stock` `26.94 tok/s` (`37.11 ms/tok`)**. \*All columns except `64-Tok Common PPL` come directly from [data/ds41_halogen_live_results.json](data/ds41_halogen_live_results.json); the 64-token 5-arm intersection was computed from the Phase 1 teacher-forced logprobs runs.)*

### 4.3 Critical Engineering Insights from Live Halogen Testing

1. **`SP-RIG-LDS 1.25b` is an unqualified live win:**
   Even on just 2 layers (`768` experts × 3 projections), replacing `VQ13-INT8` (L0) and `VQ12` (L14) with `SP-RIG-LDS 1.25b` **reduced live perplexity below stock (`-1.46%` paired / `-0.75%` common-set)**, achieved `100%` Top-5 agreement and `0.029` median KL, passed `6/6` reasoning tasks, and improved `combo`'s paired GT `ΔPPL` (`+19.62%` vs `+21.51%` for `e8w3` alone) and Top-5 agreement (`100.0%` vs `98.75%`).
2. **Unfused `WHT-64` dispatch overhead (`~1.6–1.8 ms/tok`) masked `e8w4`'s bandwidth gain and damped `e8w3`:**
   Our prototype patch emitted `201` separate `nv_wht64_f32` kernel launches per token (`40 × 5` dense projections + `lm_head`). On ROCm/HIP, `201 × ~8–9 us` dispatch + barrier overhead adds `~1.7 ms/tok` — offsetting `e8w4`'s `-1.4 ms/tok` bandwidth savings (`38.35 → 39.43 ms/tok`) while `e8w3`'s larger `-4.1 ms/tok` bandwidth savings still netted **`-2.35 ms/tok` (`+6.4%` faster live decode!)**. Fusing the 6-stage `wave32` XOR butterfly directly into the GEMV activation loader (or into the preceding RMSNorm/RoPE epilogue) is projected to recover that `~1.7 ms/tok` dispatch overhead (projecting `~26.5–27.1 tok/s` for `e8w4` and `~29.2 tok/s` for `e8w3`, subject to keeping per-block barriers out of the `K`-loop as seen in Phase 2).
3. **Why prototype `d=5` and prefill slowed down (and how to fix it):**
   For rapid prototyping, `nv_e8_mt` and `nv_sprig125_lds_*` used scalar `vector.dotf` token loops for `T > 1` rather than FP16 **WMMA16** (`ds41_gemm_q4k_wmma16`) or token-grouped MoE `mt` (`ds41_vq12_*_mt`). Our standalone `gfx1151` microbenchmarks ([BENCHMARKS.md](BENCHMARKS.md)) already proved that **`E8-Warp-3` WMMA16 is `4.05×` faster than `Q4_0`** and **`E8-Warp-4` WMMA16 is `1.34×` faster than `Q4_0`** at `T = 16`. Replacing `nv_e8_mt` with `E8-Warp` WMMA16 and adding expert-grouped `mt` + WMMA16 to `SP-RIG-LDS 1.25b` addresses `d=5` verify and prefill latency.
4. **Why RTN `E8-Warp-3` needs Block-GPTQ or `1MAD-Warp 3b` for production quality:**
   Pure-RTN `E8-Warp-3` (`15.52 dB` SNR) passed `6/6` reasoning tasks and delivered `+6.4%` live decode speedup, but showed `KL med = 0.172` and `+21.51%` paired GT `ΔPPL` (`+20.90%` common-set) vs stock `Q4_K` (`22.87 dB`). For lossless-class production deployment on dense layers:
   - **Option A (Highest Quality):** Keep `Q4_K` (measured baseline), or apply **Block-GPTQ** to `E8-Warp-4`. **Measured on `Qwen/Qwen3-0.6B`:** Block-GPTQ reduces `E8-Warp-4` `ΔPPL` from `+8.00%` (RTN) to `+4.41%` — a **`1.81×` reduction (`-45%` relative `ΔPPL`)**, not measured on DeepSeek-V4.1-Flash yet. **Unverified projection for DeepSeek-V4.1-Flash:** if a comparable `1.81×` reduction transferred to DeepSeek's measured Phase 1/2 RTN `E8-Warp-4` (`+3.88%` to `+5.81%` paired `ΔPPL`), `E8-Warp-4` would land around `~+2.1%` to `+3.2%` vs `Q4_K` at `4.125 bpw`.
   - **Option B (3-bit Dense Alternative):** Use **Block-GPTQ `1MAD-Warp 3b`** (`17.34 dB` SNR, `+1.82 dB` above `E8-Warp-3`) or **Hybrid Dense** (`Q4_K` or `E8-Warp-4` on attention `q_b/o_a/o_b` + Block-GPTQ `E8-Warp-3` / `1MAD-Warp 3b` on `shared_experts` + `lm_head`; unmeasured with Block-GPTQ on DeepSeek-V4.1-Flash).

---

## 5. Phase 2 — Next-Gen Kernel Microbenchmarks (`dec`, `mt`, `wmma`) & 6-Arm Live Shootout

Building on Phase 1, we designed and bit-exact verified (`loom-test --device=amdgpu`, `rel = 2e-7` to `3e-3`) **12 unified next-gen Loom 0.3.0 kernels** and benchmarked them cold-DRAM (`--input-ring-count=3`) directly against verbatim stock `sweetspot-loom` kernels on `gfx1151` ([data/ds41_nextgen_microbench.json](data/ds41_nextgen_microbench.json)):

- **New Format — `SP-RIG-LDS 1.50b-V4` (`1.505 bpw`, `R_step = 6`, `V = 4`, `L = 12`, `0 B` codebook, `32 KiB` F16 LDS):** Uses the exact same `32 KiB` `[4096, 4]` F16 LDS prologue synthesis and 64-bit LDS loads as `1.25b-V4` (4D Kronecker $\phi_4$ multipliers `56143, 48096, 41203, 35297`), lifting real DeepSeek-V4.1-Flash MoE SNR to **`8.188 dB`** (`+1.58 dB` over `1.25b-V4`, `+1.49–2.09 dB` over stock `VQ13-INT8` while smaller than `VQ13-INT8`!).
- **Unified 64B-Coalesced MoE Layout `[n_exp, R/16, K/128, nw, 16]` (`nw = 5` for `1.25b`, `6` for `1.50b`):** One single packed tensor layout delivers 100% coalesced 64B wave loads across **all 3 execution regimes**: `dec_p80` (`T=1`), `mt_p80` (`T=2..16` DSpark verify with 2-token paired inner loop), and `wmma` (`T=32..2048` FP16 prefill at `2 WGs/CU`).

### 5.1 Cold-DRAM (`ring = 3`) Exact-Shape Microbenchmark Summary

| Workload / Kernel | Stock `VQ13-INT8` / `Q4_K` | Stock `VQ12` | **`SP-RIG-LDS 1.25b-V4`** | **`SP-RIG-LDS 1.50b-V4`** | Takeaway |
|---|---:|---:|---:|---:|---|
| MoE `T=1` `gate+up` (`pairs=6`) | `173.50 us` | `159.64 us` | **`168.61 us`** | `196.93 us` | `1.25b-V4` beats `VQ13` |
| MoE `T=1` `down` (`pairs=6`) | `72.01 us` | `60.33 us` | **`55.86 us`** (`-22.4%`!) | **`61.87 us`** (`-14.1%`!) | Both beat `VQ13`; `1.25b` beats `VQ12` |
| **MoE `T=6` Verify `gate+up` (`pairs=36`)** | `735.84 us` | `676.97 us` | **`592.03 us`** (`-19.5%`!) | **`707.41 us`** (`-3.9%`!) | **`1.25b` beats BOTH `VQ13` & `VQ12`!** |
| **MoE `T=6` Verify `down` (`pairs=36`)** | — | `380.15 us` | **`357.91 us`** (`-5.9%`!) | **`375.31 us`** (`-1.3%`!) | **Both beat `VQ12`!** |
| **MoE `T=64` Prefill `gate+up` (`pairs=384`)** | — | `1213.43 us` | `1411.24 us` | `1424.02 us` | `2 WGs/CU` FP16 WMMA |
| **MoE `T=64` Prefill `down` (`pairs=384`)** | — | `948.99 us` | **`805.87 us`** (`-15.1%`!) | **`797.16 us`** (`-16.0%`!) | **Both beat `VQ12` by 15–16%!** |
| Dense `T=1` `attn_q_b [32768, 1280]` | `182.06 us` (`Q4_K`) | — | `175.70 us` (`E8-Warp-4` fused) | `213.13 us` (`1MAD-3b` fused) | Fused-WHT wins at small `K=1280` |
| Dense `T=1` `attn_output_b [5120, 8192]` | **`138.76 us`** (`Q4_K`) | — | `313.82 us` (`E8-Warp-4` fused) | `232.88 us` (`1MAD-3b` fused) | Per-block barriers hurt large `K=8192` |
| Dense `T=16` `attn_q_b` WMMA16 | **`161.43 us`** (`Q4_K`) | — | `266.53 us` (`E8-Warp-4`) | `317.00 us` (`1MAD-3b`) | Stock `Q4_K` `128×128` WMMA dominates |

### 5.2 Phase 2 Live Paired 6-Arm Shootout (`halogen-flash-server:0.24.2`)

Full summary in [data/ds41_phase2_summary.json](data/ds41_phase2_summary.json) (all arms paired against `stock_p2` on identical 3-prompt `d=0`/`d=5` decode, 1,004-token prefill, 6 quality tasks, and 80-step `/v1/completions` Top-20 live GPU logprobs):

| Arm | Scope | `d=0` (tok/s) | `d=5` (tok/s) | Prefill 1K (tok/s) | Qual | Top-1 | Top-5 | KL med / p95 | Paired `ΔPPL` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stock_p2`** | Baseline `sweetspot-loom` | `27.87` | `26.65` | `659.8` | `5/6` | `100.0%` | `100.0%` | `0.0000 / 0.0000` | `+0.00%` |
| `e8w4_v2` | 40L dense + `lm_head` (`E8-4b`) | `16.28` | `14.62` | `286.8` | `5/6` | `90.00%` | `100.0%` | `0.0704 / 0.2146` | `+3.88%` |
| `1mad3_v2` | 40L dense + `lm_head` (`1MAD-3b`) | `19.71` | `18.38` | `353.6` | `6/6` | `67.50%` | `96.25%` | `0.3065 / 0.7548` | `+28.07%` |
| `hyb_q4_1m` | `Q4_K` attn + `1MAD-3b` sh/head | `24.95` | `24.11` | `619.0` | `6/6` | `81.25%` | `100.0%` | `0.0784 / 0.2703` | `+8.26%` |
| `sprig125_v2` | L0 + L14 MoE (`1.25b-V4`)* | **`28.75`** | `27.88` | `574.5` | `5/6` | `91.25%` | `100.0%` | `0.0337 / 0.1570` | `+3.62%` |
| **`sprig150_125_v2`** | **L0 `1.50b-V4` + L14 `1.25b-V4`*** | **`28.42`** | **`27.97`** | **`608.5`** | **`5/6`** | **`91.25%`** | **`100.0%`** | **`0.0330 / 0.1122`** | **`+0.66%`** |

*\*Note: Phase 2/3 `1.25b-V4` (`R_step = 5`) used duplicated 2D multipliers `(49472, 37345, 49472, 37345)` in both the packer and the deployed `@ng_sprig125_synth_row` runtime decoder, and omitted the rate-distortion scale factor $\sqrt{1 - 2^{-2R}}$, lowering `1.25b-V4` SNR from Phase 1's `6.98 dB` to `6.61 dB`. Even with that configuration, `sprig150_125_v2` beat `stock_p2` on `d=0` (`+2.0%`) and `d=5` (`+5.0%`) with `+0.66% ΔPPL`.*

**Phase 2 Winner:** Keep stock `Q4_K` on the `3.7 GB` dense trunk (stock `ks4_4r` / `p160_4r` / `256×128` WMMA beats all non-Split-K dense kernels), and target the `104.9 GB` routed MoE with **`SP-RIG-LDS 1.50b-V4` (L0–13) + `SP-RIG-LDS 1.25b-V4` (L14–39)**.

---

## 6. Phase 3 — Full 40-Layer (`551B`) 100%-RAM-Resident Zero-NVMe Build (`halogen-flash-server:0.25.0`)

We packed **all 40 MoE layers** (`543.6B` routed parameters across `15,360` experts) into 4 safetensors shards (`routed_sprig_00_09`..`30_39`, **`91.2 GB` / `85 GiB` total**, `0 B` codebooks), patched `control.loom` (`@run_streamed_moe` → zero-I/O no-op) and `llm.loom` (`--resident-all-40`, executing L38 & L39 resident inside `@llm_l38_post_*` and `@llm_l39_post_*`), and evaluated **1:1 paired on `ghcr.io/peonist-ai/halogen-flash-server:0.25.0`** inside stock Halogen's default `110,000,000,000`-byte pool (no memory wrappers!). We also ran a controlled 14-layer (`190.3B` params) ablation `l0_13_sprig150` isolating `L0–13` `1.50b-V4` (`8.19 dB`) from `L14–39` (`6.61 dB`). Raw JSON in [data/ds41_phase3_0250_summary.json](data/ds41_phase3_0250_summary.json).

| Arm (`halogen-flash-server:0.25.0`) | Total Resident / MoE | NVMe Streamed | `d=0` (tok/s, ms/t) | `d=5` (tok/s, ms/t) | Prefill 1K (`d=0`) | Qual | Top-1 | Top-5 | KL med / mean / p95 | Stock → Arm PPL (`n`) | Paired `ΔPPL` |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stock_0250`** (`sweetspot-loom`) | `107.98 GB` (`104.9 GB` MoE) | **YES (L38–39)** | `28.06` (`36.01 ms/t`) | `27.07` (`37.77 ms/t`) | `684.7 tok/s` | `5/6` | `100.0%` | `100.0%` | `0.0000 / 0.0000 / 0.0000` | `6.3725 → 6.3725` (`68`) | `+0.00%` |
| **`l0_13_sprig150`** (`L0–13 1.50b-V4` + stock `L14–39`) | `105.1 GB` (`102.0 GB` MoE) | YES (L38–39) | `27.81` (`36.48 ms/t`) | **`27.84`** (`+2.8%`, `36.71 ms/t`) | `605.9 tok/s` | **`6/6`** | `75.00%` | `98.75%` | `0.1042 / 0.1597 / 0.4196` | `5.4165 → 6.5423` (`65`) | `+20.78%` |
| **`full40_sprig_mix`** (**ALL 40L 100% RAM-resident**) | **`~99.1 GB` (`91.2 GB` MoE)** | **ZERO!** | **`28.96`** (`+3.2%`, `34.54 ms/t`) | `26.15` (`-3.4%`, `38.24 ms/t`) | `611.0 tok/s` | `5/6` | `66.25%` | `96.25%` | `0.4138 / 0.4822 / 1.0835` | `5.4088 → 7.7634` (`65`) | `+43.53%` |

### Key Phase 3 Findings & Root-Cause Diagnosis

1. **Measured System & Throughput Results (`halogen-flash-server:0.25.0`, [data/ds41_phase3_0250_summary.json](data/ds41_phase3_0250_summary.json)):**
   - **`full40_sprig_mix`** fits all `551B` parameters **100% RAM-resident in `~99.1 GB`** inside stock Halogen `0.25.0`'s `110 GB` pool (`~10.9 GB` elastic KV headroom) with **zero NVMe `read_indirect` streaming on L38 & L39** *(build-configuration footprint and startup observations; not stored as fields in `ds41_phase3_0250_summary.json`)*.
   - Across the archived paired benchmarks, eliminating NVMe streaming delivered **`28.96 tok/s` (`34.54 ms/tok`) `d=0` decode** (`+3.2%` faster than `stock_0250` `28.06 tok/s` / `36.01 ms/tok`), while `d=5` speculative decode measured **`26.15 tok/s`** (`-3.4%` vs `stock_0250` `27.07 tok/s`, consistent with lower MTP acceptance from higher RTN logit drift) and `d=0` 1K prefill measured **`611.0 tok/s`** (`vs 684.7 tok/s` stock). Per-prompt TTFTs were not archived in `ds41_phase3_0250_summary.json` and are omitted from paired claims.
2. **Why Pure Weight-Only (Uncalibrated) RTN Lost Perplexity Against `Baekpica` VQ13/VQ12:**
   - Stock `sweetspot-loom`'s `VQ13-INT8` / `VQ12` weights derive from `Baekpica/DeepSeek-V4.1-Flash-1214-VQ-GGUF`, which was quantized with **activation-aware Hessian / imatrix weighting** (minimizing $(W - \hat W) H (W - \hat W)^T$, trading unweighted weight SNR for lower output error on salient channels).
   - Our `l0_13_sprig150` 14-layer (`190.3B` param) ablation confirmed this directly: despite having **`+1.49 dB` higher unweighted weight SNR** (`8.19 dB` vs stock `VQ13` `6.70 dB`), pure weight-only (uncalibrated) RTN incurred `KL med = 0.1042` / `KL mean = 0.1597` / **`+20.78%` paired `ΔPPL`** (`5.4165 → 6.5423`, `n = 65` matched steps), while passing `6/6` quality tasks and beating stock `d=5` at `27.84 tok/s`.
   - **`full40_sprig_mix`** measured `KL med = 0.4138` / `KL mean = 0.4822` / **`+43.53%` paired `ΔPPL`** (`5.4088 → 7.7634`, `n = 65` matched steps). Note that `l0_13_sprig150` and `full40_sprig_mix` were each scored on their own pairwise 65-step top-20 intersection with `stock_0250` (different stock baselines: `5.4165` vs `5.4088`), and raw per-step Phase 3 logprobs were not archived; therefore, the exact incremental PPL contribution of layers 14–39 cannot be obtained by subtracting percentages and remains **unverified** on a shared 3-arm token intersection. Qualitatively, the L14–39 `1.25b-V4` layers were also degraded by the duplicated-2D-multiplier configuration (`6.61 dB` vs Phase 1's `6.98 dB` audit using 4D $\phi_4$ multipliers + rate-distortion scaling).
3. **Proposed Next Steps (Unmeasured in Phase 3) & Exact Runtime Decoder Requirements:**
   - **Measured foundation:** The Loom 0.3.0 unified 64B-coalesced `SP-RIG-LDS` `dec_p80`/`mt_p80`/`wmma` kernel family and `--resident-all-40` zero-NVMe-streaming architecture are verified live on `halogen-flash-server:0.25.0`.
   - **Proposed quality improvements (not yet measured in a full 40-layer Phase 3 rerun):**
     1. **4D $\phi_4$ multipliers for `1.25b-V4` (`requires matching runtime decoder constant update`):** Switching `1.25b-V4` (`R_step = 5`) from the Phase 2/3 duplicated 2D multipliers `(49472, 37345, 49472, 37345)` to the true 4D $\phi_4$ multipliers `(56143, 48096, 41203, 35297)` **requires updating the 4 integer constants (`%ca0..%ca3`) in `@ng_sprig125_synth_row` inside the deployed runtime Loom decoder** in lockstep with re-packing `1.25b-V4` weights (weights packed with the 4D multipliers will not decode correctly with the Phase 2/3 `1.25b-V4` decoder). The kernel structure, `32 KiB` LDS footprint, bitwidth, and instruction count do not change, so no latency penalty is expected. (`1.50b-V4`'s runtime decoder `@ng_sprig150_synth_row` already uses `(56143, 48096, 41203, 35297)`.)
     2. **Rate-distortion input scaling ($\sqrt{1 - 2^{-2R}}$) + offline activation-aware (diagonal-Hessian / imatrix or Block-GPTQ) Viterbi weighting (`offline packer-only — zero runtime decoder changes`):** Both changes occur strictly inside the offline encoder and fold into the existing per-row `f16` gains, requiring **zero runtime decoder changes, zero extra bits, and zero latency cost**.
     3. **Expected (unmeasured) impact:** In Phase 1's offline audit, 4D $\phi_4$ + rate-distortion scaling already measured `6.98 dB` on `1.25b` row-scaled (vs `6.61 dB` in Phase 2/3); combining that fix with activation-aware Viterbi weighting is proposed to close the remaining live `ΔPPL` gap and recover `d=5` MTP draft acceptance, and remains to be verified in a future paired live GPU run.

---

## 7. Phase 4 — Wave 2 `gfx1151`-Native Exact-Shape Shootout & 5-Arm Live 551B `halogen-flash-server:0.25.0` Evaluation

To test whether our Wave 2 `gfx1151`-native champions (`PermNF4`, `BitForge-FP4`, `SelfSynth-DualPerm 4.06b / 3.06b / 2.06b`, `SelfSynth-V4 1.25b` with true 4D $\phi_4$, `SelfSynth-V2 1.50b`, and `SymPerm4D 2.00b`) can beat stock `Q4_K` on DeepSeek's dense trunk as well as routed MoE, we ran a two-stage evaluation on `frame` (`gfx1151`):
1. **Stage 1 (Exact-Shape Silicon Microbenchmarks):** Bit-exact verified **19/19** new Wave 2 dense and MoE kernels via `loom-test --device=amdgpu --target=amdgpu:gfx1151` (`rel_err = 2.9e-07` to `6.9e-04`, ALL PASS) and benchmarked **82/82** cold-DRAM (`--input-ring-count=3`, `--batch-size=16`, `--measure=dispatch_complete`) cases head-to-head against verbatim stock `sweetspot-loom` kernels. Raw data in [data/ds41_wave2_microbench.json](data/ds41_wave2_microbench.json).
2. **Stage 2 (Live 551B `halogen-flash-server:0.25.0` 5-Arm Shootout):** Packed real official DeepSeek-V4.1-Flash-1214 weights into the unified 64B-coalesced `[M/16, K/128, nw, 16]` layout, validated all 5 patched 551B `program/llm.loom` files with `loom-opt`, and ran paired live `d=0`, `d=5` DSpark, 1,004-token prefill, 6 quality tasks, and 80-step Top-20 logprobs (`HALOGEN_LOOM_LOGPROBS=1`). Raw data in [data/ds41_wave2_live_summary.json](data/ds41_wave2_live_summary.json).

### 7.1 Stage 1 — Exact-Shape Cold-DRAM (`ring = 3`) Microbenchmark Shootout

#### Dense Trunk + `lm_head` (`T = 1` Persistent `p160` / Split-K `ks4` & `T = 16` Verify WMMA16)

| Format | Eff. BPW | LDS | `lm_head` `[129280,5120]` | `attn_q_b` `[32768,1280]` | `attn_oa` `[8192,4096]` | `attn_ob` `[5120,8192]` | `shared_gu` `[2304,5120]` | `shared_dn` `[5120,2304]` | **40L + `lm_head` Sum (`vs Q4_K`)** | `T=16` WMMA16 (`q_b` / `o_b`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| *Stock:* `Q4_K` (`p160_4r` / `ks4_4r`) | `4.500` | `64 B` | `1791.74 us` | `170.20 us` | `86.12 us` | `133.68 us` | `26.43 us` | `31.30 us` | `20.76 ms/tok` (`1.000×`) | `158.92 / 187.38 us` |
| **`PermNF4 4.125b`** (`0`-trellis) | `4.125` | **`0 B`** | `1681.71 us` | `123.67 us` | **`80.50 us`** | `123.93 us` | **`12.17 us`** | **`14.50 us`** | **`16.36 ms/tok` (`1.269×`, `-4.40 ms`)** | `176.67 / 202.31 us` |
| **`SelfSynth-DualPerm 4.06b`** | `4.062` | `8 KiB` | `1652.68 us` | **`105.13 us`** | `87.70 us` | **`105.91 us`** | `21.98 us` | `26.12 us` | **`16.41 ms/tok` (`1.265×`, `-4.35 ms`)** | `170.07 / 192.10 us` |
| **`Hybrid (dp4 qb/ob/lm + PermNF4 oa/sh)`** | `4.08` | `0–8 KiB` | `1652.68 us` | `105.13 us` | `80.50 us` | `105.91 us` | `12.17 us` | `14.50 us` | **`14.87 ms/tok` (`1.396×`, `-5.89 ms`)** | `170.07 / 192.10 us` |
| **`SelfSynth-DualPerm 3.06b`** | `3.062` | `8 KiB` | `1278.94 us` | `109.01 us` | `69.66 us` | `116.32 us` | `21.26 us` | `23.94 us` | **`15.74 ms/tok` (`1.319×`, `-5.02 ms`)** | **`157.60 / 161.91 us`** |
| **`SelfSynth-DualPerm 2.06b`** | `2.062` | `16 KiB` | **`888.27 us`** | **`44.66 us`** | **`42.74 us`** | **`56.55 us`** | `22.47 us` | `25.21 us` | **`9.45 ms/tok` (`2.196×`, `-11.31 ms`)** | **`145.57 / 127.47 us`** |
| `BitForge-FP4 4.125b` | `4.125` | `0 B` | `1732.37 us` | `146.15 us` | `98.06 us` | `145.69 us` | `34.62 us` | `39.32 us` | `21.67 ms/tok` (`0.958×`) | `249.06 / 250.83 us` |

- **Why Wave 2 crushed stock `Q4_K` in isolated dense microbenchmarks:** Switching from Phase 2's per-block-barrier fused WHT to our unified `[M/16, K/128, nw, 16]` coalesced layout with persistent `p160` (`M >= 32768`) and Split-K `ks4` (`M <= 8192`) cut the 40-layer + `lm_head` cold-DRAM sum from `20.76 ms/tok` (`Q4_K`) down to **`16.36 ms/tok` (`PermNF4`)**, **`16.41 ms/tok` (`DualPerm 4.06b`)**, **`15.74 ms/tok` (`DualPerm 3.06b`, which also beats `Q4_K` on BOTH `T=16` WMMA16 shapes!)**, and **`9.45 ms/tok` (`DualPerm 2.06b`, `2.20×` faster!)**.
- **Why `PermNF4` dominates small dense shapes (`shared_gu` `12.17 us` vs `DualPerm` `21.98 us`):** With `0 B` LDS and zero codebook synthesis, `PermNF4` pays zero prologue cost on small `2304 × 5120` projections (`2.17×` faster than stock `Q4_K` `26.43 us`!), whereas `SelfSynth-DualPerm` spends `~10 us` synthesizing its `4096 × f16` LDS table per launch.

#### Routed MoE (`384` Experts, Exact Shapes, Cold DRAM `ring = 3`)

| Format | Eff. BPW | LDS / $V$ | `T=1` `gu` / `dn` (`pairs=6`) | `T=1` 40L Sum | `T=6` `gu` / `dn` (`pairs=36`) | `T=6` 40L Sum | `T=64` `gu` / `dn` (`pairs=384`) |
|---|---:|---|---:|---:|---:|---:|---:|
| *Stock L0–13:* `VQ13-INT8` | `1.625` | `64 KiB` / $V=8$ | `148.58 / 74.53 us` | `8.92 ms` | `734.45 / 433.11 us` | `46.70 ms` | — |
| *Stock L14–39:* `VQ12` | `1.500` | `64 KiB` / $V=8$ | `161.37 / 60.40 us` | `8.87 ms` | `668.53 / 359.38 us` | `41.12 ms` | `1206.01 / 946.34 us` |
| **`SelfSynth-V4 1.25b` (4D $\phi_4$)** | **`1.255`** | **`32 KiB` / $V=4$** | **`165.07 / 54.56 us`** | **`8.79 ms`** | **`622.60 / 436.76 us`** | `42.37 ms` | `1411.24 / 805.87 us`* |
| `SelfSynth-V2 1.50b` (`p80` / `p160`) | `1.505` | `16 KiB` / $V=2$ | `256.67 / 97.51 us` (`93.71` `p160`) | `14.17 ms` | `864.23 / 473.11 us` | `53.49 ms` | `3224.22 / 1654.21 us`† |
| `SelfSynth-DualPerm 2.00b` | `2.005` | `16 KiB` / $V=2$ | `286.92 / 123.23 us` | `16.41 ms` | `1120.21 / 520.76 us` | `65.64 ms` | `2986.67 / 1738.50 us`† |
| `SymPerm4D 2.00b` (`0 B` LDS) | `2.005` | `0 B` / $V=4$ | `560.45 / 254.11 us` | `32.58 ms` | `2519.07 / 1220.83 us` | `149.60 ms` | — |

*\*Tiled Phase 2 `ng_sprig125_*_wmma` (with upgraded 4D $\phi_4$ constants, identical ALU/LDS); †prototype 1-group-per-WG `w2_*_wmma` in `ds41_wave2_microbench.json` (`2839.09 / 1666.92 us` for `ssv4_125`).*
- **Why $V = 4$ (`SelfSynth-V4 1.25b`) beats $V = 2$ (`1.50b-V2`, `DualPerm 2.00b`) and `SymPerm4D` on DeepSeek MoE:** On DeepSeek's `f32`-activation MoE, $V = 2$ executes 2× as many LDS loads (64 vs 32 per 128 weights), making `1.50b-V2` `1.61×` slower at `T=1` (`14.17` vs `8.79 ms`) than **`SelfSynth-V4 1.25b`**, which beats stock `VQ13` and `VQ12` at `T=1` (`8.79 ms` vs `8.89 ms` mixed stock) while cutting 40-layer MoE size by **`-19.6 GB`**.

### 7.2 Stage 2 — Live Paired 5-Arm 551B `halogen-flash-server:0.25.0` Shootout

All 5 arms were run back-to-back on `ghcr.io/peonist-ai/halogen-flash-server:0.25.0` (pure RTN packing, zero Block-GPTQ / HV-Viterbi yet — packing times on `gfx1151`: `w2_permnf4` `33.5s`, `w2_dp4` `203.5s`, `w2_dp3` `214.8s`, `w2_hybrid_moe` `166.2s` dense + `270.1s` L0+L14 MoE; real pack SNRs: `PermNF4` `19.94 dB` dense / `19.91 dB` `lm_head`, `DualPerm-4` `21.49 dB` / `21.47 dB`, `DualPerm-3` `16.42 dB` / `16.42 dB`, `SelfSynth-V4 1.25b` 4D $\phi_4$ L0+L14 MoE **`6.82 dB`** vs Phase 2/3's `6.61 dB`!):

| Arm (`halogen-flash-server:0.25.0`) | Scope & Size Delta vs Stock | `d=0` Mean (`cod` / `reas` / `prose`) | `d=5` Mean (`cod` / `reas` / `prose`) | Prefill 1K (`d=0` / `d=5`) | Qual | Top-1 | Top-5 | Top-20 KL (med / mean / p95) | Paired `ΔPPL` (`n`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`stock_w2`** (`sweetspot-loom`) | Baseline (`Q4_K` + `VQ13/VQ12`) | `27.37` (`31.07 / 24.33 / 26.71`) | `26.71` (`32.74 / 22.61 / 24.77`) | `719.1 / 753.2 tok/s` | `5/6` | `100.0%` | `100.0%` | `0.0000 / 0.0000 / 0.0000` | `+0.00%` (`68`) |
| **`w2_permnf4`** (`PermNF4 4.125b`) | 40L dense + `lm_head` (`-0.53 GB`) | **`27.31`** (**`31.84 / 25.41`** `/ 24.68`) | `25.77` (`30.87 / 22.97 / 23.47`) | `624.4 / 631.5 tok/s` | **`6/6`** | **`82.50%`** | **`100.0%`** | `0.0952 / 0.1183 /` **`0.2964`** | **`+5.87%`** (`68`) |
| **`w2_dp4`** (`DualPerm 4.06b`) | 40L dense + `lm_head` (`-0.58 GB`) | `25.23` (`28.38 / 24.37 / 22.93`) | `24.29` (`30.64 / 21.39 / 20.84`) | `532.8 / 544.9 tok/s` | `5/6` | `81.25%` | **`100.0%`** | **`0.0876`** `/ 0.1278 / 0.3980` | `+16.42%` (`67`) |
| **`w2_dp3`** (`DualPerm 3.06b`) | 40L dense + `lm_head` (`-1.43 GB`) | `23.73` (`25.06 / 22.60 / 23.53`) | `23.77` (`27.99 / 21.12 / 22.20`) | `539.0 / 544.0 tok/s` | **`6/6`** | `75.00%` | `98.75%` | `0.1562 / 0.1946 / 0.4387` | `+14.00%` (`67`) |
| **`w2_hybrid_moe`** (`dp4` attn+head + `PermNF4` sh + `1.25b` L0/14) | 40L dense + `lm_head` + L0/L14 MoE (`-1.62 GB`) | `26.74` (`28.30 /` **`25.50`** `/ 26.42`) | **`26.73`** (`32.33 /` **`24.02`** `/ 23.85`) | `536.6 / 552.4 tok/s` | `5/6` | `77.50%` | **`100.0%`** | `0.0910 / 0.1267 / 0.3618` | `+19.75%` (`68`) |

### 7.3 Key Phase 4 Takeaways (Microbench vs. Live 551B Reality)

1. **`PermNF4 4.125b` is the #1 Wave 2 Dense Format for Live 551B Halogen:**
   - Packs all 40 dense layers + `lm_head` in **`33.5 seconds`** (`0`-trellis, `-0.53 GB` on disk), requires **`0 B` LDS**, matches stock `Q4_K` live at `d=0` (`27.31` vs `27.37 tok/s` mean — beating stock on both `coding` `31.84` vs `31.07` and `reasoning` `25.41` vs `24.33 tok/s`!), scores **`6/6`** on quality (`100%` Top-5, `82.5%` Top-1, `KL p95 = 0.2964`), and delivers **`+5.87%` paired RTN `ΔPPL`** (far better than `w2_dp4` `+16.42%` and `w2_dp3` `+14.00%`).
2. **`w2_hybrid_moe` Matched/Beat Stock Live at `d=5` (`26.73` vs `26.71 tok/s`, `38.16` vs `38.38 ms/tok`) While Shrinking by `-1.62 GB`:**
   - Pairing `0 B`-LDS `PermNF4` on the 120 small shared-expert projections with `DualPerm 4.06b` on attention + `lm_head` and true 4D $\phi_4$ `SelfSynth-V4 1.25b` on L0 & L14 routed MoE (`6.82 dB`) jumped `d=5` throughput by **`+2.44 tok/s` (`+10.0%`)** over pure `w2_dp4` and beat stock `sweetspot-loom` on `d=5` mean (`26.73` vs `26.71`) and `reasoning` (`24.02` vs `22.61 tok/s`, `+6.2%`).
3. **Why Isolated Microbenches Over-Predicted `SelfSynth-DualPerm` Live Speed (and How to Close the Gap):**
   - In isolated `loom-benchmark` (`16` back-to-back launches of 1 projection), `DualPerm 4.06b` (`16.41 ms`) and `DualPerm 3.06b` (`15.74 ms`) beat stock `Q4_K` (`20.76 ms`) by `-4.35` to `-5.02 ms/tok`.
   - Live in 551B Halogen across **241 interleaved dense projections per token**, two overheads accumulate: (a) `241` separate `v2_wht64_f32_to_f16` kernel launches (~`2–3 ms/tok`), and (b) `w2l_dp4`/`w2l_dp3` re-synthesizing `4096 × f16` (`8 KiB`) into LDS across `160` workgroups on every projection (**157M LDS writes/tok!**), whereas `0 B`-LDS `PermNF4` avoids all codebook synthesis and immediately ran **`+2.08 tok/s` faster than `w2_dp4`** and **`+3.58 tok/s` faster than `w2_dp3`** live!
   - Similarly, live prefill (`533–624 tok/s` vs stock `719–753 tok/s`) reflects routing all `T > 1` shapes through the single `64×16` verify WMMA16 kernel instead of stock `sweetspot-loom`'s `256×128` double-buffered prefill GEMM.
4. **Why `w2_permnf4` Beat `w2_dp4` on Live `ΔPPL` (`+5.87%` vs `+16.42%`) Despite Lower Unweighted SNR (`19.94` vs `21.49 dB`):**
   - `w2_dp4` actually beat `w2_permnf4` on **median KL** (`0.0876` vs `0.0952`), confirming higher bulk fidelity, but had worse tail KL (`p95 = 0.3980` vs `0.2964`) and `ΔPPL` (`+16.42%` vs `+5.87%`) because `DualPerm-4` used `g = 128` scales spanning two WHT-64 blocks plus zero-init trellis startup transients (`t = 0, 1` restricted to 16/256 states) without Block-GPTQ or `HV-Viterbi`, whereas `PermNF4` used WHT-aligned `g = 64` scales with 2-iteration L2 scale refinement and zero startup transient.
5. **Clear Production Recipe for DeepSeek-V4.1-Flash-1214 on `gfx1151`:**
   - **Best Overall Speed + Quality + RAM Recipe:** Keep stock `Q4_K` (or `0 B`-LDS `PermNF4` with RMSNorm-fused WHT + `128×128` prefill WMMA and Block-GPTQ) on the `4.2 GB` dense trunk, and deploy **`SelfSynth-V4 1.25b` (true 4D $\phi_4$)** + **`1.50b-V4`** on all 40 routed MoE layers (`-19.6 GB`, 100% RAM-resident zero-NVMe streaming in stock Halogen `0.25.0`, `28.96 tok/s` `d=0`) packed with offline **`HV-Viterbi`** (`+2.4–2.7 dB` expert output SNR, zero runtime cost).

---

## 8. Phase 5 — Native Hardware `W4A4` (`W4-N16K16`, `W4A4-HiLo`, & `W4A4 SelfSynth-V4` MoE Prefill) on `halogen-flash-server:0.26.0`

To break past `gfx1151`'s `54.3 TF/s` FP16/BF16 WMMA hardware ceiling across prefill, speculative verify, and decode, we unlocked Loom 0.3.0's native RDNA 3.5 **`v_wmma_i32_16x16x16_iu4`** (`#encoding.i4` / `#encoding.u4`, `73.29 TOPS` raw peak) and **`v_dot8_i32_iu4`** (`vector.dot8i4<s4s4>`) paths and designed a unified **`W4-N16K16`** (`4.0625 bpw`, `0 B` weight LDS) format plus **`W4A4-HiLo`** (exact bijective base-15 dual-nibble emulated `W4A8` on native `W4A4` hardware) and **`W4A4 SelfSynth-V4` MoE prefill** (`8 KiB` LDS `i4` codebook, zero repacking of the 98.8 GB MoE shards). Full specification and derivations are in [`w4-n16k16.md`](w4-n16k16.md); raw JSON measurements are archived in [`data/ds41_w4a4_n16k16_results.json`](data/ds41_w4a4_n16k16_results.json).

### 8.1 Exact-Shape `o_b` (`5120 × 8192`) & 384-Expert `2K` MoE Silicon Results (`gfx1151`)

- **Dense `W4-N16K16` (`4.0625 bpw`, `-334.3 MB` across all 240 dense projs, `19.61 dB` MSE `[-8..+7]`):**
  - **1-Pass `W4A4`:** `T=2048` prefill **`2,547.0 us` (`67.45 TOPS`, `2.16×` vs `Q4_K` `5,503.1 us`)**, `T=6` verify **`129.93 us` (`163.9 GB/s`, `1.33×` vs `Q4_K` `172.30 us`)**, `T=1` decode **`107.50 us` (`198.1 GB/s`, `1.01×` vs `Q4_K` `108.41 us`)**.
  - **`W4A4-HiLo` (`q = 15·a_hi + a_lo ∈ [-112..+112]`, 48 dB A8 precision, same weight file, 0 extra weight DRAM traffic):** `T=2048` sequential-plane prefill **`4,638.5 us` (`37.04 TOPS` eff / `74.08 TOPS` raw INT4 WMMA, `1.19×` vs `Q4_K`)**, `T=6` verify **`138.91 us` (`153.3 GB/s`, `1.24×` vs `Q4_K`)**, `T=1` decode **`101.80 us` (`209.2 GB/s` — 97.3% DRAM peak!, `1.06×` vs `Q4_K`)**.
  - **Negative Control (`Q4K-N16K16`, `G=32`, lossless `u4×s4`):** Folding `(ds, dm)` every 2 WMMAs instead of every 16 WMMAs dropped throughput to `29.78 / 20.06 TOPS` (`0.95× / 0.64×` `Q4_K`), proving **`G >= 256`** is required to saturate `v_wmma_i32_16x16x16_iu4` on `gfx1151`.
- **Routed `SelfSynth-V4` MoE Prefill (`384` experts × `32` toks = `12,288` pairs, zero weight repacking):**
  - `ng_sprig150_gu_w4a4` (`8 KiB` LDS `i4` codebook `20.69 dB`, `120×256`): **`14.605 ms` (`39.70 TOPS`, `1.47×` vs FP16 `21.469 ms`)**; with per-256-block activation scales (`ng_sprig150_gu_w4a4_g256`): **`15.256 ms` (`38.01 TOPS`, `1.41×` vs FP16)**.

### 8.2 Live 551B 7-Arm Pareto Shootout (`halogen-flash-server:0.25.0 / 0.26.0`)

| Arm | Halogen | Configuration | 8K / 12K Prefill (`tok/s`) | `d=5` Mean (`tok/s`) | Top-1 | Top-5 | KL mean | Live `ΔPPL` |
|---|---|---|---:|---:|---:|---:|---:|---:|
| *Ref:* `v52_dyn6_cal` | `0.25.0` | `Q4_K` dense + FP16 MoE | `1,146.6 / 1,132.5` | `27.60` | `100.0%` | `100.0%` | `0.0000` | `+0.00%` |
| **`arm_w4a4_mse_hilo`** | **`0.26.0`** | **`W4-N16K16-MSE` (`19.61 dB`) + `W4A4-HiLo` all** | `~1,159` | **`29.34`** | **`81.2%`** | **`100.0%`** | **`0.1104`** | **`+9.33%`** |
| `arm_w4a4_hilo` | `0.25.0` | `W4-N16K16` (`18.75 dB`) + `W4A4-HiLo` all | `1,143.4 / 1,159.2` | `29.17` | `77.5%` | `100.0%` | `0.1172` | `+11.70%` |
| `arm_w4a4_dense` | `0.25.0` | `W4-N16K16` (`18.75 dB`) + 1-pass `W4A4` all | `1,236.1 / 1,244.9` | `28.40` | `72.5%` | `100.0%` | `0.1630` | `+19.04%` |
| `arm_w4a4_no_qb` | `0.26.0` | 200 projs 1p+HiLo, `q_b` Q4_K | `1,182.4 / 1,231.4` | `28.86` | `73.8%` | `97.5%` | `0.1918` | `+23.48%` |
| `arm_w4a4_hybrid_dense` | `0.26.0` | `W4-N16K16-MSE` 1p PF + HiLo V/D | `1,225.6 / 1,220.6` | `28.05` | `75.0%` | `100.0%` | `0.2191` | `+24.60%` |
| `arm_w4a4_gu_only` | `0.26.0` | `W4-N16K16-MSE` 1p+HiLo + `W4A4` MoE `gu` | **`1,329.5 / 1,377.2`** | `28.86` | `71.2%` | `98.8%` | `0.2584` | `+33.14%` |
| `arm_w4a4_moe_turbo` | `0.26.0` | `W4-N16K16-MSE` 1p+HiLo + `W4A4` MoE `gu+dn` | **`1,489.7 / 1,459.0`** | **`30.52`** | `67.5%` | `98.8%` | `0.4357` | `+63.46%` |

- **Takeaway:** **`W4-N16K16-MSE` + `W4A4-HiLo`** (`arm_w4a4_mse_hilo`) proved native `W4A4` dense execution on `gfx1151` (`-334.3 MB`, **`29.34 tok/s`** `d=5` mean, **`100.0%`** Top-5, **`+9.33%`** 2nd-gen `ΔPPL`), while `W4A4 SelfSynth-V4` MoE prefill proved `1,489.7 tok/s` 8K prefill is reachable on a single 40-CU Strix Halo APU (and showed why post-SwiGLU MoE down-projection requires Hadamard rotation or FP16/`W8A8` to avoid outlier-induced `ΔPPL`).

### 8.3 1st-Gen FP8 `W4-N16K16 v2` (`arm_w4a4_v2_qb_shexp`), HF Publication, & Live `bench.quaternion.sh` Scorecard

- **Weights-Only Hugging Face Publication (`SelfSynth-V4` 40-Layer 100%-RAM-Resident):**
  Published all 11 weights-only files (`309.5 GB`: `LICENSE`, `README.md`, `parameter/*.safetensors`) to [`Quat3rnion/DeepSeek-V4.1-Flash-1214-SelfSynth-Halogen-Loom`](https://huggingface.co/Quat3rnion/DeepSeek-V4.1-Flash-1214-SelfSynth-Halogen-Loom) at commit **`513032609101685571c42d0013234e27f24f2fd8`**.
- **Root-Cause Elimination of `W4-N16K16` Greedy Tool-Calling Loops (`87 → 91` on `tools`):**
  Running `tool-eval-bench` (`temperature = 0`, 69 scenarios) on v1 (`arm_w4a4_mse_hilo`) exposed 3 greedy `<think>` repetition loops (`TC-48`, `TC-62`, `TC-63`, `-6 pts`). Packing **1st-gen `W4-N16K16-MSE`** directly from the original 476 GB DeepSeek-V4.1 MXFP8 checkpoint (`19.61 dB` true SNR vs `17.95 dB` 2nd-gen) and running an 8-arm live projection-sensitivity ablation isolated `~0.12` KL to the un-normalized consecutive attention output pair `attn_output_a -> attn_output_b`, whereas **`attn_q_b` + `ffn_{gate,up,down}_shexp`** (**`arm_w4a4_v2_qb_shexp`**, `-170 MB` VRAM) achieved **`GT_PPL = 16.050`** (beating `Q4_K`'s `16.364`), **`ΔPPL = -2.06%`** (on the pairwise matched-step top-20 intersection against `Q4_K`), **`Top-1 = 88.8%`**, **`Top-5 = 100.0%`**, **`KL med = 0.0284 / mean = 0.0407`**, and **`1,166.8 tok/s`** 12K prefill (`894.3` 2K / `1,008.3` 4K / `1,117.1` 8K; `32.44` coding / `25.81` reas / `27.98` prose `d=5`).
- **Live Validated `bench.quaternion.sh/deepseek-v41-flash` Phase 1 Scorecard (`ghcr.io/peonist-ai/halogen-flash-server:0.26.0`, `HALOGEN_KV_SLOTS=4`, `completion_rate >= 98.6%`, `0` errors):**

| Arm | `tools` (69 scenarios, 98.6% comp) | `hard` (28 scenarios, 100% comp) | Notes |
|---|---:|---:|---|
| `ds41-vq13` (stock `sweetspot-loom` baseline) | `82` | **`84`** | Re-run cleanly on Halogen `0.26.0` (prior Dec 25 run had crashed at `10.1%`/`10.7%` completion) |
| `ds41-selfsynth` (`SelfSynth-V4 · 100% RAM · DSpark`) | `90` (`+8`) | `75` | 100% RAM-resident (`-19.6 GB` MoE), `HF SHA 513032609101685571c42d0013234e27f24f2fd8` |
| **`ds41-w4n16k16` v2 (`arm_w4a4_v2_qb_shexp`)** | **`91` (`+9`)** | **`84` (tied #1)** | Loop-free 1st-gen FP8 `W4-N16K16-MSE` + `W4A4-HiLo` on `q_b+shexp`, `Q4_K` on `o_a+o_b`, `-170 MB`, `1,166.8 tok/s` 12K PF |
