# Plug-and-Play Optimized Kernel Kit (`kernels/`)

Status: **Ready for Review / Phase 1–3 Waves 1–8 Verified on `gfx1151` (32 Ready Modules, 4 Starter Presets, 7/7 [100%] Programs Subscribed, `-55,176` IR Lines Deduplicated across 149 Migrated Kernels)**

This document records the stock-take of kernels across all supported programs in
`peonist-ai/textiles`, explains why a shared plug-and-play kernel kit is needed
for Loom 0.3.0 (and to insulate compute kernels ahead of Loom 0.4.0), defines
the packaging and hardware boundaries, and tracks the phased migration roadmap.

---

## 1. Motivation & Stock-Take (`origin/main`)

As of commit `fbf349e`, `textiles` carries **7 supported programs** containing
**1,595 `kernel.def` definitions** across **~595,000 lines** of non-variant
`.loom` IR (plus 2 in-flight 3D programs on feature branches that already share
13 of 16 `.loom` files):

| Program | Architecture / Modality | Kernels | Loom Lines | Templates (`template.def`) | Weight / Quant Formats | Target Dispatch |
| --- | --- | ---: | ---: | ---: | --- | --- |
| `Quat3rnion/nemochonk` | Hybrid GDN-WY + DSA + MoE + Pixtral ViT + MTP/N-gram | 800 (`782` LLM + `18` ViT) | 304,433 | 0 | BF16 (`n16`), F16, Q4_0 / packed Q4, FP4/E8M0, LDS12-HT5 | `gfx11-generic` (`wave32`) + implicit |
| `Quat3rnion/hy41-flash` | MLA + SWA/DSA + mHC4 + MoE + Engram + DFly/MTP | 208 | 80,680 | 0 | BF16 (`n16`), F16, LDS12-HT5, Q4_0, FP8-128 | Generic / implicit `gfx1151` |
| `Quat3rnion/deepseek-v41-flash` | MLA + DSA + mHC4 + MoE + Engram + DSpark + streamed tail | 203 | 94,458 | 0 | VQ13/1MAD13, VQ12, Q4_K, FP8_32x32, FP4/E8M0 KV, BF16/F16 | Generic / implicit `gfx1151` |
| `EgolOS/apertus-1-5-8b` | Dense GQA + QK-norm + xIELU (`H=4096, FFN=21504`) | 69 | 43,905 | 36 (18 RDNA3/4 pairs) | GGUF Q4_K, Q6_K, Q5_K, Q8_0 (`vector.dot4i`, `vector.mma`) | `gfx11-generic` + `gfx12-generic` |
| `EgolOS/apertus-1-5-70b` | Dense GQA + QK-norm + xIELU (`H=8192, FFN=43008`) | 67 | 52,144 | 36 (18 RDNA3/4 pairs) | GGUF Q4_K, Q6_K, Q5_K, Q8_0 | `gfx11-generic` + `gfx12-generic` |
| `wenis/ace-music-v1-flash` | Qwen3.5 (GDN + GQA) LM + DiT + 2D Spec Decoder | 143 | 15,698 | 21 (`q35.*`, `lm.*`, `dec.*`) | BF16, F16 | `gfx11-generic` (`wave32`) |
| `wenis/moss-soundeffect-v2` | Qwen3 Text Encoder + DiT + 1D DAC VAE | 105 | 8,477 | 27 (incl. 7 `motif/*.loom`) | BF16, F16, F32 | `gfx11-generic` (`wave32`/`wave64`) |

### Concrete Sources of Duplication & Maintenance Cost

1. **Intra-model shape and batch-regime explosion:**
   - In `nemochonk/program/llm.loom`, 782 kernels collapse into ~441 logical stems
     after stripping batch prefixes (`pp`, `v2`, `v4`, `v8`, `v8c`, `v16`, `v16c`,
     `v32`, `v32c`, `verify`) and hardcoded `MxK` dimensions (`q4_linear_*` alone
     has 48+ copies; `linear_MxK` has 20+).
   - `apertus-1-5-8b` and `apertus-1-5-70b` share **51.6% unique lines** and the
     exact same operator structure, duplicated solely because `k4096/k21504` vs
     `k8192/k43008` are baked into kernel symbols.
2. **Cross-model reimplementation of identical primitives:**
   - **BF16/F16 WMMA tiled linear (`vector.mma`)** is implemented independently
     in all 7 models (and again in in-flight 3D models).
   - **Q4_0 / Q4_K GEMV + small-batch WMMA** is duplicated across `nemochonk`,
     `hy41-flash`, `deepseek-v41-flash`, and both Apertus packages.
   - **MLA + DSA + mHC4 + Engram (`read_indirect`) + LDS12/VQ12/VQ13 + WHT** are
     duplicated between `deepseek-v41-flash` and `hy41-flash` (with DSA, MoE,
     MTP, and 6-gram n-gram drafting also in `nemochonk`).
   - **Gated DeltaNet (`gdp`/`wy` / `gdn`)** exists in both `nemochonk` and
     `ace-music-v1-flash`.
   - **RMSNorm / RoPE / Pointwise / Residual** exist in all 7 models.
3. **Uneven multi-target coverage:**
   - Only `apertus-1-5-{8b,70b}` dispatch `target(@rdna3)` (`gfx11-generic`) vs
     `target(@rdna4)` (`gfx12-generic`). Sharing kernels lets RDNA 4 (and future
     target) specializations roll out once instead of per model.
4. **Loom 0.4.0 insulation:**
   - `docs/program-guide.md` notes that Loom 0.4.0 will replace service/program
     interfaces (`ROCm/hrx-system#3927`). Separating pure compute motifs from
     service/control/storage glue protects hard-won `gfx1151` GPU kernels from
     interface churn.

---

## 2. Why Loom 0.3.0 Supports This Natively

Two programs already demonstrate the exact Loom 0.3.0 primitives required:

1. **Parametric device templates (`motif/*.loom` in `moss-soundeffect-v2` and
   `q35.*`/`dec.*` in `ace-music-v1-flash`):**
   - `template.decl` / `template.def` with parametric dimensions
     (`view<[%width]xf32>`, `vector<[%packet_count]x4xf32>`), `index.assume`
     specialization facts, `i1` feature flags (`%apply_gelu`, `%causal`,
     `%output_f16`), and caller-supplied `encoding<layout>`.
   - Loaded via `model.json` `"programs": { "source": { "libraries": [...] } }`.
   - **Register-level composability:** `motif/rmsnorm.loom` exposes
     `@normalization.rms_row_f32.values`, returning normalized packets in
     registers (`vector<[%packet_count]x4xf32>`) so callers can fuse epilogues
     (slab packing, residual add, RoPE) without extra DRAM traffic.
2. **Compile-time target dispatch (`apertus-1-5-{8b,70b}`):**
   - Multiple `template.def<@op>` definitions gated on `target(@rdna3)` /
     `target(@rdna4)` and `requires [#target.subgroup.size<32|64>]`.

---

## 3. Architecture & Hard Boundaries

### Packaging Constraint: Self-Contained Program Folders

Every `programs/<author>/<program>/` directory must remain **100% self-contained**:
- Halogen mounts the program directory read-only (`HALOGEN_CHECKPOINT=/models/package`).
- `tools/install.py` copies the folder standalone via `shutil.copytree`.
- `tools/check.sh` forbids symlinks under `programs/` and path traversal (`..`).

Therefore, `model.json` `"libraries"` cannot reference `../../../kernels/...` at
runtime. Instead, this workflow uses a **canonical library + vendored sync**
model:

```text
kernels/
  registry.json            # Canonical catalog: id, path, dest, license, upstream, requires, targets
  ROCM-LOOM-LICENSE        # MIT notice for upstream ROCm/hrx-loom-library motifs
  motif/                   # Phase 1: verified BF16/F32/RNG motifs from ROCm/hrx-loom-library
  linear/                  # Phase 2: BF16 WMMA, Q4_0, Q4_K/Q6_K, FP8, LDS12-HT5, VQ12/VQ13
  norm_rope/               # Phase 2-3: RMSNorm bricks, RoPE LDS, WHT64/128, mHC4, pointwise
  attention/               # Phase 3: GQA Flash/Split-K, MLA+DSA, GDN/WY
  moe/                     # Phase 3: Route/Sort/Dedup, Cold-SIMT + Hot-WMMA dispatch, Reduce
  runtime/                 # Phase 3: 6-gram ring, compacted verify, compact logits, fork, Engram
  packers/                 # Phase 2: Coupled Python weight-layout packers + selftests
  tests/                   # Standalone loom-test / loom-benchmark hardware parity & speed gates

programs/<author>/<program>/
  kernels.json             # Declares which canonical kernel IDs this program vendors
  motif/*.loom             # Verbatim vendored copies (no symlinks), registered in model.json libraries
```

`tools/sync-kernels.py` bridges `kernels/` and `programs/*/*`:
- `python3 tools/sync-kernels.py --list` — show available modules and current consumers.
- `python3 tools/sync-kernels.py --presets` — list curated starter kernel bundles (`dense-gguf`, `mla-moe-engram`, `hybrid-gdn-moe`, `dit-media`).
- `python3 tools/sync-kernels.py --init <author/program> [--preset <name>] [id...]` — create/update `kernels.json`, resolve `requires`, copy `.loom` and license files, and register paths in `model.json` `"libraries"`.
- `python3 tools/sync-kernels.py --sync [author/program]` — propagate updated canonical kernels to consuming programs.
- `python3 tools/sync-kernels.py --check` — wired into `tools/check.sh`; verifies registry integrity, SHA-256 parity of every vendored file, `model.json` `"libraries"` membership, required license files, and `provenance.json` `third_party_files` coverage for non-Apache-2.0 files.

### Hardware & Performance Boundaries (`gfx1151` Rules)

Generalization must **never** sacrifice measured silicon throughput:

1. **Discrete tuned schedules, not dynamic runtime loops:** On `gfx1151`
   (40 CUs, ~215 GB/s DRAM, 32 MB MALL), keeping `24–28 KB` LDS (2 WGs/CU,
   4 waves/WG) on barrier-heavy kernels, `64 KB` LDS with `clpr=4, R=1` on
   VQ12/VQ13 down-proj, and zero VGPR spills requires static tile/unroll
   constants. Expose named tuned templates (e.g., `linear_64x128_k64`,
   `gemv_q4k_ks4_r2`, `vq13_clpr4_r1`), never a dynamic-tile mega-kernel.
2. **Composable register-level bricks for mega-fusions:** Cross-layer fusions
   (e.g., `post_norm_hc_post + next_hc_gates`, or fused `%xp_buf` slab packing)
   save >150 GB DRAM traffic across 16K prefill. Generalize the inner
   register-returning `template.def` bricks and let each program write a thin
   20–40 line fused `kernel.def` wrapper.
3. **Coupled weight-layout + packer contract:** Quantized kernels (`n16` BF16,
   `Q4_0`, `Q4_K`, `FP8`, `LDS12-HT5` + `su128`, `VQ12/VQ13`) are only
   plug-and-play when paired with a versioned packer in `kernels/packers/` and a
   CPU/GPU selftest.
4. **Residency hacks stay per-model:** Checkpoint-specific memory-pool tuning
   (such as `deepseek-v41-flash`'s 32 `keep_p*` stubs and L38–39 `read_indirect`
   streaming to fit stock Halogen's 110 GB pool) belongs in model-level stage
   orchestration, not in shared kernels.

---

## 4. Phased Rollout Plan & Acceptance Criteria

### Phase 1 — Foundation & Upstream Motifs (this Draft PR)
- [x] **1.1 Repository kernel inventory & design doc** (`docs/kernel-kit.md`)
  - *Acceptance:* All 7 `origin/main` programs cataloged with exact kernel counts, formats, and generalization boundaries.
- [x] **1.2 Canonical `kernels/` registry & Phase 1 motifs** (`kernels/registry.json`, `kernels/motif/*.loom`, `kernels/ROCM-LOOM-LICENSE`)
  - *Acceptance:* All 7 production-verified `ROCm/hrx-loom-library` motifs registered with upstream revision, license, dependencies, and exported template symbols.
- [x] **1.3 Sync & drift-check tooling + unit tests** (`tools/sync-kernels.py`, `tools/test-sync-kernels.py`)
  - *Acceptance:* `--list`, `--init`, `--sync`, and `--check` pass all unit tests including drift detection, dependency resolution, `model.json` library checks, and license/provenance checks.
- [x] **1.4 Pilot onboarding (`wenis/moss-soundeffect-v2`) & CI wiring (`tools/check.sh`)**
  - *Acceptance:* `moss-soundeffect-v2/kernels.json` onboarded with zero byte changes to existing `.loom` / `model.json` / `provenance.json` files; `bash tools/check.sh`, `python3 tools/test-index.py`, and `python3 tools/test-sync-kernels.py` all pass.

### Phase 2 — Unified Linear & Quantization Kit + Coupled Packers
- [x] **2.1 Dense BF16/F16 WMMA `64×128 k64` template** (`kernels/linear/bf16_wmma.loom`, RDNA3 + RDNA4) + `kernels/packers/bf16_n16.py`
  - *Acceptance:* Verified on `gfx1151` via `loom-test --device=amdgpu` (`M=512, K=2048, N=2048`, `max_abs=0.0625, SNR=78.6 dB`) and `loom-benchmark --measure=dispatch_complete` (`294.5 us`, `14.58 TF/s` at small `M=512`).
- [x] **2.2 Q4_0, Q4_K / Q6_K (decode + universal `vector.dot4i` Q8_1 GEMV/LM-head + RDNA3/RDNA4 WMMA prefill) & Q8_1 / F16 activation quantization kit** (`kernels/linear/q4_0.loom`: `mt1`, `mt4`, `ggml_q4_0_gemv_r1`, `packed_q4_0_gemv_r1`, `packed_q4_0_gemv_r2`; `kernels/linear/q4_k.loom`: `ks4_2r`, `ks4_4r`, `p160_4r`; `kernels/linear/q4_k_q8.loom` & `kernels/linear/q6_k_q8.loom`: universal `vector.dot4i<s8s8>` `t1`/`t4`/`t8`/`t16` GEMV + Q6_K fused LM-head argmax; `kernels/linear/q4_k_wmma.loom` & `kernels/linear/q6_k_wmma.loom`: RDNA3 + RDNA4 `m64`/`m128`/`m256`; `kernels/linear/q8_quant.loom`: `f32_to_q8_1`, `row_scale_f16`) + coupled packers (`q4_0.py`, `q4_k.py`)
  - *Acceptance:* Verified on `gfx1151`: `q4_0` `mt1`/`mt4`/`ggml_r1`/`packed_r1`/`packed_r2` (`6.68e-5`/`7.06e-5`/`4.77e-5`/`5.72e-6`/`5.72e-6`), `q4_k` `ks4_2r`/`ks4_4r`/`p160_4r` (`1.05e-4`/`5.15e-5`/`1.01e-4`), `q4_k_q8` `t1`/`t4` (`1.53e-5`/`2.57e-5`, `14.18 us` = `667.1 GB/s` MALL-warm), `q6_k_q8` `t1`/`t4`/`head_t1` (`2.67e-4`/`2.67e-4`/`2.82e-4` + exact argmax & `-3.0e38` tail mask), `q4_k_wmma` `m64`/`m128`/`m256` (`1.456e-2` identical ×3, `35.80 us` / `7.50 TF/s`), `q6_k_wmma` `m64` (`5.418e-2`, `71.3 dB` SNR), `q8_quant` (**BITWISE EXACT**). Live Halogen verified on `deepseek-v41-flash`, `hy41-flash`, and `nemochonk`; full merged `loom-opt` template-link + `gfx1151` `loom-test` verified on `apertus-1-5-{8b,70b}` (`62` linear/LM-head kernels deduplicated).
- [x] **2.3 FP8 block-128 & Lattice/Codebook kit (`LDS12-HT5` `mt1`/`mt4`, `WHT128`, `VQ12` & `VQ13` down + fused gate/up+SwiGLU, `FP8` K-split `1row`)** (`kernels/linear/{fp8_block,lds12_ht5,vq12,vq13}.loom`, `kernels/norm_rope/wht.loom`, `kernels/packers/{fp8_blk,lds12_ht5,vq12,vq13}.py`)
  - *Acceptance:* Verified on `gfx1151`: `fp8_blk128_gemv_mt1` `max_abs=4.67e-5` (`183.9 us`, `91.4 GB/s`), `fp8_blk128_k4_1row` `max_abs=9.35e-5` (`116.51 us`, `144.4 GB/s` cold DRAM on `2048×8192`, `+58%`), `wht128_sign` `max_abs=1.79e-7`, `lds12_ht5` `mt1`/`mt4` (`3.96e-5`/`4.01e-5`), `vq12_down_dec` (`5.34e-5`), `vq13_i8_lds_down_dec` (`2.37e-4`, `42.61 us` = `225.9 GB/s` on `4` experts `5120×2304`), `vq13_i8_lds_gate_up_dec` (`6.71e-4`). Live Halogen verified on `hy41-flash` and `deepseek-v41-flash`.
- [x] **2.4 Standalone kernel test & microbench harness** (`kernels/tests/run_kernel_suite.py` + `tools/test-packers.py`)
  - *Acceptance:* Links canonical `kernels/**/*.loom` verbatim via `loom-test --library=... --device=amdgpu`, verifies numerical parity against `kernels/packers/`, and runs `loom-benchmark --measure=dispatch_complete`.

### Phase 3 — LLM Systems & Media Primitives
- [x] **3.1 mHC4 Sinkhorn-Knopp, xIELU activations & fused QK-RMSNorm + RoPE + paged KV store** (`kernels/norm_rope/mhc4.loom`, `kernels/norm_rope/xielu.loom`, `kernels/norm_rope/qk_rope_store.loom`)
  - *Acceptance:* Verified on `gfx1151`: `mhc4` (`16×24`, 20 iters, 0 B LDS: `max_abs=1.19e-7`, live Halogen verified on `deepseek-v41-flash`), `xielu_f32` (`max_abs=1.91e-6`, exact Taylor `expm1` near zero), and `qk_rope_store_d128` (`Q max_abs=6.32e-6`, paged F16 K/V `0.00` **BITWISE EXACT**, dead-token skip **EXACT**; shared across `apertus-1-5-{8b,70b}`).
- [x] **3.2 Routed MoE tiled histogram/scatter + weighted reduce** (`kernels/moe/route_sort.loom`, `kernels/moe/reduce.loom`)
  - *Acceptance:* Verified on `gfx1151` (`route_sort`: exact 128 groups + perm; `weighted_reduce`: `max_abs=0.00` **BITWISE EXACT**; `weighted_reduce_bf16_live`: `4.88e-4`, 1 BF16 ULP, dead-token guarded) and live Halogen verified on BOTH `Quat3rnion/deepseek-v41-flash` and `Quat3rnion/hy41-flash`. Follow-up: cold-SIMT + hot-WMMA dispatch split.
- [x] **3.3 Attention Families — Gated DeltaNet (`GDN`), Dual-Target RDNA3/RDNA4 Paged-KV GQA FlashAttention-2 & Split-K Decode** (`kernels/attention/gdn_wy.loom`, `kernels/attention/gqa_flash2.loom`, `kernels/attention/gqa_splitk.loom`)
  - *Acceptance:* Verified on `gfx1151`: `gdn_step_d128_bf16` (`8` heads × `128×128`: `state max_abs=5.96e-8`, `BF16 out 0.00` **BITWISE EXACT**, onboarded on `wenis/ace-music-v1-flash`); `gqa_flash2` (`gqa=4` 128-th `2.18e-4`, `gqa=8` 256-th `1.83e-4`, `partial` `1.26e-4`, dual-target `gfx11-generic` + `gfx12-generic`); `gqa_splitk` (`gqa4`/`gqa8`/`listed` + online-softmax combine: `4.47e-8` across all 3 paths over scrambled 16-pos paged KV). Completes end-to-end `dense-gguf` preset across `apertus-1-5-{8b,70b}`. Follow-up: MLA+DSA once a second model shares its KV/weight codec.
- [x] **3.4 Runtime cache, logits, Engram gating & speculative proposer kit (`recurrent_fork`, `compact_active_rows` / `compact_verify_rows`, `ngram6_search_ring` / `ngram6_match_ring`, `engram_gate_add_f32` / `engram_gate_add_masked`)** (`kernels/runtime/{recurrent_fork,compact_logits,ngram6,engram}.loom`)
  - *Acceptance:* All verified **BITWISE EXACT** on `gfx1151` and live Halogen verified across production models (`recurrent_fork` on `hy41-flash` & `nemochonk`; `ngram6_search_ring` on `hy41-flash` & all 5 `nemochonk` `@ngram_propose_{1,2,4,8,16}`; `engram` on `deepseek-v41-flash` & `hy41-flash`; `compact_verify_rows` on `deepseek-v41-flash`).

---

## 5. Verified `gfx1151` Silicon & Live Halogen Results

### Standalone Kernel Parity & Microbenchmarks (`loom-test` + `loom-benchmark`)

Measured on AMD Strix Halo (`gfx1151`, `loom-test --device=amdgpu`, `loom-benchmark --measure=dispatch_complete --batch-size=16 --input-ring-count=3`, Loom 0.3.0):

| Module | Template(s) | Shape | `loom-test` Parity (`gfx1151`) | `loom-benchmark` p50 | Notes |
| --- | --- | --- | --- | --- | --- |
| `linear/bf16_wmma` | `@linear.bf16_wmma_64x128_k64` | `512×2048×2048` BF16+bias | PASS (`max_abs=0.0625`, `SNR=78.6 dB`) | `294.5 us` (`14.58 TF/s`) | 27 KB LDS, 4 waves/WG (2 WGs/CU), RDNA3+RDNA4 |
| `linear/q4_0` | `@linear.q4_0_gemv_mt1` / `mt4` | `4096×4096`, `T=1` / `T=4` | PASS (`6.68e-5` / `7.06e-5`) | `22.76 us` (`416.0 GB/s`, `mt1`) | 0 B LDS; 3×9.5 MB fits 32 MB MALL |
| `linear/q4_0` | `@linear.ggml_q4_0_gemv_r1` / `packed_q4_0_gemv_{r1,r2}` | `24×3072` / `256×3072` (`T=1,2`) | PASS (`4.77e-5` / `5.72e-6` / `5.72e-6`) | — | GGML 18B & split-`d`/`w` Q4_0 (`nemochonk` 19 kernels) |
| `linear/q4_k` | `@linear.q4_k_gemv_ks4_2r` / `ks4_4r` | `4096×4096`, `T=1` | PASS (`1.05e-4` / `5.15e-5`) | `35.61 us` (`265.9 GB/s`, `2r`) | 32–64 B LDS intra-WG Split-K (0 extra launches) |
| `linear/q4_k` | `@linear.q4_k_gemv_p160_4r` | `4096×4096`, `T=1` | PASS (`max_abs=1.01e-4`) | `43.09 us` (`219.8 GB/s`) | 0 B LDS persistent 160-WG `lm_head` |
| `linear/q4_k_q8` | `@linear.q4_k_q8_gemv_{t1,t4,t8,t16}` | `64/4096×4096`, `T=1,4` | PASS (`1.53e-5` / `2.57e-5`) | `14.18 us` (`667.1 GB/s`, `t1` MALL-warm) | Universal `vector.dot4i` Q4_K×Q8_1, exact caller LDS |
| `linear/q6_k_q8` | `@linear.q6_k_q8_{gemv,head}_{t1,t4,t8,t16}` | `64×4096` / `V=250×4096` | PASS (`2.67e-4` / `2.82e-4` + argmax EXACT) | — | Universal `vector.dot4i` Q6_K×Q8_1 + fused LM-head |
| `linear/q4_k_wmma` | `@linear.q4_k_wmma_{m64,m128,m256}` | `256×1024×512` F16×Q4_K | PASS (`1.456e-2` identical ×3) | `35.80 us` (`7.50 TF/s`, 8 WGs) | Dual-target RDNA3 + RDNA4 (`apertus-1-5-{8b,70b}`) |
| `linear/q6_k_wmma` | `@linear.q6_k_wmma_{m64,m128,m256}` | `128×1024×256` F16×Q6_K | PASS (`5.418e-2`, `71.3 dB` SNR) | — | Dual-target RDNA3 + RDNA4 (`apertus-1-5-{8b,70b}`) |
| `linear/q8_quant` | `@quant.f32_to_q8_1` / `@quant.row_scale_f16` | `4×1024` F32 | PASS (**EXACT**: `q8_diff=0`, `row_scale=EXACT`) | — | Shared across `apertus-1-5-8b` & `apertus-1-5-70b` |
| `linear/fp8_block` | `@linear.fp8_blk128_gemv_mt1` | `4096×4096`, `T=1` | PASS (`max_abs=4.67e-5`) | `183.9 us` (`91.4 GB/s`) | 0 B LDS ALU E4M3FN; 3×16.8 MB cold DRAM |
| `linear/fp8_block` | `@linear.fp8_blk128_k4_1row` | `2048×8192`, `T=1` | PASS (`max_abs=9.35e-5`) | `116.51 us` (`144.4 GB/s`) | 0 B LDS 4-wave K-split 1-row (`+58%` over `mt1`) |
| `norm_rope/wht` | `@transform.wht128_sign` | `4096`, `T=1` | PASS (`max_abs=1.79e-7`) | — | Wave32 XOR shuffle + 512 B LDS |
| `norm_rope/xielu` | `@activation.xielu_f32` | `4×1024` F32 | PASS (`max_abs=1.91e-6`) | — | Taylor `expm1` near zero; shared across Apertus 8B & 70B |
| `norm_rope/qk_rope_store` | `@norm_rope.qk_rope_store_d128` | `4×(32+8)×128` paged KV | PASS (`Q 6.32e-6`, `KV 0.00` EXACT) | — | QK-RMSNorm + RoPE + paged F16 KV store + dead-tok skip |
| `linear/lds12_ht5` | `@linear.lds12_ht5_gemv_mt1` / `mt4` | `4096×4096`, `T=1` / `T=4` | PASS (`3.96e-5` / `4.01e-5`) | `40.84 us` (`258.4 GB/s`, `mt1`) | 16 KB LDS 12-bit Viterbi Gaussian codebook |
| `linear/vq12` | `@linear.vq12_down_dec` | `4` experts × `5120×2304` | PASS (`max_abs=5.34e-5`) | — | 64 KiB LDS `4096×8xf16` codebook, `clpr=4`, 1024 th/WG |
| `linear/vq13` | `@linear.vq13_i8_lds_{down,gate_up}_dec` | `4` experts × `5120×2304` / `512×1024` | PASS (`2.37e-4` / `6.71e-4`) | `42.61 us` (`225.9 GB/s`, down) | 64 KiB LDS `8192×8xi8` codebook, down + fused SwiGLU |
| `norm_rope/mhc4` | `@mhc4.split_sinkhorn` | `16×24`, `20` iters | PASS (`max_abs=1.19e-7`) | — | 0 B LDS wave32 XOR-shuffle Sinkhorn |
| `moe/route_sort` | `@moe.route_sort_tiled` | `128` experts, `tile_m=16`, `1024` pairs | PASS (`128` groups, exact perm) | — | 4 KB LDS histogram + tiled group scatter |
| `moe/reduce` | `@moe.weighted_reduce` / `weighted_reduce_bf16_live` | `T=4, R=6/8, H=1024/512` | PASS (`0.00` EXACT / `4.88e-4`, 1 BF16 ULP) | — | 0 B LDS format-agnostic + live-masked BF16 reduce |
| `attention/gdn_wy` | `@attention.gdn_step_d128_bf16` | `8` heads × `128×128` BF16 | PASS (`state 5.96e-8`, `out 0.00`) | — | 1 KB LDS Gated DeltaNet recurrent step |
| `attention/gqa_flash2` | `@attention.gqa_flash2{,_deep,_partial}_d128` | `32/8` & `64/8` paged KV | PASS (`2.18e-4` / `1.83e-4` / `1.26e-4`) | — | Dual-target RDNA3+RDNA4, `gqa in {1,2,4,8}` |
| `attention/gqa_splitk` | `@attention.gqa_splitk_{decode_gqa4,decode_gqa8,listed,combine*}` | `32/8` & `64/8` paged KV | PASS (`4.47e-8` across all 3 paths) | — | 64-split decode + 16-split listed fallback + combine |
| `runtime/recurrent_fork` | `@runtime.recurrent_fork` | `4` slots × `1024 B`, skip `[16,24)` | PASS (**BITWISE EXACT**) | — | Verifies non-spec skip + spec full copy |
| `runtime/compact_logits` | `@runtime.compact_{active,verify}_rows` | `T=32, H=512`, `slots=8` | PASS (**BITWISE EXACT**) | — | Explicit row-map & meta-driven verify gather |
| `runtime/ngram6` | `@runtime.ngram6_search_ring` / `match_ring` | `65,536`-entry ring, wrap-around | PASS (**BITWISE EXACT**) | — | Rolling 6-gram proposer (`hy41-flash` + 5× `nemochonk`) |
| `runtime/engram` | `@runtime.engram_gate_add_{f32,masked}` | `T=4, S=4, H=512` | PASS (**BITWISE EXACT**, `0.00` ×2) | — | Cosine-gated Engram fusion (`ds41` & `hy41-flash`) |

### Paired Live Halogen Multi-Program Migrations (**7 of 7 Programs [100%] Subscribed**, `-55,176` IR Lines Deduplicated across 149 Kernels)

| Program | Kernel-Kit Modules Onboarded | Kernels Migrated | IR Lines Removed | Verification (`origin/main` vs `feat/kernel-kit`) |
| --- | --- | ---: | ---: | --- |
| `EgolOS/apertus-1-5-8b` | `dense-gguf` preset (`9` modules: `gqa_flash2`, `gqa_splitk`, `qk_rope_store`, `q8_quant`, `q4_k_q8`, `q6_k_q8`, `q4_k_wmma`, `q6_k_wmma`, `xielu`) | 49 | `-26,700` | Full merged `loom-opt` PASS + `gfx1151` `loom-test` PASS (`43,905 → 12,703` L, `-71%`) |
| `EgolOS/apertus-1-5-70b` | `dense-gguf` preset (`9` modules: `gqa_flash2`, `gqa_splitk`, `qk_rope_store`, `q8_quant`, `q4_k_q8`, `q6_k_q8`, `q4_k_wmma`, `q6_k_wmma`, `xielu`) | 43 | `-24,278` | Full merged `loom-opt` PASS + `gfx1151` `loom-test` PASS (`52,144 → 23,364` L, `-55%`) |
| `Quat3rnion/nemochonk` | `runtime/recurrent_fork`, `linear/q4_0`, `runtime/ngram6` | 25 | `-1,726` | **3/3 BITWISE SHA-256 EXACT** vs `960ae1b` (`greedy_code` `112.34 → 114.53`, `ngram_edit` `111.38 → 111.36 tok/s`) |
| `Quat3rnion/deepseek-v41-flash` | `linear/q4_k`, `linear/vq12`, `linear/vq13`, `norm_rope/mhc4`, `moe/route_sort`, `moe/reduce`, `runtime/compact_logits`, `runtime/engram` | 12 | `-1,258` | **3/3 BITWISE SHA-256 EXACT** (`greedy_code` `24.33 → 25.40`, `ngram_edit` `24.45 → 24.98 tok/s`) |
| `Quat3rnion/hy41-flash` | `linear/q4_0`, `linear/lds12_ht5`, `linear/fp8_block`, `norm_rope/wht`, `moe/route_sort`, `moe/reduce`, `runtime/recurrent_fork`, `runtime/ngram6`, `runtime/engram` | 12 | `-1,065` | **3/3 BITWISE SHA-256 EXACT** (`greedy_code` `30.12 → 30.34`, `ngram_edit` `30.64 → 29.00 tok/s`) |
| `wenis/ace-music-v1-flash` | `attention/gdn_wy` | 1 | `-149` | `gdn_wy` verified bitwise-exact BF16 output on `gfx1151` (`loom-test`) |
| `wenis/moss-soundeffect-v2` | 7 upstream `motif/*` | 7 (baseline) | `0` | Zero-byte baseline onboarding (`check.sh` PASS) |

Detailed Wave 6 paired A/B on `frame` (`gfx1151`, stock `ghcr.io/peonist-ai/halogen-flash-server:0.24.2`, stock 110 GB pool, NO memory wrapper, identical weights, `origin/main` @ `960ae1b` vs `feat/kernel-kit`, `temperature=0.0, seed=42, max_tokens=96`):

| Program | Prompt | `origin/main` | `feat/kernel-kit` | Speed Delta | Greedy SHA-256 Parity |
| --- | --- | ---: | ---: | ---: | --- |
| `deepseek-v41-flash` | `greedy_math` (cold) | `4.89 tok/s` | `4.80 tok/s` | `-1.8%` | **EXACT** (`85ba5611003c2beb`) |
| `deepseek-v41-flash` | `greedy_code` (warm) | `24.33 tok/s` | `25.40 tok/s` | `+4.4%` | **EXACT** (`fbd348fba8c444a7`) |
| `deepseek-v41-flash` | `ngram_edit` (warm) | `24.45 tok/s` | `24.98 tok/s` | `+2.2%` | **EXACT** (`668f8b830a8f764b`) |
| `hy41-flash` | `greedy_math` (cold) | `5.43 tok/s` | `6.52 tok/s` | `+20.1%` | **EXACT** (`913d37ceb8c8a1b3`) |
| `hy41-flash` | `greedy_code` (warm) | `30.12 tok/s` | `30.34 tok/s` | `+0.7%` | **EXACT** (`2fde5d046071e063`) |
| `hy41-flash` | `ngram_edit` (warm) | `30.64 tok/s` | `29.00 tok/s` | `-5.4%` | **EXACT** (`2df6a0b56eee204f`) |
| `nemochonk` | `greedy_math` (cold) | `8.82 tok/s` | `15.13 tok/s` | `+71.5%` | **EXACT** (`f83c345ecfed353e`) |
| `nemochonk` | `greedy_code` (warm) | `112.34 tok/s` | `114.53 tok/s` | `+1.9%` | **EXACT** (`85903d21e8f0ec62`) |
| `nemochonk` | `ngram_edit` (warm) | `111.38 tok/s` | `111.36 tok/s` | `-0.0%` | **EXACT** (`503e64d02ea4938c`) |
