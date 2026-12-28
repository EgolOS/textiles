# Plug-and-Play Optimized Kernel Kit (`kernels/`)

Status: **Draft / Phase 1 Foundation**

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
- `python3 tools/sync-kernels.py --init <author/program> <id...>` — create/update `kernels.json`, resolve `requires`, copy `.loom` and license files, and register paths in `model.json` `"libraries"`.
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
- [ ] **2.1 Dense BF16/F16 WMMA `64×128 k32/k64` template** (`kernels/linear/bf16_wmma.loom`, RDNA3 + RDNA4)
  - *Acceptance:* `loom-test --device=amdgpu` bitwise/tolerance parity and `loom-benchmark --measure=dispatch_complete` parity against existing `hy41`/`nemochonk`/`ace`/`moss` BF16 GEMMs; onboard at least 2 models with no live Halogen regression.
- [ ] **2.2 Q4_0 / Q4_K / Q6_K template suite** (`kernels/linear/q4_0.loom`, `kernels/linear/q4_k.loom`)
  - *Acceptance:* Covers `T=1` intra-WG Split-K GEMV, `T=2..4` zero-LDS `_mt`, `T=5..16` WMMA16, and `lm_head` with `@rdna3`/`@rdna4` dispatch; eliminates duplicated `MxK` linear kernels in `nemochonk` and `apertus-1-5-{8b,70b}` with <= 0% throughput regression and 100% Top-1 parity.
- [ ] **2.3 FP8 block & Lattice/Codebook kit (`LDS12-HT5`, `VQ12`, `VQ13/1MAD13`, `WHT64/128`) + `kernels/packers/`**
  - *Acceptance:* Shared packer modules + HIP Viterbi encoder + Loom templates pass CPU/GPU selftest and live Halogen decode quality/speed gates (`ΔPPL`, Top-1/Top-5, KL, tok/s) on `hy41-flash` and `deepseek-v41-flash`.
- [ ] **2.4 Standalone kernel test & microbench harness (`kernels/tests/`)**
  - *Acceptance:* Every `kernels/` module has a reproducible `check.case` + `check.benchmark` test runnable on `frame` via `resource-queue`.

### Phase 3 — LLM Systems & Media Primitives
- [ ] **3.1 mHC4 & Composable Norm/RoPE Epilogue Bricks** (`kernels/norm_rope/`)
  - *Acceptance:* Shared by `hy41-flash` and `deepseek-v41-flash` with zero extra DRAM round-trips.
- [ ] **3.2 Routed MoE Engine** (`kernels/moe/`: route, sort/dedup, cold-SIMT + hot-WMMA W1/W2 dispatch, weighted reduce)
  - *Acceptance:* Shared across `nemochonk`, `hy41-flash`, and `deepseek-v41-flash` with paired `C=1..16` Halogen verification.
- [ ] **3.3 Attention Families** (`kernels/attention/`: GQA Flash/Split-K, MLA+DSA absorb/expand, GDN/WY scan)
  - *Acceptance:* Validated on long-context needle retrieval (16K–32K+) and paired decode/prefill benchmarks.
- [ ] **3.4 Speculative & Cache Runtime Kit** (`kernels/runtime/`: 6-gram ring, dynamic-`nlive` compact verify, compact mixed logits, prefix `recurrent_fork`, Engram `read_indirect`)
  - *Acceptance:* Passes RAM + disk prefix cache restart SHA-256 parity and multi-lane replay tests.
