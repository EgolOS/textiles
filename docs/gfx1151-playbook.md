# `gfx1151` Loom 0.3.0 Kernel & Quantization Playbook

Empirical optimization patterns for Loom 0.3.0 LLM kernels on AMD Strix Halo
(`gfx1151`, Radeon 8060S: 40 CUs, ~215 GB/s unified DRAM, 32 MB MALL,
54.3 TF/s sustained / 58.1 TF/s boost BF16/FP16 WMMA, 108.1 TOPS raw `iu4`).

For reusable kernel modules and packers, see [kernels/README.md](../kernels/README.md)
and [docs/kernel-kit.md](kernel-kit.md). For quantization format specs and
rate-distortion benchmarks, see [formats/README.md](../formats/README.md).

## 1. Occupancy, LDS & Register Rules

- **Prefer 2 WGs/CU (`24–28 KB` LDS, 4 waves/WG = 8 waves/CU) over 1 WG/CU (`40–64 KB` LDS, 8 waves/WG)** on barrier-heavy kernels (MLA attention, MLA absorb, MoE WMMA): two independent workgroups hide workgroup-barrier stalls.
- **Avoid VGPR spilling.** Keeping `Q` in `28 KB` LDS beats holding `Q` in 72 VGPRs when register pressure triggers scratch spills (which can regress multi-second chunks in live Halogen). Check spills offline with `loom-opt` before benchmarking (see [verification-and-release.md](verification-and-release.md)).
- **Respect the `32 MB` MALL ceiling** for hot multi-read intermediates:
  - Emit F16 latent buffers (e.g., `25.2 MB` at `T=8192` vs. `50.3 MB` in F32) so MoE gate/up reads stay MALL-resident and skip `fptrunc`.
  - Write head-major `[H, T, D]` BF16 directly from `attn_q_b` to halve `q_buf` traffic and eliminate intermediate gated buffers in prefill.
- **Gate single-span fast paths on runtime metadata, not host `%S == 1`.** Halogen compiles prefill shapes with `%S = 4` (`rows=4`), so host `%S == 1` is always false; check runtime `hdr[0] == 1` inside kernels.
- **Fuse zero-roundtrip prefill paths:**
  - Emit BF16/F16 directly from prefill GEMMs instead of writing F32 intermediates.
  - Fuse slab packing directly into producers (`hc_reduce_rmsnorm`, `rms_norm`, `swiglu`, `moe_weighted_reduce`), and skip writing unused F32 buffers on sub-layers with no F32 consumer.
  - Fuse post-norm residual updates with the next sub-layer's gates while updated BF16 streams are still in registers to avoid re-reading streams from DRAM.
  - Cache RoPE `cos`/`sin` once per token in LDS (1 WG/token, 256 threads) rather than recomputing per head.
- **Upgrading `prefill_capacity` (e.g., `4096 -> 8192`):** audit all slab views (`view<8x...>` -> `16`), slab loop bounds (`range(%slab_r, 0, 7)` -> `15`), and token caps across `llm.loom`, `prepare.loom`, `control.loom`, and any auxiliary modules — while preserving 12-bit (`4095`) LUT masks and 65,536-entry ring masks.
- **Validate isolated microbenchmark wins live in Halogen.** `T=1` intra-WG Split-K Q4_K (`64 B` LDS, 0 extra launches) and persistent `lm_head` dispatches translate cleanly to live decode gains, whereas `T=2..16` WMMA Split-K (`16 KiB` LDS, 4 barriers/block) can win isolated microbenchmarks yet regress live speculative verify by contending with concurrent `64 KiB`-LDS routed MoE and MALL-warm activations.
- **VQ12/VQ13 down-proj tiling optimum (`40×1024`, `clpr=4`, `64 KiB` LDS, 1 row/thread):** empirically optimal at `171–172 GB/s`; `clpr ∈ {1,2,8,16,32}`, no-LDS global codebooks, `w512`, and `R=2` rows/thread (VGPR spills) all regress.
- **Keep streamed-MoE intermediates device-local.** Never split routed MoE execution across a `host_storage` intermediate buffer (host-coherent GTT round-trips add milliseconds per step). When adding stage tables to `control_state`, audit existing ring/table byte offsets (such as n-gram rings) to prevent silent state corruption.

## 2. Quantization Strategy & Quality Gating

- **Dual-representation weights:** keep pre-tiled `n16` BF16 for prefill (`T >= 17`, up to `46.2 TF/s` = 85% silicon peak) and quantized decode weights (`T <= 16` / compacted verify `T <= 32`) when memory allows.
- **Replacing hot 8-bit/FP8 decode layers:**
  - **LDS12-HT5** (exact 12-bit Viterbi Gaussian codebook in `16 KB` f32 LDS for GEMV/MLA and `8 KB` f16 LDS for WMMA16, shared `su128`/`su64` WHT signs, L2-optimal per-row F32 scales, fused WHT producers) achieves ~28 dB SNR, near-zero `ΔPPL`, and `-37.5%` active traffic vs. FP8.
  - Avoid HT4 on sensitive `kv_b` projections and avoid HT3 (too lossy).
- **Mandatory live quality gate:** force the real GPU decode path and measure `ΔPPL` / `ΔNLL`, Top-1/Top-5 agreement, and top-k KL divergence (median / mean / p95) against the stock reference before shipping any quantization change.
- **Gate draft-only quantization on live `avg_tok/ep` as well as `ms/ep`.** Even with `0.00%` target `ΔPPL` and lower per-step latency, a small acceptance drop (e.g., `-0.03 tok/ep`) can erase net `tok/s`.
- **HIP Viterbi / multi-wave LDS normalization WAR barrier:** when normalizing `curr[h] -= curr[0]` in workgroups with `>32` threads (`kH > 32`), insert `__syncthreads()` after `const float c0 = curr[0];` and before `curr[h] -= c0;` (retaining the trailing barrier). Verify repeated GPU runs bit-for-bit against CPU across multiple normalization boundaries.

## 3. INT4 `iu4` WMMA & `W4-N16K16` (`4.0625 bpw`)

- **Exact Loom `0.3.0` `v_wmma_i32_16x16x16_iu4` syntax (`108.1 TOPS` raw peak = `1.90×` BF16):**
  Bypass `vector.fragment.load` (`AMDGPU/023`) by binding `vector<2xi32>` fragments directly:
  ```mlir
  %s4 = encoding.define #encoding.i4<payload_elements = 16, payload_registers = 2, payload_packing = target_fragment> : encoding<schema>
  %u4 = encoding.define #encoding.u4<payload_elements = 16, payload_registers = 2, payload_packing = target_fragment> : encoding<schema>
  %lhs = vector.fragment<lhs> %xa shape [%c16, %c16] using {schema = %s4 : encoding<schema>} : vector<2xi32>
  %rhs = vector.fragment<rhs> %xb shape [%c16, %c16] using {schema = %s4 : encoding<schema>} : vector<2xi32>
  %acc = vector.mma %lhs, %rhs, %init : vector<2xi32>, vector<2xi32>, vector<8xi32>
  ```
  Lane mapping (verified on silicon): lane `l` holds `row/col = l % 16`, `k = 8*word + nibble` (little-endian nibbles in `vector<2xi32>`); `C: vector<8xi32>` holds `col = l % 16`, `row = (l // 16) + 2*i`.
- **`W4-N16K16` unified layout (`4.0625 bpw`, `-9.7%` vs. `Q4_K`):**
  `W_q: (N//16, K//256, 16_kstep, 16_lane, 2_i32)` + `W_sc: (N//16, K//256, 16_lane) f16` with 5-point MSE clipping (`alpha ∈ {1.0, 0.92, 0.85, 0.78, 0.72}`, `+1.2 dB` free weight SNR). Supports `W4A4` (`76 TOPS`), exact split-4b `W4A8` (`40+ TOPS`), and coalesced 256 B Wave32 decode loads from the same weights. See [formats/w4-n16k16.md](../formats/w4-n16k16.md).
- **Avoid the `11×` `iu4` GEMM cliff:**
  1. Place `(16_kstep, 16_lane, 2_i32)` innermost for `128 B` unit-stride K16 loads across lanes (`64 B` lane-strided layouts are `2.3×` slower).
  2. Unroll the two `K=128` sub-tiles inside each `K=256` group with constant `%c0`/`%c1` LDS slots (dynamic `index.rem %kg, %c2` across epilogue tail branches triggers a `4.85×` VGPR spill cliff).
  3. Pad `ds_read_b64` LDS rows `16 -> 18 xi32` (0 bank conflicts) and accumulate `i32` across all 16 K-steps for a single `G=256` rescale (`57 -> 76 TOPS`).
- **Hybrid `W4A4` + exact split-4b `W4A8` (`16*hi + lo`) on identical `W4-N16K16` weights:**
  - Smooth rotated projections (zero-LDS in-register Sylvester `H_128` WHT): `W4A4 G=256` (`BM=128, BN=64`, 4 waves, `19 KiB` A-only LDS -> `76.2 TOPS`).
  - Sensitive projections (full-attention `wq/wo`, residual `wo`, and `capped_relu2` `w1/w2` where squaring amplifies 4-bit noise): exact split-4b `W4A8` (`hi = ashr(q,4)` `s4` + `lo = q & 15` `u4` for `s8 ∈ [-127..127]`, or `u4+u4` for `u8 ∈ [0..255]`; merge `(ih << 4) + il` in `i32` before one `sitofp + fmaf`, zero overflow for `G=256`). Keep `<= 4` tiles/wave (`BM=64, BN=64` 4-wave or `BM=64, BN=128` 8-wave, `18.4 KiB` LDS) so `f32 + ih + il` stays at `96` accumulator VGPRs with zero spills (`40.3 TOPS`).
- **Preserve K-major sparse-skipping on `capped_relu2` MoE `w2`.** Before converting MoE `w2` to `N`-major `W4-N16K16`, check whether decode exploits activation sparsity (e.g., `ctz32` skipping ~85% of `w2` DRAM reads at `T=1`). Converting `w2` to `N`-major destroys per-channel skipping and multiplies decode DRAM traffic ~5–6×; only dense-input `w1` is safe for `N`-major `W4-N16K16`.

## 4. Speculative Drafting & Verify Patterns

- **6-gram-only n-gram proposer** on a 65,536-token rolling carry ring (drop noisy 4-gram fallback) skips draft-head weights on hits without hurting acceptance.
- **Calibrated draft head gating:** use exact full-vocab softmax `P_cum` thresholds (e.g., `>= 0.80`), pre-verify pruning (`p0` / `emit` thresholds) to avoid triggering large MoE verifies on weak guesses, and lane-aware draft caps (deeper at `p1`, capped at `p2`/`p4`).
- **Compacted dynamic-`nlive` verify:** pack live tokens across active spans into `[0..nlive-1]` so multi-lane verify stays on decode/verify kernels; dispatch per 16-token tile using live token count (`nlive <= 4` -> zero-LDS GEMV + Split-K attention; `nlive >= 5` -> coalesced `f16` WMMA16).
- **Compact mixed prefill+verify logits (`<= S × 8` rows).** Continuous batching can mix prefill (`T >= 32`) and verify spans, but at most `8` tokens per speculative span plus `1` tail token per prefill span need logits. Never allocate `T × vocab × 4 B` in verify stages; compact active rows before `output.weight` and verify with a live concurrent prefill+decode request.
- **Keep `_mt` (`T <= 4`) verify kernels in lockstep with `_dec`/`_wmma` weight layouts.** After any packed-weight layout change, audit and binary-search `d>0` greedy parity against `d=0` (`_mt` kernels are dormant at `d=0` and only run during speculative verification).
- **Prefix-frontier snapshot reads in drafters:** any drafter kernel reading per-row recurrent snapshots before `@*_fork` must select `reader` (`origins[row, 0]`) when `pos0 == frontier` (`origins[row, 3]`) and `writer` (`origins[row, 1]`) otherwise.

## 5. Loom 0.3.0 IR Quirks (`gfx1151`)

- `vector.logisticf` and `vector.divf` do not exist; use `scalar.logisticf<afn>` or `scalar.divf<afn>` (or inline helper calls).
- Float/int conversion ops: use `scalar.extf`/`vector.extf` (widen), `scalar.fptrunc`/`vector.fptrunc` (narrow), `vector.fmaf`, and `vector.sitofp`.
- INT8 WMMA is unsupported by Loom 0.3.0 on `gfx1151`; use BF16/FP16 WMMA or `iu4` WMMA (`v_wmma_i32_16x16x16_iu4`).
- Every `command.concurrent` block must have strictly disjoint write targets and no read/write races. Always benchmark A/B on silicon: overlapping large GEMMs at 8K can thrash L2/MALL and match or trail serial execution.
