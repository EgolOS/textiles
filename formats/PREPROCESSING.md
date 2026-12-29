# Preprocessing, Calibration, and `gfx1151` Loom 0.3.0 Architecture Guide

Every novel quantization format in this repository relies on **shared preprocessing & calibration transforms** that require **zero extra weight bits** and **virtually zero runtime overhead** in Loom 0.3.0, plus a set of **empirically validated `gfx1151` (RDNA 3.5) kernel engineering rules**.

---

## 1. RMSNorm-Fused Curvature Equalization (`Smooth`) + Block-WHT (`B = 64`)

### Why Blind Block-WHT Fails on Real LLMs
A randomized-sign Block Walsh-Hadamard Transform ($H_B$, $B = 64$) is orthogonal ($H_B^T H_B = I$) and spreads weight outliers uniformly across each 64-element block, making weights approximately i.i.d. Gaussian.

**However, applying WHT without activation equalization hurts real LLM accuracy:**
- Real transformer activations contain outlier input channels whose RMS $h_j = \sqrt{\mathbb{E}[x_j^2]}$ is $10\times$–$100\times$ larger than typical channels.
- Without equalization, rotating $W$ mixes high-importance and low-importance channels into the same block, smearing quantization noise from small-weight/huge-activation channels across all 64 coordinates.
- Empirically on `Qwen/Qwen3-0.6B`: blind `WHT + 2-bit trellis` collapsed (`PPL = 2391.4` for `QTIP-1MAD 2b` and `3463.0` for `SP-RIG-2D 2.0b`), and `WHT + E8-Warp-3` without equalization degraded to `+127.04% ΔPPL`.

### The Zero-Cost Fix: Curvature Equalization ($\gamma = 0.5$)
Using a small calibration set (e.g., 24–32 sequences $\times$ 512 tokens), compute per-input-channel RMS:
$$h_j = \sqrt{\mathbb{E}[x_j^2]}, \qquad e_j = \operatorname{clip}\!\left(\left(\frac{h_j}{\bar{h}}\right)^{\gamma},\; 0.1,\; 10.0\right), \quad \gamma = 0.5$$

Transform the weight matrix offline and absorb $e_j^{-1}$ into the preceding RMSNorm weight (or activation `prep` kernel):
$$W_{\text{rot}} = \bigl(W \cdot \operatorname{diag}(e)\bigr) \cdot \operatorname{diag}(s) \cdot H_{64}, \qquad x_{\text{rot}} = H_{64} \cdot \operatorname{diag}(s) \cdot \operatorname{diag}(e)^{-1} x$$
where $s \in \{-1, +1\}^{K}$ is a deterministic per-layer sign vector. Because $W_{\text{rot}} x_{\text{rot}} = W x$ identically:
- **Extra bits:** `0.000 bpw`.
- **Runtime cost on `gfx1151`:** $e_j^{-1}$ fuses directly into the RMSNorm scale or sign vector (`signs_eff[j] = s[j] / e[j]`), and our verified Loom 0.3.0 `wht64_prep` kernel executes an entire `K = 8192` vector in **`1.21 us`** (`256 B` LDS, amortized across `Q/K/V` or `Gate/Up`).

### Measured Impact of `Smooth+WHT` (RTN, `Qwen/Qwen3-0.6B`)
| Format | Without `Smooth` (`ΔPPL%`) | With `Smooth+WHT` (`ΔPPL%`) | Reduction |
|---|---:|---:|---:|
| `MXFP4` (4.25 bpw) | `+34.26%` (raw) | **`+14.16%`** | **-59% ΔPPL** |
| `E8-Warp-4` (4.125 bpw) | `+13.55%` | **`+8.00%`** | **-41% ΔPPL** |
| `E8-Warp-3` (3.125 bpw) | `+127.04%` | **`+40.55%`** | **-68% ΔPPL** |
| `QTIP-1MAD 3b` (3.06 bpw) | `+57.72%` | **`+25.52%`** | **-56% ΔPPL** |
| `SP-RIG-2D 2.0b` (2.06 bpw) | `+13093.01%` (collapse) | **`+166.71%`** | **49.5× lower PPL** |

---

## 2. Exact Block-GPTQ in the `Smooth+WHT` Basis

To further eliminate quantization error without altering any Loom decode kernel or adding a single bit, we apply **exact Block-GPTQ (Cholesky Hessian error compensation)** directly inside the rotated `Smooth+WHT` basis.

### Mathematical Derivation
1. Collect the exact calibration input Hessian $H = \frac{1}{N} X^T X \in \mathbb{R}^{K \times K}$ (shared across `q/k/v` and `gate/up` projections).
2. Transform $H$ into the exact `Smooth+WHT` basis $Q = \operatorname{diag}(s) H_{64}$:
   $$H_{\text{rot}} = Q^T \operatorname{diag}(e)^{-1} H \operatorname{diag}(e)^{-1} Q$$
3. Symmetrize and add 1% relative diagonal damping:
   $$H_{\text{rot}} \leftarrow \tfrac{1}{2}(H_{\text{rot}} + H_{\text{rot}}^T) + 0.01 \cdot \overline{\operatorname{diag}(H_{\text{rot}})} \cdot I$$
4. Compute the **upper-triangular Cholesky factor** $U$ of $H_{\text{rot}}^{-1}$ satisfying $U^T U = H_{\text{rot}}^{-1}$:
   ```python
   L_h = torch.linalg.cholesky(H_rot)
   H_inv = torch.cholesky_inverse(L_h)
   U = torch.linalg.cholesky(0.5 * (H_inv + H_inv.T), upper=True)
   ```
5. Iterate across column blocks $b = [c_0 : c_1]$ of size `block_sz` (`64` for `E8-Warp`, `128` for trellises):
   - Quantize current block: $\hat{W}_b = \mathcal{Q}(W_b)$
   - Compute residual error: $E_b = W_b - \hat{W}_b$
   - Propagate exact Schur-complement compensation to all remaining columns $r = [c_1 : K]$:
     $$W_r \leftarrow W_r - E_b \cdot \bigl(U_{bb}^{-1} U_{br}\bigr)$$
     implemented via `torch.linalg.solve_triangular(U[c0:c1, c0:c1], U[c0:c1, c1:], upper=True)`.

### Measured Impact of Block-GPTQ (`Qwen/Qwen3-0.6B`, Zero Runtime Cost)
| Format | RTN (`Smooth+WHT`) | **Block-GPTQ (`Smooth+WHT`)** | Relative ΔPPL Cut |
|---|---:|---:|---:|
| `E8-Warp-4` (4.125 bpw) | `+8.00%` (KL `0.0467`) | **`+4.41%` (KL `0.0274`)** | **-45%** |
| `1MAD-Warp 3b` (3.06 bpw) | `+20.63%` (KL `0.1255`) | **`+9.38%` (KL `0.0773`)** | **-55%** |
| `E8-Warp-3` (3.125 bpw) | `+40.55%` (KL `0.2195`) | **`+14.34%` (KL `0.1066`)** | **-65%** |
| `SP-RIG-Poly5 2.5b` (2.56 bpw) | `+77.94%` (KL `0.3497`) | **`+24.69%` (KL `0.1604`)** | **-68%** |
| `SP-RIG-Poly5 2.0b` (2.06 bpw) | `+198.67%` (KL `0.8230`) | **`+55.68%` (KL `0.3488`)** | **-72%** |

---

## 2.5 Diagonal-Hessian-Weighted Viterbi (`HV-Viterbi`)

Standard trellis Viterbi minimizes unweighted Euclidean weight distortion $\sum_j (w_j - \hat{w}_j)^2$. Even after `Smooth+WHT`, residual per-channel curvature $\operatorname{diag}(H_{\text{rot}})_j$ varies across columns — and in **raw (unrotated) deployments** (e.g., skipping `wht64_prep` on sparse MoE experts), activation variances $\mathbb{E}[x_j^2]$ span $50\times$–$100\times$.

### Zero-Runtime-Cost Weighted Emission Metric
Inside the fused HIP Viterbi kernel (`viterbi_hv_hip.cpp`), replace each step's emission cost with the diagonal-Hessian-weighted objective:
$$\mathcal{L}_{\text{HV}}(t, s) = \sum_{j=0}^{V-1} d_{tV + j} \cdot \bigl(w_{tV + j} - \hat{w}(s, j)\bigr)^2, \qquad d_j = \operatorname{clip}\!\left(\frac{\operatorname{diag}(H_{\text{rot}})_j}{\overline{\operatorname{diag}(H_{\text{rot}})}},\; d_{\min},\; d_{\max}\right)$$
- **With `Smooth+WHT` + `Block-GPTQ`:** use mild clamping $[d_{\min}, d_{\max}] = [0.25, 4.0]$ so Viterbi prioritizes high-curvature residual columns while preserving Block-GPTQ stability.
- **Without `Smooth+WHT` (Raw imatrix mode):** pass raw calibration channel energy $d_j = \mathbb{E}[x_j^2] / \overline{\mathbb{E}[x^2]}$ directly to allocate trellis precision to salient channels.
- **Runtime cost:** **`0.000 bpw`**, **`0` decoder changes** (the stored trellis bitstream is identical).

### Measured Impact of `HV-Viterbi` (`Qwen/Qwen3-0.6B` & 551B `DeepSeek-V4.1`)

| Regime / Format (`L = 12`) | Unweighted Viterbi | **`HV-Viterbi` (Same Bitstream!)** | Improvement |
|---|---:|---:|---:|
| **`SW+GPTQ` `DualPerm 4.06b`** (`Qwen3-0.6B`) | `26.743` (`+1.88%`) | **`26.432` (`+0.70% ΔPPL`!)** | **-63% ΔPPL** |
| **`SW+GPTQ` `DualPerm 3.06b`** (`Qwen3-0.6B`) | `28.756` (`+9.55%`) | **`28.199` (`+7.43% ΔPPL`)** | **-22% ΔPPL** |
| `SW+RTN` `DualPerm 3.06b` (`Qwen3-0.6B`) | `33.188` (`+26.44%`) | **`31.650` (`+20.58%`)** | **-22% ΔPPL** |
| `SW+RTN` `DualPerm 2.06b` (`Qwen3-0.6B`) | `81.429` (`+210.2%`) | **`65.531` (`+149.7%`)** | **-29% ΔPPL** |
| Raw (no Smooth/WHT) `DualPerm 3.06b` | `83.161` | **`47.504`** | **1.75× lower PPL** |
| Raw (no Smooth/WHT) `DualPerm 2.06b` | `44,687.1` (collapse) | **`126.58`** | **353× lower PPL** |
| Raw (no Smooth/WHT) `SP-Perm 1.56b` | `5,280,088` (collapse) | **`3,716.2`** | **1,421× lower PPL** |
| **551B `DeepSeek-V4.1` MoE Experts** (`1.31–4.06b`) | `7.19–22.76 dB` out-SNR | **`9.67–25.14 dB` out-SNR** | **`+2.36` to `+2.73 dB`** |

---

## 3. Shared `E4M3FN` Micro-Block Scaling

All novel formats replace 16-bit `FP16` scales (`Q4_0`) and coarse power-of-2 `E8M0` scales (`MXFP4`, which waste ~0.5 bits / 3 dB of dynamic range per block) with **positive 8-bit `E4M3FN` micro-block scales** (per 64 weights for lattice/scalar = `+0.125 bpw`, or per 128 weights for trellises = `+0.0625 bpw`), paired with one FP32 tensor-level scale $g = \overline{\sigma}$ folded into the activation/output scale so all block scales cluster around `1.0` in E4M3's peak-precision normal range.

### Verified Loom 0.3.0 Positive `E4M3FN` Scale Decoder (`@q_e4m3_pos_to_f32`)
```mlir
// Positive E4M3FN byte (0..126 in i32) -> f32 positive scale (zero LUT, zero branch).
func.def inline @q_e4m3_pos_to_f32(%q: i32) -> (f32) {
  %m127 = scalar.constant 127 : i32
  %c3 = scalar.constant 3 : i32
  %m7 = scalar.constant 7 : i32
  %c0 = scalar.constant 0 : i32
  %a = scalar.andi %q, %m127 : i32
  %e = scalar.shrui %a, %c3 : i32
  %m = scalar.andi %a, %m7 : i32
  %is_sub = scalar.cmpi eq, %e, %c0 : i32
  %mf = scalar.uitofp %m : i32 to f32
  %p_m9 = scalar.constant 0.001953125 : f32
  %sub_v = scalar.mulf %mf, %p_m9 : f32
  %c120 = scalar.constant 120 : i32
  %c23 = scalar.constant 23 : i32
  %c20 = scalar.constant 20 : i32
  %fexp = scalar.addi %e, %c120 : i32
  %fexp_sh = scalar.shli %fexp, %c23 : i32
  %fmant_sh = scalar.shli %m, %c20 : i32
  %norm_bits = scalar.ori %fexp_sh, %fmant_sh : i32
  %norm_v = scalar.bitcast %norm_bits : i32 to f32
  %res = scf.select %is_sub, %sub_v, %norm_v : f32
  func.return %res : f32
}
```

---

## 4. `wht64_prep` Loom 0.3.0 Kernel (`1.21 us` for `K = 8192`)

Uses 1 wave32 per 64 elements with `256 B` LDS (`buffer.alloca<workgroup> align(16)`), fusing sign multiplication (and optional `1 / eq` curvature scaling) directly into the first butterfly stage:

```mlir
kernel.def export("wht64_prep") @wht64_prep() {
  %gx = index.constant 128 : index   // K / 64 = 8192 / 64
  %c32 = index.constant 32 : index
  %c1 = index.constant 1 : index
  kernel.launch.config workgroups(%gx, %c1, %c1) workgroup_size(%c32, %c1, %c1) : index
} launch(%x: buffer, %signs: buffer, %out: buffer) {
  %o0 = index.constant 0 : offset
  %wg = kernel.workgroup.id<x> : index
  %lane = kernel.workitem.id<x> : index
  %c2 = index.constant 2 : index
  %c1 = index.constant 1 : index
  %i0 = index.mul %lane, %c2 : index
  %i1 = index.add %i0, %c1 : index
  %xv = buffer.view %x[%o0] : buffer -> view<128x64xf32>
  %sv = buffer.view %signs[%o0] : buffer -> view<128x64xf32>
  %ov = buffer.view %out[%o0] : buffer -> view<128x64xf32>
  %lds_bytes = index.constant 256 : offset
  %lds = buffer.alloca<workgroup> align(16) %lds_bytes : buffer
  %lv = buffer.view %lds[%o0] : buffer -> view<64xf32>
  // Load x * effective_sign (fused Smooth 1/eq * random ±1 sign) & Stage 1 (stride 1)
  %a0 = view.load %xv[%wg, %i0] : view<128x64xf32> -> f32
  %a1 = view.load %xv[%wg, %i1] : view<128x64xf32> -> f32
  %s0 = view.load %sv[%wg, %i0] : view<128x64xf32> -> f32
  %s1 = view.load %sv[%wg, %i1] : view<128x64xf32> -> f32
  %v0 = scalar.mulf %a0, %s0 : f32
  %v1 = scalar.mulf %a1, %s1 : f32
  %p0 = scalar.addf %v0, %v1 : f32
  %p1 = scalar.subf %v0, %v1 : f32
  view.store %p0, %lv[%i0] : f32, view<64xf32>
  view.store %p1, %lv[%i1] : f32, view<64xf32>
  kernel.barrier<workgroup> scope(workgroup) ordering(acq_rel)
  // Repeat butterfly stages for strides st in {2, 4, 8, 16, 32} with workgroup barriers,
  // then scale by 1/sqrt(64) = 0.125 and store to %ov.
  ...
}
```
Verified bit-exact on `gfx1151` via `loom-test` (`max_abs = 0.00e+00`) and benchmarked at **`1.21 us`** (`batch-size=64`).

---

## 5. `gfx1151` Loom 0.3.0 Kernel Engineering Rules (Empirically Proven)

1. **Use `workgroup_size = 128` (4 waves/WG, 2 rows/wave = 8 rows/WG):** Beats `workgroup_size = 32` (1 wave/WG, 4 rows/wave) by **18–40%** across every tested format by bypassing RDNA 3.5's 16 WGs/CU scheduler limit and halving per-lane VGPR pressure.
2. **Pack multi-word lane payloads in SoA (`[M, n_iter, word_idx, 32]`), NOT AoS (`[M, n_iter, 32, word_idx]`):**
   In SoA layout, all 32 lanes in a wave load a single contiguous 128-byte cache line per `view.load`, avoiding 512-byte strided transactions. Empirically, SoA `E8-Warp-3` hit **`137.4 GB/s`** vs AoS `E8-Warp-4` at `98.8 GB/s` and AoS `Q4_0` at `86.6 GB/s`.
3. **Eliminate IEEE `scalar.divf` inside inner dequant loops:**
   `scalar.divf` compiles to multi-cycle full-precision division (~16 cycles) and makes sub-3-bit decoders compute-bound (`441.4 us` warm for rational `SP-RIG-2D`). Replacing it with a 3-FMA odd polynomial (`Poly5`) cuts warm compute latency by **47%** (`234.9 us`).
4. **Wrap `vector.mma` initializers in `vector.fragment<init>`:**
   For `T = 16` FP16 WMMA16 (`16×16×16`), always initialize the accumulator with:
   ```mlir
   %seed = vector.splatf 0.0 : vector<8xf32>
   %z8 = vector.fragment<init> %seed shape [%c16, %c16] : vector<8xf32>
   ```
   and map outputs via `t_row = 2 * v + (lane / 16)`, `out_n = tile_n + (lane % 16)` for `v in 0..7`.
5. **Fused HIP Viterbi Encoder Rule (`viterbi_hip.cpp` / `viterbi_hv_hip.cpp`):**
   Keep `L = 12` (`n_states = 4096`) in **20 KiB LDS** (`2 WGs/CU` on `gfx1151`) and insert an explicit `__syncthreads()` WAR barrier between `const float c0 = cost[0];` and `cost[s] -= c0;`. Encodes all 440M parameters of `Qwen3-0.6B` in **8–19.5 seconds** with **100.00% bit-exact state match** vs. reference PyTorch.
6. **RDNA 3.5 `v_mul_lo_u32` Quarter-Rate Bottleneck → Zero-Disk `SelfSynth-LDS` (`8–32 KiB`):**
   On `gfx1151`, 32-bit integer multiply (`v_mul_lo_u32`) executes at **1/4th VALU rate** (`6.75 TOPS` vs `54 TF/s` packed FP16), causing zero-LDS hashed trellises (`DualPerm-HiB 4.06b`) to stall at `501.9 us` `T=1` (`468.2 us` warm) and `985.2 us` `T=16`. Synthesizing the deterministic `L = 12` (`4096`-entry) FP16 codebook once at workgroup entry (`buffer.alloca<workgroup>`, `8–32 KiB` LDS, **`0 B` stored on disk**, `2–4 WGs/CU`) eliminates all inner-loop multiplies and delivers **`3.3×–4.6×` faster silicon execution** (`266.2 us` `T=1` / `277.8 us` `T=16` at `4.06b`; `181.6 us` / `258.7 us` at `3.06b`; `160.6 us` / `158.4 us` at `2.06b`; `76.9 us` / `148.5 us` at `1.31b`).
7. **Coalesced `T = 16` FP16 WMMA16 Layout (`[M/16, k_blk, word, 16]`) + Unscaled Inner Accumulation:**
   The legacy `[M, k_blk, word]` layout forced 2048-byte strides between adjacent lanes in `vector.mma`. Repacking weights so the 16 `N`-tile rows sit in the innermost dimension (`[M/16, k_blk, word, 16]`, 64-byte coalesced per half-wave) and applying micro-block scales at the `k = 128` boundary rather than inside every `k = 16` step accelerated coalesced `BF16` WMMA16 `2.13×` (`1618.6 → 759.3 us`, `176.8 GB/s`) and unlocked **`7.73–14.46 TF/s`** across `PermNF4`, `BitForge-FP4`, and `SelfSynth-LDS` (`2.73×–5.11×` faster than coalesced `BF16`, `8.4×–15.7×` faster than `Q4_0`).
8. **`2 rows/wave` (`1024 WGs`) vs. `4 rows/wave` (`512 WGs`) Occupancy Crossover:**
   At `M = 8192 × K = 8192` (`workgroup_size = 128`), `2 rows/wave` beats `4 rows/wave` by **20–39%** on cold DRAM for `2.06–4.125 bpw` GEMV (`SelfSynth 4.06b`: `266.2` vs `400.3 us`; `3.06b`: `181.6` vs `228.6 us`; `PermNF4`: `328.4` vs `456.3 us`) due to lower VGPR pressure and 2× higher workgroup count. At ultra-low bitrates (`1.31–1.56 bpw`), where each row consumes very few words and VGPR usage is minimal, `4 rows/wave` wins (`SelfSynth 1.56b`: `117.0` vs `134.8 us`; `SelfSynth-V4 1.31b`: **`76.9 us`** / `143.3 GB/s`).
9. **Retain `g = 128` `E4M3FN` Micro-Scales Under Block-GPTQ:**
   Even on `Smooth+WHT`-rotated weights, coarsening scales from `g = 128` (`+0.0625 bpw`) to `per-blk512` (`+0.0156 bpw`) degrades `Qwen3-0.6B` `DualPerm 4.0b` `ΔPPL` from **`+1.79%`** (`26.719`) to **`+6.33%`** (`27.910`), because Block-GPTQ error propagation amplifies local variance swings across column blocks.
