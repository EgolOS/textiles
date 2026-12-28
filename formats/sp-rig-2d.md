# `SP-RIG-2D` & `SP-RIG-2D-Poly5` — Kronecker $R_2$ Set-Partitioned Lookup-Free $V = 2$ Trellis

> **Variants:** `1.5b` (`1.5625 bpw`), `2.0b` (`2.0625 bpw`), `2.5b` (`2.5625 bpw`), `3.0b` (`3.0625 bpw`)
> **Hardware Footprint:** **0 B LDS**, **0 LUTs**, **0 `scalar.divf`/SFU** (`Poly5` variant), **half the trellis hashes of $V = 1$ trellises**
> **Best Use Case:** Ultra-dense sub-3-bit compression (`1.56–2.56 bpw`), especially routed MoE experts and large models targeting Halogen's 110 GB pool. Achieves **0.502 dB from the Shannon limit at 1.562 bpw** and **beats 4.25-bit `MXFP4` at 2.562 bpw**.

---

## 1. Mathematical Formulation

### Overcoming Birthday-Paradox Branch Clumping via $R_2$ Set Partitioning
In random-hash trellises (`QTIP`, `Proteus`), the $2^{R_{\text{step}}}$ outgoing branches from any trellis state are i.i.d. random draws that frequently clump together, leaving uncovered gaps in $\mathbb{R}^V$.

`SP-RIG-2D` combines **2D vector trellis steps ($V = 2$ weights per hash)** with **deterministic Kronecker $R_2$ low-discrepancy set partitioning** (Roberts 2018, using the Plastic Constant $g \approx 1.324717957244746$, unique real root of $g^3 = g + 1$):

1. Split each $L$-bit state $s$ into branch bits $k = s \mathbin{\&} (2^{R_{\text{step}}} - 1)$ and history bits $h = s \gg R_{\text{step}}$.
2. Hash history $h$ into a 32-bit uniform 2D offset $(d_0, d_1) \in \{0, \dots, 65535\}^2$ via a 2-multiply Weyl/Murmur integer mix:
   ```c
   uint32_t z = (h * 2654435761u + 1013904223u);
   z = (z ^ (z >> 16)) * 2246822519u;
   uint32_t d0 = z & 0xFFFFu;
   uint32_t d1 = z >> 16;
   ```
3. **Exact Integer Fixed-Point `frac()` (Zero `floorf`, Bit-Exact Across Python & Loom):**
   With $\alpha_1 = \operatorname{round}(65536 / g) = 49472$ (`0xC140`) and $\alpha_2 = \operatorname{round}(65536 / g^2) = 37345$ (`0x91E1`):
   $$u_{0,\text{int}} = (d_0 + 49472\, k) \mathbin{\&} \text{0xFFFF}, \qquad u_{1,\text{int}} = (d_1 + 37345\, k) \mathbin{\&} \text{0xFFFF}$$
   This guarantees that for *every* history state $h$, the $2^{R_{\text{step}}}$ outgoing 2D points $(u_0, u_1)$ uniformly tile $[0, 1)^2$ with provably minimal discrepancy!
4. Map $u_{\text{int}} \in [0, 65535]$ to $u \in [-0.9985, +0.9985]$ in 1 FMA:
   $$u = u_{\text{int}} \cdot 3.0472268 \times 10^{-5} - 0.9985$$
5. **Inverse-Gaussian CDF Mapping ($\Phi^{-1}((u+1)/2)$):**
   - **Variant A — `SP-RIG-2D-Poly5` (RECOMMENDED for Loom / `gfx1151`, Zero `divf` / Zero SFU!):**
     $$w(u) = u \cdot \bigl(1.45422722 + u^2 \cdot (-1.03964271 + 2.00077774\, u^2)\bigr)$$
     Pure 3-FMA dual-issue FP32 pipe; **47% faster warm compute** than `Rat2` on `gfx1151`.
   - **Variant B — `SP-RIG-2D-Rat2` (Highest theoretical SNR, 1 `divf`):**
     $$w(u) = u \cdot \frac{1.31645 - 0.99392\, u^2}{1.0 - 0.88653\, u^2}$$
     Matches $\Phi^{-1}$ to `RMSE = 0.02144` (vs `0.05704` for `Poly5`), gaining ~0.1 dB in RTN at 2.0 bpw, but IEEE `scalar.divf` bottlenecks `gfx1151` decode unless lowered to 1-cycle `v_rcp_f32`.

---

## 2. Native Fractional Bitrates & Coalesced Layouts ($V = 2$, `L = 12`)

Because every trellis step emits **2 weights**, shifting $R_{\text{step}} \in \{3, 4, 5, 6\}$ bits per step yields clean half-bit rates with **1 `E4M3FN` scale per 128 weights (`+0.0625 bpw` when `K % 128 == 0`)**:

*(Row-local alignment note: per-row `E4M3FN` scaling requires `ceil(K / 128)` complete scale bytes per row, so when `K` is not a multiple of `128` — e.g. a salient-channel bulk partition with `K % 128 == 64` — physical row-local storage incurs `8 * ceil(K / 128)` scale bits per row plus any tile padding required by fixed-128 kernels. Align row-local partitions to multiples of `128` to avoid partial scale groups; see [hybrid-recipes.md](hybrid-recipes.md).)*

| Variant | $R_{\text{step}}$ | Payload BPW | **Total BPW** | Word Packing | Shifts per Block |
|---|---:|---:|---:|---|---|
| **`1.5b`** | 3 | 1.50 | **1.5625** | `3 × i32` = 32 steps = 64 weights (SoA `[M, n_iter, 3, 32]`) | Constant `21, 18, 15, 12, 9, 6, 3, 0` |
| **`2.0b`** | 4 | 2.00 | **2.0625** | **`1 × i32` = 8 steps = 16 weights** (zero `alignbit`!) | Constant `28, 24, 20, 16, 12, 8, 4, 0` |
| **`2.5b`** | 5 | 2.50 | **2.5625** | `5 × i32` = 32 steps = 64 weights (SoA `[M, n_iter, 5, 32]`) | Constant 5-bit stride |
| **`3.0b`** | 6 | 3.00 | **3.0625** | `3 × i32` = 16 steps = 32 weights (`L = 13` recommended) | Constant 6-bit stride |

Look how clean **`2.0b`** is for **`T = 16` FP16 WMMA16**: **1 `i32` word decodes into EXACTLY 16 weights = one full `16 × 16 × 16` WMMA K-tile** with only 8 hashes and constant 4-bit shifts!

---

## 3. Verified Loom 0.3.0 IR Decode Helper (`@q_sp_rig_poly5_dot2_r4`)

```mlir
// NOVEL SP-RIG-2D-Poly5 (R_step=4 -> 2.0 bpw, ZERO LUT, ZERO LDS, ZERO divf/SFU!)
func.def inline @q_sp_rig_poly5_dot2_r4(%s: i32, %x0: f32, %x1: f32, %acc: f32) -> (f32) {
  %m15 = scalar.constant 15 : i32
  %c4 = scalar.constant 4 : i32
  %k = scalar.andi %s, %m15 : i32
  %h = scalar.shrui %s, %c4 : i32
  %mA = scalar.constant -1640531535 : i32   // 0x9E3779B1
  %mB = scalar.constant 1013904223 : i32
  %mC = scalar.constant -2048144777 : i32   // 0x85EBCA77
  %c16 = scalar.constant 16 : i32
  %z0 = scalar.muli %h, %mA : i32
  %z1 = scalar.addi %z0, %mB : i32
  %z1s = scalar.shrui %z1, %c16 : i32
  %z2 = scalar.xori %z1, %z1s : i32
  %z = scalar.muli %z2, %mC : i32

  %m65535 = scalar.constant 65535 : i32
  %d0 = scalar.andi %z, %m65535 : i32
  %d1 = scalar.shrui %z, %c16 : i32
  %ka1_c = scalar.constant 49472 : i32      // round(65536 / g)
  %ka2_c = scalar.constant 37345 : i32      // round(65536 / g^2)
  %ka1 = scalar.muli %k, %ka1_c : i32
  %ka2 = scalar.muli %k, %ka2_c : i32
  %u0i_r = scalar.addi %d0, %ka1 : i32
  %u1i_r = scalar.addi %d1, %ka2 : i32
  %u0i = scalar.andi %u0i_r, %m65535 : i32  // exact fixed-point frac()!
  %u1i = scalar.andi %u1i_r, %m65535 : i32

  %sc = scalar.constant 0.000030472268 : f32
  %of = scalar.constant -0.9985 : f32
  %u0f = scalar.uitofp %u0i : i32 to f32
  %u1f = scalar.uitofp %u1i : i32 to f32
  %u0 = scalar.fmaf %u0f, %sc, %of : f32
  %u1 = scalar.fmaf %u1f, %sc, %of : f32

  %c0 = scalar.constant 1.45422722 : f32
  %c1 = scalar.constant -1.03964271 : f32
  %c2 = scalar.constant 2.00077774 : f32
  %u0_2 = scalar.mulf %u0, %u0 : f32
  %p0a = scalar.fmaf %c2, %u0_2, %c1 : f32
  %p0b = scalar.fmaf %p0a, %u0_2, %c0 : f32
  %w0 = scalar.mulf %u0, %p0b : f32
  %u1_2 = scalar.mulf %u1, %u1 : f32
  %p1a = scalar.fmaf %c2, %u1_2, %c1 : f32
  %p1b = scalar.fmaf %p1a, %u1_2, %c0 : f32
  %w1 = scalar.mulf %u1, %p1b : f32

  %a0 = scalar.fmaf %w0, %x0, %acc : f32
  %a1 = scalar.fmaf %w1, %x1, %a0 : f32
  func.return %a1 : f32
}
```

---

## 4. Empirical Results (`Qwen3-0.6B` & `gfx1151`)

- **Gaussian Rate-Distortion (`L = 13`):**
  - `1.562 bpw`: **`8.905 dB`** (**`0.502 dB` from Shannon!**)
  - `2.062 bpw`: **`11.742 dB`** (`0.675 dB` from Shannon; at `L = 12` beats `QTIP-1MAD 2b` `11.608` vs `11.574 dB` while encoding 1.7× faster!)
  - `2.562 bpw`: **`14.527 dB`** (`0.900 dB` from Shannon)
- **Real LLM Quality (`Qwen/Qwen3-0.6B`, all 196 layers, Block-GPTQ + `Smooth+WHT`):**
  - **`2.562 bpw` (`Poly5`):** **`PPL = 32.730` (`+24.69%`), `Top-1 = 72.85%`, `KL med = 0.1604`** — **beats 4.25-bit `MXFP4` (`35.241`, `71.99%`, `KL 0.1746`) and matches 4.50-bit `Q4_0`'s median KL (`0.1607`) at 43% smaller size!**
  - **`2.062 bpw` (`Poly5`):** **`PPL = 40.864` (`+55.68%`), `Top-1 = 62.74%`, `Top-5 = 88.69%`** — beats `Q3_0` (`3.50 bpw`, `PPL = 98.151`, `Top-1 = 44.21%`) by `2.4×` lower PPL at 41% smaller size. Under RTN (`Smooth+WHT`), `SP-RIG-2D 2.0b` beat `QTIP-1MAD 2b` by **-73.7 ΔPPL points** (`70.01` vs `89.36`).
  - **Encoding speed:** `8.2s` (RTN) / `13.0s` (Block-GPTQ) for all 440M weights on `gfx1151` (`1.7×` faster than `V = 1` Viterbi).
- **Live `gfx1151` Loom 0.3.0 Latency (`M = 8192 × K = 8192`, `w128`):**
  - `T = 1` GEMV `2.0b` (`Poly5`): **`324.2 us`** cold / **`234.9 us`** warm (`1.35×` vs `Q4_0`, `2.72×` vs `BF16`).
  - `T = 1` GEMV `1.5b` (`Poly5`): **`279.6 us`** cold (`1.56×` vs `Q4_0`, `3.16×` vs `BF16`).
  - `T = 16` WMMA16 `2.0b` (`Poly5`): **`730.3 us`** cold (**`3.19×` faster than `Q4_0`**, **`2.22×` faster than `BF16`**!).

---

## 5. MoE Extensions: Self-Synthesizing `SP-RIG-LDS 1.25b-V4` & `1.50b-V4` (`32 KiB` F16 LDS, `0 B` Stored Codebook)

For ultra-large routed MoE layers (such as DeepSeek-V4.1-Flash-1214's `40 × 384` experts, `543.6B` params), pure-ALU trellis decode becomes VALU-bound on small active expert slices (`pairs = 6`). **`SP-RIG-LDS 1.25b-V4` (`R_step = 5`)** and **`SP-RIG-LDS 1.50b-V4` (`R_step = 6`)** solve this cleanly with **zero stored codebook overhead**:

- **Formats (`V = 4`, `L = 12` = 4,096 states, `32` steps = `128` weights per zero-init Viterbi chunk):**
  - **`SP-RIG-LDS 1.25b-V4` (`1.255 bpw` row-scaled):** `R_step = 5` (`5 × u32` / 128 wts). In Phase 1's offline audit, 4D Kronecker $\phi_4$ multipliers `(56143, 48096, 41203, 35297)` + `Poly5` + rate-distortion scaling measured **`6.98 dB`** real DeepSeek MoE SNR (`85.28 GB` for all 40L, `-19.61 GB` vs stock). Note that the Phase 2/3 live Halogen `1.25b-V4` builds used duplicated 2D multipliers `(49472, 37345, 49472, 37345)` in both the packer and `@ng_sprig125_synth_row` (`6.61 dB`).
  - **`SP-RIG-LDS 1.50b-V4` (`1.505 bpw` row-scaled):** `R_step = 6` (`6 × u32` / 128 wts), exact same `32 KiB` `[4096, 4]` F16 LDS prologue synthesis and 64-bit LDS loads using 4D $\phi_4$ multipliers `(56143, 48096, 41203, 35297)`, **`8.19 dB`** real DeepSeek MoE SNR (`8.29 dB` Gaussian — **`+1.49–2.09 dB` higher than stock `VQ13-INT8` while smaller**!).
- **Unified 64B-Coalesced Layout `[n_exp, R/16, K/128, nw, 16]`:** One single tensor layout achieves 100% coalesced 64B wave loads across **all 3 Loom execution regimes**: `dec_p80` (`T=1`), `mt_p80` (`T=2..16` DSpark verify with 2-token paired inner loop), and `wmma` (`T=32..2048` FP16 prefill at `2 WGs/CU`).
- **On-the-Fly Prologue Synthesis:** Each 512-thread (`8`-wave) workgroup synthesizes the exact `4096 × 4` `f16` table (**`32 KiB` LDS**, half of `VQ13-INT8`/`VQ12`'s `64 KiB`!) in **`<0.5 us`** (`8` states/thread + 1 `barrier`), sustaining **2 WGs/CU (`p80`)** vs `VQ12`/`VQ13`'s `1 WG/CU` (`p40`).
- **Verified Live `DeepSeek-V4.1-Flash-1214` Silicon & Halogen Results (see [DEEPSEEK_V41_STUDY.md](DEEPSEEK_V41_STUDY.md)):**
  - **Cold-DRAM Silicon Speed (`ring = 3`):**
    - `T=1`: `1.25b-V4` `gate+up` `168.6 us` (`152.2 us` SoA), `down` **`55.9 us`** (`-22.4%` vs `VQ13`, `-7.4%` vs `VQ12`); `1.50b-V4` `down` **`61.9 us`** (`-14.1%` vs `VQ13`).
    - `T=6` DSpark Verify: `1.25b-V4` `gu` **`592.0 us`** (`-19.5%` vs `VQ13`, `-12.5%` vs `VQ12`), `dn` **`357.9 us`** (`-5.9%` vs `VQ12`); `1.50b-V4` also beats `VQ13` (`707.4 us` `gu`) and `VQ12` (`375.3 us` `dn`).
    - `T=64` Prefill WMMA: `down` **`805.9 us` (`1.25b`) / `797.2 us` (`1.50b`)** (`-15.1%` / `-16.0%` faster than `VQ12` `949.0 us`!).
  - **Full 40-Layer 100%-RAM-Resident Build (`halogen-flash-server:0.25.0`, `L0–13 1.50b-V4` + `L14–39 1.25b-V4`, `~99.1 GB` total, zero NVMe streaming):** Runs inside stock Halogen `0.25.0`'s `110 GB` pool, achieving **`28.96 tok/s` `d=0`** (`+3.2%` vs `stock_0250` `28.06 tok/s`), `26.15 tok/s` `d=5`, and `611.0 tok/s` `d=0` 1K prefill. Proposed next steps to close the remaining RTN `ΔPPL` gap vs `Baekpica`'s Hessian-calibrated `VQ13/VQ12` checkpoint are: (1) updating `1.25b-V4` to the 4D $\phi_4$ multipliers (which requires updating the 4 integer constants `%ca0..%ca3` in `@ng_sprig125_synth_row` in lockstep with re-packing), and (2) adding rate-distortion scaling plus offline activation-aware (imatrix/Hessian) Viterbi weighting (packer-only, zero runtime decoder changes).
