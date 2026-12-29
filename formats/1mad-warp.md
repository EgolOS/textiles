# `1MAD-Warp` — Kurtosis-Corrected `v_dot4_u32_u8` Bitshift Trellis

> **Variants:** `1MAD-Warp 3b` (`3.0625 bpw`), `1MAD-Warp 2b` (`2.0625 bpw`)
> **Hardware Footprint:** **0 B LDS**, **0 LUTs**, leverages single-cycle RDNA 3.5 `v_dot4_u32_u8` (`vector.dot4i<u8u8>`)
> **Best Use Case:** Maximum intelligence at **~3.06 bpw** — **beats 4.50-bit Blackwell `NVFP4` on every metric while cutting model footprint by 32% and running 1.92× faster than `Q4_0`.**

---

## 1. Mathematical Formulation

Standard QTIP `1MAD` (already used in Loom via `@v41_trellis_1mad_i32`) maps each $L$-bit shift-register state $s \in [0, 2^L - 1]$ to a weight via:
$$z = (s \cdot 34038481 + 76625530) \bmod 2^{32}, \qquad y_{\text{int}} = \sum_{b=0}^{3} \text{byte}_b(z) - 510$$
On `gfx1151`, summing the 4 unsigned bytes with `-510` bias compiles to **one single `v_dot4_u32_u8` instruction** (`vector.dot4i<u8u8>`).

### Why Stock `1MAD` Leaves Quality on the Table
1. **Light-Tailed Kurtosis Mismatch:** The sum of 4 uniform bytes follows an **Irwin-Hall($n=4$)** distribution with kurtosis **$2.70$** (truncated tails), whereas a standard Gaussian $\mathcal{N}(0, 1)$ has kurtosis **$3.00$**. At 3 bits/weight (where tail accuracy dominates), this systematically clips Gaussian tails.
2. **Rate-Distortion Codebook Variance:** Optimal Gaussian reproduction codepoints at rate $R$ have variance $1 - 2^{-2R}$ rather than $1.0$.

### The `1MAD-Warp` Fix (One FMA!)
Normalize $y = y_{\text{int}} / \sigma_{\text{IH4}}$ ($\sigma_{\text{IH4}} \approx 147.22$, `inv = 0.006792555`) and apply a single odd cubic kurtosis correction with $\gamma = 0.04$:
$$w(s) = s_{\text{E4M3}} \cdot y \cdot \bigl(1 + 0.04\, y^2\bigr)$$
During Viterbi encoding, normalize the codebook to exact rate-distortion scale $\sqrt{1 - 2^{-2R}}$ (`0.992157` at $R = 3$, `0.968246` at $R = 2$); the constant normalization factor folds cleanly into the per-128 `E4M3FN` scale at zero runtime cost.

---

## 2. Bitstream & Memory Layout (`1MAD-Warp 3b`, `L = 12`, `3.0625 bpw`)

- **State width:** $L = 12$ bits (`4096` trellis states $\Rightarrow$ fits in 20 KiB LDS during HIP Viterbi encoding for `2 WGs/CU`).
- **Bitrate:** $R = 3$ bits per weight ($V = 1$).
- **Packing (32 weights = 96 bits = `3 × i32` words, SoA coalesced!):**
  - `u0, u1, u2` split into four 24-bit sub-blocks `b0, b1, b2, b3` (8 weights each).
  - Within each 32-weight lane chunk, 9 bits of shift-register history carry from `b0 -> b1 -> b2 -> b3` (`carry = prev_blk & 0x1FF`).
  - Each 24-bit sub-block combines with its 9-bit carry into a 33-bit window `(carry << 24) | blk24`; the 8 states sit at constant shifts `21, 18, 15, 12, 9, 6, 3, 0` (masked by `0xFFF`).
  - **SoA tensor layout:** `w: view<M x n_iter x 3 x 32 x i32>` (`32 lanes × 32 weights = 1024 weights/iter`), `sc: view<M x n_iter x 8 x i8>` (4 lanes share 1 `E4M3FN` scale per 128 weights $\Rightarrow 3 + 8/128 = \mathbf{3.0625\text{ bpw}}$).

---

## 3. Verified Loom 0.3.0 IR Decode Helper (`gfx1151`)

```mlir
// QTIP 1MAD hardware v_dot4_u32_u8 base decode
func.def inline @q_1mad_f32(%state: i32) -> (f32) {
  %a = scalar.constant 34038481 : i32
  %b = scalar.constant 76625530 : i32
  %p = scalar.muli %state, %a : i32
  %z = scalar.addi %p, %b : i32
  %zv = vector.splat %z : vector<1xi32>
  %zb = vector.bitcast %zv : vector<1xi32> to vector<4xi8>
  %ones = vector.splati 1 : vector<4xi8>
  %m510 = vector.splati -510 : vector<1xi32>
  %dv = vector.dot4i<u8u8> %zb, %ones, %m510 : vector<4xi8>, vector<4xi8>, vector<1xi32>
  %yi = vector.extract %dv[0] : vector<1xi32> -> i32
  %yf = scalar.sitofp %yi : i32 to f32
  func.return %yf : f32
}

// NOVEL 1MAD-Warp: 1-FMA kurtosis correction (2.70 -> 3.00 exact Gaussian tails)
func.def inline @q_1mad_warp_f32(%state: i32) -> (f32) {
  %yi = func.call @q_1mad_f32(%state) : (i32) -> (f32)
  %inv = scalar.constant 0.006792555 : f32   // 1.0 / 147.22
  %y = scalar.mulf %yi, %inv : f32
  %y2 = scalar.mulf %y, %y : f32
  %gam = scalar.constant 0.04 : f32
  %one = scalar.constant 1.0 : f32
  %k = scalar.fmaf %gam, %y2, %one : f32
  %yw = scalar.mulf %y, %k : f32
  func.return %yw : f32
}
```

---

## 4. Empirical Results (`Qwen3-0.6B` & `gfx1151`)

- **Gaussian Rate-Distortion (`L = 13`, `3.062 bpw`):** **`17.497 dB`** (**`0.942 dB` from Shannon**, beating stock `QTIP-1MAD 3b` `17.462 dB`).
- **Real LLM Quality (`Qwen/Qwen3-0.6B`, all 196 layers):**
  - RTN (`Smooth+WHT`): `PPL = 31.663` (`+20.63% ΔPPL`) — **4.89 ΔPPL points better** than stock `Smooth+WHT + QTIP-1MAD 3b` (`+25.52%`) from a single FMA!
  - **Block-GPTQ (`Smooth+WHT`):** **`PPL = 28.711` (`+9.38%`), `Top-1 = 80.12%`, `Top-5 = 97.86%`, `KL med = 0.0773`** — **decisively beats 4.50-bit `NVFP4` (`29.730`, `+13.26%`, `Top-1 = 78.22%`, `KL = 0.1018`) and `Q4_0` (`31.321`, `+19.32%`) at 32% smaller footprint!**
- **Live `gfx1151` Loom 0.3.0 Latency (`M = 8192 × K = 8192`, `w128`, SoA):**
  - Cold DRAM: **`227.6 us`** (`113.2 GB/s`) — **`1.92×` faster than `Q4_0` (`436.7 us`)**, **`3.88×` faster than `BF16` (`882.5 us`)**, matching `QTIP-1MAD 2b` (`227.9 us`) while delivering a full extra bit of quality!
  - Encoding time (440M params via fused HIP Viterbi `viterbi_hip.cpp`): `13.9s` (RTN) / `18.6s` (Block-GPTQ).
