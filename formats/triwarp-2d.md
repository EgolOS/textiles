# `TriWarp-2D` — Zero-SFU Byte-Pair Triangular + 1-FMA Cubic $V = 2$ Trellis

> **Variants:** `1.5b` (`1.5625 bpw`), `2.0b` (`2.0625 bpw`), `2.5b` (`2.5625 bpw`)
> **Hardware Footprint:** **0 B LDS**, **0 LUTs**, **0 `divf`/SFU**, **0 Kronecker multiplies** — lowest ALU cost among $V = 2$ trellises
> **Best Use Case:** Compute-constrained $V = 2$ sub-3-bit Loom decoding where `Poly5` + Kronecker multiplies add unwanted ALU pressure.

---

## 1. Mathematical Formulation

While `1MAD` sums all 4 bytes of a 32-bit hash to emit 1 Irwin-Hall(4) weight, `TriWarp-2D` splits the 4 bytes of a single 32-bit hash into **two independent byte-pair sums**, emitting **two triangular-distributed weights per hash ($V = 2$)**:

1. Hash $L$-bit state $s$:
   ```c
   uint32_t z = (s * 2654435761u + 1013904223u);
   z = (z ^ (z >> 15)) * 2246822519u;
   ```
2. Extract two zero-mean triangular sums ($\sigma_{\text{tri}} \approx 104.1$, `inv = 0.009606148`):
   $$t_0 = \frac{(z \mathbin{\&} 255) + ((z \gg 8) \mathbin{\&} 255) - 255}{104.1}, \qquad t_1 = \frac{((z \gg 16) \mathbin{\&} 255) + (z \gg 24) - 255}{104.1}$$
3. **1-FMA Gaussian Kurtosis Warp** (triangular kurtosis $2.40 \to$ Gaussian $3.00$, $\gamma = 0.14$):
   $$w_i = s_{\text{E4M3}} \cdot t_i \cdot \bigl(1 + 0.14\, t_i^2\bigr)$$

Bit packing and `E4M3FN` micro-block scaling (`128` weights/scale $\Rightarrow +0.0625\text{ bpw}$) are identical to [`SP-RIG-2D`](sp-rig-2d.md): at `2.0625 bpw` (`R_step = 4, L = 12`), **1 `i32` word = 8 states = 16 weights** at constant 4-bit shifts `{28, 24, 20, 16, 12, 8, 4, 0}`.

---

## 2. Verified Loom 0.3.0 IR Decode Helper (`@q_triwarp_2d_dot2`)

Bit-exact verified on `gfx1151` via `loom-test` (`rel_err = 4.28e-07`):

```mlir
// NOVEL TriWarp-2D (V=2, ZERO LUT, ZERO LDS, ZERO divf/SFU!)
func.def inline @q_triwarp_2d_dot2(%s: i32, %x0: f32, %x1: f32, %acc: f32) -> (f32) {
  %mA = scalar.constant -1640531535 : i32
  %mB = scalar.constant 1013904223 : i32
  %mC = scalar.constant -2048144777 : i32
  %c15 = scalar.constant 15 : i32
  %z0 = scalar.muli %s, %mA : i32
  %z1 = scalar.addi %z0, %mB : i32
  %z1s = scalar.shrui %z1, %c15 : i32
  %z2 = scalar.xori %z1, %z1s : i32
  %z = scalar.muli %z2, %mC : i32

  %m255 = scalar.constant 255 : i32
  %c8 = scalar.constant 8 : i32
  %c16 = scalar.constant 16 : i32
  %c24 = scalar.constant 24 : i32
  %c255 = scalar.constant 255 : i32
  %b0 = scalar.andi %z, %m255 : i32
  %b1_r = scalar.shrui %z, %c8 : i32
  %b1 = scalar.andi %b1_r, %m255 : i32
  %b2_r = scalar.shrui %z, %c16 : i32
  %b2 = scalar.andi %b2_r, %m255 : i32
  %b3 = scalar.shrui %z, %c24 : i32

  %s0 = scalar.addi %b0, %b1 : i32
  %t0i = scalar.subi %s0, %c255 : i32
  %s1 = scalar.addi %b2, %b3 : i32
  %t1i = scalar.subi %s1, %c255 : i32

  %inv = scalar.constant 0.009606148 : f32   // 1.0 / 104.1
  %gam = scalar.constant 0.14 : f32
  %one = scalar.constant 1.0 : f32
  %t0f = scalar.sitofp %t0i : i32 to f32
  %t1f = scalar.sitofp %t1i : i32 to f32
  %t0 = scalar.mulf %t0f, %inv : f32
  %t1 = scalar.mulf %t1f, %inv : f32
  %t0_2 = scalar.mulf %t0, %t0 : f32
  %t1_2 = scalar.mulf %t1, %t1 : f32
  %k0 = scalar.fmaf %gam, %t0_2, %one : f32
  %k1 = scalar.fmaf %gam, %t1_2, %one : f32
  %w0 = scalar.mulf %t0, %k0 : f32
  %w1 = scalar.mulf %t1, %k1 : f32
  %a0 = scalar.fmaf %w0, %x0, %acc : f32
  %a1 = scalar.fmaf %w1, %x1, %a0 : f32
  func.return %a1 : f32
}
```

---

## 3. Empirical Results (`Qwen3-0.6B` & `gfx1151`)

- **Gaussian Rate-Distortion (`L = 13`):**
  - `1.562 bpw`: **`8.745 dB`** (`0.662 dB` from Shannon)
  - `2.062 bpw`: **`11.519 dB`** (`0.899 dB` from Shannon)
  - `2.562 bpw`: **`14.272 dB`** (`1.156 dB` from Shannon)
- **Real LLM Quality (`Qwen/Qwen3-0.6B`, RTN `Smooth+WHT`):** `PPL = 85.279` (`+224.89%`), beating `Smooth+WHT + QTIP-1MAD 2b` (`89.356`, `+240.42%`) at identical `2.062 bpw` with `1.77×` faster encoding (`8.1s` vs `14.3s`).
- **Live `gfx1151` Loom 0.3.0 Latency (`M = 8192 × K = 8192`, `w128`):**
  - Cold DRAM: **`282.5 us`** (`61.5 GB/s`, **`1.55×` faster than `Q4_0`**, **`3.12×` faster than `BF16`**, and **`13%` faster than `SP-RIG-Poly5 2.0b`** `324.2 us`).
  - Note: For maximum sub-3-bit quality, prefer `SP-RIG-Poly5`; for lowest $V = 2$ ALU complexity, `TriWarp-2D` is the fastest $V = 2$ trellis kernel.
