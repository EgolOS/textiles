# `Had-Cubic` — Zero-LUT Cubic-Warped Gaussian Scalar Quantizer

> **Variants:** `Had-Cubic4` (`4.125 bpw`), `Had-Cubic3` (`3.125 bpw`), `Had-Cubic2` (`2.125 bpw`)
> **Hardware Footprint:** **0 B LDS**, **0 LUTs**, **0 Parity XOR**, **2 vector FMAs/weight**
> **Best Use Case:** Ultra-simple drop-in scalar upgrade over `Q4_0` and `MXFP4` when you want zero bit-twiddling parity logic, and serves as the exact scalar ablation control proving `E8-Warp`'s pure lattice gain.

---

## 1. Mathematical Formulation

After `Smooth+WHT` ($B = 64$), weights follow $\mathcal{N}(0, \sigma^2)$. Exact non-uniform Gaussian scalar quantization (`NF4` / Lloyd-Max) normally requires a 16-entry lookup table, while `FP4 E2M1` (`MXFP4`/`NVFP4`) wastes a duplicate `-0` code (only 15 levels) and places poor knots (`{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`).

`Had-Cubic` replaces the entire Lloyd-Max LUT with a **2-FMA odd cubic polynomial** evaluated on the symmetric half-integer grid $q \in \{-\tfrac{2^b - 1}{2}, \dots, +\tfrac{2^b - 1}{2}\}$ (all $2^b$ codes distinct, zero wasted `-0`!):

$$w(q) = s_{\text{E4M3}} \cdot q \cdot \bigl(c_0 + c_1\, q^2\bigr)$$

### Exact Probability-Weighted Fits to Lloyd-Max $\mathcal{N}(0, 1)$

| Variant | Payload | Scale | **Total BPW** | $c_0$ | $c_1$ | $\max \lvert \text{cubic} - \text{Lloyd-Max} \rvert$ | Gaussian SNR |
|---|---:|---|---:|---:|---:|---:|---:|
| **`Had-Cubic4`** | 4 bits (`q = idx - 7.5`) | E4M3 / 64w | **4.125** | `0.24611` | `0.001706` | `0.16185` (outermost knot) | **20.318 dB** |
| **`Had-Cubic3`** | 3 bits (`q = idx - 3.5`) | E4M3 / 64w | **3.125** | `0.47508` | `0.010914` | `0.01999` | **14.794 dB** |
| **`Had-Cubic2`** | 2 bits (`q = idx - 1.5`) | E4M3 / 64w | **2.125** | `0.89235` | `0.050774` | **`0.00000` (EXACT!)** | **9.447 dB** |

---

## 2. Loom 0.3.0 Decode Pattern (`Had-Cubic4`, 8 Weights from 1 `i32` / `vector<4xi8>`)

Decode is identical to `Q4_0` nibble unpacking, swapping `q - 8.0` for `q - 7.5` followed by 2 vector FMAs:

```mlir
// %qf = vector.uitofp %nibbles8 : vector<8xi8> to vector<8xf32>
%bias = vector.splatf -7.5 : vector<8xf32>
%q = vector.addf %qf, %bias : vector<8xf32>
%q2 = vector.mulf %q, %q : vector<8xf32>
%c0 = vector.splatf 0.24611 : vector<8xf32>
%c1 = vector.splatf 0.001706 : vector<8xf32>
%poly = vector.fmaf %q2, %c1, %c0 : vector<8xf32>
%w = vector.mulf %q, %poly : vector<8xf32>
%dot = vector.dotf<reassoc|contract> %w, %x8, %f0 : vector<8xf32>, vector<8xf32>, f32
// Multiply %dot by per-64 E4M3 scale and accumulate.
```

---

## 3. Empirical Results & Comparison to `E8-Warp`

- **Beats all industry 4-bit baselines at smaller size (`4.125 bpw`):**
  On `Qwen/Qwen3-0.6B` (RTN `Smooth+WHT`, `1.3s` quant time, zero GPTQ): **`PPL = 29.103` (`+10.88% ΔPPL`, `Top-1 = 81.67%`, `KL med = 0.0662`)** — beating `NVFP4` (`4.50 bpw`, `+13.26%`), `Q4_0` (`4.50 bpw`, `+19.32%`), and `MXFP4` (`4.25 bpw`, `+34.26%`).
- **Ablation Proof of $E_8$ Lattice Gain:**
  Comparing `Had-Cubic4` (`+10.88% ΔPPL`, `KL = 0.0662`, `20.32 dB`) directly against [`E8-Warp-4`](e8-warp.md) (`+8.00% ΔPPL`, `KL = 0.0467`, `21.18 dB`) at the **exact same `4.125 bpw`**, adding `E8-Warp`'s 3-XOR parity bit and coset bit yields a clean **`+0.86 dB` SNR**, **`-2.88%` ΔPPL**, and **`-29%` KL** improvement. Therefore, **`E8-Warp` is strictly preferred over `Had-Cubic` in production Loom programs.**
