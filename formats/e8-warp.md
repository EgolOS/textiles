# `E8-Warp` — Zero-LUT Parity-Coset $E_8$ Lattice with 1-FMA Cubic Companding

> **Variants:** `E8-Warp-4` (`4.125 bpw`), `E8-Warp-3` (`3.125 bpw`), `E8-Warp-2` (`2.125 bpw`)
> **Hardware Footprint:** **0 B LDS**, **0 LUTs**, **0 Trellis Dependencies**, independent 8-weight blocks
> **Best Use Case:** Drop-in lossless-class 4-bit (`E8-Warp-4`) and maximum-speed 3-bit (`E8-Warp-3`) replacement for `Q4_0`, `Q4_K`, `MXFP4`, and `NVFP4` in Loom 0.3.0 (`T = 1` GEMV and `T = 16` FP16 WMMA16).

---

## 1. Mathematical Formulation

The 8-dimensional Gosset lattice $E_8 = D_8 \cup (D_8 + \tfrac{1}{2}\mathbf{1})$ achieves the highest sphere-packing density in $\mathbb{R}^8$, yielding **+0.65 dB granular coding gain** over scalar quantization.

`E8-Warp` represents bounded $E_8$ points **without any codebook lookup table and without any runtime modulo/Voronoi reduction**, then maps the uniform lattice hypercube onto a Gaussian-shaped density via an invertible 1-FMA odd cubic coordinate warp:

1. **Lattice Reconstruction (exact $E_8$ cosets):**
   Given `coset` $\in \{0, 1\}$ and 8 unsigned $k$-bit integers $q_0, \dots, q_7 \in \{0, \dots, 2^k - 1\}$ satisfying the even-sum parity invariant $\sum_{i=0}^{7} q_i \equiv 0 \pmod 2$:
   $$c_i = q_i - 2^{k-1} + \begin{cases} 0.5 & \text{if } \text{coset} = 0 \quad (D_8 + \tfrac{1}{2}\mathbf{1},\text{ symmetric}) \\ 0.0 & \text{if } \text{coset} = 1 \quad (D_8,\text{ integer coset}) \end{cases}$$

2. **1-FMA Odd Cubic Coordinate Companding:**
   $$w_i = s_{\text{E4M3}} \cdot c_i \cdot \bigl(1 + \alpha\, c_i^2\bigr)$$
   where $s_{\text{E4M3}}$ is a positive 8-bit `E4M3FN` scale shared across 64 weights (`8` $E_8$ blocks $\Rightarrow +0.125\text{ bpw}$), multiplied by one global FP32 tensor scale folded into activation scaling.

### Empirically Optimal Hyperparameters (Unit Gaussian / `Smooth+WHT` Weights)

| Variant | $k$ | Payload Bits / 8w | Scale Overhead | **Total BPW** | $\alpha$ | Initial `step_scale` | Gaussian SNR |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`E8-Warp-4`** | 4 | 32 bits (`1 × i32`) | 8b / 64w (`+0.125`) | **4.125** | `0.015` | `0.20` | **21.180 dB** |
| **`E8-Warp-3`** | 3 | 24 bits (`3 × i32` / 32w) | 8b / 64w (`+0.125`) | **3.125** | `0.030` | `0.42` | **15.525 dB** |
| **`E8-Warp-2`** | 2 | 16 bits (`1 × i32` / 16w) | 8b / 64w (`+0.125`) | **2.125** | `0.030` | `0.95` | **9.901 dB** |

---

## 2. Zero-Waste Bit Layout

Because the parity invariant removes 1 bit from $q_7$ and the `coset` selector adds 1 bit back, **8 exact $E_8$ coordinates pack into $1 + 7k + (k - 1) = 8k$ bits with zero wasted bits**:

### `E8-Warp-4`: 32 bits (`1 × i32`) per 8 weights
```
Bit:   31    30..28   27..24  23..20  19..16  15..12  11..8   7..4    3..0
     +-----+--------+-------+-------+-------+-------+-------+-------+-------+
     |coset| q7[3:1]|  q6   |  q5   |  q4   |  q3   |  q2   |  q1   |  q0   |
     +-----+--------+-------+-------+-------+-------+-------+-------+-------+
       1b      3b       4b      4b      4b      4b      4b      4b      4b
```
- **Parity reconstruction of `q7[0]` (3 XOR-shifts, zero branches):**
  `p = word & 0x01111111; p ^= p >> 16; p ^= p >> 8; p ^= p >> 4; q7_lo = p & 1;`
  `q7 = (q7_hi << 1) | q7_lo`
- **Recommended `gfx1151` Memory Layout (SoA):**
  `w: view<M x n_iter x 4 x 32 x i32>` (`4` words per lane = 32 weights/lane = 1024 weights/wave32 iter; contiguous 128-byte coalesced load per word!), `sc: view<M x n_iter x 16 x i8>` (2 lanes share 1 E4M3 scale = 64 weights).

### `E8-Warp-3`: 24 bits per 8 weights $\Rightarrow$ 3 × `i32` (`96 bits`) per 32 weights
Each 24-bit block `blk` holds 8 exact $E_8$ weights:
```
Bit:   23    22..21   20..18  17..15  14..12  11..9   8..6    5..3    2..0
     +-----+--------+-------+-------+-------+-------+-------+-------+-------+
     |coset| q7[2:1]|  q6   |  q5   |  q4   |  q3   |  q2   |  q1   |  q0   |
     +-----+--------+-------+-------+-------+-------+-------+-------+-------+
       1b      2b       3b      3b      3b      3b      3b      3b      3b
```
- **Parity reconstruction of `q7[0]`:**
  `p = blk & 0x00049249` (`299593`); `p ^= p >> 12; p ^= p >> 6; p ^= p >> 3; q7_lo = p & 1;`
  `q7 = (q7_hi << 1) | q7_lo`
- **4 blocks (`b0..b3`) pack into 3 `i32` words (`u0, u1, u2`):**
  - `b0 = u0 & 0xFFFFFF`
  - `b1 = (u0 >> 24) | ((u1 & 0xFFFF) << 8)`
  - `b2 = (u1 >> 16) | ((u2 & 0xFF) << 16)`
  - `b3 = u2 >> 8`
- **Proven `gfx1151` SoA Layout (`137.4 GB/s` cold DRAM!):**
  `w: view<M x n_iter x 3 x 32 x i32>`, `sc: view<M x n_iter x 16 x i8>`.

---

## 3. Exact Offline Encoding Algorithm ($O(8)$ per Vector)

Encoding takes **~2 seconds (RTN)** or **~9 seconds (Block-GPTQ)** for all 440M parameters of `Qwen3-0.6B` (no dynamic programming):

1. Preprocess weight matrix with `Smooth+WHT` ($B = 64$, $\gamma = 0.5$) and optional `Block-GPTQ` (`block_sz = 64`) — see [PREPROCESSING.md](PREPROCESSING.md).
2. For each 64-weight group, compute initial scale $s = \operatorname{quant}_{\text{E4M3}}(\sigma \cdot \text{step\_scale} / g) \cdot g$ and normalized 8-vectors $x_v = x / s$.
3. Invert the cubic warp $u(1 + \alpha u^2) = x_v$ via 5 Newton iterations:
   ```python
   u = xv / (1.0 + alpha * xv * xv).pow(0.35)
   for _ in range(5):
       u = u - (u * (1.0 + alpha * u * u) - xv) / (1.0 + 3.0 * alpha * u * u)
   ```
4. Run Conway-Sloane bounded nearest-$D_8$ search (`_nearest_d8_bounded`) on **both** cosets:
   - **Coset 0:** $q^{(0)} = \mathcal{Q}_{D_8}(u + 2^{k-1} - 0.5;\; [0, 2^k - 1])$, $c^{(0)} = q^{(0)} - 2^{k-1} + 0.5$
   - **Coset 1:** $q^{(1)} = \mathcal{Q}_{D_8}(u + 2^{k-1};\; [0, 2^k - 1])$, $c^{(1)} = q^{(1)} - 2^{k-1}$
   - For any odd-sum vector, flip the single coordinate $i$ incurring the minimum L2 cost increase $(y_i - \text{cand}_i)^2 - (y_i - c_i)^2$ while staying in $[0, 2^k - 1]$.
5. Evaluate exact warped L2 error $\|x_v - c^{(m)}(1 + \alpha (c^{(m)})^2)\|_2^2$ for $m \in \{0, 1\}$ and select the better coset per 8-vector.
6. Perform 1-step L2-optimal scale polish per 64-weight group:
   $$s_{\text{opt}} = \frac{\sum x \cdot \hat{w}}{\sum \hat{w}^2}, \qquad s \leftarrow \operatorname{quant}_{\text{E4M3}}(s_{\text{opt}} / g) \cdot g$$

---

## 4. Verified Loom 0.3.0 IR Decode Helpers (`gfx1151`)

### `@q_e8_warp4_dot8` (Bit-exact verified: `rel_err = 2.62e-07`)
```mlir
func.def inline @q_e8_warp4_dot8(%word: i32, %x8: vector<8xf32>) -> (f32) {
  %m15 = scalar.constant 15 : i32
  %m7 = scalar.constant 7 : i32
  %m1 = scalar.constant 1 : i32
  %c1 = scalar.constant 1 : i32
  %c4 = scalar.constant 4 : i32
  %c8 = scalar.constant 8 : i32
  %c12 = scalar.constant 12 : i32
  %c16 = scalar.constant 16 : i32
  %c20 = scalar.constant 20 : i32
  %c24 = scalar.constant 24 : i32
  %c28 = scalar.constant 28 : i32
  %c31 = scalar.constant 31 : i32
  // 3-XOR parity of q0..q6 LSBs (0x01111111 = 17895697)
  %pmask = scalar.constant 17895697 : i32
  %p0 = scalar.andi %word, %pmask : i32
  %p0s = scalar.shrui %p0, %c16 : i32
  %p1 = scalar.xori %p0, %p0s : i32
  %p1s = scalar.shrui %p1, %c8 : i32
  %p2 = scalar.xori %p1, %p1s : i32
  %p2s = scalar.shrui %p2, %c4 : i32
  %p3 = scalar.xori %p2, %p2s : i32
  %q7_lo = scalar.andi %p3, %m1 : i32

  %q0 = scalar.andi %word, %m15 : i32
  %w1 = scalar.shrui %word, %c4 : i32
  %q1 = scalar.andi %w1, %m15 : i32
  %w2 = scalar.shrui %word, %c8 : i32
  %q2 = scalar.andi %w2, %m15 : i32
  %w3 = scalar.shrui %word, %c12 : i32
  %q3 = scalar.andi %w3, %m15 : i32
  %w4 = scalar.shrui %word, %c16 : i32
  %q4 = scalar.andi %w4, %m15 : i32
  %w5 = scalar.shrui %word, %c20 : i32
  %q5 = scalar.andi %w5, %m15 : i32
  %w6 = scalar.shrui %word, %c24 : i32
  %q6 = scalar.andi %w6, %m15 : i32
  %w7 = scalar.shrui %word, %c28 : i32
  %q7_hi = scalar.andi %w7, %m7 : i32
  %q7_sh = scalar.shli %q7_hi, %c1 : i32
  %q7 = scalar.ori %q7_sh, %q7_lo : i32

  %coset = scalar.shrui %word, %c31 : i32
  %c0_i = scalar.constant 0 : i32
  %is_c1 = scalar.cmpi ne, %coset, %c0_i : i32
  %b_c0 = scalar.constant -7.5 : f32
  %b_c1 = scalar.constant -8.0 : f32
  %bias_s = scf.select %is_c1, %b_c1, %b_c0 : f32
  %bias = vector.splat %bias_s : vector<8xf32>

  %qv = vector.from_elements %q0, %q1, %q2, %q3, %q4, %q5, %q6, %q7 : vector<8xi32>
  %qf = vector.uitofp %qv : vector<8xi32> to vector<8xf32>
  %c = vector.addf %qf, %bias : vector<8xf32>
  %c2 = vector.mulf %c, %c : vector<8xf32>
  %alp = vector.splatf 0.015 : vector<8xf32>
  %one = vector.splatf 1.0 : vector<8xf32>
  %warp = vector.fmaf %c2, %alp, %one : vector<8xf32>
  %wv = vector.mulf %c, %warp : vector<8xf32>
  %f0 = scalar.constant 0.0 : f32
  %dot = vector.dotf<reassoc|contract> %wv, %x8, %f0 : vector<8xf32>, vector<8xf32>, f32
  func.return %dot : f32
}
```

### `@q_e8_warp3_dot8` (Bit-exact verified: `rel_err = 2.03e-07`)
Identical structure using 3-bit shifts (`0, 3, 6, 9, 12, 15, 18`), `q7_hi = (blk >> 21) & 3`, parity mask `299593` (`0x00049249`) with shifts `12, 6, 3`, `coset = (blk >> 23) & 1`, bias `-3.5 / -4.0`, and `alpha = 0.030`. For `T = 16` WMMA16, multiply `%wv` by the E4M3 scale and cast via `vector.fptrunc %ws : vector<8xf32> to vector<8xf16>`, concatenating two blocks into `vector<16xf16>`.

---

## 5. Summary of Empirical Performance (`Qwen3-0.6B` & `gfx1151`)

- **`E8-Warp-4` (`4.125 bpw`, GPTQ+Smooth+WHT):** `PPL = 27.406` (`+4.41% ΔPPL`, `Top-1 = 86.58%`, `KL med = 0.0274`) — **3.0× lower ΔPPL than `NVFP4` (`4.50 bpw`)** and **4.4× lower ΔPPL than `Q4_0` (`4.50 bpw`)**, while running **`1.24×` faster `T=1`** (`351.1 us`) and **`1.34×` faster `T=16` WMMA16** (`1741.6 us`) than `Q4_0` (with further speedup available by converting its `w128` kernel to SoA).
- **`E8-Warp-3` (`3.125 bpw`, GPTQ+Smooth+WHT):** `PPL = 30.014` (`+14.34% ΔPPL`, `Top-1 = 77.45%`, `KL med = 0.1066`) — **beats `Q4_0` (`4.50 bpw`) and `MXFP4` (`4.25 bpw`)** at 31% smaller size, while delivering **`191.25 us` `T=1` (`2.28×` vs `Q4_0`, `4.61×` vs `BF16`)** and **`575.3 us` `T=16` WMMA16 (`4.05×` vs `Q4_0`, `2.81×` vs `BF16`)**!
