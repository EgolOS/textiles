# `BitForge-FP4`, `SP-BitForge-SWAR`, `PermNF4`, & `SymPerm4D` (Zero-LDS Direct-FP16 Formats for `gfx1151`)

When a kernel requires **`0 B` of LDS** (e.g., running concurrently with LDS-heavy MLA/MoE stages, or maximizing wave occupancy without any prologue synthesis), these formats decode **directly into packed IEEE `vector<2xf16>` / `vector<16xf16>`** for native RDNA 3.5 `v_pk_fma_f16` (54.3 TF/s) and `vector.mma` (54.3 TF/s FP16 WMMA16) — with **zero `uitofp`, zero `fptrunc`, zero `Poly5`, and zero `divf`**.

---

## 1. `BitForge-FP4` (`4.125 bpw`, Zero-Trellis, Zero-LUT, Zero-LDS)

### Core Mathematical Idea: Direct IEEE-754 FP16 Bit Synthesis
Placing a 3-bit unsigned magnitude `q ∈ {0..7}` across the exponent-mantissa boundary of IEEE FP16 (`0x3800 | (q << 8)`) creates an exact piecewise-linear non-uniform grid (`0.500, 0.625, 0.750, 0.875, 1.000, 1.250, 1.500, 1.750`). Subtracting a constant signed bias `0.4287` (`0x36DC`) produces 16 symmetric non-uniform levels matching Lloyd-Max `NF4` (`19.676 dB`) to **`0.045 dB`** (`19.631 dB` per-row; `~20.5 dB` at `g=32`) — with **zero lookup tables** and **instant 7.2s quantization** on `Qwen3-0.6B`!

- **SWAR 2-weight decode in 1 `i32`:**
  ```c
  u32 raw  = sgn_pair | 0x38003800u | mag_pair;   // 2 IEEE FP16 lanes in 1 u32!
  u32 bias = sgn_pair | 0x36DC36DCu;              // signed 0.4287 bias x2
  f16x2 w  = bitcast<f16x2>(raw) - bitcast<f16x2>(bias); // 1 v_pk_sub_f16!
  ```
- **`Qwen/Qwen3-0.6B` (Block-GPTQ, `4.125 bpw`):** **`PPL = 27.580` (`+5.07% ΔPPL`)**, `Top-1 = 85.73%`, `KL med = 0.0375` — crushing `NVFP4` (`29.730`, `+13.26%` at `4.50 bpw`) and `Q4_0` (`31.321`, `+19.32%` at `4.50 bpw`)!
- **`gfx1151` Silicon (`M = 8192 × K = 8192`, Cold DRAM `ring=3`):**
  - `T=1` GEMV: **`338.1 us`** (`102.3 GB/s`, `2.53×` vs BF16, `1.29×` vs `Q4_0`; `125.4 us` warm).
  - `T=16` Coalesced WMMA16: **`262.9 us`** (`131.6 GB/s`, **`8.17 TF/s`**, **`2.89×` faster than coalesced BF16**, **`8.86×` faster than `Q4_0` WMMA16**!).

---

## 2. `SP-BitForge-SWAR` (`1.31 / 1.56 / 2.06 bpw`, Zero-LUT, Zero-Subtract, Zero-LDS Trellis!)

### Core Mathematical Idea: IEEE-754 Exponential as Hardware $\Phi^{-1}(u)$
A 4-octave IEEE FP16 exponent-mantissa ramp `0x3200 + m` for uniform `m ∈ [0, 4095]` naturally mimics the convex curvature of the Half-Normal inverse CDF $\Phi^{-1}((1+u)/2)$ with **`bias = 0.0000`** (zero subtraction needed!). Because `0x3200 + 0x0FFF = 0x41FF` never overflows bit 14 into bit 15, **two 16-bit Kronecker $R_2$/$\phi_4$ uniforms packed in one `i32` (`upair = u0 | (u1 << 16)`) decode directly into `vector<2xf16>` in 5 single-cycle SWAR integer ops with ZERO carry between lanes:**

```mlir
// 5-op unfolded SWAR decode: 2 near-Shannon Gaussian FP16 weights from 1 u32!
// ZERO LUT, ZERO v_perm_b32, ZERO v_pk_sub_f16, ZERO Poly5, ZERO uitofp, ZERO LDS!
func.def inline @swar_u2_to_f16x2(%upair: i32) -> (vector<2xf16>) {
  %m_sgn = scalar.constant -2147450880 : i32   // 0x80008000
  %m_mag = scalar.constant 268374015 : i32     // 0x0FFF0FFF
  %base  = scalar.constant 838873600 : i32     // 0x32003200
  %c3    = scalar.constant 3 : i32
  %sgn   = scalar.andi %upair, %m_sgn : i32
  %sh    = scalar.shrui %upair, %c3 : i32
  %mag   = scalar.andi %sh, %m_mag : i32
  %exp   = scalar.addi %mag, %base : i32       // SWAR add: max 0x41FF, zero carry!
  %bits  = scalar.ori %sgn, %exp : i32
  %v1    = vector.from_elements %bits : vector<1xi32>
  %w2    = vector.bitcast %v1 : vector<1xi32> to vector<2xf16>
  func.return %w2 : vector<2xf16>
}
```

### Empirical Performance (`0 B` LDS, `0` LUT)
- **Gaussian Rate-Distortion (Unfolded SWAR, per-row):**
  - `1.252 bpw` (`L=12 V=4`): **`7.132 dB`** (**`0.406 dB`** from Shannon!)
  - `1.502 bpw` (`L=13 V=2`): **`8.803 dB`** (**`0.240 dB`** from Shannon!)
  - `2.002 bpw` (`L=13 V=2`): **`11.546 dB`** (**`0.507 dB`** from Shannon!)
  - `2.502 bpw` (`L=13 V=2`): **`14.149 dB`** (`0.914 dB` from Shannon)
- **`Qwen/Qwen3-0.6B` (Block-GPTQ, `2.062 bpw`):** **`PPL = 39.619` (`+50.94%`)** — beats `SP-RIG-Poly5 2.0b` (`40.864`) while eliminating `Poly5` completely!
- **Hybrid `Attn DualPerm-3b + MLP SP-BitForge-SWAR 2.0b` (`2.46 bpw`):** **`PPL = 35.061`** — beats stock `MXFP4` (`4.25 bpw`, `35.241`) at 42% smaller size!
- **Live `gfx1151` Silicon (`M = 8192 × K = 8192`, `0 B` LDS, Cold DRAM `ring=3`):**
  - `SP-BitForge-SWAR 2.06b`: **`265.6 us` `T=1`** (`3.23×` BF16, `22%` faster than `SP-RIG-Poly5 2.0b`) | **`468.8 us` `T=16` WMMA16** (`4.58 TF/s`, `1.62×` coalesced BF16, `1.56×` faster than `SP-RIG-Poly5`).
  - `SP-BitForge-SWAR 1.56b`: **`225.7 us` `T=1`** (`3.80×` BF16, `24%` faster than `SP-RIG-Poly5 1.5b`).
  - *(And when `16 KiB` LDS is available, `SelfSynth-LDS` accelerates the exact same `SP-BitForge-SWAR` bit-stream to **`117–160 us` `T=1`** and **`155–158 us` `T=16` WMMA16 (`13.5–13.8 TF/s`)**!)*

> [!NOTE]
> **`ZeroMul-SWAR` Ablation (`0` `v_mul_lo_u32`):** Replacing `@mix_h32` + Kronecker multiplies with 1-cycle shift-add-xor (`v_lshl_add_u32` + `v_xor_b32`) preserves `0.345 dB` (`1.5b`) / `0.680 dB` (`2.0b`) Shannon gap, but the 6 shift-add rounds + 6 shift-add Kronecker steps issued more total scalar VALU ops than `@mix_h32` (`318.7 us` vs `265.6 us`). For peak speed, use `SelfSynth-LDS` (`160.6 us`) rather than unrolled zero-mul scalar hashing.

---

## 3. Zero-Trellis `vector.table.lookup` Companions: `PermNF4` & `SymPerm4D`

- **`PermNF4` (`4.125 bpw`, `0`-Trellis, `0 B` LDS, 1-LUT HiByte):**
  Stores exact 16-level Lloyd-Max `NF4` centroids in one `vector<16xi8>` high-byte register; unpacks 16 weights straight into `vector<16xf16>` via 2× `vector.table.lookup` (`v_perm_b32`).
  - **Fastest 4-bit zero-LDS kernel on `gfx1151`:** **`328.4 us` cold / `100.9 us` warm `T=1` GEMV** (`2.61×` BF16) and **`258.1 us` cold / `155.5 us` warm `T=16` WMMA16 (`8.32 TF/s`, `2.94×` coalesced BF16!)**.
- **`SymPerm4D` (`2.062 bpw`, `0`-Trellis, `0 B` LDS, 4D Sign+Shape Register LUT):**
  Packs 1 byte per 4 weights (`4` independent sign bits + `4`-bit index into 16 K-means-optimal 4D positive shapes in `4 × vector<16xi8>`).
  - **Fastest zero-LDS 2-bit kernel on `gfx1151`:** **`178.9 us` cold / `49.6 us` warm `T=1` GEMV (`4.79×` BF16, `349 GB/s` warm MALL!)**, and `66.19` PPL on `Qwen3-0.6B` (2.6× better than `E8-Warp-2`'s `174.6` with instant `6.3s` quantization).
- **`SP-PermTrellis` (`1.06–2.06 bpw`, `0 B` LDS, FP16 / INT8 `v_dot4i<s8s8>`):**
  - `SP-PermTrellis-16 1.06b` (`L=12 V=4`, 1 single `v_perm_b32` HiByte LUT): **`5.845 dB`** Gaussian SNR (**`0.187 dB` from Shannon!**), `242.7 us` `T=1` (`v_dot4i<s8s8>`), `462.8 us` `T=16` WMMA16 (`1.64×` BF16).
  - `SP-PermTrellis-32 2.06b (INT8 dot4)`: **`PPL = 40.145`** on `Qwen3-0.6B` (beating `SP-RIG-Poly5 2.0b` `40.864` using hardware INT8 `v_dot4i<s8s8>`!).
