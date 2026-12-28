# `VoroD4-Rad`, `VoroE8-Rad`, & `VoroBW16-Rad` (Zero-Trellis Voronoi-Shaped Nested Lattices)

Standard lattice quantizers like `E8-Warp` truncate lattice coordinates to a **hypercube** $[-r, r]^d$, wasting 1.0–1.8 dB of shaping gain on hypercube corners whose norm is $\sqrt{d}\times$ larger than faces. Conversely, classic Conway-Sloane Voronoi codes $\Lambda / M\Lambda$ produce points uniformly distributed inside a Voronoi ball, mismatching the $\chi_d$ radial tail of finite-dimensional Gaussians.

**`VoroΛ-Rad`** solves both flaws simultaneously with **zero trellis, zero sequential dependencies, zero lookup tables, and zero LDS** — achieving the **highest zero-trellis LLM quality** across 3-bit and 4-bit rates!

---

## 1. Mathematical Formulation

### 1.1 Conway-Sloane Offset Voronoi Shaping
For a lattice $\Lambda \subset \mathbb{R}^d$ with generator matrix $G$, scaling endomorphism $M$ (either integer $2^b I_d$ or similarity matrix $S$ with $S^T S = 2 I_d$), and constant asymmetric tie-breaking offset $d_{\text{off}}$, every $b$-bit index vector $u \in \{0, \dots, 2^b - 1\}^d$ maps bijectively onto a Voronoi codeword:

$$c(u) = (G u + d_{\text{off}}) - M \cdot Q_\Lambda\!\left(M^{-1}(G u + d_{\text{off}})\right) \in \mathcal{V}(M\Lambda)$$

- **Exact Half-Integer Bitrates for $E_8$ (`1.5, 2.5, 3.5 bpw`):** Using the block-diagonal similarity endomorphism $S_{E_8} = \operatorname{diag}(S_2, S_2, S_2, S_2)$ where $S_2 = \begin{pmatrix} 1 & 1 \\ 1 & -1 \end{pmatrix}$ satisfies $S_{E_8}^T S_{E_8} = 2 I_8$, $\det(S_{E_8}) = 16 = (\sqrt{2})^8$, and $S_{E_8}(E_8) \subset E_8$ (mapping $D_8 \to D_8$ and $D_8 + \tfrac{1}{2} \to D_8$), the nested chain $E_8 \supset S E_8 \supset 2 E_8 \supset 2 S E_8 \dots$ yields exact half-bit rates with zero index packing waste.

### 1.2 16-Dimensional Barnes-Wall Lattice $\Lambda_{16}$ via Reed-Muller `RM(1,4)` (`WHT-16`)
In 16 dimensions, the Barnes-Wall lattice achieves a normalized second moment $G(\Lambda_{16}) \approx 0.0683$ (+1.73 dB lattice gain vs $\mathbb{Z}$):

$$\Lambda_{16} = \bigcup_{c \in \mathrm{RM}(1,4)} \bigl(2 D_{16} + c\bigr)$$

where $\mathrm{RM}(1,4)$ consists of the 32 binary codewords corresponding to the 16 Walsh-Hadamard rows of $H_{16}$ and their complements. Nearest-point decoding $Q_{\Lambda_{16}}(y)$ reduces to evaluating the 32 Walsh cosets (a 16-point fast Walsh-Hadamard transform + parity check) in registers with **zero lookup tables**.

### 1.3 Isotropic $\chi_d$ Radial Companding (2 FMAs for All $d$ Weights)
To match the exact $\chi_d$ radial distribution of an i.i.d. Gaussian vector without distorting the isotropic kissing geometry of $D_4$, $E_8$, or $\Lambda_{16}$:
- **Encode:** Compress radius radially $u = \frac{s_{\text{in}} \cdot v}{\sqrt{1 + \gamma \|v\|_2^2}}$, quantize to $p = Q_\Lambda(u - d_{\text{off}}) + d_{\text{off}}$ (radially projecting rare outliers inside $\mathcal{V}(M\Lambda)$).
- **Decode (2 FMAs amortized over $d$ coordinates):**
  $$\hat{v} = p \cdot \bigl(a_0 + r_n^2 \cdot (a_1 + r_n^2 \cdot a_2)\bigr), \qquad r_n^2 = \frac{\|p\|_2^2}{M^2}$$

*(Note: in 16D $\Lambda_{16}$, the $\chi_{16}$ Gaussian shell already concentrates tightly around the Voronoi boundary, so optimal $\gamma \approx 0.00$–$0.02$.)*

---

## 2. Empirical Results (Gaussian RD + End-to-End `Qwen/Qwen3-0.6B` Block-GPTQ)

### 2.1 Synthetic i.i.d. Gaussian Rate-Distortion (Per-Row Scale, Zero Trellis)

| Format | Eff. BPW | Gaussian SNR | Gap to Shannon | vs `E8-Warp` (Hypercube) |
|---|---:|---:|---:|---|
| `VoroD4-Rad 2.0b` | 2.002 | 9.551 dB | 2.502 dB | — |
| `VoroD4-Rad 3.0b` | 3.002 | 15.031 dB | 3.043 dB | — |
| `VoroD4-Rad 4.0b` | 4.002 | 20.710 dB | 3.385 dB | — |
| `VoroE8-Rad 1.5b` *(half-int $S$)* | 1.502 | 7.278 dB | 1.765 dB | — |
| `VoroE8-Rad 2.0b` | 2.002 | 10.109 dB | 1.944 dB | `+0.21 dB` at `-0.12 bpw` |
| `VoroE8-Rad 2.5b` *(half-int $S$)* | 2.502 | 12.885 dB | 2.178 dB | — |
| `VoroE8-Rad 3.0b` | 3.002 | 15.710 dB | 2.364 dB | `+0.19 dB` at `-0.12 bpw` |
| `VoroE8-Rad 3.5b` *(half-int $S$)* | 3.502 | 18.548 dB | 2.536 dB | — |
| **`VoroE8-Rad 4.0b`** | **4.002** | **21.436 dB** | **2.659 dB** | **`+0.26 dB` (`-1.00 dB` gap!)** |
| **`VoroBW16-Rad 2.0b`** | **2.002** | **10.515 dB** | **1.538 dB** | **`+0.61 dB` vs `E8-Warp-2`** |
| **`VoroBW16-Rad 3.0b`** | **3.002** | **16.102 dB** | **1.972 dB** | **`+0.58 dB` (`-1.32 dB` gap!)** |
| **`VoroBW16-Rad 4.0b`** | **4.002** | **21.883 dB** | **2.211 dB** | **`+0.70 dB` (`-1.44 dB` gap!)** |

### 2.2 End-to-End `Qwen/Qwen3-0.6B` (All 196 Layers, Block-GPTQ, `g=128 E4M3`, BF16 = `26.2487`)

| Format (Zero Trellis, Zero LUT!) | BPW | PPL | `ΔPPL%` | Top-1 | Top-5 | KL med | Quant Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`VoroE8-Rad 4.0b`** | **4.062** | **27.190** | **+3.59%** | **87.22%** | **99.22%** | **0.0302** | **11.7s** |
| **`VoroBW16-Rad 4.0b`** | **4.062** | **27.398** | **+4.38%** | **87.29%** | **99.34%** | **0.0263** | 23.4s |
| *Prev Best 0-Trellis:* `E8-Warp-4` | 4.125 | 27.406 | +4.41% | 86.58% | 99.39% | 0.0274 | 9.1s |
| **`Hybrid VoroBW16 4b/3b`** | **3.460** | **28.537** | **+8.72%** | **80.99%** | **98.12%** | **0.0639** | 23.6s |
| **`VoroBW16-Rad 3.0b`** | **3.062** | **29.551** | **+12.58%** | **77.61%** | **96.91%** | **0.1029** | 23.8s |
| *Baseline:* `NVFP4` | 4.500 | 29.730 | +13.26% | 78.22% | 97.60% | 0.1018 | 0.8s |
| *Prev 0-Trellis:* `E8-Warp-3` | 3.125 | 30.014 | +14.34% | 77.45% | 96.84% | 0.1066 | 8.9s |

**Verdict:** `VoroE8-Rad 4.0b` (`+3.59% ΔPPL`) and `VoroBW16-Rad 3.0b` (`+12.58% ΔPPL`, beating `NVFP4` `4.50 bpw`!) establish the new **zero-trellis, zero-LUT** quality frontier. For maximum `gfx1151` speed + intelligence, pair `VoroE8-Rad` (when trellis encoding is disallowed) or `SelfSynth-LDS DualPerm` (when `8–16 KiB` LDS is available, hitting `+0.70% ΔPPL` at `4.06 bpw` and `266 us` `T=1` / `278 us` `T=16`).
