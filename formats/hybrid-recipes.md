# Hybrid Mixed-Precision & Salient-Split Loom Recipes

In real LLMs, **attention projections** (`q_proj`, `k_proj`, `v_proj`, `o_proj`, and MLA `kv_b` / `q_b`) carry far higher sensitivity per bit than **MLP / routed MoE expert matrices** (`gate_proj`, `up_proj`, `down_proj`), which account for **65–90%+ of total model weights**. Mixing two zero-LDS Loom formats from the same `Smooth+WHT` (`B = 64`) pipeline lets you hit any target memory budget (e.g., fitting a 100B–670B model inside stock Halogen's `110,000,000,000`-byte pool) with **minimal quality loss and maximum speed**.

---

## 1. Empirically Verified Hybrid Architectures (`Qwen/Qwen3-0.6B`)

All results below quantize all 196 linear layers simultaneously with `Smooth+WHT` + `Block-GPTQ` (zero extra runtime bits; shared `1.21 us` `wht64_prep`).

### Recipe A — Zero-Trellis Sweet Spot: `Attn E8-Warp-4 + MLP E8-Warp-3` (`3.52 bpw`)
- **Attention layers:** [`E8-Warp-4`](e8-warp.md) (`4.125 bpw`, `block_sz = 64`)
- **MLP layers:** [`E8-Warp-3`](e8-warp.md) (`3.125 bpw`, `block_sz = 64`)
- **Quality (`Qwen3-0.6B`, Block-GPTQ):** **`PPL = 29.506` (`+12.41% ΔPPL`), `Top-1 = 80.19%`, `Top-5 = 97.80%`, `KL med = 0.0702`**
  - **Beats 4.50-bit Blackwell `NVFP4`** (`29.730`, `+13.26%`, `Top-1 = 78.22%`, `KL = 0.1018`) on **every single metric** while cutting footprint by **22%**!
  - **Zero Viterbi encoding** (`9.0s` total offline quant on 0.6B!).
  - **Latency (`gfx1151`):** MLP projections run at `E8-Warp-3` speed (**`2.28×` faster `T=1`** and **`4.05×` faster `T=16` WMMA16** than `Q4_0`).

### Recipe B — Sub-2.5 bpw Compression: `Attn E8-Warp-3 + MLP SP-RIG-Poly5 2.0b` (`2.49 bpw`)
- **Attention layers:** [`E8-Warp-3`](e8-warp.md) (`3.125 bpw`, `block_sz = 64`)
- **MLP / Routed MoE layers:** [`SP-RIG-2D-Poly5 2.0b`](sp-rig-2d.md) (`2.0625 bpw`, `block_sz = 128`)
- **Quality (`Qwen3-0.6B`, Block-GPTQ):** **`PPL = 35.977` (`+37.06% ΔPPL`), `Top-1 = 67.78%`, `Top-5 = 91.88%`, `KL med = 0.2447`**
  - Nearly matches stock 4.25-bit `MXFP4` (`35.241`) at **41% smaller memory footprint** (`2.49` vs `4.25 bpw`)!
  - Runs **`~1.5–1.8×` faster `T=1`** and **`~3.4×` faster `T=16` WMMA16** than `Q4_0`, with **0 B LDS** (unlike `VQ12`'s 64 KiB LDS!).

### Recipe C — Salient-Channel Split (`Salient 2% FP8 + Bulk SP-RIG-2D 2.0b`, `2.37 bpw`)
When targeting ultra-low bitrates without Block-GPTQ (fast RTN packing), isolating the top `2%` highest-activation-RMS input columns via offline column permutation (`zero runtime scatter/gather — just a small dense FP8 tail GEMV`) and compressing the remaining `98%` with `SP-RIG-2D 2.0b`:
- **Quality (`Qwen3-0.6B`, pure RTN):** Drops PPL from `70.008` (`+166.7%`) to **`48.983` (`+86.61%`), `Top-1 = 58.18%`** — cutting RTN ΔPPL almost in half for `+0.31 bpw`!
- *Note:* If calibration Hessians are available, **Block-GPTQ (`40.864` at `2.06 bpw`, `32.730` at `2.56 bpw`) strictly dominates Salient-Split** at lower bpw and simpler single-kernel execution.

---

## 2. Production Sizing Guide for Stock Halogen (`110 GB` Pool on `gfx1151`)

Leaving `~3–5 GB` below stock Halogen's `110,000,000,000`-byte pool for activations, scratch, and elastic KV pages (`~105 GB` resident weight budget):

| Model Class | Recommended Loom Mix | Avg. BPW | Resident Size | Notes |
|---|---|---:|---:|---|
| **70B–120B Dense** | `E8-Warp-4` (Attn + LM Head) + `E8-Warp-3` (MLP) | ~3.3–3.5 bpw | **29–52 GB** | Beats `NVFP4` quality; 2×–4× faster verify than `Q4_0`; 0 LDS |
| **95B–235B MoE** *(e.g. NemoChonk-95B, Qwen-235B)* | `E8-Warp-4` (MLA/Attn + Shared) + `E8-Warp-3` (Routed Experts) | ~3.20 bpw | **38–94 GB** | Replaces `MXFP4`/`Q4_0` with better quality, 25–30% less RAM, 0 LDS |
| **350B–400B MoE** | `E8-Warp-3` (Attn + Shared) + `SP-RIG-Poly5 2.0b` (Routed Experts) | ~2.12 bpw | **93–106 GB** | Fits fully resident inside stock Halogen `110 GB` pool with 0 LDS! |
| **600B+ MoE** *(e.g. DeepSeek-V3/V4)* | `1MAD-Warp 3b` / `E8-Warp-3` (Attn + Shared) + `SP-RIG-Poly5 1.5b` (Routed Experts) | ~1.62 bpw | **~121 GB** *(tail streamed)* | Replaces `1MAD13` + `VQ12` (eliminating 64 KiB LDS VQ contention) |
