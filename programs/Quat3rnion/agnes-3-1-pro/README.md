# Agnes-3.1-Pro for Halogen Loom (`Quat3rnion/agnes-3-1-pro`)

AMD Loom 0.3.0 program package for [`Agnes-AI/Agnes-3.1-Pro`](https://huggingface.co/Agnes-AI/Agnes-3.1-Pro) on AMD Strix Halo (`gfx1151`, 128 GB UMA) running under stock `ghcr.io/peonist-ai/halogen-flash-server:0.27.1` with no memory wrapper.

## Architecture Summary

- **56 layers (`48` unique weight layers):** `42` Gated DeltaNet + `14` Query-Sparse Attention layers at indices `3, 7, ..., 55`, hidden size `2560`, 4-stream gated Manifold Hyper-Connections (`mHC4`). Middle-loop layers `24..27` and `28..31` are byte-identical copies of layers `20..23`, so all 276 duplicate tensors are stripped on disk (`-10.73 GB`) and reused directly at runtime in Loom IR.
- **Fine-grained MoE:** `512` routed experts, top-`10` active, `intermediate = 640`, plus 1 sigmoid-gated shared expert per layer.
- **Disk-backed Layer-1 PLE n-gram table** (`ple_layer_ids = [2]` -> layer 1): `16` heads (8 bigram + 8 trigram), `320,001,536 x 160` BF16 (`102.40 GB`) split across 4 safetensors files (`ple_ngram_{0..3}.safetensors`) and streamed directly from NVMe via 4-way `experimental.hal.file.read_indirect` with `0 GB` GPU RAM residency.
- **Native 6-gram + DFlash2 speculative decoding (`draft_depth = 3`, configurable `0..7`):** Attaches [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (`1.21 GB` / `1.123 GiB` BF16 direct HF binding) with tap layers remapped from `[5, 15, 25, 35, 45]` to `[5, 15, 33, 43, 53]` to skip past the repeated `20..23` block loop, paired with a zero-overhead 6-gram prompt lookup fast path and zero-LDS 4-token register-tiled dense GEMMs (`@agnes_w4_gemm_t4`, `@agnes_fp8_blk64_gemm_t4`, `@agnes_bf16_gemm_t4`) for `2 <= T < 16`.
- **Native Qwen3-style chat template, reasoning effort (`none`/`low`/`medium`/`high`/`xhigh`/`max`), and XML tool calling** via host `tools.parse_xml`.

## Quantization Recipe (67.57 GB Total Resident)

Uses NemoChonk **`W4-N16K16`** (`Sylvester H_128` + 5-point MSE INT4 `[-7, 7]`) driving 1-wave 64-bit `vector.dot8i4<s4s4>` decode GEMV, zero-LDS 4-token register-tiled GEMM (`2 <= T < 16`), and `v_wmma_i32_16x16x16_iu4` (`W4A4` / `W4A8`) prefill GEMM from a single weight layout, paired with surgical `FP8-blk64` on residual-injecting output projections and `lm_head`:

| Component | Format | Bits/Weight | Prefill / Verify / Decode Path | Resident Size |
|---|---|---:|---|---:|
| Routed MoE (`48 unique L x 512E`; `l24..31` loop `l20..23`) | NemoChonk `W4-N16K16` (`gu` `G=256`, `dn` `G=128`) | 4.0625 / 4.125 | `iu4` WMMA (`T>=64`) / unpadded `dot8i4` GEMV (`T<64`) | 61.66 GB |
| Dense Inputs (`GDN.qkv/z`, `QSA.q/k/v`, `shared.gu`) | NemoChonk `W4-N16K16` (`G=256`) | 4.0625 | `iu4` WMMA (`T>=16`) / zero-LDS `t4` (`2..15`) / `dot8i4` (`T=1`) | 1.19 GB |
| Residual Outputs, `mHC4`, `QSA.iqk`, `L1 PLE`, `lm_head` | 1D row-wise block-64 `FP8 E4M3FN` (`F16` scales) | 8.25 | FP16 WMMA (`T>=16`) / exact-FP32 `t4` (`2..15`) / GEMV (`T=1`) | 2.13 GB |
| Embeddings, routers, gates, norms, conv1d | Lossless `BF16` / `F32` | 16 / 32 | Native BF16 WMMA / zero-LDS `t4` / 16B-load GEMV | 1.39 GB |
| Speculative Drafter (`incoai/Qwen3.8-Flash-Next-DFlash2`) | Lossless `BF16` (5 bidirectional layers, direct HF) | 16 | Dynamic-gated 16x64 BF16 WMMA + 2048-slot KV ring | 1.21 GB |
| Layer-1 PLE n-gram table (`51.20B`) | Disk-backed `BF16` (`4 x 25.60 GB` shards) | 16 (disk) | 4-way `experimental.hal.file.read_indirect` | 0.00 GB |
| **Total Resident in Stock 110 GB Pool** | | | | **67.57 GB (62.93 GiB)** |

Leaves **+42.43 GB** free in stock Halogen's `110,000,000,000`-byte pool for 4 concurrent sessions, 2 prefix-cache pins (`179.9 MB` recurrent + DFlash2 carry state per pin), scratch, and elastic paged Q8_0 KV + BF16 Indexer key cache (`18,816 B/pos` -> >2M KV tokens capacity).

## Measured Performance & Live Quality Gate (`gfx1151`, `halogen-flash-server:0.27.1`)

- **Live GPU Quality Gate vs Exact 56-Layer PyTorch BF16 Reference (`HALOGEN_LOOM_LOGPROBS=1`, opt-in; default `llm.logits = false`):**
  - Held-out prose/code/math (`413` steps): `PPL 2.4629 -> 2.5079` (**`ΔPPL = +1.83%`**), **Top-1 `91.28%`**, **Top-5 `99.27%`**, top-16 KL median **`0.01565`** / mean **`0.07414`** / p95 **`0.33198`**.
  - Chat prompts (`328` steps): `PPL 5.7641 -> 5.0593` (**`ΔPPL = -12.23%`**), **Top-1 `92.68%`**, **Top-5 `99.09%`**, top-16 KL median **`0.01100`** / mean **`0.12676`** / p95 **`0.57867`**.
- **Decode Throughput (`HALOGEN_KV_SLOTS=4`, `context_capacity=131072`, `draft_depth=3`, stock `110 GB` pool):**
  - `C=1` decode (`d=3`, `57.9%` overall draft accept / `2.74 tok/step`): **`37.31 tok/s`** coding, **`31.95 tok/s`** math reasoning, **`27.03 tok/s`** verify-suite dense prose (`26.40 tok/s` historical prose; `25.08–25.35 tok/s` at `d=0`; `+101%` vs initial DualPerm-4b `13.45 tok/s`).
  - `C=4` aggregate decode (`768` tokens across 4 concurrent streams): **`44.75 tok/s`** (`d=3`, `45.22 tok/s` at `d=0`; `+93.3%` vs DualPerm-4b `23.15 tok/s`).
- **Cold Prefill + Long-Context Needle Retrieval:**
  - `5,592` tok (`4K` target): **`583.8 tok/s`** (`SAPPHIRE-4091` PASS, `3.42x`)
  - `10,862` tok (`8K` target): **`574.7 tok/s`** (`COBALT-8274` PASS, `3.54x`)
  - `21,464` tok (`16K` target): **`555.1 tok/s`** (`GRANITE-1635` PASS, `3.55x`)
  - `42,607` tok (`32K` target): **`500.7 tok/s`** (`OBSIDIAN-3298` PASS, `3.34x`)
- **Prefix & Disk Cache Parity (`HALOGEN_CACHE_DIR=/cache`):**
  - `7,582`-token prompt cold `13.40s` -> warm RAM hit **`0.45s`** (`7,575/7,582` cached, exact SHA-256) -> 2-lane concurrent replay PASS -> full container restart disk restore **`50 ms`** (`308.2 MiB`, exact SHA-256 parity).

## Prepared Weights

- **Target weights (weights-only):** [`Quat3rnion/Agnes-3.1-Pro-Halogen-Loom`](https://huggingface.co/Quat3rnion/Agnes-3.1-Pro-Halogen-Loom) (`0a77e66e9c31f6352fe392408d4d5f41aec2d221`, `168.77 GB` total / `66.37 GB` resident)
- **DFlash2 speculative drafter (direct HF):** [`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) (`99c1a314258760758f7a3a0a40172da1029d7289`, `1.21 GB` BF16, Apache-2.0)

## Reproduction

See [`packing/README.md`](packing/README.md) to regenerate `program/llm.loom` and repack weights from the pinned upstream checkpoint.
