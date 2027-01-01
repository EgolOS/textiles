# FLUX.3 Image Klein (`wenis/flux-3-image-klein`)

Native Loom `image` v2 program for Black Forest Labs' **FLUX.3 Image Klein** (`black-forest-labs/flux-3-image-klein`, distilled flow-map, `CFG = 1.0`, default 16 steps), supporting both text-to-image (`POST /v1/images/generations`) and multi-reference image editing (`POST /v1/images/edits`) out of the box on **AMD Strix Halo (`gfx1151`)**.

## Architecture

- **Stage 0 — Text Encoder (`program/qwen3_vl_encoder.loom`):** Prefill-only `Qwen3-VL-4B-Instruct` text backbone (layers `0..31`, hidden `2560`, 32Q/8KV GQA, QK-Norm, RoPE `theta = 5e6`, `pad position_id = 1`). Wraps prompts in the Qwen3-VL chat template, right-pads to a multiple of `80` tokens, and concatenates hidden states from layers `[4, 8, 12, 16, 20, 24, 28, 32]` into `[S_txt, 20480]` BF16. Consumes the upstream BF16 shards **zero-copy**.
- **Stage 1 — Flow-Map DiT (`program/flux3_dit.loom`):** `Flux3Transformer2DModel` (~5.55B BF16, 5 per-mode blocks + 28 joint single blocks, `D = 3072`, 24 heads × 128, 4D axial RoPE `(t, h, w, l)` with `image_rope_scale = 0.5`, configurable `steps` `1..50` flow-map schedule with `shift = 6.93`, Philox4x32-10 Box-Muller RNG). Includes both `@flux3_dit_sample` (T2I) and `@flux3_dit_sample_i2i` (full multi-reference `[TEXT, IMAGE, REFS]` conditioning with `emb_in.image_cond`, `content_mode_blocks.image_cond.0..4`, `early/single_stream_modulations.image_cond`, and 4D RoPE `l = -(1 + ref_idx)`). Optimized with `128×128` 8-wave K64 register-read-ahead BF16 WMMA GEMMs (`program/gemm_kernels.loom`), 8-wave K32 read-ahead channel-major-V FlashAttention with exact per-column tail masking, and fused vectorized Q+K RMSNorm + 4D RoPE. Consumes `model.safetensors` **zero-copy**.
- **Stage 2 — FLUX.2 VAE Decoder & Encoder (`program/flux2_vae.loom`):** Full FLUX.2 32-channel (`2×2`-packed 128-channel) `AutoencoderKLFlux2` decoder (`@flux2_vae_decode`) and encoder (`@flux2_vae_encode`) with BN denormalization / normalization, 2-pass parallel F32 GroupNorm + SiLU, online-softmax 8-wave F32 mid self-attention, `64×128` 4-wave K32 BF16-WMMA `Conv3x3` (both stride-1 and stride-2 asymmetric-pad `(0, 1, 0, 1)` downsample) with exact F32 accumulation + LDS epilogue + F32 bias/residual, and fused RGBA8 I/O.
- **Supported Geometry & Controls:** Any `(height, width)` in `[128, 2048]` that is a multiple of `16` (including odd multiples of `16` such as `528×528` as well as `512×512`, `768×768`, `1024×768`, `1024×1024`, `1280×768`), configurable denoising steps via `execution.options` (`{"steps": 1..50}`, default `16`), deterministic 64-bit `seed`, native `[y_min, x_min, y_max, x_max]` bounding-box layout prompts on a `0..1000` grid, and clean `HTTP 400` validation for unregistered `loras`.

## Verified Benchmarks (AMD Strix Halo — Radeon 8060S, `gfx1151`)

Measured as 3-run warm medians (after 1 warmup run) against PyTorch `2.11.0+rocm7.14.0` BF16 on the same machine (`S_txt = 160` for T2I, `S_txt = 80` for I2I):

| Workload | Stage | PyTorch ROCm BF16 | Loom Pre-Opt | **Loom Post-Opt** | Speedup vs PyTorch |
|---|---|---:|---:|---:|---:|
| **T2I `512×512` (16-step)** | Stage 0: Qwen3-VL-4B TE | `123.9 ms` | `81.7 ms` | **`81.7 ms`** | **1.52×** |
| | Stage 1: Flux3 DiT16 | `10,853.5 ms` | `7,426.4 ms` | **`5,949.6 ms`** | **1.82×** |
| | Stage 2: FLUX.2 VAE Dec | `222.5 ms` | `723.3 ms` | **`231.8 ms`** | 0.96× |
| | **Total End-to-End** | **`11,197.6 ms` (`11.20 s`)** | **`7,924.4 ms` (`7.92 s`)** | **`6,205.5 ms` (`6.21 s`)** | **1.80×** |
| **T2I `1024×1024` (16-step)** | Stage 0: Qwen3-VL-4B TE | `124.9 ms` | `81.7 ms` | **`81.7 ms`** | **1.53×** |
| | Stage 1: Flux3 DiT16 | `61,949.0 ms` | `27,026.7 ms` | **`22,993.7 ms`** | **2.69×** |
| | Stage 2: FLUX.2 VAE Dec | `1,305.3 ms` | `3,050.7 ms` | **`1,089.9 ms`** | **1.20×** |
| | **Total End-to-End** | **`63,358.3 ms` (`63.36 s`)** | **`29,672.9 ms` (`29.67 s`)** | **`24,094.5 ms` (`24.09 s`)** | **2.63×** |
| **T2I `512×512` (`steps: 8`)** | Total End-to-End (`options.steps=8`) | — | — | **`3,295.7 ms` (`3.30 s`)** | — |
| **T2I `528×528` (odd mul-16)** | Total End-to-End (16-step) | — | — | **`6,566.3 ms` (`6.57 s`)** | — |
| **I2I `512×512` (`REFS = 1`)** | FLUX.2 VAE Encoder | `1,291.2 ms` | — | **`110.2 ms`** | **11.7×** |
| | VAE-Enc + Flux3 DiT16 (`REFS=1`) | `143,467.3 ms` (`143.47 s`) | — | **`10,596.8 ms` (`10.60 s`)** | **13.5×** |
| | VAE-Enc + DiT16 + VAE-Dec E2E | — | — | **`10,861.3 ms` (`10.86 s`)** | — |

- **Cold JIT compile:** `242–246 ms` (`0.24 s`)
- **Weight activation:** `861–977 ms`
- **Committed GPU weights:** `16.01 GiB` (vs `30.98 GB` PyTorch ROCm peak GPU memory)
- **Determinism:** 100% bit-identical RGBA8/PNG output across repeated runs for the same `(prompt, size, seed)`.

### Stage-by-Stage Numerical Parity (vs PyTorch ROCm BF16 / F32 Goldens)

| Stage / Mode | Metric | Acceptance Bar | Verified Result |
|---|---|---|---:|
| Stage 0: Qwen3-VL-4B TE (`S_txt = 160`) | Cosine similarity | `>= 0.999` | **`0.999996`** (`nans = 0`) |
| Stage 1: Flux3 DiT16 T2I (`512×512`, injected noise) | Cosine similarity | `>= 0.990` | **`0.996560`** (`nans = 0`) |
| Stage 1: Flux3 DiT16 T2I (`1024×1024`, injected noise) | Cosine similarity | `>= 0.990` | **`0.990892`** (`nans = 0`) |
| Stage 1: Flux3 DiT8 T2I (`512×512`, `steps = 8`) | Cosine similarity | `>= 0.990` | **`0.990372`** (`nans = 0`) |
| Stage 2: FLUX.2 VAE Decode (`512×512`, golden latents) | PSNR (RGBA8) | `>= 40.0 dB` | **`60.96 dB`** (`MAE = 0.05/255`, `alpha = 255`) |
| Stage 2: FLUX.2 VAE Decode (`1024×1024`, golden latents) | PSNR (RGBA8) | `>= 40.0 dB` | **`61.82 dB`** (`MAE = 0.04/255`, `alpha = 255`) |
| Stage 2: FLUX.2 VAE Decode (`528×528`, odd mul-16) | PSNR (RGBA8) | `>= 40.0 dB` | **`62.52 dB`** (`MAE = 0.036/255`, `alpha = 255`) |
| FLUX.2 VAE Encoder (`512×512`, RGBA8 → BN latents) | Cosine similarity | `>= 0.999` | **`0.999996`** (`MAE = 0.00184`, `nans = 0`) |
| Full I2I (`REFS = 1`, `512×512`, VAE-Enc + DiT16) | Latent cosine / E2E PNG PSNR | `>= 0.990` / `>= 40 dB` | **`0.999913`** / **`50.92 dB`** (`nans = 0`, `alpha = 255`) |

## Download the prepared package

[peonist-ai/flux-3-image-klein-loom](https://huggingface.co/peonist-ai/flux-3-image-klein-loom) holds the program with its weights already prepared under the **FLUX Kommunity License 1.0** (1-click auto-gated). Accept the license on the model page, log in with `hf auth login`, and download with no PyTorch required:

```bash
hf download peonist-ai/flux-3-image-klein-loom --local-dir "$HOME/models/flux3-klein-pkg"
```

Then go to [Run on halogen](#run-on-halogen).

## Prepare the weights yourself (optional)

1. Accept the **FLUX Kommunity License 1.0** on Hugging Face for [`black-forest-labs/flux-3-image-klein`](https://huggingface.co/black-forest-labs/flux-3-image-klein) and download the pinned revision `3b767ff9b5261d71645e2ec49d87d298d955238d` into `weights/` inside the package directory (~20.3 GB):

```bash
hf download black-forest-labs/flux-3-image-klein \
  --revision 3b767ff9b5261d71645e2ec49d87d298d955238d \
  --local-dir ./weights \
  --include "model.safetensors" "ae.safetensors" \
            "text_encoder/model-00001-of-00002.safetensors" \
            "text_encoder/model-00002-of-00002.safetensors" \
            "text_encoder/tokenizer.json"
```

2. Prepare the channels-last FLUX.2 VAE parameter files (`parameter/vae_decoder_cl.safetensors`, ~198.5 MB, and `parameter/vae_encoder_cl.safetensors`, ~137.7 MB). The `default` preset needs both files, for text-to-image as well as editing. The ~20.0 GB text encoder and DiT shards remain 100% untouched (zero-copy):

```bash
python3 prepare_weights.py --hf-dir ./weights --out-dir ./parameter
```

## Run on halogen

Mount the prepared package directory as `HALOGEN_CHECKPOINT` (requires `halogen-flash-server` `0.25.0` or newer). The single `default` preset uses Loom `image` v2 and serves both `/v1/images/generations` and `/v1/images/edits` with per-request `steps` (1–50) and no extra flags:

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v "$HOME/models/flux3-klein-pkg:/models/package:ro" \
  -e HALOGEN_CHECKPOINT=/models/package \
  ghcr.io/peonist-ai/halogen-flash-server:latest
```

### Standard Generation (`1024×1024`)

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "wenis/flux-3-image-klein",
    "prompt": "Studio product photograph of a handcrafted brass and dark walnut mechanical espresso machine resting on a honed gray slate countertop, warm softbox key light, shallow depth of field.",
    "size": "1024x1024",
    "seed": 42,
    "response_format": "b64_json"
  }' | jq -r '.data[0].b64_json' | base64 -d > espresso_1024.png
```

### Image Editing / Multi-Reference (`POST /v1/images/edits`)

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/images/edits \
  -F "image=@reference.png" \
  -F "prompt=Restyle the object in brushed copper under warm studio rim lighting" \
  -F "size=1024x1024" \
  -F "steps=16" \
  -F "seed=42" \
  -F "response_format=b64_json" \
  | jq -r '.data[0].b64_json' | base64 -d > edited_1024.png
```

### Bounding-Box Orthographic Turnaround Sheet (`1024×768`)

FLUX.3 Image Klein natively supports normalized `[y_min, x_min, y_max, x_max]` bounding boxes on a `0..1000` grid inside the prompt:

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/images/generations \
  -H "Content-Type: application/json" \
  -d '{
    "model": "wenis/flux-3-image-klein",
    "prompt": "Clean 3D game-art orthographic turnaround concept sheet of a hard-surface sci-fi tactical pilot helmet in matte gunmetal titanium with brushed steel edges, weathered amber-gold reflective visor, subtle orange stenciled markings, and compact side communication pods, evenly lit on a flat neutral mid-gray studio background. At [30, 50, 105, 950], crisp white uppercase sans-serif header title reading \"MK-IV VANGUARD PILOT HELMET — ORTHOGRAPHIC TURNAROUND\" with a thin horizontal rule underneath. At [145, 35, 815, 335], orthographic straight-on front view of the helmet centered and facing forward. At [145, 350, 815, 650], orthographic 90-degree left side profile view of the exact same helmet facing left at identical scale and vertical alignment. At [145, 665, 815, 965], three-quarter hero view of the exact same helmet at matching scale. At [835, 90, 915, 280], clean white sans-serif label reading \"FRONT VIEW\". At [835, 405, 915, 595], clean white sans-serif label reading \"SIDE PROFILE\". At [835, 720, 915, 910], clean white sans-serif label reading \"3/4 HERO VIEW\".",
    "size": "1024x768",
    "seed": 1234,
    "response_format": "b64_json"
  }' | jq -r '.data[0].b64_json' | base64 -d > turnaround_1024x768.png
```
