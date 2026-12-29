# Cohere Transcribe 2.0 (`wenis/cohere-transcribe-2-0`)

Native Loom `recognition` v1 package for [`CohereLabs/cohere-transcribe-2.0`](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) (Apache-2.0, pinned SHA `e7a14c47621a0b2f905fe22e42f601ac0e218201`) on **AMD Strix Halo (`gfx1151`)**.

## Pipeline Architecture

- **Stage 0 (`program/featurizer_subsampler.loom` + `program/encoder.loom`):**
  1. GPU preemphasis (`0.97`), 512-pt centered Hann STFT (`win=400, hop=160`), 128-bin Slaney log-mel (`log(pow + 2^-24)`), masked per-bin mean/std normalization (`eps=1e-5`).
  2. 3-layer stride-2 2D depthwise-separable Conv subsampler (`1->256->256->256`, `SiLU`) + `Linear(4096 -> 1280)`.
  3. 48-layer Macaron FastConformer (`H=1280, I=3840, 8H×D160`, BF16 WMMA tiled GEMMs, per-head QK-RMSNorm + half-split RoPE, bidirectional masked self-attention, GLU + BN-folded k=9 depthwise Conv1d + SiLU).
  4. Final RMSNorm → `encoder_bridge` (`1280 -> 1024`) → precomputed cross-attention `K`/`V` for all 8 decoder layers.
- **Stage 1 & 2 (`program/decoder.loom`):** 8-layer GQA (`8Q/4KV, H=1024, I=3072, D=128`) autoregressive greedy decoder with tied `16384×1024` LM head (up to 512 tokens per chunk).
- **Control (`program/control.loom`):** Buffers 16 kHz mono F32 PCM up to EOF (or 35 s energy-quiet split for clips >35 s up to 60 s), selects `language` (auto or any of the 14 supported languages) and `transcript_mode` (`verbatim` by default; `clean` when `prompt` starts with `"clean"`), and emits a finalized Loom `recognition` v1 transcript packet.

## Download the prepared package

[peonist-ai/cohere-transcribe-2-0-loom](https://huggingface.co/peonist-ai/cohere-transcribe-2-0-loom) holds the program with its weights already prepared (Apache-2.0). It needs no PyTorch.

```bash
hf download peonist-ai/cohere-transcribe-2-0-loom --local-dir "$HOME/models/cohere-transcribe-pkg"
```

Then go to [Run on halogen](#run-on-halogen).

## Prepare the weights yourself (optional)

`prepare_weights.py` requires PyTorch (CPU is sufficient), `safetensors`, and `numpy`. It analytically folds encoder `BatchNorm1d` into depthwise convs in FP64 → BF16, embeds exact FP32 Slaney mel/Hann tables into `parameter/cohere_asr2_bf16.safetensors`, and copies `tokenizer.json`.

```bash
hf download CohereLabs/cohere-transcribe-2.0 \
  --revision e7a14c47621a0b2f905fe22e42f601ac0e218201 \
  --local-dir "$HOME/models/cohere-transcribe-hf"

cp -r programs/wenis/cohere-transcribe-2-0 "$HOME/models/cohere-transcribe-pkg"
python3 "$HOME/models/cohere-transcribe-pkg/prepare_weights.py" \
  --hf-dir "$HOME/models/cohere-transcribe-hf" \
  --pkg-dir "$HOME/models/cohere-transcribe-pkg"
```

## Run on halogen

Mount the prepared package directory as `HALOGEN_CHECKPOINT` (requires `halogen-flash-server` `0.25.0` or newer):

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v "$HOME/models/cohere-transcribe-pkg:/models/package:ro" \
  -e HALOGEN_CHECKPOINT=/models/package \
  ghcr.io/peonist-ai/halogen-flash-server:latest
```

Transcribe audio via `POST /v1/audio/transcriptions`:

```bash
# Verbatim mode (English):
curl -sS -X POST http://127.0.0.1:8731/v1/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "model=wenis/cohere-transcribe-2-0" \
  -F "language=en"

# Clean mode (prompt starts with "clean") or auto-detect language (omit language):
curl -sS -X POST http://127.0.0.1:8731/v1/audio/transcriptions \
  -F "file=@sample.wav" \
  -F "model=wenis/cohere-transcribe-2-0" \
  -F "prompt=clean"
```

## Measured Performance (AMD Strix Halo, `gfx1151`, Lossless BF16)

| Clip Duration | PyTorch BF16 (ROCm) | Loom (Tuned) | Speedup |
| :--- | ---: | ---: | ---: |
| 10.02 s (35 tok) | `333.5 ms` (`30.0× RTFx`) | **`97.0 ms` (`103.3× RTFx`)** | **3.44×** |
| 20.00 s (70 tok) | `635.6 ms` (`31.5× RTFx`) | **`177.1 ms` (`112.9× RTFx`)** | **3.59×** |
| 25.68 s (63 tok) | `612.9 ms` (`41.9× RTFx`) | **`191.9 ms` (`133.8× RTFx`)** | **3.19×** |
| 35.00 s (101 tok) | `950.9 ms` (`36.8× RTFx`) | **`289.9 ms` (`120.7× RTFx`)** | **3.28×** |
| 41.70 s (2-chunk quiet split) | — | **`309.9 ms` (`134.6× RTFx`)** | — |

- **Cold JIT load:** `~81 ms`
- **Decode speed:** `539–635 tok/s` lossless BF16
