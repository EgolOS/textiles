# VoxCPM2 (`wenis/voxcpm2`)

Native Loom `speech` v2 package for [`openbmb/VoxCPM2`](https://huggingface.co/openbmb/VoxCPM2) (Apache-2.0, pinned SHA `7936080b41163874f38610f46f438e2c0757f9fd`) on **AMD Strix Halo (`gfx1151`)**.

## Supported Capabilities (`POST /v1/audio/speech` + `POST /v1/audio/voices`)

- **48 kHz Mono Studio Audio** (streaming 160 ms / 7,680-sample blocks via strictly causal `AudioVAEV2`)
- **Zero-Shot TTS & Voice Design** (`voice="default"`): pass `(Voice description)Dialogue text` directly in `input`, or pass the voice/acting description in `instructions`.
- **Controllable Voice Cloning** (`POST /v1/audio/voices` → `voice="<id>"`): upload any WAV/MP3/FLAC/PCM clip up to **30.72 s** (491,520 samples at 16 kHz; longer clips are rejected with HTTP 400) once (auto-mixed to mono & anti-aliased Hann-windowed sinc resampled to 16 kHz, then GPU-encoded into a resident conditioning slot); steer delivery with `instructions` (plain text style prompt or JSON `{"style": "...", "cfg_value": 2.0, "steps": 10}`).
- **Ultimate Cloning (Ref + Continuation)**: pass `instructions='{"prompt_text": "<transcript of uploaded clip>", "mode": "ultimate"}'` (or `"continuation"`) to reproduce exact cadence, breathing, and emotional nuance.
- **30 Languages** auto-detected from text (including CJK single-character expansion matching `VoxCPM2Tokenizer`; prompts exceeding **511 tokens** after CJK expansion, including `prompt_text` in continuation mode, are rejected with HTTP 400).
- **Continuous Batched Decode (`B = 1..8`)**: up to 8 independent utterances (arbitrarily mixing Voice Design, Zero-Shot, Controllable Cloning, and Ultimate Cloning) step concurrently through shared weights with dynamic slot refill.

## Download the prepared package

[peonist-ai/voxcpm2-loom](https://huggingface.co/peonist-ai/voxcpm2-loom) holds the program with its weights already prepared (Apache-2.0). It needs no PyTorch.

```bash
hf download peonist-ai/voxcpm2-loom --local-dir "$HOME/models/voxcpm2-pkg"
```

Then go to [Run on halogen](#run-on-halogen).

## Prepare the weights yourself (optional)

`prepare_weights.py` requires PyTorch (CPU is sufficient), `safetensors`, and `numpy`. It keeps the 4.58 GB BF16 `model.safetensors` untouched (zero-copy) and writes `parameter/audiovae_v2_cl.safetensors`, `parameter/tokenizer_voxcpm2.json`, and `voice/default_voice.pcm`.

```bash
hf download openbmb/VoxCPM2 \
  --revision 7936080b41163874f38610f46f438e2c0757f9fd \
  --local-dir "$HOME/models/voxcpm2-hf"

cp -r programs/wenis/voxcpm2 "$HOME/models/voxcpm2-pkg"
python3 "$HOME/models/voxcpm2-pkg/prepare_weights.py" \
  --hf-dir "$HOME/models/voxcpm2-hf" \
  --pkg-dir "$HOME/models/voxcpm2-pkg"
```

## Run on halogen

Mount the prepared package directory as `HALOGEN_CHECKPOINT` (requires `halogen-flash-server` `0.25.0` or newer):

```bash
podman run --rm --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt seccomp=unconfined -p 127.0.0.1:8731:8731 \
  -v "$HOME/models/voxcpm2-pkg:/models/package:ro" \
  -e HALOGEN_CHECKPOINT=/models/package \
  ghcr.io/peonist-ai/halogen-flash-server:latest
```

### Voice Design / Zero-Shot TTS (`POST /v1/audio/speech`)

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "wenis/voxcpm2",
    "voice": "default",
    "input": "Good morning! Welcome to forty-eight kilohertz studio audio.",
    "instructions": "A warm, cheerful young narrator",
    "response_format": "wav"
  }' -o speech.wav
```

### Runtime Voice Upload & Cloning (`POST /v1/audio/voices`)

```bash
curl -sS -X POST http://127.0.0.1:8731/v1/audio/voices \
  -F "id=my_voice" \
  -F "file=@reference.wav"

curl -sS -X POST http://127.0.0.1:8731/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{
    "model": "wenis/voxcpm2",
    "voice": "my_voice",
    "input": "Hold the line! Do not let them breach the gate!",
    "instructions": "Urgent and intense",
    "response_format": "wav"
  }' -o cloned.wav

# Release the uploaded voice slot when done:
curl -sS -X POST http://127.0.0.1:8731/v1/audio/voices/remove \
  -H "Content-Type: application/json" \
  -d '{"id": "my_voice"}'
```

## Measured Performance (AMD Strix Halo, `gfx1151`)

3-run warm medians (48 kHz mono, 160 ms streaming blocks, `steps=10`, `cfg_value=2.0`, unmodified BF16 weights):

- **Cold JIT load:** `~386 ms`
- **Voice upload (16 kHz WAV, 4.16 s):** `90.9 ms` (`10.1×` faster than PyTorch ROCm)

| Mode | Audio (s) | PyTorch ROCm RTF | Loom `gfx1151` TTFA | Loom `gfx1151` RTF | Speedup vs PyTorch | Step-0 Cos |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Voice Design** | 4.96 | 1.083 | **118.4 ms** | **0.3396** (`2.94× RT`) | **3.19×** | 0.9568 |
| **Controllable Clone** | 2.40 | 1.094 | **146.9 ms** | **0.3670** (`2.72× RT`) | **2.98×** | **0.9987** |
| **Ultimate Clone** | 4.48 | 1.090 | **159.1 ms** | **0.3510** (`2.85× RT`) | **3.11×** | **0.9996** |

| Continuous Batching Workload | Concurrency | Total Audio | Wall Time | Aggregate RTF | Throughput |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **8-job mixed-mode** (4 modes, EN+ZH) | `B = 1` | 85.76 s | 28.40 s | **0.3312** | **3.02× RT** |
| **8-job mixed-mode** (4 modes, EN+ZH) | `B = 8` | 87.04 s | 9.09 s | **0.1044** | **9.58× RT** |
| **24-job audiobook queue** | `B = 8` | 286.24 s | 26.07 s | **0.0911** | **10.98× RT** |
