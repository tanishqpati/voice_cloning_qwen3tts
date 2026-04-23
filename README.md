# voice_cloning_qwen3tts

Local voice-cloning dashboard powered by [Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS).
Record or upload a short reference clip, provide its transcript and the target text,
and the app generates speech in the cloned voice — 100% offline.

## Hardware

- Apple Silicon (M1/M2/M3/M4) via **PyTorch MPS**, or NVIDIA CUDA, or CPU fallback.

## Switching model size

Default is **0.6B** (~1.3 GB, fast on 16 GB M1). Edit `config.py`:

```python
ACTIVE_MODEL = "0.6b"   # or "1.7b"
```

Or override per-run without editing:

```bash
QWEN3_TTS_MODEL=Qwen/Qwen3-TTS-12Hz-1.7B-Base python app.py
```

Use **1.7b** for higher quality when you have ≥24 GB RAM or CUDA.

## Setup

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860. First launch downloads the model into `~/.cache/huggingface/`.

## Usage

1. **Reference voice** — record (5–15s clean speech) or upload a WAV/MP3.
2. **Reference transcript** — the exact words spoken in the clip.
3. **Target text** — what the cloned voice should say.
4. **Language** — `Auto` works for most cases; pick explicitly for mixed-script text.
5. **Generate** — playback + download appear in the output panel.

### Advanced knobs

- `seed` — reproducible output; leave blank for varied results.
- `top_p` — nucleus sampling (default 0.9).
- `max_new_tokens` — raise for long target text.

## Supported languages

Auto, English, Chinese, Japanese, Korean, German, French, Russian, Portuguese, Spanish, Italian.

## Notes

- No telemetry, no network calls after the initial model download.
- FlashAttention 2 is CUDA-only; on macOS the app uses PyTorch SDPA automatically.
- MPS voice-clone requires `float32` (the app sets this automatically).
