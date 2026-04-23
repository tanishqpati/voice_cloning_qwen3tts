"""Runtime config for the Qwen3-TTS dashboard.

Change ACTIVE_MODEL to switch model size. Env var QWEN3_TTS_MODEL overrides this
at runtime (useful for one-off runs).
"""

import os

MODELS = {
    "0.6b": "Qwen/Qwen3-TTS-12Hz-0.6B-Base",  # ~1.3 GB, fast on M1
    "1.7b": "Qwen/Qwen3-TTS-12Hz-1.7B-Base",  # ~3.5 GB, higher quality
}

ACTIVE_MODEL = "0.6b"  # ← change to "1.7b" to swap back

MODEL_ID = os.environ.get("QWEN3_TTS_MODEL") or MODELS[ACTIVE_MODEL]
