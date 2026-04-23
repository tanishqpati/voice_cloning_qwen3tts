"""Local Qwen3-TTS voice-cloning dashboard (Gradio, Apple Silicon MPS)."""

import time
from datetime import datetime

import gradio as gr
import numpy as np
import torch
from qwen_tts import Qwen3TTSModel

from config import MODEL_ID

if torch.cuda.is_available():
    DEVICE, DTYPE, ATTN = "cuda:0", torch.bfloat16, "flash_attention_2"
elif torch.backends.mps.is_available():
    DEVICE, DTYPE, ATTN = "mps", torch.float32, "sdpa"
else:
    DEVICE, DTYPE, ATTN = "cpu", torch.float32, "sdpa"


_STARTUP_LOG: list[str] = []


def _log_line(msg: str) -> str:
    line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    return line


_STARTUP_LOG.append(_log_line(f"loading {MODEL_ID} on {DEVICE} ({DTYPE}) …"))
_t0 = time.time()
model = Qwen3TTSModel.from_pretrained(
    MODEL_ID,
    dtype=DTYPE,
    attn_implementation=ATTN,
    device_map=DEVICE,
)
_STARTUP_LOG.append(_log_line(f"model ready in {time.time() - _t0:.1f}s."))

LANGUAGES = [
    "Auto", "English", "Chinese", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
]


def clone_voice(ref_audio, ref_text, target_text, language,
                seed, top_p, max_new_tokens):
    """Generator: yields (log_text, audio_or_None) as work progresses."""
    log: list[str] = []

    def step(msg: str):
        log.append(_log_line(msg))
        return "\n".join(log)

    if ref_audio is None:
        raise gr.Error("Record or upload a reference clip (5–15s clean speech).")
    if not ref_text or not ref_text.strip():
        raise gr.Error("Provide the transcript of the reference audio.")
    if not target_text or not target_text.strip():
        raise gr.Error("Provide the target text to synthesize.")

    t_total = time.time()
    yield step("inputs validated. preprocessing reference audio …"), None

    t_pre = time.time()
    sr_in, wav = ref_audio
    orig_shape = wav.shape
    orig_dtype = wav.dtype
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.dtype != np.float32:
        wav = wav.astype(np.float32) / np.iinfo(orig_dtype).max
    dur = len(wav) / float(sr_in)
    pre_elapsed = time.time() - t_pre

    yield step(
        f"ref: shape={orig_shape}, dtype={orig_dtype}, {sr_in} Hz, {dur:.2f}s → mono float32 "
        f"(preprocess {pre_elapsed * 1000:.0f} ms)"
    ), None

    if seed is not None and str(seed).strip() != "":
        torch.manual_seed(int(seed))
        yield step(f"seed set: {int(seed)}"), None

    gen_kwargs = {"top_p": float(top_p), "max_new_tokens": int(max_new_tokens)}
    yield step(
        f"generating: lang={language}, target_chars={len(target_text.strip())}, "
        f"top_p={top_p}, max_new_tokens={int(max_new_tokens)} …"
    ), None

    t_inf = time.time()
    wavs, sr_out = model.generate_voice_clone(
        text=target_text.strip(),
        language=language,
        ref_audio=(wav, sr_in),
        ref_text=ref_text.strip(),
        **gen_kwargs,
    )
    inf_elapsed = time.time() - t_inf

    out = wavs[0]
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    out_dur = len(out) / float(sr_out)
    total_elapsed = time.time() - t_total

    yield step(
        f"inference {inf_elapsed:.2f}s · output {out_dur:.2f}s @ {sr_out} Hz · "
        f"rtf={inf_elapsed / max(out_dur, 1e-6):.2f}"
    ), (sr_out, out)
    yield step(
        f"TOTAL {total_elapsed:.2f}s (preprocess {pre_elapsed * 1000:.0f} ms + "
        f"inference {inf_elapsed:.2f}s + overhead "
        f"{(total_elapsed - inf_elapsed - pre_elapsed) * 1000:.0f} ms)"
    ), (sr_out, out)


with gr.Blocks(title="Qwen3-TTS Voice Cloning (local)") as demo:
    gr.Markdown(
        f"# Qwen3-TTS Voice Cloning\n"
        f"**Model:** `{MODEL_ID}` · **Device:** `{DEVICE}` · **dtype:** `{DTYPE}`\n\n"
        "Record or upload a **5–15s clean** reference clip, type its transcript, "
        "type the target text, then click **Generate**."
    )
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Reference voice")
            ref_audio = gr.Audio(
                sources=["microphone", "upload"],
                type="numpy",
                label="Reference (mic or file)",
            )
            ref_text = gr.Textbox(
                label="Reference transcript",
                placeholder="Exact words spoken in the reference clip.",
                lines=3,
            )
        with gr.Column():
            gr.Markdown("### Target")
            target_text = gr.Textbox(
                label="Text to synthesize",
                placeholder="What the cloned voice should say.",
                lines=6,
            )
            language = gr.Dropdown(
                choices=LANGUAGES, value="Auto", label="Language",
            )

    with gr.Accordion("Advanced", open=False):
        with gr.Row():
            seed = gr.Number(label="Seed (blank = random)", value=None, precision=0)
            top_p = gr.Slider(0.1, 1.0, value=0.9, step=0.05, label="top_p")
            max_new_tokens = gr.Slider(
                256, 4096, value=2048, step=128, label="max_new_tokens",
            )

    btn = gr.Button("Generate cloned voice", variant="primary")
    out_audio = gr.Audio(
        label="Cloned output",
        type="numpy",
        autoplay=True,
    )
    log_box = gr.Textbox(
        label="Logs",
        value="\n".join(_STARTUP_LOG),
        lines=10,
        max_lines=20,
        interactive=False,
        autoscroll=True,
    )

    BTN_IDLE = "Generate cloned voice"
    BTN_BUSY = "Generating… (do not refresh)"

    btn.click(
        lambda: gr.update(value=BTN_BUSY, interactive=False),
        outputs=btn,
    ).then(
        clone_voice,
        inputs=[ref_audio, ref_text, target_text, language,
                seed, top_p, max_new_tokens],
        outputs=[log_box, out_audio],
    ).then(
        lambda: gr.update(value=BTN_IDLE, interactive=True),
        outputs=btn,
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", show_error=True)
