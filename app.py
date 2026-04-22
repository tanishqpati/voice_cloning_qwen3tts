"""Local Qwen3-TTS voice-cloning dashboard (Gradio, Apple Silicon MPS)."""

import os

import gradio as gr
import numpy as np
import torch
from qwen_tts import Qwen3TTSModel

MODEL_ID = os.environ.get("QWEN3_TTS_MODEL", "Qwen/Qwen3-TTS-12Hz-1.7B-Base")

if torch.cuda.is_available():
    DEVICE, DTYPE, ATTN = "cuda:0", torch.bfloat16, "flash_attention_2"
elif torch.backends.mps.is_available():
    DEVICE, DTYPE, ATTN = "mps", torch.float32, "sdpa"
else:
    DEVICE, DTYPE, ATTN = "cpu", torch.float32, "sdpa"

print(f"[qwen3-tts] loading {MODEL_ID} on {DEVICE} ({DTYPE}) …")
model = Qwen3TTSModel.from_pretrained(
    MODEL_ID,
    dtype=DTYPE,
    attn_implementation=ATTN,
    device_map=DEVICE,
)
print("[qwen3-tts] model ready.")

LANGUAGES = [
    "Auto", "English", "Chinese", "Japanese", "Korean", "German",
    "French", "Russian", "Portuguese", "Spanish", "Italian",
]


def clone_voice(ref_audio, ref_text, target_text, language,
                seed, top_p, max_new_tokens):
    if ref_audio is None:
        raise gr.Error("Record or upload a reference clip (5–15s clean speech).")
    if not ref_text or not ref_text.strip():
        raise gr.Error("Provide the transcript of the reference audio.")
    if not target_text or not target_text.strip():
        raise gr.Error("Provide the target text to synthesize.")

    sr_in, wav = ref_audio
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.dtype != np.float32:
        wav = wav.astype(np.float32) / np.iinfo(wav.dtype).max

    if seed is not None and str(seed).strip() != "":
        torch.manual_seed(int(seed))

    gen_kwargs = {"top_p": float(top_p), "max_new_tokens": int(max_new_tokens)}

    wavs, sr_out = model.generate_voice_clone(
        text=target_text.strip(),
        language=language,
        ref_audio=(wav, sr_in),
        ref_text=ref_text.strip(),
        **gen_kwargs,
    )
    out = wavs[0]
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    return (sr_out, out)


with gr.Blocks(title="Qwen3-TTS Voice Cloning (local)") as demo:
    gr.Markdown(
        f"# Qwen3-TTS Voice Cloning\n"
        f"**Model:** `{MODEL_ID}` · **Device:** `{DEVICE}`\n\n"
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
        show_download_button=True,
        autoplay=True,
    )

    btn.click(
        clone_voice,
        inputs=[ref_audio, ref_text, target_text, language,
                seed, top_p, max_new_tokens],
        outputs=out_audio,
    )


if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", show_error=True)
