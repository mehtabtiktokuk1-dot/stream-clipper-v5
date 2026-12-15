#!/usr/bin/env python3
"""Gradio front end for Stream Clipper v5. Run locally or from Google Colab."""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import gradio as gr

ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = Path(os.getenv("STREAM_CLIPPER_OUTPUT", ROOT / "output")).resolve()
WORK_ROOT = Path(os.getenv("STREAM_CLIPPER_WORK", ROOT / "work" / "runs")).resolve()
CACHE_ROOT = Path(os.getenv("CACHE_DIR", ROOT / "work" / "cache")).resolve()
OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
WORK_ROOT.mkdir(parents=True, exist_ok=True)
CACHE_ROOT.mkdir(parents=True, exist_ok=True)

STYLES = ["viral", "gaming_pro", "chaos", "cinematic", "podcast_pro", "noir", "clean", "esports", "editorial", "reaction"]
LAYOUTS = ["auto", "split", "pip", "podcast_split", "speaker_track", "crop", "fill"]
CAPTION_STYLES = ["hormozi", "kinetic", "karaoke", "neon", "boxed", "minimal"]


def _clean_key(value: str) -> str:
    return str(value or "").strip()


def _run_job(
    url, upload, mode, niche, num_clips, clip_len, min_len, max_len,
    style, layout, caption_style, facecam, resolution, quality, analysis_level,
    whisper_model, language, start, end, music_file, music_volume,
    use_cold_open, trim_silence, censor, workers,
    gemini_key, openai_key, groq_key, anthropic_key,
):
    source = _clean_key(upload) or _clean_key(url)
    if not source:
        yield "Add a video URL or upload a local video file.", [], None
        return

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = OUTPUT_ROOT / f"job_{stamp}"
    work_dir = WORK_ROOT / f"job_{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    args = [
        sys.executable, str(ROOT / "clipper.py"),
        "--url", source, "--mode", str(mode), "--niche", str(niche),
        "--num-clips", str(int(num_clips)), "--clip-len", str(int(clip_len)),
        "--min-len", str(int(min_len)), "--max-len", str(int(max_len)),
        "--style", str(style), "--layout", str(layout), "--caption-style", str(caption_style),
        "--facecam", str(facecam), "--resolution", str(resolution), "--quality", str(quality),
        "--analysis-level", str(analysis_level), "--whisper-model", str(whisper_model),
        "--language", str(language or "auto"), "--workers", str(int(workers)),
        "--music-volume", str(float(music_volume)), "--cache-dir", str(CACHE_ROOT), "--out", str(out_dir),
        "--cold-open", "true" if use_cold_open else "false",
        "--trim-silence", "true" if trim_silence else "false",
        "--censor", "true" if censor else "false",
    ]
    if start.strip():
        args += ["--start", start.strip()]
    if end.strip():
        args += ["--end", end.strip()]
    if music_file:
        args += ["--music-file", str(music_file)]

    env = os.environ.copy()
    env.update({
        "WORK_DIR": str(work_dir),
        "CACHE_DIR": str(CACHE_ROOT),
        "OUT_DIR": str(out_dir),
        "MODELS_DIR": os.getenv("MODELS_DIR", str(ROOT / "models")),
    })
    for env_name, value in (
        ("GEMINI_API_KEY", gemini_key), ("OPENAI_API_KEY", openai_key),
        ("GROQ_API_KEY", groq_key), ("ANTHROPIC_API_KEY", anthropic_key),
    ):
        if _clean_key(value):
            env[env_name] = _clean_key(value)

    yield f"Starting Stream Clipper v5…\nOutput folder: {out_dir}\n", [], None
    try:
        proc = subprocess.Popen(
            args, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        lines = []
        assert proc.stdout is not None
        for line in proc.stdout:
            lines.append(line.rstrip())
            # Stream periodic progress without sending an enormous notebook payload.
            if len(lines) <= 5 or len(lines) % 3 == 0:
                files_now = sorted(str(p) for p in out_dir.glob("*.mp4"))
                yield "\n".join(lines[-45:]), files_now, None
        code = proc.wait()
        files = sorted(str(p) for p in out_dir.glob("*.mp4"))
        bundle = None
        if files:
            bundle_path = out_dir / f"stream_clips_{stamp}.zip"
            include = []
            for pattern in ("*.mp4", "*.srt", "*.txt", "*.jpg", "*.md", "*.json"):
                include.extend(out_dir.glob(pattern))
            with zipfile.ZipFile(bundle_path, "w", zipfile.ZIP_DEFLATED) as zf:
                for f in sorted(set(include)):
                    if f != bundle_path:
                        zf.write(f, f.name)
            bundle = str(bundle_path)
        tail = "\n\nCompleted successfully." if code == 0 else f"\n\nProcess exited with code {code}. Review the log above."
        if not files:
            tail += "\nNo MP4 files were produced. Check the input URL, access/cookies, and the error log."
        yield "\n".join(lines[-70:]) + tail, files, bundle
    except Exception as exc:
        yield f"Job failed: {type(exc).__name__}: {exc}", [], None


def build_app():
    with gr.Blocks(title="Stream Clipper v5 — AI Editing Studio") as demo:
        gr.Markdown(
            "# Stream Clipper v5\n"
            "**A stream-to-shorts editing studio** — discover highlight moments, choose smart layouts, "
            "reframe gameplay, track facecams, caption speech, master audio, and export a review pack."
        )
        with gr.Row():
            with gr.Column(scale=2):
                url = gr.Textbox(label="Video / VOD / live stream URL", placeholder="YouTube, Twitch, Kick, or direct supported URL")
                upload = gr.File(label="Or upload a local video", file_types=["video"], type="filepath")
                with gr.Row():
                    mode = gr.Dropdown(["auto", "vod", "live", "preview"], value="auto", label="Processing mode")
                    niche = gr.Dropdown(["gaming", "irl", "podcast", "just_chatting"], value="gaming", label="Content type")
                with gr.Row():
                    num_clips = gr.Slider(1, 30, value=5, step=1, label="Clips to create")
                    clip_len = gr.Slider(18, 90, value=45, step=1, label="Target clip length (sec)")
                with gr.Row():
                    min_len = gr.Slider(10, 45, value=18, step=1, label="Minimum clip length")
                    max_len = gr.Slider(30, 120, value=58, step=1, label="Maximum clip length")
            with gr.Column(scale=2):
                style = gr.Dropdown(STYLES, value="gaming_pro", label="Editing style")
                layout = gr.Dropdown(LAYOUTS, value="auto", label="Video layout")
                caption_style = gr.Dropdown(CAPTION_STYLES, value="kinetic", label="Caption style")
                with gr.Row():
                    facecam = gr.Dropdown(["auto", "none", "top-left", "top-right", "bottom-left", "bottom-right"], value="auto", label="Facecam detection")
                    resolution = gr.Dropdown(["1080", "1440"], value="1080", label="Output resolution")
                with gr.Row():
                    quality = gr.Dropdown(["standard", "high", "max"], value="high", label="Render quality")
                    analysis_level = gr.Dropdown(["fast", "balanced", "deep"], value="balanced", label="Highlight analysis depth")
        with gr.Accordion("Timing, audio & caption controls", open=False):
            with gr.Row():
                start = gr.Textbox(label="VOD start (HH:MM:SS)", placeholder="Optional")
                end = gr.Textbox(label="VOD end (HH:MM:SS)", placeholder="Optional")
            with gr.Row():
                whisper_model = gr.Dropdown(["tiny", "base", "small", "medium", "large-v3"], value="small", label="Speech model")
                language = gr.Dropdown(["auto", "en", "ur", "hi", "es", "fr", "de", "pt", "ar"], value="auto", label="Speech language")
                workers = gr.Slider(1, 3, value=1, step=1, label="Parallel render workers")
            music_file = gr.File(label="Optional background music (use music you have rights to)", file_types=["audio"], type="filepath")
            music_volume = gr.Slider(0.0, 0.30, value=0.10, step=0.01, label="Music level (automatically ducked under speech)")
            with gr.Row():
                use_cold_open = gr.Checkbox(value=False, label="Add payoff cold-open")
                trim_silence = gr.Checkbox(value=False, label="Remove long pauses / filler dead air")
                censor = gr.Checkbox(value=False, label="Censor profanity in captions")
        with gr.Accordion("Optional AI ranking keys (leave blank for the built-in local ranker)", open=False):
            gr.Markdown("API keys are used only for this run and are not written to the project files.")
            with gr.Row():
                gemini_key = gr.Textbox(label="Gemini API key", type="password")
                openai_key = gr.Textbox(label="OpenAI API key", type="password")
            with gr.Row():
                groq_key = gr.Textbox(label="Groq API key", type="password")
                anthropic_key = gr.Textbox(label="Anthropic API key", type="password")
        run_btn = gr.Button("Find highlights & create edited clips", variant="primary", size="lg")
        status = gr.Textbox(label="Live processing log", lines=12, max_lines=24, interactive=False)
        files = gr.File(label="Generated clips", file_count="multiple")
        bundle = gr.File(label="Download complete clip pack")
        run_btn.click(
            fn=_run_job,
            inputs=[url, upload, mode, niche, num_clips, clip_len, min_len, max_len,
                    style, layout, caption_style, facecam, resolution, quality, analysis_level,
                    whisper_model, language, start, end, music_file, music_volume,
                    use_cold_open, trim_silence, censor, workers,
                    gemini_key, openai_key, groq_key, anthropic_key],
            outputs=[status, files, bundle],
        )
        gr.Markdown(
            "**Note:** `auto` selects VOD/live mode from the source. For private or age/region-restricted videos, "
            "provide an authorized cookies file through the environment. The tool does not bypass access controls."
        )
    return demo


if __name__ == "__main__":
    app = build_app()
    app.queue(default_concurrency_limit=1).launch(server_name="0.0.0.0", share=True, theme=gr.themes.Soft())
