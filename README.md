# Stream Clipper v5 — AI Stream Editing Studio

Stream Clipper converts authorized YouTube, Twitch, Kick, VOD, live-stream, and local video sources into **edited vertical clips** for Shorts, Reels, and TikTok. It is designed as an editor-assisted automation pipeline: it ranks candidate moments, builds portrait layouts, reframes action, styles captions, masters audio, and packages the exports for review.

> No automated editor can guarantee that every selected moment is viral or perfectly framed. v5 adds a reviewable scoring breakdown and export quality gate so weak results are easier to spot and correct.

## What's upgraded in v5

### 1. Better highlight discovery
- Multi-band audio energy, loudness bursts, spectral flux, quiet-to-loud contrast, speech-rate bursts, Twitch/YouTube chat activity, and replay/heatmap data when available.
- New low-resolution visual event scan for motion changes and scene transitions. The scan runs at a configurable sample rate (`fast`, `balanced`, or `deep`) and contributes a supporting signal rather than deciding clips alone.
- Transcript structure cues: opening strength, speech density, reaction/emotion terms, story language, laughter cues, punctuation, and filler-word penalty.
- Optional LLM review via Gemini, OpenAI, Groq, Anthropic, or Cohere. The local ranker still works without API keys.
- Better clip diversity: overlapping moments and semantically similar transcripts are filtered before selection.
- `manifest.json` records the event, transcript, speech-burst, and optional LLM score components.

### 2. Camera and gameplay framing
- Persistent facecam detection using OpenCV YuNet with Haar fallback, including static-portrait rejection and scene revalidation.
- Layout planning is source-aware: gaming defaults to a facecam/gameplay split when a camera is found and full gameplay when none is found; conversational content chooses dual-speaker split or speaker-follow crop where possible.
- Gameplay fill and split layouts use motion-aware horizontal keyframes to keep the active area in frame.
- Layouts: `auto`, `split`, `pip`, `podcast_split`, `speaker_track`, `crop`, and `fill`.
- `preview` mode makes a detection preview and a short rendered sample before a full job.

### 3. More editorial styles
- `viral`: punch-ins, hook card, tasteful accents, controlled audio polish.
- `gaming_pro`: high-contrast gaming look, sharper gameplay and cyan accents.
- `esports`: restrained, clean competitive look with no aggressive flashes.
- `chaos`: high-energy reaction cuts and vivid accents.
- `reaction`: stronger reaction zooms and punchier face-forward treatment.
- `cinematic`: slower push-ins, filmic grade and subtle grain.
- `podcast_pro`: warm studio treatment and voice presence EQ.
- `editorial`: clean, modern documentary/podcast treatment with minimal motion.
- `noir`: moody, high-contrast look.
- `clean`: minimal processing.

### 4. Captions and packaging
- Word-timed ASS captions in `hormozi`, `kinetic`, `karaoke`, `neon`, `boxed`, and `minimal` styles.
- Optional profanity censoring, safe-zone-aware caption positions, hook cards, and separate `.srt` exports.
- Social cover thumbnails with a title treatment, `CONTACT_SHEET.jpg` for rapid visual review, `POSTING.md`, and `manifest.json`.
- Post-render QC checks file integrity, portrait dimensions, duration, and audio presence. Failed exports are flagged instead of being silently treated as good clips.

### 5. Audio and performance
- Voice high-pass, optional denoise, voice EQ, compression, loudness normalization and limiter.
- Optional user-provided music bed with speech-triggered ducking; set a low level so it supports rather than masks the streamer.
- Optional synthesized micro-SFX; disabled by the clean/esports/editorial presets.
- faster-whisper selects CUDA/float16 when PyTorch reports a CUDA device and falls back to CPU/int8 otherwise. It also reloads when you change the selected speech model.
- Downscaled visual analysis, persistent ASR cache support, fewer default render workers, and bounded frame sampling reduce wasted work and Colab memory pressure.
- Cache keys now include the source fingerprint to avoid reusing transcripts from a different video with the same timestamps.

## Google Colab — two-cell workflow

Open `Stream_Clipper_Studio_v5.ipynb` in Google Colab. The notebook has two main cells:

1. Mount Drive, upload this ZIP once (or use a ZIP already saved in Drive), install the tools, and place the project/model/cache directories in persistent Drive storage.
2. Launch the Gradio studio. Paste a URL or upload a video, choose the style/layout/caption profile, and run the job. Outputs are written to the `MyDrive/StreamClipper/output` folder and remain available after the runtime resets.

The first setup cell installs FFmpeg from the Colab system package manager and Python dependencies from `requirements.txt`. Models and ASR cache are stored in Drive to avoid repeatedly downloading them.

## Local setup

```bash
# Install FFmpeg separately using your operating system's package manager.
python -m pip install -r requirements.txt
python clipper.py --mode selftest --quality standard
python studio.py
```

CLI example:

```bash
python clipper.py \
  --url "https://www.youtube.com/watch?v=..." \
  --mode vod --niche gaming --num-clips 8 --clip-len 45 \
  --style gaming_pro --layout auto --caption-style kinetic \
  --analysis-level balanced --quality high
```

Add `--music-file /path/to/your-licensed-track.mp3 --music-volume 0.10` for a background bed. The voice is used as a sidechain control to duck the music under speech.

## Main settings

| Setting | Choices / meaning |
|---|---|
| `--mode` | `auto`, `vod`, `live`, `preview`, `selftest` |
| `--niche` | `gaming`, `irl`, `podcast`, `just_chatting` |
| `--analysis-level` | `fast` (0.25 fps), `balanced` (0.5 fps), `deep` (up to 1 fps) visual sampling |
| `--style` | 10 visual/audio editing profiles listed above |
| `--layout` | `auto`, `split`, `pip`, `podcast_split`, `speaker_track`, `crop`, `fill` |
| `--facecam` | `auto`, `none`, or a manual corner |
| `--caption-style` | `hormozi`, `kinetic`, `karaoke`, `neon`, `boxed`, `minimal` |
| `--whisper-model` | `tiny`, `base`, `small`, `medium`, or compatible faster-whisper model names |
| `--music-volume` | 0–0.35; recommended 0.08–0.15 |
| `--workers` | Number of parallel render workers; start with 1 in Colab |

## Output files

Each job creates MP4 clips, SRT subtitles, title-treated thumbnail JPGs, text sidecars, `manifest.json`, `POSTING.md`, and `CONTACT_SHEET.jpg`. The Gradio studio also bundles these into one ZIP for convenience.

## Optional research / model extensions

- PySceneDetect is useful for standalone scene-cut inspection and editorial audits. Current documentation and changelog are at [PySceneDetect docs](https://www.scenedetect.com/docs/latest/) and [changelog](https://www.scenedetect.com/changelog/).
- WhisperX can provide forced-aligned word timing and pyannote-based speaker diarization; its diarization models require accepting the model terms and a Hugging Face access token. It is deliberately not installed in the default Colab setup because it adds a substantial PyTorch/model footprint. See [WhisperX](https://github.com/m-bain/whisperX) and [pyannote.audio](https://github.com/pyannote/pyannote-audio).

## Important notes

- Use only streams/videos you own or are authorized to process and publish. This tool does not bypass login, paywall, geo, or platform access restrictions.
- YouTube may require an authorized cookies file for some sources. Set `COOKIES_FILE` to the file path or configure it in your environment. Do not share cookies or API keys.
- Twitch/Kick live availability, chat replay, and platform extraction behavior can change. If a source is private, expired, or blocked by the platform, the tool will report the failure rather than bypassing it.
- Visual tracking is heuristic. Facecam detection and gameplay saliency can be less reliable with tiny facecams, overlays, split-screen games, heavy motion blur, multiple people in one webcam, or scenes where the game UI itself has the most motion. Use `preview` mode and manual `--facecam` corner settings when needed.
- This is a local/Colab rendering studio, not a fully unattended publisher. Review clips, check music rights, and verify context before posting.
