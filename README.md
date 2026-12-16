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

## GitHub Actions — optimized workflow

The workflow lives at `.github/workflows/clipper.yml` and is started from **Actions → Stream Clipper → Run workflow**. It uses current Node 24-compatible GitHub Actions (`checkout@v7`, `setup-python@v7`, `cache@v6`, and `upload-artifact@v7`) and is pinned to `ubuntu-24.04` to avoid unannounced changes through the `ubuntu-latest` alias.

The workflow reuses FFmpeg/ffprobe if present; otherwise `FedericoCarboni/setup-ffmpeg@v3` installs cached static binaries without APT. APT is now used only when caption font support is missing, to install `fontconfig` and DejaVu Sans with explicit network timeouts, retries, noninteractive mode, and a four-minute step limit. The existing `requirements.txt` contains the CLI runtime only, so Actions does not install Gradio. The Colab notebook installs Gradio separately because it launches the interactive web studio. The current local ASR fallback defaults to Whisper Medium; select Small for quicker local processing or configure the Groq Large v3 provider for hosted transcription.

GitHub Actions caches pip downloads and the Hugging Face / YuNet model files (`HF_HOME` and `HF_HUB_CACHE` point into the workspace cache). The ASR cache is stored under `work/cache` for the current run. Completed files in `output/` are uploaded as a downloadable workflow artifact even when the main processing step fails after producing some clips.

Custom flags entered in the `extra_args` workflow input are passed through an environment variable and parsed safely, rather than being inserted directly into a shell command. The `workers` input defaults to `1` for predictable CPU/memory use on hosted runners.

## Google Colab — two-cell workflow

Open `Stream_Clipper_Studio_v5.ipynb` in Google Colab. The notebook has two main cells:

1. Mount Drive, upload this ZIP once (or use a ZIP already saved in Drive), install the tools, and place the project/model/cache directories in persistent Drive storage.
2. Launch the Gradio studio. Paste a URL or upload a video, choose the style/layout/caption profile, and run the job. Outputs are written to the `MyDrive/StreamClipper/output` folder and remain available after the runtime resets.

The first setup cell installs FFmpeg from the Colab system package manager, Python dependencies from `requirements.txt`, and Gradio separately for the interactive web studio. Models and ASR cache are stored in Drive to avoid repeatedly downloading them.

## Local setup

```bash
# Install FFmpeg separately using your operating system's package manager.
python -m pip install -r requirements.txt
# Only needed for the interactive web studio:
python -m pip install "gradio>=5.0"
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
| `--whisper-model` | `tiny`, `base`, `small`, `medium` (default), or `large-v3`; medium is the accuracy-oriented local fallback |
| `--music-volume` | 0–0.35; recommended 0.08–0.15 |
| `--workers` | Number of parallel render workers; start with 1 in Colab |

## Output files

Each job creates MP4 clips, SRT/VTT subtitles, transcript and caption-review sidecars (JSON/CSV), title-treated thumbnail JPGs, text sidecars, `manifest.json`, `POSTING.md`, and `CONTACT_SHEET.jpg`. The Gradio studio also bundles these into one ZIP for convenience.

## Optional research / model extensions

- PySceneDetect is useful for standalone scene-cut inspection and editorial audits. Current documentation and changelog are at [PySceneDetect docs](https://www.scenedetect.com/docs/latest/) and [changelog](https://www.scenedetect.com/changelog/).
- WhisperX can provide forced-aligned word timing and pyannote-based speaker diarization; its diarization models require accepting the model terms and a Hugging Face access token. It is deliberately not installed in the default Colab setup because it adds a substantial PyTorch/model footprint. See [WhisperX](https://github.com/m-bain/whisperX) and [pyannote.audio](https://github.com/pyannote/pyannote-audio).

## Important notes

- Use only streams/videos you own or are authorized to process and publish. This tool does not bypass login, paywall, geo, or platform access restrictions.
- YouTube may require an authorized cookies file for some sources. Set `COOKIES_FILE` to the file path or configure it in your environment. Do not share cookies or API keys.
- Twitch/Kick live availability, chat replay, and platform extraction behavior can change. If a source is private, expired, or blocked by the platform, the tool will report the failure rather than bypassing it.
- Visual tracking is heuristic. Facecam detection and gameplay saliency can be less reliable with tiny facecams, overlays, split-screen games, heavy motion blur, multiple people in one webcam, or scenes where the game UI itself has the most motion. Use `preview` mode and manual `--facecam` corner settings when needed.
- This is a local/Colab rendering studio, not a fully unattended publisher. Review clips, check music rights, and verify context before posting.


## GitHub Actions accuracy + platform profiles (Research Upgrade)

The GitHub Actions workflow now exposes a **Platform** selector (`all`, `tiktok`, `reels`, `facebook`, `shorts`) and applies platform-aware placement for hook cards and subtitle overlays. Use `all` for a conservative shared layout, or select a destination for a layout tuned to that app's interface. Meta's 14% top / 35% bottom / 6% side guidance is for Reels ads; the project uses it as a conservative placement reference, not as an organic-post requirement. TikTok's official creative guidance emphasizes vertical 9:16, sound, UI-safe placement, and a hook/body/close structure. YouTube currently allows vertical or square Shorts up to 3 minutes.

### Higher-accuracy subtitles

The transcription options are:

- `ASR provider = auto`: use Groq hosted Whisper Large v3 when `GROQ_ASR_API_KEY` or the existing `GROQ_API_KEY` secret is present; otherwise use local faster-whisper Medium by default.
- `ASR provider = groq`: require hosted transcription. The job stops with a clear error if the key is missing or Groq fails; it will not silently use a lower-tier local model.
- `ASR provider = local`: use the local model only.
- `ASR quality = accuracy`: local decoding uses beam search size 5 and best-of 5; `balanced` uses 3 and `fast` uses 1. Local fallback defaults to Medium rather than Small to improve difficult names and noisy dialogue at the cost of additional CPU time.
- `ASR hints`: enter comma-separated proper names, game titles, streamer names, brands, slang, technical vocabulary, and spellings. These hints are supplied to the recognizer; they are not used to alter the transcript after recognition.

Groq's speech endpoint supports `whisper-large-v3` and `whisper-large-v3-turbo`, word and segment timestamps, and prompts for spelling unfamiliar terms. Its direct-upload limit is 25 MB per file, so the project automatically divides long audio into overlapping 8-minute WAV chunks, restores timestamps to the original recording timeline, and merges duplicate words at chunk boundaries. API use is governed by Groq account quotas and pricing. Add a GitHub Actions repository secret named `GROQ_ASR_API_KEY` (or keep using `GROQ_API_KEY`) to enable hosted ASR. Without a key, transcription remains local.

Every rendered clip now includes:

- `.srt` for upload to platforms or manual edits;
- `.vtt` for web players;
- `_transcript.txt` for quick reading/search;
- `_captions.json` with word timestamps and confidence provenance;
- `_caption_review.csv` marking low-confidence words (`REVIEW`) and unavailable confidence (`UNSCORED`).

**Confidence is not a promise of correctness.** Local faster-whisper exposes word probabilities. Groq's verbose response exposes segment log-probability, which this app converts to a segment-level confidence proxy; it is not a calibrated word-level probability. Always listen to `REVIEW` / `UNSCORED` words, especially names, numbers, accents, crosstalk, and overlapping speech. Supplying exact names in `ASR hints` improves recognition of uncommon vocabulary but cannot guarantee perfect recognition.

### Short-form editing defaults

The pipeline now supports automatic teaser cold-opens when a strong payoff peak exists, platform-aware caption placement, word-level animated captions, subtitle sidecar exports, and the same multi-signal moment scoring across gaming and talk content. The current ranking score is an editorial heuristic, not a platform ranking prediction or guarantee of virality. Hook/body/payoff, readable safe-zone captions, clear speech, clean pacing, native aspect ratio, and varied clip candidates are used as production rules rather than claims that an effect or duration automatically makes a video viral.

The old Shorts 58-second ceiling has been removed. YouTube Shorts can be up to 3 minutes; the user's selected `clip_len` still controls the actual target length.


## Independent user-review snapshots

The research notes include review-site and app-store snapshots for Vizard, StreamLadder and Eklipse, plus the implementation choices mapped to the most repeated praise and complaints. Review counts and ratings vary by storefront and can change; they are not directly comparable and do not prove that a feature causes virality. See [RESEARCH_NOTES.md](RESEARCH_NOTES.md) for the source links and caveats.


## GitHub Actions VOD download progress

The VOD pipeline now streams yt-dlp download progress into the Actions log instead of capturing it silently. After the `VOD range ...` message, expect `stage 1/5: downloading audio` followed by `[yt-dlp]` progress lines. The pipeline then logs audio decoding, chat replay retrieval, visual scanning, and highlight/render processing as separate stages with elapsed times.

If a run remains on `stage 1/5`, inspect the last `[yt-dlp]` line: it will show whether the download is progressing, retrying, or waiting on the source. If the download completes, the next log line confirms its elapsed time and begins audio decoding.

## GitHub Actions manual input limit

GitHub permits up to 25 inputs for a `workflow_dispatch` trigger. The workflow
uses exactly 25 visible inputs. Less-frequently changed advanced settings
remain available through the `extra_args` field, which accepts the same CLI
flags as `clipper.py` (for example `--cam-size 30 --game-fit wide --focus
action --language en --asr-quality balanced --asr-hints "player names, game terms"`).
The workflow keeps the previous defaults for these settings when they are not
overridden: facecam size `25`, game fit `fill`, focus `auto`, language `auto`,
ASR quality `accuracy`, and empty ASR hints. The live continuation counter is
initialized internally to `0`.


### Caption timing and edited-timeline synchronization

The renderer now keeps subtitle timestamps on the same edited timeline as the final audio/video. In particular, cold-open teasers are mapped from the compressed jump-cut timeline back to the correct source ranges before FFmpeg concatenates them. The output duration is capped to the edited timeline duration (rather than the unedited source duration), preventing the cold-open tail from being truncated while its caption sidecars still contain the longer timeline.

For hosted word-level transcription, add `GROQ_ASR_API_KEY` as a GitHub Actions repository secret and set `asr_provider` to `auto` or `groq`. Cohere, Gemini, and OpenRouter are not required for this timing fix: they are general-purpose model APIs, while Groq's Whisper transcription endpoint already returns word timestamps. Never paste API keys into the workflow file or chat; store them as repository secrets.


## Smarter automatic editing decisions

The `auto` choices are resolved per clip using transcript timing, long speech gaps, detected event peaks, clip length, niche, platform and editing style. Silence trimming is conservative; cold opens require a later payoff cue; pattern interrupts and micro-SFX are limited to clips with sufficient event density; progress bars are selected by platform/style; denoise and hook-card duration adapt to content type. Each render logs the resolved decisions so you can audit what the editor chose.

Optional editorial LLM providers include Gemini, OpenRouter, Anthropic, OpenAI, Groq and Cohere. Add `OPENROUTER_API_KEY` as a GitHub Actions repository secret to enable OpenRouter fallback; optionally set the repository variable `OPENROUTER_MODEL` (default `google/gemini-2.5-flash`). No LLM key is required: local scoring and rule-based auto decisions remain available. LLM providers do not generate word timestamps; speech recognition remains handled by the ASR pipeline.

## Critical audit hardening (2026-12-17)

This build adds defensive validation for editorial LLM responses, prompt-injection mitigation for transcript text, narrower GitHub Actions permissions, safer GitHub Release/Telegram delivery error handling, more conservative caption/hook positions and horizontal subtitle margins for vertical-platform UI safe zones, and self-test export validation without triggering external delivery. The workflow still has exactly 25 manual inputs. Run the local regression suite with `python -m pytest -q` before use. The automatic ranker is a shortlist assistant, not a guarantee of virality; review exported clips before publishing.
