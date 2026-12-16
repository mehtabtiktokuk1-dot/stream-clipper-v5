# Stream Clipper v5 — Research and Implementation Notes

Research snapshot: 15 December 2026. Product pages describe vendor capabilities; platform guides describe technical/creative recommendations. Neither category proves that a setting guarantees organic reach or virality.

## Competitor feature benchmark

| Product | Product-documented capabilities reviewed | Stream Clipper implementation / disposition |
|---|---|---|
| OpusClip | AI clip extraction, hook/flow-oriented virality scoring, active-speaker reframing, multiple aspect ratios | Multi-signal highlight scoring and score breakdown, text/context cues, dynamic face/speaker framing, 9:16 exports, and platform-aware overlays. |
| Eklipse | Gaming-stream highlight discovery, live clipping, chat/game-event oriented clipping and meme-style edits | Audio/chat/replay/visual event signals, gaming-specific event scoring, automatic clip selection, and event-triggered edits. |
| StreamLadder | Vertical layouts, word-synced captions, editable subtitle timing, silence removal, overlays/stickers and reusable editing patterns | Six animated caption styles, SRT/VTT/JSON/CSV caption assets, silence/jump-cut handling, layout profiles, hook cards, progress bars, and output review artefacts. |
| Vizard | Transcript-centred editing, AI clipping and repurposing | Word-timed transcripts, transcript-aware ranking, clip summaries/captions, and source-time metadata. |

Sources:
- OpusClip: https://www.opus.pro/tools/ai-clip-maker
- Eklipse: https://eklipse.gg/
- StreamLadder: https://streamladder.com/
- Vizard: https://vizard.ai/
- Comparative overview: https://streamscharts.com/blog/best-ai-clipping-software

## Independent user-review signals (snapshot: 15 December 2026)

Storefronts and review sites use different populations, plans, and rating scales; the figures below are separate snapshots, not a statistically valid head-to-head ranking. They are included to identify recurring praise and friction, not to claim that a rating proves editing quality.

| Product / review source | Rating snapshot | Recurring praise or friction surfaced in reviews | What this build takes from the signal |
|---|---:|---|---|
| Vizard — G2 | 4.7/5, 442 reviews in the retrieved November 2026 listing | Review summaries emphasize time saved, ease of use, and AI-assisted clip selection; some users still make manual adjustments and mention credit limits. | Automated selection remains reviewable; every clip has source-time metadata, a contact sheet and edit-ready subtitle files. |
| Vizard — Capterra | 4.9/5, 518 reviews in the retrieved listing | Individual reviews praise automatic vertical reframing and captions that need relatively few corrections; other feedback mentions usage/credit constraints. | Face-aware reframing plus transcript and caption-review sidecars, without claiming captions are infallible. |
| StreamLadder — Apple App Store | 4.8/5, 179 ratings in the retrieved listing | The app listing highlights AI highlight discovery, layouts, captions and direct editing/publishing workflows. | Reusable vertical layouts, word-synced caption treatments and reviewable exports. |
| StreamLadder — Google Play | 4.7/5, 188 reviews in the retrieved listing | Listing/review summaries highlight automatic clip discovery, templates, captions and montage-style creation. | Layout/style presets, caption variants and contact-sheet review. |
| Eklipse — Trustpilot | 4.1/5, 997 reviews in the retrieved listing | Review summaries praise time savings and ease of use, while some users report that automated picks can be random or miss the moments they wanted. | Multi-signal ranking, duplicate rejection, clip-score explanations and review artefacts rather than blind auto-publishing. |

Sources: https://www.g2.com/products/vizard-ai/reviews ; https://www.capterra.com/p/10010260/Vizard/ ; https://apps.apple.com/us/app/streamladder-ai-clip-editor/id6479555006 ; https://play.google.com/store/apps/details?id=com.streamladder ; https://www.trustpilot.com/review/eklipse.gg . Ratings and review counts change over time; quoted counts are the retrieved snapshot only.

## Platform guidance translated into project defaults

### TikTok

- Produce native 9:16 portrait output at 1080×1920.
- Keep hook text and captions away from interactive UI regions.
- Start with a clear moment; remove avoidable preamble and use hook → context → payoff rather than an unrelated clickbait hook.
- Preserve meaningful audio and legible captions.

Official references:
- https://ads.tiktok.com/business/creativecenter/inspiration/topads/pc/en
- https://www.tiktok.com/business/en/blog/creative-codes

### Instagram Reels and Facebook Reels

- Export portrait 9:16, H.264 video, AAC audio, and interface-safe text.
- The Meta 14% top / 35% bottom / 6% sides safe-zone figures are taken from Reels advertising guidance and are used here as a conservative reference. They are not represented as a mandatory organic-post rule.
- Favor readable captions, a clear opening, relatable moments and audio that remains intelligible on mobile speakers.

Official references:
- https://www.facebook.com/business/ads-guide/update/video/instagram-reels
- https://www.facebook.com/business/ads/reels-ads

### YouTube Shorts

- Portrait or square video qualifies; Shorts can be up to three minutes under current upload guidance.
- The workflow therefore no longer imposes the old 58-second maximum. The selected clip length remains the user's control, capped at 180 seconds.
- Keep hook/captions readable and make the clip self-contained.

Official reference:
- https://support.google.com/youtube/answer/12779649

## Caption accuracy changes

1. Hosted ASR path: Groq Whisper Large v3 is used by `asr_provider=auto` when `GROQ_ASR_API_KEY` or `GROQ_API_KEY` is present. Large v3 is preferred over the turbo model for the default accuracy-first profile.
2. Local fallback: faster-whisper Medium is now the default local model. Accuracy mode uses beam size 5 and best-of 5; balanced and fast modes trade some decoding effort for time.
3. Vocabulary context: `asr_hints` supplies proper names, streamer names, game titles, brands, slang and specialist vocabulary to the recognizer. Set the language explicitly when known.
4. Word alignment: transcription requests word timestamps; local transcription uses faster-whisper word timestamps and VAD.
5. Review assets: every rendered clip can include SRT, VTT, plain transcript, structured caption JSON and a CSV review sheet marking low-confidence/unscored tokens.
6. Strict provider selection: `asr_provider=groq` now fails visibly when the key is missing or the hosted request fails. `auto` is the resilient mode that falls back to local ASR.
7. Long audio is divided into overlapping 8-minute WAV parts before hosted upload, keeping each request comfortably below Groq’s 25 MB file ceiling. Word timestamps are offset back to the original recording timeline and boundary duplicates are merged.

ASR documentation:
- Groq speech-to-text: https://console.groq.com/docs/speech-to-text
- faster-whisper: https://github.com/SYSTRAN/faster-whisper
- WhisperX (optional, heavy diarization/alignment extension): https://github.com/m-bain/whisperX

Confidence caveat: faster-whisper's word probability is a model score, not a human-verified truth value. Groq's segment log-probability is recorded as a segment-level proxy, not a calibrated per-word probability. No speech recognizer can promise perfect captions for crosstalk, clipped audio, uncommon names, heavy accents or poor source audio. Review flagged tokens against the source.

## GitHub Actions optimization

- `ubuntu-24.04` is pinned rather than the moving `ubuntu-latest` alias.
- FFmpeg/ffprobe are reused when present; otherwise a cached static FFmpeg setup action is used, avoiding APT for the main media runtime.
- APT is only used for fontconfig/DejaVu font support when absent, with hard timeouts, bounded retries and noninteractive settings.
- Python dependencies use setup-python's pip cache; local ASR models and YuNet assets use Actions cache; `HF_HOME` and `HF_HUB_CACHE` are directed into the workspace.
- Gradio is omitted from `requirements.txt` because the workflow launches the headless CLI.
- One rendering worker is the default to avoid memory/CPU contention on hosted runners.
- Completed MP4s and review assets are uploaded as workflow artifacts even when later processing steps fail.

GitHub runner inventory and FFmpeg setup references:
- https://github.com/actions/runner-images/blob/main/images/ubuntu/Ubuntu2404-Readme.md
- https://github.com/marketplace/actions/setup-ffmpeg

## Implementation principles

- A virality score is an editorial ranking heuristic, not a prediction of the platform's recommendation algorithm.
- No arbitrary effect is enabled simply because it is fashionable. Punch-ins, flashes, music and SFX remain profile-dependent and restrained by default in editorial/podcast styles.
- No LLM-generated captions may invent names, quotes, scores, events or context absent from the recognized transcript.
- Platform-safe placement and technical encode settings are quality controls; they cannot guarantee watch time, completion rate, shares or reach.

## Critical audit and hardening pass (2026-12-17)

A source-level review of the Smarter Auto Engine archive found that the original 17-test suite passed, but several important risks were not covered by those tests. The following changes were made:

- **LLM output is now treated as untrusted input.** Candidate IDs are range-checked; scores must be finite and are clamped to 0–10; strings are control-character stripped and length-limited; hashtags are format-checked and deduplicated; categories are allow-listed; and highlight words must occur in the candidate transcript. Invalid model output falls back to local ranking rather than aborting a clip run.
- **Transcript prompt-injection resistance.** The editorial system prompt now explicitly treats transcript content as quoted, untrusted data and tells the model to ignore instructions embedded in the stream transcript. This is a mitigation, not a guarantee against model manipulation.
- **GitHub Actions permissions are narrower.** Workflow-level permissions are read-only; the clipping job receives only `contents: write` for the optional GitHub Release upload. The unused `actions: write` permission was removed. The manual dispatch input count remains 25.
- **Release delivery is more robust.** A failed release-create call no longer gets treated as success. The code checks whether the release already exists before continuing, adds bounded subprocess timeouts, and logs Telegram HTTP failures instead of silently treating HTTP error responses as success.
- **Caption/hook placement is safer.** Previous TikTok and Shorts caption anchors (y=1320 and y=1370 in a 1080x1920 frame) could fall into lower UI overlays. Platform caption anchors now use a conservative y=1080, with narrower horizontal subtitle margins (left 120/right 200) to avoid side UI; hook banners use y=370 to avoid top-edge placement. Safe zones are platform UI overlays and can change; visual review remains recommended.
- **Self-test behavior is safer.** Each rendered sample is now checked for expected dimensions, audio, minimum duration, and approximate target duration. Self-test no longer triggers GitHub Release or Telegram delivery.
- **Regression coverage increased** from 17 to 19 tests, including malicious/malformed LLM response handling and caption placement.

### Research basis and limitations

- yt-dlp exposes progress hooks and retry controls; the project already uses streamed download progress and retry settings. See the upstream [yt-dlp downloader options and progress-hook documentation](https://github.com/yt-dlp/yt-dlp/blob/master/README.md) and [YoutubeDL API](https://github.com/yt-dlp/yt-dlp/blob/master/yt_dlp/YoutubeDL.py).
- GitHub recommends least-privilege workflow tokens and careful handling of third-party actions and secrets. See [GitHub Actions secure use](https://docs.github.com/en/actions/reference/security/secure-use) and [dependency cache security](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching).
- Social-video captions should be accurate, synchronized, readable, and reviewed; platform overlays can obscure important text. See [UC Berkeley's social video accessibility guidance](https://dap.berkeley.edu/social-media/videos) and the [open safe-zone measurements and source notes](https://github.com/clipx-io/short-form-safe-zones).

These changes have automated unit-test and static validation coverage. They do **not** constitute a live end-to-end test against authenticated Twitch/Kick/YouTube streams, real creator audio, or current platform upload interfaces. No system can guarantee virality from a heuristic score; actual clip quality still needs human review and performance feedback from published posts.
