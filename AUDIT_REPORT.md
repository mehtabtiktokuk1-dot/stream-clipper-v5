# Stream Clipper v5 — Critical Audit & Improvement Report

**Reviewed build:** `Stream_Clipper_v5_Smarter_Auto_Engine.zip`  
**Audit date:** 2026-12-17

## Executive summary

The supplied archive contained 24 files and its baseline automated suite passed 17 tests. The project already had a substantial feature set, but its tests did not cover all trust boundaries, workflow permissions, external delivery failure states, or safe placement for vertical-platform UI overlays.

This pass implements targeted hardening without renaming the project, changing its entry point, or changing the workflow path.

## Findings and changes

| Area | Finding | Change |
|---|---|---|
| Editorial LLM | Model output was trusted too directly; malformed IDs and unsafe/irrelevant generated fields could contaminate metadata or crash ranking. | Validate candidate IDs, finite/clamped scores, bounded strings, hashtag syntax, category allow-list, and transcript-grounded highlight words. Invalid output falls back to local ranking. |
| Prompt injection | Stream transcript text is untrusted and can contain instructions aimed at the model. | Explicitly instruct editorial model to treat transcript text as quoted untrusted data and ignore embedded instructions. This is defense-in-depth, not a guarantee. |
| GitHub Actions | Workflow granted `actions: write` in addition to `contents: write`; the visible code path only needs repository content write for release assets. | Workflow defaults to `contents: read`; clip job gets `contents: write`; unused actions permission removed. Exactly 25 `workflow_dispatch` inputs retained. |
| GitHub Release delivery | Release-create failure was ignored and marked success, so later uploads could target a release that did not exist. | Check create result; verify an existing release before proceeding; add bounded subprocess timeouts and preserve local/artifact delivery if release setup fails. |
| Telegram delivery | HTTP error responses were not checked. | Log non-success HTTP status and response body; log successful delivery explicitly. |
| Vertical safe zones | TikTok/Shorts subtitle anchors were below the practical lower safe region; subtitles were also allowed too close to side UI. | Use y=1080 and narrower subtitle margins (120 left / 200 right) for vertical short-form exports; move hook banner anchor to y=370. |
| Self-test | It did not verify the rendered sample and could trigger GitHub Release/Telegram delivery. | Check dimensions/audio/duration after each sample render and remove external delivery from self-test. |

## Validation performed

- Baseline suite before changes: **17 passed**.
- Updated suite: **19 passed**.
- Python bytecode compilation: passed.
- Workflow YAML parsing: passed.
- Workflow manual input count: **25**.
- Workflow permissions verified: global `contents: read`; clip job `contents: write`; no `actions: write`.
- A real local FFmpeg sample render completed and passed the existing render QC at 1080×1920, 9.0 seconds, with audio.
- A complete five-layout self-test did not finish within the available execution window. Therefore no claim is made that all five layouts have passed end-to-end validation.

## Remaining weaknesses / recommended next upgrades

1. **Real platform regression fixtures:** add short, legally supplied sample VODs from YouTube, Twitch, and Kick, then test source detection, seek offsets, audio decode, and rendering in CI. Live/authenticated sources cannot be fully verified with synthetic tests.
2. **Caption review loop:** retain word-level timing and sidecar SRT/VTT, but add a simple review/edit workflow for low-confidence words. ASR confidence is not the same as factual correctness.
3. **Objective audio QC:** measure integrated loudness, true peak, clipping, and speech-to-music balance on final output rather than assuming the filter chain guarantees the target.
4. **Visual QC:** sample final frames to detect black/frozen frames, face crops, subtitle clipping, and text collisions with UI overlays.
5. **Editorial feedback loop:** store per-clip feature breakdown and later import actual retention/watch-time metrics. Reweight local scoring against measured outcomes instead of treating heuristic “virality” numbers as predictions.
6. **Provider budget/time limits:** add a configurable overall LLM request budget, maximum candidate batch size, and explicit per-run provider/cost summary. The current provider retries can add significant latency and cost.
7. **Dependency and action supply-chain controls:** use scheduled dependency updates and review/pin third-party GitHub Actions to immutable commit SHAs; test updates before adoption.
8. **Artifact delivery strategy:** GitHub Release uploads are useful for convenience, but output artifacts should remain the canonical run output. Add explicit size checks and split oversized release uploads if clip count grows.

## Research notes

- Upstream yt-dlp documents progress hooks, retries, fragment retries, and download progress data: https://github.com/yt-dlp/yt-dlp/blob/master/README.md and https://github.com/yt-dlp/yt-dlp/blob/master/yt_dlp/YoutubeDL.py
- GitHub Actions security guidance recommends least privilege and careful secret/action handling: https://docs.github.com/en/actions/reference/security/secure-use
- GitHub documents cache access controls and cache-poisoning considerations: https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching
- Social video accessibility guidance calls for accurate, synchronized captions and readable contrast: https://dap.berkeley.edu/social-media/videos
- Open safe-zone measurements and their platform-source notes: https://github.com/clipx-io/short-form-safe-zones

## Important limitation

No automated score can guarantee a viral clip. A candidate may score well acoustically while lacking context, or score poorly despite being visually compelling. Human review and real post-performance data remain necessary.
