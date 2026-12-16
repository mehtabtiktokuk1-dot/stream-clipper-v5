"""Unit and integration tests for Stream Clipper v5."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stream_clipper.audio_hype import (
    apply_cold_open,
    audio_signal,
    combine_signals,
    chat_signal,
    compute_jump_cuts,
    extract_peak_offsets,
    speech_rate_burst,
    synthesize_sfx_track,
)
from stream_clipper.captions import (build_ass, build_srt, build_vtt, caption_quality, render_hook_banner_png, write_caption_assets)
from stream_clipper.config import CAPTION_STYLES, EDIT_STYLES, parse_args
from stream_clipper.delivery import write_posting_guide
from stream_clipper.llm import rank_candidates, transcript_features, _validated_llm_items
from stream_clipper.pipeline import _cache_key, _text_similarity
from stream_clipper.media import _run_ytdlp_download
from stream_clipper.layouts import _auto_edit_decisions
from stream_clipper.vision import detect_gameplay_focus, extract_dominant_colors, track_gameplay_x


class TestStreamClipperV5(unittest.TestCase):
    def test_ytdlp_download_progress_capture(self):
        # Download subprocess output must be streamed/captured rather than hidden.
        result = _run_ytdlp_download(
            [sys.executable, "-c", "print('download progress: 50%')"], timeout=10
        )
        self.assertEqual(result.returncode, 0)
        self.assertIn("download progress: 50%", result.stdout)

    def test_context_aware_auto_edit_decisions(self):
        cfg = parse_args(["--niche", "podcast", "--platform", "shorts", "--style", "podcast_pro"])
        words = []
        t = 0.2
        for token in ("I", "never", "expected", "this", "to", "happen", "then", "everything", "changed", "and", "we", "laughed"):
            words.append({"w": token, "s": t, "e": t + 0.22})
            t += 0.30
        # Insert long conversational pauses, then a later event/payoff peak.
        words[6]["s"] += 1.4
        words[7]["s"] += 1.4
        decisions = _auto_edit_decisions(cfg, words, 42.0, [18.0, 31.0], {"pattern_interrupt": True, "progress_bar": True})
        self.assertTrue(decisions["trim_silence"])
        self.assertTrue(decisions["cold_open"])
        self.assertFalse(decisions["sfx"])
        self.assertTrue(decisions["denoise"])
        self.assertEqual(decisions["hook_duration"], 3.8)
        self.assertTrue(decisions["progress_bar"])

        game_cfg = parse_args(["--niche", "gaming", "--platform", "shorts", "--style", "gaming_pro"])
        game = _auto_edit_decisions(game_cfg, words, 42.0, [8.0, 18.0, 30.0], {"pattern_interrupt": True, "progress_bar": True})
        self.assertFalse(game["trim_silence"])
        self.assertTrue(game["sfx"])

    def test_config_presets(self):
        cfg = parse_args(["--style", "gaming_pro", "--caption-style", "kinetic", "--bg-style", "gradient"])
        self.assertEqual(cfg.style, "gaming_pro")
        self.assertEqual(cfg.caption_style, "kinetic")
        self.assertEqual(cfg.bg_style, "gradient")
        self.assertEqual(len(EDIT_STYLES), 10)
        self.assertEqual(len(CAPTION_STYLES), 6)
        music_cfg = parse_args(["--music-volume", "0.5", "--analysis-level", "deep", "--asr-quality", "accuracy", "--asr-provider", "auto"])
        self.assertEqual(music_cfg.music_volume, 0.35)  # clamped to prevent music masking speech
        self.assertEqual(music_cfg.analysis_level, "deep")
        self.assertEqual(music_cfg.asr_quality, "accuracy")
        self.assertEqual(music_cfg.asr_provider, "auto")
        self.assertEqual(music_cfg.whisper_model, "medium")
        shorts_cfg = parse_args(["--platform", "shorts", "--clip-len", "120"])
        self.assertEqual(shorts_cfg.max_len, 180)
        self.assertEqual(shorts_cfg.clip_len, 120)

    def test_audio_hype_and_jump_cuts_peak_remap(self):
        sr = 16000
        dur = 20
        t = np.linspace(0, dur, dur * sr, endpoint=False)
        sig = 0.05 * np.sin(2 * np.pi * 220 * t)
        # Inject a loud high-energy burst at 14s
        sig[14 * sr:16 * sr] += 0.6 * np.sin(2 * np.pi * 3200 * t[14 * sr:16 * sr])
        a16 = np.clip(sig * 32767, -32768, 32767).astype(np.int16)
        hsig, _ = audio_signal(a16)
        self.assertEqual(len(hsig), dur)
        self.assertGreater(float(hsig[14:16].max()), float(hsig[2:6].max()))

        words = [
            {"w": "Wait", "s": 0.2, "e": 0.5},
            {"w": "for", "s": 0.6, "e": 0.9},
            # 3s dead air gap from 0.9 to 3.9
            {"w": "no", "s": 3.9, "e": 4.2},
            {"w": "way!", "s": 4.3, "e": 4.8},
        ]
        segs, new_words, new_peaks = compute_jump_cuts(words, 10.0, peak_times=[6.0])
        self.assertGreater(len(segs), 1)
        self.assertLess(new_peaks[0], 6.0)
        self.assertGreater(speech_rate_burst(words, 10.0), 0.0)

    def test_chat_signal_acceleration(self):
        events = [(i * 0.5, 1.0) for i in range(40)] + [(25.0 + i * 0.05, 3.0) for i in range(30)]
        cs = chat_signal(events, 40)
        self.assertIsNotNone(cs)
        self.assertGreater(float(cs[25]), float(cs[5]))

    def test_captions_all_styles_and_pil_hook(self):
        words = [
            {"w": "Bro", "s": 0.2, "e": 0.5},
            {"w": "100%", "s": 0.6, "e": 1.0},
            {"w": "clutch!", "s": 1.1, "e": 1.6},
        ]
        for st in CAPTION_STYLES:
            ass = build_ass(words, "INSANE PLAY", 5.0, caption_style=st, use_pil_hook=True)
            self.assertIn("Dialogue:", ass)
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "hook.png"
            w, h = render_hook_banner_png(p, "THIS WAS INSANE", category="clutch")
            self.assertTrue(p.exists())
            self.assertGreater(w, 200)
            self.assertGreater(h, 80)

            wav = Path(td) / "sfx.wav"
            synthesize_sfx_track(wav, 5.0, [2.5])
            self.assertTrue(wav.exists())
            self.assertGreater(wav.stat().st_size, 1000)

    def test_vision_saliency_and_colors(self):
        frames = [np.zeros((180, 320, 3), dtype=np.uint8) for _ in range(5)]
        for idx, f in enumerate(frames):
            f[40:120, 200 + idx * 10:240 + idx * 10] = (200, 120, 40)
        fx = detect_gameplay_focus(frames)
        self.assertGreater(fx, 0.55)
        kfs = track_gameplay_x(frames, 5.0)
        self.assertGreaterEqual(len(kfs), 1)
        c1, c2 = extract_dominant_colors(frames[0])
        self.assertEqual(len(c1), 3)
        self.assertEqual(len(c2), 3)

    def test_transcript_scoring_and_duplicate_guard(self):
        words = [
            {"w": "Bro", "s": 0.1, "e": 0.35},
            {"w": "no", "s": 0.4, "e": 0.55},
            {"w": "way!", "s": 0.56, "e": 0.9},
            {"w": "that", "s": 1.0, "e": 1.2},
            {"w": "was", "s": 1.2, "e": 1.4},
            {"w": "insane!", "s": 1.4, "e": 1.8},
        ]
        f = transcript_features("Bro no way that was insane!", words, 3.0)
        self.assertGreater(f["opening"], 0.0)
        self.assertGreater(f["reaction"], 0.0)
        self.assertGreater(_text_similarity("that was an insane clutch play", "that was an insane clutch play"), 0.9)
        self.assertLess(_text_similarity("funny podcast story about travel", "a competitive gaming clutch round"), 0.6)
        self.assertEqual(_text_similarity("", ""), 0.0)
        self.assertNotEqual(_cache_key("vod", 10, 40, "base", "en", "source-a"),
                            _cache_key("vod", 10, 40, "base", "en", "source-b"))


    def test_signal_fusion_aligns_optional_inputs(self):
        audio = np.asarray([0.0, 0.5, 1.0, 0.5], dtype=np.float32)
        chat = np.asarray([0.0, 1.0], dtype=np.float32)
        visual = np.asarray([0.2, 0.4, 0.6, 0.8, 1.0], dtype=np.float32)
        fused = combine_signals(audio, chat, None, visual=visual)
        self.assertEqual(len(fused), len(audio))
        self.assertTrue(np.isfinite(fused).all())
        self.assertGreaterEqual(float(fused.min()), 0.0)
        self.assertLessEqual(float(fused.max()), 1.0)

    def test_local_ranker_without_external_api(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        words = [
            {"w": "Wait", "s": 0.1, "e": 0.3}, {"w": "for", "s": 0.31, "e": 0.5},
            {"w": "it", "s": 0.51, "e": 0.7}, {"w": "that", "s": 0.8, "e": 1.0},
            {"w": "was", "s": 1.0, "e": 1.2}, {"w": "insane!", "s": 1.2, "e": 1.6},
        ]
        cands = [{"text": "Wait for it that was insane!", "words": words, "dur": 5.0, "sig": 0.8}]
        cfg = SimpleNamespace(niche="gaming")
        with patch.dict("os.environ", {k: "" for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "COHERE_API_KEY")}):
            rank_candidates(cands, cfg)
        self.assertGreater(cands[0]["final"], 0.0)
        self.assertIn("score_breakdown", cands[0])

    def test_llm_output_is_validated_and_cannot_invent_highlight_words(self):
        candidates = [{"text": "That clutch play was unbelievable", "words": [], "dur": 20, "sig": 0.8}]
        data = {"items": [
            {"id": 0, "score": 99, "hook": "  Huge\n moment  ", "title": "x" * 300,
             "caption_post": "A caption", "tags": ["#Gaming", "not-a-tag", "#Gaming"],
             "category": "made up category", "highlight_words": ["clutch", "invented"],
             "why": "A reason"},
            {"id": 100, "score": 9, "hook": "out of range"},
            {"id": "bad", "score": 9},
            {"id": 0, "score": float("nan"), "hook": "nan"},
        ]}
        clean = _validated_llm_items(data, candidates)
        self.assertEqual(set(clean), {0})
        self.assertEqual(clean[0]["score"], 10.0)
        self.assertEqual(clean[0]["hook"], "Huge moment")
        self.assertEqual(len(clean[0]["title"]), 120)
        self.assertEqual(clean[0]["tags"], ["#Gaming"])
        self.assertEqual(clean[0]["category"], "highlight")
        self.assertEqual(clean[0]["highlight_words"], ["clutch"])

    def test_malformed_llm_response_does_not_break_local_ranker(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        words = [{"w": "That", "s": 0.1, "e": 0.3}, {"w": "was", "s": 0.4, "e": 0.6},
                 {"w": "a", "s": 0.7, "e": 0.8}, {"w": "great", "s": 0.9, "e": 1.2}]
        candidates = [{"text": "That was a great moment", "words": words, "dur": 10, "sig": 0.8}]
        cfg = SimpleNamespace(niche="gaming")
        env = {k: "test-key" for k in ("GEMINI_API_KEY", "OPENROUTER_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "COHERE_API_KEY")}
        with patch.dict("os.environ", env), patch("stream_clipper.llm.llm_json", return_value={"items": [{"id": "bad"}]}):
            rank_candidates(candidates, cfg)
        self.assertIn("final", candidates[0])
        self.assertIsNone(candidates[0]["llm_score"])

    def test_posting_guide(self):
        with tempfile.TemporaryDirectory() as td:
            write_posting_guide(td, [{
                "rank": 1, "file": "clip_1.mp4", "duration": 32.5, "score": 0.91,
                "category": "clutch", "source_time": "00:12:30", "layout": "split",
                "style": "viral", "caption_style": "hormozi", "hook": "NO WAY",
                "title": "Insane 1v5", "caption_post": "Insane 1v5! #gaming #clutch", "why": "High energy",
            }])
            md = (Path(td) / "POSTING.md").read_text(encoding="utf-8")
            self.assertIn("Insane 1v5", md)
            self.assertIn("High energy", md)



    def test_cold_open_maps_compressed_timeline_back_to_source_after_jump_cuts(self):
        # Source timeline has a removed 5-second silence gap. The edited timeline
        # is [0, 10] followed by [15, 30], so edited t=12 maps to source t=17.
        jump_segs = [(0.0, 10.0), (15.0, 30.0)]
        words = [
            {"w": "start", "s": 0.5, "e": 0.9},
            {"w": "payoff", "s": 11.6, "e": 12.4},
            {"w": "later", "s": 20.0, "e": 20.5},
        ]
        segs, mapped_words, peaks = apply_cold_open(jump_segs, words, [12.0], 30.0)
        # Teaser source interval is edited [11.1, 12.9] -> source [16.1, 17.9].
        self.assertAlmostEqual(segs[0][0], 16.1, places=3)
        self.assertAlmostEqual(segs[0][1], 17.9, places=3)
        self.assertEqual(mapped_words[0]["w"], "payoff")
        self.assertAlmostEqual(mapped_words[0]["s"], 0.5, places=3)
        self.assertEqual(mapped_words[1]["w"], "start")
        self.assertAlmostEqual(mapped_words[1]["s"], 2.3, places=3)
        self.assertAlmostEqual(mapped_words[-1]["s"], 21.8, places=3)
        self.assertAlmostEqual(peaks[0], 13.8, places=3)
        self.assertAlmostEqual(sum(e - s for s, e in segs), 26.8, places=3)

    def test_research_features_srt_cold_open_and_platform(self):
        cfg = parse_args(["--platform", "shorts", "--max-len", "180", "--cold-open", "true"])
        self.assertEqual(cfg.max_len, 180)
        words = [
            {"w": "Wait", "s": 0.5, "e": 0.9},
            {"w": "boom!", "s": 14.5, "e": 15.2},
        ]
        srt = build_srt(words, 16.0)
        self.assertIn("-->", srt)
        segs, cwords, cpeaks = apply_cold_open([(0.0, 25.0)], words, [15.0], 25.0)
        self.assertEqual(len(segs), 2)
        self.assertGreater(cpeaks[0], 15.0)


    def test_caption_platform_safe_positions_and_sidecars(self):
        from stream_clipper.captions import _caption_y
        self.assertEqual(_caption_y("crop", platform="reels"), 1080)
        self.assertEqual(_caption_y("crop", platform="facebook"), 1080)
        self.assertEqual(_caption_y("crop", platform="shorts"), 1080)
        self.assertEqual(_caption_y("crop", platform="tiktok"), 1080)
        from stream_clipper.captions import _hook_y
        for platform in ("all", "reels", "facebook", "shorts", "tiktok"):
            self.assertGreaterEqual(_hook_y("crop", platform=platform), 350)
        words = [
            {"w": "Arman", "s": 0.1, "e": 0.5, "p": 0.92, "p_kind": "word_probability", "asr": "local"},
            {"w": "Sarukyan", "s": 0.55, "e": 1.0, "p": 0.31, "p_kind": "word_probability", "asr": "local"},
            {"w": "wins!", "s": 1.05, "e": 1.4, "p": 0.88, "p_kind": "word_probability", "asr": "local"},
        ]
        self.assertIn("WEBVTT", build_vtt(words, 3.0))
        q = caption_quality(words)
        self.assertTrue(q["review_required"])
        self.assertEqual(q["low_confidence_words"], 1)
        with tempfile.TemporaryDirectory() as td:
            mp4 = Path(td) / "clip.mp4"
            mp4.write_bytes(b"placeholder")
            report = write_caption_assets(mp4, words, 3.0, asr_provider="local", asr_quality="accuracy")
            self.assertEqual(report["low_confidence_words"], 1)
            self.assertTrue((Path(td) / "clip.srt").exists())
            self.assertTrue((Path(td) / "clip.vtt").exists())
            self.assertTrue((Path(td) / "clip_caption_review.csv").exists())
            review = (Path(td) / "clip_caption_review.csv").read_text(encoding="utf-8-sig")
            self.assertIn("Sarukyan", review)
            self.assertIn("REVIEW", review)


    def test_groq_provider_is_strict_when_explicitly_selected(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from stream_clipper.audio_hype import transcribe
        cfg = SimpleNamespace(asr_provider="groq", asr_quality="accuracy", whisper_model="medium", language="en", niche="podcast", asr_hints="")
        with patch.dict("os.environ", {"GROQ_ASR_API_KEY": "", "GROQ_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(RuntimeError, "is missing"):
                transcribe(np.zeros(16000, dtype=np.int16), cfg)

    def test_groq_word_timestamp_mapping(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from stream_clipper.audio_hype import _groq_transcribe
        class FakeResponse:
            status_code = 200
            text = ""
            def json(self):
                return {
                    "text": "Hello world.",
                    "words": [
                        {"word": "Hello", "start": 0.1, "end": 0.4},
                        {"word": "world.", "start": 0.45, "end": 0.9},
                    ],
                    "segments": [{"start": 0.0, "end": 1.0, "avg_logprob": -0.1}],
                }
        cfg = SimpleNamespace(language="en", niche="podcast", asr_hints="Joe Rogan")
        with patch.dict("os.environ", {"GROQ_API_KEY": "test-key", "GROQ_ASR_API_KEY": ""}, clear=False):
            with patch("requests.post", return_value=FakeResponse()) as post:
                text, words = _groq_transcribe(np.zeros(16000, dtype=np.int16), cfg)
        self.assertEqual(text, "Hello world.")
        self.assertEqual(len(words), 2)
        self.assertEqual(words[0]["asr"], "groq")
        self.assertEqual(words[0]["p_kind"], "segment_proxy")
        self.assertAlmostEqual(words[0]["p"], np.exp(-0.1), places=4)
        self.assertEqual(post.call_args.kwargs["timeout"], (15, 180))

    def test_groq_large_audio_is_chunked_and_overlap_timestamps_are_merged(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from stream_clipper.audio_hype import _groq_transcribe

        class FakeResponse:
            status_code = 200
            text = ""
            def __init__(self, payload):
                self.payload = payload
            def json(self):
                return self.payload

        responses = [
            FakeResponse({
                "text": "hello there",
                "words": [
                    {"word": "hello", "start": 0.10, "end": 0.35},
                    {"word": "there", "start": 1.25, "end": 1.45},
                ],
                "segments": [{"start": 0.0, "end": 1.5, "avg_logprob": -0.1}],
            }),
            FakeResponse({
                "text": "there again",
                "words": [
                    {"word": "there", "start": 0.0, "end": 0.20},
                    {"word": "again", "start": 0.30, "end": 0.55},
                ],
                "segments": [{"start": 0.0, "end": 1.75, "avg_logprob": -0.05}],
            }),
        ]
        cfg = SimpleNamespace(language="en", niche="podcast", asr_hints="Joe Rogan")
        env = {
            "GROQ_API_KEY": "test-key", "GROQ_ASR_API_KEY": "",
            "GROQ_ASR_CHUNK_SECONDS": "2", "GROQ_ASR_CHUNK_OVERLAP": "0.25",
        }
        with patch.dict("os.environ", env, clear=False):
            with patch("requests.post", side_effect=responses) as post:
                text, words = _groq_transcribe(np.zeros(3 * 16000, dtype=np.int16), cfg)
        self.assertEqual(post.call_count, 2)
        self.assertEqual([w["w"] for w in words], ["hello", "there", "again"])
        self.assertEqual(text, "hello there again")
        self.assertAlmostEqual(words[2]["s"], 1.55, places=2)


if __name__ == "__main__":
    unittest.main()
