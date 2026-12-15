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
from stream_clipper.captions import build_ass, build_srt, render_hook_banner_png
from stream_clipper.config import CAPTION_STYLES, EDIT_STYLES, parse_args
from stream_clipper.delivery import write_posting_guide
from stream_clipper.llm import rank_candidates, transcript_features
from stream_clipper.pipeline import _cache_key, _text_similarity
from stream_clipper.vision import detect_gameplay_focus, extract_dominant_colors, track_gameplay_x


class TestStreamClipperV5(unittest.TestCase):
    def test_config_presets(self):
        cfg = parse_args(["--style", "gaming_pro", "--caption-style", "kinetic", "--bg-style", "gradient"])
        self.assertEqual(cfg.style, "gaming_pro")
        self.assertEqual(cfg.caption_style, "kinetic")
        self.assertEqual(cfg.bg_style, "gradient")
        self.assertEqual(len(EDIT_STYLES), 10)
        self.assertEqual(len(CAPTION_STYLES), 6)
        music_cfg = parse_args(["--music-volume", "0.5", "--analysis-level", "deep"])
        self.assertEqual(music_cfg.music_volume, 0.35)  # clamped to prevent music masking speech
        self.assertEqual(music_cfg.analysis_level, "deep")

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



    def test_research_features_srt_cold_open_and_platform(self):
        cfg = parse_args(["--platform", "shorts", "--max-len", "65", "--cold-open", "true"])
        self.assertEqual(cfg.max_len, 58)
        words = [
            {"w": "Wait", "s": 0.5, "e": 0.9},
            {"w": "boom!", "s": 14.5, "e": 15.2},
        ]
        srt = build_srt(words, 16.0)
        self.assertIn("-->", srt)
        segs, cwords, cpeaks = apply_cold_open([(0.0, 25.0)], words, [15.0], 25.0)
        self.assertEqual(len(segs), 2)
        self.assertGreater(cpeaks[0], 15.0)

if __name__ == "__main__":
    unittest.main()
