"""Configuration, presets, themes, and CLI/environment parsing for Stream Clipper v5."""
import argparse
import os

SR = 16000
PAD = 0.8
MIN_LIVE_SCORE = float(os.getenv("MIN_LIVE_SCORE", "0.22"))

NICHE_HINT = {
    "gaming": "gaming stream: clutch plays, rage, jump scares, fails, epic wins, funny reactions to the game or chat",
    "irl": "IRL stream: unexpected events, confrontations, funny interactions with strangers or chat, shocking moments",
    "podcast": "podcast: hot takes, strong opinions, funny stories, arguments, emotional or controversial statements, quotable lines",
    "just_chatting": "Just Chatting / commentary: hilarious stories, unhinged rants, chat roasting, emotional reactions, viral takes",
}

NICHE_SIGNAL_WEIGHT = {"gaming": 0.48, "irl": 0.38, "podcast": 0.22, "just_chatting": 0.28}

QUALITY = {
    "standard": ("veryfast", 21),
    "high": ("medium", 17),
    "max": ("slow", 14),
}

# Editing styles control pacing, punch-in zooms, peak flashes, color grading, progress bar, SFX, and audio mastering
EDIT_STYLES = {
    "viral": {
        "zoom_punch": True,
        "zoom_strength": 0.16,
        "slow_push": 0.045,
        "pattern_interrupt": True,
        "peak_flash": True,
        "flash_strength": 0.14,
        "color_grade": "contrast=1.07:saturation=1.14:brightness=0.01",
        "color_balance": "",
        "film_grain": False,
        "vignette": True,
        "sharpen": 0.48,
        "progress_bar": True,
        "progress_color": "0xFFE600",
        "divider_color": "0xFFE600",
        "hook_accent": (255, 230, 0),
        "hook_duration": 3.5,
        "compress_audio": True,
        "voice_eq": False,
        "sfx": True,
    },
    "gaming_pro": {
        "zoom_punch": True,
        "zoom_strength": 0.18,
        "slow_push": 0.03,
        "pattern_interrupt": True,
        "peak_flash": True,
        "flash_strength": 0.18,
        "color_grade": "contrast=1.08:saturation=1.16:brightness=0.01",
        "color_balance": "",
        "film_grain": False,
        "vignette": True,
        "sharpen": 0.58,
        "progress_bar": True,
        "progress_color": "0x00F0FF",
        "divider_color": "0x00F0FF",
        "hook_accent": (0, 240, 255),
        "hook_duration": 3.4,
        "compress_audio": True,
        "voice_eq": False,
        "sfx": True,
    },
    "chaos": {
        "zoom_punch": True,
        "zoom_strength": 0.24,
        "slow_push": 0.05,
        "pattern_interrupt": True,
        "peak_flash": True,
        "flash_strength": 0.24,
        "color_grade": "contrast=1.11:saturation=1.22:brightness=0.02",
        "color_balance": "",
        "film_grain": False,
        "vignette": True,
        "sharpen": 0.55,
        "progress_bar": True,
        "progress_color": "0xFF2E63",
        "divider_color": "0xFF2E63",
        "hook_accent": (255, 46, 99),
        "hook_duration": 3.2,
        "compress_audio": True,
        "voice_eq": False,
        "sfx": True,
    },
    "cinematic": {
        "zoom_punch": False,
        "zoom_strength": 0.0,
        "slow_push": 0.07,
        "pattern_interrupt": False,
        "peak_flash": False,
        "flash_strength": 0.0,
        "color_grade": "contrast=1.09:saturation=1.05:gamma=0.96",
        "color_balance": "rs=-0.02:gs=0.0:bs=0.03:rh=0.03:gh=0.01:bh=-0.02",
        "film_grain": True,
        "vignette": True,
        "sharpen": 0.30,
        "progress_bar": False,
        "progress_color": "0xFFFFFF",
        "divider_color": "0xE5E5E5",
        "hook_accent": (255, 255, 255),
        "hook_duration": 3.8,
        "compress_audio": True,
        "voice_eq": True,
        "sfx": False,
    },
    "podcast_pro": {
        "zoom_punch": True,
        "zoom_strength": 0.08,
        "slow_push": 0.05,
        "pattern_interrupt": True,
        "peak_flash": False,
        "flash_strength": 0.0,
        "color_grade": "contrast=1.05:saturation=1.06:brightness=0.01",
        "color_balance": "rh=0.02:gh=0.01:bh=-0.01",
        "film_grain": False,
        "vignette": True,
        "sharpen": 0.38,
        "progress_bar": True,
        "progress_color": "0xFFB703",
        "divider_color": "0xFFB703",
        "hook_accent": (255, 183, 3),
        "hook_duration": 4.0,
        "compress_audio": True,
        "voice_eq": True,
        "sfx": False,
    },
    "noir": {
        "zoom_punch": True,
        "zoom_strength": 0.12,
        "slow_push": 0.06,
        "pattern_interrupt": False,
        "peak_flash": False,
        "flash_strength": 0.0,
        "color_grade": "contrast=1.18:saturation=0.55:brightness=-0.02",
        "color_balance": "rs=-0.03:bs=0.04",
        "film_grain": True,
        "vignette": True,
        "sharpen": 0.42,
        "progress_bar": False,
        "progress_color": "0xE63946",
        "divider_color": "0xE63946",
        "hook_accent": (230, 57, 70),
        "hook_duration": 3.6,
        "compress_audio": True,
        "voice_eq": True,
        "sfx": False,
    },
    "esports": {
        "zoom_punch": True,
        "zoom_strength": 0.12,
        "slow_push": 0.018,
        "pattern_interrupt": False,
        "peak_flash": False,
        "flash_strength": 0.0,
        "color_grade": "contrast=1.08:saturation=1.10:brightness=0.005",
        "color_balance": "",
        "film_grain": False,
        "vignette": False,
        "sharpen": 0.62,
        "progress_bar": True,
        "progress_color": "0x37E6A5",
        "divider_color": "0x37E6A5",
        "hook_accent": (55, 230, 165),
        "hook_duration": 2.8,
        "compress_audio": True,
        "voice_eq": False,
        "sfx": False,
    },
    "editorial": {
        "zoom_punch": False,
        "zoom_strength": 0.0,
        "slow_push": 0.025,
        "pattern_interrupt": False,
        "peak_flash": False,
        "flash_strength": 0.0,
        "color_grade": "contrast=1.06:saturation=1.04:brightness=0.005",
        "color_balance": "rh=0.015:gh=0.005:bh=-0.01",
        "film_grain": False,
        "vignette": False,
        "sharpen": 0.32,
        "progress_bar": False,
        "progress_color": "0xFFFFFF",
        "divider_color": "0xFFFFFF",
        "hook_accent": (255, 255, 255),
        "hook_duration": 3.8,
        "compress_audio": True,
        "voice_eq": True,
        "sfx": False,
    },
    "reaction": {
        "zoom_punch": True,
        "zoom_strength": 0.20,
        "slow_push": 0.035,
        "pattern_interrupt": True,
        "peak_flash": False,
        "flash_strength": 0.0,
        "color_grade": "contrast=1.08:saturation=1.12:brightness=0.005",
        "color_balance": "",
        "film_grain": False,
        "vignette": True,
        "sharpen": 0.42,
        "progress_bar": True,
        "progress_color": "0xFF4D6D",
        "divider_color": "0xFF4D6D",
        "hook_accent": (255, 77, 109),
        "hook_duration": 3.0,
        "compress_audio": True,
        "voice_eq": True,
        "sfx": True,
    },
    "clean": {
        "zoom_punch": False,
        "zoom_strength": 0.0,
        "slow_push": 0.0,
        "pattern_interrupt": False,
        "peak_flash": False,
        "flash_strength": 0.0,
        "color_grade": "",
        "color_balance": "",
        "film_grain": False,
        "vignette": False,
        "sharpen": 0.25,
        "progress_bar": False,
        "progress_color": "0xFFFFFF",
        "divider_color": "0xCCCCCC",
        "hook_accent": (255, 255, 255),
        "hook_duration": 3.8,
        "compress_audio": False,
        "voice_eq": False,
        "sfx": False,
    },
}

CAPTION_STYLES = ["hormozi", "karaoke", "neon", "boxed", "minimal", "kinetic"]
LAYOUT_CHOICES = ["auto", "split", "pip", "podcast_split", "speaker_track", "crop", "fill"]
BG_STYLES = ["blur", "gradient", "black"]
PLATFORM_CHOICES = ["all", "tiktok", "reels", "facebook", "shorts"]


def truthy(v):
    return str(v).strip().lower() in ("1", "true", "yes", "on")


def parse_args(argv=None):
    e = os.getenv
    ap = argparse.ArgumentParser(description="Stream Clipper v5 - AI stream editing & highlight clipping")
    ap.add_argument("--url", default=e("IN_URL", ""))
    ap.add_argument("--mode", default=e("IN_MODE", "auto"), choices=["auto", "vod", "live", "selftest", "preview"])
    ap.add_argument("--niche", default=e("IN_NICHE", "gaming"), choices=list(NICHE_HINT))
    ap.add_argument("--platform", default=e("IN_PLATFORM", "all"), choices=PLATFORM_CHOICES)
    ap.add_argument("--asr-provider", dest="asr_provider", default=e("IN_ASR_PROVIDER", "auto"), choices=["auto", "groq", "local"])
    ap.add_argument("--asr-quality", dest="asr_quality", default=e("IN_ASR_QUALITY", "accuracy"), choices=["fast", "balanced", "accuracy"])
    ap.add_argument("--asr-hints", dest="asr_hints", default=e("IN_ASR_HINTS", ""), help="Comma-separated names, games, brands, slang, and specialist terms to spell correctly")
    ap.add_argument("--num-clips", dest="num_clips", type=int, default=int(e("IN_NUM_CLIPS", "5") or 5))
    ap.add_argument("--clip-len", dest="clip_len", type=int, default=int(e("IN_CLIP_LEN", "45") or 45))
    ap.add_argument("--min-len", dest="min_len", type=int, default=int(e("IN_MIN_LEN", "18") or 18))
    ap.add_argument("--max-len", dest="max_len", type=int, default=int(e("IN_MAX_LEN", "180") or 180))
    ap.add_argument("--start", default=e("IN_START", ""))
    ap.add_argument("--end", default=e("IN_END", ""))
    ap.add_argument("--segment-minutes", dest="segment_minutes", type=float, default=float(e("IN_SEGMENT_MINUTES", "10") or 10))
    ap.add_argument("--live-max-minutes", dest="live_max_minutes", type=float, default=float(e("IN_LIVE_MAX_MINUTES", "330") or 330))

    # Editing, captions & layout options
    ap.add_argument("--style", default=e("IN_STYLE", "viral"), choices=list(EDIT_STYLES))
    ap.add_argument("--captions", default=e("IN_CAPTIONS", "true"))
    ap.add_argument("--caption-style", dest="caption_style", default=e("IN_CAPTION_STYLE", "hormozi"), choices=CAPTION_STYLES)
    ap.add_argument("--hook", default=e("IN_HOOK", "true"))
    ap.add_argument("--hook-duration", dest="hook_duration", default=e("IN_HOOK_DURATION", "auto"))
    ap.add_argument("--cold-open", dest="cold_open", default=e("IN_COLD_OPEN", "auto"))
    ap.add_argument("--pattern-interrupts", dest="pattern_interrupts", default=e("IN_PATTERN_INTERRUPTS", "auto"))
    ap.add_argument("--progress-bar", dest="progress_bar", default=e("IN_PROGRESS_BAR", "auto"))
    ap.add_argument("--trim-silence", dest="trim_silence", default=e("IN_TRIM_SILENCE", "auto"))
    ap.add_argument("--denoise", default=e("IN_DENOISE", "auto"))
    ap.add_argument("--sfx", default=e("IN_SFX", "auto"))
    ap.add_argument("--censor", default=e("IN_CENSOR", "false"))

    ap.add_argument("--resolution", default=e("IN_RESOLUTION", "1080"), choices=["1080", "1440"])
    ap.add_argument("--focus", default=e("IN_FOCUS", "auto"), choices=["auto", "action", "center", "face", "left", "right"])
    ap.add_argument("--layout", default=e("IN_LAYOUT", "auto"), choices=LAYOUT_CHOICES)
    ap.add_argument("--facecam", default=e("IN_FACECAM", "auto"),
                    choices=["auto", "none", "top-left", "top-right", "bottom-left", "bottom-right"])
    ap.add_argument("--cam-size", dest="cam_size", default=e("IN_CAM_SIZE", "25"))
    ap.add_argument("--cam-ratio", dest="cam_ratio", type=float, default=float(e("IN_CAM_RATIO", "0.40") or 0.40))
    ap.add_argument("--game-fit", dest="game_fit", default=e("IN_GAME_FIT", "fill"), choices=["fill", "wide"])
    ap.add_argument("--bg-style", dest="bg_style", default=e("IN_BG_STYLE", "blur"), choices=BG_STYLES)

    ap.add_argument("--music-file", dest="music_file", default=e("IN_MUSIC_FILE", ""), help="Optional user-supplied / licensed background music file")
    ap.add_argument("--cache-dir", dest="cache_dir", default=e("IN_CACHE_DIR", ""), help="Persistent ASR cache directory")
    ap.add_argument("--music-volume", dest="music_volume", type=float, default=float(e("IN_MUSIC_VOLUME", "0.12") or 0.12))
    ap.add_argument("--analysis-level", dest="analysis_level", default=e("IN_ANALYSIS_LEVEL", "balanced"), choices=["fast", "balanced", "deep"])
    ap.add_argument("--dedupe-similarity", dest="dedupe_similarity", type=float, default=float(e("IN_DEDUPE_SIMILARITY", "0.72") or 0.72))
    ap.add_argument("--quality", default=e("IN_QUALITY", "high"), choices=list(QUALITY))
    ap.add_argument("--hwaccel", default=e("IN_HWACCEL", "auto"), choices=["auto", "none", "nvenc", "videotoolbox", "qsv", "vaapi"])
    ap.add_argument("--snap", default=e("IN_SNAP", "true"))
    ap.add_argument("--language", default=e("IN_LANGUAGE", "auto"))
    ap.add_argument("--whisper-model", dest="whisper_model", default=e("IN_WHISPER_MODEL", "medium"))
    ap.add_argument("--fps", default=e("IN_FPS", "auto"))
    ap.add_argument("--workers", type=int, default=int(e("IN_WORKERS", "0") or 0))
    ap.add_argument("--auto-continue", dest="auto_continue", default=e("IN_AUTO_CONTINUE", "true"))
    ap.add_argument("--chain-index", dest="chain_index", default=e("IN_CHAIN_INDEX", "0") or "0")
    ap.add_argument("--out", default=e("OUT_DIR", "output"))

    c = ap.parse_args(argv)
    c.captions = truthy(c.captions)
    c.hook = truthy(c.hook)
    c.censor = truthy(c.censor)
    c.auto_continue = truthy(c.auto_continue)
    c.snap = truthy(c.snap)
    if c.platform == "shorts":
        # YouTube currently accepts Shorts up to three minutes; keep the chosen duration intact.
        c.max_len = min(c.max_len, 180)
    c.clip_len = max(12, min(int(c.clip_len), 180))
    c.max_len = max(c.min_len, min(int(c.max_len), 180))
    c.music_volume = min(0.35, max(0.0, c.music_volume))
    c.dedupe_similarity = min(0.95, max(0.30, c.dedupe_similarity))
    return c
