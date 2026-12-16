"""Multi-band audio hype detection, chat velocity acceleration, dynamic bounds, jump-cuts, and micro-SFX synthesis."""
import math
import os
import re
import threading
import time
import wave

import numpy as np

from .config import SR
from .media import log

HYPE_CHAT_RE = re.compile(
    r"\b(kekw|lulw?|omegalul|poggers|pog|monkas|monkaw|pepega|pepelaugh|catjam|icant|aware|"
    r"aintnoway|no\s*shot|deadass|cooked|cinema|batchest|gigachad|sadge|copium|sheesh|ayooo?|"
    r"clip(\s*it)?|wtf|omg|bro|bruh|insane|crazy|clutch|gg|ez|rip|o7|holyy?|w+|l+)\b|[!?]{2,}",
    re.IGNORECASE,
)

_whisper = None
_whisper_name = None
_wlock = threading.Lock()


def robust_z(v):
    if len(v) == 0:
        return v
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826 + 1e-6
    return (v - med) / mad


def smooth(v, w):
    w = max(1, int(w))
    if w == 1 or len(v) == 0:
        return v.copy()
    k = np.ones(w, dtype=np.float32) / w
    pad = w // 2
    vp = np.pad(v, (pad, w - 1 - pad), mode="edge")
    return np.convolve(vp, k, mode="valid")


def audio_signal(a16):
    """Per-second excitement (0..1) combining loudness, bursts, scream band, spectral flux, and quiet->loud contrast."""
    n = len(a16) // SR
    if n <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    db = np.zeros(n, dtype=np.float32)
    zc = np.zeros(n, dtype=np.float32)
    hi_ratio = np.zeros(n, dtype=np.float32)
    flux = np.zeros(n, dtype=np.float32)

    win = np.hanning(SR).astype(np.float32)
    prev_mag = None
    step = 200

    for s in range(0, n, step):
        e = min(n, s + step)
        x = a16[s * SR:e * SR].astype(np.float32).reshape(e - s, SR) / 32768.0
        db[s:e] = 20.0 * np.log10(np.sqrt((x ** 2).mean(1)) + 1e-7)
        zc[s:e] = (np.diff(np.signbit(x), axis=1) != 0).sum(1) / SR

        spec = np.abs(np.fft.rfft(x * win, axis=1))
        total_e = spec[:, 50:7500].sum(1) + 1e-6
        hi_e = spec[:, 2000:6000].sum(1)
        hi_ratio[s:e] = hi_e / total_e

        if prev_mag is not None:
            shifted = np.vstack([prev_mag[None, :], spec[:-1]])
        else:
            shifted = np.vstack([spec[0:1], spec[:-1]])
        diff = np.maximum(0.0, spec - shifted)
        flux[s:e] = diff.sum(1) / total_e
        prev_mag = spec[-1]

    loud = np.clip(robust_z(db) / 4.0, 0, 1)
    local = smooth(db, 61)
    burst = np.clip((db - local) / 11.0, 0, 1)
    # Sudden jump from quiet tension (prev 5s) to loud payoff
    prev_quiet = np.concatenate([[db[0]] * 4, smooth(db, 5)[:-4]]) if n > 4 else db
    jump = np.clip((db - prev_quiet) / 12.0, 0, 1)
    zgate = np.clip(robust_z(zc) / 4.0, 0, 1) * (db > np.median(db))
    scream = np.clip(robust_z(hi_ratio) / 3.5, 0, 1) * (db > np.median(db) - 3.0)
    onset = np.clip(robust_z(flux) / 4.0, 0, 1) * (db > np.median(db) - 5.0)

    sig = 0.30 * loud + 0.26 * burst + 0.12 * jump + 0.12 * zgate + 0.11 * scream + 0.09 * onset
    sig[db < -55] = 0
    return np.clip(sig, 0, 1), db


def chat_signal(chat_events, n):
    """Compute per-second chat excitement combining weighted velocity and sudden acceleration."""
    if not chat_events or len(chat_events) < 10 or n <= 0:
        return None
    counts = np.zeros(n, dtype=np.float32)
    valid = 0
    for item in chat_events:
        if isinstance(item, (tuple, list)):
            t, w = float(item[0]), float(item[1])
        else:
            t, w = float(item), 1.0
        idx = int(t)
        if 0 <= idx < n:
            counts[idx] += w
            valid += 1
    if valid < 10:
        return None
    vel = smooth(counts, 5)
    base = smooth(counts, 45)
    accel = np.maximum(0.0, vel - base)
    norm_vel = np.clip(vel / (np.percentile(vel, 98) + 1e-6), 0, 1)
    norm_acc = np.clip(accel / (np.percentile(accel, 98) + 1e-6), 0, 1)
    return np.clip(0.65 * norm_vel + 0.35 * norm_acc, 0, 1)


def score_chat_message(msg):
    """Weight a chat message higher when it contains emotes, hype words, caps, or exclamation bursts."""
    txt = str(msg.get("message") or "")
    w = 1.0
    if HYPE_CHAT_RE.search(txt):
        w += 1.5
    letters = [ch for ch in txt if ch.isalpha()]
    if len(letters) >= 4 and sum(ch.isupper() for ch in letters) / len(letters) > 0.7:
        w += 0.8
    if txt.count("?") >= 3 or txt.count("!") >= 3:
        w += 0.5
    return min(4.0, w)


def heat_signal(info, start, n):
    hm = (info or {}).get("heatmap")
    if not hm:
        return None
    arr = np.zeros(int((info.get("duration") or 0) + 2), dtype=np.float32)
    for b in hm:
        arr[int(b["start_time"]):int(math.ceil(b["end_time"]))] = b["value"]
    out = arr[int(start):int(start) + n]
    if len(out) < n:
        out = np.pad(out, (0, n - len(out)))
    return out if out.max() > 0 else None


def combine_signals(audio, chat, heat, visual=None):
    """Fuse independent signals; absent signals are removed and weights renormalized."""
    parts, ws = [audio], [0.52]
    if chat is not None:
        parts.append(chat)
        ws.append(0.32)
    if heat is not None:
        parts.append(heat)
        ws.append(0.20)
    if visual is not None:
        parts.append(visual)
        ws.append(0.14)
    target = len(audio)
    aligned = []
    for part in parts:
        arr = np.asarray(part, dtype=np.float32).reshape(-1)
        if len(arr) != target:
            if len(arr) == 0:
                arr = np.zeros(target, dtype=np.float32)
            elif target == 1:
                arr = np.asarray([float(arr[0])], dtype=np.float32)
            else:
                arr = np.interp(np.linspace(0, max(0, len(arr) - 1), target), np.arange(len(arr)), arr).astype(np.float32)
        aligned.append(arr)
    weights = np.asarray(ws, dtype=np.float32)
    weights /= max(float(weights.sum()), 1e-8)
    return np.clip(sum(w * p for w, p in zip(weights, aligned)), 0.0, 1.0)


def pick_peaks(sig, clip_len, count):
    n = len(sig)
    sm = smooth(sig, max(3, int(min(10, clip_len / 4))))
    res = []
    for _ in range(count):
        i = int(np.argmax(sm))
        if sm[i] <= 0.03:
            break
        res.append((i, float(sm[i])))
        sm[max(0, i - int(clip_len * 0.85)):min(n, i + int(clip_len * 0.85))] = -1
    return res


def valley_start(sig, peak_idx, clip_len, n):
    """Place clip start in a setup valley 50-68% of clip_len before the payoff peak."""
    ideal = peak_idx - 0.58 * clip_len
    lo = max(0.0, peak_idx - 0.75 * clip_len)
    hi = max(lo + 1.0, peak_idx - 0.40 * clip_len)
    lo_i, hi_i = int(lo), min(n - 1, int(hi))
    if hi_i > lo_i + 2:
        win = smooth(sig[lo_i:hi_i + 1], 3)
        idx_grid = np.arange(lo_i, hi_i + 1, dtype=np.float32)
        cost = win + 0.18 * np.abs(idx_grid - ideal) / max(clip_len, 1.0)
        s0 = float(lo_i + int(np.argmin(cost)))
    else:
        s0 = max(0.0, ideal)
    return float(min(max(0.0, s0), max(0.0, n - clip_len)))


def fetch_vod_chat(url, start, end, limit=120):
    events = []

    def work():
        try:
            from chat_downloader import ChatDownloader
            chat = ChatDownloader().get_chat(url, start_time=int(start), end_time=int(end),
                                             message_groups=["messages"])
            for m in chat:
                t = m.get("time_in_seconds")
                if t is not None:
                    events.append((float(t) - start, score_chat_message(m)))
        except Exception as e:
            log("chat replay not available:", str(e)[:120])

    th = threading.Thread(target=work, daemon=True)
    th.start()
    th.join(limit)
    log(f"chat messages collected: {len(events)}")
    return list(events)


LIVE_CHAT = []
_LIVE_CHAT_LOCK = threading.Lock()


def start_live_chat(url):
    def work():
        try:
            from chat_downloader import ChatDownloader
            for m in ChatDownloader().get_chat(url, message_groups=["messages"]):
                with _LIVE_CHAT_LOCK:
                    LIVE_CHAT.append((time.time(), score_chat_message(m)))
        except Exception as e:
            log("live chat not available:", str(e)[:120])

    threading.Thread(target=work, daemon=True).start()


def get_live_chat_snapshot():
    with _LIVE_CHAT_LOCK:
        return list(LIVE_CHAT)


def get_whisper(name):
    """Load faster-whisper on CUDA when available; use quantized CPU as a safe fallback."""
    global _whisper, _whisper_name
    if _whisper is None or _whisper_name != name:
        from faster_whisper import WhisperModel
        device = os.getenv("WHISPER_DEVICE", "auto").lower()
        compute = os.getenv("WHISPER_COMPUTE_TYPE", "auto").lower()
        if device == "auto":
            try:
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                device = "cpu"
        if compute == "auto":
            compute = "float16" if device == "cuda" else "int8"
        try:
            _whisper = WhisperModel(
                name, device=device, compute_type=compute,
                cpu_threads=max(1, min(os.cpu_count() or 2, 8)),
                num_workers=1,
            )
            _whisper_name = name
            log(f"Whisper ready: model={name}, device={device}, compute={compute}")
        except Exception as exc:
            if device == "cpu":
                raise
            log("Whisper GPU load failed; retrying on CPU:", str(exc)[:160])
            _whisper = WhisperModel(name, device="cpu", compute_type="int8", cpu_threads=max(1, min(os.cpu_count() or 2, 8)))
            _whisper_name = name
    return _whisper


def _asr_prompt(cfg):
    hints = str(getattr(cfg, "asr_hints", "") or "").strip()
    niche = str(getattr(cfg, "niche", "") or "").replace("_", " ")
    base = f"Accurate verbatim transcription of a {niche} recording. Preserve names, slang, numbers, and the original spoken language."
    if hints:
        base += " Correct spellings and vocabulary: " + hints
    return base[:900]


def _groq_transcribe(a16, cfg):
    """High-accuracy hosted ASR with word timestamps and safe sub-25 MB WAV chunks."""
    import io
    import math
    import requests
    import wave

    api_key = os.getenv("GROQ_ASR_API_KEY") or os.getenv("GROQ_API_KEY")
    if not api_key:
        return None

    audio = np.asarray(a16, dtype=np.int16).reshape(-1)
    if not len(audio):
        return "", []

    # Groq's documented 25 MB upload ceiling is easy to exceed with long
    # uncompressed PCM WAVs. Eight-minute 16 kHz mono chunks stay comfortably
    # below the ceiling; a short overlap protects words at chunk boundaries.
    chunk_seconds = max(1, int(os.getenv("GROQ_ASR_CHUNK_SECONDS", "480")))
    overlap_seconds = max(0.0, float(os.getenv("GROQ_ASR_CHUNK_OVERLAP", "1.5")))
    overlap_seconds = min(overlap_seconds, chunk_seconds / 4.0)
    chunk_frames = chunk_seconds * SR
    overlap_frames = int(overlap_seconds * SR)
    chunk_count = max(1, int(math.ceil(len(audio) / chunk_frames)))
    span = int(math.ceil(len(audio) / chunk_count))

    model = os.getenv("GROQ_ASR_MODEL", "whisper-large-v3")
    data = [
        ("model", model),
        ("response_format", "verbose_json"),
        ("temperature", "0"),
        ("timestamp_granularities[]", "word"),
        ("timestamp_granularities[]", "segment"),
        ("prompt", _asr_prompt(cfg)[:600]),
    ]
    lang = str(getattr(cfg, "language", "auto") or "auto")
    if lang not in ("", "auto"):
        data.append(("language", lang))

    words = []
    texts = []
    for part_idx in range(chunk_count):
        core_start = part_idx * span
        core_end = min(len(audio), (part_idx + 1) * span)
        chunk_start = max(0, core_start - overlap_frames) if part_idx else 0
        chunk_end = core_end
        chunk = audio[chunk_start:chunk_end]

        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SR)
            wf.writeframes(chunk.astype("<i2", copy=False).tobytes())

        try:
            response = requests.post(
                "https://api.groq.com/openai/v1/audio/transcriptions",
                headers={"Authorization": f"Bearer {api_key}"},
                data=data,
                files={"file": (f"stream_clip_part_{part_idx + 1}.wav", buf.getvalue(), "audio/wav")},
                timeout=(15, 180),
            )
            if response.status_code != 200:
                raise RuntimeError(f"Groq ASR HTTP {response.status_code}: {response.text[:350]}")
            payload = response.json()
            raw_words = payload.get("words") or []
            segments = payload.get("segments") or []
            if not raw_words:
                raise RuntimeError(f"Groq ASR part {part_idx + 1} did not include word timestamps")

            part_words = []
            seg_idx = 0
            for item in raw_words:
                token = str(item.get("word", "")).strip()
                if not token:
                    continue
                local_start = float(item.get("start", 0))
                local_end = float(item.get("end", local_start))
                while seg_idx + 1 < len(segments) and float(segments[seg_idx].get("end", -1)) < local_start:
                    seg_idx += 1
                seg = segments[seg_idx] if segments else None
                if seg and not (float(seg.get("start", -1)) <= local_start <= float(seg.get("end", -1))):
                    seg = None
                conf = None
                if seg and seg.get("avg_logprob") is not None:
                    # A segment-level proxy, not a calibrated word probability.
                    conf = float(np.clip(np.exp(float(seg["avg_logprob"])), 0.0, 1.0))
                part_words.append({
                    "w": token,
                    "s": chunk_start / SR + local_start,
                    "e": chunk_start / SR + max(local_start + 0.02, local_end),
                    "p": conf,
                    "p_kind": "segment_proxy",
                    "asr": "groq",
                    "_part": part_idx,
                })
            part_words.sort(key=lambda w: (w["s"], w["e"]))

            # Adjacent requests intentionally overlap. Drop only near-identical
            # tokens whose time intervals overlap across different chunks; do
            # not deduplicate normal repeated words within a single chunk.
            for word in part_words:
                norm = re.sub(r"[^a-z0-9]", "", word["w"].lower())
                duplicate_idx = None
                if part_idx > 0 and word["s"] <= (core_start / SR + overlap_seconds + 0.35):
                    for idx in range(max(0, len(words) - 24), len(words)):
                        prev = words[idx]
                        prev_norm = re.sub(r"[^a-z0-9]", "", prev["w"].lower())
                        intersection = min(word["e"], prev["e"]) - max(word["s"], prev["s"])
                        shorter = max(0.02, min(word["e"] - word["s"], prev["e"] - prev["s"]))
                        if prev["_part"] != part_idx and norm and norm == prev_norm and intersection / shorter >= 0.5:
                            duplicate_idx = idx
                            break
                if duplicate_idx is None:
                    words.append(word)
                else:
                    old = words[duplicate_idx]
                    old_p, new_p = old.get("p"), word.get("p")
                    if new_p is not None and (old_p is None or new_p > old_p):
                        words[duplicate_idx] = word
            texts.append(str(payload.get("text") or "").strip())
            log(f"ASR: Groq {model}, part {part_idx + 1}/{chunk_count}, {len(part_words)} word timestamps")
        except Exception as exc:
            log(f"Groq ASR part {part_idx + 1}/{chunk_count} failed:", str(exc)[:220])
            return None

    words.sort(key=lambda w: (w["s"], w["e"]))
    for word in words:
        word.pop("_part", None)
    text = " ".join(w["w"] for w in words).strip() or " ".join(t for t in texts if t)
    log(f"ASR: Groq {model}, {chunk_count} request(s), {len(words)} merged word timestamps")
    return text, words


def transcribe(a16, cfg):
    """Verbatim ASR with optional hosted Whisper large-v3 and accuracy-focused local fallback."""
    provider = str(getattr(cfg, "asr_provider", os.getenv("IN_ASR_PROVIDER", "auto")) or "auto").lower()
    api_key = os.getenv("GROQ_ASR_API_KEY") or os.getenv("GROQ_API_KEY")
    if provider == "groq":
        if not api_key:
            raise RuntimeError("ASR provider is set to Groq, but GROQ_ASR_API_KEY/GROQ_API_KEY is missing")
        hosted = _groq_transcribe(a16, cfg)
        if hosted is None:
            raise RuntimeError("Groq ASR was selected but transcription failed; see the preceding ASR error")
        return hosted
    if provider == "auto" and api_key:
        hosted = _groq_transcribe(a16, cfg)
        if hosted is not None:
            return hosted
        log("ASR auto mode: using local Whisper fallback after hosted transcription failed")

    x = a16.astype(np.float32) / 32768.0
    quality = str(getattr(cfg, "asr_quality", "accuracy") or "accuracy").lower()
    beam = {"fast": 1, "balanced": 3, "accuracy": 5}.get(quality, 5)
    prompt = _asr_prompt(cfg)
    with _wlock:
        model = get_whisper(cfg.whisper_model)
        try:
            segs, _ = model.transcribe(
                x,
                language=None if cfg.language in ("", "auto") else cfg.language,
                word_timestamps=True,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 350, "speech_pad_ms": 180},
                beam_size=beam,
                best_of=5,
                temperature=0.0,
                initial_prompt=prompt,
                condition_on_previous_text=True,
                compression_ratio_threshold=2.4,
                log_prob_threshold=-1.0,
                no_speech_threshold=0.6,
            )
        except TypeError:
            # Compatibility path for older faster-whisper package versions.
            segs, _ = model.transcribe(
                x,
                language=None if cfg.language in ("", "auto") else cfg.language,
                word_timestamps=True, vad_filter=True, beam_size=beam,
                best_of=5, temperature=0.0, initial_prompt=prompt,
                condition_on_previous_text=True,
            )
        words, text = [], []
        for seg in segs:
            if getattr(seg, "no_speech_prob", 0) > 0.6 and getattr(seg, "avg_logprob", 0) < -1.0:
                continue
            text.append(seg.text.strip())
            for word in (seg.words or []):
                token = word.word.strip()
                if token:
                    prob = getattr(word, "probability", None)
                    words.append({
                        "w": token,
                        "s": float(word.start),
                        "e": float(word.end),
                        "p": float(np.clip(prob, 0.0, 1.0)) if prob is not None else None,
                        "p_kind": "word_probability", "asr": "local",
                    })
    log(f"ASR: local faster-whisper {cfg.whisper_model}, beam={beam}, {len(words)} word timestamps")
    return " ".join(text).strip(), words


def snap_bounds(words, pre, L, min_len=18.0, max_len=58.0, tol=4.0):
    """Snap clip start/end to natural sentence pauses within [min_len, max_len] and trim leading filler."""
    if len(words) < 6:
        return pre, pre + L
    cuts = []
    for a, b in zip(words, words[1:]):
        gap = b["s"] - a["e"]
        if gap >= 0.32 or (a["w"][-1:] in ".?!" and gap >= 0.14):
            cuts.append((a["e"], b["s"]))
    if not cuts:
        return pre, pre + L
    ns = min(cuts, key=lambda c: abs(c[1] - pre))
    st = max(0.0, ns[1] - 0.12) if abs(ns[1] - pre) <= tol else pre
    ne = min(cuts, key=lambda c: abs(c[0] - (pre + L)))
    en = ne[0] + 0.30 if abs(ne[0] - (pre + L)) <= tol else pre + L
    span = en - st
    if not (max(12.0, min_len) <= span <= max(L * 1.25, max_len)):
        return pre, pre + L
    return st, en


def remap_time(t, segs):
    """Map an original clip timestamp t into the jump-cut concatenated timeline."""
    offset = 0.0
    for s, e in segs:
        if t <= s:
            return offset
        if t <= e:
            return offset + (t - s)
        offset += (e - s)
    return offset


FILLER_RE = re.compile(r"^(uh+|um+|erm+|hmm+)$", re.IGNORECASE)


def compute_jump_cuts(words, dur, peak_times=None, min_gap=0.70, keep_pad=0.14, strip_fillers=True):
    """Cut leading run-up (>0.15s), strip filler words, and jump-cut dead-air gaps > min_gap."""
    if not words or dur < 8.0:
        return [(0.0, dur)], words, list(peak_times or [])
    cuts = []
    # 0.00s pacing hook: trim any leading dead air > 0.18s before first meaningful word
    if words[0]["s"] > 0.18:
        cuts.append((0.0, max(0.0, words[0]["s"] - 0.06)))
    if strip_fillers:
        for w in words:
            tok = w["w"].strip(".,!?")
            if FILLER_RE.match(tok) and (w["e"] - w["s"]) < 0.75:
                cuts.append((max(0.0, w["s"] - 0.03), w["e"] + 0.03))
    for a, b in zip(words, words[1:]):
        gap = b["s"] - a["e"]
        if gap > min_gap:
            cs, ce = a["e"] + keep_pad, b["s"] - keep_pad
            if ce - cs > 0.25:
                cuts.append((cs, ce))
    if not cuts:
        return [(0.0, dur)], words, list(peak_times or [])

    cuts.sort()
    merged = []
    for cs, ce in cuts:
        if merged and cs <= merged[-1][1] + 0.05:
            merged[-1] = (merged[-1][0], max(merged[-1][1], ce))
        else:
            merged.append((cs, ce))
    segs = []
    cur = 0.0
    for cs, ce in merged:
        if cs > cur + 0.05:
            segs.append((cur, cs))
        cur = ce
    if dur > cur + 0.05:
        segs.append((cur, dur))
    if not segs or sum(e - s for s, e in segs) < min(6.0, dur * 0.5):
        return [(0.0, dur)], words, list(peak_times or [])

    new_words = []
    for w in words:
        offset = 0.0
        for s, e in segs:
            if w["e"] <= s:
                break
            if w["s"] >= e:
                offset += (e - s)
                continue
            ns = offset + max(0.0, w["s"] - s)
            ne = offset + max(0.05, min(e, w["e"]) - s)
            new_words.append(dict(w, s=ns, e=ne))
            break

    eff_dur = sum(e - s for s, e in segs)
    new_peaks = []
    for pt in (peak_times or []):
        rt = remap_time(pt, segs)
        if 0.8 <= rt <= max(1.2, eff_dur - 0.8):
            new_peaks.append(rt)

    return segs, new_words, new_peaks


def extract_peak_offsets(sig_slice, dur, max_peaks=3):
    """Return top 1..max_peaks relative timestamps (in seconds) for dynamic punch-in zooms."""
    if len(sig_slice) < 4:
        return []
    sm = smooth(sig_slice, 2)
    peaks = []
    work = sm.copy()
    for _ in range(max_peaks):
        i = int(np.argmax(work))
        if work[i] < 0.42:
            break
        t = float(i) + 0.4
        if 1.0 <= t <= max(1.5, dur - 1.0):
            peaks.append(t)
        work[max(0, i - 4):min(len(work), i + 5)] = -1
    return sorted(peaks)


def speech_rate_burst(words, dur):
    """Return normalized speech-rate excitement (0..1) based on peak words-per-second density."""
    if not words or dur <= 1.0:
        return 0.0
    n = max(1, int(math.ceil(dur)))
    counts = np.zeros(n, dtype=np.float32)
    for w in words:
        idx = min(n - 1, max(0, int(w["s"])))
        counts[idx] += 1.0
    sm = smooth(counts, 3)
    return float(min(1.0, sm.max() / 4.8))


def synthesize_sfx_track(out_wav, dur, peak_times, sr=48000):
    """Synthesize a clean, subtle micro-SFX track (hook pop + peak sub-whoosh impacts) in pure NumPy."""
    n = max(1, int(round(dur * sr)))
    buf = np.zeros(n, dtype=np.float32)

    def _add_pop(t0, amp=0.18):
        i0 = int(t0 * sr)
        m = int(0.14 * sr)
        if i0 >= n or i0 + m <= 0:
            return
        t = np.linspace(0, 0.14, m, endpoint=False, dtype=np.float32)
        freq = 280.0 * np.exp(-t * 18.0) + 95.0
        phase = 2.0 * np.pi * np.cumsum(freq) / sr
        env = np.exp(-t * 28.0) * np.minimum(1.0, t / 0.008)
        sig = amp * np.sin(phase) * env
        s = max(0, i0)
        e = min(n, i0 + m)
        buf[s:e] += sig[:e - s]

    def _add_whoosh(t_peak, amp=0.14):
        # Soft filtered noise riser + sub-thump centered at t_peak
        pre = 0.24
        post = 0.18
        i0 = int((t_peak - pre) * sr)
        m = int((pre + post) * sr)
        t = np.linspace(-pre, post, m, endpoint=False, dtype=np.float32)
        env = np.exp(-((t / 0.13) ** 2))
        rng = np.random.default_rng(int(t_peak * 1000) & 0xFFFF)
        noise = rng.normal(0, 1, m).astype(np.float32)
        # Simple 1-pole lowpass for warm whoosh
        lp = np.zeros_like(noise)
        alpha = 0.08
        acc = 0.0
        for idx in range(m):
            acc = acc + alpha * (noise[idx] - acc)
            lp[idx] = acc
        lp = lp / (np.max(np.abs(lp)) + 1e-6)
        sub = np.sin(2.0 * np.pi * 68.0 * np.maximum(0.0, t + 0.05)) * np.exp(-np.maximum(0.0, t) * 14.0) * (t >= -0.04)
        sig = amp * (0.65 * lp * env + 0.55 * sub)
        s = max(0, i0)
        e = min(n, i0 + m)
        if e > s:
            buf[s:e] += sig[(s - i0):(e - i0)]

    _add_pop(0.05, amp=0.16)
    for pt in (peak_times or [])[:3]:
        _add_whoosh(pt, amp=0.15)

    pcm = np.clip(buf * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out_wav


def _compressed_interval_to_source_segments(jump_segs, start, end):
    """Translate a time range on the concatenated jump-cut timeline to source ranges.

    `words` and `peak_times` are remapped by compute_jump_cuts, while `jump_segs`
    deliberately remain source timestamps for FFmpeg. Cold-open ranges must bridge
    those two timelines instead of treating compressed timestamps as source times.
    """
    out = []
    cursor = 0.0
    for src_start, src_end in jump_segs:
        seg_len = max(0.0, float(src_end) - float(src_start))
        overlap_start = max(float(start), cursor)
        overlap_end = min(float(end), cursor + seg_len)
        if overlap_end > overlap_start + 1e-6:
            out.append((
                float(src_start) + (overlap_start - cursor),
                float(src_start) + (overlap_end - cursor),
            ))
        cursor += seg_len
        if cursor >= end:
            break
    return out


def apply_cold_open(jump_segs, words, peak_times, dur):
    """Prepend a 1.8s payoff teaser, preserving source and edited timeline alignment.

    `dur` is retained for API compatibility; the actual edited duration is derived
    from `jump_segs`, because silence removal can make it shorter than source dur.
    """
    edited_dur = sum(max(0.0, e - s) for s, e in jump_segs)
    if edited_dur < 22.0 or not peak_times:
        return jump_segs, words, peak_times
    tp = max(peak_times)
    if tp < 10.0:
        return jump_segs, words, peak_times
    ts = max(0.0, tp - 0.9)
    te = min(edited_dur, tp + 0.9)
    tdur = te - ts
    if tdur < 1.0:
        return jump_segs, words, peak_times

    teaser_segs = _compressed_interval_to_source_segments(jump_segs, ts, te)
    if not teaser_segs:
        return jump_segs, words, peak_times
    # The teaser is rendered first from original source ranges; then the complete
    # edited clip follows. Its captions are copied from the edited timeline.
    teaser_words = [
        dict(w, s=max(0.0, float(w["s"]) - ts), e=min(tdur, float(w["e"]) - ts))
        for w in words if float(w["e"]) > ts and float(w["s"]) < te
    ]
    shifted_words = [dict(w, s=float(w["s"]) + tdur, e=float(w["e"]) + tdur) for w in words]
    shifted_peaks = [float(pt) + tdur for pt in peak_times]
    return teaser_segs + list(jump_segs), teaser_words + shifted_words, shifted_peaks
