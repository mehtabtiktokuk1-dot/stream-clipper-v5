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


def transcribe(a16, cfg):
    x = a16.astype(np.float32) / 32768.0
    with _wlock:
        model = get_whisper(cfg.whisper_model)
        segs, _ = model.transcribe(
            x,
            language=None if cfg.language in ("", "auto") else cfg.language,
            word_timestamps=True,
            vad_filter=True,
            beam_size=1,
            condition_on_previous_text=False,
        )
        words, text = [], []
        for s in segs:
            if getattr(s, "no_speech_prob", 0) > 0.6 and getattr(s, "avg_logprob", 0) < -1.0:
                continue
            text.append(s.text.strip())
            for w in (s.words or []):
                if w.word.strip():
                    words.append({"w": w.word.strip(), "s": float(w.start), "e": float(w.end)})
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


def apply_cold_open(jump_segs, words, peak_times, dur):
    """Prepend a 1.8s climax teaser at t=0 when a strong payoff peak occurs >= 10s into the clip."""
    if dur < 22.0 or not peak_times:
        return jump_segs, words, peak_times
    tp = max(peak_times)
    if tp < 10.0:
        return jump_segs, words, peak_times
    ts = max(0.0, tp - 0.9)
    te = min(dur, tp + 0.9)
    tdur = te - ts
    if tdur < 1.0:
        return jump_segs, words, peak_times
    new_segs = [(ts, te)] + list(jump_segs)
    teaser_words = [
        dict(w, s=max(0.0, w["s"] - ts), e=min(tdur, w["e"] - ts))
        for w in words if w["e"] > ts and w["s"] < te
    ]
    shifted_words = [dict(w, s=w["s"] + tdur, e=w["e"] + tdur) for w in words]
    shifted_peaks = [pt + tdur for pt in peak_times]
    return new_segs, teaser_words + shifted_words, shifted_peaks
