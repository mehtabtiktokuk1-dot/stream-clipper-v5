"""Media I/O, thread-safe yt-dlp/streamlink wrappers, hardware encoder detection, and frame extraction."""
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from .config import SR

YT_CLIENT_TRIES = [None, "tv", "mweb", "web_safari", "web_embedded"]
_js_ok = None
_DIRECT = {}
_DIRECT_LOCK = threading.Lock()
_HW_ENCODER = None
_HW_LOCK = threading.Lock()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def sh(cmd, check=True, timeout=None):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    if check and r.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed ({r.returncode}): {(r.stderr or '')[-1200:]}")
    return r


def hms_to_sec(s):
    s = str(s or "").strip()
    if not s:
        return None
    sec = 0.0
    for p in s.split(":"):
        sec = sec * 60 + float(p)
    return sec


def sec_to_hms(t):
    t = int(max(0, t))
    return f"{t // 3600:02d}:{t % 3600 // 60:02d}:{t % 60:02d}"


def platform_of(url):
    u = url.lower()
    if "youtu" in u:
        return "youtube"
    if "twitch.tv" in u:
        return "twitch"
    if "kick.com" in u:
        return "kick"
    return "other"


def detect_hw_encoder(preference="auto"):
    """Thread-safe probe and verification of hardware H.264 encoder availability."""
    global _HW_ENCODER
    if preference == "none":
        return "libx264"
    if preference != "auto":
        mapping = {
            "nvenc": "h264_nvenc",
            "videotoolbox": "h264_videotoolbox",
            "qsv": "h264_qsv",
            "vaapi": "h264_vaapi",
        }
        return mapping.get(preference, "libx264")
    with _HW_LOCK:
        if _HW_ENCODER is not None:
            return _HW_ENCODER
        candidates = ["h264_nvenc", "h264_videotoolbox", "h264_qsv"]
        try:
            enc_out = sh(["ffmpeg", "-hide_banner", "-encoders"], check=False).stdout
        except Exception:
            enc_out = ""
        for enc in candidates:
            if enc not in enc_out:
                continue
            r = subprocess.run(
                ["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=64x64:d=0.1",
                 "-frames:v", "1", "-c:v", enc, "-f", "null", "-"],
                capture_output=True, timeout=10,
            )
            if r.returncode == 0:
                log(f"hardware encoder detected: {enc}")
                _HW_ENCODER = enc
                return enc
        _HW_ENCODER = "libx264"
        return _HW_ENCODER


def ytdlp_base(client=None):
    global _js_ok
    if _js_ok is None:
        try:
            _js_ok = "--js-runtimes" in sh(["yt-dlp", "--help"], check=False).stdout
        except Exception:
            _js_ok = False
    a = ["yt-dlp", "--no-warnings", "--no-playlist", "--ignore-config", "--retries", "10",
         "--fragment-retries", "15", "--socket-timeout", "30", "--concurrent-fragments", "8", "--geo-bypass"]
    if _js_ok:
        for rt in ("deno", "node"):
            if shutil.which(rt):
                a += ["--js-runtimes", rt]
                break
    ck = os.getenv("COOKIES_FILE", "cookies.txt")
    if os.path.isfile(ck) and os.path.getsize(ck) > 50:
        a += ["--cookies", ck]
    if os.getenv("PROXY_URL"):
        a += ["--proxy", os.environ["PROXY_URL"]]
    if client:
        a += ["--extractor-args", f"youtube:player_client={client}"]
    return a


def _run_ytdlp_download(cmd, timeout):
    """Run a yt-dlp download while streaming progress into Actions/local logs.

    The old subprocess.run(capture_output=True) hid yt-dlp's progress bar until
    the entire download finished, making a healthy download look frozen.
    """
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, universal_newlines=True,
    )
    lines = []
    q = queue.Queue()

    def _reader():
        try:
            for line in proc.stdout:
                q.put(line.rstrip("\r\n"))
        finally:
            q.put(None)

    reader = threading.Thread(target=_reader, daemon=True)
    reader.start()
    started = time.monotonic()
    stream_done = False
    while proc.poll() is None or not stream_done:
        if time.monotonic() - started > timeout:
            proc.kill()
            proc.wait()
            raise subprocess.TimeoutExpired(cmd, timeout, output="\n".join(lines))
        try:
            line = q.get(timeout=1)
        except queue.Empty:
            continue
        if line is None:
            stream_done = True
            continue
        if line:
            lines.append(line)
            # yt-dlp emits a fresh line per update with --newline.
            log("[yt-dlp]", line[:500])
    rc = proc.wait()
    reader.join(timeout=2)
    if proc.stdout:
        proc.stdout.close()
    output = "\n".join(lines)
    return subprocess.CompletedProcess(cmd, rc, stdout=output, stderr="")


def ytdlp(extra, plat, timeout=600):
    tries = YT_CLIENT_TRIES if plat == "youtube" else [None]
    last = None
    is_download = "-o" in extra or "--output" in extra or "--download-sections" in extra
    for c in tries:
        cmd = ytdlp_base(c)
        if is_download:
            cmd += ["--newline", "--progress"]
        cmd += extra
        if is_download:
            r = _run_ytdlp_download(cmd, timeout)
        else:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode == 0:
            return r
        last = r
        err = ((r.stderr or "") + "\n" + (r.stdout or "")).strip()
        log(f"yt-dlp failed (client={c or 'default'}): {err.splitlines()[-1][:220] if err else '?'}")
        if any(k in err for k in ("Private video", "has been removed", "members-only", "Video unavailable")) \
                and "Sign in" not in err:
            break
    msg = (((last.stderr or "") + "\n" + (last.stdout or ""))[-800:]) if last else "yt-dlp failed without output"
    if "Sign in to confirm" in msg or "bot" in msg.lower():
        msg += ("\n>>> YouTube blocked this server IP as a bot. Fix: add the YT_COOKIES secret "
                "(and/or PROXY_URL). See README section 'YouTube blocks bots'.")
    raise RuntimeError(msg)


def get_info(url, plat):
    try:
        return json.loads(ytdlp(["-J", url], plat).stdout)
    except Exception as e:
        log("info lookup failed:", str(e)[-300:])
        return None


def decode_audio(path, ss=None, dur=None):
    cmd = ["ffmpeg", "-v", "error"]
    if ss:
        cmd += ["-ss", str(ss)]
    cmd += ["-i", str(path)]
    if dur:
        cmd += ["-t", str(dur)]
    cmd += ["-vn", "-ac", "1", "-ar", str(SR), "-f", "s16le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0 and not r.stdout:
        raise RuntimeError("ffmpeg decode failed: " + r.stderr.decode(errors="ignore")[-500:])
    return np.frombuffer(r.stdout, dtype=np.int16)


def direct_inputs(url, plat, h):
    """Thread-safe direct media URL(s) + headers resolution for zero-copy FFmpeg seeking."""
    key = (url, h)
    with _DIRECT_LOCK:
        hit = _DIRECT.get(key)
        if hit and time.time() - hit[0] < 1500:
            return hit[1]
    fmt = f"bv*[height<={h}][vcodec!*=av01]+ba/b[height<={h}]/bv*[height<={h}]+ba/b"
    j = json.loads(ytdlp(["-J", "-f", fmt, "-S", f"res:{h},fps,br", url], plat).stdout)
    fs = j.get("requested_formats") or [j]
    ins = [{"url": f["url"], "headers": f.get("http_headers") or j.get("http_headers") or {},
            "w": f.get("width"), "h": f.get("height"), "fps": f.get("fps"), "vcodec": f.get("vcodec")}
           for f in fs if f.get("url")]
    ins.sort(key=lambda x: x["vcodec"] in (None, "none"))
    if not ins:
        raise RuntimeError("no direct stream url")
    with _DIRECT_LOCK:
        _DIRECT[key] = (time.time(), ins)
    return ins


def local_src(path, ss, cleanup=None):
    return {"inputs": [{"url": str(Path(path).resolve()), "headers": None}], "ss": float(ss), "cleanup": cleanup}


def _hdr(i):
    h = i.get("headers")
    return ["-headers", "".join(f"{k}: {v}\r\n" for k, v in h.items())] if h else []


def inp_args(i, ss):
    a = []
    if ss and ss > 0:
        a += ["-ss", f"{ss:.3f}"]
    a += _hdr(i)
    u = i["url"]
    if u.startswith("http") and ".m3u8" not in u:
        a += ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]
    return a + ["-i", u]


def src_dims(src):
    i0 = src["inputs"][0]
    if i0.get("w") and i0.get("h"):
        return int(i0["w"]), int(i0["h"]), float(i0.get("fps") or 30)
    r = sh(["ffprobe", "-v", "error"] + _hdr(i0) + ["-select_streams", "v:0", "-show_entries",
           "stream=width,height,r_frame_rate", "-of", "json", i0["url"]])
    st = json.loads(r.stdout)["streams"][0]
    try:
        a, b = st["r_frame_rate"].split("/")
        fps = float(a) / float(b)
    except Exception:
        fps = 30.0
    return int(st["width"]), int(st["height"]), fps


def probe(path):
    r = sh(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=r_frame_rate,width,height:format=duration", "-of", "json", str(path)])
    j = json.loads(r.stdout)
    try:
        a, b = j["streams"][0]["r_frame_rate"].split("/")
        fps = float(a) / float(b)
    except Exception:
        fps = 30.0
    return {"fps": fps, "dur": float(j.get("format", {}).get("duration") or 0)}


def grab_frames(src, ss, span, n, tmp, tag="frames"):
    """Grab n full-resolution BGR frames spread over [ss, ss+span]."""
    import cv2
    d = Path(tmp) / tag
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True, exist_ok=True)
    span = max(1.0, float(span))
    cmd = (["ffmpeg", "-v", "error"] + inp_args(src["inputs"][0], ss) +
           ["-t", f"{span:.2f}", "-an", "-vf", f"fps={n / span:.4f}",
            "-frames:v", str(n), "-q:v", "2", str(d / "f%03d.jpg")])
    subprocess.run(cmd, capture_output=True, text=True, timeout=240)
    return [im for im in (cv2.imread(str(f)) for f in sorted(d.glob("*.jpg"))) if im is not None]
