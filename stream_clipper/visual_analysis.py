"""Low-cost visual event analysis used as a secondary highlight signal.

This deliberately uses downscaled frames and classical CV so it remains usable in
Colab without requiring a large vision model. It is complementary to (not a
replacement for) transcript/audio/chat signals.
"""
from pathlib import Path
import shutil
import subprocess

import numpy as np

from .audio_hype import robust_z, smooth
from .media import inp_args, log


def visual_event_signal(src, ss, duration, tmp, level="balanced"):
    """Return a per-second 0..1 signal for scene transitions and visual action.

    Samples are decoded at low resolution, so the cost is bounded. The signal
    rewards sudden scene changes and sustained motion without treating a single
    bright flash as a full highlight by itself.
    """
    n = max(0, int(duration))
    if n < 8:
        return None
    fps = {"fast": 0.25, "balanced": 0.50, "deep": 1.0}.get(str(level), 0.50)
    count = min(1200, max(8, int(duration * fps)))
    fps = count / max(float(duration), 1.0)
    out_dir = Path(tmp) / "visual_analysis_frames"
    shutil.rmtree(out_dir, ignore_errors=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = out_dir / "v%05d.jpg"
    cmd = (["ffmpeg", "-hide_banner", "-loglevel", "error"]
           + inp_args(src["inputs"][0], ss)
           + ["-t", f"{float(duration):.3f}", "-an", "-vf",
              f"fps={fps:.6f},scale=320:180:flags=area", "-q:v", "5", str(pattern)])
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=max(120, int(duration * 2)))
        if r.returncode != 0:
            log("visual analysis skipped:", (r.stderr or "ffmpeg failed")[-180:])
            return None
        import cv2
        files = sorted(out_dir.glob("v*.jpg"))
        if len(files) < 4:
            return None
        frames = []
        for path in files:
            frame = cv2.imread(str(path))
            if frame is not None:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                frames.append((gray.astype(np.float32), hsv[:, :, 1].astype(np.float32)))
        if len(frames) < 4:
            return None

        motion, cuts = [], []
        prev_gray, prev_sat = frames[0]
        prev_hist = cv2.calcHist([prev_gray.astype(np.uint8)], [0], None, [32], [0, 256]).reshape(-1)
        prev_hist /= max(float(prev_hist.sum()), 1.0)
        for gray, sat in frames[1:]:
            # Difference is robust to frame-to-frame camera movement and game action.
            motion.append(float(np.abs(gray - prev_gray).mean()) / 255.0)
            hist = cv2.calcHist([gray.astype(np.uint8)], [0], None, [32], [0, 256]).reshape(-1)
            hist /= max(float(hist.sum()), 1.0)
            cuts.append(float(np.abs(hist - prev_hist).sum()) * 0.5)
            prev_gray, prev_sat, prev_hist = gray, sat, hist

        # Use robust scaling so one transition does not flatten all other events.
        m = np.asarray(motion, dtype=np.float32)
        c = np.asarray(cuts, dtype=np.float32)
        mz = np.clip(robust_z(m) / 4.0, 0.0, 1.0)
        cz = np.clip(robust_z(c) / 4.0, 0.0, 1.0)
        raw = 0.68 * mz + 0.32 * cz
        # A little smoothing suppresses isolated encoding noise while keeping impacts.
        raw = smooth(raw, 3)
        sample_times = np.linspace(1.0 / fps, duration, len(raw), dtype=np.float32)
        seconds = np.arange(n, dtype=np.float32) + 0.5
        signal = np.interp(seconds, sample_times, raw, left=float(raw[0]), right=float(raw[-1]))
        signal = np.clip(signal, 0.0, 1.0).astype(np.float32)
        if float(signal.max()) < 0.05:
            return None
        log(f"visual scan: {len(frames)} downscaled frames ({fps:.2f} fps)")
        return signal
    except Exception as exc:
        log("visual analysis unavailable:", str(exc)[:180])
        return None
    finally:
        shutil.rmtree(out_dir, ignore_errors=True)
