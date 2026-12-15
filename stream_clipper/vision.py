"""Computer vision: thread-safe multi-aspect facecam recognition, temporal edge refinement, active speaker lip-tracking, time-varying action saliency, and palette extraction."""
import os
import threading
from pathlib import Path

import numpy as np

from .media import grab_frames, log

_yunet = None
_yunet_failed = False
_yunet_lock = threading.Lock()
_YUNET_URLS = [
    "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx",
]

CAM_STATE = {"cam": None, "tries": 0, "frame": None}
_CAM_LOCK = threading.Lock()


def reset_cam_state():
    """Clear per-source facecam cache before starting a new source/job."""
    with _CAM_LOCK:
        CAM_STATE["cam"] = None
        CAM_STATE["tries"] = 0
        CAM_STATE["frame"] = None


def _get_yunet():
    global _yunet
    with _yunet_lock:
        if _yunet is not None:
            return _yunet
        import cv2
        import requests

        mp = Path(os.getenv("MODELS_DIR", "models"))
        mp.mkdir(exist_ok=True)
        f = mp / "yunet.onnx"
        if not f.exists() or f.stat().st_size < 10000:
            for u in _YUNET_URLS:
                try:
                    r = requests.get(u, timeout=40)
                    if r.ok and len(r.content) > 10000:
                        f.write_bytes(r.content)
                        break
                except Exception:
                    pass
        if not f.exists():
            raise RuntimeError("yunet model unavailable")
        mk = getattr(cv2, "FaceDetectorYN", None)
        mk = mk.create if mk is not None and hasattr(mk, "create") else cv2.FaceDetectorYN_create
        _yunet = mk(str(f), "", (320, 320), 0.55, 0.3, 50)
        return _yunet


def _haar_faces(img):
    import cv2
    root = Path(getattr(getattr(cv2, "data", None), "haarcascades", "") or "/nonexistent")
    out = []
    for name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        xml = root / name
        if not xml.exists():
            import requests
            xml = Path("models") / name
            xml.parent.mkdir(exist_ok=True)
            if not xml.exists():
                xml.write_bytes(
                    requests.get("https://raw.githubusercontent.com/opencv/opencv/4.x/data/haarcascades/" + name, timeout=30).content
                )
        det = cv2.CascadeClassifier(str(xml))
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        for (x, y, w, h) in det.detectMultiScale(gray, 1.1, 5, minSize=(28, 28)):
            out.append((float(x), float(y), float(w), float(h), 0.6))
        if out:
            break
    return out


def detect_faces(img):
    """Thread-safe face detector -> [(x, y, w, h, score)] in pixels."""
    global _yunet_failed
    if not _yunet_failed:
        try:
            yn = _get_yunet()
            H, W = img.shape[:2]
            with _yunet_lock:
                yn.setInputSize((W, H))
                _, f = yn.detect(img)
            return [] if f is None else [(float(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[-1])) for r in f]
        except Exception as e:
            _yunet_failed = True
            log("yunet unavailable, using haar:", str(e)[:80])
    try:
        return _haar_faces(img)
    except Exception as e2:
        log("face detection unavailable:", str(e2)[:100])
        return []


def _face_has_motion(frames, face):
    """Reject completely static HUD portraits by checking temporal pixel std-dev inside the face box."""
    if len(frames) < 3:
        return True
    fx, fy, fw, fh = [int(v) for v in face]
    H, W = frames[0].shape[:2]
    x0, y0 = max(0, fx), max(0, fy)
    x1, y1 = min(W, fx + fw), min(H, fy + fh)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return False
    patches = np.stack([f[y0:y1, x0:x1].mean(axis=2) for f in frames[:6]], axis=0).astype(np.float32)
    return float(patches.std(axis=0).mean()) > 1.8


def _refine_rect_scored(gray, rect, snapped, temporal_std=None):
    """Snap cam borders to strong static edges (weighted by temporal stability) and return (rect, score)."""
    H, W = gray.shape
    x0, y0, x1, y1 = rect
    cw, ch = x1 - x0, y1 - y0
    gx = np.abs(np.diff(gray, axis=1))
    gy = np.abs(np.diff(gray, axis=0))
    if temporal_std is not None:
        stab_x = 1.0 / (1.0 + 0.15 * temporal_std[:, :-1])
        stab_y = 1.0 / (1.0 + 0.15 * temporal_std[:-1, :])
        gx = gx * stab_x
        gy = gy * stab_y

    ys = slice(max(0, int(y0 + 0.15 * ch)), min(H - 1, int(y1 - 0.15 * ch)))
    xs = slice(max(0, int(x0 + 0.15 * cw)), min(W - 1, int(x1 - 0.15 * cw)))
    colp, rowp = gx[ys, :].mean(axis=0), gy[:, xs].mean(axis=1)

    scores = []

    def best(p, lo, hi):
        lo, hi = max(0, int(lo)), min(len(p) - 1, int(hi))
        if hi - lo < 6:
            return None
        seg = p[lo:hi + 1]
        i = int(np.argmax(seg))
        med = float(np.median(seg))
        if seg[i] > 1.7 * med + 2.0:
            scores.append(float(seg[i] / (med + 1.0)))
            return lo + i
        return None

    nx0 = None if snapped[0] else best(colp, x0 - 0.30 * cw, x0 + 0.30 * cw)
    nx1 = None if snapped[2] else best(colp, x1 - 0.30 * cw, x1 + 0.30 * cw)
    ny0 = None if snapped[1] else best(rowp, y0 - 0.30 * ch, y0 + 0.30 * ch)
    ny1 = None if snapped[3] else best(rowp, y1 - 0.30 * ch, y1 + 0.30 * ch)
    r = (
        nx0 if nx0 is not None else x0,
        ny0 if ny0 is not None else y0,
        nx1 if nx1 is not None else x1,
        ny1 if ny1 is not None else y1,
    )
    w2, h2 = r[2] - r[0], r[3] - r[1]
    if not (0.65 * cw <= w2 <= 1.50 * cw and 0.65 * ch <= h2 <= 1.50 * ch and 0.70 <= w2 / max(h2, 1) <= 2.4):
        return rect, 0.0
    return r, (sum(scores) / max(len(scores), 1)) + 0.5 * len(scores)


def estimate_cam_rect(face, W, H, gray=None, temporal_std=None):
    """Estimate webcam rectangle testing multiple aspect ratios (16:9, 4:3, 1:1, 3:4)."""
    fx, fy, fw, fh = face
    cam_h = fh / 0.52
    best_rect = None
    best_score = -1.0

    for ar in (16 / 9, 4 / 3, 1.0, 3 / 4):
        cam_w = cam_h * ar
        cx, cy = fx + fw / 2, fy + fh / 2 + 0.05 * cam_h
        x0, y0, x1, y1 = cx - cam_w / 2, cy - cam_h / 2, cx + cam_w / 2, cy + cam_h / 2
        snapped = [False] * 4
        if x0 < 0.04 * W:
            x0, snapped[0] = 0, True
        if y0 < 0.04 * H:
            y0, snapped[1] = 0, True
        if x1 > 0.96 * W:
            x1, snapped[2] = W, True
        if y1 > 0.96 * H:
            y1, snapped[3] = H, True
        cand = (max(0, x0), max(0, y0), min(W, x1), min(H, y1))
        sc = 0.2 if abs(ar - 16 / 9) < 0.05 else 0.0
        if gray is not None:
            try:
                cand, esc = _refine_rect_scored(gray, cand, snapped, temporal_std=temporal_std)
                sc += esc
            except Exception as e:
                log("cam refine skipped:", str(e)[:80])
        if sc > best_score:
            best_score = sc
            best_rect = cand

    x0, y0, x1, y1 = best_rect
    x0, y0 = min(x0, fx - 0.10 * fw), min(y0, fy - 0.14 * fh)
    x1, y1 = max(x1, fx + 1.10 * fw), max(y1, fy + 1.15 * fh)
    return max(0, x0), max(0, y0), min(W, x1), min(H, y1)


def detect_facecam(frames):
    """Find a persistent, moving streamer webcam overlay near a screen edge/corner."""
    import cv2
    if len(frames) < 3:
        return None
    H, W = frames[0].shape[:2]
    hits = []
    for im in frames:
        for (x, y, w, h, sc) in detect_faces(im):
            if not (0.020 <= w / W <= 0.35):
                continue
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            if min(cx, 1 - cx) > 0.38 and min(cy, 1 - cy) > 0.38:
                continue
            hits.append((cx, cy, x, y, w, h, sc))
    if not hits:
        return None

    best = []
    for a in hits:
        grp = [b for b in hits if abs(b[0] - a[0]) < 0.055 and abs(b[1] - a[1]) < 0.065]
        if len(grp) > len(best):
            best = grp
    if len(best) < max(3, int(0.35 * len(frames))):
        return None

    face = tuple(float(np.median([b[i] for b in best])) for i in (2, 3, 4, 5))
    if not _face_has_motion(frames, face):
        log("ignored static corner portrait (likely HUD icon)")
        return None

    stack = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]).astype(np.float32)
    gray = np.median(stack, axis=0)
    tstd = np.std(stack, axis=0)
    x0, y0, x1, y1 = estimate_cam_rect(face, W, H, gray, temporal_std=tstd)
    return {
        "rect": (x0 / W, y0 / H, x1 / W, y1 / H),
        "face": ((face[0] + face[2] / 2) / W, (face[1] + face[3] / 2) / H),
        "hits": len(best),
        "auto": True,
    }


def _cam_still_valid(frames, cam):
    """Verify cached facecam still contains a face in the current clip."""
    if not cam or not cam.get("auto") or not frames:
        return True
    r = cam["rect"]
    H, W = frames[0].shape[:2]
    hits = 0
    for im in frames[:4]:
        for (x, y, w, h, _) in detect_faces(im):
            cx, cy = (x + w / 2) / W, (y + h / 2) / H
            if r[0] - 0.03 <= cx <= r[2] + 0.03 and r[1] - 0.03 <= cy <= r[3] + 0.03:
                hits += 1
                break
    return hits >= 1


def manual_cam(corner, size_pct, vw, vh):
    w = min(0.50, max(0.12, float(size_pct) / 100.0))
    h = min(0.60, w * 9 / 16 * vw / vh)
    x0 = 0.0 if "left" in corner else 1 - w
    y0 = 0.0 if "top" in corner else 1 - h
    return {"rect": (x0, y0, x0 + w, y0 + h), "face": None, "hits": 0, "auto": False}


def find_cam(src, ss, dur, cfg, tmp, vw, vh, frames=None):
    if cfg.facecam in ("top-left", "top-right", "bottom-left", "bottom-right"):
        return manual_cam(cfg.facecam, float(cfg.cam_size), vw, vh)
    if frames is None:
        frames = grab_frames(src, ss, min(max(dur, 10), 28), 10, tmp, tag="cam_frames")

    with _CAM_LOCK:
        if frames:
            CAM_STATE["frame"] = frames[0]
        cached = CAM_STATE["cam"]

    if cached is not None:
        if _cam_still_valid(frames, cached):
            return cached
        log("scene changed -> re-detecting facecam")
        with _CAM_LOCK:
            CAM_STATE["cam"] = None
            CAM_STATE["tries"] = 0

    with _CAM_LOCK:
        if CAM_STATE["tries"] >= 3:
            return None
        CAM_STATE["tries"] += 1
        try_num = CAM_STATE["tries"]

    cam = detect_facecam(frames)
    if cam:
        r = cam["rect"]
        log(f"facecam found ({cam['hits']}/{len(frames)} frames): x {r[0]:.2f}-{r[2]:.2f}, y {r[1]:.2f}-{r[3]:.2f}")
        with _CAM_LOCK:
            CAM_STATE["cam"] = cam
    else:
        log(f"facecam not found (try {try_num}/3)")
    return cam


def detect_podcast_speakers(frames):
    """Detect if frames show 2 distinct speakers (left & right) for dual-speaker split layout."""
    if len(frames) < 2:
        return None
    H, W = frames[0].shape[:2]
    left_xs, right_xs = [], []
    left_ys, right_ys = [], []
    for im in frames:
        fs = [b for b in detect_faces(im) if b[2] / W >= 0.05]
        if len(fs) >= 2:
            fs_sorted = sorted(fs, key=lambda b: b[0])
            l, r = fs_sorted[0], fs_sorted[-1]
            lx, rx = (l[0] + l[2] / 2) / W, (r[0] + r[2] / 2) / W
            if rx - lx > 0.25:
                left_xs.append(lx)
                left_ys.append((l[1] + l[3] / 2) / H)
                right_xs.append(rx)
                right_ys.append((r[1] + r[3] / 2) / H)
    if len(left_xs) >= max(2, int(0.4 * len(frames))):
        return (
            (float(np.median(left_xs)), float(np.median(left_ys))),
            (float(np.median(right_xs)), float(np.median(right_ys))),
        )
    return None


def _pick_active_speaker(faces, im, prev_im):
    """Choose the actively speaking face using lower-face (mouth) temporal motion energy."""
    if len(faces) == 1 or prev_im is None:
        return max(faces, key=lambda b: b[2] * b[3])
    H, W = im.shape[:2]
    best_face = faces[0]
    best_score = -1.0
    for (x, y, w, h, sc) in faces:
        mx0, my0 = max(0, int(x + 0.15 * w)), max(0, int(y + 0.55 * h))
        mx1, my1 = min(W, int(x + 0.85 * w)), min(H, int(y + 0.95 * h))
        if mx1 - mx0 < 6 or my1 - my0 < 6:
            motion = 0.0
        else:
            p1 = im[my0:my1, mx0:mx1].astype(np.float32)
            p0 = prev_im[my0:my1, mx0:mx1].astype(np.float32)
            motion = float(np.abs(p1 - p0).mean())
        area_bonus = 0.25 * (w * h) / (W * H) * 100.0
        score = motion + area_bonus
        if score > best_score:
            best_score = score
            best_face = (x, y, w, h, sc)
    return best_face


def track_speaker_x(frames, dur, vw, vh):
    """Compute smoothed horizontal crop keyframes [(t, x_norm)] tracking the active speaker."""
    if not frames:
        return [(0.0, 0.5)]
    cw_norm = min(1.0, (vh * 9 / 16) / vw)
    if 1.0 - cw_norm < 0.01:
        return [(0.0, 0.5)]

    raw = []
    n = len(frames)
    prev_im = None
    for idx, im in enumerate(frames):
        H, W = im.shape[:2]
        fs = detect_faces(im)
        if fs:
            x, y, w, h, _ = _pick_active_speaker(fs, im, prev_im)
            cx = (x + w / 2) / W
            pos = float(min(1.0, max(0.0, (cx - cw_norm / 2) / (1.0 - cw_norm))))
        else:
            pos = raw[-1][1] if raw else 0.5
        t = (idx / max(1, n - 1)) * dur
        raw.append((t, pos))
        prev_im = im

    vals = [p for _, p in raw]
    sm = []
    for i in range(len(vals)):
        lo, hi = max(0, i - 1), min(len(vals), i + 2)
        sm.append(sum(vals[lo:hi]) / (hi - lo))
    out = [(raw[0][0], sm[0])]
    for (t, _), v in zip(raw[1:], sm[1:]):
        if abs(v - out[-1][1]) > 0.035:
            out.append((t, v))
    if out[-1][0] < dur:
        out.append((dur, out[-1][1]))
    return out


def face_focus(frames):
    """Horizontal crop position (0..1) that keeps the main speaker in the 4:5 window."""
    if not frames:
        return 0.5
    xs = []
    for im in frames:
        H, W = im.shape[:2]
        fs = detect_faces(im)
        if fs:
            x, y, w, h, _ = max(fs, key=lambda b: b[2] * b[3])
            xs.append((x + w / 2) / W)
    if not xs:
        return 0.5
    H, W = frames[0].shape[:2]
    cx = float(np.median(xs))
    cw = min(1.0, (H * 0.8) / W)
    return 0.5 if 1 - cw < 0.001 else float(min(1, max(0, (cx - cw / 2) / (1 - cw))))


def detect_gameplay_focus(frames, cam=None):
    """Analyze inter-frame motion energy (masking facecam) to find horizontal action center (0..1)."""
    import cv2
    if len(frames) < 2:
        return 0.5
    grays = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (320, 180)).astype(np.float32) for f in frames]
    energy = np.zeros((180, 320), dtype=np.float32)
    for a, b in zip(grays, grays[1:]):
        energy += np.abs(b - a)
    if cam and cam.get("rect"):
        x0, y0, x1, y1 = cam["rect"]
        energy[int(y0 * 180):int(y1 * 180), int(x0 * 320):int(x1 * 320)] = 0.0
    col_energy = energy.mean(axis=0)
    total = float(col_energy.sum())
    if total < 1e-3:
        return 0.5
    xs = np.linspace(0.0, 1.0, 320)
    cx = float((col_energy * xs).sum() / total)
    return float(min(0.92, max(0.08, 0.70 * cx + 0.30 * 0.5)))


def track_gameplay_x(frames, dur, cam=None):
    """Time-varying smooth gameplay action tracking [(t, norm_pos)] for dynamic reframe."""
    import cv2
    if len(frames) < 3:
        return [(0.0, detect_gameplay_focus(frames, cam=cam))]
    grays = [cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), (320, 180)).astype(np.float32) for f in frames]
    xs = np.linspace(0.0, 1.0, 320)
    raw = []
    n = len(grays)
    for idx in range(n - 1):
        energy = np.abs(grays[idx + 1] - grays[idx])
        if cam and cam.get("rect"):
            x0, y0, x1, y1 = cam["rect"]
            energy[int(y0 * 180):int(y1 * 180), int(x0 * 320):int(x1 * 320)] = 0.0
        col = energy.mean(axis=0)
        tot = float(col.sum())
        cx = float((col * xs).sum() / tot) if tot > 1e-3 else 0.5
        cx = float(min(0.92, max(0.08, 0.65 * cx + 0.35 * 0.5)))
        t = (idx / max(1, n - 1)) * dur
        raw.append((t, cx))

    vals = [p for _, p in raw]
    sm = []
    for i in range(len(vals)):
        lo, hi = max(0, i - 1), min(len(vals), i + 2)
        sm.append(sum(vals[lo:hi]) / (hi - lo))
    out = [(raw[0][0], sm[0])]
    for (t, _), v in zip(raw[1:], sm[1:]):
        if abs(v - out[-1][1]) > 0.04:
            out.append((t, v))
    if out[-1][0] < dur:
        out.append((dur, out[-1][1]))
    return out


def extract_dominant_colors(frame):
    """Extract top 2 rich dark-toned RGB colors from a frame for ambient gradient backgrounds."""
    if frame is None:
        return (18, 22, 38), (38, 18, 48)
    import cv2
    small = cv2.resize(frame, (32, 18))
    rgb = small[:, :, ::-1].reshape(-1, 3).astype(np.float32)
    top_rgb = rgb[:len(rgb) // 2].mean(axis=0)
    bot_rgb = rgb[len(rgb) // 2:].mean(axis=0)
    # Darken & slightly saturate so captions/foreground pop
    c1 = tuple(int(min(90, max(12, v * 0.42))) for v in top_rgb)
    c2 = tuple(int(min(90, max(12, v * 0.38))) for v in bot_rgb)
    return c1, c2
