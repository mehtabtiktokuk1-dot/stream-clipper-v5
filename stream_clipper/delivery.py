"""Clip delivery: local metadata, POSTING.md guide, JSON manifest, GitHub Releases, and Telegram."""
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

from .media import log

RELEASE_TAG = f"clips-{os.getenv('GITHUB_RUN_ID', 'local')}"
_release_made = False
_DELIVERY_LOCK = threading.Lock()




def stamp_thumbnail(path, headline, category=""):
    """Add a restrained, readable cover headline to the extracted vertical frame."""
    try:
        from PIL import Image, ImageDraw, ImageFont, ImageFilter
        from .captions import find_font_file
        p = Path(path)
        if not p.exists():
            return False
        im = Image.open(p).convert("RGBA")
        w, h = im.size
        overlay = Image.new("RGBA", im.size, (0, 0, 0, 0))
        d = ImageDraw.Draw(overlay)
        band_h = int(h * 0.29)
        y0 = int(h * 0.64)
        for y in range(y0, min(h, y0 + band_h)):
            a = int(185 * (y - y0) / max(1, band_h))
            d.line((0, y, w, y), fill=(0, 0, 0, a))
        try:
            fp = find_font_file()
            font = ImageFont.truetype(fp, max(28, int(w * 0.064))) if fp else ImageFont.load_default()
            small = ImageFont.truetype(fp, max(18, int(w * 0.027))) if fp else ImageFont.load_default()
        except Exception:
            font = small = ImageFont.load_default()
        import textwrap
        txt = " ".join(str(headline or "A MOMENT WORTH WATCHING").upper().split())
        lines = textwrap.wrap(txt, width=21)[:3]
        y = y0 + int(h * 0.055)
        for line in lines:
            d.text((int(w * 0.07) + 2, y + 3), line, font=font, fill=(0, 0, 0, 220), stroke_width=2)
            d.text((int(w * 0.07), y), line, font=font, fill=(255, 255, 255, 255), stroke_width=1, stroke_fill=(15, 18, 25, 255))
            y += int(h * 0.075)
        if category:
            d.rounded_rectangle((int(w * 0.07), y0 - int(h * 0.035), int(w * 0.48), y0 + int(h * 0.012)), radius=14, fill=(255, 230, 0, 235))
            d.text((int(w * 0.09), y0 - int(h * 0.031)), str(category).replace("_", " ").upper(), font=small, fill=(15, 18, 25, 255))
        out = Image.alpha_composite(im, overlay).convert("RGB")
        out.save(p, quality=93, optimize=True)
        return True
    except Exception as exc:
        log("thumbnail title skipped:", str(exc)[:120])
        return False

def validate_render(path, expected_w=1080, expected_h=1920):
    """Lightweight post-render integrity gate; catches partial/broken exports."""
    p = Path(path)
    issues = []
    result = {"ok": False, "file_bytes": p.stat().st_size if p.exists() else 0, "width": None, "height": None, "duration": 0.0, "has_audio": False, "issues": issues}
    if not p.exists() or result["file_bytes"] < 30_000:
        issues.append("output file missing or implausibly small")
        return result
    try:
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(p)],
            capture_output=True, text=True, timeout=30,
        )
        if probe.returncode != 0:
            issues.append("ffprobe could not read output")
            return result
        data = json.loads(probe.stdout or "{}")
        streams = data.get("streams", [])
        video = next((x for x in streams if x.get("codec_type") == "video"), None)
        audio = next((x for x in streams if x.get("codec_type") == "audio"), None)
        if video:
            result["width"], result["height"] = video.get("width"), video.get("height")
            if (video.get("width"), video.get("height")) != (expected_w, expected_h):
                issues.append(f"unexpected frame size {video.get('width')}x{video.get('height')}")
        else:
            issues.append("no video stream")
        result["duration"] = float(data.get("format", {}).get("duration") or 0.0)
        result["has_audio"] = audio is not None
        if result["duration"] < 5.0:
            issues.append("duration is shorter than 5 seconds")
        if not audio:
            issues.append("no audio stream")
        result["ok"] = not issues
    except Exception as exc:
        issues.append("validation error: " + str(exc)[:160])
    return result


def write_contact_sheet(out_dir, entries):
    """Create a compact visual review sheet from rendered clip thumbnails."""
    if not entries:
        return None
    try:
        from PIL import Image, ImageDraw, ImageFont
        from .captions import find_font_file
        root = Path(out_dir)
        cards = []
        for entry in sorted(entries, key=lambda x: x.get("rank", 999)):
            name = entry.get("thumb")
            if not name or not (root / name).exists():
                continue
            im = Image.open(root / name).convert("RGB")
            im.thumbnail((216, 384), Image.Resampling.LANCZOS)
            card = Image.new("RGB", (236, 430), (18, 20, 28))
            card.paste(im, ((236 - im.width) // 2, 8))
            d = ImageDraw.Draw(card)
            try:
                fp = find_font_file()
                font = ImageFont.truetype(fp, 16) if fp else ImageFont.load_default()
            except Exception:
                font = ImageFont.load_default()
            title = str(entry.get("title") or entry.get("hook") or entry.get("file") or "Clip")
            d.text((10, 400), f"#{entry.get('rank', '?')}  {title[:26]}", font=font, fill=(255, 255, 255))
            d.text((10, 418), f"Score {entry.get('virality_score', '?')}/99  |  {entry.get('duration', 0):.0f}s", font=font, fill=(190, 200, 214))
            cards.append(card)
        if not cards:
            return None
        cols = min(4, len(cards))
        rows = (len(cards) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * 236, rows * 430), (10, 12, 18))
        for i, card in enumerate(cards):
            sheet.paste(card, ((i % cols) * 236, (i // cols) * 430))
        target = root / "CONTACT_SHEET.jpg"
        sheet.save(target, quality=92, optimize=True)
        return target
    except Exception as exc:
        log("contact sheet skipped:", str(exc)[:160])
        return None

def gh_ready():
    return bool(shutil.which("gh") and os.getenv("GH_TOKEN") and os.getenv("GITHUB_REPOSITORY"))


def deliver(video, meta, thumb=None):
    global _release_made
    video = Path(video)
    txt = video.with_suffix(".txt")
    txt.write_text(meta, encoding="utf-8")

    files = [str(video), str(txt)]
    if thumb and Path(thumb).exists():
        files.append(str(thumb))

    if gh_ready():
        with _DELIVERY_LOCK:
            try:
                if not _release_made:
                    created = subprocess.run(
                        ["gh", "release", "create", RELEASE_TAG,
                         "--title", f"Clips (run {os.getenv('GITHUB_RUN_ID', '')})",
                         "--notes", "Professionally edited clips from Stream Clipper v5"],
                        capture_output=True, text=True, timeout=90,
                    )
                    if created.returncode != 0:
                        # A release may already exist after a retry/resumed job.
                        existing = subprocess.run(
                            ["gh", "release", "view", RELEASE_TAG],
                            capture_output=True, text=True, timeout=45,
                        )
                        if existing.returncode != 0:
                            log("release creation failed; preserving local/artifact delivery:", (created.stderr or created.stdout)[-300:])
                            return
                    _release_made = True
                r = subprocess.run(
                    ["gh", "release", "upload", RELEASE_TAG, *files, "--clobber"],
                    capture_output=True, text=True, timeout=300,
                )
                log("uploaded to release" if r.returncode == 0 else "release upload failed: " + (r.stderr or r.stdout)[-300:])
            except Exception as e:
                log("release upload error:", e)

    tok, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if tok and chat and video.exists() and video.stat().st_size < 49 * 1024 * 1024:
        try:
            import requests
            with open(video, "rb") as f:
                response = requests.post(
                    f"https://api.telegram.org/bot{tok}/sendVideo",
                    data={"chat_id": chat, "caption": meta[:900], "supports_streaming": "true"},
                    files={"video": f},
                    timeout=300,
                )
                if response.status_code >= 400:
                    log("telegram delivery failed:", response.status_code, response.text[:240])
                else:
                    log("telegram delivery completed")
        except Exception as e:
            log("telegram error:", str(e)[:120])


def write_manifest(out_dir, entries):
    if not entries:
        return
    p = Path(out_dir) / "manifest.json"
    with _DELIVERY_LOCK:
        existing = []
        if p.exists():
            try:
                existing = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                existing = []
        existing.extend(entries)
        p.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")


def write_posting_guide(out_dir, entries):
    """Generate a ready-to-post POSTING.md with ranked clips, captions, hashtags, and timestamps."""
    if not entries:
        return
    p = Path(out_dir) / "POSTING.md"
    lines = ["# Ready-to-Post Clips\n"]
    for e in sorted(entries, key=lambda x: x.get("rank", 999)):
        lines.append(f"## #{e['rank']} — {e.get('title') or e.get('hook') or e['file']}")
        vsc = e.get("virality_score") or int(round(e.get("score", 0) * 99))
        sub_sc = f" (Hook {e['hook_score']} | Flow {e['flow_score']} | Energy {e['energy_score']})" if e.get("hook_score") else ""
        lines.append(f"- **File:** `{e['file']}` ({e.get('duration', 0):.1f}s) | **Virality Score:** **{vsc}/99**{sub_sc} | **Category:** `{e.get('category') or 'highlight'}`")
        lines.append(f"- **Source Timestamp:** `{e.get('source_time', '00:00:00')}` | **Platform:** `{e.get('platform', 'all')}` | **Layout:** `{e.get('layout')}` | **Style:** `{e.get('style')}` / `{e.get('caption_style')}`")
        cq = e.get("caption_quality") or {}
        if cq:
            conf = cq.get("mean_confidence")
            conf_txt = "not available" if conf is None else f"{conf:.0%}"
            asr_txt = ", ".join(cq.get("providers_used") or []) or "unknown provider"
            lines.append(f"- **Caption ASR:** {asr_txt} | **Confidence indicator:** {conf_txt} | **Words to review:** {cq.get('low_confidence_words', 0)} low-confidence, {cq.get('unscored_words', 0)} unscored")
        if e.get("hook"):
            lines.append(f"- **Hook Banner:** {e['hook']}")
        cap = e.get("caption_post") or f"{e.get('title') or e.get('hook')} {e.get('tags', '')}".strip()
        lines.append(f"\n**Copy-Paste Caption:**\n> {cap}\n")
        if e.get("why"):
            lines.append(f"**Why it works:** {e['why']}\n")
        if e.get("score_breakdown"):
            sb = e["score_breakdown"]
            lines.append(f"**Editor signals:** Event {sb.get('event_signal', 0):.2f} | Transcript {sb.get('transcript', 0):.2f} | Speech burst {sb.get('speech_burst', 0):.2f}\n")
        qc = e.get("quality_check") or {}
        lines.append(f"**Export QC:** {'PASS' if qc.get('ok') else 'CHECK'} — {qc.get('width', '?')}×{qc.get('height', '?')}, {qc.get('duration', 0):.1f}s, audio={'yes' if qc.get('has_audio') else 'no'}\n")
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
