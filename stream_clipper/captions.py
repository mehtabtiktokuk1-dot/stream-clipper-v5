"""Pro ASS caption engine (6 styles) + high-DPI PIL rounded-pill Hook Card generator."""
import re
import subprocess
import textwrap
from pathlib import Path

HYPE_WORDS = {
    "insane", "crazy", "impossible", "bro", "what", "wait", "watch", "never", "always",
    "clutch", "dead", "killed", "win", "won", "lose", "lost", "omg", "wtf", "stop",
    "no", "way", "god", "holy", "hell", "money", "million", "viral", "cooked", "literally",
    "unbelievable", "actually", "genius", "terrible", "broken", "banned", "secret",
}

NUMBER_RE = re.compile(r"^[\$€£]?\d+[\d,\.]*[%kKmMbBxX]?$")
PROFANITY_RE = re.compile(r"\b(fuck\w*|shit\w*|bitch\w*|asshole\w*|motherfuck\w*)\b", re.IGNORECASE)

_FONTS_CACHE = None
_FONT_PATH_CACHE = {}


def _available_fonts():
    global _FONTS_CACHE
    if _FONTS_CACHE is not None:
        return _FONTS_CACHE
    try:
        out = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, timeout=5).stdout
        _FONTS_CACHE = {line.strip().lower() for line in out.splitlines() if line.strip()}
    except Exception:
        _FONTS_CACHE = set()
    return _FONTS_CACHE


def pick_font(preferred):
    avail = _available_fonts()
    if not avail:
        return preferred[0]
    for f in preferred:
        if any(f.lower() in a for a in avail):
            return f
    return "DejaVu Sans"


def find_font_file(preferred=("Montserrat-ExtraBold", "Montserrat-Bold", "DejaVuSans-Bold", "LiberationSans-Bold")):
    key = tuple(preferred)
    if key in _FONT_PATH_CACHE:
        return _FONT_PATH_CACHE[key]
    try:
        out = subprocess.run(["fc-list", ":", "file"], capture_output=True, text=True, timeout=5).stdout
        files = [line.split(":")[0].strip() for line in out.splitlines() if ".ttf" in line.lower() or ".otf" in line.lower()]
        for p in preferred:
            for f in files:
                if p.lower() in f.lower():
                    _FONT_PATH_CACHE[key] = f
                    return f
        if files:
            _FONT_PATH_CACHE[key] = files[0]
            return files[0]
    except Exception:
        pass
    return None


def _cs(t):
    cs = int(round(max(0.0, t) * 100))
    return f"{cs // 360000}:{cs // 6000 % 60:02d}:{cs // 100 % 60:02d}.{cs % 100:02d}"


def _esc(s):
    return re.sub(r"[{}\\]", " ", s).replace("\n", " ")


def _censor_word(w):
    return PROFANITY_RE.sub(lambda m: m.group(0)[0] + "*" * (len(m.group(0)) - 1), w)


def group_words(words, max_words=3, max_chars=20, gap=0.48):
    groups, cur = [], []
    for w in words:
        if cur and (
            len(cur) >= max_words
            or sum(len(x["w"]) + 1 for x in cur) + len(w["w"]) > max_chars
            or w["s"] - cur[-1]["e"] > gap
            or cur[-1]["w"][-1:] in ".?!,"
        ):
            groups.append(cur)
            cur = []
        cur.append(w)
    if cur:
        groups.append(cur)
    return groups


def _caption_y(layout, cam_ratio=0.40):
    if layout == "split":
        return int(round(1920 * cam_ratio)) + 42
    if layout == "podcast_split":
        return 960
    if layout in ("pip", "fill", "speaker_track"):
        return 1370
    return 1475


def _hook_y(layout):
    if layout in ("split", "podcast_split", "pip", "fill", "speaker_track"):
        return 195
    return 215


def render_hook_banner_png(out_png, hook_text, W=1080, accent_rgb=(255, 230, 0), category=""):
    """Render a high-DPI rounded-pill Hook Banner PNG with drop shadow and optional category badge."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    k = W / 1080.0
    txt = _esc(hook_text.strip().upper())
    lines = textwrap.wrap(txt, width=20)[:3]
    if not lines:
        lines = ["WATCH THIS"]

    fpath = find_font_file()
    fsize = int((46 if max(len(l) for l in lines) > 15 else 54) * k)
    bsize = int(24 * k)
    try:
        font = ImageFont.truetype(fpath, fsize) if fpath else ImageFont.load_default()
        bfont = ImageFont.truetype(fpath, bsize) if fpath else ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
        bfont = ImageFont.load_default()

    dummy = Image.new("RGBA", (10, 10))
    d0 = ImageDraw.Draw(dummy)
    line_heights = []
    max_lw = 0
    for l in lines:
        bb = d0.textbbox((0, 0), l, font=font)
        max_lw = max(max_lw, bb[2] - bb[0])
        line_heights.append(bb[3] - bb[1])

    pad_x = int(42 * k)
    pad_y = int(26 * k)
    line_gap = int(10 * k)
    badge_h = int(34 * k) if category else 0
    badge_gap = int(12 * k) if category else 0

    card_w = min(int(W * 0.88), max(int(360 * k), max_lw + 2 * pad_x))
    card_h = sum(line_heights) + line_gap * max(0, len(lines) - 1) + 2 * pad_y + badge_h + badge_gap
    margin = int(28 * k)
    cw, ch = card_w + 2 * margin, card_h + 2 * margin

    # Soft drop shadow
    shad = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shad)
    rad = int(28 * k)
    sd.rounded_rectangle([margin, margin + int(8 * k), margin + card_w, margin + card_h + int(8 * k)], radius=rad, fill=(0, 0, 0, 165))
    shad = shad.filter(ImageFilter.GaussianBlur(radius=int(14 * k)))

    card = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    # Dark translucent card + accent border
    cd.rounded_rectangle([margin, margin, margin + card_w, margin + card_h], radius=rad, fill=(14, 15, 20, 228), outline=accent_rgb + (240,), width=max(2, int(4 * k)))

    y_cur = margin + pad_y
    if category:
        cat_txt = category.upper().replace("_", " ")
        cbb = cd.textbbox((0, 0), cat_txt, font=bfont)
        bw = (cbb[2] - cbb[0]) + int(28 * k)
        bx0 = cw // 2 - bw // 2
        cd.rounded_rectangle([bx0, y_cur, bx0 + bw, y_cur + badge_h], radius=int(12 * k), fill=accent_rgb + (255,))
        cd.text((cw // 2, y_cur + badge_h // 2), cat_txt, font=bfont, fill=(12, 12, 16, 255), anchor="mm")
        y_cur += badge_h + badge_gap

    for l, lh in zip(lines, line_heights):
        cd.text((cw // 2, y_cur + lh // 2), l, font=font, fill=(255, 255, 255, 255), anchor="mm")
        y_cur += lh + line_gap

    out = Image.alpha_composite(shad, card)
    out.save(out_png)
    return cw, ch


def build_ass(
    words,
    hook,
    dur,
    captions=True,
    hook_on=True,
    layout="crop",
    caption_style="hormozi",
    cam_ratio=0.40,
    hook_duration=3.8,
    highlight_words=None,
    censor=False,
    use_pil_hook=False,
):
    cap_y = _caption_y(layout, cam_ratio)
    hook_y = _hook_y(layout)
    full_screen = layout in ("split", "podcast_split", "pip", "fill", "speaker_track")

    font_bold = pick_font(["Montserrat", "Anton", "Bebas Neue", "DejaVu Sans"])
    font_clean = pick_font(["DM Sans", "Inter", "Montserrat", "DejaVu Sans"])
    font_neon = pick_font(["Bebas Neue", "Montserrat", "DejaVu Sans"])

    style_cfg = {
        "hormozi": dict(font=font_bold, size=82, prim="&H00FFFFFF", sec="&H0000E6FF", out="&H00000000", back="&H80000000", bstyle=1, bord=8, shad=4, upper=True),
        "kinetic": dict(font=font_bold, size=84, prim="&H00FFFFFF", sec="&H0000F0FF", out="&H00080810", back="&H90000000", bstyle=1, bord=8, shad=5, upper=True),
        "karaoke": dict(font=font_bold, size=76, prim="&H00FFFFFF", sec="&H0000D7FF", out="&H00181818", back="&H80000000", bstyle=1, bord=6, shad=3, upper=True),
        "neon":    dict(font=font_neon, size=88, prim="&H00FFFFFF", sec="&H00FFE600", out="&H00FF33CC", back="&H00000000", bstyle=1, bord=6, shad=0, upper=True),
        "boxed":   dict(font=font_bold, size=72, prim="&H00FFFFFF", sec="&H0000E6FF", out="&H00121212", back="&H00121212", bstyle=3, bord=14, shad=0, upper=True),
        "minimal": dict(font=font_clean, size=62, prim="&H00F5F5F5", sec="&H00FFFFFF", out="&H00101010", back="&H70000000", bstyle=1, bord=4, shad=2, upper=False),
    }.get(caption_style, None)
    if style_cfg is None:
        style_cfg = dict(font=font_bold, size=82, prim="&H00FFFFFF", sec="&H0000E6FF", out="&H00000000", back="&H80000000", bstyle=1, bord=8, shad=4, upper=True)

    head = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Cap,{style_cfg['font']},{style_cfg['size']},{style_cfg['prim']},{style_cfg['sec']},{style_cfg['out']},{style_cfg['back']},-1,0,0,0,100,100,0,0,{style_cfg['bstyle']},{style_cfg['bord']},{style_cfg['shad']},5,70,155,0,1
Style: Glow,{style_cfg['font']},{style_cfg['size']},{style_cfg['out']},{style_cfg['out']},{style_cfg['out']},&H00000000,-1,0,0,0,100,100,0,0,1,14,0,5,70,155,0,1
Style: Hook,{font_bold},64,&H00000000,&H00000000,&H0000E6FF,&H0000E6FF,-1,0,0,0,100,100,0,0,3,16,0,5,55,55,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    ev = []
    if hook_on and hook and not use_pil_hook:
        lines = textwrap.wrap(_esc(hook.upper()), width=18)[:3]
        size = 56 if max(len(l) for l in lines) > 14 else 64
        if full_screen:
            size = max(48, size - 8)
        hdur = dur if hook_duration is None else min(dur, float(hook_duration))
        fad = "\\fad(150,350)" if hdur < dur - 0.3 else "\\fad(180,0)"
        ev.append(
            f"Dialogue: 3,{_cs(0)},{_cs(hdur)},Hook,,0,0,0,,"
            f"{{\\an5\\pos(540,{hook_y})\\fs{size}{fad}\\fscx92\\fscy92\\t(0,140,\\fscx100\\fscy100)}}"
            + "\\N".join(lines)
        )

    hi_set = {w.lower().strip(".,!?") for w in (highlight_words or [])} | HYPE_WORDS

    if captions and words:
        proc = []
        for w in words:
            if w["s"] >= dur:
                continue
            txt = _esc(w["w"])
            if censor:
                txt = _censor_word(txt)
            if style_cfg["upper"]:
                txt = txt.upper()
            proc.append(dict(w, w=txt, e=min(w["e"], dur)))

        for g_idx, g in enumerate(group_words(proc, max_words=4 if caption_style == "minimal" else 3)):
            for i, w in enumerate(g):
                s = w["s"]
                e = g[i + 1]["s"] if i + 1 < len(g) else min(w["e"] + 0.22, dur)
                if e <= s:
                    e = s + 0.12

                if caption_style == "minimal":
                    if i > 0:
                        continue
                    e = min(g[-1]["e"] + 0.20, dur)
                    line = " ".join(x["w"] for x in g)
                    ev.append(f"Dialogue: 2,{_cs(s)},{_cs(e)},Cap,,0,0,0,,{{\\an5\\pos(540,{cap_y})\\fad(60,60)}}{line}")
                    continue

                parts = []
                glow_parts = []
                for j, x in enumerate(g):
                    clean_tok = x["w"].lower().strip(".,!?")
                    is_hype = clean_tok in hi_set or "!" in x["w"] or bool(NUMBER_RE.match(clean_tok))
                    if j == i:
                        if caption_style in ("hormozi", "kinetic"):
                            col = "&H00365EFF&" if is_hype else style_cfg["sec"]
                        else:
                            col = style_cfg["sec"]
                        scale = 120 if (is_hype and caption_style == "kinetic") else (118 if is_hype else 112)
                        parts.append(f"{{\\1c{col}\\fscx{scale}\\fscy{scale}}}" + x["w"] + "{\\r}")
                        glow_parts.append(f"{{\\fscx{scale}\\fscy{scale}}}" + x["w"] + "{\\r}")
                    else:
                        parts.append(x["w"])
                        glow_parts.append(x["w"])

                txt = " ".join(parts)
                if caption_style == "neon":
                    gtxt = " ".join(glow_parts)
                    ev.append(f"Dialogue: 1,{_cs(s)},{_cs(e)},Glow,,0,0,0,,{{\\an5\\pos(540,{cap_y})\\blur6\\3a&H60&}}{gtxt}")

                tilt = ""
                if caption_style == "kinetic":
                    ang = -2 if (g_idx % 2 == 0) else 2
                    tilt = f"\\frz{ang}"
                pop = "\\fscx86\\fscy86\\t(0,85,\\fscx100\\fscy100)" if i == 0 else ""
                ev.append(f"Dialogue: 2,{_cs(s)},{_cs(e)},Cap,,0,0,0,,{{\\an5\\pos(540,{cap_y}){tilt}{pop}}}{txt}")

    return head + "\n".join(ev) + "\n"


def _srt_ts(t):
    ms = int(round(max(0.0, t) * 1000))
    return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"


def build_srt(words, dur, censor=False):
    """Export clean SRT subtitle file for native platform upload or manual tweaking."""
    if not words:
        return ""
    proc = []
    for w in words:
        if w["s"] >= dur:
            continue
        t = _censor_word(w["w"]) if censor else w["w"]
        proc.append(dict(w, w=t, e=min(w["e"], dur)))
    lines = []
    for idx, g in enumerate(group_words(proc, max_words=5, max_chars=34), 1):
        s = g[0]["s"]
        e = min(dur, g[-1]["e"] + 0.15)
        if e <= s:
            e = s + 0.2
        lines.append(f"{idx}\n{_srt_ts(s)} --> {_srt_ts(e)}\n{' '.join(x['w'] for x in g)}\n")
    return "\n".join(lines)
