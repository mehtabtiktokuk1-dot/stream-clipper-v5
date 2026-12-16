"""Core clipping pipeline: parallel rendering, caching, VOD, Live, Preview, and Self-test modes."""
import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from difflib import SequenceMatcher
from pathlib import Path

from .audio_hype import (
    audio_signal,
    chat_signal,
    combine_signals,
    extract_peak_offsets,
    fetch_vod_chat,
    get_live_chat_snapshot,
    heat_signal,
    pick_peaks,
    snap_bounds,
    start_live_chat,
    transcribe,
    valley_start,
)
from .config import MIN_LIVE_SCORE, PAD, SR
from .delivery import deliver, validate_render, write_contact_sheet, write_manifest, write_posting_guide
from .layouts import plan_layout, render_clip
from .captions import caption_quality
from .llm import rank_candidates
from .media import (
    decode_audio,
    direct_inputs,
    get_info,
    grab_frames,
    hms_to_sec,
    local_src,
    log,
    platform_of,
    probe,
    sec_to_hms,
    sh,
    ytdlp,
)
from .vision import CAM_STATE, reset_cam_state
from .visual_analysis import visual_event_signal


def _cache_key(label, start, dur, model, lang, source_id="", asr_signature=""):
    raw = f"{source_id}:{label}:{round(start, 1)}:{round(dur, 1)}:{model}:{lang}:{asr_signature}"
    return hashlib.sha1(raw.encode()).hexdigest()[:20]


def _source_fingerprint(url):
    """Different source URLs/files must never reuse each other's ASR cache."""
    value = str(url or "")
    try:
        p = Path(value)
        if p.is_file():
            st = p.stat()
            value += f":{st.st_size}:{st.st_mtime_ns}"
    except Exception:
        pass
    return hashlib.sha1(value.encode("utf-8", errors="ignore")).hexdigest()[:16]


def _text_similarity(a, b):
    ta = set(x.lower() for x in (a or "").split() if len(x) > 2)
    tb = set(x.lower() for x in (b or "").split() if len(x) > 2)
    if not (a or "").strip() and not (b or "").strip():
        return 0.0
    if not ta or not tb:
        return SequenceMatcher(None, (a or "")[:300].lower(), (b or "")[:300].lower()).ratio()
    jac = len(ta & tb) / max(1, len(ta | tb))
    seq = SequenceMatcher(None, (a or "")[:400].lower(), (b or "")[:400].lower()).ratio()
    return 0.65 * jac + 0.35 * seq


def analyse_and_clip(a16, get_sources, src_offset, cfg, work, label, n_clips, chat_rel=None, heat=None, min_score=0.0, visual=None):
    n = len(a16) // SR
    L = min(float(cfg.clip_len), n - 1)
    if L < 12:
        log(f"[{label}] too short ({n}s), skipping")
        return []

    audio, _ = audio_signal(a16)
    sig = combine_signals(audio, chat_signal(chat_rel, n), heat, visual=visual)
    peaks = pick_peaks(sig, L, max(3 * n_clips, n_clips + 5))
    log(f"[{label}] {len(peaks)} candidate moments, transcribing...")

    cache_dir = Path(getattr(cfg, "cache_dir", "") or (Path(work) / "cache"))
    cache_dir.mkdir(parents=True, exist_ok=True)
    min_len = float(getattr(cfg, "min_len", 18))
    max_len = float(getattr(cfg, "max_len", 58))

    cands = []
    for i, sc in peaks:
        s0 = valley_start(sig, i, L, n)
        pre, post = min(4.0, s0), min(4.0, n - (s0 + L))
        a0 = s0 - pre
        win_dur = (s0 + L + post) - a0
        provider_setting = str(getattr(cfg, "asr_provider", "auto") or "auto").lower()
        groq_available = bool(os.getenv("GROQ_ASR_API_KEY") or os.getenv("GROQ_API_KEY"))
        expected_provider = "groq" if provider_setting == "groq" or (provider_setting == "auto" and groq_available) else "local"
        asr_signature = ":".join([
            "asr-pipeline-v2", expected_provider, str(getattr(cfg, "asr_quality", "accuracy")),
            str(os.getenv("GROQ_ASR_MODEL", "whisper-large-v3")), str(getattr(cfg, "asr_hints", "")),
        ])
        ck = _cache_key(label, src_offset + a0, win_dur, cfg.whisper_model, cfg.language,
                        _source_fingerprint(cfg.url), asr_signature)
        cfile = cache_dir / f"{ck}.json"
        audio_window = a16[int(a0 * SR):int((s0 + L + post) * SR)]
        if cfile.exists():
            try:
                cached = json.loads(cfile.read_text(encoding="utf-8"))
                cached_providers = set(cached.get("providers") or [w.get("asr") for w in cached.get("words", []) if w.get("asr")])
                if cached_providers and expected_provider not in cached_providers:
                    raise ValueError(f"cached ASR provider {sorted(cached_providers)} does not match selected provider {expected_provider}")
                if not cached_providers and expected_provider == "groq":
                    raise ValueError("legacy cache has no provider provenance; re-transcribing for hosted ASR")
                text, words = cached["text"], cached["words"]
            except Exception as cache_error:
                log("ASR cache ignored:", str(cache_error)[:160])
                text, words = transcribe(audio_window, cfg)
                providers = sorted({str(w.get("asr")) for w in words if w.get("asr")})
                cfile.write_text(json.dumps({"text": text, "words": words, "providers": providers}), encoding="utf-8")
        else:
            try:
                text, words = transcribe(audio_window, cfg)
                providers = sorted({str(w.get("asr")) for w in words if w.get("asr")})
                cfile.write_text(json.dumps({"text": text, "words": words, "providers": providers}), encoding="utf-8")
            except Exception as e:
                if provider_setting == "groq":
                    raise
                log("transcribe failed:", str(e)[:150])
                text, words = "", []

        st, en = snap_bounds(words, pre, L, min_len=min_len, max_len=max_len) if (cfg.snap and words) else (pre, pre + L)
        en = min(en, pre + L + post)
        dur = en - st
        cw = [dict(w, s=max(0.0, w["s"] - st), e=w["e"] - st) for w in words if w["e"] > st and w["s"] < en]

        clip_abs_start = a0 + st
        s_idx = max(0, int(clip_abs_start))
        e_idx = min(n, int(clip_abs_start + dur) + 1)
        peak_offs = extract_peak_offsets(sig[s_idx:e_idx], dur, max_peaks=3)

        cands.append({
            "start": clip_abs_start,
            "dur": dur,
            "sig": sc,
            "words": cw,
            "text": " ".join(w["w"] for w in cw) or text,
            "peak_times": peak_offs,
        })

    rank_candidates(cands, cfg)

    # Diversity-aware non-overlapping selection
    chosen = []
    min_spacing = max(5.0, n / max(n_clips * 3.5, 1.0)) if n > 1200 else 3.0
    for c in sorted(cands, key=lambda c: -c["final"]):
        if c["final"] < min_score:
            continue
        if any(min(c["start"] + c["dur"], o["start"] + o["dur"]) - max(c["start"], o["start"]) > 3 for o in chosen):
            continue
        if n > 1200 and any(abs(c["start"] - o["start"]) < min_spacing for o in chosen):
            continue
        if any(_text_similarity(c.get("text", ""), o.get("text", "")) >= cfg.dedupe_similarity for o in chosen):
            continue
        chosen.append(c)
        if len(chosen) >= n_clips:
            break
    # Backfill if spacing was too strict
    if len(chosen) < n_clips:
        for c in sorted(cands, key=lambda c: -c["final"]):
            if c in chosen or c["final"] < min_score:
                continue
            if any(min(c["start"] + c["dur"], o["start"] + o["dur"]) - max(c["start"], o["start"]) > 3 for o in chosen):
                continue
            if any(_text_similarity(c.get("text", ""), o.get("text", "")) >= cfg.dedupe_similarity for o in chosen):
                continue
            chosen.append(c)
            if len(chosen) >= n_clips:
                break

    if not chosen:
        return []

    def _render_one(rank, c):
        tag = f"{label}_r{rank}_{sec_to_hms(src_offset + c['start']).replace(':', '')}"
        out = Path(cfg.out) / f"clip_{tag}.mp4"
        clip_work = Path(work) / f"render_{tag}"
        clip_work.mkdir(parents=True, exist_ok=True)
        log(f"[{label}] rendering clip #{rank} ({c['dur']:.0f}s) score={c['final']:.2f} hook='{c['hook']}'")
        ok = False
        used_plan = None
        eff_dur = c["dur"]
        for src in get_sources(c["start"], c["dur"]):
            try:
                used_plan, eff_dur = render_clip(
                    src,
                    c["dur"],
                    c["words"],
                    c["hook"],
                    out,
                    cfg,
                    clip_work,
                    peak_times=c.get("peak_times"),
                    highlight_words=c.get("highlight_words"),
                    category=c.get("category", ""),
                )
                qc = validate_render(out, expected_w=1440 if cfg.resolution == "1440" else 1080, expected_h=(1440 if cfg.resolution == "1440" else 1080) * 16 // 9)
                if not qc.get("ok"):
                    raise RuntimeError("quality gate failed: " + "; ".join(qc.get("issues", [])))
                ok = True
            except Exception as e:
                log(f"[{label}] source failed, trying next: {str(e)[:300]}")
            finally:
                if src.get("cleanup"):
                    src["cleanup"]()
            if ok:
                break
        shutil.rmtree(clip_work, ignore_errors=True)
        if not ok:
            log(f"[{label}] clip #{rank} failed")
            return None

        thumb = out.with_name(out.stem + "_thumb.jpg")
        cap_quality = caption_quality(c.get("words") or [])
        meta = (
            f"{c['title'] or c['hook']}\n{c['tags']}\n\n"
            f"Hook: {c['hook']}\n"
            f"Style: {cfg.style} | Captions: {cfg.caption_style} | Layout: {used_plan['layout']} | Platform: {cfg.platform}\n"
            f"Source time: {sec_to_hms(src_offset + c['start'])}\n"
            f"Duration: {eff_dur:.1f}s | Score: {c['final']:.2f}\n"
            f"Caption ASR: {', '.join(cap_quality.get('providers_used') or []) or 'unavailable'} | Confidence indicator: {cap_quality.get('mean_confidence')} | Low-confidence words: {cap_quality.get('low_confidence_words')}\n"
        )
        deliver(out, meta, thumb=thumb if thumb.exists() else None)
        return {
            "file": out.name,
            "thumb": thumb.name if thumb.exists() else None,
            "rank": rank,
            "source_time": sec_to_hms(src_offset + c["start"]),
            "duration": round(eff_dur, 2),
            "score": round(c["final"], 3),
            "virality_score": c.get("virality_score", int(round(c["final"] * 99))),
            "hook_score": c.get("hook_score", 0),
            "flow_score": c.get("flow_score", 0),
            "energy_score": c.get("energy_score", 0),
            "hook": c["hook"],
            "title": c["title"],
            "caption_post": c.get("caption_post", ""),
            "tags": c["tags"],
            "category": c.get("category", ""),
            "why": c.get("why", ""),
            "layout": used_plan["layout"],
            "style": cfg.style,
            "caption_style": cfg.caption_style,
            "score_breakdown": c.get("score_breakdown", {}),
            "caption_quality": cap_quality,
            "platform": cfg.platform,
            "quality_check": qc,
            "source": str(cfg.url),
            "source_seconds": round(src_offset + c["start"], 3),
        }

    if cfg.layout in ("auto", "split", "pip") and cfg.facecam == "auto" and CAM_STATE["cam"] is None:
        try:
            first_src = next(get_sources(chosen[0]["start"], chosen[0]["dur"]))
            plan_layout(first_src, first_src["ss"], chosen[0]["dur"], cfg, Path(work) / "prime")
            if first_src.get("cleanup"):
                first_src["cleanup"]()
        except Exception:
            pass

    workers = cfg.workers if getattr(cfg, "workers", 0) > 0 else min(2, max(1, (os.cpu_count() or 2) // 4), len(chosen))
    results, manifest_entries = [], []
    if workers <= 1:
        for rank, c in enumerate(chosen, 1):
            entry = _render_one(rank, c)
            if entry:
                results.append(Path(cfg.out) / entry["file"])
                manifest_entries.append(entry)
    else:
        log(f"[{label}] rendering {len(chosen)} clips in parallel ({workers} workers)...")
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_render_one, rank, c): rank for rank, c in enumerate(chosen, 1)}
            for fut in as_completed(futs):
                entry = fut.result()
                if entry:
                    results.append(Path(cfg.out) / entry["file"])
                    manifest_entries.append(entry)

    sorted_entries = sorted(manifest_entries, key=lambda x: x["rank"])
    write_manifest(cfg.out, sorted_entries)
    write_posting_guide(cfg.out, sorted_entries)
    write_contact_sheet(cfg.out, sorted_entries)
    return results


def fetch_section(url, plat, s, e, work, tag, cfg):
    pad = min(PAD, s)
    ds, de = s - pad, e + PAD
    h = 1440 if cfg.resolution == "1440" else 1080
    base = Path(work) / f"sec_{tag}"
    for old in work.glob(f"sec_{tag}.*"):
        old.unlink()
    fmt = f"bv*[height<={h}][vcodec!*=av01]+ba/b[height<={h}]/bv*+ba/b"
    try:
        ytdlp(
            ["--download-sections", f"*{ds:.2f}-{de:.2f}", "--force-keyframes-at-cuts", "-f", fmt,
             "-S", f"res:{h},fps,br", "--merge-output-format", "mkv", "-o", f"{base}.%(ext)s", url],
            plat,
        )
        f = sorted(work.glob(f"sec_{tag}.*"))[0]
        return local_src(f, pad, lambda: f.unlink(missing_ok=True))
    except Exception as ex:
        log("section download failed, trying full download:", str(ex)[-200:])
    full = sorted(work.glob("full.*"))
    if not full:
        ytdlp(
            ["-f", fmt, "-S", f"res:{h},fps,br", "--merge-output-format", "mkv",
             "-o", str(Path(work) / "full.%(ext)s"), url],
            plat,
        )
        full = sorted(work.glob("full.*"))
    return local_src(full[0], s)


def run_vod(cfg, work):
    reset_cam_state()
    local = os.path.exists(cfg.url)
    plat = "local" if local else platform_of(cfg.url)
    info = None if local else get_info(cfg.url, plat)
    duration = (info or {}).get("duration") or (probe(cfg.url)["dur"] if local else None)
    start = hms_to_sec(cfg.start) or 0.0
    end = hms_to_sec(cfg.end) or duration
    if not end:
        raise RuntimeError("could not read video length - give an End time")
    end = min(end, duration) if duration else end
    if end - start < 20:
        raise RuntimeError("selected range is too short")
    log(f"VOD range {sec_to_hms(start)} -> {sec_to_hms(end)} ({(end - start) / 60:.1f} min)")
    stage_started = time.monotonic()

    if local:
        a16 = decode_audio(cfg.url, ss=start, dur=end - start)
    else:
        for old in work.glob("aud.*"):
            old.unlink()
        full_vod = start <= 1.0 and (not duration or end >= duration - 1.0)
        log("stage 1/5: downloading audio" + (" (full VOD)" if full_vod else " (selected section)"))
        if full_vod:
            ytdlp(["-f", "bestaudio/best", "-o", str(work / "aud.%(ext)s"), cfg.url], plat, timeout=900)
            log(f"audio download complete in {time.monotonic() - stage_started:.1f}s")
            log("stage 2/5: decoding downloaded audio...")
            decode_started = time.monotonic()
            audio_files = sorted(work.glob("aud.*"))
            if not audio_files:
                raise RuntimeError("yt-dlp finished but no aud.* file was created")
            a16 = decode_audio(audio_files[0], ss=start, dur=end - start)
            log(f"audio decode complete in {time.monotonic() - decode_started:.1f}s")
        else:
            try:
                ytdlp(["--download-sections", f"*{start:.2f}-{end:.2f}", "-f", "bestaudio/best",
                       "-o", str(work / "aud.%(ext)s"), cfg.url], plat, timeout=600)
                log(f"audio section download complete in {time.monotonic() - stage_started:.1f}s")
                log("stage 2/5: decoding downloaded audio...")
                decode_started = time.monotonic()
                audio_files = sorted(work.glob("aud.*"))
                if not audio_files:
                    raise RuntimeError("yt-dlp finished but no aud.* file was created")
                a16 = decode_audio(audio_files[0])
                log(f"audio decode complete in {time.monotonic() - decode_started:.1f}s")
            except Exception as e:
                log("audio section failed, downloading whole audio:", str(e)[-200:])
                ytdlp(["-f", "bestaudio/best", "-o", str(work / "aud.%(ext)s"), cfg.url], plat, timeout=900)
                log("stage 2/5: decoding full audio fallback...")
                decode_started = time.monotonic()
                audio_files = sorted(work.glob("aud.*"))
                if not audio_files:
                    raise RuntimeError("yt-dlp fallback finished but no aud.* file was created")
                a16 = decode_audio(audio_files[0], ss=start, dur=end - start)
                log(f"audio decode complete in {time.monotonic() - decode_started:.1f}s")

    if len(a16) < SR * 20:
        raise RuntimeError("no audio received")
    n = len(a16) // SR
    log(f"audio ready: {n // 60}m {n % 60}s sampled ({time.monotonic() - stage_started:.1f}s elapsed)")
    chat = None
    if plat in ("youtube", "twitch"):
        log("stage 3/5: fetching chat replay (this can take a while on streams with large chat logs)...")
        chat_started = time.monotonic()
        chat = fetch_vod_chat(cfg.url, start, end)
        log(f"chat replay finished in {time.monotonic() - chat_started:.1f}s ({'available' if chat else 'no replay data'})")
    heat = heat_signal(info, start, n) if info else None
    visual = None
    try:
        if local:
            visual_src = local_src(cfg.url, 0)
        else:
            visual_src = {"inputs": direct_inputs(cfg.url, plat, 1440 if cfg.resolution == "1440" else 1080), "ss": 0.0, "cleanup": None}
        log("stage 4/5: scanning low-resolution visual activity...")
        visual_started = time.monotonic()
        visual = visual_event_signal(visual_src, start, end - start, work, level=cfg.analysis_level)
        log(f"visual scan finished in {time.monotonic() - visual_started:.1f}s")
    except Exception as e:
        log("visual scan skipped:", str(e)[:160])
    log(f"signals: audio yes, chat {'yes' if chat else 'no'}, replay {'yes' if heat is not None else 'no'}, visual {'yes' if visual is not None else 'no'}")
    h = 1440 if cfg.resolution == "1440" else 1080

    def get_sources(s, L):
        if local:
            yield local_src(cfg.url, start + s)
            return
        try:
            yield {"inputs": direct_inputs(cfg.url, plat, h), "ss": start + s, "cleanup": None}
        except Exception as e:
            log("direct stream failed:", str(e)[-200:])
        yield fetch_section(cfg.url, plat, start + s, start + s + L, work, f"{int(s)}", cfg)

    log("stage 5/5: scoring highlights, transcribing candidates and rendering clips...")
    res = analyse_and_clip(a16, get_sources, start, cfg, work, "vod", cfg.num_clips, chat, heat, visual=visual)
    log(f"done: {len(res)} clips (see POSTING.md and manifest.json)")


def run_preview(cfg, work):
    import cv2
    reset_cam_state()
    local = os.path.exists(cfg.url)
    plat = "local" if local else platform_of(cfg.url)
    h = 1440 if cfg.resolution == "1440" else 1080
    ss = hms_to_sec(cfg.start)
    if local:
        src = local_src(cfg.url, ss or 0)
    else:
        info = get_info(cfg.url, plat)
        live = bool(info and info.get("is_live"))
        src = {"inputs": direct_inputs(cfg.url, plat, h), "ss": 0.0 if live else (ss if ss is not None else 120.0), "cleanup": None}

    log(f"preview: reading source at {src['ss']:.0f}s ...")
    plan = plan_layout(src, src["ss"], 12, cfg, work)
    frame = CAM_STATE["frame"]
    if frame is None:
        fr = grab_frames(src, src["ss"], 8, 4, work, tag="preview_frames")
        frame = fr[0] if fr else None
    cam = plan["cam"]
    if frame is not None:
        H, W = frame.shape[:2]
        if cam:
            r = cam["rect"]
            cv2.rectangle(frame, (int(r[0] * W), int(r[1] * H)), (int(r[2] * W), int(r[3] * H)), (0, 255, 0), 6)
            if cam.get("face"):
                cv2.circle(frame, (int(cam["face"][0] * W), int(cam["face"][1] * H)), 14, (0, 0, 255), -1)
        label = f"layout={plan['layout']}  style={cfg.style}  facecam={'FOUND' if cam else 'NOT FOUND'}  {W}x{H}"
        cv2.putText(frame, label, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (0, 0, 0), 8)
        cv2.putText(frame, label, (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (255, 255, 255), 3)
        png = Path(cfg.out) / "preview_detection.png"
        cv2.imwrite(str(png), frame)
        deliver(png, "Facecam detection preview (green box = detected webcam, red dot = face)")

    out = Path(cfg.out) / "preview_clip.mp4"
    words = [{"w": w, "s": 0.4 + i * 0.48, "e": 0.4 + i * 0.48 + 0.42}
             for i, w in enumerate("THIS IS AN INSANE PREVIEW OF YOUR PRO LAYOUT AND CAPTIONS".split())]
    render_clip(src, 10, words, "THIS IS HOW YOUR HOOK LOOKS", out, cfg, work, plan=plan, peak_times=[3.5, 7.0], category="clutch")
    deliver(out, "Preview clip of the layout")
    log("preview done -> check preview_detection.png and preview_clip.mp4")


class Recorder(threading.Thread):
    def __init__(self, cfg, plat, segdir, deadline):
        super().__init__(daemon=True)
        self.cfg, self.plat, self.segdir, self.deadline = cfg, plat, segdir, deadline
        self.seg_sec = int(cfg.segment_minutes * 60)
        self.active = {}
        self.finished = False
        self.reason = "unknown"
        self.proc = []
        self.stop_flag = False

    def _cmds(self, prefix, method):
        out = ["-c", "copy", "-f", "segment", "-segment_time", str(self.seg_sec), "-segment_format", "mpegts",
               "-reset_timestamps", "1", str(self.segdir / f"{prefix}_%05d.ts")]
        base = ["ffmpeg", "-hide_banner", "-loglevel", "warning"]
        if method == "streamlink":
            sl = ["streamlink", "--stdout", self.cfg.url, "best"]
            if os.getenv("PROXY_URL"):
                sl[1:1] = ["--http-proxy", os.environ["PROXY_URL"]]
            return sl, base + ["-i", "pipe:0", "-map", "0:v:0", "-map", "0:a:0?"] + out
        r = ytdlp(["-g", "-f", "b[height<=1080]/bv*[height<=1080]+ba/b", self.cfg.url], self.plat)
        urls = [u for u in r.stdout.split() if u.startswith("http")]
        rc = ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "10"]
        if len(urls) >= 2:
            return None, base + rc + ["-i", urls[0]] + rc + ["-i", urls[1], "-map", "0:v:0", "-map", "1:a:0"] + out
        return None, base + rc + ["-i", urls[0], "-map", "0:v:0", "-map", "0:a:0?"] + out

    def run(self):
        methods = ["streamlink", "ytdlp"] if self.plat in ("twitch", "kick") and shutil.which("streamlink") else ["ytdlp"]
        attempt, fails, got_data, midx = 0, 0, False, 0
        while time.time() < self.deadline and not self.stop_flag:
            prefix = f"s{attempt:03d}"
            t0 = time.time()
            self.active[prefix] = True
            try:
                p1cmd, p2cmd = self._cmds(prefix, methods[midx % len(methods)])
                log(f"recording session {attempt} via {methods[midx % len(methods)]}")
                p1 = subprocess.Popen(p1cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) if p1cmd else None
                p2 = subprocess.Popen(p2cmd, stdin=p1.stdout if p1 else None)
                self.proc = [p for p in (p1, p2) if p]
                while p2.poll() is None:
                    if time.time() >= self.deadline or self.stop_flag:
                        p2.send_signal(signal.SIGINT)
                        try:
                            p2.wait(15)
                        except Exception:
                            p2.kill()
                        break
                    time.sleep(1)
                if p1 and p1.poll() is None:
                    p1.terminate()
            except Exception as e:
                log("recorder error:", str(e)[-300:])
            self.active[prefix] = False
            produced = any(self.segdir.glob(f"{prefix}_*.ts"))
            got_data = got_data or produced
            if time.time() >= self.deadline:
                self.reason = "time_limit"
                break
            fails = fails + 1 if time.time() - t0 < 90 else 0
            if fails >= 3 and got_data:
                self.reason = "stream_ended"
                break
            if fails >= 20:
                self.reason = "never_live"
                break
            if fails and fails % 2 == 0:
                midx += 1
            attempt += 1
            time.sleep(30 if not got_data else 10)
        if self.reason == "unknown" and time.time() >= self.deadline:
            self.reason = "time_limit"
        self.finished = True

    def completed(self):
        done = []
        for prefix in sorted(self.active):
            files = sorted(self.segdir.glob(f"{prefix}_*.ts"))
            if not files:
                continue
            done += files if not self.active[prefix] else files[:-1]
        return done


def dispatch_next(cfg):
    if not (shutil.which("gh") and os.getenv("GH_TOKEN")):
        log("cannot auto-continue (gh/token missing)")
        return
    wf = os.path.basename((os.getenv("GITHUB_WORKFLOW_REF", "") or "clipper.yml@").split("@")[0]) or "clipper.yml"
    args = ["gh", "workflow", "run", wf]
    vals = dict(
        url=cfg.url, mode="live", niche=cfg.niche, num_clips=cfg.num_clips, clip_len=cfg.clip_len,
        segment_minutes=cfg.segment_minutes, live_max_minutes=cfg.live_max_minutes,
        style=cfg.style, captions=str(cfg.captions).lower(), caption_style=cfg.caption_style,
        hook=str(cfg.hook).lower(), resolution=cfg.resolution, focus=cfg.focus, layout=cfg.layout,
        facecam=cfg.facecam, cam_size=cfg.cam_size, game_fit=cfg.game_fit, quality=cfg.quality,
        language=cfg.language, whisper_model=cfg.whisper_model,
        groq_asr_model=os.getenv("GROQ_ASR_MODEL", "whisper-large-v3"),
        platform=cfg.platform, asr_provider=cfg.asr_provider, asr_quality=cfg.asr_quality,
        asr_hints=cfg.asr_hints, cold_open=cfg.cold_open,
        chain_index=int(cfg.chain_index) + 1,
    )
    for k, v in vals.items():
        args += ["-f", f"{k}={v}"]
    r = subprocess.run(args, capture_output=True, text=True)
    log("continuation run started" if r.returncode == 0 else "continuation failed: " + r.stderr[-300:])


def run_live(cfg, work):
    plat = platform_of(cfg.url)
    segdir = work / "segments"
    segdir.mkdir(exist_ok=True)
    deadline = time.time() + float(cfg.live_max_minutes) * 60
    if plat in ("youtube", "twitch"):
        start_live_chat(cfg.url)
    rec = Recorder(cfg, plat, segdir, deadline)
    rec.start()
    ex = ThreadPoolExecutor(max_workers=1)
    submitted, futs = set(), []
    chained = False

    def job(p):
        try:
            info = probe(p)
            if info["dur"] < 25:
                log(f"skip tiny segment {p.name}")
                return
            end_wall = p.stat().st_mtime
            start_wall = end_wall - info["dur"]
            rel = [(t - start_wall, w) for (t, w) in get_live_chat_snapshot() if start_wall <= t <= end_wall]
            a16 = decode_audio(p)
            visual = visual_event_signal(local_src(p, 0), 0, info["dur"], work, level=cfg.analysis_level)
            analyse_and_clip(
                a16, lambda s, L: iter([local_src(p, s)]), 0, cfg, work, p.stem,
                cfg.num_clips, rel, None, MIN_LIVE_SCORE, visual=visual,
            )
        except Exception as e:
            log(f"segment {p.name} failed: {str(e)[:300]}")
        finally:
            p.unlink(missing_ok=True)

    while True:
        for p in rec.completed():
            if p not in submitted:
                submitted.add(p)
                log(f"segment ready: {p.name} -> processing (recording continues)")
                futs.append(ex.submit(job, p))
        if rec.finished and all(p in submitted for p in rec.completed()):
            break
        if (not chained and cfg.auto_continue and time.time() > deadline - 180 and not rec.finished
                and int(cfg.chain_index) < 8):
            chained = True
            dispatch_next(cfg)
        time.sleep(3)
    ex.shutdown(wait=True)
    log(f"live finished: {rec.reason}")
    if rec.reason == "never_live":
        raise RuntimeError("The stream never went live (or the link is wrong / blocked).")


def selftest(cfg, work):
    src = work / "test_src.mp4"
    sh([
        "ffmpeg", "-y", "-v", "error",
        "-f", "lavfi", "-i", "testsrc2=size=1920x1080:rate=30:duration=10",
        "-f", "lavfi", "-i", "smptebars=size=480x270:rate=30:duration=10",
        "-f", "lavfi", "-i", "sine=frequency=440:duration=10",
        "-filter_complex", "[0][1]overlay=W-w:H-h[v]",
        "-map", "[v]", "-map", "2:a", "-shortest",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", str(src),
    ])
    txt = "THIS IS AN INSANE 100% TEST OF THE PRO CAPTIONS AND HOOK".split()
    words = [{"w": w, "s": 0.5 + i * 0.58, "e": 0.5 + i * 0.58 + 0.45} for i, w in enumerate(txt)]
    cases = [
        ("selftest_crop_gradient.mp4", "crop", "none", "viral", "hormozi", "gradient", "clutch"),
        ("selftest_gaming_split.mp4", "split", "bottom-right", "gaming_pro", "kinetic", "blur", "clutch"),
        ("selftest_gaming_pip.mp4", "pip", "bottom-right", "chaos", "neon", "blur", "rage"),
        ("selftest_speaker_track.mp4", "speaker_track", "none", "podcast_pro", "minimal", "blur", "hot_take"),
        ("selftest_gaming_nocam.mp4", "fill", "none", "cinematic", "boxed", "blur", "story"),
    ]
    for name, layout, cam, style, cstyle, bg_style, cat in cases:
        c = argparse.Namespace(**vars(cfg))
        c.layout, c.facecam, c.cam_size, c.style, c.caption_style, c.bg_style = layout, cam, 25, style, cstyle, bg_style
        c.trim_silence = "false"
        out = Path(cfg.out) / name
        sub_work = work / name.replace(".mp4", "")
        sub_work.mkdir(exist_ok=True)
        render_clip(local_src(src, 0), 9.0, words, "THIS IS HOW YOUR HOOK LOOKS", out, c, sub_work, peak_times=[3.0, 6.2], category=cat)
        qc = validate_render(out, expected_w=1440 if c.resolution == "1440" else 1080,
                             expected_h=(1440 if c.resolution == "1440" else 1080) * 16 // 9)
        if not qc.get("ok") or abs(float(qc.get("duration", 0)) - 9.0) > 1.5:
            raise RuntimeError(f"selftest QC failed for {name}: {qc}")
        log(f"selftest PASS -> {out} ({out.stat().st_size // 1024} KB, {qc['duration']:.1f}s)")
    log("All 5 v5 self-test clips rendered and passed export QC. No external delivery was triggered.")
