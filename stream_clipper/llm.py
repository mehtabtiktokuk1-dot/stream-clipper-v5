"""Multi-provider LLM scoring (Gemini, Anthropic, OpenAI, Groq, Cohere), hook/title/caption generation, and keyword emphasis."""
import json
import os
import re
import time

from .audio_hype import speech_rate_burst
from .config import NICHE_HINT, NICHE_SIGNAL_WEIGHT
from .media import log

KEYWORDS = [
    "haha", "lol", "lmao", "no way", "what the", "oh my god", "omg", "bro", "dude",
    "crazy", "insane", "fuck", "shit", "damn", "wtf", "let's go", "lets go",
    "are you kidding", "shut up", "what?", "holy", "clutch", "clip it", "cooked",
]

HOOK_POOL = {
    "gaming": ["YOU WON'T BELIEVE THIS PLAY", "THIS WAS INSANE", "WAIT FOR THE REACTION", "HOW DID HE DO THAT?!", "CHAT WENT CRAZY"],
    "irl": ["THIS GOT OUT OF HAND", "NOBODY EXPECTED THIS", "WATCH WHAT HAPPENS NEXT", "HE CAN'T BE SERIOUS", "THIS WENT WRONG FAST"],
    "podcast": ["THIS TAKE IS WILD", "HE SAID WHAT?!", "NOBODY TALKS ABOUT THIS", "THIS CHANGES EVERYTHING", "LISTEN TO THIS"],
    "just_chatting": ["WAIT UNTIL HE SAYS THIS", "CHAT LOST IT HERE", "HE REALLY JUST SAID THAT", "NOBODY SAW THIS COMING", "PURE COMEDY GOLD"],
}


def keyword_score(text):
    t = text.lower()
    hits = sum(t.count(k) for k in KEYWORDS)
    return min(1.0, hits / 4 + t.count("!") / 6)


def fallback_hook(text, niche, idx=0):
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 3]
    if sents:
        s = max(sents, key=lambda z: (("!" in z) + ("?" in z), -abs(len(z.split()) - 6)))
        return " ".join(s.split()[:7]).rstrip(".,")
    pool = HOOK_POOL.get(niche, ["WAIT FOR IT"])
    return pool[idx % len(pool)]


def _parse_json_reply(txt):
    txt = re.sub(r"^```(?:json)?|```$", "", txt.strip(), flags=re.M).strip()
    return json.loads(txt)


def _call_gemini(system, prompt):
    import requests
    key = os.getenv("GEMINI_API_KEY")
    if not key:
        return None
    model = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.3, "responseMimeType": "application/json"},
    }
    for attempt in range(3):
        try:
            r = requests.post(url, json=payload, timeout=120)
            if r.status_code == 200:
                txt = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                return _parse_json_reply(txt)
            if r.status_code == 429:
                time.sleep(8 * (attempt + 1))
                continue
            log(f"gemini {model} -> HTTP {r.status_code}: {r.text[:150]}")
            break
        except Exception as e:
            log("gemini error:", str(e)[:150])
            time.sleep(2)
    return None


def _call_anthropic(system, prompt):
    import requests
    key = os.getenv("ANTHROPIC_API_KEY")
    if not key:
        return None
    model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-20250514")
    for attempt in range(3):
        try:
            r = requests.post(
                "https://api.anthropic.com/v1/messages",
                headers={
                    "x-api-key": key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                json={
                    "model": model,
                    "max_tokens": 4096,
                    "temperature": 0.3,
                    "system": system,
                    "messages": [{"role": "user", "content": prompt}],
                },
                timeout=120,
            )
            if r.status_code == 200:
                txt = r.json()["content"][0]["text"]
                return _parse_json_reply(txt)
            if r.status_code in (429, 529):
                time.sleep(8 * (attempt + 1))
                continue
            log(f"anthropic {model} -> HTTP {r.status_code}: {r.text[:150]}")
            break
        except Exception as e:
            log("anthropic error:", str(e)[:150])
            time.sleep(2)
    return None


def _call_openai_compat(url, key, model, system, prompt, label):
    import requests
    for attempt in range(3):
        try:
            r = requests.post(
                url,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                json={
                    "model": model,
                    "temperature": 0.3,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                },
                timeout=120,
            )
            if r.status_code == 200:
                return _parse_json_reply(r.json()["choices"][0]["message"]["content"])
            if r.status_code == 429:
                time.sleep(8 * (attempt + 1))
                continue
            log(f"{label} {model} -> HTTP {r.status_code}: {r.text[:150]}")
            break
        except Exception as e:
            log(f"{label} error:", str(e)[:150])
            time.sleep(2)
    return None


def _call_cohere(system, prompt):
    import requests
    key = os.getenv("COHERE_API_KEY")
    if not key:
        return None
    models = [os.getenv("COHERE_MODEL")] if os.getenv("COHERE_MODEL") else [
        "command-a-03-2025", "command-r-plus-08-2024", "command-r-08-2024"
    ]
    for m in models:
        for attempt in range(3):
            try:
                r = requests.post(
                    "https://api.cohere.com/v2/chat",
                    headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
                    json={
                        "model": m,
                        "temperature": 0.3,
                        "response_format": {"type": "json_object"},
                        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
                    },
                    timeout=120,
                )
                if r.status_code == 200:
                    return _parse_json_reply(r.json()["message"]["content"][0]["text"])
                if r.status_code == 429:
                    time.sleep(10 * (attempt + 1))
                    continue
                log(f"cohere {m} -> HTTP {r.status_code}: {r.text[:150]}")
                break
            except Exception as e:
                log("cohere error:", str(e)[:150])
                time.sleep(3)
    return None


def llm_json(system, prompt):
    """Try available LLM providers in priority order: Gemini -> Anthropic -> OpenAI -> Groq -> Cohere."""
    if os.getenv("GEMINI_API_KEY"):
        res = _call_gemini(system, prompt)
        if res is not None:
            return res
    if os.getenv("ANTHROPIC_API_KEY"):
        res = _call_anthropic(system, prompt)
        if res is not None:
            return res
    if os.getenv("OPENAI_API_KEY"):
        res = _call_openai_compat(
            os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1/chat/completions"),
            os.environ["OPENAI_API_KEY"],
            os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            system,
            prompt,
            "openai",
        )
        if res is not None:
            return res
    if os.getenv("GROQ_API_KEY"):
        res = _call_openai_compat(
            "https://api.groq.com/openai/v1/chat/completions",
            os.environ["GROQ_API_KEY"],
            os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile"),
            system,
            prompt,
            "groq",
        )
        if res is not None:
            return res
    if os.getenv("COHERE_API_KEY"):
        return _call_cohere(system, prompt)
    return None


def transcript_features(text, words, dur):
    """Extract inexpensive editorial cues that complement acoustic hype scoring."""
    t = (text or "").lower()
    toks = re.findall(r"[a-z0-9']+", t)
    n = max(1, len(toks))
    density = len(words or []) / max(float(dur), 1.0)
    density_score = max(0.0, 1.0 - abs(density - 2.6) / 3.4)
    early = sum(1 for w in (words or []) if float(w.get("s", 99)) <= 2.2)
    opening = min(1.0, early / 5.0)
    reaction_terms = ("no way", "what", "bro", "oh my god", "holy", "insane", "crazy", "wait", "let's go", "lets go", "clip it")
    emotion_terms = ("hate", "love", "terrified", "scared", "angry", "furious", "embarrassing", "unbelievable", "impossible", "finally", "never")
    story_terms = ("then", "because", "until", "suddenly", "turns out", "the moment", "I thought", "and that's")
    reaction = min(1.0, sum(t.count(k) for k in reaction_terms) / 2.0)
    emotion = min(1.0, sum(t.count(k) for k in emotion_terms) / 2.0)
    story = min(1.0, sum(t.count(k) for k in story_terms) / 2.0)
    punctuation = min(1.0, (t.count("!") + 0.7 * t.count("?")) / 3.0)
    laughter = 1.0 if re.search(r"\b(laugh|laughing|lmao|lol|haha|hahaha)\b", t) else 0.0
    filler = sum(1 for w in (words or []) if re.fullmatch(r"(?i)(uh+|um+|erm+|hmm+)[,.!?]*", str(w.get("w", ""))))
    filler_ratio = min(1.0, filler / max(len(words or []), 1) * 8.0)
    content = min(1.0, len(set(toks)) / max(8.0, n * 0.72))
    return {
        "opening": opening, "density": density_score, "reaction": reaction,
        "emotion": emotion, "story": story, "punctuation": punctuation,
        "laughter": laughter, "content": content, "filler_penalty": filler_ratio,
    }


def rank_candidates(cands, cfg):
    """Score candidates with acoustic evidence, transcript structure, and optional LLM review."""
    llm = None
    texts = [c for c in cands if len(c["text"].split()) >= 4]
    has_key = any(os.getenv(k) for k in ("GEMINI_API_KEY", "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GROQ_API_KEY", "COHERE_API_KEY"))
    if texts and has_key:
        items = [
            {
                "id": i,
                "dur": round(c.get("dur", 30), 1),
                "audio_visual_energy": round(c["sig"] * 10, 1),
                "text": c["text"][:900],
            }
            for i, c in enumerate(cands)
        ]
        system = "You are an elite short-form video editor. Evaluate whether a moment is genuinely worth clipping. Reply with strict JSON only."
        prompt = (
            f"Niche: {NICHE_HINT[cfg.niche]}.\n"
            "Score each candidate 0-10 using the full moment, not just loudness: opening hook, context, escalation, payoff, quotability, emotional clarity, and whether it makes sense without the rest of the stream. "
            "Do not reward screaming/noise without an understandable moment. Penalize missing context, long setup, repeated ideas, dead air, and clips that end before the payoff. "
            "Return a concise 3-6 word hook, a natural title, a one-sentence post caption, 4 relevant hashtags, one category, 3-5 exact transcript highlight words, and one-sentence rationale. "
            'Return ONLY: {"items":[{"id":0,"score":8.1,"hook":"...","title":"...","caption_post":"...","tags":["#a","#b","#c","#d"],"category":"funny","highlight_words":["word1","word2"],"why":"..."}]}\n'
            f"Candidates: {json.dumps(items, ensure_ascii=False)}"
        )
        data = llm_json(system, prompt)
        if data and isinstance(data.get("items"), list):
            llm = {int(x["id"]): x for x in data["items"] if "id" in x}

    w = NICHE_SIGNAL_WEIGHT.get(cfg.niche, 0.40)
    for i, c in enumerate(cands):
        x = (llm or {}).get(i)
        words = c.get("words") or []
        sr_burst = speech_rate_burst(words, c.get("dur", 30))
        feat = transcript_features(c.get("text", ""), words, c.get("dur", 30))
        transcript_score = (
            0.20 * feat["opening"] + 0.16 * feat["density"] + 0.16 * feat["reaction"]
            + 0.12 * feat["emotion"] + 0.10 * feat["story"] + 0.08 * feat["punctuation"]
            + 0.06 * feat["laughter"] + 0.12 * feat["content"]
        ) * (1.0 - 0.35 * feat["filler_penalty"])
        transcript_score = min(1.0, max(0.0, transcript_score))

        if x:
            model_score = min(10.0, max(0.0, float(x.get("score", 0)))) / 10.0
            c["final"] = 0.52 * c["sig"] + 0.30 * model_score + 0.18 * transcript_score
            c["hook"] = str(x.get("hook") or "").strip() or fallback_hook(c["text"], cfg.niche, i)
            c["title"] = str(x.get("title") or "").strip()
            c["tags"] = " ".join(x.get("tags") or [])
            c["caption_post"] = str(x.get("caption_post") or "").strip()
            c["category"] = str(x.get("category") or "")
            c["highlight_words"] = [str(hw) for hw in (x.get("highlight_words") or [])]
            c["why"] = str(x.get("why") or "").strip()
            c["llm_score"] = round(model_score, 3)
        else:
            # The local ranker remains fully functional without any paid API.
            kw = keyword_score(c["text"])
            c["final"] = 0.48 * c["sig"] + 0.22 * transcript_score + 0.18 * kw + 0.12 * min(1.0, sr_burst)
            c["hook"] = fallback_hook(c["text"], cfg.niche, i)
            c["title"], c["tags"], c["caption_post"], c["category"], c["why"] = "", "", "", "", ""
            c["highlight_words"] = []
            c["llm_score"] = None

        # Avoid making near-silent clips look good just because the transcript is vivid.
        if c["sig"] < 0.10:
            c["final"] *= 0.78
        if words and words[0]["s"] <= 1.4:
            c["final"] += 0.025
        if cfg.niche in ("podcast", "irl", "just_chatting") and len(words) < 8:
            c["final"] *= 0.65

        c["score_breakdown"] = {
            "event_signal": round(float(c["sig"]), 3),
            "transcript": round(float(transcript_score), 3),
            "speech_burst": round(float(sr_burst), 3),
            "llm": c["llm_score"],
        }
        nw = len(words)
        hook_sc = min(99, int(round(48 + 28 * feat["opening"] + 23 * feat["reaction"])))
        flow_sc = min(99, int(round(42 + 35 * feat["density"] + 22 * feat["story"])))
        energy_sc = min(99, int(round(36 + 62 * min(1.0, c["sig"]))))
        c["virality_score"] = min(99, max(1, int(round(c["final"] * 99))))
        c["hook_score"] = hook_sc
        c["flow_score"] = flow_sc
        c["energy_score"] = energy_sc
    return cands
