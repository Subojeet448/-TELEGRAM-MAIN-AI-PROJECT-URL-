"""
main.py – Smart AI Engine (All-in-One)
AI khud decide karta hai kab search karna hai
Flask | OpenRouter | Perplexity + DuckDuckGo | Cache | Rate Limit
Developer: @ab_devs
"""

import os, time, logging, threading, json
from collections import defaultdict
from datetime import datetime
from flask import Flask, request, jsonify
import requests

# ═══════════════════════════════════════════════════════════
# CONFIG
# ═══════════════════════════════════════════════════════════

OPENROUTER_KEYS = [
    os.getenv("OPENROUTER_KEY_1", ""),
    os.getenv("OPENROUTER_KEY_2", ""),
    os.getenv("OPENROUTER_KEY_3", ""),
]
OPENROUTER_KEYS = [k for k in OPENROUTER_KEYS if k.strip()]
OPENROUTER_URL  = "https://openrouter.ai/api/v1/chat/completions"

PRIMARY_MODELS = [
    "mistralai/mistral-7b-instruct:free",
    "qwen/qwen-2.5-72b-instruct:free",
    "deepseek/deepseek-chat-v3-0324:free",
    "nousresearch/hermes-3-llama-3.1-405b:free",
]

PPLX_API_KEY = os.getenv("PPLX_API_KEY", "")
PPLX_API_URL = "https://api.perplexity.ai/chat/completions"
PPLX_MODEL   = "sonar-small-online"

AI_TIMEOUT        = 30
SEARCH_TIMEOUT    = 10
KEY_COOLDOWN      = 300
MODEL_COOLDOWN    = 120
RATE_LIMIT_COUNT  = 10
RATE_LIMIT_WINDOW = 10
CACHE_TTL         = 300
MAX_CACHE         = 500

PORT  = int(os.getenv("PORT", 5000))
DEBUG = os.getenv("DEBUG", "false").lower() == "true"

# ═══════════════════════════════════════════════════════════
# PROMPTS
# ═══════════════════════════════════════════════════════════

# Step 1: AI decide karta hai — search chahiye ya nahi
INTENT_PROMPT = """You are an intent detector. Decide if the user needs a live web search.

Reply ONLY with JSON — no explanation, no extra text:

{"action": "search", "query": "<optimized search query>"}
OR
{"action": "chat"}

Use "search" when:
- Question is about current news, prices, scores, weather
- Mentions recent events, latest updates, today/now/this week
- You don't have reliable or up-to-date knowledge about it
- Specific person, product, event you are unsure about
- Anything that could have changed recently

Use "chat" when:
- General knowledge you can answer confidently
- Coding, math, language, or logic question
- Casual conversation or opinion

Reply ONLY with the JSON. Nothing else."""

# Step 2: AI clean answer deta hai
ANSWER_PROMPT = """You are a helpful, fast, and concise AI assistant.

Rules:
- Answer clearly and directly. No fluff.
- If search results are provided, use them for accurate up-to-date answers.
- Summarize search results in clean, readable language.
- Never show raw links, JSON, or metadata to the user.
- Keep response short and to the point.
- Respond in the same language the user writes in.
- If search results are used, your answer reflects live web data."""

# ═══════════════════════════════════════════════════════════
# LOGGING
# ═══════════════════════════════════════════════════════════

os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("logs/app.log"),
    ],
)
logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════
# CACHE
# ═══════════════════════════════════════════════════════════

_CACHE: dict = {}

def _cache_key(text: str) -> str:
    return str(hash(text.strip().lower()))

def cache_get(text: str):
    k     = _cache_key(text)
    entry = _CACHE.get(k)
    if entry and time.time() < entry["expires"]:
        return entry["response"]
    if k in _CACHE:
        del _CACHE[k]
    return None

def cache_set(text: str, response: str):
    k = _cache_key(text)
    if len(_CACHE) >= MAX_CACHE:
        oldest = next(iter(_CACHE))
        del _CACHE[oldest]
    _CACHE[k] = {
        "response": response,
        "expires":  time.time() + CACHE_TTL,
    }

def cache_cleanup():
    now     = time.time()
    expired = [k for k, v in list(_CACHE.items()) if now >= v["expires"]]
    for k in expired:
        del _CACHE[k]

def cache_size() -> int:
    return len(_CACHE)

# ═══════════════════════════════════════════════════════════
# OPENROUTER — Key + Model Failover
# ═══════════════════════════════════════════════════════════

_key_cooldown:   dict = {}
_model_cooldown: dict = {}

def _available_keys() -> list:
    now = time.time()
    return [(i, k) for i, k in enumerate(OPENROUTER_KEYS)
            if now >= _key_cooldown.get(i, 0)]

def _available_models() -> list:
    now = time.time()
    return [m for m in PRIMARY_MODELS
            if now >= _model_cooldown.get(m, 0)]

def key_statuses() -> dict:
    now = time.time()
    return {
        f"key_{i}": "active" if now >= _key_cooldown.get(i, 0) else "cooling"
        for i in range(len(OPENROUTER_KEYS))
    }

def model_statuses() -> dict:
    now = time.time()
    return {
        m: "active" if now >= _model_cooldown.get(m, 0) else "cooling"
        for m in PRIMARY_MODELS
    }

def _openrouter_call(
    messages: list,
    key_index: int,
    api_key: str,
    model: str,
    max_tokens: int = 512,
    temperature: float = 0.7,
) -> str:
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
        "HTTP-Referer":  "https://github.com/ab_devs",
        "X-Title":       "AI Engine",
        "User-Agent":    "Mozilla/5.0",
    }
    payload = {
        "model":       model,
        "messages":    messages,
        "max_tokens":  max_tokens,
        "temperature": temperature,
    }
    resp = requests.post(
        OPENROUTER_URL, json=payload,
        headers=headers, timeout=AI_TIMEOUT,
    )
    if resp.status_code == 429:
        _key_cooldown[key_index] = time.time() + KEY_COOLDOWN
        raise Exception(f"Key {key_index} rate limited (429)")
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"].strip()

def call_ai(messages: list, max_tokens: int = 512, temperature: float = 0.7) -> str:
    """OpenRouter call with full key+model failover."""
    keys   = _available_keys()
    models = _available_models()

    if not keys:
        raise Exception("All OpenRouter keys on cooldown")
    if not models:
        raise Exception("All models on cooldown")

    last_err = None
    for key_index, api_key in keys:
        for model in models:
            try:
                reply = _openrouter_call(
                    messages, key_index, api_key, model, max_tokens, temperature
                )
                logger.info(f"AI OK — key_{key_index} model={model}")
                return reply
            except Exception as e:
                last_err = e
                logger.warning(f"AI fail — key_{key_index} model={model}: {e}")
                if "429" not in str(e):
                    _model_cooldown[model] = time.time() + MODEL_COOLDOWN

    raise Exception(f"All AI attempts failed: {last_err}")

# ═══════════════════════════════════════════════════════════
# SEARCH — Perplexity (primary) → DuckDuckGo (fallback)
# ═══════════════════════════════════════════════════════════

def _clean_sources(raw: list) -> list:
    return [{
        "title":   item.get("title", ""),
        "snippet": item.get("body") or item.get("snippet") or item.get("description", ""),
        "link":    item.get("href") or item.get("link") or item.get("url", ""),
    } for item in raw]

def search_pplx(query: str) -> dict | None:
    if not PPLX_API_KEY:
        logger.warning("PPLX_API_KEY missing — skipping Perplexity")
        return None
    try:
        headers = {
            "Authorization": f"Bearer {PPLX_API_KEY}",
            "Content-Type":  "application/json",
            "User-Agent":    "Mozilla/5.0",
        }
        payload = {
            "model": PPLX_MODEL,
            "messages": [
                {"role": "system", "content": "Be precise and concise."},
                {"role": "user",   "content": query},
            ],
        }
        resp = requests.post(
            PPLX_API_URL, json=payload,
            headers=headers, timeout=SEARCH_TIMEOUT,
        )
        resp.raise_for_status()
        answer = (
            resp.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
        )
        if answer:
            logger.info("Search: Perplexity OK")
            return {"answer": answer, "sources": [], "engine": "perplexity"}
        return None
    except Exception as e:
        logger.warning(f"Perplexity failed: {e}")
        return None

def search_duckduckgo(query: str) -> dict | None:
    try:
        from duckduckgo_search import DDGS
        raw = DDGS().text(query, max_results=4)
        if not raw:
            return None
        logger.info("Search: DuckDuckGo OK")
        return {
            "answer":  "",
            "sources": _clean_sources(raw),
            "engine":  "duckduckgo",
        }
    except Exception as e:
        logger.warning(f"DuckDuckGo failed: {e}")
        return None

def do_search(query: str) -> dict | None:
    """Perplexity first → DuckDuckGo fallback."""
    result = search_pplx(query)
    if result and result.get("answer"):
        return result
    logger.info("Search: Falling back to DuckDuckGo")
    return search_duckduckgo(query)

def build_search_context(result: dict) -> str:
    """Search result ko clean AI context mein convert karo."""
    parts = []
    if result.get("answer"):
        parts.append(f"Live Answer: {result['answer']}")
    for s in result.get("sources", []):
        if s.get("snippet"):
            snippet = s["snippet"][:300]
            title   = s.get("title", "Source")
            parts.append(f"- {title}: {snippet}")
    return "\n".join(parts)

# ═══════════════════════════════════════════════════════════
# CORE PIPELINE
# AI decides → search if needed → clean final answer
# ═══════════════════════════════════════════════════════════

def process_query(prompt: str) -> dict:
    """
    3-step pipeline:
    1. AI decides: search or chat?
    2. If search → Perplexity/DDG se live data
    3. AI gives clean final answer
    """

    # ── Step 1: AI decides intent ──────────────────────────
    search_used   = False
    search_engine = None
    search_query  = None
    action        = "chat"

    try:
        intent_raw = call_ai(
            messages=[
                {"role": "system", "content": INTENT_PROMPT},
                {"role": "user",   "content": prompt},
            ],
            max_tokens=80,
            temperature=0.1,  # low temp for consistent JSON
        )
        # Clean possible markdown fences
        clean = intent_raw.strip()
        if "```" in clean:
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        intent_data  = json.loads(clean.strip())
        action       = intent_data.get("action", "chat")
        search_query = intent_data.get("query", prompt)
        logger.info(f"Intent → action={action} query={search_query}")
    except Exception as e:
        logger.warning(f"Intent detection failed: {e} — using chat")
        action       = "chat"
        search_query = prompt

    # ── Step 2: Search ─────────────────────────────────────
    search_context = ""

    if action == "search":
        result = do_search(search_query)
        if result:
            search_used    = True
            search_engine  = result.get("engine", "unknown")
            search_context = build_search_context(result)
            logger.info(f"Search complete via {search_engine}")
        else:
            logger.warning("Search returned nothing — using AI knowledge")

    # ── Step 3: Final answer ───────────────────────────────
    if search_context:
        user_content = (
            f"Live Search Results:\n{search_context}\n\n"
            f"User Question: {prompt}\n\n"
            f"Answer based on the search results above."
        )
    else:
        user_content = prompt

    reply = call_ai(
        messages=[
            {"role": "system", "content": ANSWER_PROMPT},
            {"role": "user",   "content": user_content},
        ],
        max_tokens=512,
        temperature=0.7,
    )

    return {
        "reply":         reply,
        "search_used":   search_used,
        "search_engine": search_engine,
        "search_query":  search_query if search_used else None,
        "intent":        action,
    }

# ═══════════════════════════════════════════════════════════
# FLASK APP
# ═══════════════════════════════════════════════════════════

app = Flask(__name__)
app.config["JSON_SORT_KEYS"] = False

# ── Metrics ───────────────────────────────────────────────
_metrics = {
    "total": 0, "ok": 0, "fail": 0,
    "searches": 0, "start": datetime.now(),
}
_m_lock = threading.Lock()

def _update(ok=True, search=False):
    with _m_lock:
        _metrics["total"] += 1
        _metrics["ok" if ok else "fail"] += 1
        if search:
            _metrics["searches"] += 1

# ── Rate Limiter ──────────────────────────────────────────
_rate   = defaultdict(list)
_r_lock = threading.Lock()

def _is_rate_limited(ip: str) -> bool:
    now = time.time()
    with _r_lock:
        hits = [t for t in _rate[ip] if now - t < RATE_LIMIT_WINDOW]
        _rate[ip] = hits
        if len(hits) >= RATE_LIMIT_COUNT:
            return True
        _rate[ip].append(now)
    return False

# ── Background Cleaner ────────────────────────────────────
def _cleaner():
    while True:
        time.sleep(600)
        cache_cleanup()
        logger.info(f"Cache cleaned. Size: {cache_size()}")

threading.Thread(target=_cleaner, daemon=True).start()

# ═══════════════════════════════════════════════════════════
# ROUTES
# ═══════════════════════════════════════════════════════════

@app.route("/", methods=["GET"])
def home():
    return jsonify({
        "service": "Smart AI Engine v2",
        "endpoints": {
            "POST /chat":   "{ prompt } — AI auto-decides search or chat",
            "GET  /health": "health check",
            "GET  /status": "models & keys status",
        },
        "how_it_works": [
            "1. AI reads your question",
            "2. AI decides: need live search or not?",
            "3. If search → Perplexity first, DuckDuckGo fallback",
            "4. AI gives clean final answer",
        ],
        "status":    "running",
        "developer": "@ab_devs",
    })


@app.route("/chat", methods=["POST"])
def chat():
    ip = request.remote_addr or "unknown"

    if _is_rate_limited(ip):
        return jsonify({
            "error":  "Too many requests. Try after a few seconds.",
            "status": "rate_limited",
        }), 429

    data   = request.get_json(silent=True) or {}
    prompt = (data.get("prompt") or data.get("message") or "").strip()

    if not prompt:
        return jsonify({"error": "prompt is required", "status": "error"}), 400

    t0 = time.time()

    # Cache check
    cached = cache_get(prompt)
    if cached:
        logger.info(f"Cache hit: {prompt[:50]}")
        return jsonify({
            "response": cached,
            "cached":   True,
            "status":   "success",
        })

    # Main pipeline
    try:
        result = process_query(prompt)
    except Exception as e:
        logger.error(f"Pipeline failed: {e}")
        _update(ok=False)
        return jsonify({
            "error":  "AI unavailable. Please try again.",
            "status": "error",
        }), 500

    cache_set(prompt, result["reply"])
    _update(ok=True, search=result["search_used"])

    elapsed = round(time.time() - t0, 2)
    logger.info(
        f"[{ip}] intent={result['intent']} "
        f"search={result['search_used']} "
        f"engine={result['search_engine']} "
        f"time={elapsed}s"
    )

    response = {
        "response":        result["reply"],
        "intent":          result["intent"],
        "search_used":     result["search_used"],
        "processing_time": f"{elapsed}s",
        "cached":          False,
        "status":          "success",
    }

    if result["search_used"]:
        response["search_engine"] = result["search_engine"]
        response["search_query"]  = result["search_query"]

    return jsonify(response)


@app.route("/health", methods=["GET"])
def health():
    with _m_lock:
        total  = _metrics["total"]
        ok     = _metrics["ok"]
        uptime = int((datetime.now() - _metrics["start"]).total_seconds())
        rate   = f"{round(ok/total*100,1)}%" if total else "N/A"

    return jsonify({
        "status":         "healthy",
        "uptime_seconds": uptime,
        "total_requests": total,
        "success_rate":   rate,
        "searches_done":  _metrics["searches"],
        "cache_size":     cache_size(),
    })


@app.route("/status", methods=["GET"])
def status():
    return jsonify({
        "api_keys":  key_statuses(),
        "models":    model_statuses(),
        "timestamp": datetime.now().isoformat(),
    })


@app.errorhandler(404)
def not_found(_):
    return jsonify({"error": "Not found", "status": "error"}), 404

@app.errorhandler(500)
def server_error(_):
    return jsonify({"error": "Server error", "status": "error"}), 500


# ═══════════════════════════════════════════════════════════
# RUN
# ═══════════════════════════════════════════════════════════

if __name__ == "__main__":
    print(f"\n🤖 Smart AI Engine → http://localhost:{PORT}")
    print(f"   POST /chat  — AI auto-decides search")
    print(f"   GET  /health | /status\n")
    app.run(host="0.0.0.0", port=PORT, debug=DEBUG, threaded=True)
