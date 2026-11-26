"""
webhook_receiver.py: reference receiver for the XAU/USD Trend-Breakout Risk Engine.

    TradingView alert ──HTTPS POST (JSON)──▶ /tv-webhook ──▶ checks ──▶ broker / log
    Your news pipeline ──POST score──────────▶ /sentiment  ──▶ cached gold sentiment

Pine scripts can't fetch news or accept incoming data, so the live
news-sentiment filter sits here, between the alert and the order.

Rules enforced
  1. Reject requests without the shared token, and ignore duplicates.
  2. Reject ENTRY signals that arrive later than `valid_for_sec`.
  3. Entries only: block during news blackouts, and veto when cached gold
     sentiment opposes the trade (or is missing/stale, if configured).
  4. Never block exits or stop moves. Risk-reducing instructions always pass.
  5. Answer fast. TradingView cancels requests after 3 seconds, so sentiment is
     read from a cache and broker calls run on a background worker.

This is a skeleton: `execute()` only logs. Wire it to your broker's API and
send the stop-loss and target as bracket orders attached to the entry.

Run locally:
    pip install flask
    TBR_TOKEN=your-token python webhook_receiver.py
In production, serve it behind HTTPS on port 443 (TradingView only posts to
ports 80 and 443) and allowlist the sender IPs TradingView publishes.
"""
from __future__ import annotations

import hmac
import logging
import math
import os
import queue
import threading
import time
from dataclasses import dataclass

from flask import Flask, jsonify, request

TOKEN = os.environ.get("TBR_TOKEN", "change-me")
SENTIMENT_VETO = float(os.environ.get("TBR_SENTIMENT_VETO", "0.3"))
SENTIMENT_MAX_AGE_SEC = int(os.environ.get("TBR_SENTIMENT_MAX_AGE_SEC", "1800"))
BLOCK_IF_NO_SENTIMENT = os.environ.get("TBR_BLOCK_IF_NO_SENTIMENT", "1") == "1"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("tbr")

app = Flask(__name__)
jobs: "queue.Queue[dict]" = queue.Queue()

_seen: dict[str, float] = {}
_seen_lock = threading.Lock()


# ── Sentiment cache ──────────────────────────────────────────────────────────
@dataclass(frozen=True)
class Sentiment:
    score: float    # -1 bearish … +1 bullish, for gold
    updated: float  # unix seconds
    source: str


_sentiment: Sentiment | None = None
_sent_lock = threading.Lock()


def set_sentiment(score: float, source: str = "unknown", updated: float | None = None) -> Sentiment:
    """Store the latest gold sentiment score, clamped to [-1, 1].

    Feed this from your news pipeline, e.g. a job that scores fresh gold and
    USD headlines (FinBERT, an LLM, a vendor feed) and averages the last hour.
    """
    global _sentiment
    s = Sentiment(max(-1.0, min(1.0, float(score))), updated or time.time(), source)
    with _sent_lock:
        _sentiment = s
    return s


def get_sentiment() -> Sentiment | None:
    with _sent_lock:
        return _sentiment


def in_news_blackout(now: float) -> bool:
    """True inside a blackout window around high-impact USD events
    (CPI, NFP, FOMC). Replace with a lookup against your economic calendar."""
    return False


# ── Entry gate ───────────────────────────────────────────────────────────────
def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def entry_veto(msg: dict, now: float) -> str | None:
    """Return a reason string if this entry must be blocked, else None."""
    side, price, stop, lots = msg.get("side"), msg.get("price"), msg.get("stop"), msg.get("lots")
    if side not in ("long", "short"):
        return "bad_side"
    if not (_num(price) and _num(stop) and _num(lots)) or lots <= 0:
        return "bad_order_fields"
    if (side == "long" and stop >= price) or (side == "short" and stop <= price):
        return "stop_on_wrong_side"

    bar_close = msg.get("bar_close_ms")
    valid_for = msg.get("valid_for_sec", 90)
    if not _num(bar_close) or not _num(valid_for):
        return "missing_timing"
    if now - bar_close / 1000.0 > valid_for:
        return "stale_signal"

    if in_news_blackout(now):
        return "news_blackout"

    if msg.get("confirm_sentiment") is True:
        s = get_sentiment()
        if s is None or now - s.updated > SENTIMENT_MAX_AGE_SEC:
            if BLOCK_IF_NO_SENTIMENT:
                return "sentiment_unavailable"
        elif side == "long" and s.score < -SENTIMENT_VETO:
            return "sentiment_veto"
        elif side == "short" and s.score > SENTIMENT_VETO:
            return "sentiment_veto"
    return None


# ── Execution (replace with your broker) ─────────────────────────────────────
def execute(msg: dict) -> None:
    """Suggested mapping. Make every handler idempotent.

    entry  / buy|sell       market order + attached stop-loss and TP2 (bracket);
                            optionally a separate limit for `tp1_lots` at `tp1`
    tp1    / partial_close  close `tp1_lots` (skip if your TP1 limit already filled)
    move_stop / modify      amend the stop; if it would sit beyond market, close at market
    exit   / close          flatten what is left (no-op if the broker already closed it)
    """
    log.info(
        "EXECUTE %-9s %-13s %-5s lots=%s price=%s stop=%s tp2=%s",
        msg.get("event"), msg.get("action"), msg.get("side"),
        msg.get("lots"), msg.get("price"), msg.get("stop"), msg.get("tp2"),
    )


def _worker() -> None:
    while True:
        msg = jobs.get()
        try:
            execute(msg)
        except Exception:  # keep the worker alive; alert yourself here
            log.exception("execution failed for %s", msg)
        finally:
            jobs.task_done()


threading.Thread(target=_worker, daemon=True, name="executor").start()


# ── HTTP endpoints ───────────────────────────────────────────────────────────
def _authorized(data: dict) -> bool:
    return hmac.compare_digest(str(data.get("token", "")), TOKEN)


def _is_duplicate(msg: dict, now: float) -> bool:
    key = "|".join(str(msg.get(k)) for k in ("strategy_id", "event", "side", "bar_close_ms"))
    with _seen_lock:
        for k, t in list(_seen.items()):
            if now - t > 86_400:
                del _seen[k]
        if key in _seen:
            return True
        _seen[key] = now
    return False


@app.post("/tv-webhook")
def tv_webhook():
    msg = request.get_json(force=True, silent=True)
    if not isinstance(msg, dict):
        return jsonify(ok=False, error="bad_json"), 400
    if not _authorized(msg):
        return jsonify(ok=False, error="unauthorized"), 401
    msg.pop("token", None)

    now = time.time()
    if _is_duplicate(msg, now):
        return jsonify(ok=True, duplicate=True), 200

    event = msg.get("event")
    if event == "blocked":
        log.info("signal blocked in chart (%s): %s", msg.get("reason"), msg.get("side"))
        return jsonify(ok=True, accepted=False, reason="logged_only"), 200

    if event == "entry":
        reason = entry_veto(msg, now)
        if reason:
            log.warning("ENTRY REJECTED (%s): %s", reason, msg)
            # 200 so TradingView doesn't resend a signal we deliberately refused.
            return jsonify(ok=True, accepted=False, reason=reason), 200

    if event not in ("entry", "tp1", "move_stop", "exit"):
        return jsonify(ok=False, error="unknown_event"), 400

    jobs.put(msg)  # exits and stop moves always pass
    return jsonify(ok=True, accepted=True), 200


@app.post("/sentiment")
def sentiment():
    """Your news pipeline posts {"token": ..., "score": -1..1, "source": "..."}."""
    data = request.get_json(force=True, silent=True)
    if not isinstance(data, dict):
        return jsonify(ok=False, error="bad_json"), 400
    if not _authorized(data):
        return jsonify(ok=False, error="unauthorized"), 401
    score = data.get("score")
    if not _num(score):
        return jsonify(ok=False, error="score must be a finite number"), 400
    s = set_sentiment(score, str(data.get("source", "unknown")))
    return jsonify(ok=True, score=s.score, updated=s.updated), 200


@app.get("/health")
def health():
    s = get_sentiment()
    return jsonify(ok=True, sentiment=None if s is None else s.score,
                   sentiment_age_sec=None if s is None else round(time.time() - s.updated)), 200


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "8000")))
