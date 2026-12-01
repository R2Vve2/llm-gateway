"""The gateway: an OpenAI-compatible endpoint in front of many model providers.

Request path:  auth -> rate limit -> (PII redaction) -> exact cache -> semantic cache
               -> route alias to upstreams -> [circuit breaker -> retries w/ backoff] -> fallback
               -> cost accounting -> usage log + Prometheus metrics
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from collections import defaultdict
from pathlib import Path

import yaml
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from pydantic import BaseModel

from .cache import ExactCache, SemanticCache, redact
from .resilience import CircuitBreaker, TokenBucket, backoff_delays
from .upstreams import UpstreamError, build_upstream, openai_response

LATENCY_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)


class ChatRequest(BaseModel):
    model: str
    messages: list[dict]
    max_tokens: int | None = None
    temperature: float | None = None
    stream: bool = False
    user: str | None = None


class Metrics:
    """Minimal Prometheus exposition without a client library."""

    def __init__(self):
        self.counters: dict[tuple, float] = defaultdict(float)
        self.hist: dict[str, list[int]] = defaultdict(lambda: [0] * (len(LATENCY_BUCKETS) + 1))
        self.hist_sum: dict[str, float] = defaultdict(float)
        self.lock = threading.Lock()

    def inc(self, name: str, value: float = 1.0, **labels) -> None:
        with self.lock:
            self.counters[(name, tuple(sorted(labels.items())))] += value

    def observe(self, alias: str, seconds: float) -> None:
        with self.lock:
            b = self.hist[alias]
            for i, edge in enumerate(LATENCY_BUCKETS):
                if seconds <= edge:
                    b[i] += 1
            b[-1] += 1
            self.hist_sum[alias] += seconds

    def render(self) -> str:
        lines = []
        with self.lock:
            for (name, labels), v in sorted(self.counters.items()):
                lab = ",".join(f'{k}="{val}"' for k, val in labels)
                lines.append(f"gateway_{name}{{{lab}}} {v:g}")
            for alias, b in self.hist.items():
                for edge, c in zip(LATENCY_BUCKETS, b, strict=False):
                    lines.append(f'gateway_latency_seconds_bucket{{model="{alias}",le="{edge}"}} {c}')
                lines.append(f'gateway_latency_seconds_bucket{{model="{alias}",le="+Inf"}} {b[-1]}')
                lines.append(f'gateway_latency_seconds_sum{{model="{alias}"}} {self.hist_sum[alias]:.4f}')
                lines.append(f'gateway_latency_seconds_count{{model="{alias}"}} {b[-1]}')
        return "\n".join(lines) + "\n"


class Gateway:
    def __init__(self, config: dict, upstream_factory=build_upstream, sleep=time.sleep):
        self.config = config
        self.routes = {alias: [upstream_factory(spec) for spec in specs]
                       for alias, specs in config["models"].items()}
        self.pricing = config.get("pricing", {})  # upstream name -> {"input": $/MTok, "output": $/MTok}
        res = config.get("resilience", {})
        self.retries = res.get("retries", 2)
        self.breakers = {u.name: CircuitBreaker(res.get("failure_threshold", 3), res.get("cooldown_s", 30))
                         for ups in self.routes.values() for u in ups}
        self.keys = {k["key"]: k for k in config.get("keys", [])}
        self.buckets = {k: TokenBucket(v.get("rpm", 60)) for k, v in self.keys.items()}
        cache = config.get("cache", {})
        self.exact = ExactCache(ttl_s=cache.get("ttl_s", 3600)) if cache.get("exact", True) else None
        self.semantic = (SemanticCache(cache.get("threshold", 0.9), ttl_s=cache.get("ttl_s", 3600))
                         if cache.get("semantic", False) else None)
        self.redact_pii = config.get("redact_pii", False)
        self.metrics = Metrics()
        self.sleep = sleep
        self.db = sqlite3.connect(config.get("usage_db", ":memory:"), check_same_thread=False)
        self.db.execute("CREATE TABLE IF NOT EXISTS usage (ts REAL, key TEXT, alias TEXT, upstream TEXT, "
                        "status INTEGER, cache TEXT, latency REAL, prompt_tokens INT, completion_tokens INT, "
                        "cost REAL)")
        self.db_lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def authenticate(self, authorization: str | None) -> str:
        if not self.keys:
            return "anonymous"  # auth disabled when no keys are configured
        token = (authorization or "").removeprefix("Bearer ").strip()
        if token not in self.keys:
            raise HTTPException(401, "invalid API key")
        return self.keys[token].get("name", token[:8])

    def cost(self, upstream: str, usage: dict) -> float:
        p = self.pricing.get(upstream)
        if not p:
            return 0.0
        return (usage["prompt_tokens"] * p.get("input", 0) + usage["completion_tokens"] * p.get("output", 0)) / 1e6

    def spent(self, key_name: str) -> float:
        with self.db_lock:
            row = self.db.execute("SELECT COALESCE(SUM(cost), 0) FROM usage WHERE key = ?", (key_name,)).fetchone()
        return row[0]

    def log(self, **row) -> None:
        with self.db_lock:
            self.db.execute("INSERT INTO usage VALUES (?,?,?,?,?,?,?,?,?,?)",
                            (time.time(), row["key"], row["alias"], row["upstream"], row["status"], row["cache"],
                             row["latency"], row.get("prompt_tokens", 0), row.get("completion_tokens", 0),
                             row.get("cost", 0.0)))
            self.db.commit()

    # ------------------------------------------------------------------ main path
    def handle(self, req: ChatRequest, authorization: str | None, no_cache: bool = False) -> tuple[dict, dict]:
        t0 = time.perf_counter()
        key_name = self.authenticate(authorization)
        key_cfg = next((v for k, v in self.keys.items() if v.get("name", k[:8]) == key_name), {})
        token = (authorization or "").removeprefix("Bearer ").strip()
        if token in self.buckets:
            ok, wait = self.buckets[token].try_acquire()
            if not ok:
                self.metrics.inc("rate_limited_total", key=key_name)
                raise HTTPException(429, "rate limit exceeded", headers={"Retry-After": str(max(1, round(wait)))})
        if "budget_usd" in key_cfg and self.spent(key_name) >= key_cfg["budget_usd"]:
            raise HTTPException(402, "budget exhausted for this key")
        if req.model not in self.routes:
            raise HTTPException(404, f"unknown model alias {req.model!r}; available: {sorted(self.routes)}")

        messages = [dict(m) for m in req.messages]
        redactions = {}
        if self.redact_pii:
            for m in messages:
                if isinstance(m.get("content"), str):
                    m["content"], counts = redact(m["content"])
                    for k, v in counts.items():
                        redactions[k] = redactions.get(k, 0) + v
            for k, v in redactions.items():
                self.metrics.inc("pii_redacted_total", v, type=k)

        meta = {"cache": "miss", "upstream": None, "attempts": [], "redactions": redactions}
        cacheable = not no_cache and (req.temperature in (None, 0))
        if cacheable and self.exact and (hit := self.exact.get(req.model, messages, req.max_tokens)):
            meta["cache"] = "exact"
        elif cacheable and self.semantic and (sem := self.semantic.get(req.model, messages)):
            hit, sim = sem
            meta["cache"], meta["similarity"] = "semantic", round(sim, 3)
        else:
            hit = None
        if hit is not None:
            self.metrics.inc("cache_hits_total", type=meta["cache"])
            self.metrics.inc("requests_total", model=req.model, status="200")
            self.log(key=key_name, alias=req.model, upstream="cache", status=200, cache=meta["cache"],
                     latency=time.perf_counter() - t0)
            return {**hit, "id": hit["id"] + "-cached"}, meta

        last_error: UpstreamError | None = None
        for up in self.routes[req.model]:  # fallback chain, in priority order
            breaker = self.breakers[up.name]
            if not breaker.allow():
                meta["attempts"].append({"upstream": up.name, "result": "circuit_open"})
                continue
            delays = backoff_delays(self.retries)
            for attempt in range(self.retries + 1):
                try:
                    result = up.complete(messages, req.max_tokens, temperature=req.temperature)
                except UpstreamError as e:
                    last_error = e
                    breaker.record_failure()
                    meta["attempts"].append({"upstream": up.name, "result": f"error {e.status}"})
                    self.metrics.inc("upstream_errors_total", upstream=up.name)
                    if not e.retryable or attempt == self.retries or not breaker.allow():
                        break
                    self.sleep(delays[attempt])
                    continue
                breaker.record_success()
                meta["attempts"].append({"upstream": up.name, "result": "ok"})
                meta["upstream"] = up.name
                body = openai_response(req.model, result)
                cost = self.cost(up.name, body["usage"])
                latency = time.perf_counter() - t0
                self.metrics.inc("requests_total", model=req.model, status="200")
                self.metrics.inc("tokens_total", body["usage"]["total_tokens"], model=req.model)
                self.metrics.inc("cost_usd_total", cost, model=req.model)
                self.metrics.observe(req.model, latency)
                self.log(key=key_name, alias=req.model, upstream=up.name, status=200, cache="miss",
                         latency=latency, cost=cost, **{k: body["usage"][k] for k in ("prompt_tokens",
                                                                                     "completion_tokens")})
                if cacheable and self.exact:
                    self.exact.put(req.model, messages, req.max_tokens, body)
                if cacheable and self.semantic:
                    self.semantic.put(req.model, messages, body)
                return body, meta
        self.metrics.inc("requests_total", model=req.model, status="502")
        self.log(key=key_name, alias=req.model, upstream="none", status=502, cache="miss",
                 latency=time.perf_counter() - t0)
        raise HTTPException(502, {"message": "all upstreams failed", "last_error": str(last_error),
                                  "attempts": meta["attempts"]})


def sse_stream(body: dict):
    """Server-sent events in OpenAI's chunk format. The gateway buffers the upstream reply
    (needed for caching and accounting), then streams it word by word."""
    base = {"id": body["id"], "object": "chat.completion.chunk", "created": body["created"], "model": body["model"]}
    text = body["choices"][0]["message"]["content"]
    yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': {'role': 'assistant'}}]})}\n\n"
    words = text.split(" ")
    for i, w in enumerate(words):
        piece = w if i == len(words) - 1 else w + " "
        yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': {'content': piece}}]})}\n\n"
    fin = body["choices"][0]["finish_reason"]
    yield f"data: {json.dumps({**base, 'choices': [{'index': 0, 'delta': {}, 'finish_reason': fin}]})}\n\n"
    yield "data: [DONE]\n\n"


def load_config(path: str | Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def create_app(config: dict | None = None, gateway: Gateway | None = None) -> FastAPI:
    gw = gateway or Gateway(config or load_config(os.environ.get("GATEWAY_CONFIG", "gateway.yaml")))
    app = FastAPI(title="llm-gateway", description="OpenAI-compatible gateway with caching, fallback and budgets")
    app.state.gateway = gw

    @app.get("/health")
    def health():
        return {"status": "ok", "breakers": {n: b.state for n, b in gw.breakers.items()}}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": a, "object": "model", "owned_by": "gateway"} for a in gw.routes]}

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest, authorization: str | None = Header(None), cache_control: str | None = Header(None)):
        body, meta = gw.handle(req, authorization, no_cache=(cache_control or "").lower() == "no-cache")
        headers = {"x-gateway-cache": meta["cache"], "x-gateway-upstream": meta["upstream"] or "cache",
                   "x-gateway-attempts": str(len(meta["attempts"]))}
        if req.stream:
            return StreamingResponse(sse_stream(body), media_type="text/event-stream", headers=headers)
        return JSONResponse(body, headers=headers)

    @app.get("/metrics", response_class=PlainTextResponse)
    def metrics():
        return gw.metrics.render()

    @app.get("/stats")
    def stats(request: Request):
        with gw.db_lock:
            rows = gw.db.execute("SELECT key, alias, COUNT(*), SUM(cache != 'miss'), SUM(cost), AVG(latency), "
                                 "SUM(prompt_tokens + completion_tokens) FROM usage GROUP BY key, alias").fetchall()
        return [{"key": r[0], "model": r[1], "requests": r[2], "cache_hits": r[3], "cost_usd": round(r[4] or 0, 6),
                 "avg_latency_s": round(r[5] or 0, 4), "tokens": r[6] or 0} for r in rows]

    return app
