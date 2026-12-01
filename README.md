# llm-gateway

[![CI](https://github.com/R2Vve2/llm-gateway/actions/workflows/ci.yml/badge.svg)](https://github.com/R2Vve2/llm-gateway/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue) ![FastAPI](https://img.shields.io/badge/FastAPI-009688) ![License](https://img.shields.io/badge/license-MIT-green)

**One OpenAI-compatible endpoint in front of Claude, local models and anything else, with the production features every LLM app ends up needing: caching (exact + semantic), fallback chains, retries, circuit breakers, per-key rate limits and budgets, PII redaction, cost tracking and Prometheus metrics.**

Point any OpenAI SDK, LangChain, or `curl` at it and change models in a YAML file instead of in code.

```mermaid
flowchart LR
  C[Your apps<br/>OpenAI SDK / curl] --> G
  subgraph G[llm-gateway]
    direction LR
    A[auth + rate limit + budget] --> P[PII redaction] --> X[exact cache] --> S[semantic cache] --> R[router]
    R --> B1[circuit breaker + retries] --> U1[Claude]
    R --> B2[circuit breaker + retries] --> U2[Ollama / vLLM]
  end
  G --> M[/metrics + /stats + SQLite usage log/]
```

## What it looks like

Real run (from `tests`-style setup: the primary upstream is down, the backup works, PII redaction and both caches on):

```text
request 1  200  cache=miss      upstream=mock-backup  attempts=3   "...My email is [EMAIL]"
request 2  200  cache=exact     upstream=cache        attempts=0   (identical question)
request 3  200  cache=semantic  upstream=cache        attempts=0   ("what's the refund policy? ..." paraphrase)

GET /health   {"breakers": {"mock-primary": "open", "mock-backup": "closed"}}

GET /metrics
gateway_cache_hits_total{type="exact"} 1
gateway_cache_hits_total{type="semantic"} 1
gateway_pii_redacted_total{type="EMAIL"} 3
gateway_requests_total{model="demo",status="200"} 3
gateway_upstream_errors_total{upstream="mock-primary"} 2
```

Request 1 tried the primary twice (one retry with jittered backoff), opened its circuit, fell back to the backup, and the email address never left the gateway.

## Quickstart

```bash
pip install -e ".[dev]"
cp gateway.example.yaml gateway.yaml        # edit models, keys, budgets
GATEWAY_CONFIG=gateway.yaml uvicorn llmgateway.app:create_app --factory --port 8040
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:8040/v1", api_key="sk-gw-team-alpha")
client.chat.completions.create(model="smart", messages=[{"role": "user", "content": "Hello"}])
```

`model` is an **alias** from your config. `smart` can mean "Claude Opus 5.5, and if it is down, the local Qwen model", and you can change that without redeploying any client. The `demo` alias works with no API keys and no network.

Docker: `docker build -t llm-gateway . && docker run -p 8040:8040 -e ANTHROPIC_API_KEY=... llm-gateway`

## Features in detail

| Feature | How |
|---|---|
| OpenAI-compatible API | `POST /v1/chat/completions` (incl. `stream: true` as SSE chunks), `GET /v1/models` |
| Claude support | Official Anthropic SDK; system messages hoisted, consecutive turns merged, `stop_reason` mapped (`refusal` → `content_filter`) |
| Local / other models | Any OpenAI-compatible server: Ollama, vLLM, LM Studio, llama.cpp |
| Fallback chains | Each alias lists upstreams in priority order |
| Retries | Exponential backoff with full jitter, only for retryable errors (5xx, 429, timeouts) |
| Circuit breaker | closed → open after N consecutive failures → half-open after cooldown; open upstreams are skipped instantly |
| Exact cache | LRU + TTL keyed on alias + messages + max_tokens |
| Semantic cache | Embeds the last user message; reuses an answer above a cosine threshold **only with the same alias, system prompt and earlier turns** |
| Rate limiting | Token bucket per API key, `429` with `Retry-After` |
| Budgets | Per-key USD budget from the usage log, `402` when exhausted |
| PII redaction | Emails, phone numbers, card numbers and IBANs masked before leaving your network |
| Observability | Prometheus `/metrics` (requests, cache hits, errors, tokens, cost, latency histogram), `/stats` per key, SQLite usage log |

Caching only applies when `temperature` is unset or 0 (sampling requests expect varied answers), and clients can opt out per request with `Cache-Control: no-cache`.

## Tests

`pytest -q`: 13 tests with mock upstreams, covering the OpenAI response shape and auth, retry then fallback then circuit opening (the broken upstream is not called again), recovery from a transient failure, 502 with the attempt log when everything is down, exact and semantic cache hits and misses, semantic cache isolation by system prompt, rate limiting and budgets, PII never reaching the upstream, SSE stream reassembly, Prometheus output, the OpenAI→Anthropic message translation, and the token bucket / breaker / backoff primitives with a fake clock.

Not covered by tests: live calls to Claude or Ollama (no keys on the build machine).

## Limitations

- Streaming is buffered: the full upstream reply is fetched (needed for caching, redaction and accounting), then streamed to the client.
- The default semantic embedder is lexical (hashing). Plug in a sentence-embedding model for true paraphrase matching, and tune `threshold` on your traffic: too low and users get answers to a different question.
- State (caches, buckets, breakers) is per process; use Redis for multiple replicas.

## License

MIT
