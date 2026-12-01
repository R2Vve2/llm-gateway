import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from llmgateway.app import Gateway, create_app, load_config
from llmgateway.cache import SemanticCache, redact
from llmgateway.resilience import CircuitBreaker, TokenBucket, backoff_delays
from llmgateway.upstreams import MockUpstream, to_anthropic

KEY = {"Authorization": "Bearer sk-test"}


def make(config_extra=None, upstreams=None):
    upstreams = upstreams or {"primary": MockUpstream("primary"), "backup": MockUpstream("backup")}
    config = {"models": {"chat": [{"name": "primary"}, {"name": "backup"}], "solo": [{"name": "primary"}]},
              "keys": [{"key": "sk-test", "name": "tester", "rpm": 1000}],
              "cache": {"exact": True, "semantic": True, "threshold": 0.8},
              "resilience": {"retries": 1, "failure_threshold": 2, "cooldown_s": 60},
              "pricing": {"primary": {"input": 1.0, "output": 2.0}}}
    config.update(config_extra or {})
    gw = Gateway(config, upstream_factory=lambda spec: upstreams[spec["name"]], sleep=lambda s: None)
    return TestClient(create_app(gateway=gw)), upstreams, gw


def chat(client, text, model="chat", headers=KEY, **kw):
    return client.post("/v1/chat/completions", headers=headers,
                       json={"model": model, "messages": [{"role": "user", "content": text}], **kw})


def test_openai_compatible_response_and_auth():
    client, ups, _ = make()
    r = chat(client, "hello there")
    body = r.json()
    assert r.status_code == 200 and body["object"] == "chat.completion"
    assert body["choices"][0]["message"]["content"] == "[primary] hello there"
    assert body["usage"]["total_tokens"] > 0 and r.headers["x-gateway-upstream"] == "primary"
    assert chat(client, "hi", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert chat(client, "hi", model="nope").status_code == 404
    assert client.get("/v1/models").json()["data"][0]["id"] == "chat"


def test_retry_then_fallback_then_circuit_opens():
    primary, backup = MockUpstream("primary", always_fail=True), MockUpstream("backup")
    client, _, gw = make(upstreams={"primary": primary, "backup": backup})
    r = chat(client, "q1", headers={**KEY, "Cache-Control": "no-cache"})
    assert r.status_code == 200 and r.headers["x-gateway-upstream"] == "backup"
    assert primary.calls == 2  # first try + 1 retry, then fallback
    assert gw.breakers["primary"].state == "open"
    chat(client, "q2", headers={**KEY, "Cache-Control": "no-cache"})
    assert primary.calls == 2  # circuit open: primary skipped without being called
    assert client.get("/health").json()["breakers"]["primary"] == "open"


def test_transient_failure_recovers_with_retry():
    primary = MockUpstream("primary", fail_times=1)
    client, _, _ = make(upstreams={"primary": primary, "backup": MockUpstream("backup")})
    r = chat(client, "retry me")
    assert r.headers["x-gateway-upstream"] == "primary" and primary.calls == 2


def test_all_upstreams_down_returns_502():
    client, _, _ = make(upstreams={"primary": MockUpstream("primary", always_fail=True),
                                   "backup": MockUpstream("backup", always_fail=True)})
    r = chat(client, "anyone?")
    assert r.status_code == 502 and len(r.json()["detail"]["attempts"]) == 4


def test_exact_and_semantic_cache():
    client, ups, _ = make()
    chat(client, "What is your refund policy for annual plans?")
    r = chat(client, "What is your refund policy for annual plans?")
    assert r.headers["x-gateway-cache"] == "exact" and ups["primary"].calls == 1
    r = chat(client, "what is the refund policy for annual plans")
    assert r.headers["x-gateway-cache"] == "semantic" and ups["primary"].calls == 1
    r = chat(client, "How do I export my notes to PDF?")
    assert r.headers["x-gateway-cache"] == "miss" and ups["primary"].calls == 2
    chat(client, "What is your refund policy for annual plans?", temperature=0.9)  # sampling -> no cache
    assert ups["primary"].calls == 3


def test_semantic_cache_respects_conversation_context():
    sc = SemanticCache(threshold=0.8)
    a = [{"role": "system", "content": "You are a pirate."}, {"role": "user", "content": "tell me a joke"}]
    b = [{"role": "system", "content": "You are a lawyer."}, {"role": "user", "content": "tell me a joke"}]
    sc.put("m", a, {"answer": 1})
    assert sc.get("m", a) is not None
    assert sc.get("m", b) is None and sc.get("other-model", a) is None


def test_rate_limit_and_budget():
    client, _, _ = make({"keys": [{"key": "sk-test", "name": "tester", "rpm": 2}]})
    assert chat(client, "a").status_code == 200
    assert chat(client, "b").status_code == 200
    r = chat(client, "c")
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1

    client, _, _ = make({"keys": [{"key": "sk-test", "name": "tester", "rpm": 100, "budget_usd": 0.00001}]})
    assert chat(client, "spend some tokens please").status_code == 200
    assert chat(client, "more", headers={**KEY, "Cache-Control": "no-cache"}).status_code == 402


def test_pii_redaction_before_upstream():
    client, ups, _ = make({"redact_pii": True})
    chat(client, "Email me at sara@example.com or call +20 100 555 0199, card 4111 1111 1111 1111")
    sent = ups["primary"].last_messages[-1]["content"]
    assert "sara@example.com" not in sent and "[EMAIL]" in sent and "[PHONE]" in sent and "[CARD]" in sent
    assert "gateway_pii_redacted_total" in client.get("/metrics").text


def test_streaming_sse_format():
    client, _, _ = make()
    r = chat(client, "stream this please", stream=True)
    events = [line[6:] for line in r.text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    content = "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1])
    assert content == "[primary] stream this please"


def test_metrics_and_stats():
    client, _, _ = make()
    chat(client, "count me")
    chat(client, "count me")
    m = client.get("/metrics").text
    assert 'gateway_requests_total{model="chat",status="200"} 2' in m
    assert 'gateway_cache_hits_total{type="exact"} 1' in m
    assert "gateway_latency_seconds_bucket" in m
    stats = client.get("/stats").json()[0]
    assert stats["requests"] == 2 and stats["cache_hits"] == 1 and stats["cost_usd"] > 0


def test_to_anthropic_translation():
    system, msgs = to_anthropic([
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "hi"}, {"role": "user", "content": [{"type": "text", "text": "again"}]},
        {"role": "assistant", "content": "hello"}, {"role": "user", "content": "bye"}])
    assert system == "Be brief."
    assert msgs == [{"role": "user", "content": "hi\n\nagain"}, {"role": "assistant", "content": "hello"},
                    {"role": "user", "content": "bye"}]
    _, msgs = to_anthropic([{"role": "assistant", "content": "I start"}])
    assert msgs[0]["role"] == "user"


def test_building_blocks():
    t = [0.0]
    bucket = TokenBucket(60, capacity=2, clock=lambda: t[0])
    assert bucket.try_acquire()[0] and bucket.try_acquire()[0]
    ok, wait = bucket.try_acquire()
    assert not ok and wait == pytest.approx(1.0)
    t[0] = 1.0
    assert bucket.try_acquire()[0]

    br = CircuitBreaker(2, cooldown_s=10, clock=lambda: t[0])
    br.record_failure()
    assert br.state == "closed"
    br.record_failure()
    assert br.state == "open" and not br.allow()
    t[0] = 20.0
    assert br.state == "half-open" and br.allow()
    br.record_failure()
    assert br.state == "open"

    assert all(0 <= d <= min(4, 0.25 * 2 ** i) for i, d in enumerate(backoff_delays(6)))
    text, counts = redact("no pii here")
    assert text == "no pii here" and counts == {}


def test_example_config_parses():
    cfg = load_config(Path(__file__).resolve().parent.parent / "gateway.example.yaml")
    assert {"smart", "fast", "local", "demo"} <= set(cfg["models"])
