"""Upstream model providers. The gateway speaks the OpenAI chat-completions format on the
outside; each upstream translates to its own API.

- AnthropicUpstream   : Claude through the official Anthropic SDK
- OpenAICompatUpstream: OpenAI-compatible servers (Ollama, vLLM, LM Studio, llama.cpp, ...)
- MockUpstream        : deterministic, can be told to fail; used by tests and demos
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

import httpx


class UpstreamError(Exception):
    def __init__(self, message: str, status: int = 502, retryable: bool = True):
        super().__init__(message)
        self.status, self.retryable = status, retryable


@dataclass
class UpstreamResult:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int


def openai_response(model: str, r: UpstreamResult) -> dict:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion", "created": int(time.time()),
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": r.text},
                     "finish_reason": r.finish_reason}],
        "usage": {"prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens,
                  "total_tokens": r.prompt_tokens + r.completion_tokens},
    }


def to_anthropic(messages: list[dict]) -> tuple[str | None, list[dict]]:
    """OpenAI messages -> (system, Anthropic messages). System turns are hoisted into the
    top-level `system` field; consecutive same-role turns are merged."""
    system_parts, out = [], []
    for m in messages:
        role, content = m["role"], m.get("content") or ""
        if isinstance(content, list):  # OpenAI content parts -> plain text
            content = "".join(p.get("text", "") for p in content if p.get("type") == "text")
        if role == "system":
            system_parts.append(content)
            continue
        role = "assistant" if role == "assistant" else "user"
        if out and out[-1]["role"] == role:
            out[-1]["content"] += "\n\n" + content
        else:
            out.append({"role": role, "content": content})
    if not out or out[0]["role"] != "user":
        out.insert(0, {"role": "user", "content": "(conversation start)"})
    return ("\n\n".join(system_parts) or None), out


FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length", "tool_use": "tool_calls",
          "refusal": "content_filter"}


class AnthropicUpstream:
    def __init__(self, model: str, name: str | None = None):
        import anthropic

        self.anthropic = anthropic
        self.client = anthropic.Anthropic(max_retries=0)  # retries are the gateway's job
        self.model = model
        self.name = name or f"anthropic/{model}"

    def complete(self, messages: list[dict], max_tokens: int | None, **_) -> UpstreamResult:
        system, msgs = to_anthropic(messages)
        kwargs = {"model": self.model, "max_tokens": max_tokens or 4096, "messages": msgs}
        if system:
            kwargs["system"] = system
        try:
            msg = self.client.messages.create(**kwargs)
        except self.anthropic.RateLimitError as e:
            raise UpstreamError(f"anthropic rate limited: {e.message}", 429, True) from e
        except self.anthropic.APIStatusError as e:
            raise UpstreamError(f"anthropic {e.status_code}: {e.message}", e.status_code,
                                e.status_code >= 500 or e.status_code in (408, 409)) from e
        except self.anthropic.APIConnectionError as e:
            raise UpstreamError(f"anthropic connection error: {e}", 502, True) from e
        text = "".join(b.text for b in msg.content if b.type == "text")
        return UpstreamResult(text, FINISH.get(msg.stop_reason, "stop"), msg.usage.input_tokens,
                              msg.usage.output_tokens)


class OpenAICompatUpstream:
    def __init__(self, model: str, base_url: str, api_key: str | None = None, timeout: float = 60,
                 name: str | None = None):
        self.model, self.base_url, self.timeout = model, base_url.rstrip("/"), timeout
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.name = name or f"{base_url}/{model}"

    def complete(self, messages: list[dict], max_tokens: int | None, temperature: float | None = None,
                 **_) -> UpstreamResult:
        body = {"model": self.model, "messages": messages}
        if max_tokens:
            body["max_tokens"] = max_tokens
        if temperature is not None:
            body["temperature"] = temperature
        try:
            r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=self.headers,
                           timeout=self.timeout)
        except httpx.HTTPError as e:
            raise UpstreamError(f"{self.name}: {e}", 502, True) from e
        if r.status_code >= 400:
            raise UpstreamError(f"{self.name}: HTTP {r.status_code}", r.status_code,
                                r.status_code >= 500 or r.status_code == 429)
        data = r.json()
        usage = data.get("usage") or {}
        ch = data["choices"][0]
        return UpstreamResult(ch["message"].get("content") or "", ch.get("finish_reason") or "stop",
                              usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


class MockUpstream:
    """Replies "[name] <last user message>". `fail_times` makes the next N calls fail."""

    def __init__(self, name: str = "mock", fail_times: int = 0, always_fail: bool = False, latency_s: float = 0.0):
        self.name, self.fail_times, self.always_fail, self.latency_s = name, fail_times, always_fail, latency_s
        self.calls = 0
        self.last_messages: list[dict] = []

    def complete(self, messages: list[dict], max_tokens: int | None = None, **_) -> UpstreamResult:
        self.calls += 1
        self.last_messages = messages
        if self.latency_s:
            time.sleep(self.latency_s)
        if self.always_fail or self.fail_times > 0:
            self.fail_times = max(0, self.fail_times - 1)
            raise UpstreamError(f"{self.name} unavailable", 503, True)
        last = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        text = f"[{self.name}] {last}"
        return UpstreamResult(text, "stop", sum(len(str(m["content"]).split()) for m in messages),
                              len(text.split()))


def build_upstream(spec: dict):
    kind = spec["provider"]
    if kind == "anthropic":
        return AnthropicUpstream(spec["model"], spec.get("name"))
    if kind in ("openai_compat", "ollama"):
        base = spec.get("base_url", "http://localhost:11434/v1")
        return OpenAICompatUpstream(spec["model"], base, spec.get("api_key"), spec.get("timeout", 60),
                                    spec.get("name"))
    if kind == "mock":
        return MockUpstream(spec.get("name", "mock"), spec.get("fail_times", 0), spec.get("always_fail", False))
    raise ValueError(f"unknown provider {kind!r}")
