"""Regression tests for Hy4.1-Flash post-canonicalize max_new clamping and reactive retry."""
from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path
import unittest

try:
    import pytest
except ImportError:
    raise unittest.SkipTest("needs pytest")

from serve import frontend
from serve.server import ByteTokenizer, ContextOverflow, MockEngine, Service, serve

FIXTURE = Path(__file__).parent / "fixtures" / "hy4_flash" / "chat_template.jinja"


class _CanonRejectOnceEngine(MockEngine):
    """Mock engine that rejects the first call with an exact Hy4 reserved-positions error, then succeeds."""

    def __init__(self, tok: ByteTokenizer, err_msg: str, reply: str = "ok", max_context: int = 8192):
        super().__init__(tok, reply)
        self.max_context = max_context
        self.err_msg = err_msg
        self.calls: list[int] = []

    def generate(self, prompt_ids, max_new, sampling, cancel, embeddings=None):
        self.calls.append(int(max_new))
        if len(self.calls) == 1:
            raise ValueError(self.err_msg)
        yield from super().generate(prompt_ids, max_new, sampling, cancel)


def _make_service(engine: MockEngine) -> Service:
    tok = engine.tok
    tok.special_ids = {"eos": 120025}
    template = frontend.ChatTemplate(FIXTURE)
    svc = Service(engine, tok, template, fit_max_tokens=True)
    svc.set_family("hy4-flash")
    return svc


def test_hy4_fit_max_tokens_applies_canonicalization_pad():
    tok = ByteTokenizer()
    eng = MockEngine(tok, "done")
    eng.max_context = 4096
    svc = _make_service(eng)
    try:
        big_msg = "hello world " * 180  # ~2160 bytes, leaves > fit_floor(4096) room
        messages, tools, kwargs = frontend.openai_to_messages(
            {"messages": [{"role": "user", "content": big_msg}], "reasoning_effort": "none"}
        )
        ids, _thinking, limit = svc.prepare(messages, tools, kwargs, 2000)
        # Prompt is ~2470 tokens; room ~1610 (> fit_floor), Hy4 5% pad reserves ~123 tokens so canonicalize expansion fits.
        raw_room = 4096 - 8 - len(ids)
        assert limit < raw_room
        assert limit >= 1
    finally:
        frontend.use_family(None)


@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
@pytest.mark.parametrize("limit", [300, None])
def test_hy4_canonicalization_pad_returns_context_error_instead_of_one_token(path, limit):
    eng = MockEngine(ByteTokenizer(), "ab" * 150, max_context=131072)
    svc = _make_service(eng)
    httpd = serve(svc, port=0)
    try:
        body = {"model": "m", "messages": [{"role": "user", "content": "x" * 125600}]}
        url = f"http://127.0.0.1:{httpd.server_address[1]}{path}"
        if limit is not None:
            body["max_tokens"] = limit
        req = urllib.request.Request(url, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as error:
            with urllib.request.urlopen(req, timeout=10) as reply:
                pytest.fail(f"Expected a context error, got HTTP {reply.status}: {reply.read()!r}")
        with error.value as response:
            assert response.code == 400
            message = json.load(response)["error"]["message"]
        assert "leaves 1 of the 131072-token context after reserving" in message
        assert "fewer than the 1024 an answer needs" in message
        if path == "/v1/messages":
            assert message.startswith("prompt is too long:")
        assert not eng.last_prompt
    finally:
        httpd.shutdown()
        httpd.server_close()
        frontend.use_family(None)


@pytest.mark.parametrize("prompt_len, requested, req_floor, expected", [
    # 131072 - 8 - 123848 - 6192 leaves exactly 1024 generation positions.
    (123848, 3000, None, 1024),
    (123848, None, None, 1024),
    (123849, 3000, None, None),
    (123849, 300, None, 300),              # the floor applies only to a server-side clamp
    (123848, 3000, 2048, None),
    (125708, 1, None, 1),                  # max_tokens=1 was explicitly requested
])
def test_hy4_canonicalization_pad_obeys_completion_floor(prompt_len, requested, req_floor, expected):
    svc = _make_service(MockEngine(ByteTokenizer(), "ok", max_context=131072))
    try:
        messages, tools, kwargs = frontend.openai_to_messages(
            {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "none"}
        )
        overhead = len(svc.encode_prompt(messages, tools, kwargs)) - 1
        messages[0]["content"] = "x" * (prompt_len - overhead)
        req = {"strata_min_completion_tokens": req_floor}
        if expected is None:
            with pytest.raises(ContextOverflow) as error:
                svc.prepare(messages, tools, kwargs, requested, req=req)
            assert error.value.prompt == prompt_len
            assert error.value.min_room == (req_floor or 1024)
        else:
            ids, _, limit = svc.prepare(messages, tools, kwargs, requested, req=req)
            assert len(ids) == prompt_len
            assert limit == expected
    finally:
        frontend.use_family(None)


@pytest.mark.parametrize("err_msg", [
    "dfly: prompt + max_new exceeds the 8192 reserved positions",
    "the prompt and its 1024 new tokens need 8320 of 8192 context positions",
])
def test_hy4_reactive_zero_token_retry_clamps_max_new(err_msg):
    tok = ByteTokenizer()
    eng = _CanonRejectOnceEngine(tok, err_msg=err_msg, reply="recovered", max_context=8192)
    svc = _make_service(eng)
    try:
        messages, tools, kwargs = frontend.openai_to_messages(
            {"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}
        )
        ids, thinking, limit = svc.prepare(messages, tools, kwargs, 1024)
        events = list(svc.run(ids, thinking, tools, limit, {"temperature": 0.0}, threading.Event()))
        assert len(eng.calls) == 2
        assert eng.calls[1] < eng.calls[0]
        assert eng.calls[1] >= 1
        assert any(kind == "done" for kind, _ in events)
        content = "".join(ev.text for kind, ev in events if kind == "event" and ev.kind == "content")
        assert "recovered" in content
    finally:
        frontend.use_family(None)
