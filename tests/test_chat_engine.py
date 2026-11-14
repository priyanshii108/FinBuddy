"""Tests for chat_engine.stream_model using fake clients (no network)."""

from types import SimpleNamespace as NS

import pytest

import chat_engine

HISTORY = [{"role": "user", "content": "What is a SIP?"}]


def _event(type_, delta=None):
    return NS(type=type_, delta=delta)


def _chunk(text):
    return NS(choices=[NS(delta=NS(content=text))])


class FakeClient:
    def __init__(self, responses=None, responses_error=None, chat=None):
        self._responses, self._responses_error, self._chat = responses, responses_error, chat
        self.chat_calls = []
        self.responses = NS(create=self._responses_create)
        self.chat = NS(completions=NS(create=self._chat_create))

    def _responses_create(self, **kwargs):
        assert kwargs["stream"] is True
        if self._responses_error and not self._responses:
            raise self._responses_error

        def gen():
            yield from self._responses
            if self._responses_error:
                raise self._responses_error
        return gen()

    def _chat_create(self, **kwargs):
        self.chat_calls.append(kwargs)
        return iter(self._chat or [])


def test_streams_visible_text_and_skips_reasoning():
    client = FakeClient(responses=[
        _event("response.created"),
        _event("response.reasoning_text.delta", "thinking..."),
        _event("response.output_text.delta", "A SIP "),
        _event("response.output_text.delta", "invests monthly."),
        _event("response.completed"),
    ])
    assert "".join(chat_engine.stream_model(client, HISTORY, "sys", "m")) == "A SIP invests monthly."
    assert client.chat_calls == []


def test_falls_back_to_chat_completions_when_responses_api_fails():
    client = FakeClient(responses_error=RuntimeError("not supported"),
                        chat=[_chunk("Hello "), NS(choices=[]), _chunk(None), _chunk("there")])
    assert "".join(chat_engine.stream_model(client, HISTORY, "sys", "m")) == "Hello there"
    sent = client.chat_calls[0]
    assert sent["stream"] is True
    assert sent["messages"][0] == {"role": "system", "content": "sys"}
    assert sent["messages"][1:] == HISTORY


def test_falls_back_when_responses_api_returns_no_text():
    client = FakeClient(responses=[_event("response.completed")], chat=[_chunk("fallback")])
    assert "".join(chat_engine.stream_model(client, HISTORY, "sys", "m")) == "fallback"


def test_error_after_text_started_is_raised_not_retried():
    client = FakeClient(responses=[_event("response.output_text.delta", "partial")],
                        responses_error=ConnectionError("dropped"), chat=[_chunk("should not be used")])
    received = []
    with pytest.raises(ConnectionError):
        for piece in chat_engine.stream_model(client, HISTORY, "sys", "m"):
            received.append(piece)
    assert received == ["partial"]
    assert client.chat_calls == []
