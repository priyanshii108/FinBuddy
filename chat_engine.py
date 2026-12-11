"""
chat_engine.py - Talks to the language model for FinBuddy's chat.

Uses the OpenAI Python SDK against any OpenAI-compatible provider. Replies are streamed
so the answer appears as it is written instead of after a long pause. The Responses API
is tried first; providers that don't support it fall back to Chat Completions.
"""

from typing import Dict, Iterator, List

from guardrails import is_reasoning_model


def stream_model(client, history: List[Dict], system: str, model: str) -> Iterator[str]:
    """
    Yield the reply in text chunks as the model produces them.

    Reasoning tokens (from reasoning models) are never yielded, only the visible answer.
    If the Responses API fails before producing any text, Chat Completions streaming is
    used instead. An error after text has started is raised to the caller.
    """
    started = False
    use_low = is_reasoning_model(model)
    resp_kwargs = {"reasoning": {"effort": "low"}} if use_low else {}
    try:
        for event in client.responses.create(
            model=model, instructions=system, input=history, stream=True, **resp_kwargs
        ):
            if getattr(event, "type", "") == "response.output_text.delta" and event.delta:
                started = True
                yield event.delta
        if started:
            return
    except Exception:
        if started:
            raise
    messages = [{"role": "system", "content": system}] + history
    chat_kwargs = {"reasoning_effort": "low"} if use_low else {}
    try:
        stream = client.chat.completions.create(model=model, messages=messages, stream=True, **chat_kwargs)
        for chunk in stream:
            if chunk.choices and chunk.choices[0].delta.content:
                started = True
                yield chunk.choices[0].delta.content
    except Exception:
        if started or not chat_kwargs:
            raise
        for chunk in client.chat.completions.create(model=model, messages=messages, stream=True):
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
