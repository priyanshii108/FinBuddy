"""Headless UI tests for guest mode and iframe-embeddable mode (streamlit_app.py)."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import db
import guardrails

APP_SCRIPT = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.fixture(autouse=True)
def isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("FINBUDDY_DB_PATH", str(tmp_path / "guest_test.db"))
    monkeypatch.delenv("PUBLIC_CHAT_MODE", raising=False)
    db.init_db()


def test_continue_as_guest_from_sign_in_and_chat_offline():
    at = AppTest.from_file(APP_SCRIPT).run()
    assert not at.exception
    at.button(key="guest_continue").click().run()
    assert not at.exception
    assert at.session_state["guest"] is True
    assert at.session_state["view"] == "Chat"

    # Toggle offline demo mode in sidebar and test finance vs off-topic handling
    offline_toggle = next(t for t in at.sidebar.toggle if "Offline demo mode" in t.label)
    offline_toggle.set_value(True).run()

    at.chat_input[0].set_value("What is a SIP?").run()
    assert not at.exception
    assert len(at.session_state["messages"]) == 2
    assert "Systematic Investment Plan" in at.session_state["messages"][1]["content"]

    at.chat_input[0].set_value("Who won the IPL match yesterday?").run()
    assert not at.exception
    assert at.session_state["messages"][-1]["content"] == guardrails.OFF_TOPIC_REPLY


def test_public_chat_mode_starts_as_guest_and_can_switch_to_sign_in(monkeypatch):
    monkeypatch.setenv("PUBLIC_CHAT_MODE", "1")
    at = AppTest.from_file(APP_SCRIPT).run()
    assert not at.exception
    assert at.session_state["guest"] is True
    assert len(at.chat_input) == 1

    at.sidebar.button(key="guest_sign_in").click().run()
    assert not at.exception
    assert at.session_state["guest"] is False
    assert at.session_state["force_sign_in"] is True
    assert any(b.key == "guest_continue" for b in at.button)


def test_embed_mode_hides_sidebar_and_renders_compact_chat(monkeypatch):
    import streamlit as st

    monkeypatch.setattr(st, "query_params", {"embed": "1"})
    at = AppTest.from_file(APP_SCRIPT).run()
    assert not at.exception
    assert at.session_state["guest"] is True
    assert at.session_state["view"] == "Chat"
    assert len(at.sidebar) == 0
    assert any(b.key == "embed_new_chat" for b in at.button)
    assert len(at.chat_input) == 1
