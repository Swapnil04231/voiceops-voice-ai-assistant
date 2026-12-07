import datetime as dt
import json
import sys
import types

import pytest

from voiceops.assistant import VoiceAssistant
from voiceops.nlu import IntentModel, extract_duration_seconds, normalize, spoken_math_to_expr
from voiceops.skills import safe_eval, fmt_duration


@pytest.fixture(scope="module")
def model():
    return IntentModel()


@pytest.fixture
def bot(tmp_path, model):
    b = VoiceAssistant(notes_path=tmp_path / "n.jsonl", model=model)
    b.tts.speak = lambda t: None
    b.ctx.now = lambda: dt.datetime(2026, 12, 1, 15, 5)
    return b


def test_normalize_strips_wake_word_and_punctuation():
    assert normalize("Hey Jarvis, what time is it?") == "what time is it"


def test_duration_parsing():
    assert extract_duration_seconds("set a timer for 5 minutes") == 300
    assert extract_duration_seconds("in two hours") == 7200
    assert extract_duration_seconds("an hour") == 3600
    assert extract_duration_seconds("30 seconds") == 30
    assert extract_duration_seconds("no duration here") is None
    assert fmt_duration(3725) == "1 hour 2 minutes 5 seconds"


def test_math_parsing_and_safety():
    assert safe_eval(spoken_math_to_expr("what is 12 plus 30")) == 42
    assert safe_eval(spoken_math_to_expr("calculate 450 divided by 9")) == 50
    with pytest.raises(Exception):
        safe_eval("__import__('os').system('ls')")


def test_pipeline_timer_time_date_math(bot):
    assert "5 minutes" in bot.handle("set a timer for 5 minutes").reply and len(bot.ctx.timers) == 1
    assert bot.handle("what time is it").reply == "It is 3:05 PM."
    assert "Tuesday, 01 December 2026" in bot.handle("what is the date today").reply
    assert "equals 84" in bot.handle("calculate 12 times 7").reply
    assert "can't divide by zero" in bot.handle("what is 5 divided by 0").reply


def test_notes_roundtrip(bot):
    assert "no notes" in bot.handle("show my notes").reply
    bot.handle("take a note buy milk tomorrow")
    bot.handle("note down call the dentist")
    r = bot.handle("show my notes").reply
    assert "2 notes" in r and "buy milk tomorrow" in r and "call the dentist" in r


def test_out_of_scope_falls_back_and_exit(bot):
    t = bot.handle("explain the theory of relativity")
    assert t.intent == "fallback" and "didn't understand" in t.reply
    bot.handle("goodbye")
    assert bot.ctx.should_exit


def test_open_app_is_dry_run_by_default(bot):
    assert "Dry run" in bot.handle("open the calculator").reply


def test_latency_metrics_recorded(bot):
    t = bot.handle("hello")
    assert set(t.latency_ms) == {"stt", "nlu", "skill", "tts", "total"} and t.latency_ms["total"] >= 0


def test_whisper_adapter_with_stubbed_library(monkeypatch):
    """Verifies our glue code (segment joining, args) without downloading a model."""
    seg = lambda s: types.SimpleNamespace(text=s)
    calls = {}

    class FakeModel:
        def __init__(self, size, device, compute_type): calls["init"] = (size, device, compute_type)
        def transcribe(self, src, **kw):
            calls["kw"] = kw
            return [seg(" set a timer "), seg("for 5 minutes ")], None
    monkeypatch.setitem(sys.modules, "faster_whisper", types.SimpleNamespace(WhisperModel=FakeModel))
    from voiceops.io import WhisperSTT
    stt = WhisperSTT("tiny.en")
    assert stt.transcribe("x.wav") == "set a timer for 5 minutes"
    assert calls["init"] == ("tiny.en", "cpu", "int8") and calls["kw"]["vad_filter"] is True
