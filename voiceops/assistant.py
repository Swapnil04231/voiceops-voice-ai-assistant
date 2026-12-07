"""The pipeline: audio/text -> STT -> NLU -> skill -> TTS, with per-stage latency metrics."""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

from .io import PrintTTS, TypedSTT
from .nlu import IntentModel
from .skills import FALLBACK, SKILLS, Context


@dataclass
class Turn:
    heard: str
    intent: str
    confidence: float
    reply: str
    latency_ms: dict = field(default_factory=dict)


class VoiceAssistant:
    def __init__(self, stt=None, tts=None, notes_path="notes.jsonl", allow_app_launch=False, model: IntentModel | None = None):
        self.stt, self.tts = stt or TypedSTT(), tts or PrintTTS()
        self.nlu = model or IntentModel()
        self.ctx = Context(notes_path=Path(notes_path), allow_app_launch=allow_app_launch)
        self.history: list[Turn] = []

    def handle(self, source, speak: bool = True) -> Turn:
        t0 = time.perf_counter()
        text = self.stt.transcribe(source)
        t1 = time.perf_counter()
        nlu = self.nlu.predict(text)
        t2 = time.perf_counter()
        skill = SKILLS.get(nlu.intent)
        reply = skill(nlu.slots, self.ctx) if skill else FALLBACK
        t3 = time.perf_counter()
        if speak:
            self.tts.speak(reply)
        t4 = time.perf_counter()
        turn = Turn(text, nlu.intent, round(nlu.confidence, 3), reply,
                    {"stt": round((t1 - t0) * 1e3, 2), "nlu": round((t2 - t1) * 1e3, 2),
                     "skill": round((t3 - t2) * 1e3, 2), "tts": round((t4 - t3) * 1e3, 2),
                     "total": round((t4 - t0) * 1e3, 2)})
        self.history.append(turn)
        return turn
