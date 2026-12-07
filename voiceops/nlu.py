"""Intent classification (TF-IDF word+char n-grams -> Logistic Regression) with a confidence
threshold for out-of-scope rejection, plus regex slot extraction."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .data import build_training_set

NUM_WORDS = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty five": 45,
             "fifty": 50, "sixty": 60, "ninety": 90, "a": 1, "an": 1}
UNIT_SECONDS = {"second": 1, "sec": 1, "minute": 60, "min": 60, "hour": 3600, "hr": 3600}


@dataclass
class NLUResult:
    intent: str
    confidence: float
    slots: dict = field(default_factory=dict)
    text: str = ""


def normalize(text: str, wake_words=("hey voiceops", "voiceops", "hey jarvis", "jarvis")) -> str:
    t = text.lower().strip()
    for w in sorted(wake_words, key=len, reverse=True):
        if t.startswith(w):
            t = t[len(w):].lstrip(" ,.!")
            break
    return re.sub(r"[^\w\s'+\-*/().%^]", "", t).strip()


def extract_duration_seconds(text: str) -> int | None:
    m = re.search(r"(\d+(?:\.\d+)?|\b(?:forty five|zero|one|two|three|four|five|six|seven|eight|nine|ten|fifteen|twenty|thirty|forty|fifty|sixty|ninety|an?)\b)\s*(second|sec|minute|min|hour|hr)s?", text)
    if not m:
        return None
    raw, unit = m.group(1), m.group(2)
    n = float(raw) if raw.replace(".", "", 1).isdigit() else NUM_WORDS[raw]
    return int(n * UNIT_SECONDS[unit])


def spoken_math_to_expr(text: str) -> str | None:
    t = text
    for a, b in [("divided by", "/"), ("multiplied by", "*"), ("times", "*"), ("plus", "+"), ("minus", "-"),
                 ("power", "**"), (" add ", " + "), (" and ", " + ")]:
        t = t.replace(a, b)
    t = re.sub(r"^(calculate|what is|what's|compute|how much is|solve|work out|tell me|evaluate|add)\s*", "", t.strip())
    m = re.search(r"\d[\d\s.+\-*/()%]*\d", t)
    return m.group().strip() if m else None


def extract_note(text: str) -> str:
    t = re.sub(r"^(please\s+)?(take|make|add|save)\s+(a\s+)?(note|memo)\s*(about|that)?\s*", "", text)
    t = re.sub(r"^(note down|note that|note|write (this )?down|jot down|remember (that|to)?|save this idea)\s*", "", t)
    return t.strip() or text


APPS = ["calculator", "notepad", "browser", "terminal", "settings", "files", "music", "camera"]


class IntentModel:
    def __init__(self, threshold: float = 0.40, seed: int = 0):
        self.threshold = threshold
        feats = FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2))),
                              ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4)))])
        self.pipe = Pipeline([("f", feats), ("clf", LogisticRegression(max_iter=2000, C=10.0))])
        X, y = build_training_set(seed)
        self.pipe.fit(X, y)
        self.n_train = len(X)

    def predict(self, text: str) -> NLUResult:
        t = normalize(text)
        if not t:
            return NLUResult("fallback", 0.0, text=t)
        proba = self.pipe.predict_proba([t])[0]
        i = int(proba.argmax())
        intent, conf = str(self.pipe.classes_[i]), float(proba[i])
        if intent == "fallback" or conf < self.threshold:
            return NLUResult("fallback", conf, text=t)
        return NLUResult(intent, conf, self._slots(intent, t), t)

    @staticmethod
    def _slots(intent: str, t: str) -> dict:
        if intent == "set_timer":
            return {"seconds": extract_duration_seconds(t)}
        if intent == "calculate":
            return {"expression": spoken_math_to_expr(t)}
        if intent == "take_note":
            return {"note": extract_note(t)}
        if intent == "open_app":
            for a in APPS:
                if a in t:
                    return {"app": a}
            return {"app": None}
        return {}
