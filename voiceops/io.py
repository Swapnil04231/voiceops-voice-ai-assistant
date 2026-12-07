"""Speech I/O adapters (STT + TTS). Heavy libraries are imported lazily so the rest of the
project works (and is testable) without them."""
from __future__ import annotations


class TypedSTT:
    """Keyboard stand-in for a microphone."""
    def transcribe(self, source) -> str:
        return str(source)


class WhisperSTT:
    """Speech-to-text with faster-whisper. `source` = path to an audio file or a float32 numpy array
    (16 kHz mono). First use downloads the model (needs internet once)."""

    def __init__(self, model_size: str = "base.en", device: str = "cpu", compute_type: str = "int8"):
        from faster_whisper import WhisperModel   # pip install faster-whisper
        self.model = WhisperModel(model_size, device=device, compute_type=compute_type)

    def transcribe(self, source) -> str:
        segments, _info = self.model.transcribe(source, language="en", vad_filter=True, beam_size=1)
        return " ".join(s.text.strip() for s in segments).strip()


def record_seconds(seconds: float = 5.0, samplerate: int = 16000):
    """Record from the default microphone (pip install sounddevice)."""
    import sounddevice as sd
    audio = sd.rec(int(seconds * samplerate), samplerate=samplerate, channels=1, dtype="float32")
    sd.wait()
    return audio[:, 0]


class PrintTTS:
    def speak(self, text: str):
        print(f"[assistant] {text}")


class Pyttsx3TTS:
    def __init__(self, rate: int = 175):
        import pyttsx3
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)

    def speak(self, text: str):
        print(f"[assistant] {text}")
        self.engine.say(text)
        self.engine.runAndWait()
