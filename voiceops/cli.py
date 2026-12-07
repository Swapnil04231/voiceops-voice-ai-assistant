"""python -m voiceops               typed mode (no mic needed)
python -m voiceops --voice        microphone + Whisper + spoken replies (needs optional packages)"""
import argparse

from .assistant import VoiceAssistant
from .io import PrintTTS, TypedSTT


def main():
    ap = argparse.ArgumentParser(prog="voiceops")
    ap.add_argument("--voice", action="store_true", help="use microphone, faster-whisper STT and pyttsx3 TTS")
    ap.add_argument("--whisper-model", default="base.en")
    ap.add_argument("--seconds", type=float, default=5.0, help="recording length per turn in voice mode")
    ap.add_argument("--allow-launch", action="store_true", help="actually launch apps (default is dry-run)")
    a = ap.parse_args()
    if a.voice:
        from .io import Pyttsx3TTS, WhisperSTT, record_seconds
        stt, tts = WhisperSTT(a.whisper_model), Pyttsx3TTS()
        get = lambda: (input("Press Enter, then speak... "), record_seconds(a.seconds))[1]
    else:
        stt, tts = TypedSTT(), PrintTTS()
        get = lambda: input("you> ")
    bot = VoiceAssistant(stt, tts, allow_app_launch=a.allow_launch)
    print("VoiceOps ready. Say/type 'help'. Say 'goodbye' to exit.")
    while not bot.ctx.should_exit:
        try:
            src = get()
        except (EOFError, KeyboardInterrupt):
            break
        if isinstance(src, str) and not src.strip():
            continue
        turn = bot.handle(src)
        print(f"   (intent={turn.intent} conf={turn.confidence} {turn.latency_ms['total']} ms)")


if __name__ == "__main__":
    main()
