# VoiceOps: Voice AI Assistant (STT → Intent → Skills → TTS)

A modular voice-assistant pipeline. Speech is transcribed (faster-whisper), classified into an intent
(TF-IDF + Logistic Regression with a confidence threshold for out-of-scope rejection), routed to a skill,
and spoken back. Every turn records per-stage latency.

```
mic ──► WhisperSTT ──► normalize (wake word) ──► IntentModel ──► Skill ──► TTS
                                               (confidence < 0.40 → fallback)
```

## Run (works with no microphone, no internet)
```bash
pip install -r requirements.txt
python -m voiceops                # typed mode
python evaluate.py                # intent accuracy on held-out utterances
python -m pytest -q tests         # 9 tests
```
### Real voice mode (on your own machine)
```bash
pip install faster-whisper sounddevice pyttsx3
python -m voiceops --voice        # press Enter, speak ~5 s, assistant answers aloud
```

## Skills
set timer · take / list notes (JSONL) · calculator (spoken math, AST-safe, no `eval`) · time · date · jokes ·
open app (allow-listed, **dry-run unless `--allow-launch`**) · greet · goodbye · help.

## Measured results (reproduce with `python evaluate.py`)
| Set | Utterances | Accuracy |
|---|---|---|
| Dev set (hand-written, used while tuning) | 74 | **89.2 %** (in-scope 89.4 %, out-of-scope rejected 87.5 %) |
| Small blind set (written after freezing v1) | 42 | 97.6 % (41/42) |

Mean NLU latency ≈ 1.2 ms per utterance (CPU). Training data: template-generated utterances (see `eval_results.json` for the exact count)
(`voiceops/data.py`); evaluation utterances are hand-written with different wording.
Treat the 42-utterance number as indicative only (tiny sample; model was adjusted once after seeing the first blind run).

## Honest limitations
* Speech-to-text was **not** run in the build sandbox (model download blocked). The Whisper adapter is
  unit-tested against a stub of the library only. Run `--voice` once on your machine before you claim end-to-end voice demos.
* Training data is templated; real users phrase things more variedly. Typical misses: "how late is it", "read out everything I wrote down".
* Intent set is closed (11 intents). No dialogue state across turns.

## Files
`voiceops/nlu.py` intent model + slots · `skills.py` · `io.py` STT/TTS adapters · `assistant.py` pipeline + latency ·
`eval_set.py`, `eval_set_blind.py` held-out data · `evaluate.py` · `tests/`
