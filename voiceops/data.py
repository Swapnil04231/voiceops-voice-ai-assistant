"""Template-generated TRAINING utterances for the intent classifier (see eval_set.py for the
separate, hand-written HELD-OUT test utterances)."""
import itertools
import random

TEMPLATES = {
    "set_timer": ["set a timer for {d}", "start a {d} timer", "timer {d}", "remind me in {d}",
                  "wake me up in {d}", "countdown {d}", "can you set a timer of {d}", "please remind me after {d}"],
    "take_note": ["memo {t}", "keep a record of {t}", "don't let me forget {t}", "log this {t}", "take a note {t}", "note down {t}", "write this down {t}", "save a note {t}",
                  "remember that {t}", "make a note {t}", "add a note {t}", "jot down {t}"],
    "list_notes": ["what's in my notes", "tell me what I saved", "display notes", "what have I written", "go through my notes", "show my notes", "read my notes", "what notes do I have", "list all notes",
                   "what did I note down", "read back my notes", "show saved notes", "open my notes"],
    "calculate": ["find {e}", "answer {e}", "what's {e}", "calculate {e}", "what is {e}", "compute {e}", "how much is {e}", "solve {e}",
                  "work out {e}", "tell me {e}", "evaluate {e}"],
    "tell_time": ["what hour is it", "tell me the clock time", "time now", "what time is it", "tell me the time", "what's the time now", "current time please",
                  "time please", "what is the time", "do you know the time", "say the time"],
    "tell_date": ["what is the date today", "what's today's date", "tell me the date", "which day is it today",
                  "today's date please", "what day is it", "say today's date", "current date"],
    "tell_joke": ["tell me a joke", "say something funny", "make me laugh", "joke please", "I want to hear a joke",
                  "crack a joke", "got any jokes", "tell a funny joke"],
    "open_app": ["open {a}", "launch {a}", "start {a}", "run {a}", "open the {a} app", "please open {a}",
                 "can you launch {a}", "bring up {a}"],
    "greet": ["hi how's it going", "good afternoon", "hello how are you", "namaste", "yo", "hello", "hi there", "hey", "good morning", "good evening", "hello assistant", "hey there", "hi"],
    "goodbye": ["I'm done", "talk to you later", "end session", "close assistant", "turn off", "goodbye", "bye", "see you later", "exit", "quit", "stop listening", "that's all", "shut down"],
    "fallback": ["what's the weather tomorrow", "who is the prime minister of india", "navigate to the station",
                 "order food online", "recommend a good movie", "tell me the latest news", "how tall is mount everest",
                 "play some songs", "convert dollars to rupees", "what is machine learning", "reserve a table for two",
                 "send an email to my boss", "who wrote this book", "how do I cook rice", "call my friend",
                 "what is the stock price today", "find a restaurant nearby", "how far is the moon",
                 "explain how engines work", "describe the solar system", "what is the meaning of life",
                 "write a poem about rain", "teach me python programming", "summarize this article",
                 "tell me a story about a dragon", "give me some travel tips", "why is the sky blue"],
    "help": ["explain what you can do", "what are the options", "guide me", "what do you do", "what can you do", "help", "show commands", "what are your features", "how do I use you",
             "list your skills", "help me", "what commands do you support"],
}
FILL = {
    "d": ["5 minutes", "10 minutes", "30 seconds", "2 hours", "1 minute", "15 minutes", "45 seconds", "an hour"],
    "t": ["buy milk tomorrow", "call the dentist", "submit assignment by friday", "pay electricity bill",
          "meeting with the team at noon", "book train tickets", "water the plants", "send the report"],
    "e": ["12 plus 30", "15 times 4", "100 divided by 8", "250 minus 75", "7 * 8", "45 + 55", "81 / 9", "2 power 5"],
    "a": ["calculator", "notepad", "browser", "terminal", "settings", "files", "music", "camera"],
}


def build_training_set(seed: int = 0):
    rnd = random.Random(seed)
    X, y = [], []
    for intent, temps in TEMPLATES.items():
        for t in temps:
            keys = [k for k in FILL if "{" + k + "}" in t]
            if not keys:
                X.append(t); y.append(intent); continue
            combos = list(itertools.product(*[FILL[k] for k in keys]))
            rnd.shuffle(combos)
            for combo in combos[:4]:
                X.append(t.format(**dict(zip(keys, combo)))); y.append(intent)
    return X, y
