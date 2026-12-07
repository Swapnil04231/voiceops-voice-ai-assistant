"""Skills: each takes (slots, ctx) and returns the sentence to speak. Safe by design:
calculator uses AST (no eval); open_app is allow-listed AND dry-run unless enabled."""
from __future__ import annotations

import ast
import datetime as dt
import json
import operator as op
import random
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

_BIN = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.Div: op.truediv, ast.Pow: op.pow, ast.Mod: op.mod}
JOKES = ["Why do programmers prefer dark mode? Because light attracts bugs.",
         "I would tell you a UDP joke, but you might not get it.",
         "There are only 10 kinds of people: those who understand binary and those who don't.",
         "A SQL query walks into a bar, sees two tables and asks: can I join you?"]


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression): return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)) and not isinstance(n.value, bool): return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            l, r = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(r) > 100: raise ValueError("exponent too large")
            return _BIN[type(n.op)](l, r)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, ast.USub): return -ev(n.operand)
        raise ValueError("unsupported expression")
    return ev(ast.parse(expr, mode="eval"))


def fmt_duration(sec: int) -> str:
    h, rem = divmod(sec, 3600); m, s = divmod(rem, 60)
    parts = [f"{h} hour{'s' if h != 1 else ''}" if h else "", f"{m} minute{'s' if m != 1 else ''}" if m else "",
             f"{s} second{'s' if s != 1 else ''}" if s else ""]
    return " ".join(p for p in parts if p) or "0 seconds"


@dataclass
class Context:
    notes_path: Path
    allow_app_launch: bool = False
    now: callable = field(default=dt.datetime.now)
    timers: list = field(default_factory=list)
    rng: random.Random = field(default_factory=lambda: random.Random(1))
    should_exit: bool = False


def set_timer(slots, ctx):
    s = slots.get("seconds")
    if not s or s <= 0:
        return "How long should the timer be? For example, say: set a timer for 5 minutes."
    if s > 24 * 3600:
        return "That is longer than 24 hours; please choose a shorter timer."
    ctx.timers.append({"due": time.time() + s, "seconds": s})
    return f"Timer set for {fmt_duration(s)}."


def take_note(slots, ctx):
    note = (slots.get("note") or "").strip()
    if not note:
        return "What should I note down?"
    ctx.notes_path.parent.mkdir(parents=True, exist_ok=True)
    with ctx.notes_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": ctx.now().isoformat(timespec="seconds"), "note": note}) + "\n")
    return f"Noted: {note}."


def list_notes(slots, ctx):
    if not ctx.notes_path.exists():
        return "You have no notes yet."
    notes = [json.loads(l)["note"] for l in ctx.notes_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not notes:
        return "You have no notes yet."
    last = notes[-5:]
    return f"You have {len(notes)} note{'s' if len(notes) != 1 else ''}. " + "; ".join(f"{i}. {n}" for i, n in enumerate(last, 1))


def calculate(slots, ctx):
    e = slots.get("expression")
    if not e:
        return "I could not find a calculation in that."
    try:
        v = safe_eval(e)
    except ZeroDivisionError:
        return "I can't divide by zero."
    except Exception:
        return "Sorry, I couldn't work that out."
    v = int(v) if float(v).is_integer() else round(v, 4)
    return f"{e.strip()} equals {v}."


def tell_time(slots, ctx):
    return "It is " + ctx.now().strftime("%I:%M %p").lstrip("0") + "."


def tell_date(slots, ctx):
    return "Today is " + ctx.now().strftime("%A, %d %B %Y") + "."


def tell_joke(slots, ctx):
    return ctx.rng.choice(JOKES)


def open_app(slots, ctx):
    app = slots.get("app")
    if not app:
        return "Which app should I open? I know: calculator, notepad, browser, terminal, settings, files, music, camera."
    if not ctx.allow_app_launch:
        return f"Dry run: I would open {app}. Start with --allow-launch to enable launching."
    cmds = {"win32": {"calculator": "calc", "notepad": "notepad"},
            "darwin": {"calculator": "open -a Calculator", "browser": "open -a Safari"},
            "linux": {"calculator": "gnome-calculator", "terminal": "x-terminal-emulator"}}
    cmd = cmds.get("win32" if sys.platform.startswith("win") else "darwin" if sys.platform == "darwin" else "linux", {}).get(app)
    if not cmd:
        return f"I don't know how to open {app} on this system."
    try:
        subprocess.Popen(cmd.split())   # allow-listed constant commands only, never user text
        return f"Opening {app}."
    except Exception:
        return f"I couldn't open {app}."


def greet(slots, ctx):
    h = ctx.now().hour
    part = "morning" if h < 12 else "afternoon" if h < 17 else "evening"
    return f"Good {part}! How can I help?"


def goodbye(slots, ctx):
    ctx.should_exit = True
    return "Goodbye!"


def help_(slots, ctx):
    return ("I can set timers, take and read notes, do calculations, tell the time and date, "
            "tell jokes, and open apps.")


SKILLS = {"set_timer": set_timer, "take_note": take_note, "list_notes": list_notes, "calculate": calculate,
          "tell_time": tell_time, "tell_date": tell_date, "tell_joke": tell_joke, "open_app": open_app,
          "greet": greet, "goodbye": goodbye, "help": help_}
FALLBACK = "Sorry, I didn't understand that. Say 'help' to hear what I can do."
