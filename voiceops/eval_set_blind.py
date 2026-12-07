"""Second held-out set, written AFTER the model/templates were frozen (blind test).
No utterance here appears in training templates or in eval_set.py."""
EVAL_BLIND = [
    ("start a timer for 12 minutes", "set_timer"), ("alert me after 40 seconds", "set_timer"),
    ("I want a 3 hour countdown", "set_timer"), ("wake me up in 20 minutes", "set_timer"),
    ("note buy a charger", "take_note"), ("write down call the bank on monday", "take_note"),
    ("save a note about the project deadline", "take_note"), ("remember that rent is due on the 5th", "take_note"),
    ("show me all my notes", "list_notes"), ("what notes have I made", "list_notes"),
    ("read my saved notes aloud", "list_notes"),
    ("what is 56 plus 44", "calculate"), ("calculate 9 times 12", "calculate"), ("how much is 200 minus 35", "calculate"),
    ("compute 144 divided by 12", "calculate"),
    ("what time is it", "tell_time"), ("can you tell me the time", "tell_time"), ("tell the current time", "tell_time"),
    ("what is the date today", "tell_date"), ("tell me today's date", "tell_date"), ("which day is today", "tell_date"),
    ("tell me a funny joke", "tell_joke"), ("make me smile with a joke", "tell_joke"), ("say a funny joke", "tell_joke"),
    ("open the terminal", "open_app"), ("launch the camera", "open_app"), ("start the browser", "open_app"),
    ("hello assistant", "greet"), ("good evening", "greet"), ("hey there", "greet"),
    ("goodbye for now", "goodbye"), ("see you later", "goodbye"), ("stop listening", "goodbye"),
    ("what can you do for me", "help"), ("show me your commands", "help"), ("help", "help"),
    ("who is the president of france", "fallback"), ("book me a cab to the airport", "fallback"),
    ("what is the weather like in mumbai", "fallback"), ("suggest a good song to listen to", "fallback"),
    ("define photosynthesis", "fallback"), ("tell me about the history of rome", "fallback"),
]
