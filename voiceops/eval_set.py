"""Hand-written HELD-OUT utterances (never used in training) with different wording from the
training templates, to give an honest intent-accuracy estimate. Includes 'out_of_scope'."""
EVAL = [
    # set_timer
    ("ping me when twenty minutes have passed", "set_timer"), ("I need an alarm in 3 minutes", "set_timer"),
    ("start counting down from 90 seconds", "set_timer"), ("give me a heads up after 25 minutes", "set_timer"),
    ("set a 7 minute timer for my tea", "set_timer"), ("remind me in 4 hours to stretch", "set_timer"),
    # take_note
    ("please note that the wifi password changed", "take_note"), ("write down milk and eggs", "take_note"),
    ("make a memo about calling mom", "take_note"), ("save this idea build a chatbot", "take_note"),
    ("I want to remember to renew my passport", "take_note"), ("note submit the form tomorrow", "take_note"),
    # list_notes
    ("what have I saved so far", "list_notes"), ("read out everything I wrote down", "list_notes"),
    ("show me my saved notes", "list_notes"), ("can you list my notes", "list_notes"),
    ("play back my notes", "list_notes"), ("which notes did I make", "list_notes"),
    # calculate
    ("what's 18 times 7", "calculate"), ("calculate 450 divided by 9", "calculate"),
    ("add 120 and 80", "calculate"), ("how much is 64 minus 29", "calculate"),
    ("what is 9 plus 16", "calculate"), ("compute 3 * 14", "calculate"),
    # tell_time
    ("could you tell me what time it is right now", "tell_time"), ("what's the clock say", "tell_time"),
    ("tell me the current time", "tell_time"), ("time check please", "tell_time"),
    ("what time is it now", "tell_time"), ("how late is it", "tell_time"),
    # tell_date
    ("what is today's date", "tell_date"), ("which date is it today", "tell_date"),
    ("tell me what day it is", "tell_date"), ("what's the date", "tell_date"),
    ("give me today's date", "tell_date"), ("what day is it today", "tell_date"),
    # tell_joke
    ("tell me something that will make me laugh", "tell_joke"), ("got a funny one for me", "tell_joke"),
    ("I need a joke", "tell_joke"), ("say a joke", "tell_joke"),
    ("can you tell a joke", "tell_joke"), ("make a joke", "tell_joke"),
    # open_app
    ("open the browser for me", "open_app"), ("please launch notepad", "open_app"),
    ("start the calculator", "open_app"), ("can you open settings", "open_app"),
    ("fire up the terminal", "open_app"), ("run music", "open_app"),
    # greet
    ("hello there", "greet"), ("hey assistant good afternoon", "greet"), ("hi how are you", "greet"),
    ("good morning", "greet"), ("hey", "greet"), ("hello", "greet"),
    # goodbye
    ("ok bye for now", "goodbye"), ("that will be all thanks", "goodbye"), ("goodbye assistant", "goodbye"),
    ("I'm done see you", "goodbye"), ("quit the assistant", "goodbye"), ("exit now", "goodbye"),
    # help
    ("what are you able to do", "help"), ("show me what commands you have", "help"), ("help me out", "help"),
    ("what can I ask you", "help"), ("tell me your features", "help"), ("how does this work", "help"),
    # out of scope: should be rejected by the confidence threshold
    ("who won the cricket world cup in 2011", "fallback"), ("translate good night into french", "fallback"),
    ("book a flight to goa", "fallback"), ("what is the capital of australia", "fallback"),
    ("order a pizza", "fallback"), ("play the latest movie trailer", "fallback"),
    ("explain quantum computing", "fallback"), ("how is the weather in pune", "fallback"),
]
