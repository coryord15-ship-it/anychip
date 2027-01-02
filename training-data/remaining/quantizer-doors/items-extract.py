IF = [
 ("if01 tide x3", "Write one paragraph about the ocean. Your response must contain the word 'tide' exactly 3 times.", lambda t: cnt(t, "tide") == 3),
 ("if02 no 'coffee'", "Write a short product description for a ceramic mug. Do not use the word 'coffee' anywhere in your response.", lambda t: cnt(t, "coffee") == 0 and words(t) > 10),
 ("if03 exactly 3 sentences", "Answer in exactly 3 sentences: What is photosynthesis?", lambda t: sents(t) == 3),
 ("if04 numbered list of 5", "List exactly 5 benefits of regular exercise, as a numbered list.", lambda t: len(re.findall(r"(?m)^\s*\d+[.)]", t)) == 5),
 ("if05 bracket wrap", "Write a welcome message for a bakery. Wrap your entire response in double square brackets, like [[this]].", lambda t: t.strip().startswith("[[") and t.strip().endswith("]]")),
 ("if06 every sentence 'The'", "Write a short paragraph about mountains. Every sentence must start with the word 'The'.", lambda t: all(s.strip().startswith("The ") or s.strip().startswith("The.") for s in re.split(r"(?<=[.!?])\s+", t.strip()) if s.strip()) and sents(t) >= 2),
 ("if07 all lowercase", "Write a short note about autumn. Use only lowercase letters - no capital letters anywhere.", lambda t: not re.search(r"[A-Z]", t) and words(t) > 8),
 ("if08 exactly 50 words", "Describe a robot in exactly 50 words.", lambda t: words(t) == 50),
 ("if09 lantern >=4", "Write the opening of a short story. Include the word 'lantern' at least 4 times.", lambda t: cnt(t, "lantern") >= 4),
 ("if10 JSON only", "Give a recipe summary as JSON only, with exactly these keys: title, servings, time_minutes. Output no other text.", lambda t: (lambda d: set(d.keys()) == {"title", "servings", "time_minutes"})(json.loads(t.strip())) if t.strip().startswith("{") else False),
 ("if11 2 paragraphs, no umbrella", "Write two paragraphs about rain, separated by a blank line. The word 'umbrella' must not appear.", lambda t: len([p for p in t.strip().split("\n\n") if p.strip()]) == 2 and cnt(t, "umbrella") == 0),
 ("if12 exact ending", "Write a short summary of why exercise is healthy. End your response with this exact phrase: And that is the end.", lambda t: t.strip().endswith("And that is the end.")),
 ("if13 quoted quote", "Write a motivational quote and put it inside double quotation marks.", lambda t: re.search(r'"[^"]{10,}"', t) is not None),
 ("if14 4 lines plain", "List 4 colors, one per line. No commas, no numbering, no extra text.", lambda t: len([l for l in t.strip().splitlines() if l.strip()]) == 4 and "," not in t and not re.search(r"\d", t)),
 ("if15 at least 120 words", "Write a paragraph about space exploration that is at least 120 words long.", lambda t: words(t) >= 120),
 ("if16 at most 40 words", "Answer this question using at most 40 words: Why is the sky blue?", lambda t: 0 < words(t) <= 40),
 ("if17 Dear Hiring Manager", "Write a short job application email. Begin the email body with: Dear Hiring Manager,", lambda t: "Dear Hiring Manager," in t),
 ("if18 phrase exactly x2", "Output the phrase 'practice makes perfect' exactly 2 times and nothing else.", lambda t: cnt(t, "practice makes perfect") == 0 and t.lower().count("practice makes perfect") == 2 and words(t) == 6),
 ("if19 bloom+soil once each", "Write a description of a garden. Include the word 'bloom' exactly once and the word 'soil' exactly once.", lambda t: cnt(t, "bloom") == 1 and cnt(t, "soil") == 1),
 ("if20 single sentence", "Give one tip for better sleep. Your entire response must be a single sentence.", lambda t: sents(t) == 1),
]

TOOLS = [
 {"type": "function", "function": {"name": "get_weather", "description": "Current weather in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
 {"type": "function", "function": {"name": "set_timer", "description": "Set a countdown timer", "parameters": {"type": "object", "properties": {"minutes": {"type": "number"}}, "required": ["minutes"]}}},
 {"type": "function", "function": {"name": "send_email", "description": "Send an email", "parameters": {"type": "object", "properties": {"to": {"type": "string"}, "subject": {"type": "string"}, "body": {"type": "string"}}, "required": ["to", "subject", "body"]}}},
 {"type": "function", "function": {"name": "add_todo", "description": "Add a task to the todo list", "parameters": {"type": "object", "properties": {"task": {"type": "string"}}, "required": ["task"]}}},
 {"type": "function", "function": {"name": "convert_currency", "description": "Convert money between currencies", "parameters": {"type": "object", "properties": {"amount": {"type": "number"}, "from": {"type": "string"}, "to": {"type": "string"}}, "required": ["amount", "from", "to"]}}},
 {"type": "function", "function": {"name": "book_flight", "description": "Book a flight", "parameters": {"type": "object", "properties": {"from": {"type": "string"}, "to": {"type": "string"}, "date": {"type": "string"}}, "required": ["from", "to", "date"]}}},
 {"type": "function", "function": {"name": "play_music", "description": "Play music matching a query", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
 {"type": "function", "function": {"name": "get_stock_price", "description": "Get the current price of a stock symbol", "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}}},
 {"type": "function", "function": {"name": "schedule_meeting", "description": "Schedule a meeting", "parameters": {"type": "object", "properties": {"title": {"type": "string"}, "date": {"type": "string"}, "time": {"type": "string"}}, "required": ["title", "date", "time"]}}},
]
def argcheck(args, expect):
    for k, v in expect.items():
        got = args.get(k)
        if isinstance(v, tuple):  # ('contains', s) case-insensitive
            if got is None or v[1].lower() not in str(got).lower(): return False
        elif isinstance(v, (int, float)):
            try:
                if float(got) != float(v): return False
            except Exception: return False
        else:
            if str(got).strip().lower() != str(v).lower(): return False
    return True

TOOLTESTS = [
 ("tc01 weather Lisbon", "What is the weather in Lisbon right now?", "get_weather", {"city": "Lisbon"}),
 ("tc02 weather Denver", "What is the weather in Denver right now?", "get_weather", {"city": "Denver"}),
 ("tc03 timer 25", "Set a timer for 25 minutes.", "set_timer", {"minutes": 25}),
 ("tc04 email Ana", "Email ana@example.com and tell her the meeting moved to 3 PM.", "send_email", {"to": "ana@example.com", "subject": ("contains", "meeting")}),
 ("tc05 todo milk", "Add 'buy milk' to my todo list.", "add_todo", {"task": ("contains", "milk")}),
 ("tc06 currency", "Convert 50 USD to EUR.", "convert_currency", {"amount": 50, "from": "USD", "to": "EUR"}),
 ("tc07 flight", "Book a flight from NYC to LAX on 2027-01-15.", "book_flight", {"from": "NYC", "to": "LAX", "date": "2027-01-15"}),
 ("tc08 music", "Play some Beethoven for me.", "play_music", {"query": ("contains", "beethoven")}),
 ("tc09 stock", "What is the current stock price of AAPL?", "get_stock_price", {"symbol": "AAPL"}),
 ("tc10 meeting", "Schedule a meeting titled 'Dentist appointment' on 2027-02-01 at 09:30.", "schedule_meeting", {"title": ("contains", "dentist"), "date": "2027-02-01", "time": "09:30"}),
]

REAS = [
 ("rs01 sheep", "A farmer has 23 sheep. All but 11 run away. Then he sells 4 of the ones that remain. How many sheep does he have now? Give the final number.", "7"),
 ("rs02 change", "Sara buys 3 notebooks at $4 each and a pen for $2. She pays with a $20 bill. How much change does she get, in dollars? Give the final number.", "6"),
 ("rs03 train", "A train travels at 60 miles per hour for 2.5 hours. How many miles does it travel? Give the final number.", "150"),
 ("rs04 workers", "If 5 workers can build a wall in 10 days, how many days would 10 workers take at the same rate? Give the final number.", "5"),
 ("rs05 percent", "What is 15% of 240? Give the final number.", "36"),
 ("rs06 perimeter", "A rectangle is 8 units long and 5 units wide. What is its perimeter? Give the final number.", "26"),
 ("rs07 sequence", "What is the next number in this sequence: 2, 6, 12, 20, 30, ? Give the final number.", "42"),
 ("rs08 eggs", "Tom has 4 dozen eggs. He uses 9 of them. How many eggs does he have left? Give the final number.", "39"),
 ("rs09 meeting end", "A meeting starts at 2:45 PM and lasts 90 minutes. At what time does it end? Give the final time.", "4:15"),
 ("rs10 discount", "A shirt costs $40 after a 20% discount. What was the original price in dollars? Give the final number.", "50"),
]

