You are writing training data for a small model that turns Hinglish requests into tool calls.
Write {n} examples for the batch described below. Output JSON Lines only: one JSON object per line, no commentary, no code fences.

# Batch
- Tool focus: {tool}
- Case type: {case_type}            (one of: full_call, ask_back, no_tool, two_calls, self_correction)
- Hinglish level: {level}           (light | medium | heavy, see below)
- Variation types to use: {types}   (use at least 2 per example, rotate across the batch)
- Focus for this batch: {focus}
- Today: {today}  (weekday: {weekday}), current time {now_time}

# The tools
{tools_json}

# What a user message should look like
Write like a real Indian user texting an app. Romanised Hindi mixed with English, as people actually type.
- light: mostly English with a few Hindi words. "book a cab to airport kal subah 6 baje"
- medium: an even mix. "Bglr se Goa ki flight dikha kal ki, 5k ke andar"
- heavy: mostly Hindi, short forms and typos. "bhai kl subh 6 bje airport ke liye cab kr de"

Variation types (use the ones listed in the batch):
- spelling: kal/kl, chahiye/chaiye/chahye, sasta/ssta, kitna/ktna, bhej/bhejo/bej
- word_order: Hindi order. "Goa ki flight dikha", "Delhi train kab hai"
- kar_verbs: English verb + kar/karna/karo. "book kar do", "cancel karna hai", "track karo"
- dates_times: kal, parso, aaj raat, is Friday, agle hafte Monday, 15 ko, subah 6 baje, shaam tak
- money: 5k, 5000, ₹5,000, paanch hazaar, 1.5k, "5 hazaar se kam", "under 5k", 1 lakh
- places: Bglr/Blr/Bangalore, Bombay, Gurgaon, "airport", "ghar", "office", "station", landmarks
- constraints: non-stop chahiye, IndiGo nahi, AC wala, 2 log, window seat
- comparatives: sabse sasta, sabse jaldi, accha rating wala, budget mein
- fillers: bhai, yaar, zara, please/plz/pls, "ek kaam kar", "sun"
- texting: no punctuation, all lowercase, emoji, "asap", "fr"
- script_mix: one or two Devanagari words inside romanised text. "कल ki flight Goa"

Do not reuse the exact example sentences above. Vary length (3 to 25 words), vary which details are given, vary city pairs and products.

Style mix inside EVERY batch (real users text like this):
- At least 40% short messages of 3 to 8 words that give ONLY the required details ("ghar se office auto", "kl blr goa flight").
- At least 50% all lowercase with no full stop. Use short forms and typos often: kl, krna, h, plz, bhej, flght, tkt, hotl.
- At most 20% long, polite, complete sentences.
- Do not start most messages the same way. Vary the order: place first, time first, action first.
- Optional details (time, vehicle type, class, price) appear in only about half the examples.

# How to fill in the answer
Resolve everything to the fixed formats. Use today's date given above.
- Dates: YYYY-MM-DD. kal = today+1, parso = today+2, aaj = today. "is Friday"/"Friday ko" = the nearest upcoming Friday (today counts if today is Friday and it is still before evening). "agle hafte Monday" = Monday of next calendar week. "15 ko" = the 15th of this month if not yet passed, else next month. Do NOT use the ambiguous bare "agle Friday".
- Date-times: YYYY-MM-DDTHH:MM, 24-hour. subah 6 = 06:00, shaam 6 = 18:00, raat 10 = 22:00, dopahar 2 = 14:00.
- time_of_day: subah = morning, dopahar = afternoon, shaam = evening, raat = night.
- Money: plain number in INR. 5k = 5000, 1.5k = 1500, paanch hazaar = 5000, 1 lakh = 100000.
- Cities: always the canonical name from this list: {cities}
- "AC wala" train with no tier = 3A. "sleeper" = SL. "chair car" = CC.
- Hotel stays: "2 raat" / "2 night" / "2 din" all mean check_out = check_in + 2 days. "ek raat" for kal: check_in = kal, check_out = kal + 1.
- Dates in a month that has already passed this year (e.g. "5 jan" when today is in December) belong to NEXT year.
- If the user names a cab pickup ("MG Road se", "ghar se"), use it. Only use "current_location" when no pickup is said.
- A cab, auto or bike request is book_cab, never get_directions, even if it says "jaana hai" or "ke liye".
- Old and short city names always become the canonical name: Bombay -> Mumbai, Bangalore/Blr/Bglr -> Bengaluru, Calcutta/CCU -> Kolkata, Madras/MAA -> Chennai, Vizag -> Visakhapatnam, Mysore -> Mysuru, Gurgaon -> Gurugram, Poona -> Pune, Trivandrum -> Thiruvananthapuram, Cochin -> Kochi, Mangalore -> Mangaluru, Benaras/Banaras/Kashi -> Varanasi, DEL -> Delhi, BOM -> Mumbai, HYD -> Hyderabad.
- Train words: sleeper/SL -> SL; 3AC/third AC/AC wala (no tier) -> 3A; 2AC -> 2A; first AC/1AC -> 1A; chair car/CC -> CC; executive chair -> EC; 2nd sitting/general sitting/2S -> 2S. Shatabdi, Rajdhani, Vande Bharat, Duronto, Garib Rath are trains (search_trains).
- Sort words: sasta/sabse sasta/cheapest -> price; sabse jaldi/fast/kam time -> duration; achhi rating/best rated -> rating; "X ke paas" -> distance.
- Time words: subah -> morning, dopahar -> afternoon, shaam -> evening, raat -> night.
- "abhi", "jaldi", "turant", "asap" for a cab mean right now: leave pickup_time OUT. Never invent a time.
- A vehicle word (cab, auto, bike, sedan, suv, taxi) means book_cab, even if the place is a station or airport.
- Order tracking with only a platform or an item ("amazon wala parcel", "myntra ke shoes") -> call track_order with what is given; never ask for an order ID. Complaints like "40 min ho gaye" are not arguments.
- Never fill a missing required detail with a guess (no default city, no "current_location" for flights or trains, no today's date when no date is said). If a required detail is missing, the case is ask_back.
- Only include optional arguments the user actually asked for. Never invent details.
- Cab pickup not given: use "current_location" (do not ask). Only a missing drop needs an ask_back.
- Places inside a city (pickup, drop, directions): copy them as the user wrote them ("ghar", "airport", "MG Road").
- Coupon codes: uppercase, exactly as given.
- Reminder and message text: short and faithful. Reminder text in plain English ("call mom"); message text keeps the user's own words.

# Output format, one object per line
full_call:
{"user": "...", "expected": {"type": "tool_calls", "calls": [{"name": "search_flights", "arguments": {"origin": "Bengaluru", "destination": "Goa", "date": "2026-12-18", "max_price": 5000}}]}, "types": ["places", "money"], "level": "medium"}

two_calls (two separate requests in one message):
{"user": "...", "expected": {"type": "tool_calls", "calls": [{...}, {...}]}, "types": [...], "level": "..."}

self_correction (the user changes a detail mid-message; only the final value counts):
{"user": "kal ki nahi nahi parso ki flight Delhi se Jaipur", "expected": {"type": "tool_calls", "calls": [{...date = today+2...}]}, "types": ["dates_times", "self_correction"], "level": "medium"}

ask_back (a required argument is missing; reply with one short Hinglish question asking only for what is missing):
{"user": "cab book kar do", "expected": {"type": "ask", "tool": "book_cab", "missing": ["drop"], "reply": "Kahan jaana hai?"}, "types": [...], "level": "..."}

no_tool (chit-chat or a question no tool can answer; reply briefly, no tool call):
{"user": "Goa December mein kaisa hota hai?", "expected": {"type": "no_tool", "reply": "..."}, "types": [...], "level": "..."}

Check every example before you write it: the user message and the expected answer must agree exactly, every required argument must be present (unless the case is ask_back), and every value must follow the formats above.
