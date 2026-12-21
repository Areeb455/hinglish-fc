"""Generate Hinglish tool-calling training data in batches, checking every example.

Works with any OpenAI-compatible chat API (Gemini, Groq, OpenRouter, Together, a local vLLM...).
Use a DIFFERENT model family from the one that wrote the test set.

Usage:
    export LLM_API_KEY=...
    python generate.py --base-url https://api.groq.com/openai/v1 --model <model-name> --n-total 3000

    python generate.py --dry-run            # print one filled-in prompt and the batch plan, call nothing

Output (resumable: re-running skips batches already done):
    raw/batch_XXXX.jsonl     the model's raw answer for each batch
    data/train_kept.jsonl    every example that passed all checks
    data/rejected.jsonl      every example that failed, with reasons
"""
import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from validate import check_example, jaccard, norm, shingles

HERE = Path(__file__).parent
TOOLS_RAW = json.loads((HERE / "tools.json").read_text())
TOOLS = {t["function"]["name"]: t["function"] for t in TOOLS_RAW}
CITIES = json.loads((HERE / "cities.json").read_text())
PROMPT = (HERE / "gen_prompt.md").read_text()

CASE_MIX = {"full_call": 0.70, "ask_back": 0.10, "no_tool": 0.10, "two_calls": 0.05, "self_correction": 0.05}
LEVEL_MIX = {"light": 0.30, "medium": 0.50, "heavy": 0.20}
VARIATION_TYPES = ["spelling", "word_order", "kar_verbs", "dates_times", "money", "places",
                   "constraints", "comparatives", "fillers", "texting", "script_mix"]
# Tools that have required arguments (only these can produce an ask_back).
ASKABLE = [n for n, f in TOOLS.items() if f["parameters"].get("required")]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------- planning ----------

def pick(rng, mix):
    return rng.choices(list(mix), weights=list(mix.values()))[0]


def focus_types(rng):
    """2-4 variation types, leaning on what the baseline models got wrong most: dates and places."""
    types = rng.sample(VARIATION_TYPES, rng.randint(2, 4))
    for t, share in (("dates_times", 0.6), ("places", 0.5)):
        if t not in types and rng.random() < share:
            types[rng.randrange(len(types))] = t
    return list(dict.fromkeys(types))


# Round 2: batches aimed at the mistakes the round-1 model made on the test set.
# Each entry: (case_type, tools to rotate through, focus text, force a late-December "today").
ROUND2_FOCUS = [
    ("ask_back", ["search_flights", "search_trains"],
     "The user gives the DESTINATION but not the origin, or the route but not the date. Ask only for what is missing. Never guess a city or a date.", False),
    ("ask_back", ["search_hotels"],
     "The user gives the city but no dates, or dates but no city, or only a number of nights. Ask only for what is missing.", False),
    ("ask_back", ["compare_prices", "apply_coupon", "send_message", "set_reminder"],
     "The user names the action but not the item: compare without a product, coupon without a code, message without the text or the person, reminder without a time.", False),
    ("ask_back", ["book_cab", "get_directions", "search_trains"],
     "The user gives a start point or a time but not where to go. Ask where to go.", False),
    ("full_call", ["search_flights", "search_trains", "search_hotels", "get_weather"],
     "Use old or short city names and airport codes (Bombay, Bangalore, Bglr, Calcutta, CCU, Madras, Vizag, Mysore, Gurgaon, Poona, Trivandrum, Cochin, Mangalore, Benaras, BOM, DEL, HYD). The answer always uses the canonical name.", False),
    ("full_call", ["search_hotels"],
     "Hotel stays phrased as 'X se N raat', 'X se Y tak', 'X to Y', 'N din', 'ek raat', 'kal se', 'parso se'. check_in is the start date said, check_out = check_in + nights. Include stays that cross a month end.", False),
    ("full_call", ["search_hotels", "search_flights", "search_trains"],
     "Dates in January to March said while today is in late December ('5 jan', '2 feb ko', '1 Jan se 3 Jan'). They belong to NEXT year.", True),
    ("full_call", ["search_trains"],
     "Train class words (sleeper, 3AC, AC wala, 2AC, first AC, chair car, 2nd sitting, general) and train names (Shatabdi, Rajdhani, Vande Bharat, Duronto). Always fill travel_class when a class word is said.", False),
    ("full_call", ["search_flights", "search_trains", "search_hotels"],
     "Sort and time words: sasta/sabse sasta -> price, sabse jaldi/fast -> duration, achhi rating -> rating, 'X ke paas' -> distance, subah/dopahar/shaam/raat -> time_of_day. Always fill them when said.", False),
    ("full_call", ["book_cab"],
     "Cabs for right now ('abhi', 'jaldi', 'turant', 'asap', emergencies): NO pickup_time. Also 'station/airport jana hai' with a vehicle word (sedan, auto, bike, cab, taxi) is book_cab, never search_trains or get_directions.", False),
    ("full_call", ["track_order"],
     "Tracking with only a platform or an item ('amazon wala parcel', 'myntra ke shoes kab aayenge', 'zepto order nahi aaya', complaints like '40 min ho gaye'). Call track_order with only what is given; complaints are not arguments.", False),
]
ROUND2_REPEATS = {0: 2, 1: 2, 2: 1, 3: 1, 4: 2, 5: 2, 6: 1, 7: 1, 8: 1, 9: 1, 10: 1}  # batches per focus entry


def plan_round2(batch_size, seed):
    rng = random.Random(seed)
    plans, i = [], 0
    for k, (case, tools, focus, late_dec) in enumerate(ROUND2_FOCUS):
        for r in range(ROUND2_REPEATS[k]):
            if late_dec:
                today = date(2026, 12, rng.randint(15, 31))
            else:
                today = date(2026, 12, 1) + timedelta(days=rng.randrange(0, 240))
            plans.append({
                "batch": i, "case_type": case, "tool": " / ".join(tools),
                "level": pick(rng, LEVEL_MIX), "types": focus_types(rng), "focus": focus,
                "today": today.isoformat(), "weekday": WEEKDAYS[today.weekday()],
                "now_time": f"{rng.randint(7, 22):02d}:{rng.choice(['00', '15', '30', '45'])}",
            })
            i += 1
    return plans


def plan_batches(n_total, batch_size, seed):
    rng = random.Random(seed)
    start = date(2026, 12, 1)
    plans = []
    for i in range((n_total + batch_size - 1) // batch_size):
        case = pick(rng, CASE_MIX)
        if case == "no_tool":
            tool = "none (no tool fits; the user chats or asks a general question about travel or shopping)"
        elif case == "ask_back":
            tool = rng.choice(ASKABLE)
        elif case == "two_calls":
            tool = " + ".join(rng.sample(list(TOOLS), 2))
        else:
            tool = rng.choice(list(TOOLS))
        today = start + timedelta(days=rng.randrange(0, 240))  # Dec 2026 .. Jul 2027
        plans.append({
            "batch": i,
            "case_type": case,
            "tool": tool,
            "level": pick(rng, LEVEL_MIX),
            "types": focus_types(rng),
            "today": today.isoformat(),
            "weekday": WEEKDAYS[today.weekday()],
            "now_time": f"{rng.randint(7, 22):02d}:{rng.choice(['00', '15', '30', '45'])}",
        })
    return plans


def fill_prompt(plan, n):
    return (PROMPT.replace("{n}", str(n))
            .replace("{tool}", plan["tool"])
            .replace("{case_type}", plan["case_type"])
            .replace("{level}", plan["level"])
            .replace("{types}", ", ".join(plan["types"]))
            .replace("{focus}", plan.get("focus", "none (general mix)"))
            .replace("{today}", plan["today"])
            .replace("{weekday}", plan["weekday"])
            .replace("{now_time}", plan["now_time"])
            .replace("{tools_json}", json.dumps(TOOLS_RAW, ensure_ascii=False))
            .replace("{cities}", ", ".join(CITIES)))


# ---------- calling the model ----------

def call_llm(base_url, api_key, model, prompt, temperature, retries=10):
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
    }).encode()
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"}
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=180) as r:
                return json.loads(r.read())["choices"][0]["message"]["content"] or ""
        except urllib.error.HTTPError as e:
            wait = 2 ** attempt * (10 if e.code == 429 else 2)
            print(f"  HTTP {e.code}; retrying in {wait}s: {e.read()[:200]!r}")
            time.sleep(wait)
        except (urllib.error.URLError, TimeoutError, KeyError) as e:
            wait = 2 ** attempt * 2
            print(f"  {type(e).__name__}: {e}; retrying in {wait}s")
            time.sleep(wait)
    raise RuntimeError("model call failed after retries")


def parse_lines(text):
    text = re.sub(r"```(?:json|jsonl)?", "", text)
    out = []
    for line in text.splitlines():
        line = line.strip().rstrip(",")
        if line.startswith("{"):
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                out.append({"_unparsed": line})
    return out


# ---------- checking ----------

def unwrap_arguments(ex):
    """Some models write tool arguments as a JSON string; turn it back into an object."""
    for call in (ex.get("expected") or {}).get("calls") or []:
        if "arguments" not in call:  # flattened: {"name": ..., "origin": ..., ...}
            extra = {k: v for k, v in call.items() if k not in ("name", "type", "id")}
            for k in extra:
                call.pop(k)
            call["arguments"] = extra
        args = call.get("arguments")
        if isinstance(args, str):
            try:
                call["arguments"] = json.loads(args)
            except json.JSONDecodeError:
                pass
    return ex


def matches_batch(ex, plan):
    """The example must be the kind the batch asked for."""
    exp = ex.get("expected") or {}
    kind, case = exp.get("type"), plan["case_type"]
    calls = exp.get("calls") or []
    if case == "no_tool":
        return [] if kind == "no_tool" else [f"batch wanted no_tool, got {kind}"]
    if case == "ask_back":
        if kind != "ask":
            return [f"batch wanted ask, got {kind}"]
        return [] if exp.get("tool") in plan["tool"].split(" / ") else [f"ask for wrong tool {exp.get('tool')}"]
    if kind != "tool_calls":
        return [f"batch wanted tool_calls, got {kind}"]
    if case == "two_calls":
        want = sorted(plan["tool"].split(" + "))
        got = sorted(c.get("name") for c in calls)
        return [] if got == want else [f"two_calls wanted {want}, got {got}"]
    if len(calls) != 1:
        return [f"{case} wanted 1 call, got {len(calls)}"]
    allowed = plan["tool"].split(" / ")
    return [] if calls[0].get("name") in allowed else [f"wrong tool {calls[0].get('name')}"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default=os.environ.get("LLM_BASE_URL"))
    ap.add_argument("--model", default=os.environ.get("LLM_MODEL"))
    ap.add_argument("--n-total", type=int, default=3000, help="examples to request (expect ~70-85%% to pass)")
    ap.add_argument("--batch-size", type=int, default=20)
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--test", nargs="*", default=["test/hand_written.jsonl"], help="test files to keep away from")
    ap.add_argument("--max-sim", type=float, default=0.7)
    ap.add_argument("--sleep", type=float, default=1.0, help="seconds between calls (free tiers rate-limit)")
    ap.add_argument("--round", type=int, default=1, help="1 = general mix; 2 = batches aimed at round-1 mistakes")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    plans = plan_round2(a.batch_size, a.seed + 100) if a.round == 2 else plan_batches(a.n_total, a.batch_size, a.seed)
    print(f"{len(plans)} batches of {a.batch_size}")
    print("cases:", dict(Counter(p["case_type"] for p in plans)))
    print("levels:", dict(Counter(p["level"] for p in plans)))
    if a.dry_run:
        print("\n" + "=" * 80 + "\n" + fill_prompt(plans[0], a.batch_size))
        return

    api_key = os.environ.get("LLM_API_KEY")
    if not (a.base_url and a.model and api_key):
        raise SystemExit("Set --base-url, --model and the LLM_API_KEY environment variable.")

    suffix = "" if a.round == 1 else f"_r{a.round}"
    raw_dir, data_dir = HERE / f"raw{suffix}", HERE / "data"
    raw_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    test_sh = []
    for tf in a.test:
        if Path(tf).exists():
            test_sh += [shingles(json.loads(l)["user"]) for l in Path(tf).read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"keeping away from {len(test_sh)} test examples")

    for plan in plans:
        path = raw_dir / f"batch_{plan['batch']:04d}.jsonl"
        if path.exists():
            continue
        text = call_llm(a.base_url, api_key, a.model, fill_prompt(plan, a.batch_size), a.temperature)
        path.write_text(json.dumps({"plan": plan, "text": text}, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"batch {plan['batch'] + 1}/{len(plans)} ({plan['case_type']}, {plan['tool'][:40]})")
        time.sleep(a.sleep)

    # Check everything from scratch each run, so a fixed checker re-applies to old batches.
    seen, kept, rejected, reasons = set(), [], [], Counter()
    for path in sorted(raw_dir.glob("batch_*.jsonl")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        plan = rec["plan"]
        today = date.fromisoformat(plan["today"])
        for ex in parse_lines(rec["text"]):
            if "_unparsed" in ex:
                problems = ["invalid JSON"]
            else:
                ex = unwrap_arguments(ex)
                problems = check_example(ex, today) + matches_batch(ex, plan)
                key = norm(ex.get("user", ""))
                if key in seen:
                    problems.append("duplicate")
                if test_sh and ex.get("user"):
                    sim = max(jaccard(shingles(ex["user"]), t) for t in test_sh)
                    if sim >= a.max_sim:
                        problems.append("too close to test set")
            meta = {"batch": plan["batch"], "case": plan["case_type"], "level": plan["level"],
                    "today": plan["today"], "weekday": plan["weekday"], "now_time": plan["now_time"]}
            if problems:
                rejected.append({**meta, **ex, "reasons": problems})
                for p in problems:
                    reasons[re.sub(r"'[^']*'|\[[^\]]*\]|\d+(\.\d+)?", "_", p)] += 1
            else:
                seen.add(norm(ex["user"]))  # only kept examples count as duplicates
                kept.append({**meta, "user": ex["user"], "expected": ex["expected"]})

    with open(data_dir / f"train_kept{suffix}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in kept)
    with open(data_dir / f"rejected{suffix}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rejected)

    total = len(kept) + len(rejected)
    print(f"\nkept {len(kept)} / {total} ({len(kept) / max(total, 1):.0%})")
    print("kept by case:", dict(Counter(x["case"] for x in kept)))
    print("top rejection reasons:")
    for r, c in reasons.most_common(12):
        print(f"  {c:5d}  {r}")


if __name__ == "__main__":
    main()
