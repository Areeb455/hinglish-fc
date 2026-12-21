"""Check generated Hinglish tool-calling examples and keep only the clean ones.

Usage:
    python validate.py raw.jsonl --today 2026-12-17 [--test test.jsonl] [--out-dir out/]

Writes out/kept.jsonl and out/rejected.jsonl (each rejected line has a "reasons" list)
and prints a summary of how many passed and the most common failure reasons.
"""
import argparse
import json
import re
import string
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

from jsonschema import Draft7Validator

HERE = Path(__file__).parent
TOOLS = {t["function"]["name"]: t["function"] for t in json.loads((HERE / "tools.json").read_text())}
VALIDATORS = {name: Draft7Validator(fn["parameters"]) for name, fn in TOOLS.items()}
CITIES = set(json.loads((HERE / "cities.json").read_text()))

DATE_FIELDS = {"date", "return_date", "check_in", "check_out"}
DATETIME_FIELDS = {"pickup_time", "datetime"}
CITY_FIELDS = {
    "search_flights": ["origin", "destination"],
    "search_trains": ["origin", "destination"],
    "search_hotels": ["city"],
    "get_weather": ["location"],
}
MONEY_FIELDS = {"max_price", "max_price_per_night"}
MONEY_HINT = re.compile(r"\d|hazaar|hazar|hzr|lakh|lac|\bk\b|₹|rs", re.I)
CASE_TYPES = {"tool_calls", "ask", "no_tool"}


def parse_date(s):
    try:
        return datetime.strptime(s, "%Y-%m-%d").date()
    except (TypeError, ValueError):
        return None


def parse_dt(s):
    try:
        return datetime.strptime(s, "%Y-%m-%dT%H:%M")
    except (TypeError, ValueError):
        return None


def check_call(call, user, today):
    """Return a list of problems with one tool call."""
    problems = []
    name = call.get("name")
    args = call.get("arguments")
    if name not in TOOLS:
        return [f"unknown tool: {name}"]
    if not isinstance(args, dict):
        return [f"{name}: arguments not an object"]

    for err in VALIDATORS[name].iter_errors(args):
        problems.append(f"{name}: schema: {err.message}")

    horizon = today + timedelta(days=365)
    for field in DATE_FIELDS & args.keys():
        d = parse_date(args[field])
        if d is None:
            problems.append(f"{name}.{field}: not YYYY-MM-DD")
        elif not today <= d <= horizon:
            problems.append(f"{name}.{field}: outside today..+1 year")
    for field in DATETIME_FIELDS & args.keys():
        dt = parse_dt(args[field])
        if dt is None:
            problems.append(f"{name}.{field}: not YYYY-MM-DDTHH:MM")
        elif not today <= dt.date() <= horizon:
            problems.append(f"{name}.{field}: outside today..+1 year")

    a, b = parse_date(args.get("check_in")), parse_date(args.get("check_out"))
    if a and b and b <= a:
        problems.append(f"{name}: check_out not after check_in")
    a, b = parse_date(args.get("date")), parse_date(args.get("return_date"))
    if a and b and b < a:
        problems.append(f"{name}: return_date before date")
    if "origin" in args and args.get("origin") == args.get("destination"):
        problems.append(f"{name}: origin equals destination")

    for field in CITY_FIELDS.get(name, []):
        v = args.get(field)
        if v is not None and v != "current_location" and v not in CITIES:
            problems.append(f"{name}.{field}: '{v}' not a canonical city")

    # Cheap guards against invented values: the value must be grounded in the message.
    low = user.lower()
    for field in MONEY_FIELDS & args.keys():
        if not MONEY_HINT.search(user):
            problems.append(f"{name}.{field}: no amount in the message")
    if name == "apply_coupon" and "code" in args:
        code = str(args["code"])
        if code != code.upper():
            problems.append("apply_coupon.code: not uppercase")
        if code.lower() not in low:
            problems.append("apply_coupon.code: not in the message")
    if name == "send_message" and "recipient" in args:
        if str(args["recipient"]).lower() not in low:
            problems.append("send_message.recipient: not in the message")
    if name == "track_order" and "order_id" in args:
        if str(args["order_id"]).lower() not in low:
            problems.append("track_order.order_id: not in the message")
    return problems


def check_example(ex, today):
    problems = []
    user = ex.get("user")
    exp = ex.get("expected")
    if not isinstance(user, str) or not user.strip():
        return ["missing user text"]
    n_words = len(user.split())
    if not 1 <= n_words <= 60:
        problems.append(f"user text length {n_words} words")
    if "{" in user or "}" in user:
        problems.append("user text contains braces")
    if not isinstance(exp, dict) or exp.get("type") not in CASE_TYPES:
        return problems + ["expected.type missing or invalid"]

    kind = exp["type"]
    if kind == "tool_calls":
        calls = exp.get("calls")
        if not isinstance(calls, list) or not calls:
            return problems + ["tool_calls: no calls"]
        for call in calls:
            problems += check_call(call, user, today)
    elif kind == "ask":
        tool = exp.get("tool")
        missing = exp.get("missing")
        if tool not in TOOLS:
            problems.append(f"ask: unknown tool {tool}")
        else:
            required = set(TOOLS[tool]["parameters"].get("required", []))
            if not isinstance(missing, list) or not missing:
                problems.append("ask: 'missing' empty")
            elif not set(missing) <= required:
                problems.append(f"ask: missing {missing} not all required args of {tool}")
        reply = exp.get("reply", "")
        if not isinstance(reply, str) or not reply.strip().endswith("?"):
            problems.append("ask: reply is not a question")
    elif kind == "no_tool":
        if not str(exp.get("reply", "")).strip():
            problems.append("no_tool: empty reply")
    return problems


def norm(text):
    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(text.split())


def shingles(text, k=5):
    t = norm(text)
    return {t[i:i + k] for i in range(max(1, len(t) - k + 1))}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input")
    ap.add_argument("--today", required=True, help="the 'today' used when generating, YYYY-MM-DD")
    ap.add_argument("--test", help="test set JSONL; training examples too close to it are dropped")
    ap.add_argument("--max-sim", type=float, default=0.7)
    ap.add_argument("--out-dir", default="out")
    args = ap.parse_args()

    today = parse_date(args.today)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    test_sh = []
    if args.test:
        for line in Path(args.test).read_text(encoding="utf-8").splitlines():
            if line.strip():
                test_sh.append(shingles(json.loads(line)["user"]))

    seen, kept, rejected, reasons = set(), [], [], Counter()
    for i, line in enumerate(Path(args.input).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            ex = json.loads(line)
        except json.JSONDecodeError:
            rejected.append({"line": i, "raw": line, "reasons": ["invalid JSON"]})
            reasons["invalid JSON"] += 1
            continue
        problems = check_example(ex, today)
        if isinstance(ex.get("user"), str):
            key = norm(ex["user"])
            if key in seen:
                problems.append("duplicate")
            seen.add(key)
            if test_sh:
                sim = max(jaccard(shingles(ex["user"]), t) for t in test_sh)
                if sim >= args.max_sim:
                    problems.append(f"too close to test set ({sim:.2f})")
        if problems:
            rejected.append({"line": i, **ex, "reasons": problems})
            for p in problems:
                reasons[re.sub(r"'[^']*'|\d+(\.\d+)?", "_", p)] += 1
        else:
            kept.append({**ex, "today": args.today})

    with open(out / "kept.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in kept)
    with open(out / "rejected.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rejected)

    total = len(kept) + len(rejected)
    print(f"kept {len(kept)} / {total}  ({len(kept) / max(total, 1):.0%})")
    for r, c in reasons.most_common(10):
        print(f"  {c:4d}  {r}")


if __name__ == "__main__":
    main()
