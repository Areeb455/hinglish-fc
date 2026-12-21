"""Score model outputs against a test set.

Usage:
    python eval/score.py test/hand_written.jsonl preds.jsonl [--model-name qwen3-1.7b] [--report report.md]

preds.jsonl has one line per test example: {"id": "hw001", "raw": "<the model's raw output text>"}
Tool calls are read from Qwen-style <tool_call>{...}</tool_call> blocks, or from the
<function=name><parameter=key>value</parameter></function> format.
"""
import argparse
import ast
import json
import re
from collections import defaultdict
from pathlib import Path

TOOLS = {t["function"]["name"] for t in json.loads((Path(__file__).parent.parent / "tools.json").read_text())}

ARG_GROUPS = {
    "dates": {"date", "return_date", "check_in", "check_out"},
    "times": {"pickup_time", "datetime"},
    "money": {"max_price", "max_price_per_night"},
    "places": {"origin", "destination", "city", "location", "pickup", "drop"},
}


def arg_group(name):
    for g, names in ARG_GROUPS.items():
        if name in names:
            return g
    return "other"


# ---------- parsing ----------

def _coerce(v):
    """Turn a parameter value written as text back into its real type."""
    v = v.strip()
    try:
        return json.loads(v)
    except (json.JSONDecodeError, ValueError):
        pass
    if v in ("True", "False", "None"):
        return {"True": True, "False": False, "None": None}[v]
    try:
        return ast.literal_eval(v)  # e.g. ['IndiGo'] written Python-style
    except (ValueError, SyntaxError):
        return v


def parse_output(raw):
    """Return (kind, calls, parse_ok). kind is tool_calls | ask | no_tool."""
    raw = raw or ""
    raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.S)
    calls, parse_ok = [], True

    for block in re.findall(r"<tool_call>(.*?)(?:</tool_call>|$)", raw, flags=re.S):
        block = block.strip()
        if not block:
            continue
        fn = re.search(r"<function=([\w\-]+)>(.*?)(?:</function>|$)", block, flags=re.S)
        if fn:
            params = dict(
                (k, _coerce(v)) for k, v in re.findall(r"<parameter=([\w\-]+)>(.*?)</parameter>", fn.group(2), flags=re.S)
            )
            calls.append({"name": fn.group(1), "arguments": params})
            continue
        try:
            obj = json.loads(block)
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            calls.append({"name": obj.get("name"), "arguments": args if isinstance(args, dict) else {}})
        except (json.JSONDecodeError, AttributeError):
            parse_ok = False

    if calls or not parse_ok:
        return "tool_calls", calls, parse_ok
    text = re.sub(r"<[^>]+>", "", raw).strip()
    return ("ask" if "?" in text else "no_tool"), [], True


# ---------- matching ----------

def norm_value(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, list):
        return frozenset(norm_value(x) for x in v)
    if isinstance(v, str):
        s = " ".join(v.strip().lower().split())
        try:
            return float(s)
        except ValueError:
            return s
    return json.dumps(v, sort_keys=True)


# Free-text spots inside a city ("airport", "MG Road", "ghar"): a fuller answer that
# contains the user's words counts ("airport" -> "Bengaluru Airport"). City names stay exact.
LOOSE_PLACES = {("book_cab", "pickup"), ("book_cab", "drop"),
                ("get_directions", "origin"), ("get_directions", "destination")}


def values_match(tool, key, got, want):
    if norm_value(got) == norm_value(want):
        return True
    if (tool, key) in LOOSE_PLACES and isinstance(got, str) and isinstance(want, str):
        g, w = norm_value(got), norm_value(want)
        if isinstance(g, str) and isinstance(w, str) and w != "current_location" and g != "current_location":
            return w in g or g in w
    return False


def pair_calls(expected, predicted):
    """Pair each expected call with at most one predicted call of the same name."""
    left = list(predicted)
    pairs = []
    for e in expected:
        match = next((p for p in left if p.get("name") == e["name"]), None)
        if match is not None:
            left.remove(match)
        pairs.append((e, match))
    return pairs, left


# ---------- scoring ----------

def score(test, preds):
    m = defaultdict(lambda: [0, 0])  # metric -> [hits, total]
    per_cat = defaultdict(lambda: [0, 0])
    failures = []

    def add(key, ok):
        m[key][0] += int(ok)
        m[key][1] += 1

    for ex in test:
        exp = ex["expected"]
        raw = preds.get(ex["id"], "")
        kind, calls, parse_ok = parse_output(raw)

        if exp["type"] == "tool_calls":
            decision_ok = kind == "tool_calls"
        elif exp["type"] == "ask":
            decision_ok = kind == "ask"  # no tool call, and the reply asks a question
        else:
            decision_ok = kind != "tool_calls"  # any plain reply is fine
        add("decision", decision_ok)

        if kind == "tool_calls":
            valid = parse_ok and all(c.get("name") in TOOLS for c in calls)
            add("valid_output", valid)

        exact = decision_ok
        if exp["type"] == "tool_calls":
            exp_calls = exp["calls"]
            names_ok = sorted(c["name"] for c in exp_calls) == sorted(c.get("name") for c in calls)
            add("right_function", names_ok)
            exact = exact and names_ok
            pairs, extra_calls = pair_calls(exp_calls, calls)
            exact = exact and not extra_calls
            for e, p in pairs:
                p_args = (p or {}).get("arguments", {}) or {}
                for k, v in e["arguments"].items():
                    ok = p is not None and k in p_args and values_match(e["name"], k, p_args[k], v)
                    add(f"arg:{arg_group(k)}", ok)
                    add("arg:all", ok)
                    exact = exact and ok
                extra = [k for k in p_args if k not in e["arguments"]]
                add("no_invented_args", not extra)
                exact = exact and not extra
        elif exp["type"] == "ask":
            add("ask_back_correct", decision_ok)
        else:
            add("no_tool_correct", decision_ok)

        add("exact", exact)
        per_cat[ex.get("category", "?")][0] += int(exact)
        per_cat[ex.get("category", "?")][1] += 1
        if not exact:
            failures.append({"id": ex["id"], "user": ex["user"], "expected": exp, "got_kind": kind, "got_calls": calls, "raw": raw[:400]})

    return m, per_cat, failures


def pct(h, t):
    return f"{100 * h / t:.1f}% ({h}/{t})" if t else "n/a"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("test")
    ap.add_argument("preds")
    ap.add_argument("--model-name", default="model")
    ap.add_argument("--report")
    a = ap.parse_args()

    test = [json.loads(l) for l in Path(a.test).read_text(encoding="utf-8").splitlines() if l.strip()]
    preds = {}
    for l in Path(a.preds).read_text(encoding="utf-8").splitlines():
        if l.strip():
            p = json.loads(l)
            preds[p["id"]] = p.get("raw", "")

    m, per_cat, failures = score(test, preds)
    order = ["exact", "decision", "valid_output", "right_function", "arg:all", "arg:dates", "arg:times",
             "arg:money", "arg:places", "arg:other", "no_invented_args", "ask_back_correct", "no_tool_correct"]
    labels = {
        "exact": "Whole answer exactly right",
        "decision": "Right choice: call / ask / no tool",
        "valid_output": "Valid tool-call output",
        "right_function": "Right function(s)",
        "arg:all": "Arguments right (all)",
        "arg:dates": "  dates",
        "arg:times": "  date-times",
        "arg:money": "  money",
        "arg:places": "  places",
        "arg:other": "  other",
        "no_invented_args": "No invented arguments",
        "ask_back_correct": "Asks back when info missing",
        "no_tool_correct": "No tool when none needed",
    }
    lines = [f"## {a.model_name} on {Path(a.test).name}", "", "| Measure | Score |", "| --- | --- |"]
    lines += [f"| {labels[k]} | {pct(*m[k])} |" for k in order if k in m]
    lines += ["", "| Category | Exactly right |", "| --- | --- |"]
    lines += [f"| {c} | {pct(*v)} |" for c, v in sorted(per_cat.items())]
    report = "\n".join(lines)
    print(report)

    if a.report:
        Path(a.report).write_text(report + "\n", encoding="utf-8")
        fail_path = Path(a.report).with_suffix(".failures.jsonl")
        with open(fail_path, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in failures)
        print(f"\nwrote {a.report} and {fail_path} ({len(failures)} failures)")


if __name__ == "__main__":
    main()
