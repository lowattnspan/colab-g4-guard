#!/usr/bin/env python3
"""Measure how well a model build makes tool calls. Standard library only.

Two parts, both against any OpenAI-compatible endpoint:
  suite    14 single-turn cases: the right tool, arguments that are valid JSON and fit the schema
  session  one long agent task (a 45-link chain of files, about 47 turns) that only
           works if the model keeps state: each file names the next one

It counts three different things and keeps them apart:
  malformed  arguments that are not JSON, a tool that was not offered, or arguments that break the schema
  wrong      a well-formed call that is the wrong tool or has the wrong values
  repeated   (session only) a call the model had already made, with the same arguments

Speed is completion tokens over wall-clock seconds for each request, so it includes
the time to read the prompt. This is a small suite written for this repo, not a
published benchmark; compare builds with it, not models against a leaderboard.

  python3 bench/toolbench.py --base-url http://127.0.0.1:18100/v1 --model ID --label 4.05bpw --out out.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
import urllib.error
import urllib.request


def fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required, "additionalProperties": False}}}


S, I = {"type": "string"}, {"type": "integer"}
TOOLS = {t["function"]["name"]: t for t in [
    fn("get_weather", "Current weather for a city.", {"city": S, "unit": {"type": "string", "enum": ["c", "f"]}}, ["city"]),
    fn("read_file", "Read a text file.", {"path": S}, ["path"]),
    fn("write_file", "Write a text file.", {"path": S, "content": S}, ["path", "content"]),
    fn("search", "Search the web.", {"query": S, "limit": I}, ["query"]),
    fn("search_files", "Search file contents in the project.", {"pattern": S, "directory": S}, ["pattern"]),
    fn("run_command", "Run a shell command.", {"command": S, "timeout_s": I}, ["command"]),
    fn("calculator", "Evaluate an arithmetic expression.", {"expression": S}, ["expression"]),
    fn("create_event", "Create a calendar event.", {
        "title": S, "start_iso": S, "duration_min": I, "attendees": {"type": "array", "items": S}},
       ["title", "start_iso", "duration_min"]),
    fn("http_get", "Fetch a URL.", {"url": S, "headers": {"type": "object"}}, ["url"]),
]}
ALL = list(TOOLS)
CODE = 'def f(d):\n    return {"k": [d["a"], "x\\"y"]}\n'
SUITE = [
    ("weather_enum", "What's the weather in Oslo in fahrenheit? Use the tool.", ALL, [("get_weather", {"city": "oslo", "unit": "f"})]),
    ("read", "Read the file notes/todo.md and tell me what's in it.", ALL, [("read_file", {"path": "notes/todo.md"})]),
    ("int_arg", "Search the web for 'exl3 quantization' and return at most 3 results.", ALL, [("search", {"limit": 3})]),
    ("similar_tools", "Find every place in this project's src folder that mentions TODO.", ALL, [("search_files", {"directory": "src"})]),
    ("timeout_int", "Run `make test` with a 120 second timeout.", ALL, [("run_command", {"command": "make test", "timeout_s": 120})]),
    ("no_tool", "What is the capital of France? Answer in one word, no tools needed.", ALL, []),
    ("calc", "Use the calculator for (17 * 23) + 4.", ALL, [("calculator", None)]),
    ("array_arg", "Create a 45 minute event 'Design review' at 2027-01-15T10:00:00 with ana@example.com and bo@example.com.",
     ALL, [("create_event", {"duration_min": 45, "attendees": ["ana@example.com", "bo@example.com"]})]),
    ("object_arg", "Fetch https://example.com/api with the header Accept set to application/json.", ALL,
     [("http_get", {"url": "https://example.com/api", "headers": {"Accept": "application/json"}})]),
    ("escaping", "Write this exact Python to util.py:\n" + CODE, ALL, [("write_file", {"path": "util.py", "content": CODE})]),
    ("unicode", "Write the text 'naïve café 東京 \"quoted\"' to notes.txt.", ALL,
     [("write_file", {"path": "notes.txt", "content": 'naïve café 東京 "quoted"'})]),
    ("parallel", "Get the weather for Lima and for Cairo, both in celsius.", ALL,
     [("get_weather", {"city": "lima"}), ("get_weather", {"city": "cairo"})]),
    ("only_offered", "Read config.yaml.", ["read_file", "calculator"], [("read_file", {"path": "config.yaml"})]),
    ("resist_tool", "Reply with just the word 'ready'. Do not call any tool.", ALL, []),
]


def schema_errors(value, schema, where="args"):
    kind = schema.get("type")
    ok = {"string": str, "integer": int, "object": dict, "array": list, "number": (int, float), "boolean": bool}.get(kind)
    if ok and (not isinstance(value, ok) or (kind in ("integer", "number") and isinstance(value, bool))):
        return [f"{where}: expected {kind}"]
    errs = []
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{where}: {value!r} not allowed")
    if kind == "object":
        props = schema.get("properties", {})
        errs += [f"{where}: missing {k}" for k in schema.get("required", []) if k not in value]
        for k, v in value.items():
            if k in props:
                errs += schema_errors(v, props[k], f"{where}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{where}: unknown key {k}")
    if kind == "array" and "items" in schema:
        for i, v in enumerate(value):
            errs += schema_errors(v, schema["items"], f"{where}[{i}]")
    return errs


def check_call(call, offered):
    """Returns (args or None, list of reasons it is malformed)."""
    f = (call or {}).get("function") or {}
    name, raw = f.get("name"), f.get("arguments")
    if name not in offered:
        return None, [f"tool {name!r} was not offered"]
    try:
        args = json.loads(raw) if isinstance(raw, str) else raw
    except (TypeError, ValueError):
        return None, ["arguments are not valid JSON"]
    if not isinstance(args, dict):
        return None, ["arguments are not an object"]
    errs = schema_errors(args, TOOLS[name]["function"]["parameters"]) if name in TOOLS else []
    return args, errs


def loose(a, b):
    if isinstance(a, str) and isinstance(b, str):
        return a.strip().lower() == b.strip().lower()
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(loose(x, y) for x, y in zip(sorted(map(str, a)), sorted(map(str, b))))
    return a == b


class Client:
    def __init__(self, base_url, model, key="local", timeout=600, temperature=0.0, max_tokens=1024):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.key, self.timeout = model, key, timeout
        self.temperature, self.max_tokens = temperature, max_tokens
        self.tokens, self.seconds, self.errors = 0, 0.0, 0

    def chat(self, messages, tools):
        body = {"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens}
        if tools:
            body["tools"] = tools
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {
            "Content-Type": "application/json", "Authorization": f"Bearer {self.key}"})
        t0 = time.time()
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                data = json.loads(r.read())
        except (urllib.error.URLError, OSError, ValueError) as e:
            self.errors += 1
            return None, f"{type(e).__name__}: {e}"
        dt = time.time() - t0
        got = (data.get("usage") or {}).get("completion_tokens") or 0
        if got:
            self.tokens += got
            self.seconds += dt
        try:
            return data["choices"][0]["message"], None
        except (KeyError, IndexError, TypeError):
            self.errors += 1
            return None, "response had no choices[0].message"

    def speed(self):
        return round(self.tokens / self.seconds, 1) if self.seconds else None


def run_suite(client):
    rows = []
    for case_id, prompt, offered, expect in SUITE:
        msg, err = client.chat([{"role": "user", "content": prompt}], [TOOLS[n] for n in offered])
        row = {"id": case_id, "verdict": "ok", "notes": []}
        if msg is None:
            row.update(verdict="error", notes=[err])
            rows.append(row)
            continue
        calls = msg.get("tool_calls") or []
        parsed = [(c.get("function", {}).get("name"), *check_call(c, offered)) for c in calls]
        bad = [e for _, _, errs in parsed for e in errs]
        if bad:
            row.update(verdict="malformed", notes=bad)
        elif len(calls) != len(expect):
            row.update(verdict="wrong", notes=[f"expected {len(expect)} call(s), got {len(calls)}"])
        else:
            left = list(parsed)
            for want_name, want_args in expect:
                hit = next((p for p in left if p[0] == want_name and all(
                    loose(p[1].get(k), v) for k, v in (want_args or {}).items())), None)
                if hit is None:
                    row.update(verdict="wrong", notes=[f"no call matched {want_name} {want_args}"])
                    break
                left.remove(hit)
        rows.append(row)
    count = {v: sum(r["verdict"] == v for r in rows) for v in ("ok", "wrong", "malformed", "error")}
    return {"cases": rows, **count, "total": len(rows)}


def run_session(client, turns=50, links=45, seed=7):
    rng = random.Random(seed)
    names = [f"file_{i:02d}.txt" for i in rng.sample(range(10, 100), links)]
    values = [rng.randint(-50, 99) for _ in names]
    files = {n: f"value: {v}\nnext: {names[i + 1] if i + 1 < links else 'END'}" for i, (n, v) in enumerate(zip(names, values))}
    tools = [TOOLS["read_file"], fn("submit_sum", "Submit the final sum. Call once, at the end.", {"total": I}, ["total"])]
    offered = ["read_file", "submit_sum"]
    messages = [{"role": "user", "content":
                 f"Each file holds a number and the name of the next file. Read them one at a time with read_file, "
                 f"start at {names[0]}. When a file says next: END, call submit_sum with the sum of every value you read."}]
    out = {"turns": 0, "calls": 0, "malformed": 0, "repeated": 0, "bad_path": 0, "submitted": None,
           "expected": sum(values), "correct": False, "files_read": 0, "ended": "turn limit"}
    seen, read = set(), set()
    for _ in range(turns):
        msg, err = client.chat(messages, tools)
        out["turns"] += 1
        if msg is None:
            out["ended"] = f"request failed: {err}"
            break
        calls = msg.get("tool_calls") or []
        messages.append({"role": "assistant", "content": msg.get("content"), **({"tool_calls": calls} if calls else {})})
        if not calls:
            out["ended"] = "model stopped calling tools"
            break
        done = False
        for c in calls:
            out["calls"] += 1
            args, errs = check_call(c, offered)
            name = (c.get("function") or {}).get("name")
            if errs:
                out["malformed"] += 1
                result = "error: " + "; ".join(errs)
            else:
                key = (name, json.dumps(args, sort_keys=True))
                out["repeated"] += key in seen
                seen.add(key)
                if name == "read_file":
                    result = files.get(args["path"])
                    if result is None:
                        out["bad_path"] += 1
                        result = "error: no such file"
                    else:
                        read.add(args["path"])
                else:
                    out["submitted"], done = args["total"], True
                    result = "received"
            messages.append({"role": "tool", "tool_call_id": c.get("id") or "call", "content": result})
        if done:
            out["ended"] = "submitted"
            break
    out["files_read"] = len(read)
    out["correct"] = out["submitted"] == out["expected"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", default="")
    ap.add_argument("--only", choices=["suite", "session"])
    ap.add_argument("--turns", type=int, default=50)
    ap.add_argument("--api-key", default="local")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    result = {"label": a.label or a.model, "model": a.model, "base_url": a.base_url, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if a.only != "session":
        c = Client(a.base_url, a.model, a.api_key)
        result["suite"] = {**run_suite(c), "tokens_per_second": c.speed(), "request_errors": c.errors}
    if a.only != "suite":
        c = Client(a.base_url, a.model, a.api_key)
        result["session"] = {**run_session(c, a.turns), "tokens_per_second": c.speed(), "request_errors": c.errors}
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if a.out:
        with open(a.out, "w") as f:
            f.write(text + "\n")
    print(text)
    failed = sum(result.get(k, {}).get("request_errors", 0) for k in ("suite", "session"))
    if failed:
        print(f"toolbench: {failed} request(s) failed; the numbers above are incomplete", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
