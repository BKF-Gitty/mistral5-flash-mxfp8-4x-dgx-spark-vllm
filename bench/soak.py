#!/usr/bin/env python3
"""Mixed-load soak: soak.py [minutes=30]. Waves of 1-6 users at once, mixing short chat, prose, Arabic,
4K-document work, JSON, tool calls, sampled (temperature 1.0) requests, and now and then one 120K-token request.
Every response is checked for an HTTP error, an empty answer or a stop other than stop/length/tool_calls.
Prints one line per wave and a final summary."""
import json, os, random, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

URL = os.environ.get("URL", "http://%s/v1/chat/completions" % os.environ.get("MHOST", "localhost:8895"))
MODEL = os.environ.get("MODEL", "mistral-5-flash")
MIN = float(sys.argv[1]) if len(sys.argv) > 1 else 30
doc = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "sample-doc.md")).read()[:12000]
tool = [{"type": "function", "function": {"name": "get_fx_rate", "description": "Get an exchange rate",
         "parameters": {"type": "object", "properties": {"base": {"type": "string"}, "quote": {"type": "string"}},
                        "required": ["base", "quote"]}}}]


def long_doc(n):
    r = random.Random()
    return " ".join("Clause %d: item %d shall be delivered within %d days of the order date." % (i, r.randint(1, 9999), r.randint(2, 90))
                    for i in range(n // 20))


KINDS = {
    "chat": lambda: ({"messages": [{"role": "user", "content": "What is %d * %d? Just the number." % (random.randint(10, 99), random.randint(10, 99))}],
                      "max_tokens": 300, "reasoning_effort": "low"}, None),
    "prose": lambda: ({"messages": [{"role": "user", "content": "Write a 500-word explanation of how %s works in a commercial lease." %
                                     random.choice(["an early termination clause", "a rent review", "a service charge", "a break option", "a guarantee"])}],
                       "max_tokens": 900}, None),
    "arabic": lambda: ({"messages": [{"role": "user", "content": "اكتب شرحاً من 400 كلمة عن %s." %
                                      random.choice(["الإيرادات المؤجلة", "ضريبة القيمة المضافة في السعودية", "عقود الإيجار التجاري", "المعيار الدولي 16"])}],
                        "max_tokens": 900}, None),
    "doc": lambda: ({"messages": [{"role": "user", "content": doc + "\n\nSummarise the document above in 8 bullet points."}], "max_tokens": 700}, None),
    "json": lambda: ({"messages": [{"role": "user", "content": doc + "\n\nReturn JSON with keys model_name, context_length, languages (list)."}],
                      "max_tokens": 600, "response_format": {"type": "json_object"}}, "json"),
    "tool": lambda: ({"messages": [{"role": "user", "content": "What's the %s to SAR rate right now?" % random.choice(["USD", "EUR", "GBP", "AED"])}],
                      "tools": tool, "max_tokens": 400, "reasoning_effort": "low"}, "tool"),
    "sampled": lambda: ({"messages": [{"role": "user", "content": "Write a short paragraph about Riyadh's office market."}],
                         "max_tokens": 500, "temperature": 1.0, "top_p": 0.95}, None),
}
WEIGHTS = {"chat": 3, "prose": 4, "arabic": 3, "doc": 2, "json": 2, "tool": 2, "sampled": 2}


def call(kind):
    if kind == "long":
        body, check = {"messages": [{"role": "user", "content": long_doc(int(os.environ.get("SOAK_LONG_TOKENS", "118000"))) + "\n\nIn 150 words: what kind of agreement is this?"}],
                       "max_tokens": 400, "reasoning_effort": "low"}, None
    else:
        body, check = KINDS[kind]()
    body = {"model": MODEL, "temperature": 0, **body}
    t0 = time.time()
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800) as r:
            d = json.loads(r.read())
    except Exception as e:  # noqa: BLE001
        return kind, False, "HTTP/conn error: %s" % str(e)[:200], time.time() - t0, 0
    ch = d["choices"][0]; msg = ch["message"]; fin = ch.get("finish_reason"); toks = d.get("usage", {}).get("completion_tokens", 0)
    content = msg.get("content") or ""
    if fin not in ("stop", "length", "tool_calls"):
        return kind, False, "finish_reason=%s" % fin, time.time() - t0, toks
    if check == "tool":
        tc = msg.get("tool_calls") or []
        if not tc or tc[0]["function"]["name"] != "get_fx_rate":
            return kind, False, "no tool call: %r" % content[:120], time.time() - t0, toks
        json.loads(tc[0]["function"]["arguments"])
    elif check == "json" and fin == "stop":
        try:
            json.loads(content)
        except Exception:  # noqa: BLE001
            return kind, False, "bad JSON: %r" % content[:120], time.time() - t0, toks
    elif fin == "stop" and not content.strip() and not (msg.get("reasoning_content") or msg.get("reasoning")):
        return kind, False, "empty answer", time.time() - t0, toks
    return kind, True, fin, time.time() - t0, toks


t_end = time.time() + MIN * 60; wave = 0; n_ok = n_bad = tot_tok = 0; bad = []
names = [k for k, w in WEIGHTS.items() for _ in range(w)]
while time.time() < t_end:
    wave += 1
    users = random.choice([1, 1, 2, 2, 3, 4, 6])
    kinds = [random.choice(names) for _ in range(users)]
    if wave % 12 == 0:
        kinds[0] = "long"
    t0 = time.time()
    with ThreadPoolExecutor(users) as ex:
        res = list(ex.map(call, kinds))
    dt = time.time() - t0
    for k, ok, why, el, toks in res:
        tot_tok += toks
        if ok:
            n_ok += 1
        else:
            n_bad += 1; bad.append((wave, k, why))
    print("wave %3d users=%d %-40s %5.1fs %6.1f tok/s  %s" % (wave, users, ",".join(kinds)[:40], dt, sum(r[4] for r in res) / dt,
          "OK" if all(r[1] for r in res) else "FAIL " + "; ".join("%s: %s" % (r[0], r[2]) for r in res if not r[1])), flush=True)
print("SOAK %d requests in %d waves over %.0f min: %d ok, %d failed, %d tokens" % (n_ok + n_bad, wave, MIN, n_ok, n_bad, tot_tok))
for b in bad:
    print("  failed wave %d %s: %s" % b)
