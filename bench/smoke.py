import json, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
BASE, MODEL = sys.argv[1], sys.argv[2]
def call(msgs, **kw):
    body = {"model": MODEL, "messages": msgs, "temperature": 1.0, "top_p": 1.0, "max_tokens": 1500, **kw}
    t = time.time()
    r = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=900))
    dt = time.time() - t; m = r["choices"][0]["message"]; u = r.get("usage", {})
    return dt, m, u, r["choices"][0]["finish_reason"]
def show(name, res):
    dt, m, u, fin = res
    print(f"--- {name}: {dt:.1f}s finish={fin} out_tokens={u.get('completion_tokens')} -> {u.get('completion_tokens',0)/dt:.1f} tok/s")
    if m.get("tool_calls"): print("tool_calls:", [(c["function"]["name"], c["function"]["arguments"]) for c in m["tool_calls"]])
    print((m.get("content") or "")[:600])
show("arithmetic (low effort)", call([{"role": "user", "content": "What is 19 + 23? Reply with just the number."}], reasoning_effort="low"))
tool = [{"type": "function", "function": {"name": "get_fx_rate", "description": "FX rate between two currencies", "parameters": {"type": "object", "properties": {"base": {"type": "string"}, "quote": {"type": "string"}}, "required": ["base", "quote"]}}}]
show("tool call", call([{"role": "user", "content": "What's the USD to SAR exchange rate right now?"}], tools=tool, reasoning_effort="low"))
show("Arabic finance (high effort)", call([{"role": "user", "content": "اشرح باختصار الفرق بين الإيرادات المؤجلة والمصروفات المستحقة، مع مثال لشركة سعودية."}], reasoning_effort="high"))
q = [{"role": "user", "content": "Write a 300-word summary of how a lease agreement's early termination clause typically works."}]
with ThreadPoolExecutor(4) as ex:
    t = time.time(); rs = list(ex.map(lambda _: call(q, reasoning_effort="low"), range(4))); dt = time.time() - t
print(f"--- 4 users at once: total {sum(r[2].get('completion_tokens',0) for r in rs)/dt:.1f} tok/s, each ~{sum(r[2].get('completion_tokens',0)/r[0] for r in rs)/4:.1f} tok/s")
