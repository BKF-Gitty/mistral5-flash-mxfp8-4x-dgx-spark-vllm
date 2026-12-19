#!/usr/bin/env python3
"""Long-context check: longctx.py <approx prompt tokens>...

For each size, builds a fresh contract-like document, plants three facts at 10%, 50% and 90% of its length, and asks
for all three back plus a short summary. Reports prompt tokens, time to first token (prefill speed), decode speed
over the answer, and whether each planted fact came back. Greedy, low reasoning effort. Exit code 1 if a fact is missed."""
import json, os, random, sys, time, urllib.request

URL = os.environ.get("URL", "http://%s/v1/chat/completions" % os.environ.get("MHOST", "localhost:8895"))
MODEL = os.environ.get("MODEL", "mistral-5-flash")
failed = 0
for n in [int(x) for x in sys.argv[1:]]:
    rnd = random.Random(time.time_ns())
    clauses = ["Clause %d: the parties agree that item %d shall be delivered within %d days of the order date." %
               (i, rnd.randint(1, 9999), rnd.randint(2, 90)) for i in range(n // 24)]
    codes = {v: "%s-%05d" % (rnd.choice(["KESTREL", "MARLIN", "OSPREY", "CONDOR", "HERON"]), rnd.randint(0, 99999)) for v in "ABC"}
    for frac, v in ((0.1, "A"), (0.5, "B"), (0.9, "C")):
        clauses.insert(int(len(clauses) * frac), "Special clause: the release code for escrow account %s is %s." % (v, codes[v]))
    prompt = " ".join(clauses) + ("\n\nWhat are the release codes for escrow accounts A, B and C? Answer on one line as "
                                  "A=..., B=..., C=... and then write a 200-word plain-English summary of this agreement.")
    body = {"model": MODEL, "messages": [{"role": "user", "content": prompt}], "max_tokens": 600, "temperature": 0,
            "stream": True, "stream_options": {"include_usage": True}, "reasoning_effort": "low"}
    t0 = time.time(); first = None; usage = None; text = []
    try:
        with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=5400) as r:
            for line in r:
                line = line.decode().strip()
                if not line.startswith("data:") or line.endswith("[DONE]"):
                    continue
                d = json.loads(line[5:])
                if d.get("usage"):
                    usage = d["usage"]
                if d.get("choices"):
                    dl = d["choices"][0]["delta"]; s = dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")
                    if s:
                        text.append(s); first = first or time.time()
    except Exception as e:  # noqa: BLE001
        print("context ~%d: ERROR %s" % (n, str(e)[:300]), flush=True); failed += 1; continue
    t1 = time.time(); pt, ct = usage["prompt_tokens"], usage["completion_tokens"]; out = "".join(text)
    hits = [v for v in "ABC" if codes[v] in out]
    print("context %7d: prefill %5.0f tok/s (%.0f s), decode %5.1f tok/s over %d tokens, recall %d/3 %s" %
          (pt, pt / (first - t0), first - t0, (ct - 1) / (t1 - first) if ct > 1 else 0, ct, len(hits),
           "" if len(hits) == 3 else "MISSED " + ",".join(v + "=" + codes[v] for v in "ABC" if v not in hits)), flush=True)
    failed += len(hits) < 3
sys.exit(1 if failed else 0)
