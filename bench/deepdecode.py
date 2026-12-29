"""Decode speed with a long document already in context: deepdecode.py <approx prompt tokens>..."""
import json, time, urllib.request, random, os, sys
URL=os.environ.get("URL","http://%s/v1/chat/completions" % os.environ.get("MHOST", "localhost:8895")); MODEL=os.environ.get("MODEL","mistral-5-flash")
for n in [int(x) for x in sys.argv[1:]]:
    rnd=random.Random(time.time_ns())
    doc=" ".join("Clause %d: the parties agree that item %d shall be delivered within %d days of the order date." % (i, rnd.randint(1,9999), rnd.randint(2,90)) for i in range(n//24))
    body={"model":MODEL,"messages":[{"role":"user","content":doc+"\n\nWrite a 400-word plain-English explanation of what kind of agreement this is and the risks for the buyer."}],"max_tokens":400,"temperature":0,"stream":True,"stream_options":{"include_usage":True},"reasoning_effort":"low"}
    t0=time.time(); first=None; usage=None
    with urllib.request.urlopen(urllib.request.Request(URL,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=3600) as r:
        for line in r:
            line=line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            d=json.loads(line[5:])
            if d.get("usage"): usage=d["usage"]
            if d.get("choices") and first is None:
                dl=d["choices"][0]["delta"]
                if dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning"): first=time.time()
    t1=time.time(); ct=usage["completion_tokens"]
    print(f"context {usage['prompt_tokens']:6d}: prefill {usage['prompt_tokens']/(first-t0):5.0f} tok/s, decode {(ct-1)/(t1-first):5.1f} tok/s over {ct} tokens",flush=True)
