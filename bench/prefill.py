import json, time, urllib.request, random, os, sys
URL=os.environ.get("URL","http://%s/v1/chat/completions" % os.environ.get("MHOST", "localhost:8895")); MODEL=os.environ.get("MODEL","mistral-5-flash")
def ttft(n):
    random.seed(time.time_ns())
    words=" ".join(f"item{random.randint(0,10**9)} costs {random.randint(1,999)} riyals;" for _ in range(n//9))
    body={"model":MODEL,"messages":[{"role":"user","content":words+"\nHow many items? One word."}],"max_tokens":1,"temperature":0,"reasoning_effort":"low"}
    t=time.time(); r=json.load(urllib.request.urlopen(urllib.request.Request(URL,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=1800)); dt=time.time()-t
    return r["usage"]["prompt_tokens"], dt
ttft(2000)  # warm-up
for n in [int(x) for x in (sys.argv[1:] or ["8000","30000","60000"])]:
    pt,dt=ttft(n); print(f"prefill {pt:6d} tokens in {dt:6.2f}s -> {pt/dt:6.0f} tok/s",flush=True)
