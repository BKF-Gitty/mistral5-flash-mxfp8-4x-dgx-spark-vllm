import json, time, urllib.request, sys, os
URL=os.environ.get("URL","http://%s/v1/chat/completions" % os.environ.get("MHOST", "localhost:8895")); MODEL=os.environ.get("MODEL","mistral-5-flash")
def stream(msgs, max_tokens, **kw):
    body={"model":MODEL,"messages":msgs,"max_tokens":max_tokens,"temperature":0,"stream":True,"stream_options":{"include_usage":True},**kw}
    req=urllib.request.Request(URL,json.dumps(body).encode(),{"Content-Type":"application/json"})
    t0=time.time(); first=None; usage=None; text=[]
    with urllib.request.urlopen(req,timeout=1800) as r:
        for line in r:
            line=line.decode().strip()
            if not line.startswith("data:") or line.endswith("[DONE]"): continue
            d=json.loads(line[5:])
            if d.get("usage"): usage=d["usage"]
            if d.get("choices"):
                dl=d["choices"][0]["delta"]; s=dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")
                if s:
                    text.append(s)
                    if first is None: first=time.time()
    t1=time.time(); ct=usage["completion_tokens"]
    return usage["prompt_tokens"], ct, first-t0, (ct-1)/(t1-first) if ct>1 else 0, "".join(text)
doc=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"data", "sample-doc.md")).read()[:12000]
cases=[("prose",[{"role":"user","content":"Write a detailed 600-word explanation of how commercial lease early termination clauses work."}]),
 ("arabic",[{"role":"user","content":"اكتب شرحاً مفصلاً من 500 كلمة عن الفرق بين الإيرادات المؤجلة والمصروفات المستحقة."}]),
 ("doc-extract",[{"role":"user","content":doc+"\n\nFrom the document above, copy out every sentence that mentions RoCE or NCCL, word for word, as a bulleted list. Then list every script or file name that appears (names ending in .sh, .py, .md or .patch), verbatim."}]),
 ("doc-json",[{"role":"user","content":doc+"\n\nReturn a JSON object with keys model_name, total_parameters, active_parameters, node_count, decode_tok_s (an object with keys code, prose, json, think from the results table), and software (a list of objects with name and version or commit, from the Hardware and software section). Copy values exactly from the document."}])]
only=sys.argv[1:] 
REPS=int(os.environ.get("REPS","1"))  # REPS=3: run each case 3x and print the median (single runs vary ~±1.5 tok/s)
for name,msgs in cases:
    if only and name not in only: continue
    decs=[]
    for i in range(REPS):
        pt,ct,ttft,dec,txt=stream(msgs,500,reasoning_effort="low"); decs.append(dec)
        print(f"{name:12s} prompt={pt:6d} out={ct:4d} ttft={ttft:6.2f}s decode={dec:5.1f} tok/s  head={txt[:90]!r}",flush=True)
    if REPS>1: print(f"{name:12s} MEDIAN decode={sorted(decs)[len(decs)//2]:5.1f} tok/s over {REPS} runs (min {min(decs):.1f}, max {max(decs):.1f})",flush=True)
