"""Capture greedy reference outputs (with top-5 logprobs) from an OpenAI-style endpoint. Usage: capture_ref.py <out.json>"""
import json, sys, os, urllib.request
URL=os.environ.get("URL","http://%s/v1/chat/completions" % os.environ.get("MHOST", "localhost:8895")); MODEL=os.environ.get("MODEL","mistral-5-flash")
doc=open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"data", "sample-doc.md")).read()[:12000]
P={
 "en_legal":"Explain, in three short paragraphs, how a force majeure clause differs from a material adverse change clause in an acquisition agreement.",
 "ar_finance":"ما الفرق بين الإيرادات المؤجلة والمصروفات المستحقة؟ أعط مثالاً رقمياً لشركة سعودية.",
 "math":"A lease costs 84,000 SAR per year, paid quarterly in advance, with a 5% increase every two years. What is the total paid over 6 years? Show the steps.",
 "json":"Return only JSON: {\"currency\": ..., \"amount\": ..., \"due_date\": ...} for this text: The tenant shall pay twelve thousand five hundred Saudi riyals no later than 15 March 2027.",
 "code":"Write a Python function that computes the XIRR of a list of (date, cashflow) pairs using Newton's method. Code only.",
 "doc":doc+"\n\nSummarise the document above in five bullet points, quoting the decode speeds exactly.",
}
out={}
for k,p in P.items():
    body={"model":MODEL,"messages":[{"role":"user","content":p}],"max_tokens":96,"temperature":0,"logprobs":True,"top_logprobs":5,"reasoning_effort":"low"}
    r=json.load(urllib.request.urlopen(urllib.request.Request(URL,json.dumps(body).encode(),{"Content-Type":"application/json"}),timeout=900))
    c=r["choices"][0]; lp=(c.get("logprobs") or {}).get("content") or []
    out[k]={"prompt":p,"prompt_tokens":r["usage"]["prompt_tokens"],"text":c["message"].get("content"),"reasoning":c["message"].get("reasoning_content") or c["message"].get("reasoning"),
            "tokens":[{"t":x["token"],"lp":x["logprob"],"top":[(y["token"],y["logprob"]) for y in x.get("top_logprobs",[])]} for x in lp]}
    print(k, r["usage"], repr((c["message"].get("content") or "")[:80]), flush=True)
json.dump(out,open(sys.argv[1],"w"),ensure_ascii=False,indent=1)
