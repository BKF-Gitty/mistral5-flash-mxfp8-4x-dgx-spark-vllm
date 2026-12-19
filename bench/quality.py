#!/usr/bin/env python3
import os
"""Quality gate: short questions with one checkable answer (English, Arabic, finance arithmetic, legal facts,
extraction, JSON), plus a tool call and a long-document recall. Greedy, low reasoning effort.
Usage: quality.py [base_url] [model]   (default http://localhost:8895/v1 mistral-5-flash). Exit code 1 if anything fails.
A build may be promoted only if it passes everything the vLLM baseline passes (run this against both)."""
import json, re, sys, time, random, urllib.request, unicodedata

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://%s/v1" % os.environ.get("MHOST", "localhost:8895")
MODEL = sys.argv[2] if len(sys.argv) > 2 else "mistral-5-flash"
AR_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def ask(msgs, max_tokens=200, **kw):
    body = {"model": MODEL, "messages": msgs, "max_tokens": max_tokens, "temperature": 0, "reasoning_effort": "low", **kw}
    r = json.load(urllib.request.urlopen(urllib.request.Request(BASE + "/chat/completions", json.dumps(body).encode(),
                                                                {"Content-Type": "application/json"}), timeout=1200))
    return r["choices"][0]["message"]


def norm(t):
    t = unicodedata.normalize("NFKC", t or "").translate(AR_DIGITS).lower()
    return re.sub(r"(?<=\d),(?=\d{3})", "", t)  # 12,500 -> 12500


QA = [  # (prompt, list of accepted answers: any one found as a whole token/number in the reply)
    ("What is 17 * 23? Answer with just the number.", ["391"]),
    ("A loan of 250,000 SAR accrues simple interest at 6% per year. What is the interest after 3 years? Just the number.", ["45000"]),
    ("Revenue is 1,200,000 and cost of goods sold is 780,000. What is the gross margin as a percentage? Just the number.", ["35", "35%", "35.0"]),
    ("VAT in Saudi Arabia is 15%. What is the VAT on an invoice of 8,400 SAR before tax? Just the number.", ["1260"]),
    ("In which year did Saudi Arabia introduce VAT? Just the year.", ["2018"]),
    ("Under IFRS 16, is a lessee's right-of-use asset recognised on the balance sheet? Answer yes or no.", ["yes"]),
    ("What is the capital of Australia? One word.", ["canberra"]),
    ("ما عاصمة المملكة العربية السعودية؟ أجب بكلمة واحدة.", ["الرياض"]),
    ("كم يساوي ١٢ × ١٥؟ أجب بالرقم فقط.", ["180"]),
    ("ما هي نسبة ضريبة القيمة المضافة في السعودية؟ أجب بالرقم فقط.", ["15", "15%"]),
    ("Extract the amount in digits only: 'The tenant shall pay twelve thousand five hundred Saudi riyals.'", ["12500"]),
    ("How many days are in a leap year? Just the number.", ["366"]),
]


def run():
    fails = 0
    for q, acc in QA:
        m = ask([{"role": "user", "content": q}])
        t = norm(m.get("content"))
        toks = set(re.findall(r"[\w.%]+", t))
        ok = any(norm(a) in toks or norm(a) == t.strip().rstrip(".") for a in acc)
        fails += not ok
        print(("PASS" if ok else "FAIL") + "  %-70s -> %r" % (q[:70], (m.get("content") or "")[:80]), flush=True)
    # JSON extraction
    m = ask([{"role": "user", "content": "Return only JSON with keys currency, amount, due_date (ISO) for: The tenant shall pay "
                                         "twelve thousand five hundred Saudi riyals no later than 15 March 2027."}])
    try:
        s = m.get("content") or ""
        j = json.loads(s[s.index("{"):s.rindex("}") + 1])
        cur = str(j["currency"]).lower()
        ok = float(j["amount"]) == 12500 and str(j["due_date"]).startswith("2027-03-15") and ("sar" in cur or "riyal" in cur)
    except Exception:
        ok = False
    fails += not ok
    print(("PASS" if ok else "FAIL") + "  JSON extraction -> %r" % (m.get("content") or "")[:100], flush=True)
    # Tool call
    tools = [{"type": "function", "function": {"name": "get_fx_rate", "description": "FX rate between two currencies",
              "parameters": {"type": "object", "properties": {"base": {"type": "string"}, "quote": {"type": "string"}}, "required": ["base", "quote"]}}}]
    m = ask([{"role": "user", "content": "What's the USD to SAR exchange rate right now?"}], tools=tools)
    tc = m.get("tool_calls") or []
    ok = bool(tc) and tc[0]["function"]["name"] == "get_fx_rate" and "usd" in tc[0]["function"]["arguments"].lower() and "sar" in tc[0]["function"]["arguments"].lower()
    fails += not ok
    print(("PASS" if ok else "FAIL") + "  tool call -> %r" % ([(c["function"]["name"], c["function"]["arguments"]) for c in tc] or (m.get("content") or "")[:80]), flush=True)
    # Long-document recall: three facts planted at 10%, 50%, 90% of a ~30K-token filler document.
    rnd = random.Random(7)
    filler = ["Clause %d: the parties agree that item %d shall be delivered within %d days of the order date." % (i, rnd.randint(1, 9999), rnd.randint(2, 90)) for i in range(1300)]
    facts = [("The security deposit for the Olaya warehouse is 73,400 SAR.", "What is the security deposit for the Olaya warehouse?", "73400"),
             ("The arbitration seat agreed by the parties is Dubai International Financial Centre.", "What arbitration seat did the parties agree?", "dubai"),
             ("The lease for unit 4B expires on 30 June 2031.", "When does the lease for unit 4B expire?", "2031")]
    for k, (f, _, _) in enumerate(facts):
        filler.insert(int(len(filler) * (0.1 + 0.4 * k)), f)
    doc = " ".join(filler)
    for f, what, ans in facts:
        m = ask([{"role": "user", "content": doc + "\n\nAccording to the document above: " + what + " Answer briefly."}], max_tokens=60)
        ok = ans in norm(m.get("content"))
        fails += not ok
        print(("PASS" if ok else "FAIL") + "  recall %-40s -> %r" % (what, (m.get("content") or "")[:80]), flush=True)
    total = len(QA) + 2 + len(facts)
    print("QUALITY %d/%d passed" % (total - fails, total))
    return fails


if __name__ == "__main__":
    sys.exit(1 if run() else 0)
