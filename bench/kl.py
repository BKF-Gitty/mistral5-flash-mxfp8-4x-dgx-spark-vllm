#!/usr/bin/env python3
"""Teacher-forced accuracy check: does a build give the same next-token distribution as a reference build?

  kl.py capture <out.json>            score every file in kl-corpus/ (prompt_logprobs, top-20) on the serving build
  kl.py compare <ref.json> <cand.json> per-file and overall: top-1 agreement, approx KL(ref||cand), mean |d logprob|
                                       of the actual next token, and perplexity of each build on the corpus

The server scores the corpus as a prompt (prefill path). If a build uses different weights or kernels for decode
than for prefill, run the capture with that build forced onto its decode weights, or this measures the wrong path.
KL is approximate: computed over the union of both top-20 lists, with the remaining mass of each side lumped into
one "other" bucket. Needs the server's --max-logprobs >= 20 (vLLM's default is 20)."""
import glob, json, math, os, sys, urllib.request

URL = os.environ.get("URL", "http://%s/v1/completions" % os.environ.get("MHOST", "localhost:8895"))
MODEL = os.environ.get("MODEL", "mistral-5-flash")
HERE = os.path.dirname(os.path.abspath(__file__))
TOPK = 20


def capture(out):
    res = {}
    for f in sorted(glob.glob(os.path.join(HERE, "kl-corpus", "*.txt"))):
        text = open(f, encoding="utf-8").read()
        body = {"model": MODEL, "prompt": text, "max_tokens": 1, "temperature": 0, "prompt_logprobs": TOPK, "return_token_ids": True}
        with urllib.request.urlopen(urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=1800) as r:
            d = json.loads(r.read())
        pl = d.get("prompt_logprobs") or d["choices"][0].get("prompt_logprobs")
        ids = d.get("prompt_token_ids") or d["choices"][0].get("prompt_token_ids")
        rows = []
        for i, pos in enumerate(pl):
            if pos is None:
                continue
            # the server returns the top-20 plus the actual token (with its rank) when that is outside the top-20
            top = {int(k): v["logprob"] for k, v in pos.items() if v.get("rank", 1) <= TOPK}
            actual = int(ids[i]) if ids else None
            act_lp = pos[str(actual)]["logprob"] if actual is not None and str(actual) in pos else None
            rows.append({"actual": actual, "act_lp": act_lp, "top": top})
        res[os.path.basename(f)] = rows
        print("%-28s %5d positions" % (os.path.basename(f), len(rows)), flush=True)
    json.dump(res, open(out, "w"))


def kl_pos(p, q):
    """KL(ref||cand) over ref's top-20 plus one "everything else" bucket. Ref tokens missing from cand's top-20 get
    cand's leftover mass split evenly (capped at cand's 20th logprob)."""
    pk = {k: math.exp(v) for k, v in p.items()}
    p_other = max(1e-9, 1.0 - sum(pk.values()))
    q_left = max(1e-9, 1.0 - sum(math.exp(v) for v in q.values()))
    missing = [k for k in pk if k not in q]
    fill = min(math.exp(min(q.values())), q_left / (len(missing) + 1))
    qk = {k: (math.exp(q[k]) if k in q else fill) for k in pk}
    q_other = max(1e-9, 1.0 - sum(qk.values()))
    kl = sum(v * math.log(v / qk[k]) for k, v in pk.items() if v > 0) + p_other * math.log(p_other / q_other)
    return max(0.0, kl)


def compare(ref_path, cand_path):
    ref = json.load(open(ref_path)); cand = json.load(open(cand_path))
    tot = {"n": 0, "top1": 0, "kl": 0.0, "dlp": 0.0, "nll_r": 0.0, "nll_c": 0.0, "nact": 0}
    print("%-28s %6s %8s %9s %9s %8s %8s" % ("file", "tokens", "top1 %", "KL", "|d lp|", "ppl ref", "ppl cand"))
    for name in ref:
        r, c = ref[name], cand.get(name)
        if not c or len(c) != len(r):
            print("%-28s MISMATCHED (%s vs %s positions)" % (name, len(r), len(c) if c else 0)); continue
        s = {"n": 0, "top1": 0, "kl": 0.0, "dlp": 0.0, "nll_r": 0.0, "nll_c": 0.0, "nact": 0}
        for a, b in zip(r, c):
            p = {int(k): v for k, v in a["top"].items()}; q = {int(k): v for k, v in b["top"].items()}
            s["n"] += 1
            s["top1"] += max(p, key=p.get) == max(q, key=q.get)
            s["kl"] += kl_pos(p, q)
            lr, lc = a.get("act_lp"), b.get("act_lp")
            if lr is not None and lc is not None:
                s["nact"] += 1; s["dlp"] += abs(lr - lc); s["nll_r"] -= lr; s["nll_c"] -= lc
        for k in tot:
            tot[k] += s[k]
        row(name, s)
    row("ALL", tot)


def row(name, s):
    n, na = max(1, s["n"]), max(1, s["nact"])
    print("%-28s %6d %7.2f%% %9.5f %9.5f %8.3f %8.3f" % (name, s["n"], 100 * s["top1"] / n, s["kl"] / n, s["dlp"] / na,
                                                     math.exp(s["nll_r"] / na), math.exp(s["nll_c"] / na)))


if __name__ == "__main__":
    if sys.argv[1] == "capture":
        capture(sys.argv[2])
    else:
        compare(sys.argv[2], sys.argv[3])
