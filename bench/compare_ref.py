#!/usr/bin/env python3
"""Compare greedy reference JSON against ref-tf-m2.json (leading agreement + margin at first split)."""
import json, sys

ref_path = sys.argv[1]
cand_path = sys.argv[2]
ref = json.load(open(ref_path))
cand = json.load(open(cand_path))

print(f"Comparing {cand_path} vs {ref_path}:")
print(f"{'Prompt':12s} | {'Agree':9s} | {'Exact':5s} | First split (ref vs cand, top-2 margins)")
print("-" * 100)
for k in ref:
    rt = ref[k]["tokens"]
    ct = cand[k]["tokens"]
    n = min(len(rt), len(ct))
    agree = 0
    while agree < n and rt[agree]["t"] == ct[agree]["t"]:
        agree += 1
    exact = (ref[k]["text"] == cand[k]["text"])
    if agree < n:
        r0 = rt[agree]
        c0 = ct[agree]
        r_gap = (r0["top"][0][1] - r0["top"][1][1]) if len(r0["top"]) >= 2 else 99.0
        c_gap = (c0["top"][0][1] - c0["top"][1][1]) if len(c0["top"]) >= 2 else 99.0
        r_rank_in_c = next((i + 1 for i, (tok, _) in enumerate(c0["top"]) if tok == r0["t"]), -1)
        detail = (f"idx {agree}: {r0['t']!r}({r0['lp']:.3f}, gap={r_gap:.3f}) vs "
                  f"{c0['t']!r}({c0['lp']:.3f}, gap={c_gap:.3f}); ref in cand top-{r_rank_in_c}")
    else:
        detail = "100% match" if len(rt) == len(ct) else f"prefix match (len {len(rt)} vs {len(ct)})"
    print(f"{k:12s} | {agree:3d}/{len(rt):<5d} | {str(exact):5s} | {detail}")
