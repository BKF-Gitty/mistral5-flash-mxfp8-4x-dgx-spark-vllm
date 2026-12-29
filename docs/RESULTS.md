# Results: 8-bit recipe

All numbers come from `scripts/bench.sh`, `scripts/longctx.sh` and `scripts/soak.sh`, run with this repository's
scripts and profiles on 2026-12-19 and 20. The output of every run is in [`bench/results/`](../bench/results/).

**Changed after publication:** the test texts and questions were made neutral (names of places, currencies, tax
rates), and the two memos of the accuracy test, the answer texts and the raw token files were left out. The numbers
here are from the original texts, so a new run can differ slightly.

**Two versions of the profile.** The first release (2026-12-19) had changes 0-7. The current
`profiles/recommended.env` adds change 8 (the sparse-attention indexer split). Both are measured below; sections
say which one they show.

## Setup

- **This recipe:** the second cluster. First release: two cold starts (`8bit-a`, `8bit-b`, 128K limit), then the soak.
  Current profile: two cold starts at the 512K default (`8bit-h-a`, `8bit-h-b`), the long-context test and a soak
  with ~400K-token requests.
- **Stock baseline:** `profiles/stock.env` (the image as built, no overlay, the fork's default of 3 draft tokens) on
  the first cluster (`bench/results/stock.txt`). Both clusters are 4x GB10 on one switch, with the same image and the same
  weights (checked by checksum on all nodes). Earlier, the same 8-bit build measured on both clusters gave prose
  53.1 / 54.3 and Arabic 51.5 / 51.8 tok/s, so the two clusters measure the same.
- Benchmark clients run on rank 1, next to rank 0 on the fabric. Single user unless stated. Temperature 0,
  `reasoning_effort: low`.
- **Decode tok/s** = (completion tokens - 1) / time after the first token, over 500 generated tokens (reasoning
  tokens count). Each workload runs 3 times after a warm-up; the median is reported, with the range.
- **Prefill tok/s** = prompt tokens / time to first token, for a fresh random prompt (no cache hits), after a
  2K-token warm-up. Each size runs twice.

## Decode

**Current profile** (`8bit-h-a`, `8bit-h-b`): prose 55.7 / 55.8, Arabic 54.3 / 53.0, document extraction 66.1 /
66.7, document JSON 72.9 / 66.9, ~30K context 49.8 / 62.9, Arabic finance at high effort 51.7 / 52.2, 4 users at
once 152.8 / 155.4 tok/s total. Within the start-to-start spread of the first release's runs below and at 512K
(prose 55.1-57.4, Arabic 51.3-53.3). Change 8 does not run at these lengths (it starts at 16K and 128K tokens of
context); a matched comparison over 6 cold starts per arm on the original-quality build found no difference in
short-context decode with it on or off (see that recipe's RESULTS.md).

**First release against stock:**

| workload | stock | **8-bit, run a** | **8-bit, run b** | change (median of runs) |
|---|---|---|---|---|
| prose (English, 600-word explanation) | 30.2 (26.1-30.5) | **57.4** (56.2-59.4) | **57.2** (56.3-62.2) | +90% |
| Arabic (500-word explanation) | 27.9 (27.5-28.1) | **51.3** (50.9-53.4) | **53.3** (50.8-54.4) | +87% |
| document extraction (4K-token prompt) | 33.5 (33.0-33.8) | **68.2** (68.1-69.1) | **68.3** (68.2-69.8) | +104% |
| document to JSON (4K-token prompt) | 34.3 (34.3-35.7) | **69.2** (68.0-70.9) | **73.3** (69.2-73.5) | +108% |
| with ~30K tokens in context (3 readings) | 34.7, 34.7, 28.4 | **63.1, 65.4, 66.3** | **61.6, 65.7, 65.7** | +89% |
| with ~94K tokens in context | 27.7 | **50.0** | **52.9** | +86% |
| Arabic finance answer, high reasoning effort (`smoke.py`) | 27.1 | 53.6 | 57.9 | |
| 4 users at once, total (`smoke.py`) | 95.5 | 149.5 | 141.6 | +52% |

## Prefill

| prompt | stock (two runs) | 8-bit run a | 8-bit run b |
|---|---|---|---|
| ~10K tokens | 2,010, 2,025 | 2,372, 2,343 | 2,372, 2,320 |
| ~37K tokens | 2,070, 2,130 | 2,017, 2,433 | 1,959, 2,424 |
| ~73K tokens | 1,822, 2,056 | 2,094, 2,339 | 1,974, 2,326 |

The first pass at each size is the slower one. Stock prefill also varies from day to day: on another day the same
stock build measured 1,203 / 1,556-2,154 / 1,615. At prefill this build is steadier, and 13-15% faster on the
second pass (first release).

Current profile: ~10K 2,364, 2,382 / 2,361, 2,128; ~37K 2,448, 2,457 / 2,462, 2,296; ~73K 2,370, 2,457 / 2,350,
2,304 tok/s (runs a / b). The original-quality recipe reads prompts 8,192 tokens per step; on this build that
measured 3-16% slower at these sizes (see change 9 in [CHANGES.md](CHANGES.md)), so this recipe keeps vLLM's 2,048.

## Quality gate and greedy outputs

- **17 / 17** checks with one right answer (English, Arabic, finance arithmetic, legal facts, extraction, JSON, a
  tool call, and recall of three facts from a long document) on every run of both profiles, as on stock.
- **Greedy outputs vs stock** (96 tokens per prompt): the JSON extraction is identical token for token (58/58). The
  other five prompts follow stock for 6-42 tokens and then take a different word at a near-tie. At the split,
  stock's word is always this build's first or second choice. The current profile does the same
  (`bench/results/greedy-8bit-h.txt`: 58/58 on JSON, the others split after 6-42 tokens).

## Accuracy

`bench/kl.py` feeds four texts to each build and reads the model's prediction for every next token (top 20
log-probabilities). It compares each build's predictions with the stock build's, so it measures the model itself,
not the drafting:

- **top-1 agreement:** how often both builds rank the same next token first;
- **KL:** how far the whole predicted distribution moved (0 = identical; approximate, over both top-20 lists);
- **perplexity:** how well the build predicts the actual text (lower is better).

To know what "no change" looks like, the stock build was also compared with itself after a restart and with a
different NCCL summation order. Rounding differences alone move these numbers a little.

| text (tokens) | stock restarted (noise) | stock, NCCL tree order (noise) | **8-bit run a** | **8-bit run b** |
|---|---|---|---|---|
| Arabic finance and legal memo (953) | 98.43% / 0.00079 | 98.43% / 0.00127 | **97.38% / 0.00560** | **97.48% / 0.00557** |
| English lease memo (907) | 99.01% / 0.00131 | 98.79% / 0.00134 | **98.02% / 0.00575** | **97.79% / 0.00570** |
| Technical README (3,567) | 97.48% / 0.00320 | not measured | **94.39% / 0.00998** | **94.11% / 0.00955** |
| Apache License 2.0 (2,192, near-memorised) | 100% / 0.00001 | 100% / 0.00001 | **100% / 0.00004** | **100% / 0.00004** |
| all (7,619) | 98.50% / 0.00176 | not measured | **96.81% / 0.00607** | **96.67% / 0.00586** |

Each cell is top-1 agreement / KL against the first stock run. "Stock restarted" is the stock build started again
after the recipe runs (`stock-repeat` in the original-quality recipe). The NCCL tree column is from an earlier run
with the same two memos and a different technical text, so it has no README or total row.

**What this means:** on the two memos, the 8-bit build's predictions move about **4-7x as far** as restarting the
stock build does (KL), and it picks a different top token about 1 point more often. On the technical README it agrees
about 3 points less often (94.1-94.4% against 97.5%) and moves about 3x as far; overall, about 3x as far. Perplexity on the four texts is unchanged within run-to-run variation (all texts: 2.879
stock against 2.885 and 2.878). On the 17-check quality gate and in the soak, no answer was wrong. The cost is
small, but it is real and measurable, which is why the original-quality recipe exists alongside this one.

**Current profile:** all texts 96.73% / 0.00624 and 96.64% / 0.00555, Arabic memo 96.96% / 0.00537 and 97.48% /
0.00492, lease memo 97.57% / 0.00522 and 97.24% / 0.00536, perplexity 2.885 and 2.888: the same cost as the first
release, within run-to-run variation. Change 8 is exact; it was checked on a ~153K-token document with the
original-quality build (see that recipe's RESULTS.md).

The original-quality build, measured the same way: Arabic memo 98.64-98.85% / 0.00092-0.00116, all texts
98.25-98.54% / 0.00167-0.00194.

## Long context (512K)

`MAXLEN=524288` (the default), same memory setting (`GMU=0.85`). The KV pool holds 4,603,028 tokens (8.8x a full
512K request). Host memory free while serving stayed at 1-2 GiB.

`scripts/longctx.sh`: a fresh contract-like document with three facts planted at 10%, 50% and 90% of its length;
the model is asked for all three and a 200-word summary (`bench/results/longctx-8bit-h.txt` for the current
profile, `longctx-8bit-512k.txt` for the first release).

| prompt tokens | profile | prefill | time to first token | decode afterwards | recall |
|---|---|---|---|---|---|
| 258K | first release | 1,685 tok/s | 153 s | 58.7 tok/s | 3/3 |
| 258K | **current** | **2,244 tok/s** | **115 s** | **59.0 tok/s** | 3/3 |
| 507K | first release | 1,410 tok/s | 360 s | 45.4 tok/s | 3/3 |
| 507K | **current** | **2,073 tok/s** | **245 s** | **59.2 tok/s** | 3/3 |

The first cluster (`8bit-h-cluster2`, `8bit-h-8k-cluster2`, and `8bit-8k-*` for the first release with the chunk) measured the current profile at 2,252 / 2,083 tok/s prefill and 60.8 / 56.6 tok/s
decode, and with the 8K prefill chunk added, 2,159 / 1,973 and 62.7 / 61.6: slower prefill, so the chunk is not
used here.

The first release's standard bench at 512K (`bench/results/8bit-512k.txt`) matches its 128K runs: prose 55.1, Arabic 52.4, document
extraction 68.2, document JSON 72.2 tok/s, decode at ~30K context 44.3 (three re-readings: 52.0-62.5), 4 users 141.6, quality gate 17/17, accuracy vs
stock 96.85% / 0.00572.

Soak at 512K (`SOAK_LONG_TOKENS=400000 scripts/soak.sh 8bit-512k 30`): **120 of 120 requests correct**, 48 waves, 62,766 tokens
generated, 0 errors in any rank's log. Waves that included the ~400K request took about 5 minutes.

Soak of the current profile at 512K (`bench/results/soak-8bit-h.txt`): **168 of 168 requests correct**, 53 waves,
92,655 tokens generated, 0 errors in any rank's log.

**Why 512K and not 1M:** prefill slows as the prompt grows (current profile: ~2,400 tok/s at 73K, 2,244 at 258K,
2,073 at 507K). A 1M-token prompt would take at least 8 minutes to read, likely more. The model accepts 1M and the KV pool would
hold it, so raising `MAXLEN` is possible, but it was not tested here.

## Soak

`scripts/soak.sh 8bit 30` on the first release's profile, 128K limit: **223 of 223 requests correct over 30 minutes** (77 waves of
1-6 users at once: short chat, English and Arabic prose, 4K-document summaries, JSON mode, tool calls,
temperature-1.0 sampling, and a ~120K-token request every 12th wave), 118,821 tokens generated, **0 errors** in any
rank's server log. Each response is checked for an HTTP error, an abnormal stop, an empty answer, invalid JSON or a
missing or malformed tool call.

## Progression

How the build got here, on the 4-node cluster. Prose / Arabic decode tok/s, 3-run medians. "Gemini" rows are the
kernel author's own runs; the rest are Claude's independent runs.

| build | prose | Arabic | doc-extract / doc-JSON | prefill ~10K / 37K / 73K |
|---|---|---|---|---|
| stock (two days) | 29.1-30.2 | 26.8-27.9 | 33.0-33.5 / 34.3-34.8 | 1,203-2,025 / 1,556-2,154 / 1,615-2,056 |
| + one-shot RoCE sums, fused residual (Gemini) | 35.2-36.9 | 30.9-32.9 | 38.8 / 41.1 | 2,085 / 2,055 / 1,842 |
| + 8-bit weights, BF16 router, NVFP4 draft head, MoE input fix | 50.7 | 49.2 | 61.3 / 62.4 | 2,303-2,357 / 2,027-2,424 / 2,098-2,335 |
| + smarter drafting (reduced draft vocabulary, early exit, draft clean-ups) | 53.1 | 51.5 | 63.0 / 70.6 | 2,290-2,302 / 1,962-2,395 / 2,048-2,297 |
| + sync-free early exit, exact BF16 kernel, glue kernels, shared-expert overlap | 54.9 | 56.7 | 66.1 / 75.4 | 2,107-2,411 |
| first release, run end to end with its own scripts (two runs) | 57.2-57.4 | 51.3-53.3 | 68.2-68.3 / 69.2-73.3 | 2,320-2,372 / 1,959-2,433 / 1,974-2,339 |
| **current: + indexer split (two runs)** | **55.7-55.8** | **53.0-54.3** | **66.1-66.7 / 66.9-72.9** | **2,128-2,382 / 2,296-2,462 / 2,304-2,457** |

Single-user decode moves by a few tok/s from one cold start to the next (Arabic 51.3 to 56.7 across the last two
rows; the cause was not pinned down). Compare builds by their ranges, not by one reading.
