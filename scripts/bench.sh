#!/usr/bin/env bash
# Run the full measurement suite against the serving cluster and save it as bench/results/<label>.txt.
# Usage: scripts/bench.sh <label>
# The clients run on rank 1 (on the fabric, next to rank 0), so nothing about the hub's network matters.
#   decode      bench/docbench.py   prose, Arabic, document extraction, document JSON; 3 runs each, median reported
#   prefill     bench/prefill.py    ~10K, ~37K, ~73K-token prompts, twice
#   depth       bench/deepdecode.py decode speed with ~30K tokens already in context
#   quality     bench/quality.py    17 checks with one right answer (must all pass)
#   accuracy    bench/kl.py         next-token agreement with the stock build (needs bench/results/kl-stock.json,
#                                   which `scripts/bench.sh stock` creates while profiles/stock.env is serving)
#   greedy      bench/capture_ref.py + compare_ref.py   96-token greedy outputs vs the stock build
#   concurrency bench/smoke.py      tool call, Arabic answer, 4 users at once
source "$(dirname "$0")/common.sh"
L=${1:?usage: scripts/bench.sh <label>}; C=${NODES[1]}; RD="$REMOTE_DIR/bench"; OUT="$ROOT/bench/results"; mkdir -p "$OUT"
rsync -a --delete --exclude results --exclude __pycache__ -e "ssh ${SSH_OPTS[*]}" "$ROOT/bench/" "$C:$RD/"
[ -f "$OUT/kl-stock.json" ] && rsync -a -e "ssh ${SSH_OPTS[*]}" "$OUT/kl-stock.json" "$OUT/ref-stock.json" "$C:$RD/" 2>/dev/null
H="$MASTER_IP:$PORT"
on "$C" "export MHOST=$H; cd ~/$RD && {
  echo '== $L  '\$(date '+%F %T'); python3 docbench.py prose >/dev/null
  echo '== decode'; REPS=3 python3 docbench.py
  echo '== prefill'; python3 prefill.py 8000 30000 60000; python3 prefill.py 8000 30000 60000
  echo '== decode at depth'; python3 deepdecode.py 30000
  echo '== quality'; python3 quality.py http://$H/v1 $SERVED_NAME
  echo '== accuracy vs stock'; python3 kl.py capture kl-$L.json >/dev/null; [ -f kl-stock.json ] && python3 kl.py compare kl-stock.json kl-$L.json || echo '(no kl-stock.json yet)'
  echo '== greedy vs stock'; python3 capture_ref.py ref-$L.json >/dev/null; [ -f ref-stock.json ] && python3 compare_ref.py ref-stock.json ref-$L.json || echo '(no ref-stock.json yet)'
  echo '== smoke'; python3 smoke.py http://$H/v1 $SERVED_NAME; } 2>&1" | tee "$OUT/$L.txt"
for f in kl-$L.json ref-$L.json; do rsync -a -e "ssh ${SSH_OPTS[*]}" "$C:$RD/$f" "$OUT/" 2>/dev/null; done
echo "saved bench/results/$L.txt"
