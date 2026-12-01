#!/bin/zsh
set -euo pipefail
MODE="$1"
WORKERS="${2:-6}"
ROOT="/Users/q/Desktop/hackthon-try"
PY="$ROOT/joint/.venv/bin/python"
CFG="$ROOT/joint/results/frozen_config.json"
ENG="$ROOT/joint/src/joint_engine.py"
EV="$ROOT/joint/src/eval_joint.py"
BASE="$ROOT/work/predictions_train.csv.gz"
OUT="$ROOT/joint/results/train"
mkdir -p "$OUT"

echo "============================================================"
echo "FULL 4-YEAR TRAIN CONDITION: $MODE (workers=$WORKERS)"
echo "============================================================"

"$PY" "$ENG" --phase train --mode "$MODE" --config "$CFG" --workers "$WORKERS" --out-prefix "$OUT/$MODE" &
PID=$!
MAX_SUM_KB=0
MAX_PROC_KB=0
while kill -0 $PID 2>/dev/null; do
  STATS=$(ps -axo pid,ppid,rss | awk -v p=$PID '$1==p || $2==p {sum+=$3; if($3>mx) mx=$3} END {print sum+0, mx+0}')
  SUM_KB=$(echo "$STATS" | awk '{print $1}')
  PROC_KB=$(echo "$STATS" | awk '{print $2}')
  if [ "$SUM_KB" -gt "$MAX_SUM_KB" ]; then MAX_SUM_KB=$SUM_KB; fi
  if [ "$PROC_KB" -gt "$MAX_PROC_KB" ]; then MAX_PROC_KB=$PROC_KB; fi
  sleep 1
done
wait $PID
awk -v s=$MAX_SUM_KB -v m=$MAX_PROC_KB -v md="$MODE" 'BEGIN {printf "{\"mode\":\"%s\",\"peak_combined_rss_mb\":%.2f,\"peak_single_proc_rss_mb\":%.2f}\n", md, s/1024.0, m/1024.0}' > "$OUT/${MODE}_rss.json"
cat "$OUT/${MODE}_rss.json"

"$PY" "$EV" --phase train --sub "$OUT/$MODE.csv.gz" --baseline-sub "$BASE" --half-years --out-json "$OUT/${MODE}_eval.json"

