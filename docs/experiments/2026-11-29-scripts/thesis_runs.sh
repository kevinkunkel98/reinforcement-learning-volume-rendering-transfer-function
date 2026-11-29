#!/usr/bin/env bash
# The thesis's missing evaluations in one resumable chain, for a big GPU
# (written for the RTX 5090 at the university; any CUDA GPU works, slower).
# Every number on the old shell (skeleton, lungs, soft), as all reported ones.
#
#   1. budget curve on test: warm and cold search at 10/30/100/200 renders,
#      plus the per-kind and per-patient tables (one run gives all three);
#   2. planning ablation on val (final task; the thesis table is pre-ceiling-fix);
#   3. training-stage ablation on val (needs out/rl_mb_v3d/{r0,clb_r1,clb_r2,clb_r3}_seed0;
#      skipped when they are not there).
#
# Needs: models/v3c_seed1, the val and test scans (`make scans`).
#   JOBS=12 bash docs/experiments/2026-11-29-scripts/thesis_runs.sh > out/thesis_runs.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
D=docs/experiments/2026-11-29-scripts
O=out/thesis_runs
JOBS=${JOBS:-12}
export VISIBILITY_DEVICE=${VISIBILITY_DEVICE:-auto}
mkdir -p $O
step() { echo "[thesis_runs $(date +%H:%M:%S)] $*"; }

complete() {   # pattern episodes -> 0 when the shards hold every episode
  local have
  have=$($PY -c "import glob, json; print(len({r['i'] for f in glob.glob('$1') for r in json.load(open(f))}))")
  ((have == $2))
}

sharded() {    # tag episodes command... (the command gets --range LO HI --out FILE appended)
  local tag=$1 n=$2; shift 2
  complete "$O/${tag}_[0-9]*.json" "$n" && { step "$tag already complete"; return; }
  rm -f $O/${tag}_[0-9]*
  local per=$(( (n + JOBS - 1) / JOBS ))
  for ((k = 0; k < JOBS; k++)); do
    local lo=$((k * per)) hi=$((k * per + per)); ((hi > n)) && hi=$n; ((lo >= n)) && break
    nice -n 10 "$@" --range $lo $hi --out $O/${tag}_$k.json > $O/${tag}_$k.log 2>&1 &
  done
  wait
  complete "$O/${tag}_[0-9]*.json" "$n" || { step "$tag INCOMPLETE -- see $O/${tag}_*.log"; grep -l Traceback $O/${tag}_*.log; }
}

$PY -c "import visibility; print('[thesis_runs] visibility on', visibility.use_device('$VISIBILITY_DEVICE'))"

step "1. budget curve, test (300 episodes)"
sharded budget_test 300 $PY docs/thesis/scripts/budget_eval.py --split test
$PY docs/thesis/scripts/budget_eval.py --summary "$O/budget_test_[0-9]*.json" | tee $O/budget_test.txt
# consistency: warm30/200 and cold200 must reproduce the v3c seed-1 test row (0.67 / 0.78 / 0.88 / 0.92, cold 0.70)

step "2. planning ablation, val (300 episodes)"
sharded planning_val 300 $PY $D/planning_ablation.py --split val
$PY $D/planning_ablation.py --summary "$O/planning_val_[0-9]*.json" | tee $O/planning_val.txt

step "3. training stages, val (policy alone and planned, v3d seed 0)"
for stage in r0 clb_r1 clb_r2 clb_r3; do
  ck=out/rl_mb_v3d/${stage}_seed0/checkpoint.pt
  [ -f $ck ] || { step "no $ck, skipped"; continue; }
  sharded stage_${stage} 300 $PY $D/old_shell.py $ck --split val --no-search
  $PY -m rl.evaluate --summary $O/stage_${stage}_[0-9]*.json | head -n 4 | tee $O/stage_${stage}.txt
done

step "all done"
