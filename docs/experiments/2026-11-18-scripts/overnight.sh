#!/usr/bin/env bash
# Night of 2026-11-18: SAC on task v3 (fair model-free baseline), then the
# frozen viewer model re-scored with the new shell. Resumable: every stage
# skips what is already there.
#   bash docs/experiments/2026-11-18-scripts/overnight.sh > out/sac_v3/overnight.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/../../.."
PY=.venv/bin/python
SAC=docs/experiments/2026-11-18-scripts/sac_v3.py
O=out/sac_v3
# Visibility on the GPU when it works (`visibility.use_device`): ~17x faster per
# process, per-episode results within 7e-7 of the CPU's (checked 2026-11-27 on
# 6 test episodes, the same search trajectories). VISIBILITY_DEVICE=cpu for the
# CPU path; then 20 processes instead of 4.
export VISIBILITY_DEVICE=$($PY -c "import visibility; print(visibility.use_device('${VISIBILITY_DEVICE:-auto}'))" | tail -n1)
# GPU: ~0.3 GB per process since visibility keeps at most 4 models on the
# device (before, every patient of a shard stayed there and 8 GB ran out).
[ "$VISIBILITY_DEVICE" = cpu ] && { export CUDA_VISIBLE_DEVICES=""; JOBS=20; } || JOBS=${GPU_JOBS:-4}
mkdir -p $O
step() { echo "[overnight $(date +%H:%M:%S)] $*"; }

# 1. The episode pool: 7500 starts x 8 instructions, as the model-based data.
[ -f $O/pool.pkl ] || { step "pool (visibility on $VISIBILITY_DEVICE)"; nice -n 10 $PY -u $SAC pool --workers 10 --out $O/pool.pkl > $O/pool.log 2>&1; tail -n1 $O/pool.log; }

# 2. SAC, three seeds in parallel, 300k steps (checkpoint at 150k = the model-based budget).
for s in 0 1 2; do
  [ -f $O/seed$s/steps_300000.zip ] && continue
  rm -rf $O/seed$s
  step "train seed $s"
  nice -n 10 $PY -u $SAC train --pool $O/pool.pkl --seed $s --out $O/seed$s > $O/seed$s.log 2>&1 &
done
wait
step "training done"; tail -n2 $O/seed*.log

# 3. Evaluation: the SAC answer and a warm search of 30 / 200 from it, on the
#    fixed test (300) and test_extra (600) episodes, one shard per job.
evaluate() {   # checkpoint tag split episodes
  local ck=$1 tag=$2 split=$3 n=$4 jobs=$JOBS
  # done only when every episode is there ("test_[0-9]" so test does not match test_extra)
  local have=$($PY -c "import glob, json; print(sum(len(json.load(open(f))) for f in glob.glob('$O/eval/${tag}_${split}_[0-9]*.json')))")
  ((have == n)) && return
  rm -f $O/eval/${tag}_${split}_[0-9]*
  mkdir -p $O/eval
  local per=$(( (n + jobs - 1) / jobs ))
  for ((k = 0; k < jobs; k++)); do
    local lo=$((k * per)) hi=$((k * per + per)); ((hi > n)) && hi=$n
    nice -n 10 $PY -u $SAC eval $ck --split $split --range $lo $hi --out $O/eval/${tag}_${split}_$k.json \
      > $O/eval/${tag}_${split}_$k.log 2>&1 &
  done
  wait
}
for s in 0 1 2; do
  for steps in 150000 300000; do
    for pair in "test 300" "test_extra 600"; do
      set -- $pair
      step "eval seed $s, $steps steps, $1"
      evaluate $O/seed$s/steps_$steps.zip s${s}_${steps} $1 $2
    done
  done
done
$PY - <<'EOF'
import glob, json, numpy as np
for split in ("test", "test_extra"):
    for steps in (150000, 300000):
        meds = {k: [] for k in ("policy", "warm30", "warm200")}
        for s in (0, 1, 2):
            rows = [r for f in glob.glob(f"out/sac_v3/eval/s{s}_{steps}_{split}_[0-9]*.json") for r in json.load(open(f))]
            for k in meds:
                meds[k].append(float(np.median([r[k] for r in rows])) if rows else float("nan"))
        counts = [len([1 for f in glob.glob(f"out/sac_v3/eval/s{s}_{steps}_{split}_[0-9]*.json") for _ in json.load(open(f))]) for s in (0, 1, 2)]
        print(f"[sac] {split} {steps // 1000}k steps (episodes per seed {counts}):", "  ".join(
            f"{k} {min(v):.3f}-{max(v):.3f}" for k, v in meds.items()))
EOF

# 4. The frozen viewer model (v3c seed 1) with the new shell, every split.
R=out/eval_new_shell
for pair in "test 300" "val_extra 320" "test_extra 600"; do
  set -- $pair
  # done only when every episode is there; otherwise drop the partial shards and rerun
  have=$($PY -c "import glob, json; print(sum(len(json.load(open(f))) for f in glob.glob('$R/s1_$1_[0-9]*.json')))")
  ((have == $2)) && continue
  rm -f $R/s1_$1_[0-9]* $R/s1_$1.log
  step "new-shell eval $1"
  mkdir -p $R
  JOBS=$JOBS O=$R EPISODES=$2 bash docs/experiments/2026-11-12-scripts/eval_extra.sh \
    models/v3c_seed1/checkpoint.pt s1 $1 --cold > $R/s1_$1.log 2>&1
  tail -n 12 $R/s1_$1.log
done
step "all done"
