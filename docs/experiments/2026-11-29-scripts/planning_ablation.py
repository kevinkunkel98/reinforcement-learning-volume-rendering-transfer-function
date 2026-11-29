"""Planning settings on the final task (v3, fixed ceilings, old shell), the
viewer's model (v3c seed 1), validation split: re-runs the thesis's planning
ablation, whose table is from before the ceiling fix.

Every variant changes one setting of `model_based.plan` (100 Adam steps,
16 restarts, beta 1); "best_of" takes the better of policy and plan by one
real evaluation each; "from_noop" plans from a zero residual instead of the
policy's proposal.

    .venv/bin/python docs/experiments/2026-11-29-scripts/planning_ablation.py --range 0 50 --out X_0.json
    .venv/bin/python docs/experiments/2026-11-29-scripts/planning_ablation.py --summary X_*.json
"""
import argparse
import glob
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))
import transfer  # noqa: E402

transfer.UNLABELLED_PEAKS = ("skeleton", "lungs", "soft")

import numpy as np  # noqa: E402
import torch  # noqa: E402

import visibility  # noqa: E402
from rl import model_based  # noqa: E402
from rl.episodes import controllable_values, fixed_episodes, policy_metadata, solo_max_log  # noqa: E402
from rl.evaluate import wilcoxon  # noqa: E402

CHECKPOINT = "models/v3c_seed1/checkpoint.pt"
VARIANTS = {                      # name -> keyword arguments of model_based.plan
    "plan": {},
    "steps_50": {"steps": 50},
    "steps_300": {"steps": 300},
    "beta_0.3": {"beta": 0.3},
    "beta_3": {"beta": 3.0},
    "restarts_64": {"restarts": 64},
}


def plan_from(policy, episode, action, **settings):
    instruction = episode.instruction
    return model_based.plan(policy.dynamics, instruction["goal"], instruction.get("weights"),
                            episode.model.histogram, solo_max_log(episode.model),
                            controllable_values(episode.start_params), episode.start_agg, action, **settings)


def run(split, lo, hi, out):
    policy_metadata(CHECKPOINT)
    policy = model_based.ModelBasedPolicy.load(CHECKPOINT)
    rows = []
    for index, episode in enumerate(fixed_episodes(split, hi, start=lo), start=lo):
        action, _ = policy.predict(episode.observation())
        row = {"i": index, "kind": episode.kind, "volume": episode.volume,
               "policy": episode.attainment(episode.params_for(action))}
        for name, settings in VARIANTS.items():
            row[name] = episode.attainment(episode.params_for(plan_from(policy, episode, action, **settings)))
        row["from_noop"] = episode.attainment(episode.params_for(
            plan_from(policy, episode, np.zeros_like(np.asarray(action, dtype=np.float64)))))
        row["best_of"] = max(row["policy"], row["plan"])
        rows.append(row)
        with open(out, "w", encoding="utf-8") as stream:
            json.dump(rows, stream)
    print(f"[planning_ablation] {len(rows)} episodes -> {out}")


def summary(patterns):
    rows = sorted({r["i"]: r for p in patterns for f in sorted(glob.glob(p)) for r in json.load(open(f))}.values(),
                  key=lambda r: r["i"])
    print(f"{len(rows)} episodes; median attainment, paired Wilcoxon against the default plan")
    for name in ["policy", *VARIANTS, "from_noop", "best_of"]:
        values = [r[name] for r in rows]
        test = "" if name == "plan" else \
            f"  p = {wilcoxon(values, [r['plan'] for r in rows])['p_value']:.2g}"
        print(f"  {name:<12} {np.median(values):.3f}{test}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", default="val")
    parser.add_argument("--range", nargs=2, type=int, default=(0, 300))
    parser.add_argument("--out")
    parser.add_argument("--summary", nargs="+")
    args = parser.parse_args()
    if args.summary:
        summary(args.summary)
        return
    torch.set_num_threads(1)
    print(f"[planning_ablation] visibility on {visibility.use_device(os.environ.get('VISIBILITY_DEVICE', 'auto'))}")
    run(args.split, *args.range, args.out)


if __name__ == "__main__":
    main()
