"""Build the calibration study (`calibration.py`, `/study`) into out/study/:
the ladders of part A, the rated answers of part B, their renders and
manifest.json.

Patients: `PATIENTS` from val_extra -- the new TotalSegmentator v2 CTs, never
used in training, chosen with a fixed seed among those where every study
class is visible (`goals.VISIBLE_CEILING`). Start: the task's start transfer
function drawn as episodes are (`study_start`), rendered from the viewer's default camera
with the viewer's shell (`transfer.UNLABELLED_PEAKS`).

    .venv/bin/python -m tools.make_calibration_study            # ~10 min on the GPU
    .venv/bin/python -m tools.make_calibration_study --patients 2 --episodes 1   # quick look
"""
import argparse
import datetime
import json
import os
import shutil

import numpy as np
from PIL import Image

import calibration
import goals
import policy as policy_module
import render as render_module
import scans
import transfer
import visibility
from camera import DEFAULT_CAMERA
from rl.episodes import EpisodeSampler, sample_start
from rl.evaluate import REFINE_INITIAL_STEP, planned
from rl.search import hill_climb, rule_executor

SPLIT = "val_extra"
VIS_CLASSES = ("skeleton", "liver", "soft")   # large enough to judge; kidneys reach ~1 % at most
BRIGHT_CLASSES = ("skeleton", "liver")
PATIENTS = 4
EPISODES = 4                 # rated instructions per patient, each with every source
SOURCES = ("viewer", "search_200", "rule")
SEED = 0
IMAGE_HEIGHT = 520
CROP_THRESHOLD = 12          # max RGB channel above this counts as drawn
CROP_MARGIN = 12


def choose_patients(names, count, seed):
    rng = np.random.default_rng(seed)
    chosen = []
    for name in rng.permutation(names):
        name = str(name)
        model = visibility.for_volume(name)
        classes = set(goals.goal_classes_for_volume(name))
        if all(c in classes and goals.class_ceiling(model, c) >= goals.VISIBLE_CEILING for c in VIS_CLASSES):
            chosen.append(name)
            print(f"[study] patient {name}", flush=True)
        if len(chosen) == count:
            return chosen
    raise SystemExit(f"only {len(chosen)} {SPLIT} patients show all of {VIS_CLASSES}")


class Renderer:
    """Front views of one patient, framed once and cropped to a box shared by
    all of that patient's images (so the slider never re-frames)."""

    def __init__(self, name, out_dir):
        self.name, self.out_dir = name, out_dir
        self.volume, self.spacing = scans.load_volume(name)
        self.labels = scans.load_labels(name)
        self.bounds = None        # set by `frame`, from the patient's study start
        self.frames = {}          # relative path -> RGB array, written by `save`
        os.makedirs(out_dir, exist_ok=True)

    def frame(self, params):
        self.bounds = render_module.frame_bounds(self.volume, params, self.spacing)

    def shot(self, params):
        win = render_module.render(self.volume, params, self.spacing, dict(DEFAULT_CAMERA), self.bounds,
                                   self.labels)
        return render_module.grab(win)[..., :3].copy()

    def keep(self, key, frame):
        """`frame` is written as `key`.png by `save`; returns that path."""
        self.frames[key] = frame
        return os.path.join(self.out_dir, f"{key}.png")

    def add(self, key, params):
        return self.keep(key, self.shot(params))

    def save(self):
        mask = np.zeros(next(iter(self.frames.values())).shape[:2], bool)
        for frame in self.frames.values():
            mask |= frame.max(axis=2) > CROP_THRESHOLD
        rows, cols = np.where(mask)
        top, bottom = max(rows.min() - CROP_MARGIN, 0), min(rows.max() + CROP_MARGIN, mask.shape[0])
        left, right = max(cols.min() - CROP_MARGIN, 0), min(cols.max() + CROP_MARGIN, mask.shape[1])
        for key, frame in self.frames.items():
            image = Image.fromarray(frame[top:bottom, left:right])
            width = round(image.width * IMAGE_HEIGHT / image.height)
            image.resize((width, IMAGE_HEIGHT), Image.Resampling.LANCZOS).save(
                os.path.join(self.out_dir, f"{key}.png"), optimize=True)


START_DRAWS = 40


def study_start(model, seed):
    """A task start (`rl.episodes.sample_start`, as every episode begins) in
    which the study classes show best: the draw whose least visible study
    class is most visible. The fixed `goals.starting_params` left the liver
    behind the lungs from the viewer's camera."""
    best, best_score = None, -np.inf
    for k in range(START_DRAWS):
        params = sample_start(np.random.default_rng(seed * 1000 + k))
        vis = goals.aggregate(model.features(params))["vis"]
        score = min(calibration.log_vis(vis[c] / goals.class_ceiling(model, c)) for c in VIS_CLASSES)
        if score > best_score:
            best, best_score = params, score
    return best


def ladders_for(name, model, renderer, start):
    """Each ladder: a sweep of renders, cut to `calibration.RUNGS` rungs of
    equal picture change (`calibration.even_steps`)."""
    out = {}
    for cls in VIS_CLASSES:
        sweep = calibration.height_sweep(model, start, cls)
        frames = [renderer.shot(p["params"]) for p in sweep]
        picked = calibration.even_steps(frames)
        out[f"{name}/{cls}/vis"] = {
            "kind": "visibility", "class": cls, "volume": name,
            "ceiling": float(goals.class_ceiling(model, cls)),
            "start_log_vis": calibration.log_vis(goals.aggregate(model.features(start))["vis"][cls]),
            "rungs": [{"image": renderer.keep(f"{cls}_vis_{k:02d}", frames[i]), "height": sweep[i]["height"],
                       "vis": sweep[i]["vis"], "log_vis": sweep[i]["log_vis"]} for k, i in enumerate(picked)]}
        levels = [round(sweep[i]["log_vis"], 2) for i in picked]
        print(f"[study] {name} {cls}: {len(picked)} rungs, log vis {levels}", flush=True)
    for cls in BRIGHT_CLASSES:
        sweep = calibration.shade_sweep(model, start, cls)
        frames = [renderer.shot(p["params"]) for p in sweep]
        picked = calibration.even_steps(frames)
        # Start in the middle of the picture path, not at the class's own colour:
        # bone is nearly white already, so lightening it changes almost nothing.
        out[f"{name}/{cls}/bright"] = {
            "kind": "brightness", "class": cls, "volume": name, "start_rung": len(picked) // 2,
            "rungs": [{"image": renderer.keep(f"{cls}_bright_{k:02d}", frames[i]), "shade": sweep[i]["shade"],
                       "bright": sweep[i]["bright"]} for k, i in enumerate(picked)]}
        levels = [round(sweep[i]["bright"], 2) for i in picked]
        print(f"[study] {name} {cls} brightness: {len(picked)} rungs, {levels}", flush=True)
    return out


def answers(policy, episode):
    """The answers part B rates, as the evaluation computes them (no keep repair)."""
    action, _ = policy.predict(episode.observation())
    plan = episode.params_for(planned(policy, episode, action))
    refined = hill_climb(episode.model, plan, episode.instruction, evaluations=200,
                         initial_step=REFINE_INITIAL_STEP, reference_params=episode.start_params)
    viewer = refined if episode.attainment(refined) > episode.attainment(plan) else plan
    return {"viewer": viewer,
            "search_200": hill_climb(episode.model, episode.start_params, episode.instruction, evaluations=200),
            "rule": rule_executor(episode.model, episode.start_params, episode.instruction)}


def ratings_for(name, model, renderer, policy, episodes, seed):
    """`seed` differs per patient, so the patients get different instructions."""
    sampler = EpisodeSampler([name], model_for_volume=lambda _n: model)
    items = []
    for k in range(episodes):
        episode = sampler.reset(seed * 1000 + k)
        start_image = renderer.add(f"rate_{k}_start", episode.start_params)
        for source, params in answers(policy, episode).items():
            items.append({"volume": name, "kind": episode.instruction["kind"],
                          "text": str(episode.instruction["text"]), "source": source,
                          "attainment": float(episode.attainment(params)), "start_image": start_image,
                          "answer_image": renderer.add(f"rate_{k}_{source}", params)})
        print(f"[study] {name} rate {k}: {items[-1]['text']!r} "
              + " ".join(f"{i['source']} {i['attainment']:.2f}" for i in items[-len(SOURCES):]), flush=True)
    return items


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--patients", type=int, default=PATIENTS)
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    print(f"[study] visibility on {visibility.use_device(os.environ.get('VISIBILITY_DEVICE', 'auto'))}")
    policy = policy_module.load_policy()
    if policy is None:
        raise SystemExit(f"no policy at {policy_module.POLICY_PATH}")
    image_root = os.path.join(calibration.STUDY_DIR, "images")
    shutil.rmtree(image_root, ignore_errors=True)
    manifest = {"version": calibration.MANIFEST_VERSION, "created": datetime.datetime.now().isoformat(),
                "split": SPLIT, "shell": list(transfer.UNLABELLED_PEAKS), "policy": policy_module.POLICY_PATH,
                "current_values": {"visibility": goals.VISIBILITY_STRENGTH, "absolute": goals.ABSOLUTE_LEVEL,
                                   "brightness": goals.BRIGHTNESS_STRENGTH},
                "ladders": {}, "ratings": []}
    for number, name in enumerate(choose_patients(scans.split_names(SPLIT), args.patients, args.seed)):
        model = visibility.for_volume(name)
        renderer = Renderer(name, os.path.join(image_root, name))
        start = study_start(model, args.seed)
        renderer.frame(start)
        manifest["ladders"].update(ladders_for(name, model, renderer, start))
        manifest["ratings"].extend(ratings_for(name, model, renderer, policy, args.episodes,
                                                args.seed * 100 + number))
        renderer.save()
    with open(calibration.MANIFEST_PATH, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=1)
    print(f"[study] {len(manifest['ladders'])} ladders, {len(manifest['ratings'])} rated answers "
          f"-> {calibration.MANIFEST_PATH}")


if __name__ == "__main__":
    main()
