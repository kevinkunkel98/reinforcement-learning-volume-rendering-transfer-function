"""The calibration study (`/study`): what do people mean by "a bit less bone",
"less bone", "a lot less bone", "way less bone" -- and does the viewer's
answer look like what they asked for?

Part A, method of adjustment. A trial shows the start render and an
instruction; a slider steps through a ladder of renders in which only the
named class changes (its peak height for visibility, its colour for
brightness). The participant picks the render that matches the instruction
best. What is stored is the *measured* change of the chosen render against
the start (log10 visibility as `goals.distance` uses it, or brightness), so
the median per word is directly a candidate value for
`goals.VISIBILITY_STRENGTH` / `ABSOLUTE_LEVEL` / `BRIGHTNESS_STRENGTH`. The
policy reads goals as numbers (`rl.episodes.build_observation`), so new values
inside the trained range need no retraining.

Part B, ratings. The start, an instruction from the task's sampler and one
answer (the viewer's policy + planning + 200 renders, search from the start,
or the rule executor), rated 1-5 for "did the image change as asked?"; the
answer's attainment is stored for the correlation, never shown.

Ladders, answers and images are made offline by
`tools/make_calibration_study.py` (patients from val_extra: the new CTs, never
used in training) into `out/study/`; this module only plans trials per
participant and logs responses to `out/study/responses.jsonl`.
"""
import datetime
import hashlib
import json
import math
import os
import threading

import numpy as np
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

import goals
import transfer

STUDY_DIR = "out/study"
MANIFEST_PATH = os.path.join(STUDY_DIR, "manifest.json")
RESPONSES_PATH = os.path.join(STUDY_DIR, "responses.jsonl")
MANIFEST_VERSION = 1

# --- ladders ----------------------------------------------------------------

RUNGS = 21                # renders per ladder
SWEEP_PROBES = 80         # renders a ladder is chosen from
MIN_HEIGHT = 1e-4         # a peak this low leaves even the liver invisible
SHADE_RANGE = 0.9         # darkest / lightest colour: 90 % towards black / white


def log_vis(value: float) -> float:
    """log10 visibility with the task's floor, the scale of `goals.distance`."""
    return math.log10(value + goals.EPSILON)


def _with_height(params: np.ndarray, goal_class: str, height: float) -> np.ndarray:
    out = np.array(params, dtype=np.float64)
    out[transfer.ANATOMICAL_PEAK_INDEX[goal_class] * transfer.PARAMS_PER_PEAK + 2] = transfer._from_unit(height)
    return out


def _with_shade(params: np.ndarray, goal_class: str, shade: float) -> np.ndarray:
    """The class's colour darkened (shade < 0, towards black) or lightened
    (shade > 0, towards white); 0 is the colour of `params`."""
    out = np.array(params, dtype=np.float64)
    first = transfer.ANATOMICAL_PEAK_INDEX[goal_class] * transfer.PARAMS_PER_PEAK + 3
    rgb = np.array([transfer._unit(v) for v in out[first:first + 3]])
    rgb = rgb * (1.0 + shade) if shade < 0 else rgb + (1.0 - rgb) * shade
    out[first:first + 3] = [transfer._from_unit(v) for v in np.clip(rgb, 0.0, 1.0)]
    return out


# Rungs are spaced by how much the *picture* changes, not by the measured
# value: on ts_s0046 the liver's visibility reaches 80 % of its maximum at peak
# height 0.01, where the render barely shows it, and the step from a faint to a
# solid liver is under 0.1 log10. Equal steps in log visibility would put most
# rungs on near-identical images. The rows store the measured value of the
# chosen rung, so the analysis stays on the task's scale.

def height_sweep(model, start_params: np.ndarray, goal_class: str, probes: int = SWEEP_PROBES) -> list:
    """`goal_class`'s peak height from `MIN_HEIGHT` to where its visibility
    peaks (higher, the class hides behind itself), everything else as in
    `start_params`. Each probe: {"params", "height", "vis", "log_vis"}."""
    probes_out = []
    for height in np.geomspace(MIN_HEIGHT, 1.0, probes):
        params = _with_height(start_params, goal_class, float(height))
        vis = float(goals.aggregate(model.features(params))["vis"][goal_class])
        probes_out.append({"params": params, "height": float(height), "vis": vis, "log_vis": log_vis(vis)})
    top = int(np.argmax([p["log_vis"] for p in probes_out]))
    return probes_out[:top + 1]


def shade_sweep(model, start_params: np.ndarray, goal_class: str, probes: int = SWEEP_PROBES) -> list:
    """`goal_class`'s colour from dark to light. Each probe: {"params", "shade", "bright"}."""
    probes_out = []
    for shade in np.linspace(-SHADE_RANGE, SHADE_RANGE, probes):
        params = _with_shade(start_params, goal_class, float(shade))
        bright = float(goals.aggregate(model.features(params))["bright"][goal_class])
        probes_out.append({"params": params, "shade": float(shade), "bright": bright})
    return probes_out


def even_steps(frames: list, count: int = RUNGS) -> list:
    """Indices into `frames` (a sweep's renders, in order) that split the
    path through image space into `count - 1` equal steps of mean absolute
    pixel change; first and last always included."""
    steps = [0.0] + [float(np.abs(b.astype(np.float32) - a.astype(np.float32)).mean())
                     for a, b in zip(frames, frames[1:])]
    path = np.cumsum(steps)
    if path[-1] <= 0:
        return [0]
    chosen = []
    for target in np.linspace(0.0, path[-1], count):
        index = int(np.argmin(np.abs(path - target)))
        if index not in chosen:
            chosen.append(index)
    return sorted(chosen)


# --- trials -----------------------------------------------------------------

# The words under test. "moderately" is the bare verb; "extremely" is a fourth
# level the parser does not have yet (its lexicon maps "extremely" to strongly).
STRENGTHS = ("slightly", "moderately", "strongly", "extremely")
RELATIVE_PREFIX = {"slightly": "a bit ", "moderately": "", "strongly": "a lot ", "extremely": "way "}
BRIGHT_STRENGTHS = ("slightly", "moderately", "strongly")
LEVELS = tuple(goals.ABSOLUTE_LEVEL)
CLASS_LABEL = {"skeleton": "bone", "lungs": "lungs", "soft": "soft tissue", "vessels": "vessels",
               "liver": "liver", "kidneys": "kidneys", "spleen": "spleen", "heart": "heart"}

RELATIVE_PER_CELL = 2     # trials per (strength, direction): 4 x 2 x 2 = 16 (a 15-minute session)
ABSOLUTE_PER_LEVEL = 1    # 3
BRIGHT_PER_CELL = 1       # 3 x 2 = 6
REPEATS = 2               # relative trials shown again at the end (test-retest)
RATINGS = 9               # part B: 3 per source
PRACTICE = 2
HEADROOM_RUNGS = 8        # picture steps the start leaves in the asked direction
FIRST_VISIBLE_RUNG = 2    # rungs 0-1 show the class (almost) not at all


def relative_text(goal_class: str, direction: str, strength: str) -> str:
    verb = "more" if direction == "increase" else "less"
    return f"{RELATIVE_PREFIX[strength]}{verb} {CLASS_LABEL[goal_class]}"


def absolute_text(goal_class: str, level: str) -> str:
    return f"{level} opacity for the {CLASS_LABEL[goal_class]}"


def brightness_text(goal_class: str, direction: str, strength: str) -> str:
    verb = "brighten" if direction == "increase" else "darken"
    return f"{verb} the {CLASS_LABEL[goal_class]}" + {"slightly": " a bit", "moderately": "", "strongly": " a lot"}[strength]


def _start_rung(count: int, direction: str, rng) -> int:
    """A start rung that leaves `HEADROOM_RUNGS` picture steps in the asked
    direction and does not start on a (nearly) invisible class."""
    if direction == "increase":
        low, high = FIRST_VISIBLE_RUNG, count - 1 - HEADROOM_RUNGS
    else:
        low, high = FIRST_VISIBLE_RUNG + HEADROOM_RUNGS, count - 1
    if high < low:
        return low if direction == "decrease" else high
    return int(rng.integers(low, high + 1))


def _seed(participant: str) -> int:
    return int(hashlib.sha256(participant.encode()).hexdigest()[:8], 16)


def plan_trials(manifest: dict, participant: str) -> list:
    """The participant's trials in order, the same on every call. Each trial
    names its ladder (or rating item), the start rung and the slider's
    initial rung -- never the start itself, so nobody is anchored on "no
    change"."""
    rng = np.random.default_rng(_seed(participant))
    vis_ladders = [k for k, v in manifest["ladders"].items() if v["kind"] == "visibility"]
    bright_ladders = [k for k, v in manifest["ladders"].items() if v["kind"] == "brightness"]

    orders = {}

    def take(pool):
        """Round-robin over a shuffled order, so every ladder is used about equally."""
        key = tuple(pool)
        if not orders.get(key):
            orders[key] = [str(k) for k in rng.permutation(pool)]
        return orders[key].pop()

    def adjust(kind, pool, text, direction=None, **fields):
        key = take(pool)
        ladder = manifest["ladders"][key]
        count = len(ladder["rungs"])
        if ladder["kind"] == "brightness":
            start = ladder["start_rung"]
        elif direction is None:                      # absolute: any visible start
            start = int(rng.integers(FIRST_VISIBLE_RUNG, count))
        else:
            start = _start_rung(count, direction, rng)
        initial = int(rng.integers(count))
        while count > 2 and initial == start:
            initial = int(rng.integers(count))
        return {"part": "adjust", "kind": kind, "ladder": key, "class": ladder["class"],
                "volume": ladder["volume"], "direction": direction, "start_rung": start,
                "initial_rung": initial, "text": text(ladder["class"]), **fields}

    trials = []
    for strength in STRENGTHS:
        for direction in ("increase", "decrease"):
            for _ in range(RELATIVE_PER_CELL):
                trials.append(adjust("relative", vis_ladders, lambda c: relative_text(c, direction, strength),
                                     direction, strength=strength))
    for level in LEVELS:
        for _ in range(ABSOLUTE_PER_LEVEL):
            trials.append(adjust("absolute", vis_ladders, lambda c: absolute_text(c, level), level=level))
    for strength in BRIGHT_STRENGTHS:
        for direction in ("increase", "decrease"):
            for _ in range(BRIGHT_PER_CELL):
                trials.append(adjust("brightness", bright_ladders,
                                     lambda c: brightness_text(c, direction, strength), direction, strength=strength))
    trials = [trials[i] for i in rng.permutation(len(trials))]
    practice = [{**adjust("relative", vis_ladders, lambda c: relative_text(c, d, "moderately"), d,
                          strength="moderately"), "practice": True}
                for d in ("increase", "decrease")[:PRACTICE]]
    trials = practice + trials
    relative = [i for i, t in enumerate(trials) if t["kind"] == "relative" and not t.get("practice")]
    repeats = []
    for i in rng.choice(relative, size=min(REPEATS, len(relative)), replace=False):
        count = len(manifest["ladders"][trials[i]["ladder"]]["rungs"])
        repeats.append({**trials[i], "repeat_of": int(i), "initial_rung": int(rng.integers(count))})
    trials += repeats

    items = manifest.get("ratings", [])
    by_source = {}
    for index, item in enumerate(items):
        by_source.setdefault(item["source"], []).append(index)
    chosen = []
    sources = sorted(by_source)
    while sources and len(chosen) < min(RATINGS, len(items)):
        for source in sources:
            left = [i for i in by_source[source] if i not in chosen]
            if left and len(chosen) < RATINGS:
                chosen.append(int(rng.choice(left)))
        if all(not [i for i in by_source[s] if i not in chosen] for s in sources):
            break
    ratings = [{"part": "rate", "rating": i, "text": items[i]["text"], "volume": items[i]["volume"]}
               for i in rng.permutation(chosen)]

    plan = trials + ratings
    for number, trial in enumerate(plan):
        trial["trial"] = number
    return plan


# --- serving ----------------------------------------------------------------

_LOCK = threading.Lock()
_manifest_cache = {}


def load_manifest(path: str = MANIFEST_PATH) -> dict:
    mtime = os.path.getmtime(path)
    if _manifest_cache.get("mtime") != (path, mtime):
        with open(path, encoding="utf-8") as stream:
            manifest = json.load(stream)
        if manifest.get("version") != MANIFEST_VERSION:
            raise ValueError(f"{path}: manifest version {manifest.get('version')}, expected {MANIFEST_VERSION}")
        _manifest_cache.update(mtime=(path, mtime), manifest=manifest)
    return _manifest_cache["manifest"]


def _image_url(path: str) -> str:
    return "/study-images/" + os.path.relpath(path, os.path.join(STUDY_DIR, "images"))


def trial_view(manifest: dict, trial: dict) -> dict:
    """What the page needs for one trial: text and image URLs, no measurements."""
    view = {k: trial[k] for k in ("trial", "part", "text") if k in trial}
    view["practice"] = bool(trial.get("practice"))
    if trial["part"] == "adjust":
        ladder = manifest["ladders"][trial["ladder"]]
        view.update(kind=trial["kind"], start=_image_url(ladder["rungs"][trial["start_rung"]]["image"]),
                    rungs=[_image_url(r["image"]) for r in ladder["rungs"]],
                    initial=trial["initial_rung"])
    else:
        item = manifest["ratings"][trial["rating"]]
        view.update(start=_image_url(item["start_image"]), answer=_image_url(item["answer_image"]))
    return view


def response_row(manifest: dict, participant: str, trial: dict, answer: dict) -> dict:
    """One log row: the trial, the participant's answer and what it measures."""
    row = {"timestamp": datetime.datetime.now().isoformat(), "participant": participant,
           "manifest": manifest["created"], "shell": manifest["shell"], **trial,
           "decision_ms": answer.get("decision_ms"), "moves": answer.get("moves")}
    if trial["part"] == "adjust":
        rungs = manifest["ladders"][trial["ladder"]]["rungs"]
        chosen = int(answer["chosen_rung"])
        if not 0 <= chosen < len(rungs):
            raise ValueError(f"chosen_rung {chosen} outside 0..{len(rungs) - 1}")
        start, pick = rungs[trial["start_rung"]], rungs[chosen]
        row["chosen_rung"] = chosen
        # the pick is censored when the ladder ends there
        row["at_end"] = "top" if chosen == len(rungs) - 1 else "bottom" if chosen == 0 else None
        if manifest["ladders"][trial["ladder"]]["kind"] == "visibility":
            row.update(start_log_vis=start["log_vis"], chosen_log_vis=pick["log_vis"],
                       change=pick["log_vis"] - start["log_vis"],
                       share_of_ceiling=pick["vis"] / manifest["ladders"][trial["ladder"]]["ceiling"])
        else:
            row.update(start_bright=start["bright"], chosen_bright=pick["bright"],
                       change=pick["bright"] - start["bright"])
    else:
        rating = int(answer["rating"])
        if not 1 <= rating <= 5:
            raise ValueError(f"rating {rating} outside 1..5")
        item = manifest["ratings"][trial["rating"]]
        row.update(rating_value=rating, source=item["source"], attainment=item["attainment"],
                   kind=item["kind"])
    return row


router = APIRouter()


class AnswerRequest(BaseModel):
    participant: str
    trial: int
    chosen_rung: int | None = None
    rating: int | None = None
    decision_ms: float | None = None
    moves: int | None = None


def _plan_for(participant: str):
    participant = participant.strip()
    if not participant:
        raise HTTPException(status_code=400, detail="participant id missing")
    try:
        manifest = load_manifest()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="no study yet -- run tools/make_calibration_study.py")
    return manifest, plan_trials(manifest, participant)


def _answered(participant: str) -> set:
    done = set()
    if os.path.exists(RESPONSES_PATH):
        with open(RESPONSES_PATH, encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("participant") == participant:
                    done.add(row["trial"])
    return done


@router.get("/study")
async def study_page():
    return FileResponse("static/study.html")


@router.get("/api/study/plan")
async def plan_route(participant: str):
    manifest, plan = _plan_for(participant)
    done = _answered(participant.strip())
    return {"trials": [trial_view(manifest, t) for t in plan], "done": sorted(done)}


@router.post("/api/study/answer")
async def answer_route(req: AnswerRequest):
    manifest, plan = _plan_for(req.participant)
    if not 0 <= req.trial < len(plan):
        raise HTTPException(status_code=400, detail=f"unknown trial {req.trial}")
    try:
        row = response_row(manifest, req.participant.strip(), plan[req.trial], req.model_dump())
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    with _LOCK:
        os.makedirs(STUDY_DIR, exist_ok=True)
        with open(RESPONSES_PATH, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")
    return {"ok": True}
