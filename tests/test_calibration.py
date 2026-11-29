"""The calibration study: ladders, trial plans and the response log."""
import collections
import json

import numpy as np
import pytest

import calibration
import goals
import visibility


def _manifest(rungs=21):
    def ladder(kind, cls, volume):
        entry = {"kind": kind, "class": cls, "volume": volume, "rungs": []}
        for k in range(rungs):
            rung = {"image": f"{calibration.STUDY_DIR}/images/{volume}/{cls}_{kind}_{k:02d}.png"}
            if kind == "visibility":
                rung.update(vis=0.001 * (k + 1), log_vis=calibration.log_vis(0.001 * (k + 1)))
            else:
                rung.update(bright=k / (rungs - 1))
            entry["rungs"].append(rung)
        if kind == "visibility":
            entry["ceiling"] = 0.001 * rungs
        else:
            entry["start_rung"] = rungs // 2
        return entry

    ladders = {}
    for volume in ("p1", "p2"):
        for cls in ("skeleton", "liver", "soft"):
            ladders[f"{volume}/{cls}/vis"] = ladder("visibility", cls, volume)
        ladders[f"{volume}/liver/bright"] = ladder("brightness", "liver", volume)
    ratings = [{"volume": "p1", "kind": "relative", "text": f"more liver {k}", "source": source,
                "attainment": 0.5, "start_image": f"{calibration.STUDY_DIR}/images/p1/rate_{k}_start.png",
                "answer_image": f"{calibration.STUDY_DIR}/images/p1/rate_{k}_{source}.png"}
               for k in range(6) for source in ("viewer", "search_200", "rule")]
    return {"version": calibration.MANIFEST_VERSION, "created": "now", "shell": ["skeleton", "soft"],
            "ladders": ladders, "ratings": ratings}


def test_even_steps_spread_the_picture_change():
    # most of the change happens in the last few frames, as with the liver
    frames = [np.full((4, 4, 3), v, np.uint8) for v in [0, 1, 2, 3, 4, 5, 60, 120, 180, 240]]
    picked = calibration.even_steps(frames, count=5)
    assert picked[0] == 0 and picked[-1] == len(frames) - 1
    assert picked == sorted(set(picked))
    assert sum(i >= 6 for i in picked) >= 3            # the rungs follow the change, not the index


def test_even_steps_on_a_frozen_picture():
    frames = [np.zeros((2, 2, 3), np.uint8)] * 5
    assert calibration.even_steps(frames) == [0]


def test_height_sweep_ends_where_visibility_peaks():
    model = visibility.for_volume("ts_s9001")
    sweep = calibration.height_sweep(model, goals.starting_params(), "liver", probes=12)
    levels = [p["log_vis"] for p in sweep]
    assert len(sweep) >= 2 and levels[-1] == max(levels)
    assert all(a["height"] < b["height"] for a, b in zip(sweep, sweep[1:]))


def test_shade_sweep_keeps_the_start_colour_in_the_middle():
    model = visibility.for_volume("ts_s9001")
    start = goals.starting_params()
    sweep = calibration.shade_sweep(model, start, "liver", probes=5)
    assert np.allclose(sweep[2]["params"], start)
    assert sweep[0]["bright"] <= sweep[2]["bright"] <= sweep[-1]["bright"]


def test_plan_is_stable_and_balanced():
    manifest = _manifest()
    plan = calibration.plan_trials(manifest, "p-07")
    assert plan == calibration.plan_trials(manifest, "p-07")
    assert plan != calibration.plan_trials(manifest, "p-08")
    assert [t["trial"] for t in plan] == list(range(len(plan)))

    main = [t for t in plan if t["part"] == "adjust" and not t.get("practice") and "repeat_of" not in t]
    cells = collections.Counter((t["kind"], t.get("strength") or t.get("level"), t["direction"]) for t in main)
    for strength in calibration.STRENGTHS:
        for direction in ("increase", "decrease"):
            assert cells[("relative", strength, direction)] == calibration.RELATIVE_PER_CELL
    for level in calibration.LEVELS:
        assert cells[("absolute", level, None)] == calibration.ABSOLUTE_PER_LEVEL
    assert sum(1 for t in plan if "repeat_of" in t) == calibration.REPEATS
    assert all(plan[t["repeat_of"]]["ladder"] == t["ladder"] for t in plan if "repeat_of" in t)

    rated = [t for t in plan if t["part"] == "rate"]
    assert len(rated) == calibration.RATINGS
    sources = collections.Counter(manifest["ratings"][t["rating"]]["source"] for t in rated)
    assert set(sources.values()) == {calibration.RATINGS // 3}


def test_starts_leave_room_and_the_slider_never_starts_on_them():
    manifest = _manifest()
    for participant in ("a", "b", "c"):
        for t in calibration.plan_trials(manifest, participant):
            if t["part"] != "adjust":
                continue
            count = len(manifest["ladders"][t["ladder"]]["rungs"])
            assert t["initial_rung"] != t["start_rung"] or "repeat_of" in t
            if t["kind"] == "relative" and t["direction"] == "increase":
                assert t["start_rung"] <= count - 1 - calibration.HEADROOM_RUNGS
            if t["kind"] == "relative" and t["direction"] == "decrease":
                assert t["start_rung"] >= calibration.FIRST_VISIBLE_RUNG + calibration.HEADROOM_RUNGS


def test_response_row_measures_the_chosen_render():
    manifest = _manifest()
    trial = next(t for t in calibration.plan_trials(manifest, "x") if t["kind"] == "relative")
    row = calibration.response_row(manifest, "x", trial, {"chosen_rung": trial["start_rung"] + 3})
    rungs = manifest["ladders"][trial["ladder"]]["rungs"]
    assert row["change"] == pytest.approx(rungs[trial["start_rung"] + 3]["log_vis"] - rungs[trial["start_rung"]]["log_vis"])
    with pytest.raises(ValueError):
        calibration.response_row(manifest, "x", trial, {"chosen_rung": 99})
    rate = next(t for t in calibration.plan_trials(manifest, "x") if t["part"] == "rate")
    assert calibration.response_row(manifest, "x", rate, {"rating": 4})["rating_value"] == 4
    with pytest.raises(ValueError):
        calibration.response_row(manifest, "x", rate, {"rating": 6})


def test_answers_are_logged_and_a_reload_resumes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    import server

    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(_manifest()))
    monkeypatch.setattr(calibration, "MANIFEST_PATH", str(path))
    monkeypatch.setattr(calibration, "RESPONSES_PATH", str(tmp_path / "responses.jsonl"))
    monkeypatch.setattr(calibration, "load_manifest", lambda p=str(path): json.loads(path.read_text()))
    client = TestClient(server.app)

    plan = client.get("/api/study/plan", params={"participant": "p1"}).json()
    first = plan["trials"][0]
    assert "start_rung" not in first and "change" not in first          # nothing measured is shown
    assert client.post("/api/study/answer", json={"participant": "p1", "trial": 0, "chosen_rung": 5}).status_code == 200
    assert client.post("/api/study/answer", json={"participant": "p1", "trial": 0, "chosen_rung": 99}).status_code == 400
    assert client.get("/api/study/plan", params={"participant": "p1"}).json()["done"] == [0]
    rows = [json.loads(line) for line in (tmp_path / "responses.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["chosen_rung"] == 5 and "change" in rows[0]
