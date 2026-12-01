"""Stress test of the viewer's command path before the user study: many
phrasings on several patients through exactly what the viewer runs
(`Session.command`, hybrid parser, policy + planning + 200-render search +
keep repair + colour guard), plus long chains with back/forward.

Per command it checks:
- parse: the command the parser produced against the expected one (the
  parser eval sets, and a generated grid of every class x direction x
  strength word, absolute level, brightness, show only, hide, compound,
  reset, camera); phrases expected to be refused must be refused;
- outcome: the named class's measured share of the image moved the asked way
  (opacity), its brightness moved the asked way (brightness), "show only"
  kept the named classes and took the rest down; "no change" is counted
  apart from "wrong way" (a class at its ceiling cannot grow);
- errors and latency.
Chains: random sequences of commands with back/forward in between; checks
that nothing raises and how far the classes nobody mentioned drift.

Writes nothing the viewer uses: its own session file and images under
--out. Needs Ollama (or llama-server) for the phrases the rule grammar does
not cover; --parser rule skips the LLM.

    .venv/bin/python -m tools.command_stress                     # ~20-30 min
    .venv/bin/python -m tools.command_stress --patients 1 --no-chains --limit 40   # quick look
"""
import argparse
import collections
import json
import os
import random
import time
import traceback
import zlib

import numpy as np

import commands
import render as render_module
import goals
import scans
import session as session_module
import visibility
from eval_parsers import matches

CLASS_WORD = {"skeleton": "bone", "lungs": "lungs", "soft": "soft tissue", "vessels": "vessels",
              "heart": "heart", "liver": "liver", "kidneys": "kidneys", "spleen": "spleen"}
STRENGTH_WORDS = {"slightly": ["a bit", "a little", "slightly"], "moderately": [""],
                  "strongly": ["a lot", "much", "way", "extremely"]}
RELATIVE_EPS = 0.02          # a share change smaller than 2 % of the class's own share is "no change"
BRIGHT_EPS = 0.01


def _sub(target, attribute, direction, strength=None, level=None):
    cmd = {"target": target, "attribute": attribute, "direction": direction, "strength": strength}
    if level is not None:
        cmd["level"] = level
    return cmd


def generated_phrases() -> list:
    """(text, expected command) for every class and instruction shape."""
    out = []
    for cls, word in CLASS_WORD.items():
        for direction, verb in (("increase", "more"), ("decrease", "less")):
            for strength, modifiers in STRENGTH_WORDS.items():
                for modifier in modifiers:
                    text = f"{modifier} {verb} {word}".strip()
                    out.append((text, _sub(cls, "opacity", direction, strength)))
        for level in ("low", "medium", "high"):
            out.append((f"{level} opacity for the {word}", _sub(cls, "opacity", "set", level=level)))
        for direction, verb in (("increase", "brighten"), ("decrease", "darken")):
            out.append((f"{verb} the {word}", _sub(cls, "brightness", direction, "moderately")))
        out.append((f"show only the {word}", _sub(cls, "opacity", "show_only")))
        out.append((f"hide the {word}", None))          # expected filled from whatever the grammar maps "hide" to
    classes = list(CLASS_WORD)
    rng = random.Random(0)
    for _ in range(16):
        a, b = rng.sample(classes, 2)
        out.append((f"more {CLASS_WORD[a]}, less {CLASS_WORD[b]}",
                    {"compound": [_sub(a, "opacity", "increase", "moderately"),
                                  _sub(b, "opacity", "decrease", "moderately")]}))
        out.append((f"show only the {CLASS_WORD[a]} and the {CLASS_WORD[b]}",
                    _sub(sorted([a, b]), "opacity", "show_only")))
    out += [("reset", None), ("rotate left", None), ("zoom in", None), ("tilt up a bit", None)]
    return [{"text": t, "expected": e, "source": "grid", "check_parse": e is not None} for t, e in out]


def eval_set_phrases() -> list:
    rows = []
    for path in ("data/parser_eval_set.json", "data/parser_eval_realistic.json"):
        for row in json.load(open(path, encoding="utf-8")):
            rows.append({"text": row["text"], "expected": row["expected"], "source": os.path.basename(path),
                         "check_parse": True})
    return rows


def _subs(cmd):
    return cmd["compound"] if isinstance(cmd, dict) and isinstance(cmd.get("compound"), list) else [cmd]


def outcome(cmd, before: dict, after: dict, supported: set) -> tuple:
    """("ok" | "no change" | "wrong way" | "n/a", detail) from the readouts before and after."""
    verdicts, details = [], []
    for sub in _subs(cmd):
        if not isinstance(sub, dict) or "camera" in sub:
            continue
        direction, attribute = sub.get("direction"), sub.get("attribute")
        targets = sub.get("target")
        targets = [t for t in (targets if isinstance(targets, list) else [targets]) if t in supported]
        if not targets or direction in ("reset", "set", None):
            continue
        if direction != "show_only" and attribute not in ("opacity", "brightness"):
            continue                    # peak centre or width: what the image should show is not defined
        vis_b, vis_a = before["class_visibility"], after["class_visibility"]
        if direction == "show_only":
            others = [c for c in supported if c not in targets]
            kept = all(vis_a[c] >= 0.8 * vis_b[c] or vis_a[c] > 0.01 for c in targets)
            down = sum(vis_a[c] for c in others) < sum(vis_b[c] for c in others) * 0.5 + 1e-4
            verdicts.append("ok" if kept and down else "wrong way")
            details.append(f"show only {targets}: kept={kept} others {sum(vis_b[c] for c in others):.3f}"
                           f"->{sum(vis_a[c] for c in others):.3f}")
            continue
        sign = 1 if direction == "increase" else -1
        for cls in targets:
            if attribute == "brightness":
                b, a = before["class_brightness"][cls], after["class_brightness"][cls]
                eps = BRIGHT_EPS
            else:
                b, a = vis_b[cls], vis_a[cls]
                eps = RELATIVE_EPS * max(b, 1e-3)
            change = a - b
            verdicts.append("ok" if sign * change > eps else "wrong way" if sign * change < -eps else "no change")
            details.append(f"{attribute} {cls} {b:.4f}->{a:.4f}")
    if not verdicts:
        return "n/a", ""
    worst = "wrong way" if "wrong way" in verdicts else "no change" if "no change" in verdicts else "ok"
    return worst, "; ".join(details)


def run_single(sess, phrase, parser) -> dict:
    sess.cursor = 0                                         # every phrase from the task's start
    start = sess.history[0]
    before = sess.readout(start["params"])
    row = {"text": phrase["text"], "source": phrase["source"], "volume": sess.scan,
           "start_image": start["image_path"]}
    started = time.perf_counter()
    try:
        state = sess.command(phrase["text"], parser=parser, mode="policy", defer_refine=False)
    except ValueError as exc:                                # the parser refused it
        row.update(parsed=None, refused=True, detail=str(exc)[:160])
        row["parse_ok"] = phrase["expected"] is None if phrase["check_parse"] else None
        row["ms"] = (time.perf_counter() - started) * 1000
        return row
    except Exception as exc:                                 # anything else is a bug
        row.update(error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc()[-800:])
        return row
    step = state["current"]
    row["ms"] = step.get("timings", {}).get("total_ms", (time.perf_counter() - started) * 1000)
    row.update(parsed=step["cmd_dict"], mode=step.get("mode"), message=step.get("message"), refused=False,
               image=step["image_path"], understood=step.get("understood"))
    if phrase["check_parse"]:
        row["parse_ok"] = matches(phrase["expected"], step["cmd_dict"]) if phrase["expected"] is not None else False
    after = sess.readout(step["params"])
    row["outcome"], row["detail"] = outcome(step["cmd_dict"], before, after, set(goals.goal_classes_for_volume(sess.scan)))
    return row


def run_chain(sess, phrases, length, rng, parser) -> dict:
    sess.cursor = 0
    start = sess.readout(sess.history[0]["params"])["class_visibility"]
    mentioned, errors, steps = set(), [], []
    for _ in range(length):
        roll = rng.random()
        if roll < 0.1:
            sess.back()
            steps.append("<back>")
            continue
        if roll < 0.15:
            sess.forward()
            steps.append("<forward>")
            continue
        phrase = rng.choice(phrases)
        try:
            state = sess.command(phrase["text"], parser=parser, mode="policy", defer_refine=False)
            for sub in _subs(state["current"]["cmd_dict"]):
                target = sub.get("target") if isinstance(sub, dict) else None
                mentioned.update(target if isinstance(target, list) else [target])
            steps.append(phrase["text"])
        except ValueError:
            steps.append(f"<refused: {phrase['text']}>")
        except Exception as exc:
            errors.append(f"{phrase['text']!r}: {type(exc).__name__}: {exc}")
    end = sess.readout(sess.history[sess.cursor]["params"])["class_visibility"]
    drift = {c: abs(np.log10((end[c] or 0) + goals.EPSILON) - np.log10((start[c] or 0) + goals.EPSILON))
             for c in goals.GOAL_CLASSES if c not in mentioned and start.get(c) is not None}
    return {"volume": sess.scan, "steps": steps, "errors": errors,
            "max_unmentioned_drift": max(drift.values()) if drift else 0.0,
            "drift": {c: round(v, 3) for c, v in drift.items()}}


GALLERY_ORDER = {"error": 0, "wrong way": 1, "parse": 2, "no change": 3, "ok": 4, "n/a": 5, "refused": 6}


def _verdict(row):
    if "error" in row:
        return "error"
    if row.get("refused"):
        return "refused"
    if row.get("parse_ok") is False:
        return "parse"
    return row.get("outcome", "n/a")


def gallery(rows, out_dir):
    """gallery.html: start and answer side by side per command, problems first."""
    import html
    rel = lambda p: os.path.relpath(p, out_dir) if p else ""                     # noqa: E731
    cards = []
    for row in sorted(rows, key=lambda r: (GALLERY_ORDER[_verdict(r)], r["volume"], r["text"])):
        verdict = _verdict(row)
        parsed = html.escape(json.dumps(row.get("parsed"))) if row.get("parsed") else ""
        note = html.escape(row.get("message") or row.get("error") or row.get("detail") or "")
        images = "".join(f'<img loading="lazy" src="{rel(p)}">' for p in (row.get("start_image"), row.get("image")) if p)
        cards.append(f'<div class="card {verdict.replace(" ", "-")}"><div class="imgs">{images}</div>'
                     f'<p class="t">&ldquo;{html.escape(row["text"])}&rdquo;</p>'
                     f'<p class="m"><b>{verdict}</b> &middot; {row["volume"]} &middot; {row.get("ms", 0):.0f} ms</p>'
                     f'<p class="m">{parsed}</p><p class="m">{note}</p></div>')
    counts = collections.Counter(_verdict(r) for r in rows)
    filters = "".join(f'<button onclick="show(\'{k.replace(" ", "-")}\')">{k} ({counts[k]})</button>'
                      for k in sorted(counts, key=GALLERY_ORDER.get))
    page = f"""<!doctype html><meta charset="utf-8"><title>Command stress test</title>
<style>body{{background:#111;color:#ddd;font:13px system-ui;margin:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(420px,1fr));gap:12px}}
.card{{background:#1b1b1b;border:1px solid #333;border-radius:8px;padding:8px}}
.card.wrong-way,.card.error{{border-color:#e5534b}}.card.parse,.card.no-change{{border-color:#c69026}}
.imgs{{display:grid;grid-template-columns:1fr 1fr;gap:4px}}.imgs img{{width:100%;background:#000}}
.t{{font-size:15px;margin:6px 0 2px}}.m{{margin:2px 0;color:#999;word-break:break-word}}
button{{margin:0 6px 10px 0;background:#222;color:#ddd;border:1px solid #444;border-radius:6px;padding:4px 10px}}</style>
<p>Left: the task's start, right: the viewer's answer. <button onclick="show('')">all ({len(rows)})</button>{filters}</p>
<div class="grid">{"".join(cards)}</div>
<script>function show(k){{for(const c of document.querySelectorAll('.card'))c.style.display=!k||c.classList.contains(k)?'':'none'}}</script>"""
    with open(os.path.join(out_dir, "gallery.html"), "w", encoding="utf-8") as stream:
        stream.write(page)


def _rescore(row):
    """Older rows scored centre/width commands by visibility; they have no expected outcome."""
    subs = [x for x in _subs(row.get("parsed")) if isinstance(x, dict)]
    if subs and all(x.get("attribute") not in ("opacity", "brightness") and x.get("direction") != "show_only"
                    for x in subs):
        row["outcome"] = "n/a"
    return row


def report(rows, chains, out_dir):
    rows = [_rescore(r) for r in rows]
    lines = []
    n = len(rows)
    errors = [r for r in rows if "error" in r]
    parse_rows = [r for r in rows if r.get("parse_ok") is not None]
    parse_bad = [r for r in parse_rows if not r["parse_ok"]]
    outcomes = collections.Counter(r.get("outcome") for r in rows if "outcome" in r)
    ms = sorted(r["ms"] for r in rows if "ms" in r and not r.get("refused"))
    lines.append(f"{n} commands on {len({r['volume'] for r in rows})} patients")
    lines.append(f"errors (exceptions): {len(errors)}")
    lines.append(f"parse: {len(parse_rows) - len(parse_bad)}/{len(parse_rows)} as expected")
    lines.append("outcome: " + ", ".join(f"{k} {v}" for k, v in outcomes.most_common()))
    if ms:
        lines.append(f"latency: median {np.median(ms):.0f} ms, p95 {ms[int(0.95 * (len(ms) - 1))]:.0f} ms, "
                     f"max {ms[-1]:.0f} ms")
    if chains:
        drifts = [c["max_unmentioned_drift"] for c in chains]
        lines.append(f"chains: {len(chains)}, errors {sum(len(c['errors']) for c in chains)}, "
                     f"max drift of unmentioned classes median {np.median(drifts):.2f} log10, max {max(drifts):.2f}")
    lines.append("")

    def section(title, items, fmt):
        if items:
            lines.append(f"## {title} ({len(items)})")
            lines.extend(fmt(i) for i in items)
            lines.append("")

    section("Exceptions", errors, lambda r: f"- [{r['volume']}] {r['text']!r}: {r['error']}")
    seen = set()
    unique_bad = [r for r in parse_bad if not (r["text"] in seen or seen.add(r["text"]))]
    section("Parsed differently than expected (per phrase)", unique_bad,
            lambda r: f"- {r['text']!r} ({r['source']}): got {json.dumps(r.get('parsed'))}")
    by_text = collections.defaultdict(list)
    for r in rows:
        if r.get("outcome") == "wrong way":
            by_text[r["text"]].append(r)
    section("Image moved the wrong way", sorted(by_text.items(), key=lambda kv: -len(kv[1])),
            lambda kv: f"- {kv[0]!r} on {len(kv[1])} patient(s): {kv[1][0]['detail']}")
    nochange = collections.Counter(r["text"] for r in rows if r.get("outcome") == "no change")
    section("No measurable change", nochange.most_common(),
            lambda kv: f"- {kv[0]!r} on {kv[1]} patient(s)")
    slow = sorted((r for r in rows if r.get("ms", 0) > 3000), key=lambda r: -r["ms"])[:15]
    section("Slowest (> 3 s)", slow, lambda r: f"- {r['ms']:.0f} ms [{r['volume']}] {r['text']!r}")
    for chain in chains:
        if chain["errors"]:
            section(f"Chain errors on {chain['volume']}", chain["errors"], lambda e: f"- {e}")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "report.md"), "w", encoding="utf-8") as stream:
        stream.write(text)
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--patients", type=int, default=4, help="demo scans first, then val_extra")
    parser.add_argument("--parser", default="hybrid", choices=("hybrid", "rule", "llm"))
    parser.add_argument("--limit", type=int, default=None, help="phrases per patient (quick runs)")
    parser.add_argument("--chains", type=int, default=3, help="chains per patient")
    parser.add_argument("--chain-length", type=int, default=15)
    parser.add_argument("--no-chains", action="store_true")
    parser.add_argument("--out", default="out/command_stress")
    parser.add_argument("--fresh", action="store_true", help="ignore the results of an earlier run")
    parser.add_argument("--report-only", action="store_true", help="rebuild report and gallery from --out")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if args.report_only:
        rows = [json.loads(line) for line in open(os.path.join(args.out, "rows.jsonl"), encoding="utf-8")]
        chains_path = os.path.join(args.out, "chains.jsonl")
        chains = [json.loads(line) for line in open(chains_path, encoding="utf-8")] if os.path.exists(chains_path) else []
        report(rows, chains, args.out)
        gallery([_rescore(r) for r in rows], args.out)
        return
    session_module.IMAGE_DIR = os.path.join(args.out, "images")          # never the viewer's out/ui_images
    commands.UTTERANCE_LOG_PATH = os.path.join(args.out, "utterances.jsonl")
    if hasattr(commands, "LLM_LOG_PATH"):
        commands.LLM_LOG_PATH = os.path.join(args.out, "llm_requests.jsonl")
    print(f"[stress] visibility on {visibility.use_device(os.environ.get('VISIBILITY_DEVICE', 'auto'))}")
    # One scan on the GPU at a time: with Ollama's model loaded (~4 GB) the
    # renderer's cache of four volumes ran an 8 GB card out of memory.
    render_module.PIPELINE_CACHE_SIZE = 1
    render_module.MASKED_VOLUME_CACHE_SIZE = 1
    phrases = eval_set_phrases() + generated_phrases()
    if args.limit:
        phrases = random.Random(1).sample(phrases, min(args.limit, len(phrases)))
    patients = (scans.demo_names() + scans.split_names("val_extra"))[:args.patients]

    # Resumable: a patient whose phrases are all in rows.jsonl is not rerun, and its
    # chains only if chains.jsonl lacks them (--fresh starts over).
    rows_path, chains_path = os.path.join(args.out, "rows.jsonl"), os.path.join(args.out, "chains.jsonl")
    if args.fresh:
        for path in (rows_path, chains_path):
            if os.path.exists(path):
                os.remove(path)
    rows = [json.loads(line) for line in open(rows_path, encoding="utf-8")] if os.path.exists(rows_path) else []
    chains = [json.loads(line) for line in open(chains_path, encoding="utf-8")] if os.path.exists(chains_path) else []
    for volume in patients:
        done_rows = sum(r["volume"] == volume for r in rows) == len(phrases)
        done_chains = args.no_chains or any(c["volume"] == volume for c in chains)
        if done_rows and done_chains:
            print(f"[stress] {volume}: already done", flush=True)
            continue
        sess = session_module.Session(volume, path=os.path.join(args.out, "session.json"))
        sess.switch_dataset(volume)                           # a fresh history on this scan
        if not done_rows:
            rows = [r for r in rows if r["volume"] != volume]
            print(f"[stress] {volume}: {len(phrases)} phrases", flush=True)
            with open(rows_path, "w", encoding="utf-8") as stream:
                stream.writelines(json.dumps(r, default=str) + "\n" for r in rows)
            for k, phrase in enumerate(phrases):
                row = run_single(sess, phrase, args.parser)
                rows.append(row)
                with open(rows_path, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row, default=str) + "\n")
                if "error" in row:
                    print(f"[stress] ERROR {volume} {phrase['text']!r}: {row['error']}", flush=True)
                if k % 50 == 0:
                    print(f"[stress] {volume} {k}/{len(phrases)}", flush=True)
        if not done_chains:
            rng = random.Random(zlib.crc32(volume.encode()))
            usable = [p for p in phrases if p["expected"] is not None or p["source"] == "grid"]
            for _ in range(args.chains):
                chain = run_chain(sess, usable, args.chain_length, rng, args.parser)
                chains.append(chain)
                with open(chains_path, "a", encoding="utf-8") as stream:
                    stream.write(json.dumps(chain) + "\n")
    report(rows, chains, args.out)
    gallery(rows, args.out)
    print(f"[stress] gallery: {os.path.abspath(os.path.join(args.out, 'gallery.html'))}")


if __name__ == "__main__":
    main()
