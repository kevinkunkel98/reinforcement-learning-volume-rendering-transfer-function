/* /study: the calibration study (calibration.py).
 *
 * The plan for a participant code comes from /api/study/plan (the same code
 * always gets the same trials, and answered trials are skipped, so a reload
 * resumes). Part 1 trials ("adjust") step a slider through a ladder of
 * renders; part 2 trials ("rate") take a 1-5 rating. Decision time runs from
 * when the trial's images have loaded to the answer.
 */
const PARTICIPANT_KEY = "studyParticipant";
const el = (id) => document.getElementById(id);

let trials = [];
let position = 0;
let shownAt = 0;
let moves = 0;
let busy = false;
const preloaded = new Map();

function storage(key, value) {
  try {
    if (value === undefined) return localStorage.getItem(key);
    localStorage.setItem(key, value);
  } catch (err) {
    return null;
  }
  return null;
}

function preload(urls) {
  for (const url of urls) {
    if (!preloaded.has(url)) {
      const image = new Image();
      image.src = url;
      preloaded.set(url, image);
    }
  }
}

function show(section) {
  for (const id of ["intro", "trial", "part2", "done"]) el(id).hidden = id !== section;
}

function updateProgress() {
  el("progress").textContent = `${Math.min(position + 1, trials.length)} / ${trials.length}`;
  el("progress-fill").style.width = `${(100 * position) / Math.max(trials.length, 1)}%`;
}

function imagesLoaded() {
  const images = [el("start-image"), el("after-image")];
  return Promise.all(images.map((img) => (img.complete ? Promise.resolve() : img.decode().catch(() => {}))));
}

const LABELS = {
  relative: ["less", "more"],
  absolute: ["less", "more"],
  brightness: ["darker", "lighter"],
};

async function showTrial() {
  updateProgress();
  if (position >= trials.length) {
    show("done");
    return;
  }
  const trial = trials[position];
  const previous = trials[position - 1];
  if (trial.part === "rate" && (!previous || previous.part !== "rate") && !el("part2").dataset.seen) {
    el("part2").dataset.seen = "1";
    show("part2");
    return;
  }
  show("trial");
  el("error").textContent = "";
  el("instruction").innerHTML = "";
  el("instruction").append(`“${trial.text}”`);
  if (trial.practice) {
    const tag = document.createElement("span");
    tag.className = "practice-tag";
    tag.textContent = "practice";
    el("instruction").append(tag);
  }
  el("start-image").src = trial.start;
  const adjusting = trial.part === "adjust";
  el("adjust-controls").hidden = !adjusting;
  el("rate-controls").hidden = adjusting;
  if (adjusting) {
    el("task-hint").textContent = "Move the slider until the right image shows what the instruction asks for.";
    el("after-caption").textContent = "After (your choice)";
    const [low, high] = LABELS[trial.kind] || LABELS.relative;
    const spans = el("slider-row").querySelectorAll("span");
    spans[0].textContent = low;
    spans[1].textContent = high;
    el("slider").max = String(trial.rungs.length - 1);
    el("slider").value = String(trial.initial);
    el("after-image").src = trial.rungs[trial.initial];
    preload(trial.rungs);
  } else {
    el("task-hint").textContent = "How well does the right image follow the instruction?";
    el("after-caption").textContent = "After";
    el("after-image").src = trial.answer;
  }
  // the next trial's images, so its first view is instant
  const next = trials[position + 1];
  if (next) preload(next.part === "adjust" ? [next.start, ...next.rungs] : [next.start, next.answer]);
  moves = 0;
  await imagesLoaded();
  shownAt = performance.now();
  (adjusting ? el("slider") : el("rate-controls").querySelector("button")).focus({ preventScroll: true });
}

async function submit(fields) {
  if (busy) return;
  busy = true;
  const trial = trials[position];
  try {
    const response = await fetch("/api/study/answer", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        participant: storage(PARTICIPANT_KEY),
        trial: trial.trial,
        decision_ms: performance.now() - shownAt,
        moves,
        ...fields,
      }),
    });
    if (!response.ok) throw new Error((await response.json()).detail || response.statusText);
    position += 1;
    await showTrial();
  } catch (err) {
    el("error").textContent = `Could not save: ${err.message}. Try again.`;
  } finally {
    busy = false;
  }
}

el("slider").addEventListener("input", () => {
  moves += 1;
  el("after-image").src = trials[position].rungs[Number(el("slider").value)];
});

el("confirm").addEventListener("click", () => submit({ chosen_rung: Number(el("slider").value) }));

for (const button of document.querySelectorAll(".rate-btn")) {
  button.addEventListener("click", () => submit({ rating: Number(button.dataset.rating) }));
}

document.addEventListener("keydown", (event) => {
  if (el("trial").hidden || busy) return;
  const trial = trials[position];
  if (!trial) return;
  if (trial.part === "adjust" && event.key === "Enter") {
    event.preventDefault();
    el("confirm").click();
  } else if (trial.part === "rate" && /^[1-5]$/.test(event.key)) {
    submit({ rating: Number(event.key) });
  }
});

async function begin(participant) {
  const response = await fetch(`/api/study/plan?participant=${encodeURIComponent(participant)}`);
  if (!response.ok) throw new Error((await response.json()).detail || response.statusText);
  const plan = await response.json();
  trials = plan.trials;
  const done = new Set(plan.done);
  position = trials.findIndex((t) => !done.has(t.trial));
  if (position < 0) position = trials.length;
  if (position > 0 && trials[position]?.part === "rate") el("part2").dataset.seen = "1";
  await showTrial();
}

el("begin").addEventListener("click", async () => {
  const participant = el("participant").value.trim();
  if (!participant) {
    el("participant").focus();
    return;
  }
  storage(PARTICIPANT_KEY, participant);
  try {
    await begin(participant);
  } catch (err) {
    el("intro-error").textContent = `Error: ${err.message}`;
  }
});

el("part2-go").addEventListener("click", async () => {
  show("trial");
  await showTrial();
});

el("participant").value = storage(PARTICIPANT_KEY) || "";
el("participant").addEventListener("keydown", (event) => {
  if (event.key === "Enter") el("begin").click();
});
show("intro");
