import { names, models, rank, percent, describe, draw } from "./display.mjs";

const el = id => document.getElementById(id);
let data, worker, timer;
let active = 0;
let version = 0;
const cache = new Map();

function showResult(key, probs, augmented, compare) {
  const ordered = rank(probs, data.models[key].weights, augmented);
  const first = ordered[0].index;
  const correct = first === data.cases[active].label;
  const bars = ordered.slice(0, 3).map(({ index, p }) =>
    `<li class="${index === first ? "winner" : ""}">
      <span>${names[index]}</span>
      <span class="track" aria-hidden="true"><span style="width:${100 * p}%"></span></span>
      <b>${percent(p).replace("<", "&lt;")}</b>
    </li>`).join("");
  return `<div class="output" data-model="${key}">
    <span class="result-title">${compare ? models[key] : "Prediction"}</span>
    <div class="topline">
      <h2 class="prediction">${names[first]}</h2>
      <span class="badge${correct ? "" : " miss"}">
        <svg viewBox="0 0 24 24" aria-hidden="true"><path d="${correct ? "m5 12 4 4 10-10" : "M6 6l12 12M6 18 18 6"}"/></svg>
        ${correct ? "Match" : "Mismatch"}
      </span>
    </div>
    <ol class="scores" aria-label="Top three classes">${bars}</ol>
  </div>`;
}

function status(state, message) {
  el("status").dataset.state = state;
  el("status").textContent = message;
  el("notice").hidden = state !== "saved";
  el("pending").hidden = state !== "loading";
}

function predict() {
  const id = ++version;
  clearTimeout(timer);
  const choice = document.querySelector("input[name=model]:checked").value;
  const keys = choice === "both" ? ["dil", "conv"] : [choice];
  const augmented = el("tta").checked;
  const sample = data.cases[active];
  const mode = augmented ? "tta" : "plain";
  const token = key => active + "-" + key + "-" + mode;
  function paint(live) {
    const outputs = keys.map(key => showResult(key,
      live ? cache.get(token(key)) : sample[key][mode], augmented, keys.length === 2));
    const caption = augmented
      ? "Ranked by weighted score. Bars show mean probabilities before weighting."
      : "Top three classes by model probability · Single view";
    el("result").innerHTML = `<div class="${keys.length === 2 ? "comparison" : "single"}">${outputs.join("")}</div>
      <p class="caption">${caption}</p>`;
    el("result").dataset.source = live ? "live" : "saved";
  }
  function fallback() {
    if (version !== id) return;
    clearTimeout(timer);
    worker?.terminate();
    worker = undefined;
    paint(false);
    status("saved", "Saved results");
  }
  const missing = keys.filter(key => !cache.has(token(key)));
  if (!missing.length) {
    paint(true);
    status("live", "On-device inference");
    return;
  }
  paint(false);
  status("loading", "Running locally…");
  try {
    worker ??= new Worker("./inference.mjs", { type: "module" });
    worker.onerror = fallback;
    worker.onmessageerror = fallback;
    worker.onmessage = ({ data: reply }) => {
      if (id !== version || reply.id !== id) return;
      clearTimeout(timer);
      if (reply.error) return fallback();
      try {
        for (const key of missing) {
          const values = reply.results[key];
          const reference = sample[key][mode];
          const weights = data.models[key].weights;
          if (rank(values, weights, augmented)[0].index !== rank(reference, weights, augmented)[0].index ||
              values.some((p, i) => Math.abs(p - reference[i]) > 0.00005)) return fallback();
        }
        for (const key of missing) cache.set(token(key), reply.results[key]);
        paint(true);
        status("live", "On-device inference");
      } catch {
        fallback();
      }
    };
    timer = setTimeout(fallback, 45000);
    worker.postMessage({ id, keys: missing, models: data.models, map: sample.map, augmented });
  } catch {
    fallback();
  }
}

function select(index) {
  active = index;
  const { label, map } = data.cases[active];
  const stats = describe(map);
  const sample = "Example " + (active % 3 + 1) + " / 3";
  el("truth").textContent = names[label];
  el("counter").textContent = sample;
  el("pass").textContent = stats.pass;
  el("fail").textContent = stats.fail;
  el("dims").textContent = stats.width + " × " + stats.height + " grid";
  el("map").setAttribute("aria-label", names[label] + ". " + sample + ". " + stats.description);
  draw(el("map"), map);
  Array.from(el("gallery").children).forEach((button, i) => {
    button.setAttribute("aria-pressed", i === label);
  });
  predict();
}

function step(delta) {
  select(active - active % 3 + (active + 3 + delta) % 3);
}
el("guide").onclick = () => el("help").showModal();
el("credits").onclick = () => el("credits-panel").showModal();
el("prev").onclick = () => step(-1);
el("next").onclick = () => step(1);
el("retry").onclick = predict;
el("tta").onchange = predict;
document.querySelector("fieldset").onchange = predict;
el("expand").onclick = () => {
  const { label, map } = data.cases[active];
  el("zoom-title").textContent = names[label] + " · " + el("counter").textContent;
  el("description").textContent = describe(map).description;
  el("large").setAttribute("aria-label", el("map").getAttribute("aria-label"));
  el("zoom").showModal();
  draw(el("large"), map);
};

async function init() {
  const response = await fetch("./examples.json");
  if (!response.ok) throw new Error("Missing examples");
  data = await response.json();
  if (data.cases.length !== names.length * 3) throw new Error("Missing classes");
  names.forEach((name, i) => {
    const button = document.createElement("button");
    const canvas = document.createElement("canvas");
    canvas.setAttribute("aria-hidden", "true");
    canvas.width = canvas.height = 200;
    draw(canvas, data.cases[i * 3].map, true);
    button.append(canvas, name);
    button.onclick = () => {
      select(i * 3);
      if (matchMedia("(max-width:780px)").matches) {
        el("workspace").scrollIntoView({ block: "start" });
        el("next").focus({ preventScroll: true });
      }
    };
    el("gallery").append(button);
  });
  select(0);
  el("workspace").hidden = el("library").hidden = false;
}

init().catch(() => {
  status("error", "Unavailable");
  el("workspace").hidden = el("library").hidden = true;
  el("error").hidden = false;
});
