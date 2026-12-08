// Browser side of the ANNzPlus web app.
//
// The page never does any maths itself. It sends the user's choices to the
// local Python server (URLs starting with /api/), and redraws itself from the
// JSON the server returns. Slow steps start a background job; the page then
// asks the server for progress twice a second until the job finishes.

"use strict";

const $ = (id) => document.getElementById(id);
let current = null; // the last state received from GET /api/state
let filledForms = false; // fill form inputs from the saved state only once
let lastSavedRate = null; // learning rate last seen in the saved training settings

// ---------------------------------------------------------------------------
// Talking to the server
// ---------------------------------------------------------------------------

async function api(method, url, body) {
  const options = { method };
  if (body instanceof FormData) {
    options.body = body; // file uploads
  } else if (body !== undefined) {
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(body);
  }
  const response = await fetch(url, options);
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => `${d.loc.slice(-1)}: ${d.msg}`).join("; ")
      : data.detail;
    throw new Error(detail || `${response.status} ${response.statusText}`);
  }
  return data;
}

function notify(message, isError = false) {
  const box = $("notice");
  box.textContent = message;
  box.className = isError ? "notice error" : "notice";
  box.hidden = !message;
}

// Run an action, show any error, and refresh the page afterwards.
async function act(action) {
  notify("");
  try {
    const result = await action();
    if (result && result.status === "running") {
      watchJob(); // a background job started
    } else {
      if (result && result.message) notify(result.message);
      await refresh();
    }
  } catch (error) {
    notify(error.message, true);
  }
}

function uploadForm(inputId) {
  const file = $(inputId).files[0];
  if (!file) throw new Error("Choose a file first.");
  const form = new FormData();
  form.append("file", file);
  return form;
}

// ---------------------------------------------------------------------------
// Background jobs
// ---------------------------------------------------------------------------

const JOB_NAMES = {
  analyse: "Analysing",
  prepare: "Preparing splits",
  optimise: "Optimising",
  train: "Training",
  evaluate: "Evaluating",
  predict: "Predicting",
  compare: "Health check",
};

async function watchJob() {
  const job = await api("GET", "/api/job");
  if (!job) return;
  const bar = $("job");
  bar.hidden = false;
  $("job-kind").textContent = JOB_NAMES[job.kind] || job.kind;
  $("job-progress").value = job.progress || 0;
  setBusy(job.status === "running");
  if (job.status === "running") {
    $("job-message").textContent = job.message;
    setTimeout(watchJob, 500);
    return;
  }
  bar.hidden = true;
  if (job.status === "done") {
    notify(`${JOB_NAMES[job.kind] || job.kind} finished.` + describeResult(job));
  } else {
    notify(`${JOB_NAMES[job.kind] || job.kind} did not finish: ${job.error}`, true);
  }
  await refresh();
}

function describeResult(job) {
  const r = job.result || {};
  if (job.kind === "train") {
    const best = r.best_epochs || [];
    return (
      (r.stopped_early
        ? " Stopped early because the validation loss stopped improving."
        : ` Ran through epoch ${r.completed_epoch}.`) +
      (best.length ? ` Best epoch${best.length > 1 ? "s" : ""} kept: ${best.join(", ")}.` : "") +
      ` Device: ${r.device}.`
    );
  }
  if (job.kind === "optimise") return ` Best activations: ${r.activations.join(" / ")}.`;
  if (job.kind === "predict") return ` ${r.predicted_rows} rows written, ${r.skipped_rows} skipped.`;
  if (job.kind === "analyse") return ` ${r.rows} rows scanned.`;
  if (job.kind === "prepare") return ` ${r.usable_rows} usable rows.`;
  if (job.kind === "compare") return r.warnings ? ` ${r.warnings} warning(s) - see the health check below.` : " No warnings.";
  return "";
}

// While a job runs, every button except Stop is disabled.
let busy = false;
function setBusy(isBusy) {
  if (isBusy === busy) return;
  busy = isBusy;
  if (current) render();
}

// ---------------------------------------------------------------------------
// Drawing helpers
// ---------------------------------------------------------------------------

function formatCell(value) {
  if (value === null || value === undefined) return "";
  if (typeof value === "number" && !Number.isInteger(value)) return Number(value.toPrecision(6));
  return value;
}

// Draw {columns, rows} from the server as an HTML table.
// Column headers shown as maths symbols in the result tables (the CSV
// downloads keep the plain names; hover a header to see its plain name).
const SIGMA = (part) => `σ<sub>${part}</sub>`;
const MATH_HEADERS = {
  target: "Target",
  model: "Model",
  rows: "N",
  MAE: "MAE",
  RMSE: "RMSE",
  R2: "R<sup>2</sup>",
  mean_sigma_input: `⟨${SIGMA("input")}⟩`,
  mean_sigma_model: `⟨${SIGMA("model")}⟩`,
  mean_sigma_learned: `⟨${SIGMA("learned")}⟩`,
  mean_sigma_total: `⟨${SIGMA("total")}⟩`,
  rms_sigma_learned: `RMS ${SIGMA("learned")}`,
  coverage_68: "coverage<sub>68</sub>",
  sigma_input_method: `${SIGMA("input")} method`,
  sigma_input_in_total: `${SIGMA("input")} in ${SIGMA("total")}`,
  sigma_RMS: SIGMA("RMS"),
  sigma_68: SIGMA("68"),
  outlier_fraction_percent: "outliers |Δz| ≥ 0.15 (%)",
  bias: "bias",
  rms_residual: "RMS residual",
};

// The Evaluate columns shown before "Show details" (plus the photo-z
// metrics, which only appear for redshift targets). The CSV keeps them all.
const EVALUATION_SUMMARY = [
  "target",
  "rows",
  "RMSE",
  "R2",
  "mean_sigma_total",
  "coverage_68",
  "sigma_RMS",
  "sigma_68",
  "outlier_fraction_percent",
];

function keepColumns(table, names) {
  const keep = table.columns.map((c, i) => (names.includes(c) ? i : -1)).filter((i) => i >= 0);
  return { columns: keep.map((i) => table.columns[i]), rows: table.rows.map((row) => keep.map((i) => row[i])) };
}

// A column name such as logR_u or logsigma written as maths: log R_u, log σ.
function mathName(name) {
  const text = String(name);
  const log = /^log_?(.+)$/i.exec(text);
  const rest = log ? log[1] : text;
  const parts = rest.split("_");
  let base = parts.shift();
  if (base.toLowerCase() === "sigma") base = "σ";
  const subscript = parts.length ? `<sub>${parts.join(",")}</sub>` : "";
  return `${log ? "log " : ""}${base}${subscript}`;
}

function drawTable(elementId, table, highlightRow = -1, maxRows = 300, math = false) {
  const element = $(elementId);
  if (!table) {
    element.innerHTML = "";
    return;
  }
  const head = table.columns
    .map((c) => (math && MATH_HEADERS[c] ? `<th title="${c}">${MATH_HEADERS[c]}</th>` : `<th>${c}</th>`))
    .join("");
  const targetColumn = math ? table.columns.indexOf("target") : -1;
  const body = table.rows
    .slice(0, maxRows)
    .map(
      (row, i) =>
        `<tr class="${i === highlightRow ? "highlight" : ""}">` +
        row
          .map((v, j) =>
            j === targetColumn ? `<td title="${v}">${mathName(v)}</td>` : `<td>${formatCell(v)}</td>`,
          )
          .join("") +
        "</tr>",
    )
    .join("");
  element.innerHTML = `<table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table>`;
}

function checklist(elementId, options, chosen, name) {
  $(elementId).innerHTML = options
    .map(
      (option) =>
        `<label><input type="checkbox" name="${name}" value="${option}" ${
          chosen.includes(option) ? "checked" : ""
        }> ${option}</label>`,
    )
    .join("");
}

function checkedValues(name) {
  return [...document.querySelectorAll(`input[name="${name}"]:checked`)].map((i) => i.value);
}

function showWhen(selector, visible) {
  document.querySelectorAll(selector).forEach((e) => {
    e.hidden = !visible;
  });
}

// A small hand-drawn SVG line chart of training and validation loss, with the
// learning rate on a second (logarithmic) axis on the right.
function drawLossChart(history) {
  const element = $("loss-chart");
  if (!history || !history.rows.length) {
    element.innerHTML = "";
    return;
  }
  const col = (name) => history.columns.indexOf(name);
  const epochCol = col("epoch");
  const memberCol = col("member");
  const series = [];
  for (const [name, cls] of [["training_loss", "train"], ["validation_loss", "valid"]]) {
    const groups = {};
    for (const row of history.rows) {
      const member = memberCol >= 0 ? row[memberCol] : 1;
      const value = row[col(name)];
      if (value === null) continue;
      (groups[member] = groups[member] || []).push([row[epochCol], value]);
    }
    for (const points of Object.values(groups)) series.push({ cls, points });
  }
  const all = series.flatMap((s) => s.points);
  if (!all.length) return;
  const [xMin, xMax] = [Math.min(...all.map((p) => p[0])), Math.max(...all.map((p) => p[0]))];
  const [yMin, yMax] = [Math.min(...all.map((p) => p[1])), Math.max(...all.map((p) => p[1]))];
  const W = 1000, H = 240, pad = 40;
  const x = (v) => pad + ((v - xMin) / (xMax - xMin || 1)) * (W - 2 * pad);
  const y = (v) => H - pad - ((v - yMin) / (yMax - yMin || 1)) * (H - 2 * pad);
  const lines = series
    .map(
      (s) =>
        `<polyline class="${s.cls}" fill="none" stroke-width="2" opacity="${
          series.length > 2 ? 0.6 : 1
        }" points="${s.points.map((p) => `${x(p[0])},${y(p[1])}`).join(" ")}"/>`,
    )
    .join("");
  // Learning rate per epoch (one line per committee member), log scale.
  let lrLines = "";
  let lrLabels = "";
  let lrLegend = "";
  if (col("learning_rate") >= 0) {
    const groups = {};
    for (const row of history.rows) {
      const value = row[col("learning_rate")];
      if (value === null || value <= 0) continue;
      const member = memberCol >= 0 ? row[memberCol] : 1;
      (groups[member] = groups[member] || []).push([row[epochCol], Math.log10(value)]);
    }
    const lrAll = Object.values(groups).flat();
    if (lrAll.length) {
      let [lMin, lMax] = [Math.min(...lrAll.map((p) => p[1])), Math.max(...lrAll.map((p) => p[1]))];
      if (lMax - lMin < 1e-9) [lMin, lMax] = [lMin - 0.5, lMax + 0.5]; // constant LR: flat line in the middle
      const ly = (v) => H - pad - ((v - lMin) / (lMax - lMin)) * (H - 2 * pad);
      lrLines = Object.values(groups)
        .map(
          (points) =>
            `<polyline class="lr" fill="none" stroke-width="1.5" stroke-dasharray="6 4" points="${points
              .map((p) => `${x(p[0])},${ly(p[1])}`)
              .join(" ")}"/>`,
        )
        .join("");
      const fmt = (v) => Number((10 ** v).toPrecision(2)).toExponential(1);
      lrLabels =
        `<text x="${W - pad + 2}" y="${pad}" font-size="12" fill="var(--lr)">${fmt(lMax)}</text>` +
        `<text x="${W - pad + 2}" y="${H - pad}" font-size="12" fill="var(--lr)">${fmt(lMin)}</text>`;
      lrLegend = `<span style="color:var(--lr)">&#9476; learning rate (right, log scale)</span>`;
    }
  }
  element.innerHTML =
    `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">` +
    `<line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#ccc"/>` +
    `<text x="${pad}" y="${H - 10}" font-size="12">epoch ${xMin}</text>` +
    `<text x="${W - pad - 60}" y="${H - 10}" font-size="12">epoch ${xMax}</text>` +
    `<text x="4" y="${pad}" font-size="12">${Number(yMax.toPrecision(3))}</text>` +
    `<text x="4" y="${H - pad}" font-size="12">${Number(yMin.toPrecision(3))}</text>` +
    lines +
    lrLines +
    lrLabels +
    `</svg><div class="legend"><span style="color:var(--train)">&#9644; training loss</span>` +
    `<span style="color:var(--valid)">&#9644; validation loss</span>${lrLegend}</div>`;
}

// ---------------------------------------------------------------------------
// The step-by-step wizard
// ---------------------------------------------------------------------------
//
// The start screen offers three paths. Each path lists only the steps it
// needs. One step is open at a time; finished steps fold up to a one-line
// summary with a tick, and later steps stay greyed out until the steps they
// depend on are done. Optional steps carry a badge and a Skip button.
// Which path and step the user is on is kept in the browser (localStorage);
// everything else comes from the server.

const PATHS = {
  train: ["data", "check", "split", "network", "optimise", "train", "evaluate", "predict", "save"],
  predict: ["model", "predict"],
};

const remember = {
  get: (key) => localStorage.getItem(`annzplus.${key}`),
  set: (key, value) => {
    if (value === null || value === undefined) localStorage.removeItem(`annzplus.${key}`);
    else localStorage.setItem(`annzplus.${key}`, value);
  },
};

function currentPath() {
  const path = remember.get("path");
  if (!PATHS[path]) return null;
  // A loaded .annzmodel can only predict.
  if (current && current.state.model_loaded) return "predict";
  return path;
}

function pathSteps() {
  return PATHS[currentPath()] || [];
}

// Layers whose activation is "Auto (Optimise step)" in the Network step.
// Until activations are chosen, every layer counts as Auto (the default).
function isAutoLayer(i) {
  if (!current) return false;
  if (!current.state.hidden_activations) return true;
  const auto = current.state.auto_activations;
  return !!(auto && auto[i]);
}

function anyAutoLayer() {
  if (!current) return false;
  if (!current.state.hidden_activations) return true;
  return (current.state.auto_activations || []).some(Boolean);
}

// With any Auto layer, the Optimise step must run before training.
function isOptional(step) {
  if (step === "optimise") return !anyAutoLayer();
  return step === "check" || (step === "predict" && currentPath() === "train");
}

function todo(step) {
  if (step === "optimise" && anyAutoLayer()) {
    return "Tick the activations and learning rates to try and click Run optimisation. " +
      "This step is required because at least one layer's activation is set to Auto.";
  }
  return section(step).dataset.todo;
}

function skippedSteps() {
  try {
    return JSON.parse(remember.get("skipped") || "[]");
  } catch {
    return [];
  }
}

function isDone(step) {
  const s = current.state;
  switch (step) {
    case "model":
      return s.model_loaded && current.has_model;
    case "data":
      return current.has_catalogue && s.inputs.length > 0 && s.targets.length > 0;
    case "check":
      return !!current.tables.quality;
    case "split":
      return !!current.preparation;
    case "network":
      // The server always has a default network; it counts once confirmed.
      return !!current.architecture && !!s.hidden_activations;
    case "optimise":
      return !!current.tables.optimisation;
    case "train":
      return current.has_model;
    case "evaluate":
      return !!current.tables.evaluation;
    case "predict":
      return newPredictions().length > 0;
    case "save":
      return remember.get("saved") === "yes" && current.has_model;
    default:
      return false;
  }
}

function section(step) {
  return $(`step-${step}`);
}

function title(step) {
  return section(step).dataset.title;
}

// The first required step before `index` that is not done yet, or null.
function blockingStep(index) {
  const steps = pathSteps();
  for (let i = 0; i < index; i++) {
    if (!isOptional(steps[i]) && !isDone(steps[i])) return steps[i];
  }
  return null;
}

function chooseCurrentStep() {
  const steps = pathSteps();
  const saved = remember.get("step");
  const index = steps.indexOf(saved);
  if (index >= 0 && !blockingStep(index)) return saved;
  const skipped = skippedSteps();
  const open = steps.find(
    (step, i) => !blockingStep(i) && !isDone(step) && !skipped.includes(step),
  );
  return open || steps[steps.length - 1];
}

function goTo(step) {
  remember.set("step", step);
  render();
  section(step).scrollIntoView({ behavior: "smooth", block: "start" });
}

function nextStep(step) {
  const steps = pathSteps();
  return steps[steps.indexOf(step) + 1] || null;
}

function previousStep(step) {
  const steps = pathSteps();
  return steps[steps.indexOf(step) - 1] || null;
}

// One-line summaries shown on finished (folded) steps.
function summary(step) {
  const s = current.state;
  const tc = s.training_config || {};
  switch (step) {
    case "model": {
      const arch = current.architecture;
      if (!arch) return "";
      const members = tc.committee_size || 1;
      return `${arch.input_columns.join(", ")} → ${arch.target_columns.join(", ")}; ${members} ${
        arch.output_mode === "gaussian" ? "Gaussian" : "point"
      } network${members > 1 ? "s" : ""}`;
    }
    case "data": {
      const errors = Object.keys(s.error_columns || {}).length;
      return `${s.catalogue_name}: ${s.inputs.join(", ")} → ${s.targets.join(", ")}` +
        (errors ? `; ${errors} error column${errors > 1 ? "s" : ""}` : "; no error columns");
    }
    case "check":
      return "Data quality and correlations checked";
    case "split": {
      const p = current.preparation;
      return `${p.usable_rows.toLocaleString()} rows: training ${p.rows_by_split.train}, validation ${
        p.rows_by_split.validation
      }, test ${p.rows_by_split.test}`;
    }
    case "network":
      return networkText();
    case "optimise":
      return `Search done; best activations: ${(s.hidden_activations || []).join(" / ")}`;
    case "train": {
      const members = tc.committee_size || 1;
      return `${members} ${tc.output_mode === "point" ? "point" : "Gaussian"} network${
        members > 1 ? "s" : ""
      } trained (learning rate ${tc.learning_rate}${
        tc.early_stopping_patience ? `, early stopping after ${tc.early_stopping_patience} epochs` : ""
      })`;
    }
    case "evaluate": {
      const table = current.tables.evaluation;
      const rmse = table.columns.indexOf("RMSE");
      const coverage = table.columns.indexOf("coverage_68");
      const row = table.rows[0] || [];
      return (
        "Evaluated" +
        (rmse >= 0 ? `: RMSE ${formatCell(row[rmse])}` : "") +
        (coverage >= 0 ? `, coverage_68 ${formatCell(row[coverage])}` : "")
      );
    }
    case "predict": {
      const count = newPredictions().length;
      return `${count} prediction file${count > 1 ? "s" : ""} written`;
    }
    case "save":
      return "Downloaded";
    default:
      return "";
  }
}

function networkText() {
  const arch = current.architecture;
  if (!arch) return "Choose inputs and targets first.";
  return (
    `${arch.input_columns.length} inputs → ${arch.hidden_layers
      .map(
        (n, i) =>
          `${n} (${
            isAutoLayer(i) && !current.tables.optimisation ? "Auto" : arch.hidden_activations[i]
          })`,
      )
      .join(" → ")} → ${arch.target_columns.length} output(s)` +
    (arch.output_mode === "gaussian" ? " × 2 (mean and width)" : "")
  );
}

// Add a header and Back / Skip / Next buttons to every step, once.
function buildSteps() {
  document.querySelectorAll("main section").forEach((sec) => {
    const step = sec.id.replace("step-", "");
    const body = document.createElement("div");
    body.className = "step-body";
    while (sec.firstChild) body.appendChild(sec.firstChild);
    const head = document.createElement("header");
    head.className = "step-head";
    head.innerHTML =
      `<span class="step-num"></span><h2>${sec.dataset.title}</h2>` +
      `<span class="badge optional-badge">Optional</span><span class="step-status"></span>`;
    head.onclick = () => {
      if (!sec.classList.contains("locked") && !sec.classList.contains("current")) goTo(step);
    };
    const actions = document.createElement("div");
    actions.className = "step-actions";
    actions.innerHTML =
      `<button class="secondary step-back">&larr; Back</button>` +
      `<span class="why"></span>` +
      `<button class="secondary step-skip">Skip this step</button>` +
      `<button class="step-next">Next &rarr;</button>`;
    actions.querySelector(".step-back").onclick = () => goTo(previousStep(step));
    actions.querySelector(".step-skip").onclick = () => {
      const skipped = skippedSteps();
      if (!skipped.includes(step)) skipped.push(step);
      remember.set("skipped", JSON.stringify(skipped));
      goTo(nextStep(step));
    };
    actions.querySelector(".step-next").onclick = () => goTo(nextStep(step));
    body.appendChild(actions);
    sec.appendChild(head);
    sec.appendChild(body);
  });
}

function drawWizard() {
  const path = currentPath();
  $("start").hidden = !!path;
  $("wizard").hidden = !path;
  $("go-home").hidden = !path;
  if (!path) {
    drawStartScreen();
    return;
  }
  const steps = pathSteps();
  const active = chooseCurrentStep();
  remember.set("step", active);
  const skipped = skippedSteps();

  document.querySelectorAll("main section").forEach((sec) => {
    sec.hidden = !steps.includes(sec.id.replace("step-", ""));
  });

  steps.forEach((step, i) => {
    const sec = section(step);
    const done = isDone(step);
    const blocker = blockingStep(i);
    const optional = isOptional(step);
    const state =
      step === active ? "current" : blocker ? "locked" : done ? "done" : skipped.includes(step) ? "skipped" : "later";
    sec.className = `step ${state}`;
    sec.querySelector(".step-num").textContent = done && step !== active ? "✓" : String(i + 1);
    sec.querySelector(".optional-badge").hidden = !optional;
    sec.querySelector(".step-status").textContent =
      state === "done"
        ? summary(step)
        : state === "locked"
          ? `Available after "${title(blocker)}"`
          : state === "skipped"
            ? "Skipped"
            : state === "current" && done
              ? summary(step)
              : "";
    sec.querySelector(".step-body").hidden = step !== active;

    const next = nextStep(step);
    const back = sec.querySelector(".step-back");
    const skip = sec.querySelector(".step-skip");
    const nextButton = sec.querySelector(".step-next");
    const why = sec.querySelector(".why");
    back.hidden = !previousStep(step);
    skip.hidden = !optional || done || !next;
    nextButton.hidden = !next;
    if (next) nextButton.innerHTML = `Next: ${title(next)} &rarr;`;
    const ready = done || optional;
    if (!busy) nextButton.disabled = !ready;
    why.textContent = next && !ready ? `Finish this step first: ${todo(step)}` : "";
  });

  // Progress pills at the top.
  $("step-nav").innerHTML = steps
    .map((step, i) => {
      const done = isDone(step);
      const locked = !!blockingStep(i);
      return `<a href="#" data-step="${step}" class="${step === active ? "active" : ""} ${
        done ? "done" : ""
      } ${locked ? "locked" : ""}">${done ? "✓" : `${i + 1}.`} ${title(step)}${
        isOptional(step) ? ' <span class="badge">Optional</span>' : ""
      }</a>`;
    })
    .join("");
  $("step-nav").querySelectorAll("a").forEach((a) => {
    a.onclick = (event) => {
      event.preventDefault();
      if (!a.classList.contains("locked")) goTo(a.dataset.step);
    };
  });

  // "What to do now" banner.
  const index = steps.indexOf(active);
  const next = nextStep(active);
  $("next-banner").innerHTML = isDone(active)
    ? `<strong>Step ${index + 1} of ${steps.length}: ${title(active)}</strong> is done.` +
      (next ? ` Click <em>Next</em> to go on to ${title(next)}${isOptional(next) ? " (optional)" : ""}.` : " All steps are finished.")
    : `<strong>Step ${index + 1} of ${steps.length}: ${title(active)}</strong>${
        isOptional(active) ? " (optional)" : ""
      }. ${todo(active)}`;

  // The shared uncertainty settings sit inside Evaluate or Predict, whichever is open.
  const panel = $("uncertainty-panel");
  const slot = section(active).querySelector(".uncertainty-slot");
  const showPanel =
    !!slot && (current.trained_mode === "modern" || current.state.output_mode === "gaussian");
  if (slot && panel.parentElement !== slot) slot.appendChild(panel);
  panel.hidden = !showPanel;

  if (busy) {
    document.querySelectorAll("#wizard button, .top-actions button").forEach((b) => {
      b.disabled = true;
    });
  }
}

function hasWork() {
  return current.has_catalogue || current.has_model || current.state.model_loaded;
}

function drawStartScreen() {
  const s = current.state;
  $("card-continue").hidden = !hasWork();
  if (hasWork()) {
    $("continue-text").textContent = s.model_loaded
      ? "A trained model is loaded for prediction."
      : `Catalogue ${s.catalogue_name || "(none)"}` +
        (current.has_model ? ", with a trained model." : ", not trained yet.");
  }
}

function startPath(path) {
  remember.set("path", path);
  remember.set("step", null);
  remember.set("skipped", null);
  remember.set("saved", null);
  // Earlier prediction files survive a fresh start; only new ones count.
  remember.set("old-predictions", JSON.stringify(current ? current.predictions : []));
}

function newPredictions() {
  let old = [];
  try {
    old = JSON.parse(remember.get("old-predictions") || "[]");
  } catch {
    old = [];
  }
  return current.predictions.filter((name) => !old.includes(name));
}

// ---------------------------------------------------------------------------
// Redraw everything from the server's state
// ---------------------------------------------------------------------------

const OUTPUT_HELP = {
  gaussian:
    "Each network predicts a mean and a learned width (sigma_learned), trained with the Gaussian " +
    "negative log-likelihood (NLL). Predictions report sigma_model, sigma_learned, sigma_input and sigma_total.",
  point:
    "Baseline: each network predicts one value, trained with mean squared error (MSE). Use it for " +
    "comparison and health checks.",
};

function membersHelp(output, members) {
  if (output === "gaussian") {
    return members === 1
      ? "One Gaussian network (sigma_model is 0 with a single member)."
      : `A modern committee (deep ensemble) of ${members} Gaussian networks.`;
  }
  return members === 1
    ? "One point network. Training again continues from the current model."
    : `A legacy ANNzPlus committee of ${members} point networks.`;
}

async function refresh() {
  current = await api("GET", "/api/state");
  render();
  if (current.job && current.job.status === "running" && !busy) watchJob();
}

function render() {
  const s = current.state;
  $("version").textContent = current.version;
  $("workspace").textContent = current.workspace;
  if (!filledForms) {
    fillPreparationForm(s.preparation);
    fillTrainingForm(s.training_config || {});
  }

  // Model (prediction path)
  $("model-summary").innerHTML = s.model_loaded
    ? `<p>${summary("model")}.</p>` +
      `<p class="muted">Error columns used for sigma_input: ${
        Object.entries(s.error_columns || {})
          .map(([k, v]) => `${k} → ${v}`)
          .join(", ") || "none"
      }. The prediction catalogue needs these column names.</p>`
    : '<p class="muted">No model loaded yet.</p>';

  // Data
  $("catalogue-name").textContent = s.catalogue_name ? `Current: ${s.catalogue_name}` : "";
  drawTable("preview", current.preview);
  $("variable-choice").hidden = !s.columns.length;
  $("save-selection").hidden = !s.columns.length;
  if (!$("variable-choice").contains(document.activeElement)) {
    checklist("inputs", s.columns, s.inputs, "input");
    checklist("targets", s.columns, s.targets, "target");
  }
  drawErrorColumns(s);

  // Check data
  $("check-results").hidden = !current.tables.quality;
  drawTable("quality", current.tables.quality);
  drawTable("correlations", current.tables.correlations);

  // Split
  const prep = current.preparation;
  $("preparation-summary").innerHTML = prep
    ? `<p>${prep.usable_rows.toLocaleString()} usable rows, ${prep.dropped_rows.toLocaleString()} skipped.
       Training ${prep.rows_by_split.train}, validation ${prep.rows_by_split.validation},
       test ${prep.rows_by_split.test}.</p>
       <details><summary>Scaling learned from the training rows</summary><div id="scaling" class="table-wrap"></div></details>`
    : '<p class="muted">Not prepared yet.</p>';
  if (prep) drawTable("scaling", prep.scaling);

  // Network
  if (!$("layers").contains(document.activeElement) && document.activeElement !== $("layer-count")) {
    $("layer-count").value = s.hidden_layers.length;
    drawLayerInputs(s.hidden_layers, current.architecture ? current.architecture.hidden_activations : null, false);
  }
  $("network-diagram").textContent = networkText();
  document.querySelectorAll('input[name="output"]').forEach((r) => {
    r.checked = r.value === s.output_mode;
  });
  $("output-help").textContent = OUTPUT_HELP[s.output_mode];
  showWhen(".gaussian-only", s.output_mode === "gaussian");
  const g = s.safeguards;
  $("sigma-floor").value = g.sigma_floor;
  $("mse-warmup").value = g.mse_warmup_epochs;
  $("beta-nll").value = g.beta_nll;
  $("clip-norm").value = g.gradient_clip_norm;
  const lr = s.lr_scheduler;
  $("lr-enabled").checked = lr.enabled;
  $("lr-factor").value = lr.factor;
  $("lr-patience").value = lr.patience;
  $("lr-min").value = lr.min_lr;
  $("lr-in-search").checked = lr.use_in_search;

  // Optimise
  drawSearchChoices(s.hidden_layers.length);
  const optimisation = current.tables.optimisation;
  drawTable("optimisation", optimisation, optimisation ? 0 : -1);

  // Train: when the Optimise step (or a loaded project) brings a new learning
  // rate, put it in the Train form.
  const savedRate = (s.training_config || {}).learning_rate;
  if (filledForms && savedRate && savedRate !== lastSavedRate) $("learning-rate").value = savedRate;
  lastSavedRate = savedRate;
  updateMembersHelp();
  const notes = s.training_notes || [];
  $("training-notes").innerHTML = notes.map((n) => `<li>${n}</li>`).join("");
  $("training-results").hidden = !current.tables.history;
  drawLossChart(current.tables.history);
  drawTable("history", current.tables.history);

  // Uncertainty (shared by Evaluate and Predict)
  const u = s.uncertainty;
  document.querySelectorAll('input[name="sigma-method"]').forEach((r) => {
    r.checked = r.value === u.sigma_input_method;
  });
  $("mc-draws").value = u.mc_draws;
  showMcDraws();
  $("include-sigma-input").value = String(u.include_sigma_input);
  $("sigma-input-decision").textContent = (current.sigma_input_in_total || {}).reason || "";

  // Evaluate
  const evaluation = current.tables.evaluation;
  const details = $("evaluation-details").checked;
  const shortTable = evaluation && !details ? keepColumns(evaluation, EVALUATION_SUMMARY) : evaluation;
  drawTable("evaluation", shortTable, -1, 300, true);
  $("evaluation-details-toggle").hidden = !evaluation || keepColumns(evaluation, EVALUATION_SUMMARY).columns.length === evaluation.columns.length;
  $("coverage-help").hidden = !(
    current.tables.evaluation && current.tables.evaluation.columns.includes("coverage_68")
  );
  drawTable("comparison", current.tables.comparison, -1, 300, true);
  const warnings = s.comparison_warnings || [];
  $("comparison-warnings").className = warnings.length ? "warnings" : "warnings ok";
  $("comparison-warnings").innerHTML = current.tables.comparison
    ? (warnings.length ? warnings : ["Gaussian network is consistent with the point baseline."])
        .map((w) => `<li>${w}</li>`)
        .join("")
    : "";
  if (current.tables.comparison) $("evaluate-advanced").open = $("health-check").open = true;

  // Predict
  $("prediction-files").innerHTML = current.predictions
    .map((name) => `<li><a href="/api/download/predictions/${name}">${name}</a></li>`)
    .join("");

  // Save
  $("download-model").hidden = !current.has_model;

  // Re-enable buttons, then let the wizard disable what is not ready.
  document.querySelectorAll("#wizard button, .top-actions button").forEach((b) => {
    b.disabled = false;
  });
  for (const id of ["lr-factor", "lr-patience", "lr-min"]) $(id).disabled = !lr.enabled;
  updateSearchCount();
  drawWizard();
  filledForms = true;
}

function fillPreparationForm(config) {
  if (!config) return;
  $("train-percent").value = Math.round(config.train_fraction * 100);
  $("validation-percent").value = Math.round(config.validation_fraction * 100);
  $("seed").value = config.random_seed;
  $("prepare-rows").value = config.rows_per_batch;
  $("batch-size").value = config.batch_size;
}

// The Train form starts from the last training run, or the server's defaults.
// After only an Optimise search, members and epochs use the defaults: the
// search's single short-trained network is not a Train setting (only Train
// saves early_stopping_patience).
function fillTrainingForm(config) {
  const d = current.training_defaults;
  const fromSearch = !!config.optimisation && !("early_stopping_patience" in config);
  const run = fromSearch ? {} : config;
  $("members").value = run.committee_size || d.members;
  $("epochs").value = run.additional_epochs || d.epochs;
  $("learning-rate").value = config.learning_rate || d.learning_rate;
  $("early-stopping").value =
    config.early_stopping_patience === undefined || config.early_stopping_patience === null
      ? d.early_stopping_patience
      : config.early_stopping_patience;
}

// keepEdits=true keeps what the user typed (used while changing the layer count).
function drawLayerInputs(layers, activations, keepEdits) {
  const count = Math.max(1, Math.min(10, Number($("layer-count").value) || 1));
  const box = $("layers");
  const old = keepEdits
    ? [...box.querySelectorAll(".layer-row")].map((row) => ({
        size: row.querySelector("input").value,
        act: row.querySelector("select").value,
      }))
    : [];
  const found = !!current.tables.optimisation;
  let html = "";
  for (let i = 0; i < count; i++) {
    const size = old[i] ? old[i].size : layers[i] || 10;
    const saved = activations ? activations[i] : "tanh";
    // Auto is the default, also for a layer added while editing.
    const act = old[i] ? old[i].act : keepEdits || isAutoLayer(i) ? "auto" : saved;
    // "Auto" lets the Optimise step pick this layer's activation.
    const options =
      `<option value="auto" ${act === "auto" ? "selected" : ""}>Auto (Optimise step)</option>` +
      current.activations.map((a) => `<option ${a === act ? "selected" : ""}>${a}</option>`).join("");
    const note =
      act === "auto" && isAutoLayer(i) && found && saved ? `found by Optimise: ${saved}` : "";
    html +=
      `<div class="layer-row"><label>Layer ${i + 1} neurons <input type="number" min="1" max="4096" value="${size}"></label>` +
      `<label>Activation <select>${options}</select></label>` +
      `<span class="muted">${note}</span></div>`;
  }
  box.innerHTML = html;
}

// Which layers the search varies: the Auto layers, or every layer when none
// is Auto. The other layers keep the activation chosen in the Network step.
function searchedLayer(i) {
  return !anyAutoLayer() || isAutoLayer(i);
}

function fixedActivation(i) {
  const arch = current.architecture;
  return arch ? arch.hidden_activations[i] : "tanh";
}

function searchChoices(i) {
  return searchedLayer(i) ? checkedValues(`search-${i}`) : [fixedActivation(i)];
}

function drawSearchChoices(layerCount) {
  const box = $("search-layers");
  const key = `${layerCount}:${JSON.stringify(current.state.auto_activations)}:${(
    current.state.hidden_activations || []
  ).join(",")}`;
  if (box.dataset.layers === key) return; // keep the user's ticks
  box.dataset.layers = key;
  box.innerHTML = "";
  for (let i = 0; i < layerCount; i++) {
    const div = document.createElement("div");
    if (searchedLayer(i)) {
      div.innerHTML =
        `<h3>Layer ${i + 1}: activations to try${isAutoLayer(i) ? " (Auto)" : ""}</h3>` +
        `<div id="search-layer-${i}" class="checklist inline"></div>`;
      box.appendChild(div);
      checklist(`search-layer-${i}`, current.activations, ["tanh", "leaky_relu"], `search-${i}`);
    } else {
      div.innerHTML = `<h3>Layer ${i + 1}: ${fixedActivation(i)} <span class="muted">(fixed in the Network step)</span></h3>`;
      box.appendChild(div);
    }
  }
  if (!$("search-rates").innerHTML) {
    checklist("search-rates", ["0.0001", "0.0003", "0.001", "0.003", "0.01"], ["0.0003", "0.001"], "rate");
  }
}

function drawErrorColumns(s) {
  if ($("error-columns").contains(document.activeElement)) return;
  const options = s.columns.filter((c) => !s.inputs.includes(c) && !s.targets.includes(c));
  $("error-columns").innerHTML = s.inputs.length
    ? s.inputs
        .map((input) => {
          const chosen = s.error_columns[input] || "";
          const choices = ["", ...(options.length ? options : chosen ? [chosen] : [])]
            .map((c) => `<option value="${c}" ${c === chosen ? "selected" : ""}>${c || "Not provided"}</option>`)
            .join("");
          return `<label>Error for ${input}<select data-input="${input}">${choices}</select></label>`;
        })
        .join("")
    : '<p class="muted">Choose the inputs above first.</p>';
}

function updateMembersHelp() {
  const output = current.state.output_mode;
  const members = Math.max(1, Number($("members").value) || 1);
  $("members-help").textContent = membersHelp(output, members);
  $("train").textContent =
    output === "point" && members === 1 ? "Start / continue training" : "Train";
}

// Learning rates for the search: the Train step's starting rate, unless the
// user asked to try several (Advanced settings in the Optimise step).
function searchRates() {
  if ($("search-try-rates").checked) return checkedValues("rate").map(Number);
  const rate = Number($("learning-rate").value) || current.training_defaults.learning_rate;
  return [rate];
}

function updateSearchCount() {
  if (!current) return;
  const layers = current.state.hidden_layers.length;
  let combos = 1;
  for (let i = 0; i < layers; i++) combos *= searchChoices(i).length;
  const total = combos * searchRates().length;
  $("search-count").textContent =
    `${total} candidates planned` +
    (total > current.max_search_candidates ? ` - too many (maximum ${current.max_search_candidates}).` : ".");
  $("optimise").disabled = busy || total === 0 || total > current.max_search_candidates;
}

// ---------------------------------------------------------------------------
// Button actions: each one sends the form values to one /api/ URL
// ---------------------------------------------------------------------------

function confirmFreshStart() {
  return (
    !hasWork() ||
    confirm(
      "This replaces the current analysis: its catalogue, settings and trained model are " +
      "forgotten (download them first if you need them). Continue?",
    )
  );
}

$("start-train").onclick = () => {
  if (!confirmFreshStart()) return;
  filledForms = false;
  startPath("train");
  act(() => (hasWork() ? api("POST", "/api/reset") : null));
};
$("start-continue").onclick = () => {
  remember.set("path", current.state.model_loaded ? "predict" : "train");
  render();
};
$("go-home").onclick = () => {
  remember.set("path", null);
  render();
};

function openModel(inputId) {
  if (inputId === "open-model" && !confirmFreshStart()) {
    $(inputId).value = "";
    return;
  }
  filledForms = false;
  startPath("predict");
  act(() => api("POST", "/api/open/model", uploadForm(inputId)));
}
$("open-model").onchange = () => openModel("open-model");
$("open-model-2").onchange = () => openModel("open-model-2");
$("open-project").onchange = () => {
  if (!confirmFreshStart()) {
    $("open-project").value = "";
    return;
  }
  filledForms = false;
  startPath("train");
  act(() => api("POST", "/api/open/project", uploadForm("open-project")));
};

$("upload-catalogue").onclick = () => act(() => api("POST", "/api/catalogue", uploadForm("catalogue-file")));

$("save-selection").onclick = () =>
  act(() => api("POST", "/api/selection", { inputs: checkedValues("input"), targets: checkedValues("target") }));

$("analyse").onclick = () =>
  act(() => api("POST", "/api/analyse", { rows_per_batch: Number($("analyse-rows").value) }));

$("prepare").onclick = () =>
  act(() =>
    api("POST", "/api/prepare", {
      train_percent: Number($("train-percent").value),
      validation_percent: Number($("validation-percent").value),
      random_seed: Number($("seed").value),
      rows_per_batch: Number($("prepare-rows").value),
      batch_size: Number($("batch-size").value),
    }),
  );

$("layer-count").oninput = () => drawLayerInputs(current.state.hidden_layers, null, true);
$("save-network").onclick = () => {
  const rows = [...$("layers").querySelectorAll(".layer-row")];
  const chosen = rows.map((r) => r.querySelector("select").value);
  const previous = current.state.hidden_activations || [];
  act(() =>
    api("POST", "/api/network", {
      hidden_layers: rows.map((r) => Number(r.querySelector("input").value)),
      // An Auto layer keeps its current activation as a placeholder until
      // the Optimise step picks one.
      hidden_activations: chosen.map((a, i) => (a === "auto" ? previous[i] || "tanh" : a)),
      auto_activations: chosen.map((a) => a === "auto"),
    }),
  );
};

$("search-layers").onchange = updateSearchCount;
$("search-rates").onchange = updateSearchCount;
$("evaluation-details").onchange = () => render();
$("search-try-rates").onchange = () => {
  $("search-rates-box").hidden = !$("search-try-rates").checked;
  updateSearchCount();
};
$("learning-rate").onchange = updateSearchCount;
$("optimise").onclick = () => {
  const layers = current.state.hidden_layers.length;
  act(() =>
    api("POST", "/api/optimise", {
      activation_choices: [...Array(layers).keys()].map((i) => searchChoices(i)),
      learning_rates: searchRates(),
      max_epochs: Number($("search-epochs").value),
      patience: Number($("search-patience").value),
    }),
  );
};

// Error columns are saved as soon as a choice changes.
$("error-columns").onchange = () => {
  const mapping = {};
  $("error-columns")
    .querySelectorAll("select")
    .forEach((select) => {
      if (select.value) mapping[select.dataset.input] = select.value;
    });
  document.activeElement.blur();
  act(() => api("POST", "/api/settings", { error_columns: mapping }));
};

// Changing the output or the sigma floor changes the network, so the server
// clears any trained model; the other safeguards only affect future training.
document.querySelectorAll('input[name="output"]').forEach((radio) => {
  radio.onchange = () => act(() => api("POST", "/api/settings", { output_mode: radio.value }));
});
$("sigma-floor").onchange = () =>
  act(() => api("POST", "/api/settings", { sigma_floor: Number($("sigma-floor").value) }));
$("safeguards").onchange = () =>
  act(() =>
    api("POST", "/api/settings", {
      mse_warmup_epochs: Number($("mse-warmup").value),
      beta_nll: Number($("beta-nll").value),
      gradient_clip_norm: Number($("clip-norm").value),
    }),
  );
// Scheduler settings only affect future training, so the model is kept.
function saveScheduler() {
  return act(() =>
    api("POST", "/api/settings", {
      lr_scheduler: {
        enabled: $("lr-enabled").checked,
        factor: Number($("lr-factor").value),
        patience: Number($("lr-patience").value),
        min_lr: Number($("lr-min").value),
        use_in_search: $("lr-in-search").checked,
      },
    }),
  );
}
$("lr-scheduler").onchange = saveScheduler;
$("lr-in-search").onchange = saveScheduler;
$("members").oninput = updateMembersHelp;

$("train").onclick = () =>
  act(() =>
    api("POST", "/api/train", {
      epochs: Number($("epochs").value),
      learning_rate: Number($("learning-rate").value),
      members: Number($("members").value),
      early_stopping_patience: Number($("early-stopping").value),
      input_noise: current.state.output_mode === "gaussian" && $("input-noise").checked,
    }),
  );

// The number of Monte Carlo draws only matters for the Monte Carlo method.
function showMcDraws() {
  const method = (document.querySelector('input[name="sigma-method"]:checked') || {}).value;
  $("mc-draws-field").hidden = method !== "monte_carlo";
}
document.querySelectorAll('input[name="sigma-method"]').forEach((r) => {
  r.addEventListener("change", showMcDraws);
});

// Uncertainty settings are sent just before evaluating or predicting.
function saveUncertainty() {
  return api("POST", "/api/settings", {
    sigma_input_method: (document.querySelector('input[name="sigma-method"]:checked') || {}).value,
    mc_draws: Number($("mc-draws").value),
    include_sigma_input: { auto: "auto", true: true, false: false }[$("include-sigma-input").value],
  });
}

$("compare").onclick = () =>
  act(() =>
    api("POST", "/api/compare", {
      epochs: Number($("compare-epochs").value),
      learning_rate: Number($("compare-rate").value),
      split: "validation", // the test split is kept for Evaluate
    }),
  );

$("evaluate").onclick = () =>
  act(async () => {
    await saveUncertainty();
    return api("POST", "/api/evaluate", { split: "test" });
  });
$("predict").onclick = () =>
  act(async () => {
    const form = uploadForm("predict-file");
    await saveUncertainty();
    return api("POST", "/api/predict", form);
  });

// Downloading the model or project marks the Save step as done.
for (const id of ["download-model", "download-project", "download-settings"]) {
  $(id).addEventListener("click", () => {
    remember.set("saved", "yes");
    setTimeout(render, 0);
  });
}
$("include-data").onchange = () => {
  $("download-project").href = `/api/download/project?include_data=${$("include-data").checked}`;
};
$("job-cancel").onclick = () => api("POST", "/api/job/cancel");

buildSteps();
refresh().catch((error) => notify(error.message, true));
