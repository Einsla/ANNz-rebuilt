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
  if (job.kind === "train") return ` Completed through epoch ${r.completed_epoch} on ${r.device}.`;
  if (job.kind === "optimise") return ` Best activations: ${r.activations.join(" / ")}.`;
  if (job.kind === "predict") return ` ${r.predicted_rows} rows written, ${r.skipped_rows} skipped.`;
  if (job.kind === "analyse") return ` ${r.rows} rows scanned.`;
  if (job.kind === "prepare") return ` ${r.usable_rows} usable rows.`;
  if (job.kind === "compare") return r.warnings ? ` ${r.warnings} warning(s) - see step 7.` : " No warnings.";
  return "";
}

function setBusy(busy) {
  document.querySelectorAll("main button, .top-actions button").forEach((b) => {
    b.disabled = busy;
  });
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
function drawTable(elementId, table, highlightRow = -1, maxRows = 300) {
  const element = $(elementId);
  if (!table) {
    element.innerHTML = '<p class="muted">Nothing yet.</p>';
    return;
  }
  const head = table.columns.map((c) => `<th>${c}</th>`).join("");
  const body = table.rows
    .slice(0, maxRows)
    .map(
      (row, i) =>
        `<tr class="${i === highlightRow ? "highlight" : ""}">` +
        row.map((v) => `<td>${formatCell(v)}</td>`).join("") +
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
// Redraw everything from the server's state
// ---------------------------------------------------------------------------

const OUTPUT_HELP = {
  gaussian:
    "Each network predicts a mean and a learned width (sigma_learned), trained with the Gaussian " +
    "negative log-likelihood. Predictions report sigma_model, sigma_learned, sigma_input and sigma_total.",
  point:
    "Baseline: each network predicts one value, trained with mean squared error. Use it for " +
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
  const s = current.state;
  const loaded = s.model_loaded;
  $("version").textContent = current.version;
  $("workspace").textContent = current.workspace;
  $("loaded-model-note").hidden = !loaded;
  showWhen(".training-only", !loaded);

  // Step 1
  $("catalogue-name").textContent = s.catalogue_name ? `Current: ${s.catalogue_name}` : "";
  drawTable("preview", current.preview);
  checklist("inputs", s.columns, s.inputs, "input");
  checklist("targets", s.columns, s.targets, "target");

  // Step 2
  drawTable("quality", current.tables.quality);
  drawTable("correlations", current.tables.correlations);

  // Step 3
  const prep = current.preparation;
  $("preparation-summary").innerHTML = prep
    ? `<p>${prep.usable_rows.toLocaleString()} usable rows, ${prep.dropped_rows.toLocaleString()} skipped.
       Training ${prep.rows_by_split.train}, validation ${prep.rows_by_split.validation},
       test ${prep.rows_by_split.test}.</p><div id="scaling" class="table-wrap"></div>`
    : '<p class="muted">Not prepared yet.</p>';
  if (prep) drawTable("scaling", prep.scaling);

  // Step 4
  if (!filledForms) fillPreparationForm(s.preparation);
  $("layer-count").value = s.hidden_layers.length;
  drawLayerInputs(s.hidden_layers, current.architecture ? current.architecture.hidden_activations : null, false);
  const arch = current.architecture;
  $("network-diagram").textContent = arch
    ? `${arch.input_columns.length} inputs → ${arch.hidden_layers
        .map((n, i) => `${n} (${arch.hidden_activations[i]})`)
        .join(" → ")} → ${arch.target_columns.length} output(s)` +
      (arch.output_mode === "gaussian" ? " × 2 (mean and width)" : "")
    : "Choose inputs and targets first.";

  // Output mode (step 4) and safeguards (steps 4 and 6)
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
  for (const id of ["lr-factor", "lr-patience", "lr-min"]) $(id).disabled = !lr.enabled;

  // Step 5
  drawSearchChoices(s.hidden_layers.length);
  const optimisation = current.tables.optimisation;
  drawTable("optimisation", optimisation, optimisation ? 0 : -1);

  // Step 6
  drawErrorColumns(s);
  updateMembersHelp();
  const notes = s.training_notes || [];
  $("training-notes").innerHTML = notes.map((n) => `<li>${n}</li>`).join("");
  drawLossChart(current.tables.history);
  drawTable("history", current.tables.history);

  // Step 7
  const u = s.uncertainty;
  document.querySelectorAll('input[name="sigma-method"]').forEach((r) => {
    r.checked = r.value === u.sigma_input_method;
  });
  $("mc-draws").value = u.mc_draws;
  $("include-sigma-input").checked = u.include_sigma_input;
  showWhen(".modern-model-only", current.trained_mode === "modern" || s.output_mode === "gaussian");
  drawTable("evaluation", current.tables.evaluation);
  $("coverage-help").hidden = !(
    current.tables.evaluation && current.tables.evaluation.columns.includes("coverage_68")
  );

  drawTable("comparison", current.tables.comparison);
  const warnings = s.comparison_warnings || [];
  $("comparison-warnings").className = warnings.length ? "warnings" : "warnings ok";
  $("comparison-warnings").innerHTML = current.tables.comparison
    ? (warnings.length ? warnings : ["Gaussian network is consistent with the point baseline."])
        .map((w) => `<li>${w}</li>`)
        .join("")
    : "";

  // Step 8
  $("prediction-files").innerHTML = current.predictions
    .map((name) => `<li><a href="/api/download/predictions/${name}">${name}</a></li>`)
    .join("");

  // Step 9
  for (const id of ["download-model"]) $(id).hidden = !current.has_model;

  drawStepNav();
  filledForms = true;
  if (current.job && current.job.status === "running") watchJob();
}

function fillPreparationForm(config) {
  if (!config) return;
  $("train-percent").value = Math.round(config.train_fraction * 100);
  $("validation-percent").value = Math.round(config.validation_fraction * 100);
  $("seed").value = config.random_seed;
  $("prepare-rows").value = config.rows_per_batch;
  $("batch-size").value = config.batch_size;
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
  let html = "";
  for (let i = 0; i < count; i++) {
    const size = old[i] ? old[i].size : layers[i] || 10;
    const act = old[i] ? old[i].act : activations ? activations[i] : "tanh";
    const options = current.activations
      .map((a) => `<option ${a === act ? "selected" : ""}>${a}</option>`)
      .join("");
    html +=
      `<div class="layer-row"><label>Layer ${i + 1} neurons <input type="number" min="1" max="4096" value="${size}"></label>` +
      `<label>Activation <select>${options}</select></label></div>`;
  }
  box.innerHTML = html;
}

function drawSearchChoices(layerCount) {
  const box = $("search-layers");
  if (box.dataset.layers === String(layerCount)) return; // keep the user's ticks
  box.dataset.layers = String(layerCount);
  box.innerHTML = "";
  for (let i = 0; i < layerCount; i++) {
    const div = document.createElement("div");
    div.innerHTML = `<h3>Layer ${i + 1}: allowed activations</h3><div id="search-layer-${i}" class="checklist inline"></div>`;
    box.appendChild(div);
    checklist(`search-layer-${i}`, current.activations, ["tanh", "leaky_relu"], `search-${i}`);
  }
  if (!$("search-rates").innerHTML) {
    checklist("search-rates", ["0.0001", "0.0003", "0.001", "0.003", "0.01"], ["0.0003", "0.001"], "rate");
  }
  updateSearchCount();
}

function drawErrorColumns(s) {
  const options = s.columns.filter((c) => !s.inputs.includes(c));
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
    : '<p class="muted">Choose inputs in step 1 first.</p>';
}

function updateMembersHelp() {
  const output = current.state.output_mode;
  const members = Math.max(1, Number($("members").value) || 1);
  $("members-help").textContent = membersHelp(output, members);
  $("train").textContent =
    output === "point" && members === 1 ? "Start / continue training" : "Train";
}

function updateSearchCount() {
  if (!current) return;
  const layers = current.state.hidden_layers.length;
  let combos = 1;
  for (let i = 0; i < layers; i++) combos *= checkedValues(`search-${i}`).length;
  const total = combos * checkedValues("rate").length;
  $("search-count").textContent =
    `${total} candidates planned` +
    (total > current.max_search_candidates ? ` - too many (maximum ${current.max_search_candidates}).` : ".");
  $("optimise").disabled = total === 0 || total > current.max_search_candidates;
}

function drawStepNav() {
  const s = current.state;
  const done = {
    s1: s.inputs.length && s.targets.length,
    s2: !!current.tables.quality,
    s3: !!current.preparation,
    s4: !!current.architecture,
    s5: !!current.tables.optimisation,
    s6: current.has_model,
    s7: !!current.tables.evaluation,
    s8: current.predictions.length > 0,
  };
  $("step-nav").innerHTML = [...document.querySelectorAll("main section")]
    .filter((section) => !section.hidden)
    .map(
      (section, i) =>
        `<a href="#${section.id}" class="${done[section.id] ? "done" : ""}">${section.id.slice(1)}. ${
          section.dataset.title
        }${done[section.id] ? " ✓" : ""}</a>`,
    )
    .join("");
}

// ---------------------------------------------------------------------------
// Button actions: each one sends the form values to one /api/ URL
// ---------------------------------------------------------------------------

$("upload-catalogue").onclick = () => act(() => api("POST", "/api/catalogue", uploadForm("catalogue-file")));
$("open-project").onchange = () => {
  filledForms = false;
  act(() => api("POST", "/api/open/project", uploadForm("open-project")));
};
$("open-model").onchange = () => {
  filledForms = false;
  act(() => api("POST", "/api/open/model", uploadForm("open-model")));
};
$("reset").onclick = () => {
  if (confirm("Forget the current catalogue, settings and trained model?")) {
    filledForms = false;
    act(() => api("POST", "/api/reset"));
  }
};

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
  act(() =>
    api("POST", "/api/network", {
      hidden_layers: rows.map((r) => Number(r.querySelector("input").value)),
      hidden_activations: rows.map((r) => r.querySelector("select").value),
    }),
  );
};

$("search-layers").onchange = updateSearchCount;
$("search-rates").onchange = updateSearchCount;
$("optimise").onclick = () => {
  const layers = current.state.hidden_layers.length;
  act(() =>
    api("POST", "/api/optimise", {
      activation_choices: [...Array(layers).keys()].map((i) => checkedValues(`search-${i}`)),
      learning_rates: checkedValues("rate").map(Number),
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
      input_noise: current.state.output_mode === "gaussian" && $("input-noise").checked,
    }),
  );

// Uncertainty settings are sent just before evaluating or predicting.
function saveUncertainty() {
  return api("POST", "/api/settings", {
    sigma_input_method: (document.querySelector('input[name="sigma-method"]:checked') || {}).value,
    mc_draws: Number($("mc-draws").value),
    include_sigma_input: $("include-sigma-input").checked,
  });
}

$("compare").onclick = () =>
  act(() =>
    api("POST", "/api/compare", {
      epochs: Number($("compare-epochs").value),
      learning_rate: Number($("compare-rate").value),
      split: $("compare-split").value,
    }),
  );

$("evaluate").onclick = () =>
  act(async () => {
    await saveUncertainty();
    return api("POST", "/api/evaluate", { split: $("split").value });
  });
$("predict").onclick = () =>
  act(async () => {
    const form = uploadForm("predict-file");
    await saveUncertainty();
    return api("POST", "/api/predict", form);
  });

$("include-data").onchange = () => {
  $("download-project").href = `/api/download/project?include_data=${$("include-data").checked}`;
};
$("job-cancel").onclick = () => api("POST", "/api/job/cancel");

refresh().catch((error) => notify(error.message, true));
