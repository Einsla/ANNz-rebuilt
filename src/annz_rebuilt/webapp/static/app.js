// Browser side of the ANNzPlus web app.
//
// The page never does any maths itself. It sends the user's choices to the
// local Python server (URLs starting with /api/), and redraws itself from the
// JSON the server returns. Slow steps start a background job; the page then
// asks the server for progress twice a second until the job finishes.

"use strict";

// After an update a browser may still show a page (index.html) it saved
// before, together with this newer app.js; the two then do not fit and
// starting up fails. If that happens, load the page once more from a fresh
// address, which no saved copy can match. At most once every 30 seconds,
// so a real error does not make the page reload over and over.
function reloadFreshOnce() {
  const key = "annz-fresh-reload";
  const last = Number(sessionStorage.getItem(key) || 0);
  if (Date.now() - last < 30000) return false;
  sessionStorage.setItem(key, String(Date.now()));
  location.replace(`${location.pathname}?fresh=${Date.now()}`);
  return true;
}
let startingUp = true;
window.addEventListener("error", (event) => {
  if (startingUp && event.filename && event.filename.includes("app.js")) reloadFreshOnce();
});

const $ = (id) => document.getElementById(id);
let current = null; // the last state received from GET /api/state
// As DEFAULT_STATE["safeguards"] in workspace.py.
const SAFEGUARD_DEFAULTS = { sigma_floor: 0.001, mse_warmup_epochs: 0, beta_nll: 0, gradient_clip_norm: 5 };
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
    const error = new Error(detail || `${response.status} ${response.statusText}`);
    error.status = response.status;
    throw error;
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
  optimise: "Comparing candidates",
  train: "Training",
  evaluate: "Evaluating",
  predict: "Predicting",
  compare: "Health check",
};

async function watchJob() {
  const job = await api("GET", `/api/job?since=${live.jobId ? live.rows.length : 0}`);
  if (!job) return;
  if (!followTraining(job)) {
    watchJob(); // a different job than the one on the page: ask for all its points
    return;
  }
  const bar = $("job");
  bar.hidden = false;
  $("job-kind").textContent = JOB_NAMES[job.kind] || job.kind;
  $("job-progress").value = job.progress || 0;
  lockedBy = job.status === "running" && LOCKING_JOBS.includes(job.kind) ? job.kind : null;
  setBusy(job.status === "running");
  if (job.status === "running") {
    $("job-message").textContent = job.message;
    setTimeout(watchJob, 500);
    return;
  }
  bar.hidden = true;
  if (job.kind === "train") announceTraining(job);
  if (job.status === "paused") {
    await refresh();
    notify(
      "Training is paused and its progress is saved. You can close the app or turn off the computer; " +
        "press Resume training when you want to go on.",
    );
    return;
  }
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
      ` Device: ${r.device}` + (r.data_place ? `, ${r.data_place}.` : ".")
    );
  }
  if (job.kind === "optimise") {
    return (
      ` Best network: ${r.hidden_layers.join("-")} (${r.activations.join(" / ")}), learning rate ${r.learning_rate}.` +
      ` ${r.trained} trained, ${r.reused} reused from saved results. Train it in the next step.`
    );
  }
  if (job.kind === "predict") {
    return (
      ` ${r.predicted_rows} rows written, ${r.skipped_rows} skipped.` +
      (r.multi_peak_rows === undefined ? "" : ` ${r.multi_peak_rows} rows have more than one peak.`) +
      (r.index_blank_rows ? ` ${r.index_blank_rows} without a value in ${r.index_column}.` : "") +
      (r.index_repeated_rows
        ? ` ${r.index_repeated_rows} with the same ${r.index_column} as an earlier row.`
        : "")
    );
  }
  if (job.kind === "analyse") return ` ${r.rows} rows scanned.`;
  if (job.kind === "prepare") return ` ${r.usable_rows} usable rows.`;
  if (job.kind === "compare") return r.warnings ? ` ${r.warnings} warning(s) - see the health check below.` : " No warnings.";
  return "";
}

// ---------------------------------------------------------------------------
// Live training: a card with the loss curve of every network (Train and Compare
// candidates), time left and the "finished" notification
// ---------------------------------------------------------------------------

const PAGE_TITLE = document.title;
// The running job that trains networks (its id, kind and points so far) and the
// stack of cards, whose own copies (shown, shownRows) outlive the job.
const live = { jobId: null, kind: null, rows: [], shownRows: [] };

// Add the new points of a training job to the page. Returns false when the
// points on the page belong to another job, so they must be fetched again.
function followTraining(job) {
  const running = job.status === "running";
  if (!job.live || (!running && live.jobId !== job.id)) {
    forgetLive();
    return true;
  }
  const t = job.live;
  if (live.jobId !== job.id) {
    live.jobId = job.id;
    live.kind = job.kind;
    live.rows = [];
    // The first card is chosen for the user, who can then pick another.
    Object.assign(live, { front: null, picked: null });
    $("live-hint").textContent = "";
    keepTabAwake();
    if (t.since > 0) return false;
  }
  live.rows = live.rows.concat(t.points);
  live.shownRows = live.rows;
  const count = (status) => t.networks.filter((n) => n.status === status).length;
  const waiting = count("waiting");
  $("live-network-label").textContent = live.kind === "optimise" ? "Candidates" : "Networks";
  $("live-network").textContent =
    (running ? `${count("training")} training, ` : "") + (waiting ? `${waiting} waiting, ` : "") + `${t.networks.filter(isOver).length} of ${t.members} done`;
  $("live-epoch").textContent = `${t.epoch} of ${t.can_stop_early ? "up to " : ""}${t.epochs}`;
  drawCards(t, !running);
  $("live-elapsed").textContent = durationText(t.elapsed);
  $("live-progress").value = job.progress || 0;
  if (!running) {
    finishLive(job);
    return true;
  }
  drawPause(job);
  const left = timeLeftText(t);
  if (live.kind === "train") $("training-results").hidden = true; // the chart of the previous model
  $("live-left").textContent = left;
  $("job-left").textContent = t.seconds_left === null ? "" : `${left} left`;
  document.title = `${Math.floor((job.progress || 0) * 100)}% ${live.kind === "train" ? "trained" : "compared"} - ${PAGE_TITLE}`;
  if (live.openedFor !== job.id) {
    // Every new run opens the pop-up; a reload keeps it collapsed if it was.
    live.openedFor = job.id;
    if (remember.get("live-collapsed") !== job.id) openLive();
  }
  $("live-expand").hidden = $("live-training").open;
  return true;
}

function forgetLive() {
  releaseTab();
  if (live.jobId) document.title = PAGE_TITLE;
  live.jobId = null;
  live.rows = [];
  $("job-left").textContent = "";
  $("live-expand").hidden = true;
  $("job-pause").hidden = true;
}

// The Pause buttons, and when the run was last saved. A comparison cannot be
// paused, but it can be stopped and started again without losing results.
function drawPause(job) {
  const t = job.live;
  if (job.kind !== "train") {
    $("live-saved").classList.remove("bad-text");
    $("live-saved").textContent =
      "Each result is saved as soon as its network is done. If you stop, those are kept and reused the next time.";
    return;
  }
  $("job-pause").hidden = false;
  for (const id of ["job-pause", "live-pause"]) {
    $(id).disabled = job.pausing;
    $(id).textContent = job.pausing ? "Pausing..." : "Pause";
  }
  const warning = t.save_error && `⚠ The progress could not be saved (${t.save_error}). Training goes on and the app will try again.`;
  $("live-saved").classList.toggle("bad-text", !!warning);
  $("live-saved").textContent = job.pausing
    ? "Pausing: the current epoch is finished first, then everything is saved."
    : warning ||
      (t.saved_ago === null
        ? "The progress is saved automatically after the first epoch."
        : `Progress saved automatically ${t.saved_ago < 5 ? "just now" : `${durationText(t.saved_ago)} ago`}. ` +
          "If the computer shuts down, you can resume from there.");
}

async function pauseJob() {
  try {
    await api("POST", "/api/job/pause");
  } catch (error) {
    notify(error.message, true); // it finished in the meantime
  }
}

// Darken the page behind the pop-up and keep it out of reach, or undo that.
function shadePage(on) {
  $("live-shade").classList.toggle("on", on);
  document.querySelectorAll("body > .top, body > main, #start, #wizard, #job").forEach((e) => (e.inert = on));
}

function openLive() {
  const pop = $("live-training");
  pop.classList.remove("finished");
  $("live-title").textContent = live.kind === "optimise" ? "Comparing candidates now" : "Training now";
  $("live-collapse").textContent = "Collapse";
  $("live-stop").hidden = false;
  $("live-pause").hidden = live.kind !== "train";
  $("live-saved").hidden = false;
  shadePage(true);
  if (!pop.open) pop.show();
  pop.focus();
  remember.set("live-collapsed", null);
  $("live-expand").hidden = true;
}

// Collapse the pop-up to the progress bar, or close it once training is over.
function closeLive() {
  shadePage(false);
  if ($("live-training").open) $("live-training").close();
  if (!live.jobId) return;
  remember.set("live-collapsed", live.jobId);
  $("live-expand").hidden = false;
  $("live-expand").focus();
}

// The run is over: the page brightens. An open pop-up stays with the final
// curve of a finished run; it closes when the run was stopped or failed.
function finishLive(job) {
  const pop = $("live-training");
  if (job.status === "done" && pop.open) {
    pop.classList.add("finished");
    $("live-title").textContent = live.kind === "optimise" ? "✓ Comparison finished" : "✓ Training finished";
    $("live-collapse").textContent = "Close";
    $("live-stop").hidden = true;
    $("live-pause").hidden = true;
    $("live-saved").hidden = true;
    $("live-left").textContent = "none";
    $("live-hint").textContent = describeResult(job).trim();
    forgetLive();
    shadePage(false);
  } else {
    forgetLive();
    closeLive();
  }
}

// Every candidate or network has its own colour: the visible spectrum from red to
// violet is divided evenly by wavelength, and each one gets the colour of its
// wavelength. From 650 to 700 nm the eye sees one and the same red, so the range
// starts at 650. Neighbours look alike when there are many, so the number always
// stands beside the colour.
const [RED_NM, VIOLET_NM] = [650, 400];

// An approximate screen colour of light with this wavelength: [red, green, blue]
// from 0 to 1, by straight lines between the pure screen colours.
function wavelengthColour(nm) {
  const corners = [
    [400, 0.67, 0, 1],
    [440, 0, 0, 1],
    [490, 0, 1, 1],
    [510, 0, 1, 0],
    [580, 1, 1, 0],
    [645, 1, 0, 0],
    [700, 1, 0, 0],
  ];
  const next = Math.max(1, corners.findIndex((corner) => corner[0] >= nm));
  const [from, to] = [corners[next - 1], corners[next]];
  const share = (nm - from[0]) / (to[0] - from[0]);
  return [1, 2, 3].map((i) => (from[i] + share * (to[i] - from[i])) ** 0.8);
}

// The dark selector needs lighter colours, the lines on the white chart darker ones.
function networkColour(member, onDark = false) {
  const steps = Math.max(1, live.shown.members - 1);
  const rgb = wavelengthColour(RED_NM - ((RED_NM - VIOLET_NM) * (member - 1)) / steps);
  const brightness = 0.21 * rgb[0] ** 2.2 + 0.72 * rgb[1] ** 2.2 + 0.07 * rgb[2] ** 2.2;
  const darker = Math.min(1, (0.28 / brightness) ** (1 / 2.2));
  const shown = rgb.map((value) => Math.round(255 * (onDark ? value + 0.22 * (1 - value) : value * darker)));
  return `rgb(${shown.join(", ")})`;
}

const STATUS_TEXT = {
  waiting: "waiting for its turn",
  training: "training",
  finished: "✓ finished",
  stopped_early: "✓ stopped early",
  saved: "✓ saved result",
};
const isOver = (network) => !["waiting", "training"].includes(network.status);
// "Network 2", or "Candidate 2" in a comparison.
const cardName = (member) => `${live.kind === "optimise" ? "Candidate" : "Network"} ${member}`;

function lowestText(t, n) {
  if (n.lowest === null) return n.epoch && live.shownRows.length && !hasValidationLoss(t) ? "no validation rows" : "not yet";
  return `${n.lowest.toPrecision(4)} at epoch ${n.lowest_epoch}`;
}

function rateText(n) {
  if (n.learning_rate === null) return "";
  return shortNumber(n.learning_rate) + (n.learning_rate < n.first_rate ? ` (was ${shortNumber(n.first_rate)})` : "");
}

function hasValidationLoss(t) {
  const column = t.columns.indexOf("validation_loss");
  return live.shownRows.some((row) => row[column] !== null);
}

// The network with the lowest validation loss so far, or undefined.
function bestNetwork(t) {
  const scored = t.networks.filter((n) => n.lowest !== null);
  return scored.sort((a, b) => a.lowest - b.lowest)[0];
}

// The card in front: the one the user picked ("all" is the card with every
// network). Until a pick, it is a network in training, and the best one at the end.
function frontCard(t, finished) {
  if (live.picked) return live.picked;
  if (finished) return (bestNetwork(t) || t.networks[0]).member;
  const now = t.networks[live.front - 1];
  if (now && now.status === "training") return live.front;
  const next = t.networks.find((n) => n.status === "training") || now || t.networks[0];
  return next.member;
}

function pickCard(card) {
  live.picked = card;
  drawCards();
}

// Draw the stack from the latest figures. The rows are kept apart from
// live.rows, so that the cards still turn after the job is over.
function drawCards(t = live.shown, finished = live.over) {
  Object.assign(live, { shown: t, over: finished });
  const front = frontCard(t, finished);
  const network = t.networks[front - 1]; // undefined on the card with all networks
  const card = $("live-card");
  if (front !== live.front) {
    live.front = front;
    card.classList.remove("turned");
    void card.offsetWidth; // restarts the animation
    card.classList.add("turned");
  }
  card.classList.toggle("done", network ? isOver(network) : t.networks.every(isOver));
  drawCardNumbers(t, front);
  drawCardsBehind(t, front);
  $("live-card-figures").hidden = !network;
  $("live-card-colour").hidden = !network || t.members === 1;
  $("live-networks").hidden = !!network;
  const chart = $("live-chart");
  if (!network) {
    $("live-card-title").textContent = live.kind === "optimise" ? "All candidates" : "All networks";
    $("live-card-status").textContent = `${t.networks.filter(isOver).length} of ${t.members} done`;
    drawNetworkTable(t);
    const loss = hasValidationLoss(t) ? "validation_loss" : "training_loss";
    chart.hidden = false;
    drawLossChart({ columns: t.columns, rows: thinned(t, live.shownRows) }, chart, true, loss);
    $("live-card-hint").textContent =
      `${loss === "validation_loss" ? "Validation" : "Training"} loss of every network. The lines should fall and then level off. ` +
      "Click a name in the table to open its card." +
      (t.networks.some((n) => n.status === "saved") ? " Saved results have no line." : "");
    return;
  }
  const best = t.members > 1 && bestNetwork(t) === network;
  $("live-card-colour").style.background = networkColour(front);
  $("live-card-title").textContent = cardName(front) + (network.name ? `: ${network.name}` : "");
  $("live-card-status").textContent = STATUS_TEXT[network.status];
  $("live-card-epoch").textContent = network.epoch ? `${network.epoch} of ${t.can_stop_early ? "up to " : ""}${t.epochs}` : "not yet";
  $("live-best").textContent = lowestText(t, network) + (best ? (finished ? " (best of all)" : " (best so far)") : "");
  $("live-stopping").textContent = !t.patience
    ? "off"
    : network.waited === null
      ? network.status === "saved" ? "" : t.after_min_lr && network.epoch ? "waits for the minimum learning rate" : "not yet"
      : `${network.waited} of ${t.patience} epochs without improvement`;
  $("live-rate").textContent = rateText(network) || (network.status === "saved" ? "" : "not yet");
  // A saved result has no curve, count or current learning rate to show.
  for (const id of ["live-stopping", "live-rate"]) $(id).parentElement.hidden = network.status === "saved";
  const rows = live.shownRows.filter((row) => row[0] === front);
  chart.hidden = !rows.length;
  drawLossChart({ columns: t.columns, rows: thinned(t, rows) }, chart, true);
  $("live-card-hint").textContent = cardHint(t, network, rows);
}

function cardHint(t, network, rows) {
  if (network.status === "saved") {
    return "This result comes from an earlier comparison with the same data and settings, so the network is not trained again and has no curve.";
  }
  if (!rows.length) {
    return network.status === "waiting"
      ? "Its curve appears here when its training starts. Networks of similar size train together, one group after another."
      : "The curve starts after the first epoch.";
  }
  return (
    (hasValidationLoss(t)
      ? "Both lines should fall and then level off. If the validation loss climbs while the training loss " +
        "keeps falling, the network is overfitting." +
        (t.can_stop_early ? " Early stopping then ends this network and keeps its best epoch." : "") +
        (t.patience && t.min_improvement
          ? ` Its count restarts when the loss has dropped by at least ${decimalText(t.min_improvement)}.`
          : "")
      : "The line should fall and then level off. This split has no validation rows, so overfitting cannot be seen here.") +
    " The scale follows the later epochs, so the first ones can run off the top."
  );
}

// A few thousand points are as many as the chart can show, and drawing them
// twice a second stays light. Whole epochs are left out, so that every network
// keeps its line.
function thinned(t, rows) {
  const epoch = t.columns.indexOf("epoch");
  const every = Math.ceil(rows.length / 3000);
  const latest = rows.length ? rows[rows.length - 1][epoch] : 0;
  return rows.filter((row) => row[epoch] % every === 0 || row[epoch] === latest);
}

// Buttons that open a card. They are changed in place, because the figures
// arrive twice a second and a button must survive being clicked or focused.
function cardButtons(box, cards, describe) {
  while (box.children.length > cards.length) box.lastChild.remove();
  while (box.children.length < cards.length) {
    const button = document.createElement("button");
    button.type = "button";
    button.onclick = () => pickCard(button.dataset.card === "all" ? "all" : Number(button.dataset.card));
    box.append(button);
  }
  cards.forEach((card, i) => {
    const button = box.children[i];
    button.dataset.card = card;
    describe(button, card);
  });
}

// The selector: a dark tab on the left edge of the screen that slides out into a
// list of the cards, which scrolls when it is long. The app remembers whether it
// is out.
function drawCardNumbers(t, front) {
  const several = t.members > 1;
  const open = !!remember.get("cards-open");
  $("live-training").classList.toggle("with-side", several);
  $("live-training").classList.toggle("side-out", several && open);
  if (!several) return;
  const what = live.kind === "optimise" ? "Candidates" : "Networks";
  $("live-pick").textContent = `${open ? "◂" : "▸"} ${what}: ${front === "all" ? "all" : `${front} of ${t.members}`}`;
  $("live-pick").title = open ? "Slide the list of cards away" : "Show the list of cards";
  $("live-pick").setAttribute("aria-expanded", open);
  const list = $("live-numbers");
  cardButtons(list, ["all", ...t.networks.map((n) => n.member)], (button, card) => {
    const n = t.networks[card - 1];
    if (!button.children.length) {
      button.innerHTML =
        '<strong></strong><span class="side-text"><span></span><span></span></span><span class="side-tick" aria-hidden="true"></span>';
    }
    const [name, status] = button.querySelectorAll(".side-text span");
    button.children[0].textContent = n ? card : "All";
    name.textContent = n ? n.name || cardName(card) : "one chart and a table";
    status.textContent = n ? STATUS_TEXT[n.status].replace("✓ ", "") : "";
    button.children[2].textContent = n && isOver(n) ? "✓" : "";
    button.className = n ? (isOver(n) ? "done" : n.status) : "";
    button.style.borderColor = n ? networkColour(card, true) : "";
    button.title = n ? `${cardName(card)}${n.name ? `: ${n.name}` : ""} (${STATUS_TEXT[n.status]})` : "Every network in one chart";
    button.setAttribute("aria-label", button.title);
    button.setAttribute("aria-pressed", card === front);
  });
  // Bring the card in front into view when it changes, but leave the list alone
  // otherwise: the user may be scrolling it.
  if (open && live.listed !== front) {
    live.listed = front;
    list.querySelector('[aria-pressed="true"]').scrollIntoView({ block: "nearest" });
  }
}

// The edges of the next three cards of the stack; the card with all networks has none.
function drawCardsBehind(t, front) {
  const next = front === "all" ? [] : t.networks.map((_, i) => ((front + i) % t.members) + 1).filter((member) => member !== front);
  cardButtons($("live-behind"), next.slice(0, 3), (button, card) => {
    const n = t.networks[card - 1];
    if (!button.children.length) button.append(document.createElement("span"), document.createElement("span"));
    button.children[0].textContent = cardName(card) + (n.name ? `: ${n.name}` : "");
    button.children[1].textContent = STATUS_TEXT[n.status];
    button.className = isOver(n) ? "done" : n.status;
  });
}

function drawNetworkTable(t) {
  const best = bestNetwork(t);
  const focused = document.activeElement && document.activeElement.dataset.network;
  $("live-networks-label").textContent = live.kind === "optimise" ? "Candidate" : "Network";
  $("live-networks-rows").innerHTML = t.networks
    .map((n) => {
      const lowest = lowestText(t, n);
      return (
        `<tr><td><button type="button" class="network-button" data-network="${n.member}">` +
        `<span class="swatch" style="background:${networkColour(n.member)}"></span>${n.name ? `${n.member}: ${n.name}` : cardName(n.member)}</button></td>` +
        `<td>${STATUS_TEXT[n.status]}</td><td>${n.epoch || ""}</td>` +
        `<td>${n === best ? `<strong>${lowest}</strong>` : lowest}</td>` +
        `<td>${rateText(n)}</td>` +
        `<td>${!t.patience ? "off" : n.waited === null ? (t.after_min_lr && n.epoch ? "waits for minimum rate" : "") : `${n.waited} of ${t.patience}`}</td></tr>`
      );
    })
    .join("");
  document.querySelectorAll("[data-network]").forEach((button) => {
    if (button.dataset.network === focused) button.focus({ preventScroll: true });
    button.onclick = () => pickCard(Number(button.dataset.network));
  });
}

function durationText(seconds) {
  const s = Math.round(seconds);
  if (s < 60) return `${s} s`;
  const minutes = Math.round(s / 60);
  if (minutes < 60) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

function timeLeftText(t) {
  if (t.seconds_left === null) return "working it out";
  if (t.seconds_left < 5) return "a few seconds";
  // The later groups of a comparison can be slower than the current one.
  const later = t.networks.some((n) => n.status === "waiting");
  return (t.is_limit ? (later ? "up to about " : "at most ") : "about ") + durationText(t.seconds_left);
}

// Training can take a while, so people switch to another window. The choice is
// remembered in this browser; the browser itself asks for permission once.
function wantsNotification() {
  return $("notify-done").checked && "Notification" in window && Notification.permission === "granted";
}

function showNotifyHelp() {
  const blocked = "Notification" in window && Notification.permission === "denied";
  const text = !("Notification" in window)
    ? "This browser cannot show notifications. The tab title shows the progress instead."
    : blocked
      ? "Notifications are blocked for this page. Allow them from the icon at the left of the address bar. " +
        "Until then, the tab title shows the progress."
      : "";
  $("notify-help").textContent = text;
  $("notify-help").hidden = !text || !$("notify-done").checked;
}

function askToNotify() {
  if ($("notify-done").checked && "Notification" in window && Notification.permission === "default") {
    Notification.requestPermission().then(showNotifyHelp);
  }
  showNotifyHelp();
}

function announceTraining(job) {
  if (job.status === "cancelled" || job.status === "paused") return; // the user pressed the button and knows
  const done = job.status === "done";
  if (document.hidden) {
    // Keep the news in the tab title until the user comes back.
    document.title = `${done ? "✓ Training finished" : "⚠ Training stopped"} - ${PAGE_TITLE}`;
    document.addEventListener("visibilitychange", () => (document.title = PAGE_TITLE), { once: true });
  }
  if (!wantsNotification() || document.hasFocus()) return;
  const note = new Notification(done ? "Training finished" : "Training did not finish", {
    body: done ? describeResult(job).trim() : job.error,
    tag: job.id, // one notification, even with the page open in two tabs
  });
  note.onclick = () => {
    window.focus();
    note.close();
  };
}

// Chrome and Edge put unused tabs to sleep, which would delay the
// notification. A tab that holds a Web Lock is left awake.
let releaseTab = () => {};
function keepTabAwake() {
  if (!navigator.locks) return;
  releaseTab();
  navigator.locks.request("annz-training", { mode: "shared" }, () => new Promise((resolve) => (releaseTab = resolve)));
}

// Jobs that train networks can take long, and they use the settings as they
// were at the start. The inputs of every step are locked meanwhile, so the page
// always shows what is really being trained; Stop unlocks them.
const LOCKING_JOBS = ["train", "optimise", "compare"];
let lockedBy = null; // the kind of the job that locks the inputs, or null

function drawLock() {
  document.querySelectorAll(".step-fields").forEach((fields) => (fields.disabled = !!lockedBy));
  document.querySelectorAll(".lock-note").forEach((note) => {
    note.hidden = !lockedBy;
    note.querySelector("span").textContent =
      `🔒 ${JOB_NAMES[lockedBy]} is running, so these settings are locked. You can read them; press Stop to change them.`;
  });
}

// A stopped training run keeps nothing, so ask first. (A stopped candidate
// comparison keeps the result of every candidate it finished.)
async function stopJob() {
  const job = await api("GET", "/api/job?since=1000000000");
  if (!job || job.status !== "running") return;
  if (job.kind === "train") {
    const finished = job.live ? job.live.finished : 0;
    const ok = confirm(
      "Stop training for good? To go on later, press Cancel here and then Pause.\n\nNothing from a stopped run is kept" +
        (finished ? `, including the ${finished} network${finished > 1 ? "s" : ""} already trained.` : ".") +
        (current.has_model ? " The model you had before it stays." : "") +
        "\n\nThe settings unlock once it has stopped.",
    );
    if (!ok) return;
  }
  await api("POST", "/api/job/cancel");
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
  multi_peak_percent: "several peaks (%)",
  RMSE_of_mean: "RMSE of the mean",
  NLL_one_gaussian: "NLL, one Gaussian",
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
  "multi_peak_percent",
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

// Text placed inside HTML (column names come from the user's file).
function esc(value) {
  return String(value ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

// ---------------------------------------------------------------------------
// Column picker (Data step): a searchable list of columns with a tick box
// each, and Explorer-style highlighting for ticking many at once.
//   click = highlight one; Shift+click = highlight a range; Ctrl+click = add
//   or remove one; Space or "Tick highlighted" = tick them (untick when all
//   are ticked); arrow keys move (Shift extends); Ctrl+A highlights all shown.
// The ticks live here until "Use these variables" sends them to the server.
// ---------------------------------------------------------------------------

// Small outline icons (decorative: every button also has a text label).
const PICKER_ICON = (path) =>
  `<svg class="icon" viewBox="0 0 24 24" aria-hidden="true" focusable="false">${path}</svg>`;
const PICKER_ICONS = {
  search: PICKER_ICON('<circle cx="11" cy="11" r="7"/><path d="m20 20-3.5-3.5"/>'),
  all: PICKER_ICON('<rect x="3.5" y="3.5" width="17" height="17" rx="3"/><path d="m8 12.5 3 3 5-6"/>'),
  clear: PICKER_ICON('<path d="M4 7h16M10 11v6M14 11v6M5.5 7l1 12a2 2 0 0 0 2 1.8h7a2 2 0 0 0 2-1.8l1-12M9 7V4.8a.8.8 0 0 1 .8-.8h4.4a.8.8 0 0 1 .8.8V7"/>'),
  tick: PICKER_ICON('<path d="M4 6h9M4 12h9M4 18h6"/><path d="m14 16 2.5 2.5L21 13"/>'),
  check: PICKER_ICON('<path d="m5 12.5 4.5 4.5L19 7.5"/>'),
};

class ColumnPicker {
  // buttons: false leaves out Select all / Clear / Tick highlighted (the
  // Targets list, which usually has only one or two ticks).
  constructor(elementId, { buttons = true } = {}) {
    this.el = $(elementId);
    this.columns = [];
    this.ticked = new Set();
    this.highlighted = new Set();
    this.anchor = null;
    this.cursor = null;
    this.query = "";
    this.savedKey = null;
    this.buttons = buttons;
    this.el.innerHTML =
      '<div class="picker-search">' + PICKER_ICONS.search +
      '<input type="search" class="search" placeholder="Search columns" aria-label="Search columns"></div>' +
      (buttons
        ? '<div class="picker-tools" role="toolbar" aria-label="Tick columns">' +
          '<div class="btn-group" role="group" aria-label="Tick or untick the columns shown">' +
          `<button type="button" class="tool" data-act="all" title="Tick every column shown">${PICKER_ICONS.all}<span>Select all</span></button>` +
          `<button type="button" class="tool" data-act="clear" title="Untick every column shown">${PICKER_ICONS.clear}<span>Clear</span></button>` +
          "</div>" +
          `<button type="button" class="tool primary-tool" data-act="tick" title="Tick or untick the highlighted columns (Space)">${PICKER_ICONS.tick}<span class="tick-label">Tick highlighted</span><kbd>Space</kbd></button>` +
          "</div>"
        : // A note in the toolbar's place keeps both lists at the same height.
          `<div class="picker-tools picker-note">${PICKER_ICONS.tick}<span>Usually one column. Tick it, or highlight several and press <kbd>Space</kbd>.</span></div>`) +
      '<div class="picker-list" tabindex="0" role="listbox" aria-multiselectable="true"></div>' +
      '<div class="picker-count muted"></div>';
    this.search = this.el.querySelector(".search");
    this.list = this.el.querySelector(".picker-list");
    this.count = this.el.querySelector(".picker-count");
    this.search.oninput = () => {
      this.query = this.search.value.trim().toLowerCase();
      this.draw();
    };
    this.search.onkeydown = (event) => {
      if (event.key === "ArrowDown") {
        event.preventDefault();
        this.list.focus();
        this.move(1, false);
      }
    };
    const tools = this.el.querySelector(".picker-tools");
    if (tools) tools.onclick = (event) => {
      const button = event.target.closest("button");
      const action = button && !button.disabled && button.dataset.act;
      if (action === "all") this.visible().forEach((c) => this.ticked.add(c));
      if (action === "clear") this.visible().forEach((c) => this.ticked.delete(c));
      if (action === "tick") this.tickHighlighted();
      if (action) this.draw();
    };
    this.list.addEventListener("mousedown", (event) => {
      // Shift+click would otherwise select the text of the names.
      if (event.shiftKey) event.preventDefault();
    });
    this.list.addEventListener("click", (event) => this.onClick(event));
    this.list.addEventListener("keydown", (event) => this.onKey(event));
    // Like a file explorer: a click anywhere outside this list (and its
    // search box and buttons), or on the empty space below the names, or
    // Escape, removes the highlight. Ticks are never changed by this.
    document.addEventListener("mousedown", (event) => {
      if (!this.highlighted.size || this.el.contains(event.target)) return;
      this.clearHighlight();
    });
  }

  clearHighlight() {
    if (!this.highlighted.size) return;
    this.highlighted = new Set();
    this.anchor = null;
    this.draw();
  }

  // Take the saved choice from the server, unless it is the one already shown
  // (so ticks not yet sent survive a refresh).
  sync(columns, chosen) {
    const key = JSON.stringify([columns, chosen]);
    if (key === this.savedKey) return;
    this.savedKey = key;
    this.columns = columns.slice();
    this.ticked = new Set(chosen);
    this.highlighted = new Set([...this.highlighted].filter((c) => columns.includes(c)));
    this.draw();
  }

  visible() {
    return this.columns.filter((c) => !this.query || c.toLowerCase().includes(this.query));
  }

  values() {
    return this.columns.filter((c) => this.ticked.has(c));
  }

  draw() {
    const shown = this.visible();
    this.list.innerHTML = shown.length
      ? shown
          .map((c) => {
            const lit = this.highlighted.has(c);
            return (
              `<div class="picker-item${lit ? " highlighted" : ""}${c === this.cursor ? " cursor" : ""}" role="option" ` +
              `aria-selected="${lit}" data-name="${esc(c)}"><input type="checkbox" tabindex="-1"${
                this.ticked.has(c) ? " checked" : ""
              }><span>${esc(c)}</span></div>`
            );
          })
          .join("")
      : '<p class="muted">No column matches the search.</p>';
    this.updateTools(shown);
    const lit = this.highlighted.size;
    this.count.textContent =
      `${this.ticked.size} of ${this.columns.length} ticked` +
      (lit ? `, ${lit} highlighted` : "") +
      (this.query ? ` (showing ${shown.length})` : "");
  }

  // Buttons show what they would do now: disabled when they would change
  // nothing, and "Untick" when every highlighted column is already ticked.
  updateTools(shown) {
    if (!this.buttons) return;
    const button = (act) => this.el.querySelector(`[data-act="${act}"]`);
    button("all").disabled = !shown.length || shown.every((c) => this.ticked.has(c));
    button("clear").disabled = !shown.some((c) => this.ticked.has(c));
    const lit = [...this.highlighted].filter((c) => this.columns.includes(c));
    const untick = lit.length > 0 && lit.every((c) => this.ticked.has(c));
    const tick = button("tick");
    tick.disabled = lit.length === 0;
    tick.classList.toggle("untick", untick);
    tick.querySelector(".tick-label").textContent = lit.length
      ? `${untick ? "Untick" : "Tick"} ${lit.length} highlighted`
      : "Tick highlighted";
  }

  onClick(event) {
    if (lockedBy) return;
    const item = event.target.closest(".picker-item");
    if (!item) {
      this.clearHighlight(); // the empty space below the names
      return;
    }
    const name = item.dataset.name;
    if (event.target.matches('input[type="checkbox"]')) {
      if (event.target.checked) this.ticked.add(name);
      else this.ticked.delete(name);
      this.anchor = this.cursor = name;
      this.draw();
      return;
    }
    const additive = event.ctrlKey || event.metaKey;
    if (event.shiftKey && this.anchor) {
      this.highlightRange(this.anchor, name, additive);
    } else if (additive) {
      if (this.highlighted.has(name)) this.highlighted.delete(name);
      else this.highlighted.add(name);
      this.anchor = name;
    } else {
      this.highlighted = new Set([name]);
      this.anchor = name;
    }
    this.cursor = name;
    this.list.focus();
    this.draw();
  }

  highlightRange(from, to, keep) {
    const shown = this.visible();
    let i = shown.indexOf(from);
    const j = shown.indexOf(to);
    if (i < 0) i = j;
    if (!keep) this.highlighted = new Set();
    shown.slice(Math.min(i, j), Math.max(i, j) + 1).forEach((c) => this.highlighted.add(c));
  }

  move(step, extend) {
    const shown = this.visible();
    if (!shown.length) return;
    const at = shown.indexOf(this.cursor);
    const next = shown[Math.min(shown.length - 1, Math.max(0, at < 0 ? 0 : at + step))];
    if (extend && this.anchor) this.highlightRange(this.anchor, next, false);
    else {
      this.highlighted = new Set([next]);
      this.anchor = next;
    }
    this.cursor = next;
    this.draw();
    const item = this.list.querySelector(".picker-item.cursor");
    if (item) item.scrollIntoView({ block: "nearest" });
  }

  onKey(event) {
    if (lockedBy) return;
    if (event.key === "Escape") {
      this.clearHighlight();
    } else if (event.key === " " || event.key === "Spacebar") {
      event.preventDefault();
      this.tickHighlighted();
      this.draw();
    } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
      event.preventDefault();
      this.move(event.key === "ArrowDown" ? 1 : -1, event.shiftKey);
    } else if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "a") {
      event.preventDefault();
      this.highlighted = new Set(this.visible());
      this.draw();
    }
  }

  tickHighlighted() {
    const names = [...this.highlighted].filter((c) => this.columns.includes(c));
    if (!names.length) {
      notify("Highlight some columns first: click a name, then Shift+click or Ctrl+click others.");
      return;
    }
    const allTicked = names.every((c) => this.ticked.has(c));
    names.forEach((c) => (allTicked ? this.ticked.delete(c) : this.ticked.add(c)));
  }
}

const pickers = {};

function showWhen(selector, visible) {
  document.querySelectorAll(selector).forEach((e) => {
    e.hidden = !visible;
  });
}

// A small hand-drawn SVG line chart of training and validation loss, with the
// learning rate on a second (logarithmic) axis on the right. With
// leaveOutStart (the live cards), the vertical scale leaves out the first tenth of the epochs,
// whose steep fall would flatten everything after it. With onlyLoss (a
// column name), just that loss is drawn, each network in its own colour.
function drawLossChart(history, element = $("loss-chart"), leaveOutStart = false, onlyLoss = null) {
  if (!history || !history.rows.length) {
    element.innerHTML = "";
    return;
  }
  const col = (name) => history.columns.indexOf(name);
  const epochCol = col("epoch");
  const memberCol = col("member");
  const series = [];
  for (const [name, cls] of [["training_loss", "train"], ["validation_loss", "valid"]]) {
    if (onlyLoss && name !== onlyLoss) continue;
    const groups = {};
    for (const row of history.rows) {
      const member = memberCol >= 0 ? row[memberCol] : 1;
      const value = row[col(name)];
      if (value === null) continue;
      (groups[member] = groups[member] || []).push([row[epochCol], value]);
    }
    for (const [member, points] of Object.entries(groups)) series.push({ cls, member, points });
  }
  const all = series.flatMap((s) => s.points);
  if (!all.length) return;
  const [xMin, xMax] = [Math.min(...all.map((p) => p[0])), Math.max(...all.map((p) => p[0]))];
  const settled = xMin + (xMax - xMin) / 10;
  const scaled = !leaveOutStart || xMax - xMin < 20 ? all : all.filter((p) => p[0] >= settled);
  const [yMin, yMax] = [Math.min(...scaled.map((p) => p[1])), Math.max(...scaled.map((p) => p[1]))];
  const W = 1000, H = 240, pad = 40;
  const x = (v) => pad + ((v - xMin) / (xMax - xMin || 1)) * (W - 2 * pad);
  const y = (v) => H - pad - ((v - yMin) / (yMax - yMin || 1)) * (H - 2 * pad);
  const lines = series
    .map(
      (s) =>
        `<polyline ${onlyLoss ? `style="stroke:${networkColour(Number(s.member))}"` : `class="${s.cls}"`} fill="none" stroke-width="2" opacity="${
          series.length > 2 && !onlyLoss ? 0.6 : 1
        }" points="${s.points.map((p) => `${x(p[0])},${y(p[1])}`).join(" ")}"/>`,
    )
    .join("");
  // Learning rate per epoch (one line per committee member), log scale.
  let lrLines = "";
  let lrLabels = "";
  let lrLegend = "";
  if (col("learning_rate") >= 0 && !onlyLoss) {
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
      lrLines = Object.entries(groups)
        .map(
          ([, points]) =>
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
    `<clipPath id="${element.id}-area"><rect x="0" y="${pad - 2}" width="${W}" height="${H - 2 * pad + 4}"/></clipPath>` +
    `<line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#ccc"/>` +
    `<text x="${pad}" y="${H - 10}" font-size="12">epoch ${xMin}</text>` +
    `<text x="${W - pad - 60}" y="${H - 10}" font-size="12">epoch ${xMax}</text>` +
    `<text x="4" y="${pad}" font-size="12">${Number(yMax.toPrecision(3))}</text>` +
    `<text x="4" y="${H - pad}" font-size="12">${Number(yMin.toPrecision(3))}</text>` +
    `<g clip-path="url(#${element.id}-area)">${lines}${lrLines}</g>` +
    lrLabels +
    `</svg>` +
    (onlyLoss
      ? "" // the table of networks is the legend
      : `<div class="legend"><span style="color:var(--train)">&#9644; training loss</span>` +
        `<span style="color:var(--valid)">&#9644; validation loss</span>${lrLegend}</div>`);
}

function coverageHelp(isMixture) {
  const range = isMixture
    ? "the 16th and 84th percentiles of the predicted density"
    : "prediction &plusmn; &sigma;<sub>total</sub>";
  return (
    `coverage<sub>68</sub> is the fraction of objects whose true value lies within ${range}. ` +
    "Honest error bars give about 0.68: lower means they are too small, higher too large." +
    (isMixture
      ? " RMSE uses the most probable peak. It can be larger than the RMSE of the mean (Show details): " +
        "when an object has two answers, a definite answer is sometimes the wrong one, while the mean lies between them. " +
        "The NLL scores the whole density (lower is better)."
      : "")
  );
}

// One small chart per example object: its predicted density, a dashed line at
// the true value, and its peaks with their probabilities underneath.
function drawDensityExamples(isMixture, examples) {
  $("density-box").hidden = !isMixture;
  if (!isMixture) return;
  $("density-help").innerHTML = examples.length
    ? "The first objects of the test split with more than one peak, in catalogue order. " +
      "The curve is the predicted density; the dashed line is the true value."
    : "No object in the test split has more than one peak.";
  $("density-examples").innerHTML = examples.map(densityFigure).join("");
}

const shortNumber = (v) => Number(v.toPrecision(3));

// Its value in the chosen index column, or else its catalogue row.
const objectName = (e) => e.index || `Row ${e.source_row}`;

// One object's PDF. Evaluate knows the true value (dashed line); Predict does
// not, and marks the prediction (solid line) and the mean (dotted) instead.
function densityFigure(e) {
  const W = 320, H = 130, pad = 12, base = H - 22;
  const known = e.truth !== undefined;
  const marks = known ? [e.truth] : [e.peaks[0].centre, e.mean];
  const [xMin, xMax] = [Math.min(...e.x, ...marks), Math.max(...e.x, ...marks)];
  const top = Math.max(...e.density);
  const x = (v) => pad + ((v - xMin) / (xMax - xMin || 1)) * (W - 2 * pad);
  const y = (v) => base - (v / top) * (base - pad);
  const points = e.x.map((v, i) => `${x(v).toFixed(1)},${y(e.density[i]).toFixed(1)}`);
  const short = shortNumber;
  const line = (cls, v) => `<line class="${cls}" x1="${x(v)}" y1="${pad / 2}" x2="${x(v)}" y2="${base}"/>`;
  const peaks = e.peaks
    .map((p) => `${short(p.centre)} &plusmn; ${short(p.sigma)} (${Math.round(100 * p.probability)}%)`)
    .join(", ");
  return (
    `<figure><svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted density of ${attribute(e.target)} with ${e.peaks.length} peak${e.peaks.length > 1 ? "s" : ""}; ${known ? `true value ${short(e.truth)}` : `prediction ${short(e.peaks[0].centre)}`}">` +
    `<polygon class="density-fill" points="${x(e.x[0])},${base} ${points.join(" ")} ${x(e.x[e.x.length - 1])},${base}"/>` +
    `<polyline class="density-line" points="${points.join(" ")}"/>` +
    `<line class="density-axis" x1="${pad}" y1="${base}" x2="${W - pad}" y2="${base}"/>` +
    (known
      ? line("density-truth", e.truth)
      : line("density-mean", e.mean) + line("density-prediction", e.peaks[0].centre)) +
    `<text x="${pad}" y="${H - 6}">${short(xMin)}</text>` +
    `<text x="${W - pad}" y="${H - 6}" text-anchor="end">${short(xMax)}</text></svg>` +
    `<figcaption>${known ? "" : `${esc(objectName(e))}: `}<strong>${mathName(esc(e.target))}</strong> peak${e.peaks.length > 1 ? "s" : ""}: ${peaks}<br>` +
    `${known ? `true value ${short(e.truth)}` : `prediction ${short(e.peaks[0].centre)}`}, mean ${short(e.mean)}</figcaption></figure>`
  );
}

// Predict step: what a mixture model found in the last catalogue.
let shownPdfFile = null;
function drawPrediction(s) {
  const mixture = s.output_mode === "mixture";
  $("predict-output-note").textContent = mixture
    ? "This model has mixture output: each object gets a PDF that can have several peaks. " +
      "The prediction is the most probable peak; the file lists up to three peaks with their probabilities."
    : s.output_mode === "gaussian"
      ? "This model has Gaussian output, so every object gets exactly one peak. " +
        "To find objects with several peaks, choose Mixture in the Network step and train again."
      : "";
  const p = s.prediction_summary;
  $("prediction-results").hidden = !p;
  $("prediction-files-title").hidden = !current.predictions.length;
  if (!p) return;
  const share = Number(((100 * p.multi_peak_rows) / p.rows).toFixed(1));
  $("prediction-text").innerHTML =
    `<strong>${p.multi_peak_rows.toLocaleString()} of ${p.rows.toLocaleString()} objects (${share}%)</strong> ` +
    `in ${esc(p.catalogue)} have more than one peak. ` +
    (p.multi_peak_rows
      ? "Below are the first of them, in catalogue order. "
      : "Below are the first objects of the catalogue. ") +
    "The solid line is the prediction (the most probable peak) and the dotted line is the mean of the whole PDF.";
  $("prediction-examples").innerHTML = p.examples.map(densityFigure).join("");
  const available = !!p.pdf_file && current.pdf_files.includes(p.pdf_file);
  $("pdf-lookup").hidden = !available;
  $("pdf-row-name").textContent = p.index_column ? `Show ${p.index_column}` : "Show catalogue row";
  $("pdf-row").type = p.index_column ? "text" : "number";
  if (shownPdfFile !== p.pdf_file) {
    shownPdfFile = p.pdf_file;
    $("pdf-lookup-result").innerHTML = "";
    $("pdf-lookup-note").textContent = available
      ? p.index_column
        ? `Type a value of the ${p.index_column} column. If several objects have it, the first is shown.`
        : "Row 1 is the first row under the header, as in the source_row column."
      : "To look up any object, write the predictions again with the full PDF saved.";
  }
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
  train: ["data", "check", "split", "network", "train", "evaluate", "predict", "save"],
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

// Layers still marked "Auto" by an older version (5.4.0 to 5.7.0). The server
// turns those back into a normal choice when it loads a workspace, so this
// is only a safety net: the network must be confirmed again.
function anyAutoLayer() {
  if (!current) return false;
  if (!current.state.hidden_activations) return true;
  return (current.state.auto_activations || []).some(Boolean);
}

function isOptional(step) {
  return step === "check" || (step === "predict" && currentPath() === "train");
}

function todo(step) {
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
      // Counts once confirmed with Use this network or Compare candidates.
      return !!current.architecture && !!s.hidden_activations && !anyAutoLayer();
    case "train":
      return current.has_model;
    case "evaluate":
      return !!current.tables.evaluation;
    case "predict":
      return current.predictions.length > 0;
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
        OUTPUT_NAMES[arch.output_mode]
      } network${members > 1 ? "s" : ""}`;
    }
    case "data": {
      const errors = Object.keys(s.error_columns || {}).length;
      return `${s.catalogue_name}: ${s.inputs.join(", ")} → ${s.targets.join(", ")}` +
        (errors ? `; ${errors} error column${errors > 1 ? "s" : ""}` : "; no error columns");
    }
    case "check": {
      const filters = (s.row_filters || []).length;
      return "Data quality and correlations checked" +
        (filters ? `; ${filters} row filter${filters > 1 ? "s" : ""} applied` : "");
    }
    case "split": {
      const p = current.preparation;
      return `${p.usable_rows.toLocaleString()} rows: training ${p.rows_by_split.train}, validation ${
        p.rows_by_split.validation
      }, test ${p.rows_by_split.test}` + (p.split_method === "stratified" ? ` (stratified by ${p.stratify_column})` : "");
    }
    case "network": {
      const config = tc.optimisation || {};
      const compared = current.tables.optimisation ? current.tables.optimisation.rows.length : 0;
      return networkText() + (config.mode === "candidate_comparison" && compared
        ? `; best of ${compared} compared network${compared > 1 ? "s" : ""}`
        : "");
    }
    case "train": {
      const members = tc.committee_size || 1;
      return `${members} ${OUTPUT_NAMES[tc.output_mode] || "Gaussian"} network${
        members > 1 ? "s" : ""
      } trained (learning rate ${tc.learning_rate}${
        tc.early_stopping_patience ? `, early stopping after ${tc.early_stopping_patience} epochs${
          tc.early_stopping_after_min_lr ? " at the minimum learning rate" : ""
        }` : ""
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
      const count = current.predictions.length;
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
            arch.hidden_activations[i]
          })`,
      )
      .join(" → ")} → ${arch.target_columns.length} output(s)` +
    (arch.output_mode === "gaussian" ? " × 2 (mean and width)" : "") +
    (arch.output_mode === "mixture"
      ? ` × ${arch.n_components} Gaussians (weight, mean and width)`
      : "")
  );
}

// Add a header and Back / Skip / Next buttons to every step, once.
function buildSteps() {
  document.querySelectorAll("main section").forEach((sec) => {
    const step = sec.id.replace("step-", "");
    const body = document.createElement("div");
    body.className = "step-body";
    while (sec.firstChild) body.appendChild(sec.firstChild);
    if (!body.querySelector(".step-fields")) {
      const fields = document.createElement("fieldset");
      fields.className = "step-fields";
      while (body.firstChild) fields.appendChild(body.firstChild);
      body.appendChild(fields);
    }
    const note = document.createElement("div");
    note.className = "lock-note";
    note.hidden = true;
    note.innerHTML = `<span></span><button class="secondary">Stop</button>`;
    note.querySelector("button").onclick = stopJob;
    body.prepend(note);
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
    if (!busy || lockedBy) nextButton.disabled = !ready;
    const training = step === "train" && live.jobId && live.kind === "train";
    why.textContent = training ? "Training is running." : next && !ready ? `Finish this step first: ${todo(step)}` : "";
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
  $("next-banner").innerHTML = live.jobId
    ? live.kind === "train"
      ? "<strong>Training is running.</strong> Its settings are locked until it finishes or you press Pause or Stop."
      : "<strong>The candidates are being compared.</strong> The settings are locked until it finishes or you press Stop."
    : current.unfinished_training && !current.unfinished_training.problem
    ? `<strong>You have an unfinished training.</strong> Resume or discard it ${active === "train" ? "below" : "in the Train step"}.`
    : isDone(active)
    ? `<strong>Step ${index + 1} of ${steps.length}: ${title(active)}</strong> is done.` +
      (next ? ` Click <em>Next</em> to go on to ${title(next)}${isOptional(next) ? " (optional)" : ""}.` : " All steps are finished.")
    : `<strong>Step ${index + 1} of ${steps.length}: ${title(active)}</strong>${
        isOptional(active) ? " (optional)" : ""
      }. ${todo(active)}`;

  // The shared uncertainty settings sit inside Evaluate or Predict, whichever is open.
  const panel = $("uncertainty-panel");
  const slot = section(active).querySelector(".uncertainty-slot");
  const showPanel =
    !!slot && (current.trained_mode === "modern" || current.state.output_mode !== "point");
  if (slot && panel.parentElement !== slot) slot.appendChild(panel);
  panel.hidden = !showPanel;

  drawLock();
  if (busy) {
    // Locked inputs are disabled by drawLock; Back, Next and Stop stay usable.
    const buttons = lockedBy ? ".top-actions button, .step-skip" : "#wizard button, .top-actions button";
    document.querySelectorAll(buttons).forEach((b) => {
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
  const run = current.unfinished_training;
  const canResume = !!run && !run.problem;
  $("start-resume").hidden = !canResume;
  $("start-continue").textContent = canResume ? "Open without resuming" : "Continue";
  $("start-continue").className = canResume ? "secondary" : "primary";
  if (run) {
    const where = unfinishedText(run);
    $("continue-text").textContent += ` Unfinished training${where ? `: ${where}` : ""}.${run.problem ? ` ${run.problem}` : ""}`;
  }
}

// "network 3 of 5, epoch 200 of up to 2000 (45% done), saved 28 Dec, 18:05"
function unfinishedText(run) {
  if (!run.members) return ""; // the saved file cannot be read
  const saved = new Date(run.saved_at * 1000).toLocaleString(undefined, {
    day: "numeric",
    month: "short",
    hour: "2-digit",
    minute: "2-digit",
  });
  return (
    (run.together
      ? `${run.members} networks at the same time${run.finished ? ` (${run.finished} finished)` : ""}, epoch `
      : `network ${run.member} of ${run.members}, epoch `) +
    `${run.epoch} of ${run.can_stop_early ? "up to " : ""}${run.epochs} ` +
    `(${Math.floor(run.fraction * 100)}% done), saved ${saved}`
  );
}

function drawUnfinished() {
  const run = current.unfinished_training;
  $("unfinished").hidden = !run || !!live.jobId;
  if (!run) return;
  const where = unfinishedText(run);
  $("unfinished-text").textContent = where ? `Stopped at ${where}.` : "";
  $("unfinished-help").textContent =
    run.problem ||
    "Resume goes on from there with the settings the run started with. Changes made in this step since then are not used." +
      (run.input_noise ? " It was started with training-input noise (an earlier option) and keeps it." : "");
  $("resume").hidden = !!run.problem;
}

function resumeTraining() {
  remember.set("path", "train");
  remember.set("step", "train");
  askToNotify();
  return act(() => api("POST", "/api/train/resume"));
}

function startPath(path) {
  remember.set("path", path);
  remember.set("step", null);
  remember.set("skipped", null);
  remember.set("saved", null);
}

// ---------------------------------------------------------------------------
// Redraw everything from the server's state
// ---------------------------------------------------------------------------

const OUTPUT_NAMES = { gaussian: "Gaussian", mixture: "mixture", point: "point" };

// Title and one-line description of the open tab, shown in its panel.
const OUTPUT_TITLES = {
  gaussian: ["Gaussian", "One peak with a learned width (default, simplest)"],
  mixture: ["Mixture", "Several peaks, each with a learned width"],
  point: ["Point", "One value without a width (baseline)"],
};

const OUTPUT_HELP = {
  gaussian:
    "For objects with one answer each. Each network predicts a mean and a learned width " +
    "(sigma_learned), trained with the Gaussian negative log-likelihood (NLL). Predictions report " +
    "sigma_model, sigma_learned, sigma_input and sigma_total.",
  mixture:
    "For objects that fit more than one answer, such as a redshift of 0.3 or 2.0. Each network predicts " +
    "several Gaussians per target, each with a weight, trained with the mixture NLL. The prediction is the " +
    "most probable peak, and every peak is listed with its probability.",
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
  if (output === "mixture") {
    return members === 1
      ? "One mixture network (sigma_model is 0 with a single member)."
      : `A committee of ${members} mixture networks. Their Gaussians are pooled, every member counting equally.`;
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
  renderDevice(current.device);
  $("workspace").textContent = current.workspace;
  if (!filledForms) {
    fillPreparationForm(s.preparation);
    const run = current.unfinished_training;
    fillTrainingForm((run && run.training_config) || s.training_config || {});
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
  $("catalogue-name").textContent = s.catalogue_name
    ? `Current: ${s.catalogue_name}`
    : s.missing_catalogue_name
      ? `This project was made with ${s.missing_catalogue_name}. Upload the same file to keep its split and trained model.`
      : "";
  drawTable("preview", current.preview);
  $("variable-choice").hidden = !s.columns.length;
  $("save-selection").hidden = !s.columns.length;
  if (!pickers.inputs) {
    pickers.inputs = new ColumnPicker("inputs");
    pickers.targets = new ColumnPicker("targets", { buttons: false });
  }
  pickers.inputs.sync(s.columns, s.inputs);
  pickers.targets.sync(s.columns, s.targets);
  $("picker-help").hidden = !s.columns.length;
  drawErrorColumns(s);

  // Check data
  $("check-results").hidden = !current.tables.quality;
  $("correlations-box").hidden = !current.tables.correlations;
  const filtered = (s.row_filters || []).length > 0;
  // A check made with other filters (or by an older version) is out of date.
  const checkedWith = s.quality_row_filters;
  const stale =
    !!current.tables.quality &&
    (checkedWith === null || checkedWith === undefined
      ? filtered
      : filterKey(checkedWith) !== filterKey(s.row_filters || []));
  $("quality-stale").hidden = !stale;
  $("quality-scope").textContent = stale
    ? "(out of date)"
    : filtered
      ? "(rows kept by the filters)"
      : "(whole catalogue)";
  $("analyse-scope").textContent = filtered
    ? "Scans the rows the filters keep for missing, non-numeric and infinite values, and works out correlations from a sample of up to 20,000 of them."
    : "Scans every row for missing, non-numeric and infinite values, and works out correlations from a sample of up to 20,000 rows.";
  drawQuality();
  drawTable("correlations", current.tables.correlations);
  syncFilters();

  // Split
  const prep = current.preparation;
  $("preparation-summary").innerHTML = prep ? preparationText(prep) : '<p class="muted">Not prepared yet.</p>';
  $("split-check-box").hidden = !prep;
  if (prep) drawSplitCheck(prep);
  drawStratifyChoices(s);

  // Network
  if (!filledForms) candidatesDirty = false;
  if (!candidatesDirty) candidateRows = rowsFromState();
  // Redrawn every time (the output node follows the output choice), unless
  // the user is typing in a candidate.
  if (!$("candidates").contains(document.activeElement)) drawCandidates();
  if (!$("search-rates").innerHTML) {
    checklist("search-rates", ["0.0001", "0.0003", "0.001", "0.003", "0.01"], ["0.0003", "0.001"], "rate");
  }
  $("network-diagram").textContent = networkText();
  document.querySelectorAll('input[name="output"]').forEach((r) => {
    r.checked = r.value === s.output_mode;
  });
  [$("output-name").textContent, $("output-tagline").textContent] = OUTPUT_TITLES[s.output_mode];
  $("output-help").textContent = OUTPUT_HELP[s.output_mode];
  showWhen(".gaussian-only", s.output_mode !== "point");
  showWhen(".mixture-only", s.output_mode === "mixture");
  showWhen(".beta-nll-field", s.output_mode === "gaussian");
  $("n-components").value = s.n_components;
  const g = s.safeguards;
  $("sigma-floor").value = g.sigma_floor;
  $("mse-warmup").value = g.mse_warmup_epochs;
  $("beta-nll").value = g.beta_nll;
  $("clip-norm").value = g.gradient_clip_norm;
  // Settings few people need stay out of the way, unless this project changed them.
  $("sigma-floor-box").hidden = g.sigma_floor === SAFEGUARD_DEFAULTS.sigma_floor;
  const changed = ["mse_warmup_epochs", "gradient_clip_norm", ...(s.output_mode === "gaussian" ? ["beta_nll"] : [])].some(
    (name) => g[name] !== SAFEGUARD_DEFAULTS[name],
  );
  $("safeguards-box").hidden = !changed;
  const lr = s.lr_scheduler;
  $("lr-enabled").checked = lr.enabled;
  $("lr-factor").value = lr.factor;
  $("lr-patience").value = lr.patience;
  $("lr-min").value = lr.min_lr;
  $("lr-in-search").checked = lr.use_in_search;

  const optimisation = current.tables.optimisation;
  $("comparison-results").hidden = !optimisation;
  drawTable("optimisation", optimisation, optimisation ? 0 : -1);
  const savedFiles = current.saved_candidate_results || 0;
  $("candidate-cache-note").textContent =
    "The top row won and is now the network above. Each result is also saved as one file in the " +
    `candidates folder of the workspace (${savedFiles} file${savedFiles === 1 ? "" : "s"} now): ` +
    '"saved" rows reused a result from an earlier comparison with the same data and settings, ' +
    '"trained" rows were trained this time.';

  // Train: when a candidate comparison (or a loaded project) brings a new learning
  // rate, put it in the Train form.
  const savedRate = (s.training_config || {}).learning_rate;
  if (filledForms && savedRate && savedRate !== lastSavedRate) $("learning-rate").value = savedRate;
  lastSavedRate = savedRate;
  updateMembersHelp();
  drawUnfinished();
  const notes = s.training_notes || [];
  $("training-notes").innerHTML = notes.map((n) => `<li>${n}</li>`).join("");
  $("training-results").hidden = !current.tables.history || (!!live.jobId && live.kind === "train");
  drawLossChart(current.tables.history);
  drawTable("history", current.tables.history);

  // Uncertainty (shared by Evaluate and Predict)
  const u = s.uncertainty;
  document.querySelectorAll('input[name="sigma-method"]').forEach((r) => {
    r.checked = r.value === u.sigma_input_method;
  });
  $("mc-draws").value = u.mc_draws;
  showMcDraws();
  $("sigma-input-decision").textContent = ((current.sigma_input_in_total || {}).reason || "") + ".";

  // Evaluate
  const evaluation = current.tables.evaluation;
  const details = isOpen($("evaluation-details"));
  const shortTable = evaluation && !details ? keepColumns(evaluation, EVALUATION_SUMMARY) : evaluation;
  drawTable("evaluation", shortTable, -1, 300, true);
  $("evaluation-details-toggle").hidden = !evaluation || keepColumns(evaluation, EVALUATION_SUMMARY).columns.length === evaluation.columns.length;
  $("coverage-help").hidden = !(
    current.tables.evaluation && current.tables.evaluation.columns.includes("coverage_68")
  );
  const isMixture = !!evaluation && evaluation.columns.includes("multi_peak_percent");
  $("coverage-help").innerHTML = coverageHelp(isMixture);
  drawDensityExamples(isMixture, s.density_examples || []);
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
  drawPrediction(s);
  $("prediction-files").innerHTML = current.predictions
    .map((name) => {
      const pdf = name.replace("predictions_", "pdf_");
      return (
        `<li><a href="/api/download/predictions/${name}">${name}</a>` +
        (current.pdf_files.includes(pdf)
          ? ` and its full PDFs: <a href="/api/download/predictions/${pdf}">${pdf}</a>` +
            ` (<a href="pdf-viewer.html?file=${encodeURIComponent(pdf)}" target="_blank" rel="noopener">view the graphs</a>)`
          : "") +
        "</li>"
      );
    })
    .join("");

  const others = current.other_predictions;
  $("other-predictions").hidden = !others;
  $("other-predictions").textContent =
    `${others} prediction file${others === 1 ? "" : "s"} made with other models ` +
    `${others === 1 ? "is" : "are"} not listed here. Nothing was deleted: look in the predictions folder of the workspace.`;

  // Save
  $("download-model").hidden = !current.has_model;

  // Re-enable buttons, then let the wizard disable what is not ready.
  document.querySelectorAll("#wizard button, .top-actions button").forEach((b) => {
    b.disabled = false;
  });
  for (const id of ["lr-factor", "lr-patience", "lr-min"]) $(id).disabled = !lr.enabled;
  updateSplitPercent();
  // The loop above re-enabled every button; the picker's depend on its state.
  for (const picker of Object.values(pickers)) picker.updateTools(picker.visible());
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
  stratifyChoice = config.stratify_column || "";
}

// ---------------------------------------------------------------------------
// Check data step: data report and row filters
// ---------------------------------------------------------------------------

// The quality table: n_missing | n_bad | n_good | % good | min | max, plus
// each cause and the mean and spread of the good values with "Show details".
// Each variable has a funnel that opens its row filter. Reports saved before
// 5.9.0 have no bad/good columns; they are worked out from finite then.
function drawQuality() {
  const table = current.tables.quality;
  if (!table) {
    $("quality").innerHTML = "";
    closeFilterPop();
    return;
  }
  const details = isOpen($("quality-details"));
  const at = (row, name) => {
    const i = table.columns.indexOf(name);
    return i >= 0 ? row[i] : undefined;
  };
  const columns = ["variable", "n<sub>missing</sub>", "n<sub>bad</sub>", "n<sub>good</sub>", "% good", "minimum", "maximum"];
  if (details) columns.push("non-numeric", "infinite", "mean", "spread");
  const rows = table.rows.map((row) => {
    const total = at(row, "rows");
    const good = at(row, "good") ?? at(row, "finite");
    const bad = at(row, "bad") ?? total - good;
    const percent = at(row, "percent_good") ?? (total ? (100 * good) / total : null);
    const out = [
      funnelCell(at(row, "variable")),
      at(row, "missing"),
      bad,
      good,
      percent === null ? null : Number(percent.toFixed(2)),
      at(row, "minimum"),
      at(row, "maximum"),
    ];
    if (details) out.push(at(row, "non_numeric"), at(row, "non_finite"), at(row, "mean"), at(row, "std"));
    return out;
  });
  drawTable("quality", { columns, rows });
  // Keep an open filter box next to its (redrawn) funnel.
  if (popColumn !== null) {
    popAnchor = funnelButton(popColumn);
    if (popAnchor) placeFilterPop();
    else closeFilterPop();
  }
}

// The variable cell: its name and a funnel button (blue and filled when the
// variable has an active filter).
function funnelCell(name) {
  const active = filterFor(name);
  const what = active ? `Change the filter on ${name} (${rangeText(active)})` : `Filter rows by ${name}`;
  return (
    `<span class="var-cell"><span>${esc(name)}</span>` +
    `<button type="button" class="funnel${active ? " on" : ""}" data-filter="${esc(name)}"` +
    ` aria-label="${esc(what)}" aria-haspopup="dialog" title="${esc(what)}">${FILTER_ICONS.funnel}</button></span>`
  );
}

function funnelButton(column) {
  return [...$("quality").querySelectorAll("button.funnel")].find((b) => b.dataset.filter === column) || null;
}

// Row filters, set from the data quality table. A funnel opens a small
// min/max box with a live count; the active filters show as chips above the
// table. Each change is saved at once and the check runs again on the kept
// rows. The catalogue file is never changed.
const FILTER_ICONS = {
  funnel: PICKER_ICON('<path d="M3.5 5h17l-6.5 7.6V19l-4 1.6v-8z"/>'),
  close: PICKER_ICON('<path d="m7 7 10 10M17 7 7 17"/>'),
};
let filterCounts = null; // rows kept by the saved filters
let filterCountsKey = null;
let popColumn = null; // the column whose box is open
let popAnchor = null;
let previewTimer = null;
let previewNumber = 0;

function savedFilters() {
  return current.state.row_filters || [];
}

function filterFor(column) {
  return savedFilters().find((f) => f.column === column) || null;
}

function filterKey(filters) {
  return JSON.stringify(
    filters.filter((f) => f.column && (f.min !== null || f.max !== null)).map((f) => [f.column, f.min, f.max]),
  );
}

function rangeText(f) {
  const has = (v) => v !== null && v !== undefined;
  if (has(f.min) && has(f.max)) return `${f.min} – ${f.max}`;
  if (has(f.min)) return `≥ ${f.min}`;
  return `≤ ${f.max}`;
}

function rowsText(n) {
  return `${n.toLocaleString()} row${n === 1 ? "" : "s"}`;
}

// Called on every render: redraw the chips, and fetch the kept-row count
// when the saved filters change.
function syncFilters() {
  drawFilterBar();
  const key = JSON.stringify([savedFilters(), current.state.catalogue_sha256]);
  if (key === filterCountsKey || !current.has_catalogue) return;
  filterCountsKey = key;
  filterCounts = null;
  api("POST", "/api/filters/preview", { filters: savedFilters() })
    .then((counts) => {
      if (filterCountsKey !== key) return;
      filterCounts = counts;
      drawFilterBar();
    })
    .catch(() => {});
}

function drawFilterBar() {
  const bar = $("active-filters");
  const filters = savedFilters();
  bar.hidden = !current.has_catalogue;
  const where = current.tables.quality
    ? "Click the funnel next to a column in the table to keep only a range of its values."
    : "After the check, click the funnel next to a column to keep only a range of its values.";
  if (!filters.length) {
    bar.className = "filter-bar empty";
    bar.innerHTML = `${FILTER_ICONS.funnel}<span class="muted">No row filters: every row is used. ${where}</span>`;
  } else {
    const chips = filters
      .map(
        (f) =>
          `<span class="chip"><button type="button" class="chip-edit" data-edit="${esc(f.column)}" title="Change this filter">` +
          `<strong>${esc(f.column)}</strong> ${esc(rangeText(f))}</button>` +
          `<button type="button" class="chip-remove" data-remove="${esc(f.column)}" aria-label="Remove the filter on ${esc(f.column)}" title="Remove this filter">${FILTER_ICONS.close}</button></span>`,
      )
      .join("");
    const counts = filterCounts;
    const kept = counts
      ? `<span class="filter-count"><strong>${counts.kept_rows.toLocaleString()}</strong> of ${counts.total_rows.toLocaleString()} rows kept` +
        ` <span class="muted">(${(counts.total_rows - counts.kept_rows).toLocaleString()} removed)</span></span>`
      : '<span class="filter-count muted">Counting rows…</span>';
    const clearAll = filters.length > 1 ? '<button type="button" class="link-button" data-remove-all>Remove all</button>' : "";
    bar.className = "filter-bar";
    bar.innerHTML = `<span class="filter-label">${FILTER_ICONS.funnel}Row filters</span>${chips}${clearAll}${kept}`;
  }
  $("export-catalogue").title = filters.length
    ? "Download a CSV file with only the rows the filters keep (the original file is not changed)"
    : "No row filters: this downloads the whole catalogue as a CSV file";
}

// -- the min/max box ---------------------------------------------------------

function qualityRange(column) {
  const table = current.tables.quality;
  if (!table) return null;
  const row = table.rows.find((r) => r[table.columns.indexOf("variable")] === column);
  if (!row) return null;
  const at = (name) => row[table.columns.indexOf(name)];
  const min = at("minimum");
  const max = at("maximum");
  return min === null || min === undefined ? null : { min, max };
}

function openFilterPop(column, anchor) {
  if (busy) return;
  const pop = $("filter-pop");
  if (pop.parentElement !== document.body) document.body.appendChild(pop);
  popColumn = column;
  popAnchor = anchor;
  const saved = filterFor(column) || {};
  const range = qualityRange(column);
  const value = (v) => (v === null || v === undefined ? "" : esc(v));
  pop.innerHTML =
    `<div class="pop-head"><h4 id="filter-pop-title">${FILTER_ICONS.funnel}Filter rows by <strong>${esc(column)}</strong></h4>` +
    `<button type="button" class="pop-close" data-pop="close" aria-label="Close">${FILTER_ICONS.close}</button></div>` +
    (range
      ? `<p class="pop-range">Good values now run from <strong>${formatCell(range.min)}</strong> to <strong>${formatCell(range.max)}</strong>.</p>`
      : "") +
    `<div class="pop-fields">` +
    `<label>Minimum<input type="number" step="any" id="pop-min" value="${value(saved.min)}" placeholder="no limit"></label>` +
    `<label>Maximum<input type="number" step="any" id="pop-max" value="${value(saved.max)}" placeholder="no limit"></label></div>` +
    `<p class="pop-note">Both limits are kept; leave one empty for no limit. Rows whose ${esc(column)} is missing or bad are removed too.</p>` +
    `<p class="pop-count" id="pop-count" aria-live="polite"></p>` +
    `<div class="pop-actions">` +
    (saved.column ? `<button type="button" class="danger small" data-pop="remove">Remove filter</button>` : "") +
    `<span class="grow"></span><button type="button" class="secondary small" data-pop="close">Cancel</button>` +
    `<button type="button" class="small" data-pop="apply" id="pop-apply">Apply</button></div>`;
  pop.hidden = false;
  document.querySelectorAll("button.funnel.open").forEach((b) => b.classList.remove("open"));
  anchor.classList.add("open");
  anchor.setAttribute("aria-expanded", "true");
  placeFilterPop();
  $("pop-min").focus();
  previewPop();
}

function placeFilterPop() {
  const pop = $("filter-pop");
  if (pop.hidden || !popAnchor) return;
  const box = popAnchor.getBoundingClientRect();
  const width = pop.offsetWidth;
  const left = Math.max(8, Math.min(box.left, document.documentElement.clientWidth - width - 8));
  pop.style.left = `${left + window.scrollX}px`;
  pop.style.top = `${box.bottom + window.scrollY + 6}px`;
}

function closeFilterPop(returnFocus = false) {
  const pop = $("filter-pop");
  if (!pop || pop.hidden) {
    popColumn = null;
    return;
  }
  pop.hidden = true;
  clearTimeout(previewTimer);
  previewNumber += 1;
  if (popAnchor) {
    popAnchor.classList.remove("open");
    popAnchor.setAttribute("aria-expanded", "false");
    if (returnFocus) popAnchor.focus();
  }
  popColumn = null;
  popAnchor = null;
}

// The filters if the box were applied: the other filters plus this one.
function popFilters() {
  const number = (id) => {
    const text = $(id).value.trim();
    return text === "" || !Number.isFinite(Number(text)) ? null : Number(text);
  };
  const others = savedFilters().filter((f) => f.column !== popColumn);
  const min = number("pop-min");
  const max = number("pop-max");
  const mine = min === null && max === null ? null : { column: popColumn, min, max };
  return { filters: mine ? [...others, mine] : others, mine };
}

function popProblem() {
  const { mine } = popFilters();
  if (mine && mine.min !== null && mine.max !== null && mine.min > mine.max) return "The minimum is above the maximum.";
  return "";
}

async function previewPop() {
  const number = ++previewNumber;
  const out = $("pop-count");
  const problem = popProblem();
  $("pop-apply").disabled = !!problem;
  if (problem) {
    out.innerHTML = `<span class="bad-text">${problem}</span>`;
    return;
  }
  const { filters, mine } = popFilters();
  out.innerHTML = '<span class="muted">Counting…</span>';
  try {
    const counts = await api("POST", "/api/filters/preview", { filters });
    if (number !== previewNumber) return; // a newer request is on its way
    const removed = mine ? counts.removed[counts.removed.length - 1] : 0;
    const kept = `${counts.kept_rows.toLocaleString()} of ${counts.total_rows.toLocaleString()} rows kept`;
    if (counts.kept_rows === 0) {
      out.innerHTML = '<span class="bad-text">This would remove every row. Widen the range.</span>';
      $("pop-apply").disabled = true;
    } else {
      out.innerHTML = mine
        ? `This filter removes <strong>${rowsText(removed)}</strong> · ${kept}`
        : `<span class="muted">No limits: this column keeps every row · ${kept}</span>`;
    }
  } catch (error) {
    if (number !== previewNumber) return;
    out.innerHTML = `<span class="bad-text">${esc(error.message)}</span>`;
  }
}

// Save the filters and, when a check was made, check the kept rows again.
function applyFilters(filters) {
  if (filterKey(filters) === filterKey(savedFilters())) {
    closeFilterPop(true);
    return;
  }
  if (current.preparation || current.has_model) {
    const ok = confirm(
      "Changing the row filters changes which rows are used, so the data split" +
        (current.has_model ? " and the trained model are" : " is") +
        " cleared and must be made again. Continue?",
    );
    if (!ok) return;
  }
  closeFilterPop();
  const recheck = !!current.tables.quality;
  act(async () => {
    const result = await api("POST", "/api/filters", { filters });
    const removed = result.total_rows - result.kept_rows;
    const message = result.removed.length
      ? `Row filters saved: ${result.kept_rows.toLocaleString()} of ${result.total_rows.toLocaleString()} rows kept (${removed.toLocaleString()} removed).`
      : "No row filters: every row is used.";
    if (!recheck) return { message };
    await refresh(); // show the new chips while the check runs
    notify(`${message} Checking the kept rows again…`);
    return api("POST", "/api/analyse", { rows_per_batch: Number($("analyse-rows").value) });
  });
}

// ---------------------------------------------------------------------------
// Split step: test share, stratified split and the split check table
// ---------------------------------------------------------------------------

let stratifyChoice = "";

// The rows of one dealing block, as the server works it out
// (data_preparation.dealing_pattern): e.g. 70/15/15 -> 14/3/3 of 20.
function dealingBlock(shares) {
  for (let n = 1; n <= 100; n++) {
    const exact = shares.map((p) => p * n);
    const counts = exact.map(Math.round);
    if (
      counts.reduce((a, b) => a + b, 0) === n &&
      exact.every((e, i) => Math.abs(e - counts[i]) <= 0.05) &&
      shares.every((p, i) => p <= 0 || counts[i] > 0)
    ) {
      return counts;
    }
  }
  return shares.map((p) => Math.round(p * 100));
}

// The seed sits under Advanced settings, so say there when it is not the usual one.
const DEFAULT_SEED = "42";
function updateSeedNote() {
  const seed = $("seed").value;
  $("seed-note").hidden = seed === DEFAULT_SEED;
  $("seed-note").textContent = seed === "" ? "no random seed" : `random seed ${seed}`;
}

function updateSplitPercent() {
  updateSeedNote();
  const train = Number($("train-percent").value) || 0;
  const validation = Number($("validation-percent").value) || 0;
  const test = 100 - train - validation;
  const over = test < 0;
  $("test-percent").textContent = String(test);
  $("test-percent").classList.toggle("over", over);
  $("split-percent-hint").innerHTML = over
    ? `<span class="bad-text">&#9888; Training and validation add up to ${train + validation}%, more than 100%. Lower one of them.</span>`
    : test === 0
      ? "There are no test rows: Evaluate needs some. Keep some validation rows too: early stopping and the scheduler need them."
      : "Keep some validation rows: early stopping and the scheduler need them.";
  if (!busy) $("prepare").disabled = over;
  const column = $("stratify-column").value;
  if (column && !over) {
    const counts = dealingBlock([train / 100, validation / 100, test / 100]);
    const size = counts.reduce((a, b) => a + b, 0);
    $("stratify-hint").textContent =
      `Sorted by ${column}, then dealt in blocks of ${size} rows: ${counts[0]} training, ${counts[1]} validation, ${counts[2]} test. ` +
      `Rows where ${column} is missing or bad are skipped.`;
  } else {
    $("stratify-hint").textContent = column ? "" : "The usable rows are shuffled (with the random seed under Advanced settings) and cut at exactly these percentages.";
  }
}

function drawStratifyChoices(s) {
  const select = $("stratify-column");
  if (select === document.activeElement) return;
  const wanted = stratifyChoice;
  select.innerHTML =
    '<option value="">None: random split</option>' +
    s.columns.map((c) => `<option value="${esc(c)}"${c === wanted ? " selected" : ""}>${esc(c)}</option>`).join("");
  select.value = s.columns.includes(wanted) ? wanted : "";
}

function preparationText(prep) {
  const filtered =
    prep.kept_rows !== null && prep.kept_rows !== undefined
      ? ` The row filters kept ${prep.kept_rows.toLocaleString()} of ${prep.total_rows.toLocaleString()} rows.`
      : "";
  const method =
    prep.split_method === "stratified"
      ? ` Stratified by <strong>${esc(prep.stratify_column)}</strong> (sorted dealing).`
      : prep.split_method === "exact"
        ? " Random split."
        : " Random split made by an earlier version (row by row, so the counts are only close to the percentages).";
  return (
    `<p>${prep.usable_rows.toLocaleString()} usable rows, ${prep.dropped_rows.toLocaleString()} skipped.${filtered}` +
    ` Training ${prep.rows_by_split.train.toLocaleString()}, validation ${prep.rows_by_split.validation.toLocaleString()},` +
    ` test ${prep.rows_by_split.test.toLocaleString()}.${method}</p>`
  );
}

// One table: mean per split, training spread and the largest gap between the
// split means in training standard deviations. The stratify column is pinned
// to the top and highlighted. Splits made before 5.9.0 only have the scaling.
function drawSplitCheck(prep) {
  const rows = (prep.split_check || []).slice();
  if (!rows.length) {
    drawTable("split-check", prep.scaling);
    return;
  }
  const isStrat = (r) => /stratify/.test(r.role);
  rows.sort((a, b) => Number(isStrat(b)) - Number(isStrat(a)));
  const mark = (gap) => {
    if (gap === null || gap === undefined) return '<td class="muted">&ndash;</td>';
    const text = Number(gap.toPrecision(3));
    if (gap < 0.05) return `<td class="good-text">${text} &#10003;</td>`;
    if (gap <= 0.1) return `<td class="warn-text">${text} look</td>`;
    return `<td class="bad-text">${text} &#9888;</td>`;
  };
  const cell = (v) => `<td>${v === null || v === undefined ? "&ndash;" : formatCell(v)}</td>`;
  const body = rows
    .map(
      (r) =>
        `<tr class="${isStrat(r) ? "highlight" : ""}"><td>${esc(r.variable)}</td><td class="left">${esc(r.role)}</td>` +
        cell(r.mean_train) + cell(r.mean_validation) + cell(r.mean_test) + cell(r.training_scale) +
        mark(r.max_gap_sigma) + "</tr>",
    )
    .join("");
  $("split-check").innerHTML =
    '<table class="split-check"><thead>' +
    '<tr><th rowspan="2">variable</th><th rowspan="2" class="left">role</th><th colspan="3" class="group">Mean</th>' +
    '<th class="group">Spread</th><th class="group">Split check</th></tr>' +
    "<tr><th>Training &#9733;</th><th>Validation</th><th>Test</th><th>Training &#9733;</th><th>max gap (&sigma;)</th></tr>" +
    `</thead><tbody>${body}</tbody></table>`;
}

// 0.00000001 instead of 1e-8.
function decimalText(value) {
  const [digits, power] = String(value).split("e-");
  return power ? value.toFixed(Number(power) + (digits.split(".")[1] || "").length) : digits;
}

// The Train form starts from the last training run, or the server's defaults.
// After only a candidate comparison, members and epochs use the defaults: the
// search's single short-trained network is not a Train setting (only Train
// saves early_stopping_patience).
function fillTrainingForm(config) {
  const d = current.training_defaults;
  const fromSearch = !!config.optimisation && !("early_stopping_patience" in config);
  const run = fromSearch ? {} : config;
  $("members").value = run.committee_size || d.members;
  // Runs of older versions: their defaults were not a choice of the user.
  const older = !run.defaults_version;
  $("epochs").value = (older && run.additional_epochs === 2000 ? null : run.additional_epochs) || d.epochs;
  $("learning-rate").value = config.learning_rate || d.learning_rate;
  $("early-stopping").value =
    config.early_stopping_patience === undefined || config.early_stopping_patience === null
      ? d.early_stopping_patience
      : config.early_stopping_patience;
  $("min-improvement").value = decimalText(
    (older && run.early_stopping_min_improvement === 0.0001 ? null : run.early_stopping_min_improvement) ??
      d.early_stopping_min_improvement,
  );
}

// ---------------------------------------------------------------------------
// Network step: one or more candidate networks
// ---------------------------------------------------------------------------
// Each candidate is its hidden-layer sizes ("10,10") plus, per layer, an
// activation (tanh by default).
// The rows live here while the user edits them; otherwise they are redrawn
// from the server (state.network_candidates, or the current network).

const DEFAULT_ACTIVATION = "tanh";
let candidateRows = [];
let candidatesDirty = false;

function rowsFromState() {
  const s = current.state;
  if (Array.isArray(s.network_candidates) && s.network_candidates.length) {
    return s.network_candidates.map((c) => ({
      layers: (c.hidden_layers || []).join(","),
      acts: (c.activations || []).map((a) => (current.activations.includes(a) ? a : DEFAULT_ACTIVATION)),
    }));
  }
  const acts = s.hidden_layers.map((_, i) => (s.hidden_activations || [])[i] || DEFAULT_ACTIVATION);
  return [{ layers: s.hidden_layers.join(","), acts }];
}

// "10, 10" -> [10, 10]; null when not 1-10 sizes of 1-4096 neurons.
function parseLayers(text) {
  const parts = String(text).split(/[\s,;:]+/).filter(Boolean);
  if (!parts.length || parts.length > 10) return null;
  const sizes = parts.map(Number);
  return sizes.every((n) => Number.isInteger(n) && n >= 1 && n <= 4096) ? sizes : null;
}

function attribute(text) {
  return String(text).replace(/[&"<>]/g, (c) => ({ "&": "&amp;", '"': "&quot;", "<": "&lt;", ">": "&gt;" })[c]);
}

// A candidate drawn as a network, left to right: the inputs (read only), a
// green arrow carrying each hidden layer's activation (pick it there), one
// pill per hidden layer holding its neuron count (type to change it; × removes
// the layer), a grey linear arrow, a "+" pill that adds a layer, and the
// outputs (read only).
function candidateDiagram(r) {
  const row = candidateRows[r];
  const sizes = parseLayers(row.layers);
  if (!sizes) {
    return '<p class="muted">Each hidden layer needs a whole number of neurons (1-4096), with 1-10 layers.</p>';
  }
  const s = current.state;
  const inputs = s.inputs || [];
  const targets = s.targets || [];
  const gaussian = s.output_mode === "gaussian";
  const mixture = s.output_mode === "mixture";
  let html =
    `<div class="net-cell"><div class="net-pill net-io" title="Inputs: ${attribute(inputs.join(", ") || "none chosen yet")}">` +
    `<small>input</small><strong>${inputs.length}</strong></div><span class="net-caption net-fixed-tag">read only</span></div>`;
  sizes.forEach((n, i) => {
    const chosen = row.acts[i] || DEFAULT_ACTIVATION;
    const options = current.activations
      .map((a) => `<option ${a === chosen ? "selected" : ""}>${a}</option>`)
      .join("");
    html +=
      `<div class="net-link"><div class="net-arrow" title="Activation of hidden layer ${i + 1}">` +
      `<select data-row="${r}" data-layer="${i}" aria-label="Candidate ${r + 1}, hidden layer ${i + 1} activation">${options}</select></div>` +
      `<div class="net-cell"><div class="net-pill" title="Hidden layer ${i + 1}: number of neurons">` +
      `<input type="number" class="node-size" data-row="${r}" data-layer="${i}" min="1" max="4096" value="${n}" aria-label="Candidate ${r + 1}, hidden layer ${i + 1} neurons">` +
      (sizes.length > 1
        ? `<button type="button" class="node-remove" data-row="${r}" data-layer="${i}" title="Remove this layer" aria-label="Remove hidden layer ${i + 1} from candidate ${r + 1}">×</button>`
        : "") +
      `</div><span class="net-caption">hidden ${i + 1}</span></div></div>`;
  });
  // Each target by name, followed by its output symbols in maths notation
  // (MathML, drawn by the browser itself): μ, σ for Gaussian, w, μ, σ per Gaussian for mixture, ŷ for point.
  const symbols = mixture
    ? `<math><mi>w</mi><mo>,</mo><mspace width="0.3em"></mspace><mi>μ</mi><mo>,</mo><mspace width="0.3em"></mspace><mi>σ</mi></math> × ${s.n_components}`
    : gaussian
    ? '<math><mi>μ</mi><mo>,</mo><mspace width="0.3em"></mspace><mi>σ</mi></math>'
    : '<math><mover accent="true"><mi>y</mi><mo>^</mo></mover></math>';
  const outputs = targets.length
    ? `<span class="net-target">${targets.length === 1 ? "target" : `${targets.length} targets`}: ${symbols}${
        targets.length === 1 ? "" : " each"
      }</span>`
    : "choose targets first";
  html +=
    (sizes.length < 10
      ? `<div class="net-cell"><button type="button" class="net-pill net-add node-insert" data-row="${r}" data-pos="${sizes.length}" title="Add a hidden layer" aria-label="Add a hidden layer to candidate ${r + 1}">+</button><span class="net-caption"></span></div>`
      : "") +
    `<div class="net-link"><div class="net-arrow net-fixed" title="The output layer is linear: no activation"><span>linear</span></div>` +
    `<div class="net-cell"><div class="net-pill net-io net-out" title="${
      mixture
        ? `Mixture output: ${s.n_components} Gaussians per target, each with a weight (w), a mean (μ) and a width (σ)`
        : gaussian
        ? "Gaussian output: a mean (μ) and a width (σ) per target; σ is kept positive by softplus plus the minimum sigma"
        : "Point output: one value per target"
    }. Targets: ${attribute(targets.join(", ") || "none chosen yet")}"><small>output (${OUTPUT_NAMES[s.output_mode]})</small>${outputs}</div><span class="net-caption net-fixed-tag">read only</span></div></div>`;
  return html;
}

function drawCandidates() {
  const several = candidateRows.length > 1;
  $("candidates").innerHTML = candidateRows
    .map(
      (row, r) =>
        `<div class="candidate-row">` +
        `<div class="candidate-head">` +
        (several ? `<strong>Candidate ${r + 1}</strong>` : "") +
        (several ? `<button type="button" class="remove-candidate danger" data-row="${r}">Remove candidate</button>` : "") +
        `</div>` +
        `<div class="net-diagram" id="candidate-diagram-${r}" tabindex="0" role="group" aria-label="Candidate ${r + 1} network diagram (scrolls sideways)">${candidateDiagram(r)}</div>` +
        `</div>`,
    )
    .join("");
}

function redrawCandidate(r) {
  $(`candidate-diagram-${r}`).innerHTML = candidateDiagram(r);
}

// The candidates as /api/optimise takes them (one activation per layer),
// or null while a row's layers are not valid.
function candidatePlan() {
  const plan = [];
  for (const row of candidateRows) {
    const sizes = parseLayers(row.layers);
    if (!sizes) return null;
    plan.push({
      hidden_layers: sizes,
      activations: sizes.map((_, i) => [row.acts[i] || DEFAULT_ACTIVATION]),
    });
  }
  return plan;
}

// The rows as typed, kept by the server for redrawing them.
function typedCandidates() {
  return candidateRows.map((row) => {
    const sizes = parseLayers(row.layers) || [];
    return { hidden_layers: sizes, activations: sizes.map((_, i) => row.acts[i] || DEFAULT_ACTIVATION) };
  });
}

// One candidate is used as it is, unless several learning rates are to be
// compared (Advanced settings).
function needsComparison() {
  return candidateRows.length > 1 || searchRates().length > 1;
}

// How many networks the comparison trains or reuses (duplicates count once).
function plannedCount(plan) {
  const seen = new Set();
  const rates = searchRates();
  for (const candidate of plan) {
    let combos = [[]];
    for (const options of candidate.activations) {
      combos = combos.flatMap((start) => options.map((a) => [...start, a]));
    }
    for (const combo of combos) {
      for (const rate of rates) seen.add(JSON.stringify([candidate.hidden_layers, combo, rate]));
    }
  }
  return seen.size;
}

// Error columns: a matching table, one row per input: Input | Error column |
// Status. Every input is matched automatically from the names (best match
// first), shown as "Suggested" (lightbulb, amber) until the user accepts it
// or picks a column ("Confirmed", green); "None" means no error column.
// Matching is forgiving: short parts such as a band letter (the "g" of
// mag_g) must be a whole part of the column name; longer parts may appear
// inside a part ("mag" in magerr_g); names that look like errors (err, sig,
// unc) rank higher. magerr_g, mag_g_err, err_g and g_err all match "mag_g".

function nameParts(text) {
  return String(text)
    .replace(/([a-z])([A-Z])/g, "$1_$2")
    .toLowerCase()
    .split(/[^a-z0-9]+/)
    .filter(Boolean);
}

function errorMatchScore(column, query) {
  const wanted = nameParts(query);
  if (!wanted.length) return 0;
  const parts = nameParts(column);
  const joined = parts.join("_");
  let score = 0;
  for (const word of wanted) {
    if (word.length < 3) {
      if (!parts.includes(word)) return null; // the band must match
      score += 1;
    } else if (parts.includes(word)) score += 2;
    else if (joined.includes(word)) score += 1.5;
  }
  // Names that look like an error ("err", "sigma", "unc", or a lone "e")
  // rank higher, but only among columns that match the name.
  if (score > 0 && parts.some((part) => /err|sig|unc/.test(part) || part === "e")) score += 1;
  return score > 0 ? score : null;
}

// The best match for an input: the highest-scoring column (first in file
// order on a tie), or null when no column matches its name.
function errorSuggestion(candidates, input) {
  let best = null;
  candidates.forEach((c, i) => {
    const score = errorMatchScore(c, input);
    if (score !== null && (!best || score > best.score)) best = { c, i, score };
  });
  return best ? best.c : null;
}

function errorCandidates(s) {
  return s.columns.filter((c) => !s.inputs.includes(c) && !s.targets.includes(c));
}

// The columns for an input's list: with nothing typed, the ones matching the
// input's name first (best first), then the rest in file order; with text
// typed, only the columns matching it.
function errorChoices(s, input, query) {
  const candidates = errorCandidates(s);
  const text = (query || "").trim();
  const scored = candidates.map((c, i) => ({ c, i, score: errorMatchScore(c, text || input) }));
  const hits = scored.filter((x) => x.score !== null).sort((a, b) => b.score - a.score || a.i - b.i);
  const rest = text ? [] : scored.filter((x) => x.score === null);
  return { list: [...hits, ...rest].map((x) => x.c), suggested: errorSuggestion(candidates, input) };
}

// "suggested" | "confirmed" | "none" for each input. Choices saved before
// 5.9.0 have no status: a saved column then counts as confirmed.
function errorState(s, input) {
  const column = s.error_columns[input] || "";
  const status = (s.error_status || {})[input];
  if (!column) return { column, status: "none", matched: !!status };
  return { column, status: status === "suggested" ? "suggested" : "confirmed", matched: true };
}

const ERROR_ICONS = {
  bulb: PICKER_ICON('<path d="M9 18h6M10 21h4M12 3a6 6 0 0 0-3.6 10.8c.6.5 1.1 1.3 1.1 2.2h5c0-.9.5-1.7 1.1-2.2A6 6 0 0 0 12 3z"/>'),
  check: PICKER_ICON('<path d="m5 12.5 4.5 4.5L19 7.5"/>'),
  warn: PICKER_ICON('<path d="M12 4 2.8 19.5h18.4z"/><path d="M12 10v4.5M12 17.2v.1"/>'),
  chevron: PICKER_ICON('<path d="m7 10 5 5 5-5"/>'),
};

function errorStatusCell(input, status) {
  if (status === "suggested") {
    return (
      `<button type="button" class="match-status suggested" data-accept="${esc(input)}"` +
      ` title="Matched automatically from the names. Click to accept it." aria-label="Suggested for ${esc(input)}: accept">` +
      `${ERROR_ICONS.bulb}Suggested<span class="status-action">Accept</span></button>`
    );
  }
  if (status === "confirmed") {
    return `<span class="match-status confirmed" title="Chosen or accepted by you">${ERROR_ICONS.check}Confirmed</span>`;
  }
  return `<span class="match-status none" title="No error column: this input is treated as exact">${ERROR_ICONS.warn}None</span>`;
}

function drawErrorColumns(s) {
  const box = $("error-columns");
  if (!s.inputs.length) {
    box.innerHTML = '<p class="muted">Choose the inputs above first.</p>';
    return;
  }
  const states = s.inputs.map((input) => ({ input, ...errorState(s, input) }));
  const count = (status) => states.filter((x) => x.status === status).length;
  const suggestedCount = count("suggested");
  const rows = states
    .map(
      ({ input, column, status }) =>
        `<tr class="match-${status}"><th scope="row">${esc(input)}</th>` +
        `<td><button type="button" class="combo${column ? "" : " empty"}" data-combo="${esc(input)}" aria-haspopup="listbox"` +
        ` aria-label="Error column for ${esc(input)}: ${esc(column || "not provided")}">` +
        `<span class="combo-value">${column ? esc(column) : "Not provided"}</span>${ERROR_ICONS.chevron}</button></td>` +
        `<td>${errorStatusCell(input, status)}</td></tr>`,
    )
    .join("");
  box.innerHTML =
    `<div class="picker-tools match-tools">` +
    `<button type="button" class="tool" data-errors="auto" title="Match every input to its best error column">${ERROR_ICONS.bulb}<span>Auto-match all</span></button>` +
    (suggestedCount
      ? `<button type="button" class="tool accept-tool" data-errors="accept" title="Accept every suggestion">${ERROR_ICONS.check}<span>Accept all suggestions</span></button>`
      : "") +
    `<button type="button" class="tool clear-tool" data-errors="clear" title="Set every input to Not provided">${PICKER_ICONS.clear}<span>Clear all</span></button>` +
    `<span class="match-summary">${count("confirmed")} confirmed · ${suggestedCount} suggested · ${count("none")} none</span></div>` +
    `<div class="table-wrap"><table class="match-table"><thead><tr><th scope="col">Input</th><th scope="col">Error column (1&sigma;)</th>` +
    `<th scope="col">Status</th></tr></thead><tbody>${rows}</tbody></table></div>`;
  autoMatchNew(s);
}

// Save the error columns and their status together.
function saveErrors(mapping, status, message) {
  closeErrorPop();
  act(async () => {
    await api("POST", "/api/settings", { error_columns: mapping, error_status: status });
    return message ? { message } : undefined;
  });
}

// On load, inputs never matched before (no column, no status) get their best
// match as a suggestion. Choices already saved are kept.
let autoMatchKey = null;
function autoMatchNew(s) {
  if (busy) return;
  const candidates = errorCandidates(s);
  const fresh = s.inputs.filter((input) => !errorState(s, input).matched);
  const found = fresh.map((input) => [input, errorSuggestion(candidates, input)]).filter(([, c]) => c);
  const key = JSON.stringify([s.columns, s.inputs, s.targets, s.error_columns, s.error_status]);
  if (!found.length || key === autoMatchKey) return;
  autoMatchKey = key;
  const mapping = { ...s.error_columns };
  const status = { ...(s.error_status || {}) };
  for (const [input, column] of found) {
    mapping[input] = column;
    status[input] = "suggested";
  }
  saveErrors(mapping, status, `Matched ${found.length} error column${found.length === 1 ? "" : "s"} automatically: check the suggestions.`);
}

// -- the searchable list of one input's error column --------------------------

let comboInput = null;
let comboAnchor = null;
let comboActive = 0;

function openErrorPop(input, anchor) {
  if (busy) return;
  const pop = $("error-pop");
  if (pop.parentElement !== document.body) document.body.appendChild(pop);
  comboInput = input;
  comboAnchor = anchor;
  pop.innerHTML =
    `<div class="picker-search">${PICKER_ICONS.search}<input type="search" class="search" id="error-pop-search"` +
    ` placeholder="Search columns…" aria-label="Search the error column for ${esc(input)}" aria-controls="error-pop-list"></div>` +
    `<ul class="combo-list" id="error-pop-list" role="listbox" aria-label="Error column for ${esc(input)}"></ul>`;
  pop.hidden = false;
  anchor.setAttribute("aria-expanded", "true");
  drawErrorList();
  placeErrorPop();
  $("error-pop-search").focus({ preventScroll: true });
}

function drawErrorList() {
  const s = current.state;
  const query = $("error-pop-search").value;
  const { list, suggested } = errorChoices(s, comboInput, query);
  const chosen = s.error_columns[comboInput] || "";
  const items = query.trim() ? list : ["", ...list];
  comboActive = Math.max(0, items.indexOf(chosen));
  $("error-pop-list").innerHTML = items.length
    ? items
        .map(
          (c, i) =>
            `<li role="option" id="error-opt-${i}" data-value="${esc(c)}" aria-selected="${c === chosen}"` +
            ` class="${c === chosen ? "chosen" : ""}${c ? "" : " none-option"}">` +
            `<span>${c ? esc(c) : "Not provided"}</span>` +
            (c && c === suggested ? `<span class="best-tag">${ERROR_ICONS.bulb}best match</span>` : "") +
            (c === chosen ? ERROR_ICONS.check : "") +
            `</li>`,
        )
        .join("")
    : '<li class="combo-empty">No column matches. Change or clear the search.</li>';
  markErrorOption();
}

function markErrorOption() {
  const options = [...$("error-pop-list").querySelectorAll("li[role=option]")];
  options.forEach((li, i) => li.classList.toggle("active", i === comboActive));
  const active = options[comboActive];
  $("error-pop-search").setAttribute("aria-activedescendant", active ? active.id : "");
  // Scroll the list only (never the page) to keep the active row in view.
  const list = $("error-pop-list");
  if (active) {
    const top = active.offsetTop;
    const bottom = top + active.offsetHeight;
    if (top < list.scrollTop) list.scrollTop = top;
    else if (bottom > list.scrollTop + list.clientHeight) list.scrollTop = bottom - list.clientHeight;
  }
}

function placeErrorPop() {
  const pop = $("error-pop");
  if (pop.hidden || !comboAnchor) return;
  const box = comboAnchor.getBoundingClientRect();
  pop.style.minWidth = `${Math.max(box.width, 240)}px`;
  const left = Math.max(8, Math.min(box.left, document.documentElement.clientWidth - pop.offsetWidth - 8));
  pop.style.left = `${left + window.scrollX}px`;
  pop.style.top = `${box.bottom + window.scrollY + 4}px`;
}

function closeErrorPop(returnFocus = false) {
  const pop = $("error-pop");
  if (!pop || pop.hidden) return;
  pop.hidden = true;
  if (comboAnchor) {
    comboAnchor.setAttribute("aria-expanded", "false");
    if (returnFocus) comboAnchor.focus();
  }
  comboInput = null;
  comboAnchor = null;
}

// Picking a column (or Not provided) confirms the choice.
function chooseError(column) {
  const s = current.state;
  const mapping = { ...s.error_columns };
  if (column) mapping[comboInput] = column;
  else delete mapping[comboInput];
  saveErrors(mapping, { ...(s.error_status || {}), [comboInput]: "confirmed" });
}

function updateMembersHelp() {
  const output = current.state.output_mode;
  const members = Math.max(1, Number($("members").value) || 1);
  $("members-help").textContent = membersHelp(output, members);
  $("train").textContent =
    output === "point" && members === 1 ? "Start / continue training" : "Train";
}

// Learning rates for the comparison: the Train step's starting rate, unless
// the user asked to try several (Advanced settings in the Network step).
function searchRates() {
  if ($("search-try-rates").checked) return checkedValues("rate").map(Number);
  const rate = Number($("learning-rate").value) || current.training_defaults.learning_rate;
  return [rate];
}

function updateSearchCount() {
  if (!current) return;
  const plan = candidatePlan();
  const compare = needsComparison();
  const max = current.max_search_candidates;
  $("save-network").textContent = compare ? "Compare candidates" : "Use this network";
  let ok = !!plan;
  let text = "";
  if (!plan) {
    text = "Give every hidden layer a number of neurons (1-4096) first.";
  } else if (compare && !searchRates().length) {
    ok = false;
    text = "Tick at least one learning rate to try (Advanced settings).";
  } else if (compare) {
    const total = plannedCount(plan);
    ok = total <= max;
    text =
      `${total} network${total === 1 ? "" : "s"} to compare` +
      (total > max
        ? ` - too many (maximum ${max}).`
        : ". Results saved earlier for the same data and settings are reused instead of training again.");
  }
  $("search-count").textContent = text;
  $("save-network").disabled = busy || !ok;
}

// ---------------------------------------------------------------------------
// Button actions: each one sends the form values to one /api/ URL
// ---------------------------------------------------------------------------

function confirmFreshStart() {
  return (
    !hasWork() ||
    confirm(
      "This replaces the current analysis: its catalogue, settings, trained model " +
      (current.unfinished_training ? "and unfinished training " : "") +
      "are forgotten (download them first if you need them). Continue?",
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

// The same catalogue again keeps the split and the trained model. A different
// one would clear them: the server then answers 428 and changes nothing, so
// ask before sending it again with replace=true.
$("upload-catalogue").onclick = () =>
  act(async () => {
    try {
      return await api("POST", "/api/catalogue", uploadForm("catalogue-file"));
    } catch (error) {
      if (error.status !== 428) throw error;
      if (!confirm(`${error.message}\n\nUse this file anyway? Press Cancel to keep everything as it is.`)) {
        return { message: "Nothing was changed. The split and trained model are kept." };
      }
      return api("POST", "/api/catalogue?replace=true", uploadForm("catalogue-file"));
    }
  });

$("save-selection").onclick = () =>
  act(() => api("POST", "/api/selection", { inputs: pickers.inputs.values(), targets: pickers.targets.values() }));

// The matching table: open a list, accept a suggestion, or act on all rows.
$("error-columns").addEventListener("click", (event) => {
  const s = current.state;
  const combo = event.target.closest("[data-combo]");
  const accept = event.target.closest("[data-accept]");
  const all = event.target.closest("[data-errors]");
  if (combo) {
    if (comboInput === combo.dataset.combo) closeErrorPop(true);
    else openErrorPop(combo.dataset.combo, combo);
  } else if (accept) {
    saveErrors(s.error_columns, { ...(s.error_status || {}), [accept.dataset.accept]: "confirmed" });
  } else if (all) {
    const status = {};
    let mapping = {};
    if (all.dataset.errors === "auto") {
      const candidates = errorCandidates(s);
      for (const input of s.inputs) {
        const best = errorSuggestion(candidates, input);
        if (best) {
          mapping[input] = best;
          status[input] = "suggested";
        } else if (s.error_columns[input]) {
          mapping[input] = s.error_columns[input];
          status[input] = errorState(s, input).status;
        } else status[input] = "confirmed";
      }
    } else if (all.dataset.errors === "accept") {
      mapping = { ...s.error_columns };
      for (const input of s.inputs) status[input] = "confirmed";
    } else {
      for (const input of s.inputs) status[input] = "confirmed"; // none, on purpose
    }
    saveErrors(mapping, status);
  }
});

$("error-pop").addEventListener("input", () => drawErrorList());
$("error-pop").addEventListener("click", (event) => {
  const option = event.target.closest("li[role=option]");
  if (option) chooseError(option.dataset.value);
});
$("error-pop").addEventListener("keydown", (event) => {
  const options = $("error-pop-list").querySelectorAll("li[role=option]");
  if (event.key === "ArrowDown" || event.key === "ArrowUp") {
    event.preventDefault();
    if (!options.length) return;
    comboActive = (comboActive + (event.key === "ArrowDown" ? 1 : -1) + options.length) % options.length;
    markErrorOption();
  } else if (event.key === "Enter") {
    event.preventDefault();
    if (options[comboActive]) chooseError(options[comboActive].dataset.value);
  } else if (event.key === "Escape") {
    closeErrorPop(true);
  }
});
document.addEventListener("mousedown", (event) => {
  if (comboInput === null) return;
  if ($("error-pop").contains(event.target) || event.target.closest("[data-combo]")) return;
  closeErrorPop();
});
window.addEventListener("resize", placeErrorPop);

$("analyse").onclick = () =>
  act(() => api("POST", "/api/analyse", { rows_per_batch: Number($("analyse-rows").value) }));

// "Show details" toggles: a button with a chevron (▸ closed, ▾ open).
function isOpen(button) {
  return button.getAttribute("aria-expanded") === "true";
}
function toggleDisclosure(button) {
  const open = !isOpen(button);
  button.setAttribute("aria-expanded", String(open));
  button.querySelector(".disclosure-label").textContent = open ? "Hide details" : "Show details";
}
$("quality-details").onclick = (event) => {
  toggleDisclosure(event.currentTarget);
  drawQuality();
};

// Row filters: funnels in the table, chips above it, and the min/max box.
$("quality").addEventListener("click", (event) => {
  const funnel = event.target.closest("button.funnel");
  if (!funnel) return;
  if (popColumn === funnel.dataset.filter) closeFilterPop(true);
  else openFilterPop(funnel.dataset.filter, funnel);
});

$("active-filters").addEventListener("click", (event) => {
  const edit = event.target.closest("[data-edit]");
  const remove = event.target.closest("[data-remove]");
  if (remove) {
    applyFilters(savedFilters().filter((f) => f.column !== remove.dataset.remove));
  } else if (event.target.closest("[data-remove-all]")) {
    applyFilters([]);
  } else if (edit) {
    const funnel = funnelButton(edit.dataset.edit);
    if (funnel) {
      funnel.scrollIntoView({ block: "nearest" });
      openFilterPop(edit.dataset.edit, funnel);
    } else {
      notify("Click Check data first: the filter box opens from the data quality table.", true);
    }
  }
});

$("filter-pop").addEventListener("click", (event) => {
  const action = event.target.closest("[data-pop]");
  if (!action) return;
  if (action.dataset.pop === "close") closeFilterPop(true);
  else if (action.dataset.pop === "remove") applyFilters(savedFilters().filter((f) => f.column !== popColumn));
  else if (action.dataset.pop === "apply" && !action.disabled) applyFilters(popFilters().filters);
});

$("filter-pop").addEventListener("input", () => {
  clearTimeout(previewTimer);
  previewTimer = setTimeout(previewPop, 250);
});

$("filter-pop").addEventListener("keydown", (event) => {
  if (event.key === "Escape") closeFilterPop(true);
  if (event.key === "Enter" && event.target.tagName === "INPUT" && !$("pop-apply").disabled) {
    event.preventDefault();
    applyFilters(popFilters().filters);
  }
});

// A click elsewhere closes the box; it follows its funnel on resize.
document.addEventListener("mousedown", (event) => {
  if (popColumn === null) return;
  if ($("filter-pop").contains(event.target) || event.target.closest("button.funnel")) return;
  closeFilterPop();
});
window.addEventListener("resize", placeFilterPop);

for (const id of ["train-percent", "validation-percent", "seed"]) $(id).addEventListener("input", updateSplitPercent);
$("stratify-column").onchange = () => {
  stratifyChoice = $("stratify-column").value;
  updateSplitPercent();
};

$("prepare").onclick = () =>
  act(() =>
    api("POST", "/api/prepare", {
      train_percent: Number($("train-percent").value),
      validation_percent: Number($("validation-percent").value),
      random_seed: Number($("seed").value),
      rows_per_batch: Number($("prepare-rows").value),
      batch_size: Number($("batch-size").value),
      stratify_column: $("stratify-column").value || null,
    }),
  );

$("candidates").oninput = (event) => {
  const box = event.target;
  const r = Number(box.dataset.row);
  if (box.classList.contains("node-size")) {
    // A neuron count typed in a node: update the row, keep the node focused.
    const sizes = [...document.querySelectorAll(`.node-size[data-row="${r}"]`)].map((n) => n.value.trim());
    candidateRows[r].layers = sizes.join(",");
  } else {
    return;
  }
  candidatesDirty = true;
  updateSearchCount();
};
$("candidates").onchange = (event) => {
  const select = event.target;
  if (select.tagName !== "SELECT") return;
  candidateRows[Number(select.dataset.row)].acts[Number(select.dataset.layer)] = select.value;
  candidatesDirty = true;
  updateSearchCount();
};
$("candidates").onclick = (event) => {
  const button = event.target;
  const r = Number(button.dataset.row);
  const row = candidateRows[r];
  if (button.classList.contains("remove-candidate")) {
    candidateRows.splice(r, 1);
    drawCandidates();
  } else if (button.classList.contains("node-remove")) {
    const sizes = parseLayers(row.layers);
    const i = Number(button.dataset.layer);
    if (!sizes || sizes.length < 2) return;
    sizes.splice(i, 1);
    row.acts.splice(i, 1);
    row.layers = sizes.join(",");
    redrawCandidate(r);
  } else if (button.classList.contains("node-insert")) {
    // The new layer copies its neighbour's size and activation.
    const sizes = parseLayers(row.layers);
    const pos = Number(button.dataset.pos);
    if (!sizes || sizes.length >= 10) return;
    const near = Math.max(0, Math.min(pos, sizes.length) - 1);
    const acts = sizes.map((_, i) => row.acts[i] || DEFAULT_ACTIVATION);
    sizes.splice(pos, 0, sizes[near]);
    acts.splice(pos, 0, acts[near]);
    row.acts = acts;
    row.layers = sizes.join(",");
    redrawCandidate(r);
  } else {
    return;
  }
  candidatesDirty = true;
  updateSearchCount();
};
// A new candidate starts one layer deeper than the last one, with the same
// activations (the new layer copies the last layer's).
$("add-candidate").onclick = () => {
  const last = candidateRows[candidateRows.length - 1];
  const sizes = parseLayers(last.layers) || [10];
  const deeper = sizes.length < 10 ? [...sizes, sizes[sizes.length - 1]] : sizes;
  const acts = deeper.map((_, i) => last.acts[Math.min(i, sizes.length - 1)] || DEFAULT_ACTIVATION);
  candidateRows.push({ layers: deeper.join(","), acts });
  candidatesDirty = true;
  drawCandidates();
  updateSearchCount();
};
$("search-rates").onchange = updateSearchCount;
$("evaluation-details").onclick = (event) => {
  toggleDisclosure(event.currentTarget);
  render();
};
$("search-try-rates").onchange = () => {
  $("search-rates-box").hidden = !$("search-try-rates").checked;
  updateSearchCount();
};
$("learning-rate").onchange = updateSearchCount;
$("save-network").onclick = () => {
  const plan = candidatePlan();
  if (!plan) return;
  const typed = typedCandidates();
  if (!needsComparison()) {
    act(async () => {
      const result = await api("POST", "/api/network", {
        hidden_layers: plan[0].hidden_layers,
        hidden_activations: plan[0].activations.map((options) => options[0]),
        auto_activations: plan[0].hidden_layers.map(() => false),
        network_candidates: typed,
      });
      candidatesDirty = false;
      return result;
    });
    return;
  }
  act(async () => {
    const result = await api("POST", "/api/optimise", {
      candidates: plan,
      network_candidates: typed,
      learning_rates: searchRates(),
      max_epochs: Number($("search-epochs").value),
      patience: Number($("search-patience").value),
      min_improvement: Number($("search-min-improvement").value),
    });
    candidatesDirty = false;
    return result;
  });
};

// Changing the output or the sigma floor changes the network, so the server
// clears any trained model; the other safeguards only affect future training.
document.querySelectorAll('input[name="output"]').forEach((radio) => {
  radio.onchange = () => {
    // The choices look like tabs, so a click may only be meant as a look: ask
    // before it costs a trained model.
    if (
      current.has_model &&
      !confirm(
        `Change the output to ${OUTPUT_NAMES[radio.value]}? The trained model and its results are cleared and must be ` +
          "trained again (save them first in the Save step if you need them).",
      )
    ) {
      render(); // back to the tab that was open
      return;
    }
    act(() => api("POST", "/api/settings", { output_mode: radio.value }));
  };
});
$("n-components").onchange = () =>
  act(() => api("POST", "/api/settings", { n_components: Number($("n-components").value) }));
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
// The compute device (Train > Advanced). Without a usable GPU only CPU is
// offered, and the hint says why.
// PyTorch loads in the background after the app starts, so the first page
// load may say "checking"; the answer is then fetched once it is known.
let deviceCheck = null;
function renderDevice(device) {
  if (!device) return;
  const select = $("device");
  if (device.checking) {
    select.disabled = true;
    $("device-help").textContent = "Checking whether this computer has a GPU...";
    if (!deviceCheck) {
      deviceCheck = api("GET", "/api/device")
        .then((answer) => {
          if (current) current.device = answer;
          renderDevice(answer);
        })
        .catch(() => {})
        .finally(() => {
          deviceCheck = null;
        });
    }
    return;
  }
  const gpu = device.gpu_available;
  for (const option of select.options) {
    option.hidden = !gpu && option.value !== "cpu";
    option.disabled = option.hidden;
  }
  select.value = gpu ? device.setting : "cpu";
  select.disabled = !gpu;
  let help;
  if (gpu) {
    help = `GPU found: ${device.gpu_name}. Now computing on the ${
      device.uses === "cuda" ? "GPU" : "CPU"
    }. Used for training, comparing, evaluating and predicting.`;
  } else if (device.gpu_build) {
    help =
      "The GPU build of PyTorch is installed, but no working NVIDIA GPU was found, so everything runs on the CPU.";
  } else {
    help =
      "This installation has the CPU-only build of PyTorch, so everything runs on the CPU. To use an NVIDIA GPU, run Install_ANNzPlus.bat again and choose the GPU build.";
  }
  if (device.saved_setting === "cuda" && !gpu) {
    help += " (GPU was chosen earlier, but it is not available now.)";
  }
  $("device-help").textContent = help;
}
$("device").onchange = () =>
  act(() => api("POST", "/api/device", { device: $("device").value }));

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

$("notify-done").checked = remember.get("notify") !== "no";
showNotifyHelp();
$("notify-done").onchange = () => {
  remember.set("notify", $("notify-done").checked ? "yes" : "no");
  askToNotify();
};
$("resume").onclick = resumeTraining;
$("start-resume").onclick = resumeTraining;
$("discard").onclick = () => {
  if (!confirm("Discard the unfinished training? Its networks cannot be brought back. A model trained before stays.")) return;
  act(() => api("POST", "/api/train/discard"));
};
$("train").onclick = () => {
  if (
    current.unfinished_training &&
    !confirm("Start a new training? The unfinished one is discarded. To go on with it, press Cancel here and then Resume training.")
  ) {
    return;
  }
  askToNotify();
  return act(() =>
    api("POST", "/api/train", {
      epochs: Number($("epochs").value),
      learning_rate: Number($("learning-rate").value),
      members: Number($("members").value),
      early_stopping_patience: Number($("early-stopping").value),
      early_stopping_min_improvement: Number($("min-improvement").value),
    }),
  );
};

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
    const index = encodeURIComponent($("predict-index").value);
    return api("POST", `/api/predict?save_pdf=${$("save-pdf").checked}&index_column=${index}`, form);
  });

// The column names in the first line of a CSV or TSV file.
async function readHeader(file) {
  const separator = file.name.toLowerCase().endsWith(".tsv") ? "\t" : ",";
  const start = (await file.slice(0, 1024 * 1024).text()).replace(/^\uFEFF/, "").trimStart();
  const names = [""];
  let quoted = false;
  for (const letter of start) {
    if (letter === '"') quoted = !quoted;
    else if (!quoted && /[\r\n]/.test(letter)) break;
    else if (!quoted && letter === separator) names.push("");
    else names[names.length - 1] += letter;
  }
  return names.map((name) => name.replace(/^#+/, "").trim()).filter(Boolean);
}

// The columns of the chosen catalogue, to pick the index from. A choice is
// kept when the next catalogue has that column too.
$("predict-file").onchange = async () => {
  const file = $("predict-file").files[0];
  const names = file ? await readHeader(file).catch(() => []) : [];
  if (file !== $("predict-file").files[0]) return; // another file by now
  const select = $("predict-index");
  const before = select.value;
  select.replaceChildren(new Option("None: use the row number", ""), ...names.map((name) => new Option(name, name)));
  select.value = names.includes(before) ? before : "";
  select.disabled = !names.length;
};
$("pdf-lookup").onsubmit = async (event) => {
  event.preventDefault();
  const { pdf_file: file, index_column: column } = current.state.prediction_summary;
  const typed = $("pdf-row").value.trim();
  const row = column ? typed : String(Number(typed));
  try {
    const curves = await api("GET", `/api/predictions/pdf?file=${file}&row=${encodeURIComponent(row)}`);
    curves.forEach((curve) => { curve.index = column ? row : `Row ${row}`; });
    $("pdf-lookup-result").innerHTML = curves.map(densityFigure).join("");
    $("pdf-lookup-note").textContent = "";
  } catch (error) {
    $("pdf-lookup-result").innerHTML = "";
    $("pdf-lookup-note").textContent = error.message;
  }
};

// Downloading the model or project marks the Save step as done.
for (const id of ["download-model", "download-project"]) {
  $(id).addEventListener("click", () => {
    remember.set("saved", "yes");
    setTimeout(render, 0);
  });
}
$("include-data").onchange = () => {
  $("download-project").href = `/api/download/project?include_data=${$("include-data").checked}`;
};
$("job-cancel").onclick = stopJob;
$("job-pause").onclick = pauseJob;
$("live-pause").onclick = pauseJob;
$("live-stop").onclick = stopJob;
$("live-pick").onclick = () => {
  remember.set("cards-open", remember.get("cards-open") ? null : "yes");
  live.listed = null;
  drawCards();
};
$("live-collapse").onclick = closeLive;
$("live-expand").onclick = openLive;
$("live-shade").onclick = closeLive;
$("live-shade").addEventListener("wheel", (event) => event.preventDefault(), { passive: false });
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape" && $("live-training").open) closeLive();
});
document.addEventListener("mousedown", (event) => {
  // A finished pop-up floats over the usable page: a click beside it closes it.
  const pop = $("live-training");
  if (pop.open && !live.jobId && !pop.contains(event.target) && !$("live-side").contains(event.target)) closeLive();
});

buildSteps();
// Fade the start-up cover away once the first state is drawn (two frames
// later, so the browser has painted the finished page underneath).
startingUp = false; // app.js ran to the end, so the page and app.js fit
refresh()
  .catch((error) => notify(error.message, true))
  .finally(() =>
    requestAnimationFrame(() =>
      requestAnimationFrame(() => window.finishLoading && window.finishLoading()),
    ),
  );
