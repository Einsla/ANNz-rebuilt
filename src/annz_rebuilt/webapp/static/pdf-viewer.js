"use strict";
// The PDF graph viewer: opens a pdf_<time>.csv file and draws any galaxy.
//
// These files can be over 100 MB, so the page never holds the whole text. It
// goes through the file once to note where each line starts, then reads only
// the line it shows. The server turns that line into curves (/api/pdf-curves).

const $ = (id) => document.getElementById(id);
const short = (v) => String(Number(v.toPrecision(4)));
const esc = (text) =>
  String(text).replace(/[&"<>]/g, (c) => ({ "&": "&amp;", '"': "&quot;", "<": "&lt;", ">": "&gt;" })[c]);

let file = null; // { name, blob, header, index, rows, starts, ends }
let position = 0; // index in file.rows of the galaxy on screen
let curves = []; // its curves, one per target
let request = 0; // so a slow, older answer never replaces a newer one

async function json(url, options) {
  const response = await fetch(url, options);
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw new Error(typeof body.detail === "string" ? body.detail : `The app answered with error ${response.status}.`);
  }
  return body;
}

// One CSV line as a list of values; a name with a comma is in "quotes".
function csvValues(line) {
  const values = [];
  const pattern = /(?:"((?:[^"]|"")*)"|([^,]*))(,|$)/y;
  for (;;) {
    const match = pattern.exec(line);
    if (!match) return values;
    values.push(match[1] !== undefined ? match[1].replace(/""/g, '"') : match[2]);
    if (!match[3]) return values;
  }
}

// Goes through the file and notes, for every galaxy, the text of its first
// column (its catalogue row, or its index if a column was chosen in the Predict
// step) and where its line starts and ends. IDs stay text: as numbers, long
// ones would lose digits.
async function indexFile(name, blob) {
  const rows = [], starts = [], ends = [];
  const decoder = new TextDecoder();
  let offset = 0, lineStart = 0, reading = true, quoted = false, first = [], lines = 0;
  let headerEnd = -1;
  const endLine = (end) => {
    if (lines === 0) headerEnd = end;
    else if (!reading) {
      rows.push(csvValues(decoder.decode(new Uint8Array(first)))[0]);
      starts.push(lineStart);
      ends.push(end);
    }
    lines += 1;
    lineStart = end + 1;
    first = [];
    reading = true;
    quoted = false;
  };
  const reader = blob.stream().getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    for (let i = 0; i < value.length; i++) {
      const byte = value[i];
      if (byte === 10) endLine(offset + i);
      else if (reading) {
        if (byte === 34) quoted = !quoted;
        if (byte === 44 && !quoted) reading = false; // the first comma
        else first.push(byte);
      }
    }
    offset += value.length;
  }
  if (offset > lineStart) endLine(offset);
  const header = csvValues((await blob.slice(0, Math.max(headerEnd, 0)).text()).replace(/^\uFEFF/, "").trim());
  const columns = header.slice(1);
  if (header[0] !== "source_row" && !columns.some((c) => c.endsWith("_weight1")) && header.length) {
    const count = Math.max(0, lines - 1);
    throw new Error(
      `${name} looks like a catalogue (${count.toLocaleString()} rows). It holds measurements, not predicted PDFs. ` +
        "Run it through the Predict step with a mixture model first, then open the pdf_ file that step writes.",
    );
  }
  if (!columns.some((c) => c.endsWith("_weight1"))) {
    throw new Error(
      `${name} is not a full PDF file. Choose a file whose name starts with pdf_ (the predictions_ files do not hold the curves).`,
    );
  }
  if (!rows.length) throw new Error(`${name} holds no galaxies.`);
  const index = header[0] === "source_row" ? null : header[0];
  return { name, blob, header, index, rows, starts, ends };
}

// How a galaxy is named on the page, from the text in the first column.
const shortened = (text) => (text.length > 26 ? `${text.slice(0, 12)}…${text.slice(-13)}` : text);
const galaxyName = (value) => (file.index ? shortened(value) || "(blank)" : `row ${value}`);
const typedRow = (text) => (file.index ? text.trim() : String(Number(text)));

async function openFile(name, getBlob, row) {
  const mine = ++request;
  $("graph-step").hidden = true;
  $("file-note").classList.remove("error");
  $("file-note").textContent = `Opening ${name}...`;
  try {
    const opened = await indexFile(name, await getBlob());
    if (mine !== request) return;
    file = opened;
    const targets = file.header.slice(1).filter((c) => c.endsWith("_weight1")).length;
    const each = (file.header.length - 1) / 3 / targets;
    $("file-note").textContent =
      `${name}: ${file.rows.length.toLocaleString()} ${file.rows.length === 1 ? "galaxy" : "galaxies"}, ${each} Gaussian${each === 1 ? "" : "s"} for each curve.` +
      (file.index ? ` The galaxies are named by the column ${file.index}.` : "");
    $("row-name").textContent = file.index || "Catalogue row";
    $("row").type = file.index ? "text" : "number";
    $("graph-step").hidden = false;
    document.dispatchEvent(new Event("pdf-file-opened"));
    $("graphs").innerHTML = "";
    showPythonExample();
    const wanted = row ? file.rows.indexOf(row) : 0;
    if (wanted < 0) missingRow(row);
    else await show(wanted);
  } catch (error) {
    if (mine !== request) return;
    $("file-note").classList.add("error");
    $("file-note").textContent = error.message;
  }
}

function openSaved(name, row) {
  return openFile(
    name,
    async () => {
      const response = await fetch(`/api/download/predictions/${encodeURIComponent(name)}`);
      if (!response.ok) throw new Error(`${name} is no longer in the app's workspace.`);
      return response.blob();
    },
    row,
  );
}

function missingRow(row) {
  $("row-note").classList.add("error");
  $("row-note").textContent = file.index
    ? `${row} is not in the ${file.index} column of this file. ` +
      "A galaxy is left out when one of its inputs is missing."
    : `Row ${row} is not in this file. Rows go from ${file.rows[0]} to ${file.rows[file.rows.length - 1]}; ` +
      "a row is left out when one of its inputs is missing.";
}

// The curves of one galaxy, one per target, given its place in the file.
async function curvesOf(source, index) {
  const line = (await source.blob.slice(source.starts[index], source.ends[index]).text()).trim();
  return json("/api/pdf-curves", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ header: source.header, line: csvValues(line) }),
  });
}

function indexNote(value) {
  if (!value) return `This galaxy has no value in ${file.index}.`;
  const same = file.rows.filter((v) => v === value).length;
  return same > 1 ? `${same} galaxies have this ${file.index}. Press Show again for the next one.` : "";
}

async function show(index) {
  const mine = ++request;
  position = index;
  const row = file.rows[index];
  $("row").value = row;
  $("previous").disabled = index === 0;
  $("next").disabled = index === file.rows.length - 1;
  $("row-note").classList.remove("error");
  $("row-note").textContent = file.index
    ? indexNote(row)
    : "Row 1 is the first galaxy under the header of the catalogue you predicted.";
  showPythonExample();
  try {
    const answer = await curvesOf(file, index);
    if (mine !== request) return;
    curves = answer;
    draw();
  } catch (error) {
    if (mine !== request) return;
    $("graphs").innerHTML = "";
    $("row-note").classList.add("error");
    $("row-note").textContent = error.message;
  }
}

function showPythonExample() {
  const name = file ? file.name : "pdf_<time>.csv";
  const quoted = /\s/.test(name) ? `"${name}"` : name;
  const row = file ? file.rows[position] : "1";
  $("python-example").textContent = `python plot_pdf.py ${quoted} ${/^[\w.+-]+$/.test(row) ? row : `"${row}"`}`;
}

// Round numbers for the axis: 1, 2 or 5 times a power of ten.
function ticks(low, high, about) {
  const rough = (high - low) / about;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = [1, 2, 5, 10].map((k) => k * power).find((s) => s >= rough);
  const found = [];
  for (let k = Math.ceil(low / step); k * step <= high; k++) found.push(Number((k * step).toPrecision(12)));
  return found;
}

const W = 900, H = 380, LEFT = 62, RIGHT = 16, TOP = 44, BASE = H - 50;

function scales(curve) {
  const low = curve.x[0], high = curve.x[curve.x.length - 1];
  const top = Math.max(...curve.density) * 1.06;
  return {
    low, high, top,
    x: (v) => LEFT + ((v - low) / (high - low)) * (W - LEFT - RIGHT),
    y: (v) => BASE - (v / top) * (BASE - TOP),
    value: (px) => low + ((px - LEFT) / (W - LEFT - RIGHT)) * (high - low),
  };
}

function graph(curve, number) {
  const s = scales(curve);
  const path = (density) =>
    curve.x.map((v, i) => `${s.x(v).toFixed(1)},${s.y(density[i]).toFixed(1)}`).join(" ");
  const upright = (cls, v) => `<line class="${cls}" x1="${s.x(v)}" y1="${TOP}" x2="${s.x(v)}" y2="${BASE}"/>`;
  const best = curve.peaks[0];
  const several = curve.peaks.length > 1;
  const row = file.rows[position];
  const withGaussians = $("show-gaussians").checked;
  const key = [
    `<span><i class="key-line"></i>predicted PDF</span>`,
    withGaussians ? `<span><i class="key-line thin"></i>each Gaussian</span>` : "",
    `<span><i class="key-line best"></i>prediction ${short(best.centre)}</span>`,
    `<span><i class="key-line mean"></i>mean ${short(curve.mean)}</span>`,
  ].join("");
  return (
    `<figure class="pdf-graph" data-number="${number}">` +
    `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted PDF of ${esc(curve.target)} for ${esc(galaxyName(row))}, ${curve.peaks.length} peak${several ? "s" : ""}, prediction ${short(best.centre)}">` +
    `<text class="graph-title" x="${LEFT}" y="22">${esc(curve.target)}, ${esc(file.index ? `${file.index} ${galaxyName(row)}` : `catalogue row ${row}`)}</text>` +
    // Also in words here, so a saved picture explains its two upright lines.
    `<text x="${W - RIGHT}" y="22" text-anchor="end">prediction ${short(best.centre)} (solid), mean ${short(curve.mean)} (dotted)</text>` +
    ticks(0, s.top, 4)
      .map((v) => `<line class="grid" x1="${LEFT}" x2="${W - RIGHT}" y1="${s.y(v)}" y2="${s.y(v)}"/><text x="${LEFT - 8}" y="${s.y(v) + 4}" text-anchor="end">${v}</text>`)
      .join("") +
    ticks(s.low, s.high, 8)
      .map((v) => `<text x="${s.x(v)}" y="${BASE + 18}" text-anchor="middle">${v}</text>`)
      .join("") +
    `<polygon class="density-fill" points="${LEFT},${BASE} ${path(curve.density)} ${W - RIGHT},${BASE}"/>` +
    (withGaussians
      ? curve.gaussians.map((g) => `<polyline class="gaussian" points="${path(g.density)}"/>`).join("")
      : "") +
    upright("density-mean", curve.mean) +
    upright("density-prediction", best.centre) +
    `<polyline class="density-line" points="${path(curve.density)}"/>` +
    `<line class="axis" x1="${LEFT}" x2="${W - RIGHT}" y1="${BASE}" y2="${BASE}"/>` +
    `<text x="${(LEFT + W - RIGHT) / 2}" y="${H - 8}" text-anchor="middle">${esc(curve.target)}</text>` +
    `<text transform="translate(14 ${(TOP + BASE) / 2}) rotate(-90)" text-anchor="middle">probability density</text>` +
    `<g class="pointer" visibility="hidden"><line y1="${TOP}" y2="${BASE}"/><circle r="4.5"/><text y="${TOP - 8}"></text></g>` +
    `</svg>` +
    `<figcaption><div class="graph-key">${key}</div>` +
    `<p>${
      several
        ? `${curve.peaks.length} peaks, most probable first: `
        : "One peak: "
    }${curve.peaks
      .map((p) => `${short(p.centre)} &plusmn; ${short(p.sigma)}${several ? ` (${Math.round(100 * p.probability)}%)` : ""}`)
      .join(", ")}.</p>` +
    `<button type="button" class="secondary small" data-save="${number}">Save picture (PNG)</button>` +
    `<details><summary>The Gaussians (${curve.gaussians.length}) behind this curve</summary>` +
    `<p class="hint">Adding these up, each multiplied by its weight, gives the curve.</p>` +
    `<div class="table-scroll"><table><thead><tr><th>Gaussian</th><th>weight</th><th>mean</th><th>sigma</th></tr></thead><tbody>${curve.gaussians
      .map((g, i) => `<tr><td>${i + 1}</td><td>${short(g.weight)}</td><td>${short(g.mean)}</td><td>${short(g.sigma)}</td></tr>`)
      .join("")}</tbody></table></div></details></figcaption></figure>`
  );
}

function draw() {
  // Keep an open table open while going from galaxy to galaxy.
  const open = [...document.querySelectorAll("#graphs details")].map((d) => d.open);
  $("graphs").innerHTML = curves.map(graph).join("");
  document.querySelectorAll("#graphs details").forEach((d, i) => { d.open = !!open[i]; });
}

// Height of a drawn curve at any value; 0 outside the part that is drawn.
function densityAt(curve, value) {
  const i = curve.x.findIndex((v) => v >= value);
  if (i < 0 || value < curve.x[0]) return 0;
  if (i === 0) return curve.density[0];
  const share = (value - curve.x[i - 1]) / (curve.x[i] - curve.x[i - 1]);
  return curve.density[i - 1] + share * (curve.density[i] - curve.density[i - 1]);
}

// Reading a value off the curve with the mouse.
function movePointer(event) {
  const figure = event.target.closest(".pdf-graph");
  document.querySelectorAll(".pointer").forEach((p) => {
    if (!figure || !figure.contains(p) || !event.target.closest("svg")) p.setAttribute("visibility", "hidden");
  });
  const svg = event.target.closest(".pdf-graph svg");
  if (!svg) return;
  const curve = curves[Number(figure.dataset.number)];
  const s = scales(curve);
  const box = svg.getBoundingClientRect();
  const px = Math.min(W - RIGHT, Math.max(LEFT, ((event.clientX - box.left) / box.width) * W));
  const value = s.value(px);
  const density = densityAt(curve, value);
  const pointer = svg.querySelector(".pointer");
  const [line, dot, text] = pointer.children;
  line.setAttribute("x1", px);
  line.setAttribute("x2", px);
  dot.setAttribute("cx", px);
  dot.setAttribute("cy", s.y(density));
  text.setAttribute("x", px);
  text.setAttribute("text-anchor", px > W - 180 ? "end" : px < 180 ? "start" : "middle");
  text.textContent = `value ${short(value)}, density ${short(density)}`;
  pointer.setAttribute("visibility", "visible");
}

function download(name, url) {
  const link = document.createElement("a");
  link.download = name;
  link.href = url;
  link.click();
}

const fileName = (text) => text.replace(/[^\w-]+/g, "_");

// The graph as a picture that stands on its own: the page's colours and
// letter sizes are written into it, and the mouse read-out is left out.
function standaloneSvg(shown) {
  const { width, height } = shown.viewBox.baseVal;
  const copy = shown.cloneNode(true);
  const from = shown.querySelectorAll("*"), to = copy.querySelectorAll("*");
  const wanted = ["fill", "stroke", "stroke-width", "stroke-dasharray", "font-size", "font-weight", "font-family", "opacity", "fill-opacity", "paint-order"];
  from.forEach((element, i) => {
    const style = getComputedStyle(element);
    for (const name of wanted) to[i].style.setProperty(name, style.getPropertyValue(name));
  });
  copy.querySelector(".pointer")?.remove();
  copy.setAttribute("xmlns", "http://www.w3.org/2000/svg");
  copy.setAttribute("width", width);
  copy.setAttribute("height", height);
  return { width, height, text: new XMLSerializer().serializeToString(copy) };
}

// Twice as large as on the page, on white.
async function savePng(shown, name) {
  const { width, height, text } = standaloneSvg(shown);
  const image = new Image();
  image.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(text);
  await image.decode();
  const canvas = document.createElement("canvas");
  canvas.width = 2 * width;
  canvas.height = 2 * height;
  const paint = canvas.getContext("2d");
  paint.fillStyle = "white";
  paint.fillRect(0, 0, canvas.width, canvas.height);
  paint.drawImage(image, 0, 0, canvas.width, canvas.height);
  download(name, canvas.toDataURL("image/png"));
}

$("own-file").onchange = () => {
  const chosen = $("own-file").files[0];
  if (!chosen) return;
  $("saved-files").value = "";
  openFile(chosen.name, async () => chosen);
  $("own-file").value = ""; // so choosing the same file again works
};
$("saved-files").onchange = () => openSaved($("saved-files").value);
$("row-form").onsubmit = (event) => {
  event.preventDefault();
  const row = typedRow($("row").value);
  // A repeated ID: showing it again goes on to the next galaxy that has it.
  const after = file.rows[position] === row ? file.rows.indexOf(row, position + 1) : -1;
  const index = after < 0 ? file.rows.indexOf(row) : after;
  if (index < 0) missingRow(row);
  else show(index);
};
$("previous").onclick = () => position > 0 && show(position - 1);
$("next").onclick = () => position < file.rows.length - 1 && show(position + 1);
$("show-gaussians").onchange = draw;
$("graphs").addEventListener("pointermove", movePointer);
$("graphs").addEventListener("pointerleave", movePointer);
$("graphs").addEventListener("click", (event) => {
  const button = event.target.closest("[data-save]");
  if (!button) return;
  const target = curves[Number(button.dataset.save)].target;
  savePng(button.closest(".pdf-graph").querySelector("svg"), fileName(`pdf_${file.index ? file.rows[position] || "blank" : `row${file.rows[position]}`}_${target}`) + ".png");
});

// Offer the files the app has written, newest first, and open the one named
// in the address (?file=pdf_...csv&row=12) or the newest.
(async function start() {
  showPythonExample();
  const asked = new URLSearchParams(location.search);
  let names = [];
  try {
    names = [...(await json("/api/state")).pdf_files].reverse();
  } catch {
    $("file-note").textContent = "The app is not answering. Start it, then reload this page.";
    return;
  }
  if (!names.length) return;
  $("saved-label").hidden = false;
  $("saved-files").innerHTML =
    `<option value="" disabled>choose a file</option>` + names.map((n) => `<option>${esc(n)}</option>`).join("");
  const name = names.includes(asked.get("file")) ? asked.get("file") : names[0];
  $("saved-files").value = name;
  openSaved(name, asked.get("row") || undefined);
})();
