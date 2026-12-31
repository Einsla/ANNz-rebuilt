"use strict";
// "Stack several galaxies" in the PDF graph viewer: many curves in one graph,
// each with its own colour. Uses the file and helpers of pdf-viewer.js.

const MAX_STACK = 40; // more curves than this cannot be told apart
// Starting colours, chosen to stay apart for colour-blind readers too. After
// eight curves the colours come round again with another dash pattern.
const COLOURS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"];
const DASHES = ["", "8 4", "2 3", "10 3 2 3", "16 5"];

let stack = []; // { index, row, slot, colour, curves }, in the order added; index = place in the file
let loading = false;

function stackNote(text, isError = false) {
  $("stack-note").classList.toggle("error", isError);
  $("stack-note").textContent = text;
}

function setMode(several) {
  $("one-view").hidden = several;
  $("stack-view").hidden = !several;
  $("mode-one").setAttribute("aria-pressed", String(!several));
  $("mode-stack").setAttribute("aria-pressed", String(several));
}

// "#abc", "abc" and "#aabbcc" all mean a colour; anything else gives null.
function hexColour(text) {
  const digits = /^#?([0-9a-f]{3}|[0-9a-f]{6})$/i.exec(text.trim());
  if (!digits) return null;
  const hex = digits[1].toLowerCase();
  return "#" + (hex.length === 3 ? [...hex].map((c) => c + c).join("") : hex);
}

// Reads "12, 40, 57-60". Stops early at more rows than fit. In a file with an
// index column, reads its values with commas between them (no ranges, as an ID
// can hold a dash or a space).
function readRows(text) {
  if (file.index) return [...new Set(text.split(/[,;\n]+/).map((v) => v.trim()).filter(Boolean))];
  const rows = [];
  for (const part of text.split(/[\s,;]+(?!\s*-)/).filter(Boolean)) {
    const match = /^(\d+)(?:-(\d+))?$/.exec(part);
    if (!match) throw new Error(`"${part}" is not a row number. Write rows like 12, 40, 57-60.`);
    const first = Number(match[1]), last = Number(match[2] ?? match[1]);
    if (last < first) throw new Error(`"${part}" runs backwards. Write the smaller row first.`);
    if (last - first >= 10 * MAX_STACK) throw new Error(`"${part}" is too long: one graph holds up to ${MAX_STACK} galaxies.`);
    for (let row = first; row <= last; row++) rows.push(String(row));
  }
  return [...new Set(rows)];
}

// The buttons rest while curves are read, so no click is lost unnoticed.
function setLoading(on) {
  loading = on;
  document.querySelectorAll("#count-form button, #rows-form button").forEach((b) => { b.disabled = on; });
}

// Adds galaxies by their place in the file; replace = start a new stack.
async function addToStack(indexes, replace, remark = "") {
  if (loading) return;
  setLoading(true);
  const source = file;
  const kept = replace ? [] : stack;
  stackNote("Reading the curves...");
  try {
    const found = await Promise.all(indexes.map((index) => curvesOf(source, index)));
    if (source !== file) return;
    const next = [...kept];
    found.forEach((curvesFound, i) => {
      let slot = 0;
      while (next.some((g) => g.slot === slot)) slot += 1;
      next.push({ index: indexes[i], row: source.rows[indexes[i]], slot, colour: COLOURS[slot % COLOURS.length], curves: curvesFound });
    });
    stack = next;
    stackNote(`${stack.length} of ${file.rows.length.toLocaleString()} galaxies in the graph. ${remark}`.trim());
    drawStack();
  } catch (error) {
    if (source === file) stackNote(error.message, true);
  } finally {
    setLoading(false);
  }
}

function drawStackList() {
  $("stack-list").innerHTML = stack
    .map(
      (g, i) =>
        `<li data-index="${i}"><input type="color" value="${g.colour}" aria-label="Colour of ${esc(galaxyName(g.row))}">` +
        `<span title="${esc(g.row)}">${esc(galaxyName(g.row))}</span>` +
        `<input type="text" class="hex" value="${g.colour}" maxlength="7" spellcheck="false" aria-label="Hex code of ${esc(galaxyName(g.row))}">` +
        `<button type="button" class="remove" aria-label="Remove ${esc(galaxyName(g.row))}" title="Remove">&times;</button></li>`,
    )
    .join("");
}

// Where everything goes; also used to read values off with the mouse.
function stackScales() {
  const target = Number($("stack-target").value) || 0;
  const above = $("stack-layout").value === "above";
  const shown = stack.map((g) => ({ ...g, curve: g.curves[target] }));
  const low = Math.min(...shown.map((g) => g.curve.x[0]));
  const high = Math.max(...shown.map((g) => g.curve.x[g.curve.x.length - 1]));
  const top = Math.max(...shown.map((g) => Math.max(...g.curve.density))) * 1.06;
  // One above another: every curve gets its own baseline, 34 units apart, and
  // may rise into the space of the ones above it.
  const step = above ? 34 : 0;
  const rise = above ? 110 : BASE - TOP;
  const base = above ? TOP + rise + step * (shown.length - 1) : BASE;
  // Room for the longest name: about 7.6 units a letter.
  const widest = 7.6 * Math.max(...shown.map((g) => galaxyName(g.row).length));
  const left = above ? Math.max(86, widest + 16) : LEFT;
  return {
    shown, above, widest, low, high, top, base, left, name: shown[0].curve.target,
    baseline: (i) => (above ? TOP + rise + step * i : base),
    x: (v) => left + ((v - low) / (high - low)) * (W - left - RIGHT),
    height: (v) => (v / top) * rise,
    value: (px) => low + ((px - left) / (W - left - RIGHT)) * (high - low),
  };
}

function drawStack() {
  $("stack-options").hidden = !stack.length;
  if (!stack.length) return;
  drawStackList();
  drawStackGraph();
}

function drawStackGraph() {
  const s = stackScales();
  const fill = $("stack-fill").checked;
  const perLine = Math.min(7, Math.floor((W - s.left - RIGHT) / (s.widest + 46)));
  const keyTop = s.base + 64;
  const height = s.above ? s.base + 50 : keyTop + 20 * Math.ceil(s.shown.length / perLine) - 6;
  const curve = (g, i) => {
    const floor = s.baseline(i);
    const points = g.curve.x.map((v, k) => `${s.x(v).toFixed(1)},${(floor - s.height(g.curve.density[k])).toFixed(1)}`);
    const start = s.x(g.curve.x[0]), end = s.x(g.curve.x[g.curve.x.length - 1]);
    const dash = DASHES[Math.floor(g.slot / COLOURS.length) % DASHES.length];
    // One above another, a white backing keeps the curves behind from
    // showing through.
    return (
      (s.above ? `<polygon fill="white" fill-opacity="0.85" points="${start},${floor} ${points.join(" ")} ${end},${floor}"/>` : "") +
      (fill ? `<polygon fill="${g.colour}" fill-opacity="${s.above ? 0.35 : 0.12}" points="${start},${floor} ${points.join(" ")} ${end},${floor}"/>` : "") +
      (s.above
        ? `<line class="grid" x1="${s.left}" x2="${W - RIGHT}" y1="${floor}" y2="${floor}"/>` +
          `<text x="${s.left - 8}" y="${floor}" text-anchor="end">${esc(galaxyName(g.row))}</text>`
        : "") +
      `<polyline fill="none" stroke="${g.colour}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ""} points="${points.join(" ")}"/>`
    );
  };
  const key = (g, i) => {
    const x = s.left + (i % perLine) * ((W - s.left - RIGHT) / perLine);
    const y = keyTop + 20 * Math.floor(i / perLine);
    const dash = DASHES[Math.floor(g.slot / COLOURS.length) % DASHES.length];
    return (
      `<line x1="${x}" x2="${x + 28}" y1="${y - 4}" y2="${y - 4}" stroke="${g.colour}" stroke-width="3"${dash ? ` stroke-dasharray="${dash}"` : ""}/>` +
      `<text x="${x + 34}" y="${y}">${esc(galaxyName(g.row))}</text>`
    );
  };
  $("stack-graph").innerHTML =
    `<svg viewBox="0 0 ${W} ${height}" role="img" aria-label="Predicted PDFs of ${esc(s.name)} for ${s.shown.length} galaxies: ${esc(s.shown.map((g) => galaxyName(g.row)).join(", "))}">` +
    `<text class="graph-title" x="${s.left}" y="22">${esc(s.name)}, ${s.shown.length} ${s.shown.length === 1 ? "galaxy" : "galaxies"}${file.index ? `, by ${esc(file.index)}` : ""}</text>` +
    (s.above
      ? ""
      : ticks(0, s.top, 4)
          .map((v) => `<line class="grid" x1="${s.left}" x2="${W - RIGHT}" y1="${s.base - s.height(v)}" y2="${s.base - s.height(v)}"/><text x="${s.left - 8}" y="${s.base - s.height(v) + 4}" text-anchor="end">${v}</text>`)
          .join("")) +
    ticks(s.low, s.high, 8)
      .map((v) => `<text x="${s.x(v)}" y="${s.base + 18}" text-anchor="middle">${v}</text>`)
      .join("") +
    s.shown.map(curve).join("") +
    `<line class="axis" x1="${s.left}" x2="${W - RIGHT}" y1="${s.base}" y2="${s.base}"/>` +
    `<text x="${(s.left + W - RIGHT) / 2}" y="${s.base + 38}" text-anchor="middle">${esc(s.name)}</text>` +
    (s.above
      ? ""
      : `<text transform="translate(14 ${(TOP + s.base) / 2}) rotate(-90)" text-anchor="middle">probability density</text>` +
        s.shown.map(key).join("")) +
    `<g class="pointer" visibility="hidden"><line y1="${TOP}" y2="${s.base}"/><circle r="4.5"/><text y="${TOP - 8}"></text></g></svg>`;
}

// The read-out follows the curve nearest to the mouse.
function moveStackPointer(event) {
  const svg = $("stack-graph").querySelector("svg");
  if (!svg) return;
  const pointer = svg.querySelector(".pointer");
  if (event.type === "pointerleave") return pointer.setAttribute("visibility", "hidden");
  const s = stackScales();
  const box = svg.getBoundingClientRect();
  const px = Math.min(W - RIGHT, Math.max(s.left, ((event.clientX - box.left) / box.width) * W));
  const py = ((event.clientY - box.top) / box.width) * W;
  const value = s.value(px);
  const nearest = s.shown
    .map((g, i) => {
      const density = densityAt(g.curve, value);
      return { g, density, y: s.baseline(i) - s.height(density) };
    })
    .reduce((a, b) => (Math.abs(b.y - py) < Math.abs(a.y - py) ? b : a));
  const [line, dot, text] = pointer.children;
  line.setAttribute("x1", px);
  line.setAttribute("x2", px);
  dot.setAttribute("cx", px);
  dot.setAttribute("cy", nearest.y);
  dot.style.fill = nearest.g.colour;
  text.setAttribute("x", px);
  text.setAttribute("text-anchor", px > W - 220 ? "end" : px < 220 ? "start" : "middle");
  text.textContent = `${galaxyName(nearest.g.row)}: value ${short(value)}, density ${short(nearest.density)}`;
  pointer.setAttribute("visibility", "visible");
}

$("mode-one").onclick = () => setMode(false);
$("mode-stack").onclick = () => setMode(true);

// A new file: start again with an empty stack.
document.addEventListener("pdf-file-opened", () => {
  stack = [];
  const targets = file.header.slice(1).filter((c) => c.endsWith("_weight1")).map((c) => c.slice(0, -"_weight1".length));
  $("stack-target").innerHTML = targets.map((t, i) => `<option value="${i}">${esc(t)}</option>`).join("");
  $("stack-target-label").hidden = targets.length < 2;
  const most = Math.min(MAX_STACK, file.rows.length);
  $("stack-count").max = most;
  $("stack-count").value = Math.min(5, most);
  $("stack-rows-name").textContent = file.index ? `Or add your own (${file.index})` : "Or add your own rows";
  const example = file.rows.filter(Boolean).slice(0, 2).map(shortened).join(", ");
  $("stack-rows").placeholder = file.index ? example : "12, 40, 57-60";
  stackNote(
    `This file has ${file.rows.length.toLocaleString()} ${file.rows.length === 1 ? "galaxy" : "galaxies"}. ` +
      `Choose up to ${most} for one graph.`,
  );
  drawStack();
});

$("count-form").onsubmit = (event) => {
  event.preventDefault();
  const count = Number($("stack-count").value);
  let indexes = Array.from({ length: count }, (_, i) => i);
  if (event.submitter?.value !== "first") {
    const picked = new Set();
    while (picked.size < count) picked.add(Math.floor(Math.random() * file.rows.length));
    indexes = [...picked].sort((a, b) => a - b);
  }
  addToStack(indexes, true);
};

$("rows-form").onsubmit = (event) => {
  event.preventDefault();
  try {
    // Every galaxy with a repeated ID is added.
    const places = new Map(readRows($("stack-rows").value).map((row) => [row, []]));
    file.rows.forEach((row, i) => places.get(row)?.push(i));
    const missing = [...places.keys()].filter((row) => !places.get(row).length);
    const indexes = [...places.values()].flat().filter((i) => !stack.some((g) => g.index === i));
    if (stack.length + indexes.length > MAX_STACK) {
      throw new Error(`One graph holds up to ${MAX_STACK} galaxies. There is room for ${MAX_STACK - stack.length} more.`);
    }
    const listed = missing.slice(0, 5).join(", ") + (missing.length > 5 ? ` and ${missing.length - 5} more` : "");
    const remark = missing.length ? `Not in this file: ${file.index ? "" : "row "}${listed}.` : "";
    if (!indexes.length) throw new Error(remark || "Those galaxies are already in the graph.");
    addToStack(indexes, false, remark);
    $("stack-rows").value = "";
  } catch (error) {
    stackNote(error.message, true);
  }
};

// Colours: the picker and the hex box always show the same colour.
$("stack-list").addEventListener("input", (event) => {
  const item = event.target.closest("li");
  const colour = hexColour(event.target.value);
  event.target.classList.toggle("wrong", !colour);
  if (!colour) return;
  stack[Number(item.dataset.index)].colour = colour;
  const [picker, hex] = item.querySelectorAll("input");
  if (event.target === picker) {
    hex.value = colour;
    hex.classList.remove("wrong");
  } else picker.value = colour;
  drawStackGraph();
});
// Leaving the hex box tidies it, or puts the last good colour back.
$("stack-list").addEventListener("change", (event) => {
  if (!event.target.classList.contains("hex")) return;
  event.target.value = stack[Number(event.target.closest("li").dataset.index)].colour;
  event.target.classList.remove("wrong");
});
$("stack-list").addEventListener("click", (event) => {
  if (!event.target.classList.contains("remove")) return;
  stack.splice(Number(event.target.closest("li").dataset.index), 1);
  stackNote(`${stack.length} of ${file.rows.length.toLocaleString()} galaxies in the graph.`);
  drawStack();
});
$("stack-clear").onclick = () => {
  stack = [];
  stackNote("The graph is empty. Choose galaxies above.");
  drawStack();
};
for (const id of ["stack-target", "stack-layout", "stack-fill"]) $(id).onchange = drawStackGraph;
$("stack-graph").addEventListener("pointermove", moveStackPointer);
$("stack-graph").addEventListener("pointerleave", moveStackPointer);

const stackName = (ending) => `pdf_${stack.length}_galaxies_${fileName(stackScales().name)}.${ending}`;
$("stack-png").onclick = () => savePng($("stack-graph").querySelector("svg"), stackName("png"));
$("stack-svg").onclick = () => {
  const { text } = standaloneSvg($("stack-graph").querySelector("svg"));
  const url = URL.createObjectURL(new Blob([text], { type: "image/svg+xml" }));
  download(stackName("svg"), url);
  setTimeout(() => URL.revokeObjectURL(url), 10000);
};
