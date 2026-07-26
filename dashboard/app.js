/* Vanilla JS dashboard. No framework, no build step - fetches live JSON from
 * the FastAPI backend (src/api.py) and renders every chart as hand-rolled
 * inline SVG per the dataviz skill's mark specs (thin marks, direct labels,
 * hover tooltips, colorblind-safe categorical order). Nothing here is
 * hardcoded from a benchmark run - reload after a fresh `run_benchmark.py`
 * invocation and every view updates.
 */

const SVG_NS = "http://www.w3.org/2000/svg";

// Dataviz skill's validated dark-mode palette (references/palette.md) -
// duplicated from style.css's custom properties because SVG fill/stroke
// math (blending, opacity ramps) needs raw hex, not a CSS var reference.
const COLORS = {
  series1: "#3987e5", // blue
  series2: "#d95926", // orange
  series3: "#199e70", // aqua
  series4: "#c98500", // yellow
  series5: "#d55181", // magenta
  series6: "#008300", // green
  series7: "#9085e9", // violet
  good: "#0ca30c",
  critical: "#d03b3b",
  surface: "#1a1a19",
  gridline: "#2c2c2a",
  baseline: "#383835",
  textMuted: "#898781",
};

// Fixed order matches config.yaml's `models:` list - the categorical hue
// order is the CVD-safety mechanism (see dataviz skill), so it stays fixed
// regardless of how the trade-off table is currently sorted.
//
// Phase 5 note: the dataviz skill caps "all-pairs" chart forms (scatter -
// see renderScatter) at 3 fully colorblind-safe slots; past that, its own
// guidance is to fold extra series into "Other" or facet. With 6 models now
// carrying real accuracy, folding any of them into "Other" would defeat the
// scatter's entire purpose (it's the project's headline chart), so this
// dashboard deliberately extends to 7 slots and leans on the OTHER
// mitigation the skill names for series identity - every point is always
// direct-labeled with its short name, never relying on hue alone. That
// tradeoff is appropriate for a small, always-labeled internal dashboard;
// it would not be for a public/print/forced-colors context.
const MODEL_ORDER = [
  "fake", "groq", "openrouter_gpt_oss", "openrouter_gemma",
  "openrouter_gemini_flash", "openrouter_claude_haiku", "openrouter_claude_opus",
];
const MODEL_COLOR = {
  fake: COLORS.series1,
  groq: COLORS.series2,
  openrouter_gpt_oss: COLORS.series3,
  openrouter_gemma: COLORS.series4,
  openrouter_gemini_flash: COLORS.series5,
  openrouter_claude_haiku: COLORS.series6,
  openrouter_claude_opus: COLORS.series7,
};
const DISPLAY_NAMES = {
  fake: "fake (offline baseline)",
  groq: "groq — Llama-3.3-70B",
  openrouter_gpt_oss: "gpt-oss-20b (reasoning)",
  openrouter_gemma: "gemma-4-31b (non-reasoning)",
  openrouter_gemini_flash: "Gemini 3.5 Flash",
  openrouter_claude_haiku: "Claude Haiku 4.5",
  openrouter_claude_opus: "Claude Opus 4.8",
};
const SHORT_NAMES = {
  fake: "fake",
  groq: "groq",
  openrouter_gpt_oss: "gpt-oss",
  openrouter_gemma: "gemma",
  openrouter_gemini_flash: "gemini-flash",
  openrouter_claude_haiku: "haiku",
  openrouter_claude_opus: "opus",
};

const COLUMNS = [
  { key: "model", label: "Model" },
  { key: "n", label: "n", type: "int" },
  { key: "json_validity_rate", label: "JSON valid", type: "pct" },
  { key: "overall_accuracy", label: "Overall", type: "pct" },
  { key: "easy_accuracy", label: "Easy", type: "pct" },
  { key: "hard_accuracy", label: "Hard", type: "pct" },
  { key: "f1_category", label: "F1 cat", type: "f1", getter: (m) => m.per_field_f1 && m.per_field_f1.category },
  { key: "f1_brand", label: "F1 brand", type: "f1", getter: (m) => m.per_field_f1 && m.per_field_f1.brand },
  { key: "f1_part_number", label: "F1 part#", type: "f1", getter: (m) => m.per_field_f1 && m.per_field_f1.part_number },
  { key: "f1_condition", label: "F1 cond", type: "f1", getter: (m) => m.per_field_f1 && m.per_field_f1.condition },
  { key: "f1_language", label: "F1 lang", type: "f1", getter: (m) => m.per_field_f1 && m.per_field_f1.language },
  { key: "consistency_agreement", label: "Consistency", type: "pct" },
  { key: "cost_per_1k_calls", label: "Cost/1k", type: "cost" },
  { key: "latency_p50_ms", label: "p50", type: "ms" },
  { key: "latency_p95_ms", label: "p95", type: "ms" },
];

const state = { sortKey: "overall_accuracy", sortDir: "desc", models: [] };

/* ---------------- fetch / DOM / color helpers ---------------- */

async function fetchJSON(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`${url} -> HTTP ${res.status}`);
  return res.json();
}

function svgEl(tag, attrs = {}) {
  const node = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, v);
  return node;
}

function hexToRgb(hex) {
  const h = hex.replace("#", "");
  return {
    r: parseInt(h.substring(0, 2), 16),
    g: parseInt(h.substring(2, 4), 16),
    b: parseInt(h.substring(4, 6), 16),
  };
}

function rgbToHex(r, g, b) {
  return "#" + [r, g, b].map((v) => Math.round(Math.max(0, Math.min(255, v))).toString(16).padStart(2, "0")).join("");
}

function blend(hexA, hexB, t) {
  const a = hexToRgb(hexA), b = hexToRgb(hexB);
  return rgbToHex(a.r + (b.r - a.r) * t, a.g + (b.g - a.g) * t, a.b + (b.b - a.b) * t);
}

function formatMs(ms) {
  if (ms === null || ms === undefined) return "—";
  if (ms < 1000) return Math.round(ms) + "ms";
  return (ms / 1000).toFixed(1) + "s";
}

function formatValue(v, type) {
  if (type === "pct") return (v * 100).toFixed(1) + "%";
  if (type === "f1") return v.toFixed(2);
  if (type === "cost") return "$" + v.toFixed(4);
  if (type === "ms") return formatMs(v);
  return String(v);
}

// 4px rounded top corners, square baseline - the mark spec for bars/columns
// (dataviz skill: "grows from a single baseline"). A plain rx/ry <rect>
// rounds all four corners, so bars get a hand-built path instead.
function roundedTopRectPath(x, y, w, h, r) {
  if (h <= 0) return `M ${x} ${y} h ${w} v 0 h ${-w} Z`;
  const rr = Math.min(r, w / 2, h);
  return [
    `M ${x} ${y + h}`,
    `L ${x} ${y + rr}`,
    `Q ${x} ${y} ${x + rr} ${y}`,
    `L ${x + w - rr} ${y}`,
    `Q ${x + w} ${y} ${x + w} ${y + rr}`,
    `L ${x + w} ${y + h}`,
    "Z",
  ].join(" ");
}

function legendItem(color, text, isLine = false) {
  const item = document.createElement("div");
  item.className = "legend-item";
  const sw = document.createElement("span");
  sw.className = "legend-swatch" + (isLine ? " line" : "");
  sw.style.background = color;
  const label = document.createElement("span");
  label.textContent = text;
  item.appendChild(sw);
  item.appendChild(label);
  return item;
}

/* ---------------- tooltip (shared by every chart) ---------------- */

const tooltipEl = document.getElementById("tooltip");

function showTooltip(clientX, clientY, title, rows) {
  tooltipEl.innerHTML = "";
  const t = document.createElement("div");
  t.className = "tt-title";
  t.textContent = title;
  tooltipEl.appendChild(t);
  rows.forEach((r) => {
    const row = document.createElement("div");
    const label = document.createElement("span");
    label.textContent = r.label + ": ";
    const val = document.createElement("span");
    val.className = "tt-value";
    val.textContent = r.value;
    row.appendChild(label);
    row.appendChild(val);
    tooltipEl.appendChild(row);
  });
  const pad = 14;
  let x = clientX + pad, y = clientY + pad;
  tooltipEl.style.left = x + "px";
  tooltipEl.style.top = y + "px";
  tooltipEl.classList.add("visible");
  const rect = tooltipEl.getBoundingClientRect();
  if (rect.right > window.innerWidth - 8) x = clientX - rect.width - pad;
  if (rect.bottom > window.innerHeight - 8) y = clientY - rect.height - pad;
  tooltipEl.style.left = x + "px";
  tooltipEl.style.top = y + "px";
}

function hideTooltip() {
  tooltipEl.classList.remove("visible");
}

// hit: the (usually invisible, larger) element that owns the pointer events;
// mark: the visible mark(s) to lift on hover (dataviz skill: hover feedback).
function attachTooltip(hit, title, rows, mark) {
  const lift = () => (mark || hit).classList.add("mark-hover");
  const drop = () => (mark || hit).classList.remove("mark-hover");
  hit.addEventListener("pointermove", (e) => showTooltip(e.clientX, e.clientY, title, rows));
  hit.addEventListener("pointerenter", (e) => { lift(); showTooltip(e.clientX, e.clientY, title, rows); });
  hit.addEventListener("pointerleave", () => { drop(); hideTooltip(); });
}

/* ---------------- trade-off table ---------------- */

function computeColumnRanges(models) {
  const ranges = {};
  COLUMNS.forEach((col) => {
    if (!col.type || col.type === "int") return;
    const getter = col.getter || ((m) => m[col.key]);
    const vals = models.map(getter).filter((v) => v !== null && v !== undefined);
    if (!vals.length) return;
    ranges[col.key] = { min: Math.min(...vals), max: Math.max(...vals) };
  });
  return ranges;
}

function tintForColumn(col, value, ranges) {
  const range = ranges[col.key];
  if (!range || range.max === range.min) return null;
  const invert = col.type === "cost" || col.type === "ms"; // lower is better
  let t = (value - range.min) / (range.max - range.min);
  if (invert) t = 1 - t;
  t = Math.max(0, Math.min(1, t));
  const rgb = hexToRgb(blend(COLORS.critical, COLORS.good, t));
  return `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, 0.26)`;
}

function sortModels(models, key, dir) {
  const col = COLUMNS.find((c) => c.key === key) || COLUMNS[0];
  const getter = col.getter || ((m) => m[key]);
  const withVal = models.map((m) => ({ m, v: getter(m) }));
  withVal.sort((a, b) => {
    if (a.v === null || a.v === undefined) return 1;
    if (b.v === null || b.v === undefined) return -1;
    if (typeof a.v === "string") return dir === "asc" ? a.v.localeCompare(b.v) : b.v.localeCompare(a.v);
    return dir === "asc" ? a.v - b.v : b.v - a.v;
  });
  return withVal.map((x) => x.m);
}

function onSortClick(key) {
  if (state.sortKey === key) {
    state.sortDir = state.sortDir === "asc" ? "desc" : "asc";
  } else {
    state.sortKey = key;
    state.sortDir = key === "model" ? "asc" : "desc";
  }
  renderTradeoffTable(state.models);
}

function renderTradeoffRow(m, ranges) {
  const tr = document.createElement("tr");
  if (m.insufficient_data) tr.classList.add("insufficient-row");

  COLUMNS.forEach((col) => {
    const td = document.createElement("td");
    if (col.key === "model") {
      td.classList.add("model-cell");
      const swatch = document.createElement("span");
      swatch.className = "model-swatch";
      swatch.style.background = MODEL_COLOR[m.model] || COLORS.textMuted;
      td.appendChild(swatch);
      const name = document.createElement("span");
      name.textContent = DISPLAY_NAMES[m.model] || m.model;
      td.appendChild(name);
      if (m.insufficient_data) {
        const badge = document.createElement("span");
        badge.className = "insufficient-badge";
        badge.textContent = `INSUFFICIENT (${m.num_attempted}/${m.n})`;
        td.appendChild(badge);
      }
      tr.appendChild(td);
      return;
    }

    const getter = col.getter || ((mm) => mm[col.key]);
    const raw = getter(m);
    if (raw === null || raw === undefined) {
      td.textContent = "—";
      td.classList.add("na-cell");
    } else {
      td.textContent = formatValue(raw, col.type);
      if (col.type !== "int") {
        const tint = tintForColumn(col, raw, ranges);
        if (tint) td.style.background = tint;
      }
    }
    tr.appendChild(td);
  });
  return tr;
}

function renderTradeoffTable(models) {
  const ranges = computeColumnRanges(models);

  const headRow = document.getElementById("tradeoff-head");
  headRow.innerHTML = "";
  COLUMNS.forEach((col) => {
    const th = document.createElement("th");
    th.textContent = col.label;
    if (state.sortKey === col.key) {
      const arrow = document.createElement("span");
      arrow.className = "sort-arrow";
      arrow.textContent = state.sortDir === "asc" ? "▲" : "▼";
      th.appendChild(arrow);
    }
    th.addEventListener("click", () => onSortClick(col.key));
    headRow.appendChild(th);
  });

  const body = document.getElementById("tradeoff-body");
  body.innerHTML = "";
  sortModels(models, state.sortKey, state.sortDir).forEach((m) => body.appendChild(renderTradeoffRow(m, ranges)));

  const insufficientModels = models.filter((m) => m.insufficient_data);
  const footnotes = document.getElementById("tradeoff-footnotes");
  footnotes.textContent = insufficientModels.length
    ? "* " + insufficientModels
        .map((m) => `${DISPLAY_NAMES[m.model] || m.model}: insufficient data — only ${m.num_attempted}/${m.n} calls succeeded; accuracy/consistency not reported.`)
        .join("   ")
    : "";
}

/* ---------------- cost vs accuracy scatter ---------------- */

function renderScatter(models) {
  const host = document.getElementById("chart-scatter");
  host.innerHTML = "";

  const real = models.filter((m) => m.overall_accuracy !== null);
  const excluded = models.filter((m) => m.overall_accuracy === null);

  const W = 480, H = 300;
  const padL = 46, padR = 20, padT = 16, padB = 42;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Cost versus accuracy scatter plot" });

  const yFor = (acc) => padT + (1 - acc) * plotH;
  const freeX = padL + plotW * 0.16;
  const paidX0 = padL + plotW * 0.34;
  const paidX1 = padL + plotW;

  const paidCosts = real.filter((m) => m.cost_per_1k_calls > 0).map((m) => m.cost_per_1k_calls);
  const hasPaid = paidCosts.length > 0;
  const logMin = hasPaid ? Math.min(...paidCosts) : 0.01;
  const logMax = hasPaid ? Math.max(...paidCosts) : 1;

  function xFor(cost) {
    if (!cost || cost <= 0) return freeX;
    if (logMax === logMin) return (paidX0 + paidX1) / 2;
    const t = (Math.log10(cost) - Math.log10(logMin)) / (Math.log10(logMax) - Math.log10(logMin));
    return paidX0 + t * (paidX1 - paidX0);
  }

  [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
    const y = yFor(t);
    svg.appendChild(svgEl("line", { class: "grid-line", x1: padL, x2: W - padR, y1: y, y2: y }));
    const lab = svgEl("text", { class: "axis-label", x: padL - 8, y: y + 3, "text-anchor": "end" });
    lab.textContent = Math.round(t * 100) + "%";
    svg.appendChild(lab);
  });

  svg.appendChild(svgEl("line", { class: "axis-line", x1: padL, x2: padL, y1: padT, y2: H - padB }));
  svg.appendChild(svgEl("line", { class: "axis-line", x1: padL, x2: W - padR, y1: H - padB, y2: H - padB }));

  const freeLab = svgEl("text", { class: "axis-label", x: freeX, y: H - padB + 16, "text-anchor": "middle" });
  freeLab.textContent = "Free ($0)";
  svg.appendChild(freeLab);

  const breakX = (freeX + paidX0) / 2;
  svg.appendChild(svgEl("line", { class: "axis-line", x1: breakX - 4, x2: breakX + 2, y1: H - padB + 5, y2: H - padB - 5 }));
  svg.appendChild(svgEl("line", { class: "axis-line", x1: breakX + 3, x2: breakX + 9, y1: H - padB + 5, y2: H - padB - 5 }));

  const paidLab = svgEl("text", { class: "axis-label", x: (paidX0 + paidX1) / 2, y: H - padB + 16, "text-anchor": "middle" });
  paidLab.textContent = hasPaid ? "cost / 1k calls (log)" : "cost / 1k calls (log) — no paid models yet";
  svg.appendChild(paidLab);

  const yTitle = svgEl("text", { class: "axis-title", x: -(padT + plotH / 2), y: 13, transform: "rotate(-90)", "text-anchor": "middle" });
  yTitle.textContent = "overall accuracy";
  svg.appendChild(yTitle);

  real.forEach((m) => {
    const cx = xFor(m.cost_per_1k_calls);
    const cy = yFor(m.overall_accuracy);
    const color = MODEL_COLOR[m.model] || COLORS.textMuted;

    const ring = svgEl("circle", { cx, cy, r: 7, fill: COLORS.surface });
    const dot = svgEl("circle", { cx, cy, r: 5.5, fill: color });
    const hit = svgEl("circle", { class: "hit-area", cx, cy, r: 16 });
    svg.appendChild(ring);
    svg.appendChild(dot);
    svg.appendChild(hit);

    const label = svgEl("text", { class: "direct-label", x: cx + 11, y: cy + 4 });
    label.textContent = SHORT_NAMES[m.model] || m.model;
    svg.appendChild(label);

    attachTooltip(hit, DISPLAY_NAMES[m.model] || m.model, [
      { label: "accuracy", value: (m.overall_accuracy * 100).toFixed(1) + "%" },
      { label: "cost/1k calls", value: "$" + m.cost_per_1k_calls.toFixed(4) },
      { label: "n", value: String(m.n) },
    ], dot);
  });

  host.appendChild(svg);

  if (excluded.length) {
    const note = document.createElement("div");
    note.className = "chart-empty-note";
    note.textContent = "Excluded (insufficient data): " + excluded.map((m) => `${DISPLAY_NAMES[m.model] || m.model} (${m.num_attempted}/${m.n})`).join(", ");
    host.appendChild(note);
  }
}

/* ---------------- easy vs hard grouped bars ---------------- */

function renderEasyHard(models) {
  const host = document.getElementById("chart-easyhard");
  host.innerHTML = "";

  const ordered = MODEL_ORDER.map((key) => models.find((m) => m.model === key)).filter(Boolean);

  const W = 480, H = 300;
  const padL = 40, padR = 16, padT = 16, padB = 40;
  const plotW = W - padL - padR;
  const plotH = H - padT - padB;
  const bandW = plotW / ordered.length;
  const barW = 22, gap = 4;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Easy versus hard accuracy by model" });
  const yFor = (v) => padT + (1 - v) * plotH;

  [0, 0.25, 0.5, 0.75, 1].forEach((t) => {
    const y = yFor(t);
    svg.appendChild(svgEl("line", { class: "grid-line", x1: padL, x2: W - padR, y1: y, y2: y }));
    const lab = svgEl("text", { class: "axis-label", x: padL - 8, y: y + 3, "text-anchor": "end" });
    lab.textContent = Math.round(t * 100) + "%";
    svg.appendChild(lab);
  });
  svg.appendChild(svgEl("line", { class: "axis-line", x1: padL, x2: padL, y1: padT, y2: H - padB }));
  svg.appendChild(svgEl("line", { class: "axis-line", x1: padL, x2: W - padR, y1: H - padB, y2: H - padB }));

  ordered.forEach((m, i) => {
    const bandCx = padL + bandW * (i + 0.5);
    const label = svgEl("text", { class: "axis-label", x: bandCx, y: H - padB + 16, "text-anchor": "middle" });
    label.textContent = SHORT_NAMES[m.model] || m.model;
    svg.appendChild(label);

    if (m.easy_accuracy === null || m.hard_accuracy === null) {
      const na = svgEl("text", { class: "chart-note", x: bandCx, y: padT + plotH / 2, "text-anchor": "middle" });
      na.textContent = "insufficient data";
      svg.appendChild(na);
      return;
    }

    [["Easy", m.easy_accuracy, COLORS.series1], ["Hard", m.hard_accuracy, COLORS.series2]].forEach(([kind, val, color], j) => {
      const x = bandCx - barW - gap / 2 + j * (barW + gap);
      const y = yFor(val);
      const h = H - padB - y;
      svg.appendChild(svgEl("path", { d: roundedTopRectPath(x, y, barW, h, 4), fill: color }));

      const hit = svgEl("rect", { class: "hit-area", x: x - 3, y: padT, width: barW + 6, height: plotH });
      svg.appendChild(hit);
      attachTooltip(hit, `${DISPLAY_NAMES[m.model] || m.model} — ${kind}`, [{ label: "accuracy", value: (val * 100).toFixed(1) + "%" }]);

      const vlab = svgEl("text", { class: "value-label", x: x + barW / 2, y: Math.max(y - 6, padT + 10), "text-anchor": "middle" });
      vlab.textContent = Math.round(val * 100) + "%";
      svg.appendChild(vlab);
    });
  });

  host.appendChild(svg);

  const legend = document.createElement("div");
  legend.className = "legend-row";
  legend.appendChild(legendItem(COLORS.series1, "Easy"));
  legend.appendChild(legendItem(COLORS.series2, "Hard"));
  host.appendChild(legend);
}

/* ---------------- latency p50 -> p95 dumbbell ---------------- */

function renderLatency(models) {
  const host = document.getElementById("chart-latency");
  host.innerHTML = "";

  const ordered = MODEL_ORDER
    .map((key) => models.find((m) => m.model === key))
    .filter((m) => m && m.n > 0 && m.latency_p50_ms !== null && m.latency_p95_ms !== null);

  if (!ordered.length) {
    const note = document.createElement("div");
    note.className = "chart-empty-note";
    note.textContent = "No latency data yet.";
    host.appendChild(note);
    return;
  }

  const W = 480;
  const rowH = 48;
  const padL = 96, padR = 26, padT = 20, padB = 34;
  const H = padT + rowH * ordered.length + padB;
  const plotW = W - padL - padR;

  const allVals = ordered.flatMap((m) => [m.latency_p50_ms, m.latency_p95_ms]).filter((v) => v > 0);
  const minV = Math.min(...allVals) * 0.75;
  const maxV = Math.max(...allVals) * 1.3;
  const xFor = (v) => padL + ((Math.log10(v) - Math.log10(minV)) / (Math.log10(maxV) - Math.log10(minV))) * plotW;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "p50 to p95 latency by model, log scale" });

  const tickCandidates = [100, 300, 1000, 3000, 10000, 30000, 100000];
  tickCandidates.filter((t) => t >= minV && t <= maxV).forEach((t) => {
    const x = xFor(t);
    svg.appendChild(svgEl("line", { class: "grid-line", x1: x, x2: x, y1: padT - 6, y2: H - padB }));
    const lab = svgEl("text", { class: "axis-label", x, y: H - padB + 16, "text-anchor": "middle" });
    lab.textContent = formatMs(t);
    svg.appendChild(lab);
  });
  svg.appendChild(svgEl("line", { class: "axis-line", x1: padL, x2: padL, y1: padT - 6, y2: H - padB }));

  ordered.forEach((m, i) => {
    const cy = padT + rowH * i + rowH / 2;
    const rowLabel = svgEl("text", { class: "axis-label", x: padL - 12, y: cy + 4, "text-anchor": "end" });
    rowLabel.textContent = SHORT_NAMES[m.model] || m.model;
    svg.appendChild(rowLabel);

    const x50 = xFor(m.latency_p50_ms);
    const x95 = xFor(m.latency_p95_ms);
    const color = MODEL_COLOR[m.model] || COLORS.textMuted;
    const light = blend(color, "#ffffff", 0.55);

    svg.appendChild(svgEl("line", { x1: x50, x2: x95, y1: cy, y2: cy, stroke: COLORS.baseline, "stroke-width": 2 }));

    [["p50", x50, light, m.latency_p50_ms], ["p95", x95, color, m.latency_p95_ms]].forEach(([kind, x, fill, val]) => {
      const ring = svgEl("circle", { cx: x, cy, r: 6, fill: COLORS.surface });
      const dot = svgEl("circle", { cx: x, cy, r: 4.5, fill });
      const hit = svgEl("circle", { class: "hit-area", cx: x, cy, r: 14 });
      svg.appendChild(ring);
      svg.appendChild(dot);
      svg.appendChild(hit);
      attachTooltip(hit, `${DISPLAY_NAMES[m.model] || m.model} — ${kind}`, [{ label: "latency", value: formatMs(val) }], dot);

      const lab = svgEl("text", { class: "value-label", x, y: cy - 11, "text-anchor": "middle" });
      lab.textContent = formatMs(val);
      svg.appendChild(lab);
    });
  });

  host.appendChild(svg);

  const legend = document.createElement("div");
  legend.className = "legend-row";
  legend.appendChild(legendItem(blend(COLORS.textMuted, "#ffffff", 0.55), "p50 (lighter)"));
  legend.appendChild(legendItem(COLORS.textMuted, "p95 (darker)"));
  host.appendChild(legend);
}

/* ---------------- per-tag heatmap ---------------- */

function sequentialTint(v) {
  const alpha = 0.08 + v * 0.72;
  const rgb = hexToRgb(COLORS.series1);
  return `rgba(${rgb.r}, ${rgb.g}, ${rgb.b}, ${alpha.toFixed(3)})`;
}

function renderHeatmap(tagsData) {
  const host = document.getElementById("chart-heatmap");
  host.innerHTML = "";

  const tags = tagsData.tags || [];
  const rows = MODEL_ORDER.map((key) => tagsData.models.find((m) => m.model === key)).filter(Boolean);

  if (!tags.length || !rows.length) {
    const note = document.createElement("div");
    note.className = "chart-empty-note";
    note.textContent = "No tag data yet.";
    host.appendChild(note);
    return;
  }

  const cellW = 60, cellH = 34;
  const padL = 92, padT = 58, padR = 8, padB = 8;
  const W = padL + cellW * tags.length + padR;
  const H = padT + cellH * rows.length + padB;

  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Per-tag accuracy heatmap" });

  tags.forEach((tag, j) => {
    const x = padL + cellW * j + cellW / 2;
    const lab = svgEl("text", { class: "axis-label", x: 0, y: 0, transform: `translate(${x}, ${padT - 6}) rotate(-30)`, "text-anchor": "start" });
    lab.textContent = tag;
    svg.appendChild(lab);
  });

  rows.forEach((m, i) => {
    const y = padT + cellH * i;
    const rlabel = svgEl("text", { class: "axis-label", x: padL - 10, y: y + cellH / 2 + 4, "text-anchor": "end" });
    rlabel.textContent = SHORT_NAMES[m.model] || m.model;
    svg.appendChild(rlabel);

    tags.forEach((tag, j) => {
      const x = padL + cellW * j;
      const val = !m.insufficient_data && m.per_tag_accuracy ? m.per_tag_accuracy[tag] : null;
      const rect = svgEl("rect", { x: x + 1, y: y + 1, width: cellW - 2, height: cellH - 2, rx: 3, ry: 3 });

      if (val === null || val === undefined) {
        rect.setAttribute("fill", "rgba(255,255,255,0.03)");
        svg.appendChild(rect);
        const na = svgEl("text", { class: "heatmap-empty-text", x: x + cellW / 2, y: y + cellH / 2 + 4, "text-anchor": "middle" });
        na.textContent = "—";
        svg.appendChild(na);
      } else {
        rect.setAttribute("fill", sequentialTint(val));
        svg.appendChild(rect);
        const txt = svgEl("text", { class: "heatmap-cell-text", x: x + cellW / 2, y: y + cellH / 2 + 4, "text-anchor": "middle" });
        txt.textContent = Math.round(val * 100) + "%";
        svg.appendChild(txt);
        const hit = svgEl("rect", { class: "hit-area", x, y, width: cellW, height: cellH });
        svg.appendChild(hit);
        attachTooltip(hit, `${DISPLAY_NAMES[m.model] || m.model} — ${tag}`, [{ label: "accuracy", value: (val * 100).toFixed(1) + "%" }]);
      }
    });
  });

  host.appendChild(svg);
}

/* ---------------- failure drill-down ---------------- */

// Model the drill-down opens on. Landing on "fake" (the deliberately-
// fallible offline baseline) made the failure view read as "this whole
// project is broken" to a first-time visitor. Opening on the strongest
// real model instead tells the true story: even the top model trips on
// these traps. Fake stays selectable, just not the default.
const DEFAULT_DRILLDOWN_MODEL = "openrouter_claude_opus";

// Plain-English gloss of what makes each tag hard - the tag name alone
// (e.g. "brand_trap") doesn't tell a first-time visitor why an example is
// a good test case. Sourced from the dataset's own design notes
// (data/tasks/parts_extraction.jsonl).
const TAG_DESCRIPTIONS = {
  easy: "clean listing, no trap — a baseline sanity check",
  brand_trap: "a vehicle brand is named for fit/compatibility, not the part's own brand",
  multilingual: "two languages mixed in one listing (e.g. Turkish + German)",
  missing_field: "a field is genuinely unstated — correct answer is null/unknown, not a guess",
  no_partnumber: "no part number is given — correct answer is null, not an invented code",
  ambiguous: "wording doesn't clearly signal one value — the model shouldn't over-infer",
  noisy_format: "shouting caps, emoji, typos, or scattered punctuation obscuring the text",
};

// English gloss of the non-English jargon in each example's input_text, so
// an international reader can see why the phrase is hard without the
// dataset itself being translated (the multilingual text stays as-is - see
// data/tasks/parts_extraction.jsonl). Keyed by example id; English-language
// examples (parts_002/013/022/026/029/032) are intentionally absent.
const INPUT_GLOSSES = {
  parts_001: "front brake discs, Brembo, new, unused. Part number 09.A455.11",
  parts_003: "Sachs clutch kit for Audi A4 B8, original Sachs, sealed box. Code 3000 990 073",
  parts_004: "BMW E90 320d turbo, pulled part, works fine",
  parts_005: "Golf 7 rear shock absorber, Sachs brand, lightly used but sound",
  parts_006: "original alternator for Opel Astra J, 140A, Valeo, used, top condition. (TR aside: 'runs clean')",
  parts_007: "URGENT SALE!!! Mercedes Vito front shock absorber set, used/original, room to negotiate",
  parts_008: "Febi Bilstein control arm, box opened but never installed, VW Passat B6",
  parts_009: "Mercedes W204 timing chain complete set, febi, part no. A2710500011, like-new",
  parts_010: "Ford Focus Continental timing belt kit, new, in original packaging",
  parts_011: "Bosch sensor, Passat 1.9 TDI, pulled/used, no. 0281002216",
  parts_012: "Hella headlight, right front, BMW E39, original, lightly used, no scratches",
  parts_014: "Mahle oil filter OX 371D, fits VW/Audi 2.0 TDI",
  parts_015: "Brembo brake disc front set, for BMW F30, brand new, code 09.C395.13",
  parts_016: "Renault Clio 4 water pump, new, with warranty",
  parts_017: "clean Sachs clutch kit, Audi A3 8P, original, great deal",
  parts_018: "TRW brake pads (Bosch-equivalent), Opel Insignia front, new, GDB1958",
  parts_019: "water pump SKF for BMW N47, part no. VKPC88418, used, works flawlessly",
  parts_020: "shock absorber for sale",
  parts_021: "Mercedes Sprinter headlight complete front panel, Hella, damaged/glass cracked, part number unknown",
  parts_023: "air filter (said three ways: DE/EN/TR), Mann C25114, Audi A6 4F, brand new",
  parts_024: "Valeo clutch + flywheel kit, Fiat Egea 1.6 MJet, pulled at 40k km, no. 826861",
  parts_025: "front brake pads BMW E60, Brembo, good condition, honestly no idea if new or used",
  parts_027: "Valeo clutch, new and sealed in original packaging, part number 826704",
  parts_028: "Hella headlight, right front, new, product code 1EL354833021",
  parts_030: "Sachs rear shock absorber, new, item number 314875",
  parts_031: "NGK spark plug set, new in sealed box, code BKR6E-11",
  parts_033: "Febi Bilstein brake disc, used, 80,000 km driven, part number 24408",
};

function tagsCell(tags) {
  const td = document.createElement("td");
  tags.forEach((tag) => {
    const pill = document.createElement("span");
    pill.className = "tag-pill";
    pill.textContent = tag;
    if (TAG_DESCRIPTIONS[tag]) pill.title = TAG_DESCRIPTIONS[tag];
    td.appendChild(pill);
  });
  return td;
}

function inputCell(f) {
  const td = document.createElement("td");
  td.className = "input-cell";
  const text = document.createElement("div");
  text.textContent = f.input_text;
  td.appendChild(text);

  const lang = f.expected_output && f.expected_output.language;
  const gloss = INPUT_GLOSSES[f.example_id];
  if (lang && lang !== "en" && gloss) {
    const g = document.createElement("div");
    g.className = "input-gloss";
    g.textContent = `(${gloss})`;
    td.appendChild(g);
  }
  return td;
}

// Reference values render muted throughout - this column is context, never
// the thing that's wrong.
function expectedBlock(expected) {
  const wrap = document.createElement("div");
  wrap.className = "extraction-block extraction-block-muted";
  Object.entries(expected).forEach(([field, val]) => {
    const line = document.createElement("div");
    const label = document.createElement("span");
    label.className = "field-name";
    label.textContent = field + ": ";
    const value = document.createElement("span");
    value.textContent = val === null ? "null" : String(val);
    line.appendChild(label);
    line.appendChild(value);
    wrap.appendChild(line);
  });
  return wrap;
}

// Matching fields dim so the eye skips them; the wrong field(s) render red
// with the expected value inline, so the actual error is scannable without
// reading all five fields.
function predictedDiffBlock(f) {
  const wrap = document.createElement("div");
  wrap.className = "extraction-block";
  if (!f.is_valid) {
    const invalid = document.createElement("div");
    invalid.className = "field-mismatch-value";
    invalid.textContent = "INVALID JSON";
    wrap.appendChild(invalid);
    const raw = document.createElement("div");
    raw.className = "extraction-block-muted";
    raw.textContent = f.raw_response_text || "(empty)";
    wrap.appendChild(raw);
    return wrap;
  }
  Object.entries(f.predicted_output).forEach(([field, val]) => {
    const correct = !f.field_correct || f.field_correct[field];
    const line = document.createElement("div");
    line.className = "field-line";
    const label = document.createElement("span");
    label.className = "field-name";
    label.textContent = field + ": ";
    line.appendChild(label);
    const value = document.createElement("span");
    value.className = correct ? "field-match-value" : "field-mismatch-value";
    value.textContent = val === null ? "null" : String(val);
    line.appendChild(value);
    if (!correct) {
      const hint = document.createElement("span");
      hint.className = "field-expected-hint";
      const expVal = f.expected_output ? f.expected_output[field] : undefined;
      hint.textContent = ` (expected: ${expVal === null ? "null" : String(expVal)})`;
      line.appendChild(hint);
    }
    wrap.appendChild(line);
  });
  return wrap;
}

function groupFailuresByExample(failures) {
  const order = [];
  const byId = new Map();
  failures.forEach((f) => {
    if (!byId.has(f.example_id)) {
      byId.set(f.example_id, []);
      order.push(f.example_id);
    }
    byId.get(f.example_id).push(f);
  });
  return order.map((id) => byId.get(id));
}

// Runs "disagree" when they didn't fail the same way - different predicted
// output, validity, or raw text. Identical failures across runs have
// nothing more to show, so only disagreeing groups get an expand toggle.
function runsDisagree(group) {
  if (group.length < 2) return false;
  const key = (f) => JSON.stringify([f.is_valid, f.predicted_output, f.raw_response_text]);
  const first = key(group[0]);
  return group.some((f) => key(f) !== first);
}

function renderFailureGroup(group, attemptsTotal) {
  const rep = group[0];
  const tr = document.createElement("tr");
  tr.className = "group-summary-row";

  const tdEx = document.createElement("td");
  tdEx.className = "example-cell";
  const idLine = document.createElement("div");
  idLine.className = "example-id-line";
  const idText = document.createElement("span");
  idText.textContent = rep.example_id;
  idLine.appendChild(idText);
  const badge = document.createElement("span");
  badge.className = "run-badge";
  badge.textContent = `failed ${group.length}/${attemptsTotal} run${attemptsTotal === 1 ? "" : "s"}`;
  idLine.appendChild(badge);
  tdEx.appendChild(idLine);

  const disagree = runsDisagree(group);
  const detailRows = [];
  if (disagree) {
    const toggleBtn = document.createElement("button");
    toggleBtn.type = "button";
    toggleBtn.className = "drilldown-toggle";
    toggleBtn.textContent = "▸ runs disagree — expand";
    tdEx.appendChild(toggleBtn);

    group.forEach((f) => {
      const dr = document.createElement("tr");
      dr.className = "group-detail-row d-none";
      const tdRun = document.createElement("td");
      tdRun.colSpan = 3;
      tdRun.className = "run-index-cell";
      tdRun.textContent = `↳ run ${f.run_index}`;
      dr.appendChild(tdRun);
      const tdE2 = document.createElement("td");
      tdE2.appendChild(expectedBlock(f.expected_output));
      dr.appendChild(tdE2);
      const tdP2 = document.createElement("td");
      tdP2.appendChild(predictedDiffBlock(f));
      dr.appendChild(tdP2);
      detailRows.push(dr);
    });

    let expanded = false;
    toggleBtn.addEventListener("click", () => {
      expanded = !expanded;
      toggleBtn.textContent = expanded ? "▾ runs disagree — collapse" : "▸ runs disagree — expand";
      detailRows.forEach((r) => r.classList.toggle("d-none", !expanded));
    });
  }

  tr.appendChild(tdEx);
  tr.appendChild(tagsCell(rep.tags));
  tr.appendChild(inputCell(rep));
  const tdExpected = document.createElement("td");
  tdExpected.appendChild(expectedBlock(rep.expected_output));
  tr.appendChild(tdExpected);
  const tdPredicted = document.createElement("td");
  tdPredicted.appendChild(predictedDiffBlock(rep));
  tr.appendChild(tdPredicted);

  return [tr, ...detailRows];
}

function renderTagLegend(failures) {
  const seen = new Set();
  failures.forEach((f) => f.tags.forEach((t) => seen.add(t)));
  if (!seen.size) return null;

  const legend = document.createElement("div");
  legend.className = "trap-legend";
  [...seen].sort().forEach((tag) => {
    if (!TAG_DESCRIPTIONS[tag]) return;
    const item = document.createElement("span");
    item.className = "trap-legend-item";
    const tagName = document.createElement("span");
    tagName.className = "trap-legend-tag";
    tagName.textContent = tag;
    item.appendChild(tagName);
    item.appendChild(document.createTextNode(" — " + TAG_DESCRIPTIONS[tag]));
    legend.appendChild(item);
  });
  return legend;
}

async function loadFailures(model) {
  const summaryEl = document.getElementById("drilldown-summary");
  const bodyEl = document.getElementById("drilldown-body");
  summaryEl.textContent = "loading…";
  bodyEl.innerHTML = "";

  const data = await fetchJSON(`/api/model/${encodeURIComponent(model)}/failures`);

  summaryEl.innerHTML = "";
  const line = document.createElement("div");
  line.textContent = `${data.num_failures} of ${data.num_attempted} attempted call(s) scored wrong (${data.num_calls} total, incl. API errors).`;
  summaryEl.appendChild(line);
  if (data.insufficient_data) {
    const warn = document.createElement("span");
    warn.className = "insufficient-note";
    warn.textContent = `Note: only ${data.num_attempted}/${data.num_calls} calls succeeded for this model — the rows below are drawn from a sparse sample, not representative of overall behavior.`;
    summaryEl.appendChild(warn);
  }
  const legend = renderTagLegend(data.failures);
  if (legend) summaryEl.appendChild(legend);

  if (!data.failures.length) {
    const tr = document.createElement("tr");
    const td = document.createElement("td");
    td.colSpan = 5;
    td.className = "chart-empty-note";
    td.textContent = data.num_attempted ? "No failures — every attempted call scored fully correct." : "No successful calls to show.";
    tr.appendChild(td);
    bodyEl.appendChild(tr);
    return;
  }

  const attemptsPerExample = data.attempts_per_example || {};
  groupFailuresByExample(data.failures).forEach((group) => {
    const attemptsTotal = attemptsPerExample[group[0].example_id] || group.length;
    renderFailureGroup(group, attemptsTotal).forEach((tr) => bodyEl.appendChild(tr));
  });
}

function setupDrilldown(models) {
  const select = document.getElementById("drilldown-select");
  select.innerHTML = "";
  const available = MODEL_ORDER.filter((key) => models.some((m) => m.model === key));
  available.forEach((key) => {
    const opt = document.createElement("option");
    opt.value = key;
    opt.textContent = DISPLAY_NAMES[key] || key;
    select.appendChild(opt);
  });
  select.addEventListener("change", () => loadFailures(select.value));
  if (!available.length) return;
  const defaultModel = available.includes(DEFAULT_DRILLDOWN_MODEL) ? DEFAULT_DRILLDOWN_MODEL : available[0];
  select.value = defaultModel;
  loadFailures(defaultModel);
}

/* ---------------- run header + init ---------------- */

function renderRunMeta(data) {
  // Each model can come from its OWN latest run_id (see src/api.py's
  // latest_run_id_per_model) - e.g. Phase 5 added 3 paid models in a
  // separate invocation from the original 4, so there is no longer one
  // single "the run" to show. Summarize as a count of distinct run_ids
  // instead of a single id badge.
  const el = document.getElementById("run-meta");
  el.innerHTML = "";
  const runIds = Object.values(data.run_ids || {});
  const distinctRunIds = [...new Set(runIds)];

  const runLine = document.createElement("div");
  const badge = document.createElement("span");
  badge.className = "badge-run";
  badge.textContent = distinctRunIds.length
    ? `${distinctRunIds.length} run${distinctRunIds.length === 1 ? "" : "s"} combined`
    : "no run yet";
  runLine.appendChild(badge);
  el.appendChild(runLine);

  const infoLine = document.createElement("div");
  let text = `${data.num_examples} examples`;
  if (data.latest_generated_at) {
    text += ` · latest data ${new Date(data.latest_generated_at).toLocaleString()}`;
  }
  infoLine.textContent = text;
  el.appendChild(infoLine);
}

async function init() {
  let modelsData, tagsData;
  try {
    [modelsData, tagsData] = await Promise.all([fetchJSON("/api/models"), fetchJSON("/api/tags")]);
  } catch (err) {
    const empty = document.getElementById("empty-state");
    empty.classList.remove("d-none");
    empty.querySelector("p").textContent = "Failed to load data from the API: " + err.message;
    return;
  }

  if (!modelsData.models.length) {
    document.getElementById("empty-state").classList.remove("d-none");
    return;
  }

  document.getElementById("dashboard-content").classList.remove("d-none");
  renderRunMeta(modelsData);

  state.models = modelsData.models;
  renderTradeoffTable(state.models);
  renderScatter(state.models);
  renderEasyHard(state.models);
  renderLatency(state.models);
  renderHeatmap(tagsData);
  setupDrilldown(state.models);
}

document.addEventListener("DOMContentLoaded", init);
