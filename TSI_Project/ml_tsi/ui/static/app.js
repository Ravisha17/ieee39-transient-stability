/* IEEE 39-bus transient-stability predictor – single-page front end (no framework, works offline). */
(() => {
  "use strict";

  // ---------------------------------------------------------------- helpers
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const SVGNS = "http://www.w3.org/2000/svg";
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const cssVar = n => getComputedStyle(document.documentElement).getPropertyValue(n).trim();
  const COLOR = () => ({ stable: cssVar("--stable"), marginal: cssVar("--marginal"),
                         unstable: cssVar("--unstable"), neutral: cssVar("--neutral") });
  const INK = () => ({ ink: cssVar("--ink"), dim: cssVar("--text-dim"), faint: cssVar("--text-faint"), track: cssVar("--gauge-track") });
  const pct = (p, d = 1) => (p >= 0.9995 ? "100" : (p * 100).toFixed(d)) + "%";
  const nums = s => (String(s).match(/\d+/g) || []).map(Number);
  const easeOut = t => 1 - Math.pow(1 - t, 3);
  // colour key of a generator result: reference machine and tripped (out-of-service) units are neutral
  const visLevel = g => (g.reference || g.tripped ? "neutral" : g.flag && g.level === "stable" ? "unstable" : g.level);
  // "G30 & G35 tripped" / "G33 & G34 islanded by the line trip" (grouped by reason)
  const excludedText = s => {
    const by = {};
    s.excluded.forEach(g => { const r = (s.excluded_reason || {})[g] || "tripped"; (by[r] = by[r] || []).push(g); });
    return Object.entries(by).map(([r, gs]) => `${gs.join(" & ")} ${r === "unit tripped" ? "tripped" : r}`).join("; ");
  };
  const fmtLoad = v => String(Math.round(+v * 10) / 10);      // 97.3, 100, 82.5
  const esc = s => String(s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

  function svgEl(tag, attrs = {}, parent) {
    const e = document.createElementNS(SVGNS, tag);
    for (const [k, v] of Object.entries(attrs)) if (v !== undefined && v !== null) e.setAttribute(k, v);
    if (parent) parent.appendChild(e);
    return e;
  }
  function store(key, val) {           // per-viewer convenience only; never required
    try { if (val === undefined) return localStorage.getItem(key); localStorage.setItem(key, val); } catch { return null; }
  }

  const DEFAULTS = { LoadLevel: 100, DispatchCategory: "D1", ContingencyType: "LINE_TRIP", ContingencyLocation: "LINE_16_19_1" };
  const CTYPE_UI = {
    LOAD_BUS_TRIP: { short: "Load trip", icon: '<path d="M4 6h16M12 6v9M8.5 12 12 15.5 15.5 12"/><path d="M15.5 18.5l4 4M19.5 18.5l-4 4"/>' },
    DOUBLE_LOAD_BUS_TRIP: { short: "2× Load trip", icon: '<path d="M3 5h18M8 5v8M5.5 10.5 8 13l2.5-2.5M16 5v8M13.5 10.5 16 13l2.5-2.5"/><path d="M10 17.5l4 4M14 17.5l-4 4"/>' },
    LINE_TRIP: { short: "Line fault", icon: '<path d="M2 12h6M16 12h6"/><circle cx="8" cy="12" r="1.4"/><circle cx="16" cy="12" r="1.4"/><path d="M13.5 3.5 9.5 11h4.5l-2.5 9.5"/>' },
    GEN_TRIP: { short: "Gen trip", icon: '<circle cx="11" cy="11" r="7.5"/><path d="M6.8 11c1.4-3 2.8-3 4.2 0s2.8 3 4.2 0"/><path d="M17 17.5l4 4M21 17.5l-4 4"/>' },
    DOUBLE_GEN_TRIP: { short: "2× Gen trip", icon: '<circle cx="7" cy="9" r="5"/><circle cx="17" cy="9" r="5"/><path d="M4.4 9c.9-2 1.7-2 2.6 0s1.7 2 2.6 0M14.4 9c.9-2 1.7-2 2.6 0s1.7 2 2.6 0"/><path d="M10 17l4 4M14 17l-4 4"/>' },
  };

  const state = {
    options: null, topo: null, metrics: null,
    inputs: { ...DEFAULTS },
    result: null,            // last /api/predict response
    pick: null,              // first element picked on the diagram for a double contingency
    busy: false, modalOpen: false, ready: false,
  };

  // ---------------------------------------------------------------- API
  async function api(path, opts) {
    let res;
    try { res = await fetch(path, opts); }
    catch { setServer(false); throw new Error("Cannot reach the prediction server – is the start_ui.bat window still open?"); }
    let body = null;
    try { body = await res.json(); } catch { /* not JSON */ }
    if (!res.ok) throw new Error((body && body.detail) || `Server error (${res.status})`);
    setServer(true);
    return body;
  }
  function setServer(ok) {
    const p = $("#server-pill");
    p.classList.toggle("ok", ok); p.classList.toggle("down", !ok);
    $("span", p).textContent = ok ? "model online" : "server offline";
  }
  setInterval(() => { fetch("/api/health").then(r => setServer(r.ok)).catch(() => setServer(false)); }, 5000);

  // ---------------------------------------------------------------- toast
  let toastTimer;
  function toast(msg, isError = false, ms = 3800) {
    const t = $("#toast");
    t.textContent = msg; t.classList.toggle("error", isError); t.classList.add("show");
    clearTimeout(toastTimer); toastTimer = setTimeout(() => t.classList.remove("show"), ms);
  }

  // ================================================================ INPUTS
  function locList(type = state.inputs.ContingencyType) { return (state.options.ContingencyLocation[type] || []); }
  function locInfo(loc) {
    for (const [t, list] of Object.entries(state.options.ContingencyLocation)) {
      const it = list.find(x => x.value === loc); if (it) return { type: t, ...it };
    }
    return null;
  }

  function buildInputs() {
    const o = state.options;
    // load slider
    const sl = $("#load-slider"), box = $("#load-value");
    sl.min = o.LoadLevel.min; sl.max = o.LoadLevel.max; sl.step = o.LoadLevel.step;
    box.min = o.LoadLevel.min; box.max = o.LoadLevel.max; box.step = o.LoadLevel.input_step;
    sl.addEventListener("input", () => { state.inputs.LoadLevel = +sl.value; onScenarioChange(); });
    // typed load level: any value inside the trained range (e.g. 97.3)
    const commitTyped = () => {
      const v = parseFloat(String(box.value).replace(",", "."));
      const { min, max } = o.LoadLevel;
      if (!Number.isFinite(v) || v < min || v > max) {
        toast(`Load level must be between ${min} and ${max} % (the range the model was trained on).`, true);
        box.value = fmtLoad(state.inputs.LoadLevel);
        return false;
      }
      state.inputs.LoadLevel = Math.round(v * 10) / 10;
      onScenarioChange();
      return true;
    };
    box.addEventListener("change", commitTyped);
    box.addEventListener("focus", () => box.select());
    box.addEventListener("keydown", e => {
      if (e.key === "Enter") { e.preventDefault(); e.stopPropagation(); if (commitTyped()) { box.blur(); runAssessment(); } }
      else if (e.key === "Escape") { box.value = fmtLoad(state.inputs.LoadLevel); box.blur(); }
    });
    $("#load-ticks").innerHTML = o.LoadLevel.values.map(v => `<span data-v="${v}">${v}</span>`).join("");
    $$("#load-ticks span").forEach(s => s.addEventListener("click", () => { sl.value = s.dataset.v; sl.dispatchEvent(new Event("input")); }));
    // dispatch
    $("#dispatch-group").innerHTML = o.DispatchCategory.map(d => `<button class="seg" data-v="${d}" role="radio">${d}</button>`).join("");
    $$("#dispatch-group .seg").forEach(b => b.addEventListener("click", () => { state.inputs.DispatchCategory = b.dataset.v; onScenarioChange(); }));
    // contingency type cards
    $("#ctype-group").innerHTML = o.ContingencyType.map(c => `
      <button class="ctype" data-v="${c.value}" role="radio" title="${esc(c.label)} – ${esc(c.description)} (${c.count} locations)">
        <svg viewBox="0 0 24 24">${CTYPE_UI[c.value].icon}</svg><span>${CTYPE_UI[c.value].short}</span></button>`).join("");
    $$("#ctype-group .ctype").forEach(b => b.addEventListener("click", () => setType(b.dataset.v)));
    buildCombo();
    $$("#presets .preset").forEach(b => b.addEventListener("click", () => {
      const [L, d, t, loc] = b.dataset.s.split("|");
      state.inputs = { LoadLevel: +L, DispatchCategory: d, ContingencyType: t, ContingencyLocation: loc };
      clearPick(); onScenarioChange();
      runAssessment();
    }));
    $("#run-btn").addEventListener("click", runAssessment);
    $("#random-btn").addEventListener("click", randomScenario);
    $("#reset-btn").addEventListener("click", resetScenario);
  }

  function syncInputs() {
    const i = state.inputs;
    const LL = state.options.LoadLevel, L = +i.LoadLevel;
    $("#load-slider").value = L;
    if (document.activeElement !== $("#load-value")) $("#load-value").value = fmtLoad(L);
    $("#load-mw").textContent = `${Math.round(LL.base_total_load_mw * L / 100).toLocaleString("en-US")} MW`;
    const onGrid = LL.values.includes(L);
    const below = Math.max(...LL.values.filter(v => v < L)), above = Math.min(...LL.values.filter(v => v > L));
    $$("#load-ticks span").forEach(s => {
      s.classList.toggle("on", +s.dataset.v === L);
      s.classList.toggle("near", !onGrid && (+s.dataset.v === below || +s.dataset.v === above));
    });
    const note = $("#load-note");
    note.classList.toggle("off", !onGrid);
    note.innerHTML = onGrid
      ? "Simulated level · type any value, e.g. 97.3"
      : `<b>Interpolated</b> between simulated ${below} % and ${above} %`;
    note.title = onGrid ? "This load level was simulated, so the result can be compared with the ground truth."
      : `No simulation exists at ${fmtLoad(L)} %. The model interpolates between the simulated levels; ` +
        `on load levels it never saw in training it scored macro F1 ${LL.unseen_level_f1.toFixed(3)}.`;
    $$("#dispatch-group .seg").forEach(b => { b.classList.toggle("active", b.dataset.v === i.DispatchCategory); b.setAttribute("aria-checked", b.dataset.v === i.DispatchCategory); });
    $$("#ctype-group .ctype").forEach(b => { b.classList.toggle("active", b.dataset.v === i.ContingencyType); b.setAttribute("aria-checked", b.dataset.v === i.ContingencyType); });
    const ct = state.options.ContingencyType.find(c => c.value === i.ContingencyType);
    $("#ctype-desc").textContent = ct ? `${ct.label}: ${ct.description}.` : "";
    $("#loc-count").textContent = `${locList().length} locations`;
    if (document.activeElement !== $("#loc-input")) $("#loc-input").value = i.ContingencyLocation;
    const info = locInfo(i.ContingencyLocation);
    $("#scenario-chip").innerHTML = [`Load ${fmtLoad(L)} %`, i.DispatchCategory, i.ContingencyType, i.ContingencyLocation]
      .map(esc).join('<span class="sep">·</span>') + (info ? `<span class="sep">—</span><span style="color:var(--text-dim)">${esc(info.label)}</span>` : "");
  }

  function setType(type, loc) {
    const changed = type !== state.inputs.ContingencyType;
    state.inputs.ContingencyType = type;
    const list = locList(type);
    if (loc) state.inputs.ContingencyLocation = loc;
    else if (changed || !list.some(x => x.value === state.inputs.ContingencyLocation)) state.inputs.ContingencyLocation = list[0].value;
    clearPick();
    onScenarioChange();
  }
  function setLocation(loc) {
    const info = locInfo(loc);
    if (!info) { toast(`${loc} is not one of the simulated contingency locations.`, true); return; }
    state.inputs.ContingencyType = info.type;
    state.inputs.ContingencyLocation = loc;
    clearPick();
    onScenarioChange();
  }

  function onScenarioChange() {
    syncInputs();
    highlightContingency();
    const r = state.result;
    if (r && !sameScenario(r.scenario, state.inputs)) resetGenColors();
  }
  const sameScenario = (a, b) => +a.LoadLevel === +b.LoadLevel && a.DispatchCategory === b.DispatchCategory && a.ContingencyLocation === b.ContingencyLocation;

  function randomScenario() {
    const o = state.options, pick = a => a[Math.floor(Math.random() * a.length)];
    const type = pick(o.ContingencyType).value;
    state.inputs = { LoadLevel: pick(o.LoadLevel.values), DispatchCategory: pick(o.DispatchCategory),
                     ContingencyType: type, ContingencyLocation: pick(locList(type)).value };
    clearPick(); onScenarioChange();
    toast("Random scenario selected – press Enter to assess.");
  }
  function resetScenario() {
    state.inputs = { ...DEFAULTS }; clearPick(); resetGenColors(); state.result = null;
    $("#last-result").innerHTML = "No assessment yet – choose a scenario and press <kbd>Enter</kbd>.";
    onScenarioChange();
  }

  // ---------------------------------------------------------------- searchable location combobox
  const combo = { hl: -1, items: [] };
  function buildCombo() {
    const box = $("#loc-combo"), input = $("#loc-input"), list = $("#loc-list");
    const open = () => { box.classList.add("open"); renderCombo(input.value === state.inputs.ContingencyLocation ? "" : input.value); };
    const close = () => { box.classList.remove("open"); input.value = state.inputs.ContingencyLocation; };
    input.addEventListener("focus", () => { input.select(); open(); });
    input.addEventListener("input", () => { box.classList.add("open"); renderCombo(input.value); });
    input.addEventListener("blur", () => setTimeout(close, 150));
    $("#loc-caret").addEventListener("mousedown", e => { e.preventDefault(); box.classList.contains("open") ? input.blur() : input.focus(); });
    input.addEventListener("keydown", e => {
      const isOpen = box.classList.contains("open");
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault(); if (!isOpen) open();
        combo.hl = Math.max(0, Math.min(combo.items.length - 1, combo.hl + (e.key === "ArrowDown" ? 1 : -1)));
        paintHl();
      } else if (e.key === "Enter") {
        e.preventDefault(); e.stopPropagation();
        if (isOpen && combo.items[combo.hl]) { chooseLoc(combo.items[combo.hl].value); input.blur(); }
        else { input.blur(); runAssessment(); }
      } else if (e.key === "Escape") { e.stopPropagation(); input.blur(); }
    });
    list.addEventListener("mousedown", e => {
      const li = e.target.closest("li[data-v]"); if (!li) return;
      e.preventDefault(); chooseLoc(li.dataset.v); input.blur();
    });
  }
  function chooseLoc(v) { state.inputs.ContingencyLocation = v; clearPick(); onScenarioChange(); }
  function renderCombo(q) {
    const toks = String(q).toLowerCase().split(/[^a-z0-9]+/).filter(Boolean);
    const all = locList();
    combo.items = all.filter(it => {
      const n = nums(it.value), hay = (it.value + " " + it.label).toLowerCase();
      return toks.every(t => /^\d+$/.test(t) ? n.includes(+t) : hay.includes(t));
    });
    combo.hl = Math.max(0, combo.items.findIndex(x => x.value === state.inputs.ContingencyLocation));
    $("#loc-list").innerHTML = combo.items.length
      ? combo.items.map((it, k) => `<li data-v="${it.value}" class="${it.value === state.inputs.ContingencyLocation ? "sel" : ""}" role="option"><code>${it.value}</code><small>${esc(it.label)}</small></li>`).join("")
      : `<li class="empty">No ${esc(state.inputs.ContingencyType)} location matches “${esc(q)}”</li>`;
    paintHl();
  }
  function paintHl() {
    $$("#loc-list li[data-v]").forEach((li, k) => li.classList.toggle("hl", k === combo.hl));
    const li = $$("#loc-list li[data-v]")[combo.hl];
    if (li) li.scrollIntoView({ block: "nearest" });
  }

  // ================================================================ DIAGRAM
  const D = { svg: null, pos: {}, branchEl: {}, busEl: {}, genEl: {}, overlay: null, adj: {} };

  function renderDiagram() {
    const L = window.IEEE39_LAYOUT, topo = state.topo;
    const svg = D.svg = $("#grid-svg");
    svg.setAttribute("viewBox", L.viewBox.join(" "));
    svg.innerHTML = "";
    const defs = svgEl("defs", {}, svg);
    for (const [id, col] of [["green", "--stable"], ["red", "--unstable"], ["amber", "--marginal"], ["cyan", "--accent"]]) {
      const f = svgEl("filter", { id: "glow-" + id, x: "-80%", y: "-80%", width: "260%", height: "260%" }, defs);
      svgEl("feGaussianBlur", { in: "SourceGraphic", stdDeviation: 3.2, result: "b" }, f);
      svgEl("feFlood", { "flood-color": cssVar(col), "flood-opacity": 0.85 }, f);
      svgEl("feComposite", { in2: "b", operator: "in", result: "g" }, f);
      const m = svgEl("feMerge", {}, f); svgEl("feMergeNode", { in: "g" }, m); svgEl("feMergeNode", { in: "SourceGraphic" }, m);
    }
    for (const [id, a, b] of [["gen-grad", "--gen-a", "--gen-b"], ["gen-ref-grad", "--gen-ref-a", "--gen-ref-b"]]) {
      const lg = svgEl("linearGradient", { id, x1: 0, y1: 0, x2: 1, y2: 1 }, defs);
      svgEl("stop", { offset: "0%", "stop-color": cssVar(a) }, lg);
      svgEl("stop", { offset: "100%", "stop-color": cssVar(b) }, lg);
    }
    for (const b of topo.buses) D.pos[b.id] = L.buses[String(b.id)];
    D.adj = {}; topo.buses.forEach(b => (D.adj[b.id] = []));
    topo.branches.forEach(br => { D.adj[br.from].push(br.to); D.adj[br.to].push(br.from); });

    const gW = svgEl("g", { class: "layer-wires" }, svg);
    const gB = svgEl("g", { class: "layer-buses" }, svg);
    const gG = svgEl("g", { class: "layer-gens" }, svg);
    D.overlay = svgEl("g", { class: "layer-overlay" }, svg);

    // branches
    for (const br of topo.branches) {
      const a = D.pos[br.from], b = D.pos[br.to];
      const pts = [[a.x, a.y], ...(L.routes[`${br.from}-${br.to}`] || []), [b.x, b.y]];
      const d = "M" + pts.map(p => p.join(" ")).join(" L");
      const g = svgEl("g", { class: "branch", "data-id": br.id }, gW);
      svgEl("path", { d, class: "wire" + (br.transformer ? " tf" : "") }, g);
      svgEl("path", { d, class: "flow" }, g);
      if (br.transformer) {
        const [m, ux, uy] = midpoint(pts);
        svgEl("circle", { cx: m[0] - ux * 4, cy: m[1] - uy * 4, r: 6.5, class: "tf-coil" }, g);
        svgEl("circle", { cx: m[0] + ux * 4, cy: m[1] + uy * 4, r: 6.5, class: "tf-coil" }, g);
      }
      svgEl("path", { d, class: "hit" }, g);
      br._pts = pts;
      D.branchEl[br.id] = g;
      bindHover(g, () => tipBranch(br));
      g.addEventListener("click", () => pickFromDiagram("line", br));
    }
    // buses
    const bw = L.busWidth;
    for (const bus of topo.buses) {
      const p = D.pos[bus.id];
      const g = svgEl("g", { class: "bus" + (bus.kind === "load" ? " loadbus" : bus.kind === "generator" ? " genbus" : ""), "data-bus": bus.id }, gB);
      const ld = p.load;
      if (bus.kind === "load" && ld) {
        const x = p.x + ld[0], s = ld[1] === "up" ? -1 : 1, y0 = p.y + 3.5 * s, y1 = p.y + 27 * s;
        svgEl("line", { x1: x, y1: y0, x2: x, y2: y1 - 6 * s, class: "load-arrow" }, g);
        svgEl("path", { d: `M${x - 5.5} ${y1 - 7 * s} L${x + 5.5} ${y1 - 7 * s} L${x} ${y1 + 1 * s} Z`, class: "load-head" }, g);
      }
      svgEl("rect", { x: p.x - bw / 2, y: p.y - 3.5, width: bw, height: 7, class: "bus-bar" }, g);
      svgEl("rect", { x: p.x - bw / 2 - 4, y: p.y - 10, width: bw + 8, height: 20, class: "bus-hit" }, g);
      const [dx, dy, anchor] = p.lbl || [-30, 5, "end"];
      const t = svgEl("text", { x: p.x + dx, y: p.y + dy, "text-anchor": anchor, class: "bus-label" }, g);
      t.textContent = bus.id;
      D.busEl[bus.id] = g;
      bindHover(g, () => tipBus(bus));
      g.addEventListener("click", () => pickFromDiagram("bus", bus));
    }
    // generators
    const off = L.genOffset, R = 17;
    for (const gen of topo.generators) {
      const p = D.pos[gen.bus], dir = gen.dir;
      const v = { up: [0, -1], down: [0, 1], left: [-1, 0], right: [1, 0] }[dir];
      const cx = p.x + v[0] * off, cy = p.y + v[1] * off;
      const g = svgEl("g", { class: "gen" + (gen.reference ? " ref" : ""), "data-gen": gen.id }, gG);
      const sx = v[0] ? p.x + v[0] * (bw / 2) : p.x;
      svgEl("line", { x1: sx, y1: p.y, x2: cx - v[0] * R, y2: cy - v[1] * R, class: "gen-stub" }, g);
      svgEl("circle", { cx, cy, r: R, class: "gen-pulse" }, g);
      svgEl("circle", { cx, cy, r: R, class: "gen-circle" }, g);
      svgEl("path", { d: `M${cx - 9} ${cy} c2.5 -9 6.5 -9 9 0 s6.5 9 9 0`, class: "gen-sine" }, g);
      const side = dir === "up" || dir === "down";
      const lx = side ? cx + R + 7 : cx, ly = side ? cy - 1 : cy - R - 8;
      const t = svgEl("text", { x: lx, y: ly, "text-anchor": side ? "start" : "middle", class: "gen-label" }, g);
      t.textContent = gen.id;
      const pr = svgEl("text", { x: lx, y: side ? cy + 14 : cy + R + 17, "text-anchor": side ? "start" : "middle", class: "gen-prob" }, g);
      gen._c = [cx, cy];
      D.genEl[gen.id] = { g, prob: pr };
      bindHover(g, () => tipGen(gen));
      g.addEventListener("click", () => pickFromDiagram("gen", gen));
    }
  }

  function midpoint(pts) {
    // midpoint by length along the polyline + unit direction of that segment
    let total = 0; const seg = [];
    for (let k = 1; k < pts.length; k++) { const l = Math.hypot(pts[k][0] - pts[k - 1][0], pts[k][1] - pts[k - 1][1]); seg.push(l); total += l; }
    let half = total / 2;
    for (let k = 1; k < pts.length; k++) {
      if (half <= seg[k - 1]) {
        const t = half / seg[k - 1], a = pts[k - 1], b = pts[k];
        return [[a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], (b[0] - a[0]) / seg[k - 1], (b[1] - a[1]) / seg[k - 1]];
      }
      half -= seg[k - 1];
    }
    return [pts[0], 1, 0];
  }
  function pointAt(pts, frac) {
    const a = pts[0], b = pts[pts.length - 1];
    return [a[0] + (b[0] - a[0]) * frac, a[1] + (b[1] - a[1]) * frac];
  }

  // ---------------------------------------------------------------- tooltips
  const tip = $("#tooltip");
  function bindHover(g, html) {
    g.addEventListener("mouseenter", e => { tip.innerHTML = html(); tip.classList.add("show"); moveTip(e); });
    g.addEventListener("mousemove", moveTip);
    g.addEventListener("mouseleave", () => tip.classList.remove("show"));
  }
  function moveTip(e) {
    const r = $("#diagram-wrap").getBoundingClientRect();
    let x = e.clientX - r.left + 16, y = e.clientY - r.top + 14;
    if (x + tip.offsetWidth > r.width - 6) x = e.clientX - r.left - tip.offsetWidth - 14;
    if (y + tip.offsetHeight > r.height - 6) y = e.clientY - r.top - tip.offsetHeight - 12;
    tip.style.left = x + "px"; tip.style.top = y + "px";
  }
  const lvl = () => state.inputs.LoadLevel;
  function tipBranch(br) {
    const kind = br.transformer ? "Transformer" : "Line";
    return `<b>${kind} ${br.from}–${br.to}</b><br><span class="tt-dim">Reactance x = ${br.x_pu.toFixed(4)} pu</span>` +
      `<div class="tt-act">Click → 3-phase fault + trip <code>${br.id}</code></div>`;
  }
  function tipBus(bus) {
    const nb = D.adj[bus.id].slice().sort((a, b) => a - b).join(", ");
    let s = `<b>Bus ${bus.id}</b> <span class="tt-dim">· ${bus.kind === "load" ? "load bus" : bus.kind === "generator" ? "generator terminal bus" : "network bus"}</span>`;
    if (bus.load_mw) s += `<br>Load ${bus.load_mw.toFixed(1)} MW @100 % → <b>${(bus.load_mw * lvl() / 100).toFixed(0)} MW</b> @${lvl()} %`;
    s += `<br><span class="tt-dim">Connected to bus ${nb}</span>`;
    if (bus.kind === "load") {
      const dbl = state.inputs.ContingencyType === "DOUBLE_LOAD_BUS_TRIP";
      s += `<div class="tt-act">Click → ${dbl ? (state.pick ? "2nd bus of the double load trip" : "1st bus of a double load trip") : `trip load <code>BUS_${bus.id}</code>`}</div>`;
    } else s += `<div class="tt-dim" style="margin-top:4px">Not a contingency location</div>`;
    return s;
  }
  function tipGen(gen) {
    let s = `<b>${gen.id}</b> <span class="tt-dim">· bus ${gen.bus} · ${gen.nominal_mw.toFixed(0)} MW nominal</span>`;
    if (gen.reference) return s + `<br>Reference machine (rotor-angle reference) – always stable, cannot be tripped.`;
    const r = state.result && state.result.generators.find(x => x.gen === gen.id);
    if (r && r.tripped) s += `<br><b>Tripped – ${esc(r.trip_reason || "out of service")}</b><br><span class="tt-dim">out of service, excluded from the stability verdict</span>`;
    else if (r) s += `<br>Last prediction: <b style="color:${COLOR()[r.level]}">${pct(r.probability)} → ${r.status}</b><br><span class="tt-dim">decision threshold ${r.threshold.toFixed(3)}</span>`;
    const dbl = state.inputs.ContingencyType === "DOUBLE_GEN_TRIP";
    return s + `<div class="tt-act">Click → ${dbl ? (state.pick ? "2nd unit of the double trip" : "1st unit of a double trip") : `trip <code>GEN_${gen.bus}</code>`}</div>`;
  }

  // ---------------------------------------------------------------- click-to-select on the diagram
  function pickFromDiagram(kind, obj) {
    if (kind === "line") return setLocation(obj.id);
    if (kind === "bus") {
      if (obj.kind !== "load") return toast(`Bus ${obj.id} carries no load – only the 12 load buses (${state.topo.load_buses.join(", ")}) can be tripped.`);
      if (state.inputs.ContingencyType === "DOUBLE_LOAD_BUS_TRIP") return pickPair("bus", obj.id, "BUS_");
      return setLocation(`BUS_${obj.id}`);
    }
    if (obj.reference) return toast("G39 is the reference machine – it is never tripped in the simulations.");
    if (state.inputs.ContingencyType === "DOUBLE_GEN_TRIP") return pickPair("gen", obj.bus, "GEN_");
    setLocation(`GEN_${obj.bus}`);
  }
  function pickPair(kind, id, prefix) {
    if (!state.pick || state.pick.kind !== kind) {
      clearPick(); state.pick = { kind, id };
      const el = kind === "bus" ? D.busEl[id] : D.genEl["G" + id].g;
      el.classList.add("pending");
      return toast(`${kind === "bus" ? "Bus" : "G"}${kind === "bus" ? " " : ""}${id} picked – click a second ${kind === "bus" ? "load bus" : "generator"}.`);
    }
    if (state.pick.id === id) { clearPick(); return; }
    const [a, b] = [state.pick.id, id].sort((x, y) => x - y);
    setLocation(`${prefix}${a}_${b}`);
  }
  function clearPick() { state.pick = null; $$(".pending", D.svg || document).forEach(e => e.classList.remove("pending")); }

  // ---------------------------------------------------------------- contingency highlight
  function highlightContingency() {
    if (!D.svg) return;
    $$(".faulted,.tripped,.islanded", D.svg).forEach(e => e.classList.remove("faulted", "tripped", "islanded"));
    D.overlay.innerHTML = "";
    const loc = state.inputs.ContingencyLocation, kind = loc.split("_")[0], n = nums(loc);
    const L = lvl(), info = locInfo(loc);
    let main = info ? info.label : loc, sub = "", sub2 = "";
    if (kind === "LINE") {
      const br = state.topo.branches.find(b => b.from === n[0] && b.to === n[1]);
      if (!br) return;
      D.branchEl[br.id].classList.add("faulted");
      const [m] = midpoint(br._pts);
      drawCross(...pointAt(br._pts, 0.18), 5); drawCross(...pointAt(br._pts, 0.82), 5);
      drawBolt(m[0], m[1], 1.35);
      sub = `3-phase fault, branch tripped after 0.3 s (x = ${br.x_pu.toFixed(4)} pu)`;
      // islanding: buses no longer connected to the reference machine G39
      const isl = islandedBuses(br.from, br.to);
      isl.forEach(b => D.busEl[b].classList.add("islanded"));
      // generators cut off by the line trip are effectively tripped (out of service)
      state.topo.generators.filter(gn => isl.has(gn.bus) && !gn.reference).forEach(gn => {
        D.genEl[gn.id].g.classList.add("tripped");
        drawCross(gn._c[0], gn._c[1], 13);
      });
      state.topo.branches.forEach(x => { if (x !== br && (isl.has(x.from) || isl.has(x.to))) D.branchEl[x.id].classList.add("islanded"); });
      if (isl.size) {
        const gens = [...isl].filter(b => b >= 30).map(b => "G" + b);
        sub2 = `Islands bus ${[...isl].join(", ")}${gens.length ? ` (${gens.join(", ")})` : ""} from G39`;
      }
    } else if (kind === "BUS") {
      let mw = 0;
      n.forEach(b => {
        const g = D.busEl[b], p = D.pos[b]; g.classList.add("tripped");
        const ld = p.load || [0, "down"], s = ld[1] === "up" ? -1 : 1;
        drawCross(p.x + ld[0], p.y + 17 * s, 7);
        drawBolt(p.x + 30, p.y - 22, 1.05);
        mw += (state.topo.buses.find(x => x.id === b).load_mw || 0) * L / 100;
      });
      sub = `${mw.toFixed(0)} MW of load disconnected at ${L} % loading`;
    } else if (kind === "GEN") {
      let mw = 0;
      n.forEach(id => {
        const gen = state.topo.generators.find(g => g.bus === id); const e = D.genEl[gen.id];
        e.g.classList.add("tripped");
        const [cx, cy] = gen._c;
        drawCross(cx, cy, 13);
        drawBolt(cx - 26, cy - 22, 1.0);
        mw += gen.nominal_mw;
      });
      sub = `Unit${n.length > 1 ? "s" : ""} disconnected (${mw.toFixed(0)} MW nominal)`;
    }
    drawCallout(loc, main, sub, sub2);
  }
  function drawCallout(loc, main, sub, sub2) {
    const [x, y] = window.IEEE39_LAYOUT.callout || [880, 760];
    const g = svgEl("g", {}, D.overlay);
    const box = svgEl("rect", { x, y, rx: 10, height: sub2 ? 76 : 60, class: "cont-box" }, g);
    const b = svgEl("g", { transform: `translate(${x + 15} ${y + 15}) scale(0.62)` }, g);
    svgEl("path", { d: "M1 -11 L-8 2 H-1 L-2.5 11 L7.5 -2.5 H0.5 Z", class: "bolt" }, b);
    const t0 = svgEl("text", { x: x + 26, y: y + 19, class: "cont-title" }, g); t0.textContent = "CONTINGENCY";
    const t1 = svgEl("text", { x: x + 12, y: y + 38, class: "cont-main" }, g); t1.textContent = `${loc}  ·  ${main}`;
    const t2 = svgEl("text", { x: x + 12, y: y + 53, class: "cont-sub" }, g); t2.textContent = sub;
    let w = Math.max(t1.getComputedTextLength(), t2.getComputedTextLength());
    if (sub2) { const t3 = svgEl("text", { x: x + 12, y: y + 69, class: "cont-sub warn" }, g); t3.textContent = sub2; w = Math.max(w, t3.getComputedTextLength()); }
    box.setAttribute("width", w + 24);
    const vbW = window.IEEE39_LAYOUT.viewBox[2];                 // keep the callout inside the drawing
    if (x + w + 24 > vbW - 4) g.setAttribute("transform", `translate(${vbW - 4 - (x + w + 24)} 0)`);
  }
  function islandedBuses(a, b) {
    const seen = new Set([39]), q = [39];
    while (q.length) {
      const u = q.shift();
      for (const v of D.adj[u]) {
        if ((u === a && v === b) || (u === b && v === a)) continue;
        if (!seen.has(v)) { seen.add(v); q.push(v); }
      }
    }
    return new Set(state.topo.buses.map(x => x.id).filter(x => !seen.has(x)));
  }
  function drawCross(x, y, s) {
    svgEl("path", { d: `M${x - s} ${y - s} L${x + s} ${y + s} M${x + s} ${y - s} L${x - s} ${y + s}`, class: "cross" }, D.overlay);
  }
  function drawBolt(x, y, s) {
    const g = svgEl("g", { transform: `translate(${x} ${y}) scale(${s})` }, D.overlay);
    svgEl("path", { d: "M1 -11 L-8 2 H-1 L-2.5 11 L7.5 -2.5 H0.5 Z", class: "bolt" }, g);
  }

  // ---------------------------------------------------------------- result colouring
  function applyResult(res) {
    state.coloured = true;
    Object.values(D.branchEl).forEach(b => b.classList.remove("res-stable", "res-marginal", "res-unstable"));
    for (const g of res.generators) {
      const e = D.genEl[g.gen]; if (!e) continue;
      e.g.classList.remove("res-stable", "res-marginal", "res-unstable");
      if (g.reference) { e.prob.textContent = "ref"; e.prob.style.opacity = 0.7; e.prob.style.fill = cssVar("--text-dim"); continue; }
      if (g.tripped) {                                  // out of service: no prediction shown, branch not coloured
        e.prob.textContent = "OFF"; e.prob.style.opacity = 0.85; e.prob.style.fill = cssVar("--text-dim"); continue;
      }
      e.prob.style.opacity = ""; e.prob.style.fill = "";
      void e.g.getBBox();                               // restart pulse animation
      const cls = "res-" + (g.flag && g.level === "stable" ? "unstable" : g.level);
      e.g.classList.add(cls);
      // colour the branch(es) that connect this generator's bus to the grid (its step-up transformer)
      state.topo.branches.filter(b => b.from === g.bus || b.to === g.bus)
        .forEach(b => D.branchEl[b.id].classList.add(cls));
      e.prob.textContent = pct(g.probability, 0);
    }
    const s = res.system;
    $("#last-result").innerHTML = `Last assessment: <b class="${s.flag ? "unstable" : "stable"}">SYSTEM ${s.status}</b> · ` +
      `${s.n_unstable} of ${s.n_modelled} generators unstable` +
      `${s.excluded.length ? ` (${s.excluded.join(", ")} off)` : ""} · P(any) = ${pct(s.probability)} <a id="reopen">open result</a>`;
    $("#reopen").addEventListener("click", () => { applyResult(state.result); openModal(state.result); });
  }
  function resetGenColors() {
    state.coloured = false;
    Object.values(D.branchEl).forEach(b => b.classList.remove("res-stable", "res-marginal", "res-unstable"));
    Object.values(D.genEl).forEach(e => { e.g.classList.remove("res-stable", "res-marginal", "res-unstable"); e.prob.textContent = ""; e.prob.style.opacity = ""; e.prob.style.fill = ""; });
  }
  async function sweepGenerators() {   // "Show on diagram": ripple through the generators
    for (const e of Object.values(D.genEl)) {
      const c = $(".gen-circle", e.g);
      c.animate([{ transform: "scale(1)" }, { transform: "scale(1.45)" }, { transform: "scale(1)" }],
                { duration: 420, easing: "ease-out" }).onfinish = null;
      c.style.transformBox = "fill-box"; c.style.transformOrigin = "center";
      await sleep(70);
    }
  }

  // ================================================================ RUN
  async function runAssessment() {
    if (!state.ready) return toast("Still connecting to the prediction server – please wait a moment.", true);
    if (state.busy) return;
    const i = state.inputs;
    if (!locList(i.ContingencyType).some(x => x.value === i.ContingencyLocation)) {
      return toast(`Please choose a valid ${i.ContingencyType} location.`, true);
    }
    state.busy = true; $("#run-btn").disabled = true;
    const ov = $("#loading"), steps = $$("#loader-steps li");
    steps.forEach(s => s.classList.remove("done"));
    ov.classList.add("show");
    const timers = steps.map((s, k) => setTimeout(() => s.classList.add("done"), 220 + k * 260));
    try {
      const [res] = await Promise.all([
        api("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(i) }),
        sleep(950),
      ]);
      state.result = res;
      steps.forEach(s => s.classList.add("done"));
      await sleep(120);
      ov.classList.remove("show");
      applyResult(res);
      openModal(res);
    } catch (e) {
      ov.classList.remove("show");
      toast(e.message, true, 6000);
    } finally {
      timers.forEach(clearTimeout);
      state.busy = false; $("#run-btn").disabled = false;
    }
  }

  // ================================================================ MODAL
  function openModal(res) {
    const C = COLOR(), s = res.system, sc = res.scenario;
    const m = $("#modal-card");
    m.classList.toggle("unstable", !!s.flag); m.classList.toggle("stable", !s.flag);
    $("#modal-scenario").innerHTML =
      [`Load ${fmtLoad(sc.LoadLevel)} %${sc.simulated_level ? "" : " (interpolated)"}`, sc.DispatchCategory, sc.ContingencyType, sc.ContingencyLocation].map(t => `<span class="chip">${esc(t)}</span>`).join("") +
      `<span class="chip" style="opacity:.8">${sc.TotalLoadMW.toLocaleString("en-US")} MW total load</span>` +
      `<span class="chip red">${esc(sc.location_label)}</span>`;
    drawBigGauge(s);
    const ban = $("#status-banner");
    ban.className = "status-banner " + (s.flag ? "unstable" : "stable");
    ban.textContent = s.flag ? "SYSTEM UNSTABLE ⚠️" : "SYSTEM STABLE ✅";
    void ban.offsetWidth;
    $("#status-sub").innerHTML = s.excluded.length
      ? `<b>${s.n_unstable}</b> of ${s.n_modelled} in-service generators predicted unstable` +
        `<div class="excluded-note">${excludedText(s)} – out of service, excluded from the verdict</div>`
      : `<b>${s.n_unstable}</b> of ${s.n_modelled} generators predicted unstable`;
    const predicted = res.generators.filter(g => !g.reference);   // G30–G38; G39 is the constant reference
    drawGenGauges(predicted, C);
    drawBars(predicted, C);
    drawTruth(res);
    $("#elapsed").textContent = `model inference ${res.elapsed_ms.toFixed(0)} ms`;
    $("#modal").classList.add("show"); $("#modal").setAttribute("aria-hidden", "false");
    state.modalOpen = true;
    setTimeout(() => $("#show-diagram").focus(), 50);
  }
  function closeModal(keepColours) {
    $("#modal").classList.remove("show"); $("#modal").setAttribute("aria-hidden", "true");
    state.modalOpen = false;
    if (!keepColours) resetGenColors();
    else sweepGenerators();
  }

  const polar = (cx, cy, r, deg) => [cx + r * Math.cos(deg * Math.PI / 180), cy + r * Math.sin(deg * Math.PI / 180)];
  function arcPath(cx, cy, r, a0, a1) {
    const [x0, y0] = polar(cx, cy, r, a0), [x1, y1] = polar(cx, cy, r, a1);
    return `M${x0.toFixed(2)} ${y0.toFixed(2)} A${r} ${r} 0 ${a1 - a0 > 180 ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
  }
  function tween(ms, delay, fn) {
    const t0 = performance.now() + delay;
    const step = now => { const t = Math.min(1, Math.max(0, (now - t0) / ms)); fn(easeOut(t)); if (t < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  }

  function drawBigGauge(s) {
    const svg = $("#big-gauge"); svg.innerHTML = "";
    const C = COLOR(), cx = 150, cy = 150, r = 118, thr = s.threshold, band = state.options.margin;
    const A = v => 180 + v * 180;                                     // value 0..1 -> angle (180 = left, 360 = right)
    const font = cssVar("--font"), K = INK();
    // coloured zones (faint)
    [[0, thr - band, C.stable], [thr - band, thr + band, C.marginal], [thr + band, 1, C.unstable]].forEach(([a, b, col]) =>
      svgEl("path", { d: arcPath(cx, cy, r, A(a), A(b)), stroke: col, "stroke-opacity": 0.18, "stroke-width": 22, fill: "none" }, svg));
    // ticks
    for (let k = 0; k <= 10; k++) {
      const [x0, y0] = polar(cx, cy, r - 18, A(k / 10)), [x1, y1] = polar(cx, cy, r - (k % 5 ? 23 : 28), A(k / 10));
      svgEl("line", { x1: x0, y1: y0, x2: x1, y2: y1, stroke: K.dim, "stroke-width": k % 5 ? 1 : 2, "stroke-opacity": 0.6 }, svg);
    }
    const col = C[s.flag && s.level === "stable" ? "unstable" : s.level];
    const val = svgEl("path", { d: arcPath(cx, cy, r, 180, 360), stroke: col, "stroke-width": 22, fill: "none", "stroke-linecap": "round",
                                pathLength: 100, "stroke-dasharray": "0 100", style: `filter: drop-shadow(0 0 8px ${col})` }, svg);
    // threshold marker
    const [tx0, ty0] = polar(cx, cy, r - 15, A(thr)), [tx1, ty1] = polar(cx, cy, r + 17, A(thr));
    svgEl("line", { x1: tx0, y1: ty0, x2: tx1, y2: ty1, stroke: K.ink, "stroke-width": 3, "stroke-linecap": "round" }, svg);
    const [lx, ly] = polar(cx, cy, r + 24, A(thr));
    const tl = svgEl("text", { x: lx, y: ly, fill: K.dim, "font-size": 10, "text-anchor": "middle", "font-family": font }, svg);
    tl.textContent = `threshold ${thr.toFixed(2)}`;
    // pointer (outer needle, keeps the centre free for the number)
    const ptr = svgEl("path", { d: `M${cx - 6} ${cy - r + 30} L${cx + 6} ${cy - r + 30} L${cx} ${cy - r + 8} Z`, fill: K.ink,
                                transform: `rotate(-90 ${cx} ${cy})`, style: `filter: drop-shadow(0 0 3px ${K.ink})` }, svg);
    const num = svgEl("text", { x: cx, y: cy - 22, "text-anchor": "middle", fill: K.ink, "font-size": 46, "font-weight": 800, "font-family": font }, svg);
    const cap = svgEl("text", { x: cx, y: cy + 2, "text-anchor": "middle", fill: K.dim, "font-size": 12, "font-family": font, "letter-spacing": 0.5 }, svg);
    cap.textContent = s.excluded.length ? "P(in-service unstable)" : "P(any generator unstable)";
    [["0%", 32], ["100%", 268]].forEach(([t, x]) => { const e = svgEl("text", { x, y: cy + 22, "text-anchor": "middle", fill: K.faint, "font-size": 11, "font-family": font }, svg); e.textContent = t; });
    tween(1300, 150, k => {
      const v = s.probability * k;
      val.setAttribute("stroke-dasharray", `${(v * 100).toFixed(2)} 100`);
      ptr.setAttribute("transform", `rotate(${-90 + v * 180} ${cx} ${cy})`);
      num.textContent = pct(v, v >= 0.995 || v < 0.1 ? 0 : 1);
    });
  }

  function drawGenGauges(gens, C) {
    const grid = $("#gauge-grid"); grid.innerHTML = "";
    const font = cssVar("--font"), K = INK();
    gens.forEach((g, k) => {
      const box = document.createElement("div"); box.className = "gmeter"; box.style.animationDelay = `${k * 45}ms`;
      const svg = svgEl("svg", { viewBox: "0 0 120 100", width: 120, height: 100 }, box);   // explicit size: needed by PNG export
      const cx = 60, cy = 54, r = 40, A = v => 135 + v * 270;
      svgEl("path", { d: arcPath(cx, cy, r, 135, 405), stroke: K.track, "stroke-width": 11, fill: "none", "stroke-linecap": "round" }, svg);
      const off = g.reference || g.tripped;            // no prediction to show
      const level = visLevel(g);
      const col = C[level];
      const arc = off ? null : svgEl("path", { d: arcPath(cx, cy, r, 135, 405), stroke: col, "stroke-width": 11, fill: "none", "stroke-linecap": "round",
                                  pathLength: 100, "stroke-dasharray": "0 100", style: `filter: drop-shadow(0 0 5px ${col})` }, svg);
      const num = svgEl("text", { x: cx, y: cy + 6, "text-anchor": "middle", fill: off ? K.dim : K.ink, "font-size": off ? 17 : 21, "font-weight": 800, "font-family": font }, svg);
      const cap = svgEl("text", { x: cx, y: cy + 21, "text-anchor": "middle", fill: K.dim, "font-size": 9, "font-family": font }, svg);
      cap.textContent = g.reference ? "reference" : g.tripped ? "out of service" : "P(unstable)";
      if (g.tripped) {
        num.textContent = "OFF";
        box.classList.add("tripped");
      } else if (!g.reference) {
        const [x0, y0] = polar(cx, cy, r - 9, A(g.threshold)), [x1, y1] = polar(cx, cy, r + 9, A(g.threshold));
        svgEl("line", { x1: x0, y1: y0, x2: x1, y2: y1, stroke: K.ink, "stroke-width": 2.5, "stroke-linecap": "round" }, svg);
        tween(1100, 200 + k * 70, t => {
          const v = g.probability * t;
          arc.setAttribute("stroke-dasharray", `${Math.max(0.01, v * 100).toFixed(2)} 100`);
          num.textContent = pct(v, 0);
        });
      } else num.textContent = "REF";
      const name = document.createElement("div"); name.className = "g-name"; name.textContent = g.gen;
      const st = document.createElement("div");
      st.className = "g-status " + (off ? "ref" : level);
      st.textContent = g.reference ? "ALWAYS STABLE" : g.tripped ? "TRIPPED" : g.status + (g.level === "marginal" ? " · marginal" : "");
      const note = document.createElement("div"); note.className = "g-note";
      note.textContent = g.reference ? "Reference machine – always stable"
        : g.tripped ? (g.trip_reason === "unit tripped" ? "Unit tripped – excluded" : "Islanded by line trip – excluded")
        : `threshold ${g.threshold.toFixed(2)}`;
      box.append(name, st, note);
      box.title = g.reference ? "G39 – reference machine (angle reference), always stable"
        : g.tripped ? `${g.gen} is disconnected by this contingency (${g.trip_reason}) – out of service, so it is excluded from the stability verdict. Raw model output: ${pct(g.probability)}.`
        : `${g.gen}: P(unstable) = ${pct(g.probability)}, threshold ${g.threshold.toFixed(3)}`;
      grid.appendChild(box);
    });
  }

  function drawBars(gens, C) {
    const el = $("#risk-bars");
    // in-service generators by risk; tripped units and the reference machine at the bottom
    const rank = g => (g.tripped ? -2 : g.reference ? -1 : g.probability);
    const sorted = gens.slice().sort((a, b) => rank(b) - rank(a));
    el.innerHTML = sorted.map(g => {
      const level = visLevel(g), off = g.reference || g.tripped;
      return `<div class="bar-row${g.tripped ? " tripped" : ""}" title="${g.gen}: ${g.tripped ? "tripped – out of service" : pct(g.probability)}${g.reference ? " (reference machine)" : g.tripped ? "" : ` · threshold ${g.threshold.toFixed(2)}`}">
        <span class="bn" style="color:${C[level]}">${g.gen}</span>
        <div class="bar-track"><div class="bar-fill" data-w="${off ? 0 : (g.probability * 100).toFixed(2)}" style="background:linear-gradient(90deg, ${C[level]}88, ${C[level]}); box-shadow:0 0 10px ${C[level]}88"></div>
          ${off ? "" : `<i class="bar-thr" style="left:calc(${(g.threshold * 100).toFixed(1)}% - 1px)"></i>`}</div>
        <span class="bv">${g.reference ? "ref" : g.tripped ? "tripped" : pct(g.probability)}</span></div>`;
    }).join("");
    requestAnimationFrame(() => requestAnimationFrame(() => $$(".bar-fill", el).forEach((b, k) => {
      b.style.transitionDelay = `${150 + k * 50}ms`; b.style.width = Math.max(0.6, +b.dataset.w) + "%";
    })));
  }

  function drawTruth(res) {
    const show = $("#truth-toggle").checked, body = $("#truth-body"), t = res.ground_truth;
    if (!show) { body.innerHTML = `<div class="truth-hidden">Simulation comparison hidden – toggle “show” to reveal the ground truth.</div>`; return; }
    const isRef = g => g.gen === "G39";                    // reference machine: not predicted, not compared
    const G = res.generators.filter(g => !isRef(g)), nLive = res.system.n_modelled;
    const lab = u => u ? `<span class="u">UNST</span>` : `<span class="s">STAB</span>`;
    const TRIP = `<span class="trip">TRIP</span>`;
    const simCell = g => g.tripped ? `<td>${TRIP}<div class="tsi">TSI ${g.tsi.toFixed(0)}</div></td>`
                                   : `<td>${lab(g.unstable)}<div class="tsi">TSI ${g.tsi.toFixed(0)}</div></td>`;
    const mlCell = g => `<td>${g.tripped ? TRIP : g.reference ? '<span class="s">STAB</span>' : lab(g.flag)}</td>`;
    const tripNote = res.system.excluded.length ? ` · ${excludedText(res.system)} (out of service, not compared)` : "";
    if (!t.available) {
      const nb = t.neighbours || [];
      if (!nb.length) { body.innerHTML = `<div class="truth-hidden">This scenario is not in the simulation dataset.</div>`; return; }
      const L = fmtLoad(res.scenario.LoadLevel);
      const rows = nb.map(n => `<tr><td>Sim @ ${fmtLoad(n.LoadLevel)} %</td>${n.generators.filter(g => !isRef(g)).map(simCell).join("")}</tr>`);
      const pred = `<tr><td>ML @ ${L} %</td>${G.map(mlCell).join("")}</tr>`;
      const lo = nb.find(n => n.LoadLevel < res.scenario.LoadLevel), hi = nb.find(n => n.LoadLevel > res.scenario.LoadLevel);
      const verdict = n => n ? `${fmtLoad(n.LoadLevel)} %: ${n.any_unstable ? `UNSTABLE (${n.n_unstable}/${nLive})` : "STABLE"}` : null;
      body.innerHTML = `
        <div class="truth-sub"><span class="truth-tag">No simulation at ${L} % load</span>nearest simulated levels shown for reference (dataset)${tripNote}</div>
        <table class="truth-table"><thead><tr><th></th>${G.map(g => `<th>${g.gen}</th>`).join("")}</tr></thead>
          <tbody>${lo ? rows[nb.indexOf(lo)] : ""}${pred}${hi ? rows[nb.indexOf(hi)] : ""}</tbody></table>
        <div class="match-line some" style="color:var(--text-dim);font-weight:600;font-size:.95rem">Interpolated prediction –
          simulation says ${[verdict(lo), verdict(hi)].filter(Boolean).join(" · ")}</div>`;
      return;
    }
    const cols = G.map(g => `<th>${g.gen}</th>`).join("");
    const pred = G.map(mlCell).join("");
    const TG = t.generators.filter(g => !isRef(g));
    const sim = TG.map(simCell).join("");
    const mt = TG.map(g => g.tripped ? `<td class="trip">–</td>` : `<td class="${g.match ? "ok" : "bad"}">${g.match ? "✔" : "✘"}</td>`).join("");
    const all = t.n_match === t.n_total;
    body.innerHTML = `
      <div class="truth-sub"><span class="truth-tag">Simulation ground truth (from dataset)</span>ScenarioID ${t.scenario_id} · unstable when TSI &lt; 0${tripNote}</div>
      <table class="truth-table"><thead><tr><th></th>${cols}</tr></thead>
        <tbody><tr><td>ML model</td>${pred}</tr><tr><td>Simulation</td>${sim}</tr><tr><td>Match</td>${mt}</tr></tbody></table>
      <div class="match-line ${all ? "all" : "some"}">${all ? "✔" : "≈"} Model matched simulation for ${t.n_match}/${t.n_total} ${res.system.excluded.length ? "in-service " : ""}generators
        <span style="font-weight:500;color:var(--text-dim);font-size:.9rem"> · system verdict ${t.system_match ? "agrees ✔" : "differs ✘"} (simulation: ${t.any_unstable ? "UNSTABLE" : "STABLE"})</span></div>`;
  }

  function download(name, blob) {
    const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); setTimeout(() => { URL.revokeObjectURL(a.href); a.remove(); }, 500);
  }
  const fileStem = () => { const s = state.result.scenario; return `stability_${s.LoadLevel}pct_${s.DispatchCategory}_${s.ContingencyLocation}`; };
  function exportJSON() { download(fileStem() + ".json", new Blob([JSON.stringify(state.result, null, 2)], { type: "application/json" })); }
  async function exportPNG() {
    if (typeof html2canvas !== "function") return exportJSON();
    const m = $("#modal-card"); m.classList.add("exporting");
    await sleep(60);                                     // let the "animations off" style apply
    const body = $(".modal-body", m); const old = [body.style.overflow, body.style.maxHeight, m.style.maxHeight];
    body.style.overflow = "visible"; m.style.maxHeight = "none";
    // html2canvas clips inline SVG unpredictably -> swap each SVG for an <img> of itself during capture
    const swaps = $$("svg", m).map(svg => {
      const r = svg.getBoundingClientRect(), img = new Image();
      img.width = r.width; img.height = r.height;
      img.src = "data:image/svg+xml;charset=utf-8," + encodeURIComponent(new XMLSerializer().serializeToString(svg));
      img.style.cssText = "display:block;margin:0 auto;";
      svg.parentNode.insertBefore(img, svg); svg.style.display = "none";
      return [svg, img];
    });
    await Promise.all(swaps.map(([, img]) => img.decode().catch(() => {})));
    try {
      const canvas = await html2canvas(m, { backgroundColor: cssVar("--bg-1") || "#0a1324", scale: 2, logging: false });
      canvas.toBlob(b => { download(fileStem() + ".png", b); toast("PNG exported."); }, "image/png");
    } catch (e) { toast("PNG export failed – exported JSON instead.", true); exportJSON(); }
    finally {
      swaps.forEach(([svg, img]) => { img.remove(); svg.style.display = ""; });
      [body.style.overflow, body.style.maxHeight, m.style.maxHeight] = old; m.classList.remove("exporting");
    }
  }

  function bindModal() {
    $("#modal-x").addEventListener("click", () => closeModal(false));
    $("#modal-close").addEventListener("click", () => closeModal(false));
    $("#show-diagram").addEventListener("click", () => closeModal(true));
    $("#modal").addEventListener("mousedown", e => { if (e.target.id === "modal") closeModal(true); });
    $("#export-json").addEventListener("click", exportJSON);
    $("#export-png").addEventListener("click", exportPNG);
    const tg = $("#truth-toggle");
    tg.checked = store("tsi.showTruth") !== "0";
    tg.addEventListener("change", () => { store("tsi.showTruth", tg.checked ? "1" : "0"); if (state.result) drawTruth(state.result); });
  }

  // ================================================================ MODEL INFO
  function renderInfo() {
    const M = state.metrics, f = v => (v == null ? "–" : v.toFixed(3));
    $$("[data-metric]").forEach(e => { const v = M.macro[e.dataset.metric]; if (v != null) e.textContent = v.toFixed(3); });
    const kpis = [["Macro F1", M.macro.f1, "G30–G38, hold-out"], ["Macro recall", M.macro.recall, "unstable class"],
                  ["Macro precision", M.macro.precision, "unstable class"], ["ROC-AUC", M.macro.roc_auc, "macro G30–G38"],
                  ["System F1", M.any.f1, "any generator unstable"], ["System recall", M.any.recall, "any generator unstable"]];
    $("#kpi-row").innerHTML = kpis.map(([l, v, s]) => `<div class="kpi"><div class="k-label">${l}</div><div class="k-value">${f(v)}</div><div class="k-sub">${s}</div></div>`).join("");
    $("#test-n").textContent = M.test_size ? `n = ${M.test_size} test scenarios (never seen in training)` : "";
    $("#pipeline").innerHTML = [
      ["4", "Four inputs only", "LoadLevel · DispatchCategory · ContingencyType · ContingencyLocation – no simulation outputs"],
      ["⌬", "Topology-aware featurizer", "IEEE-39 graph: hop &amp; electrical distance to each generator, islanding, post-fault reactance to G39, MW lost, load interactions"],
      ["Σ", "Gradient-boosting base learners", `<div class="model-chips">${M.base_learners.map(b => `<span class="chip">${esc(b)}</span>`).join("")}</div>`],
      ["⊕", "Decision-level fusion", "Per generator: soft voting (top-3 families) or logistic stacking (top-5) – whichever wins 5-fold CV"],
      ["⚖", "Per-generator thresholds", "Tuned on out-of-fold predictions → STABLE / UNSTABLE for G30–G38; G39 is the reference (always stable)"],
    ].map(([i, t, d]) => `<div class="pipe-step"><div class="pi">${i}</div><div><b>${t}</b><span>${d}</span></div></div>`).join("");
    $("#fusion-text").textContent = M.fusion;
    const rows = M.per_generator.map(r => `<tr><td><b>${r.gen}</b></td>
        <td>${esc(r.kind)}<div class="members">${r.members.map(esc).join(" + ")}</div></td>
        <td class="num">${f(r.threshold)}</td>
        <td class="num">${f(r.f1)}${r.f1 != null ? `<span class="f1bar" style="width:${Math.max(4, (r.f1 - 0.85) * 400)}px"></span>` : ""}</td>
        <td class="num">${f(r.recall)}</td><td class="num">${f(r.precision)}</td><td class="num">${f(r.roc_auc)}</td></tr>`).join("");
    $("#metrics-table").innerHTML = `<thead><tr><th>Gen</th><th>Final model (fusion)</th><th>Thr.</th><th>Test F1</th><th>Recall</th><th>Precision</th><th>ROC-AUC</th></tr></thead>
      <tbody>${rows}
      <tr class="macro"><td>Macro</td><td>G30–G38</td><td></td><td class="num">${f(M.macro.f1)}</td><td class="num">${f(M.macro.recall)}</td><td class="num">${f(M.macro.precision)}</td><td class="num">${f(M.macro.roc_auc)}</td></tr>
      <tr class="macro"><td>ANY</td><td>System (any unstable)</td><td class="num">${f(M.any.threshold)}</td><td class="num">${f(M.any.f1)}</td><td class="num">${f(M.any.recall)}</td><td class="num">${f(M.any.precision)}</td><td class="num">${f(M.any.roc_auc)}</td></tr></tbody>`;
    $("#plot-grid").innerHTML = M.plots.map(p => `<div class="plot" data-src="${p.url}" data-title="${esc(p.title)}"><img src="${p.url}" alt="${esc(p.title)}" loading="lazy"><div>${esc(p.title)}</div></div>`).join("");
    $$("#plot-grid .plot").forEach(p => p.addEventListener("click", () => {
      const lb = $("#lightbox"); $("img", lb).src = p.dataset.src; $(".lightbox-cap", lb).textContent = p.dataset.title; lb.classList.add("show");
    }));
    $("#lightbox").addEventListener("click", () => $("#lightbox").classList.remove("show"));
  }

  // ================================================================ VIEW / KEYS
  function showView(v) {
    $$(".tab").forEach(t => t.classList.toggle("active", t.dataset.view === v));
    $$(".view").forEach(e => e.classList.toggle("active", e.id === "view-" + v));
  }
  function syncThemeButton() {
    const dark = document.documentElement.dataset.theme === "dark";
    $("#theme-btn").textContent = dark ? "☀️" : "🌙";
    $("#theme-btn").title = `Switch to ${dark ? "light" : "dark"} theme (T)`;
  }
  function toggleTheme() {
    const root = document.documentElement, dark = root.dataset.theme !== "dark";
    if (dark) root.dataset.theme = "dark"; else delete root.dataset.theme;
    store("tsi.theme", dark ? "dark" : "light");
    syncThemeButton();
    if (!state.ready) return;
    const coloured = state.coloured;
    renderDiagram(); highlightContingency();            // SVG glow filters bake in the theme colours
    if (coloured && state.result) applyResult(state.result);
    if (state.modalOpen && state.result) openModal(state.result);
  }
  function togglePresent() {
    const on = document.body.classList.toggle("present");
    try {
      if (on && !document.fullscreenElement) document.documentElement.requestFullscreen().catch(() => {});
      if (!on && document.fullscreenElement) document.exitFullscreen().catch(() => {});
    } catch { /* fullscreen not allowed */ }
    toast(on ? "Presentation mode ON – press P to exit" : "Presentation mode OFF", false, 1800);
  }
  function bindKeys() {
    $$(".tab").forEach(t => t.addEventListener("click", () => showView(t.dataset.view)));
    $("#theme-btn").addEventListener("click", toggleTheme);
    syncThemeButton();
    document.addEventListener("keydown", e => {
      if (e.ctrlKey || e.altKey || e.metaKey) return;
      const typing = e.target.tagName === "INPUT" && (e.target.type === "text" || e.target.type === "number");
      if (e.key === "Escape") {
        if ($("#lightbox").classList.contains("show")) return $("#lightbox").classList.remove("show");
        if (state.modalOpen) return closeModal(true);
        return;
      }
      if (typing) return;
      if (e.key === "Enter") {
        if (state.modalOpen) { if (e.target.tagName !== "BUTTON") e.preventDefault(); return; }
        e.preventDefault(); showView("assess"); runAssessment();
      } else if (e.key === "p" || e.key === "P") togglePresent();
      else if ((e.key === "r" || e.key === "R") && !state.modalOpen) randomScenario();
      else if (e.key === "t" || e.key === "T") toggleTheme();
    });
  }

  // ================================================================ INIT
  async function init() {
    try {
      const [opt, topo, met] = await Promise.all([api("/api/options"), api("/api/topology"), api("/api/metrics")]);
      state.options = opt; state.topo = topo; state.metrics = met;
    } catch (e) {
      toast(e.message + " Retrying…", true, 2900);
      return setTimeout(init, 3000);
    }
    buildInputs();
    renderDiagram();
    renderInfo();
    state.ready = true;
    onScenarioChange();
  }
  bindKeys(); bindModal();
  init();
})();
