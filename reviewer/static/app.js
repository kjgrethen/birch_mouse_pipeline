// Sequence reviewer – vanilla JS, no build step.
"use strict";

const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const SPECIAL = ["empty", "human", "vehicle", "unknown animal"];

const S = {
  meta: null, year: null, list: [], idx: -1,
  seq: null, imgIdx: 0, selBox: null,
  edits: new Map(),            // "path|box_key" -> {action, category, group, species, bbox_*}
  verdict: null, label: {}, showWeak: true, showRemoved: false, thinOn: new Set(), minConf: 0.4,
  seen: new Set(),             // sequences opened at least once (per dataset, kept in the browser)
  drafts: new Map(),           // seq_id -> unsaved changes (kept in the browser until saved)
  removed: new Set(),          // boxes dropped from the results of a saved sequence
  baseline: null,              // state of the open sequence when it was loaded (to detect changes)
};

// ------------------------------------------------------------------ traffic lights
// red = not opened yet · orange = opened · yellow = changed but NOT saved · green = saved
function lsGet(k, def) { try { const v = localStorage.getItem(k); return v ? JSON.parse(v) : def; } catch (e) { return def; } }
function lsSet(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch (e) {} }
function loadProgress() {
  S.seen = new Set(lsGet(`seen:${S.year}`, []));
  S.drafts = new Map(Object.entries(lsGet(`drafts:${S.year}`, {})));
}
function storeSeen() { lsSet(`seen:${S.year}`, [...S.seen]); }
function storeDrafts() { lsSet(`drafts:${S.year}`, Object.fromEntries(S.drafts)); }
function seqStatus(r) {
  if (S.drafts.has(r.seq_id)) return "unsaved";
  if (r.verdict) return "saved";
  return S.seen.has(r.seq_id) ? "seen" : "new";
}
const STATUS_TEXT = { new: "not looked at yet", seen: "looked at, nothing chosen", unsaved: "changes NOT saved yet", saved: "saved" };
function currentState() {
  return {
    verdict: S.verdict, label: Object.fromEntries(LEVELS.map(l => [l, (S.label || {})[l] || ""])),
    count: $("#seq-count").value, uncertain: $("#seq-uncertain").checked, note: $("#seq-note").value,
    edits: [...S.edits.entries()].sort((a, b) => a[0] < b[0] ? -1 : 1),
  };
}
function checkDirty() {   // called after every change; keeps the yellow dot and the draft up to date
  if (!S.seq || !S.baseline) return;
  const id = S.seq.sequence.seq_id, st = currentState();
  const dirty = JSON.stringify(st) !== S.baseline;
  const was = S.drafts.has(id);
  if (dirty) S.drafts.set(id, st); else S.drafts.delete(id);
  if (dirty || was) storeDrafts();
  $("#btn-discard").hidden = !dirty;
  if (dirty) $("#save-state").textContent = "changes not saved yet";
  if (dirty !== was) { updateDot(S.idx); renderStats(); }
}
function updateDot(i) {
  const r = S.list[i], li = $(`#seq-list li[data-i="${i}"] .dot`);
  if (r && li) { const st = seqStatus(r); li.className = `dot ${st}`; li.title = STATUS_TEXT[st]; }
}

// ------------------------------------------------------------------ helpers
async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) throw new Error(`${r.status} ${url}`);
  return r.json();
}
const qs = o => new URLSearchParams(Object.entries(o).flatMap(([k, v]) =>
  Array.isArray(v) ? v.map(x => [k, x]) : (v === "" || v == null ? [] : [[k, v]]))).toString();
const imgUrl = (path, w) => `/api/image?${qs({ year: S.year, path, w })}`;
const pct = x => `${(x * 100).toFixed(0)}%`;
const fmtTime = t => (t || "").replace("T", " ").slice(0, 19);
const esc = s => String(s ?? "").replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
function isTyping(e) { const t = e.target.tagName; return t === "INPUT" || t === "SELECT" || t === "TEXTAREA"; }

// ------------------------------------------------------------------ taxonomy
// A label is {deepfaune_class, class, order, family, genus, species, code}. Any level may stay empty.
const LEVELS = ["deepfaune_class", "class", "order", "family", "genus", "species"];
const LEVEL_NAMES = { deepfaune_class: "DeepFaune class", class: "Class", order: "Order", family: "Family", genus: "Genus", species: "Species" };
function taxa() {
  return [...S.meta.taxa, ...SPECIAL.filter(x => x !== "unknown animal").map(x => ({ deepfaune_class: x }))];
}
const emptyLabel = () => ({ deepfaune_class: "", class: "", order: "", family: "", genus: "", species: "", code: "" });
function consistent(row, sel, except) {
  return LEVELS.every(l => l === except || !sel[l] || row[l] === sel[l]);
}
function valuesWhere(level, sel) {      // values of `level` among rows matching every selected level
  return [...new Set(taxa().filter(r => consistent(r, sel, level)).map(r => r[level]).filter(Boolean))].sort();
}
function optionsFor(level, sel) {      // dropdown options: restricted only by the levels ABOVE `level`
  const above = Object.fromEntries(LEVELS.slice(0, LEVELS.indexOf(level)).map(l => [l, sel[l]]));
  return valuesWhere(level, above);
}
function deepestLevel(sel) { let d = -1; LEVELS.forEach((l, i) => { if (sel[l]) d = i; }); return d; }
function codeFor(sel) {
  const d = deepestLevel(sel);
  const r = taxa().find(r => consistent(r, sel) && deepestLevel(r) === d && r.codes);
  return r ? r.codes.split(";")[0] : "";
}
function setLevel(sel, level, value) {
  const out = { ...sel, [level]: value };
  const li = LEVELS.indexOf(level);
  // lower levels are kept only if they still fit everything above them
  for (let i = li + 1; i < LEVELS.length; i++) {
    const l = LEVELS[i];
    if (!out[l]) continue;
    const upto = Object.fromEntries(LEVELS.slice(0, i + 1).map(k => [k, out[k]]));
    if (!taxa().some(r => consistent(r, upto))) out[l] = "";
  }
  // upper levels are filled automatically when they are unambiguous
  if (value) for (const l of LEVELS.slice(0, li).reverse()) {
    if (out[l]) continue;
    const vals = valuesWhere(l, out);
    if (vals.length === 1) out[l] = vals[0];
  }
  out.code = codeFor(out);
  return out;
}
function prefill(dfClass) {
  // DeepFaune class + every lower level that has only one possible value (fox -> ... Vulpes vulpes)
  if (!dfClass || !taxa().some(r => r.deepfaune_class === dfClass)) return emptyLabel();
  let L = setLevel(emptyLabel(), "deepfaune_class", dfClass);
  for (const l of LEVELS.slice(1)) {
    const vals = optionsFor(l, L);
    if (vals.length !== 1) break;
    L[l] = vals[0];
  }
  L.code = codeFor(L);
  return L;
}
function modelClassOfBox(b) {
  if (b.det_category === "person") return "human";
  if (b.det_category === "vehicle") return "vehicle";
  const c = b.species_final || b.species;
  return c && c !== "undefined" ? (c.startsWith("bird") ? "bird" : c) : "";
}
function effectiveClass(im, b) {
  const e = S.edits.get(`${im.path}|${b.box_key}`);
  return hasLabel(e?.label) ? e.label.deepfaune_class : modelClassOfBox(b);
}
function labelText(L) {
  if (!L) return "";
  if (L.species) return L.species;
  if (L.genus) return `${L.genus} sp.`;
  return L.family || L.order || L.class || L.deepfaune_class || "";
}
function hasLabel(L) { return !!L && LEVELS.some(l => L[l]); }
function fromDb(r) {   // review row -> label (also converts v1 rows that stored species codes)
  if (!r) return null;
  let L = { deepfaune_class: r.category || "", class: r.tax_class || "", order: r.tax_order || "", family: r.family || "",
            genus: r.genus || "", species: r.species || "", code: r.code || "" };
  if (L.species && !L.genus) {  // v1: species held a code such as "Magr"
    const t = taxa().find(t => (t.codes || "").split(";").includes(L.species));
    if (t) L = { ...emptyLabel(), ...Object.fromEntries(LEVELS.map(l => [l, t[l] || ""])), code: L.species };
  }
  return L;
}

// ------------------------------------------------------------------ label picker (6 linked levels)
function makePicker(root, value, onChange) {
  let v = { ...emptyLabel(), ...(value || {}) };
  root.innerHTML = LEVELS.map(l => `<label class="lvl"><span>${LEVEL_NAMES[l]}</span><select data-l="${l}"></select></label>`).join("") +
    `<button type="button" class="ghost small picker-clear" title="Clear all levels">clear</button>`;
  $(".picker-clear", root).onclick = () => { v = emptyLabel(); fill(); onChange({ ...v }); };
  const famCommon = f => (taxa().find(r => r.family === f && r.family_common) || {}).family_common;
  const common = sp => (taxa().find(r => r.species === sp && r.common_name) || {}).common_name;
  function fill() {
    for (const l of LEVELS) {
      const sel = $(`select[data-l="${l}"]`, root);
      const opts = optionsFor(l, v);
      if (v[l] && !opts.includes(v[l])) opts.push(v[l]);
      sel.innerHTML = `<option value="">–</option>` + opts.map(o => {
        const extra = l === "family" ? famCommon(o) : l === "species" ? common(o) : "";
        return `<option value="${esc(o)}">${esc(o)}${extra ? ` · ${esc(extra)}` : ""}</option>`;
      }).join("");
      sel.value = v[l] || "";
      sel.classList.toggle("set", !!v[l]);
    }
  }
  root.onchange = e => {
    const l = e.target.dataset.l;
    if (!l) return;
    v = setLevel(v, l, e.target.value);
    fill(); onChange({ ...v });
  };
  fill();
  return { set(nv) { v = { ...emptyLabel(), ...(nv || {}) }; fill(); }, refresh() { fill(); } };
}

// ------------------------------------------------------------------ list
async function loadList(keepId) {
  const params = {
    year: S.year, label: [...S.thinOn], deployment: $("#deployment").value,
    min_conf: S.minConf, high_conf: $("#high-conf").value, reviewed: $("#reviewed").value,
    sort: $("#sort").value, sample: $("#sample").value, seed: $("#seed").value, q: $("#search").value,
  };
  const d = await api(`/api/sequences?${qs(params)}`);
  S.list = d.items;
  // filters that depend on the year
  const dep = $("#deployment"), cur = dep.value;
  dep.innerHTML = `<option value="">all</option>` + d.deployments.map(x => `<option>${esc(x)}</option>`).join("");
  dep.value = d.deployments.includes(cur) ? cur : "";
  renderChips(d.label_counts);
  S.nReviewed = d.n_reviewed; S.nTotal = d.n_total; renderStats();
  $("#list-info").textContent = `${d.n_match.toLocaleString()} match` + (d.items.length < d.n_match ? ` · showing ${d.items.length}` : "");
  renderList();
  const i = keepId ? S.list.findIndex(x => x.seq_id === keepId) : -1;
  if (i >= 0) { S.idx = i; markSel(); } else if (S.list.length) openSeq(0); else showEmpty();
}

function renderStats() {
  const n = S.drafts.size;
  $("#stats").innerHTML = `${(S.nReviewed || 0).toLocaleString()} of ${(S.nTotal || 0).toLocaleString()} sequences reviewed` +
    (n ? ` · <a href="#" id="unsaved-link" class="unsaved-link" title="Show the sequences with unsaved changes">${n} not saved</a>` : "");
  const a = $("#unsaved-link");
  if (a) a.onclick = ev => { ev.preventDefault(); const i = S.list.findIndex(r => S.drafts.has(r.seq_id)); if (i >= 0) openSeq(i); else alertBox("the unsaved sequences are not in the current list – set Reviewed to 'all'"); };
}

function renderChips(counts) {
  const order = ["empty", "possible animal", "micromammal", "undefined animal"];
  const rest = Object.keys(counts).filter(k => !order.includes(k)).sort((a, b) => counts[b] - counts[a]);
  const keys = [...order.filter(k => k in counts), ...rest, ...[...S.thinOn].filter(k => !(k in counts))];
  $("#thin-chips").innerHTML = keys.map(k =>
    `<span class="chip ${S.thinOn.has(k) ? "on" : ""}" data-k="${esc(k)}">${esc(k)}<span class="n">${(counts[k] || 0).toLocaleString()}</span></span>`).join("");
  $$("#thin-chips .chip").forEach(c => c.onclick = () => {
    const k = c.dataset.k; S.thinOn.has(k) ? S.thinOn.delete(k) : S.thinOn.add(k); loadList();
  });
}

function renderList() {
  $("#seq-list").innerHTML = S.list.map((r, i) => `
    <li data-i="${i}">
      <span class="t"><span class="dot ${seqStatus(r)}" title="${STATUS_TEXT[seqStatus(r)]}"></span>${esc(r.deployment_name)} · ${esc(fmtTime(r.start))}</span>
      <span class="badge ${badgeClass(r.labels[0])}">${esc(r.labels[0])}</span>
      <span class="s">${r.labels.length > 1 ? `<b>+ ${esc(r.labels.slice(1).join(", "))}</b> · ` : ""}${esc(r.image_summary ?? r.species_summary ?? "")}${r.verdict ? ` · <i>${esc(VERDICT_TEXT[r.verdict] || r.verdict)}</i>` : ""}</span>
    </li>`).join("");
  $$("#seq-list li").forEach(li => li.onclick = () => openSeq(+li.dataset.i));
}
const VERDICT_TEXT = { correct: "correct", empty: "empty", wrong_label: "wrong label", missed_animal: "animal missed", unsure: "unsure" };
function badgeClass(l) {
  return { "empty": "empty", "possible animal": "possible_animal", "micromammal": "micromammal", "undefined animal": "undefined_animal", "human": "human", "vehicle": "vehicle" }[l] || "other_animal";
}
function visibleBoxes(im, withRemoved) {   // boxes at/above the min confidence, plus anything the reviewer touched
  return im.boxes.map((b, k) => [b, k]).filter(([b]) => {
    const key = `${im.path}|${b.box_key}`;
    if (!(b.det_source === "manual" || b.det_conf == null || b.det_conf >= S.minConf || S.edits.has(key))) return false;
    return withRemoved || S.showRemoved || !S.removed.has(key);
  });
}
// Boxes that are dropped from the results once a sequence is SAVED (same rule as the export):
//  - weak boxes that were not given a label (or marked "Real animal")
//  - 'undefined' boxes, unless no box of the sequence has an identified animal
function computeRemoved() {
  S.removed = new Set();
  if (!S.seq || !S.seq.review) return;
  const cand = []; let identified = false;
  for (const im of S.seq.images) for (const b of im.boxes) {
    const k = `${im.path}|${b.box_key}`, e = S.edits.get(k) || {};
    if (e.action === "deleted" || b.det_category === "person" || b.det_category === "vehicle") continue;
    const shown = b.det_source === "manual" || b.det_conf == null || b.det_conf >= S.minConf || S.edits.has(k);
    if (!shown) continue;
    if (hasLabel(e.label)) { if (isAnimal(e.label.deepfaune_class)) identified = true; continue; }
    if (!b.above_threshold) { if (e.action === "confirmed") cand.push(k); else S.removed.add(k); continue; }
    if (modelClassOfBox(b)) identified = true; else cand.push(k);
  }
  if (identified) cand.forEach(k => S.removed.add(k));
}
function isAnimal(c) { return !!c && !["empty", "human", "vehicle", "undefined"].includes(c); }
function markSel() {
  $$("#seq-list li").forEach(li => li.classList.toggle("sel", +li.dataset.i === S.idx));
  $(`#seq-list li[data-i="${S.idx}"]`)?.scrollIntoView({ block: "nearest" });
}
function showEmpty() { $("#viewer").hidden = true; $("#welcome").hidden = true; $("#empty-state").hidden = false; }

// ------------------------------------------------------------------ sequence
async function openSeq(i) {
  if (i < 0 || i >= S.list.length) return;
  S.idx = i; markSel();
  const id = S.list[i].seq_id;
  const d = await api(`/api/sequence/${encodeURIComponent(id)}?${qs({ year: S.year, min_conf: S.minConf })}`);
  if (S.list[S.idx]?.seq_id !== id) return;      // the user already moved on
  S.seq = d; S.baseline = null; S.imgIdx = Math.max(0, d.images.findIndex(im => im.n_animal_boxes > 0)); S.selBox = null; S.pending = null;
  S.edits = new Map();
  for (const im of d.images) for (const b of im.boxes) if (b.review) {
    const r = b.review;
    S.edits.set(`${im.path}|${b.box_key}`, { action: r.action, label: hasLabel(fromDb(r)) ? fromDb(r) : null,
      bbox_x: r.bbox_x, bbox_y: r.bbox_y, bbox_w: r.bbox_w, bbox_h: r.bbox_h });
  }
  const s = d.sequence, rv = d.review;
  $("#empty-state").hidden = true; $("#welcome").hidden = true; $("#viewer").hidden = false;
  $("#seq-title").textContent = `${s.deployment_name ?? ""} · ${fmtTime(s.start)}`;
  $("#seq-meta").textContent = [s.project, s.camera_no != null ? `camera ${s.camera_no}` : null,
    s.temperature_c != null ? `${Math.round(s.temperature_c)} °C` : null, s.moon_phase, `${s.n_images} images`, s.seq_id]
    .filter(Boolean).join(" · ");
  const labs = S.list[i].labels || [];
  const dfSeq = s.seq_label ? `${s.seq_label}${s.seq_score != null ? ` ${pct(s.seq_score)}` : ""}` : "";
  const fromBoxes = labs[0] && s.seq_label === "undefined" && !["undefined animal", "possible animal", "empty"].includes(labs[0]);
  $("#seq-model").innerHTML = `${esc(labs[0] || "")}${labs.length > 1 ? ` + ${esc(labs.slice(1).join(", "))}` : ""}` +
    (dfSeq ? ` <span class="muted" title="DeepFaune's own sequence label: class scores averaged over the best box of each image">· sequence average: ${esc(dfSeq)}${fromBoxes ? " → main label taken from the confident boxes" : ""}</span>` : "") +
    `<div class="muted small" title="Labels of the boxes above the minimum box confidence, with the image numbers they are on">${esc(s.image_summary || s.species_summary || "")}</div>`;
  // review state
  S.verdict = rv?.verdict || null;
  S.mainLabel = S.list[i].labels?.[0];
  S.label = rv ? fromDb(rv) : modelLabel(s);
  seqPicker.set(S.label);
  $("#seq-count").value = rv?.count ?? Math.max(1, s.maxn_animals || 0);
  $("#seq-uncertain").checked = !!rv?.uncertain;
  $("#seq-note").value = rv?.note || "";
  $("#save-state").textContent = rv ? `saved ${rv.updated}${rv.reviewer ? " by " + rv.reviewer : ""}` : "";
  S.baseline = JSON.stringify(currentState());
  // unsaved changes from before (also survives closing the browser)
  const dr = S.drafts.get(id);
  if (dr) {
    S.verdict = dr.verdict; S.label = { ...emptyLabel(), ...dr.label }; S.label.code = codeFor(S.label); seqPicker.set(S.label);
    $("#seq-count").value = dr.count; $("#seq-uncertain").checked = dr.uncertain; $("#seq-note").value = dr.note;
    S.edits = new Map(dr.edits);
  }
  if (!S.seen.has(id)) { S.seen.add(id); storeSeen(); }
  computeRemoved();
  renderVerdicts(); renderFilmstrip(); renderImage(); renderBoxPanel();
  updateDot(i); checkDirty();
  if (dr) $("#save-state").textContent = "unsaved changes from before – save (Enter) or Discard";
  // prefetch the next sequence's first image
  const nxt = S.list[i + 1];
  if (nxt) api(`/api/sequence/${encodeURIComponent(nxt.seq_id)}?${qs({ year: S.year, min_conf: S.minConf })}`).then(n => { if (n.images[0]) new Image().src = imgUrl(n.images[0].path); }).catch(() => {});
}

function modelLabel(s) {
  const l = S.mainLabel || s.seq_label;
  if (!l || l === "undefined" || l === "undefined animal" || l === "possible animal") return emptyLabel();
  return prefill(l);
}

function renderVerdicts() {
  $$("#verdicts button").forEach(b => b.classList.toggle("active", b.dataset.v === S.verdict));
  checkDirty();
}
function setVerdict(v) {
  S.verdict = v;
  if (v === "empty") { S.label = prefill("empty"); seqPicker.set(S.label); $("#seq-count").value = 0; }
  if (v === "correct") { S.label = modelLabel(S.seq.sequence); seqPicker.set(S.label); }
  renderVerdicts();
  if (v === "wrong_label" || v === "missed_animal") $("#seq-picker select").focus();
}

// ------------------------------------------------------------------ image + boxes
function boxState(im, b) {
  const e = S.edits.get(`${im.path}|${b.box_key}`) || {};
  const L = e.label;
  const label = hasLabel(L) ? labelText(L) : (b.species_final || (b.det_category === "person" ? "human" : b.det_category));
  const dfc = hasLabel(L) ? L.deepfaune_class : b.species_final;
  let cls = "other";
  if (e.action === "deleted") cls = "deleted";
  else if (b.det_source === "manual" || e.action === "added") cls = "manual";
  else if (!b.above_threshold && e.action !== "confirmed" && !hasLabel(L)) cls = "weak";
  else if (b.det_category === "person" || dfc === "human") cls = "human";
  else if (dfc === "micromammal") cls = "micromammal";
  else if (!hasLabel(L) && b.species_final === "undefined") cls = "undefined";
  return { e, label, cls, edited: hasLabel(L) };
}

function renderImage() {
  const im = S.seq.images[S.imgIdx];
  const img = $("#main-img");
  img.src = imgUrl(im.path);
  img.style.filter = `brightness(${$("#brightness").value}%)`;
  $("#img-info").textContent = `${S.imgIdx + 1}/${S.seq.images.length} · ${im.filename} · ${fmtTime(im.camera_datetime)}` +
    (im.manual_species ? ` · manual label: ${im.manual_species}` : "");
  const svg = $("#overlay");
  $$(".boxlabel", $("#imgbox")).forEach(x => x.remove());
  svg.innerHTML = "";
  const area = ([b, k]) => { const e = S.edits.get(`${im.path}|${b.box_key}`) || {}; return (e.bbox_w ?? b.bbox_w) * (e.bbox_h ?? b.bbox_h); };
  const placed = [];       // screen rectangles of the labels already drawn
  visibleBoxes(im).sort((p, q) => area(q) - area(p)).forEach(([b, k]) => {
    const { e, label } = boxState(im, b);
    const cls = S.removed.has(`${im.path}|${b.box_key}`) ? "removed" : boxState(im, b).cls;
    if (cls === "weak" && !S.showWeak) return;
    const x = e.bbox_x ?? b.bbox_x, y = e.bbox_y ?? b.bbox_y, w = e.bbox_w ?? b.bbox_w, h = e.bbox_h ?? b.bbox_h;
    const g = document.createElementNS("http://www.w3.org/2000/svg", "g");
    g.setAttribute("class", `box ${cls} ${S.selBox === k ? "sel" : ""}`);
    g.innerHTML = `<rect x="${x}" y="${y}" width="${w}" height="${h}"></rect>`;
    g.onclick = ev => { ev.stopPropagation(); S.selBox = k; renderImage(); renderBoxPanel(); };
    svg.appendChild(g);
    const tag = document.createElement("div");
    tag.className = "boxlabel";
    const color = getComputedStyle(document.documentElement).getPropertyValue(
      { micromammal: "--c-micromammal", other: "--c-other", undefined: "--c-undefined", human: "--c-human", weak: "--c-weak", manual: "--c-manual", deleted: "--warn", removed: "--c-removed" }[cls]);
    tag.style.background = color;
    // label above the box; inside it when the box touches the top edge; shifted down if it would cover another label
    const inside = y < 0.07;
    tag.style.left = `${x * 100}%`; tag.style.top = `${y * 100}%`;
    if (inside) tag.classList.add("inside");
    const conf = cls === "weak" || cls === "removed" ? ` ${b.det_conf?.toFixed(2)}` : (b.species_score != null && !hasLabel(e.label) ? ` ${pct(b.species_score)}` : "");
    tag.textContent = (cls === "weak" ? "weak" : cls === "deleted" ? "✕ " + label : cls === "removed" ? "removed · " + (b.above_threshold ? label : "weak") : label) + conf;
    $("#imgbox").appendChild(tag);
    // move the label (up, or down when inside the box) until it no longer covers an earlier label
    for (let n = 0; n < 8; n++) {
      tag.style.transform = inside ? `translateY(${n * 100}%)` : `translateY(${-(n + 1) * 100}%)`;
      const r = tag.getBoundingClientRect();
      if (!placed.some(p => r.left < p.right && r.right > p.left && r.top < p.bottom && r.bottom > p.top)) break;
    }
    placed.push(tag.getBoundingClientRect());
  });
  $$(".thumb").forEach((t, i) => t.classList.toggle("sel", i === S.imgIdx));
  const nRem = S.seq.images.reduce((a, m) => a + visibleBoxes(m, true).filter(([b]) => S.removed.has(`${m.path}|${b.box_key}`)).length, 0);
  $("#removed-wrap").hidden = !nRem;
  $("#removed-n").textContent = nRem;
  checkDirty();
}

function renderFilmstrip() {
  $("#filmstrip").innerHTML = S.seq.images.map((im, i) => {
    const vb = visibleBoxes(im).map(([b]) => b);
    const n = vb.filter(b => b.above_threshold).length, w = vb.filter(b => !b.above_threshold).length;
    return `<div class="thumb" data-i="${i}"><img src="${imgUrl(im.path, 320)}" loading="lazy">
      <span class="tb">${i + 1}${n ? ` · ${n} box` : ""}${w ? ` · ${w} weak` : ""}</span>
      ${im.manual_species ? `<span class="lab">${esc(im.manual_species)}</span>` : ""}</div>`;
  }).join("");
  $$(".thumb").forEach(t => t.onclick = () => { S.imgIdx = +t.dataset.i; S.selBox = null; renderImage(); renderBoxPanel(); });
}

// ------------------------------------------------------------------ selected box panel
let boxPicker = null;
function renderBoxPanel() {
  const root = $("#box-panel");
  const im = S.seq?.images[S.imgIdx];
  if (!im || S.selBox == null || !im.boxes[S.selBox]) {
    root.className = "muted"; root.innerHTML = "Click a box in the image. Weak (dashed) boxes are below DeepFaune's threshold.";
    return;
  }
  const b = im.boxes[S.selBox], key = `${im.path}|${b.box_key}`, { e } = boxState(im, b);
  root.className = "";
  root.innerHTML = `
    <div class="kv">
      <div>Detector</div><div>${esc(b.det_source)} · ${esc(b.det_category)} · conf ${b.det_conf != null ? b.det_conf.toFixed(2) : "–"}${b.above_threshold ? "" : " (weak)"}</div>
      <div>Model</div><div>${esc(b.species || "–")}${b.species_score != null ? ` ${pct(b.species_score)}` : ""}${b.species_top2 ? ` · 2nd: ${esc(b.species_top2)} ${pct(b.species_top2_score || 0)}` : ""}</div>
      ${b.species_final && b.species_final !== b.species ? `<div>Sequence</div><div>${esc(b.species_final)}</div>` : ""}
    </div>
    <div class="picker" id="box-picker"></div>
    <div class="row">
      <button id="bx-all" title="Give every animal box in this sequence this label">Apply to all boxes <kbd>A</kbd></button>
      <button id="bx-seq" title="Use this label as the sequence label">Use for sequence</button>
    </div>
    <div class="row">
      <button id="bx-del">${e.action === "deleted" ? "Restore" : "Delete"} <kbd>Del</kbd></button>
      ${!b.above_threshold ? `<button id="bx-confirm">${e.action === "confirmed" ? "Unconfirm" : "Real animal"}</button>` : ""}
      <button id="bx-reset" class="ghost">Reset</button>
    </div>
    <div id="bx-pending" class="pending" hidden></div>`;
  const shown = hasLabel(e.label) ? e.label : prefill(modelClassOfBox(b));
  boxPicker = makePicker($("#box-picker"), shown, v => {
    const keepPending = S.pending && S.pending.type === "relabel" && S.pending.key === key;
    const before = keepPending ? S.pending.cls : effectiveClass(im, b);
    const cur = S.edits.get(key) || {};
    S.edits.set(key, { ...cur, action: cur.action === "deleted" ? "deleted" : (cur.action || "relabelled"), label: v });
    const others = keepPending ? S.pending.keys : sameClassBoxes(before, key);
    S.pending = others.length ? { type: "relabel", key, keys: others, label: v, cls: before } : null;
    renderImage(); renderPending();
  });
  $("#bx-del").onclick = toggleDelete;
  $("#bx-reset").onclick = () => { S.edits.delete(key); S.pending = null; renderImage(); renderBoxPanel(); };
  $("#bx-all").onclick = () => applyLabelToAll(boxPickerValue(key, shown));
  $("#bx-seq").onclick = () => { S.label = { ...boxPickerValue(key, shown) }; seqPicker.set(S.label); flash("#seq-picker"); };
  const c = $("#bx-confirm");
  if (c) c.onclick = () => {
    const cur = S.edits.get(key) || {};
    S.edits.set(key, { ...cur, action: cur.action === "confirmed" ? null : "confirmed" });
    renderImage(); renderBoxPanel();
  };
  renderPending();
}
function boxPickerValue(key, fallback) {
  const e = S.edits.get(key);
  return hasLabel(e?.label) ? e.label : fallback;
}
// every other visible, not-deleted box in the sequence whose current class equals `cls`
function sameClassBoxes(cls, exceptKey) {
  const out = [];
  for (const im of S.seq.images) for (const [b] of visibleBoxes(im)) {
    const k = `${im.path}|${b.box_key}`;
    if (k === exceptKey || b.det_category === "person" || b.det_category === "vehicle") continue;
    if ((S.edits.get(k) || {}).action === "deleted") continue;
    if (!b.above_threshold && !(S.edits.get(k) || {}).action) continue;   // weak boxes only if confirmed
    if (effectiveClass(im, b) === cls) out.push(k);
  }
  return out;
}
function allAnimalBoxes() {
  const out = [];
  for (const im of S.seq.images) for (const [b] of visibleBoxes(im)) {
    const k = `${im.path}|${b.box_key}`, e = S.edits.get(k) || {};
    if (b.det_category !== "animal" || e.action === "deleted") continue;
    if (!b.above_threshold && e.action !== "confirmed" && !hasLabel(e.label)) continue;
    out.push(k);
  }
  return out;
}
function applyLabelToAll(L, keys) {
  for (const k of keys || allAnimalBoxes()) {
    const cur = S.edits.get(k) || {};
    S.edits.set(k, { ...cur, action: cur.action === "deleted" ? "deleted" : (cur.action === "confirmed" ? "confirmed" : "relabelled"), label: { ...L } });
  }
  S.pending = null;
  renderImage(); renderFilmstrip(); renderBoxPanel();
}
function renderPending() {
  const root = $("#bx-pending");
  if (!root) return;
  const p = S.pending;
  if (!p) { root.hidden = true; root.innerHTML = ""; return; }
  root.hidden = false;
  const what = p.cls ? `“${esc(p.cls)}”` : "unlabelled";
  if (p.type === "relabel") {
    root.innerHTML = `Also label the other <b>${p.keys.length}</b> ${what} box${p.keys.length > 1 ? "es" : ""} in this sequence as <b>${esc(labelText(p.label))}</b>?
      <div class="row"><button class="primary" id="pd-yes">Yes, all</button><button class="ghost" id="pd-no">Only this one</button></div>`;
    $("#pd-yes").onclick = () => applyLabelToAll(p.label, p.keys);
  } else {
    root.innerHTML = `Delete the other <b>${p.keys.length}</b> ${what} box${p.keys.length > 1 ? "es" : ""} in this sequence too?
      <div class="row"><button class="primary" id="pd-yes">Delete all</button><button class="ghost" id="pd-no">Only this one</button></div>`;
    $("#pd-yes").onclick = () => {
      for (const k of p.keys) { const cur = S.edits.get(k) || {}; S.edits.set(k, { ...cur, action: "deleted" }); }
      S.pending = null; renderImage(); renderFilmstrip(); renderBoxPanel();
    };
  }
  $("#pd-no").onclick = () => { S.pending = null; renderPending(); };
}
function flash(sel) { const el = $(sel); el.classList.add("flash"); setTimeout(() => el.classList.remove("flash"), 700); }
function toggleDelete() {
  const im = S.seq?.images[S.imgIdx];
  if (!im || S.selBox == null) return;
  const b = im.boxes[S.selBox], key = `${im.path}|${b.box_key}`, cur = S.edits.get(key) || {};
  const deleting = cur.action !== "deleted";
  const cls = effectiveClass(im, b);
  S.edits.set(key, { ...cur, action: deleting ? "deleted" : (hasLabel(cur.label) ? "relabelled" : null) });
  const others = deleting ? sameClassBoxes(cls, key) : [];
  S.pending = others.length ? { type: "delete", keys: others, cls } : null;
  renderImage(); renderFilmstrip(); renderBoxPanel();
}

// ------------------------------------------------------------------ save
async function save(advance = true) {
  if (!S.seq) return;
  if (!S.verdict) { $("#save-state").textContent = "choose a verdict first (1–5)"; return; }
  const s = S.seq.sequence;
  const boxes = [];
  for (const im of S.seq.images) for (const b of im.boxes) {
    const e = S.edits.get(`${im.path}|${b.box_key}`);
    if (!e || (!e.action && !hasLabel(e.label))) continue;
    boxes.push({ path: im.path, box_key: b.box_key, action: e.action || "relabelled", label: e.label || null,
      bbox_x: e.bbox_x ?? b.bbox_x, bbox_y: e.bbox_y ?? b.bbox_y, bbox_w: e.bbox_w ?? b.bbox_w, bbox_h: e.bbox_h ?? b.bbox_h });
  }
  const body = {
    seq_id: s.seq_id, year: S.year, verdict: S.verdict, label: S.label,
    count: +$("#seq-count").value || 0, uncertain: $("#seq-uncertain").checked,
    note: $("#seq-note").value, model_thin_class: s.thin_class, model_label: s.seq_label,
    reviewer: $("#reviewer").value, boxes,
  };
  try {
    const r = await api("/api/review", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    if (!S.list[S.idx].verdict) S.nReviewed = (S.nReviewed || 0) + 1;
    S.list[S.idx].verdict = S.verdict;
    S.drafts.delete(s.seq_id); storeDrafts();
    S.baseline = JSON.stringify(currentState());
    S.seq.review = { verdict: S.verdict, updated: r.updated };
    computeRemoved();
    renderList(); markSel(); renderStats();
    $("#save-state").textContent = `saved ${r.updated}`;
    if (advance) openSeq(S.idx + 1); else { renderFilmstrip(); renderImage(); renderBoxPanel(); }
  } catch (err) { $("#save-state").textContent = "save failed: " + err.message; }
}

// ------------------------------------------------------------------ init
let seqPicker;
async function init() {
  S.meta = await api("/api/meta");
  try { $("#reviewer").value = localStorage.getItem("reviewer") || ""; } catch (e) {}
  $("#reviewer").onchange = () => { try { localStorage.setItem("reviewer", $("#reviewer").value); } catch (e) {} };
  try { const m = localStorage.getItem("minConf"); if (m !== null) $("#min-conf").value = m; } catch (e) {}
  S.minConf = +$("#min-conf").value || 0;
  $("#high-conf").value = S.meta.high_conf;
  $("#min-conf").onchange = () => {
    S.minConf = Math.max(0, Math.min(1, +$("#min-conf").value || 0));
    try { localStorage.setItem("minConf", S.minConf); } catch (e) {}
    const keep = S.seq?.sequence.seq_id; loadList(keep).then(() => { if (S.seq) { computeRemoved(); renderFilmstrip(); renderImage(); renderBoxPanel(); } });
  };
  $("#high-conf").onchange = () => loadList(S.seq?.sequence.seq_id);
  fillDatasets();
  initProjects();
  seqPicker = makePicker($("#seq-picker"), emptyLabel(), v => { S.label = v; checkDirty(); });
  initNewTaxon();
  $("#year").onchange = () => { S.year = $("#year").value; try { localStorage.setItem("dataset", S.year); } catch (e) {} loadProgress(); S.thinOn.clear(); loadList(); };
  ["deployment", "reviewed", "sort"].forEach(id => $("#" + id).onchange = () => { $("#sample-row").hidden = $("#sort").value !== "random"; loadList(); });
  $("#btn-apply").onclick = () => loadList();
  $("#search").onkeydown = e => { if (e.key === "Enter") loadList(); };
  $$("#verdicts button").forEach(b => b.onclick = () => setVerdict(b.dataset.v));
  $("#btn-save").onclick = () => save(true);
  $("#btn-seq-all").onclick = () => { if (S.seq && hasLabel(S.label)) applyLabelToAll(S.label); };
  $("#btn-clear").onclick = async () => {
    await api("/api/review", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ seq_id: S.seq.sequence.seq_id, clear: true }) });
    S.list[S.idx].verdict = null; S.drafts.delete(S.seq.sequence.seq_id); storeDrafts(); renderList(); renderStats(); openSeq(S.idx);
  };
  $("#btn-discard").onclick = () => { S.drafts.delete(S.seq.sequence.seq_id); storeDrafts(); renderStats(); openSeq(S.idx); };
  $("#show-removed").onchange = () => { S.showRemoved = $("#show-removed").checked; renderFilmstrip(); renderImage(); };
  ["seq-count", "seq-uncertain", "seq-note"].forEach(id => $("#" + id).addEventListener("input", checkDirty));
  $("#seq-uncertain").addEventListener("change", checkDirty);
  $("#show-weak").onchange = () => { S.showWeak = $("#show-weak").checked; renderImage(); };
  $("#brightness").oninput = () => { $("#main-img").style.filter = `brightness(${$("#brightness").value}%)`; };
  $("#btn-full").onclick = () => window.open(imgUrl(S.seq.images[S.imgIdx].path), "_blank");
  $("#btn-help").onclick = () => $("#help").showModal();
  $("#btn-export").onclick = async () => {
    if (!S.year) return;
    const dlg = $("#export-dialog");
    $("#export-body").innerHTML = `<p>Writing the results of <b>${esc($("#year").selectedOptions[0]?.textContent || S.year)}</b> …</p>`;
    $("#ex-open").hidden = true; dlg.showModal();
    try {
      const r = await api(`/api/export?${qs({ year: S.year, min_conf: S.minConf, high_conf: $("#high-conf").value })}`);
      $("#export-body").innerHTML = `
        <p>Saved in <code>${esc(r.folder)}</code></p>
        <ul>
          <li><b>sequences.csv</b> – ${r.n_sequences.toLocaleString()} sequences (${r.n_reviewed.toLocaleString()} reviewed) with the final label per sequence</li>
          <li><b>boxes.csv</b> – ${r.n_boxes.toLocaleString()} boxes with model and final labels and coordinates</li>
          <li><b>removed_boxes.csv</b> – ${r.n_removed.toLocaleString()} boxes left out (deleted, unconfirmed weak boxes, “undefined” next to an identified animal), with the reason</li>
          <li><b>annotations_coco.json</b> – training annotations: ${r.n_coco_annotations.toLocaleString()} boxes on ${r.n_coco_images.toLocaleString()} images from reviewed sequences</li>
        </ul>
        <p class="muted small">Final labels are your labels where you reviewed, otherwise the model's. Boxes below the minimum box confidence (${S.minConf}) are left out.</p>`;
      $("#ex-open").hidden = false;
      $("#ex-open").onclick = () => api("/api/open_folder", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ folder: r.folder }) });
    } catch (e) { $("#export-body").innerHTML = `<p class="error">Export failed: ${esc(e.message)}</p>`; }
  };
  $("#stage").onclick = () => { S.selBox = null; renderImage(); renderBoxPanel(); };
  $("#seq-note").onkeydown = e => { if (e.key === "Enter") { e.preventDefault(); save(true); } };
  document.addEventListener("keydown", onKey);
  window.addEventListener("resize", () => S.seq && renderImage());
  window.addEventListener("beforeunload", ev => { if (S.drafts.size) { ev.preventDefault(); ev.returnValue = ""; } });
  if (S.year) { loadProgress(); await loadList(); } else showWelcome();
}
function fillDatasets(selectId) {
  const ds = S.meta.datasets || [];
  $("#year").innerHTML = ds.map(d => `<option value="${esc(d.id)}">${esc(d.label)}</option>`).join("");
  let pick = selectId || (S.year && ds.some(d => d.id === S.year) ? S.year : null);
  try { if (!pick) { const last = localStorage.getItem("dataset"); if (ds.some(d => d.id === last)) pick = last; } } catch (e) {}
  if (!pick && ds.length) pick = ds[ds.length - 1].id;
  S.year = pick || null;
  if (pick) $("#year").value = pick;
}
function showWelcome() { $("#viewer").hidden = true; $("#empty-state").hidden = true; $("#welcome").hidden = false; $("#seq-list").innerHTML = ""; }
// ------------------------------------------------------------------ projects (run DeepFaune from here)
const RUNNING = ["queued", "scanning", "loading", "running", "aggregating"];
let projPoll = null, lastProjects = [];
function fmtDur(s) {
  if (s == null || !isFinite(s)) return "";
  s = Math.round(s); const h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60);
  return h ? `${h} h ${m} min` : m ? `${m} min` : `${s} s`;
}
function initProjects() {
  $("#btn-new-project").onclick = openNewProject;
  $("#btn-projects").onclick = async () => { await refreshProjects(); $("#projects-dialog").showModal(); };
  $("#pj-browse").onclick = async () => {
    $("#pj-error").textContent = ""; $("#pj-scan").textContent = "a folder window opened on this computer …";
    const r = await api("/api/pick_folder", { method: "POST" });
    if (r.ok) { $("#pj-folder").value = r.path; if (!$("#pj-name").value) $("#pj-name").value = r.path.split(/[\\/]/).filter(Boolean).pop(); scanFolder(); }
    else { $("#pj-scan").textContent = ""; if (r.error) $("#pj-error").textContent = r.error; }
  };
  $("#pj-folder").onchange = scanFolder;
  $("#pj-start").onclick = async ev => {
    ev.preventDefault();
    $("#pj-error").textContent = "";
    const r = await fetch("/api/projects/new", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: $("#pj-name").value, folder: $("#pj-folder").value }) });
    const d = await r.json();
    if (!d.ok) { $("#pj-error").textContent = d.error; return; }
    $("#project-dialog").close();
    refreshProjects();
  };
  refreshProjects();
}
function openNewProject() {
  $("#pj-name").value = ""; $("#pj-folder").value = ""; $("#pj-scan").textContent = ""; $("#pj-error").textContent = "";
  $("#project-dialog").showModal();
}
async function scanFolder() {
  const f = $("#pj-folder").value.trim();
  if (!f) return;
  $("#pj-scan").textContent = "counting images …";
  const r = await api(`/api/scan?${qs({ path: f })}`);
  $("#pj-scan").textContent = r.ok
    ? `${r.n_images.toLocaleString()} images in ${r.n_folders.toLocaleString()} folder(s) · expected run time about ${fmtDur(r.n_images * 0.35)} on this computer`
    : r.error;
}
async function refreshProjects() {
  let d;
  try { d = await api("/api/projects"); } catch (e) { return; }
  lastProjects = d.projects;
  // new results -> dataset list
  const before = (S.meta.datasets || []).map(x => x.id).join("|");
  S.meta.datasets = d.datasets;
  if (d.datasets.map(x => x.id).join("|") !== before) { const cur = S.year; fillDatasets(cur); if (!cur && S.year) { loadProgress(); loadList(); } }
  renderJobbar(); renderProjectsList();
  const anyRunning = d.projects.some(p => p.running);
  clearTimeout(projPoll);
  projPoll = setTimeout(refreshProjects, anyRunning ? 2000 : 20000);
}
function jobLine(p) {
  const j = p.job || {};
  const pctDone = j.n_total ? Math.floor(100 * j.n_done / j.n_total) : 0;
  if (RUNNING.includes(j.status)) {
    return { pct: pctDone, text: `<b>${esc(p.name)}</b> · ${esc(j.message)}${j.n_total ? ` · ${j.n_done.toLocaleString()} / ${j.n_total.toLocaleString()} images (${pctDone}%)` : ""}${j.eta_s ? ` · about ${fmtDur(j.eta_s)} left` : ""}` };
  }
  return null;
}
function renderJobbar() {
  const bar = $("#jobbar");
  const running = lastProjects.filter(p => p.running);
  const justDone = lastProjects.filter(p => p.job && p.job.status === "done" && !p._seen);
  const failed = lastProjects.filter(p => p.job && p.job.status === "error");
  let html = "";
  for (const p of running) {
    const l = jobLine(p);
    html += `<div class="bar"><div style="width:${l.pct}%"></div></div><span>${l.text}</span>
      <button class="small" onclick="stopProject('${p.slug}')">Stop</button>`;
  }
  if (!running.length && justDone.length) {
    const p = justDone[justDone.length - 1];
    html = `<span>✓ <b>${esc(p.name)}</b> is finished.</span><button class="primary small" onclick="openProject('${p.slug}')">Open results</button>
      <button class="ghost small" onclick="this.parentElement.hidden=true">Dismiss</button>`;
  }
  if (!running.length && !justDone.length && failed.length) {
    const p = failed[failed.length - 1];
    html = `<span>⚠ <b>${esc(p.name)}</b>: ${esc(p.job.message)}</span><button class="small" onclick="$('#btn-projects').click()">Details</button>`;
  }
  bar.hidden = !html;
  bar.className = "jobbar" + (failed.length && !running.length && !justDone.length ? " error" : "");
  bar.innerHTML = html;
  document.documentElement.style.setProperty("--jobbar-h", html ? `${bar.offsetHeight}px` : "0px");
}
function renderProjectsList() {
  const root = $("#projects-list");
  if (!lastProjects.length) { root.innerHTML = `<p class="muted">No projects yet. Use “+ New project”.</p>`; return; }
  root.innerHTML = lastProjects.slice().reverse().map(p => {
    const j = p.job, status = j ? j.status : p.status;
    const l = jobLine(p);
    return `<div class="project-card">
      <div class="top"><span class="name">${esc(p.name)}</span><span class="status ${status}">${esc(status)}</span><div class="spacer"></div>
        ${p.running ? `<button class="small" onclick="stopProject('${p.slug}')">Stop</button>` :
          `${p.has_results ? `<button class="primary small" onclick="openProject('${p.slug}')">Open</button>` : ""}
           ${status !== "done" ? `<button class="small" onclick="runProject('${p.slug}')">${p.status === "created" ? "Start" : "Continue"}</button>` :
             `<button class="ghost small" onclick="runProject('${p.slug}')" title="Process new images in the folder and redo the tables">Update</button>`}`}
      </div>
      <div class="muted small">${esc(p.input_folder)}${p.n_images ? ` · ${p.n_images.toLocaleString()} images` : ""} · created ${esc(p.created)}</div>
      ${l ? `<div class="small">${l.text}</div>` : ""}
      ${j && j.status === "error" ? `<div class="error">${esc(j.message)}</div>` : ""}
    </div>`;
  }).join("");
}
async function stopProject(slug) { await api(`/api/projects/${slug}/stop`, { method: "POST" }); refreshProjects(); }
async function runProject(slug) {
  const r = await fetch(`/api/projects/${slug}/run`, { method: "POST" }); await r.json(); refreshProjects();
}
function openProject(slug) {
  const p = lastProjects.find(x => x.slug === slug); if (p) p._seen = true;
  $("#projects-dialog").open && $("#projects-dialog").close();
  $("#jobbar").hidden = true; document.documentElement.style.setProperty("--jobbar-h", "0px");
  S.year = `p:${slug}`; fillDatasets(S.year); loadProgress();
  try { localStorage.setItem("dataset", S.year); } catch (e) {}
  S.thinOn.clear(); loadList();
}

// ------------------------------------------------------------------ new taxon
const TAXON_FIELDS = ["deepfaune_class", "class", "order", "family", "genus", "species"];
function initNewTaxon() {
  const dlg = $("#taxon-dialog");
  $("#btn-new-taxon").onclick = () => {
    // start from the current sequence label
    TAXON_FIELDS.forEach(f => { $(`#tx-${f}`).value = S.label?.[f] || ""; });
    ["family_common", "codes", "common_name"].forEach(f => { $(`#tx-${f}`).value = ""; });
    $("#tx-error").textContent = "";
    refreshTaxonLists(); dlg.showModal();
  };
  TAXON_FIELDS.forEach((f, i) => $(`#tx-${f}`).addEventListener("change", () => {
    const val = $(`#tx-${f}`).value.trim();
    const row = taxa().find(r => r[f] === val);
    if (row) TAXON_FIELDS.slice(0, i).forEach(u => { if (!$(`#tx-${u}`).value) $(`#tx-${u}`).value = row[u] || ""; });
    if (f === "family" && row && !$("#tx-family_common").value) $("#tx-family_common").value = row.family_common || "";
    refreshTaxonLists();
  }));
  $("#tx-save").onclick = async ev => {
    ev.preventDefault();
    const body = Object.fromEntries([...TAXON_FIELDS, "family_common", "codes", "common_name"].map(f => [f, $(`#tx-${f}`).value.trim()]));
    const r = await fetch("/api/taxa", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    const d = await r.json();
    if (!d.ok) { $("#tx-error").textContent = d.error; return; }
    S.meta.taxa = d.taxa;
    dlg.close();
    // select the new taxon for the sequence
    let L = emptyLabel();
    for (const f of TAXON_FIELDS) if (body[f]) L[f] = body[f];
    L.code = (body.codes || "").split(";")[0];
    S.label = L; seqPicker.set(L);
    if (boxPicker) boxPicker.refresh();
  };
}
function refreshTaxonLists() {
  const cur = Object.fromEntries(TAXON_FIELDS.map(f => [f, $(`#tx-${f}`).value.trim()]));
  TAXON_FIELDS.forEach(f => {
    const above = {}; TAXON_FIELDS.slice(0, TAXON_FIELDS.indexOf(f)).forEach(u => { if (cur[u]) above[u] = cur[u]; });
    $(`#dl-${f}`).innerHTML = optionsFor(f, above).map(o => `<option value="${esc(o)}">`).join("");
  });
}

function alertBox(msg) { $("#save-state").textContent = msg; }

function onKey(e) {
  if (!S.seq || $("#help").open) return;
  if (e.key === "Enter" && e.target.tagName === "SELECT") { e.preventDefault(); save(true); return; }
  if (isTyping(e)) return;
  const k = e.key;
  if (k === "ArrowRight") { S.imgIdx = Math.min(S.imgIdx + 1, S.seq.images.length - 1); S.selBox = null; renderImage(); renderBoxPanel(); }
  else if (k === "ArrowLeft") { S.imgIdx = Math.max(S.imgIdx - 1, 0); S.selBox = null; renderImage(); renderBoxPanel(); }
  else if (k === "ArrowDown" || k === "j") openSeq(S.idx + 1);
  else if (k === "ArrowUp" || k === "k") openSeq(S.idx - 1);
  else if (["1", "2", "3", "4", "5"].includes(k)) setVerdict(["correct", "empty", "wrong_label", "missed_animal", "unsure"][+k - 1]);
  else if (k === "Enter") save(true);
  else if (k === "w" || k === "W") { $("#show-weak").checked = !$("#show-weak").checked; S.showWeak = $("#show-weak").checked; renderImage(); }
  else if (k === "Delete" || k === "Backspace") toggleDelete();
  else if ((k === "a" || k === "A") && S.selBox != null) $("#bx-all")?.click();
  else if (k === "?") $("#help").showModal();
  else if (k === "Escape") { S.selBox = null; renderImage(); renderBoxPanel(); }
  else return;
  e.preventDefault();
}

init().catch(err => { document.body.insertAdjacentHTML("afterbegin", `<pre style="color:#b5532f;padding:8px">${esc(err.message)}</pre>`); });
