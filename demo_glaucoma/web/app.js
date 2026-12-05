import { binaryMetrics, compare, confusionMatrix, forTask, labels, ternaryMetrics, withThresholdRule } from "./comparisons.mjs";

const $ = (id) => document.getElementById(id);
const modeInputs = [...document.querySelectorAll("input[name=mode]")];
const top3Inputs = [...document.querySelectorAll("input[name=top3-exp]")];
const sizeInputs = [...document.querySelectorAll("input[name=sample-size]")];
const modelSelect = $("model");
const retina = $("retina");
const viewport = $("image-viewport");
const state = {
  mode: "binary",
  top3Exp: "lodo",
  sampleSize: "quick",
  evalCohortFilter: "all",
  thresholdRule: "cons",
  evaluation: null,
  catalogReady: false,
  scope: null,
  pair: false,
  baseline: false,
  localModel: "",
  models: new Map(),
  cohorts: new Map(),
  examples: [],
  expandedExamples: [],
  exampleSelection: "",
  page: 0,
  exampleCache: new Map(),
  localRows: [],
  rows: [],
  active: null,
  nextId: 1,
  running: false,
  processing: null,
  importing: false,
  progress: null,
  filterStatus: "all",
  filterSource: "all",
  zoomed: false,
  abortController: null,
};
const MAX_ROWS = 12;
const PAGE_SIZE = 24;
const percent = new Intl.NumberFormat("es-CO", { style: "percent", maximumFractionDigits: 1 });

function node(tag, content = "", className = "") {
  const element = document.createElement(tag);
  element.textContent = content;
  if (className) element.className = className;
  return element;
}

function badge(content, tone = "neutral") {
  return node("span", content, `badge ${tone}`);
}

function buttonStatus(result, row) {
  if (row && state.processing === row) return ["Procesando…", "working"];
  if (row && !eligibility(row)) return ["Sin modelo", "neutral"];
  switch (result?.status) {
    case "ok": return ["Procesado", "good"];
    case "error": return ["Error", "bad"];
    default: return ["Pendiente", "neutral"];
  }
}

function experiment() {
  if (state.scope === "local") return "exploratorio";
  return state.cohorts.get(state.scope)?.internal ? "exp04" : "exp05-lodo";
}

function top3GroupsFor(row) {
  if (state.scope === "local") return [];
  if (state.top3Exp === "stages") {
    const g = (state.evaluation?.stages_top3 || [])[0];
    return g ? [{
      label: g.label,
      family: g.family,
      firstId: g.binary,
      secondId: g.ternary,
      firstTitle: "Binario (2→2)",
      secondTitle: "Trinario (3→2)",
    }] : [];
  }
  const cohort = state.cohorts.get(row?.dataset_id ?? state.scope);
  const g = (cohort?.lodo_top3 || [])[0];
  return g ? [{
    label: g.label,
    family: g.family,
    firstId: g.base,
    secondId: g.aumento,
    firstTitle: "Base",
    secondTitle: "Con aumento",
  }] : [];
}

function routesFor(row) {
  if (state.scope === "local") return state.localModel ? [state.localModel] : [];
  if (state.top3Exp === "stages") {
    const g = (state.evaluation?.stages_top3 || [])[0];
    return g ? [g.binary, g.ternary] : [];
  }
  const cohort = state.cohorts.get(row?.dataset_id ?? state.scope);
  if (!cohort) return [];
  if (cohort.lodo_top3?.length) {
    const g = cohort.lodo_top3[0];
    return [g.base, g.aumento];
  }
  const { model, baseline } = cohort.lodo;
  if (state.baseline) return [baseline];
  return state.pair ? [baseline, model] : [model];
}

function ready(modelId) {
  return state.models.get(modelId)?.status === "ready";
}

function eligibility(row) {
  const routes = routesFor(row);
  return routes.length > 0 && routes.every(ready);
}

function applyRule(res, modelId) {
  return withThresholdRule(res, state.models.get(modelId), state.thresholdRule);
}

function currentResult(row) {
  if (!row) return null;
  const routes = routesFor(row);
  const results = routes.map((id) => applyRule(row.results.get(id), id));
  if (results.length < 2) return results[0];
  const [base, candidate] = results;
  const failed = results.find((item) => item?.status === "error");
  if (failed) return failed;
  if (results.every((item) => item?.status === "ok")) {
    return { status: "ok", mode: "compare", base, candidate };
  }
  return null;
}

function armTitles() {
  return state.top3Exp === "stages"
    ? ["Binario 2→2 (EfficientNet-V2-S)", "Trinario 3→2 (EfficientNet-V2-S)"]
    : ["Base (MobileNet-V3-L)", "Con aumento (MobileNet-V3-L)"];
}

function taskCaption() {
  return { ternary: "Trinaria", derived: "Binaria derivada", binary: "Binaria" }[state.mode];
}

function showModelStatus() {
  if (!state.catalogReady) return;
  const status = $("model-status");
  status.classList.remove("error");
  if (state.scope === "local") {
    status.textContent = state.localModel
      ? taskCaption() + " exploratoria · procedencia sin verificar."
      : "Elige un modelo para explorar archivos de origen desconocido.";
    return;
  }
  if (!state.scope) {
    status.textContent = "Elige un dataset para asignar el modelo.";
    return;
  }
  if (state.scope === "lodo") {
    const unavailable = [...new Set(state.rows.filter((row) => !eligibility(row)).map((row) => row.source))];
    const note = unavailable.length ? " Sin pesos para este análisis: " + unavailable.join(", ") + "." : "";
    status.textContent = "MobileNet-V3-Large (#1 del cribado) · Base vs. Con aumento (LODO, semilla " + state.lodoSeed + ")." + note;
    status.classList.toggle("error", unavailable.length > 0);
    return;
  }
  const routes = routesFor();
  const missing = routes.filter((id) => !ready(id));
  status.textContent = (state.top3Exp === "stages"
    ? "EfficientNet-V2-S (mejor en estadios) · Moondream (2→2 vs. 3→2, semilla 42)"
    : "MobileNet-V3-Large (#1 del cribado) · LODO semilla " + state.lodoSeed)
    + (missing.length ? ". Peso no disponible: " + missing.map(modelCaption).join(", ") + "." : "");
  status.classList.toggle("error", missing.length > 0);
}

function comparisonText(comparison) {
  if (!comparison) return null;
  const outcome = comparison.match ? "Coincide" : "Discrepa";
  return badge(outcome, comparison.match ? "good" : "bad");
}

const manualOptions = [
  ["binary:normal", "Sano"], ["binary:glaucoma", "Glaucoma"],
  ["ternary:normal", "Sano"], ["ternary:early", "Temprano"], ["ternary:advanced", "Avanzado"],
];

function referenceSection(row, result) {
  const section = node("div", "", "reference");
  const ref = row.reference;
  const line = node("div", "", "reference-line");
  const comparison = result?.mode === "compare" ? null : compare(result, ref, state.mode);

  if (row.file) {
    const select = node("select");
    select.id = "manual-label";
    const label = node("label", "Editar referencia", "field-label");
    label.htmlFor = select.id;
    select.add(new Option("Sin etiqueta de referencia", ""));
    for (const [level, name] of [["binary", "Binaria"], ["ternary", "Trinaria"]]) {
      const group = document.createElement("optgroup");
      group.label = name;
      manualOptions.filter(([value]) => value.startsWith(level + ":"))
        .forEach(([value, text]) => group.append(new Option(text, value)));
      select.append(group);
    }
    select.value = ref ? `${ref.level}:${ref.label}` : "";
    select.disabled = state.running || state.importing;
    select.addEventListener("change", () => {
      const [level, label] = select.value.split(":");
      row.reference = level ? { level, label } : null;
      showCase();
      $("manual-label").focus({ preventScroll: true });
      showTable();
      showSummary();
      showEvaluation();
    });
    section.append(label, select);
  } else {
    section.append(node("p", "Referencia", "field-label"));
    if (ref) line.append(node("strong", labels[ref.label]), node("span", ref.level === "binary" ? "Binaria" : "Trinaria", "dim"));
    else line.append(node("span", "Sin etiqueta de referencia", "dim"));
  }

  if (comparison) line.append(comparisonText(comparison));
  if (line.childElementCount) section.append(line);
  if (comparison?.level === "derived") {
    const { projected } = comparison;
    const detail = `Comparación binaria derivada · ${labels[projected.label]} · P(Temprano) + P(Avanzado) = ${percent.format(projected.score)} · umbral ${percent.format(projected.threshold)}.`;
    section.append(node("p", detail, "comparison-note"));
  } else if (comparison?.level === "grouped") {
    section.append(node("p", `Referencia agrupada a binario · ${labels[comparison.expected]}.`, "comparison-note"));
  } else if (ref?.level === "binary" && state.mode === "ternary") {
    section.append(node("p", "La evaluación por estadio requiere una referencia trinaria.", "comparison-note"));
  }
  return section;
}

function renderArmCard(title, res, ref, extraClass = "") {
  const card = node("div", "", `arm-card ${extraClass}`.trim());
  const head = node("div", "", "arm-head");
  head.append(node("span", title, "arm-title"));
  const comp = compare(res, ref, state.mode);
  if (comp) head.append(comparisonText(comp));
  const predRow = node("div", "", "arm-pred");
  const displayed = forTask(res, state.mode);
  predRow.append(node("strong", labels[displayed?.prediction] || "—"));
  const tau = displayed?.decision_summary?.threshold;
  if (tau != null) predRow.append(node("span", `τ = ${percent.format(tau)}`, "dim"));
  const scores = node("div", "", "scores");
  for (const item of displayed?.scores || []) {
    const line = node("div", "", "score");
    const meter = node("meter");
    meter.min = 0;
    meter.max = 1;
    meter.value = item.score;
    meter.setAttribute("aria-label", `${title} ${labels[item.label]}`);
    line.append(node("span", labels[item.label]), node("span", percent.format(item.score)), meter);
    scores.append(line);
  }
  card.append(head, predRow, scores);
  return card;
}

function modelCaption(modelId) {
  const m = state.models.get(modelId);
  if (!m) return modelId || "";
  return m.name.replace("ConvNeXt-Tiny · ", "");
}

function setZoom(enabled) {
  state.zoomed = enabled && !viewport.hidden;
  $("image-stage").classList.toggle("zoomed", state.zoomed);
  $("toggle-zoom").setAttribute("aria-pressed", String(state.zoomed));
  if (state.zoomed) viewport.scrollTo(viewport.clientWidth / 2, viewport.clientHeight / 2);
}

function showCase() {
  const index = state.rows.findIndex((row) => row.id === state.active);
  const row = state.rows[index];
  const result = currentResult(row);
  $("case-count").textContent = row ? `Imagen ${index + 1} de ${state.rows.length}` : "Sin imagen";
  $("image-name").textContent = row?.name || "";
  $("image-source").textContent = row?.source || "";
  const empty = $("image-empty");
  if (!row) {
    retina.removeAttribute("src");
    viewport.hidden = true;
    setZoom(false);
    empty.hidden = false;
    empty.lastElementChild.textContent = "Agrega una imagen o elige ejemplos";
  } else if (retina.getAttribute("src") !== row.url) {
    retina.alt = `Retinografía ${row.name}`;
    viewport.hidden = true;
    setZoom(false);
    empty.hidden = false;
    empty.lastElementChild.textContent = "Cargando vista previa…";
    retina.src = row.url;
  }

  const [status, tone] = buttonStatus(result, row);
  $("result-status").textContent = status;
  $("result-status").className = `badge ${tone}`;
  $("result-status").hidden = !row;
  const output = $("result-output");
  output.replaceChildren();
  const displayed = forTask(result, state.mode);
  if (row && state.scope !== "local") {
    output.append(node("p", state.top3Exp === "stages"
      ? "EfficientNet-V2-S · Moondream (2→2 vs. 3→2)"
      : "MobileNet-V3-Large · LODO sin " + row.source, "model-context"));
  }
  if (result?.status === "ok" && top3GroupsFor(row).length) {
    const groups = top3GroupsFor(row);
    const tbl = node("table", "", "top3-mini-table");
    const thead = tbl.createTHead().insertRow();
    for (const h of ["Arquitectura", groups[0].firstTitle, groups[0].secondTitle]) {
      thead.append(node("th", h));
    }
    const tbody = tbl.createTBody();
    for (const g of groups) {
      const r1 = applyRule(row.results.get(g.firstId), g.firstId);
      const r2 = applyRule(row.results.get(g.secondId), g.secondId);
      const tr = tbody.insertRow();
      tr.append(node("td", g.label));
      for (const r of [r1, r2]) {
        const isTern = r?.scores?.some((s) => s.label === "early" || s.label === "advanced");
        const proj = isTern ? r?.binary_projection : null;
        const lbl = proj ? `${labels[r.prediction]} (2c: ${labels[proj.label]})` : labels[r?.prediction] || "—";
        const pos = r?.decision_summary?.positive_score;
        tr.append(node("td", pos != null ? `${lbl} · ${percent.format(pos)}` : lbl));
      }
    }
    const diag = result.base?.diagnostics || result.diagnostics;
    if (diag) {
      const framingLabel = diag.framing_profile === "campo_amplio" ? "Campo amplio"
        : diag.framing_profile === "encuadre_lleno" ? "Recorte papilar (100%)" : "Borde parcial";
      output.append(node("p", `${framingLabel} · Luma mediana: ${diag.luma_median} · Casi negro: ${diag.near_black_pct}%`, "model-context"));
    }
    output.append(tbl);
  } else if (result?.status === "ok" && result.mode === "compare") {
    const wrap = node("div", "", "compare-arms");
    const [baseTitle, candidateTitle] = armTitles();
    wrap.append(
      renderArmCard(baseTitle, result.base, row.reference, "arm-base"),
      renderArmCard(candidateTitle, result.candidate, row.reference, "arm-aug"),
    );
    output.append(wrap);
    const base = forTask(result.base, state.mode);
    const candidate = forTask(result.candidate, state.mode);
    if (base && candidate && base.prediction !== candidate.prediction) {
      output.append(node("p", `Las predicciones discrepan: ${labels[base.prediction]} y ${labels[candidate.prediction]}.`, "flip-note"));
    }
  } else if (displayed) {
    const prediction = node("div", "", "prediction");
    const predHead = node("div", "", "pred-head");
    predHead.append(node("p", "Clase predicha", "field-label"));
    const tau = displayed.decision_summary?.threshold;
    if (tau != null) predHead.append(node("span", `τ = ${percent.format(tau)}`, "pred-tau"));
    prediction.append(predHead, node("strong", labels[displayed.prediction]));
    const scores = node("div", "", "scores");
    for (const item of displayed.scores) {
      const line = node("div", "", "score");
      const meter = node("meter");
      meter.min = 0;
      meter.max = 1;
      meter.value = item.score;
      meter.setAttribute("aria-label", labels[item.label]);
      line.append(node("span", labels[item.label]), node("span", percent.format(item.score)), meter);
      scores.append(line);
    }
    output.append(prediction, scores);
  } else {
    const message = result?.message || (!row ? "Aquí verás la predicción y su referencia." : "");
    if (message) output.append(node("p", message, result ? "waiting row-error" : "waiting"));
  }
  showReference(row);
}

function showReference(row) {
  const container = $("reference-output");
  if (row) container.replaceChildren(referenceSection(row, currentResult(row)));
  else container.replaceChildren();
}

function openCase(id, focusViewer = false) {
  state.active = id;
  showCase();
  showControls();
  for (const row of $("rows").rows) {
    const selected = row.dataset.id === id;
    row.classList.toggle("active", selected);
    row.querySelector("button")?.setAttribute("aria-pressed", String(selected));
  }
  if (focusViewer) {
    $("viewer-heading").focus();
    $("viewer-heading").scrollIntoView({ block: "nearest" });
  }
}

function removeRow(id) {
  if (state.running || state.importing) return;
  const idx = state.rows.findIndex((r) => r.id === id);
  if (idx === -1) return;
  const [removed] = state.rows.splice(idx, 1);
  if (removed?.file) URL.revokeObjectURL(removed.url);
  if (state.active === id) {
    const next = state.rows[idx] || state.rows[idx - 1] || null;
    state.active = next?.id || null;
  }
  if (!state.rows.length) {
    state.progress = null;
    $("input-feedback").textContent = "";
    $("run-feedback").textContent = "";
  }
  if (!state.rows.some((row) => row.file)) {
    $("csv-help").open = false;
    showFeedback();
  }
  render();
}

function sourceCounts(rows) {
  const counts = new Map();
  for (const { source } of rows) counts.set(source, (counts.get(source) || 0) + 1);
  return counts;
}

function rowMatchesFilter(row, compareMode) {
  if (state.filterSource !== "all" && row.source !== state.filterSource) return false;
  if (state.filterStatus === "all") return true;
  const result = currentResult(row);
  if (state.filterStatus === "error") return result?.status === "error";
  if (result?.status !== "ok") return false;
  const ref = row.reference;
  if (compareMode && result.mode === "compare") {
    const cBase = compare(result.base, ref, state.mode);
    const cAug = compare(result.candidate, ref, state.mode);
    if (!cBase || !cAug) return false;
    const bothMatch = cBase.match && cAug.match;
    return state.filterStatus === "match" ? bothMatch : !bothMatch;
  }
  const comp = compare(result, ref, state.mode);
  if (!comp) return false;
  return state.filterStatus === "match" ? comp.match : !comp.match;
}

function tableRow(row, compareMode) {
  const tr = node("tr");
  tr.dataset.id = row.id;
  tr.classList.toggle("active", row.id === state.active);
  const result = currentResult(row);
  const ref = row.reference;
  const imageCell = node("td");
  const button = node("button", "", "row-image");
  button.type = "button";
  button.setAttribute("aria-pressed", String(row.id === state.active));
  button.setAttribute("aria-label", `Inspeccionar ${row.name} · ${row.id}`);
  const thumb = node("img", "", "thumb");
  thumb.alt = "";
  thumb.loading = "lazy";
  thumb.addEventListener("error", () => thumb.replaceWith(node("span", "", "thumb")), { once: true });
  thumb.src = row.url;
  const filename = node("span");
  filename.append(node("span", row.name, "row-name"), node("span", row.file ? `${row.id} · Archivo local` : row.source, "row-id"));
  button.append(thumb, filename);
  button.addEventListener("click", () => openCase(row.id, true));
  imageCell.append(button);

  const refCell = node("td");
  refCell.append(node("span", ref ? labels[ref.label] : "Sin etiqueta de referencia", ref ? "" : "dim"));
  if (ref) {
    const refLevel = ref.level === "ternary" ? "Trinaria" : "Binaria";
    refCell.append(node("span", refLevel, "row-id"));
  }

  const statusCell = node("td");
  const statusWrap = node("div", "", "row-status-wrap");
  const statusStack = node("div");
  statusStack.append(badge(...buttonStatus(result, row)));
  if (result?.message && state.processing !== row) statusStack.append(node("span", result.message, "row-error"));
  const removeBtn = node("button", "×", "row-remove");
  removeBtn.type = "button";
  removeBtn.title = `Quitar ${row.name}`;
  removeBtn.setAttribute("aria-label", `Quitar ${row.name} del lote`);
  removeBtn.disabled = state.running || state.importing;
  removeBtn.addEventListener("click", () => removeRow(row.id));
  statusWrap.append(statusStack, removeBtn);
  statusCell.append(statusWrap);

  if (compareMode) {
    const baseRes = result?.status === "ok" ? result.base : null;
    const augRes = result?.status === "ok" ? result.candidate : null;
    const baseCell = node("td");
    if (baseRes) {
      const box = node("div", "", "cell-stack");
      box.append(node("span", labels[forTask(baseRes, state.mode)?.prediction] || "—"));
      const cBase = compare(baseRes, ref, state.mode);
      if (cBase) box.append(comparisonText(cBase));
      baseCell.append(box);
    } else {
      baseCell.textContent = "—";
    }
    const augCell = node("td");
    if (augRes) {
      const box = node("div", "", "cell-stack");
      box.append(node("span", labels[forTask(augRes, state.mode)?.prediction] || "—"));
      const cAug = compare(augRes, ref, state.mode);
      if (cAug) box.append(comparisonText(cAug));
      augCell.append(box);
    } else {
      augCell.textContent = "—";
    }
    tr.append(imageCell, baseCell, augCell, refCell, statusCell);
  } else {
    const comparison = compare(result, ref, state.mode);
    const predCell = node("td", labels[forTask(result, state.mode)?.prediction] || "—");
    const compCell = node("td", comparison ? "" : "—");
    if (comparison) {
      compCell.append(comparisonText(comparison));
      if (comparison.level === "derived") compCell.append(node("span", "Binaria derivada", "row-id"));
      if (comparison.level === "grouped") compCell.append(node("span", "Referencia agrupada", "row-id"));
    }
    tr.append(imageCell, predCell, refCell, compCell, statusCell);
  }
  return tr;
}

function syncSourceFilter() {
  const select = $("filter-source");
  const counts = sourceCounts(state.rows);
  const options = [new Option("Todos los orígenes", "all")];
  for (const [src, cnt] of counts) options.push(new Option(`${src} (${cnt})`, src));
  const prev = state.filterSource;
  select.replaceChildren(...options);
  if (prev !== "all" && counts.has(prev)) {
    select.value = prev;
  } else {
    state.filterSource = "all";
    select.value = "all";
  }
  select.hidden = counts.size <= 1;
}

function showFilters() {
  const paired = state.pair;
  const hasResults = state.rows.some((row) => ["ok", "error"].includes(currentResult(row)?.status));
  const pills = $("filter-pills");
  pills.querySelector('[data-filter="match"]').textContent = paired ? "Coinciden ambos" : "Coinciden";
  pills.querySelector('[data-filter="mismatch"]').textContent = paired ? "Discrepa algún modelo" : "Discrepan";
  pills.hidden = !hasResults && state.filterStatus === "all";
  $("batch-toolbar").hidden = pills.hidden && $("filter-source").hidden;
  for (const pill of pills.children) {
    pill.setAttribute("aria-pressed", String(pill.dataset.filter === state.filterStatus));
  }
}

function showTable() {
  const active = document.activeElement;
  const focusedRow = active.closest("tr")?.dataset.id;
  const focusedAction = active.classList.contains("row-remove") ? ".row-remove" : ".row-image";
  const compareMode = state.pair;
  const headers = compareMode
    ? ["Imagen", ...armTitles(), "Referencia", "Estado"]
    : ["Imagen", "Predicción", "Referencia", "Comparación", "Estado"];
  const headerRow = $("batch-header-row");
  if (headerRow) {
    headerRow.replaceChildren(...headers.map((text) => {
      const th = node("th", text);
      th.scope = "col";
      return th;
    }));
  }
  const rows = $("rows");
  const matching = state.rows.filter((row) => rowMatchesFilter(row, compareMode));
  const pages = Math.ceil(matching.length / PAGE_SIZE);
  state.page = Math.min(state.page, Math.max(0, pages - 1));
  const offset = state.page * PAGE_SIZE;
  const visible = matching.slice(offset, offset + PAGE_SIZE);
  $("batch-pagination").hidden = pages < 2;
  $("batch-prev").disabled = state.page === 0;
  $("batch-next").disabled = state.page + 1 >= pages;
  const pageLabel = `${offset + 1}–${offset + visible.length} de ${matching.length}`;
  if ($("batch-page").textContent !== pageLabel) $("batch-page").textContent = pageLabel;
  if (visible.length) {
    rows.replaceChildren(...visible.map((row) => tableRow(row, compareMode)));
  } else {
    const row = node("tr");
    const msg = state.rows.length ? "Ningún caso coincide con el filtro seleccionado." : "El lote está vacío.";
    const cell = node("td", msg, "table-empty");
    cell.colSpan = 5;
    row.append(cell);
    rows.replaceChildren(row);
  }
  showFilters();
  if (focusedRow) {
    const replacement = [...rows.rows].find((row) => row.dataset.id === focusedRow)?.querySelector(focusedAction);
    const fallback = rows.querySelector(".row-image") || $("filter-pills").querySelector('[aria-pressed="true"]');
    (replacement && !replacement.disabled ? replacement : state.rows.length ? fallback : $("dropzone"))
      ?.focus({ preventScroll: true });
  }
}

function updateRowInTable(row) {
  const rows = $("rows");
  const existing = [...rows.rows].find((tr) => tr.dataset.id === row.id);
  const compareMode = state.pair;
  if (existing && rowMatchesFilter(row, compareMode) && !existing.contains(document.activeElement)) {
    existing.replaceWith(tableRow(row, compareMode));
    showFilters();
  } else if (existing || (state.filterStatus !== "all" && rowMatchesFilter(row, compareMode))) {
    showTable();
  } else {
    showFilters();
  }
}

function showSummary() {
  const total = state.rows.length;
  const available = state.rows.filter(eligibility);
  const results = available.map(currentResult);
  const done = results.filter((result) => result?.status === "ok").length;
  const failures = results.filter((result) => result?.status === "error").length;
  const pending = available.length - done - failures;
  const unavailable = total - available.length;
  $("batch-count").textContent = total + (total === 1 ? " archivo" : " archivos");
  $("batch-summary").textContent = [
    done ? done + " con predicción" : "",
    pending ? pending + " pendientes" : "",
    failures ? failures + " con error" : "",
    unavailable ? unavailable + " sin modelo asignado o disponible" : "",
  ].filter(Boolean).join(" · ");
  $("progress-wrap").hidden = !state.running || !state.progress;
  if (state.progress) {
    const { done, total } = state.progress;
    $("progress").max = total;
    $("progress").value = done;
    $("progress-label").textContent = done + " / " + total;
  }
}

const dec3 = new Intl.NumberFormat("es-CO", { minimumFractionDigits: 3, maximumFractionDigits: 3 });
const pct1 = new Intl.NumberFormat("es-CO", { style: "percent", maximumFractionDigits: 1 });
const fmtDec = (v) => (v == null || Number.isNaN(v) ? "—" : dec3.format(v));
const fmtPct = (v) => (v == null || Number.isNaN(v) ? "—" : pct1.format(v));

function buildMetricsPanel(title, groups, baselineBySource = null) {
  const panel = node("div", "", "metrics-panel");
  if (title) panel.append(node("h4", title, "metrics-panel-title"));

  const wrap = node("div", "", "table-wrap");
  wrap.tabIndex = 0;
  wrap.setAttribute("role", "region");
  wrap.setAttribute("aria-label", title || "Métricas por origen");
  const table = node("table", "", "metrics-table");
  const thead = table.createTHead().insertRow();
  const ternary = state.mode === "ternary";
  const columns = ternary
    ? ["Dataset", "n (Sano/Temprano/Avanzado)", "Exactitud", "F1 macro"]
    : ["Dataset", "n (+/−)", "Exact.", "Prec.", "Sens.", "Espec.", "TFP", "TFN", "F1 macro", "AUROC"];
  for (const col of columns) {
    const th = node("th", col);
    th.scope = "col";
    thead.append(th);
  }
  const tbody = table.createTBody();
  for (const group of groups) {
    const m = group.metrics;
    const base = baselineBySource?.get(group.name);
    const tr = tbody.insertRow();
    const datasetCell = node("td", group.name);
    const modelId = group.cases[0].result.model_id;
    const modelName = (state.models.get(modelId)?.name || modelId)
      .replace(" (Aumento escala)", " · Con aumento de escala")
      .replace(" (Sin aumento)", " · Sin aumento de escala");
    datasetCell.append(node("span", modelName, "metrics-model"));
    const support = ternary ? m.support.join("/") : `${m.pos}/${m.neg}`;
    tr.append(
      datasetCell,
      node("td", `${m.n} (${support})`),
      node("td", fmtPct(m.accuracy)),
    );
    if (!ternary) tr.append(...[m.precision, m.sensitivity, m.specificity, m.fpr, m.fnr]
      .map((value) => node("td", fmtPct(value))));
    const f1Cell = node("td");
    f1Cell.append(document.createTextNode(fmtDec(m.f1Macro)));
    if (base && m.f1Macro != null && base.f1Macro != null) {
      const df1 = 100 * (m.f1Macro - base.f1Macro);
      if (Math.abs(df1) >= 0.05) {
        f1Cell.append(node("span", `${df1 > 0 ? "+" : ""}${df1.toFixed(1)}`, `delta-chip ${df1 > 0 ? "delta-up" : "delta-down"}`));
      }
    }
    const aucCell = node("td");
    aucCell.append(document.createTextNode(fmtDec(m.auroc)));
    if (base && m.auroc != null && base.auroc != null) {
      const dauc = 100 * (m.auroc - base.auroc);
      if (Math.abs(dauc) >= 0.05) {
        aucCell.append(node("span", `${dauc > 0 ? "+" : ""}${dauc.toFixed(1)}`, `delta-chip ${dauc > 0 ? "delta-up" : "delta-down"}`));
      }
    }
    tr.append(f1Cell);
    if (!ternary) tr.append(aucCell);
  }
  wrap.append(table);
  panel.append(wrap);
  return panel;
}

function collectEvaluation() {
  const groups = new Map();
  let included = 0;
  let withoutReference = 0;
  let incompatible = 0;
  for (const row of state.rows) {
    const result = currentResult(row);
    if (result?.status !== "ok") continue;
    if (!row.reference) {
      withoutReference++;
      continue;
    }
    const results = state.pair ? [result.base, result.candidate] : [result];
    if (!results.every((entry) => compare(entry, row.reference, state.mode))) {
      incompatible++;
      continue;
    }
    if (!groups.has(row.source)) groups.set(row.source, results.map(() => []));
    results.forEach((entry, index) => groups.get(row.source)[index].push({ result: entry, reference: row.reference }));
    included++;
  }
  return { groups, included, withoutReference, incompatible };
}

function buildMatrixNode(titleText, cases, batchSize = null) {
  const { classes, counts, total } = confusionMatrix(cases, state.mode);
  const wrapper = node("div", "", "matrix");
  const table = node("table");
  const tally = batchSize === null ? total + (total === 1 ? " caso" : " casos") : total + " de " + batchSize + " casos";
  table.append(node("caption", titleText + " · " + tally));
  const header = table.createTHead().insertRow();
  for (const label of ["Referencia", ...classes.map((key) => labels[key])]) {
    const cell = node("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  classes.forEach((label, rowIndex) => {
    const row = body.insertRow();
    const labelCell = node("th", labels[label]);
    labelCell.scope = "row";
    row.append(labelCell);
    counts[rowIndex].forEach((count, columnIndex) => {
      const tone = count ? (rowIndex === columnIndex ? "hit" : "miss") : "";
      row.append(node("td", String(count), tone));
    });
  });
  wrapper.append(table);
  return wrapper;
}

function buildMatrixWithTask(titleText, cases, taskMode) {
  const { classes, counts, total } = confusionMatrix(cases, taskMode);
  const wrapper = node("div", "", "matrix");
  const table = node("table");
  table.append(node("caption", titleText + " · " + total + (total === 1 ? " caso" : " casos")));
  const header = table.createTHead().insertRow();
  for (const label of ["Ref.", ...classes.map((key) => labels[key])]) {
    const cell = node("th", label);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  classes.forEach((label, rowIndex) => {
    const row = body.insertRow();
    const labelCell = node("th", labels[label]);
    labelCell.scope = "row";
    row.append(labelCell);
    counts[rowIndex].forEach((count, columnIndex) => {
      const tone = count ? (rowIndex === columnIndex ? "hit" : "miss") : "";
      row.append(node("td", String(count), tone));
    });
  });
  wrapper.append(table);
  return wrapper;
}

function renderTop3Evaluation() {
  const host = $("top3-evaluation");
  const isTop3 = state.scope !== "local" && state.rows.some((r) => currentResult(r)?.status === "ok");
  host.hidden = !isTop3;
  $("dataset-metrics").hidden = isTop3;
  $("confusion-matrices").parentElement.hidden = isTop3;
  $("eval-cohort-bar").hidden = true;
  if (!isTop3) return;

  const evalRows = state.rows;

  const archGroups = state.top3Exp === "stages"
    ? (state.evaluation?.stages_top3 || []).slice(0, 1).map((g) => ({
      label: g.label, family: g.family, firstId: g.binary, secondId: g.ternary,
      firstTitle: "Binario (2→2)", secondTitle: "Trinario (3→2)",
    }))
    : (() => {
      const firstRow = evalRows.find((r) => currentResult(r)?.status === "ok") || state.rows.find((r) => currentResult(r)?.status === "ok");
      const coh = state.cohorts.get(firstRow?.dataset_id ?? state.scope);
      return (coh?.lodo_top3 || []).slice(0, 1).map((g) => ({
        label: g.label, family: g.family, firstId: g.base, secondId: g.aumento,
        firstTitle: "Base", secondTitle: "Con aumento",
      }));
    })();

  const fmtPct = (v) => v == null ? "—" : (v * 100).toFixed(1).replace(".", ",") + " %";
  const fmtDec = (v) => v == null ? "—" : v.toFixed(3).replace(".", ",");

  const summaryWrap = node("div", "", "table-wrap");
  const summaryTbl = node("table", "", "metrics-table");
  const thead = summaryTbl.createTHead().insertRow();
  for (const h of ["Arquitectura", "Variante", "F1 macro", "AUROC", "Sens.", "Espec.", "TFN", "Δ F1 / Δ AUROC"]) {
    thead.append(node("th", h));
  }
  const tbody = summaryTbl.createTBody();
  const grid = node("div", "", "top3-arch-grid");

  for (const g of archGroups) {
    const cases1 = [];
    const cases2 = [];
    for (const r of evalRows) {
      if (!r.reference) continue;
      let id1 = g.firstId;
      let id2 = g.secondId;
      if (state.top3Exp === "lodo" && state.scope === "lodo") {
        const match = state.cohorts.get(r.dataset_id)?.lodo_top3?.find((x) => x.label === g.label);
        if (!match) continue;
        id1 = match.base;
        id2 = match.aumento;
      }
      const res1 = applyRule(r.results.get(id1), id1);
      const res2 = applyRule(r.results.get(id2), id2);
      if (res1?.status === "ok" && res2?.status === "ok") {
        cases1.push({ result: res1, reference: r.reference });
        cases2.push({ result: res2, reference: r.reference });
      }
    }
    const mode1 = "binary";
    const mode2 = state.top3Exp === "stages" ? "derived" : "binary";
    const m1 = binaryMetrics(cases1, mode1);
    const m2 = binaryMetrics(cases2, mode2);
    const dF1 = m1.f1Macro != null && m2.f1Macro != null ? ((m2.f1Macro - m1.f1Macro) * 100).toFixed(1) : null;
    const dAuc = m1.auroc != null && m2.auroc != null ? ((m2.auroc - m1.auroc) * 100).toFixed(1) : null;

    for (const [idxArm, [titleArm, m]] of [[g.firstTitle, m1], [g.secondTitle, m2]].entries()) {
      const tr = tbody.insertRow();
      tr.append(
        node("td", g.label),
        node("td", titleArm),
        node("td", fmtDec(m.f1Macro)),
        node("td", fmtDec(m.auroc)),
        node("td", fmtPct(m.sensitivity)),
        node("td", fmtPct(m.specificity)),
        node("td", fmtPct(m.fnr)),
        node("td", idxArm === 1 && dF1 != null && dAuc != null ? `${Number(dF1) >= 0 ? "+" : ""}${dF1.replace(".", ",")} / ${Number(dAuc) >= 0 ? "+" : ""}${dAuc.replace(".", ",")} pp` : "—"),
      );
    }

    const card = node("article", "", "top3-arch-card");
    const hdr = node("header");
    hdr.append(node("h4", g.label), node("span", g.family, "fine"));
    const matRow = node("div", "", "matrix-row");
    matRow.append(buildMatrixWithTask(g.firstTitle, cases1, mode1), buildMatrixWithTask(g.secondTitle, cases2, mode2));
    if (state.top3Exp === "stages" && cases2.some((c) => c.reference.level === "ternary")) {
      matRow.append(buildMatrixWithTask("Trinario (3×3)", cases2.filter((c) => c.reference.level === "ternary"), "ternary"));
    }
    card.append(hdr, matRow);
    grid.append(card);
  }
  summaryWrap.append(summaryTbl);
  host.replaceChildren(summaryWrap, grid);
}

function showEvaluation() {
  renderTop3Evaluation();
  const { groups, included, withoutReference, incompatible } = collectEvaluation();
  const parts = [
    included + " de " + (included + withoutReference + incompatible) + " casos con predicción incluidos",
    withoutReference ? withoutReference + " sin referencia" : "",
    incompatible ? incompatible + " con referencia incompatible" : "",
  ];
  if (state.pair) parts.push("Ambos modelos se comparan sobre los mismos casos. Δ de F1 y AUROC en puntos porcentuales");
  if (state.mode === "derived") parts.push("Temprano y Avanzado se agrupan en Glaucoma");
  const scope = {
    exp04: "Muestra ilustrativa del test interno",
    "exp05-lodo": "Muestra ilustrativa LODO",
    exploratorio: "Lote exploratorio",
  }[experiment()];
  const coverage = state.exampleSelection.startsWith("expanded:")
    ? (experiment() === "exp04" ? "Lote ampliado del test interno" : "Lote ampliado LODO")
    : scope;
  $("metrics-task-heading").textContent = "Métricas por origen · " + taskCaption();
  $("metrics-subtitle").textContent = [coverage, ...parts].filter(Boolean).join(" · ") + ".";
  $("metrics-empty").hidden = included > 0;
  $("metrics-empty").textContent = withoutReference || incompatible
    ? parts.filter(Boolean).slice(0, 3).join(" · ") + "."
    : "Las métricas y matrices aparecen al evaluar imágenes con referencia compatible.";
  $("live-evaluation").hidden = !included;
  $("global-confusion").hidden = true;
  if (!included) return;

  const metrics = $("dataset-metrics");
  const focusedTable = document.activeElement.closest(".metrics-panel .table-wrap");
  const index = [...metrics.querySelectorAll(".table-wrap")].indexOf(focusedTable);
  const titles = state.pair ? armTitles() : [""];
  const byArm = titles.map((_, index) => [...groups].map(([name, lists]) => {
    const cases = lists[index];
    const measures = state.mode === "ternary" ? ternaryMetrics(cases) : binaryMetrics(cases, state.mode);
    return { name, cases, metrics: measures };
  }));
  const baseline = new Map(byArm[0].map(({ name, metrics }) => [name, metrics]));
  metrics.classList.toggle("single", !state.pair);
  metrics.replaceChildren(...byArm.map((arm, index) =>
    buildMetricsPanel(titles[index], arm, index ? baseline : null)));
  const matrices = $("confusion-matrices");
  matrices.classList.toggle("paired", state.pair);
  matrices.replaceChildren(...[...groups].flatMap(([name, lists]) =>
    lists.map((cases, index) => buildMatrixNode([name, titles[index]].filter(Boolean).join(" · "), cases))));
  if (index >= 0) metrics.querySelectorAll(".table-wrap")[index]?.focus({ preventScroll: true });
}

function showControls() {
  const busy = state.running || state.importing;
  const local = state.scope === "local";
  const internal = experiment() === "exp04";
  const available = state.rows.filter(eligibility);
  const hasOk = available.some((row) => currentResult(row)?.status === "ok");
  const pending = available.filter((row) => currentResult(row)?.status !== "ok").length;
  const total = state.rows.length;
  const activeIdx = state.rows.findIndex((row) => row.id === state.active);
  const row = state.rows[activeIdx];

  $("task-choice").hidden = !internal;
  for (const input of modeInputs) {
    input.disabled = busy || !internal;
    input.checked = input.value === state.mode;
  }
  $("model-choice").hidden = !local;
  modelSelect.disabled = busy || !state.catalogReady;
  $("dropzone").disabled = busy;
  $("view-local").hidden = local || !state.localRows.length;
  $("view-local").disabled = busy;
  $("view-local").textContent = "Ver archivos locales (" + state.localRows.length + ")";
  for (const button of $("example-datasets").children) {
    button.disabled = busy;
    button.setAttribute("aria-pressed", String(button.dataset.scope === state.scope));
  }
  for (const input of document.querySelectorAll("#example-options input")) {
    input.disabled = busy || (input.id === "expanded-size" && !state.expandedExamples.length);
  }
  updateExpandedChoice();
  const source = state.cohorts.get(state.scope)?.source;
  const selection = source || (state.scope === "lodo" ? "Lote de cohortes · LODO binario" : "Elegir dataset");
  $("examples-summary").textContent = state.exampleSelection.startsWith("expanded:") ? selection + " · Ampliado" : selection;

  $("top3-exp-choice").hidden = local;
  for (const input of top3Inputs) {
    input.disabled = busy || local;
    input.checked = input.value === state.top3Exp;
  }
  $("size-choice").hidden = true;
  state.sampleSize = "quick";
  for (const input of sizeInputs) {
    input.disabled = busy || local || (input.value === "full" && !state.expandedExamples.length);
    input.checked = input.value === state.sampleSize;
  }
  $("quick-size").textContent = state.top3Exp === "stages" ? "Muestra rápida (6)" : "Muestra rápida (24)";
  $("full-size").textContent = state.top3Exp === "stages" ? "Test completo (95)" : "Dataset completo (1.445)";
  $("task-choice").hidden = true;
  $("compare-choice").hidden = true;
  $("compare-default").hidden = local;
  $("use-baseline").hidden = true;

  const run = $("run");
  run.hidden = state.running;
  run.disabled = busy || !available.length;
  if (!available.length) run.textContent = "Ejecutar análisis";
  else if (!local) {
    const action = !pending ? "Repetir análisis" :
      pending === available.length ? "Ejecutar análisis" : "Completar análisis";
    run.textContent = action + " (" + (pending || available.length) + ")";
  } else if (available.length === 1) run.textContent = pending ? "Evaluar imagen" : "Reevaluar imagen";
  else if (pending === available.length) run.textContent = "Ejecutar lote (" + available.length + ")";
  else if (pending) run.textContent = "Evaluar pendientes y errores (" + pending + ")";
  else run.textContent = "Reevaluar lote (" + available.length + ")";

  const runOne = $("run-one");
  runOne.hidden = total < 2 || available.length === 1;
  runOne.disabled = busy || !row || !eligibility(row);
  runOne.textContent = currentResult(row)?.status === "ok" ? "Reevaluar esta imagen" : "Evaluar esta imagen";
  $("cancel-run").hidden = !state.running;
  $("batch").hidden = !total;
  $("clear").disabled = busy;
  $("import-csv").disabled = busy;
  $("csv-help").hidden = !local || !total;
  $("export-csv").hidden = !hasOk;
  $("export-csv").disabled = busy;
  $("prev-case").disabled = activeIdx <= 0;
  $("next-case").disabled = activeIdx < 0 || activeIdx >= total - 1;
  $("toggle-zoom").disabled = viewport.hidden;
}

function render() {
  showCase();
  showModelStatus();
  syncSourceFilter();
  showTable();
  showSummary();
  showEvaluation();
  showControls();
}

function showFeedback(message = "", issues = [], ok = false) {
  const container = $("csv-feedback");
  container.hidden = !message && !issues.length;
  container.classList.toggle("ok", ok && issues.length === 0);
  container.replaceChildren(node("p", message));
  if (issues.length) {
    const list = node("ul");
    for (const issue of issues) list.append(node("li", issue));
    container.append(list);
  }
}

function resetViewFeedback() {
  state.page = 0;
  state.progress = null;
  state.filterStatus = "all";
  state.filterSource = "all";
  $("input-feedback").textContent = "";
  $("run-feedback").textContent = "";
}

function resetBatch() {
  if (state.scope === "local") {
    for (const row of state.localRows) URL.revokeObjectURL(row.url);
    state.localRows = [];
    state.nextId = 1;
    state.localModel = "";
    modelSelect.value = "";
    showFeedback();
  } else {
    for (const row of state.rows) state.exampleCache.delete(row.id);
  }
  state.rows = [];
  state.active = null;
  state.scope = null;
  state.exampleSelection = "";
  state.mode = "binary";
  state.pair = false;
  state.baseline = false;
  resetViewFeedback();
  $("csv-help").open = false;
  $("example-options").open = false;
}

function setScope(scope, rows, active = rows[0]?.id) {
  if (scope === "local") state.exampleSelection = "";
  state.scope = scope;
  state.rows = rows;
  state.active = active ?? null;
  state.pair = scope !== "local";
  state.baseline = false;
  if (scope !== "local") {
    state.top3Exp = scope === "moondream" ? "stages" : "lodo";
  }
  state.mode = state.top3Exp === "stages" && scope !== "local" ? "derived" : "binary";
  if (scope === "local") state.mode = state.models.get(state.localModel)?.mode ?? "binary";
  resetViewFeedback();
  $("csv-help").open = false;
  render();
}

function loadExamples(scope, cohortIds = null) {
  const selection = cohortIds ? "expanded:" + cohortIds.join(",") : "quick:" + scope;
  if (state.scope === scope && state.exampleSelection === selection && state.rows.length) return;
  const entries = cohortIds
    ? state.expandedExamples.filter((entry) => cohortIds.includes(entry.dataset_id))
    : state.examples.filter((entry) => scope === "lodo" || entry.dataset_id === scope);
  const rows = entries.map((entry) => {
    if (!state.exampleCache.has(entry.id)) {
      state.exampleCache.set(entry.id, {
        ...entry,
        url: "/api/examples/" + encodeURIComponent(entry.id) + "/image",
        results: new Map(),
      });
    }
    return state.exampleCache.get(entry.id);
  });
  state.exampleSelection = selection;
  setScope(scope, rows);
}

function upload(files) {
  if (!files.length || state.running || state.importing) return;
  const available = MAX_ROWS - state.localRows.length;
  if (available <= 0) {
    setScope("local", state.localRows);
    $("input-feedback").textContent = "El lote local alcanzó el máximo de " + MAX_ROWS + " archivos.";
    return;
  }
  const added = Array.from(files).slice(0, available).map((file) => ({
    id: "U" + String(state.nextId++).padStart(3, "0"),
    file,
    name: file.name,
    source: "Archivo local",
    url: URL.createObjectURL(file),
    reference: null,
    results: new Map(),
  }));
  state.localRows.push(...added);
  setScope("local", state.localRows, added[0].id);
  if (files.length > available) {
    $("input-feedback").textContent = "Se agregaron " + added.length + " de " + files.length + " archivos. El lote admite " + MAX_ROWS + ".";
  }
}

async function predict(row, modelId, signal) {
  const query = new URLSearchParams({ model_id: modelId });
  if (!row.file) query.set("example_id", row.id);
  const response = await fetch(`/api/predict?${query}`, {
    method: "POST",
    headers: { "Content-Type": "application/octet-stream" },
    body: row.file,
    signal,
  });
  return response.json();
}

async function evaluateRow(row, signal) {
  const repeat = currentResult(row)?.status === "ok";
  const models = routesFor(row).filter((id) => repeat || row.results.get(id)?.status !== "ok");
  return Promise.all(models.map(async (id) => {
    try {
      return [id, await predict(row, id, signal)];
    } catch {
      return [id, { status: "error", model_id: id, message: "No se pudo comunicar con el motor local." }];
    }
  }));
}

function showRunRow(row) {
  updateRowInTable(row);
  if (row.id === state.active) showCase();
}

async function runRows(targetRows, trigger) {
  if (state.running || state.importing || !targetRows.length) return;
  state.running = true;
  const controller = new AbortController();
  state.abortController = controller;
  state.progress = { done: 0, total: targetRows.length };
  $("run-feedback").textContent = "";
  const cancel = $("cancel-run");
  cancel.textContent = "Cancelar";
  cancel.removeAttribute("aria-disabled");
  showControls();
  cancel.focus();
  showTable();
  showCase();
  showSummary();
  let lastMetricsUpdate = -Infinity;
  try {
    if (targetRows.length > 1 && targetRows.every((r) => !r.file && r.id)) {
      const items = targetRows.map((r) => ({ example_id: r.id, model_ids: routesFor(r) }));
      const response = await fetch("/api/predict_batch", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ items }),
        signal: controller.signal,
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.message || "Error en lote");
      const byEx = new Map(targetRows.map((r) => [r.id, r]));
      for (const item of payload.results) {
        byEx.get(item.example_id)?.results.set(item.model_id, item.result);
      }
      state.progress.done = targetRows.length;
    } else {
      for (const row of targetRows) {
        if (controller.signal.aborted) break;
        state.processing = row;
        showRunRow(row);
        const results = await evaluateRow(row, controller.signal);
        if (controller.signal.aborted) break;
        for (const [id, result] of results) row.results.set(id, result);
        state.processing = null;
        state.progress.done++;
        showRunRow(row);
        showSummary();
        if (performance.now() - lastMetricsUpdate >= 500) {
          showEvaluation();
          lastMetricsUpdate = performance.now();
        }
      }
    }
  } finally {
    const restoreFocus = document.activeElement === cancel;
    state.processing = null;
    state.abortController = null;
    state.running = false;
    const { done, total } = state.progress;
    $("run-feedback").textContent = controller.signal.aborted
      ? `Ejecución detenida. Se procesaron ${done} de ${total} en este intento.`
      : `Ejecución completada. Se procesaron ${done} de ${total}.`;
    render();
    if (restoreFocus) trigger.focus();
  }
}

function runBatch(event) {
  const available = state.rows.filter(eligibility);
  const pending = available.filter((row) => currentResult(row)?.status !== "ok");
  return runRows(pending.length ? pending : available, event.currentTarget);
}

function runSingle(event) {
  const row = state.rows.find((item) => item.id === state.active);
  if (row && eligibility(row)) return runRows([row], event.currentTarget);
}

function cancelRun() {
  if (state.abortController?.signal.aborted) return;
  $("cancel-run").textContent = "Deteniendo…";
  $("cancel-run").setAttribute("aria-disabled", "true");
  state.abortController?.abort();
}

async function attachCsv(file) {
  if (!file || state.running || state.importing || !$("csv-help").open) return;
  const restoreFocus = document.activeElement === $("import-csv");
  state.importing = true;
  render();
  try {
    if (file.size > 512_000) throw new Error("El CSV supera los 512 kB.");
    const files = state.rows.filter((row) => row.file).map(({ id, name }) => ({ id, name }));
    const csv = new TextDecoder("utf-8", { fatal: true }).decode(await file.arrayBuffer());
    const response = await fetch("/api/labels", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ csv, files }),
    });
    const result = await response.json();
    if (!response.ok) throw new Error(result.message);
    for (const [id, ref] of Object.entries(result.references)) {
      state.rows.find((row) => row.id === id).reference = ref;
    }
    const count = Object.keys(result.references).length;
    showFeedback(`${count} ${count === 1 ? "etiqueta aplicada" : "etiquetas aplicadas"}.`, result.issues, true);
  } catch (error) {
    showFeedback(error instanceof TypeError ? "Usa un CSV en UTF-8 y comprueba que el motor local esté activo." : error.message);
  } finally {
    state.importing = false;
    render();
    if (restoreFocus && document.activeElement === document.body && $("csv-help").open) $("import-csv").focus();
  }
}

retina.addEventListener("load", () => {
  if (!retina.hasAttribute("src") || !retina.naturalWidth) return;
  viewport.hidden = false;
  $("toggle-zoom").disabled = false;
  $("image-empty").hidden = true;
});
retina.addEventListener("error", () => {
  if (!retina.hasAttribute("src")) return;
  viewport.hidden = true;
  $("toggle-zoom").disabled = true;
  $("image-empty").hidden = false;
  $("image-empty").lastElementChild.textContent = "Vista previa no disponible";
});
for (const input of modeInputs) {
  input.addEventListener("change", () => {
    if (experiment() !== "exp04" || state.running || state.importing) return;
    state.mode = input.value;
    state.pair = false;
    resetViewFeedback();
    render();
  });
}
modelSelect.addEventListener("change", () => {
  if (state.scope !== "local" || state.running || state.importing) return;
  state.localModel = modelSelect.value;
  state.mode = state.models.get(state.localModel)?.mode ?? "binary";
  resetViewFeedback();
  render();
});
$("compare-models").addEventListener("change", (event) => {
  if ($("compare-choice").hidden || state.running || state.importing) return;
  state.pair = event.target.checked;
  resetViewFeedback();
  render();
});
$("use-baseline").addEventListener("click", () => {
  if ($("use-baseline").hidden || state.running || state.importing) return;
  state.baseline = true;
  resetViewFeedback();
  render();
  $("run").focus();
});
$("view-local").addEventListener("click", () => {
  if (state.running || state.importing) return;
  setScope("local", state.localRows);
  if (modelSelect.disabled) $("dropzone").focus();
  else modelSelect.focus();
});

function populateExampleDatasets() {
  const counts = new Map();
  for (const entry of state.examples) counts.set(entry.dataset_id, (counts.get(entry.dataset_id) || 0) + 1);
  const datasets = $("example-datasets");
  const panel = $("example-options");
  const options = [...state.cohorts.values()].filter(({ id }) => counts.has(id));
  if (options.length > 1) {
    counts.set("lodo", state.examples.length);
    options.push({ id: "lodo", source: "Todas las cohortes · LODO binario" });
  }
  for (const { id, source } of options) {
    const button = node("button", source + " (" + counts.get(id) + ")", "button secondary");
    button.type = "button";
    button.dataset.scope = id;
    button.addEventListener("click", () => {
      if (state.running || state.importing) return;
      loadExamples(id);
      panel.open = false;
      $("examples-summary").focus({ preventScroll: true });
    });
    datasets.append(button);
  }
  panel.hidden = !options.length;
}

function expandedChoices() {
  return [...$("expanded-cohorts").querySelectorAll("input")];
}

function updateExpandedChoice() {
  const options = expandedChoices();
  const selected = options.filter((input) => input.checked);
  const all = $("expanded-all");
  all.checked = options.length > 0 && selected.length === options.length;
  all.indeterminate = selected.length > 0 && !all.checked;
  const count = selected.reduce((total, input) => total + Number(input.dataset.count), 0);
  const load = $("load-expanded");
  load.disabled = !count || state.running || state.importing;
  load.textContent = count ? `Cargar lote ampliado (${count})` : "Cargar lote ampliado";
}

function populateExpandedChoices() {
  $("quick-size").textContent = `Muestra rápida (${state.examples.length})`;
  const counts = new Map();
  for (const entry of state.expandedExamples) {
    counts.set(entry.dataset_id, (counts.get(entry.dataset_id) || 0) + 1);
  }
  for (const { id, source } of state.cohorts.values()) {
    if (!counts.has(id)) continue;
    const label = node("label", "", "expanded-cohort");
    const input = node("input");
    input.type = "checkbox";
    input.value = id;
    input.dataset.count = counts.get(id);
    label.append(input, node("span", `${source} (${counts.get(id)})`));
    $("expanded-cohorts").append(label);
  }
}

for (const input of document.querySelectorAll('input[name="example-size"]')) {
  input.addEventListener("change", () => {
    $("example-datasets").hidden = input.value === "expanded";
    $("expanded-options").hidden = input.value !== "expanded";
  });
}
$("expanded-cohorts").addEventListener("change", updateExpandedChoice);
$("expanded-all").addEventListener("change", (event) => {
  for (const input of expandedChoices()) input.checked = event.target.checked;
  updateExpandedChoice();
});
$("load-expanded").addEventListener("click", () => {
  const ids = expandedChoices().filter((input) => input.checked).map((input) => input.value);
  if (!ids.length || state.running || state.importing) return;
  loadExamples(ids.length === 1 ? ids[0] : "lodo", ids);
  $("example-options").open = false;
  $("examples-summary").focus({ preventScroll: true });
});

function exportResultsCsv() {
  const esc = (v) => `"${String(v ?? "").replaceAll('"', '""')}"`;
  const lines = [[
    "id", "archivo", "fuente", "modelo", "prediccion", "probabilidad_positiva", "umbral_tau",
    "referencia", "comparacion", "nivel_referencia", "nivel_comparacion", "prediccion_binaria_derivada",
    "dataset_id", "particion_auditada", "protocolo", "tarea", "variante", "semilla_lodo",
    "referencia_en_tarea", "incluido_en_metricas", "motivo_exclusion",
  ].join(",")];
  const protocol = experiment();
  const comparisonLevels = { direct: "Directa", grouped: "Referencia agrupada", derived: "Binaria derivada" };
  for (const row of state.rows) {
    const res = currentResult(row);
    if (res?.status !== "ok") continue;
    const refText = row.reference ? labels[row.reference.label] : "";
    const filename = /^[\s\uFEFF]*[=+\-@]|^[\t\r\n]/.test(row.name) ? "'" + row.name : row.name;
    const results = state.pair ? [res.base, res.candidate] : [res];
    const comparisons = results.map((result) => compare(result, row.reference, state.mode));
    const included = comparisons.every(Boolean);
    const exclusion = included ? "" : (row.reference ? "Referencia incompatible con la tarea" : "Sin referencia");
    const variants = state.pair ? armTitles() :
      [protocol === "exp05-lodo" ? armTitles()[state.baseline ? 0 : 1] : ""];
    for (const [index, result] of results.entries()) {
      const displayed = forTask(result, state.mode);
      const comp = comparisons[index];
      lines.push([
        row.id,
        filename,
        row.source,
        result.model_id,
        labels[displayed?.prediction],
        displayed?.decision_summary?.positive_score,
        displayed?.decision_summary?.threshold,
        refText,
        comp ? (comp.match ? "Coincide" : "Discrepa") : "",
        row.reference && (row.reference.level === "binary" ? "Binaria" : "Trinaria"),
        comparisonLevels[comp?.level],
        state.mode === "derived" ? labels[result.binary_projection?.label] : "",
        row.dataset_id,
        row.audit_split,
        protocol,
        state.mode,
        variants[index],
        protocol === "exp05-lodo" ? state.lodoSeed : "",
        labels[comp?.expected],
        included ? "Sí" : "No",
        exclusion,
      ].map(esc).join(","));
    }
  }
  const blob = new Blob(["\uFEFF" + lines.join("\n")], { type: "text/csv;charset=utf-8;" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `resultados_glaucoma_${state.scope}_${state.mode}.csv`;
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function stepCase(delta) {
  const idx = state.rows.findIndex((r) => r.id === state.active);
  const next = state.rows[idx + delta];
  if (!next) return false;
  const focused = document.activeElement;
  const inViewport = focused === viewport;
  openCase(next.id);
  if (inViewport || focused.disabled) $("viewer-heading").focus({ preventScroll: true });
  return true;
}

$("dropzone").addEventListener("click", () => $("images").click());
$("images").addEventListener("change", (event) => {
  upload(event.target.files);
  event.target.value = "";
});
for (const type of ["dragover", "drop"]) {
  window.addEventListener(type, (event) => {
    if (event.dataTransfer.types.includes("Files")) event.preventDefault();
  });
}
$("dropzone").addEventListener("dragover", (event) => {
  if ($("dropzone").disabled || !event.dataTransfer.types.includes("Files")) return;
  event.preventDefault();
  $("dropzone").classList.add("dragging");
});
$("dropzone").addEventListener("dragleave", () => $("dropzone").classList.remove("dragging"));
$("dropzone").addEventListener("drop", (event) => {
  event.preventDefault();
  $("dropzone").classList.remove("dragging");
  upload(event.dataTransfer.files);
});
$("run").addEventListener("click", runBatch);
$("run-one").addEventListener("click", runSingle);
$("cancel-run").addEventListener("click", cancelRun);
$("export-csv").addEventListener("click", exportResultsCsv);
$("prev-case").addEventListener("click", () => stepCase(-1));
$("next-case").addEventListener("click", () => stepCase(1));
$("toggle-zoom").addEventListener("click", () => setZoom(!state.zoomed));
$("image-stage").closest(".image-card").addEventListener("keydown", (event) => {
  if (event.altKey || event.ctrlKey || event.metaKey || event.shiftKey || (state.zoomed && event.target === viewport)) return;
  const delta = { ArrowLeft: -1, ArrowRight: 1 }[event.key];
  if (delta && stepCase(delta)) event.preventDefault();
});
$("filter-pills").addEventListener("click", (event) => {
  const btn = event.target.closest(".filter-pill");
  if (!btn) return;
  state.filterStatus = btn.dataset.filter;
  state.page = 0;
  showTable();
});
$("filter-source").addEventListener("change", (event) => {
  state.filterSource = event.target.value;
  state.page = 0;
  showTable();
});
for (const [id, delta] of [["batch-prev", -1], ["batch-next", 1]]) {
  $(id).addEventListener("click", () => {
    state.page += delta;
    showTable();
    if ($(id).disabled) $(delta < 0 ? "batch-next" : "batch-prev").focus();
  });
}
$("clear").addEventListener("click", () => {
  resetBatch();
  render();
  $("dropzone").focus();
});
$("import-csv").addEventListener("click", () => $("csv-file").click());
$("csv-file").addEventListener("change", (event) => {
  attachCsv(event.target.files[0]);
  event.target.value = "";
});

function loadDefaultDatasetForExp() {
  state.evalCohortFilter = "all";
  for (const b of document.querySelectorAll(".cohort-pill")) {
    b.setAttribute("aria-pressed", String(b.dataset.cohort === "all"));
  }
  const full = state.sampleSize === "full" && state.expandedExamples.length > 0;
  if (state.top3Exp === "stages") {
    loadExamples("moondream", full ? ["moondream"] : null);
  } else {
    const allIds = [...state.cohorts.keys()];
    loadExamples("lodo", full ? allIds : null);
  }
}

for (const input of top3Inputs) {
  input.addEventListener("change", () => {
    state.top3Exp = input.value;
    state.mode = state.top3Exp === "stages" ? "derived" : "binary";
    loadDefaultDatasetForExp();
  });
}
for (const input of sizeInputs) {
  input.addEventListener("change", () => {
    state.sampleSize = input.value;
    loadDefaultDatasetForExp();
  });
}
$("threshold-bar").addEventListener("click", (event) => {
  const thBtn = event.target.closest(".threshold-pill");
  if (thBtn) {
    state.thresholdRule = thBtn.dataset.rule;
    for (const b of document.querySelectorAll(".threshold-pill")) {
      b.setAttribute("aria-pressed", String(b === thBtn));
    }
    showCase();
    showTable();
    showEvaluation();
    return;
  }
  const cohBtn = event.target.closest(".cohort-pill");
  if (cohBtn) {
    state.evalCohortFilter = cohBtn.dataset.cohort;
    for (const b of document.querySelectorAll(".cohort-pill")) {
      b.setAttribute("aria-pressed", String(b === cohBtn));
    }
    showEvaluation();
  }
});

async function init() {
  render();
  try {
    const response = await fetch("/api/catalog");
    if (!response.ok) throw new Error("Catálogo no disponible");
    const { models, evaluation, examples, expanded_examples: expanded = [], example_issues: issues } = await response.json();
    state.evaluation = evaluation;
    state.models = new Map(models.map((model) => [model.id, model]));
    state.cohorts = new Map(evaluation.cohorts.map((entry) => [entry.id, entry]));
    state.lodoSeed = evaluation.lodo_seed;
    state.examples = examples.filter((entry) => state.cohorts.has(entry.dataset_id));
    state.expandedExamples = expanded.filter((entry) => state.cohorts.has(entry.dataset_id));
    if (issues.length) {
      $("catalog-alert").textContent = issues.join(" ");
      $("catalog-alert").hidden = false;
    }
    modelSelect.replaceChildren(new Option("Elige un modelo", ""));
    for (const id of evaluation.local_models) {
      const model = state.models.get(id);
      if (!model) continue;
      const option = new Option(model.name + (ready(id) ? "" : " · No disponible"), id);
      option.disabled = !ready(id);
      modelSelect.add(option);
    }
    populateExampleDatasets();
    populateExpandedChoices();
    state.catalogReady = true;
    loadDefaultDatasetForExp();
  } catch {
    $("model-status").textContent = "No se pudo cargar el catálogo de evaluación.";
    $("model-status").classList.add("error");
  }
  render();
}

init();
