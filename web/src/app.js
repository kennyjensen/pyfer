import { makeChart, number, tableColumns, horizontal } from "./chart.js";

const $ = (id) => document.getElementById(id);
const paths = {
  wave: "M2 13h4l3-9 5 16 3-11 2 4h3",
  folder: "M3 6h6l2 2h10v11H3z",
  history: "M3 11a9 9 0 1 1 2 7M3 5v6h6m3-6v7l4 2",
  book: "M12 6C9 4 5 4 2 5v14c3-1 7-1 10 1 3-2 7-2 10-1V5c-3-1-7-1-10 1zm0 0v14",
  menu: "M3 6h18M3 12h18M3 18h18",
  grid: "M3 3h7v7H3zm11 0h7v7h-7zM3 14h7v7H3zm11 0h7v7h-7z",
  upload: "M12 15V3m-5 5 5-5 5 5M4 14v6h16v-6",
  download: "M12 3v12m-5-5 5 5 5-5M4 16v5h16v-5",
  play: "M6 3.5 20 12 6 20.5z",
  chart: "M3 3v17h18M6 15l4-5 4 2 6-7",
  route: "M3 6h11a4 4 0 0 1 0 8H8a3 3 0 0 0 0 6h11",
  sliders: "M3 6h6m5 0h7M3 17h10m5 0h3M9 3h5v6H9zm4 11h5v6h-5z",
  code: "m8 6-6 6 6 6m8-12 6 6-6 6m-3-15-2 18",
  close: "m5 5 14 14m0-14L5 19",
  list: "M8 5h13M8 12h13M8 19h13M3 5h1M3 12h1M3 19h1",
  points: "M3 18V9m5 9V5m5 13V9m5 9V3",
  range: "M3 6v12m18-12v12M3 12h18m-15-3-3 3 3 3m12-6 3 3-3 3",
  peak: "m2 18 5-5 3 2 5-12 7 15",
  coh: "m3 14 4 4 7-10m-2 7 3 3 7-10",
  file: "M5 2h9l5 5v15H5zm9 0v6h5",
  cancel: "M6 6h12v12H6z",
  clock: "M12 3a9 9 0 1 0 .01 0M12 6v6l4 2",
};
function icon(key) {
  const i = document.createElement("i");
  i.innerHTML =
    '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="' +
    paths[key] +
    '"/></svg>';
  return i;
}
document
  .querySelectorAll("[data-icon]")
  .forEach((node) => node.replaceWith(icon(node.dataset.icon)));
function el(tag, cls, text) {
  const node = document.createElement(tag);
  if (cls) node.className = cls;
  if (text !== undefined) node.textContent = text;
  return node;
}
function action(label, handler, cls = "button", symbol) {
  const b = el("button", cls);
  b.type = "button";
  if (symbol) b.append(icon(symbol));
  b.append(document.createTextNode(label));
  b.onclick = handler;
  return b;
}
function option(select, value, text) {
  const o = el("option", "", text);
  o.value = value;
  select.append(o);
}
const request = async (url, type = "json") => {
  const r = await fetch(url);
  if (!r.ok) throw new Error("Could not load " + url);
  return r[type]();
};
const catalogs = [],
  projects = new Map(),
  history = [];
let project = null,
  page = "analysis",
  tab = "bode",
  traceIndex = 0,
  tablePage = 0,
  showPrimary = true,
  showSecondary = true;
let worker = null,
  busy = false,
  selection = 0,
  runId = 0;
const draw = makeChart($("chart"), $("tooltip"));
const methods = {
  FRESPID: "Frequency response",
  MISOSA: "Input conditioning",
  COMPOSITE: "Window combination",
  NAVFIT: "Transfer-function fit",
  DERIVID: "State-space fit",
  VERIFY: "Time verification",
};
const textError = (e) => e?.message || String(e);
const fault = (m) => {
  $("fault").hidden = !m;
  $("fault").textContent = m || "";
};
function stages(c) {
  return [
    ...(Array.isArray(c.records) ? ["FRESPID", "MISOSA", "COMPOSITE"] : []),
    ...["NAVFIT", "DERIVID", "VERIFY"].filter((s) => c[s.toLowerCase()]),
  ];
}
function resetPlot() {
  traceIndex = 0;
  tab = "bode";
  tablePage = 0;
  showPrimary = showSecondary = true;
}
function dialog(title, ...nodes) {
  $("dialog-title").textContent = title;
  $("dialog-body").replaceChildren(...nodes);
  if (!$("dialog").open) $("dialog").showModal();
}
$("close").onclick = () => $("dialog").close();
$("dialog").onclick = (e) => {
  if (e.target === $("dialog")) {
    const r = $("dialog").getBoundingClientRect();
    if (
      e.clientX < r.left ||
      e.clientX > r.right ||
      e.clientY < r.top ||
      e.clientY > r.bottom
    )
      $("dialog").close();
  }
};
$("menu").onclick = () => {
  $("menu").setAttribute(
    "aria-expanded",
    String(document.body.classList.toggle("menu-open")),
  );
};
function closeMenu() {
  document.body.classList.remove("menu-open");
  $("menu").setAttribute("aria-expanded", "false");
}
function library() {
  const list = $("cases");
  list.replaceChildren();
  for (const c of catalogs) {
    const b = action(
      c.title,
      () => choose(c.id),
      "casebtn" + (project?.id === c.id ? " current" : ""),
      "file",
    );
    if (project?.id === c.id) b.setAttribute("aria-current", "true");
    b.disabled = busy;
    list.append(b);
  }
}
function navigate(next) {
  page = next;
  closeMenu();
  const title = {
    analysis: "Response analysis",
    files: "Case files",
    history: "Run history",
  }[page];
  $("page-title").textContent = $("crumb").textContent = title;
  for (const name of ["analysis", "files", "history"])
    $(name).hidden = name !== page;
  for (const b of document.querySelectorAll("[data-page]")) {
    b.classList.toggle("active", b.dataset.page === page);
    if (b.dataset.page === page) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
  if (project) {
    renderHeading();
    if (page === "analysis") renderResult();
    if (page === "files") filePage();
    if (page === "history") historyPage();
  }
}
document
  .querySelectorAll("[data-page]")
  .forEach((b) => (b.onclick = () => navigate(b.dataset.page)));
function renderHeading() {
  $("subtitle").textContent = project.title + "  /  " + project.subtitle;
  $("run").disabled = false;
  $("export").disabled = !project.result;
}
async function choose(id) {
  if (busy) return;
  const ticket = ++selection;
  $("run").disabled = true;
  try {
    const meta = catalogs.find((x) => x.id === id);
    let p = projects.get(id);
    if (!p) {
      const base = "./cases/" + encodeURIComponent(id) + "/";
      const [view, files] = await Promise.all([
        request(base + "view.json"),
        Promise.all(
          meta.files.map(async (n) => [
            n,
            new Uint8Array(await request(base + n, "arrayBuffer")),
          ]),
        ),
      ]);
      p = {
        ...meta,
        case: structuredClone(meta.case),
        files: new Map(files),
        result: {
          view,
          zipURL: base + "result.zip",
          source: "Bundled result",
          case: JSON.stringify(meta.case),
          name: meta.case.case,
        },
      };
      projects.set(id, p);
    }
    if (ticket !== selection) return;
    project = p;
    fault("");
    $("notice").textContent = "";
    resetPlot();
    library();
    setup();
    navigate("analysis");
  } catch (e) {
    if (ticket === selection) fault(textError(e));
  } finally {
    if (ticket === selection) $("run").disabled = !project;
  }
}
function setup() {
  const c = project.case,
    stageSel = $("stage");
  stageSel.replaceChildren();
  for (const s of stages(c)) option(stageSel, s, s + " · " + methods[s]);
  if (!stages(c).includes(project.stage)) project.stage = stages(c)[0];
  stageSel.value = project.stage;
  const fields = $("fields");
  fields.replaceChildren();
  const config = c[project.stage.toLowerCase()] || c;
  const formField = (
    name,
    val,
    set,
    {
      parent = fields,
      list = false,
      range = false,
      min,
      max,
      integer = false,
      check = false,
    } = {},
  ) => {
    const label = el("label", "", name),
      input = el("input");
    if (check) {
      input.type = "checkbox";
      input.checked = !!val;
      label.className = "check";
      label.prepend(input);
    } else {
      input.type = list ? "text" : "number";
      input.required = true;
      input.value = list ? val.join(", ") : val;
      if (!list) {
        input.step = integer ? "1" : "any";
        if (min !== undefined) input.min = min;
        if (max !== undefined) input.max = max;
      }
      label.append(input);
    }
    input.oninput = () => {
      input.setCustomValidity("");
      const v = check
        ? input.checked
        : list
          ? input.value
              .split(",")
              .map((n) => (n.trim() === "" ? NaN : Number(n)))
          : input.valueAsNumber;
      if (
        list &&
        (!v.every(Number.isFinite) || (range && !v.every((n) => n > 0)))
      )
        input.setCustomValidity(
          "Enter comma-separated numbers" +
            (range ? " greater than zero." : "."),
        );
      if (input.checkValidity()) {
        set(v);
        syncStatus();
      }
    };
    parent.append(label);
    return input;
  };
  const bandFields = (target, band) => {
    const group = el("div", "field-pair");
    group.append(el("span", "field-label", "Frequency band (rad/s)"));
    fields.append(group);
    ["Minimum", "Maximum"].forEach((label, i) =>
      formField(
        label,
        band[i],
        (v) => {
          target.band = [...(target.band || band)];
          target.band[i] = v;
        },
        { parent: group, min: 0.000000001 },
      ),
    );
  };
  if (["FRESPID", "MISOSA", "COMPOSITE"].includes(project.stage)) {
    formField(
      "Window lengths (s)",
      c.windows,
      (v) => {
        c.windows = v;
      },
      { list: true, range: true },
    );
    formField(
      "Overlap (%)",
      Number((100 * (c.overlap ?? 0.5)).toPrecision(12)),
      (v) => {
        c.overlap = v / 100;
      },
      { min: 0, max: 99.999999999999 },
    );
    if (!c.window_options && c.band) {
      bandFields(c, c.band);
      formField(
        "Frequency points",
        c.points ?? 256,
        (v) => {
          c.points = v;
        },
        { min: 2, integer: true },
      );
    } else if (!c.window_options) {
      fields.append(
        action(
          "Set frequency band",
          () => {
            const minimum = (2 * Math.PI) / Math.max(...c.windows);
            const dt = c.records[0]?.dt;
            c.band = [minimum, dt > 0 ? Math.PI / dt : minimum * 2];
            setup();
            syncStatus();
          },
          "textbtn",
        ),
      );
    }
    if (c.window_options)
      fields.append(
        el("p", "hint", "Per-window frequency settings are in the case JSON."),
      );
  } else if (project.stage === "NAVFIT") {
    formField(
      "Numerator",
      config.numerator,
      (v) => {
        config.numerator = v;
      },
      { list: true },
    );
    formField(
      "Denominator",
      config.denominator,
      (v) => {
        config.denominator = v;
      },
      { list: true },
    );
    formField(
      "Initial delay (s)",
      config.delay ?? 0,
      (v) => {
        config.delay = v;
      },
      { min: 0 },
    );
    formField(
      "Estimate delay",
      config.fit_delay ?? true,
      (v) => {
        config.fit_delay = v;
      },
      { check: true },
    );
    if (config.band) bandFields(config, config.band);
  } else if (project.stage === "DERIVID") {
    if (config.initial.length)
      formField(
        "Initial parameters",
        config.initial,
        (v) => {
          config.initial = v;
        },
        { list: true },
      );
    const weights = config.observations.map(
      (o) => o.coherence_weight ?? config.coherence_weight ?? false,
    );
    const weighting = formField(
      "Coherence weighting",
      weights.every(Boolean),
      (v) => {
        config.coherence_weight = v;
        for (const o of config.observations) delete o.coherence_weight;
      },
      { check: true },
    );
    weighting.indeterminate = weights.some(Boolean) && !weights.every(Boolean);
    if (config.observations?.length === 1 && config.observations[0].band)
      bandFields(config.observations[0], config.observations[0].band);
  } else if (project.stage === "VERIFY") {
    formField(
      "Observer weights",
      config.weights || config.outputs.map(() => 1),
      (v) => {
        config.weights = v;
      },
      { list: true, range: true },
    );
    fields.append(
      el(
        "p",
        "hint",
        config.record.format?.toUpperCase() === "TYPE1"
          ? "Flight " + config.record.flight + " · Event " + config.record.event
          : "Record " + config.record.path,
      ),
    );
  }
}
$("stage").onchange = () => {
  project.stage = $("stage").value;
  setup();
  syncStatus();
};
function syncStatus() {
  const r = project?.result;
  $("result-state").textContent = !r
    ? "Awaiting run"
    : !r.case ||
        r.case !== JSON.stringify(project.case) ||
        r.view.stage !== project.stage ||
        !$("settings").checkValidity()
      ? "Previous settings"
      : r.source;
}
function metric(label, value, unit, symbol) {
  const card = el("div", "metric"),
    title = el("div", "metric-label");
  title.append(icon(symbol), label);
  const v = el("div", "metric-value", value);
  if (unit) v.append(el("span", "unit", unit));
  card.append(title, v);
  return card;
}
function detailItem(key, value) {
  const item = el("div", "detail-item");
  item.append(el("div", "detail-label", key), el("strong", "", value));
  return item;
}
function renderResult() {
  const r = project.result;
  $("chart-title").textContent =
    r?.view.domain === "time" ? "Time response" : "Frequency response";
  $("export").disabled = !r;
  if (!r) {
    $("metrics").replaceChildren();
    $("legend").replaceChildren();
    $("scope").hidden = true;
    $("data-view").hidden = false;
    $("data-view").replaceChildren(
      el("p", "empty", "Run the selected analysis to see its response."),
    );
    $("detail").replaceChildren();
    $("trace").replaceChildren();
    $("units").hidden = true;
    document
      .querySelectorAll("[data-view]")
      .forEach((b) => (b.disabled = true));
    syncStatus();
    return;
  }
  const v = r.view,
    tr = v.traces[traceIndex],
    time = v.domain === "time",
    units = $("units").value;
  $("units").hidden = time;
  const finite = tr.magnitude.filter(Number.isFinite),
    peak = finite.reduce((a, b) => Math.max(a, b), -Infinity);
  const coh = tr.coherence?.filter(Number.isFinite) || [];
  $("metrics").replaceChildren(
    metric(
      time ? "Time span" : "Frequency span",
      number(horizontal(v, units, tr.x[0]), 3) +
        "–" +
        number(horizontal(v, units, tr.x.at(-1)), 3),
      time ? "s" : units,
      "range",
    ),
    metric(
      time ? "Samples" : "Response points",
      String(tr.x.length),
      "",
      "points",
    ),
    metric(
      time ? "Peak response" : "Peak magnitude",
      number(peak, 4),
      time ? "" : "dB",
      "peak",
    ),
    metric(
      time ? "Weighted RMS" : "Mean coherence",
      time
        ? number(v.parameters.jrms)
        : coh.length
          ? number(coh.reduce((a, b) => a + b, 0) / coh.length, 3)
          : "—",
      "",
      "coh",
    ),
  );
  $("trace").replaceChildren();
  v.traces.forEach((t, i) => option($("trace"), String(i), t.name));
  $("trace").value = String(traceIndex);
  if ((time || !coh.length) && tab === "coherence") tab = "bode";
  document.querySelectorAll("[data-view]").forEach((b) => {
    b.disabled = false;
    b.hidden = b.dataset.view === "coherence" && (time || !coh.length);
    if (b.dataset.view === "bode")
      b.textContent = time ? "Time plot" : "Bode plot";
    b.classList.toggle("chosen", b.dataset.view === tab);
    b.setAttribute("aria-pressed", String(tab === b.dataset.view));
  });
  $("scope").hidden = tab === "table";
  $("data-view").hidden = tab !== "table";
  $("legend").replaceChildren();
  function legend(label, on, toggle, other) {
    const b = action(label, toggle, "legend-button");
    b.prepend(el("span", "legend-line" + (other ? " compare" : "")));
    b.setAttribute("aria-pressed", String(on));
    $("legend").append(b);
  }
  legend(
    tab === "coherence" ? "Coherence" : v.primary,
    showPrimary,
    () => {
      showPrimary = !showPrimary;
      renderResult();
    },
    false,
  );
  if (tr.secondary && tab !== "coherence")
    legend(
      v.comparison,
      showSecondary,
      () => {
        showSecondary = !showSecondary;
        renderResult();
      },
      true,
    );
  if (tab === "table") renderTable(v, tr, units);
  else
    draw({
      view: v,
      tr,
      mode: tab,
      units,
      primary: showPrimary,
      secondary: showSecondary,
    });
  const detail = el("div", "detail-grid");
  detail.append(
    detailItem("Case", r.name || project.case.case),
    detailItem("Program", v.stage),
  );
  for (const [k, val] of Object.entries(v.parameters))
    detail.append(
      detailItem(
        k,
        Array.isArray(val) ? val.map((n) => number(n)).join(", ") : number(val),
      ),
    );
  if (!Object.keys(v.parameters).length)
    detail.append(
      detailItem("Response path", tr.name.split(" · ")[0]),
      detailItem("Window", tr.name.split(" · ")[1] || "—"),
    );
  $("detail").replaceChildren(detail);
  syncStatus();
}
function download(blob, name) {
  const url = URL.createObjectURL(blob);
  const a = el("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 15000);
}
function renderTable(v, tr, units) {
  const cols = tableColumns(v, tr, units),
    table = el("table"),
    head = table.createTHead().insertRow();
  for (const [title] of cols) {
    const header = el("th", "", title);
    header.scope = "col";
    head.append(header);
  }
  const body = table.createTBody(),
    count = tr.x.length,
    pages = Math.ceil(count / 25);
  for (let i = tablePage * 25; i < Math.min((tablePage + 1) * 25, count); i++) {
    const row = body.insertRow();
    for (const [, vals] of cols)
      row.insertCell().textContent = number(vals[i], 6);
  }
  const wrap = el("div", "table-scroll");
  wrap.append(table);
  const nav = el("div", "pager");
  const back = action(
      "Previous",
      () => {
        tablePage--;
        renderResult();
      },
      "button small",
    ),
    next = action(
      "Next",
      () => {
        tablePage++;
        renderResult();
      },
      "button small",
    );
  back.disabled = tablePage === 0;
  next.disabled = tablePage >= pages - 1;
  nav.append(
    back,
    el("span", "", String(tablePage + 1) + " / " + pages),
    next,
    action(
      "CSV",
      () => {
        const rows = [
          cols
            .map(([name]) => '"' + name.replaceAll('"', '""') + '"')
            .join(","),
        ];
        for (let i = 0; i < count; i++)
          rows.push(cols.map(([, a]) => a[i] ?? "").join(","));
        download(
          new Blob([rows.join("\n")], { type: "text/csv" }),
          (project.result.name || project.case.case) + "-" + v.stage + ".csv",
        );
      },
      "button small",
      "download",
    ),
  );
  $("data-view").replaceChildren(wrap, nav);
}
document.querySelectorAll("[data-view]").forEach(
  (b) =>
    (b.onclick = () => {
      tab = b.dataset.view;
      tablePage = 0;
      showPrimary = true;
      renderResult();
    }),
);
$("trace").onchange = () => {
  traceIndex = Number($("trace").value);
  tablePage = 0;
  renderResult();
};
$("units").onchange = () => renderResult();
$("export").onclick = async () => {
  try {
    const r = project.result;
    const blob = r.zip
      ? new Blob([r.zip], { type: "application/zip" })
      : await request(r.zipURL, "blob");
    download(blob, (r.name || project.case.case) + "-" + r.view.stage + ".zip");
  } catch (e) {
    fault(textError(e));
  }
};

function setBusy(on) {
  busy = on;
  $("run").replaceChildren(
    icon(on ? "cancel" : "play"),
    el("span", "", on ? "Cancel run" : "Run analysis"),
  );
  for (const n of $("settings").elements) n.disabled = on;
  $("import").disabled = $("edit").disabled = on;
  library();
}
function finish(entry, status, message) {
  entry.status = status;
  entry.seconds = (performance.now() - entry.start) / 1000;
  entry.message = message;
  setBusy(false);
  if (page === "history") historyPage();
}
function runJob() {
  if (busy) {
    runId++;
    worker.terminate();
    worker = null;
    finish(history[0], "Cancelled", "Cancelled by user");
    $("notice").textContent = "Run cancelled.";
    return;
  }
  if (!project || !$("settings").reportValidity()) return;
  const p = project,
    ticket = ++runId,
    stage = p.stage,
    cfg = structuredClone(p.case);
  const entry = {
    title: p.title,
    stage,
    start: performance.now(),
    time: new Date(),
    status: "Running",
  };
  history.unshift(entry);
  if (history.length > 50) history.pop();
  setBusy(true);
  fault("");
  $("notice").textContent = "Starting analysis…";
  if (page === "history") historyPage();
  const fail = (msg) => {
    if (ticket !== runId) return;
    worker?.terminate();
    worker = null;
    finish(entry, "Failed", msg);
    fault(msg);
    $("notice").textContent = "";
  };
  try {
    if (!worker)
      worker = new Worker(new URL("./worker.js", import.meta.url), {
        type: "module",
      });
    worker.onerror = (e) =>
      fail(e.message || "The analysis worker stopped. Run again to retry.");
    worker.onmessage = ({ data }) => {
      if (ticket !== runId) return;
      if (data.status) {
        $("notice").textContent = data.status;
        return;
      }
      if (data.error) {
        fail(data.error);
        return;
      }
      p.result = {
        view: data.view,
        zip: data.zip,
        source: "Computed locally",
        case: JSON.stringify(cfg),
        name: cfg.case,
      };
      resetPlot();
      finish(entry, "Complete", data.view.stages.join(" → "));
      if (page === "analysis") renderResult();
      $("notice").textContent =
        entry.message + " completed in " + number(entry.seconds, 3) + " s.";
    };
    worker.postMessage({
      case: cfg,
      stage,
      reference: p.reference || null,
      files: [...p.files],
    });
  } catch (e) {
    fail(textError(e));
  }
}
$("run").onclick = runJob;
$("settings").onsubmit = (e) => {
  e.preventDefault();
  if (!busy) runJob();
};

function validateCase(c) {
  if (
    !c ||
    typeof c !== "object" ||
    !/^[a-z0-9]{1,12}$/i.test(c.case || "") ||
    !stages(c).length
  )
    throw new Error(
      "Select a Pyfer case JSON with a case name and at least one analysis stage.",
    );
  if (
    c.records &&
    (!Array.isArray(c.windows) ||
      !Array.isArray(c.inputs) ||
      !Array.isArray(c.outputs))
  )
    throw new Error("Spectral cases need windows, inputs, and outputs.");
  if (
    c.navfit &&
    (!Array.isArray(c.navfit.numerator) || !Array.isArray(c.navfit.denominator))
  )
    throw new Error("NAVFIT requires numerator and denominator arrays.");
  if (
    c.derivid &&
    (!Array.isArray(c.derivid.initial) ||
      !Array.isArray(c.derivid.observations))
  )
    throw new Error("DERIVID requires initial parameters and observations.");
  if (c.verify && (!Array.isArray(c.verify.outputs) || !c.verify.record))
    throw new Error("VERIFY requires a record and output channels.");
}
function editJSON() {
  const area = el("textarea");
  area.value = JSON.stringify(project.case, null, 2);
  area.setAttribute("aria-label", "Case JSON");
  area.spellcheck = false;
  const err = el("p", "fault");
  err.hidden = true;
  const save = action(
    "Apply changes",
    () => {
      try {
        const cfg = JSON.parse(area.value);
        validateCase(cfg);
        project.case = cfg;
        setup();
        navigate(page);
        $("dialog").close();
      } catch (e) {
        err.textContent = textError(e);
        err.hidden = false;
      }
    },
    "button primary",
  );
  dialog("Edit case JSON", area, err, save);
}
$("edit").onclick = editJSON;
function filePage() {
  const host = $("files");
  host.replaceChildren(el("h2", "", "Project files"));
  let name = "case.json",
    index = 0;
  while (project.files.has(name)) name = "case-" + ++index + ".json";
  const list = new Map([
    [name, new TextEncoder().encode(JSON.stringify(project.case, null, 2))],
    ...project.files,
  ]);
  for (const [name, bytes] of list) {
    const row = el("div", "row");
    row.append(
      action(
        name,
        () => {
          const p = el("pre");
          p.textContent = /\.(mat|npz|npy|zip)$/i.test(name)
            ? "Binary data"
            : new TextDecoder().decode(bytes.slice(0, 65536)) +
              (bytes.length > 65536 ? "\n…" : "");
          dialog(
            name,
            p,
            action(
              "Download file",
              () => download(new Blob([bytes]), name.split("/").at(-1)),
              "button",
              "download",
            ),
          );
        },
        "filelink entry",
      ),
      el("small", "", number(bytes.byteLength / 1024, 3) + " KiB"),
    );
    host.append(row);
  }
}
function historyPage() {
  const host = $("history");
  host.replaceChildren(el("h2", "", "Session runs"));
  if (!history.length) {
    host.append(
      el(
        "p",
        "empty",
        "Run an analysis to record its method, duration, and outcome.",
      ),
    );
    return;
  }
  for (const item of history) {
    const row = el("div", "row"),
      left = el("div");
    left.append(
      el("strong", "", item.title + " · " + item.stage),
      el(
        "div",
        "hint",
        item.time.toLocaleTimeString() + "  " + (item.message || ""),
      ),
    );
    row.append(
      left,
      el(
        "span",
        "entry",
        item.status +
          (item.seconds !== undefined
            ? " · " + number(item.seconds, 3) + " s"
            : ""),
      ),
    );
    host.append(row);
  }
}

function caseFromRecord(items, host) {
  const [[path, bytes]] = items;
  const lines = new TextDecoder().decode(bytes).trimEnd().split(/\r?\n/);
  const dt = Number(lines[0]),
    channels = (lines[1] || "").trim().split(/[\s,]+/);
  const samples = lines
    .slice(2)
    .filter((line) => line.trim() && !line.trimStart().startsWith("#")).length;
  if (
    !Number.isFinite(dt) ||
    dt <= 0 ||
    channels.length < 2 ||
    new Set(channels).size !== channels.length ||
    samples < 5
  )
    return;
  const file = path.split("/").at(-1);
  const caseName =
    file
      .replace(/\.[^.]*$/, "")
      .replace(/[^a-z0-9]/gi, "")
      .slice(0, 8)
      .toUpperCase() || "SWEEP";
  const cfg = {
    case: caseName,
    records: [{ path: file, dt }],
    windows: [dt * Math.max(4, Math.floor(samples / 4))],
    overlap: 0.5,
  };
  host.append(
    el("p", "hint", samples + " samples · " + number(1 / dt) + " Hz"),
  );
  const pair = el("div", "field-pair");
  const selectors = ["Input channel", "Output channel"].map((name, index) => {
    const label = el("label", "", name),
      s = el("select");
    for (const ch of channels) option(s, ch, ch);
    s.selectedIndex = index;
    label.append(s);
    pair.append(label);
    return s;
  });
  function channelsChanged() {
    const names = selectors.map((s) => s.value);
    const aliases = names.map((n, i) =>
      /^[A-Za-z0-9]{1,4}$/.test(n) ? n : ["IN", "OUT"][i],
    );
    if (names[0] !== names[1] && aliases[0] === aliases[1])
      aliases[1] = aliases[0] === "Y" ? "OUT" : "Y";
    cfg.inputs = [aliases[0]];
    cfg.outputs = [aliases[1]];
    cfg.channels = Object.fromEntries(
      aliases.map((alias, i) => [alias, { [names[i]]: 1 }]),
    );
  }
  selectors.forEach((s) => (s.onchange = channelsChanged));
  channelsChanged();
  host.append(pair);
  return { name: path, config: cfg, items, raw: true };
}

function importDialog() {
  const hint = el(
    "p",
    "",
    "Open a Pyfer case with its data files, or start a frequency analysis from one CIFERTEXT record. Choose a folder for projects with subdirectories.",
  );
  const drop = el("div", "drop"),
    err = el("p", "fault");
  err.hidden = true;
  const input = el("input");
  input.type = "file";
  input.multiple = true;
  input.setAttribute("aria-label", "Case and data files");
  const folder = el("input");
  folder.type = "file";
  folder.multiple = true;
  folder.setAttribute("webkitdirectory", "");
  folder.hidden = true;
  const list = el("div"),
    choices = el("select");
  choices.setAttribute("aria-label", "Case to open");
  let batches = [],
    reads = 0;
  const open = action(
    "Open case",
    () => {
      try {
        const selected = batches[Number(choices.value)];
        if (!selected) throw new Error("Choose a Pyfer case.");
        const { config, name, items } = selected,
          base = name.slice(0, name.lastIndexOf("/") + 1),
          files = new Map();
        for (const [path, bytes] of items) {
          if ((path !== name || selected.raw) && path.startsWith(base)) {
            files.set(path.slice(base.length), bytes);
          }
        }
        const id = "import-" + crypto.randomUUID(),
          meta = {
            id,
            title: config.case,
            subtitle: "Imported project",
            case: config,
            stage: stages(config)[0],
            files,
            result: null,
          };
        ++selection;
        catalogs.push({ id, title: meta.title });
        projects.set(id, meta);
        $("dialog").close();
        choose(id);
      } catch (e) {
        err.textContent = textError(e);
        err.hidden = false;
      }
    },
    "button primary",
  );
  open.disabled = true;
  async function read(files) {
    const ticket = ++reads;
    open.disabled = true;
    err.hidden = true;
    list.replaceChildren();
    try {
      const items = new Map(),
        candidates = [];
      for (const file of files) {
        const name = file.webkitRelativePath || file.name;
        if (items.has(name))
          throw new Error(
            "Duplicate filename: " +
              name +
              ". Choose the project folder to preserve paths.",
          );
        const bytes = new Uint8Array(await file.arrayBuffer());
        items.set(name, bytes);
        if (name.toLowerCase().endsWith(".json")) {
          try {
            const config = JSON.parse(new TextDecoder().decode(bytes));
            validateCase(config);
            candidates.push({ name, config, items });
          } catch {
            /* Other JSON files can hold fitted models. */
          }
        }
      }
      if (ticket !== reads) return;
      if (!candidates.length && items.size === 1) {
        const raw = caseFromRecord(items, list);
        if (raw) {
          batches = [raw];
          choices.replaceChildren();
          option(choices, 0, raw.name);
          open.disabled = false;
          return;
        }
      }
      if (!candidates.length)
        throw new Error(
          "Choose a Pyfer case JSON with its project data, or one CIFERTEXT record with a sample period and channel names.",
        );
      batches = candidates;
      choices.replaceChildren();
      batches.forEach((a, i) => option(choices, i, a.name));
      list.append(el("p", "hint", items.size + " files selected"), choices);
      open.disabled = false;
    } catch (e) {
      if (ticket === reads) {
        err.textContent = textError(e);
        err.hidden = false;
      }
    }
  }
  input.onchange = () => read(input.files);
  folder.onchange = () => read(folder.files);
  drop.ondragover = (e) => {
    e.preventDefault();
    drop.classList.add("drag");
  };
  drop.ondragleave = () => drop.classList.remove("drag");
  drop.ondrop = (e) => {
    e.preventDefault();
    drop.classList.remove("drag");
    read(e.dataTransfer.files);
  };
  drop.append(
    el("div", "field-label", "Case and data files"),
    input,
    folder,
    action("Choose folder", () => folder.click(), "textbtn", "folder"),
  );
  const controls = el("div", "actions");
  controls.append(open);
  dialog("Import a case", hint, drop, list, err, controls);
}
$("import").onclick = importDialog;
$("guide").onclick = () => {
  closeMenu();
  dialog(
    "Workbench guide",
    el(
      "p",
      "",
      "Choose a case in the library or import a Pyfer JSON case with its data. Bundled results can be explored immediately.",
    ),
    el(
      "p",
      "",
      "Choose a method, adjust its settings, and run the analysis. The first run loads the WebAssembly engine. Imported records and calculations stay in this browser session.",
    ),
    el(
      "p",
      "",
      "Use the response-path selector to inspect other inputs, outputs, or windows. Move over the chart or focus it and use the arrow keys to inspect samples.",
    ),
    el(
      "p",
      "",
      "Export results to save a ZIP of the case, input records, and native Pyfer outputs. The data table also exports the selected path as CSV.",
    ),
  );
};

try {
  const catalog = await request("./catalog.json");
  catalogs.push(...catalog);
  $("version").textContent = await request("./version.txt", "text");
  library();
  await choose(catalog[0].id);
} catch (e) {
  fault(textError(e));
}
