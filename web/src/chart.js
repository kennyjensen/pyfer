export const number = (n, digits = 4) =>
  Number.isFinite(n) ? String(Number(n.toPrecision(digits))) : "—";
const mint = "#72e2bf",
  amber = "#ffbc72";
function extent(arrays) {
  let lo = Infinity,
    hi = -Infinity;
  for (const a of arrays)
    for (const n of a || [])
      if (Number.isFinite(n)) {
        lo = Math.min(lo, n);
        hi = Math.max(hi, n);
      }
  return lo <= hi ? [lo, hi] : [0, 1];
}
function stepFor(span, count) {
  const raw = Math.max(span, 1e-12) / count,
    base = 10 ** Math.floor(Math.log10(raw));
  return ([1, 2, 2.5, 5, 10].find((n) => n >= raw / base) || 10) * base;
}
function bounds(data, coherence) {
  if (coherence) return [0, 1, 0.5];
  let [a, b] = extent(data);
  if (a === b) {
    a -= 1;
    b += 1;
  }
  const step = stepFor(b - a, 4);
  return [Math.floor(a / step) * step, Math.ceil(b / step) * step, step];
}
export function horizontal(view, units, n) {
  return view.domain === "time" || units === "rad/s" ? n : n / (2 * Math.PI);
}
export function tableColumns(view, trace, units) {
  const cols = [
    [
      view.domain === "time" ? "Time (s)" : "Frequency (" + units + ")",
      trace.x.map((n) => horizontal(view, units, n)),
    ],
  ];
  if (view.domain === "time") {
    cols.push(
      [view.primary, trace.magnitude],
      [view.comparison, trace.secondary.magnitude],
    );
  } else {
    cols.push(
      [view.primary + " (dB)", trace.magnitude],
      [view.primary + " (°)", trace.phase],
    );
    if (trace.secondary)
      cols.push(
        [view.comparison + " (dB)", trace.secondary.magnitude],
        [view.comparison + " (°)", trace.secondary.phase],
      );
    if (trace.coherence) cols.push(["Coherence", trace.coherence]);
  }
  return cols;
}

export function makeChart(canvas, tooltip) {
  let state,
    cursor = null,
    geometry;
  const ctx = canvas.getContext("2d");
  const wrapper = canvas.parentElement;
  const fmt = (n) => number(n, 4);
  function paint() {
    if (!state || !canvas.clientWidth) return;
    const { view, tr, mode, units, primary, secondary } = state;
    const w = canvas.clientWidth,
      h = canvas.clientHeight,
      dpr = window.devicePixelRatio || 1;
    if (
      canvas.width !== Math.round(w * dpr) ||
      canvas.height !== Math.round(h * dpr)
    ) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const time = view.domain === "time",
      log = !time,
      left = 47,
      right = w - 11,
      bottom = h - 38;
    let xmin = horizontal(view, units, tr.x[0]),
      xmax = horizontal(view, units, tr.x.at(-1));
    if (xmin === xmax) xmax = xmin + (log ? xmin : 1);
    const xpx = (x) =>
      left +
      (log
        ? Math.log(x / xmin) / Math.log(xmax / xmin)
        : (x - xmin) / (xmax - xmin)) *
        (right - left);
    const xval = (px) =>
      log
        ? xmin * (xmax / xmin) ** ((px - left) / (right - left))
        : xmin + ((xmax - xmin) * (px - left)) / (right - left);
    const xTicks = [],
      fine = [];
    if (log) {
      const many = Math.log10(xmax / xmin) > 2.5;
      for (
        let e = Math.floor(Math.log10(xmin));
        e <= Math.ceil(Math.log10(xmax));
        e++
      ) {
        for (let k = 1; k < 10; k++) {
          const v = k * 10 ** e;
          if (v >= xmin * 0.99999 && v <= xmax * 1.00001) {
            fine.push(v);
            if (k === 1 || (!many && [2, 5].includes(k))) xTicks.push(v);
          }
        }
      }
    } else {
      const step = stepFor(xmax - xmin, 6);
      for (
        let x = Math.ceil(xmin / step) * step;
        x <= xmax + step * 0.0001;
        x += step
      )
        xTicks.push(x);
      fine.push(...xTicks);
    }
    if (xTicks.length < 2) {
      xTicks.length = 0;
      xTicks.push(xmin, xmax);
    }
    const panels = time
      ? [["magnitude", "Signal amplitude"]]
      : mode === "coherence"
        ? [["coherence", "Magnitude-squared coherence"]]
        : [
            ["magnitude", "Magnitude (dB)"],
            ["phase", "Phase (°)"],
          ];
    const panelH = (bottom - 6) / panels.length;
    ctx.font = '11px "IBM Plex Mono", Consolas, monospace';
    ctx.lineWidth = 1;
    function line(x1, y1, x2, y2, color) {
      ctx.strokeStyle = color;
      ctx.beginPath();
      ctx.moveTo(x1, y1);
      ctx.lineTo(x2, y2);
      ctx.stroke();
    }
    panels.forEach(([key, title], p) => {
      const yTop = 6 + p * panelH + 16,
        yBottom = 6 + (p + 1) * panelH - (p === panels.length - 1 ? 0 : 12);
      const values = tr[key],
        compare = tr.secondary?.[key];
      const [lo, hi, step] = bounds(
        [primary ? values : null, secondary ? compare : null],
        key === "coherence",
      );
      const ypx = (y) => yBottom - ((y - lo) / (hi - lo)) * (yBottom - yTop);
      ctx.textAlign = "left";
      ctx.fillStyle = "#c5d5da";
      ctx.fillText(title, 6, yTop - 7);
      fine.forEach((v) => line(xpx(v), yTop, xpx(v), yBottom, "#2b424b"));
      for (let n = lo; n <= hi + step * 0.01; n += step) {
        const y = ypx(n);
        line(left, y, right, y, "#344b54");
        ctx.textAlign = "right";
        ctx.fillStyle = "#b0c3c9";
        ctx.fillText(fmt(n), left - 8, y + 3);
      }
      function curve(ys, color, dash) {
        if (!ys) return;
        ctx.save();
        ctx.beginPath();
        ctx.rect(left - 2, yTop - 2, right - left + 4, yBottom - yTop + 4);
        ctx.clip();
        ctx.strokeStyle = color;
        ctx.lineWidth = 2.3;
        ctx.setLineDash(dash);
        ctx.lineJoin = "round";
        ctx.beginPath();
        let started = false;
        for (let i = 0; i < ys.length; i++) {
          if (!Number.isFinite(ys[i])) {
            started = false;
            continue;
          }
          const x = xpx(horizontal(view, units, tr.x[i])),
            y = ypx(ys[i]);
          if (started) ctx.lineTo(x, y);
          else ctx.moveTo(x, y);
          started = true;
        }
        ctx.stroke();
        ctx.restore();
      }
      if (primary) curve(values, mint, []);
      if (secondary) curve(compare, amber, [6, 4]);
      if (cursor !== null) {
        const x = xpx(horizontal(view, units, tr.x[cursor]));
        line(x, yTop, x, yBottom, "#96afb6");
        for (const [ys, color, on] of [
          [values, mint, primary],
          [compare, amber, secondary],
        ]) {
          if (on && Number.isFinite(ys?.[cursor])) {
            ctx.beginPath();
            ctx.fillStyle = color;
            ctx.arc(x, ypx(ys[cursor]), 3.5, 0, 2 * Math.PI);
            ctx.fill();
          }
        }
      }
    });
    let previous = -Infinity;
    for (const t of xTicks) {
      const x = xpx(t);
      if (x - previous < 35) continue;
      ctx.textAlign = "center";
      ctx.fillStyle = "#b0c3c9";
      ctx.fillText(fmt(t), Math.min(x, w - 13), bottom + 16);
      previous = x;
    }
    ctx.textAlign = "center";
    ctx.fillStyle = "#c6d8dc";
    ctx.fillText(
      time ? "Time (s)" : "Frequency (" + units + ")",
      (left + right) / 2,
      h - 3,
    );
    geometry = { xpx, xval, left, right };
    if (cursor !== null) {
      const x = horizontal(view, units, tr.x[cursor]),
        key = mode === "coherence" ? "coherence" : "magnitude";
      const label = time ? "s" : units,
        unit = time || key === "coherence" ? "" : " dB";
      const rows = [
        fmt(x) + " " + label,
        view.primary + "  " + fmt(tr[key]?.[cursor]) + unit,
      ];
      if (tr.secondary?.[key])
        rows.push(
          view.comparison + "  " + fmt(tr.secondary[key][cursor]) + unit,
        );
      if (!time && mode !== "coherence") {
        rows.push("Phase  " + fmt(tr.phase[cursor]) + "°");
      }
      tooltip.textContent = rows.join("\n");
      tooltip.hidden = false;
      tooltip.style.left =
        Math.max(0, Math.min(xpx(x) + 10, w - tooltip.offsetWidth - 3)) + "px";
      tooltip.style.top = "19px";
    } else tooltip.hidden = true;
  }
  function nearest(value) {
    const x = state.tr.x;
    let lo = 0,
      hi = x.length - 1;
    while (lo < hi) {
      const m = (lo + hi) >> 1;
      if (x[m] < value) lo = m + 1;
      else hi = m;
    }
    return lo > 0 && Math.abs(x[lo - 1] - value) < Math.abs(x[lo] - value)
      ? lo - 1
      : lo;
  }
  canvas.addEventListener("pointermove", (event) => {
    if (!state || !geometry) return;
    const v = geometry.xval(
      Math.max(
        geometry.left,
        Math.min(
          geometry.right,
          event.clientX - canvas.getBoundingClientRect().left,
        ),
      ),
    );
    cursor = nearest(
      state.view.domain !== "time" && state.units === "Hz"
        ? v * 2 * Math.PI
        : v,
    );
    paint();
  });
  canvas.addEventListener("pointerleave", () => {
    cursor = null;
    paint();
  });
  canvas.addEventListener("keydown", (e) => {
    if (!state || !["ArrowLeft", "ArrowRight", "Escape"].includes(e.key))
      return;
    e.preventDefault();
    cursor =
      e.key === "Escape"
        ? null
        : Math.min(
            state.tr.x.length - 1,
            Math.max(0, (cursor ?? -1) + (e.key === "ArrowLeft" ? -1 : 1)),
          );
    paint();
  });
  canvas.addEventListener("blur", () => {
    cursor = null;
    paint();
  });
  new ResizeObserver(paint).observe(wrapper);
  return (next) => {
    state = next;
    cursor = null;
    tooltip.hidden = true;
    paint();
  };
}
