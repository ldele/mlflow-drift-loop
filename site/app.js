/* Client-side renderer for the drift-loop dashboard.
 * Fetches data.json (from scripts/build_site.py) and builds interactive Plotly
 * charts. Chart titles, legends, and descriptions live in the HTML card — the
 * Plotly canvas holds only the data — and everything is theme-aware (light/dark).
 * Palette follows the validated data-viz reference: categorical slots 1-6 taken
 * in their fixed order (blue, orange, aqua, yellow, magenta, green), never
 * cycled. Both modes clear the CVD and normal-vision floors on the adjacent
 * pairlist. Three light-mode slots sit under 3:1 against the surface, so the
 * relief rule applies: every chart carries a legend, and the footer publishes
 * data.json plus a CSV per city as the table view. */

const FONT = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif';
// Read from data.json rather than retyped, so adding a feature in config.py
// cannot leave the page plotting a set the loop no longer uses. Colour is keyed
// on a feature's index here, which is what keeps a feature the same colour in
// the drift chart and the coefficient chart.
let DRIFT_FEATURES = [];
const PSI_SIGNIFICANT = 0.25;
// The lower band boundary, used only to colour map markers. Industry convention:
// <0.10 stable, 0.10–0.25 moderate, >0.25 significant.
const PSI_MODERATE = 0.1;
const PERF_THRESHOLD = 1.25;
const CONFIG = { displayModeBar: false, responsive: true };

// Used by both the method spec and the benchmark card, which describe the same
// horizon and should not word it differently.
const days = (n) => `${n} day${n === 1 ? "" : "s"}`;

const THEMES = {
  light: {
    surface: "#ffffff", ink: "#14130f", ink2: "#55534d", muted: "#8a867d",
    grid: "#ebe9e3", axis: "#d7d5cc", border: "rgba(15,14,10,0.10)",
    series: ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"],
    good: "#0a9a2e", warn: "#c98500", crit: "#d03b3b",
    drift: "rgba(236,131,90,0.09)",
  },
  dark: {
    surface: "#17171a", ink: "#f4f4f2", ink2: "#b8b7b0", muted: "#8b8983",
    grid: "#29292c", axis: "#3a3a3e", border: "rgba(255,255,255,0.10)",
    series: ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300"],
    good: "#26c24a", warn: "#f0b03a", crit: "#e05656",
    drift: "rgba(236,131,90,0.15)",
  },
};

let DATA, byKey = {}, current;
// The selected city's dates and run counts, for the readings under its charts.
let GUIDE_CTX = null;

function resolveTheme() {
  const attr = document.documentElement.getAttribute("data-theme");
  if (attr === "dark" || attr === "light") return attr;
  return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
}
const P = () => THEMES[resolveTheme()];

/* ---------- Plotly building blocks ---------- */

function plotBase(pal, yTitle, opts = {}) {
  return {
    paper_bgcolor: pal.surface, plot_bgcolor: pal.surface,
    font: { family: FONT, size: 12, color: pal.ink2 },
    margin: { l: 50, r: 16, t: 10, b: 32 },
    height: opts.height || 262,
    hovermode: opts.hovermode || "x unified",
    showlegend: false,
    hoverlabel: { bgcolor: pal.surface, bordercolor: pal.border, font: { family: FONT, color: pal.ink } },
    xaxis: { showgrid: false, linecolor: pal.axis, tickfont: { color: pal.muted, size: 11 }, zeroline: false, ticklen: 0 },
    yaxis: {
      title: { text: yTitle, font: { color: pal.muted, size: 11 } },
      gridcolor: pal.grid, griddash: "solid", linecolor: pal.axis,
      tickfont: { color: pal.muted, size: 11 }, zeroline: false, ticklen: 0, nticks: 5,
    },
    shapes: [], annotations: [],
  };
}

function driftRegion(lay, pal, driftDate, xEnd) {
  if (!driftDate) return;
  lay.shapes.push({
    type: "rect", xref: "x", yref: "paper", x0: driftDate, x1: xEnd, y0: 0, y1: 1,
    fillcolor: pal.drift, line: { width: 0 }, layer: "below",
  });
  lay.shapes.push({
    type: "line", xref: "x", yref: "paper", x0: driftDate, x1: driftDate, y0: 0, y1: 1,
    line: { color: pal.muted, width: 1, dash: "dash" }, layer: "below",
  });
  lay.annotations.push({
    x: driftDate, y: 1, xref: "x", yref: "paper", text: "regime shift", showarrow: false,
    font: { color: pal.muted, size: 10 }, xanchor: "left", yanchor: "top", xshift: 5, yshift: -2,
    bgcolor: pal.surface, bordercolor: pal.border, borderpad: 3,
  });
}

function thresholdLine(lay, pal, value, label) {
  lay.shapes.push({
    type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: value, y1: value,
    line: { color: pal.muted, width: 1, dash: "dot" }, layer: "below",
  });
  lay.annotations.push({
    xref: "paper", x: 1, y: value, yref: "y", text: label, showarrow: false,
    font: { color: pal.muted, size: 10 }, xanchor: "right", yanchor: "bottom", xshift: -3, yshift: 2,
    bgcolor: pal.surface, borderpad: 1,
  });
}

/* A horizontal band across the full width, for a range rather than a cut-off:
 * the conventional PSI reading bands, or the spread of values a model was
 * trained on. Drawn below the data and unlabelled on the canvas, since the card's
 * legend names it, so the plot area stays free of text. */
function bandShape(lay, y0, y1, color) {
  lay.shapes.push({
    type: "rect", xref: "paper", x0: 0, x1: 1, yref: "y", y0, y1,
    fillcolor: color, line: { width: 0 }, layer: "below",
  });
}

/* Optional keys are attached rather than set to undefined: Plotly's cleanData
 * walks every key that is *present*, so `marker: undefined` throws where an
 * absent marker is fine. */
function lineT(x, y, name, color, dash, opts = {}) {
  const trace = {
    x, y, name, mode: opts.mode || "lines", type: "scatter",
    // `hv` holds each value flat until the next point rather than sloping
    // between them, which is what a threshold that only changes on promotion
    // does. Sloping it would imply the bar drifts continuously.
    line: { color, width: opts.width || 2.4, dash: dash || null, shape: opts.shape || "linear" },
    showlegend: false,
    hovertemplate: (opts.hover || "%{y:.3f}") + "<extra>" + name + "</extra>",
  };
  if (trace.mode.includes("markers")) {
    trace.marker = { size: opts.size || 6, color, line: { width: 0 } };
  }
  if (opts.opacity != null) trace.opacity = opts.opacity;
  return trace;
}

const eventT = (pal, x, y, name, color, symbol, size) => ({
  x, y, name, mode: "markers", type: "scatter",
  marker: { color, size: size || 12, symbol: symbol || "star", line: { color: pal.surface, width: 2 } },
  hovertemplate: "%{x|%Y-%m-%d}<extra>" + name + "</extra>",
});

function annotated(lay, pal, text) {
  lay.annotations.push({
    text, showarrow: false, xref: "paper", yref: "paper", x: 0.5, y: 0.5,
    font: { color: pal.muted, size: 13 },
  });
}

/* A grid of one small panel per series, each on its OWN y-axis.
 *
 * For quantities that share a unit, one chart with a line per series is better:
 * you can compare heights directly. For quantities that don't, it is a trap.
 * The model coefficients are per *original* unit, so in Krakow precipitation
 * moves across ~27 units while shortwave radiation moves across ~0.05 -- 500x --
 * and on one shared axis four of the six features are pinned flat against zero.
 *
 * Plotly.js has no subplot builder, so the axis grid is laid out by hand: panel
 * i gets axis pair (i+1), positioned by domain. Panels share the x range but
 * never the y. */
function smallMultiples(pal, items, opts = {}) {
  // Follow the same breakpoint the .charts grid uses: below it the card is a
  // single narrow column, where three panels across are thinner than their own
  // axis labels. Plotly's `responsive` rescales a plot but cannot re-flow a
  // domain grid, so the column count is decided here, at plot time.
  const ncols = opts.ncols || (window.innerWidth < 760 ? 2 : 3);
  const nrows = Math.ceil(items.length / ncols);
  const gapX = 0.06, gapY = 0.16;
  const cellW = (1 - gapX * (ncols - 1)) / ncols;
  const cellH = (1 - gapY * (nrows - 1)) / nrows;

  const lay = {
    paper_bgcolor: pal.surface, plot_bgcolor: pal.surface,
    font: { family: FONT, size: 12, color: pal.ink2 },
    margin: { l: 44, r: 14, t: 22, b: 30 },
    height: opts.height || 150 * nrows + 60,
    hovermode: "closest",
    showlegend: false,
    hoverlabel: { bgcolor: pal.surface, bordercolor: pal.border, font: { family: FONT, color: pal.ink } },
    shapes: [], annotations: [],
  };

  const traces = items.map((item, i) => {
    const col = i % ncols, row = Math.floor(i / ncols);
    const n = i + 1;
    const ax = n === 1 ? "xaxis" : `xaxis${n}`;
    const ay = n === 1 ? "yaxis" : `yaxis${n}`;
    const xref = n === 1 ? "x" : `x${n}`;
    const yref = n === 1 ? "y" : `y${n}`;

    const x0 = col * (cellW + gapX);
    // Rows are laid out top-down, but Plotly's paper y runs bottom-up.
    const y0 = 1 - (row * (cellH + gapY) + cellH);

    lay[ax] = {
      domain: [x0, x0 + cellW], anchor: yref,
      showgrid: false, linecolor: pal.axis, zeroline: false, ticklen: 0,
      tickfont: { color: pal.muted, size: 10 }, nticks: 3,
    };
    lay[ay] = {
      domain: [y0, y0 + cellH], anchor: xref,
      gridcolor: pal.grid, linecolor: pal.axis, zeroline: false, ticklen: 0,
      tickfont: { color: pal.muted, size: 10 }, nticks: 4,
    };
    // A band, where the panel has one: the range this feature held over the
    // window the first model was trained on. The line leaving the band is the
    // covariate-drift claim, stated in the feature's own units instead of as a
    // PSI whose scale nobody can read.
    if (item.band && item.band.lo != null) {
      lay.shapes.push({
        type: "rect", xref: `${xref} domain`, x0: 0, x1: 1,
        yref, y0: item.band.lo, y1: item.band.hi,
        fillcolor: item.color, opacity: 0.13, line: { width: 0 }, layer: "below",
      });
    }
    // Zero is the only reference worth drawing: crossing it is the event. Only
    // meaningful where zero is a boundary rather than just a small value, so
    // the coefficient panels draw it and the feature-level panels do not.
    if (opts.zeroLine !== false) {
      lay.shapes.push({
        type: "line", xref: `${xref} domain`, x0: 0, x1: 1,
        yref, y0: 0, y1: 0, line: { color: pal.axis, width: 1 }, layer: "below",
      });
    }
    lay.annotations.push({
      text: item.name, showarrow: false,
      xref: `${xref} domain`, yref: `${yref} domain`, x: 0, y: 1,
      xanchor: "left", yanchor: "bottom", yshift: 4,
      font: { color: pal.ink, size: 11.5 },
    });

    return {
      x: item.x, y: item.y, name: item.name, mode: "lines+markers", type: "scatter",
      xaxis: xref, yaxis: yref,
      line: { color: item.color, width: 2 },
      marker: { size: 6, color: item.color, line: { color: pal.surface, width: 1.5 } },
      hovertemplate: "%{y:.3f}<extra>" + item.name + "</extra>",
    };
  });

  return { traces, layout: lay };
}

/* ---------- HTML pieces ---------- */

function legendHTML(chips) {
  return chips.map((c) => {
    let sw;
    if (c.kind === "star") sw = `<span class="swatch" style="color:${c.color};font-size:13px;line-height:1">★</span>`;
    else if (c.kind === "tri") sw = `<span class="swatch" style="color:${c.color};font-size:10px;line-height:1">▼</span>`;
    else if (c.kind === "ring") sw = `<span class="swatch dot" style="background:none;border:2px solid ${c.color};box-sizing:border-box"></span>`;
    else if (c.kind === "dot") sw = `<span class="swatch dot" style="background:${c.color}"></span>`;
    else if (c.kind === "dash") sw = `<span class="swatch dash" style="color:${c.color}"></span>`;
    else sw = `<span class="swatch" style="background:${c.color}"></span>`;
    return `<span class="lg">${sw}${c.label}</span>`;
  }).join("");
}

/* Build the card and append it, but DON'T plot yet — collect a job. Plotting is
 * deferred until every card is in the DOM so the CSS grid has settled into its
 * final column count; otherwise Plotly measures a detached/half-laid-out width
 * and hard-codes its 700px default, overflowing the card. */
function chartCard(jobs, title, desc, chips, traces, layout, opts = {}) {
  const { container = "charts", wide = false, guide = null } = opts;
  const card = document.createElement("section");
  // A small-multiples grid needs the whole row: at half width its panels are
  // narrower than their own axis labels.
  card.className = wide ? "card card-wide" : "card";
  card.innerHTML =
    `<div class="card-head"><h3>${title}</h3><div class="legend">${legendHTML(chips)}</div></div>` +
    `<p class="desc">${desc}</p><div class="plot"></div>` +
    // After the chart, not before it: the reader looks first and asks second.
    guideHTML(guide, DATA, GUIDE_CTX);
  document.getElementById(container).appendChild(card);
  jobs.push({ div: card.querySelector(".plot"), traces, layout });
}

/* The tiles answer three questions in order: what is being predicted, is the
 * model any good at it, and did the loop earn its keep. The counts they used to
 * spend three of five slots on (runs / retrains / promotions) said what the
 * machine *did* and nothing about whether any of it worked, and two of them had
 * to be subtracted from each other to reach the number that matters. */
/* A signed percentage, with no sign at all on zero. "−0.0%" is what the
 * arithmetic produces when retraining breaks exactly even, and it reads as a
 * loss that rounded away rather than as a wash. */
const pct = (v, digits = 0) => {
  const rounded = Number(Math.abs(v).toFixed(digits));
  return rounded === 0 ? `0.${"0".repeat(digits)}%`.replace(".%", "%")
    : `${v >= 0 ? "+" : "−"}${rounded.toFixed(digits)}%`;
};

/* Plot every collected job, then force a re-measure.
 *
 * Deferring the plot until all cards are in the DOM is not on its own enough:
 * Plotly reads the container width during newPlot and, whenever that read comes
 * back unusable, silently falls back to a hard-coded 700px and writes it into
 * the layout. A 700px canvas in a 509px card overflows the card and scrolls the
 * whole page sideways.
 *
 * `Plots.resize` re-reads the container after layout has settled. Writing a
 * measured `layout.width` before newPlot instead is about 20% quicker and is
 * wrong: an explicit width opts the plot out of `responsive`, so every chart
 * then keeps its old size through a viewport change and overflows again. The
 * second pass buys the resize behaviour and is worth its cost. */
function plotAll(jobs) {
  jobs.forEach((j) =>
    Plotly.newPlot(j.div, j.traces, j.layout, CONFIG).then(() => Plotly.Plots.resize(j.div)));
}

function statTiles(stats, target, retro) {
  const pal = P();
  const guide = target?.who_24h_guideline;
  const air = stats.latest_actual;
  // Lead with the physical quantity. Without it the page is all monitoring
  // machinery and never says what is predicted or how bad the air actually is.
  const airColor = air == null || guide == null ? pal.ink
    : air >= guide * 3 ? pal.crit : air >= guide ? pal.warn : pal.good;

  const tiles = [];
  if (air != null) {
    // Dated on purpose. A city's replay ends where its configured span ends, so
    // "latest" can be months old, and an unqualified reading beside a WHO
    // guideline reads as a statement about the air right now.
    const at = stats.latest_actual_at;
    tiles.push({
      v: air, sub: target.units, color: airColor,
      k: `${target.name}${at ? ` on ${at}` : ""}, the last hour replayed` +
        `${guide ? ` · WHO 24h guideline ${guide}` : ""}`,
    });
  }
  // The health number. Scale-free, so unlike the raw error it is comparable
  // between a clean city and a filthy one, and unlike the retrain trigger its
  // yardstick does not move every time a model is promoted.
  if (stats.latest_skill != null) {
    const s = stats.latest_skill * 100;
    const days = retro?.skill?.climatology_days ?? 30;
    tiles.push({
      v: pct(s), color: s >= 0 ? pal.good : pal.crit,
      k: `${s >= 0 ? "Better" : "Worse"} than a plain ${days}-day average · last window replayed`,
    });
  }
  if (stats.champion_age_days != null) {
    // A trigger that has gone quiet is indistinguishable from a model that is
    // fine, until you notice how long the thing has been sitting there.
    tiles.push({
      v: stats.champion_age_days, sub: "days",
      color: stats.champion_age_days >= 120 ? pal.warn : undefined,
      k: `Age of the last model in service · v${stats.champion_version}`,
    });
  }
  tiles.push({
    v: `${stats.promotions}/${stats.retrains}`,
    k: `Challengers promoted · ${stats.rejected} failed the exam`,
  });
  if (stats.retrain_gain != null) {
    // Two numbers, because one of them lies on its own. The replay-wide figure
    // compares the median error of what was served against the median of the
    // original held frozen, which is an unpaired comparison: in a city that
    // promotes nothing until week 14 of 20, most windows have the two models
    // identical and both medians land on the same value. Johannesburg reads
    // 0.0% that way and won every week in which a retrained model was serving.
    const acted = stats.retrain_acted;
    const lo = stats.retrain_acted_lo, hi = stats.retrain_acted_hi;
    // Coloured off whether the interval clears zero, not off the sign of the
    // estimate. Melbourne's +1.2% spans [-0.6, +3.0]: painting that green makes
    // a number that could be nothing look like a win, which is the exact error
    // the evaluation page is written against.
    const real = stats.retrain_acted_real;
    const colour = real == null ? undefined
      : !real ? undefined
      : acted >= 0 ? pal.good : pal.crit;
    const range = (lo == null || hi == null) ? ""
      : ` ${pct(lo, 1)} to ${pct(hi, 1)}`;
    tiles.push({
      v: acted == null ? pct(stats.retrain_gain, 1) : pct(acted, 1),
      color: colour,
      k: acted == null
        ? "Retraining, across the whole replay"
        : `Less error than never retraining, median week${range ? ` · 99% interval${range}` : ""}` +
          (real === false ? " · no effect shown" : "") +
          ` · ${pct(stats.retrain_gain, 1)} across the whole replay`,
    });
  }
  tiles.push({ v: stats.runs, k: "Weekly runs replayed" });

  document.getElementById("tiles").innerHTML = tiles.map((t) =>
    `<div class="tile"><div class="tile-v"${t.color ? ` style="color:${t.color}"` : ""}>${t.v}` +
    `${t.sub ? `<span class="tile-u">${t.sub}</span>` : ""}</div>` +
    `<div class="tile-k">${t.k}</div></div>`).join("");
}

/* ---------- map ---------- */

/* Profiles tied to a real place. A profile without a location (the live schedule,
 * which reads the same Kraków source as its historical twin) gets no marker rather
 * than stacking a second one on the same point. */
const cityProfiles = () => DATA.profiles.filter((p) => p.location);

function psiStatus(pal, psi) {
  if (psi == null) return pal.muted;
  if (psi >= PSI_SIGNIFICANT) return pal.crit;
  if (psi >= PSI_MODERATE) return pal.warn;
  return pal.good;
}

/* Move the globe to a new centre in one step.
 *
 * One step rather than an eased animation, which was measured and rejected.
 * Rotating an orthographic globe re-projects the land, ocean, country, coastline
 * and graticule paths at 25-120ms per frame, whether driven through
 * `Plotly.relayout` or by rotating the projection and re-rendering the subplot
 * directly. That ceiling of roughly eleven frames a second is below what any
 * frame-pacing can rescue: an eased tween sampled that coarsely reads as a
 * stutter, and the scheduling machinery it needs only makes the judder regular.
 *
 * Dragging feels smooth by comparison because the pointer is the clock. The
 * frame rate is the same; the user is supplying it, so latency reads as weight
 * rather than as dropped frames. Nothing here can borrow that.
 *
 * So: one relayout, one re-projection, done. The globe stays draggable, which is
 * where the smooth interaction lives. */
function centreGlobeOn(gd, target) {
  const from = gd.layout?.geo?.projection?.rotation || { lon: 0, lat: 0 };
  if (Math.abs(target.lon - from.lon) < 0.01 && Math.abs(target.lat - from.lat) < 0.01) return;
  Plotly.relayout(gd, {
    "geo.projection.rotation.lon": target.lon,
    "geo.projection.rotation.lat": target.lat,
  });
}

function renderCityList(cities, pal) {
  document.getElementById("city-cap").textContent =
    `${cities.length} monitored ${cities.length === 1 ? "city" : "cities"}`;
  const list = document.getElementById("city-list");
  list.innerHTML = "";
  cities.forEach((c) => {
    const color = psiStatus(pal, c.stats.latest_psi);
    const loc = c.location;
    const b = document.createElement("button");
    b.className = "city-row";
    b.setAttribute("aria-selected", String(c.key === current));
    b.innerHTML =
      `<span class="cmain"><span class="cname">${loc.name}</span>` +
      `<span class="csub">${loc.country} · ${loc.lat.toFixed(2)}, ${loc.lon.toFixed(2)}</span></span>` +
      `<span class="pill" style="color:${color};border-color:${color};` +
      `background:color-mix(in srgb, ${color} 14%, transparent)">` +
      `PSI ${c.stats.latest_psi == null ? "—" : c.stats.latest_psi.toFixed(2)}</span>`;
    b.addEventListener("click", () => selectProfile(c.key));
    list.appendChild(b);
  });
}

/* The globe is rebuilt only when it genuinely has to be — a theme flip (colours
 * are baked into the layout) or a change in which cities exist. A mere change of
 * selection restyles and spins the plot that is already there, because tearing it
 * down and re-plotting is what would make the spin impossible. */
let globeState = { plotted: false, theme: null, sig: null };

function renderMap() {
  const card = document.getElementById("map-card");
  const cities = cityProfiles();
  // Nothing placeable (e.g. a synthetic-only build) — drop the card entirely
  // rather than showing an empty globe.
  card.hidden = cities.length === 0;
  if (!cities.length) return;
  document.getElementById("map-guide").innerHTML =
    guideHTML("map", DATA, DATA.guide_all);

  const pal = P();
  const gd = document.getElementById("globe");
  const theme = resolveTheme();
  const sig = cities.map((c) => c.key).join("|");
  // -1 when the active profile has no location, which is a real state: the live
  // schedule is selected. Nothing is ringed, and the globe keeps a neutral centre.
  const sel = cities.findIndex((c) => c.key === current);
  const maxRuns = Math.max(...cities.map((c) => c.stats.runs), 1);

  const focus = sel >= 0 ? cities[sel].location : {
    lat: cities.reduce((s, c) => s + c.location.lat, 0) / cities.length,
    lon: cities.reduce((s, c) => s + c.location.lon, 0) / cities.length,
  };
  const ringColor = cities.map((_, i) => (i === sel ? pal.ink : pal.surface));
  const ringWidth = cities.map((_, i) => (i === sel ? 3 : 1.5));

  if (globeState.plotted && globeState.theme === theme && globeState.sig === sig) {
    Plotly.restyle(gd, { "marker.line.color": [ringColor], "marker.line.width": [ringWidth] }, [0]);
    centreGlobeOn(gd, focus);
    renderCityList(cities, pal);
    return;
  }

  const trace = {
    type: "scattergeo", mode: "markers",
    lat: cities.map((c) => c.location.lat),
    lon: cities.map((c) => c.location.lon),
    text: cities.map((c) => c.location.name),
    customdata: cities.map((c) => [c.location.country, c.stats.latest_psi, c.stats.runs]),
    marker: {
      color: cities.map((c) => psiStatus(pal, c.stats.latest_psi)),
      // sqrt so the dot's *area* tracks run count rather than its radius
      size: cities.map((c) => 13 + 11 * Math.sqrt(c.stats.runs / maxRuns)),
      line: { color: ringColor, width: ringWidth },
    },
    hovertemplate:
      "<b>%{text}</b>, %{customdata[0]}<br>PSI %{customdata[1]} · %{customdata[2]} runs<extra></extra>",
  };

  const layout = {
    paper_bgcolor: pal.surface,
    font: { family: FONT, size: 12, color: pal.ink2 },
    margin: { l: 0, r: 0, t: 0, b: 0 },
    // An orthographic globe is a circle, so it fills its box by height, not width.
    // Tall enough that the card doesn't read as mostly empty.
    height: 380,
    showlegend: false,
    hoverlabel: { bgcolor: pal.surface, bordercolor: pal.border, font: { family: FONT, color: pal.ink } },
    geo: {
      // Orthographic = an actual globe, and it is draggable. Vector geography
      // ships with Plotly, so this needs no tile server and no API key.
      projection: { type: "orthographic", rotation: { lon: focus.lon, lat: focus.lat } },
      bgcolor: pal.surface,
      showland: true, landcolor: pal.grid,
      showocean: true, oceancolor: pal.surface,
      showcountries: true, countrycolor: pal.axis,
      showcoastlines: true, coastlinecolor: pal.axis,
      showframe: true, framecolor: pal.axis,
      lataxis: { showgrid: true, gridcolor: pal.grid },
      lonaxis: { showgrid: true, gridcolor: pal.grid },
    },
  };

  // newPlot on a live div keeps previously bound handlers, which would stack a
  // second click listener on every theme flip.
  if (gd.removeAllListeners) gd.removeAllListeners("plotly_click");

  Plotly.newPlot(gd, [trace], layout, CONFIG).then(() => {
    gd.on("plotly_click", (ev) => {
      const i = ev.points[0]?.pointIndex;
      if (i != null) selectProfile(cities[i].key);
    });
  });
  globeState = { plotted: true, theme, sig };

  renderCityList(cities, pal);
}

/* ---------- render ---------- */

/* A source with a handful of cycles can't support the readings its charts invite:
 * two points still draw a line, and a line reads as a trend. The live schedule
 * starts from nothing and accrues one cycle a week, so it says how young it is
 * until it isn't — the caveat clears itself as the history fills in. */
const YOUNG_RUNS = 8;

function renderStory(p) {
  const el = document.getElementById("story");
  el.textContent = p.story;
  const n = p.stats.runs;
  if (n >= YOUNG_RUNS) return;
  const caveat = document.createElement("span");
  caveat.className = "story-caveat";
  caveat.textContent =
    ` Only ${n} cycle${n === 1 ? " has" : "s have"} run so far, so the charts below are` +
    ` sparse and none of this is a trend yet.`;
  el.appendChild(caveat);
}

function render() {
  const p = byKey[current];
  GUIDE_CTX = p.guide || DATA.guide_all || null;
  const pal = P();
  renderStory(p);
  renderMap();
  statTiles(p.stats, p.target, p.retro);
  const charts = document.getElementById("charts");
  charts.innerHTML = "";
  const jobs = [];
  const xEnd = p.as_of[p.as_of.length - 1];
  // Features whose PSI is identically zero are dropped rather than drawn: the
  // statistic is undefined for them here (a near-constant reference collapses to
  // one bin), and a flat line at zero reads as "perfectly stable", which is the
  // opposite of "not measurable".
  const degenerate = p.psi_degenerate || [];
  const feat = DRIFT_FEATURES.filter((f) => p.psi[f] && !degenerate.includes(f));
  const R = p.retro;
  let lay, traces;

  // 0. What the model predicts, in the units it predicts it in. This is the
  // only card that shows the quantity itself; every other one shows a statistic
  // about it, which is a lot to ask a reader to infer.
  if (p.recent && p.recent.timestamp.length) {
    const t = p.target || { name: "target", units: "" };
    lay = plotBase(pal, `${t.name} (${t.units})`);
    if (t.who_24h_guideline) {
      thresholdLine(lay, pal, t.who_24h_guideline, `WHO 24h guideline · ${t.who_24h_guideline}`);
    }
    chartCard(jobs,
      `What the model forecasts: ${t.name}`,
      `The estimated PM2.5 for each hour, against what the model predicted for it from the weather ` +
      `forecast issued a week earlier.`,
      [
        { label: `${t.name}, CAMS estimate`, color: pal.series[0], kind: "line" },
        { label: "champion prediction", color: pal.series[3], kind: "line" },
      ],
      [
        lineT(p.recent.timestamp, p.recent.actual, `${t.name}, CAMS estimate`, pal.series[0]),
        lineT(p.recent.timestamp, p.recent.predicted, "champion prediction", pal.series[3], "dot"),
      ],
      lay, { guide: "forecast" });
  }

  // 1. Skill against a baseline you could deploy instead.
  //
  // Not raw RMSE or R². RMSE has no scale, so a filthy city and a clean one
  // cannot be compared, and neither can two seasons of one city. R² normalises
  // by the window's own variance, tiny in a calm fortnight, so it reports
  // catastrophe for a modest absolute error. A skill score against a fixed
  // alternative avoids both.
  if (R?.skill) {
    const days = R.skill.climatology_days;
    lay = plotBase(pal, "skill");
    thresholdLine(lay, pal, 0, "0 · no better than the baseline");
    driftRegion(lay, pal, p.drift_date, xEnd);
    chartCard(jobs,
      "What the model is worth",
      `The model against a rule of thumb built from the previous ${days} days of air. ` +
      `Above zero the model wins.`,
      [{ label: `skill vs. ${days}-day daily profile`, color: pal.series[2], kind: "line" }],
      [lineT(p.as_of, R.skill.champion, "skill", pal.series[2], null, { hover: "%{y:+.2f}" })],
      lay, { guide: "skill" });
  }

  // 2. One decay curve per model. THE chart the page was missing: the logged
  // champion error is a single line across eight different champions, so no
  // individual model's decay is visible in it. Scored on every window including
  // ones it never served, so a curve that keeps falling past its retirement is
  // what keeping that model would have cost.
  if (R?.decay?.length) {
    const serving = String(p.stats.champion_version);
    const n = R.decay.length;
    // A line per promoted model does not survive contact with a longer replay.
    // Kraków already has seven and gains one per promotion, and past about four
    // the chart stops being readable as anything but a smudge. So the cohort is
    // summarised and only two models are ever named: the one answering now, and
    // the longest unbroken run, which is where staleness shows up if it shows up
    // anywhere. Individual lines are kept only while there are few enough to
    // tell apart, since a quartile band over three models says less than the
    // three lines do.
    const SUMMARISE_ABOVE = 3;
    const longest = R.decay.reduce((a, b) => (b.served_weeks > a.served_weeks ? b : a));
    const quantile = (sorted, q) => {
      const i = (sorted.length - 1) * q, lo = Math.floor(i), hi = Math.ceil(i);
      return sorted[lo] + (sorted[hi] - sorted[lo]) * (i - lo);
    };

    traces = [];
    const chipsD = [];
    if (n > SUMMARISE_ABOVE) {
      const weeks = [], p25 = [], p50 = [], p75 = [];
      const span = Math.max(...R.decay.map((d) => d.skill.length));
      for (let i = 0; i < span; i++) {
        const values = R.decay
          .map((d) => d.skill[i])
          .filter((v) => v != null && Number.isFinite(v))
          .sort((a, b) => a - b);
        // Stop where too few models are still running to summarise honestly,
        // rather than letting the band narrow to a single survivor's line.
        if (values.length < 3) break;
        weeks.push(i);
        p25.push(quantile(values, 0.25));
        p50.push(quantile(values, 0.5));
        p75.push(quantile(values, 0.75));
      }
      traces.push(
        { x: weeks, y: p75, mode: "lines", type: "scatter", line: { width: 0 },
          showlegend: false, hoverinfo: "skip" },
        { x: weeks, y: p25, mode: "lines", type: "scatter", line: { width: 0 },
          fill: "tonexty", fillcolor: "rgba(42,120,214,0.15)", showlegend: false,
          hovertemplate: "week %{x}<extra>middle half of models</extra>" },
        lineT(weeks, p50, "median model", pal.series[0], null,
          { width: 2.6, hover: "week %{x}: median skill %{y:+.2f}" }),
      );
      chipsD.push(
        { label: `median of ${n} models`, color: pal.series[0], kind: "line" },
        { label: "middle half", color: pal.series[0], kind: "dot" },
      );
    } else {
      R.decay.forEach((d, i) => traces.push(
        lineT(d.weeks, d.skill, `v${d.version}`, pal.series[0], null,
          { mode: "lines+markers", size: 5, width: 1.8,
            opacity: 0.35 + 0.4 * (i / Math.max(1, n - 1)),
            hover: "week %{x}: skill %{y:+.2f}" })));
      chipsD.push({ label: "each promoted model", color: pal.series[0], kind: "line" });
    }

    // Usually the same model: a champion the trigger can no longer replace is
    // both the longest run and the one still answering. Drawing it twice in two
    // colours invents a second model that does not exist, so they collapse into
    // one line whose label says it is both.
    const current = R.decay.find((d) => String(d.version) === serving);
    const named = current && current.version === longest.version
      ? [[longest, pal.crit,
          `serving now, and the longest run · v${longest.version}, ${longest.served_weeks}w`]]
      : [
          [longest, pal.crit, `longest run · v${longest.version}, ${longest.served_weeks}w`],
          [current, pal.series[1], `serving now · v${serving}`],
        ];
    for (const [entry, color, label] of named) {
      if (!entry) continue;
      traces.push(lineT(entry.weeks, entry.skill, label, color, null,
        { mode: "lines+markers", size: 5, width: 2.8, hover: "week %{x}: skill %{y:+.2f}" }));
      chipsD.push({ label, color, kind: "line" });
    }

    lay = plotBase(pal, "skill", { hovermode: "closest" });
    lay.xaxis.title = { text: "weeks in service", font: { color: pal.muted, size: 11 } };
    lay.margin.b = 44;
    thresholdLine(lay, pal, 0, "0 · no better than the baseline");
    chartCard(jobs,
      "How each model ages once it takes over",
      `Every model this city promoted, lined up by weeks since it took over. ` +
      (n > SUMMARISE_ABOVE
        ? `${n} models are drawn as a median and the middle half. `
        : `All ${n} are drawn. `) +
      `The model serving now and the longest-serving one are named.`,
      chipsD, traces, lay, { wide: true, guide: "decay" });
  }

  // 3. The retrain trigger, in µg/m³ instead of as a ratio.
  //
  // As a ratio the staircase is invisible: `error ÷ baseline` hides that the
  // denominator is reset on every promotion, and because retrains fire in the
  // dirty season each new champion inherits a *higher* bar than the one it
  // replaced. Plotting both in the same unit makes the ratchet the obvious
  // feature of the chart rather than a footnote in the methodology.
  if (R?.trigger) {
    lay = plotBase(pal, `error (${p.target?.units || "µg/m³"})`);
    driftRegion(lay, pal, p.drift_date, xEnd);
    traces = [
      lineT(p.as_of, R.trigger.bar, "retrain bar", pal.crit, "dot", { shape: "hv", width: 2 }),
      lineT(p.as_of, R.trigger.rmse, "champion error", pal.series[0]),
    ];
    const chipsT = [
      { label: "champion error", color: pal.series[0], kind: "line" },
      { label: "the bar it must cross", color: pal.crit, kind: "dash" },
    ];
    if (p.retrain.as_of.length) {
      traces.push(eventT(pal, p.retrain.as_of,
        p.retrain.as_of.map((d) => R.trigger.rmse[p.as_of.indexOf(d)]),
        "retrain triggered", pal.warn, "circle", 10));
      chipsT.push({ label: "retrain fires", color: pal.warn, kind: "dot" });
    }
    chartCard(jobs,
      "When it retrains, and against what bar",
      `A retrain fires when the error crosses the dotted bar, which is ` +
      `${DATA.method?.params?.perf_drift_threshold ?? 1.25}× the serving model's own error when ` +
      `it was trained. A marker below the bar is the second alarm.`,
      chipsT, traces, lay, { guide: "trigger" });
  }

  // 4. Weather drift as a band per ingredient per week, not six lines.
  //
  // Six series over four decades of log scale is unreadable, and the reading it
  // invites is one the statistic cannot support: PSI saturates near 11.5,
  // because at a seasonal gap most of the training range holds no current data
  // and every empty bin adds a fixed amount whatever the true distance. So it
  // is a dependable yes/no and an undependable how-much. Showing only the band
  // says the part that is true, and says it at a glance: mostly red, from the
  // first week, in every city.
  const bandOf = (v) => (v == null ? null : v > PSI_SIGNIFICANT ? 2 : v > PSI_MODERATE ? 1 : 0);
  lay = plotBase(pal, null, { height: 40 + 26 * feat.length, hovermode: "closest" });
  lay.margin.l = 132;
  lay.yaxis.showgrid = false;
  lay.yaxis.linecolor = "rgba(0,0,0,0)";
  // Every row named. plotBase asks for five ticks, which on a six-category axis
  // makes Plotly label every other one, and a heatmap row with no label is a
  // row the reader cannot identify.
  lay.yaxis.tickmode = "linear";
  lay.yaxis.dtick = 1;
  delete lay.yaxis.nticks;
  traces = [{
    type: "heatmap",
    x: p.as_of,
    // Reversed: Plotly puts the first category at the bottom, and reading order
    // should match the legend above it.
    y: [...feat].reverse(),
    z: [...feat].reverse().map((f) => p.psi[f].map(bandOf)),
    customdata: [...feat].reverse().map((f) => p.psi[f]),
    zmin: 0, zmax: 2, showscale: false, xgap: 1, ygap: 3,
    colorscale: [
      [0, pal.good], [0.333, pal.good],
      [0.333, pal.warn], [0.666, pal.warn],
      [0.666, pal.crit], [1, pal.crit],
    ],
    hovertemplate: "%{y}, %{x}<br>PSI %{customdata:.2f}<extra></extra>",
  }];
  chartCard(jobs,
    "How far the weather has moved from training",
    "How far each weather input has moved from the weather the serving model was trained on. " +
    "Green still looks like training, amber has shifted, red is different." +
    (degenerate.length
      ? ` Not shown: ${degenerate.join(", ")}, which barely varies in training here, so the ` +
        `index is undefined for it, not zero.`
      : ""),
    [
      { label: "looks like training", color: pal.good, kind: "dot" },
      { label: "shifted", color: pal.warn, kind: "dot" },
      { label: "properly different", color: pal.crit, kind: "dot" },
    ],
    traces, lay, { guide: "psi" });

  // 5. The physical story, in the units the features are measured in. This is
  // what "the world moved" means before it is compressed into a statistic, and
  // it is the chart that justifies retraining at all.
  if (R?.factors) {
    const fm = R.factors.features;
    const shown = DRIFT_FEATURES.filter((f) => fm[f] && !degenerate.includes(f));
    const sm = smallMultiples(pal, shown.map((f, i) => ({
      name: f, x: p.as_of, y: fm[f], color: pal.series[i],
      band: R.factors.trained_on[f] || {},
    })), { zeroLine: false });
    chartCard(jobs,
      "What changed in the world",
      `Each weather input in its own units, averaged over every ` +
      `${DATA.method?.params?.monitor_days ?? 14}-day window. The band is where that average ` +
      `sat while the first model was trained (${R.factors.bootstrap_train[0]} to ` +
      `${R.factors.bootstrap_train[1]}).`,
      shown.map((f, i) => ({ label: f, color: pal.series[i], kind: "dot" })),
      sm.traces, sm.layout, { wide: true, guide: "factors" });
  }

  // 6. Champion vs. challenger on the held-out week
  lay = plotBase(pal, "RMSE");
  let chips3;
  if (p.holdout.as_of.length) {
    driftRegion(lay, pal, p.drift_date, xEnd);
    traces = [
      lineT(p.holdout.as_of, p.holdout.champion, "champion", pal.series[0]),
      lineT(p.holdout.as_of, p.holdout.challenger, "challenger", pal.series[1]),
    ];
    chips3 = [
      { label: "champion", color: pal.series[0], kind: "line" },
      { label: "challenger", color: pal.series[1], kind: "line" },
    ];
    if (p.promoted.as_of.length) {
      traces.push(eventT(pal, p.promoted.as_of, p.promoted.challenger, "promoted", pal.good, "star", 14));
      chips3.push({ label: "promoted", color: pal.good, kind: "star" });
    }
  } else {
    traces = [];
    chips3 = [];
    annotated(lay, pal, "No challenger trained yet, because no retrain has fired.");
  }
  chartCard(jobs,
    "The exam: champion vs. challenger",
    "The model in service and the rival just trained, scored on the same week neither had " +
    "seen. A star marks a rival that won by enough to take over.",
    chips3, traces, lay, { guide: "holdout" });

  // 6b. Why each week missed. The alarm and the exam above say when the loop
  // acted; this says whether a retrain could have helped at all. Drawn only
  // where the committed split still describes this replay.
  const SW = splitUsable(DATA.split) ? DATA.split.weeks?.[p.label] : null;
  if (SW?.week_end?.length) {
    const sc = splitColors(pal);
    lay = plotBase(pal, "squared error per hour", { height: 300 });
    lay.barmode = "relative";
    lay.bargap = 0.2;
    lay.yaxis.tickformat = "~s";
    traces = SPLIT_PARTS.map((part) => ({
      type: "bar", name: SPLIT_LABEL[part], x: SW.week_end, y: SW[part],
      marker: { color: sc[part], line: { color: pal.surface, width: 1 } },
      hovertemplate: "%{y:,.0f}<extra>" + SPLIT_LABEL[part] + "</extra>",
    }));
    // A triangle just above each week that ended in a retrain, so it sits over
    // the bar it marks rather than inside it.
    const tops = SW.week_end.map((_, i) => SPLIT_PARTS.reduce((s, k) => s + Math.max(0, SW[k][i]), 0));
    const lift = 0.05 * Math.max(...tops);
    const fired = SW.retrained.map((r, i) => (r ? i : -1)).filter((i) => i >= 0);
    const chipsSplit = SPLIT_PARTS.map((part) => ({ label: SPLIT_LABEL[part], color: sc[part] }));
    if (fired.length) {
      traces.push({
        type: "scatter", mode: "markers", name: "ended in a retrain", cliponaxis: false,
        x: fired.map((i) => SW.week_end[i]), y: fired.map((i) => tops[i] + lift),
        marker: { symbol: "triangle-down", size: 9, color: pal.ink2 },
        hovertemplate: "ended in a retrain<extra></extra>",
      });
      chipsSplit.push({ label: "ended in a retrain", color: pal.ink2, kind: "tri" });
    }
    chartCard(jobs,
      "Why each week's forecast was wrong",
      "Each week's error, split into what a better weather forecast would have removed, what a " +
      "model brought up to date would have removed, and what neither removes.",
      chipsSplit, traces, lay, { wide: true, guide: "split_city" });
  }

  // 7. What the model leans on. Answers the question the coefficient chart
  // cannot: the slopes are per original unit, so a slope per hPa and a slope
  // per W/m² are not comparable, and the biggest number there is usually just
  // the feature with the smallest units.
  if (R?.importance) {
    const imp = R.importance;
    lay = plotBase(pal, null, { height: 230, hovermode: "closest" });
    lay.margin.l = 132;
    lay.yaxis.gridcolor = "rgba(0,0,0,0)";
    lay.xaxis.title = { text: "µg/m³ of prediction per 1-sd move", font: { color: pal.muted, size: 11 } };
    lay.xaxis.showgrid = true;
    lay.xaxis.gridcolor = pal.grid;
    lay.margin.b = 44;
    traces = [{
      type: "bar", orientation: "h",
      // Reversed so the largest sits at the top: Plotly stacks the first
      // category at the bottom of a horizontal bar chart.
      y: [...imp.features].reverse(), x: [...imp.values].reverse(),
      marker: { color: pal.series[0] },
      hovertemplate: "%{x:.1f} µg/m³ per 1-sd<extra>%{y}</extra>",
    }];
    chartCard(jobs,
      "What moves the prediction",
      `How much the prediction moves when each input moves by a typical amount, for version ` +
      `${imp.version} over the latest window.`,
      [], traces, lay, { wide: true, guide: "importance" });
  }

  // 8. Model coefficients
  let chips4 = [];
  // Two versions is the least that can show a coefficient moving, and plotting
  // one is worse than plotting none: a single point gives Plotly a zero-width
  // time axis, which it fills with millisecond ticks. Say "not yet" instead.
  const coefPts = p.coef?.train_end?.length ?? 0;
  if (coefPts > 1) {
    // Same features and the same colour indices as the drift chart above, so a
    // reader tracking one feature across the two charts is tracking one colour.
    // The cyclical hour terms are fitted but not drawn: they encode the daily
    // cycle, which does not invert, and this chart is about signs flipping.
    //
    // One panel per feature rather than six lines on one axis -- see
    // smallMultiples() for why a shared y-axis cannot work for these units.
    const sm = smallMultiples(pal, DRIFT_FEATURES.map((f, i) => ({
      name: f, x: p.coef.train_end, y: p.coef[f], color: pal.series[i],
    })));
    traces = sm.traces;
    lay = sm.layout;
    chips4 = DRIFT_FEATURES.map((f, i) => ({ label: f, color: pal.series[i], kind: "dot" }));
  } else {
    lay = plotBase(pal, "coefficient", { hovermode: "closest" });
    traces = [];
    annotated(lay, pal, coefPts === 1
      ? "Only one model version so far, so there is no movement to trace yet."
      : "No model versions recorded yet.");
  }
  chartCard(jobs,
    "Model coefficients",
    "What each model version learned about each weather input. Every panel has its own scale.",
    chips4, traces, lay, { wide: coefPts > 1, guide: "coefficients" });

  renderBenchmark(p);
  // Both profile-independent, but re-rendered here so a theme flip recolours
  // them with everything else rather than leaving a section in the old palette.
  renderData(DATA.analysis, DATA.method?.params);
  renderAnalysis(DATA);
  renderRivals(DATA.analysis);
  renderGains(DATA.analysis);
  renderCalendar(DATA.calendar);
  renderGate();
  renderSplit(DATA.split);
  renderControl(DATA.sweep);
  renderAblation(DATA.ablation);
  renderPooled();

  // All cards are in the DOM now and the grid has settled — plot at the real width.
  plotAll(jobs);
}

/* ---------- benchmark card ---------- */

const BENCH_LABEL = {
  champion_served: "Champion (loop)",
  champion_frozen: "Champion (never retrained)",
  pooled_cities: "One model, all six cities",
  daily_profile: "Plain 30-day average",
  persistence: "Persistence",
  seasonal_naive: "Seasonal naive",
  climatology: "Climatology",
  train_mean: "Training mean",
};

/* Per city, so this renders with the charts rather than in the static method
 * section above the footer. Dropped entirely when scripts/benchmark.py hasn't
 * run, rather than showing an empty frame.
 *
 * Grouped by information set, not ranked in one list. Persistence and seasonal
 * naive are handed the recent PM2.5; the champion only ever sees weather. In a
 * single ranking the two autoregressive baselines win in every city, which reads
 * as "the model loses" when what it actually says is that the groups are
 * answering different questions. Within-group order is the comparison that
 * means something. The gap between the groups is still reported, in its own
 * verdict tile, because it is a real result and burying it would be the same
 * dishonesty pointing the other way. */
function renderBenchmark(p) {
  const card = document.getElementById("bench");
  const b = p.benchmark;
  card.hidden = !b || !b.scored?.length;
  if (card.hidden) return;

  const byRmse = (x, y) => x.median_rmse - y.median_rmse;
  const weatherOnly = b.scored.filter((s) => !s.uses_past_target).sort(byRmse);
  const seesPast = b.scored.filter((s) => s.uses_past_target).sort(byRmse);

  const served = b.scored.find((s) => s.name === "champion_served");
  const frozen = b.scored.find((s) => s.name === "champion_frozen");
  const gain = served && frozen ? (1 - served.median_rmse / frozen.median_rmse) * 100 : null;

  const label = (s) => BENCH_LABEL[s.name] || s.name;
  const row = (s) =>
    `<tr${s.name.startsWith("champion") ? ' class="is-model"' : ""}>` +
    `<td>${label(s)}</td>` +
    `<td class="num">${s.median_rmse.toFixed(2)}</td>` +
    `<td class="bench-note">${s.detail}</td>` +
    `</tr>`;
  const group = (title, gloss, list) =>
    (list.length
      ? `<tr><td class="bench-group" colspan="3">${title}: <span>${gloss}</span></td></tr>` +
        list.map(row).join("")
      : "");

  const rows =
    group("Weather forecast only",
      "the six weather variables forecast for the target hour, plus the hour itself. What the champion sees.",
      weatherOnly) +
    group("Sees past PM2.5",
      "the readings available when the forecast was issued, a week before the target hour.",
      seesPast);

  const a = b.alpha;
  const verdict = [];
  if (gain != null) {
    // No colour and no verdict: these are two medians over all weeks, with no interval.
    verdict.push(`<div><b>${pct(gain, 1)}</b>loop's median against the never-retrained one</div>`);
  }
  if (weatherOnly.length) {
    verdict.push(`<div><b>${label(weatherOnly[0])}</b>lowest on the forecast alone</div>`);
  }
  if (weatherOnly.length && seesPast.length) {
    // Which group wins flips with the horizon: repeating the last reading is
    // nearly unbeatable an hour out and nearly useless a week out. Report the
    // gap in whichever direction it actually runs.
    const w = weatherOnly[0], s = seesPast[0];
    const forecastWins = w.median_rmse <= s.median_rmse;
    const ratio = forecastWins ? s.median_rmse / w.median_rmse : w.median_rmse / s.median_rmse;
    // A ratio that rounds to "1.0×" is a statement that nothing separates the
    // two groups, dressed up as a finding. Give it the extra digit rather than
    // publishing a headline number that says nothing.
    verdict.push(`<div><b>${ratio.toFixed(ratio < 1.1 ? 2 : 1)}×</b>` +
      (forecastWins
        ? `${label(w)} below ${label(s)}, the best that past readings manage`
        : `${label(s)} below ${label(w)}, and it sees past PM2.5`) +
      `</div>`);
  }
  if (a) {
    verdict.push(`<div><b>alpha ${a.best}</b>scored best on ${a.n_splits}-fold forward CV; ` +
      `the library default of ${a.shipped} would cost ` +
      `${a.penalty_pct == null ? "—" : `${a.penalty_pct.toFixed(1)}%`} error</div>`);
  }

  card.innerHTML =
    `<div class="card-head"><h3>Does it beat the baselines?</h3></div>` +
    `<p class="desc">Median error over the ${b.windows} weekly windows, grouped by what each ` +
    `predictor is allowed to see. Lower is better.</p>` +
    `<div class="bench-wrap"><table class="bench">` +
    `<thead><tr><th>Predictor</th><th class="num">Median RMSE</th><th>What it does</th></tr></thead>` +
    `<tbody>${rows}</tbody></table></div>` +
    `<div class="verdict">${verdict.join("")}</div>` +
    `<p class="why">These medians can fall in different weeks for each predictor, so they are a rough ranking. ` +
    `Compared on the same weeks, the plain average does better in most cities: see ` +
    `<a href="#rivals">the comparison across fifteen cities</a>.</p>` +
    guideHTML("benchmark", DATA, GUIDE_CTX);
}

/* ---------- one model for every city? ---------- */

const POOLED_LABEL = { champion_served: "its own model, retrained", champion_frozen: "its own model, frozen",
  pooled_cities: "one model for all six" };

/* Grouped bars per city rather than a table, because the shape of the answer is
 * the answer: pooling helps where a city's own training window was a poor guide
 * to its future, and hurts where the city is unlike the others. */
function renderPooled() {
  const section = document.getElementById("pooled");
  const cities = (DATA.profiles || []).filter((p) => p.benchmark?.scored?.some((s) => s.name === "pooled_cities"));
  section.hidden = cities.length < 2;
  if (section.hidden) return;

  const pal = P();
  const host = document.getElementById("pooled-charts");
  host.innerHTML = "";
  const jobs = [];

  const pick = (p, name) => p.benchmark.scored.find((s) => s.name === name)?.median_rmse ?? null;
  const names = ["champion_served", "champion_frozen", "pooled_cities"];
  const colors = [pal.series[0], pal.series[3], pal.series[1]];

  const lay = plotBase(pal, "median error (µg/m³)", { hovermode: "closest", height: 320 });
  lay.barmode = "group";
  lay.margin.b = 54;
  const traces = names.map((name, i) => ({
    type: "bar", name: POOLED_LABEL[name],
    x: cities.map((p) => p.label), y: cities.map((p) => pick(p, name)),
    marker: { color: colors[i] }, showlegend: false,
    hovertemplate: `%{x}: %{y:.2f} µg/m³<extra>${POOLED_LABEL[name]}</extra>`,
  }));

  chartCard(jobs,
    "One model for all six cities, against six models",
    "Median error in each city under three arrangements: its own model retrained by the loop, " +
    "its own first model never retrained, and one model trained once on all six cities.",
    names.map((name, i) => ({ label: POOLED_LABEL[name], color: colors[i], kind: "dot" })),
    traces, lay, { container: "pooled-charts", wide: true, guide: "pooled" });

  const beatsFrozen = cities.filter((p) => pick(p, "pooled_cities") < pick(p, "champion_frozen"));
  const beatsServed = cities.filter((p) => pick(p, "pooled_cities") < pick(p, "champion_served"));
  const delhi = cities.find((p) => p.label === "Delhi");
  document.getElementById("pooled-note").innerHTML =
    `One model over every city has lower error than the city's own retrained model in ` +
    `${beatsServed.length} of ${cities.length} cities, and lower than the city's own first ` +
    `model never retrained in ${beatsFrozen.length}` +
    (delhi
      ? ` (Delhi: ${pick(delhi, "pooled_cities").toFixed(1)} against ` +
        `${pick(delhi, "champion_frozen").toFixed(1)} µg/m³).`
      : `.`);

  plotAll(jobs);
}

/* ---------- the conclusion, and how it was reached ---------- */

const REPO = "https://github.com/ldele/mlflow-drift-loop";

/* ---------- the data, before any model ---------- */

const FEATURE_LABEL = {
  temperature: "Temperature", wind_speed: "Wind", humidity: "Humidity", precipitation: "Rain",
  surface_pressure: "Pressure", shortwave_radiation: "Sunshine",
};

/* Descriptions only: what the rows are, how they are spread, and what is different after the
 * first training period. Every sentence with a city in it takes the city from the numbers. */
function renderData(a, p) {
  const section = document.getElementById("data");
  section.hidden = !a || !p;
  if (section.hidden) return;
  const el = (id) => document.getElementById(id);
  const pal = P(), jobs = [], rows = a.data;
  const total = (key) => rows.reduce((n, d) => n + d[key], 0);
  const lead = days(DATA.method.horizon_days);
  const guideline = DATA.profiles[0].target.who_24h_guideline;

  el("data-desc").innerHTML =
    `One row is one hour in one city: the estimated PM2.5, and the weather forecast for that hour as it was issued ` +
    `${lead} before (temperature, wind, humidity, rain, pressure and sunshine). Both come from ` +
    `<a href="https://open-meteo.com">Open-Meteo</a>. <strong>PM2.5 is an estimate, not a station reading:</strong> it ` +
    `is the output of the European air-quality model CAMS. The six cities hold ` +
    `${total("hours").toLocaleString("en")} hours, with ${total("missing") || "none"} missing and ` +
    `${total("repeated") || "none"} repeated. No row was dropped or filled in.`;

  // Daily means, one panel per city, the first training period shaded.
  const { traces, layout } = smallMultiples(pal,
    rows.map((d) => ({ name: d.city, x: d.daily.date, y: d.daily.pm25, color: pal.series[0] })),
    { zeroLine: false, height: window.innerWidth < 760 ? 520 : 400 });
  traces.forEach((t, i) => {
    t.mode = "lines";
    t.line.width = 1.3;
    t.hovertemplate = "%{x|%-d %b %Y}: %{y:.0f} µg/m³<extra></extra>";
    const n = i ? i + 1 : "";
    layout[`yaxis${n}`].rangemode = "tozero";
    layout[`xaxis${n}`].tickformat = "%b %y";
    layout.shapes.push(
      { type: "rect", xref: `x${n}`, x0: rows[i].train_start, x1: rows[i].train_end, yref: `y${n} domain`,
        y0: 0, y1: 1, fillcolor: pal.series[3], opacity: 0.2, line: { width: 0 }, layer: "below" },
      { type: "line", xref: `x${n} domain`, x0: 0, x1: 1, yref: `y${n}`, y0: guideline, y1: guideline,
        line: { color: pal.muted, width: 1, dash: "dot" }, layer: "below" });
  });
  el("data-charts").innerHTML = "";
  chartCard(jobs,
    "PM2.5 in each city, day by day",
    "The mean of each day, over the whole period the city is replayed. Each panel has its own scale.",
    [
      { label: "daily mean, µg/m³", color: pal.series[0], kind: "line" },
      { label: "first training period", color: pal.series[3], kind: "dot" },
      { label: `WHO guideline for a day, ${guideline}`, color: pal.muted, kind: "dash" },
    ],
    traces, layout, { container: "data-charts", wide: true, guide: "data_daily" });

  const ratio = (d) => d.after_mean / d.train_mean;
  const dirtier = rows.filter((d) => ratio(d) >= 1.2), same = rows.filter((d) => ratio(d) < 1.2);
  const most = rows.reduce((x, y) => (ratio(y) > ratio(x) ? y : x));
  el("data-season-note").innerHTML =
    `In ${dirtier.length} of ${rows.length} cities the first model learned from cleaner air than what followed, most of ` +
    `all in ${most.city}, where the mean went from ${most.train_mean.toFixed(0)} to ${most.after_mean.toFixed(0)} µg/m³.` +
    (same.length ? ` ${andList(same.map((d) => d.city))} ${same.length > 1 ? "are" : "is"} the exception: about the same before and after.` : ``);

  el("data-table-desc").textContent =
    "PM2.5 in µg/m³, over the first training period and over everything after it.";
  el("data-table").innerHTML =
    `<thead><tr><th>City</th><th>First model trained on</th><th class="num">Hours</th><th class="num">Replayed hours</th>` +
    `<th class="num">Mean, training</th><th class="num">Mean, after</th><th class="num">Highest hour</th>` +
    `<th class="num">Days over ${guideline}, training</th><th class="num">Days over ${guideline}, after</th>` +
    `<th class="num">Later hours at unseen temperatures</th></tr></thead><tbody>` +
    rows.map((d) =>
      `<tr><td>${d.city}</td><td style="white-space:nowrap">${d.train_start} to ${d.train_end}</td>` +
      `<td class="num">${d.train_hours.toLocaleString("en")}</td>` +
      `<td class="num">${(d.hours - d.train_hours).toLocaleString("en")}</td>` +
      `<td class="num">${d.train_mean.toFixed(1)}</td><td class="num">${d.after_mean.toFixed(1)}</td>` +
      `<td class="num">${d.max.toFixed(0)}</td><td class="num">${d.days_over_train}%</td>` +
      `<td class="num">${d.days_over_after}%</td><td class="num">${d.outside}%</td></tr>`).join("") + `</tbody>`;
  const unseen = [...rows].sort((x, y) => y.outside - x.outside).slice(0, 2);
  el("data-note").innerHTML =
    `The last column counts later hours hotter or colder than any hour in the training period: ` +
    `${unseen.map((d) => `${d.outside}% in ${d.city}`).join(" and ")}. Nine more cities, chosen before their data was ` +
    `downloaded, are used where a result says fifteen. They are not described here.`;

  const features = Object.keys(rows[0].relation);
  const sign = (v) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(2)}`;
  const flipped = ([x, y]) => x * y < 0 && Math.max(Math.abs(x), Math.abs(y)) >= 0.2;
  el("relation-table").innerHTML =
    `<thead><tr><th>City</th>${features.map((f) => `<th class="num">${FEATURE_LABEL[f] ?? f}</th>`).join("")}</tr></thead><tbody>` +
    rows.map((d) => `<tr><td>${d.city}</td>` + features.map((f) => {
      const text = d.relation[f].map(sign).join(" → ");
      return `<td class="num" style="white-space:nowrap">${flipped(d.relation[f]) ? `<strong>${text}</strong>` : text}</td>`;
    }).join("") + `</tr>`).join("") + `</tbody>`;
  const change = rows.flatMap((d) => features.map((f) => ({ city: d.city, f, v: d.relation[f] })))
    .reduce((x, y) => (Math.abs(y.v[1] - y.v[0]) > Math.abs(x.v[1] - x.v[0]) ? y : x));
  const wind = rows.filter((d) => d.relation.wind_speed.every((v) => v < 0)).length;
  el("relation-note").innerHTML =
    `Wind goes with cleaner air in ${wind === rows.length ? "every city" : `${wind} of ${rows.length} cities`}, before and after. ` +
    `The largest change is ${FEATURE_LABEL[change.f].toLowerCase()} in ${change.city}, from ${sign(change.v[0])} to ` +
    `${sign(change.v[1])}. A correlation can change because the relation did, or because the later months cover ` +
    `weather the first ones did not. This table cannot tell the two apart.`;

  const weeks = rows.map((d) => d.train_weeks);
  const alike = [...rows].sort((x, y) => y.week_to_week - x.week_to_week);
  const levels = [...rows].sort((x, y) => x.after_mean - y.after_mean);
  el("data-implications").innerHTML = [
    `<strong>No first model saw a full year.</strong> They had ${Math.round(Math.min(...weeks))} to ` +
      `${Math.round(Math.max(...weeks))} weeks each. A model that slips later may only be meeting a season for the first ` +
      `time, so the results include <a href="#season">a separate check for that</a>.`,
    `<strong>Neighbouring weeks resemble each other.</strong> One week's mean goes with the next's at a correlation of ` +
      `${alike[0].week_to_week.toFixed(2)} in ${alike[0].city}, down to ${alike.at(-1).week_to_week.toFixed(2).replace("-", "−")} ` +
      `in ${alike.at(-1).city}. Forty weeks are then worth fewer than forty separate tests, and the intervals allow for it.`,
    `<strong>The cities differ several-fold.</strong> The later mean runs from ${levels[0].after_mean.toFixed(0)} µg/m³ in ` +
      `${levels[0].city} to ${levels.at(-1).after_mean.toFixed(0)} in ${levels.at(-1).city}, so gains are given in percent, and ` +
      `errors in µg/m³ are never compared between cities.`,
    `<strong>Not examined here:</strong> how far the CAMS estimates are from station readings, and how good the weather ` +
      `forecasts themselves were.`,
  ].map((t) => `<li>${t}</li>`).join("");
  plotAll(jobs);
}

/* The conclusion: the question answered, then five answers, each filled from data.json. Every count is taken from the block its own
 * section draws, so a finding cannot say one thing and its chart another. */
function renderConclusion(data) {
  const a = data.analysis, cal = data.calendar, split = data.split;
  const section = document.getElementById("conclusion");
  section.hidden = !a || a.stale.length > 0;
  if (section.hidden) return;

  const cities = data.profiles.filter((p) => p.stats.retrain_acted_real != null);
  const gains = cities.filter((p) => p.stats.retrain_acted_real && p.stats.retrain_acted > 0)
    .sort((x, y) => y.stats.retrain_acted - x.stats.retrain_acted);
  const rest = cities.filter((p) => !gains.includes(p));
  const top = gains[0];
  const items = [];
  if (top) {
    items.push(`<strong>Retraining beat never retraining in ${gains.length} of ${cities.length} cities.</strong> ` +
      `The largest gain is in ${top.label}: ${top.stats.retrain_acted.toFixed(1)}% less error in the median week ` +
      `(99% interval ${top.stats.retrain_acted_lo.toFixed(1)} to ${top.stats.retrain_acted_hi.toFixed(1)}). ${andList(rest.map((p) => p.label))} show no measurable effect.`);
  }
  items.push(`<strong>What it repairs is mostly the season.</strong> When a model's own season came round again a ` +
    `year later, retraining every week was no longer clearly ahead of it in ${a.season.season} of ${a.season.cities} cities.`);
  if (cal && !cal.void && !cal.stale.length) {
    const r = cal.verdicts.refit_vs_shipped;
    items.push(`<strong>The loop's own judgement is not shown to help.</strong> Retraining every week, with no ` +
      `alarm and no exam, forecast better than the loop in ${r.better} of ${cal.cities.length} cities and worse in ` +
      `${r.worse || "none"}, counting the weeks their forecasts differed.`);
  }
  items.push(`<strong>A plain average usually does better.</strong> The mean of the last 30 days for each hour had ` +
    `a lower error than the loop over the whole replay in ${a.profile_lower} of ${a.rivals.length} cities. The loop ` +
    `won ${Math.round(100 * a.rival_weeks.won / a.rival_weeks.compared)}% of the weeks.`);
  if (split && !split.void && !split.stale.length) {
    items.push(`<strong>Most of the error is beyond any retraining.</strong> On average ` +
      `${Math.round(split.means.unexplained.point)}% of a week's error would have been removed neither by a better ` +
      `weather forecast nor by an up-to-date model.`);
  }
  const next = a.registered.find((t) => t.held == null);
  document.getElementById("conclusion-lead").innerHTML =
    `<strong>Was the retraining worth it?</strong> Against leaving the first model alone, yes in ` +
    `${gains.length} of ${cities.length} cities. But deciding when to retrain is not shown to be better than ` +
    `retraining every week, and for the forecast itself a plain average is usually the better choice.`;
  document.getElementById("conclusion-next").innerHTML = next
    ? `<strong>What comes next.</strong> ${next.question} That test is ` +
      `<a href="${REPO}/blob/master/${next.file}">registered</a> and not scored yet: its test weeks end in ` +
      `February 2027. It asks what is left for retraining once no season is new.`
    : ``;
  document.getElementById("findings-list").innerHTML = items.map((i) => `<li>${i}</li>`).join("");
}

function renderAnalysis(data) {
  const a = data.analysis, p = data.method?.params;
  const section = document.getElementById("methods");
  section.hidden = !a || !p;
  if (section.hidden) return;
  const el = (id) => document.getElementById(id);
  const pal = P();
  const lead = data.method.horizon_days;

  // The bars only line up while the exam and the step between runs are both a week.
  el("timeline-desc").textContent =
    `A run looks back from its own date, marked by the dark line. The challenger never trains on ` +
    `the week that examines it, and the week that scores the winner comes after both.`;
  const bar = (text, color, from, to, row) =>
    `<div class="tl-bar" style="--tl:${color};grid-column:${from}/${to};grid-row:${row}">${text}</div>`;
  const label = (text, row) => `<div class="tl-label" style="grid-column:1;grid-row:${row}">${text}</div>`;
  const narrow = window.matchMedia("(max-width: 760px)").matches;
  // On a phone the labels take a row of their own, so every bar shifts one column left.
  const c = narrow ? (n) => n - 1 : (n) => n;
  const r = narrow ? (n) => 2 * n - 1 : (n) => n;
  const head = (text, col, extra = "") =>
    `<div class="tl-head ${extra}" style="grid-column:${c(col)};grid-row:1">${text}</div>`;
  const row = (n, text, body, color, from, to) =>
    (narrow ? `<div class="tl-label" style="grid-row:${r(n) - 1} !important">${text}</div>` : label(text, n)) +
    bar(body, color, c(from), c(to), r(n));
  el("timeline").innerHTML =
    head("earlier months", 2) + head("week before last", 3) + head("last week", 4) +
    head("next week", 5, "tl-run") +
    row(2, "Check the model in service", days(p.monitor_days), pal.series[3], 3, 5) +
    row(3, "Train a challenger", `${days(p.challenger_train_days)}, a sliding window: older data is dropped`, pal.series[0], 2, 4) +
    row(4, "Examine both", days(p.holdout_days), pal.series[1], 4, 5) +
    row(5, "Serve, and be scored", "until the next run", pal.series[2], 5, 6);
  el("timeline-note").innerHTML =
    `The months are not to scale. The weather inputs are the forecast as it was issued ${days(lead)} before each ` +
    `hour, not the weather that turned out, so the weather forecast's own error is part of the result. The ` +
    `first model is trained once, before the replay starts, and kept as the comparison.`;

  const weekly = `trained every week on the same ${days(p.challenger_train_days)}`;
  specRows(el("arms-spec"), [
    ["The first model, never retrained", "Shows what retraining is worth. Each city's gain is measured against it."],
    ["A new model every week, no exam", `Scheduled retraining: ${weekly}, always promoted. Shows what the alarms and the exam add.`],
    ["A new model every week, with the exam", `The same, promoted only if it passes. Separates the exam from the alarms.`],
    ["A plain 30-day average", "For each hour of the day, the mean of the last 30 days. Shows whether the model is worth having."],
    ["Not tested", "Training on all past data (an expanding window), or on windows of other lengths. The results hold " +
      `for a ${p.challenger_train_days}-day sliding window only.`],
  ]);

  const iv = a.intervals;
  specRows(el("scoring-spec"), [
    ["Error", "RMSE, the typical size of an hourly miss in µg/m³. Large misses count for more."],
    ["Gain", "Percent less RMSE than the comparison in the same week. The figure quoted is the median week, so one " +
      "extreme week cannot carry it."],
    ["Days counted", "Only days a model was in service. The week that picked it is left out, since it was picked for " +
      "doing well there. The registered tests keep the 14-day windows they were registered with."],
    ["Uncertainty", "A 99% interval from a moving-block bootstrap, which resamples runs of neighbouring weeks together. " +
      `On made-up data with no effect, it still reported one ${iv.level_99.median_pct.toFixed(0)}% of the time in the ` +
      `median city and ${iv.level_99.max_pct.toFixed(0)}% in the worst. The 95% intervals of the registered tests did ` +
      `so ${iv.published.median_pct.toFixed(0)}% and ${iv.published.max_pct.toFixed(0)}% of the time.`],
    ["Reading it", "An interval that includes zero means no effect is shown. It does not mean there is none."],
  ]);

  el("registered-note").innerHTML =
    `For ${a.registered.length} tests, the question, the rule for reading the result and the predictions were committed ` +
    `before the test was run. <a href="#registered">How they came out</a> is with the results. Not everything here was ` +
    `tested that way: the six cities' gains, the comparison with a plain average, the season check, the simulated city ` +
    `and the exam's record were measured without predictions registered first, so they describe what happened and do not ` +
    `test a prediction.`;
  document.getElementById("registered").hidden = false;
  el("registered-table").innerHTML =
    `<thead><tr><th>Registered</th><th>Question</th><th class="num">Predictions that held</th><th>Answer</th></tr></thead><tbody>` +
    a.registered.map((t) =>
      `<tr><td style="white-space:nowrap"><a href="${REPO}/blob/master/${t.file}">${t.date}</a></td><td>${t.question}</td>` +
      `<td class="num">${t.held == null ? "—" : `${t.held} of ${t.of}`}</td><td>${t.answer}</td></tr>`).join("") + `</tbody>`;

  const few = a.data.filter((d) => d.weeks_served < 20);
  el("limits").innerHTML = [
    `<strong>Season or lasting change.</strong> No city is replayed for more than a year, so a model that slips ` +
      `because it has never seen winter looks the same as one the world has left behind. The <a href="#season">season ` +
      `check</a> covers only Delhi and Kraków among these six.`,
    `<strong>Small samples.</strong> ` + andList(few.map((d) => `${d.city} rests on ${d.weeks_served} weeks`)) +
      `. No interval tried is reliable on so few.`,
    `<strong>Six chosen cities.</strong> They were picked because they differ, and the loop's settings were chosen on ` +
      `them. They are not a sample of the world's cities.`,
    `<strong>An estimate as the target.</strong> A change in how CAMS works would look like a change in the air. ` +
      `Its global version was upgraded on 2026-05-12, inside these replays.`,
    `<strong>A small head start for new models.</strong> A challenger is scored from the day it is promoted, although ` +
      `a forecast ${days(lead)} ahead for that first week was due before then. Scoring it a week later lowers the gains by ` +
      `at most ${a.lag.largest.toFixed(1)} points and ` +
      (a.lag.reading_changed ? `changes the reading in ${a.lag.reading_changed} of the six cities.` : `changes no city's reading.`),
    `<strong>One kind of model.</strong> It is a small linear model, on purpose. Two cities were ` +
      `<a href="#ablation">repeated with a tree-based model</a>.`,
  ].map((t) => `<li>${t}</li>`).join("");
}

/* ---------- the loop against its own first model ---------- */

function renderGains(a) {
  const section = document.getElementById("gains");
  const cities = DATA.profiles.filter((p) => p.stats.retrain_acted_real != null);
  section.hidden = !cities.length;
  if (section.hidden) return;
  const rows = cities.map((p) => {
    const s = p.stats;
    return {
      city: p.label, group: "six", stats: s,
      gain: {
        value: s.retrain_acted, lo: s.retrain_acted_lo, hi: s.retrain_acted_hi, weeks: s.retrain_acted_windows,
        reading: !s.retrain_acted_real ? "not shown" : s.retrain_acted > 0 ? "better" : "worse",
      },
    };
  });
  const pal = P(), jobs = [];
  document.getElementById("gains-charts").innerHTML = "";
  const plot = forestPlot(pal, rows, "gain", "% less error than never retraining", (g) => `${g.weeks} weeks`);
  chartCard(jobs,
    "The loop against never retraining",
    "Each dot is how much less error the loop had in the median week, with its 99% interval. Right of zero, " +
    "retraining helped.",
    [
      { label: "interval clears zero", color: pal.series[0], kind: "dot" },
      { label: "covers zero", color: pal.muted, kind: "dot" },
    ],
    plot.traces, plot.lay, { container: "gains-charts", wide: true, guide: "gains" });

  const says = { better: "better", worse: "worse", "not shown": "no effect shown" };
  document.getElementById("gains-table").innerHTML =
    `<thead><tr><th>City</th><th class="num">Gain, median week</th><th class="num">99% interval</th><th>Reading</th>` +
    `<th class="num">Weeks compared</th><th class="num">Worth about</th><th class="num">Models trained</th>` +
    `<th class="num">Promoted</th></tr></thead><tbody>` +
    rows.map(({ city, gain, stats }) =>
      `<tr><td>${city}</td><td class="num">${pct(gain.value, 1)}</td>` +
      `<td class="num" style="white-space:nowrap">${pct(gain.lo, 1)} to ${pct(gain.hi, 1)}</td><td>${says[gain.reading]}</td>` +
      `<td class="num">${gain.weeks}</td><td class="num">${stats.retrain_effective_n.toFixed(1)}</td>` +
      `<td class="num">${stats.retrains}</td><td class="num">${stats.promotions}</td></tr>`).join("") + `</tbody>`;
  const few = rows.filter((r) => r.gain.weeks < 20);
  document.getElementById("gains-note").innerHTML =
    `<strong>Weeks compared</strong> are those in which a retrained model was serving, the only ones where retraining ` +
    `can differ from never retraining. <strong>Worth about</strong> is how many independent weeks they amount to, since ` +
    `neighbouring weeks resemble each other.` +
    (few.length ? ` ${andList(few.map((r) => r.city))} ${few.length > 1 ? "have" : "has"} fewer than 20 weeks, too few for ` +
      `the interval to be relied on.` : ``);
  plotAll(jobs);
}

/* ---------- a changed world, or an unseen season ---------- */

function renderSeason(a) {
  const section = document.getElementById("season");
  section.hidden = !a?.season?.by_city?.length;
  if (section.hidden) return;
  const s = a.season;
  document.getElementById("season-desc").textContent =
    `Typical error (RMSE, µg/m³). The unseen season is November to February, ${s.weeks.away} weeks; the returned one is ` +
    `May to mid-July 2026, ${s.weeks.returned} weeks. A gain above zero means the weekly retraining was better.`;
  const cells = (v) => `<td class="num">${v.old.toFixed(1)}</td><td class="num">${v.refit.toFixed(1)}</td>` +
    `<td class="num"><strong>${pct(v.gain, 0)}</strong></td>`;
  document.getElementById("season-table").innerHTML =
    `<thead><tr><th>City</th><th class="num">Unseen season: last year's model</th><th class="num">retrained weekly</th>` +
    `<th class="num">gain</th><th class="num">Season returned: last year's model</th><th class="num">retrained weekly</th>` +
    `<th class="num">gain</th></tr></thead><tbody>` +
    s.by_city.map((c) => `<tr><td>${c.city}</td>${cells(c.away)}${cells(c.returned)}</tr>`).join("") + `</tbody>`;
  const still = s.by_city.filter((c) => c.returned.gain > 2).map((c) => c.city);
  document.getElementById("season-note").innerHTML =
    `In the unseen season, weekly retraining had at least 5% less error in ${s.premise} of ${s.cities} cities. Once the ` +
    `season returned, it was no more than 2% ahead in ${s.season}` +
    (still.length ? `, the exceptions being ${andList(still)}` : ``) + `. So most of what retraining repairs here is a ` +
    `season the model had not seen. The two limits were written down before this check was run, but it is one returning ` +
    `season of ${s.weeks.returned} weeks, with no intervals, on cities already studied.`;
}

/* ---------- what the results mean together ---------- */

function renderDiscussion(data) {
  const a = data.analysis, cal = data.calendar, split = data.split;
  const section = document.getElementById("discussion");
  section.hidden = !a;
  if (section.hidden) return;
  const items = [
    `<strong>Retraining mostly fills in what the first model never saw.</strong> The first models had a few weeks of one ` +
      `season. In the check above, the old model was usable again in most cities once that season returned. A ` +
      `model trained on a full year might need far less retraining. That is not tested yet.`,
  ];
  if (cal && !cal.void && !cal.stale.length) {
    items.push(`<strong>Refitting brings the gain, not the choice of when.</strong> Retraining every week with ` +
      `no judgement was better than the loop in ${cal.verdicts.refit_vs_shipped.better} of ${cal.cities.length} cities and worse in ` +
      `${cal.verdicts.refit_vs_shipped.worse || "none"}. What the alarms and the exam save is training: ${a.fits.loop} models instead of ${a.fits.calendar} ` +
      `over the fifteen cities. Here that is worth only about ${Math.round(a.seconds.calendar - a.seconds.loop)} seconds of ` +
      `processor time, because the model is tiny. Where a fit takes hours, or each new model needs a review, the same ` +
      `saving could matter. The cost of running the loop itself was not measured.`);
  }
  if (split && !split.void && !split.stale.length) {
    items.push(`<strong>There is a ceiling on what any retraining can do.</strong> The largest part of the error comes from ` +
      `what the model is never told: recent pollution and emissions. A plain average sees recent pollution, which is ` +
      `the likely reason it wins so often.`);
  }
  items.push(`<strong>A weather alarm mostly announces the season.</strong> On the simulated city it fires with nothing ` +
    `changed, and in the real ones ${Math.min(...a.data.map((d) => d.outside))}% to ` +
    `${Math.max(...a.data.map((d) => d.outside))}% of the later hours were at temperatures the first model never saw.`);
  document.getElementById("discussion-list").innerHTML = items.map((i) => `<li>${i}</li>`).join("");
}

/* ---------- the loop against no model at all ---------- */

/* Cities down the side, one dot and interval each. Shared by the calendar test and the plain
 * average, so the two read alike. A dot's colour is the reading its analysis gave it. */
function forestPlot(pal, cities, key, xTitle, over) {
  const nSix = cities.filter((c) => c.group === "six").length;
  const rows = cities.filter((c) => c[key] && c[key].value != null);
  const trace = (list, color, name) => ({
    type: "scatter", mode: "markers", name, showlegend: false,
    x: list.map((c) => c[key].value), y: list.map((c) => c.city),
    marker: { color, size: 9, line: { color: pal.surface, width: 1.5 } },
    error_x: {
      type: "data", symmetric: false, color, thickness: 2, width: 0,
      array: list.map((c) => c[key].hi - c[key].value),
      arrayminus: list.map((c) => c[key].value - c[key].lo),
    },
    customdata: list.map((c) => [c[key].lo, c[key].hi, over(c[key])]),
    hovertemplate: "%{y}: %{x:+.1f}% [%{customdata[0]:+.1f}, %{customdata[1]:+.1f}]" +
      "<br>over %{customdata[2]}<extra></extra>",
  });
  const clear = rows.filter((c) => c[key].reading !== "not shown");
  const covers = rows.filter((c) => c[key].reading === "not shown");

  const lay = plotBase(pal, "", { hovermode: "closest", height: 22 * cities.length + 70 });
  lay.margin = { l: 96, r: 16, t: 8, b: 44 };
  lay.xaxis.title = { text: xTitle, font: { color: pal.muted, size: 11 } };
  lay.xaxis.showgrid = true;
  lay.xaxis.gridcolor = pal.grid;
  Object.assign(lay.yaxis, {
    type: "category", categoryorder: "array", categoryarray: cities.map((c) => c.city),
    autorange: "reversed", showgrid: false, nticks: 0,
    tickfont: { color: pal.ink2, size: 11 }, title: { text: "" },
  });
  lay.shapes.push({
    type: "line", xref: "x", x0: 0, x1: 0, yref: "paper", y0: 0, y1: 1,
    line: { color: pal.muted, width: 1 }, layer: "below",
  });
  // Where the six this page shows end and the nine it does not begin. Named
  // in the caption rather than on the canvas: on a phone a label here sits on
  // top of the first held-out city's interval.
  if (nSix < cities.length) lay.shapes.push({
    type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: nSix - 0.5, y1: nSix - 0.5,
    line: { color: pal.axis, width: 1, dash: "dot" }, layer: "below",
  });
  return {
    traces: [trace(covers, pal.muted, "covers zero"), trace(clear, pal.series[0], "clears zero")],
    lay,
  };
}

function renderRivals(a) {
  const section = document.getElementById("rivals");
  section.hidden = !a?.rivals?.length;
  if (section.hidden) return;
  document.getElementById("rivals-charts").innerHTML = "";
  const note = document.getElementById("rivals-note");
  if (a.stale.length) {
    note.innerHTML = `<strong>This comparison is out of date, so its chart is not being drawn.</strong> ` +
      `The loop has changed since it last ran (<code>scripts/correction.py</code>).`;
    return;
  }

  const pal = P(), jobs = [];
  const plot = forestPlot(pal, a.rivals, "loop_vs_profile", "% less error with the loop", (c) => `${c.weeks} weeks`);
  chartCard(jobs,
    "The loop against a plain 30-day average",
    "Each dot is how much less error the loop had than the average in the median week, with its 99% interval. " +
    "Left of zero, the average forecast better; below the dotted line are the nine cities not on this page.",
    [
      { label: "interval clears zero", color: pal.series[0], kind: "dot" },
      { label: "covers zero", color: pal.muted, kind: "dot" },
    ],
    plot.traces, plot.lay, { container: "rivals-charts", wide: true, guide: "rivals" });

  const named = (reading) => a.rivals.filter((c) => c.loop_vs_profile.reading === reading).map((c) => c.city);
  const worse = named("worse"), better = named("better");
  note.innerHTML =
    `In the median week the average was clearly better in ${worse.length || "none"} of ${a.rivals.length} cities` +
    (worse.length ? ` (${andList(worse)})` : ``) +
    `, and the loop in ${better.length || "none"}${better.length ? ` (${andList(better)})` : ``}. Counting every hour of ` +
    `the replay, the average had the lower error in ${a.profile_lower}. Week by week, the loop won ` +
    `${a.rival_weeks.won} of ${a.rival_weeks.compared}. The model is kept away from recent pollution on purpose: it ` +
    `would hide the slipping this project studies. For a forecast alone, start from the average.`;
  plotAll(jobs);
}

/* ---------- did the promotion gate work? ---------- */

/* The gate promotes on one seven-day exam. That margin is in-sample *for the
 * decision*, being the number the decision was made on, so it cannot say
 * whether the decision was right. The out-of-sample check is what the winner
 * went on to deliver against the model it displaced, scored on the windows it
 * served, which is a counterfactual the loop has no reason to compute
 * at the time and `retrospect.py` computes afterwards.
 *
 * Pooled across every city rather than drawn per city, because five points per
 * city cannot show a pattern and twenty-seven can, and because the pattern is a
 * property of the *rule* rather than of any one place. */
function renderGate() {
  const section = document.getElementById("gate");
  // Published in data.json rather than declared here: the Streamlit app draws
  // the same split, and one threshold kept by hand in two languages is how the
  // two UIs end up quietly telling different stories. The literal is the
  // fallback for a data.json built before the field existed.
  const GATE_LONG_WEEKS = DATA.method?.gate_long_weeks ?? 20;
  const rows = (DATA.profiles || []).flatMap((p) =>
    (p.retro?.gate || []).map((g) => ({ ...g, city: p.label })));
  section.hidden = rows.length < 4;
  if (section.hidden) return;

  const pal = P();
  const host = document.getElementById("gate-charts");
  host.innerHTML = "";
  const jobs = [];

  const long = rows.filter((r) => r.weeks >= GATE_LONG_WEEKS);
  const short = rows.filter((r) => r.weeks < GATE_LONG_WEEKS);
  const mean = (a, k) => (a.length ? a.reduce((s, r) => s + r[k], 0) / a.length : NaN);

  const pt = (list, name, color) => ({
    x: list.map((r) => r.exam * 100), y: list.map((r) => r.delivered * 100),
    text: list.map((r) => `${r.city} v${r.version} · served ${r.weeks}w`),
    name, mode: "markers", type: "scatter",
    marker: { color, size: 11, line: { color: pal.surface, width: 1.5 } },
    showlegend: false,
    hovertemplate: "%{text}<br>exam %{x:+.1f}% → delivered %{y:+.1f}%<extra></extra>",
  });

  const all = rows.map((r) => r.exam * 100).concat(rows.map((r) => r.delivered * 100));
  const lo = Math.min(...all, 0) - 4, hi = Math.max(...all) + 4;

  const lay = plotBase(pal, "what it went on to deliver (%)", { hovermode: "closest", height: 330 });
  lay.xaxis.title = { text: "margin on the seven-day exam (%)", font: { color: pal.muted, size: 11 } };
  lay.xaxis.showgrid = true;
  lay.xaxis.gridcolor = pal.grid;
  lay.margin.b = 46;
  // y = x is where a perfectly calibrated exam would put every point.
  lay.shapes.push({
    type: "line", xref: "x", yref: "y", x0: lo, y0: lo, x1: hi, y1: hi,
    line: { color: pal.muted, width: 1, dash: "dot" }, layer: "below",
  });
  // Below this line the promotion made things worse than leaving the old model.
  lay.shapes.push({
    type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 0, y1: 0,
    line: { color: pal.crit, width: 1 }, layer: "below",
  });
  lay.annotations.push({
    xref: "paper", x: 0, y: 0, yref: "y", text: "0 · no better than the model it replaced",
    showarrow: false, font: { color: pal.muted, size: 10 },
    xanchor: "left", yanchor: "bottom", xshift: 3, yshift: 2, bgcolor: pal.surface, borderpad: 1,
  });

  chartCard(jobs,
    "What the exam promised against what it delivered",
    `One point per promotion, from every city: the margin it won its exam by, against what it ` +
    `then delivered on the days it served. On the dotted diagonal the promise was kept.`,
    [
      { label: `served under ${GATE_LONG_WEEKS} weeks`, color: pal.series[2], kind: "dot" },
      { label: `served ${GATE_LONG_WEEKS}+ weeks`, color: pal.crit, kind: "dot" },
      { label: "perfect calibration", color: pal.muted, kind: "dash" },
    ],
    [pt(short, "short", pal.series[2]), pt(long, "long", pal.crit)],
    lay, { container: "gate-charts", wide: true, guide: "gate" });

  // Counted from the points the chart draws, so the sentence cannot outlive a
  // replay that changes them. It did once: "not one of them left its city worse
  // off" stayed on the page until a re-run produced two that had.
  const harmed = (group) => group.filter((r) => r.delivered < 0).length;
  let note =
    `Across ${short.length} promotions that served under ${GATE_LONG_WEEKS} weeks the exam ` +
    `promised ${pct(mean(short, "exam") * 100, 1)} and the winners delivered ` +
    `${pct(mean(short, "delivered") * 100, 1)}, about ` +
    `${Math.round(100 * mean(short, "delivered") / mean(short, "exam"))}% of it; ${harmed(short)} did worse than the ` +
    `model they replaced.`;
  if (long.length) {
    note +=
      ` The ${long.length} that served ${GATE_LONG_WEEKS} weeks or more were promised ` +
      `${pct(mean(long, "exam") * 100, 1)} and delivered ${pct(mean(long, "delivered") * 100, 1)}, ` +
      `${harmed(long) === long.length ? "all" : harmed(long)} worse than the model they replaced: too few to generalise from.`;
  }
  document.getElementById("gate-note").innerHTML = note;

  plotAll(jobs);
}

/* ---------- the loop against retraining on a calendar ---------- */

/* Two forest plots rather than one figure with two panels: each is a city list
 * with its own scale (the refit comparison runs from −18% to +14%, the exam one
 * from −4% to +6%), and as two cards the grid stacks them on a phone instead of
 * squeezing both into one row.
 *
 * Each city's reading ("better", "worse", "not shown") is the script's, under
 * the rule registered before the run, so a dot is coloured by that and not by
 * re-deciding here whether its interval clears zero. */
const andList = (xs) => (xs.length < 2 ? xs.join("")
  : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);

function renderCalendar(cal) {
  const section = document.getElementById("calendar");
  section.hidden = !cal?.cities?.length;
  if (section.hidden) return;

  const host = document.getElementById("calendar-charts");
  const noteEl = document.getElementById("calendar-note");
  host.innerHTML = "";

  // A committed snapshot, checked like the ablation: where the loop it replayed
  // is no longer the loop this page measures, draw nothing and say so.
  if (cal.stale?.length || cal.void) {
    noteEl.innerHTML = cal.void
      ? `<strong>This test is void, so its charts are not being drawn.</strong> A control failed ` +
        `when it ran (<code>outputs/calendar/scores.json</code>).`
      : `<strong>This test is out of date, so its charts are not being drawn.</strong> ` +
        cal.stale.map((s) => `The ${s.city} replay reports ${pct(s.snapshot, 1)} where the rest ` +
          `of this page now measures ${pct(s.published, 1)}`).join("; ") +
        `. The loop has changed since it last ran (<code>scripts/calendar_baseline.py</code>).`;
    return;
  }

  const pal = P();
  const jobs = [];
  const cities = cal.cities;
  const shown = pal.series[0];

  const forest = (key, xTitle) =>
    forestPlot(pal, cities, key, xTitle, (c) => `the ${c.differing} weeks the forecasts differ`);

  const chips = [
    { label: "interval clears zero", color: shown, kind: "dot" },
    { label: "covers zero", color: pal.muted, kind: "dot" },
  ];
  const refitPlot = forest("refit_vs_shipped", "% less error than the loop");
  chartCard(jobs,
    "A new model every week, shipped without an exam",
    "Each dot is how much less forecast error the weekly refit had than the loop in a typical " +
    "week, with its 95% interval. Right of zero, the refit forecast better; below the dotted " +
    "line are the nine cities not on this page.",
    chips, refitPlot.traces, refitPlot.lay,
    { container: "calendar-charts", guide: "calendar_refit" });
  const examPlot = forest("exam_vs_refit", "% less error with the exam");
  chartCard(jobs,
    "The same weekly models, with and without the exam",
    "Each dot compares the weekly arm that sits the exam with the one that ships every model. " +
    "Left of zero, the exam made the forecasts worse; below the dotted line are the nine cities " +
    "not on this page.",
    chips, examPlot.traces, examPlot.lay,
    { container: "calendar-charts", guide: "calendar_exam" });

  // Stated from the data, so the prose cannot outlive the result it describes.
  const named = (key, reading) => cities.filter((c) => c[key]?.reading === reading);
  const refit = cal.verdicts.refit_vs_shipped, exam = cal.verdicts.exam_vs_refit;
  const refitBetter = named("refit_vs_shipped", "better");
  const examWorse = named("exam_vs_refit", "worse");
  const span = (xs) => {
    const lo = Math.min(...xs), hi = Math.max(...xs);
    return lo === hi ? `${lo}` : `${lo} to ${hi}`;
  };
  const sizes = examWorse.map((c) => Math.abs(c.exam_vs_refit.value));
  const allNine = refitBetter.length && refitBetter.every((c) => c.group !== "six");
  const none = (n) => (n === 0 ? "none" : `${n}`);
  // The same comparisons over every week, ties included. Reported beside the
  // registered counts rather than instead of them, as the registration says.
  const allWeeks = [
    ...refitBetter.map((c) => c.refit_vs_shipped.all_weeks),
    ...examWorse.map((c) => c.exam_vs_refit.all_weeks),
  ].filter(Boolean);
  const stillClear = allWeeks.filter((a) => a.lo > 0 || a.hi < 0).length;
  const range = (xs) => {
    const sorted = xs.map((a) => a.value).sort((a, b) => Math.abs(a) - Math.abs(b));
    const lo = sorted[0], hi = sorted[sorted.length - 1];
    return pct(lo, 1) === pct(hi, 1) ? pct(lo, 1)
      : `${pct(lo, 1).replace("%", "")} to ${pct(hi, 1)}`;
  };
  const refitAll = refitBetter.map((c) => c.refit_vs_shipped.all_weeks).filter(Boolean);
  const examAll = examWorse.map((c) => c.exam_vs_refit.all_weeks).filter(Boolean);

  let note =
    `A new model every week with no exam forecast better than the loop in ${refit.better} of ` +
    `${cities.length} cities` +
    (refitBetter.length ? ` (${andList(refitBetter.map((c) => c.city))})` : ``) +
    (allNine ? `, all among the nine,` : ``) +
    ` and worse in ${none(refit.worse)}. With the exam, the weekly models did worse in ` +
    `${none(exam.worse)}` +
    (examWorse.length
      ? ` (${andList(examWorse.map((c) => c.city))}, by ` +
        `${Math.min(...sizes).toFixed(1)} to ${Math.max(...sizes).toFixed(1)}%)`
      : ``) +
    ` and better in ${none(exam.better)}. ` +
    (allWeeks.length
      ? `Both counts use only the weeks the two forecasts differ. Over every week, including ` +
        `those where both served the same model, ` +
        [refitAll.length ? `the gains shrink to ${range(refitAll)}` : ``,
          examAll.length ? `the losses to ${range(examAll)}` : ``].filter(Boolean).join(", ") +
        (stillClear ? `, and ${stillClear} still clear zero. ` : `, and none clears zero. `)
      : ``) +
    `The loop trains ` +
    `${span(cities.map((c) => c.trained.shipped))} models per city, the weekly calendar ` +
    `${span(cities.map((c) => c.trained.weekly_refit))}. `;
  note += refit.verdict === "worse"
    ? `Here the loop's alarms and exam beat retraining on a calendar.`
    : `So whatever retraining is worth here, the alarms and the exam are not shown to add to ` +
      `it. What they save is training` +
      (DATA.analysis
        ? `: ${DATA.analysis.fits.loop} models in place of ${DATA.analysis.fits.calendar}, which is about ` +
          `${Math.round(DATA.analysis.seconds.calendar - DATA.analysis.seconds.loop)} seconds of processor time.`
        : `.`);
  noteEl.innerHTML = note;

  plotAll(jobs);
}

/* ---------- why a forecast was wrong ---------- */

// The three parts of a week's error, in the registered order, each on its own
// categorical slot so a part is the same colour on every chart that shows it.
const SPLIT_PARTS = ["weather", "relation", "unexplained"];
const SPLIT_LABEL = { weather: "weather forecast", relation: "relation moving", unexplained: "neither" };
const splitColors = (pal) => ({ weather: pal.series[0], relation: pal.series[1], unexplained: pal.series[2] });
// A void run or a stale snapshot draws nothing, on the city charts as below.
const splitUsable = (s) => Boolean(s?.cities?.length && !s.void && !s.stale?.length);

function renderSplit(s) {
  const section = document.getElementById("split");
  section.hidden = !s?.cities?.length;
  if (section.hidden) return;

  const host = document.getElementById("split-charts");
  const noteEl = document.getElementById("split-note");
  host.innerHTML = "";
  if (!splitUsable(s)) {
    noteEl.innerHTML = s.void
      ? `<strong>This analysis is void, so its charts are not being drawn.</strong> A control ` +
        `failed when it ran (<code>outputs/split/scores.json</code>).`
      : `<strong>This analysis is out of date, so its charts are not being drawn.</strong> ` +
        s.stale.map((x) => `The ${x.city} replay reports ${pct(x.snapshot, 1)} where the rest ` +
          `of this page now measures ${pct(x.published, 1)}`).join("; ") +
        `. The loop has changed since it last ran (<code>scripts/split_error.py</code>).`;
    return;
  }

  const pal = P();
  const sc = splitColors(pal);
  const jobs = [];
  const cities = s.cities;
  const nSix = cities.filter((c) => c.group === "six").length;
  const fmt = (v) => `${v < 0 ? "−" : ""}${Math.abs(v).toFixed(0)}%`;

  // 1. Each city's error in three parts, as shares that add up to all of it.
  let lay = plotBase(pal, "", { hovermode: "closest", height: 22 * cities.length + 70 });
  lay.barmode = "relative";
  lay.bargap = 0.3;
  lay.margin = { l: 96, r: 16, t: 8, b: 44 };
  lay.xaxis.title = { text: "% of the city's squared error", font: { color: pal.muted, size: 11 } };
  lay.xaxis.showgrid = true;
  lay.xaxis.gridcolor = pal.grid;
  lay.xaxis.ticksuffix = "%";
  Object.assign(lay.yaxis, {
    type: "category", categoryorder: "array", categoryarray: cities.map((c) => c.city),
    autorange: "reversed", showgrid: false, nticks: 0,
    tickfont: { color: pal.ink2, size: 11 }, title: { text: "" },
  });
  // Where the six this page shows end and the nine it does not begin, named in
  // the caption rather than on the canvas, as on the calendar charts.
  lay.shapes.push({
    type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: nSix - 0.5, y1: nSix - 0.5,
    line: { color: pal.axis, width: 1, dash: "dot" }, layer: "below",
  });
  const shareTraces = SPLIT_PARTS.map((part) => ({
    type: "bar", orientation: "h", name: SPLIT_LABEL[part],
    y: cities.map((c) => c.city), x: cities.map((c) => c[part].value),
    marker: { color: sc[part], line: { color: pal.surface, width: 1.5 } },
    customdata: cities.map((c) => [c[part].lo, c[part].hi]),
    hovertemplate: "%{y}, " + SPLIT_LABEL[part] + ": %{x:.0f}% [%{customdata[0]:.0f}, " +
      "%{customdata[1]:.0f}]<extra></extra>",
  }));
  const chips = SPLIT_PARTS.map((part) => ({ label: SPLIT_LABEL[part], color: sc[part] }));
  chartCard(jobs,
    "Where each city's error comes from",
    "Each bar is one city's forecast error over its replay, split into the three parts. Below " +
    "the dotted line are the nine cities not on this page.",
    chips, shareTraces, lay, { container: "split-charts", guide: "split_cities" });

  // 2. The check that the split measures what retraining fixes: its relation
  // part against what retraining was worth, city by city.
  lay = plotBase(pal, "% less error than never retraining", { hovermode: "closest", height: 22 * cities.length + 70 });
  lay.margin = { l: 56, r: 16, t: 8, b: 44 };
  lay.xaxis.title = { text: "relation moving, % of the city's squared error", font: { color: pal.muted, size: 11 } };
  lay.xaxis.ticksuffix = "%";
  lay.xaxis.showgrid = true;
  lay.xaxis.gridcolor = pal.grid;
  lay.yaxis.ticksuffix = "%";
  lay.shapes.push({
    type: "line", xref: "paper", x0: 0, x1: 1, yref: "y", y0: 0, y1: 0,
    line: { color: pal.muted, width: 1 }, layer: "below",
  });
  // Named on the canvas only where the dot stands apart; the rest on hover.
  const named = cities.filter((c) => Math.abs(c.premium) >= 20 || c.relation.value >= 50);
  const xMax = Math.max(...cities.map((c) => c.relation.value));
  // A label leans away from a named neighbour at about its height, and in from
  // the right edge, so two names never print over each other on a phone.
  const side = (c) => {
    if (c.relation.value > 0.8 * xMax) return "top left";
    const near = named.find((o) => o !== c && Math.abs(o.premium - c.premium) < 4 &&
      Math.abs(o.relation.value - c.relation.value) < 10);
    if (!near) return "top center";
    return near.relation.value > c.relation.value ? "top left" : "top right";
  };
  const dot = (list, filled, name) => ({
    type: "scatter", mode: "markers+text", name,
    x: list.map((c) => c.relation.value), y: list.map((c) => c.premium),
    text: list.map((c) => (named.includes(c) ? c.city : "")),
    textposition: list.map(side), textfont: { color: pal.ink2, size: 10.5 },
    marker: {
      size: 10, color: filled ? sc.relation : pal.surface,
      line: { color: sc.relation, width: filled ? 1.5 : 2 },
    },
    customdata: list.map((c) => c.city),
    hovertemplate: "%{customdata}: %{x:.0f}% of the error, retraining worth %{y:+.1f}%<extra></extra>",
  });
  const six = cities.filter((c) => c.group === "six");
  const nine = cities.filter((c) => c.group !== "six");
  chartCard(jobs,
    "Where the relation moves more, retraining paid more",
    "Each dot is a city: its relation part against what retraining was worth there. Filled dots " +
    "are the six on this page, hollow ones the nine it does not show.",
    [
      { label: "the six on this page", color: sc.relation, kind: "dot" },
      { label: "the nine held-out cities", color: sc.relation, kind: "ring" },
    ],
    [dot(nine, false, "the nine"), dot(six, true, "the six")], lay,
    { container: "split-charts", guide: "split_premium" });

  // Stated from the data, so the prose cannot outlive the result it describes.
  const v = s.verdicts;
  const weatherSmallest = cities.filter((c) =>
    c.weather.value < c.relation.value && c.weather.value < c.unexplained.value).length;
  const m = s.means;
  noteEl.innerHTML =
    `In ${v.unexplained_largest.count} of ${cities.length} cities the largest part is what ` +
    `neither fix removes, a mean ${fmt(m.unexplained.point)} of the error: the model sees six ` +
    `weather inputs and the hour, never the recent air or the emissions. The weather forecast is ` +
    `the smallest part in ${weatherSmallest}, a mean ${fmt(m.weather.point)}, against ` +
    `${fmt(m.relation.point)} for the relation moving. That part is measured with a refit that ` +
    `has seen the week, so it is a ceiling: a refit on the 180 days before each week recovers a ` +
    `median ${fmt(s.reach_median)} of it. The relation part ranks the cities as retraining's ` +
    `gain does (rank correlation ${v.ranks_premium.rho.toFixed(2)}, ` +
    `p = ${v.ranks_premium.p.toFixed(3)}). Of the weeks the loop retrained, ` +
    `${fmt(v.retrains_not_relation.share)} were mostly the relation moving, against ` +
    `${fmt(s.other_weeks_relation)} of the weeks it did not. With the calendar test above, ` +
    `retraining here looks limited less by when the alarm fires than by what a refit on past ` +
    `data can learn.`;

  plotAll(jobs);
}

/* ---------- controlled experiment ---------- */

/* Both detectors are plotted against both knobs, indexed to their reading at
 * knob zero. Indexing rather than a second y-axis: PSI and an error ratio have
 * no common unit, and a dual axis would let the two curves be scaled into any
 * story at all. Sharing one axis means the flat line is honestly flat.
 *
 * Colour follows the detector, not the chart, so the same series is the same
 * colour in both panels. */
function renderControl(sweep) {
  const section = document.getElementById("control");
  section.hidden = !sweep;
  if (!sweep) return;

  const pal = P();
  const host = document.getElementById("control-charts");
  host.innerHTML = "";
  const jobs = [];

  const KNOBS = [
    {
      key: "feature_shift",
      guide: "control_covariate",
      title: "Changing the weather",
      desc: "The weather is pushed away from the training weather. How weather turns into " +
        "pollution is left alone.",
    },
    {
      key: "drift_strength",
      guide: "control_concept",
      title: "Changing how weather becomes pollution",
      desc: "How weather turns into pollution is changed. The weather itself is left alone.",
    },
  ];

  const chips = [
    { label: "weather alarm's index (PSI)", color: pal.series[0], kind: "line" },
    { label: "error alarm's ratio", color: pal.series[1], kind: "line" },
  ];
  // The bars are the lowest and highest simulated year, not an interval.
  const curve = (s, key, name, color) => ({
    ...lineT(s.level, s[key], name, color, null, { mode: "lines+markers", hover: "%{y:.2f}×" }),
    error_y: {
      type: "data", symmetric: false, color, thickness: 1.4, width: 4,
      array: s[key].map((v, i) => s[`${key}_hi`][i] - v),
      arrayminus: s[key].map((v, i) => v - s[`${key}_lo`][i]),
    },
  });

  for (const knob of KNOBS) {
    const s = sweep[knob.key];
    if (!s) continue;
    const lay = plotBase(pal, "reading, × of dial at zero");
    lay.xaxis.title = { text: "dial setting", font: { color: pal.muted, size: 11 } };
    lay.margin.b = 44;
    thresholdLine(lay, pal, 1, "1.0 · unchanged");
    chartCard(jobs, knob.title, knob.desc, chips,
      [
        curve(s, "psi_rel", "weather alarm's index", pal.series[0]),
        curve(s, "perf_rel", "error alarm's ratio", pal.series[1]),
      ],
      lay, { container: "control-charts", guide: knob.guide });
  }

  // Stated from the data rather than written down, so the claim cannot outlive
  // the result it describes.
  const fs = sweep.feature_shift, ds = sweep.drift_strength;
  const last = (a) => a[a.length - 1];
  if (fs && ds) {
    const n = fs.years, count = (share) => (share === 1 ? "all" : share === 0 ? "none" : `${Math.round(share * n)}`);
    const surest = ds.level.find((_, i) => i > 0 && ds.ratio_fires[i] === 1);
    const skillEver = Math.max(...fs.skill_fires, ...ds.skill_fires);
    const p = DATA.method?.params ?? {};
    document.getElementById("control-note").innerHTML =
      `Medians of ${n} simulated years; the bars run from the lowest year to the highest. ` +
      `<strong>The error alarm works as meant.</strong> Changing the weather moves it ` +
      `${last(fs.perf_rel).toFixed(2)}×, and it fires in ${count(Math.max(...fs.ratio_fires))} of the years. ` +
      `Changing how weather becomes pollution moves it ${last(ds.perf_rel).toFixed(1)}×` +
      (surest == null ? `. ` : `, and it fires in every year from a dial setting of ${surest}. `) +
      `<strong>The weather alarm cannot tell a change from a season.</strong> It ignores the second dial, as it ` +
      `should, but with both dials at zero its index is already ${fs.max_psi[0].toFixed(1)}, against an alarm level of ` +
      `${p.psi_threshold}, and it fires in ${count(fs.psi_fires[0])} of the years. The training months were spring and ` +
      `the window is in October. ` +
      (skillEver === 0
        ? `The second retrain alarm, against a plain daily profile, never fires here, so this says nothing about it. `
        : ``) +
      `One thing flatters the error alarm: pollution in this city follows the weather in a straight line, just as ` +
      `the model assumes. In a real city, unfamiliar weather can raise the error with no change in how it ` +
      `becomes pollution.`;
  }

  plotAll(jobs);
}

/* ---------- method section ---------- */

/* Rendered from data.json rather than written into the HTML, because
 * build_site.py introspects these values out of the running code. Retyping them
 * here would let the page describe a model the loop stopped being. */
/* ---------- is the finding about the world, or about a linear model? ---------- */

/* The one section on this page that can take the headline away, so it publishes
 * the validity checks beside the result rather than only the result.
 *
 * The experiment compares model *classes* only if the tuned tree is genuinely
 * the better model over the replay. Where it is not, both arms are misspecified
 * and the premium difference between them says nothing about linearity. An
 * earlier version of this experiment failed exactly there, read the failure as
 * evidence for the conclusion it was meant to threaten, and published a
 * downgraded confound on the strength of a test that never ran. Drawing the
 * check, and its margin, is how a reader can catch that happening again. */
function renderAblation(ablation) {
  const section = document.getElementById("ablation");
  section.hidden = !ablation?.cities?.length;
  if (section.hidden) return;

  const pal = P();
  const host = document.getElementById("ablation-charts");
  host.innerHTML = "";
  const jobs = [];
  const cities = ablation.cities;

  // This replay is expensive and does not change week to week, so it is read
  // from a committed snapshot rather than re-run on every build. A snapshot goes
  // stale silently, so the build re-derives the untouched arm's premium and
  // compares it against what it measured for the same city on this run. Where
  // they disagree, show the disagreement and draw nothing: a stale panel sitting
  // beside fresh ones is worse than an absent one.
  const stale = cities.filter((c) => c.reproduces_published && !c.reproduces_published.passed);
  if (stale.length) {
    document.getElementById("ablation-note").innerHTML =
      `<strong>This experiment is out of date, so its charts are not being drawn.</strong> ` +
      stale.map((c) =>
        `The ${c.city} replay reports ${pct(c.reproduces_published.arm, 1)} where the rest of this ` +
        `page now measures ${pct(c.reproduces_published.published, 1)}`).join("; ") +
      `. The loop has changed since the ablation last ran, so it needs re-running ` +
      `(<code>scripts/ablate_model.py</code>).`;
    return;
  }

  const ARMS = ["ridge", "ridge_tuned", "gbm_tuned"];
  const colors = [pal.series[3], pal.series[0], pal.series[1]];
  const armOf = (c, kind) => c.arms.find((a) => a.kind === kind);
  const label = (kind) => armOf(cities[0], kind)?.label ?? kind;

  const lay = plotBase(pal, "% better than never retraining", { hovermode: "closest", height: 340 });
  lay.barmode = "group";
  lay.margin.b = 54;
  thresholdLine(lay, pal, 0, "0 · retraining bought nothing");

  const traces = ARMS.map((kind, i) => {
    const arms = cities.map((c) => armOf(c, kind));
    return {
      type: "bar", name: label(kind),
      x: cities.map((c) => c.city), y: arms.map((a) => (a ? a.premium : null)),
      marker: { color: colors[i] }, showlegend: false,
      // The intervals are the point of the chart, not decoration on it. Los
      // Angeles's harm survives two of the three arms and dies in the third,
      // and without the bars all three are just columns of different heights.
      error_y: {
        type: "data", symmetric: false,
        array: arms.map((a) => (a ? a.hi - a.premium : 0)),
        arrayminus: arms.map((a) => (a ? a.premium - a.lo : 0)),
        color: pal.ink, thickness: 1.4, width: 5,
      },
      customdata: arms.map((a) => (a ? [a.lo, a.hi, a.cv_rmse] : [null, null, null])),
      hovertemplate:
        `%{x}: %{y:+.1f}% [%{customdata[0]:+.1f}, %{customdata[1]:+.1f}]` +
        `<br>CV error %{customdata[2]:.2f} µg/m³<extra>${label(kind)}</extra>`,
    };
  });

  // The paired figure belongs on the chart rather than in the note, because the
  // chart is what invites the unpaired reading: three bars at different heights
  // are three medians, and differencing two medians is the mistake this project
  // spends a whole column of its city table warning about.
  chartCard(jobs,
    "The same city, replayed under three models",
    "What retraining was worth in two cities, under the model that ships and under two tuned " +
    "once on the same protocol. Whiskers are 95% intervals.",
    ARMS.map((kind, i) => ({ label: label(kind), color: colors[i], kind: "dot" })),
    traces, lay, { container: "ablation-charts", wide: true, guide: "ablation" });

  // Stated from the data, so the prose cannot outlive the numbers it describes.
  //
  // "+9.7% [+8.0, +26.0]" rather than repeating the % on each bound, matching
  // how the README and docs/evaluation.md print the same figures. A reader
  // comparing the two should not have to notice a formatting difference.
  const iv = (lo, hi) => `[${pct(lo, 1).replace("%", "")}, ${pct(hi, 1).replace("%", "")}]`;
  const delhi = cities.find((c) => c.city === "Delhi") || cities[0];
  const la = cities.find((c) => c.city === "Los Angeles");
  const shipped = armOf(delhi, "ridge"), tree = armOf(delhi, "gbm_tuned");
  const paired = delhi.paired;

  let note =
    `${delhi.city}: ${pct(shipped.premium, 1)} with the model that ships, ` +
    `${pct(tree.premium, 1)} ${iv(tree.lo, tree.hi)} with a tree tuned the same way, ` +
    (tree.real ? `still clear of zero.` : `which no longer clears zero.`) +
    (paired
      ? ` Over the ${paired.weeks} weeks both retrained, the tree gives up ` +
        `${paired.points.toFixed(1)} points [${paired.lo.toFixed(1)}, ${paired.hi.toFixed(1)}].`
      : ``);

  if (la) {
    const laShipped = armOf(la, "ridge"), laTree = armOf(la, "gbm_tuned");
    note += !laShipped.real && !laTree.real
      ? ` ${la.city} shows nothing measurable under either: ` +
        `${pct(laShipped.premium, 1)} ${iv(laShipped.lo, laShipped.hi)} and ` +
        `${pct(laTree.premium, 1)} ${iv(laTree.lo, laTree.hi)}.`
      : ` ${la.city} reads ${pct(laShipped.premium, 1)} ${iv(laShipped.lo, laShipped.hi)} under ` +
        `the model that ships and ${pct(laTree.premium, 1)} ${iv(laTree.lo, laTree.hi)} under the tree.`;
  }

  // The check, with its margin. A verdict without its margin is how "the check
  // passed" survives being true by 0.02 µg/m³.
  const checked = cities.filter((c) => c.tree_is_better);
  const failed = checked.filter((c) => !c.tree_is_better.passed);
  if (failed.length) {
    note +=
      ` <strong>Read none of that yet.</strong> The comparison is about model classes only where ` +
      `the tuned tree is really the better model, and in ${failed.map((c) => c.city).join(" and ")} ` +
      `it is not — so those arms are two misspecified models and say nothing about linearity.`;
  } else if (checked.length) {
    note +=
      ` The tree is the better model in each, by ` +
      `${checked.map((c) => `${c.tree_is_better.margin.toFixed(2)} µg/m³ in ${c.city}`).join(" and ")}.`;
  }

  note += ` This test scored each run on its last ${days(DATA.method.params.monitor_days)}, so its figures for the ` +
    `loop differ a little from the ones above.`;
  document.getElementById("ablation-note").innerHTML = note;
  plotAll(jobs);
}

function specRows(el, rows) {
  el.innerHTML = rows
    .map(([k, v, gloss]) =>
      `<dt>${k}</dt><dd>${v}${gloss ? ` <span class="gloss">${gloss}</span>` : ""}</dd>`)
    .join("");
}

function renderMethod(m) {
  if (!m) return;
  const p = m.params;
  const pct = (f) => `${Math.round(f * 100)}%`;
  const code = (s) => `<code>${s}</code>`;

  document.getElementById("appendix").hidden = false;

  const steps = [
    ["Check the model in service", `Score its forecasts for the last ${days(p.monitor_days)} against the PM2.5 estimated for those days.`],
    ["Look for drift, two ways", "Whether the weather still looks like what the model learned from, and whether the model's error is rising. Only the second can order a retrain."],
    ["Train a challenger", `If the error is ${p.perf_drift_threshold}× what it was at training` +
      (p.skill_floor == null ? "" : `, or the model has fallen ${pct(-p.skill_floor)} behind a plain daily profile of recent air`) +
      `, train a new model on ${days(p.challenger_train_days)} of recent data.`],
    ["Examine it", `Score both models on the last ${days(p.holdout_days)}, which neither was trained on. The challenger must win by ${pct(p.promotion_margin)} or it is discarded.`],
  ];
  document.getElementById("steps").innerHTML = steps
    .map(([title, desc], i) =>
      `<li class="step"><div class="step-n">Step ${i + 1}</div>` +
      `<div class="step-t">${title}</div><div class="step-d">${desc}</div></li>`)
    .join("");

  specRows(document.getElementById("model-spec"), [
    ["estimator", code(m.alpha_tuned ? m.estimator : `${m.estimator}(alpha=${m.alpha})`),
      m.alpha_tuned ? "the Ridge penalty is chosen again at every fit, by cross-validation that keeps time in order" : ""],
    ["features", m.features.map(code).join(" ")],
    ["target", code(m.target), "µg/m³"],
    ["horizon",
      m.horizon_days == null ? "mixed across cities"
        : m.horizon_days > 0 ? `${days(m.horizon_days)} ahead`
        : "none, a same-hour estimate",
      m.horizon_days > 0
        ? "the features are the weather forecast for the target hour as it was issued that far ahead, so the forecast's own error is carried into the prediction"
        : "this hour's weather maps to this hour's pollution, so it is not a forecast"],
    ["training", `chronological ${pct(1 - m.val_fraction)}/${pct(m.val_fraction)} tail split`,
      "then refit on the full window"],
    ["baseline", "RMSE on the held-out tail", "never a random split, so it is measured the same way production will be"],
  ]);

  document.getElementById("param-desc").textContent = m.params_uniform
    ? "Every threshold the loop decides with, identical for every city."
    : "Every threshold the loop decides with. These are the values for the first source shown; they are " +
      "not currently identical across cities.";

  const b = m.psi_bands;
  specRows(document.getElementById("param-spec"), [
    ["monitor window", code(days(p.monitor_days)), "what the champion is scored on"],
    ["challenger training", code(days(p.challenger_train_days)), "recent history a challenger learns from"],
    ["holdout", code(days(p.holdout_days)), "judged on this, excluded from both"],
    ["retrain trigger", code(`error ÷ baseline > ${p.perf_drift_threshold}`), `${pct(p.perf_drift_threshold - 1)} worse`],
    ...(p.skill_floor == null ? [] : [["second retrain trigger", code(`skill < ${p.skill_floor}`),
      `${pct(-p.skill_floor)} behind a daily profile, which no promotion can reset`]]),
    ["PSI significant", code(`> ${p.psi_threshold}`), `stable below ${b.stable}, moderate ${b.stable} to ${b.significant}`],
    ["promotion margin", code(`> ${pct(p.promotion_margin)}`), "or the challenger is rejected"],
  ]);
}

/* The unattended loop, as a count of cycles and the dates they cover.
 *
 * Kept out of the city selector, where a few months of cycles would invite a
 * comparison with a 48-week replay: this is a mode, not a place. Every count in
 * the sentence comes from the tracking store, so it stays true as cycles
 * accrue. The store cannot say what started a cycle (one run by hand and one
 * run by the weekly Action leave identical records), so the page points at the
 * Action's own run history for that instead of guessing. */
function scheduleOutcome(s) {
  if (!s.retrains) {
    return "The error alarm has not asked for a replacement yet, so the first model is still serving.";
  }
  const asked = `The error alarm has asked for a replacement ${s.retrains} ` +
    `${s.retrains === 1 ? "time" : "times"}`;
  if (!s.promotions) {
    return `${asked}, and no rival has passed its exam, so the first model is still serving.`;
  }
  const passed = s.promotions === 1 ? "one rival passed its exam" : `${s.promotions} rivals passed their exams`;
  return `${asked}, and ${passed}, so the model serving now is version ${s.champion_version}.`;
}

/* The heartbeat: how long since a cycle was last logged, counted against the
 * reader's clock rather than the build's. A page that stopped being rebuilt
 * then shows the gap growing instead of a reassuring number frozen at build
 * time. The limit is the one the weekly job fails on, published by the build. */
function scheduleHeartbeat(s, now = Date.now()) {
  const logged = Date.parse(s.logged_at_utc);
  if (Number.isNaN(logged) || !s.max_silence_days) return `The last cycle was logged on ${s.logged_at}.`;
  // Calendar days in UTC, as heartbeat.py counts them, so the number agrees
  // with the date printed beside it and the page and the job call the same
  // day stale.
  const DAY = 86400000;
  const days = Math.max(0, Math.floor(now / DAY) - Math.floor(logged / DAY));
  const ago = days === 0 ? "today" : days === 1 ? "yesterday" : `${days} days ago`;
  const limit = `A weekly job should never go more than ${s.max_silence_days} days without one`;
  if (days <= s.max_silence_days) {
    return `The last cycle was logged ${ago}, on ${s.logged_at}. ${limit}.`;
  }
  return `<strong>The last cycle was logged ${ago}, on ${s.logged_at}.</strong> ${limit}, ` +
    `so either the job has stopped running or this page has not been rebuilt since it last ran.`;
}

function renderSchedule(s) {
  const card = document.getElementById("schedule-card");
  card.hidden = !s;
  if (!s) return;
  const plural = s.cycles === 1 ? "cycle has" : "cycles have";
  // Switched off, the silence is the decision: say when, and age nothing.
  const lead = s.switched_off
    ? `The same code ran one cycle every Monday on live Kraków data, committing its records to ` +
      `the repository, until the job was switched off on ${s.switched_off}. ${s.cycles} ` +
      `${s.cycles === 1 ? "cycle was" : "cycles were"} recorded, covering ${s.first} to ` +
      `${s.last}, the last logged on ${s.logged_at}.`
    : `The same code also runs one cycle every Monday on live Kraków data and commits its ` +
      `records to the repository. ${s.cycles} ${plural} been recorded, covering ${s.first} to ` +
      `${s.last}. ${scheduleHeartbeat(s)}`;
  document.getElementById("schedule-desc").innerHTML =
    `${lead} ${scheduleOutcome(s)} ` +
    `<span class="gloss">The Mondays the job failed are in ` +
    `<a href="https://github.com/ldele/mlflow-drift-loop/actions/workflows/drift-loop.yml">its run log</a>.</span>`;
}

function renderDataLinks(data) {
  // One raw CSV per monitored city, so the list grows with the cities.
  const raw = data.raw_data || [];
  const parts = [];
  if (raw.length) {
    const links = raw.map((r) =>
      `<a href="${r.file}" title="${r.start} → ${r.end}">${r.city} (${r.rows.toLocaleString()} h)</a>`);
    parts.push(`<strong>Raw hourly data:</strong> ${links.join(", ")}`);
  }
  parts.push(`<strong>Chart data:</strong> <a href="data.json">data.json</a>`);
  document.getElementById("data-links").innerHTML = parts.join(" &nbsp;·&nbsp; ");
}

/* ---------- boot ---------- */

/* The one place selection changes. The segmented control, the map markers and the
 * city rows are three views of the same state, so they all route through here and
 * re-read it rather than each tracking their own. */
function selectProfile(key) {
  if (key === current) return;
  current = key;
  syncSegmented();
  render();
}

function syncSegmented() {
  [...document.getElementById("segmented").children].forEach((c) =>
    c.setAttribute("aria-selected", String(c.dataset.key === current)));
}

function buildSegmented() {
  const seg = document.getElementById("segmented");
  seg.innerHTML = "";
  DATA.profiles.forEach((p, i) => {
    byKey[p.key] = p;
    const b = document.createElement("button");
    b.textContent = p.label;
    b.dataset.key = p.key;
    b.setAttribute("role", "tab");
    b.setAttribute("aria-selected", String(i === 0));
    b.addEventListener("click", () => selectProfile(p.key));
    seg.appendChild(b);
  });
}

function setupTheme() {
  // ?theme=light|dark pins the palette for this load without touching the
  // stored preference. It exists so the screenshots in the README can be
  // regenerated headlessly against a known theme, and it doubles as a way to
  // link someone to the page as you are seeing it.
  const asked = new URLSearchParams(location.search).get("theme");
  const saved = asked === "dark" || asked === "light" ? asked : localStorage.getItem("driftloop-theme");
  if (saved === "dark" || saved === "light") document.documentElement.setAttribute("data-theme", saved);
  document.getElementById("theme").addEventListener("click", () => {
    const next = resolveTheme() === "dark" ? "light" : "dark";
    document.documentElement.setAttribute("data-theme", next);
    localStorage.setItem("driftloop-theme", next);
    render();
  });
  // The timeline lays its labels out differently on a phone (see renderAnalysis).
  window.matchMedia("(max-width: 760px)").addEventListener("change", () => DATA && render());
  window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
    if (!document.documentElement.getAttribute("data-theme")) render();
  });
}

async function main() {
  setupTheme();
  try {
    const resp = await fetch("data.json", { cache: "no-cache" });
    if (!resp.ok) throw new Error(`data.json → HTTP ${resp.status}`);
    DATA = await resp.json();
  } catch (e) {
    document.getElementById("error").textContent =
      "Couldn't load data.json (" + e.message + "). If viewing locally, serve the folder over HTTP.";
    return;
  }
  DRIFT_FEATURES = DATA.method?.drift_features || [];
  document.getElementById("built").textContent = `Snapshot · built ${DATA.built}`;
  // Static across profiles, so it is rendered once rather than per selection.
  renderSeason(DATA.analysis);
  renderDiscussion(DATA);
  renderConclusion(DATA);
  renderMethod(DATA.method);
  renderSchedule(DATA.schedule);
  renderDataLinks(DATA);
  buildSegmented();
  if (DATA.profiles.length) {
    current = DATA.profiles[0].key;
    render();
  }
}

document.addEventListener("DOMContentLoaded", main);
