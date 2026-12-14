"use strict";

const $ = id => document.getElementById(id);
const runs = window.REPLAYS;
const algorithms = ["ga", "gsais"];
const colors = {ga: "#984821", gsais: "#006a67"};
const groups = ["#006a67", "#6646a3", "#1a66b0", "#b65127", "#9d3576",
                "#337733", "#75592a", "#404589", "#9e5e00", "#0f778f"];
const ink = "#172936";
const gray = "#495f68";
const family = '"Helvetica Neue", Arial, sans-serif';
const localized = new Intl.NumberFormat("ru");
const number = (value, digits = 3) => value.toFixed(digits).replace(".", ",");
const formatValue = x => x > 0 && x < 0.001 ? x.toExponential(2).replace(".", ",") : number(x);
const timeline = $("timeline");
const panels = {};
let run, phases, observations, total, current, tick, playStart, playFrom;
let riding = false;
let chartX;
let landscapeImage;
let lastDrawn = [];

function initialize() {
  if (!Array.isArray(runs) || !runs.length) {
    $("error").hidden = false;
    $("error").textContent = "Нет записей. Откройте index.html в одной папке с replays.js.";
    return;
  }
  for (const id of algorithms) {
    const panel = $(id);
    panel.append($("panel").content.cloneNode(true));
    panel.querySelector("h2").textContent = id.toUpperCase();
    panels[id] = {
      canvas: panel.querySelector("canvas"),
      caption: panel.querySelector(".score span"),
      best: panel.querySelector(".score strong"),
      valid: panel.querySelector(".valid"),
      spread: panel.querySelector(".spread dd"),
      species: panel.querySelector(".species"),
      sample: panel.querySelector(".sample dd"),
    };
    panels[id].species.hidden = id === "ga";
  }
  for (const kind of ["robot", "landscape"]) {
    $(kind).onclick = () => {
      if (run.kind !== kind) chooseKind(kind);
    };
  }
  $("scenario").onchange = () => chooseScenario(Number($("seed").value));
  $("seed").onchange = chooseSeed;
  $("previous").onclick = () => step(-1);
  $("next").onclick = () => step(1);
  $("reset").onclick = () => seek(0);
  $("play").onclick = togglePlay;
  $("speed").onchange = () => {
    if (tick && !riding) startPlay();
  };
  $("closure").onclick = () => seek(phaseAt(current).offset ? phases[0].budget : phases[1].first);
  $("travel").onclick = animateRobot;
  $("population").onchange = () => paint();
  $("buffer").onchange = () => paint();
  timeline.oninput = () => seek(Number(timeline.value));
  $("history").onclick = event => seek(chartX(event.offsetX));
  $("help").onclick = () => {
    stop();
    $("guide").showModal();
  };
  $("fullscreen").hidden = !document.fullscreenEnabled;
  $("fullscreen").onclick = toggleFullscreen;
  document.addEventListener("fullscreenchange", () => {
    const label = document.fullscreenElement ? "Выйти из полноэкранного режима" : "На весь экран";
    $("fullscreen").setAttribute("aria-label", label);
    $("fullscreen").title = label + " (F)";
  });
  document.addEventListener("keydown", handleKeys);
  document.addEventListener("visibilitychange", () => { if (document.hidden) stop(); });
  const requested = new URLSearchParams(window.frameElement?.dataset.query || location.search);
  if (requested.get("map") === "backup") {
    document.querySelector(".back").href = "../index.html#backup";
  }
  const preferred = runs.find(r => r.id === requested.get("map") && String(r.seed) === requested.get("seed"))
    || runs.find(r => r.id === requested.get("map"))
    || runs.find(r => r.kind === "robot" && r.phases.length > 1)
    || runs[0];
  chooseKind(preferred.kind, preferred);
  const observer = new ResizeObserver(() => paint());
  observer.observe($("history").parentElement);
  observer.observe(panels.ga.canvas.parentElement);
}

function chooseKind(kind, preferred) {
  const cases = runs.filter(r => r.kind === kind);
  const options = new Map(cases.map(r => [r.id, r.title]));
  for (const key of ["robot", "landscape"]) {
    $(key).setAttribute("aria-pressed", String(key === kind));
    $(key).disabled = !runs.some(r => r.kind === key);
  }
  $("scenario").replaceChildren(...Array.from(options, ([id, title]) => new Option(title, id)));
  const target = preferred || cases.find(r => r.phases.length > 1) || cases[0];
  $("scenario").value = target.id;
  chooseScenario(target.seed);
}

function chooseScenario(seed) {
  const candidates = runs.filter(r => r.id === $("scenario").value);
  $("seed").replaceChildren(...candidates.map(r => new Option(String(r.seed), String(r.seed))));
  if (candidates.some(r => r.seed === seed)) $("seed").value = String(seed);
  chooseSeed();
}

function chooseSeed() {
  stop();
  run = runs.find(r => r.id === $("scenario").value && String(r.seed) === $("seed").value);
  const robot = run.kind === "robot";
  total = 0;
  phases = run.phases.map(phase => {
    const offset = total;
    total += phase.budget;
    const first = offset + Math.max(phase.ga[0].nfe, phase.gsais[0].nfe);
    return {...phase, offset, first};
  });
  const samples = phases.flatMap(p => algorithms.flatMap(id =>
    p[id].map(frame => frame.nfe + p.offset).filter(fe => fe >= p.first)));
  observations = [...new Set(samples)].sort((a, b) => a - b);
  timeline.min = observations[0];
  timeline.max = total;
  $("scenario-label").hidden = !robot;
  $("buffer-label").hidden = !robot;
  $("travel").hidden = !robot;
  $("closure").hidden = $("mark").hidden = phases.length < 2;
  if (phases.length > 1) {
    $("mark").style.left = 100 * (phases[1].offset - Number(timeline.min)) / (total - Number(timeline.min)) + "%";
  }
  document.querySelector(".line-key").textContent = robot ? "Лучший допустимый путь" : "Лучшее решение";
  document.querySelector(".species-key").textContent = robot
    ? "Цвет тонких линий — группа в GSAIS" : "Цвет точек — группа в GSAIS";
  document.querySelector(".clearance-key").hidden = !robot;
  $("trace-title").textContent = robot ? "Лучший путь, м" : "lg лучшего f";
  $("history").setAttribute("aria-label", robot
    ? "Длина лучшего допустимого пути в метрах по числу оценок функции"
    : "Десятичный логарифм лучшего значения функции по числу оценок");
  for (const panel of Object.values(panels)) {
    panel.valid.hidden = !robot;
    panel.caption.textContent = robot ? "Лучший путь" : "Лучшее f";
  }
  seek(observations[0]);
}

function phaseAt(fe) {
  return phases.findLast(p => p.first <= fe) || phases[0];
}

function snapshot(phase, id) {
  return phase[id].findLast(frame => phase.offset + frame.nfe <= current);
}

function recordedTime(fe) {
  // The new map begins with a fully re-evaluated batch. There is no snapshot inside that batch.
  const at = Math.min(total, Math.max(observations[0], Math.round(fe)));
  const nextPhase = phases.find(p => p.offset < at && at < p.first);
  return nextPhase ? nextPhase.first : at;
}

function seek(fe) {
  stop();
  current = recordedTime(fe);
  paint();
}

function step(direction) {
  const at = direction > 0 ? observations.find(n => n > current) : observations.findLast(n => n < current);
  if (at !== undefined) seek(at);
}

function stop() {
  cancelAnimationFrame(tick);
  tick = null;
  if (riding) {
    riding = false;
    $("travel").textContent = "Движение по линии";
    drawPanels();
  }
  $("play-icon").setAttribute("d", "M7 4 20 12 7 20Z");
  $("play").setAttribute("aria-label", "Воспроизвести");
  $("play").title = "Воспроизвести (пробел)";
}

function togglePlay() {
  if (tick) stop();
  else startPlay();
}

function startPlay() {
  stop();
  if (current === total) seek(0);
  $("play-icon").setAttribute("d", "M5 4h5v16H5z M14 4h5v16h-5z");
  $("play").setAttribute("aria-label", "Пауза");
  $("play").title = "Пауза (пробел)";
  playStart = performance.now();
  playFrom = current;
  tick = requestAnimationFrame(advance);
}

function advance(now) {
  // A fixed rate in objective evaluations keeps both algorithms synchronized.
  const rate = total / (phases.length * 14000) * Number($("speed").value);
  const next = recordedTime(playFrom + Math.max(0, now - playStart) * rate);
  if (next !== current) {
    current = next;
    const phase = phaseAt(current);
    if (algorithms.some((id, i) => snapshot(phase, id) !== lastDrawn[i])) paint();
    else {
      updateCount();
      drawHistory();
    }
  }
  if (current === total) stop();
  else tick = requestAnimationFrame(advance);
}

function animateRobot() {
  const wasRiding = riding;
  stop();
  if (wasRiding) return;
  riding = true;
  $("travel").textContent = "Остановить";
  const start = performance.now();
  const length = Math.max(...algorithms.map(id => snapshot(phaseAt(current), id).value || 0));
  function travel(now) {
    const distance = (now - start) * length / 4200;
    drawPanels(distance);
    if (distance < length) tick = requestAnimationFrame(travel);
    else {
      tick = null;
      riding = false;
      $("travel").textContent = "Движение по линии";
    }
  }
  tick = requestAnimationFrame(travel);
}

function toggleFullscreen() {
  if (document.fullscreenElement) document.exitFullscreen();
  else if (document.fullscreenEnabled) document.documentElement.requestFullscreen().catch(() => {});
}

function handleKeys(event) {
  if ($("guide").open || event.ctrlKey || event.metaKey || event.altKey || event.target.closest("select")) return;
  if (event.key === " " && event.target.closest("button, input[type=checkbox]")) return;
  switch (event.key) {
    case "ArrowRight": step(1); break;
    case "ArrowLeft": step(-1); break;
    case "Home": seek(0); break;
    case "End": seek(total); break;
    case " ": togglePlay(); break;
    case "F": case "f": case "А": case "а": toggleFullscreen(); break;
    default: return;
  }
  event.preventDefault();
}

function setupCanvas(canvas) {
  const w = canvas.clientWidth;
  const h = canvas.clientHeight;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) {
    canvas.width = Math.round(w * ratio);
    canvas.height = Math.round(h * ratio);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  ctx.clearRect(0, 0, w, h);
  ctx.font = Math.max(12, Math.min(17, w / 39)) + "px " + family;
  ctx.lineWidth = 1;
  ctx.textBaseline = "middle";
  return {ctx, w, h};
}

function line(ctx, x1, y1, x2, y2, color, width = 1) {
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
}

function circle(ctx, x, y, radius, fill, stroke, width = 1) {
  ctx.beginPath();
  ctx.arc(x, y, radius, 0, Math.PI * 2);
  if (fill) {
    ctx.fillStyle = fill;
    ctx.fill();
  }
  if (stroke) {
    ctx.strokeStyle = stroke;
    ctx.lineWidth = width;
    ctx.stroke();
  }
}

function coordinates(canvas) {
  const {ctx, w, h} = setupCanvas(canvas);
  const [xmin, xmax, ymin, ymax] = run.bounds;
  const scale = Math.min((w - 104) / (xmax - xmin), (h - 53) / (ymax - ymin));
  const x = value => (w - 7) / 2 + scale * (value - (xmin + xmax) / 2);
  const y = value => (h - 5) / 2 - scale * (value - (ymin + ymax) / 2);
  return {ctx, w, h, x, y, scale, left:x(xmin), top:y(ymax), right:x(xmax), bottom:y(ymin)};
}

function axes(plot) {
  const {ctx, x, y, left, top, right, bottom, w} = plot;
  const robot = run.kind === "robot";
  ctx.strokeStyle = "#b5c3c4";
  ctx.lineWidth = 1;
  ctx.strokeRect(left, top, right - left, bottom - top);
  ctx.fillStyle = gray;
  const ticks = robot ? [0, 2, 4, 6, 8, 10, 12] : [-5, -2.5, 0, 2.5, 5];
  ctx.textAlign = "center";
  for (const t of ticks) {
    if (x(t) < left || x(t) > right) continue;
    line(ctx, x(t), bottom, x(t), bottom + 4, gray);
    ctx.fillText(String(t).replace(".", ","), x(t), bottom + 14);
  }
  ctx.textAlign = "right";
  for (const t of ticks) {
    if (y(t) > bottom || y(t) < top) continue;
    line(ctx, left - 4, y(t), left, y(t), gray);
    ctx.fillText(String(t).replace(".", ","), left - 7, y(t));
  }
  ctx.fillText(robot ? "x, м" : "x₁", Math.min(w - 3, right + 51), bottom + 14);
  ctx.textAlign = "left";
  ctx.fillText(robot ? "y, м" : "x₂", left - 31, top - 14);
}

function pathPoints(heights) {
  return [run.start, ...run.xs.map((x, i) => [x, heights[i]]), run.goal];
}

function polyline(plot, waypoints, color, width) {
  const {ctx, x, y} = plot;
  ctx.beginPath();
  for (const [px, py] of waypoints) ctx.lineTo(x(px), y(py));
  ctx.strokeStyle = color;
  ctx.lineWidth = width;
  ctx.stroke();
}

function positionOnPath(path, distance) {
  for (let i = 1; i < path.length; i++) {
    const [xa, ya] = path[i - 1];
    const [xb, yb] = path[i];
    const length = Math.hypot(xb - xa, yb - ya);
    if (distance <= length) {
      return [xa + (xb - xa) * distance / length, ya + (yb - ya) * distance / length];
    }
    distance -= length;
  }
  return path.at(-1);
}

function candidateColor(id, label) {
  if (id === "ga") return colors.ga;
  return groups[label] || "hsl(" + ((label * 137.5) % 360) + " 68% 34%)";
}

function robotPanel(plot, phase, id, frame, distance) {
  const {ctx, scale, x, y, left, top, right, bottom} = plot;
  const clearance = run.robotRadius + run.margin;
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, right - left, bottom - top);
  ctx.clip();
  ctx.setLineDash([3, 5]);
  for (const station of run.xs) line(ctx, x(station), top, x(station), bottom, "#ccd6d6");
  if ($("buffer").checked) {
    const c = clearance * scale;
    ctx.strokeStyle = "#899ba0";
    ctx.strokeRect(left + c, top + c, right - left - 2 * c, bottom - top - 2 * c);
  }
  ctx.setLineDash([]);
  const obstacles = phase.obstacles || run.obstacles;
  for (const [ox, oy, radius] of obstacles) {
    const added = phase.offset > 0 && !run.phases[0].obstacles.some(
      ([cx, cy, r]) => cx === ox && cy === oy && radius === r);
    if ($("buffer").checked) {
      ctx.setLineDash([4, 3]);
      circle(ctx, x(ox), y(oy), scale * (radius + clearance), added ? "#f8e9de" : "#eef0ef",
             added ? "#a95320" : "#849399");
      ctx.setLineDash([]);
    }
    circle(ctx, x(ox), y(oy), scale * radius, added ? "#dc9a73" : "#ccd2d3", added ? "#95421b" : "#9ba9ad");
  }
  if ($("population").checked) {
    ctx.globalAlpha = 0.115;
    frame.points.forEach((point, i) => {
      polyline(plot, pathPoints(point), candidateColor(id, frame.labels[i]), 1.15);
    });
    ctx.globalAlpha = 1;
  }
  if (frame.best) {
    const best = pathPoints(frame.best);
    ctx.lineJoin = "round";
    polyline(plot, best, "white", 5.5);
    polyline(plot, best, colors[id], 3);
    for (const [px, py] of best.slice(1, -1)) circle(ctx, x(px), y(py), 2.9, "white", colors[id], 1.6);
    if (distance !== undefined) {
      const [rx, ry] = positionOnPath(best, distance);
      circle(ctx, x(rx), y(ry), run.robotRadius * scale, colors[id], "#ffffff", 2);
    }
  }
  ctx.restore();
  for (const [anchor, label] of [[run.start, "А"], [run.goal, "Б"]]) {
    const [px, py] = anchor;
    circle(ctx, x(px), y(py), 4.5, ink, "#fff", 1.4);
    ctx.fillStyle = ink;
    ctx.textAlign = "center";
    ctx.fillText(label, x(px), y(py) - 13);
  }
}

function landscapeBackground() {
  if (landscapeImage) return landscapeImage;
  const size = 440;
  const image = document.createElement("canvas");
  image.width = image.height = size;
  const ctx = image.getContext("2d");
  const pixels = ctx.createImageData(size, size);
  const z = Array.from({length:size}, (_, i) => {
    const x = 10.24 * (i + 0.5) / size - 5.12;
    return x * x + 20 * Math.sin(Math.PI * x) ** 2;
  });
  for (let row = 0; row < size; row++) {
    for (let col = 0; col < size; col++) {
      const value = (z[row] + z[col]) / 80.71;
      const shade = Math.min(1, Math.sqrt(value));
      const index = 4 * (row * size + col);
      pixels.data[index] = 108 + shade * 142;
      pixels.data[index + 1] = 145 + shade * 108;
      pixels.data[index + 2] = 164 + shade * 88;
      pixels.data[index + 3] = 255;
    }
  }
  ctx.putImageData(pixels, 0, 0);
  landscapeImage = image;
  return image;
}

function landscapePanel(plot, id, frame) {
  const {ctx, x, y, left, top, right, bottom} = plot;
  ctx.drawImage(landscapeBackground(), left, top, right - left, bottom - top);
  ctx.setLineDash([4, 4]);
  line(ctx, left, y(0), right, y(0), "#748c99");
  line(ctx, x(0), top, x(0), bottom, "#748c99");
  ctx.setLineDash([]);
  if ($("population").checked) {
    ctx.globalAlpha = 0.85;
    frame.points.forEach(([px, py], i) => {
      circle(ctx, x(px), y(py), 3.25, candidateColor(id, frame.labels[i]), "#fff", 0.8);
    });
    ctx.globalAlpha = 1;
  }
  if (frame.best) {
    const [px, py] = frame.best;
    circle(ctx, x(px), y(py), 8, null, "#fff", 4);
    circle(ctx, x(px), y(py), 8, null, ink, 2);
  }
  if (plot.w - right > 34) {
    ctx.textAlign = "center";
    ctx.fillStyle = gray;
    const midX = right + (plot.w - right) / 2;
    ctx.fillText("f", midX, top + 5);
    for (let i = 0; i <= 80; i++) {
      const shade = Math.sqrt(i / 80.71);
      ctx.fillStyle = "rgb(" + [108 + shade * 142, 145 + shade * 108, 164 + shade * 88].join(",") + ")";
      ctx.fillRect(midX - 8, top + 36 + i, 16, 1.1);
    }
    ctx.fillStyle = gray;
    ctx.fillText("0", midX, top + 23);
    ctx.fillText("80", midX, top + 131);
  }
}

function drawPanels(distance) {
  const phase = phaseAt(current);
  for (const id of algorithms) {
    const frame = snapshot(phase, id);
    const ui = panels[id];
    const plot = coordinates(ui.canvas);
    if (plot.scale <= 0) continue;
    if (run.kind === "robot") robotPanel(plot, phase, id, frame, distance);
    else landscapePanel(plot, id, frame);
    axes(plot);
  }
}

function drawHistory() {
  const {ctx, w, h} = setupCanvas($("history"));
  const robot = run.kind === "robot";
  const score = value => robot ? value : Math.log10(Math.max(value, 1e-14));
  const values = phases.flatMap(p => algorithms.flatMap(id =>
    p[id].filter(frame => frame.value != null).map(frame => score(frame.value))));
  const left = 64;
  const right = w - 24;
  const bottom = h - 26;
  const top = phases.length > 1 ? 17 : 13;
  const x = fe => left + fe / total * (right - left);
  chartX = px => total * (px - left) / (right - left);
  ctx.fillStyle = gray;
  ctx.font = Math.min(15, Math.max(12, h / 9)) + "px " + family;
  const maxTicks = w < 480 ? 2 : 5;
  for (let i = 0; i <= maxTicks; i++) {
    const fe = Math.round(total * i / maxTicks);
    ctx.textAlign = "center";
    ctx.fillText(localized.format(fe), x(fe), bottom + 15);
  }
  if (values.length) {
    const least = Math.min(...values);
    const greatest = Math.max(...values);
    const padding = Math.max((greatest - least) * 0.05, 0.003);
    const low = robot ? Math.max(0, least - padding) : least - padding;
    const high = greatest + padding;
    const y = value => bottom - (score(value) - low) / (high - low) * (bottom - top);
    ctx.textAlign = "right";
    for (let i = 0; i <= 2; i++) {
      const level = low + (high - low) * i / 2;
      const py = bottom - (bottom - top) * i / 2;
      line(ctx, left, py, right, py, "#dce3e4");
      ctx.fillStyle = gray;
      ctx.fillText(number(level, high - low < .1 ? 3 : 2), left - 8, py);
    }
    for (const phase of phases) {
      for (const id of algorithms) {
        const observed = phase[id].filter(f => phase.offset + f.nfe <= current && f.value != null);
        if (!observed.length) continue;
        ctx.beginPath();
        let last;
        for (const frame of observed) {
          const px = x(phase.offset + frame.nfe);
          if (last) ctx.lineTo(px, y(last.value));
          ctx.lineTo(px, y(frame.value));
          last = frame;
        }
        const end = x(Math.min(current, phase.offset + phase.budget));
        ctx.lineTo(end, y(last.value));
        ctx.lineWidth = 2.3;
        ctx.strokeStyle = colors[id];
        ctx.setLineDash(id === "ga" ? [6, 3] : []);
        ctx.stroke();
        ctx.setLineDash([]);
        circle(ctx, end, y(last.value), 3.7, colors[id]);
      }
    }
  }
  if (!values.length || !algorithms.some(id => snapshot(phaseAt(current), id).best)) {
    ctx.fillStyle = gray;
    ctx.textAlign = "center";
    const center = phases.length > 1 && w > 550
      ? x(phases[1].offset + phases[1].budget / 2)
      : (left + right) / 2;
    ctx.fillText(current === total ? "Путь не найден" : "Поиск допустимого пути", center, top + 12);
  }
  if (phases.length > 1) {
    ctx.setLineDash([3, 4]);
    const marker = x(phases[1].offset);
    line(ctx, marker, top, marker, bottom, "#984821", 1.5);
    ctx.textAlign = "center";
    ctx.fillStyle = "#943c25";
    ctx.fillText("Перекрытие", marker, top - 6);
    ctx.setLineDash([]);
  }
  line(ctx, x(current), top - 5, x(current), bottom + 3, ink, 1.4);
}

function updateCount() {
  timeline.value = current;
  $("count").textContent = localized.format(current) + " / " + localized.format(total);
}

function paint() {
  const phase = phaseAt(current);
  const robot = run.kind === "robot";
  const dynamic = phases.length > 1;
  const changed = phase.offset > 0;
  let canTravel = false;
  updateCount();
  lastDrawn = algorithms.map(id => snapshot(phase, id));
  $("phase").textContent = dynamic ? (changed ? "После перекрытия" : "До перекрытия") : "";
  $("phase").classList.toggle("changed", changed);
  $("closure").textContent = changed ? "До перекрытия" : "Перекрыть проход";
  $("previous").disabled = current === observations[0];
  $("next").disabled = current === total;
  for (const id of algorithms) {
    const frame = snapshot(phase, id);
    const ui = panels[id];
    const emptyLabel = current === total ? "Не найден" : "Идёт поиск";
    ui.best.textContent = frame.value == null ? emptyLabel : formatValue(frame.value) + (robot ? " м" : "");
    ui.best.classList.toggle("empty", frame.value == null);
    ui.valid.querySelector("dd").textContent = frame.feasible + "/" + frame.points.length;
    ui.spread.textContent = number(frame.diversity);
    ui.species.querySelector("dd").textContent = new Set(frame.labels).size;
    ui.sample.textContent = localized.format(frame.nfe + phase.offset);
    const label = robot ? "Карта маршрутов" : "Ландшафт функции Растригина";
    ui.canvas.setAttribute("aria-label", label + ", " + id.toUpperCase() + ". " + ui.best.textContent);
    canTravel = canTravel || frame.best != null;
  }
  $("travel").disabled = !canTravel;
  drawPanels();
  drawHistory();
}

initialize();
