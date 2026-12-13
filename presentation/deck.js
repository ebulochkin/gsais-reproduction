"use strict";

const root = document.documentElement;
const deck = document.querySelector(".deck");
const slides = Array.from(deck.querySelectorAll(".slide"));
const mainCount = slides.filter(s => !s.hasAttribute("data-appendix")).length;
const controls = document.querySelector(".controls");
const counter = document.querySelector(".counter");
const status = document.querySelector(".status");
const previous = document.querySelector("#previous");
const next = document.querySelector("#next");
const fullscreen = document.querySelector("#fullscreen");
const menu = document.querySelector("#slide-menu");
const questions = document.querySelector("#qa");
const resume = document.querySelector("#resume");
const sections = {
  start: "Поиск и виды",
  interactions: "Математическая модель",
  "paper-experiment": "Воспроизведение",
  "final-errors": "Эксперименты и абляции",
  robot: "Робот и выводы",
  sources: "Материалы для вопросов"
};
let lastMain = mainCount - 1;
const menuItems = slides.map((slide, index) => {
  const item = document.createElement("li");
  const link = document.createElement("a");
  link.href = '#' + slide.id;
  link.dataset.page = index < mainCount ? String(index + 1) : "Д" + (index + 1 - mainCount);
  if (sections[slide.id]) item.dataset.section = sections[slide.id];
  link.textContent = slide.querySelector("h1, h2").textContent;
  link.addEventListener("click", event => {
    event.preventDefault();
    menu.close();
    if (index < mainCount) answerOrigin = null;
    show(index, true);
  });
  item.append(link);
  menu.querySelector("ol").append(item);
  return link;
});

let current = 0;
const topics = [
  ["Модель", [
    ["Чем GSAIS отличается от других методов сохранения ниш?", "related"],
    ["Почему плотность нельзя принять за вероятность?", "appendix-entropy"],
    ["Что делать, если группы не прошли фильтр?", "appendix-empty"],
    ["Какова сложность одного поколения?", "appendix-complexity"],
    ["Как назначают роли в MATLAB?", "implementation"],
    ["Какие операторы есть у GSAIS?", "appendix-operators"]
  ]],
  ["Воспроизведение", [
    ["Как сверяли перенос с Octave?", "appendix-reproduction"],
    ["Почему взяли шесть функций из одиннадцати?", "appendix-functions"],
    ["Что означает 274 из 275?", "appendix-legacy"],
    ["Есть ли различия с Octave?", "appendix-parity"],
    ["Какие настройки у GA, DE и jDE?", "comparators"],
    ["Почему в коде проверяют 75 < 20?", "mutation"]
  ]],
  ["Численные результаты", [
    ["Как проверяли значимость различий?", "appendix-statistics"],
    ["Каков результат всех методов при d = 30?", "appendix-benchmark"],
    ["Каков результат всех методов при d = 100?", "appendix-full-bench"],
    ["Как отделили вклад разбиения на группы?", "control"],
    ["Как меняется результат с бюджетом?", "scaling"],
    ["Все восемь проверок компонентов", "appendix-all-ablations"],
    ["Что показывает число групп?", "appendix-dynamics"]
  ]],
  ["Робот", [
    ["Как считали штраф за столкновение?", "appendix-penalty"],
    ["Почему путь бывает короче сеточного?", "robot-baseline"],
    ["Как сравнили время на новых картах?", "appendix-holdout"],
    ["Что меняется при расширении ворот?", "appendix-widths"],
    ["Сколько путей действительно перекрылось?", "appendix-recovery"],
    ["Что дали первые 100 проверок?", "backup"],
    ["Что гарантирует резервный обход?", "appendix-guarantee"]
  ]]
];
let answerOrigin = null;
for (const [heading, entries] of topics) {
  const section = document.createElement("section");
  const title = document.createElement("h3");
  title.textContent = heading;
  section.append(title);
  for (const [question, id] of entries) {
    const item = document.createElement("button");
    item.textContent = question;
    item.addEventListener("click", () => {
      questions.close();
      if (answerOrigin == null) answerOrigin = current < mainCount ? current : lastMain;
      show(slides.findIndex(s => s.id === id), true);
    });
    section.append(item);
  }
  questions.querySelector(".qa-index").append(section);
}
slides.forEach((slide, i) => {
  const marker = slide.querySelector(".slide-number");
  if (marker) marker.textContent = i < mainCount ? `${i+1}/${mainCount}`
    : `Доп. ${i-mainCount+1}/${slides.length-mainCount}`;
});

function show(index, updateHash) {
  current = Math.max(0, Math.min(slides.length - 1, index));
  slides.forEach((slide, i) => { slide.hidden = i !== current; });
  menuItems.forEach((link, i) => {
    if (i === current) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  });
  const active = slides[current];
  if (current < mainCount && answerOrigin == null) lastMain = current;
  resume.hidden = current < mainCount && answerOrigin == null;
  counter.textContent = current < mainCount ? (current + 1) + " / " + mainCount : "Доп. " + (current-mainCount+1) + " / " + (slides.length-mainCount);
  status.textContent = "Слайд " + counter.textContent + ". " + active.querySelector("h1, h2").textContent;
  previous.disabled = current === 0;
  next.disabled = current === slides.length - 1 || current === mainCount - 1;
  if (updateHash && location.hash !== '#' + active.id) {
    history.pushState({}, "", '#' + active.id);
  }
  window.scrollTo(0, 0);
}

function showHash() {
  const target = location.hash.slice(1);
  show(slides.findIndex(slide => slide.id === target), false);
}

function scaleToWindow() {
  const scale = Math.min(window.innerWidth / 1280, (window.innerHeight - 49) / 720);
  root.style.setProperty("--scale", Math.max(scale, 0.1));
}

function goFullscreen() {
  if (document.fullscreenElement) {
    document.exitFullscreen().catch(() => {});
  } else if (document.fullscreenEnabled) {
    root.requestFullscreen().catch(() => {});
  }
}

function openMenu() {
  menu.showModal();
  menuItems[current].focus();
  menuItems[current].scrollIntoView({ block: "nearest" });
}

function returnToTalk() {
  const target = answerOrigin ?? lastMain;
  answerOrigin = null;
  show(target, true);
}

document.querySelector("#questions").onclick = () => questions.showModal();
resume.onclick = returnToTalk;
previous.addEventListener("click", () => show(current - 1, true));
next.addEventListener("click", () => show(current + 1, true));
fullscreen.addEventListener("click", goFullscreen);
document.querySelector("#choose-slide").addEventListener("click", openMenu);
deck.addEventListener("click", event => {
  const replay = event.target.closest("a[data-replay]");
  if (replay) {
    event.preventDefault();
    openReplay(replay);
    return;
  }
  const link = event.target.closest('a[href^="#"]');
  if (!link) return;
  const index = slides.findIndex(slide => '#' + slide.id === link.hash);
  if (index >= 0) {
    event.preventDefault();
    show(index, true);
  }
});

// The single-file edition opens the recorded run without leaving fullscreen.
function openReplay(link) {
  const player = document.createElement("dialog");
  player.className = "player";
  const frame = document.createElement("iframe");
  frame.title = "Запись поиска маршрута";
  frame.dataset.query = link.dataset.replay;
  frame.allowFullscreen = true;
  frame.addEventListener("load", () => {
    const doc = frame.contentDocument;
    doc.querySelector(".back").addEventListener("click", e => {
      e.preventDefault();
      player.close();
    });
    doc.addEventListener("keydown", e => {
      if (e.key === "Escape" && !doc.querySelector("dialog[open]")) player.close();
    });
    frame.focus();
  });
  frame.srcdoc = window.embeddedDemo;
  player.append(frame);
  player.addEventListener("close", () => {
    player.remove();
    link.focus({preventScroll: true});
  });
  document.body.append(player);
  player.showModal();
}
document.addEventListener("fullscreenchange", () => {
  const active = !!document.fullscreenElement;
  fullscreen.setAttribute("aria-pressed", String(active));
  fullscreen.textContent = active ? "Свернуть" : "На весь экран";
  scaleToWindow();
});
document.addEventListener("keydown", event => {
  if (menu.open || questions.open || event.altKey || event.ctrlKey || event.metaKey ||
      event.target.closest("input, select, textarea, [contenteditable]") ||
      (event.key === " " && event.target.closest("a, button"))) return;
  switch (event.key) {
    case "ArrowRight": case "PageDown": case " ":
      if (current !== mainCount - 1) show(current + 1, true);
      break;
    case "ArrowLeft": case "PageUp":
      show(current - 1, true);
      break;
    case "Home":
      answerOrigin = null;
      show(0, true);
      break;
    case "End":
      answerOrigin = null;
      show(mainCount - 1, true);
      break;
    case "q": case "Q": case "й": case "Й":
      questions.showModal();
      break;
    case "Escape":
      if (!resume.hidden) returnToTalk();
      break;
    case "f": case "F": case "а": case "А":
      goFullscreen();
      break;
    default:
      return;
  }
  event.preventDefault();
});
window.addEventListener("resize", scaleToWindow);
window.addEventListener("hashchange", showHash);

fullscreen.hidden = !document.fullscreenEnabled;
scaleToWindow();
showHash();
controls.hidden = false;
root.setAttribute("data-ready", "");

const mode = document.querySelector("#interaction-mode");
const exampleNumber = new Intl.NumberFormat("ru", { maximumFractionDigits: 2 });
const examplePercent = new Intl.NumberFormat("ru", { style: "percent", maximumFractionDigits: 1 });

function showInteraction() {
  const coefficients = { none: [0, 0], repel: [.25, .25], roles: [-.33, .33], release: [.33, -.33] };
  const [ab, ba] = coefficients[mode.value];
  const distanceWeight = mode.value === "release" ? 1 : Math.exp(-.6);
  const a = 2 + ab * distanceWeight * 5;
  const b = 5 + ba * distanceWeight * 2;
  const eta = 1e-12;
  const shareA = (b + eta) / (a + b + 2 * eta);
  document.querySelector("#quota-a").textContent = Math.round(100 * shareA);
  const format = x => exampleNumber.format(Math.abs(x));
  const expr = (base, coefficient, other, value) => {
    if (!coefficient) return String(base);
    const weight = distanceWeight === 1 ? "" : " × exp(−0,6)";
    return `${base} ${coefficient < 0 ? '−' : '+'} ${format(coefficient)}${weight} × ${other} ≈ ${format(value)}`;
  };
  document.querySelector('#interaction-calculation').textContent = mode.value === "none"
    ? "Обратные веса 1/2 и 1/5 дают виду A долю (1/2) / (1/2 + 1/5) = 5/7."
    : `A = ${expr(2, ab, 5, a)}.    B = ${expr(5, ba, 2, b)}.`;
  for (const [label, cost, share] of [["a", a, shareA], ["b", b, 1 - shareA]]) {
    document.querySelector("#cost-" + label).value = exampleNumber.format(cost);
    document.querySelector("#share-" + label).value = examplePercent.format(share);
    document.querySelector("#bar-" + label).style.width = (100 * share) + "%";
  }
}
mode.addEventListener("change", showInteraction);
showInteraction();

// Illustrative GA example, separate from the experimental implementation.
const crossButton = document.querySelector('#ga-cross');
const mutateButton = document.querySelector('#ga-mutate');
if (crossButton && mutateButton) {
  crossButton.addEventListener('click', () => {
    document.querySelector('#ga-child').textContent = 'Потомок (3, 5)';
    document.querySelector('#ga-score').textContent = 'f = 0 — найден минимум.';
    document.querySelector('#ga-lesson').textContent = 'От первого родителя взяли x = 3, от второго y = 5.';
    mutateButton.disabled = false;
  });
  mutateButton.addEventListener('click', () => {
    document.querySelector('#ga-child').textContent = 'После мутации (4, 5)';
    document.querySelector('#ga-score').textContent = 'f = 1 — мутация может ухудшить решение.';
    document.querySelector('#ga-lesson').textContent = 'Случайный шаг увёл потомка из минимума. Как сохранить лучший результат?';
  });
}
// Exact DBSCAN for the fixed illustrative 2D dataset (MinPts = 2).
const dbSlider = document.querySelector('#db-alpha');
if (dbSlider) {
  const points = [[90,100],[120,78],[145,110],[105,135],[155,145],[188,98],[340,95],[375,80],[400,112],[360,145],[415,150],[445,100],[275,235],[520,235]];
  const dist = (a,b) => Math.hypot(a[0]-b[0],a[1]-b[1]);
  const distances = points.flatMap((a,i)=>points.slice(i+1).map(b=>dist(a,b))).sort((a,b)=>a-b);
  const mid = Math.floor(distances.length/2);
  const median = distances.length%2 ? distances[mid] : (distances[mid-1]+distances[mid])/2;
  function updateDB() {
    const alpha=Number(dbSlider.value), eps=alpha*median;
    const neighbors=points.map(a=>points.map((b,j)=>dist(a,b)<=eps?j:-1).filter(j=>j>=0));
    const labels=points.map(()=>-1); let count=0;
    // With MinPts=2, all points with at least one other neighbor are core points.
    for(let i=0;i<points.length;i++) if(labels[i]<0 && neighbors[i].length>=2){
      const queue=[i]; labels[i]=count;
      for(let k=0;k<queue.length;k++) for(const j of neighbors[queue[k]]) if(labels[j]<0){labels[j]=count;queue.push(j);}
      count++;
    }
    const colors=['#006a67','#984821','#426ba0','#8564a0','#827328'];
    const svg=document.querySelector('#db-demo');
    svg.innerHTML=`<defs><clipPath id="db-clip"><rect width="580" height="300"/></clipPath></defs><g clip-path="url(#db-clip)"><circle cx="145" cy="110" r="${eps}" fill="#006a67" fill-opacity=".05" stroke="#006a67" stroke-dasharray="6 5"/>${points.map(([x,y],i)=>`<circle cx="${x}" cy="${y}" r="7" fill="${labels[i]<0?'#929a9e':colors[labels[i]%colors.length]}" stroke="white" stroke-width="1.5"/>`).join('')}</g>`;
    document.querySelector('#db-value').value=alpha.toFixed(2).replace('.',',');
    document.querySelector('#db-status').textContent=`Видов: ${count} · шумовых точек: ${labels.filter(x=>x<0).length} · MinPts = 2. Серые точки — шум.`;
  }
  dbSlider.addEventListener('input',updateDB); updateDB();
}

// Step-by-step illustration; each stage is an illustrative population, not a recorded run.
const landscapeNext = document.querySelector('#landscape-next');
if (landscapeNext) {
  let stage = 0;
  const captions = ['Начало: особи разбросаны по области поиска.', 'Отбор: большинство особей оказалось справа.', 'Позднее: популяция сконцентрировалась у локального минимума.'];
  landscapeNext.addEventListener('click', () => {
    stage = (stage + 1) % captions.length;
    document.querySelector('#landscape-stage').src = window.landscapeImages?.[stage] ?? `assets/landscape-stage-${stage}.svg`;
    document.querySelector('#landscape-caption').textContent = captions[stage];
    landscapeNext.textContent = stage === 2 ? 'Сначала' : 'Следующий этап';
  });
}
