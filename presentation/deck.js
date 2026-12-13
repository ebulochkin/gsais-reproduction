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
const menuItems = slides.map((slide, index) => {
  const item = document.createElement("li");
  const link = document.createElement("a");
  link.href = '#' + slide.id;
  link.textContent = (slide.hasAttribute("data-appendix") ? "Приложение · " : "") + slide.querySelector("h1, h2").textContent;
  link.addEventListener("click", event => {
    event.preventDefault();
    menu.close();
    show(index, true);
  });
  item.append(link);
  menu.querySelector("ol").append(item);
  return link;
});

let current = 0;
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
  counter.textContent = current < mainCount ? (current + 1) + " / " + mainCount : "Доп. " + (current-mainCount+1) + " / " + (slides.length-mainCount);
  status.textContent = "Слайд " + counter.textContent + ". " + active.querySelector("h1, h2").textContent;
  previous.disabled = current === 0;
  next.disabled = current === slides.length - 1;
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

previous.addEventListener("click", () => show(current - 1, true));
next.addEventListener("click", () => show(current + 1, true));
fullscreen.addEventListener("click", goFullscreen);
document.querySelector("#choose-slide").addEventListener("click", openMenu);
deck.addEventListener("click", event => {
  const link = event.target.closest('a[href^="#"]');
  if (!link) return;
  const index = slides.findIndex(slide => '#' + slide.id === link.hash);
  if (index >= 0) {
    event.preventDefault();
    show(index, true);
  }
});
document.addEventListener("fullscreenchange", () => {
  const active = !!document.fullscreenElement;
  fullscreen.setAttribute("aria-pressed", String(active));
  fullscreen.textContent = active ? "Выйти из полноэкранного режима" : "На весь экран";
  scaleToWindow();
});
document.addEventListener("keydown", event => {
  if (menu.open || event.altKey || event.ctrlKey || event.metaKey ||
      event.target.closest("input, select, textarea, [contenteditable]") ||
      (event.key === " " && event.target.closest("a, button"))) return;
  switch (event.key) {
    case "ArrowRight": case "PageDown": case " ":
      show(current + 1, true);
      break;
    case "ArrowLeft": case "PageUp":
      show(current - 1, true);
      break;
    case "Home":
      show(0, true);
      break;
    case "End":
      show(slides.length - 1, true);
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
  const shareA = b / (a + b);
  const format = x => exampleNumber.format(Math.abs(x));
  const expr = (base, coefficient, other, value) => {
    if (!coefficient) return String(base);
    const weight = distanceWeight === 1 ? "" : " × exp(−0,6)";
    return `${base} ${coefficient < 0 ? '−' : '+'} ${format(coefficient)}${weight} × ${other} ≈ ${format(value)}`;
  };
  document.querySelector('#interaction-calculation').textContent =
    `A: ${expr(2, ab, 5, a)}.    B: ${expr(5, ba, 2, b)}.`;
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
    mutateButton.disabled = false;
  });
  mutateButton.addEventListener('click', () => {
    document.querySelector('#ga-child').textContent = 'После мутации (4, 5)';
    document.querySelector('#ga-score').textContent = 'f = 1 — мутация может ухудшить решение.';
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
    document.querySelector('#landscape-stage').src = `assets/landscape-stage-${stage}.svg`;
    document.querySelector('#landscape-caption').textContent = captions[stage];
    landscapeNext.textContent = stage === 2 ? 'Сначала' : 'Следующий этап';
  });
}

// Этапы внутри слайда переключаются отдельно от навигации по презентации.
function selectPanel(buttons, selected) {
  buttons.forEach((button, index) => {
    button.setAttribute('aria-pressed', String(index === selected));
    document.getElementById(button.getAttribute('aria-controls')).hidden = index !== selected;
  });
}

function walkthrough(slide, labels, notes, reset) {
  const tabs = slide.querySelector('.walk-steps');
  const buttons = [...tabs.querySelectorAll('button')];
  const actions = slide.querySelector('.walk-controls');
  const advance = actions.querySelector('button');
  let current = 0;

  function display(index) {
    current = index;
    selectPanel(buttons, current);
    actions.querySelector('p').textContent = notes[current];
    advance.textContent = labels[current];
  }

  buttons.forEach((button, index) => button.addEventListener('click', () => display(index)));
  advance.addEventListener('click', () => {
    const next = (current + 1) % buttons.length;
    if (next === 0 && reset) notes = reset();
    display(next);
    if (window.matchMedia('screen and (max-aspect-ratio: 999/1000)').matches) {
      buttons[next].focus({ preventScroll: true });
      tabs.scrollIntoView({ block: 'start' });
    }
  });
  tabs.hidden = actions.hidden = false;
  display(0);
  return updated => {
    notes = updated;
    display(current);
  };
}

function setupGeneration(slide) {
  const one = selector => slide.querySelector(selector);
  const scenarios = [...slide.querySelectorAll('.gen-switch button')];
  const cost = one('#gen-cost-a');
  const format = new Intl.NumberFormat('ru-RU', { maximumFractionDigits: 2 });
  const decimal = (n, digits) => n.toFixed(digits).replace('.', ',');

  function showScenario(index) {
    selectPanel(scenarios, index);
    one('#gen-distinct').innerHTML = index === 0
      ? '102 − 5 повторов = <strong>97</strong>'
      : '102 − 0 повторов = <strong>102</strong>';
  }

  function calculate() {
    // Значения после межвидовой поправки. В примере обе группы допущены к скрещиванию.
    const weightA = 1 / (cost.valueAsNumber + 1e-12);
    const weightB = 1 / (4.34 + 1e-12);
    const share = 100 * weightA / (weightA + weightB);
    const a = Math.round(share);
    const b = Math.round(100 - share);
    // Около границы округления показываем ещё 1–2 цифры, чтобы, например, 49,49% не выглядели как 49,5%.
    const precision = [1, 2, 3].find(n =>
      Math.round(Number(share.toFixed(n))) === a && Math.round(Number((100 - share).toFixed(n))) === b);
    const raw = 0.75 * a;
    const ca = Math.round(raw);
    const cb = Math.round(0.75 * b);
    const pairs = Math.ceil(ca / 2);
    const values = {
      cost: decimal(cost.valueAsNumber, 2),
      shareA: decimal(share, precision) + '%', shareB: decimal(100 - share, precision) + '%',
      a, b, raw: format.format(raw), ca, cb, pairs, calls: 2 * pairs,
      ta: 50 + ca, tb: 50 + cb
    };
    slide.querySelectorAll('[data-gen]').forEach(node => {
      node.textContent = values[node.dataset.gen];
    });
    one('.gen-quota-bar').style.setProperty('--share', a + '%');
    one('#gen-last-pair').textContent = ca % 2
      ? 'У последней пары оцениваем обоих детей, в отбор берём первого.'
      : 'Число детей чётное. У каждой пары в отбор идут оба ребёнка.';
    return [
      'Квота — число мест после отбора в группе. Для A округляем 100 × ' + values.shareA + ' до ' + a + '.',
      'Для B считаем так же. ' + b + ' × 0,75 = ' + format.format(0.75 * b) + ' → ' + cb + '.',
      'При этих настройках Reference пропускает мутации между скрещиванием и отбором.',
      'Резерв используем, только если осталось меньше двух групп и меньше 20 особей.',
      'Рекорд храним отдельно. После пяти проб в популяции по-прежнему 100 особей.'
    ];
  }

  const update = walkthrough(slide,
    ['К турнирам →', 'К отбору →', 'До 100 особей →', 'К пяти пробам →', 'Сначала ↺'],
    calculate(),
    () => {
      cost.value = cost.defaultValue;
      showScenario(0);
      return calculate();
    }
  );
  scenarios.forEach((button, index) => button.addEventListener('click', () => showScenario(index)));
  cost.addEventListener('input', () => update(calculate()));
  one('.gen-cost button').addEventListener('click', () => {
    cost.value = cost.defaultValue;
    update(calculate());
  });
  one('.gen-summary').hidden = true;
  one('.gen-cost').hidden = false;
}

setupGeneration(document.querySelector('#pseudocode'));

const resultButton = document.querySelector('.mutation-check button');
function showMutationResult(expanded) {
  resultButton.setAttribute('aria-expanded', String(expanded));
  resultButton.textContent = expanded ? 'Скрыть результат' : 'Показать результат';
  document.querySelector('#mutation-result').hidden = !expanded;
  document.querySelector('#mutation-question').hidden = expanded;
}
resultButton.addEventListener('click', () => showMutationResult(resultButton.getAttribute('aria-expanded') !== 'true'));
resultButton.hidden = false;
showMutationResult(false);

walkthrough(document.querySelector('#paper-experiment'),
  ['К примеру →', 'К итогам →', 'Сначала ↺'],
  [
    'За те же 10 секунд разные алгоритмы успевают проверить разное число решений.',
    'За те же 10 секунд GSAIS проверил примерно в пять раз меньше решений, чем ГА, и получил меньшую среднюю ошибку.',
    'В своём эксперименте мы дали всем по 10 000 проверок. Как изменились результаты?'
  ]
);
