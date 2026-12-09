"use strict";

const root = document.documentElement;
const deck = document.querySelector(".deck");
const slides = Array.from(deck.querySelectorAll(".slide"));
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
  link.textContent = slide.querySelector("h1, h2").textContent;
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

function show(index, updateHash) {
  current = Math.max(0, Math.min(slides.length - 1, index));
  slides.forEach((slide, i) => { slide.hidden = i !== current; });
  menuItems.forEach((link, i) => {
    if (i === current) link.setAttribute("aria-current", "true");
    else link.removeAttribute("aria-current");
  });
  const active = slides[current];
  counter.textContent = (current + 1) + " / " + slides.length;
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
  const coefficients = { none: [0, 0], repel: [.25, .25], roles: [-.33, .33] };
  const [ab, ba] = coefficients[mode.value];
  const distanceWeight = Math.exp(-.6);
  const a = 2 + ab * distanceWeight * 5;
  const b = 5 + ba * distanceWeight * 2;
  const shareA = b / (a + b);
  for (const [label, cost, share] of [["a", a, shareA], ["b", b, 1 - shareA]]) {
    document.querySelector("#cost-" + label).value = exampleNumber.format(cost);
    document.querySelector("#share-" + label).value = examplePercent.format(share);
    document.querySelector("#bar-" + label).style.width = (100 * share) + "%";
  }
}
mode.addEventListener("change", showInteraction);
showInteraction();
