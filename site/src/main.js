import "./style.css";
import { STAGES } from "./stages.js";
import { VoiceScene } from "./scene.js";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];

const overviewCopy = {
  kicker: "Pipeline overview",
  badge: "05 stages",
  name: "One uninterrupted thought",
  detail:
    "Click any glowing stage in the model — or use the numbered bar below — to inspect what runs, what it costs and what it emits.",
  latency: "~1.03 s end to end",
  output: "AI_Clean_Mic",
};

function buildPipelineCards() {
  const grid = $("#pipeline-grid");
  if (!grid) return;
  grid.innerHTML = STAGES.map(
    (stage, index) => `
      <li class="pipeline-card reveal" style="--stage-color: ${stage.color}">
        <button type="button" class="pipeline-card__hit" data-focus="${index}" aria-label="Show ${stage.name} in the 3D pipeline">
          <span class="pipeline-card__num">0${index + 1}</span>
          <span class="pipeline-card__tag">${stage.tag}</span>
          <h3>${stage.name}</h3>
          <p>${stage.detail}</p>
          <span class="pipeline-card__foot">
            <span>${stage.latency}</span>
            <span class="pipeline-card__cue">View in 3D <i aria-hidden="true">↗</i></span>
          </span>
        </button>
      </li>`,
  ).join("");
}

function initReveal() {
  const items = $$(".reveal");
  if (!("IntersectionObserver" in window)) {
    items.forEach((item) => item.classList.add("is-in"));
    return;
  }
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-in");
          observer.unobserve(entry.target);
        }
      });
    },
    { rootMargin: "0px 0px -8% 0px", threshold: 0.12 },
  );
  items.forEach((item) => observer.observe(item));
}

function initNav() {
  const nav = $("#nav");
  const onScroll = () => nav.classList.toggle("is-scrolled", window.scrollY > 24);
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });
}

function initCopy() {
  $$(".copy").forEach((button) => {
    button.addEventListener("click", async () => {
      const value = button.dataset.copy;
      if (!value) return;
      try {
        await navigator.clipboard.writeText(value);
        const original = button.textContent;
        button.textContent = "Copied";
        button.classList.add("is-copied");
        setTimeout(() => {
          button.textContent = original;
          button.classList.remove("is-copied");
        }, 1400);
      } catch {
        button.textContent = "Select the text";
      }
    });
  });
}

function initScene() {
  const canvas = $("#scene-canvas");
  const fallback = $("#scene-fallback");
  let scene = null;
  try {
    scene = new VoiceScene(canvas);
  } catch (error) {
    console.warn("3D scene unavailable:", error);
    canvas.hidden = true;
    fallback.hidden = false;
    return null;
  }

  const kicker = $("#stage-kicker");
  const badge = $("#stage-badge");
  const name = $("#stage-name");
  const detail = $("#stage-detail");
  const latency = $("#stage-latency");
  const output = $("#stage-output");
  const navButtons = $$("#stage-nav button");
  const exploreButton = $("#explore");

  const updateCard = (stage, index) => {
    if (!stage) {
      kicker.textContent = overviewCopy.kicker;
      badge.textContent = overviewCopy.badge;
      name.textContent = overviewCopy.name;
      detail.textContent = overviewCopy.detail;
      latency.textContent = overviewCopy.latency;
      output.textContent = overviewCopy.output;
      navButtons.forEach((button) => button.setAttribute("aria-selected", "false"));
      return;
    }
    kicker.textContent = stage.tag;
    badge.textContent = `0${index + 1} / 05`;
    name.textContent = stage.name;
    detail.textContent = stage.detail;
    latency.textContent = stage.latency;
    output.textContent = stage.output;
    navButtons.forEach((button, i) =>
      button.setAttribute("aria-selected", String(i === index)),
    );
  };

  window.addEventListener("aivoice:stage", (event) => {
    updateCard(event.detail.stage, event.detail.index);
  });

  navButtons.forEach((button) => {
    button.addEventListener("click", () => {
      const index = Number(button.dataset.stage);
      scene.select(index);
    });
  });

  $("#stage-reset")?.addEventListener("click", () => scene.overview());
  exploreButton?.addEventListener("click", () => {
    scene.select(0);
  });

  $$("[data-focus]").forEach((button) => {
    button.addEventListener("click", () => {
      const index = Number(button.dataset.focus);
      window.scrollTo({ top: 0, behavior: "smooth" });
      window.setTimeout(() => scene.select(index), 420);
    });
  });

  return scene;
}

buildPipelineCards();
initNav();
initCopy();
initScene();
initReveal();
