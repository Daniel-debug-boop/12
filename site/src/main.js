import "./style.css";
import { STAGES } from "./stages.js";
import { VoiceScene } from "./scene.js";
import { initTestSession } from "./testSession.js";

const $ = (selector, root = document) => root.querySelector(selector);
const $$ = (selector, root = document) => [...root.querySelectorAll(selector)];
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));

function initReveal() {
  const items = $$(".reveal");
  if (!("IntersectionObserver" in window)) {
    items.forEach((item) => item.classList.add("is-in"));
    return;
  }
  const observer = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry) => {
        if (!entry.isIntersecting) return;
        entry.target.classList.add("is-in");
        observer.unobserve(entry.target);
      });
    },
    { rootMargin: "0px 0px -8% 0px", threshold: 0.1 },
  );
  items.forEach((item) => observer.observe(item));
}

function initNav() {
  const nav = $("#nav");
  const onScroll = () => nav.classList.toggle("is-scrolled", window.scrollY > 20);
  onScroll();
  window.addEventListener("scroll", onScroll, { passive: true });
}

function initNavMenu() {
  const nav = $("#nav");
  const toggle = $("#nav-toggle");
  const menu = $("#nav-menu");
  if (!nav || !toggle || !menu) return;

  const setOpen = (open) => {
    nav.classList.toggle("is-open", open);
    toggle.setAttribute("aria-expanded", String(open));
    toggle.setAttribute(
      "aria-label",
      open ? "Close navigation menu" : "Open navigation menu",
    );
  };
  const isOpen = () => nav.classList.contains("is-open");

  toggle.addEventListener("click", () => setOpen(!isOpen()));
  menu.addEventListener("click", (event) => {
    if (event.target.closest("a")) setOpen(false);
  });
  document.addEventListener("keydown", (event) => {
    if (event.key !== "Escape" || !isOpen()) return;
    setOpen(false);
    toggle.focus();
  });
  document.addEventListener("pointerdown", (event) => {
    if (isOpen() && !nav.contains(event.target)) setOpen(false);
  });

  // The panel only exists below 560 px; widening the window must not leave the
  // document in the "open" state behind a desktop row of links.
  const desktop = window.matchMedia("(min-width: 561px)");
  const close = () => setOpen(false);
  if (desktop.addEventListener) desktop.addEventListener("change", close);
  else desktop.addListener(close);
}

/**
 * Slow aurora that leans toward the pointer.
 *
 * Sets four CSS variables that body::before paints as radial gradients. The
 * position is eased toward the cursor, and the animation loop is cancelled as
 * soon as it converges — an idle page must not keep scheduling frames just to
 * repaint a gradient that is no longer moving. A pointer move (or the tab
 * becoming visible again) restarts it.
 *
 * Skipped for touch and reduced motion: there is no cursor to follow, and a
 * permanently animating background is what that preference asks us not to do.
 */
function initAmbient() {
  const root = document.documentElement;
  const fine = window.matchMedia("(pointer: fine)").matches;
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (!fine || reduce) return;

  const EASE = 0.08;
  const SETTLE = 0.0004; // 0.04% of the viewport: below one device pixel

  let targetX = 0.5;
  let targetY = 0.35;
  let x = targetX;
  let y = targetY;
  let frame = 0;

  const paint = () => {
    root.style.setProperty("--mx", `${(x * 100).toFixed(2)}%`);
    root.style.setProperty("--my", `${(y * 100).toFixed(2)}%`);
    root.style.setProperty("--nx", `${((1 - x) * 100).toFixed(2)}%`);
    root.style.setProperty("--ny", `${((1 - y) * 100).toFixed(2)}%`);
  };

  const step = () => {
    frame = 0;
    x += (targetX - x) * EASE;
    y += (targetY - y) * EASE;
    paint();
    if (Math.abs(targetX - x) < SETTLE && Math.abs(targetY - y) < SETTLE) {
      x = targetX;
      y = targetY;
      paint();
      return; // settled: no frame scheduled, nothing repaints
    }
    frame = window.requestAnimationFrame(step);
  };

  const kick = () => {
    if (frame || document.hidden) return;
    frame = window.requestAnimationFrame(step);
  };

  window.addEventListener(
    "pointermove",
    (event) => {
      targetX = event.clientX / window.innerWidth;
      targetY = event.clientY / window.innerHeight;
      kick();
    },
    { passive: true },
  );
  document.addEventListener("visibilitychange", kick);

  paint();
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
        window.setTimeout(() => {
          button.textContent = original;
          button.classList.remove("is-copied");
        }, 1400);
      } catch {
        button.textContent = "Select it";
      }
    });
  });
}

function initCursor() {
  const cursor = $("#cursor");
  if (!cursor || !window.matchMedia("(pointer: fine)").matches) return;
  let targetX = -100;
  let targetY = -100;
  let x = -100;
  let y = -100;
  let visible = false;

  const labels = (element) => {
    if (!element) return null;
    if (element.closest(".scene")) return "Drag";
    if (element.closest(".copy")) return "Copy";
    if (element.closest(".stage-nav button")) return "Inspect";
    if (element.closest("a, button")) return "Open";
    return null;
  };

  document.addEventListener("pointermove", (event) => {
    targetX = event.clientX;
    targetY = event.clientY;
    if (!visible) {
      visible = true;
      cursor.classList.add("is-visible");
    }
    const label = labels(event.target);
    cursor.classList.toggle("is-link", label !== null && label !== "Drag");
    cursor.firstElementChild.textContent = label || "Drag";
  });

  document.addEventListener("pointerleave", () => {
    visible = false;
    cursor.classList.remove("is-visible");
  });

  const tick = () => {
    x += (targetX - x) * 0.18;
    y += (targetY - y) * 0.18;
    cursor.style.left = `${x.toFixed(1)}px`;
    cursor.style.top = `${y.toFixed(1)}px`;
    requestAnimationFrame(tick);
  };
  tick();
}

function initStickyStages() {
  const container = $(".stages-scroll");
  const word = $("#stages-word");
  const indexLabel = $("#stages-index");
  const copy = $("#stages-copy");
  const meta = $("#stages-meta");
  if (!container || !word) return;

  let current = -1;
  let swapTimer = 0;

  const apply = (index) => {
    if (index === current) return;
    current = index;
    const stage = STAGES[index];
    word.classList.add("is-swapping");
    window.clearTimeout(swapTimer);
    swapTimer = window.setTimeout(() => {
      word.textContent = stage.name.toUpperCase();
      indexLabel.textContent = `0${index + 1} / 0${STAGES.length}`;
      copy.textContent = stage.detail;
      meta.textContent = `${stage.tag} · ${stage.latency} · ${stage.output}`;
      word.classList.remove("is-swapping");
    }, 140);
  };

  const update = () => {
    const rect = container.getBoundingClientRect();
    const distance = container.offsetHeight - window.innerHeight;
    if (distance <= 0) return;
    const progress = clamp(-rect.top / distance, 0, 0.9999);
    apply(Math.floor(progress * STAGES.length));
  };

  update();
  window.addEventListener("scroll", update, { passive: true });
  window.addEventListener("resize", update);
}

function initScene() {
  const canvas = $("#scene-canvas");
  const fallback = $("#scene-fallback");
  if (!canvas) return null;

  let scene = null;
  try {
    scene = new VoiceScene(canvas);
  } catch (error) {
    console.warn("3D scene unavailable:", error);
    canvas.hidden = true;
    fallback.hidden = false;
    return null;
  }

  const detail = $("#stage-detail");
  const buttons = $$("#stage-nav button");

  window.addEventListener("aivoice:stage", (event) => {
    const { index, stage } = event.detail;
    if (!stage) {
      detail.innerHTML =
        '<span class="stage-detail__tag">Pipeline overview</span>One uninterrupted thought, from microphone to virtual microphone.';
      buttons.forEach((button) => button.setAttribute("aria-selected", "false"));
      return;
    }
    detail.innerHTML = `<span class="stage-detail__tag">0${index + 1} ${stage.tag}</span>${stage.detail}`;
    buttons.forEach((button, i) =>
      button.setAttribute("aria-selected", String(i === index)),
    );
  });

  buttons.forEach((button) => {
    button.addEventListener("click", () => {
      scene.select(Number(button.dataset.stage));
    });
  });

  const sound = $("#sound");
  if (sound) {
    sound.addEventListener("click", () => {
      const running = sound.getAttribute("aria-pressed") !== "true";
      sound.setAttribute("aria-pressed", String(running));
      scene.setRunning(running);
    });
  }

  return scene;
}

initNav();
initNavMenu();
initCopy();
initCursor();
initStickyStages();
initScene();
initReveal();
initAmbient();
initTestSession();

// Tells the head script that the module graph booted, so the no-JS safety
// timeout leaves the reveal animations enabled.
document.documentElement.classList.add("revealed");
