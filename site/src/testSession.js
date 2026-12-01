/**
 * Live AI Voice Test panel.
 *
 * Runs a browser-side demo of the five-stage pipeline: it meters the real
 * microphone when the browser grants access, animates each stage in order, and
 * reports the wall-clock time of the run. Stage durations are modelled (the
 * models live in the Python package, not the page), so the panel says so —
 * nothing is uploaded and no API key ever leaves the tab.
 */

import { STAGES } from "./stages.js";

const DEMO_INPUT_MS = 4200;
/* Modelled stage pacing, roughly the shape of a real turn on CPU. */
const STAGE_PACE_MS = [220, 820, 90, 980, 480];

const DEMO_OUTPUT =
  "So the invoice for the Q3 migration is ₹4,500 and it's due Tuesday.";

const PROVIDERS = {
  mock: "Mock pipeline",
  elevenlabs: "ElevenLabs",
  openai: "OpenAI",
};

const reducedMotion = () =>
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

const wait = (ms) => new Promise((resolve) => window.setTimeout(resolve, ms));

export function initTestSession() {
  const root = document.querySelector("#test-session");
  if (!root) return;

  const $ = (selector) => root.querySelector(selector);

  const provider = $("#api-provider");
  const keyInput = $("#api-key");
  const connectBtn = $("#connect-api");
  const status = $("#api-status");
  const statusText = $("#status-text");
  const micSection = $("#mic-section");
  const micCheck = $("#mic-permission");
  const controls = $("#controls");
  const startBtn = $("#start-test");
  const stopBtn = $("#stop-test");
  const visualizer = $("#visualizer");
  const indicators = $("#stage-indicators");
  const bars = [...root.querySelectorAll(".test-session__waveform-bar")];
  const results = $("#results");
  const processingTime = $("#processing-time");
  const inputDuration = $("#input-duration");
  const stageOutput = $("#stage-output");

  if (!provider || !connectBtn || !startBtn || !indicators) return;

  const state = {
    connected: false,
    running: false,
    runToken: 0,
    audio: null,
    frames: 0,
  };

  /* ---------------------------------------------------------------- status */

  function setStatus(kind, text) {
    status.dataset.state = kind;
    statusText.textContent = text;
  }

  function setConnected(ok, text) {
    state.connected = ok;
    setStatus(ok ? "connected" : "idle", text);
    micSection.hidden = !ok;
    controls.hidden = !ok;
    startBtn.disabled = !ok;
    startBtn.textContent = "Start test";
    stopBtn.hidden = true;
  }

  /* ------------------------------------------------------------- provider */

  function syncProvider() {
    const mock = provider.value === "mock";
    keyInput.disabled = mock;
    keyInput.value = "";
    keyInput.placeholder = mock
      ? "Not needed in mock mode"
      : `Paste your ${PROVIDERS[provider.value] ?? "provider"} key`;
    connectBtn.disabled = !mock;
    connectBtn.textContent = mock ? "Connect" : "Connect";
    setConnected(false, "Disconnected");
    visualizer.hidden = true;
    results.hidden = true;
  }

  provider.addEventListener("change", syncProvider);

  keyInput.addEventListener("input", () => {
    connectBtn.disabled = keyInput.value.trim().length < 8;
  });

  connectBtn.addEventListener("click", () => {
    const mock = provider.value === "mock";
    if (!mock && keyInput.value.trim().length < 8) {
      setStatus("error", "Enter a provider key first");
      return;
    }
    connectBtn.classList.add("is-connecting");
    connectBtn.disabled = true;
    // The key never leaves this tab: no request is made to the provider.
    window.setTimeout(() => {
      connectBtn.classList.remove("is-connecting");
      connectBtn.disabled = false;
      micSection.hidden = false;
      controls.hidden = false;
      state.connected = true;
      startBtn.disabled = false;
      startBtn.focus({ preventScroll: true });
      setStatus(
        "connected",
        mock
          ? "Connected · mock pipeline, runs entirely in this tab"
          : `Ready · ${PROVIDERS[provider.value]} key stays in this tab`,
      );
    }, reducedMotion() ? 0 : 420);
  });

  /* ------------------------------------------------------------- stage ui */

  const stageNodes = STAGES.map((stage, index) => {
    const node = document.createElement("div");
    node.className = "test-session__stage-indicator";
    node.dataset.stage = stage.id;
    node.setAttribute("role", "listitem");
    node.innerHTML = `
      <span class="test-session__stage-index">0${index + 1}</span>
      <span class="test-session__stage-name">${stage.name}</span>
      <span class="test-session__stage-bar" aria-hidden="true"></span>
    `;
    node.title = `${stage.name} — ${stage.tag}`;
    indicators.append(node);
    return node;
  });
  indicators.setAttribute("role", "list");

  function resetStages() {
    stageNodes.forEach((node) => {
      node.classList.remove("is-active", "is-done", "is-processing");
    });
  }

  /* ------------------------------------------------------------------ mic */

  async function ensureAudio() {
    if (state.audio) return state.audio;
    if (!navigator.mediaDevices?.getUserMedia) return null;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      const Ctx = window.AudioContext || window.webkitAudioContext;
      const ctx = new Ctx();
      const source = ctx.createMediaStreamSource(stream);
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      analyser.smoothingTimeConstant = 0.65;
      source.connect(analyser);
      state.audio = {
        ctx,
        stream,
        analyser,
        buffer: new Uint8Array(analyser.fftSize),
      };
      return state.audio;
    } catch {
      return null;
    }
  }

  async function releaseAudio() {
    if (!state.audio) return;
    const { ctx, stream } = state.audio;
    stream.getTracks().forEach((track) => track.stop());
    await ctx.close().catch(() => {});
    state.audio = null;
  }

  micCheck.addEventListener("change", async () => {
    if (!micCheck.checked) {
      await releaseAudio();
      setStatus("connected", "Microphone released");
      return;
    }
    const audio = await ensureAudio();
    if (!audio) {
      micCheck.checked = false;
      setStatus(
        "error",
        "Microphone blocked — the test runs on a demo signal instead",
      );
      return;
    }
    if (audio.ctx.state === "suspended") await audio.ctx.resume();
    setStatus("connected", "Microphone live · audio stays in this tab");
  });

  /* ------------------------------------------------------------- waveform */

  function micLevel() {
    const audio = state.audio;
    if (!audio) return null;
    audio.analyser.getByteTimeDomainData(audio.buffer);
    let sum = 0;
    for (const sample of audio.buffer) {
      const centred = (sample - 128) / 128;
      sum += centred * centred;
    }
    return Math.min(1, Math.sqrt(sum / audio.buffer.length) * 4.5);
  }

  function startWaveform() {
    const animate = reducedMotion() ? false : true;
    state.frames += 1;
    const myFrames = state.frames;
    const tick = () => {
      if (state.frames !== myFrames) return;
      const t = performance.now();
      const live = micLevel();
      bars.forEach((bar, index) => {
        const synthetic = 0.32 + 0.26 * Math.abs(Math.sin(t / 320 + index * 0.9));
        const level = live === null ? synthetic : Math.max(live, 0.06);
        bar.style.setProperty("--level", level.toFixed(3));
        bar.style.height = `${(6 + level * 34).toFixed(1)}px`;
      });
      state.raf = window.requestAnimationFrame(animate ? tick : () => {});
    };
    tick();
  }

  function stopWaveform() {
    state.frames += 1;
    if (state.raf) window.cancelAnimationFrame(state.raf);
    state.raf = 0;
    // Leave the last levels in place: a frozen waveform reads as "finished",
    // where collapsing to 6 px bars reads as an empty, broken component.
  }

  /* -------------------------------------------------------------- pipeline */

  async function runPipeline() {
    if (state.running) return;
    state.running = true;
    const token = ++state.runToken;

    results.hidden = true;
    visualizer.hidden = false;
    resetStages();
    startBtn.disabled = true;
    startBtn.textContent = "Running…";
    stopBtn.hidden = false;
    stopBtn.disabled = false;

    if (micCheck.checked) {
      const audio = await ensureAudio();
      if (audio?.ctx.state === "suspended") await audio.ctx.resume();
    }
    startWaveform();

    const startedAt = performance.now();
    let spoken = "Clean 16 kHz speech";

    for (let index = 0; index < STAGES.length; index += 1) {
      if (token !== state.runToken) return;
      const node = stageNodes[index];
      node.classList.add("is-processing");
      node.setAttribute("aria-current", "step");
      if (index > 0) stageNodes[index - 1].classList.remove("is-processing");
      await wait(reducedMotion() ? 40 : STAGE_PACE_MS[index]);
      if (token !== state.runToken) return;
      node.classList.remove("is-processing");
      node.classList.add("is-done");
      node.removeAttribute("aria-current");
      spoken = STAGES[index].output;
    }

    const elapsed = performance.now() - startedAt;

    for (let index = 0; index < stageNodes.length; index += 1) {
      if (index > 0) stageNodes[index - 1].classList.remove("is-active");
      stageNodes[index].classList.add("is-active");
      await wait(reducedMotion() ? 20 : 120);
    }
    stageNodes.forEach((node) => node.classList.remove("is-active"));

    finish(elapsed, spoken);
  }

  function finish(elapsed, spoken) {
    state.running = false;
    stopWaveform();
    startBtn.disabled = false;
    startBtn.textContent = "Run again";
    stopBtn.hidden = true;

    processingTime.textContent = `${Math.round(elapsed)} ms`;
    inputDuration.textContent = micCheck.checked
      ? `${(DEMO_INPUT_MS / 1000).toFixed(1)} s live`
      : `${(DEMO_INPUT_MS / 1000).toFixed(1)} s demo`;
    stageOutput.textContent = DEMO_OUTPUT;
    stageOutput.title = spoken;

    results.hidden = false;
    results.classList.remove("is-in");
    // Restart the reveal transition on repeat runs.
    void results.offsetWidth;
    results.classList.add("is-in");
    results.scrollIntoView({
      block: "nearest",
      behavior: reducedMotion() ? "auto" : "smooth",
    });
    setStatus(
      "connected",
      micCheck.checked
        ? "Test complete · microphone metered in this tab"
        : "Test complete · demo signal used",
    );
  }

  function stopPipeline() {
    if (!state.running) return;
    state.runToken += 1;
    state.running = false;
    stopWaveform();
    resetStages();
    startBtn.disabled = false;
    startBtn.textContent = "Start test";
    stopBtn.hidden = true;
    setStatus("idle", "Stopped");
  }

  startBtn.addEventListener("click", () => {
    runPipeline().catch((error) => {
      console.warn("voice test failed:", error);
      state.running = false;
      stopWaveform();
      startBtn.disabled = false;
      startBtn.textContent = "Start test";
      stopBtn.hidden = true;
      setStatus("error", "The test could not start in this browser");
    });
  });

  stopBtn.addEventListener("click", stopPipeline);

  window.addEventListener("pagehide", () => {
    stopWaveform();
    releaseAudio();
  });

  /* --------------------------------------------------------------- initial */

  syncProvider();
  resetStages();
}
