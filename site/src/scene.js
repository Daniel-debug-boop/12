import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { STAGES } from "./stages.js";

const SPACING = 2.35;
const INK = 0x022016;
const CREAM = 0xf7f6f2;
const YELLOW = 0xf6e016;
const PEACH = 0xeed6c8;

function roundedRect(ctx, x, y, width, height, radius) {
  ctx.beginPath();
  ctx.moveTo(x + radius, y);
  ctx.arcTo(x + width, y, x + width, y + height, radius);
  ctx.arcTo(x + width, y + height, x, y + height, radius);
  ctx.arcTo(x, y + height, x, y, radius);
  ctx.arcTo(x, y, x + width, y, radius);
  ctx.closePath();
}

function makeLabel(name, tag) {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 208;
  const ctx = canvas.getContext("2d");

  ctx.fillStyle = "rgba(247,246,242,0.92)";
  roundedRect(ctx, 16, 18, 480, 172, 18);
  ctx.fill();
  ctx.strokeStyle = "rgba(2,32,22,0.16)";
  ctx.lineWidth = 2;
  ctx.stroke();

  ctx.textAlign = "center";
  ctx.fillStyle = "#022016";
  ctx.font = "500 50px 'Helvetica Neue', Helvetica, Arial, sans-serif";
  ctx.fillText(name, 256, 92);
  ctx.fillStyle = "#0b5c43";
  ctx.font = "500 24px ui-monospace, SFMono-Regular, Menlo, monospace";
  ctx.fillText(tag.toUpperCase(), 256, 142);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthWrite: false,
    opacity: 0,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(2.45, 0.99, 1);
  return sprite;
}

function buildIcon(index, material) {
  const group = new THREE.Group();

  if (index === 0) {
    const capsule = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.075, 0.16, 4, 12),
      material,
    );
    const stand = new THREE.Mesh(
      new THREE.TorusGeometry(0.14, 0.014, 6, 24, Math.PI),
      material,
    );
    stand.rotation.set(0, 0, Math.PI);
    stand.position.y = -0.17;
    group.add(capsule, stand);
  } else if (index === 1) {
    for (let i = 0; i < 3; i += 1) {
      const arc = new THREE.Mesh(
        new THREE.TorusGeometry(0.1 + i * 0.06, 0.014, 6, 24, Math.PI),
        material,
      );
      arc.rotation.z = Math.PI / 2;
      group.add(arc);
    }
  } else if (index === 2) {
    [0.14, 0.3, 0.2, 0.36, 0.16].forEach((height, i) => {
      const bar = new THREE.Mesh(
        new THREE.BoxGeometry(0.04, height, 0.04),
        material,
      );
      bar.position.x = (i - 2) * 0.078;
      group.add(bar);
    });
  } else if (index === 3) {
    group.add(new THREE.Mesh(new THREE.IcosahedronGeometry(0.19, 0), material));
    const orbit = new THREE.Mesh(
      new THREE.TorusGeometry(0.29, 0.009, 6, 40),
      material,
    );
    orbit.rotation.x = Math.PI / 2.4;
    group.add(orbit);
  } else {
    const cone = new THREE.Mesh(new THREE.ConeGeometry(0.17, 0.3, 3), material);
    cone.rotation.z = -Math.PI / 2;
    cone.position.x = 0.06;
    group.add(cone);
    for (let i = 0; i < 2; i += 1) {
      const wave = new THREE.Mesh(
        new THREE.TorusGeometry(0.24 + i * 0.1, 0.011, 6, 24, Math.PI / 2),
        material,
      );
      wave.rotation.z = -Math.PI / 4;
      wave.position.x = -0.02;
      group.add(wave);
    }
  }
  return group;
}

export class VoiceScene {
  constructor(canvas) {
    this.canvas = canvas;
    this.stageCount = STAGES.length;
    this.reducedMotion = window.matchMedia(
      "(prefers-reduced-motion: reduce)",
    ).matches;
    this.active = -1;
    this.hovered = -1;
    this.running = true;
    this.pointer = new THREE.Vector2(-10, -10);
    this.cameraGoal = null;
    this.pointerDown = null;
    this.container = canvas.parentElement;

    this.scene = new THREE.Scene();

    const width = this.container.clientWidth || window.innerWidth;
    const height = this.container.clientHeight || window.innerHeight;

    this.camera = new THREE.PerspectiveCamera(
      40,
      width / height,
      0.1,
      100,
    );
    this.homePosition = new THREE.Vector3(8.7, 4.7, 10.3);
    this.homeTarget = new THREE.Vector3(0, 0.55, 0);
    this.camera.position.copy(this.homePosition);

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      alpha: true,
      powerPreference: "high-performance",
    });
    // 1.75 is the point where extra pixels stop being visible on a phone or a
    // laptop screen but still cost a full extra frame of software-GL work.
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 1.75));
    this.renderer.setSize(width, height, false);
    this.renderer.setClearColor(0x000000, 0);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFSoftShadowMap;

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.copy(this.homeTarget);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.enablePan = false;
    this.controls.minDistance = 6;
    this.controls.maxDistance = 19;
    this.controls.minPolarAngle = 0.6;
    this.controls.maxPolarAngle = 1.48;
    this.controls.autoRotate = !this.reducedMotion;
    this.controls.autoRotateSpeed = 0.35;

    this.clock = new THREE.Clock();
    this.elapsed = 0;
    this.amplitude = 0.4;
    this.idleTimer = 0;
    this.visible = true;
    this.loopActive = true;
    this.frameInterval = 1 / 60;
    this.sinceRender = 0;
    this.frameSamples = [];
    this.qualityReduced = false;

    this.buildLights();
    this.buildPipeline();
    this.buildAccents();
    this.buildParticles();
    this.buildWaveRing();
    this.buildGround();
    this.bindEvents();

    this.raycaster = new THREE.Raycaster();
    this.loop = this.loop.bind(this);
    this.renderer.setAnimationLoop(this.loop);
  }

  buildLights() {
    this.scene.add(new THREE.HemisphereLight(0xfffdf6, 0x7d8f84, 1.5));
    const key = new THREE.DirectionalLight(0xfff7e8, 2.1);
    key.position.set(6, 9, 7);
    key.castShadow = true;
    key.shadow.mapSize.set(1024, 1024);
    key.shadow.camera.left = -8;
    key.shadow.camera.right = 8;
    key.shadow.camera.top = 8;
    key.shadow.camera.bottom = -8;
    key.shadow.bias = -0.0015;
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0xcfe6d9, 0.7);
    fill.position.set(-7, 3, -4);
    this.scene.add(fill);
  }

  buildPipeline() {
    this.pipeline = new THREE.Group();
    this.scene.add(this.pipeline);
    this.nodes = [];
    this.hitMeshes = [];
    this.cores = [];
    this.rings = [];
    this.labels = [];

    const positions = [];
    const start = -((this.stageCount - 1) * SPACING) / 2;

    const bodyMaterial = new THREE.MeshStandardMaterial({
      color: CREAM,
      roughness: 0.52,
      metalness: 0.02,
    });
    const inkMaterial = new THREE.MeshStandardMaterial({
      color: INK,
      roughness: 0.45,
      metalness: 0.05,
    });

    STAGES.forEach((stage, index) => {
      const x = start + index * SPACING;
      const position = new THREE.Vector3(
        x,
        0,
        Math.sin(index * 1.15) * 0.3,
      );
      positions.push(position);

      const node = new THREE.Group();
      node.position.copy(position);
      node.userData.index = index;
      this.pipeline.add(node);

      const geometry = new RoundedBoxGeometry(1.42, 1.42, 0.5, 5, 0.06);
      const body = new THREE.Mesh(geometry, bodyMaterial);
      body.castShadow = true;
      body.receiveShadow = true;
      body.userData.index = index;
      node.add(body);
      this.hitMeshes.push(body);

      const edges = new THREE.LineSegments(
        new THREE.EdgesGeometry(geometry, 20),
        new THREE.LineBasicMaterial({
          color: INK,
          transparent: true,
          opacity: 0.22,
        }),
      );
      node.add(edges);

      const core = new THREE.Mesh(
        new THREE.SphereGeometry(0.3, 24, 24),
        new THREE.MeshStandardMaterial({
          color: YELLOW,
          roughness: 0.35,
          emissive: YELLOW,
          emissiveIntensity: 0.08,
        }),
      );
      core.position.z = 0.16;
      node.add(core);
      this.cores.push(core);

      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(0.62, 0.008, 8, 64),
        new THREE.MeshBasicMaterial({
          color: INK,
          transparent: true,
          opacity: 0.3,
        }),
      );
      node.add(ring);
      this.rings.push(ring);

      const icon = buildIcon(index, inkMaterial);
      icon.position.z = 0.42;
      node.add(icon);
      node.userData.icon = icon;

      const label = makeLabel(stage.name, stage.tag);
      label.position.set(0, 1.26, 0);
      node.add(label);
      this.labels.push(label);

      this.nodes.push(node);
    });

    this.curve = new THREE.CatmullRomCurve3(
      positions,
      false,
      "catmullrom",
      0.4,
    );
    const tube = new THREE.Mesh(
      new THREE.TubeGeometry(this.curve, 200, 0.008, 6, false),
      new THREE.MeshBasicMaterial({
        color: INK,
        transparent: true,
        opacity: 0.28,
      }),
    );
    this.pipeline.add(tube);

    this.selection = new THREE.Mesh(
      new THREE.TorusGeometry(0.9, 0.012, 8, 80),
      new THREE.MeshBasicMaterial({
        color: INK,
        transparent: true,
        opacity: 0.8,
      }),
    );
    this.selection.visible = false;
    this.pipeline.add(this.selection);
  }

  buildAccents() {
    const specs = [
      { color: YELLOW, size: 0.52, position: [-5.6, 1.15, 1.3] },
      { color: PEACH, size: 0.3, position: [5.4, 1.5, 1.1] },
      { color: 0x0b5c43, size: 0.2, position: [4.1, -1.15, 1.7] },
      { color: 0xffffff, size: 0.12, position: [-4.3, -1.0, 1.9] },
    ];
    this.accents = specs.map((spec, index) => {
      const mesh = new THREE.Mesh(
        new THREE.SphereGeometry(spec.size, 40, 40),
        new THREE.MeshStandardMaterial({
          color: spec.color,
          roughness: 0.32,
          metalness: 0.05,
        }),
      );
      mesh.position.set(...spec.position);
      mesh.castShadow = true;
      mesh.userData.origin = mesh.position.clone();
      mesh.userData.phase = index * 1.7;
      this.scene.add(mesh);
      return mesh;
    });
  }

  buildParticles() {
    this.particleCount = 150;
    const positions = new Float32Array(this.particleCount * 3);
    const colors = new Float32Array(this.particleCount * 3);
    this.particleOffsets = new Float32Array(this.particleCount);
    const ink = new THREE.Color(INK);
    const green = new THREE.Color(0x0b5c43);
    const color = new THREE.Color();

    for (let i = 0; i < this.particleCount; i += 1) {
      this.particleOffsets[i] = Math.random();
      color.copy(ink).lerp(green, Math.random());
      colors[i * 3] = color.r;
      colors[i * 3 + 1] = color.g;
      colors[i * 3 + 2] = color.b;
    }

    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute("position", new THREE.BufferAttribute(positions, 3));
    geometry.setAttribute("color", new THREE.BufferAttribute(colors, 3));
    const material = new THREE.PointsMaterial({
      size: 0.055,
      vertexColors: true,
      transparent: true,
      opacity: 0.65,
      depthWrite: false,
      map: this.dotTexture(),
    });
    this.particles = new THREE.Points(geometry, material);
    this.particles.frustumCulled = false;
    this.scene.add(this.particles);
  }

  dotTexture() {
    const canvas = document.createElement("canvas");
    canvas.width = 64;
    canvas.height = 64;
    const ctx = canvas.getContext("2d");
    const gradient = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
    gradient.addColorStop(0, "rgba(2,32,22,1)");
    gradient.addColorStop(0.4, "rgba(2,32,22,0.5)");
    gradient.addColorStop(1, "rgba(2,32,22,0)");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 64, 64);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    return texture;
  }

  buildWaveRing() {
    const count = 96;
    const radius = 4.5;
    this.waveBars = [];
    this.waveGroup = new THREE.Group();
    this.waveGroup.position.y = -1.4;
    this.scene.add(this.waveGroup);

    const geometry = new THREE.BoxGeometry(0.035, 1, 0.035);
    for (let i = 0; i < count; i += 1) {
      const angle = (i / count) * Math.PI * 2;
      const bar = new THREE.Mesh(
        geometry,
        new THREE.MeshBasicMaterial({
          color: INK,
          transparent: true,
          opacity: 0.22,
        }),
      );
      bar.position.set(
        Math.cos(angle) * radius,
        0.5,
        Math.sin(angle) * radius,
      );
      bar.rotation.y = -angle;
      bar.userData.phase = i * 0.37;
      this.waveBars.push(bar);
      this.waveGroup.add(bar);
    }
  }

  buildGround() {
    const shadow = new THREE.Mesh(
      new THREE.PlaneGeometry(40, 40),
      new THREE.ShadowMaterial({ color: INK, opacity: 0.1 }),
    );
    shadow.rotation.x = -Math.PI / 2;
    shadow.position.y = -1.46;
    shadow.receiveShadow = true;
    this.scene.add(shadow);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(3.4, 3.41, 128),
      new THREE.MeshBasicMaterial({
        color: INK,
        transparent: true,
        opacity: 0.13,
        side: THREE.DoubleSide,
      }),
    );
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = -1.45;
    this.scene.add(ring);
  }

  bindEvents() {
    this.canvas.addEventListener("pointermove", (event) => {
      const rect = this.canvas.getBoundingClientRect();
      this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    });

    this.canvas.addEventListener("pointerdown", (event) => {
      this.pointerDown = { x: event.clientX, y: event.clientY };
      this.idleTimer = 0;
    });

    this.canvas.addEventListener("pointerup", (event) => {
      if (!this.pointerDown) return;
      const dx = event.clientX - this.pointerDown.x;
      const dy = event.clientY - this.pointerDown.y;
      this.pointerDown = null;
      if (Math.hypot(dx, dy) > 6) return;
      if (this.hovered >= 0) this.select(this.hovered);
    });

    this.controls.addEventListener("start", () => {
      this.cameraGoal = null;
      this.idleTimer = 0;
      this.controls.autoRotate = false;
    });
    this.controls.addEventListener("end", () => {
      this.idleTimer = 0;
    });

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(this.container);

    // A background canvas must not render: the hero scene is 300-560 px tall
    // and every frame costs a full WebGL pass (software GL on a VM pegs a core).
    // Stop the loop when it scrolls away or the tab is hidden, resume on return.
    document.addEventListener("visibilitychange", () => {
      this.setLoopActive(this.visible && !document.hidden);
    });

    if ("IntersectionObserver" in window) {
      this.visibility = new IntersectionObserver(
        ([entry]) => {
          this.visible = entry.isIntersecting;
          this.setLoopActive(this.visible && !document.hidden);
        },
        { threshold: 0.01 },
      );
      this.visibility.observe(this.container);
    }
  }

  resize() {
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (!width || !height) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
  }

  select(index) {
    if (index < 0 || index >= this.stageCount) return;
    this.active = index;
    const stage = STAGES[index];
    const node = this.nodes[index];
    this.selection.visible = true;
    this.selection.position.copy(node.position);

    window.dispatchEvent(
      new CustomEvent("aivoice:stage", { detail: { index, stage } }),
    );

    const target = node.position.clone();
    this.cameraGoal = {
      position: target.clone().add(new THREE.Vector3(1.7, 1.35, 4.6)),
      target: target.clone().setY(0.2),
    };
    this.controls.autoRotate = false;
  }

  overview() {
    this.active = -1;
    this.selection.visible = false;
    this.cameraGoal = {
      position: this.homePosition.clone(),
      target: this.homeTarget.clone(),
    };
    this.controls.autoRotate = !this.reducedMotion;
    window.dispatchEvent(
      new CustomEvent("aivoice:stage", { detail: { index: -1, stage: null } }),
    );
  }

  setRunning(running) {
    this.running = running;
    if (running) this.setLoopActive(this.visible && !document.hidden);
  }

  /** Start or stop the render loop without rebuilding the scene. */
  setLoopActive(active) {
    if (this.loopActive === active) return;
    this.loopActive = active;
    if (active) {
      this.clock.getDelta(); // drop the time spent paused
      this.renderer.setAnimationLoop(this.loop);
    } else {
      this.renderer.setAnimationLoop(null);
    }
  }

  updateParticles(delta) {
    const positions = this.particles.geometry.attributes.position.array;
    const speed = this.running ? 0.05 : 0.008;
    for (let i = 0; i < this.particleCount; i += 1) {
      this.particleOffsets[i] = (this.particleOffsets[i] + delta * speed) % 1;
      const t = this.particleOffsets[i];
      const point = this.curve.getPointAt(t);
      positions[i * 3] = point.x;
      positions[i * 3 + 1] = point.y + Math.sin(this.elapsed * 2 + i) * 0.04;
      positions[i * 3 + 2] =
        point.z + Math.sin(t * Math.PI * 6 + i) * 0.08;
    }
    this.particles.geometry.attributes.position.needsUpdate = true;
  }

  updateWave() {
    const target = this.running ? 0.85 : 0.12;
    this.amplitude += (target - this.amplitude) * 0.05;
    const time = this.reducedMotion ? 0 : this.elapsed;
    for (let i = 0; i < this.waveBars.length; i += 1) {
      const bar = this.waveBars[i];
      const phase = bar.userData.phase;
      const noise = Math.abs(
        Math.sin(phase * 2.3 + time * 3) * Math.cos(phase * 0.7 - time * 1.8),
      );
      bar.scale.y = 0.1 + noise * this.amplitude * 0.7;
      bar.position.y = bar.scale.y / 2;
    }
  }

  updateNodes(delta) {
    const time = this.reducedMotion ? 0 : this.elapsed;
    for (let i = 0; i < this.nodes.length; i += 1) {
      const node = this.nodes[i];
      const isActive = i === this.active;
      const isHover = i === this.hovered;
      const targetScale = isActive ? 1.08 : isHover ? 1.045 : 1;
      const scale = node.scale.x + (targetScale - node.scale.x) * 0.14;
      node.scale.setScalar(scale);
      node.position.y =
        0 + Math.sin(time * 1.1 + i * 1.3) * (this.reducedMotion ? 0 : 0.04);

      const core = this.cores[i];
      const coreTarget = isActive ? 1.18 : isHover ? 1.1 : 1;
      core.scale.setScalar(
        coreTarget + Math.sin(time * 2.2 + i) * (this.reducedMotion ? 0 : 0.03),
      );

      const ring = this.rings[i];
      ring.rotation.x = time * 0.4 + i;
      ring.rotation.y = time * 0.25 + i * 0.6;
      ring.material.opacity = isActive ? 0.7 : 0.22;

      const label = this.labels[i];
      const labelTarget = isActive || isHover ? 1 : 0;
      label.material.opacity += (labelTarget - label.material.opacity) * 0.12;

      const icon = node.userData.icon;
      if (icon) icon.rotation.y += delta * (this.running ? 0.35 : 0.08);
    }

    if (this.selection.visible) {
      this.selection.rotation.z += delta * 0.5;
      this.selection.rotation.x = Math.PI / 2 + Math.sin(time) * 0.1;
      this.selection.scale.setScalar(1 + Math.sin(time * 2) * 0.03);
      const activeNode = this.nodes[this.active];
      if (activeNode) this.selection.position.copy(activeNode.position);
    }

    this.accents.forEach((mesh) => {
      const { origin, phase } = mesh.userData;
      mesh.position.y = origin.y + Math.sin(time * 0.8 + phase) * 0.14;
      mesh.position.x = origin.x + Math.cos(time * 0.55 + phase) * 0.06;
      mesh.rotation.y += delta * 0.2;
    });
  }

  hoverTest() {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.hitMeshes, false);
    const next = hits.length ? hits[0].object.userData.index : -1;
    if (next !== this.hovered) {
      this.hovered = next;
      this.canvas.style.cursor = next >= 0 ? "pointer" : "grab";
      document.body.classList.toggle("over-stage", next >= 0);
    }
  }

  /**
   * Drop to 30 fps and 1x pixel ratio once the first frames prove the GPU
   * cannot hold 60. Software GL (VMs, remote desktops, no-GPU laptops) is the
   * common case, and at 60 fps it starves the main thread the page needs for
   * scroll, hover and input.
   */
  adaptQuality(delta) {
    if (this.qualityReduced) return;
    this.frameSamples.push(delta);
    if (this.frameSamples.length < 30) return;
    const average = this.frameSamples.reduce((sum, value) => sum + value, 0) /
      this.frameSamples.length;
    this.frameSamples.length = 0;
    if (average <= 0.026) return;
    this.qualityReduced = true;
    this.frameInterval = 1 / 30;
    this.renderer.setPixelRatio(1);
    this.resize();
  }

  loop() {
    const delta = Math.min(this.clock.getDelta(), 0.05);
    this.elapsed += delta;
    this.adaptQuality(delta);
    this.sinceRender += delta;
    if (this.sinceRender < this.frameInterval) return;
    this.sinceRender = 0;

    if (this.cameraGoal) {
      this.camera.position.lerp(this.cameraGoal.position, 0.055);
      this.controls.target.lerp(this.cameraGoal.target, 0.055);
      if (this.camera.position.distanceTo(this.cameraGoal.position) < 0.03) {
        this.cameraGoal = null;
        this.idleTimer = 0;
      }
    } else if (!this.reducedMotion) {
      this.idleTimer += delta;
      if (this.idleTimer > 5 && this.active < 0) {
        this.controls.autoRotate = true;
      }
    }

    this.hoverTest();
    this.updateParticles(delta);
    this.updateWave();
    this.updateNodes(delta);
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
