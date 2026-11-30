import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoundedBoxGeometry } from "three/addons/geometries/RoundedBoxGeometry.js";
import { EffectComposer } from "three/addons/postprocessing/EffectComposer.js";
import { RenderPass } from "three/addons/postprocessing/RenderPass.js";
import { UnrealBloomPass } from "three/addons/postprocessing/UnrealBloomPass.js";
import { STAGES } from "./stages.js";

const SPACING = 2.35;
const NODE_Y = 0;

function makeLabel(name, tag, color) {
  const canvas = document.createElement("canvas");
  canvas.width = 512;
  canvas.height = 192;
  const ctx = canvas.getContext("2d");
  ctx.textAlign = "center";
  ctx.fillStyle = "#e8f6ff";
  ctx.font = "600 46px Inter, system-ui, -apple-system, sans-serif";
  ctx.fillText(name, 256, 78);
  ctx.fillStyle = color;
  ctx.font = "500 25px 'JetBrains Mono', ui-monospace, monospace";
  ctx.fillText(tag.toUpperCase(), 256, 126);

  const texture = new THREE.CanvasTexture(canvas);
  texture.colorSpace = THREE.SRGBColorSpace;
  texture.anisotropy = 4;
  const material = new THREE.SpriteMaterial({
    map: texture,
    transparent: true,
    depthWrite: false,
    opacity: 0.94,
  });
  const sprite = new THREE.Sprite(material);
  sprite.scale.set(2.3, 0.86, 1);
  return sprite;
}

function buildIcon(index, color) {
  const material = new THREE.MeshBasicMaterial({ color });
  const group = new THREE.Group();

  if (index === 0) {
    const capsule = new THREE.Mesh(
      new THREE.CapsuleGeometry(0.075, 0.16, 4, 12),
      material,
    );
    const stand = new THREE.Mesh(
      new THREE.TorusGeometry(0.13, 0.012, 6, 24, Math.PI),
      material,
    );
    stand.rotation.set(0, 0, Math.PI);
    stand.position.y = -0.16;
    group.add(capsule, stand);
  } else if (index === 1) {
    for (let i = 0; i < 3; i += 1) {
      const arc = new THREE.Mesh(
        new THREE.TorusGeometry(0.1 + i * 0.06, 0.012, 6, 24, Math.PI),
        material,
      );
      arc.rotation.z = Math.PI / 2;
      group.add(arc);
    }
  } else if (index === 2) {
    const heights = [0.14, 0.3, 0.2, 0.36, 0.16];
    heights.forEach((h, i) => {
      const bar = new THREE.Mesh(
        new THREE.BoxGeometry(0.035, h, 0.035),
        material,
      );
      bar.position.x = (i - 2) * 0.075;
      group.add(bar);
    });
  } else if (index === 3) {
    group.add(
      new THREE.Mesh(new THREE.IcosahedronGeometry(0.19, 0), material),
      new THREE.Mesh(
        new THREE.TorusGeometry(0.28, 0.008, 6, 40),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.5 }),
      ),
    );
    group.children[1].rotation.x = Math.PI / 2.4;
  } else {
    const cone = new THREE.Mesh(
      new THREE.ConeGeometry(0.17, 0.3, 3),
      material,
    );
    cone.rotation.z = -Math.PI / 2;
    cone.position.x = 0.06;
    group.add(cone);
    for (let i = 0; i < 2; i += 1) {
      const wave = new THREE.Mesh(
        new THREE.TorusGeometry(0.24 + i * 0.1, 0.009, 6, 24, Math.PI / 2),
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

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(0x05070f);
    this.scene.fog = new THREE.FogExp2(0x05070f, 0.032);

    this.container = canvas.parentElement;
    const { clientWidth: width, clientHeight: height } = this.container;

    this.camera = new THREE.PerspectiveCamera(
      42,
      Math.max(width, 1) / Math.max(height, 1),
      0.1,
      100,
    );
    this.homePosition = new THREE.Vector3(8.2, 4.7, 9.8);
    this.camera.position.copy(this.homePosition);

    this.renderer = new THREE.WebGLRenderer({
      canvas,
      antialias: true,
      powerPreference: "high-performance",
    });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.75));
    this.renderer.setSize(width, height, false);
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.05;
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;

    this.composer = new EffectComposer(this.renderer);
    this.composer.setSize(width, height);
    this.composer.addPass(new RenderPass(this.scene, this.camera));
    this.bloom = new UnrealBloomPass(
      new THREE.Vector2(width, height),
      0.7,
      0.6,
      0.22,
    );
    this.composer.addPass(this.bloom);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(0, 0.05, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.06;
    this.controls.enablePan = false;
    this.controls.minDistance = 5.5;
    this.controls.maxDistance = 18;
    this.controls.minPolarAngle = 0.55;
    this.controls.maxPolarAngle = 1.45;
    this.controls.autoRotate = !this.reducedMotion;
    this.controls.autoRotateSpeed = 0.45;

    this.clock = new THREE.Clock();
    this.elapsed = 0;
    this.amplitude = 0.5;
    this.idleTimer = 0;

    this.buildLights();
    this.buildPipeline();
    this.buildParticles();
    this.buildWaveRing();
    this.buildEnvironment();
    this.bindEvents();

    this.raycaster = new THREE.Raycaster();
    this.loop = this.loop.bind(this);
    this.renderer.setAnimationLoop(this.loop);
  }

  buildLights() {
    this.scene.add(new THREE.HemisphereLight(0x2a5a7a, 0x04060c, 1.1));
    const key = new THREE.DirectionalLight(0xcdefff, 2.2);
    key.position.set(6, 9, 7);
    this.scene.add(key);
    const cyan = new THREE.PointLight(0x22d3ee, 28, 18, 2);
    cyan.position.set(-6, 2.5, 4);
    this.scene.add(cyan);
    const lime = new THREE.PointLight(0x84cc16, 20, 16, 2);
    lime.position.set(6, -1.5, -3);
    this.scene.add(lime);
  }

  buildPipeline() {
    this.pipeline = new THREE.Group();
    this.scene.add(this.pipeline);
    this.nodes = [];
    this.hitMeshes = [];
    this.cores = [];
    this.rings = [];

    const positions = [];
    const start = -((this.stageCount - 1) * SPACING) / 2;

    STAGES.forEach((stage, index) => {
      const x = start + index * SPACING;
      const position = new THREE.Vector3(x, NODE_Y, Math.sin(index * 1.15) * 0.32);
      positions.push(position);

      const color = new THREE.Color(stage.color);
      const node = new THREE.Group();
      node.position.copy(position);
      node.userData.index = index;
      this.pipeline.add(node);

      const glass = new THREE.Mesh(
        new RoundedBoxGeometry(1.42, 1.42, 0.5, 5, 0.11),
        new THREE.MeshPhysicalMaterial({
          color: 0x0a1220,
          metalness: 0.55,
          roughness: 0.28,
          clearcoat: 1,
          clearcoatRoughness: 0.2,
          transparent: true,
          opacity: 0.9,
          emissive: color,
          emissiveIntensity: 0.06,
        }),
      );
      glass.userData.index = index;
      node.add(glass);
      this.hitMeshes.push(glass);

      const core = new THREE.Mesh(
        new THREE.SphereGeometry(0.34, 24, 24),
        new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity: 0.16,
        }),
      );
      node.add(core);
      this.cores.push(core);

      const ring = new THREE.Mesh(
        new THREE.TorusGeometry(0.62, 0.009, 8, 64),
        new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity: 0.55,
        }),
      );
      node.add(ring);
      this.rings.push(ring);

      const icon = buildIcon(index, stage.color);
      icon.position.z = 0.34;
      node.add(icon);
      node.userData.icon = icon;

      const label = makeLabel(stage.name, stage.tag, stage.color);
      label.position.set(0, 1.22, 0);
      node.add(label);

      this.nodes.push(node);
    });

    this.curve = new THREE.CatmullRomCurve3(positions, false, "catmullrom", 0.4);
    const tube = new THREE.Mesh(
      new THREE.TubeGeometry(this.curve, 220, 0.012, 6, false),
      new THREE.MeshBasicMaterial({
        color: 0x2a6f8a,
        transparent: true,
        opacity: 0.4,
      }),
    );
    this.pipeline.add(tube);

    this.selection = new THREE.Mesh(
      new THREE.TorusGeometry(0.88, 0.014, 8, 80),
      new THREE.MeshBasicMaterial({
        color: 0xffffff,
        transparent: true,
        opacity: 0.85,
      }),
    );
    this.selection.visible = false;
    this.pipeline.add(this.selection);
  }

  buildParticles() {
    this.particleCount = 190;
    const positions = new Float32Array(this.particleCount * 3);
    const colors = new Float32Array(this.particleCount * 3);
    this.particleOffsets = new Float32Array(this.particleCount);
    const cyan = new THREE.Color(0x22d3ee);
    const lime = new THREE.Color(0xa3e635);
    const color = new THREE.Color();

    for (let i = 0; i < this.particleCount; i += 1) {
      this.particleOffsets[i] = Math.random();
      color.copy(cyan).lerp(lime, Math.random() * 0.7);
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
      opacity: 0.95,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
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
    gradient.addColorStop(0, "rgba(255,255,255,1)");
    gradient.addColorStop(0.35, "rgba(255,255,255,0.55)");
    gradient.addColorStop(1, "rgba(255,255,255,0)");
    ctx.fillStyle = gradient;
    ctx.fillRect(0, 0, 64, 64);
    const texture = new THREE.CanvasTexture(canvas);
    texture.colorSpace = THREE.SRGBColorSpace;
    return texture;
  }

  buildWaveRing() {
    const count = 128;
    const radius = 4.35;
    this.waveBars = [];
    this.waveGroup = new THREE.Group();
    this.waveGroup.position.y = -1.42;
    this.scene.add(this.waveGroup);

    const geometry = new THREE.BoxGeometry(0.05, 1, 0.05);
    const cyan = new THREE.Color(0x1b6478);
    const lime = new THREE.Color(0x54803a);

    for (let i = 0; i < count; i += 1) {
      const angle = (i / count) * Math.PI * 2;
      const color = cyan.clone().lerp(lime, (i / count) * 0.8);
      const bar = new THREE.Mesh(
        geometry,
        new THREE.MeshBasicMaterial({
          color,
          transparent: true,
          opacity: 0.62,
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

  buildEnvironment() {
    const grid = new THREE.GridHelper(30, 30, 0x123647, 0x0a1b28);
    grid.position.y = -1.44;
    grid.material.transparent = true;
    grid.material.opacity = 0.5;
    this.scene.add(grid);

    const ringMaterial = new THREE.MeshBasicMaterial({
      color: 0x1d5f78,
      transparent: true,
      opacity: 0.4,
      side: THREE.DoubleSide,
    });
    [2.7, 5.57].forEach((radius) => {
      const ring = new THREE.Mesh(
        new THREE.RingGeometry(radius, radius + 0.012, 128),
        ringMaterial,
      );
      ring.rotation.x = -Math.PI / 2;
      ring.position.y = -1.43;
      this.scene.add(ring);
    });

    const dustGeometry = new THREE.BufferGeometry();
    const dustCount = 420;
    const dustPositions = new Float32Array(dustCount * 3);
    for (let i = 0; i < dustCount; i += 1) {
      dustPositions[i * 3] = (Math.random() - 0.5) * 22;
      dustPositions[i * 3 + 1] = (Math.random() - 0.4) * 9;
      dustPositions[i * 3 + 2] = (Math.random() - 0.5) * 14;
    }
    dustGeometry.setAttribute(
      "position",
      new THREE.BufferAttribute(dustPositions, 3),
    );
    this.dust = new THREE.Points(
      dustGeometry,
      new THREE.PointsMaterial({
        color: 0x2e7d99,
        size: 0.03,
        transparent: true,
        opacity: 0.5,
        depthWrite: false,
      }),
    );
    this.scene.add(this.dust);
  }

  bindEvents() {
    this.onPointerMove = (event) => {
      const rect = this.canvas.getBoundingClientRect();
      this.pointer.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      this.pointer.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;
    };
    this.canvas.addEventListener("pointermove", this.onPointerMove);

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
      if (this.hovered >= 0) {
        this.select(this.hovered, { fromCanvas: true });
      }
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

    document.addEventListener("visibilitychange", () => {
      if (document.hidden) {
        this.renderer.setAnimationLoop(null);
      } else {
        this.clock.getDelta();
        this.renderer.setAnimationLoop(this.loop);
      }
    });
  }

  resize() {
    const width = this.container.clientWidth;
    const height = this.container.clientHeight;
    if (!width || !height) return;
    this.camera.aspect = width / height;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(width, height, false);
    this.composer.setSize(width, height);
  }

  select(index, options = {}) {
    if (index < 0 || index >= this.stageCount) return;
    this.active = index;
    const stage = STAGES[index];
    const node = this.nodes[index];
    this.selection.visible = true;
    this.selection.position.copy(node.position);
    this.selection.material.color.set(stage.color);

    window.dispatchEvent(
      new CustomEvent("aivoice:stage", {
        detail: { index, stage, fromCanvas: Boolean(options.fromCanvas) },
      }),
    );

    const target = node.position.clone();
    const offset = new THREE.Vector3(1.7, 1.35, 4.4);
    this.cameraGoal = {
      position: target.clone().add(offset),
      target: target.clone().setY(0.1),
    };
    this.controls.autoRotate = false;
  }

  overview() {
    this.active = -1;
    this.selection.visible = false;
    this.cameraGoal = {
      position: this.homePosition.clone(),
      target: new THREE.Vector3(0, 0.05, 0),
    };
    this.controls.autoRotate = !this.reducedMotion;
    window.dispatchEvent(
      new CustomEvent("aivoice:stage", { detail: { index: -1, stage: null } }),
    );
  }

  setRunning(running) {
    this.running = running;
  }

  updateParticles(delta) {
    const positions = this.particles.geometry.attributes.position.array;
    const speed = this.running ? 0.055 : 0.008;
    for (let i = 0; i < this.particleCount; i += 1) {
      this.particleOffsets[i] = (this.particleOffsets[i] + delta * speed) % 1;
      const t = this.particleOffsets[i];
      const point = this.curve.getPointAt(t);
      const bob = Math.sin(this.elapsed * 2 + i) * 0.04;
      positions[i * 3] = point.x;
      positions[i * 3 + 1] = point.y + bob;
      positions[i * 3 + 2] = point.z + Math.sin(t * Math.PI * 6 + i) * 0.09;
    }
    this.particles.geometry.attributes.position.needsUpdate = true;
  }

  updateWave() {
    const target = this.running ? 0.85 : 0.16;
    this.amplitude += (target - this.amplitude) * 0.05;
    const time = this.reducedMotion ? 0 : this.elapsed;
    for (let i = 0; i < this.waveBars.length; i += 1) {
      const bar = this.waveBars[i];
      const phase = bar.userData.phase;
      const noise = Math.abs(
        Math.sin(phase * 2.3 + time * 3.1) * Math.cos(phase * 0.7 - time * 1.9),
      );
      const focus =
        this.active >= 0
          ? 0.55 +
            0.45 *
              Math.max(0, 1 - Math.abs(i / this.waveBars.length - this.active / 5))
          : 1;
      bar.scale.y = 0.12 + noise * this.amplitude * 1.5 * focus;
      bar.position.y = bar.scale.y / 2;
    }
  }

  updateNodes(delta) {
    const time = this.reducedMotion ? 0 : this.elapsed;
    for (let i = 0; i < this.nodes.length; i += 1) {
      const node = this.nodes[i];
      const isActive = i === this.active;
      const isHover = i === this.hovered;
      const targetScale = isActive ? 1.1 : isHover ? 1.06 : 1;
      const scale = node.scale.x + (targetScale - node.scale.x) * 0.14;
      node.scale.setScalar(scale);
      node.position.y =
        NODE_Y + Math.sin(time * 1.1 + i * 1.3) * (this.reducedMotion ? 0 : 0.045);

      const core = this.cores[i];
      const coreTarget = isActive ? 0.42 : isHover ? 0.3 : 0.16;
      core.material.opacity += (coreTarget - core.material.opacity) * 0.12;
      const pulse = 1 + Math.sin(time * 2.4 + i) * 0.07;
      core.scale.setScalar(pulse * (isActive ? 1.15 : 1));

      const ring = this.rings[i];
      ring.rotation.x = time * 0.45 + i;
      ring.rotation.y = time * 0.3 + i * 0.6;
      ring.material.opacity = isActive ? 0.95 : 0.45;

      const icon = node.userData.icon;
      if (icon) icon.rotation.y += delta * (this.running ? 0.5 : 0.1);
    }

    if (this.selection.visible) {
      this.selection.rotation.z += delta * 0.6;
      this.selection.rotation.x = Math.PI / 2 + Math.sin(time) * 0.12;
      this.selection.scale.setScalar(1 + Math.sin(time * 2) * 0.04);
      const activeNode = this.nodes[this.active];
      if (activeNode) this.selection.position.copy(activeNode.position);
    }
  }

  hoverTest() {
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const hits = this.raycaster.intersectObjects(this.hitMeshes, false);
    const next = hits.length ? hits[0].object.userData.index : -1;
    if (next !== this.hovered) {
      this.hovered = next;
      this.canvas.style.cursor = next >= 0 ? "pointer" : "grab";
    }
  }

  loop() {
    const delta = Math.min(this.clock.getDelta(), 0.05);
    this.elapsed += delta;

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

    this.selection.visible = this.selection.visible && this.active >= 0;
    this.composer.render();
  }
}
