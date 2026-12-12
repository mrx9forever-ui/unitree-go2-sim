import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import loadMujoco from '@mujoco/mujoco';
import { PolicyController } from './policy.js';

// MuJoCo geom type enum
const GEOM_PLANE = 0;
const GEOM_HFIELD = 1;
const GEOM_SPHERE = 2;
const GEOM_CAPSULE = 3;
const GEOM_ELLIPSOID = 4;
const GEOM_CYLINDER = 5;
const GEOM_BOX = 6;
const GEOM_MESH = 7;

const COLLISION_GROUP = 3;

const MODEL_BASE = '/models/unitree_go2/';
const MODEL_ASSETS = [
  'go2.xml',
  'assets/base_0.obj',
  'assets/base_1.obj',
  'assets/base_2.obj',
  'assets/base_3.obj',
  'assets/base_4.obj',
  'assets/hip_0.obj',
  'assets/hip_1.obj',
  'assets/thigh_0.obj',
  'assets/thigh_1.obj',
  'assets/thigh_mirror_0.obj',
  'assets/thigh_mirror_1.obj',
  'assets/calf_0.obj',
  'assets/calf_1.obj',
  'assets/calf_mirror_0.obj',
  'assets/calf_mirror_1.obj',
  'assets/foot.obj',
];

const MAX_VX = 1.0;
const MAX_VY = 0.5;
const MAX_YAW = 1.0;

// State
let mujoco = null;
let model = null;
let data = null;
let policyCfg = null;
let policyBytes = null;
let externalData = [];
let cachedOrt = null;
let cachedSession = null;
let controller = null;

let scene, camera, renderer, controls;
let worldGroup = null;
let bodyNodes = [];
let keyLight = null;
let ambientLight = null;
let hemiLight = null;
let fillLight = null;
let floorMesh = null;
let skyDome = null;
let pushArrow = null;
let pushArrowTimer = 0;

let isDark = true;
let followCam = true;
let uiHidden = false;
let currentTerrain = 'flat'; // 'flat' | 'obstacles'
let currentViewIndex = 0;
const VIEW_PRESETS = [
  { name: 'Iso', offset: new THREE.Vector3(1.15, -1.35, 0.72) },
  { name: 'Cạnh', offset: new THREE.Vector3(0.05, -1.65, 0.42) },
  { name: 'Trước', offset: new THREE.Vector3(1.65, 0.0, 0.48) },
  { name: 'Trên', offset: new THREE.Vector3(0.01, -0.35, 2.05) },
];

// Simulation timing
let physicsDt = 0.002;
let decimation = 10;
let simAccum = 0;
let stepCount = 0;
let lastTime = performance.now();
let lastRobotPos = new THREE.Vector3(0, 0, 0.28);
let lastTelemetryUpdate = 0;
let isResetting = false;

// Input state (keyboard + touch joystick + turn buttons)
const keys = Object.create(null);
const touchInput = { vx: 0, vy: 0, yawLeft: false, yawRight: false };

// DOM refs
const els = {};

function cacheDom() {
  els.container = document.getElementById('canvas-container');
  els.loading = document.getElementById('loading-overlay');
  els.loadingText = document.getElementById('loading-text');
  els.hudPill = document.getElementById('hud-pill');
  els.statusDot = document.getElementById('status-dot');
  els.statusTitle = document.getElementById('status-title');
  els.telemetryLine = document.getElementById('telemetry-line');
  els.btnTheme = document.getElementById('btn-theme');
  els.btnFollow = document.getElementById('btn-follow');
  els.btnHideUi = document.getElementById('btn-hide-ui');
  els.btnView = document.getElementById('btn-view');
  els.btnMode = document.getElementById('btn-mode');
  els.btnTerrain = document.getElementById('btn-terrain');
  els.btnPush = document.getElementById('btn-push');
  els.btnReset = document.getElementById('btn-reset');
  els.btnYawL = document.getElementById('btn-yaw-left');
  els.btnYawR = document.getElementById('btn-yaw-right');
  els.joystickZone = document.getElementById('joystick-zone');
  els.joystickKnob = document.getElementById('joystick-knob');
  els.toast = document.getElementById('toast-msg');
}

let toastTimer = null;
function showToast(msg) {
  if (!els.toast) return;
  els.toast.textContent = msg;
  els.toast.classList.add('visible');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('visible'), 1800);
}

// ---------------------------------------------------------------------------
// Studio Environment (Procedural PMREM + Sky + Grid Floor)
// ---------------------------------------------------------------------------

function createProceduralEnv() {
  const pmrem = new THREE.PMREMGenerator(renderer);
  const envScene = new THREE.Scene();
  envScene.background = new THREE.Color(isDark ? 0x162235 : 0xcbd8e6);

  const l1 = new THREE.Mesh(
    new THREE.PlaneGeometry(10, 10),
    new THREE.MeshBasicMaterial({ color: 0xffffff, side: THREE.DoubleSide })
  );
  l1.position.set(4, -4, 6);
  l1.lookAt(0, 0, 0);
  envScene.add(l1);

  const l2 = new THREE.Mesh(
    new THREE.PlaneGeometry(8, 8),
    new THREE.MeshBasicMaterial({ color: 0x72b6ff, side: THREE.DoubleSide })
  );
  l2.position.set(-5, 4, 3);
  l2.lookAt(0, 0, 0);
  envScene.add(l2);

  const rt = pmrem.fromScene(envScene, 0.04);
  pmrem.dispose();
  return rt.texture;
}

function makeSkyDome() {
  const material = new THREE.ShaderMaterial({
    side: THREE.BackSide,
    depthWrite: false,
    uniforms: {
      topColor: { value: new THREE.Color(0x0b1322) },
      midColor: { value: new THREE.Color(0x16243a) },
      bottomColor: { value: new THREE.Color(0x1e2e45) },
    },
    vertexShader: /* glsl */ `
      varying vec3 vDir;
      void main() {
        vDir = position;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: /* glsl */ `
      uniform vec3 topColor;
      uniform vec3 midColor;
      uniform vec3 bottomColor;
      varying vec3 vDir;
      void main() {
        float h = normalize(vDir).z;
        vec3 col = mix(bottomColor, midColor, smoothstep(-0.25, 0.08, h));
        col = mix(col, topColor, smoothstep(0.05, 0.78, h));
        gl_FragColor = vec4(col, 1.0);
      }
    `,
  });
  const sky = new THREE.Mesh(new THREE.SphereGeometry(45, 32, 24), material);
  sky.frustumCulled = false;
  sky.renderOrder = -1;
  return sky;
}

function makeCheckerTexture(dark) {
  const size = 512;
  const squares = 8;
  const canvas = document.createElement('canvas');
  canvas.width = canvas.height = size;
  const ctx = canvas.getContext('2d');
  const s = size / squares;

  for (let y = 0; y < squares; y++) {
    for (let x = 0; x < squares; x++) {
      if (dark) {
        ctx.fillStyle = (x + y) % 2 === 0 ? '#1e2736' : '#171f2c';
      } else {
        ctx.fillStyle = (x + y) % 2 === 0 ? '#cad3de' : '#bcc7d4';
      }
      ctx.fillRect(x * s, y * s, s, s);
    }
  }

  ctx.strokeStyle = dark ? 'rgba(94, 179, 255, 0.18)' : 'rgba(65, 85, 110, 0.25)';
  ctx.lineWidth = Math.max(1.5, size / 260);
  for (let i = 0; i <= squares; i++) {
    ctx.beginPath();
    ctx.moveTo(i * s, 0);
    ctx.lineTo(i * s, size);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(0, i * s);
    ctx.lineTo(size, i * s);
    ctx.stroke();
  }

  const tex = new THREE.CanvasTexture(canvas);
  tex.wrapS = tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(10, 10);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return tex;
}

function applyTheme() {
  document.body.classList.toggle('light-mode', !isDark);
  if (els.btnTheme) {
    els.btnTheme.classList.toggle('is-light', !isDark);
    els.btnTheme.title = isDark ? 'Chuyển nền Sáng' : 'Chuyển nền Tối';
  }
  if (!scene) return;

  scene.background = new THREE.Color(isDark ? 0x0e1726 : 0xc7d6e6);
  if (skyDome) {
    const u = skyDome.material.uniforms;
    if (isDark) {
      u.topColor.value.setHex(0x09111e);
      u.midColor.value.setHex(0x16243a);
      u.bottomColor.value.setHex(0x1f3047);
    } else {
      u.topColor.value.setHex(0x6d93be);
      u.midColor.value.setHex(0xa8c0d9);
      u.bottomColor.value.setHex(0xd4e0ec);
    }
  }
  if (floorMesh) {
    const oldMap = floorMesh.material.map;
    floorMesh.material.map = makeCheckerTexture(isDark);
    floorMesh.material.needsUpdate = true;
    if (oldMap) oldMap.dispose();
  }
  if (ambientLight) ambientLight.intensity = isDark ? 0.45 : 0.55;
  if (hemiLight) hemiLight.intensity = isDark ? 0.6 : 0.75;
  scene.environment = createProceduralEnv();
}

// ---------------------------------------------------------------------------
// MuJoCo Model Loading & Geometry Sync
// ---------------------------------------------------------------------------

async function fetchBytes(url) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} fetching ${url}`);
  return new Uint8Array(await res.arrayBuffer());
}

async function fetchOptionalBytes(url) {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    const bytes = new Uint8Array(await res.arrayBuffer());
    const ct = res.headers.get('content-type') || '';
    if (ct.includes('text/html') || bytes[0] === 0x3c) return null;
    return bytes;
  } catch {
    return null;
  }
}

let cachedAssetBuffers = null;
async function preloadAssets() {
  if (cachedAssetBuffers) return cachedAssetBuffers;
  const map = [];
  await Promise.all(
    MODEL_ASSETS.map(async (file) => {
      const bytes = await fetchBytes(`${MODEL_BASE}${file}`);
      map.push({ file, bare: file.split('/').pop(), bytes });
    })
  );
  cachedAssetBuffers = map;
  return map;
}

async function compileMujocoScene(xmlFile) {
  const xml = await (await fetch(`${MODEL_BASE}${xmlFile}`)).text();
  const assets = await preloadAssets();

  const vfs = new mujoco.MjVFS();
  for (const item of assets) {
    vfs.addBuffer(item.file, item.bytes);
    if (item.bare !== item.file) vfs.addBuffer(item.bare, item.bytes);
  }

  const m = mujoco.MjModel.from_xml_string(xml, vfs);
  vfs.delete();
  return m;
}

function meshGeometryFromModel(meshId) {
  const vertAdr = model.mesh_vertadr[meshId];
  const vertNum = model.mesh_vertnum[meshId];
  const faceAdr = model.mesh_faceadr[meshId];
  const faceNum = model.mesh_facenum[meshId];

  const verts = model.mesh_vert;
  const faces = model.mesh_face;

  const positions = new Float32Array(vertNum * 3);
  for (let i = 0; i < vertNum * 3; i++) {
    positions[i] = verts[vertAdr * 3 + i];
  }

  const indices = new Uint32Array(faceNum * 3);
  for (let i = 0; i < faceNum * 3; i++) {
    indices[i] = faces[faceAdr * 3 + i];
  }

  const geom = new THREE.BufferGeometry();
  geom.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geom.setIndex(new THREE.BufferAttribute(indices, 1));
  geom.computeVertexNormals();
  return geom;
}

function primitiveGeometryFromModel(geomId) {
  const type = model.geom_type[geomId];
  const s = model.geom_size;
  const o = geomId * 3;

  switch (type) {
    case GEOM_SPHERE:
      return new THREE.SphereGeometry(s[o], 20, 14);
    case GEOM_BOX:
      return new THREE.BoxGeometry(2 * s[o], 2 * s[o + 1], 2 * s[o + 2]);
    case GEOM_CAPSULE: {
      const g = new THREE.CapsuleGeometry(s[o], 2 * s[o + 1], 8, 16);
      g.rotateX(Math.PI / 2);
      return g;
    }
    case GEOM_CYLINDER: {
      const g = new THREE.CylinderGeometry(s[o], s[o], 2 * s[o + 1], 24);
      g.rotateX(Math.PI / 2);
      return g;
    }
    case GEOM_ELLIPSOID: {
      const g = new THREE.SphereGeometry(1, 20, 14);
      g.scale(s[o], s[o + 1], s[o + 2]);
      return g;
    }
    case GEOM_PLANE:
      return null;
    default:
      return null;
  }
}

function geomVisualMaterial(geomId, isStaticWorld) {
  const matId = model.geom_matid ? model.geom_matid[geomId] : -1;
  let color = new THREE.Color(0x9aa0a8);
  let brightness = 0.5;
  if (matId >= 0 && model.mat_rgba) {
    const c = model.mat_rgba;
    color = new THREE.Color(c[matId * 4], c[matId * 4 + 1], c[matId * 4 + 2]);
    brightness = (color.r + color.g + color.b) / 3;
  }

  if (isStaticWorld) {
    return new THREE.MeshStandardMaterial({
      color,
      metalness: 0.1,
      roughness: 0.72,
    });
  }

  // PBR Studio finish for Go2 parts
  const isMetallic = brightness > 0.7 && color.b > color.r;
  const isWhiteShell = brightness > 0.9;
  return new THREE.MeshPhysicalMaterial({
    color,
    metalness: isMetallic ? 0.55 : isWhiteShell ? 0.1 : 0.2,
    roughness: isMetallic ? 0.3 : isWhiteShell ? 0.28 : 0.52,
    clearcoat: isWhiteShell ? 0.65 : 0.15,
    clearcoatRoughness: 0.2,
  });
}

function clearWorldGroup() {
  if (!worldGroup) {
    worldGroup = new THREE.Group();
    scene.add(worldGroup);
    return;
  }
  while (worldGroup.children.length > 0) {
    const child = worldGroup.children[0];
    worldGroup.remove(child);
    child.traverse((obj) => {
      if (obj.geometry) obj.geometry.dispose();
      if (obj.material) {
        if (Array.isArray(obj.material)) obj.material.forEach((m) => m.dispose());
        else obj.material.dispose();
      }
    });
  }
}

function buildSceneFromModel() {
  clearWorldGroup();
  bodyNodes = new Array(model.nbody);

  for (let b = 1; b < model.nbody; b++) {
    const node = new THREE.Group();
    node.name = `body_${b}`;
    worldGroup.add(node);
    bodyNodes[b] = node;
  }

  const geomPos = model.geom_pos;
  const geomQuat = model.geom_quat;
  const geomBodyId = model.geom_bodyid;
  const geomGroup = model.geom_group;
  const geomType = model.geom_type;
  const geomDataId = model.geom_dataid;

  for (let g = 0; g < model.ngeom; g++) {
    if (geomGroup[g] === COLLISION_GROUP) continue;
    const bodyId = geomBodyId[g];
    const type = geomType[g];
    if (type === GEOM_PLANE || type === GEOM_HFIELD) continue;

    let geometry = null;
    if (type === GEOM_MESH) {
      const meshId = geomDataId[g];
      if (meshId < 0) continue;
      geometry = meshGeometryFromModel(meshId);
    } else {
      geometry = primitiveGeometryFromModel(g);
    }
    if (!geometry) continue;

    const isStaticWorld = bodyId === 0;
    const mesh = new THREE.Mesh(geometry, geomVisualMaterial(g, isStaticWorld));
    mesh.castShadow = true;
    mesh.receiveShadow = true;

    mesh.position.set(geomPos[g * 3], geomPos[g * 3 + 1], geomPos[g * 3 + 2]);
    mesh.quaternion.set(
      geomQuat[g * 4 + 1],
      geomQuat[g * 4 + 2],
      geomQuat[g * 4 + 3],
      geomQuat[g * 4 + 0]
    );

    if (isStaticWorld) {
      worldGroup.add(mesh);
    } else if (bodyNodes[bodyId]) {
      bodyNodes[bodyId].add(mesh);
    }
  }
}

function syncBodies() {
  const xpos = data.xpos;
  const xquat = data.xquat;
  for (let b = 1; b < model.nbody; b++) {
    const node = bodyNodes[b];
    if (!node) continue;
    node.position.set(xpos[b * 3], xpos[b * 3 + 1], xpos[b * 3 + 2]);
    node.quaternion.set(
      xquat[b * 4 + 1],
      xquat[b * 4 + 2],
      xquat[b * 4 + 3],
      xquat[b * 4 + 0]
    );
  }
}

// ---------------------------------------------------------------------------
// Policy Preload & Scene Switching
// ---------------------------------------------------------------------------

async function preloadPolicyFiles() {
  const cfgRes = await fetch(`${MODEL_BASE}policy.json`);
  if (!cfgRes.ok) throw new Error('Missing policy.json');
  policyCfg = await cfgRes.json();

  policyBytes = await fetchOptionalBytes(`${MODEL_BASE}${policyCfg.model}`);
  if (!policyBytes) throw new Error('Missing policy.onnx');

  const dataName = policyCfg.externalData || `${policyCfg.model}.data`;
  const dbytes = await fetchOptionalBytes(`${MODEL_BASE}${dataName}`);
  externalData = dbytes ? [{ path: dataName, data: dbytes }] : [];
}

async function loadTerrainScene(terrainName) {
  isResetting = true;
  currentTerrain = terrainName;
  const xmlFile = terrainName === 'obstacles' ? 'scene_obstacles.xml' : 'scene.xml';

  const prevMode = controller ? controller.mode : 'onnx';
  if (data) data.delete();
  if (model) model.delete();

  model = await compileMujocoScene(xmlFile);
  data = new mujoco.MjData(model);

  mujoco.mj_resetDataKeyframe(model, data, 0);
  mujoco.mj_forward(model, data);
  buildSceneFromModel();
  syncBodies();

  controller = new PolicyController(mujoco, model, data, policyCfg);
  if (cachedOrt && cachedSession) {
    controller.attachSession(cachedOrt, cachedSession);
  } else {
    await controller.load(policyBytes, externalData);
    cachedOrt = controller.ort;
    cachedSession = controller.session;
  }
  controller.setMode(prevMode);

  physicsDt = model.opt?.timestep ?? 0.002;
  const controlHz = policyCfg.controlHz || 50;
  decimation = Math.max(1, Math.round(1 / controlHz / physicsDt));
  simAccum = 0;
  stepCount = 0;
  lastRobotPos.set(data.xpos[3], data.xpos[4], data.xpos[5]);

  if (followCam) snapCameraPreset(currentViewIndex);
  updateUiBadges();
  isResetting = false;
}

// ---------------------------------------------------------------------------
// Controls: Keyboard + Touch Joystick + Buttons
// ---------------------------------------------------------------------------

function setupInputs() {
  window.addEventListener('keydown', (e) => {
    const k = e.key.toLowerCase();
    if (['w', 'a', 's', 'd', 'q', 'e', ' '].includes(k)) e.preventDefault();
    keys[k] = true;
    if (k === 'r') resetSim();
    if (k === ' ' && !e.repeat) triggerPush();
  });

  window.addEventListener('keyup', (e) => {
    keys[e.key.toLowerCase()] = false;
  });

  window.addEventListener('blur', () => {
    for (const k in keys) keys[k] = false;
    resetJoystick();
    touchInput.yawLeft = false;
    touchInput.yawRight = false;
  });

  // Virtual Analog Joystick (Multi-touch safe via pointerId)
  let activePointerId = null;

  function updateJoystickFromEvent(e) {
    const rect = els.joystickZone.getBoundingClientRect();
    const cx = rect.left + rect.width / 2;
    const cy = rect.top + rect.height / 2;
    const maxRadius = rect.width * 0.36;

    let dx = e.clientX - cx;
    let dy = e.clientY - cy;
    const dist = Math.hypot(dx, dy);
    if (dist > maxRadius) {
      dx = (dx / dist) * maxRadius;
      dy = (dy / dist) * maxRadius;
    }

    els.joystickKnob.style.transform = `translate(${dx}px, ${dy}px)`;

    const normX = dx / maxRadius; // right (+), left (-)
    const normY = -dy / maxRadius; // up (+), down (-)
    const deadzone = 0.12;

    touchInput.vx = Math.abs(normY) < deadzone ? 0 : normY;
    touchInput.vy = Math.abs(normX) < deadzone ? 0 : -normX; // +vy is robot left in MuJoCo
  }

  function resetJoystick() {
    activePointerId = null;
    touchInput.vx = 0;
    touchInput.vy = 0;
    if (els.joystickKnob) els.joystickKnob.style.transform = 'translate(0px, 0px)';
    if (els.joystickZone) els.joystickZone.classList.remove('active');
  }

  els.joystickZone.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    e.stopPropagation();
    activePointerId = e.pointerId;
    els.joystickZone.setPointerCapture(e.pointerId);
    els.joystickZone.classList.add('active');
    updateJoystickFromEvent(e);
  });

  els.joystickZone.addEventListener('pointermove', (e) => {
    if (e.pointerId !== activePointerId) return;
    e.preventDefault();
    updateJoystickFromEvent(e);
  });

  const endJoy = (e) => {
    if (e.pointerId !== activePointerId) return;
    resetJoystick();
  };
  els.joystickZone.addEventListener('pointerup', endJoy);
  els.joystickZone.addEventListener('pointercancel', endJoy);

  // Turn buttons (multi-touch hold)
  const bindHoldButton = (btn, onSet) => {
    const down = (e) => {
      e.preventDefault();
      e.stopPropagation();
      btn.setPointerCapture(e.pointerId);
      btn.classList.add('pressed');
      onSet(true);
    };
    const up = (e) => {
      if (btn.hasPointerCapture(e.pointerId)) btn.releasePointerCapture(e.pointerId);
      btn.classList.remove('pressed');
      onSet(false);
    };
    btn.addEventListener('pointerdown', down);
    btn.addEventListener('pointerup', up);
    btn.addEventListener('pointercancel', up);
  };

  bindHoldButton(els.btnYawL, (v) => { touchInput.yawLeft = v; });
  bindHoldButton(els.btnYawR, (v) => { touchInput.yawRight = v; });

  // Action buttons
  els.btnPush.addEventListener('click', triggerPush);
  els.btnReset.addEventListener('click', resetSim);

  els.btnTheme.addEventListener('click', () => {
    isDark = !isDark;
    applyTheme();
  });

  els.btnFollow.addEventListener('click', () => {
    followCam = !followCam;
    els.btnFollow.classList.toggle('active', followCam);
    showToast(followCam ? 'Camera: Theo robot' : 'Camera: Tự do');
  });

  els.btnHideUi.addEventListener('click', () => {
    uiHidden = !uiHidden;
    document.body.classList.toggle('ui-hidden', uiHidden);
    els.btnHideUi.classList.toggle('active', uiHidden);
  });

  els.btnView.addEventListener('click', () => {
    currentViewIndex = (currentViewIndex + 1) % VIEW_PRESETS.length;
    snapCameraPreset(currentViewIndex);
    updateUiBadges();
    showToast(`Góc nhìn: ${VIEW_PRESETS[currentViewIndex].name}`);
  });

  els.btnMode.addEventListener('click', () => {
    if (!controller) return;
    const order = ['onnx', 'pd', 'ragdoll'];
    const next = order[(order.indexOf(controller.mode) + 1) % order.length];
    controller.setMode(next);
    updateUiBadges();
    const labels = {
      onnx: 'AI ONNX (Đi bộ & giữ thăng bằng)',
      pd: 'Đứng PD (Khóa dáng đứng)',
      ragdoll: 'Thả lỏng 0-Torque (Trọng lực thuần)',
    };
    showToast(labels[next]);
  });

  els.btnTerrain.addEventListener('click', async () => {
    const next = currentTerrain === 'flat' ? 'obstacles' : 'flat';
    els.btnTerrain.disabled = true;
    await loadTerrainScene(next);
    els.btnTerrain.disabled = false;
    showToast(next === 'obstacles' ? 'Sân tập: Có dốc & gờ test' : 'Sân tập: Mặt phẳng');
  });
}

function updateCommand() {
  if (!controller) return;
  const kVx = (keys['w'] ? 1 : 0) - (keys['s'] ? 1 : 0);
  const kVy = (keys['a'] ? 1 : 0) - (keys['d'] ? 1 : 0);
  const kYaw = (keys['q'] ? 1 : 0) - (keys['e'] ? 1 : 0);

  const tYaw = (touchInput.yawLeft ? 1 : 0) - (touchInput.yawRight ? 1 : 0);

  const vx = Math.max(-1, Math.min(1, kVx + touchInput.vx)) * MAX_VX;
  const vy = Math.max(-1, Math.min(1, kVy + touchInput.vy)) * MAX_VY;
  const yaw = Math.max(-1, Math.min(1, kYaw + tYaw)) * MAX_YAW;

  controller.setCommand(vx, vy, yaw);
}

function resetSim() {
  if (!model || !data) return;
  mujoco.mj_resetDataKeyframe(model, data, 0);
  mujoco.mj_forward(model, data);
  if (controller) controller.reset();
  syncBodies();
  lastRobotPos.set(data.xpos[3], data.xpos[4], data.xpos[5]);
  snapCameraPreset(currentViewIndex);
  showToast('Đã reset Unitree Go2');
}

function triggerPush() {
  if (!controller || !data) return;
  // Lateral + slight forward impulse
  const dir = Math.random() > 0.5 ? 1 : -1;
  const dvy = dir * 1.35;
  const dvx = 0.45;
  controller.applyImpulse(dvx, dvy, 0.15);

  if (pushArrow) {
    const bx = data.xpos[3];
    const by = data.xpos[4];
    const bz = data.xpos[5] + 0.08;
    const vec = new THREE.Vector3(dvx, dvy, 0).normalize();
    pushArrow.position.set(bx - vec.x * 0.45, by - vec.y * 0.45, bz);
    pushArrow.setDirection(vec);
    pushArrow.visible = true;
    pushArrowTimer = 0.45;
  }
  showToast('Đã đẩy ngang thân robot!');
}

function snapCameraPreset(idx) {
  if (!camera || !controls) return;
  const preset = VIEW_PRESETS[idx];
  const rx = data ? data.xpos[3] : 0;
  const ry = data ? data.xpos[4] : 0;
  const rz = data ? Math.max(0.18, data.xpos[5]) : 0.27;

  controls.target.set(rx, ry, rz);
  camera.position.set(rx + preset.offset.x, ry + preset.offset.y, rz + preset.offset.z);
  controls.update();
}

function updateUiBadges() {
  if (!controller) return;
  const modeMap = {
    onnx: { pill: 'Unitree Go2 · AI ONNX', btn: 'AI ONNX', dot: '#22c55e' },
    pd: { pill: 'Unitree Go2 · Đứng PD', btn: 'Đứng PD', dot: '#38bdf8' },
    ragdoll: { pill: 'Unitree Go2 · 0-Torque', btn: 'Thả lỏng', dot: '#f59e0b' },
  };
  const info = modeMap[controller.mode];
  els.statusTitle.textContent = info.pill;
  els.statusDot.style.background = info.dot;
  els.statusDot.style.boxShadow = `0 0 8px ${info.dot}`;
  els.btnMode.querySelector('.dock-label').textContent = info.btn;
  els.btnTerrain.querySelector('.dock-label').textContent =
    currentTerrain === 'obstacles' ? 'Có dốc' : 'Sân phẳng';
  els.btnView.querySelector('.dock-label').textContent = VIEW_PRESETS[currentViewIndex].name;
}

// ---------------------------------------------------------------------------
// Main Init & Loop
// ---------------------------------------------------------------------------

async function init() {
  cacheDom();
  applyTheme();

  scene = new THREE.Scene();
  camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.02, 80);
  camera.up.set(0, 0, 1);
  camera.position.set(1.15, -1.35, 0.92);

  renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFSoftShadowMap;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  els.container.appendChild(renderer.domElement);

  skyDome = makeSkyDome();
  scene.add(skyDome);

  controls = new OrbitControls(camera, renderer.domElement);
  controls.target.set(0, 0, 0.27);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.maxPolarAngle = Math.PI * 0.485;
  controls.minDistance = 0.45;
  controls.maxDistance = 8.0;
  controls.update();

  ambientLight = new THREE.AmbientLight(0xffffff, 0.45);
  scene.add(ambientLight);
  hemiLight = new THREE.HemisphereLight(0xdce9f7, 0x293548, 0.6);
  scene.add(hemiLight);

  keyLight = new THREE.DirectionalLight(0xfff7ea, 1.45);
  keyLight.position.set(2, -3, 4);
  keyLight.castShadow = true;
  keyLight.shadow.mapSize.set(1024, 1024);
  keyLight.shadow.camera.left = -3.2;
  keyLight.shadow.camera.right = 3.2;
  keyLight.shadow.camera.top = 3.2;
  keyLight.shadow.camera.bottom = -3.2;
  keyLight.shadow.camera.near = 0.5;
  keyLight.shadow.camera.far = 15;
  keyLight.shadow.bias = -0.0005;
  keyLight.shadow.normalBias = 0.01;
  scene.add(keyLight);
  scene.add(keyLight.target);

  fillLight = new THREE.DirectionalLight(0x8ec5ff, 0.45);
  fillLight.position.set(-3, 2, 2.5);
  scene.add(fillLight);

  const floorTex = makeCheckerTexture(isDark);
  floorMesh = new THREE.Mesh(
    new THREE.PlaneGeometry(40, 40),
    new THREE.MeshStandardMaterial({ map: floorTex, roughness: 0.88, metalness: 0.05 })
  );
  floorMesh.receiveShadow = true;
  scene.add(floorMesh);

  pushArrow = new THREE.ArrowHelper(
    new THREE.Vector3(0, 1, 0),
    new THREE.Vector3(0, 0, 0.35),
    0.42,
    0xff4d4f,
    0.12,
    0.08
  );
  pushArrow.visible = false;
  scene.add(pushArrow);

  applyTheme();

  try {
    els.loadingText.textContent = 'Đang khởi tạo MuJoCo WASM...';
    mujoco = await loadMujoco();

    els.loadingText.textContent = 'Đang nạp mô hình Unitree Go2 & AI Policy (.onnx)...';
    await Promise.all([preloadAssets(), preloadPolicyFiles()]);

    els.loadingText.textContent = 'Đang biên dịch vật lý & ONNX Runtime...';
    await loadTerrainScene('flat');

    setupInputs();
    updateUiBadges();
    els.loading.classList.add('done');
  } catch (err) {
    console.error(err);
    els.loadingText.textContent = `Lỗi tải mô phỏng: ${err.message}`;
    return;
  }

  window.addEventListener('resize', onResize);
  onResize();
  lastTime = performance.now();
  requestAnimationFrame(animate);
}

function onResize() {
  if (!camera || !renderer) return;
  camera.aspect = window.innerWidth / window.innerHeight;
  camera.updateProjectionMatrix();
  renderer.setSize(window.innerWidth, window.innerHeight);
}

function followRobot(dt) {
  if (!data || !keyLight) return;
  const bx = data.xpos[3];
  const by = data.xpos[4];
  const bz = data.xpos[5];

  keyLight.target.position.set(bx, by, bz);
  keyLight.position.set(bx + 2, by - 3, bz + 4);
  keyLight.target.updateMatrixWorld();

  if (followCam) {
    const dx = bx - lastRobotPos.x;
    const dy = by - lastRobotPos.y;
    camera.position.x += dx;
    camera.position.y += dy;
    controls.target.x += dx;
    controls.target.y += dy;
    controls.target.z = THREE.MathUtils.lerp(controls.target.z, Math.max(0.16, bz), Math.min(1, dt * 6));
  }
  lastRobotPos.set(bx, by, bz);
}

function animate(now) {
  if (now === undefined) now = performance.now();

  let elapsed = (now - lastTime) / 1000;
  lastTime = now;
  if (!Number.isFinite(elapsed) || elapsed < 0) elapsed = 0;
  elapsed = Math.min(elapsed, 0.05);

  if (!window.__simPaused && !isResetting && model && data) {
    simAccum = Math.min(simAccum + elapsed, 0.024);
    while (simAccum >= physicsDt) {
      if (controller && stepCount % decimation === 0) {
        updateCommand();
        controller.apply();
        controller.tick();
      }
      mujoco.mj_step(model, data);
      simAccum -= physicsDt;
      stepCount++;
    }

    syncBodies();
    followRobot(elapsed);

    if (now - lastTelemetryUpdate > 100 && controller) {
      lastTelemetryUpdate = now;
      const t = controller.getTelemetry();
      els.telemetryLine.textContent = `${t.speed.toFixed(2)} m/s · H ${t.z.toFixed(2)}m · ${t.tiltDeg.toFixed(0)}°`;
    }
  }

  if (pushArrowTimer > 0) {
    pushArrowTimer -= elapsed;
    if (pushArrowTimer <= 0 && pushArrow) pushArrow.visible = false;
  }

  if (!window.__simPaused) {
    if (skyDome) skyDome.position.copy(camera.position);
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(animate);
}

init();
