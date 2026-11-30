import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { TransformControls } from 'three/addons/controls/TransformControls.js';
import { RoomEnvironment } from 'three/addons/environments/RoomEnvironment.js';
import { createPanel } from './panel.js';
import { WM, SE_A, createShared, createRindMaterial, createFleshMaterial, superellipsoidGeometry, cutterGeometry, CUTTER_SHAPES, fruitGeometry, FRUIT_NAMES } from './watermelon.js';

const params = new URLSearchParams(location.search);

// ------------------------------------------------------------------ tunables
// default cutter in Blender units/axes (Z up): a cube (size 1) taking out the top front corner
// (the Blender scene's own cutter was at (2.5, 0, 0) with radius 2.115)
// size = overall scale; kx/ky/kz = stretch along the cutter's own axes (scale on each axis = size * k)
const CUT0 = { shape: 'cube', x: 1, y: -1, z: 1, radius: 1, rx: 0, ry: 0, rz: 0, kx: 1, ky: 1, kz: 1 };
const CUT = { ...CUT0, on: true, showWire: 'on' };
const V = { toneMapping: 'Linear', groundRepeat: 4 };
// quality: 'high' = the full look (desktop); 'low' = phones: fewer noise octaves, lighter shadows.
// Auto: phones / small touch screens get 'low'. ?quality=high|low forces one; Scene > quality switches live.
const isPhone = matchMedia('(pointer: coarse)').matches && Math.min(screen.width, screen.height) < 820;
const Q = { level: ['high', 'low'].includes(params.get('quality')) ? params.get('quality') : (isPhone ? 'low' : 'high') };
// render on demand: a frame is drawn only when something changed (camera, cutter, fruit, any setting), so an idle
// scene costs nothing and the phone stays cool. shadows = the scene itself changed, so the shadow map is redrawn too
// (orbiting alone does not move any shadow).
const RD = { dirty: true, shadows: true };
function invalidate(shadows = true) { RD.dirty = true; if (shadows) RD.shadows = true; }
const TONE = {
  Linear: THREE.LinearToneMapping, 'ACES (Cloth_Sim)': THREE.ACESFilmicToneMapping,
  'Standard (Blender)': THREE.NoToneMapping, AgX: THREE.AgXToneMapping,
};
const GROUND_BASE = 8, GROUND_SCALE = 10, GROUND_SIZE = GROUND_BASE * GROUND_SCALE; // 80 m plane, tiles keep their size

// ------------------------------------------------------------------ renderer / scene (same setup as Cloth_Sim)
// MSAA: off on phones (it costs a phone's GPU much), on elsewhere; ?aa=1 / ?aa=0 forces it
const MSAA = params.has('aa') ? params.get('aa') !== '0' : !isPhone;
const renderer = new THREE.WebGLRenderer({ antialias: MSAA, powerPreference: 'high-performance' });
// resolution: desktops up to 2x pixel density, phones at most 1.25x (a phone at 2-3x would shade 3-6x more pixels than
// needed). While you drag / orbit, RES.scale adapts below that when the frame rate drops; when still: full sharpness.
const BASE_PR = Math.min(devicePixelRatio, isPhone ? 1.25 : 2);
const RES = { scale: 1, applied: 1, min: 0.5, lastInput: -1e9, pointerDown: false, ema: 1 / 60, nextAdjust: 0 };
renderer.setPixelRatio(BASE_PR);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = TONE[V.toneMapping];
renderer.toneMappingExposure = 1;
renderer.shadowMap.enabled = true;
renderer.shadowMap.autoUpdate = false; // see RD.shadows
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const BG = 0x1b1e2b;
const scene = new THREE.Scene();
scene.background = new THREE.Color(BG);
// fog starts just past the melon at full zoom-out (max distance 11 m, melon reaches ~1.5 m further: only its far
// side gets a few % there) and is solid by 22 m, so the floor fades out close behind the fruit
scene.fog = new THREE.Fog(BG, 12, 22);
scene.environment = new THREE.PMREMGenerator(renderer).fromScene(new RoomEnvironment(), 0.04).texture;
scene.environmentIntensity = 0.45;
scene.add(new THREE.HemisphereLight(0xdfe6ff, 0x2a2d3a, 0.7));
const sun = new THREE.DirectionalLight(0xffffff, 2.4);
sun.castShadow = true;
sun.shadow.mapSize.set(2048, 2048);
// square shadow box around the melon, so it still covers it when the sun is moved low or to the side
Object.assign(sun.shadow.camera, { left: -3, right: 3, top: 3, bottom: -3, near: 0.1, far: 30 });
sun.shadow.bias = -0.0003;
sun.shadow.normalBias = 0.02;
// light: sun position (three.js axes, Y up, relative to the melon) + environment rotation / strength
const L = { x: 0.2, y: 5.9, z: 6.3, intensity: 2.4, envRotation: 253, envIntensity: 0.44 };
sun.target.position.set(0, 0.8, 0);
scene.add(sun, sun.target);
function applyLight() {
  invalidate();
  sun.position.set(L.x, L.y, L.z).add(sun.target.position);
  sun.intensity = L.intensity;
  sun.shadow.camera.updateProjectionMatrix();
  scene.environmentRotation.set(0, THREE.MathUtils.degToRad(L.envRotation), 0);
  scene.environmentIntensity = L.envIntensity;
}
applyLight();

const camera = new THREE.PerspectiveCamera(35, 1, 0.05, 50);
// default view: straight down the cube's corner diagonal at the scooped corner (equal side faces, ~35° down)
camera.position.set(3.6, 0.95 + 3.4, 3.6);
const orbit = new OrbitControls(camera, renderer.domElement);
orbit.target.set(0, 0.95, 0);
orbit.enableDamping = true;
orbit.dampingFactor = 0.1;
orbit.minDistance = 1.2;
orbit.maxDistance = 11;
orbit.maxPolarAngle = Math.PI * 0.495;

const hud = document.getElementById('hud');

// ------------------------------------------------------------------ assets
const loader = new THREE.TextureLoader();
const tx = (f, srgb) => loader.loadAsync(f).then((t) => {
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = srgb ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  t.anisotropy = renderer.capabilities.getMaxAnisotropy();
  return t;
});
const T = 'assets/textures/';
const [groundTex, rind, rindN, flesh, fleshN, fleshS, fleshSN] = await Promise.all([
  tx('assets/ground.png', true),
  tx(T + 'watermelon_rind.webp', true), tx(T + 'watermelon_rind_normal.webp', false),
  tx(T + 'watermelon_flesh.webp', true), tx(T + 'watermelon_flesh_normal.webp', false),
  tx(T + 'watermelon_flesh_seedless.webp', true), tx(T + 'watermelon_flesh_seedless_normal.webp', false),
]);
document.getElementById('loading').remove();

// ground: a plane with the tiled texture repeated (Cloth_Sim)
// floor: matte (Lambert: no sun highlight, cheaper) and tinted toward the fog colour (#1b1e2b) with a touch more
// blue, lighter than the fog: renders at about (58, 66, 91) near the melon vs the fog's (27, 30, 43)
const groundMat = new THREE.MeshLambertMaterial({ map: groundTex });
groundMat.color.setRGB(2.4, 2.5, 2.62, THREE.LinearSRGBColorSpace);
const ground = new THREE.Mesh(new THREE.PlaneGeometry(GROUND_SIZE, GROUND_SIZE), groundMat);
ground.rotation.x = -Math.PI / 2;
ground.receiveShadow = true;
scene.add(ground);
const setGroundRepeat = (n) => { groundTex.repeat.set(n * GROUND_SCALE, n * GROUND_SCALE); invalidate(false); };
setGroundRepeat(V.groundRepeat);

// ------------------------------------------------------------------ watermelon
// `melon` holds everything in Blender axes: rotate -90° about X so Blender Z (up) becomes three Y (up)
const pivot = new THREE.Group(); // spins around the vertical axis
pivot.position.set(0, SE_A, 0); // resting on the ground
scene.add(pivot);
const melon = new THREE.Group();
melon.rotation.x = -Math.PI / 2;
pivot.add(melon);

const shared = createShared();
const tex = { rind, rindN, flesh, fleshN, fleshS, fleshSN };
const rindMat = createRindMaterial(shared, tex);
const fleshMat = createFleshMaterial(shared, tex);

const skin = new THREE.Mesh(superellipsoidGeometry(), rindMat.material);
skin.customDepthMaterial = rindMat.depth;
skin.castShadow = skin.receiveShadow = true;
melon.add(skin);

// ------------------------------------------------------------------ fruits
// Every fruit uses the same rounded-cube mesh and the same cut; picking a fruit only swaps the material:
// skin / flesh textures (Codex, see textures/fruits; loaded the first time the fruit is picked), their scales,
// and the outer material's roughness and normal strength. The watermelon keeps its Blender materials.
const FRUITS = {
  watermelon: { id: 0, skinScale: 1 / (2 * SE_A), fleshScale: WM.fleshScale, rough: 0.2, normal: WM.rindNormal },
  orange: { id: 1, skinScale: 0.6, fleshScale: 2.3, rough: 0.2, normal: 0.8 },
  kiwi: { id: 2, skinScale: 0.6, fleshScale: 2.3, rough: 0.85, normal: 1.0 },
  pomegranate: { id: 3, skinScale: 0.6, fleshScale: 1.0, rough: 0.2, normal: 0.8 },
  strawberry: { id: 4, skinScale: 0.95, fleshScale: 0.55, rough: 0.2, normal: 0.9 },
};
let fruit = 'watermelon';
const fruitTex = {};
function loadFruitTextures(name) {
  if (fruitTex[name]) return fruitTex[name];
  const base = `assets/textures/fruits/${name}_`;
  fruitTex[name] = Promise.all([tx(base + 'skin.webp', true), tx(base + 'skin_normal.webp', false),
    tx(base + 'flesh.webp', true), tx(base + 'flesh_normal.webp', false)]);
  return fruitTex[name];
}
// texture repeats (tiles per metre) of the current fruit -> its uniforms (the melon has its own)
function applyRepeat() {
  invalidate();
  const F = FRUITS[fruit];
  if (F.id === 0) { shared.uRindRepeat.value = F.skinScale; shared.uFleshScale.value = F.fleshScale; }
  else { shared.uSkinScale.value = F.skinScale; shared.uFFleshScale.value = F.fleshScale; }
}
async function setFruit(name) {
  const F = FRUITS[name];
  if (!F) return;
  fruit = name;
  document.querySelectorAll('#fruits button').forEach((b) => b.classList.toggle('on', b.dataset.fruit === name));
  if (F.id > 0) {
    const [s, sn, f, fn] = await loadFruitTextures(name);
    if (fruit !== name) return; // another fruit was picked while loading
    shared.tSkin.value = s; shared.tSkinN.value = sn; shared.tFFlesh.value = f; shared.tFFleshN.value = fn;
  }
  shared.uFruit.value = F.id;
  shared.uRindRough.value = F.rough; shared.uRindNormal.value = F.normal;
  applyVariant();
  panel.setValues('Outer Material', { uRindNormal: F.normal, uRindRough: F.rough });
  applyRepeat(); panel.setValues('Textures', { skinRepeat: F.skinScale, fleshRepeat: F.fleshScale });
  invalidate(); // its textures may have just finished loading
}

// the cutter: its inside surface is the cut face; a wireframe shows it like Blender's wire display.
// Shapes are unit-sized meshes (see cutterGeometry) scaled by CUT.radius ("size").
const SHAPES = Object.fromEntries(CUTTER_SHAPES.map((name) => {
  const { geometry, sag } = cutterGeometry(name);
  const wireSrc = name === 'sphere' ? new THREE.SphereGeometry(1, 32, 16) : name === 'torus' ? new THREE.TorusGeometry(0.7, 0.3, 12, 40)
    : name === 'cone' ? new THREE.ConeGeometry(1, 2, 32, 1) : geometry;
  return [name, { geometry, sag, wire: new THREE.WireframeGeometry(wireSrc) }];
}));
const cutter = new THREE.Group();
melon.add(cutter);
const cutFace = new THREE.Mesh(SHAPES.sphere.geometry, fleshMat.material);
cutFace.customDepthMaterial = fleshMat.depth;
cutFace.castShadow = cutFace.receiveShadow = true;
cutFace.frustumCulled = false;
cutter.add(cutFace);
const wire = new THREE.LineSegments(SHAPES.sphere.wire,
  new THREE.LineBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.14, depthWrite: false }));
cutter.add(wire);

// Shader variant: the current fruit and cutter shape are compiled into the shaders as constants, so the GPU only
// runs that fruit's and that shape's code (three.js caches every variant, switching back is instant).
function applyVariant() {
  const base = { WM_FRUIT: FRUITS[fruit].id, WM_SHAPE: CUTTER_SHAPES.indexOf(CUT.shape), ...(Q.level === 'low' ? { WM_LOW: '' } : {}) };
  for (const [m, cut] of [[rindMat.material, false], [fleshMat.material, true], [rindMat.depth, false], [fleshMat.depth, true]]) {
    const d = { ...base, ...(cut ? { WM_CUT: '' } : {}) };
    if (JSON.stringify(d) !== JSON.stringify(m.defines || {})) { m.defines = d; m.needsUpdate = true; }
  }
}
// low quality: 1024 px shadow map with plain PCF instead of 2048 px soft shadows
function applyQuality() {
  invalidate();
  const low = Q.level === 'low', size = low ? 1024 : 2048, type = low ? THREE.PCFShadowMap : THREE.PCFSoftShadowMap;
  if (sun.shadow.mapSize.x !== size) { sun.shadow.mapSize.set(size, size); sun.shadow.map?.dispose(); sun.shadow.map = null; }
  if (renderer.shadowMap.type !== type) { renderer.shadowMap.type = type; for (const m of allMats) m.needsUpdate = true; }
  applyVariant();
}
function applyCut() {
  invalidate();
  const s = SHAPES[CUT.shape];
  cutFace.geometry = s.geometry;
  wire.geometry = s.wire;
  shared.uCutShape.value = CUTTER_SHAPES.indexOf(CUT.shape);
  applyVariant();
  cutter.position.set(CUT.x, CUT.y, CUT.z);
  cutter.rotation.set(THREE.MathUtils.degToRad(CUT.rx), THREE.MathUtils.degToRad(CUT.ry), THREE.MathUtils.degToRad(CUT.rz));
  cutter.scale.set(CUT.radius * CUT.kx, CUT.radius * CUT.ky, CUT.radius * CUT.kz);
  wire.visible = CUT.on && CUT.showWire === 'on';
  cutFace.visible = CUT.on;
  shared.uCutOn.value = CUT.on ? 1 : 0;
  document.querySelectorAll('#shapes button[data-shape]').forEach((b) => b.classList.toggle('on', b.dataset.shape === CUT.shape));
  const sl = document.getElementById('sizeSlider');
  if (sl) { sl.value = CUT.radius; document.getElementById('sizeVal').textContent = CUT.radius.toFixed(2); }
}

// keep the shader uniforms in step with the objects (cutter may be dragged, melon may spin)
const _rt = new THREE.Matrix4(), _one = new THREE.Vector3(1, 1, 1);
function syncUniforms() {
  scene.updateMatrixWorld();
  shared.uObjToWorld.value.copy(melon.matrixWorld);
  shared.uWorldToObj.value.copy(melon.matrixWorld).invert();
  // cutter is a direct child of `melon`: its position + rotation (no scale) map its local space into melon object
  // space; the scale goes to the shader separately (it may differ per axis)
  cutter.updateMatrix();
  _rt.compose(cutter.position, cutter.quaternion, _one);
  shared.uCutMat.value.copy(_rt).invert();
  shared.uCutSize.value.copy(cutter.scale);
  const sMax = Math.max(cutter.scale.x, cutter.scale.y, cutter.scale.z);
  shared.uCutEps.value = SHAPES[CUT.shape].sag * sMax * 1.1 + 2e-5; // skin reaches just past the cutter's triangles
}

// ------------------------------------------------------------------ gizmo: move / rotate / scale (W / E / R)
const gizmo = new TransformControls(camera, renderer.domElement);
const gizmoHelper = gizmo.getHelper ? gizmo.getHelper() : gizmo;
gizmo.setMode('translate');
gizmo.setSpace('local'); // always: move / rotate / scale along the cutter's own axes
gizmo.setSize(0.8);
gizmo.attach(cutter);
scene.add(gizmoHelper);
// scale state when the current drag started: three.js rebuilds the scale from it on every move
let drag0 = { r: CUT.radius, k: [1, 1, 1] };
gizmo.addEventListener('dragging-changed', (e) => {
  orbit.enabled = !e.value;
  if (e.value) drag0 = { r: CUT.radius, k: [CUT.kx, CUT.ky, CUT.kz] };
});
const deg = THREE.MathUtils.radToDeg;
gizmo.addEventListener('objectChange', () => {
  // scale: the centre handle (all axes by the same factor) changes the overall size; a single axis handle (or a
  // plane handle) stretches only those axes
  if (gizmo.mode === 'scale') {
    const s = cutter.scale, f = [s.x / (drag0.r * drag0.k[0]), s.y / (drag0.r * drag0.k[1]), s.z / (drag0.r * drag0.k[2])];
    const uniform = Math.abs(f[0] - f[1]) < 1e-4 && Math.abs(f[1] - f[2]) < 1e-4;
    if (uniform) CUT.radius = THREE.MathUtils.clamp(drag0.r * f[0], 0.05, 6);
    else [CUT.kx, CUT.ky, CUT.kz] = drag0.k.map((k, i) => THREE.MathUtils.clamp(k * f[i], 0.05, 8));
    s.set(CUT.radius * CUT.kx, CUT.radius * CUT.ky, CUT.radius * CUT.kz);
  }
  Object.assign(CUT, { x: cutter.position.x, y: cutter.position.y, z: cutter.position.z,
    rx: deg(cutter.rotation.x), ry: deg(cutter.rotation.y), rz: deg(cutter.rotation.z) });
  panel.setValues('Cutter', { x: CUT.x, y: CUT.y, z: CUT.z, radius: CUT.radius, rx: CUT.rx, ry: CUT.ry, rz: CUT.rz, kx: CUT.kx, ky: CUT.ky, kz: CUT.kz });
  document.getElementById('sizeSlider').value = CUT.radius;
  document.getElementById('sizeVal').textContent = CUT.radius.toFixed(2);
});
function setGizmoMode(mode) {
  gizmo.setMode(mode);
  document.querySelectorAll('#modes .mode').forEach((b) => b.classList.toggle('on', b.dataset.mode === mode));
}
document.querySelectorAll('#modes .mode').forEach((b) => { b.onclick = () => setGizmoMode(b.dataset.mode); });
// three.js editor shortcuts: W move, E rotate, R scale (not while typing in a field)
addEventListener('keydown', (e) => {
  if (e.ctrlKey || e.metaKey || e.altKey || /INPUT|SELECT|TEXTAREA/.test(document.activeElement?.tagName || '')) return;
  const k = e.key.toLowerCase();
  const mode = { w: 'translate', e: 'rotate', r: 'scale' }[k];
  if (mode) { setGizmoMode(mode); e.preventDefault(); }
});
// top-right size slider
document.getElementById('sizeSlider').addEventListener('input', (e) => {
  CUT.radius = +e.target.value; applyCut();
  panel.setValues('Cutter', { radius: CUT.radius });
});

// ------------------------------------------------------------------ panel (Cloth_Sim style)
const allMats = [rindMat.material, fleshMat.material, ground.material, wire.material];
const panel = createPanel({
  title: 'Watermelon settings',
  methods: [],
  sections: [
    {
      label: 'Outer Material', desc: 'The skin. Picking a fruit sets its own values.',
      params: [
        { key: 'uRindNormal', label: 'normal strength', min: 0, max: 2, step: 0.01, value: WM.rindNormal },
        { key: 'uRindRough', label: 'roughness', min: 0, max: 1, step: 0.01, value: WM.rindRough },
      ],
      apply(key, v) { FRUITS[fruit][key === 'uRindRough' ? 'rough' : 'normal'] = v; shared[key].value = v; },
    },
    {
      label: 'Inner Material', desc: 'The cut face. Depths are metres below the skin; red flesh from / seeds from are watermelon only.',
      params: [
        { key: 'uNormalFlesh', label: 'normal strength', min: 0, max: 2, step: 0.01, value: WM.normalFlesh },
        { key: 'uFleshRough', label: 'roughness', min: 0, max: 1, step: 0.01, value: WM.fleshRough },
        { key: 'fleshStart', label: 'red flesh from', min: 0.05, max: 0.4, step: 0.005, value: WM.fleshMask[0] },
        { key: 'seedStart', label: 'seeds from', min: 0.1, max: 0.6, step: 0.005, value: WM.seedZone[0] },
        { key: 'uHueSat', label: 'saturation', min: 0, max: 2, step: 0.01, value: WM.hueSat },
      ],
      apply(key, v) {
        if (key === 'fleshStart') shared.uFleshMask.value.set(v, v + (WM.fleshMask[1] - WM.fleshMask[0]));
        else if (key === 'seedStart') shared.uSeedZone.value.set(v, v + (WM.seedZone[1] - WM.seedZone[0]));
        else shared[key].value = v;
      },
    },
    {
      label: 'Light', desc: 'Sun position (three.js axes, Y up, relative to the melon) and the environment reflections',
      params: [
        { key: 'x', label: 'sun X m', min: -10, max: 10, step: 0.1, value: L.x },
        { key: 'y', label: 'sun Y m (height)', min: 0.2, max: 10, step: 0.1, value: L.y },
        { key: 'z', label: 'sun Z m', min: -10, max: 10, step: 0.1, value: L.z },
        { key: 'intensity', label: 'sun intensity', min: 0, max: 8, step: 0.05, value: L.intensity },
        { key: 'envRotation', label: 'env rotation °', min: 0, max: 360, step: 1, value: L.envRotation,
          title: 'Turns the environment map (reflections and ambient light) around the vertical axis' },
        { key: 'envIntensity', label: 'env intensity', min: 0, max: 2, step: 0.01, value: L.envIntensity },
      ],
      apply(key, v) { L[key] = v; applyLight(); },
    },
    {
      label: 'Textures', desc: 'Repeats of the current fruit, in tiles per metre (the melon is about 2 m wide). Each fruit keeps its own values.',
      params: [
        { key: 'skinRepeat', label: 'outer texture repeat', min: 0.1, max: 6, step: 0.01, value: FRUITS.watermelon.skinScale,
          title: 'How many times the outer texture repeats per metre' },
        { key: 'fleshRepeat', label: 'inner texture repeat', min: 0.1, max: 6, step: 0.01, value: FRUITS.watermelon.fleshScale,
          title: 'How many times the inner texture repeats per metre' },
      ],
      apply(key, v) {
        const F = FRUITS[fruit];
        if (key === 'skinRepeat') F.skinScale = v; else F.fleshScale = v;
        applyRepeat();
      },
    },
  ],
  onSelect() {},
});
applyQuality();

// top-right buttons
const btn = (id) => document.getElementById(id);
// reset: the whole scene back to how the page starts (fruit, cutter, camera, lights, every setting). A clean reload
// is the one way that is guaranteed to reset everything, including values changed through the gizmo or panel.
btn('reset').onclick = () => { location.href = location.pathname; };

// cutter shape buttons (top right)
document.querySelectorAll('#shapes button[data-shape]').forEach((b) => { b.onclick = () => { CUT.shape = b.dataset.shape; applyCut(); }; });
applyCut();
// fruit buttons (top right)
document.querySelectorAll('#fruits button').forEach((b) => { b.onclick = () => setFruit(b.dataset.fruit); });
document.querySelector('#fruits button[data-fruit="watermelon"]')?.classList.add('on');
if (FRUIT_NAMES.includes(params.get('fruit'))) setFruit(params.get('fruit'));

// ------------------------------------------------------------------ resize / loop
// when the settings panel is not docked it opens below the top-right box, so they never overlap
function placePanel() {
  const box = document.getElementById('shapes').getBoundingClientRect();
  document.documentElement.style.setProperty('--panel-top', `${Math.round(box.bottom + 8)}px`);
}
document.querySelector('.ms-toggle')?.addEventListener('click', placePanel);
// ?thumb: portfolio-thumbnail layout (no UI / gizmo / wireframe, big title on the left, fruit on the right).
// Rendered by headless Chrome at 1920x1080 into thumbnail/ (see HANDOVER.md).
const THUMB = params.has('thumb');
if (THUMB) {
  document.body.classList.add('thumb');
  const font = document.createElement('link');
  font.rel = 'stylesheet';
  font.href = 'https://fonts.googleapis.com/css2?family=Montserrat:wght@800&display=block';
  document.head.appendChild(font);
  const css = document.createElement('style');
  css.textContent = `body.thumb #hud, body.thumb #ui, body.thumb #shapes, body.thumb .ms-panel, body.thumb .ms-toggle,
    body.thumb #loading { display: none !important; }
    body.thumb::after { content: ''; position: fixed; inset: 0; z-index: 4; pointer-events: none;
      background: linear-gradient(90deg, rgba(16, 18, 28, 0.72) 0%, rgba(16, 18, 28, 0.45) 38%, rgba(16, 18, 28, 0) 62%); }
    #thumbTitle { position: fixed; left: 2.9vw; top: 27.6vh; z-index: 5; pointer-events: none; color: #fff;
      font: 800 13.9vh/15.3vh 'Montserrat', sans-serif; letter-spacing: -0.01em;
      text-shadow: 0 0.4vh 1.6vh rgba(0, 0, 0, 0.55), 0 0 4vh rgba(0, 0, 0, 0.35); }`;
  document.head.appendChild(css);
  const title = document.createElement('div');
  title.id = 'thumbTitle';
  title.innerHTML = 'Real-Time<br>Boolean<br>Cutting';
  document.body.appendChild(title);
  // near-isometric look: a long lens (12° instead of 35°) from 2.5x further away, so the fruit keeps its size on
  // screen but its far edges no longer shrink. The fog moves back with the camera so it stays off the fruit.
  camera.position.sub(orbit.target).multiplyScalar(2.52).add(orbit.target);
  orbit.maxDistance = 40;
  scene.fog.near = 21; scene.fog.far = 34;
}
function resize() {
  const w = innerWidth, h = innerHeight;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  // narrow screens: frame the melon from further away
  camera.fov = THUMB ? 12 : w < h ? 50 : 35;
  // with the panel docked on the left, centre the picture in the free area to its right (like a shifted lens).
  // Dock the panel FIRST: before that it is hidden, its width reads 0 and the picture would not be shifted (on load).
  const docked = w >= 900;
  panel.layout(docked);
  if (THUMB) camera.setViewOffset(w, h, -w * 0.218, 0, w, h);   // thumbnail: fruit on the right, title on the left
  else if (docked) camera.setViewOffset(w, h, -(panel.el.offsetWidth + 10) / 2, 0, w, h);
  else camera.clearViewOffset();
  camera.updateProjectionMatrix();
  placePanel();
}
addEventListener('resize', resize);
resize();

// adaptive resolution while interacting (see BASE_PR): steps of 5 %, down fast when slow, up slowly when there is room
const markInput = () => { RES.lastInput = performance.now(); };
orbit.addEventListener('change', markInput);
gizmo.addEventListener('objectChange', markInput);
renderer.domElement.addEventListener('pointerdown', () => { RES.pointerDown = true; markInput(); });
addEventListener('pointerup', () => { RES.pointerDown = false; markInput(); });
renderer.domElement.addEventListener('wheel', markInput, { passive: true });
function setRes(s) {
  s = Math.round(THREE.MathUtils.clamp(s, RES.min, 1) * 20) / 20;
  if (s !== RES.applied) { renderer.setPixelRatio(BASE_PR * s); RES.applied = s; invalidate(false); }
}
function adaptRes(now, dt) {
  RES.ema += (dt - RES.ema) * 0.15;
  const active = RES.pointerDown || now - RES.lastInput < 400;
  if (!active) { setRes(1); return; }                        // still: full sharpness
  if (now >= RES.nextAdjust) {
    if (RES.ema > 1 / 45 && RES.scale > RES.min) { RES.scale -= 0.05; RES.nextAdjust = now + 150; }
    else if (RES.ema < 1 / 57 && RES.scale < 1) { RES.scale += 0.05; RES.nextAdjust = now + 400; }
  }
  setRes(RES.scale);
}

// user input and camera / gizmo motion -> redraw. Orbiting (incl. its damping coast) and gizmo hover move no shadow.
orbit.addEventListener('change', () => invalidate(false));
gizmo.addEventListener('change', () => invalidate(false));
gizmo.addEventListener('objectChange', () => invalidate());
for (const ev of ['input', 'change', 'click', 'keydown']) addEventListener(ev, () => invalidate(), true);
addEventListener('resize', () => invalidate(false));

let last = performance.now(), fpsT = 0, frames = 0, fps = 0;
function frame(now) {
  const dt = Math.min(0.1, (now - last) / 1000); last = now;
  orbit.update();            // emits 'change' while the camera moves or coasts
  adaptRes(now, dt);
  if (RD.dirty) {
    RD.dirty = false;
    if (RD.shadows) { renderer.shadowMap.needsUpdate = true; RD.shadows = false; }
    syncUniforms();
    renderer.render(scene, camera);
    frames++;
  }
  fpsT += dt;
  if (fpsT > 0.5) {
    fps = frames / fpsT; frames = 0; fpsT = 0;
    const c = cutter.position;
    hud.textContent = `${fps > 0 ? fps.toFixed(0) + ' fps' : 'idle'}  ·  res ${(BASE_PR * RES.applied).toFixed(2)}x\n${fruit} · ${CUT.shape}  size ${CUT.radius.toFixed(2)} m${CUT.kx !== 1 || CUT.ky !== 1 || CUT.kz !== 1 ? ` × (${CUT.kx.toFixed(2)}, ${CUT.ky.toFixed(2)}, ${CUT.kz.toFixed(2)})` : ''}  at (${c.x.toFixed(2)}, ${c.y.toFixed(2)}, ${c.z.toFixed(2)})`;
  }
  requestAnimationFrame(frame);
}
requestAnimationFrame(frame);

// test hooks
window.dbg = { scene, camera, orbit, shared, CUT, applyCut, renderer, gizmo, setFruit, Q, applyQuality, RES, BASE_PR, adaptRes, RD, invalidate };
if (params.has('nogizmo')) { gizmo.enabled = false; gizmoHelper.visible = false; } // test hook: hide the gizmo
if (CUTTER_SHAPES.includes(params.get('shape'))) { CUT.shape = params.get('shape'); applyCut(); }
if (THUMB) { gizmo.enabled = false; gizmoHelper.visible = false; CUT.showWire = 'off'; applyCut(); }
