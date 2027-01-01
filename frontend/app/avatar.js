// Friday's avatar: a VRM model in the side panel. Her mouth follows the
// speech level the tray sends; how she moves is in motion.js.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";
import { Motion } from "./motion.js";

const FRAME_SECONDS = 1 / 30;
const LEVEL_TIMEOUT_SECONDS = 0.3;

// The same calls where she can't be shown.
function noAvatar() {
  return {
    setLevel() {}, setState() {}, setMovement() {}, resetView() {}, onMoved() {}, onShown() {},
    view: () => null, name: () => null, failed: () => null, show: () => Promise.reject(new Error("no avatar here")),
  };
}

export function startAvatar(canvas, { settings }) {
  const loading = document.getElementById("avatar-loading");
  const box = document.getElementById("avatar-box");
  const fill = document.getElementById("avatar-fill");
  const pct = document.getElementById("avatar-pct");
  const showLoading = (on) => { if (loading) loading.hidden = !on; };
  const mb = (n) => (n / 1048576).toFixed(1);
  const showProgress = (ev) => {
    if (!ev) return;
    if (ev.lengthComputable && ev.total) {
      if (fill) { fill.style.opacity = "1"; fill.style.width = Math.min(100, ev.loaded / ev.total * 100) + "%"; }
      if (pct) pct.textContent = mb(ev.loaded) + " of " + mb(ev.total) + " MB";
    } else {
      if (fill) { fill.style.opacity = "0.4"; fill.style.width = "100%"; }
      if (pct) pct.textContent = mb(ev.loaded || 0) + " MB";
    }
  };
  const showBox = (on) => { if (box) box.hidden = !on; };

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  } catch (e) {
    showBox(false);
    return noAvatar();
  }
  renderer.setPixelRatio(window.devicePixelRatio);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(22, 230 / 340, 0.1, 20);
  const controls = new OrbitControls(camera, canvas);
  controls.minDistance = 0.3;
  controls.maxDistance = 8;
  controls.zoomSpeed = 1.2;
  scene.add(new THREE.AmbientLight(0xffffff, 0.9));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(1, 2, 2);
  scene.add(sun);

  let vrm = null, motion = null, worn = null, newest = 0;
  let failed = null; // the chosen one, when it couldn't be shown at the start
  const light = document.getElementById("light");
  let idle = 1, mouth = 1, state = light && light.classList.contains("speaking") ? "speaking" : "idle"; // told before this started
  let level = 0, lastLevelAt = -Infinity;
  let moved = false;
  const movedTold = [], shownTold = [];
  const tellMoved = (on) => { moved = on; movedTold.forEach((fn) => fn(moved)); };

  // Views are kept from her head, in metres, so they fit where it is.
  const fromHead = (place) => place.toArray().map((n, i) => Math.round((n - motion.headAt.getComponent(i)) * 10000) / 10000);
  const ownView = () => { const s = settings.get(); return (s && s.views && s.views[worn]) || null; };
  function goHome() {
    if (!motion) return;
    const own = ownView(), standard = motion.standardView();
    camera.position.copy(own ? new THREE.Vector3(...own.pos).add(motion.headAt) : standard.pos);
    controls.target.copy(own ? new THREE.Vector3(...own.target).add(motion.headAt) : standard.target);
    controls.update();
    tellMoved(false);
  }
  const seenFrom = () => [camera.position, controls.target].map((place) => fromHead(place).join()).join();
  let heldFrom = "";
  controls.addEventListener("start", () => { if (motion) heldFrom = seenFrom(); });
  controls.addEventListener("end", () => { if (motion && seenFrom() !== heldFrom) tellMoved(true); }); // a mere click moves nothing
  canvas.addEventListener("dblclick", goHome);

  function visible() {
    return !document.hidden && canvas.offsetParent !== null && canvas.clientWidth > 0 && canvas.clientHeight > 0;
  }
  let sized = "";
  function fitToCanvas() {
    const w = canvas.clientWidth, h = canvas.clientHeight;
    const key = w + "x" + h;
    if (key === sized) return;
    sized = key;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  const loader = new GLTFLoader();
  loader.register((p) => new VRMLoaderPlugin(p));

  // Loads one beside the one she wears and swaps when it is ready, so a file
  // that can't be shown changes nothing.
  async function wear(name, url) {
    const mine = ++newest;
    showBox(true);
    if (fill) fill.style.width = "0%";
    if (pct) pct.textContent = "";
    showLoading(true);
    let scene2 = null;
    try {
      const gltf = await loader.loadAsync(url, (ev) => { if (mine === newest) showProgress(ev); });
      const next = gltf.userData.vrm;
      scene2 = next ? next.scene : gltf.scene;
      if (!next) throw new Error("not a VRM");
      if (mine !== newest) throw new Error("another one was chosen since");
      VRMUtils.rotateVRM0(next);
      const itsMotion = new Motion(next);
      Object.assign(itsMotion, { idle, mouth, state });
      if (vrm) { scene.remove(vrm.scene); VRMUtils.deepDispose(vrm.scene); }
      vrm = next;
      motion = itsMotion;
      worn = name;
      scene.add(vrm.scene);
      goHome();
    } catch (e) {
      if (scene2) VRMUtils.deepDispose(scene2);
      throw e;
    } finally {
      if (mine === newest) { showLoading(false); showBox(!!vrm); }
    }
  }
  const address = (name) => "/api/avatars/" + encodeURIComponent(name);
  async function show(name, file) {
    const url = file ? URL.createObjectURL(file) : address(name);
    try {
      await wear(name, url);
      failed = null;
      shownTold.forEach((fn) => fn(name));
    } catch (e) {
      if (!vrm) first();  // it came before the first one was there
      throw e;
    } finally { if (file) URL.revokeObjectURL(url); }
  }
  // The chosen one, or else any that can be shown: she is never without a
  // picture because of one bad file.
  async function first() {
    let at = newest, chosen = null;
    try {
      const { current, avatars } = await (await fetch("/api/avatars")).json();
      chosen = current;
      const others = avatars.map((a) => a.name).filter((name) => name !== current);
      for (const name of [current, ...others].filter(Boolean)) {
        if (vrm || newest !== at) return;  // the user has chosen one meanwhile
        at += 1;
        try {
          await wear(name, address(name));
          if (name !== chosen) failed = chosen;
          shownTold.forEach((fn) => fn(name));
          return;
        } catch (e) { console.warn("Can't show " + name, e); }
      }
    } catch (e) { /* no answer, so none to show */ }
    if (vrm || newest !== at) return;
    failed = chosen;
    showLoading(false);
    showBox(false);
    shownTold.forEach((fn) => fn(null));
  }
  showLoading(true);
  first();

  let seenView = null;
  settings.on((s) => {
    const view = JSON.stringify(s.views);
    if (view !== seenView && !moved) goHome();
    seenView = view;
  });

  let last = performance.now() / 1000, sinceFrame = 0;

  function frame() {
    requestAnimationFrame(frame);
    const now = performance.now() / 1000;
    const dt = Math.min(now - last, 0.1);
    last = now;
    sinceFrame += dt;
    if (sinceFrame < FRAME_SECONDS * 0.9) return;
    if (!visible()) { sinceFrame = 0; return; }
    const step = Math.min(sinceFrame, 0.1);
    sinceFrame = 0;
    fitToCanvas();
    if (!motion) return;
    motion.level = now - lastLevelAt > LEVEL_TIMEOUT_SECONDS ? 0 : level;
    motion.step(step);
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);

  return {
    setLevel(value) {
      const v = Number(value);
      level = Number.isFinite(v) ? Math.max(0, v) : 0;
      lastLevelAt = performance.now() / 1000;
    },
    setState(word) { state = word; if (motion) motion.state = word; },
    setMovement(idlePercent, mouthPercent) {
      idle = idlePercent / 50;
      mouth = mouthPercent / 100;
      if (motion) Object.assign(motion, { idle, mouth });
    },
    show,
    name: () => worn,
    failed: () => failed,
    view: () => (motion ? { pos: fromHead(camera.position), target: fromHead(controls.target) } : null),
    resetView: goHome,
    onMoved(fn) { movedTold.push(fn); fn(moved); },
    onShown(fn) { shownTold.push(fn); if (worn) fn(worn); },
    get motion() { return motion; },
  };
}

try {
  window.fridayAvatar = startAvatar(document.getElementById("avatar"), { settings: window.fridaySettings });
} catch (e) {
  const box = document.getElementById("avatar-box");
  if (box) box.hidden = true;
  window.fridayAvatar = noAvatar();
}
document.dispatchEvent(new Event("friday-avatar"));
