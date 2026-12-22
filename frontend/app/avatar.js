// Friday's avatar: a VRM model in the side panel. Her mouth follows the
// speech level the tray sends; the rest is a gentle idle motion.
import * as THREE from "three";
import { GLTFLoader } from "three/addons/loaders/GLTFLoader.js";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { VRMLoaderPlugin, VRMUtils } from "@pixiv/three-vrm";

const FRAME_SECONDS = 1 / 30;
const LEVEL_GAIN = 6;
const RELEASE_SECONDS = 0.08;
const LEVEL_TIMEOUT_SECONDS = 0.3;
const RELAX = 0.45;
// Fingers curl toward the palm; the little finger curls most.
const FINGERS = { Index: 0.8, Middle: 1.0, Ring: 1.1, Little: 1.2 };
const JOINTS = { Proximal: 0.9, Intermediate: 1.0, Distal: 0.7 };

export function startAvatar(canvas, { url }) {
  const off = { setLevel() {} };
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
  const giveUp = () => {
    showLoading(false);
    if (box) box.hidden = true, box.style.display = "none";
    canvas.hidden = true;
    canvas.style.display = "none";
    return off;
  };

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  } catch (e) {
    return giveUp();
  }
  renderer.setPixelRatio(window.devicePixelRatio);
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(22, 230 / 340, 0.1, 20);
  camera.position.set(0, 1.35, 1.9);
  const controls = new OrbitControls(camera, canvas);
  controls.target.set(0, 1.3, 0);
  controls.minDistance = 0.3;
  controls.maxDistance = 8;
  controls.zoomSpeed = 1.2;
  controls.update();
  scene.add(new THREE.AmbientLight(0xffffff, 0.9));
  const sun = new THREE.DirectionalLight(0xffffff, 1.6);
  sun.position.set(1, 2, 2);
  scene.add(sun);

  let home = { pos: camera.position.clone(), target: controls.target.clone() };
  canvas.addEventListener("dblclick", () => {
    camera.position.copy(home.pos);
    controls.target.copy(home.target);
    controls.update();
  });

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

  let vrm = null, flip = 1, failed = false;
  showLoading(true);
  const loader = new GLTFLoader();
  loader.register((p) => new VRMLoaderPlugin(p));
  loader.load(
    url,
    (gltf) => {
      vrm = gltf.userData.vrm;
      if (!vrm) { failed = true; giveUp(); return; }
      flip = vrm.meta && vrm.meta.metaVersion === "0" ? -1 : 1; // VRM 0 mirrors x and z rotations
      VRMUtils.rotateVRM0(vrm);
      scene.add(vrm.scene);
      showLoading(false);
      const bone = (n) => vrm.humanoid.getNormalizedBoneNode(n);
      const head = bone("head");
      if (head) {
        const p = new THREE.Vector3();
        head.getWorldPosition(p);
        camera.position.set(0, p.y - 0.05, 1.5);
        controls.target.set(0, p.y - 0.1, 0);
        controls.update();
        home = { pos: camera.position.clone(), target: controls.target.clone() };
      }
      // Arms down from the T-pose.
      const set = (n, z) => { const b = bone(n); if (b) b.rotation.z = z * flip; };
      set("leftUpperArm", -1.2); set("rightUpperArm", 1.2);
      set("leftLowerArm", -0.15); set("rightLowerArm", 0.15);
      relaxHands();
    },
    showProgress,
    () => { failed = true; giveUp(); }
  );

  function relaxHands() {
    const h = vrm.humanoid;
    for (const side of ["left", "right"]) {
      const dir = (side === "left" ? -1 : 1) * flip;
      for (const [f, fw] of Object.entries(FINGERS)) {
        for (const [j, jw] of Object.entries(JOINTS)) {
          const b = h.getNormalizedBoneNode(side + f + j);
          if (b) b.rotation.z = dir * RELAX * fw * jw;
        }
      }
      for (const j of ["Metacarpal", "Proximal", "Distal"]) {
        const b = h.getNormalizedBoneNode(side + "Thumb" + j);
        if (b) b.rotation.y = -dir * RELAX * 0.5;
      }
      const w = h.getNormalizedBoneNode(side + "Hand");
      if (w) w.rotation.z = dir * RELAX * 0.25;
    }
  }

  let target = 0, mouth = 0, lastLevelAt = -Infinity;
  let nextBlink = 2, blinkT = -1;
  let t = 0, last = performance.now() / 1000, sinceFrame = 0;

  function frame() {
    requestAnimationFrame(frame);
    if (failed) return;
    const now = performance.now() / 1000;
    const dt = Math.min(now - last, 0.1);
    last = now;
    sinceFrame += dt;
    if (sinceFrame < FRAME_SECONDS * 0.9) return;
    if (!visible()) { sinceFrame = 0; return; }
    const step = Math.min(sinceFrame, 0.1);
    sinceFrame = 0;
    t += step;
    fitToCanvas();
    if (vrm) {
      const h = vrm.humanoid;
      const chest = h.getNormalizedBoneNode("chest") || h.getNormalizedBoneNode("spine");
      if (chest) { chest.rotation.x = Math.sin(t * 1.6) * 0.02 * flip; chest.rotation.z = Math.sin(t * 0.5) * 0.015 * flip; }
      const head = h.getNormalizedBoneNode("head");
      if (head) { head.rotation.y = Math.sin(t * 0.37) * 0.12; head.rotation.x = Math.sin(t * 0.53) * 0.05 * flip; }
      const em = vrm.expressionManager;
      if (em) {
        if (t > nextBlink && blinkT < 0) blinkT = 0;
        if (blinkT >= 0) {
          blinkT += step;
          em.setValue("blink", Math.sin(Math.min(1, blinkT / 0.15) * Math.PI));
          if (blinkT > 0.15) { blinkT = -1; em.setValue("blink", 0); nextBlink = t + 2 + Math.random() * 4; }
        }
        const goal = now - lastLevelAt > LEVEL_TIMEOUT_SECONDS ? 0 : target;
        mouth = Math.max(goal, mouth - step / RELEASE_SECONDS); // instant attack, quick release
        em.setValue("aa", mouth);
      }
      vrm.update(step);
    }
    controls.update();
    renderer.render(scene, camera);
  }
  requestAnimationFrame(frame);

  return {
    setLevel(value) {
      const v = Number(value);
      target = Number.isFinite(v) ? Math.min(1, Math.max(0, v * LEVEL_GAIN)) : 0;
      lastLevelAt = performance.now() / 1000;
    },
  };
}

try {
  window.fridayAvatar = startAvatar(document.getElementById("avatar"), { url: "/api/avatar" });
} catch (e) {
  const box = document.getElementById("avatar-box");
  if (box) box.hidden = true;
  window.fridayAvatar = { setLevel() {} };
}
