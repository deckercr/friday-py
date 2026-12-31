// How she moves: swaying, small looks around, now and then a hand to her cheek
// or through her hair. Everything is worked out from her own measurements, in
// world space, where she faces +Z; so it fits any avatar and needs no recordings.
import * as THREE from "three";

const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const Q = () => new THREE.Quaternion();
const smooth = (x) => { x = Math.min(1, Math.max(0, x)); return x * x * x * (x * (6 * x - 15) + 10); };
const SIDES = ["left", "right"];
// Fingers curl toward the palm; the little finger curls most.
const FINGERS = { Index: 0.8, Middle: 1.0, Ring: 1.1, Little: 1.2 };
const JOINTS = { Proximal: 0.9, Intermediate: 1.0, Distal: 0.7 };
const RELAX = 0.45;
const SECONDS = { face: 4.6, hair: 3.4, lean: 4.2 };
const LEVEL_GAIN = 6;
const RELEASE_SECONDS = 0.08;
const BLINK_SECONDS = 0.15;
const MOST_LEAN = 1.35; // further, and her hair would leave the picture
const VIEW_ANGLE = 22; // degrees; the camera in avatar.js has the same

export class Motion {
  constructor(vrm) {
    this.vrm = vrm;
    this.flip = vrm.meta && vrm.meta.metaVersion === "0" ? -1 : 1; // VRM 0 mirrors x and z rotations
    this.idle = 1;     // 0 still, 1 as designed, 2 lively
    this.mouth = 1;    // how far her mouth opens; 1 is what the avatar's maker meant
    this.level = 0;    // how loud she speaks now
    this.state = "idle";
    this.can = new Set(["lean"]);
    this.t = 0;
    this.act = null;
    this.nextAct = 4;
    this.lastSide = 1;
    this.look = { x: 0, y: 0, toX: 0, toY: 0, next: 1 };
    this.open = 0;
    this.blinkT = -1;
    this.nextBlink = 2;
    const hips = this.bone("hips");
    this.hipsAt = hips ? hips.position.clone() : null;
    vrm.scene.updateMatrixWorld(true);
    this.arms = { left: this.measureArm("left"), right: this.measureArm("right") };
    this.pose(0);
    vrm.update(0);
    vrm.scene.updateMatrixWorld(true);
    this.measureHead();
    this.hair = this.findHair();
    if (this.arms.left && this.arms.right && this.cheek) { this.can.add("face"); this.can.add("hair"); }
  }

  bone(name) { return this.vrm.humanoid.getNormalizedBoneNode(name); }

  // In the T-pose: which way the fingers and the palm point, as the hand sees it.
  measureArm(side) {
    const upper = this.bone(side + "UpperArm"), lower = this.bone(side + "LowerArm"), hand = this.bone(side + "Hand"), knuckle = this.bone(side + "MiddleProximal");
    if (!upper || !lower || !hand || !knuckle) return null;
    const tip = this.bone(side + "MiddleDistal") || this.bone(side + "MiddleIntermediate") || knuckle;
    const turned = hand.getWorldQuaternion(Q()).invert(), at = hand.getWorldPosition(V());
    return {
      side, upper, lower, hand,
      finger: knuckle.getWorldPosition(V()).sub(at).normalize().applyQuaternion(turned),
      palm: V(0, -1, 0).applyQuaternion(turned),
      reach: tip.getWorldPosition(V()).distanceTo(at) + 0.02,
    };
  }

  measureHead() {
    const head = this.bone("head"), at = head.getWorldPosition(V()), v = V(), face = [], skin = [];
    this.headAt = at;
    this.top = at.y;
    this.vrm.scene.traverse((o) => {
      if (!o.isMesh || !o.visible) return;
      const names = o.name + ((o.parent && o.parent.name) || "");
      if (/face/i.test(names)) face.push(o);
      else if (!/hair/i.test(names)) skin.push(o);
      const index = o.geometry.index, count = index ? index.count : o.geometry.attributes.position.count;
      for (let i = 0; i < count; i += 7) {
        o.getVertexPosition(index ? index.getX(i) : i, v);
        o.localToWorld(v);
        if (v.y > this.top && Math.abs(v.x - at.x) < 0.3) this.top = v.y;
      }
    });
    if (this.top < at.y + 0.1) this.top = at.y + 0.25;
    this.top = Math.min(this.top, at.y + 0.5);
    const ray = new THREE.Raycaster(), found = {};
    for (const s of [1, -1]) {
      const inside = V(at.x, at.y + 0.035, at.z + 0.02), dir = V(s * 0.8, -0.05, 0.6).normalize();
      ray.set(inside.clone().addScaledVector(dir, 0.4), dir.clone().negate());
      const hit = ray.intersectObjects(face, false)[0] || ray.intersectObjects(skin, false)[0];
      if (hit) found[s] = head.worldToLocal(hit.point.clone());
    }
    this.cheek = found[1] && found[-1] ? found : null;
    if (this.cheek) this.faceHalf = Math.abs(head.localToWorld(found[1].clone()).x - at.x);
  }

  // What hangs from her head and swings by itself.
  findHair() {
    const head = this.vrm.humanoid.getRawBoneNode("head"), joints = this.vrm.springBoneManager ? [...this.vrm.springBoneManager.joints] : [];
    const onHead = (o) => { for (; o; o = o.parent) if (o === head) return true; return false; };
    return joints.filter((joint) => onHead(joint.bone)).map((joint) => ({
      joint, power: joint.settings.gravityPower, dir: joint.settings.gravityDir.clone(), at: joint.bone.getWorldPosition(V()),
    }));
  }

  // Where the camera sees her whole head with a little air above it.
  standardView() {
    const far = 1.62, height = far * 2 * Math.tan(THREE.MathUtils.degToRad(VIEW_ANGLE / 2)), y = this.top - height * 0.43;
    return { pos: V(this.headAt.x, y, this.headAt.z + far), target: V(this.headAt.x, y, this.headAt.z) };
  }

  allowed(kind) { return this.can.has(kind) && (kind === "lean" || this.state !== "speaking"); } // a hand would hide her mouth
  start(kind, side) {
    if (this.act || !this.allowed(kind)) return false;
    this.lastSide = side || -this.lastSide;
    this.act = { kind, s: this.lastSide, t: 0, len: SECONDS[kind] };
    return true;
  }
  stop() { this.act = null; this.calmHair(); }

  set(name, x, y, z) { const b = this.bone(name); if (b) b.rotation.set(x * this.flip, y, z * this.flip); }

  pose(dt) {
    const a = this.idle, t = this.t, A = this.act;
    const sway = (Math.sin(t * 0.62) + 0.55 * Math.sin(t * 0.37 + 1.3)) / 1.55;
    let lean = 0, tilt = 0, turn = 0, nod = 0, calm = 1;
    if (A) {
      const u = A.t / A.len, w = smooth(u / 0.25) * smooth((1 - u) / 0.3);
      if (A.kind === "lean") lean = Math.sin(u * 2 * Math.PI) * A.s * 1.5 * Math.min(1, w * 1.4);
      if (A.kind === "face") { tilt = -A.s * 0.13 * w; turn = -A.s * 0.05 * w; nod = 0.03 * w; calm = 1 - 0.5 * w; } // she holds still for it
      if (A.kind === "hair") {
        const before = smooth(u / 0.25) * smooth((0.5 - u) / 0.12), toss = smooth((u - 0.4) / 0.14) * smooth((0.86 - u) / 0.24);
        tilt = A.s * 0.10 * (toss - before);
        turn = A.s * (0.08 * before - 0.30 * toss);
        nod = 0.05 * before - 0.09 * toss;
      }
    }
    const move = MOST_LEAN * Math.tanh((sway * a * calm + lean * Math.max(0.6, a)) / MOST_LEAN);
    const breath = Math.sin(t * 1.5) * (0.012 + 0.008 * Math.min(1, a));
    if (this.hipsAt) this.bone("hips").position.copy(this.hipsAt).x += move * 0.010 * this.flip;
    this.set("spine", 0, move * 0.02, -move * 0.030);
    this.set("chest", breath, move * 0.025, -move * 0.030);
    this.set("upperChest", breath * 0.6, move * 0.02, -move * 0.018);
    const L = this.look;
    if (t > L.next) { L.toY = (Math.random() - 0.5) * 0.5; L.toX = (Math.random() - 0.5) * 0.12; L.next = t + 1.8 + Math.random() * 3.5; }
    const near = 1 - Math.exp(-dt * 3.2);
    L.y += (L.toY - L.y) * near;
    L.x += (L.toX - L.x) * near;
    const looks = Math.min(1.3, a) * (A && A.kind !== "lean" ? 0.35 : 1);
    this.set("neck", nod * 0.4, L.y * looks * 0.35 + turn * 0.4, move * 0.022 + tilt * 0.4);
    this.set("head", L.x * looks + nod * 0.6 + Math.sin(t * 0.8) * 0.01 * a, L.y * looks * 0.65 + turn * 0.6, move * 0.034 + tilt * 0.6 + Math.sin(t * 0.45 + 2) * 0.025 * a);
    this.set("leftShoulder", 0, 0, breath * 0.6);
    this.set("rightShoulder", 0, 0, -breath * 0.6);
    this.set("leftUpperArm", 0, 0, -1.2 + move * 0.012 + breath);
    this.set("rightUpperArm", 0, 0, 1.2 + move * 0.012 - breath);
    this.set("leftLowerArm", 0, 0, -0.15);
    this.set("rightLowerArm", 0, 0, 0.15);
    for (const side of SIDES) this.fingers(side, RELAX, 1);
    if (A && A.kind !== "lean") {
      this.vrm.humanoid.normalizedHumanBonesRoot.updateMatrixWorld(true);
      if (A.kind === "face") this.touchFace(A); else this.flipHair(A);
    }
  }

  fingers(side, relax, spread) {
    const dir = (side === "left" ? -1 : 1) * this.flip;
    for (const [finger, w] of Object.entries(FINGERS)) {
      for (const [joint, jw] of Object.entries(JOINTS)) {
        const b = this.bone(side + finger + joint);
        if (b) b.rotation.z = dir * relax * (spread === 1 ? w : 0.75 + (w - 0.8) * spread) * jw;
      }
    }
    for (const joint of ["Metacarpal", "Proximal", "Distal"]) {
      const b = this.bone(side + "Thumb" + joint);
      if (b) b.rotation.y = -dir * relax * 0.5;
    }
    const hand = this.bone(side + "Hand");
    if (hand) hand.rotation.set(0, 0, dir * relax * 0.25);
  }
  // The fingers of a hand at work: straighter and closer, the hand itself as it is.
  curl(arm, w, to) {
    const as = arm.hand.quaternion.clone();
    this.fingers(arm.side, RELAX + (to - RELAX) * w, 1 - w * 0.6);
    arm.hand.quaternion.copy(as);
  }

  aim(bone, from, to) {
    const turn = Q().setFromUnitVectors(from.normalize(), to.normalize());
    bone.quaternion.copy(bone.parent.getWorldQuaternion(Q()).invert().multiply(turn.multiply(bone.getWorldQuaternion(Q()))));
    bone.updateMatrixWorld(true);
  }
  // Shoulder and elbow turned so the wrist comes to `wrist`, the elbow toward `pole`,
  // the hand along `finger` with its palm to `palm`. w: 0 the resting arm, 1 all the way;
  // `bulge` leads it around her body.
  reach(arm, wrist, pole, finger, palm, w, bulge) {
    const S = arm.upper.getWorldPosition(V()), E = arm.lower.getWorldPosition(V()), W = arm.hand.getWorldPosition(V());
    const l1 = S.distanceTo(E), l2 = E.distanceTo(W);
    const way = W.clone().lerp(wrist, w).addScaledVector(bulge, Math.sin(Math.PI * w)).sub(S);
    const far = Math.min(l1 + l2 - 0.002, Math.max(Math.abs(l1 - l2) + 0.01, way.length()));
    way.normalize();
    const side = E.clone().sub(S).lerp(pole, w);
    side.addScaledVector(way, -side.dot(way)).normalize();
    const along = (l1 * l1 - l2 * l2 + far * far) / (2 * far), out = Math.sqrt(Math.max(0, l1 * l1 - along * along));
    const goal = S.clone().addScaledVector(way, far);
    this.aim(arm.upper, E.sub(S), way.clone().multiplyScalar(along).addScaledVector(side, out));
    const elbow = arm.lower.getWorldPosition(V());
    this.aim(arm.lower, arm.hand.getWorldPosition(V()).sub(elbow), goal.sub(elbow));
    const axes = (x, y) => { const up = y.clone().addScaledVector(x, -y.dot(x)).normalize(); return new THREE.Matrix4().makeBasis(x, up, x.clone().cross(up)); };
    const want = Q().setFromRotationMatrix(axes(finger.clone().normalize(), palm).multiply(axes(arm.finger, arm.palm).transpose()));
    const turned = arm.hand.getWorldQuaternion(Q()).slerp(want, smooth(w));
    arm.hand.quaternion.copy(arm.hand.parent.getWorldQuaternion(Q()).invert().multiply(turned));
    arm.hand.updateMatrixWorld(true);
  }
  // Directions as her head has them, however it is turned.
  headAxes() {
    const q = this.bone("head").getWorldQuaternion(Q()).multiply(Q().setFromAxisAngle(V(0, 1, 0), this.flip < 0 ? Math.PI : 0));
    return (x, y, z) => V(x, y, z).applyQuaternion(q);
  }

  touchFace(A) {
    const u = A.t / A.len, s = A.s, w = smooth(u / 0.3) * smooth((1 - u) / 0.32), arm = this.arms[s > 0 ? "left" : "right"], h = this.headAxes();
    const out = h(s * 0.8, 0, 0.6).normalize(), finger = h(-s * 0.18, 0.93, -0.18).normalize(), stroke = Math.sin(A.t * 2.4) * 0.006;
    const wrist = this.bone("head").localToWorld(this.cheek[s].clone()).addScaledVector(out, 0.022).addScaledVector(finger, stroke - arm.reach * 0.86);
    this.reach(arm, wrist, V(s * 0.55, -1, 0.15), finger, out.clone().negate(), w, V(s * 0.05, 0, 0.10));
    this.curl(arm, w, 0.22);
  }
  // In beside her neck, then out and back, taking the hair along.
  flipHair(A) {
    const u = A.t / A.len, s = A.s, arm = this.arms[s > 0 ? "left" : "right"], h = this.headAxes(), head = this.bone("head").getWorldPosition(V());
    const w = smooth(u / 0.32) * smooth((1 - u) / 0.36), away = smooth((u - 0.42) / 0.2);
    const tip = h(s * (this.faceHalf + 0.035), -0.045, 0.055).lerp(h(s * (this.faceHalf + 0.17), 0.02, -0.03), away).add(head).add(h(0, Math.sin(Math.PI * away) * 0.035, 0));
    const finger = h(-s * 0.25, 0.75, -0.6).lerp(h(s * 0.55, 0.65, -0.5), away).normalize(), palm = h(-s, 0, -0.2).lerp(h(-s * 0.5, -0.4, 0.8), away);
    this.reach(arm, tip.addScaledVector(finger, -arm.reach * 0.8), V(s * 0.75, -1, 0.1), finger, palm, w, V(s * 0.06, 0, 0.12));
    this.curl(arm, w, 0.18);
    const gust = smooth((u - 0.42) / 0.1) * smooth((0.72 - u) / 0.2), blown = V(s * 0.75, 0.25, -0.6).normalize();
    for (const { joint, power, dir, at } of this.hair) {
      const g = gust * Math.min(1, Math.max(0, (at.x - this.headAt.x) * s / 0.05 + 0.4)); // the hair on that side
      joint.settings.gravityPower = power + g * 0.55;
      joint.settings.gravityDir.copy(dir).lerp(blown, Math.min(1, g * 1.5)).normalize();
    }
  }
  calmHair() {
    for (const { joint, power, dir } of this.hair) { joint.settings.gravityPower = power; joint.settings.gravityDir.copy(dir); }
  }

  step(dt) {
    this.t += dt;
    if (this.act) {
      this.act.t += dt;
      if (this.act.t >= this.act.len) { this.stop(); this.nextAct = this.t + (6 + Math.random() * 9) / Math.max(0.35, this.idle); }
    } else if (this.idle > 0.05 && this.t > this.nextAct) {
      const kinds = ["face", "hair", "lean", "lean"].filter((kind) => this.allowed(kind));
      this.start(kinds[Math.floor(Math.random() * kinds.length)]);
    }
    this.pose(dt);
    const face = this.vrm.expressionManager;
    if (face) {
      if (this.blinkT < 0 && this.t > this.nextBlink) this.blinkT = 0;
      if (this.blinkT >= 0) {
        this.blinkT += dt;
        const over = this.blinkT > BLINK_SECONDS;
        face.setValue("blink", over ? 0 : Math.sin((this.blinkT / BLINK_SECONDS) * Math.PI));
        if (over) { this.blinkT = -1; this.nextBlink = this.t + 2 + Math.random() * 4; }
      }
      this.open = Math.max(Math.min(1, this.level * LEVEL_GAIN * this.mouth), this.open - dt / RELEASE_SECONDS); // opens at once, closes quickly
      face.setValue("aa", this.open);
    }
    this.vrm.update(dt);
  }
}
