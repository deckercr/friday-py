// The Colors card: a wheel for the menu color and the title bar's.
const COLOR_SETS = {
  Lavender: ["#6144a2", "#9f82dc", "#0d0f13"],
  Blue: ["#395a93", "#6494d8", "#0c0e12"],
  Teal: ["#2d7674", "#59c0b6", "#0d1316"],
  Rose: ["#9f4160", "#e085a6", "#150e12"],
};

function startColorsCard({ root, store, cards }) {
  const theme = window.fridayTheme;
  const tools = root.querySelector("#color-tools"), inCard = root.querySelector("#colors-full"), inPopup = root.querySelector("#colors-popup"), small = root.querySelector("#colors-small");
  const wheel = root.querySelector("#color-wheel"), bright = root.querySelector("#color-light"), err = root.querySelector("#colors-error");
  const targets = Array.from(root.querySelectorAll("[data-color]")), bars = Array.from(root.querySelectorAll("[data-bar]")), sets = root.querySelector("#color-sets");
  const draw = wheel.getContext("2d"), R = wheel.width / 2, RIM = R - 4;
  let colors = { ...theme.STANDARD };
  let target = "menu";
  let place = theme.toHsl(colors.menu);  // hue and strength outlive black, white and grey, where the color itself has none
  let drawn = null;
  let changes = 0, settled = 0;  // what the hand changed, and up to where it is saved

  function choose(name) { target = name; place = theme.toHsl(colors[target]); paint(); }
  function paint() {
    targets.forEach((b) => {
      b.setAttribute("aria-pressed", String(b.dataset.color === target));
      b.querySelector("i").style.background = colors[b.dataset.color];
      if (b.dataset.color === "bottom") b.hidden = colors.bar === "solid";
      if (b.dataset.color === "top") b.querySelector("span").textContent = colors.bar === "solid" ? "Title bar" : "Bar, top";
    });
    bars.forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.bar === colors.bar)));
    root.querySelectorAll("[data-swatch]").forEach((i) => { i.style.background = colors[i.dataset.swatch]; });
    bright.value = Math.round(place[2]);
    wheel.setAttribute("aria-valuetext", colors[target]);
    wheel.setAttribute("aria-valuenow", String(Math.round(place[0])));
    const name = Object.keys(COLOR_SETS).find((n) => COLOR_SETS[n].join() === [colors.menu, colors.top, colors.bottom].join());
    cards.summary("colors", (name || "Your own") + ", " + colors.bar + " title bar");
    paintWheel();
  }
  function paintWheel() {
    const l = Math.round(Math.min(70, Math.max(35, place[2])));  // a black wheel would show nothing to choose
    if (drawn === null || drawn.l !== l) {
      drawn = document.createElement("canvas");
      drawn.width = drawn.height = wheel.width;
      drawn.l = l;
      const g = drawn.getContext("2d");
      for (let a = 0; a < 360; a += 1) {
        const fade = g.createRadialGradient(R, R, 0, R, R, RIM);
        fade.addColorStop(0, `hsl(${a}, 0%, ${l}%)`);
        fade.addColorStop(1, `hsl(${a}, 100%, ${l}%)`);
        g.fillStyle = fade;
        g.beginPath();
        g.moveTo(R, R);
        g.arc(R, R, RIM, ((a - 1) * Math.PI) / 180, ((a + 1) * Math.PI) / 180);
        g.fill();
      }
    }
    draw.clearRect(0, 0, wheel.width, wheel.height);
    draw.drawImage(drawn, 0, 0);
    const turn = (place[0] * Math.PI) / 180, far = (place[1] / 100) * (RIM - 10);
    [["#ffffff", 6], ["#000000", 2]].forEach(([color, width]) => {
      draw.strokeStyle = color;
      draw.lineWidth = width;
      draw.beginPath();
      draw.arc(R + Math.cos(turn) * far, R + Math.sin(turn) * far, 10, 0, 7);
      draw.stroke();
    });
  }
  function show(next) { changes += 1; colors = { ...colors, ...next }; theme.apply(colors); paint(); }
  function put(h, s, l) { place = [h, s, l]; show({ [target]: theme.fromHsl(h, s, l) }); }
  async function save() {
    const mine = changes;
    await saveOr(err, store, { colors });
    if (mine === changes) { settled = mine; if (store.get()) take(store.get()); }
  }

  function pick(e) {
    const r = wheel.getBoundingClientRect(), x = e.clientX - r.left - r.width / 2, y = e.clientY - r.top - r.height / 2;
    const far = Math.min(1, Math.hypot(x, y) / ((r.width / 2) * ((RIM - 10) / R)));
    put(((Math.atan2(y, x) * 180) / Math.PI + 360) % 360, far * 100, place[2]);
  }
  let dragging = false;
  wheel.addEventListener("pointerdown", (e) => { if (e.button === 0) { dragging = true; pick(e); } });
  document.addEventListener("pointermove", (e) => { if (dragging) pick(e); });
  ["pointerup", "pointercancel"].forEach((name) => document.addEventListener(name, () => { if (dragging) { dragging = false; save(); } }));
  const KEYS = { ArrowLeft: [-5, 0], ArrowRight: [5, 0], ArrowUp: [0, 5], ArrowDown: [0, -5] };
  wheel.addEventListener("keydown", (e) => {
    const step = KEYS[e.key];
    if (!step) return;
    e.preventDefault();
    put((place[0] + step[0] + 360) % 360, Math.min(100, Math.max(0, place[1] + step[1])), place[2]);
  });
  wheel.addEventListener("blur", () => { if (changes !== settled && !dragging) save(); });
  wheel.addEventListener("keyup", (e) => { if (KEYS[e.key]) save(); });
  bright.addEventListener("input", () => put(place[0], place[1], Number(bright.value)));
  bright.addEventListener("change", save);
  targets.forEach((b) => b.addEventListener("click", () => choose(b.dataset.color)));
  bars.forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.bar === "solid" && target === "bottom") target = "top";
    show({ bar: b.dataset.bar });
    choose(target);
    save();
  }));
  function wear([menu, top, bottom], bar = colors.bar) { show({ menu, top, bottom, bar }); choose(target); save(); }
  Object.entries(COLOR_SETS).forEach(([name, set]) => {
    const b = document.createElement("button"), dot = document.createElement("i"), word = document.createElement("span");
    b.type = "button";
    dot.style.background = set[1];
    word.textContent = name;
    b.append(dot, word);
    b.addEventListener("click", () => wear(set));
    sets.append(b);
  });
  root.querySelector("#colors-reset").addEventListener("click", () => { target = target === "bottom" ? "top" : target; wear(COLOR_SETS.Lavender, "gradient"); });

  // One set of tools: in the card when it is wide enough, else in the popup.
  function settle(full) {
    (full ? inCard : inPopup).append(tools);
    inCard.hidden = !full;
    small.hidden = full;
    if (full) closePopup("colors");
  }
  cards.onResize((id, full) => { if (id === "colors") settle(full); });
  settle(cards.isFull("colors"));

  function take(s) {
    if (changes !== settled) return;  // the answer to an earlier save, or another card's
    theme.apply(s.colors);
    const same = s.colors[target] === colors[target];
    colors = { ...s.colors };
    if (!same) place = theme.toHsl(colors[target]);
    if (colors.bar === "solid" && target === "bottom") choose("top"); else paint();
  }
  store.on(take);
  paint();
}
