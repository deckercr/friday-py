// The cards of the Settings tab: folded, moved and resized by the user, and
// kept that way on this device. Moving happens only while arranging, so no
// card moves when a slider was meant.
const CARDS_KEY = "friday-cards";
const CARDS_STANDARD = {
  order: ["sound", "avatar", "backups", "weather", "colors", "voice", "system"],
  full: ["sound", "avatar", "system"],
  folded: ["voice", "system"],
};

function startCards({ root, storage = window.localStorage }) {
  const box = root.querySelector("#cards");
  const arrange = root.querySelector("#cards-arrange"), standard = root.querySelector("#cards-standard"), hint = root.querySelector("#cards-hint");
  const cards = new Map(Array.from(box.querySelectorAll("[data-card]")).map((el) => [el.dataset.card, el]));
  const resized = [], troubles = new Map();
  let layout = read();
  let arranging = false;

  // Whatever is stored, every card is there exactly once.
  function read() {
    let kept = null;
    try { kept = JSON.parse(storage.getItem(CARDS_KEY)); } catch (e) { /* none, or not ours */ }
    const known = (list) => [...new Set(list)].filter((id) => cards.has(id));
    const ok = kept && kept.v === 1 && ["order", "full", "folded"].every((k) => Array.isArray(kept[k]));
    const from = ok ? kept : CARDS_STANDARD;
    return { order: known([...from.order, ...CARDS_STANDARD.order]), full: known(from.full), folded: known(from.folded) };
  }
  function keep() {
    try { storage.setItem(CARDS_KEY, JSON.stringify({ v: 1, ...layout })); } catch (e) { /* only for this time then */ }
  }
  function paint() {
    const at = document.activeElement;
    if (layout.order.some((id, i) => box.children[i] !== cards.get(id))) {
      layout.order.forEach((id) => box.append(cards.get(id)));  // moved, never made again: every control keeps its state
      if (box.contains(at)) at.focus({ preventScroll: true });
    }
    cards.forEach((el, id) => {
      const folded = layout.folded.includes(id), full = layout.full.includes(id);
      el.classList.toggle("full", full);
      el.classList.toggle("folded", folded);
      el.querySelector(".card-body").hidden = folded || arranging;
      const head = el.querySelector(".card-head");
      head.setAttribute("aria-expanded", String(!folded));
      head.hidden = arranging;
      const tools = el.querySelector(".card-tools");
      tools.hidden = !arranging;
      tools.querySelector("[data-half]").setAttribute("aria-pressed", String(!full));
      tools.querySelector("[data-full]").setAttribute("aria-pressed", String(full));
    });
    box.classList.toggle("arranging", arranging);
    standard.hidden = hint.hidden = !arranging;
    arrange.textContent = arranging ? "Done" : "Arrange";
    arrange.classList.toggle("quiet", !arranging);
    arrange.setAttribute("aria-pressed", String(arranging));
  }
  function change(next) { layout = { ...layout, ...next }; keep(); paint(); }
  function moveTo(id, place) {
    const order = layout.order.filter((other) => other !== id);
    order.splice(Math.max(0, Math.min(order.length, place)), 0, id);
    change({ order });
  }
  function setArranging(on) { if (arranging !== on) { arranging = on; held = null; paint(); } }

  function button(text, label, onClick) {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = text;
    b.setAttribute("aria-label", label);
    b.addEventListener("click", onClick);
    return b;
  }
  cards.forEach((el, id) => {
    const name = el.querySelector(".card-name").textContent;
    el.querySelector(".card-head").addEventListener("click", () => {
      change({ folded: layout.folded.includes(id) ? layout.folded.filter((x) => x !== id) : [...layout.folded, id] });
    });
    const tools = document.createElement("div"), grip = document.createElement("span"), title = document.createElement("span"), width = document.createElement("span");
    tools.className = "card-tools";
    grip.className = "grip";
    grip.textContent = "⠿";
    title.className = "card-name grow";
    title.textContent = name;
    const up = button("↑", "Move " + name + " earlier", () => moveTo(id, layout.order.indexOf(id) - 1));
    const down = button("↓", "Move " + name + " later", () => moveTo(id, layout.order.indexOf(id) + 1));
    up.className = down.className = "quiet";
    width.className = "seg";
    const setFull = (on) => {
      change({ full: on ? [...new Set([...layout.full, id])] : layout.full.filter((x) => x !== id) });
      resized.forEach((fn) => fn(id, on));
    };
    const half = button("Half", name + ": half width", () => setFull(false)), full = button("Full", name + ": full width", () => setFull(true));
    half.dataset.half = full.dataset.full = "";
    width.append(half, full);
    tools.append(grip, title, up, down, width);
    el.prepend(tools);
  });
  arrange.addEventListener("click", () => setArranging(!arranging));
  standard.addEventListener("click", () => {
    try { storage.removeItem(CARDS_KEY); } catch (e) { /* nothing was kept */ }
    layout = read();
    paint();
    cards.forEach((el, id) => resized.forEach((fn) => fn(id, layout.full.includes(id))));
  });

  // Dragging. The card goes to the place of the one under the pointer, once
  // for each card it comes over: rows of two sizes would swing back and forth.
  let held = null, over = null;
  const cardAt = (e) => {
    const el = document.elementFromPoint(e.clientX, e.clientY);
    const card = el && el.closest("[data-card]");
    return card && box.contains(card) ? card.dataset.card : null;
  };
  function letGo() { if (held) cards.get(held).classList.remove("held"); held = null; }
  box.addEventListener("pointerdown", (e) => {
    const card = e.target.closest("[data-card]");
    if (!arranging || !card || e.button !== 0 || e.target.closest("button")) return;
    held = over = card.dataset.card;
    card.classList.add("held");
    e.preventDefault();
  });
  document.addEventListener("pointermove", (e) => {
    if (!held) return;
    const id = cardAt(e);
    if (id === over) return;
    over = id;
    if (id && id !== held) { moveTo(held, layout.order.indexOf(id)); over = cardAt(e); }
  });
  ["pointerup", "pointercancel"].forEach((name) => document.addEventListener(name, letGo));

  paint();
  return {
    // What a folded card still tells, and whether something in it needs a look.
    summary(id, text) { const el = cards.get(id); if (el) { const sum = el.querySelector(".card-sum"); sum.textContent = text; sum.title = text; } },
    // `what` keeps apart the things in one card that can go wrong.
    problem(id, on, what = "") {
      const el = cards.get(id), now = troubles.get(id) || new Set();
      if (on) now.add(what); else now.delete(what);
      troubles.set(id, now);
      if (el) el.classList.toggle("trouble", now.size > 0);
    },
    isFull: (id) => layout.full.includes(id),
    onResize(fn) { resized.push(fn); },
    done() { setArranging(false); },
  };
}
