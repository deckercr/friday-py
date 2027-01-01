// The width of Friday's panel: dragged by its left edge and kept on this
// device. Her picture keeps its shape (app.css), so it grows with the width.
(() => {
  const KEY = "friday-side";
  const STANDARD = 200, LEAST = 160, STEP = 10;
  const CHAT = 320, QWEN = 672; // what the chat and Qwen Code's pane need beside her
  const all = document.querySelector(".fw"), side = document.getElementById("side");
  const edge = document.getElementById("side-edge"), tabs = document.querySelector(".tabs");
  const picture = document.getElementById("avatar-box"), qwen = document.getElementById("qwen");

  let wanted = read();
  let held = null;

  function read() {
    let kept = NaN;
    try { kept = parseInt(localStorage.getItem(KEY), 10); } catch (e) { /* not kept here */ }
    return kept >= LEAST && kept <= 5000 ? kept : STANDARD;
  }
  function keep() {
    try { localStorage.setItem(KEY, String(wanted)); } catch (e) { /* only for now, then */ }
  }

  // As wide as leaves room beside her, and below her picture for the rest.
  function most() {
    const beside = all.clientWidth - tabs.offsetWidth - CHAT - (qwen.classList.contains("out") ? QWEN : 0);
    const style = getComputedStyle(side), gap = parseFloat(style.rowGap) || 0;
    const rest = Array.from(side.children).filter((el) => el !== picture && el !== edge && el.offsetHeight)
      .reduce((sum, el) => sum + el.offsetHeight + gap, parseFloat(style.paddingTop) + parseFloat(style.paddingBottom));
    const edges = parseFloat(style.paddingLeft) + parseFloat(style.paddingRight) + 1;
    const below = (all.clientHeight - rest - 24) * 230 / 340 + edges; // 24: room for a line more
    return Math.max(STANDARD, Math.floor(Math.min(beside, below)));
  }
  function fit() {
    const width = Math.max(LEAST, Math.min(wanted, most()));
    side.style.width = width + "px";
    edge.setAttribute("aria-valuemin", LEAST);
    edge.setAttribute("aria-valuemax", most());
    edge.setAttribute("aria-valuenow", width);
    return width;
  }
  function set(width) { wanted = width; wanted = fit(); }

  edge.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    e.preventDefault();
    try { edge.setPointerCapture(e.pointerId); } catch (err) { /* already let go */ }
    held = { x: e.clientX, width: side.offsetWidth, moved: false };
    edge.classList.add("held");
  });
  edge.addEventListener("pointermove", (e) => {
    if (!held || (!held.moved && e.clientX === held.x)) return;
    held.moved = true;
    set(held.width + held.x - e.clientX);
  });
  const letGo = () => {
    if (held && held.moved) keep(); // a mere click changes nothing
    held = null;
    edge.classList.remove("held");
  };
  for (const end of ["pointerup", "pointercancel", "lostpointercapture"]) edge.addEventListener(end, letGo);
  edge.addEventListener("dblclick", () => { set(STANDARD); keep(); });
  edge.addEventListener("keydown", (e) => {
    const by = { ArrowLeft: STEP, ArrowRight: -STEP }[e.key];
    if (!by) return;
    e.preventDefault();
    set(side.offsetWidth + by);
    keep();
  });

  new ResizeObserver(fit).observe(all);
  // The window grows for Qwen Code's pane a moment after the pane opens.
  let soon = 0;
  new MutationObserver(() => { clearTimeout(soon); soon = setTimeout(fit, 300); }).observe(qwen, { attributes: true, attributeFilter: ["class"] });
  fit();
})();
