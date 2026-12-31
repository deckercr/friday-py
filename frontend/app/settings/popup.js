// Popups for what is rarely needed. They close with Close, Escape or a click
// beside them, unless whoever opened one says it must stay.
const popupMayClose = new Map();
function openPopup(id, { mayClose = () => true } = {}) {
  const box = document.getElementById("popup-" + id);
  popupMayClose.set(id, mayClose);
  if (!box.open) box.showModal();
}
// `how` is "button", or "away" for Escape and a click beside it.
function closePopup(id, how = "button") {
  const box = document.getElementById("popup-" + id);
  if (box.open && popupMayClose.get(id)(how)) box.close();
}

function startPopups({ root }) {
  root.querySelectorAll("dialog.popup").forEach((box) => {
    const id = box.id.slice("popup-".length), away = () => closePopup(id, "away");
    let pressedBeside = false;
    const beside = (e) => {
      const r = box.getBoundingClientRect();
      return e.target === box && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom);
    };
    box.addEventListener("pointerdown", (e) => { pressedBeside = beside(e); });
    box.addEventListener("click", (e) => { if (pressedBeside && beside(e)) away(); });  // not a drag that ended out there
    box.addEventListener("cancel", (e) => { if (e.target === box) { e.preventDefault(); away(); } });
    box.addEventListener("keydown", (e) => { if (e.key === "Escape" && !popupMayClose.get(id)("away")) e.preventDefault(); });
    box.querySelector("[data-close]").addEventListener("click", () => closePopup(id));
  });
  root.querySelectorAll("[data-popup]").forEach((b) => b.addEventListener("click", () => openPopup(b.dataset.popup)));
}
