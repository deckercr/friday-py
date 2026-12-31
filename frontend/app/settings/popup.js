// Popups for what is rarely needed. They close with Close, Escape or a click
// beside them, unless whoever opened one says it must stay.
const popupMayClose = new Map();
function openPopup(id, { mayClose = () => true } = {}) {
  const box = document.getElementById("popup-" + id);
  popupMayClose.set(id, mayClose);
  if (!box.open) box.showModal();
}
function closePopup(id) {
  const box = document.getElementById("popup-" + id);
  if (box.open && popupMayClose.get(id)()) box.close();
}

function startPopups({ root }) {
  root.querySelectorAll("dialog.popup").forEach((box) => {
    const id = box.id.slice("popup-".length), shut = () => closePopup(id);
    let pressedBeside = false;
    const beside = (e) => {
      const r = box.getBoundingClientRect();
      return e.target === box && (e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom);
    };
    box.addEventListener("pointerdown", (e) => { pressedBeside = beside(e); });
    box.addEventListener("click", (e) => { if (pressedBeside && beside(e)) shut(); });  // not a drag that ended out there
    box.addEventListener("cancel", (e) => { if (e.target === box) { e.preventDefault(); shut(); } });
    box.addEventListener("keydown", (e) => { if (e.key === "Escape" && !popupMayClose.get(id)()) e.preventDefault(); });
    box.querySelector("[data-close]").addEventListener("click", shut);
  });
  root.querySelectorAll("[data-popup]").forEach((b) => b.addEventListener("click", () => openPopup(b.dataset.popup)));
}
