// The sentences to read aloud when she learns a voice, one at a time in a
// popup. It moves on, and closes, by itself.
const READING_SHOWN_MS = 4000; // how long the last words stay
const READING_LAPSE_MS = 125000; // her side gives up after two minutes of nothing

function startReading({ root, tray }) {
  const box = root.querySelector("dialog"), part = (name) => box.querySelector("." + name);
  let timer = null, dismissed = false;
  startPopups({ root });
  box.addEventListener("close", () => { dismissed = timer !== null; });

  function finish() {
    timer = null;
    dismissed = false;
    closePopup("reading");
  }

  tray.on("state", (ev) => {
    part("hears").className = "hears light " + ev.state;
    part("hears").querySelector(".word").textContent = ev.word;
  });
  tray.on("reading", (ev) => {
    clearTimeout(timer);
    timer = setTimeout(finish, ev.sentence ? READING_LAPSE_MS : READING_SHOWN_MS);
    part("note").textContent = ev.note;
    part("sentence").textContent = ev.sentence;
    part("howto").hidden = !ev.sentence;
    box.querySelectorAll(".step").forEach((step, i) => {
      step.className = "step" + (i < ev.done ? " done" : ev.sentence && i === ev.done ? " now" : "");
      step.textContent = i < ev.done ? "✓" : i + 1;
    });
    if (ev.sentence && !dismissed) openPopup("reading");
    if (!ev.sentence && !box.open) { clearTimeout(timer); finish(); }
  });
}
