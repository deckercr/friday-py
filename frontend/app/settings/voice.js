// The Voice card: which voice she has and how fast she speaks.
function startVoiceCard({ root, store, cards }) {
  const radios = Array.from(root.querySelectorAll('input[name="voice"]'));
  const speed = root.querySelector("#voice-speed");
  const speedVal = root.querySelector("#voice-speed-val");
  const voiceErr = root.querySelector("#voice-error");

  function fmt(v) { return Number(v).toFixed(2); }
  store.on((s) => {
    radios.forEach((r) => { r.checked = r.value === s.voice; });
    speed.value = s.speed;
    speedVal.textContent = fmt(s.speed);
    cards.summary("voice", (s.voice === "piper" ? "Piper" : "GPT-SoVITS") + ", speed " + fmt(s.speed));
  });
  const save = (change) => saveOr(voiceErr, store, change);
  radios.forEach((r) => r.addEventListener("change", () => { if (r.checked) save({ voice: r.value }); }));
  speed.addEventListener("input", () => { speedVal.textContent = fmt(speed.value); });
  speed.addEventListener("change", () => save({ speed: Number(speed.value) }));
}
