// The Settings tab: voice choice and speed, service dots, and the laptop's mic and audio controls.
function startSettings({ root, tray }) {
  const radios = Array.from(root.querySelectorAll('input[name="voice"]'));
  const speed = root.querySelector("#voice-speed");
  const speedVal = root.querySelector("#voice-speed-val");
  const voiceErr = root.querySelector("#voice-error");
  const svcErr = root.querySelector("#svc-error");
  const restartVoice = root.querySelector("#restart-voice");
  const mute = root.querySelector("#mute-switch");
  const restartAudio = root.querySelector("#restart-audio");
  const audioStatus = root.querySelector("#audio-status");
  const note = root.querySelector("#tray-note");
  let saved = null;     // last settings the server confirmed
  let timer = null;
  let visible = false;
  let audioBusy = false;

  function showErr(el, text) { el.textContent = text || ""; el.hidden = !text; }
  function fmt(v) { return Number(v).toFixed(2); }
  function paint(s) {
    saved = s;
    radios.forEach((r) => { r.checked = r.value === s.voice; });
    speed.value = s.speed;
    speedVal.textContent = fmt(s.speed);
  }
  async function errorText(r) {
    try { const j = await r.json(); if (j && j.detail) return String(j.detail); } catch (e) { /* not JSON */ }
    return "Couldn't save (" + r.status + ")";
  }
  async function load() {
    try {
      const r = await fetch("/api/settings");
      if (r.ok) paint(await r.json());
    } catch (e) { /* backend unreachable; keep what is shown */ }
  }
  async function save(change) {
    showErr(voiceErr, "");
    try {
      const r = await fetch("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(change),
      });
      if (!r.ok) throw new Error(await errorText(r));
      paint(await r.json());
    } catch (e) {
      showErr(voiceErr, e.message || "Couldn't save");
      if (saved) paint(saved);
    }
  }
  radios.forEach((r) => r.addEventListener("change", () => { if (r.checked) save({ voice: r.value }); }));
  speed.addEventListener("input", () => { speedVal.textContent = fmt(speed.value); });
  speed.addEventListener("change", () => save({ speed: Number(speed.value) }));

  async function refreshServices() {
    try {
      const r = await fetch("/api/services");
      if (!r.ok) return;
      const { services } = await r.json();
      root.querySelectorAll(".svc").forEach((row) => {
        const st = services[row.dataset.svc] || "off";
        const dot = row.querySelector(".sdot");
        dot.className = "sdot " + st;
        dot.title = st;
      });
    } catch (e) { /* leave the dots as they were */ }
  }
  restartVoice.addEventListener("click", async () => {
    restartVoice.disabled = true;
    const label = restartVoice.textContent;
    restartVoice.textContent = "Restarting…";
    showErr(svcErr, "");
    try {
      const r = await fetch("/api/services/voice/restart", { method: "POST" });
      let body = {};
      try { body = await r.json(); } catch (e) { /* no body */ }
      if (!r.ok || body.ok === false) showErr(svcErr, body.message || body.detail || "Restart failed (" + r.status + ")");
    } catch (e) {
      showErr(svcErr, "Restart failed");
    }
    restartVoice.textContent = label;
    restartVoice.disabled = false;
    refreshServices();
  });
  function setPolling() {
    if (visible && !timer) { refreshServices(); timer = setInterval(refreshServices, 5000); }
    if (!visible && timer) { clearInterval(timer); timer = null; }
  }

  function trayState() {
    const on = !!tray && tray.connected();
    mute.disabled = !on;
    restartAudio.disabled = !on || audioBusy;
    note.hidden = on;
    if (!on) { audioBusy = false; audioStatus.textContent = ""; }
  }
  function setMuted(m) { mute.setAttribute("aria-checked", m ? "true" : "false"); }
  mute.addEventListener("click", () => {
    const on = mute.getAttribute("aria-checked") !== "true";
    if (tray && tray.send({ type: "mute", on })) setMuted(on);
  });
  restartAudio.addEventListener("click", () => {
    if (tray) tray.send({ type: "restart_audio" });
  });
  if (tray) {
    tray.on("connection", (up) => { if (!up) setMuted(false); trayState(); });
    tray.on("mic", (ev) => setMuted(!!ev.muted));
    tray.on("audio", (ev) => {
      const words = { waiting: "Waiting…", restarting: "Restarting…", done: "Done", error: "Error" };
      audioBusy = ev.state === "waiting" || ev.state === "restarting";
      audioStatus.textContent = (words[ev.state] || "") + (ev.detail ? " " + ev.detail : "");
      trayState();
    });
  }
  trayState();
  load();

  return {
    setVisible(v) {
      visible = v;
      setPolling();
      if (v) load();
    },
  };
}
