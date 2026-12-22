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
  const micDot = root.querySelector("#mic-dot");
  const micText = root.querySelector("#mic-text");
  const micLevel = root.querySelector("#mic-level");
  const micSelect = root.querySelector("#mic-select");
  const speakersSelect = root.querySelector("#speakers-select");
  const MIC_WORDS = {
    working: "Working",
    unplugged: "Unplugged — plug it back in",
    silent: "No sound — try replugging it",
    no_canceller: "Echo canceller not running",
    stalled: "Reconnecting…",
  };
  let micReport = null;  // the tray's latest mic_status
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
    micSelect.disabled = !on || audioBusy || !micSelect.options.length;
    speakersSelect.disabled = !on || audioBusy || !speakersSelect.options.length;
    note.hidden = on;
    if (!on) { audioBusy = false; audioStatus.textContent = ""; }
  }

  // Fill a picker with the devices (text only), the current one selected.
  // A current device that has gone (unplugged) stays listed, marked.
  function fillSelect(select, devices, current) {
    const list = (devices || []).slice();
    if (current && !list.some((d) => d.name === current)) list.push({ name: current, label: current + " (not connected)", gone: true });
    select.textContent = "";
    list.forEach((d) => {
      const opt = document.createElement("option");
      opt.value = d.name;
      opt.textContent = d.label || d.name;
      if (d.gone) opt.disabled = true;
      select.appendChild(opt);
    });
    select.value = current || "";
  }
  function paintMic() {
    const r = micReport;
    const status = r && MIC_WORDS[r.status] ? r.status : "";
    micDot.className = "mdot " + status;
    micText.textContent = status ? MIC_WORDS[status] + (r.device ? " (" + r.device + ")" : "") : "—";
    micText.title = r && r.current ? r.current : "";
    fillSelect(micSelect, r ? r.mics : [], r ? r.current : "");
    fillSelect(speakersSelect, r ? r.speakers : [], r ? r.current_speakers : "");
    if (!status) micLevel.style.width = "0%";
    trayState();
  }
  micSelect.addEventListener("change", () => {
    if (tray && micSelect.value) tray.send({ type: "set_mic", name: micSelect.value });
  });
  speakersSelect.addEventListener("change", () => {
    if (tray && speakersSelect.value) tray.send({ type: "set_speakers", name: speakersSelect.value });
  });
  function setMuted(m) { mute.setAttribute("aria-checked", m ? "true" : "false"); }
  mute.addEventListener("click", () => {
    const on = mute.getAttribute("aria-checked") !== "true";
    if (tray && tray.send({ type: "mute", on })) setMuted(on);
  });
  restartAudio.addEventListener("click", () => {
    if (tray) tray.send({ type: "restart_audio" });
  });
  if (tray) {
    tray.on("connection", (up) => {
      if (!up) { setMuted(false); micReport = null; paintMic(); }
      else tellTray();  // a new connection starts out "closed" in the tray
      trayState();
    });
    tray.on("mic_status", (ev) => { micReport = ev; paintMic(); });
    tray.on("mic_level", (ev) => {
      // Already a meter position 0..1 (the tray scales it: mic_status.py LEVEL_FLOOR_DB).
      const v = Math.max(0, Math.min(1, Number(ev.value) || 0));
      micLevel.style.width = Math.round(v * 100) + "%";
    });
    tray.on("mic", (ev) => setMuted(!!ev.muted));
    tray.on("audio", (ev) => {
      const words = { waiting: "Waiting…", restarting: "Restarting…", done: "Done", error: "Error" };
      audioBusy = ev.state === "waiting" || ev.state === "restarting";
      audioStatus.textContent = (words[ev.state] || "") + (ev.detail ? " " + ev.detail : "");
      // A failed or refused switch leaves the pickers showing the old devices again.
      if (ev.state === "done" || ev.state === "error") paintMic();
      else trayState();
    });
  }
  // The tray lists devices and sends the mic level only while Settings is shown.
  function tellTray() { if (tray) tray.send({ type: "settings_open", on: visible }); }
  trayState();
  load();

  return {
    setVisible(v) {
      visible = v;
      tellTray();
      setPolling();
      if (v) load();
    },
  };
}
