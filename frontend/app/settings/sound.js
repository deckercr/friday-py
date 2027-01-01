// The Sound card: this laptop's mic, speakers and mutes. All of it goes through the tray.
function startSoundCard({ root, tray, visible, cards }) {
  const mute = root.querySelector("#mute-switch");
  const voiceOff = root.querySelector("#voice-switch");
  const restartAudio = root.querySelector("#restart-audio");
  const audioStatus = root.querySelector("#audio-status");
  const note = root.querySelector("#tray-note");
  const micDot = root.querySelector("#mic-dot");
  const micText = root.querySelector("#mic-text");
  const micLevel = root.querySelector("#mic-level");
  const micSelect = root.querySelector("#mic-select");
  const speakersSelect = root.querySelector("#speakers-select");
  const micVolume = root.querySelector("#mic-volume");
  const micVolumeVal = root.querySelector("#mic-volume-val");
  const micVolumeNote = root.querySelector("#mic-volume-note");
  const speakersVolume = root.querySelector("#speakers-volume");
  const speakersVolumeVal = root.querySelector("#speakers-volume-val");
  let draggingVolume = false;
  let draggingSpeakersVolume = false;
  const MIC_WORDS = {
    working: "Working",
    unplugged: "Unplugged — plug it back in",
    silent: "No sound — try replugging it",
    no_canceller: "Echo canceller not running",
    stalled: "Reconnecting…",
  };
  let micReport = null;  // the tray's latest mic_status
  let audioBusy = false;

  function trayState() {
    const on = !!tray && tray.connected();
    mute.disabled = voiceOff.disabled = !on;
    restartAudio.disabled = !on || audioBusy;
    micSelect.disabled = !on || audioBusy || !micSelect.options.length;
    speakersSelect.disabled = !on || audioBusy || !speakersSelect.options.length;
    micVolume.disabled = !on || audioBusy || !(micReport && micReport.current && Number.isFinite(micReport.volume));
    speakersVolume.disabled = !on || audioBusy || !(micReport && micReport.current_speakers && Number.isFinite(micReport.speakers_volume));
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
    paintMicVolume();
    paintSpeakersVolume();
    trayState();
    const chosen = (select, volume) => (select.selectedOptions[0] ? select.selectedOptions[0].textContent + (Number.isFinite(volume) ? " " + volume + "%" : "") : "");
    cards.summary("sound", r ? [chosen(micSelect, r.volume), chosen(speakersSelect, r.speakers_volume)].filter(Boolean).join(", ") : "");
    cards.problem("sound", status && status !== "working");
  }
  function paintMicVolume() {
    const r = micReport;
    const v = r && Number.isFinite(r.volume) ? r.volume : null;
    if (!draggingVolume) {
      micVolume.value = v === null ? 0 : v;
      micVolumeVal.textContent = v === null ? "—" : v + "%";
    }
    const base = r && Number.isFinite(r.base_volume) ? r.base_volume : null;
    micVolumeNote.textContent = base === null ? "" : "Normal level: " + base + "%";
    micVolumeNote.hidden = base === null;
  }
  micVolume.addEventListener("pointerdown", () => { draggingVolume = true; });
  micVolume.addEventListener("input", () => { draggingVolume = true; micVolumeVal.textContent = micVolume.value + "%"; });
  micVolume.addEventListener("change", () => {
    if (tray) tray.send({ type: "set_mic_volume", value: Number(micVolume.value) });
    draggingVolume = false;
  });
  ["pointerup", "pointercancel", "blur"].forEach((name) => {
    micVolume.addEventListener(name, () => { setTimeout(() => { draggingVolume = false; paintMicVolume(); }, 300); });  // after "change" has sent the value
  });
  function paintSpeakersVolume() {
    const r = micReport;
    const v = r && Number.isFinite(r.speakers_volume) ? r.speakers_volume : null;
    if (!draggingSpeakersVolume) {
      speakersVolume.value = v === null ? 0 : v;
      speakersVolumeVal.textContent = v === null ? "—" : v + "%";
    }
  }
  speakersVolume.addEventListener("pointerdown", () => { draggingSpeakersVolume = true; });
  speakersVolume.addEventListener("input", () => { draggingSpeakersVolume = true; speakersVolumeVal.textContent = speakersVolume.value + "%"; });
  speakersVolume.addEventListener("change", () => {
    if (tray) tray.send({ type: "set_speakers_volume", value: Number(speakersVolume.value) });
    draggingSpeakersVolume = false;
  });
  ["pointerup", "pointercancel", "blur"].forEach((name) => {
    speakersVolume.addEventListener(name, () => { setTimeout(() => { draggingSpeakersVolume = false; paintSpeakersVolume(); }, 300); });
  });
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
  function setVoiceMuted(m) { voiceOff.setAttribute("aria-checked", m ? "true" : "false"); }
  voiceOff.addEventListener("click", () => {
    const on = voiceOff.getAttribute("aria-checked") !== "true";
    if (tray && tray.send({ type: "mute_voice", on })) setVoiceMuted(on);
  });
  restartAudio.addEventListener("click", () => {
    if (tray) tray.send({ type: "restart_audio" });
  });
  if (tray) {
    tray.on("connection", (up) => {
      if (!up) { setMuted(false); setVoiceMuted(false); micReport = null; paintMic(); }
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
    tray.on("voice", (ev) => setVoiceMuted(!!ev.muted));
    tray.on("audio", (ev) => {
      const words = { waiting: "Waiting…", restarting: "Restarting…", tuning: "Tuning the mic — stay quiet for a moment…", done: "Done", error: "Error" };
      audioBusy = ev.state === "waiting" || ev.state === "restarting" || ev.state === "tuning";
      audioStatus.textContent = (words[ev.state] || "") + (ev.state !== "tuning" && ev.detail ? " " + ev.detail : "");
      // A failed or refused switch leaves the pickers showing the old devices again.
      if (ev.state === "done" || ev.state === "error") paintMic();
      else trayState();
    });
  }

  // The tray lists devices and sends the mic level only while Settings is shown.
  function tellTray() { if (tray) tray.send({ type: "settings_open", on: visible() }); }
  trayState();

  return { setVisible: tellTray };
}
