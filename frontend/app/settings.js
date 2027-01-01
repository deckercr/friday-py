// The Settings tab: voice choice and speed, service dots, and the laptop's mic and audio controls.
function startSettings({ root, tray }) {
  const radios = Array.from(root.querySelectorAll('input[name="voice"]'));
  const speed = root.querySelector("#voice-speed");
  const speedVal = root.querySelector("#voice-speed-val");
  const voiceErr = root.querySelector("#voice-error");
  const unitRadios = Array.from(root.querySelectorAll('input[name="units"]'));
  const homeLine = root.querySelector("#weather-home");
  const placeQ = root.querySelector("#place-q");
  const placeSearch = root.querySelector("#place-search");
  const placeResults = root.querySelector("#place-results");
  const weatherErr = root.querySelector("#weather-error");
  const svcErr = root.querySelector("#svc-error");
  const restartVoice = root.querySelector("#restart-voice");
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
    homeLine.textContent = "Home: " + (s.home && s.home.name ? s.home.name : "not set");
    unitRadios.forEach((r) => { r.checked = r.value === s.units; });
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
  async function save(change, errEl = voiceErr) {
    showErr(errEl, "");
    try {
      const r = await fetch("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(change),
      });
      if (!r.ok) throw new Error(await errorText(r));
      paint(await r.json());
    } catch (e) {
      showErr(errEl, e.message || "Couldn't save");
      if (saved) paint(saved);
    }
  }
  radios.forEach((r) => r.addEventListener("change", () => { if (r.checked) save({ voice: r.value }); }));
  speed.addEventListener("input", () => { speedVal.textContent = fmt(speed.value); });
  speed.addEventListener("change", () => save({ speed: Number(speed.value) }));
  unitRadios.forEach((r) => r.addEventListener("change", () => { if (r.checked) save({ units: r.value }, weatherErr); }));

  async function searchPlaces() {
    const q = placeQ.value.trim();
    showErr(weatherErr, "");
    placeResults.replaceChildren();
    if (q.length < 2) { showErr(weatherErr, "Type at least 2 letters."); return; }
    placeSearch.disabled = true;
    try {
      const r = await fetch("/api/settings/places?q=" + encodeURIComponent(q));
      if (!r.ok) throw new Error(await errorText(r));
      const { places } = await r.json();
      if (!places || !places.length) showErr(weatherErr, "No places found.");
      (places || []).slice(0, 5).forEach((p) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = p.name;
        b.addEventListener("click", async () => {
          await save({ home: { name: p.name, latitude: p.latitude, longitude: p.longitude } }, weatherErr);
          placeResults.replaceChildren();
        });
        placeResults.appendChild(b);
      });
    } catch (e) {
      showErr(weatherErr, e.message || "The place search didn't answer.");
    }
    placeSearch.disabled = false;
  }
  placeSearch.addEventListener("click", searchPlaces);
  placeQ.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); searchPlaces(); } });

  async function refreshServices() {
    try {
      const r = await fetch("/api/services");
      if (!r.ok) return;
      const { services, details } = await r.json();
      root.querySelectorAll(".svc").forEach((row) => {
        const st = services[row.dataset.svc] || "off";
        const dot = row.querySelector(".sdot");
        dot.className = "sdot " + st;
        dot.title = st;
      });
      root.querySelectorAll("[data-detail]").forEach((el) => {
        const text = details && details[el.dataset.detail];
        el.textContent = typeof text === "string" && text ? text : "—";
        el.title = el.textContent === "—" ? "" : el.textContent;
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
    const refresh = () => { refreshServices(); refreshDevices(); };
    if (visible && !timer) { refresh(); timer = setInterval(refresh, 5000); }
    if (!visible && timer) { clearInterval(timer); timer = null; }
  }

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

  // ---- Connection ----
  // The addresses live on the laptop, so all of this goes through the tray.
  const SIDE_NAMES = { local: "Local", remote: "Remote (Tailscale)" };
  const modeRadios = Array.from(root.querySelectorAll('input[name="server-mode"]'));
  const addr = { local: root.querySelector("#server-local"), remote: root.querySelector("#server-remote") };
  const findBtn = { local: root.querySelector("#find-local"), remote: root.querySelector("#find-remote") };
  const found = { local: root.querySelector("#found-local"), remote: root.querySelector("#found-remote") };
  const serverSave = root.querySelector("#server-save");
  const serverStatus = root.querySelector("#server-status");
  const serverErr = root.querySelector("#server-error");
  let server = null;                                // the tray's latest server event
  const edited = { local: false, remote: false };   // typed in since the last save
  let submitted = null;                             // what this page last asked to save
  const searching = { local: false, remote: false };

  function paintServer() {
    const on = !!server && !!tray && tray.connected();
    modeRadios.forEach((r) => { r.disabled = !on; r.checked = !!server && r.value === server.mode; });
    ["local", "remote"].forEach((side) => {
      addr[side].disabled = !on;
      if (server && !edited[side]) addr[side].value = server[side];
      findBtn[side].disabled = !on || searching[side];
      findBtn[side].textContent = searching[side] ? "Searching…" : "Find";
    });
    serverSave.disabled = !on || !(edited.local || edited.remote);
    if (!on) serverStatus.textContent = tray && tray.connected() ? "Not available: the address is set outside this page" : "This needs the tray app.";
    else {
      const place = SIDE_NAMES[server.via] + " (" + server.current + ")";
      serverStatus.textContent = server.waiting ? "Switching when she's idle… now on " + place
        : (server.answering === false ? "Not answering: " : "Connected through ") + place;
    }
    showErr(serverErr, on ? server.error : "");
  }
  modeRadios.forEach((r) => r.addEventListener("change", () => {
    if (!r.checked || !tray) return;
    tray.send({ type: "server_mode", mode: r.value });
    paintServer();  // the choice shows once the tray has taken it
    serverStatus.textContent = "Checking…";
  }));
  serverSave.addEventListener("click", () => {
    const values = { local: addr.local.value, remote: addr.remote.value, request: Math.random().toString(36).slice(2) };
    if (!tray || !tray.send(Object.assign({ type: "server_save" }, values))) return;
    submitted = values;
    serverSave.disabled = true;
    serverStatus.textContent = "Saving…";
  });
  ["local", "remote"].forEach((side) => {
    addr[side].addEventListener("input", () => { edited[side] = true; paintServer(); });
    findBtn[side].addEventListener("click", () => { if (tray) tray.send({ type: "server_find", which: side }); });
  });
  if (tray) {
    tray.on("connection", (up) => {
      if (!up) { server = null; searching.local = searching.remote = false; }
      paintServer();
    });
    tray.on("server", (ev) => { server = ev; paintServer(); });
    tray.on("server_saved", (ev) => {  // as the tray keeps them: a pasted link becomes its address
      if (server) server = Object.assign({}, server, { local: ev.local, remote: ev.remote });
      // Only the reply to this page's latest save clears its boxes; anything
      // typed since, or typed in another window, isn't saved: keep it.
      if (submitted && ev.request === submitted.request) {
        ["local", "remote"].forEach((side) => { if (addr[side].value === submitted[side]) edited[side] = false; });
        submitted = null;
      }
      paintServer();
    });
    tray.on("server_found", (ev) => {
      const box = found[ev.which];
      if (!box) return;
      searching[ev.which] = ev.state === "searching";
      box.textContent = "";
      (ev.hosts || []).forEach((host) => {
        const btn = document.createElement("button");
        btn.type = "button";
        btn.textContent = "Found Mindforge at " + host + " — use it";
        btn.addEventListener("click", () => {
          addr[ev.which].value = host;
          edited[ev.which] = !server || host !== server[ev.which];
          box.textContent = "";
          paintServer();
        });
        box.appendChild(btn);
      });
      if (ev.detail) {
        const line = document.createElement("div");
        line.className = "hint";
        line.textContent = ev.detail;
        box.appendChild(line);
      }
      paintServer();
    });
  }
  paintServer();

  // ---- Devices and keys ----
  // Keys never reach this page: the tray fetches a new one for this laptop itself.
  const devList = root.querySelector("#device-list"), devNote = root.querySelector("#device-note"), devErr = root.querySelector("#device-error");
  const refusedLine = root.querySelector("#refused-line"), refusedMore = root.querySelector("#refused-more"), refusedList = root.querySelector("#refused-list");
  let devices = null;      // the latest GET /api/devices answer
  let renewing = false;    // the tray is fetching a new key
  let removing = null;     // the device whose Remove was pressed once
  let removeTimer = null;

  function ago(seconds) {
    const m = Math.round((Date.now() / 1000 - seconds) / 60);
    if (m < 1) return "just now";
    if (m < 60) return m + " min ago";
    return new Date(seconds * 1000).toLocaleString([], { month: "short", day: "numeric", hour: "numeric", minute: "2-digit" });
  }
  function span(cls, text) {
    const el = document.createElement("span");
    el.className = cls;
    el.textContent = text;
    return el;
  }
  function paintDevices() {
    if (!devices) return;
    // The rows are made again, so a keyboard user's place has to be put back.
    const at = devList.contains(document.activeElement) ? document.activeElement.dataset.device : null;
    devList.textContent = "";
    devices.devices.forEach((d) => {
      const row = document.createElement("div");
      row.className = "drow";
      const added = new Date(d.added + "T12:00:00");
      row.append(
        span("sdot " + (d.connected ? "up" : "off"), ""),
        span("grow", d.name + (d.this ? " (this laptop)" : "")),
        span("when", "key from " + (isNaN(added) ? "—" : added.toLocaleDateString([], { month: "short", day: "numeric" }))),
        span("when", d.connected ? "connected now" : d.last_seen ? "last seen " + ago(d.last_seen) : "never connected"));
      const btn = document.createElement("button");
      btn.type = "button";
      btn.dataset.device = d.name;
      if (d.this) {
        btn.textContent = renewing ? "Changing…" : "New key";
        btn.disabled = renewing || !tray || !tray.connected();
        btn.addEventListener("click", () => {
          showErr(devErr, "");
          devNote.hidden = true;
          if (tray.send({ type: "new_key" })) { renewing = true; paintDevices(); }
        });
      } else {
        btn.textContent = removing === d.name ? "Really remove?" : "Remove";
        btn.addEventListener("click", () => removeDevice(d.name));
      }
      row.append(btn);
      devList.appendChild(row);
      if (d.name === at) btn.focus({ preventScroll: true });
    });
    if (!devices.devices.length) devList.append(span("hint", "No device is paired."));
    const total = devices.refused.reduce((n, r) => n + r.count, 0);
    refusedLine.textContent = "Refused in the last 24 hours: " + (total || "none");
    refusedMore.hidden = !total;
    if (!total) refusedList.hidden = true;
    refusedMore.textContent = refusedList.hidden ? "Details" : "Hide";
    refusedList.textContent = "";
    devices.refused.forEach((r) => {
      const row = document.createElement("div");
      row.className = "drow";
      row.append(span("grow", r.address), span("when", r.count + (r.count === 1 ? " try" : " tries")), span("when", "last " + ago(r.last)));
      refusedList.appendChild(row);
    });
  }
  let devAsked = 0, devShown = 0;  // the newest list asked for, and the newest shown
  async function refreshDevices() {
    const mine = ++devAsked;
    try {
      const r = await fetch("/api/devices");
      const answer = r.ok ? await r.json() : null;
      if (answer && mine > devShown) { devShown = mine; devices = answer; }
    } catch (e) { /* keep the list that is shown */ }
    paintDevices();  // also without an answer: the buttons may have changed
  }
  async function removeDevice(name) {
    clearTimeout(removeTimer);
    if (removing !== name) {  // a second press within 5 s does it
      removing = name;
      removeTimer = setTimeout(() => { removing = null; paintDevices(); }, 5000);
      paintDevices();
      return;
    }
    removing = null;
    showErr(devErr, "");
    try {
      const r = await fetch("/api/devices/" + encodeURIComponent(name) + "/remove", { method: "POST" });
      if (!r.ok) showErr(devErr, (await r.json()).detail || "Couldn't remove it");
    } catch (e) { showErr(devErr, "Couldn't remove it"); }
    refreshDevices();
  }
  refusedMore.addEventListener("click", () => { refusedList.hidden = !refusedList.hidden; paintDevices(); });
  if (tray) {
    tray.on("connection", (up) => { if (!up) renewing = false; paintDevices(); });
    tray.on("device_key", (ev) => {
      renewing = ev.state === "working";
      showErr(devErr, ev.state === "error" ? ev.detail : "");
      devNote.textContent = "This laptop has a new key. The old one no longer works.";
      devNote.hidden = ev.state !== "done";
      refreshDevices();
    });
  }

  // ---- Backups ----
  const $ = (id) => root.querySelector("#" + id);
  const bNow = $("backup-now"), bAuto = $("backup-auto"), bTime = $("backup-time"), bKeep = $("backup-keep");
  const bErr = $("backup-error"), bLast = $("backup-last"), bWhere = $("backup-where"), bNext = $("backup-next");
  const bList = $("backup-list"), rPanel = $("restore-panel"), rConfirm = $("restore-confirm");
  const rStatus = $("restore-status"), rErr = $("restore-error");
  let bState = null;          // latest GET /api/backups answer
  let bBusy = false;          // a Back up now call is in flight
  let restoring = null;       // { name, before, started } while a restore is awaited
  let restoreReady = false;   // compare succeeded for restorePick
  let saving = false;
  let restorePick = null;     // backup name shown in the confirm panel
  let restoreTimer = null;

  function fmtSize(n) {
    n = Number(n) || 0;
    if (n >= 1048576) return (n / 1048576).toFixed(1) + " MB";
    return Math.max(1, Math.round(n / 1024)) + " KB";
  }
  function fmtTime(iso) {
    const d = new Date(iso);
    return isNaN(d) ? String(iso || "—") : d.toLocaleString();
  }
  function labelOf(name) {
    const m = /^friday-\d{8}-\d{6}-([a-z-]+)\.dump$/.exec(name);
    return m ? m[1] : "";
  }
  function backupsBusy() { return bBusy || !!restoring || !!(bState && bState.running); }
  function paintBackupButtons() {
    const busy = backupsBusy();
    bNow.disabled = busy;
    bNow.textContent = bBusy || (bState && bState.running && !restoring) ? "Backing up…" : "Back up now";
    rConfirm.disabled = busy || !restoreReady;
    bList.querySelectorAll("button").forEach((b) => { b.disabled = busy; });
  }
  function paintBackups(s) {
    bState = s;
    const dumps = s.dumps || [];
    const real = dumps.find((d) => !labelOf(d.name)) || dumps[0];
    bLast.textContent = real ? "Last backup: " + fmtTime(real.time) + " (" + fmtSize(real.size) + ")" : "No backups yet";
    bWhere.textContent = (s.folder || "") + " — " + s.count + " backup" + (s.count === 1 ? "" : "s") + ", " + fmtSize(s.total_size) + " in all";
    const sch = s.schedule || {};
    bAuto.setAttribute("aria-checked", sch.enabled ? "true" : "false");
    if (document.activeElement !== bTime && sch.time) bTime.value = sch.time;
    if (document.activeElement !== bKeep && s.keep) bKeep.value = s.keep;
    bNext.textContent = sch.enabled && sch.next_run ? "Next backup: " + fmtTime(sch.next_run) : "Automatic backups are off";
    bList.textContent = "";
    dumps.forEach((d) => {
      const row = document.createElement("div");
      row.className = "brow";
      const when = document.createElement("span");
      when.className = "when";
      when.textContent = fmtTime(d.time);
      const size = document.createElement("span");
      size.className = "size";
      size.textContent = fmtSize(d.size);
      row.append(when);
      if (labelOf(d.name)) {
        const tag = document.createElement("span");
        tag.className = "tag";
        tag.textContent = labelOf(d.name) === "before-restore" ? "before restore" : labelOf(d.name);
        row.append(tag);
      }
      const btn = document.createElement("button");
      btn.type = "button";
      btn.textContent = "Restore…";
      btn.addEventListener("click", () => openRestore(d));
      row.append(size, btn);
      bList.appendChild(row);
    });
    paintBackupButtons();
  }
  async function msgOf(r, fallback) {
    let body = {};
    try { body = await r.json(); } catch (e) { /* no body */ }
    if (r.status === 409) return "Another backup or restore is running.";
    let d = body.detail;
    if (d && typeof d !== "string") {
      d = Array.isArray(d) ? d.map((x) => (x && x.msg) || (typeof x === "string" ? x : JSON.stringify(x))).join("; ") : JSON.stringify(d);
    }
    return body.message || d || fallback + " (" + r.status + ")";
  }
  async function loadBackups() {
    try {
      const r = await fetch("/api/backups");
      if (!r.ok) return null;
      const s = await r.json();
      paintBackups(s);
      return s;
    } catch (e) { return null; }  // backend unreachable; keep what is shown
  }
  bNow.addEventListener("click", async () => {
    bBusy = true;
    showErr(bErr, "");
    paintBackupButtons();
    try {
      const r = await fetch("/api/backups/run", { method: "POST" });
      if (!r.ok) showErr(bErr, await msgOf(r, "Backup failed"));
      else {
        const b = await r.json().catch(() => ({}));
        if (b.ok === false) showErr(bErr, b.message || "Backup failed");
      }
    } catch (e) { showErr(bErr, "Backup failed"); }
    bBusy = false;
    await loadBackups();
    paintBackupButtons();
  });
  async function saveSchedule() {
    if (saving) return;
    showErr(bErr, "");
    const keep = Number(bKeep.value);
    const wasOn = bState && bState.schedule ? !!bState.schedule.enabled : false;
    const setSaved = () => {
      if (!bState) return;
      bAuto.setAttribute("aria-checked", wasOn ? "true" : "false");
      bTime.value = bState.schedule.time; bKeep.value = bState.keep;
    };
    if (!Number.isInteger(keep) || keep < 3 || keep > 60 || !/^([01]\d|2[0-3]):[0-5]\d$/.test(bTime.value)) {
      showErr(bErr, !Number.isInteger(keep) || keep < 3 || keep > 60 ? "Keep a whole number from 3 to 60." : "Enter the time as HH:MM.");
      setSaved();
      return;
    }
    saving = true;
    [bAuto, bTime, bKeep].forEach((c) => { c.disabled = true; });
    try {
      const r = await fetch("/api/backups/schedule", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ enabled: bAuto.getAttribute("aria-checked") === "true", time: bTime.value, keep }),
      });
      if (!r.ok) throw new Error(await msgOf(r, "Couldn't save"));
      const b = await r.json().catch(() => ({}));
      if (b.ok === false) throw new Error(b.message || "Couldn't save");
    } catch (e) {
      showErr(bErr, e.message || "Couldn't save");
      setSaved();
    }
    saving = false;
    [bAuto, bTime, bKeep].forEach((c) => { c.disabled = false; });
    await loadBackups();  // repaints the saved values (or puts the old ones back)
  }
  bAuto.addEventListener("click", () => {
    bAuto.setAttribute("aria-checked", bAuto.getAttribute("aria-checked") === "true" ? "false" : "true");
    saveSchedule();
  });
  bTime.addEventListener("change", saveSchedule);
  bKeep.addEventListener("change", saveSchedule);

  async function openRestore(d) {
    restorePick = d.name;
    restoreReady = false;
    showErr(rErr, "");
    rStatus.hidden = true;
    rPanel.hidden = false;
    $("restore-which").textContent = "Restore the backup from " + fmtTime(d.time) + (labelOf(d.name) === "before-restore" ? " (before restore)" : "") + ".";
    $("restore-now").textContent = "Checking her memory…";
    $("restore-lost").textContent = "";
    rConfirm.disabled = true;
    try {
      const r = await fetch("/api/backups/" + encodeURIComponent(d.name) + "/compare");
      if (!r.ok) throw new Error(await msgOf(r, "Couldn't compare"));
      const c = await r.json();
      if (restorePick !== d.name) return;
      const n = c.now || {}, s = c.since || {};
      $("restore-now").textContent = "Her memory now: " + n.messages + " messages, " + n.facts + " facts" + (n.newest_message ? " (newest " + fmtTime(n.newest_message) + ")" : "");
      $("restore-lost").textContent = "Since this backup, " + s.messages + " messages and " + s.facts + " facts were added or changed. They will be lost.";
      restoreReady = true;
      paintBackupButtons();
    } catch (e) {
      if (restorePick !== d.name) return;
      restoreReady = false;
      $("restore-now").textContent = "";
      showErr(rErr, e.message || "Couldn't compare");
    }
  }
  function closeRestore() { restorePick = null; restoreReady = false; rPanel.hidden = true; paintBackupButtons(); }
  $("restore-cancel").addEventListener("click", closeRestore);

  function finishRestore(text, isErr) {
    restoring = null;
    if (restoreTimer) { clearInterval(restoreTimer); restoreTimer = null; }
    if (isErr) showErr(rErr, text);
    else { rStatus.textContent = text; rStatus.hidden = false; }
    loadBackups();
    paintBackupButtons();
  }
  async function pollRestore() {
    if (!restoring) return;
    let s = null;
    try {
      const ac = new AbortController();
      const to = setTimeout(() => ac.abort(), 5000);
      try {
        const r = await fetch("/api/backups", { signal: ac.signal });
        if (r.ok) s = await r.json();
      } finally { clearTimeout(to); }
    } catch (e) { /* backend is offline during the restore; keep polling */ }
    if (!restoring) return;
    if (s) {
      restoring.lastAnswer = Date.now();
      paintBackups(s);
      const lr = s.last_restore;
      if (lr && lr.at !== restoring.before && lr.state !== "running") {
        if (lr.state === "ok") finishRestore("Restored. Undo: restore " + restoring.safety, false);
        else finishRestore(lr.message || "The restore failed.", true);
        return;
      }
    }
    if (Date.now() - restoring.lastAnswer > 120000) {
      finishRestore("The restore may have failed and Friday's backend is stopped. On Mindforge: journalctl --user -u friday-restore", true);
    }
  }
  rConfirm.addEventListener("click", async () => {
    const name = restorePick;
    if (!name || backupsBusy()) return;
    showErr(rErr, "");
    const before = bState && bState.last_restore ? bState.last_restore.at : null;
    restoring = { name, before, started: Date.now(), lastAnswer: Date.now(), safety: "the before-restore backup" };
    rPanel.hidden = true;
    restorePick = null;
    restoreReady = false;
    rStatus.textContent = "Restoring… Friday is offline for a moment";
    rStatus.hidden = false;
    paintBackupButtons();
    try {
      const r = await fetch("/api/backups/" + encodeURIComponent(name) + "/restore", { method: "POST" });
      let body = {};
      try { body = await r.json(); } catch (e) { /* no body */ }
      if (!r.ok || body.ok === false) {
        const m = r.status === 409 ? "Another backup or restore is running." : (body.message || "Restore failed (" + r.status + ")");
        finishRestore(m + (body.safety_backup ? " Safety backup: " + body.safety_backup : ""), true);
        rStatus.hidden = true;
        return;
      }
      if (body.safety_backup && restoring) restoring.safety = body.safety_backup;
    } catch (e) { /* the backend may already be going down; the poll decides */ }
    if (restoring && !restoreTimer) restoreTimer = setInterval(pollRestore, 2000);
  });

  // The tray lists devices and sends the mic level only while Settings is shown.
  function tellTray() { if (tray) tray.send({ type: "settings_open", on: visible }); }
  trayState();
  load();

  return {
    setVisible(v) {
      visible = v;
      tellTray();
      setPolling();
      if (v) { load(); loadBackups(); }
    },
  };
}
