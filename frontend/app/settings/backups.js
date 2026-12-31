// Backups of her memory, and putting one back.
function startBackupsCard({ root, cards }) {
  const $ = (id) => root.querySelector("#" + id);
  const bNow = $("backup-now"), bAuto = $("backup-auto"), bTime = $("backup-time"), bKeep = $("backup-keep");
  const bErr = $("backup-error"), bLast = $("backup-last"), bWhere = $("backup-where"), bNext = $("backup-next");
  const bList = $("backup-list"), rPanel = $("restore-panel"), rConfirm = $("restore-confirm");
  const rStatus = $("restore-status"), rErr = $("restore-error");
  let bState = null;          // latest GET /api/backups answer
  let bBusy = false;          // a Back up now call is in flight
  let restoring = null;       // { before, lastAnswer, idle, safety } while a restore is awaited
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
    return isNaN(d) ? String(iso || "—") : d.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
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
    cards.summary("backups", (real ? "Last: " + fmtTime(real.time) : "No backups yet") + ", automatic " + (sch.enabled ? "on" : "off"));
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
      if (!restoring && s.last_restore && s.last_restore.state === "running") followRestore();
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
  $("backup-restore").addEventListener("click", () => {
    if (!restoring) {
      closeRestore();
      showErr(rErr, "");
      rStatus.hidden = true;
      loadBackups().then((s) => {
        const last = s && s.last_restore;
        if (!restoring && !restorePick && last && last.state === "failed") showErr(rErr, "The last restore failed. " + (last.message || ""));
      });
    }
    openRestorePopup();
  });
  // While one runs, its result must not be missed; while one is being
  // confirmed, only a button ends it.
  function openRestorePopup() {
    openPopup("restore", { mayClose(how) {
      if (restoring || (restorePick && how !== "button")) return false;
      closeRestore();
      return true;
    } });
  }

  function finishRestore(text, isErr) {
    restoring = null;
    if (restoreTimer) { clearInterval(restoreTimer); restoreTimer = null; }
    rStatus.hidden = isErr;
    if (isErr) showErr(rErr, text);
    else rStatus.textContent = text;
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
      // The order never arrived: Mindforge answers and has nothing to do.
      restoring.idle = s.running || (lr && lr.state === "running") ? 0 : restoring.idle + 1;
      if (restoring.idle >= 5) { finishRestore("The restore didn't start. Her memory is as it was.", true); return; }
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
    awaitRestore(before);
    try {
      const r = await fetch("/api/backups/" + encodeURIComponent(name) + "/restore", { method: "POST" });
      let body = {};
      try { body = await r.json(); } catch (e) { /* no body */ }
      if (!r.ok || body.ok === false) {
        const m = r.status === 409 ? "Another backup or restore is running." : (body.message || "Restore failed (" + r.status + ")");
        finishRestore(m + (body.safety_backup ? " Safety backup: " + body.safety_backup : ""), true);
        return;
      }
      if (body.safety_backup && restoring) restoring.safety = body.safety_backup;
    } catch (e) { /* the backend may already be going down; the poll decides */ }
    if (restoring && !restoreTimer) restoreTimer = setInterval(pollRestore, 2000);
  });
  function awaitRestore(before) {
    restoring = { before, lastAnswer: Date.now(), idle: 0, safety: "the before-restore backup" };
    rPanel.hidden = true;
    restorePick = null;
    restoreReady = false;
    showErr(rErr, "");
    rStatus.textContent = "Restoring… Friday is offline for a moment";
    rStatus.hidden = false;
    paintBackupButtons();
  }
  // One that runs already, begun before the window was opened or in another one.
  function followRestore() {
    awaitRestore(null);
    openRestorePopup();
    restoreTimer = setInterval(pollRestore, 2000);
  }

  return { setVisible(on) { if (on) loadBackups(); } };
}
