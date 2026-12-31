// The devices that hold a key, and who was refused.
function startDevicesCard({ root, tray }) {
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
    const paired = devices.devices.length;
    root.querySelector("#devices-dot").className = "sdot " + (paired ? "up" : "off");
    root.querySelector("#devices-line").textContent = paired + (paired === 1 ? " device" : " devices") + " paired" + (total ? ", " + total + " refused today" : "");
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

  return { refresh: refreshDevices };
}
