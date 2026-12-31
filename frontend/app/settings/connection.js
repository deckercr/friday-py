// Which address reaches Mindforge.
function startConnectionCard({ root, tray, cards }) {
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
    root.querySelector("#connection-dot").className = "sdot " + (!on ? "off" : server.answering === false ? "down" : "up");
    cards.problem("system", on && server.answering === false, "connection");
    root.querySelector("#connection-line").textContent = on ? serverStatus.textContent : "Connection: not known without the tray app";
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
}
