// Qwen Code's real screen, in a pane that slides out on the right. The session lives in Friday's box
// on Mindforge: closing the pane, or losing the connection, only stops looking at it.
const QWEN_PANE_WIDTH = 672; // 80 columns at 13 px, with the scrollbar
const QWEN_HERE_MS = 20000;  // Mindforge closes a screen nobody seems to be at
const QWEN_RETRY_MS = [1000, 2000, 5000, 10000];
const QWEN_STATE_MS = 5000;

function startQwen({ pane, button, backTo, note = () => {}, storage = window.localStorage }) {
  const at = (name) => pane.querySelector(`[data-qwen="${name}"]`);
  const host = at("screen"), cover = at("cover"), text = at("text"), choices = at("choices"), again = at("again");
  let term = null, fit = null, socket = null, open = false, tries = 0, retry = null, here = null, opening = null;
  let quiet = false; // opened by Friday: whatever the user is typing in keeps the keyboard

  const seen = () => { try { return storage.getItem("qwen-note") === "1"; } catch { return false; } };
  at("note").hidden = seen();
  at("note-ok").addEventListener("click", () => {
    at("note").hidden = true;
    try { storage.setItem("qwen-note", "1"); } catch { /* it will be shown again */ }
    refit();
    if (term) term.focus();
  });

  function makeTerminal() {
    term = new Terminal({
      fontFamily: "ui-monospace, 'JetBrains Mono', 'DejaVu Sans Mono', monospace", fontSize: 13, scrollback: 2000,
      cursorBlink: true, macOptionIsMeta: true,
      theme: { background: "#12141a", foreground: "#dfe3ea", cursor: "#dfe3ea", selectionBackground: "#3a4a6b" },
      linkHandler: { activate() {} }, // printed links lead nowhere
    });
    fit = new FitAddon.FitAddon();
    term.loadAddon(fit);
    term.open(host);
    const bytes = new TextEncoder();
    term.onData((data) => send(bytes.encode(data)));
    term.onBinary((data) => send(Uint8Array.from(data, (c) => c.charCodeAt(0))));
    term.onResize(tellSize);
    term.attachCustomKeyEventHandler((event) => {
      if (event.type !== "keydown" || !event.ctrlKey || !event.shiftKey) return true;
      if (event.code === "KeyC") { copySelection(); event.preventDefault(); return false; }
      if (event.code === "KeyV") return false; // the page's own paste, which reaches the terminal
      return true;
    });
    new ResizeObserver(() => { if (open) { clearTimeout(refit.timer); refit.timer = setTimeout(refit, 60); } }).observe(host);
  }

  function copySelection() {
    const chosen = term.getSelection();
    if (!chosen) return;
    const box = document.createElement("textarea");
    box.value = chosen;
    document.body.appendChild(box);
    box.select();
    document.execCommand("copy");
    box.remove();
    term.focus();
  }

  function refit() { if (open && fit && host.clientWidth > 50) fit.fit(); }
  function live() { return socket !== null && socket.readyState === WebSocket.OPEN; }
  function send(data) { if (live()) socket.send(data); }
  function tellSize() { send(JSON.stringify({ type: "size", cols: term.cols, rows: term.rows })); }

  // `what` is null (nothing over the screen), "wait", "choose" or "again".
  function show(what, words = "") {
    cover.hidden = what === null;
    cover.classList.toggle("clear", what === "wait" && tries > 0);
    text.textContent = words;
    choices.hidden = what !== "choose";
    again.hidden = what !== "again";
    if (!open || quiet) return;
    if (what === "choose") at("new").focus();
    if (what === "again") again.focus();
  }

  function drop() {
    clearTimeout(retry);
    clearInterval(here);
    const old = socket;
    socket = null;
    if (old) old.close();
  }

  function connect(start) {
    drop();
    show("wait", tries ? "Reconnecting…" : "Opening Qwen Code…");
    const mine = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/api/qwen/screen?start=${start}`);
    mine.binaryType = "arraybuffer";
    socket = mine;
    let told = false, first = true;
    mine.onopen = () => {
      if (socket !== mine) return;
      tellSize();
      here = setInterval(() => send('{"type":"here"}'), QWEN_HERE_MS);
    };
    mine.onmessage = (event) => {
      if (socket !== mine) return;
      if (typeof event.data !== "string") {
        if (first) { first = false; tries = 0; term.reset(); show(null); if (!quiet) term.focus(); }
        term.write(new Uint8Array(event.data));
        return;
      }
      let message = {};
      try { message = JSON.parse(event.data); } catch { return; }
      if (message.type === "ended") { told = true; tries = 0; show("choose", first ? "Qwen Code isn't open yet." : "Qwen Code was closed."); }
      if (message.type === "problem") { told = true; tries = 0; show("again", String(message.text || "Qwen Code can't be shown.")); }
    };
    mine.onclose = () => {
      if (socket !== mine) return;
      socket = null;
      clearInterval(here);
      if (told || !open) return;
      const wait = QWEN_RETRY_MS[Math.min(tries, QWEN_RETRY_MS.length - 1)];
      tries += 1;
      show("wait", "Reconnecting…");
      // Never "new" by itself: the session is still there, or the user chooses.
      retry = setTimeout(() => connect("attach"), wait);
    };
  }

  const grow = (name, ...args) => {
    const api = window.pywebview && window.pywebview.api;
    return api && api[name] ? Promise.resolve(api[name](...args)).catch(() => 0) : Promise.resolve(0);
  };

  function setOpen(wanted, quietly = false) {
    if (wanted === open) return;
    open = wanted;
    quiet = quietly;
    button.classList.toggle("on", open);
    button.setAttribute("aria-expanded", String(open));
    clearTimeout(opening); // closed and opened again at once: only the last one counts
    if (!open) {
      drop();
      pane.classList.remove("out");
      pane.inert = true;
      grow("pane_close");
      if (!quietly) backTo.focus();
      return;
    }
    pane.inert = false;
    tries = 0;
    grow("pane_open", QWEN_PANE_WIDTH);
    pane.classList.add("out");
    // The terminal takes its size once the pane has its own, not on the way.
    opening = setTimeout(() => {
      if (!term) makeTerminal();
      refit();
      connect("attach");
    }, 260);
  }

  // What Friday does when she is asked to.
  function told(what) {
    if (what === "close") return setOpen(false, true);
    if (!open) { if (what === "open") setOpen(true, true); return; }
    if (term && !live()) { tries = 0; quiet = true; connect("attach"); } // it was at "New session": now there is one
  }
  pane.addEventListener("pointerdown", () => { quiet = false; }, true);

  button.addEventListener("click", () => setOpen(!open));
  at("close").addEventListener("click", () => setOpen(false));
  // Pressed by the user, with the mouse or the keyboard: the terminal gets the keyboard.
  const press = (start) => () => { quiet = false; connect(start); };
  at("new").addEventListener("click", press("new"));
  at("continue").addEventListener("click", press("continue"));
  again.addEventListener("click", press("attach"));

  let noted = null; // the number of the last ended job this page knows of
  function tellEnded(jobs) {
    const last = jobs.length ? jobs[jobs.length - 1].n : 0;
    for (const ended of noted === null ? [] : jobs.filter((job) => job.n > noted)) {
      const tests = { passed: " Its tests passed.", failed: " Its tests failed.", "changed since": " Its code changed after the last test run." }[ended.tests] || "";
      const said = String(ended.said || "").trim();
      note((ended.state === "done" ? "Qwen Code finished." : "Qwen Code stopped before it finished.") + tests + (said ? "\n" + said : ""));
    }
    noted = Math.max(noted || 0, last);
  }

  async function state() {
    let working = false;
    try {
      const answer = await fetch("/api/qwen/state");
      if (answer.ok) {
        const told = await answer.json();
        working = told.working === true;
        tellEnded(told.ended || []);
      }
    } catch { /* Mindforge is away: nothing is known to be working */ }
    button.classList.toggle("working", working);
    at("working").hidden = !working;
    setTimeout(state, QWEN_STATE_MS);
  }
  state();

  return { setOpen, told, isOpen: () => open, terminal: () => term, connected: live };
}
window.startQwen = startQwen;
