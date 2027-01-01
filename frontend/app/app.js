// Tab rail: show one pane at a time, then start the status strip.
let settingsPane = null;
function showTab(tab) {
  document.querySelectorAll("#tabs [data-tab]").forEach((b) => b.classList.toggle("on", b.dataset.tab === tab));
  ["chat", "code", "settings"].forEach((name) => {
    document.getElementById("tab-" + name).hidden = name !== tab;
  });
  if (settingsPane) settingsPane.setVisible(tab === "settings");
}
document.querySelectorAll("#tabs [data-tab]").forEach((btn) => {
  btn.addEventListener("click", () => showTab(btn.dataset.tab));
});

const codeTab = startCodeTab(document.getElementById("code-list"), { showTab });

startStatus(document.getElementById("status"), { url: "/api/status", intervalMs: 1000, samples: 60 });

startDocuments({ root: document.getElementById("documents") });
const files = startFiles({
  pick: document.getElementById("file-pick"),
  add: document.getElementById("file-add"),
  chips: document.getElementById("file-chips"),
  input: document.getElementById("chat-input"),
  onDrop: () => showTab("chat"),
});

startChat(
  {
    files,
    chat: document.getElementById("chat"),
    input: document.getElementById("chat-input"),
    send: document.getElementById("chat-send"),
    light: document.getElementById("light"),
    speaker: document.getElementById("speaker"),
    codeTab,
    mind: startMind({ light: document.getElementById("light"), minds: document.getElementById("minds") }),
  },
  { port: new URLSearchParams(location.search).get("feed") || 8765 }
);

settingsPane = startSettings({
  root: document.getElementById("settings"),
  tray: window.fridayTray,
});

startReading({ root: document.getElementById("reading"), tray: window.fridayTray });

window.fridayQwen = startQwen({
  pane: document.getElementById("qwen"),
  button: document.getElementById("qwen-toggle"),
  backTo: document.getElementById("chat-input"),
  note: (text) => window.fridayTray.note(text),
});
window.fridayTray.on("qwen", (ev) => window.fridayQwen.told(ev.show));
