// Tab rail: show one pane at a time, then start the status strip.
document.querySelectorAll("#tabs .tab").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll("#tabs .tab").forEach((b) => b.classList.toggle("on", b === btn));
    ["chat", "code", "settings"].forEach((name) => {
      document.getElementById("tab-" + name).hidden = name !== btn.dataset.tab;
    });
  });
});

startStatus(document.getElementById("status"), { url: "/api/status", intervalMs: 1000, samples: 60 });

startChat(
  {
    chat: document.getElementById("chat"),
    input: document.getElementById("chat-input"),
    send: document.getElementById("chat-send"),
    light: document.getElementById("light"),
  },
  { port: new URLSearchParams(location.search).get("feed") || 8765 }
);
