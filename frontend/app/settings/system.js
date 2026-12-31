// The services behind her: which answer, and the one that can be restarted.
function startSystemCard({ root, cards }) {
  const svcErr = root.querySelector("#svc-error");
  const restartVoice = root.querySelector("#restart-voice");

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
      const silent = Array.from(root.querySelectorAll(".svc")).filter((row) => services[row.dataset.svc] === "down").map((row) => row.querySelector(".grow").textContent);
      const text = silent.length ? "Not answering: " + silent.join(", ") : "All running";
      root.querySelector("#services-dot").className = "sdot " + (silent.length ? "down" : "up");
      root.querySelector("#services-line").textContent = silent.length ? text : "Services: all running";
      cards.summary("system", text);
      cards.problem("system", silent.length);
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

  return { refresh: refreshServices };
}
