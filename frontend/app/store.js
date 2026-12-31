// What Mindforge keeps for her: voice, weather, colors, avatar. Every part of
// the page reads and saves it here and hears about each change.
async function answerError(r, fallback) {
  try { const j = await r.json(); if (j && j.detail) return String(j.detail); } catch (e) { /* not JSON */ }
  return fallback + " (" + r.status + ")";
}

window.fridaySettings = (() => {
  let now = null;  // as Mindforge last confirmed them
  const told = [];
  function tell(settings) { now = settings; told.forEach((fn) => fn(now)); }
  return {
    get: () => now,
    on(fn) { told.push(fn); if (now) fn(now); },
    async load() {
      try {
        const r = await fetch("/api/settings");
        if (r.ok) tell(await r.json());
      } catch (e) { /* Mindforge can't be reached; keep what is shown */ }
    },
    // Rejects with words for the user, after everything shows the old values again.
    async save(change) {
      try {
        const r = await fetch("/api/settings", {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(change),
        });
        if (!r.ok) throw new Error(await answerError(r, "Couldn't save"));
        tell(await r.json());
      } catch (e) {
        if (now) tell(now);
        throw new Error(e instanceof TypeError ? "Couldn't save: Mindforge can't be reached." : e.message || "Couldn't save");
      }
    },
  };
})();
