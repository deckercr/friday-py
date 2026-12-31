// What Mindforge keeps for her: voice, weather, colors, avatar. Every part of
// the page reads and saves it here and hears about each change.
async function answerError(r, fallback) {
  try { const j = await r.json(); if (j && j.detail) return String(j.detail); } catch (e) { /* not JSON */ }
  return fallback + " (" + r.status + ")";
}

window.fridaySettings = (() => {
  let now = null;  // as Mindforge last confirmed them
  let changes = 0;  // begun or finished; an answer asked for before the last one is out of date
  let last = Promise.resolve();  // saves go one after the other
  const told = [];
  function tell(settings) { now = settings; told.forEach((fn) => fn(now)); }
  const kept = {
    get: () => now,
    on(fn) { told.push(fn); if (now) fn(now); },
    async load() {
      const at = changes;
      try {
        const r = await fetch("/api/settings");
        const settings = r.ok ? await r.json() : null;
        if (settings && at === changes) tell(settings);
      } catch (e) { /* Mindforge can't be reached; keep what is shown */ }
    },
    // Rejects with words for the user, after everything shows the old values again.
    save(change) {
      changes += 1;
      const mine = last.then(() => put(change));
      last = mine.catch(() => {});
      return mine;
    },
    // Something Mindforge has just kept through another address.
    took(change) { changes += 1; if (now) tell({ ...now, ...change }); },
  };
  async function put(change) {
    try {
      const r = await fetch("/api/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(change),
      });
      if (!r.ok) throw new Error(await answerError(r, "Couldn't save"));
      const settings = await r.json();
      changes += 1;
      tell(settings);
    } catch (e) {
      changes += 1;
      if (now) tell(now);
      throw new Error(e instanceof TypeError ? "Couldn't save: Mindforge can't be reached." : e.message || "Couldn't save");
    }
  }
  return kept;
})();
