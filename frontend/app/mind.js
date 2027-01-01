// The lights under Friday's avatar: what she is doing, whether she used her memory, and her conscience.
const MIND_MODES = { answering: ["thinking", "answering"], thinking: ["reasoning", "thinking"], tool: ["tool", "using a tool"] };
const JUDGE_WAITS = [900, 700, 900, 1500, 2500, 4000]; // her check takes about 1.3 s, longer when the model is busy

function startMind({ light, minds, get = () => fetch("/api/conscience").then((r) => (r.ok ? r.json() : null)) }) {
  const row = (name) => minds.querySelector(`[data-mind="${name}"]`);
  let mode = "", state = "idle", mind = null, asking = null;

  function set(name, look, words) {
    row(name).className = "mind " + look;
    row(name).querySelector(".word").textContent = words;
  }

  function paintLight() {
    // The tray knows when she is busy with a turn; the backend knows with what.
    if (state !== "thinking") return;
    const [look, word] = MIND_MODES[mode] || MIND_MODES.answering;
    light.className = "light " + look;
    light.querySelector(".word").textContent = word;
  }

  const some = (n, one, many) => (n ? [n + " " + (n === 1 ? one : many)] : []);

  function told(ev) {
    if (!mind || ev.turn !== mind.turn) { clearTimeout(asking); set("conscience", "checking", "–"); }
    mind = ev;
    mode = ev.mode;
    paintLight();
    const took = [...some(ev.facts, "fact", "facts"), ...some(ev.chats, "past chat", "past chats"), ...(ev.changed ? ["changed"] : [])];
    set("memory", took.length ? "used" : "", took.join(", ") || "not used");
    if (ev.caught) set("conscience", "unsure", "stopped a guess");
  }

  // Her answer is out: what does she make of it herself?
  function answered() {
    if (!mind) return;
    const turn = mind.turn, caught = mind.caught;
    const stopped = caught ? "stopped a guess" : "";
    let tries = 0;
    set("conscience", caught ? "unsure" : "checking", stopped || "checking…");
    const ask = async () => {
      let found = null;
      try { found = await get(); } catch { /* Mindforge is away: no verdict */ }
      if (!mind || mind.turn !== turn) return;
      if (found && found.turn === turn && ["clear", "unsure", "wrong"].includes(found.verdict)) {
        if (found.verdict === "clear") return set("conscience", caught ? "unsure" : "clear", stopped ? stopped + "; the rest is clear" : "clear");
        const lead = found.verdict === "wrong" ? "may be untrue" : "not sure";
        return set("conscience", found.verdict, lead + (found.why ? ": " + found.why : ""));
      }
      const over = !found || found.turn !== turn || found.verdict === "none" || tries >= JUDGE_WAITS.length;
      if (over && tries > 1) return set("conscience", caught ? "unsure" : "", stopped || "not checked");
      asking = setTimeout(ask, JUDGE_WAITS[tries++]);
    };
    clearTimeout(asking);
    asking = setTimeout(ask, JUDGE_WAITS[tries++]);
  }

  return {
    told, answered,
    state(now) { if (now !== state && now !== "speaking") mode = ""; state = now; paintLight(); },
  };
}
window.startMind = startMind;
if (typeof module !== "undefined") module.exports = { startMind };
