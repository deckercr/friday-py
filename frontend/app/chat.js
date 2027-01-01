// The Chat tab: shows the tray's local feed (history, then live events) and sends typed messages.
const NO_FEED_NOTE = "Voice, chat and settings need the Friday tray app running on this computer.";
const LIGHT_WORDS = ["idle", "listening", "thinking", "speaking", "muted", "nomic"];
const LIGHT_TEXT = { nomic: "no mic" }; // shown instead of the state word; the CSS class stays the word

function startChat({ chat, input, send, light, speaker, codeTab, mind = null, files }, { port }) {
  let ws = null, live = true;
  const listeners = new Map(); // type -> [fn]; "connection" gets a bool
  function emit(type, ev) { (listeners.get(type) || []).forEach((fn) => { try { fn(ev); } catch (e) { console.error(e); } }); }
  window.fridayTray = {
    send(obj) {
      if (!ws || ws.readyState !== WebSocket.OPEN) return false;
      ws.send(JSON.stringify(obj));
      return true;
    },
    connected() { return !!ws && ws.readyState === WebSocket.OPEN; },
    note(text) { // from the window itself, not from her
      const atBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 40;
      bubble("notice", text);
      if (atBottom) chat.scrollTop = chat.scrollHeight;
    },
    on(type, fn) { if (!listeners.has(type)) listeners.set(type, []); listeners.get(type).push(fn); },
  };
  let replyBubble = null;   // the left bubble the next `reply` text joins
  let partialBubble = null; // muted in-progress words
  const pending = new Map(); // id -> typed bubble not yet sent
  const sentById = new Map(); // id -> sent typed bubble, so a late `failed` can find it
  const sentQueue = [];      // sent typed bubbles still waiting for their `user` echo
  const picturesOf = new Map(); // id -> the pictures of a typed message
  const looked = new Set();  // pictures that were part of an answer
  let lastUser = null;       // the bubble of the turn she is answering
  let sending = false;       // a message waits for its pictures

  // A picture gets its height only once it is there, which would push the
  // newest message out of sight.
  let following = true, lastTop = 0, lastHeight = 0;
  chat.addEventListener("scroll", () => {
    if (chat.scrollHeight - chat.scrollTop - chat.clientHeight < 40) following = true;
    // Only the user scrolls up while nothing in it changes its height.
    else if (chat.scrollTop < lastTop && chat.scrollHeight === lastHeight) following = false;
    else if (following) follow();
    lastTop = chat.scrollTop;
    lastHeight = chat.scrollHeight;
  });
  const follow = () => { if (following) chat.scrollTop = chat.scrollHeight; };
  chat.addEventListener("load", follow, true);
  new ResizeObserver(follow).observe(chat); // the previews above the field make it shorter

  function bubble(kind, text) {
    const el = document.createElement("div");
    el.className = "bubble " + kind;
    el.appendChild(document.createTextNode(text));
    chat.appendChild(el);
    return el;
  }
  function setLabel(el, text, cls) {
    let label = el.querySelector(".label");
    if (!text) { if (label) label.remove(); return; }
    if (!label) { label = document.createElement("span"); el.appendChild(label); }
    label.className = "label" + (cls ? " " + cls : "");
    label.textContent = text;
  }
  function clearChat() {
    chat.textContent = "";
    replyBubble = partialBubble = lastUser = null;
    picturesOf.clear();
    looked.clear();
    if (codeTab) codeTab.clear();
    pending.clear();
    sentQueue.length = 0;
    sentById.clear();
  }
  function showNote() {
    clearChat();
    const el = document.createElement("div");
    el.className = "note";
    el.textContent = NO_FEED_NOTE;
    chat.appendChild(el);
  }
  function setEnabled(on) {
    input.disabled = !on || sending;
    send.disabled = !on || sending;
    files.setEnabled(on);
  }

  // One handler per event type.
  const handlers = {
    state(ev) {
      const state = LIGHT_WORDS.includes(ev.state) ? ev.state : "idle";
      light.className = "light " + state;
      light.querySelector(".word").textContent = LIGHT_TEXT[state] || state;
      if (mind) mind.state(state);
      window.fridayAvatar && window.fridayAvatar.setState(state);
      emit("state", { state, word: LIGHT_TEXT[state] || state });
    },
    speaker(ev) {
      // Under her light: who she hears. A too-short turn leaves the last line.
      // unless it was still told whose voice it was.
      if (!speaker || (ev.reason === "too_short" && !ev.name)) return;
      const score = typeof ev.score === "number" ? ev.score.toFixed(2) : "";
      let text = "";
      if (ev.reason === "unavailable") text = "Voice ID off";
      else if (ev.reason === "no_prints") text = "Nobody enrolled yet";
      else if (ev.name) text = "Talking with " + ev.name + " · " + score;
      else if (score) text = "Unknown voice · " + score;
      speaker.textContent = text;
    },
    level(ev) {
      window.fridayAvatar && window.fridayAvatar.setLevel(ev.value);
    },
    partial(ev) {
      if (!partialBubble) partialBubble = bubble("user partial", "");
      partialBubble.firstChild.nodeValue = ev.text;
    },
    user(ev) {
      replyBubble = null;
      if (ev.typed && sentQueue.length) { // echo of a typed message already on screen
        const echoed = lastUser = sentQueue.shift();
        for (const [id, el] of sentById) if (el === echoed) sentById.delete(id);
        return;
      }
      if (partialBubble) { // the final words replace the in-progress ones
        partialBubble.className = "bubble user";
        partialBubble.firstChild.nodeValue = ev.text;
        lastUser = partialBubble;
        partialBubble = null;
        return;
      }
      lastUser = bubble("user", ev.text);
    },
    files(ev) { // she looked at these for the turn above
      ev.ids.forEach((id) => looked.add(id));
      if (lastUser) addPictures(lastUser, ev.ids);
      files.taken(ev.ids);
    },
    reply(ev) {
      if (!replyBubble) replyBubble = bubble("friday", "");
      // Her sentences arrive one at a time, without the space between them. One
      // to be read out comes as **(...)**.
      const parts = ((replyBubble.textContent ? " " : "") + ev.text).split(/\*\*(\(.+?\))\*\*/);
      parts.forEach((part, i) => {
        const node = document.createElement(i % 2 ? "b" : "span");
        node.textContent = part;
        if (part) replyBubble.appendChild(node);
      });
    },
    mind(ev) {
      if (!mind) return;
      mind.told(ev);
      if (ev.over) mind.answered(); // the window opened after the answer
    },
    reply_end(ev) {
      if (mind && live) mind.answered();
      const blocks = codeTab ? splitCode(ev.written) : [];
      if (blocks.length) {
        if (!replyBubble) replyBubble = bubble("friday", "");
        const id = codeTab.add(blocks);
        const view = document.createElement("button");
        view.type = "button";
        view.className = "viewcode";
        view.textContent = "View code";
        view.addEventListener("click", () => codeTab.show(id));
        replyBubble.appendChild(view);
      }
      if (Array.isArray(ev.tools) && ev.tools.length && replyBubble) {
        const t = document.createElement("div");
        t.className = "toolnote";
        t.textContent = ev.tools.join(", ");
        replyBubble.appendChild(t);
      }
      if (ev.cut_off && replyBubble) {
        const m = document.createElement("span");
        m.className = "muted";
        m.textContent = " (cut off)";
        replyBubble.appendChild(m);
      }
      replyBubble = null;
    },
    dropped() {
      if (partialBubble) partialBubble.remove();
      partialBubble = null;
    },
    warning(ev) {
      const el = document.createElement("div");
      el.className = "note warning";
      el.textContent = ev.text;
      chat.appendChild(el);
    },
    all_clear(ev) {
      for (const old of chat.querySelectorAll(".note.warning")) old.classList.remove("warning"); // over: grey, but still there
      const el = document.createElement("div");
      el.className = "note cooled";
      el.textContent = ev.text;
      chat.appendChild(el);
    },
    conversation_end() {
      replyBubble = null;
      const el = document.createElement("div");
      el.className = "divider";
      chat.appendChild(el);
    },
    pending(ev) {
      const el = bubble("user", ev.text);
      setLabel(el, "waiting to send…");
      pending.set(ev.id, el);
      if (ev.files) {
        addPictures(el, ev.files);
        picturesOf.set(ev.id, ev.files);
        files.taken(ev.files);
      }
    },
    sent(ev) {
      const el = pending.get(ev.id);
      if (!el) return;
      pending.delete(ev.id);
      setLabel(el, null);
      sentById.set(ev.id, el);
      sentQueue.push(el);
    },
    failed(ev) {
      // Also when its words were echoed already, and its bubble is done with.
      files.back((picturesOf.get(ev.id) || []).filter((id) => !looked.has(id)), live);
      const el = pending.get(ev.id) || sentById.get(ev.id);
      if (!el) return;
      pending.delete(ev.id);
      sentById.delete(ev.id);
      const at = sentQueue.indexOf(el);
      if (at !== -1) sentQueue.splice(at, 1);
      setLabel(el, "couldn't send — try again", "failed");
    },
  };

  function apply(ev) {
    const handler = handlers[ev.type];
    if (handler) handler(ev);
  }

  function onMessage(ev) {
    if (ev.type === "voice") light.querySelector(".hush").hidden = !ev.muted;
    if (["voice", "mic", "audio", "mic_status", "mic_level", "server", "server_saved", "server_found", "device_key", "qwen", "reading"].includes(ev.type)) return emit(ev.type, ev); // not chat: no bubbles, no scrolling
    if (ev.type === "level" || ev.type === "mind") return apply(ev);  // no layout reads or scrolling
    const atBottom = chat.scrollHeight - chat.scrollTop - chat.clientHeight < 40;
    if (ev.type === "history") {
      clearChat();
      live = false; // these answers are old: nothing to check
      ev.events.forEach(apply);
      live = true;
      files.sync();
    } else {
      apply(ev);
    }
    if (atBottom || ev.type === "history") chat.scrollTop = chat.scrollHeight;
  }

  function connect() {
    let socket;
    try {
      socket = new WebSocket("ws://127.0.0.1:" + port);
    } catch (e) {
      setTimeout(connect, 2000);
      return;
    }
    ws = socket;
    socket.onopen = () => { setEnabled(true); emit("connection", true); };
    socket.onmessage = (m) => {
      try { onMessage(JSON.parse(m.data)); } catch (e) { console.error("bad feed message", e); }
    };
    socket.onclose = () => {
      if (ws === socket) ws = null;
      setEnabled(false);
      emit("connection", false);
      light.querySelector(".hush").hidden = true;
      handlers.state({ state: "idle" });
      showNote();
      setTimeout(connect, 2000);
    };
    socket.onerror = () => socket.close();
  }

  const connected = () => !!ws && ws.readyState === WebSocket.OPEN;
  async function submit() {
    if (sending || !connected() || (!input.value.trim() && !files.count())) return;
    let ids = [];
    if (files.count()) {
      if (files.busy()) { // it never goes without its pictures
        sending = true;
        setEnabled(true);
        send.textContent = "Adding…";
      }
      ids = await files.ready();
      if (sending) {
        sending = false;
        setEnabled(connected());
        send.textContent = "Send";
        input.focus();
      }
      if (!ids || !connected()) return; // the words stay in the field
    }
    const text = input.value.trim() || (ids.length > 1 ? "What do you see in these pictures?" : ids.length ? "What do you see in this picture?" : "");
    if (!text) return;
    ws.send(JSON.stringify({ type: "say", text, ...(ids.length ? { files: ids } : {}) }));
    input.value = "";
    files.taken(ids);
    files.clear();
  }
  send.addEventListener("click", (e) => { e.preventDefault(); submit(); });
  input.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); submit(); }
  });

  setEnabled(false);
  showNote();
  connect();
}
