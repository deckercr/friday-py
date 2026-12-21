// The Code tab: code blocks from her replies, newest first, with highlighting and a Copy button.

// Every fenced block in `written`, matching FenceFilter in backend/app/speech.py: a fence is a run of
// three or more ` or ~ anywhere; it closes at the start of a line (after spaces or tabs) with a run of
// the same character at least as long; an unclosed fence takes the rest of the text.
function splitCode(written) {
  const text = String(written || "");
  const blocks = [];
  const runEnd = (from, ch) => { let e = from; while (e < text.length && text[e] === ch) e++; return e; };
  let i = 0;
  while (i < text.length) {
    const ch = text[i];
    if (ch !== "`" && ch !== "~") { i++; continue; }
    const end = runEnd(i, ch);
    if (end - i < 3) { i = end; continue; }
    const length = end - i;
    let nl = text.indexOf("\n", end);
    const info = text.slice(end, nl === -1 ? text.length : nl).trim();
    const lang = (info.split(/\s+/)[0] || "").toLowerCase();
    if (nl === -1) break;
    const bodyStart = nl + 1;
    let pos = bodyStart;
    let bodyEnd = text.length;
    let next = text.length;
    while (pos < text.length) {
      let lineEnd = text.indexOf("\n", pos);
      lineEnd = lineEnd === -1 ? text.length : lineEnd + 1;
      let s = pos;
      while (s < lineEnd && (text[s] === " " || text[s] === "\t")) s++;
      const e = runEnd(s, ch);
      if (e - s >= length) { bodyEnd = pos; next = e; break; }
      pos = lineEnd;
    }
    const code = text.slice(bodyStart, bodyEnd).replace(/\n$/, "");
    if (code.trim()) blocks.push({ lang, code });
    i = next;
  }
  return blocks;
}

function startCodeTab(container, { showTab } = {}) {
  let nextId = 1;
  const groups = new Map(); // reply id -> its block cards

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).catch(() => fallbackCopy(text));
    }
    return new Promise((resolve) => { fallbackCopy(text); resolve(); });
  }
  function fallbackCopy(text) {
    const ta = document.createElement("textarea");
    ta.value = text;
    ta.setAttribute("readonly", "");
    ta.style.cssText = "position:fixed;top:0;left:0;opacity:0;pointer-events:none";
    document.body.appendChild(ta);
    ta.select();
    let ok = false;
    try { ok = document.execCommand("copy"); } catch (e) { ok = false; }
    ta.remove();
    if (!ok) throw new Error("copy failed");
  }

  function card({ lang, code }) {
    const el = document.createElement("div");
    el.className = "codecard";
    const head = document.createElement("div");
    head.className = "codehead";
    const label = document.createElement("span");
    label.className = "codelang";
    label.textContent = lang || "code";
    const time = document.createElement("span");
    time.className = "codetime";
    time.textContent = new Date().toLocaleTimeString([], { hour: "numeric", minute: "2-digit" });
    const copy = document.createElement("button");
    copy.type = "button";
    copy.className = "codecopy";
    copy.textContent = "Copy";
    let timer = null;
    copy.addEventListener("click", () => {
      const flash = (word) => {
        copy.textContent = word;
        clearTimeout(timer);
        timer = setTimeout(() => { copy.textContent = "Copy"; }, 1500);
      };
      copyText(code).then(() => flash("Copied"), () => flash("Copy failed"));
    });
    head.append(label, time, copy);
    const pre = document.createElement("pre");
    const codeEl = document.createElement("code");
    codeEl.textContent = code;
    if (lang && window.hljs && hljs.getLanguage(lang)) codeEl.className = "language-" + lang;
    pre.appendChild(codeEl);
    el.append(head, pre);
    if (window.hljs) {
      try { hljs.highlightElement(codeEl); } catch (e) { /* plain text is fine */ }
    }
    return el;
  }

  function updateEmpty() {
    const empty = container.querySelector(".empty");
    if (empty) empty.hidden = groups.size > 0;
  }

  const empty = document.createElement("div");
  empty.className = "empty";
  empty.textContent = "Code Friday writes shows here.";
  container.appendChild(empty);

  return {
    add(blocks) {
      const id = nextId++;
      const cards = blocks.map(card);
      for (let k = cards.length - 1; k >= 0; k--) container.insertBefore(cards[k], container.firstChild);
      groups.set(id, cards);
      updateEmpty();
      return id;
    },
    show(id) {
      if (showTab) showTab("code");
      const cards = groups.get(id);
      if (!cards || !cards.length) return;
      cards[0].scrollIntoView({ block: "start" });
      cards.forEach((c) => {
        c.classList.add("flash");
        setTimeout(() => c.classList.remove("flash"), 1500);
      });
    },
    clear() {
      groups.clear();
      container.querySelectorAll(".codecard").forEach((c) => c.remove());
      updateEmpty();
    },
  };
}

if (typeof module !== "undefined") module.exports = { splitCode };
