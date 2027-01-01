// Pictures and documents for her: the "+", pasting and dropping, the previews
// above the message field, and the files inside the chat. What is shown is always
// the clean copy Mindforge made, which is also what she gets: of a picture its
// pixels, of a document its words.
const MAX_FILES = 4;
const MAX_FILE_BYTES = 25 * 1024 * 1024;
const fileUrl = (id) => "/api/files/" + encodeURIComponent(id);

const knownFiles = new Map(); // id -> {id, kind, name, label}
// What a file is; null when it is no longer kept.
async function aboutFile(id) {
  if (!knownFiles.has(id)) {
    try {
      const answer = await fetch(fileUrl(id) + "/about");
      if (!answer.ok) return null;
      knownFiles.set(id, await answer.json());
    } catch (e) { return null; }
  }
  return knownFiles.get(id);
}
function namedOnly(text) { // a name may hold half a letter, which can't be sent
  try { return encodeURIComponent(text); } catch (e) { return ""; }
}
function documentTile(el, told) {
  for (const [part, text] of [["name", told.name || "Document"], ["what", told.label]]) {
    const line = document.createElement("span");
    line.className = part;
    line.textContent = text;
    el.appendChild(line);
  }
  el.title = told.name;
}

function startFiles({ pick, add, chips, input, onDrop = () => {} }) {
  let items = []; // {id, el, upload}: id is null until Mindforge has it
  const used = new Set(); // ids that are part of a message, so no preview any more
  let failures = 0;
  const error = document.createElement("div");
  error.className = "fileerror";
  error.setAttribute("role", "status");

  function draw() {
    chips.hidden = !items.length && !error.textContent;
  }
  function complain(text) {
    error.textContent = text;
    chips.appendChild(error);
    draw();
  }
  function drop(item) {
    items = items.filter((other) => other !== item);
    item.left(); // Send may be waiting for it
    item.el.remove();
    draw();
  }
  async function forget(id) {
    try { await fetch(fileUrl(id), { method: "DELETE" }); } catch (e) { /* it lapses by itself */ }
  }
  function chip() {
    const item = { id: null, el: document.createElement("div"), upload: null };
    item.gone = new Promise((done) => { item.left = done; });
    item.el.className = "chip";
    item.el.textContent = "adding…";
    const x = document.createElement("button");
    x.type = "button";
    x.className = "x";
    x.textContent = "×";
    x.title = "Remove this file";
    x.setAttribute("aria-label", x.title);
    x.addEventListener("click", () => {
      complain("");
      drop(item);
      if (item.id) forget(item.id); // one still on its way is removed once it is there
    });
    item.el.appendChild(x);
    items.push(item);
    chips.insertBefore(item.el, error.parentNode === chips ? error : null);
    draw();
    return item;
  }
  function show(item, told) {
    const id = item.id = told.id;
    knownFiles.set(id, told);
    item.kind = told.kind;
    if (told.kind === "document") {
      const tile = document.createElement("span");
      tile.className = "tile";
      documentTile(tile, told);
      item.el.classList.add("doc");
      item.el.firstChild.replaceWith(tile);
      return;
    }
    const img = document.createElement("img");
    img.alt = "Picture to send";
    img.src = fileUrl(id);
    img.addEventListener("error", () => { if (items.includes(item)) { drop(item); complain("A file is no longer kept."); } });
    item.el.firstChild.replaceWith(img);
  }
  async function upload(item, file) {
    let problem = "Couldn't add that file. Is Mindforge reachable?";
    try {
      const answer = await fetch("/api/files", { method: "POST", body: file, headers: { "Content-Type": "application/octet-stream", "X-File-Name": namedOnly(file.name) } });
      const told = await answer.json();
      if (answer.ok) {
        if (items.includes(item)) show(item, told); else forget(told.id);
        return;
      }
      if (typeof told.detail === "string") problem = told.detail;
    } catch (e) { /* the sentence above */ }
    if (!items.includes(item)) return;
    failures += 1;
    drop(item);
    complain(problem);
  }
  function take(list) {
    complain("");
    for (const file of list) {
      if (items.length >= MAX_FILES) { complain("Four files at a time."); break; }
      if (file.size > MAX_FILE_BYTES) { complain("That file is too big, 25 MB is the most."); continue; }
      const item = chip();
      item.upload = Promise.race([upload(item, file), item.gone]);
    }
  }

  add.addEventListener("click", () => pick.click());
  pick.addEventListener("change", () => { take([...pick.files]); pick.value = ""; input.focus(); });

  const popupOpen = () => !!document.querySelector("dialog[open]"); // the chat is behind it
  const elsewhere = (el) => el instanceof Element && el !== input && el.closest("input, textarea, [contenteditable], .qwen");
  document.addEventListener("paste", (e) => {
    const data = e.clipboardData;
    // Copied text often comes with a picture of itself: then the text is meant.
    if (!data || !data.files.length || data.getData("text/plain") || elsewhere(e.target) || popupOpen()) return;
    e.preventDefault();
    take([...data.files]);
  });

  // On the whole window: a file dropped anywhere else would open in place of Friday.
  const box = chips.parentNode;
  const holdsText = (e) => !e.dataTransfer || ![...e.dataTransfer.types].some((t) => t === "Files" || t === "text/uri-list");
  window.addEventListener("dragover", (e) => {
    if (holdsText(e)) return;
    e.preventDefault();
    if (popupOpen()) { e.dataTransfer.dropEffect = "none"; return; }
    e.dataTransfer.dropEffect = "copy";
    box.classList.add("dropping");
  });
  window.addEventListener("dragleave", (e) => { if (!e.relatedTarget) box.classList.remove("dropping"); });
  window.addEventListener("drop", (e) => {
    box.classList.remove("dropping");
    if (holdsText(e)) return;
    e.preventDefault();
    if (popupOpen()) return;
    onDrop();
    if (e.dataTransfer.files.length) take([...e.dataTransfer.files]);
    else complain("Only files can be dropped here.");
  });

  function put(list) { // previews for files Mindforge already has
    for (const told of list) {
      if (items.length >= MAX_FILES || used.has(told.id) || items.some((item) => item.id === told.id)) continue;
      show(chip(), told);
    }
  }

  return {
    busy() { return items.some((item) => !item.id); },
    count() { return items.length; },
    // What to ask when no words come with them.
    question() {
      const one = items.length === 1, documents = items.filter((item) => item.kind === "document").length;
      if (!documents) return one ? "What do you see in this picture?" : "What do you see in these pictures?";
      if (documents === items.length) return one ? "What is in this document?" : "What is in these documents?";
      return "What is in these files?";
    },
    // The ids once every upload is through; null when one of them failed.
    async ready() {
      const before = failures;
      while (this.busy()) await Promise.all(items.map((item) => item.upload));
      return failures === before ? items.map((item) => item.id) : null;
    },
    clear() { complain(""); [...items].forEach(drop); },
    // They are part of a message now.
    taken(ids) {
      ids.forEach((id) => used.add(id));
      complain("");
      items.filter((item) => used.has(item.id)).forEach(drop);
    },
    // Their message didn't get through: back above the field.
    back(ids, live) {
      ids.forEach((id) => used.delete(id));
      if (live) Promise.all(ids.map(aboutFile)).then((all) => put(all.filter((told) => told && !used.has(told.id))));
    },
    async sync() { // a window opened again
      try {
        const answer = await fetch("/api/files");
        if (answer.ok) put((await answer.json()).waiting);
      } catch (e) { /* none, then */ }
    },
    setEnabled(on) { add.disabled = !on; },
  };
}

function showFullSize(id, from) {
  const cover = document.createElement("div");
  cover.className = "fullsize";
  cover.tabIndex = -1;
  const img = document.createElement("img");
  img.src = fileUrl(id);
  img.alt = "The picture, full size";
  cover.appendChild(img);
  const close = () => { cover.remove(); from.focus(); };
  cover.addEventListener("click", close);
  cover.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  document.body.appendChild(cover);
  cover.focus();
}

// The words of a document as she gets them; of a long one she looks up what she
// wasn't given at once.
let asked = 0; // for which document last: a slow answer may come after a later one
async function showDocument(id, from) {
  const mine = ++asked;
  const box = document.getElementById("popup-document"), told = knownFiles.get(id);
  let text = null;
  try {
    const answer = await fetch(fileUrl(id));
    if (answer.ok) text = await answer.text();
  } catch (e) { /* as if it were gone */ }
  if (text === null) { from.replaceWith(goneFile(id)); return; }
  if (mine !== asked) return;
  box.querySelector("h2").textContent = told.name || "Document";
  box.querySelector(".what").textContent = told.label + ". This is the text Friday works from. Of a long document she reads the start, and looks up the rest.";
  const words = box.querySelector("pre");
  words.textContent = text;
  box.addEventListener("close", () => { words.textContent = ""; from.focus(); }, { once: true });
  openPopup("document");
  words.scrollTop = 0;
}
function startDocuments({ root }) {
  startPopups({ root });
  // Without its look: as plain text.
  root.querySelector("pre").addEventListener("copy", (e) => {
    e.preventDefault();
    e.clipboardData.setData("text/plain", String(getSelection()));
  });
}

function goneFile(id) {
  const gone = document.createElement("span");
  gone.className = "gone";
  gone.dataset.id = id;
  gone.textContent = "file no longer kept";
  return gone;
}
function grew(el) { el.dispatchEvent(new Event("load")); } // its height changed, as when a picture comes in

// The files of a message, inside its bubble; those already there are left alone.
function addPictures(bubble, ids) {
  let row = bubble.querySelector(".pics");
  for (const id of ids) {
    if (row && [...row.children].some((el) => el.dataset.id === id)) continue;
    if (!row) {
      row = document.createElement("div");
      row.className = "pics";
      bubble.insertBefore(row, bubble.firstChild);
    }
    const open = document.createElement("button");
    open.type = "button";
    open.dataset.id = id;
    const gone = () => { const el = goneFile(id); open.replaceWith(el); grew(el); };
    const fill = (told) => {
      if (!told) { gone(); return; }
      if (told.kind === "document") {
        open.className = "doctile";
        documentTile(open, told);
        open.addEventListener("click", () => showDocument(id, open));
        if (open.isConnected) grew(open);
        return;
      }
      open.title = "Show it full size";
      const img = document.createElement("img");
      img.alt = "Picture";
      img.src = fileUrl(id);
      img.addEventListener("error", gone);
      open.addEventListener("click", () => showFullSize(id, open));
      open.appendChild(img);
    };
    row.appendChild(open);
    if (knownFiles.has(id)) fill(knownFiles.get(id)); else aboutFile(id).then(fill);
  }
}
