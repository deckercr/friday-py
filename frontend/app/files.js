// Pictures for her: the "+", pasting and dropping, the previews above the
// message field, and the pictures inside the chat. What is shown is always the
// clean copy Mindforge made, which is also what she sees.
const MAX_PICTURES = 4;
const MAX_PICTURE_BYTES = 25 * 1024 * 1024;
const pictureUrl = (id) => "/api/files/" + encodeURIComponent(id);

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
    try { await fetch(pictureUrl(id), { method: "DELETE" }); } catch (e) { /* it lapses by itself */ }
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
    x.title = "Remove this picture";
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
  function show(item, id) {
    item.id = id;
    const img = document.createElement("img");
    img.alt = "Picture to send";
    img.src = pictureUrl(id);
    img.addEventListener("error", () => { if (items.includes(item)) { drop(item); complain("A picture is no longer kept."); } });
    item.el.firstChild.replaceWith(img);
  }
  async function upload(item, file) {
    let problem = "Couldn't add that picture. Is Mindforge reachable?";
    try {
      const answer = await fetch("/api/files", { method: "POST", body: file, headers: { "Content-Type": "application/octet-stream" } });
      const told = await answer.json();
      if (answer.ok) {
        if (items.includes(item)) show(item, told.id); else forget(told.id);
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
      if (items.length >= MAX_PICTURES) { complain("Four pictures at a time."); break; }
      if (file.size > MAX_PICTURE_BYTES) { complain("That file is too big, 25 MB is the most."); continue; }
      const item = chip();
      item.upload = Promise.race([upload(item, file), item.gone]);
    }
  }

  add.addEventListener("click", () => pick.click());
  pick.addEventListener("change", () => { take([...pick.files]); pick.value = ""; input.focus(); });

  const elsewhere = (el) => el instanceof Element && el !== input && el.closest("input, textarea, [contenteditable], .qwen");
  document.addEventListener("paste", (e) => {
    const data = e.clipboardData;
    // Copied text often comes with a picture of itself: then the text is meant.
    if (!data || !data.files.length || data.getData("text/plain") || elsewhere(e.target)) return;
    e.preventDefault();
    take([...data.files]);
  });

  // On the whole window: a file dropped anywhere else would open in place of Friday.
  const box = chips.parentNode;
  const holdsText = (e) => !e.dataTransfer || ![...e.dataTransfer.types].some((t) => t === "Files" || t === "text/uri-list");
  const popupOpen = () => !!document.querySelector("dialog[open]");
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
    if (popupOpen()) return; // the chat it goes to is behind the popup
    onDrop();
    if (e.dataTransfer.files.length) take([...e.dataTransfer.files]);
    else complain("Only files can be dropped here.");
  });

  function put(ids) { // previews for pictures Mindforge already has
    for (const id of ids) {
      if (items.length >= MAX_PICTURES || used.has(id) || items.some((item) => item.id === id)) continue;
      show(chip(), id);
    }
  }

  return {
    busy() { return items.some((item) => !item.id); },
    count() { return items.length; },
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
      if (live) put(ids);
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
  img.src = pictureUrl(id);
  img.alt = "The picture, full size";
  cover.appendChild(img);
  const close = () => { cover.remove(); from.focus(); };
  cover.addEventListener("click", close);
  cover.addEventListener("keydown", (e) => { if (e.key === "Escape") close(); });
  document.body.appendChild(cover);
  cover.focus();
}

// The pictures of a message, inside its bubble; those already there are left alone.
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
    open.title = "Show it full size";
    const img = document.createElement("img");
    img.alt = "Picture";
    img.src = pictureUrl(id);
    img.addEventListener("error", () => {
      const gone = document.createElement("span");
      gone.className = "gone";
      gone.dataset.id = id;
      gone.textContent = "picture no longer kept";
      open.replaceWith(gone);
      gone.dispatchEvent(new Event("load")); // its height changed, as when a picture comes in
    });
    open.addEventListener("click", () => showFullSize(id, open));
    open.appendChild(img);
    row.appendChild(open);
  }
}
