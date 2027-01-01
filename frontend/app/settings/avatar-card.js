// The Avatar card: which file she wears, from where she is seen, how much she moves.
const AVATAR_MOST_BYTES = 100 * 1024 * 1024, AVATAR_MOST = 10;

function startAvatarCard({ root, store, cards }) {
  const $ = (id) => root.querySelector("#" + id);
  const pick = $("avatar-pick"), choose = $("avatar-choose"), saved = $("avatar-saved"), err = $("avatar-error"), listErr = $("avatars-error"), list = $("avatar-list");
  const sending = $("avatar-sending"), bar = $("avatar-progress"), percent = $("avatar-percent"), cancel = $("avatar-cancel");
  const saveView = $("view-save"), resetView = $("view-reset"), idle = $("idle"), mouth = $("mouth");
  let known = { current: null, missing: false, avatars: [] };
  let asked = 0, said = "";  // the newest question to Mindforge; the trouble shown now
  let busy = false, removing = null, upload = null;
  const avatar = () => window.fridayAvatar;  // its module starts after this file

  async function ask(method, url, body) {
    let r;
    try {
      r = await fetch(url, body === undefined ? { method } : { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
    } catch (e) { throw new Error("Mindforge can't be reached."); }
    if (!r.ok) throw new Error(await answerError(r, "That didn't work"));
    return r.json();
  }
  const size = (bytes) => (bytes / 1048576).toFixed(1) + " MB";
  const plain = (name) => name.replace(/\.vrm$/i, "");

  // What she wears isn't what was chosen: that file is gone, or can't be shown.
  function trouble() {
    if (known.missing) return "The avatar you chose isn't on Mindforge any more, so she wears another one.";
    if (!avatar() || !avatar().failed() || avatar().failed() !== known.current) return "";
    return "The avatar you chose couldn't be shown" + (avatar().name() ? ", so she wears another one." : ".");
  }
  function paint() {
    const name = (avatar() && avatar().name()) || known.current;
    $("avatar-name").textContent = name || "None yet";
    $("avatar-name").title = name || "";
    choose.disabled = saved.disabled = busy;
    cards.summary("avatar", (name ? plain(name) : "No avatar") + ", movement " + idle.value + "%");
    cards.problem("avatar", trouble());
    const at = document.activeElement && document.activeElement.dataset ? document.activeElement.dataset.avatar : null;
    list.replaceChildren(...known.avatars.map((a) => {
      const row = document.createElement("div"), label = document.createElement("span"), much = document.createElement("span");
      row.className = "row";
      label.className = "grow line";
      label.textContent = label.title = a.name;
      much.className = "hint";
      much.textContent = size(a.size);
      row.append(label, much);
      if (a.name === name) {
        const worn = document.createElement("span");
        worn.textContent = "in use";
        row.append(worn);
        if (!trouble()) return row;
      }
      const button = (text, key, cls, onClick) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = text;
        b.className = cls;
        b.disabled = busy;
        b.dataset.avatar = key + a.name;
        b.setAttribute("aria-label", text + " " + a.name);
        b.addEventListener("click", onClick);
        return b;
      };
      row.append(button("Use", "use ", "", () => use(a.name)));
      if (a.name !== name && a.name !== known.current) row.append(button(removing === a.name ? "Really remove?" : "Remove", "remove ", "quiet", () => remove(a.name)));
      return row;
    }));
    if (!known.avatars.length) list.textContent = "None yet.";
    if (at) { const again = Array.from(list.querySelectorAll("[data-avatar]")).find((b) => b.dataset.avatar === at); if (again) again.focus({ preventScroll: true }); }
  }
  async function refresh() {
    const mine = ++asked;
    try {
      const answer = await ask("GET", "/api/avatars");
      if (mine !== asked) return;  // a later one knows better
      known = answer;
    } catch (e) { /* what is shown stays */ }
    const now = busy ? "" : trouble();
    if (now) showErr(err, now);
    else if (said && err.textContent === said) showErr(err, "");
    said = now;
    paint();
  }
  // One thing at a time: `work` may throw words for the user.
  async function during(errEl, work) {
    if (busy) return;
    busy = true;
    removing = null;
    showErr(errEl, "");
    paint();
    let problem = "";
    try { await work(); } catch (e) { problem = e.message; }
    busy = false;
    await refresh();
    if (problem) showErr(errEl, problem);
  }

  // She puts it on first; only what can be shown is kept as the choice.
  async function wear(name, file) {
    const before = avatar() ? avatar().name() : null;
    try { await avatar().show(name, file); } catch (e) { throw new Error("She couldn't put that one on, so she kept the last one."); }
    try { await ask("PUT", "/api/avatar/choice", { name }); } catch (e) {
      if (before && before !== name) await avatar().show(before).catch(() => {});
      throw e;
    }
  }
  const use = (name) => during(listErr, () => wear(name));
  function remove(name) {
    if (removing !== name) { removing = name; paint(); return; }
    during(listErr, () => ask("DELETE", "/api/avatars/" + encodeURIComponent(name)));
  }

  function send(file) {
    return new Promise((done, fail) => {
      const x = upload = new XMLHttpRequest();
      x.open("POST", "/api/avatars?name=" + encodeURIComponent(file.name));
      x.upload.onprogress = (ev) => {
        const part = ev.lengthComputable && ev.total ? Math.floor((ev.loaded / ev.total) * 100) : 0;
        bar.value = part;
        percent.textContent = part + "%";
      };
      x.upload.onload = () => { cancel.disabled = true; percent.textContent = "Checking…"; };  // too late: she has the whole file
      x.onload = () => {
        let answer = null;
        try { answer = JSON.parse(x.responseText); } catch (e) { /* not JSON */ }
        if (x.status === 200 && answer && answer.name) done(answer.name);
        else fail(new Error((answer && typeof answer.detail === "string" && answer.detail) || "Couldn't send the file (" + x.status + ")"));
      };
      x.onerror = () => fail(new Error("The file didn't get through. She kept the avatar she had."));
      x.onabort = () => fail(new Error(""));
      x.send(file);
    });
  }
  async function add(file) {
    if (!/\.vrm$/i.test(file.name)) { showErr(err, "Choose a .vrm file."); return; }
    if (file.size > AVATAR_MOST_BYTES) { showErr(err, "That file is too big, 100 MB is the most."); return; }
    if (known.avatars.length >= AVATAR_MOST) { showErr(err, "She has 10 avatars already. Remove one under Saved avatars first."); return; }
    await during(err, async () => {
      bar.value = 0;
      percent.textContent = "0%";
      cancel.disabled = false;
      sending.hidden = false;
      let name;
      try { name = await send(file); } finally { upload = null; sending.hidden = true; }
      try { await wear(name, file); } catch (e) {
        await ask("DELETE", "/api/avatars/" + encodeURIComponent(name)).catch(() => {});
        throw e;
      }
    });
  }
  choose.addEventListener("click", () => pick.click());
  pick.addEventListener("change", () => { const file = pick.files[0]; pick.value = ""; if (file) add(file); });
  cancel.addEventListener("click", () => { if (upload) upload.abort(); });
  saved.addEventListener("click", () => { removing = null; showErr(listErr, ""); refresh(); openPopup("avatars"); });

  async function keepView(view) {
    showErr(err, "");
    const name = avatar() && avatar().name();
    if (!name) return;
    const from = JSON.stringify(avatar().view());
    saveView.disabled = resetView.disabled = true;
    let kept = false;
    try { await ask("PUT", "/api/avatar/view", { name, view }); kept = true; } catch (e) { showErr(err, e.message); }
    resetView.disabled = false;
    if (!kept) { saveView.disabled = false; return; }
    const views = { ...((store.get() || {}).views) };
    if (view) views[name] = view; else delete views[name];
    store.took({ views });
    // Unless she was moved on, or changed, while it was being saved.
    if (avatar().name() === name && JSON.stringify(avatar().view()) === from) avatar().resetView();
    else saveView.disabled = false;
  }
  saveView.addEventListener("click", () => keepView(avatar().view()));
  resetView.addEventListener("click", () => keepView(null));

  function paintSliders() {
    $("idle-val").textContent = idle.value + "%";
    $("mouth-val").textContent = mouth.value + "%";
  }
  const move = () => { if (avatar()) avatar().setMovement(Number(idle.value), Number(mouth.value)); };
  const held = new Set();  // moved by hand and not saved yet: no answer to an earlier save moves it back
  function takeSliders(s) {
    if (!held.has(idle)) idle.value = s.idle;
    if (!held.has(mouth)) mouth.value = s.mouth;
    paintSliders();
    move();
    paint();
  }
  store.on(takeSliders);
  [[idle, "idle"], [mouth, "mouth"]].forEach(([slider, key]) => {
    let changes = 0;
    slider.addEventListener("input", () => { changes += 1; held.add(slider); paintSliders(); move(); });
    slider.addEventListener("change", async () => {
      const mine = changes;
      await saveOr(err, store, { [key]: Number(slider.value) });
      if (mine === changes) { held.delete(slider); if (store.get()) takeSliders(store.get()); }
    });
  });
  document.addEventListener("friday-avatar", () => {
    if (store.get()) move();
    avatar().onMoved((moved) => { saveView.disabled = !moved; });
    avatar().onShown(refresh);
  });
  refresh();
  return { refresh };
}
