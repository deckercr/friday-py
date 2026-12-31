// The Avatar card: which file she wears, from where she is seen, how much she moves.
const AVATAR_MOST_BYTES = 100 * 1024 * 1024, AVATAR_MOST = 10;

function startAvatarCard({ root, store, cards }) {
  const $ = (id) => root.querySelector("#" + id);
  const pick = $("avatar-pick"), choose = $("avatar-choose"), saved = $("avatar-saved"), err = $("avatar-error"), listErr = $("avatars-error"), list = $("avatar-list");
  const sending = $("avatar-sending"), bar = $("avatar-progress"), percent = $("avatar-percent"), cancel = $("avatar-cancel");
  const saveView = $("view-save"), resetView = $("view-reset"), idle = $("idle"), mouth = $("mouth");
  let known = { current: null, missing: false, avatars: [] };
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

  function paint() {
    const name = known.current;
    $("avatar-name").textContent = name || "None yet";
    $("avatar-name").title = name || "";
    choose.disabled = saved.disabled = busy;
    cards.summary("avatar", (name ? plain(name) : "No avatar") + ", movement " + idle.value + "%");
    cards.problem("avatar", known.missing);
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
        return row;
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
      row.append(button("Use", "use ", "", () => use(a.name)),
        button(removing === a.name ? "Really remove?" : "Remove", "remove ", "quiet", () => remove(a.name)));
      return row;
    }));
    if (!known.avatars.length) list.textContent = "None yet.";
    if (at) { const again = Array.from(list.querySelectorAll("[data-avatar]")).find((b) => b.dataset.avatar === at); if (again) again.focus({ preventScroll: true }); }
  }
  async function refresh() {
    try {
      const was = known.missing;
      known = await ask("GET", "/api/avatars");
      if (known.missing) showErr(err, "The avatar you chose isn't on Mindforge any more, so she wears another one.");
      else if (was) showErr(err, "");
    } catch (e) { /* what is shown stays */ }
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
    saveView.disabled = resetView.disabled = true;
    let kept = false;
    try { await ask("PUT", "/api/avatar/view", { name, view }); kept = true; } catch (e) { showErr(err, e.message); }
    resetView.disabled = false;
    if (!kept) { saveView.disabled = false; return; }
    await store.load();
    avatar().resetView();  // which now is this one
  }
  saveView.addEventListener("click", () => keepView(avatar().view()));
  resetView.addEventListener("click", () => keepView(null));

  function paintSliders() {
    $("idle-val").textContent = idle.value + "%";
    $("mouth-val").textContent = mouth.value + "%";
  }
  store.on((s) => { idle.value = s.idle; mouth.value = s.mouth; paintSliders(); paint(); });
  [[idle, "idle"], [mouth, "mouth"]].forEach(([slider, key]) => {
    slider.addEventListener("input", () => { paintSliders(); if (avatar()) avatar().setMovement(Number(idle.value), Number(mouth.value)); });
    slider.addEventListener("change", () => saveOr(err, store, { [key]: Number(slider.value) }));
  });
  document.addEventListener("friday-avatar", () => {
    avatar().onMoved((moved) => { saveView.disabled = !moved; });
    avatar().onShown(refresh);
  });
  refresh();
  return { refresh };
}
