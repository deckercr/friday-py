// The Settings tab. Each card has its own file in settings/.
function showErr(el, text) { el.textContent = text || ""; el.hidden = !text; }
// Saves, and says under the card why it couldn't.
async function saveOr(errEl, store, change) {
  showErr(errEl, "");
  try { await store.save(change); return true; } catch (e) { showErr(errEl, e.message); return false; }
}

function startSettings({ root, tray }) {
  let shown = false, timer = null;
  const store = window.fridaySettings;
  startPopups({ root });
  const cards = startCards({ root });
  const part = { root, tray, store, cards, visible: () => shown };
  const system = startSystemCard(part), devices = startDevicesCard(part);
  startVoiceCard(part);
  startColorsCard(part);
  const avatar = startAvatarCard(part);
  startWeatherCard(part);
  startConnectionCard(part);
  const watching = [startSoundCard(part), startBackupsCard(part)];
  store.load();

  function refresh() { system.refresh(); devices.refresh(); }
  return {
    setVisible(on) {
      shown = on;
      watching.forEach((card) => card.setVisible(on));
      if (on && !timer) { refresh(); timer = setInterval(refresh, 5000); }
      if (!on && timer) { clearInterval(timer); timer = null; }
      if (on) { store.load(); avatar.refresh(); }
      else cards.done();
    },
  };
}
