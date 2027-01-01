// The user's colors. Runs before the page is drawn, with the last ones known
// here; Mindforge's own follow with the settings.
window.fridayTheme = (() => {
  const KEY = "friday-colors", HEX = /^#[0-9a-f]{6}$/;
  const STANDARD = { menu: "#6144a2", top: "#9f82dc", bottom: "#0d0f13", bar: "gradient" };
  const PAGE = "#14161c", WHITE = "#ffffff", DARK = "#000000";  // one of these two reads well on any color
  const HUE = 259;  // for the cards when the menu color is a grey
  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16) / 255);
  const hex = (c) => "#" + c.map((v) => Math.round(Math.min(1, Math.max(0, v)) * 255).toString(16).padStart(2, "0")).join("");
  const mix = (a, b, part) => { const x = rgb(a), y = rgb(b); return hex(x.map((v, i) => v * part + y[i] * (1 - part))); };
  function light(color) {
    const [r, g, b] = rgb(color).map((v) => (v <= 0.03928 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4));
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
  }
  function contrast(a, b) { const x = light(a), y = light(b); return (Math.max(x, y) + 0.05) / (Math.min(x, y) + 0.05); }
  const textOn = (color) => (contrast(color, WHITE) >= contrast(color, DARK) ? WHITE : DARK);
  function toHsl(color) {
    const [r, g, b] = rgb(color), max = Math.max(r, g, b), min = Math.min(r, g, b), d = max - min, l = (max + min) / 2;
    const h = !d ? 0 : max === r ? ((g - b) / d + 6) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
    return [h * 60, d ? (d / (1 - Math.abs(2 * l - 1))) * 100 : 0, l * 100];
  }
  function fromHsl(h, s, l) {
    s /= 100; l /= 100;
    return hex([0, 8, 4].map((n) => { const k = (n + h / 30) % 12; return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1)); }));
  }
  const good = (c) => !!c && ["menu", "top", "bottom"].every((k) => HEX.test(c[k])) && ["gradient", "solid"].includes(c.bar);

  let now = STANDARD, barTimer = null;
  // The title bar belongs to the window. Several times a second is enough for it.
  function tellWindow() {
    if (barTimer) return;
    barTimer = setTimeout(() => {
      barTimer = null;
      const api = window.pywebview && window.pywebview.api;
      if (api && api.set_bar) api.set_bar(now.top, now.bottom, now.bar);
    }, 100);
  }
  function apply(colors) {
    if (!good(colors)) return;
    now = { menu: colors.menu, top: colors.top, bottom: colors.bottom, bar: colors.bar };
    try { localStorage.setItem(KEY, JSON.stringify(now)); } catch (e) { /* then Mindforge tells it next time */ }
    const [hue, strength] = toHsl(now.menu), cards = strength < 8 ? HUE : hue;
    // Sliders and switches have no words on them: lighter, until they stand out from any card.
    let edge = now.menu;
    const card = fromHsl(60, 24, 16);  // the lightest of the card tints
    while (contrast(edge, card) < 3) edge = mix(edge, WHITE, 0.94);
    let soft = mix(now.menu, PAGE, 0.45);
    while (contrast(soft, textOn(soft)) < 4.5) soft = mix(soft, PAGE, 0.94);
    const names = { "--menu": now.menu, "--menu-text": textOn(now.menu), "--menu-edge": edge, "--menu-edge-text": textOn(edge),
      "--menu-soft": soft, "--menu-soft-text": textOn(soft), "--menu-hue": Math.round(cards) };
    Object.entries(names).forEach(([name, value]) => document.documentElement.style.setProperty(name, value));
    tellWindow();
  }
  let kept = null;
  try { kept = JSON.parse(localStorage.getItem(KEY)); } catch (e) { /* none yet */ }
  apply(good(kept) ? kept : STANDARD);
  window.addEventListener("pywebviewready", tellWindow);
  return { apply, textOn, contrast, toHsl, fromHsl, STANDARD };
})();
