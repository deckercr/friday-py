// The Weather card: home town, degrees and wind.
function startWeatherCard({ root, store, cards }) {
  const homeLine = root.querySelector("#weather-home");
  const placeQ = root.querySelector("#place-q");
  const placeSearch = root.querySelector("#place-search");
  const placeResults = root.querySelector("#place-results");
  const placeErr = root.querySelector("#place-error");
  const weatherErr = root.querySelector("#weather-error");
  const units = ["temperature", "wind"].map((name) => [name, Array.from(root.querySelectorAll(`input[name="${name}"]`))]);

  store.on((s) => {
    homeLine.textContent = "Home: " + (s.home && s.home.name ? s.home.name : "not set");
    units.forEach(([name, radios]) => radios.forEach((r) => { r.checked = r.value === s[name]; }));
    cards.summary("weather", [s.home && s.home.name ? s.home.name.split(",")[0] : "No home town",
      s.temperature === "c" ? "°C" : "°F", s.wind === "kmh" ? "km/h" : "mph"].join(", "));
  });
  units.forEach(([name, radios]) => radios.forEach((r) => r.addEventListener("change", () => {
    if (r.checked) saveOr(weatherErr, store, { [name]: r.value });
  })));

  async function searchPlaces() {
    const q = placeQ.value.trim();
    showErr(placeErr, "");
    placeResults.replaceChildren();
    if (q.length < 2) { showErr(placeErr, "Type at least 2 letters."); return; }
    placeSearch.disabled = true;
    try {
      const r = await fetch("/api/settings/places?q=" + encodeURIComponent(q));
      if (!r.ok) throw new Error(await answerError(r, "The place search failed"));
      const { places } = await r.json();
      if (!places || !places.length) showErr(placeErr, "No places found.");
      (places || []).slice(0, 5).forEach((p) => {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = p.name;
        b.addEventListener("click", async () => {
          const saved = await saveOr(placeErr, store, { home: { name: p.name, latitude: p.latitude, longitude: p.longitude } });
          if (!saved) return;
          placeResults.replaceChildren();
          placeQ.value = "";
          closePopup("home");
        });
        placeResults.appendChild(b);
      });
    } catch (e) {
      showErr(placeErr, e.message || "The place search didn't answer.");
    }
    placeSearch.disabled = false;
  }
  placeSearch.addEventListener("click", searchPlaces);
  placeQ.addEventListener("keydown", (e) => { if (e.key === "Enter") { e.preventDefault(); searchPlaces(); } });
}
