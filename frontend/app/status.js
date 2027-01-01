// Live status strip: polls the status endpoint and draws the last N samples per tile.
const COLORS = { vram: "#c678dd", gpuLoad: "#e5c07b", ram: "#61afef", cpu: "#98c379" };

const WARM_C = 80, HOT_C = 90; // the 3090 holds itself at 83 and must stay under 93

function gb(mb) { return (mb / 1024).toFixed(1); }
function pct(used, total) { return total ? (100 * used) / total : 0; }

// Turn one /api/status response into what each tile shows and the points to graph.
function describe(data) {
  const out = {};
  if (data.gpu) {
    const g = data.gpu;
    out.gpu = {
      v: gb(g.vram_used_mb) + " / " + gb(g.vram_total_mb) + " GB",
      s: "load " + Math.round(g.load_pct) + "%",
      temp: g.temp_c,
      point: [pct(g.vram_used_mb, g.vram_total_mb), g.load_pct],
    };
  }
  const r = data.ram;
  const ramPct = pct(r.used_mb, r.total_mb);
  out.ram = {
    v: gb(r.used_mb) + " / " + gb(r.total_mb) + " GB",
    s: Math.round(ramPct) + "% used",
    point: [ramPct],
  };
  out.cpu = {
    v: Math.round(data.cpu.load_pct) + "%",
    s: data.cpu.threads + " threads",
    point: [data.cpu.load_pct],
  };
  return out;
}

function drawGraph(canvas, series, colors, samples) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr, dpr);
  ctx.lineWidth = 1.8;
  ctx.lineJoin = "round";
  series.forEach((values, i) => {
    if (!values.length) return;
    ctx.strokeStyle = colors[i];
    ctx.beginPath();
    values.forEach((val, j) => {
      // Newest sample sits at the right edge; history grows in from the left.
      const x = w - ((values.length - 1 - j) * w) / (samples - 1);
      const y = h - 2 - (Math.min(Math.max(val, 0), 100) / 100) * (h - 4);
      if (j === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}

function startStatus(root, { url, intervalMs, samples }) {
  const tiles = {
    gpu: { colors: [COLORS.vram, COLORS.gpuLoad], history: [[], []] },
    ram: { colors: [COLORS.ram], history: [[]] },
    cpu: { colors: [COLORS.cpu], history: [[]] },
  };
  for (const [name, t] of Object.entries(tiles)) {
    const el = root.querySelector('[data-tile="' + name + '"]');
    t.v = el.querySelector("[data-v]");
    t.s = el.querySelector("[data-s]");
    t.temp = el.querySelector("[data-temp]");
    t.canvas = el.querySelector("canvas");
  }

  function showTemp(t, celsius) {
    if (!t.temp) return;
    const known = typeof celsius === "number";
    t.temp.textContent = known ? celsius + " °C" : "";
    t.temp.className = "temp" + (!known || celsius < WARM_C ? "" : celsius < HOT_C ? " warm" : " hot");
  }

  function show(name, info) {
    const t = tiles[name];
    t.v.textContent = info ? info.v : "—";
    t.s.textContent = info ? info.s : "—";
    showTemp(t, info ? info.temp : null);
    if (info) {
      info.point.forEach((val, i) => {
        t.history[i].push(val);
        if (t.history[i].length > samples) t.history[i].shift();
      });
    }
    drawGraph(t.canvas, t.history, t.colors, samples);
  }

  async function poll() {
    try {
      const res = await fetch(url, { cache: "no-store" });
      if (!res.ok) throw new Error("status " + res.status);
      const info = describe(await res.json());
      for (const name of Object.keys(tiles)) show(name, info[name]);
    } catch (e) {
      // Keep the graphs as they are; just blank the numbers until the next good reply.
      for (const name of Object.keys(tiles)) {
        tiles[name].v.textContent = "—";
        tiles[name].s.textContent = "—";
        showTemp(tiles[name], null);
      }
    }
    // Schedule the next poll only after this one finished, so polls never overlap.
    setTimeout(poll, intervalMs);
  }
  poll();
}
