// Mockup helpers: the theme switcher, the wash's soft glows (tokens.wash_falloff), and Lucide icons.
(function () {
  const root = document.documentElement;
  const params = new URLSearchParams(location.search);
  let theme = params.get("theme");
  try { theme = theme || localStorage.getItem("cv-mock-theme"); } catch (e) { /* storage blocked */ }
  root.dataset.theme = ["dark", "dim", "light"].includes(theme) ? theme : "dark";
  if (params.has("still")) root.classList.add("still");

  // 1 - smoothstep, raised to 1.4, at 11 stops: no ring at the centre or the rim.
  const stops = (v) => Array.from({ length: 11 }, (_, i) => {
    const t = i / 10, a = Math.round(Math.pow(1 - t * t * (3 - 2 * t), 1.4) * 1000) / 10;
    const c = `color-mix(in srgb, ${v} var(--wash-mix), var(--bg))`;
    return a >= 100 ? `${c} ${t * 100}%` : a <= 0 ? `transparent ${t * 100}%` : `color-mix(in srgb, ${c} ${a}%, transparent) ${t * 100}%`;
  }).join(",");
  const glows = [
    `radial-gradient(48% 84% at 12% 0%, ${stops("#5a76ad")})`,
    `radial-gradient(44% 80% at 52% 0%, ${stops("#5f5785")})`,
    `radial-gradient(48% 84% at 90% 0%, ${stops("#91689c")})`,
  ];


  // The shell (title bar + sidebar) is the same on every screen: built here from <body data-screen data-crumbs>.
  const NAV = [
    ["Projects", [["home", "house", "Home"], ["projects", "folder-open", "Projects"]]],
    ["Match setup", [["import", "file-video", "Import videos"], ["splitter", "scissors", "Livestream splitter"],
      ["calibrate", "scan", "Calibrate field"], ["robots", "bot", "Robots"]]],
    ["Match workflow", [["queue", "list-video", "Processing queue", "2"], ["review", "flag", "Review queue", "11", "review"],
      ["results", "trophy", "Match results"], ["timeline", "chart-gantt", "Scoring timeline"], ["field", "map", "Field map"],
      ["cycles", "repeat", "Cycles and stats"], ["highlights", "clapperboard", "Highlights"], ["export", "file-output", "Score and export"]]],
    ["Training", [["datasets", "database", "Datasets"], ["models", "box", "Models"]]],
    ["Reference", [["rules", "book-open", "BIOBUZZ rules"]]],
  ];
  function shell() {
    const b = document.body, screen = b.dataset.screen, crumbs = (b.dataset.crumbs || "").split("|");
    const win = document.querySelector(".window");
    const bar = document.createElement("header");
    bar.className = "titlebar";
    bar.innerHTML = `<div class="brand"><span class="mark"><i data-lucide="aperture"></i></span><span class="wordmark">Control Vision</span></div>
      <nav class="crumbs">${crumbs.map((c, i) => (i ? '<i data-lucide="chevron-right"></i>' : "") + (i === crumbs.length - 1 ? `<b>${c}</b>` : `<span>${c}</span>`)).join("")}</nav>
      <span class="spacer"></span>
      <span class="pill" title="Detector model in use"><span class="dot" style="color:var(--success)"></span>Model <b>cells-v6</b></span>
      <span class="pill" title="Nothing leaves this computer"><i data-lucide="lock" class="i"></i>Local only</span>
      <span class="search"><i data-lucide="search" class="i"></i><span>Search projects</span><kbd>Ctrl K</kbd></span>
      <span class="btn icon plain" title="Settings"><i data-lucide="settings" class="i"></i></span>
      <div class="winbtns"><span><i data-lucide="minus" class="i"></i></span><span><i data-lucide="square" class="i" style="width:12px;height:12px"></i></span><span><i data-lucide="x" class="i"></i></span></div>`;
    const side = document.createElement("aside");
    side.className = "sidebar";
    side.innerHTML = NAV.map(([h, items]) => `<div class="group"><h6>${h}</h6>${items.map(([k, ic, label, count, tone]) =>
      `<div class="nav${k === screen ? " on" : ""}" tabindex="0"><i data-lucide="${ic}" class="i"></i>${label}${count ? `<span class="count ${tone || ""}" aria-label="${count} waiting">${count}</span>` : ""}</div>`).join("")}</div>`).join("");
    win.prepend(side); win.prepend(bar);
  }

  document.addEventListener("DOMContentLoaded", () => {
    shell();
    document.querySelectorAll(".wash").forEach((w) => {
      glows.forEach((g) => { const i = document.createElement("i"); i.style.backgroundImage = g; w.appendChild(i); });
    });
    const note = document.createElement("div");
    note.className = "mock-note";
    note.innerHTML = 'Mockup · illustrative data <button data-t="dark">Dark</button><button data-t="dim">Dim</button><button data-t="light">Light</button>';
    document.body.appendChild(note);
    const sync = () => note.querySelectorAll("button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.t === root.dataset.theme)));
    note.addEventListener("click", (e) => {
      const t = e.target.closest("button"); if (!t) return;
      root.dataset.theme = t.dataset.t; sync();
      try { localStorage.setItem("cv-mock-theme", t.dataset.t); } catch (err) { /* storage blocked */ }
    });
    sync();
    if (window.lucide) window.lucide.createIcons();
  });
})();
