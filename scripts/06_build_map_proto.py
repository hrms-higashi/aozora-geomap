"""Build an interactive standalone HTML literary map prototype from the 20-work Gemini-resolved dataset."""

from __future__ import annotations

import html
import json
from collections import Counter, defaultdict
from pathlib import Path

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
RESOLVED_PATH = GEOMAP_DIR / "data/eval/resolved_20_gemini.json"
OUT_HTML = GEOMAP_DIR / "reports/literary_map_20_proto.html"
OUT_HTML.parent.mkdir(parents=True, exist_ok=True)


def build_map_data() -> dict:
    works = json.loads(RESOLVED_PATH.read_text(encoding="utf-8"))

    # Group plottable mentions by (canonical, rounded lat, rounded lon) so markers are clean,
    # while keeping full per-mention metadata (era, author, work, tag, level, context) for dynamic client filtering.
    mentions_flat = []
    fictional_list = []
    works_meta = []

    for w in works:
        works_meta.append(
            {
                "work_id": w["work_id"],
                "title": w["title"],
                "author": w["author_name"],
                "era": w["era"],
                "primary_settings": w.get("primary_settings", []),
                "is_primarily_fictional": w.get("is_primarily_fictional", False),
                "setting_summary": w.get("setting_summary", ""),
            }
        )
        seen_fict = set()
        for m in w["mentions"]:
            if m.get("verdict") == "fictional_place":
                key = (w["title"], m["surface"])
                if key not in seen_fict:
                    seen_fict.add(key)
                    fictional_list.append(
                        {
                            "title": w["title"],
                            "author": w["author_name"],
                            "era": w["era"],
                            "surface": m["surface"],
                            "reason": m.get("llm_reason", ""),
                            "context": m.get("context", ""),
                        }
                    )
                continue

            if m.get("verdict") != "real_place":
                continue
            lat, lon = m.get("lat"), m.get("lon")
            if lat is None or lon is None:
                continue

            mentions_flat.append(
                {
                    "w": w["title"],
                    "a": w["author_name"],
                    "e": w["era"],
                    "s": m["surface"],
                    "c": m["canonical"],
                    "cc": m.get("country", ""),
                    "lv": m.get("level", "L3"),
                    "lat": round(float(lat), 4),
                    "lon": round(float(lon), 4),
                    "tag": m.get("mention_tag", "mention"),
                    "ps": bool(m.get("is_primary_setting", False)),
                    "by": m.get("resolved_by", "rule"),
                    "rb": m.get("ruby", ""),
                    "ctx": m.get("context", ""),
                }
            )

    eras = ["明治前期", "明治後期", "大正", "昭和戦前", "昭和戦後"]
    authors = sorted({w["author_name"] for w in works})

    return {
        "eras": eras,
        "authors": authors,
        "works": works_meta,
        "mentions": mentions_flat,
        "fictional": fictional_list,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>青空文庫 文学地図プロトタイプ（20作品・Gemini検証版）</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
  <style>
    :root {
      color-scheme: light dark;
      --bg: #0f1419;
      --panel: #161d26;
      --panel-2: #1d2633;
      --border: #2c384a;
      --text: #e8edf3;
      --muted: #93a1b5;
      --accent: #f59e0b;
      --setting: #ef4444;
      --mention: #38bdf8;
      --fictional: #a78bfa;
      --radius: 10px;
    }
    * { box-sizing: border-box; }
    body {
      margin: 0;
      font-family: "Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans JP", system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      height: 100dvh;
      display: grid;
      grid-template-columns: 350px 1fr;
      overflow: hidden;
    }
    aside {
      background: var(--panel);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      overflow-y: auto;
      padding: 16px;
      gap: 14px;
    }
    header h1 {
      font-size: 1.08rem;
      margin: 0 0 4px;
      letter-spacing: 0.02em;
    }
    header p {
      margin: 0;
      font-size: 0.78rem;
      color: var(--muted);
      line-height: 1.45;
    }
    .card {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 12px;
    }
    .card h2 {
      margin: 0 0 8px;
      font-size: 0.8rem;
      color: var(--muted);
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }
    .btn-row {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
    }
    button.pill {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--text);
      border-radius: 999px;
      padding: 5px 10px;
      font-size: 0.78rem;
      cursor: pointer;
      transition: background 0.15s, border-color 0.15s;
    }
    button.pill:hover { border-color: var(--accent); }
    button.pill.active {
      background: var(--accent);
      color: #111827;
      border-color: var(--accent);
      font-weight: 700;
    }
    select {
      width: 100%;
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 7px 9px;
      font-size: 0.82rem;
    }
    label.field-label {
      display: block;
      font-size: 0.75rem;
      color: var(--muted);
      margin: 8px 0 4px;
    }
    label.field-label:first-of-type { margin-top: 0; }
    .stats-grid {
      display: grid;
      grid-template-columns: repeat(3, 1fr);
      gap: 8px;
      text-align: center;
    }
    .stat-box {
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
      padding: 8px 4px;
    }
    .stat-num { font-size: 1.15rem; font-weight: 700; }
    .stat-lbl { font-size: 0.68rem; color: var(--muted); }
    .legend {
      display: flex;
      gap: 12px;
      font-size: 0.76rem;
      align-items: center;
      flex-wrap: wrap;
    }
    .dot {
      display: inline-block;
      width: 10px;
      height: 10px;
      border-radius: 50%;
      margin-right: 4px;
      vertical-align: middle;
    }
    .rank-list {
      list-style: none;
      margin: 0;
      padding: 0;
      max-height: 220px;
      overflow-y: auto;
      display: flex;
      flex-direction: column;
      gap: 5px;
    }
    .rank-item {
      display: flex;
      justify-content: space-between;
      align-items: center;
      padding: 6px 8px;
      border-radius: 7px;
      background: var(--panel);
      border: 1px solid transparent;
      cursor: pointer;
      font-size: 0.8rem;
    }
    .rank-item:hover { border-color: var(--accent); }
    .rank-meta { font-size: 0.7rem; color: var(--muted); }
    .badge {
      font-size: 0.68rem;
      padding: 2px 6px;
      border-radius: 999px;
      font-weight: 600;
    }
    .badge-setting { background: rgba(239, 68, 68, 0.2); color: #fca5a5; }
    .badge-mention { background: rgba(56, 189, 248, 0.2); color: #7dd3fc; }
    .badge-fictional { background: rgba(167, 139, 250, 0.2); color: #ddd6fe; }
    #map { width: 100%; height: 100%; }
    .leaflet-popup-content-wrapper {
      background: #161d26;
      color: #e8edf3;
      border: 1px solid #2c384a;
      border-radius: 10px;
    }
    .leaflet-popup-tip { background: #161d26; }
    .popup-box { max-width: 310px; font-size: 0.8rem; line-height: 1.5; }
    .popup-title { font-size: 0.96rem; font-weight: 700; margin-bottom: 4px; }
    .popup-sub { color: #93a1b5; font-size: 0.72rem; margin-bottom: 8px; }
    .quote-list { max-height: 210px; overflow-y: auto; display: flex; flex-direction: column; gap: 6px; }
    .quote-item {
      background: #0f1419;
      border-left: 3px solid var(--accent);
      padding: 6px 8px;
      border-radius: 4px;
      font-size: 0.74rem;
    }
    .quote-item.is-setting { border-left-color: var(--setting); }
    .quote-item.is-mention { border-left-color: var(--mention); }
    .quote-head { font-weight: 700; margin-bottom: 2px; display: flex; justify-content: space-between; gap: 6px; }
    .hl { background: rgba(245, 158, 11, 0.3); color: #fde68a; padding: 0 2px; border-radius: 2px; }
    @media (max-width: 820px) {
      body { grid-template-columns: 1fr; grid-template-rows: 46dvh 54dvh; }
      aside { border-right: none; border-bottom: 1px solid var(--border); }
    }
  </style>
</head>
<body>
  <aside aria-label="文学地図コントロールパネル">
    <header>
      <h1>青空文庫 文学地図（20作品検証版）</h1>
      <p>GiNZA + 歴史Gazetteer + Gemini 3.5 Flash-Lite による世界・日本・東京の空間プロット</p>
    </header>

    <section class="card">
      <h2>ビュー切替</h2>
      <div class="btn-row" role="group" aria-label="地図エリア切替">
        <button type="button" class="pill active" data-view="world">世界全体</button>
        <button type="button" class="pill" data-view="japan">日本全国</button>
        <button type="button" class="pill" data-view="tokyo">東京詳細</button>
        <button type="button" class="pill" data-view="osaka">関西</button>
      </div>
    </section>

    <section class="card">
      <h2>フィルタ</h2>
      <label class="field-label" for="eraFilter">時代区分</label>
      <div class="btn-row" id="eraButtons" role="group" aria-label="時代フィルタ"></div>

      <label class="field-label" for="authorSelect">作家</label>
      <select id="authorSelect"><option value="ALL">すべての作家（20作品）</option></select>

      <label class="field-label" for="workSelect">作品</label>
      <select id="workSelect"><option value="ALL">すべての作品</option></select>

      <label class="field-label">言及タイプ（舞台 vs 言及）</label>
      <div class="btn-row" id="tagButtons" role="group" aria-label="言及タイプフィルタ">
        <button type="button" class="pill active" data-tag="ALL">すべて</button>
        <button type="button" class="pill" data-tag="setting">舞台 (setting)</button>
        <button type="button" class="pill" data-tag="mention">言及 (mention)</button>
      </div>

      <label class="field-label">空間粒度（L1国 〜 L4町丁・自然）</label>
      <div class="btn-row" id="levelButtons" role="group" aria-label="粒度フィルタ">
        <button type="button" class="pill active" data-level="ALL">全粒度</button>
        <button type="button" class="pill" data-level="L1">L1 国</button>
        <button type="button" class="pill" data-level="L2">L2 県/旧国</button>
        <button type="button" class="pill" data-level="L3">L3 都市/区</button>
        <button type="button" class="pill" data-level="L4">L4 町/川/名所</button>
      </div>
    </section>

    <section class="card">
      <div class="stats-grid">
        <div class="stat-box"><div class="stat-num" id="statMentions">0</div><div class="stat-lbl">該当出現数</div></div>
        <div class="stat-box"><div class="stat-num" id="statPlaces">0</div><div class="stat-lbl">ユニーク地点</div></div>
        <div class="stat-box"><div class="stat-num" id="statSettingPct">0%</div><div class="stat-lbl">舞台比率</div></div>
      </div>
      <div class="legend" style="margin-top: 10px;">
        <span><i class="dot" style="background: var(--setting);"></i>舞台中心</span>
        <span><i class="dot" style="background: var(--mention);"></i>言及中心</span>
        <span><i class="dot" style="background: var(--accent);"></i>混在</span>
      </div>
    </section>

    <section class="card">
      <h2>上位プロット地名（クリックで移動）</h2>
      <ul class="rank-list" id="rankList"></ul>
    </section>

    <section class="card">
      <h2>架空地名・幻想空間（座標外）</h2>
      <ul class="rank-list" id="fictionalList"></ul>
    </section>
  </aside>

  <main id="map" aria-label="インタラクティブ文学地図"></main>

  <script>
    const DATA = __DATA_JSON__;

    const VIEWS = {
      world: { center: [28, 125], zoom: 2 },
      japan: { center: [36.2, 137.8], zoom: 5 },
      tokyo: { center: [35.695, 139.755], zoom: 12 },
      osaka: { center: [34.685, 135.505], zoom: 12 },
    };

    const state = {
      era: "ALL",
      author: "ALL",
      work: "ALL",
      tag: "ALL",
      level: "ALL",
    };

    const map = L.map("map", { zoomControl: true, worldCopyJump: true }).setView(VIEWS.world.center, VIEWS.world.zoom);

    // API-key-free basemaps (works directly from local file:// HTML)
    const esriDark = L.layerGroup([
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
        attribution: "Tiles &copy; Esri &mdash; Esri, DeLorme, NAVTEQ",
        maxZoom: 16,
      }),
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}", {
        maxZoom: 16,
        opacity: 0.85,
      }),
    ]);

    const gsiPale = L.tileLayer("https://cyberjapandata.gsi.go.jp/xyz/pale/{z}/{x}/{y}.png", {
      attribution: '<a href="https://maps.gsi.go.jp/development/ichiran.html" target="_blank">国土地理院</a>',
      maxZoom: 18,
    });

    const esriLight = L.layerGroup([
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", {
        attribution: "Tiles &copy; Esri",
        maxZoom: 16,
      }),
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}", {
        maxZoom: 16,
        opacity: 0.9,
      }),
    ]);

    const osmStd = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors',
      maxZoom: 19,
    });

    esriDark.addTo(map);
    L.control.layers(
      {
        "ダーク世界地図 (Esri Dark)": esriDark,
        "地理院 淡色地図 (日本詳細)": gsiPale,
        "ライト白地図 (Esri Light)": esriLight,
        "OpenStreetMap": osmStd,
      },
      null,
      { position: "topright", collapsed: false }
    ).addTo(map);

    const markerLayer = L.layerGroup().addTo(map);

    function esc(str) {
      return String(str ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }

    function highlightSurface(ctx, surf) {
      const safeCtx = esc(ctx);
      const safeSurf = esc(surf);
      if (!safeSurf) return safeCtx;
      return safeCtx.split(safeSurf).join(`<span class="hl">${safeSurf}</span>`);
    }

    // Build Era Buttons
    const eraWrap = document.getElementById("eraButtons");
    ["ALL", ...DATA.eras].forEach((era) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "pill" + (era === "ALL" ? " active" : "");
      btn.textContent = era === "ALL" ? "全時代" : era;
      btn.dataset.era = era;
      btn.addEventListener("click", () => {
        state.era = era;
        eraWrap.querySelectorAll("button").forEach((b) => b.classList.toggle("active", b.dataset.era === era));
        render();
      });
      eraWrap.appendChild(btn);
    });

    // Build Author & Work Selects
    const authorSel = document.getElementById("authorSelect");
    DATA.authors.forEach((a) => {
      const opt = document.createElement("option");
      opt.value = a;
      opt.textContent = a;
      authorSel.appendChild(opt);
    });
    const workSel = document.getElementById("workSelect");
    DATA.works.forEach((w) => {
      const opt = document.createElement("option");
      opt.value = w.title;
      opt.textContent = `${w.title}（${w.author} / ${w.era}）`;
      workSel.appendChild(opt);
    });

    authorSel.addEventListener("change", () => {
      state.author = authorSel.value;
      render();
    });
    workSel.addEventListener("change", () => {
      state.work = workSel.value;
      render();
    });

    // View buttons
    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-view]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const v = VIEWS[btn.dataset.view];
        map.flyTo(v.center, v.zoom, { duration: 0.7 });
      });
    });

    // Tag buttons
    document.querySelectorAll("#tagButtons button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tag = btn.dataset.tag;
        document.querySelectorAll("#tagButtons button").forEach((b) => b.classList.toggle("active", b === btn));
        render();
      });
    });

    // Level buttons
    document.querySelectorAll("#levelButtons button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.level = btn.dataset.level;
        document.querySelectorAll("#levelButtons button").forEach((b) => b.classList.toggle("active", b === btn));
        render();
      });
    });

    function render() {
      markerLayer.clearLayers();
      const filtered = DATA.mentions.filter((m) => {
        if (state.era !== "ALL" && m.e !== state.era) return false;
        if (state.author !== "ALL" && m.a !== state.author) return false;
        if (state.work !== "ALL" && m.w !== state.work) return false;
        if (state.tag !== "ALL" && m.tag !== state.tag) return false;
        if (state.level !== "ALL" && m.lv !== state.level) return false;
        return true;
      });

      // Group by coordinate cluster + canonical name
      const groups = new Map();
      let settingTotal = 0;
      for (const m of filtered) {
        if (m.tag === "setting") settingTotal++;
        const key = `${m.c}|${m.lat.toFixed(2)}|${m.lon.toFixed(2)}`;
        if (!groups.has(key)) {
          groups.set(key, {
            canonical: m.c,
            country: m.cc,
            level: m.lv,
            lat: m.lat,
            lon: m.lon,
            items: [],
            settingCount: 0,
            mentionCount: 0,
            works: new Set(),
            authors: new Set(),
          });
        }
        const g = groups.get(key);
        g.items.push(m);
        if (m.tag === "setting") g.settingCount++;
        else g.mentionCount++;
        g.works.add(m.w);
        g.authors.add(m.a);
      }

      const sorted = Array.from(groups.values()).sort((a, b) => b.items.length - a.items.length);

      document.getElementById("statMentions").textContent = filtered.length.toLocaleString();
      document.getElementById("statPlaces").textContent = sorted.length.toLocaleString();
      document.getElementById("statSettingPct").textContent =
        filtered.length ? `${Math.round((settingTotal / filtered.length) * 100)}%` : "0%";

      const markersByKey = new Map();

      sorted.forEach((g) => {
        const count = g.items.length;
        const ratio = g.settingCount / count;
        const color = ratio >= 0.6 ? "#ef4444" : ratio <= 0.25 ? "#38bdf8" : "#f59e0b";
        const radius = Math.min(26, 5 + Math.sqrt(count) * 2.7);

        const quotesHtml = g.items.slice(0, 6).map((m) => {
          const cls = m.tag === "setting" ? "is-setting" : "is-mention";
          const tagBadge = m.tag === "setting"
            ? `<span class="badge badge-setting">舞台</span>`
            : `<span class="badge badge-mention">言及</span>`;
          const rubyTxt = m.rb ? `《${esc(m.rb)}》` : "";
          return `<div class="quote-item ${cls}">
            <div class="quote-head"><span>${esc(m.w)}（${esc(m.a)}・${esc(m.e)}）</span>${tagBadge}</div>
            <div>${highlightSurface(m.ctx, m.s)} <span style="color:#93a1b5">${rubyTxt}</span></div>
          </div>`;
        }).join("");

        const popupHtml = `<div class="popup-box">
          <div class="popup-title">${esc(g.canonical)}</div>
          <div class="popup-sub">${esc(g.country)} / 粒度 ${esc(g.level)} / 出現 ${count}回（舞台 ${g.settingCount}・言及 ${g.mentionCount}）/ ${g.works.size}作品</div>
          <div class="quote-list">${quotesHtml}</div>
        </div>`;

        const circle = L.circleMarker([g.lat, g.lon], {
          radius,
          color,
          fillColor: color,
          fillOpacity: 0.48,
          weight: 1.5,
        }).bindPopup(popupHtml, { maxWidth: 340 });

        circle.addTo(markerLayer);
        markersByKey.set(`${g.canonical}|${g.lat}|${g.lon}`, circle);
      });

      // Render Top Ranking List
      const rankEl = document.getElementById("rankList");
      rankEl.innerHTML = "";
      sorted.slice(0, 25).forEach((g) => {
        const li = document.createElement("li");
        li.className = "rank-item";
        li.innerHTML = `
          <div>
            <div>${esc(g.canonical)}</div>
            <div class="rank-meta">${esc(g.country)}・${esc(g.level)}・${g.works.size}作品</div>
          </div>
          <div style="text-align:right">
            <strong>${g.items.length}</strong>
            <div class="rank-meta">舞台${g.settingCount}/言及${g.mentionCount}</div>
          </div>
        `;
        li.addEventListener("click", () => {
          const z = g.level === "L4" ? 13 : g.level === "L3" ? 9 : 5;
          map.flyTo([g.lat, g.lon], Math.max(map.getZoom(), z), { duration: 0.6 });
          const m = markersByKey.get(`${g.canonical}|${g.lat}|${g.lon}`);
          if (m) m.openPopup();
        });
        rankEl.appendChild(li);
      });

      // Render Fictional Places
      const fictEl = document.getElementById("fictionalList");
      fictEl.innerHTML = "";
      DATA.fictional.filter((f) => {
        if (state.era !== "ALL" && f.era !== state.era) return false;
        if (state.author !== "ALL" && f.author !== state.author) return false;
        if (state.work !== "ALL" && f.title !== state.work) return false;
        return true;
      }).forEach((f) => {
        const li = document.createElement("li");
        li.className = "rank-item";
        li.style.cursor = "default";
        li.innerHTML = `
          <div>
            <div><span class="badge badge-fictional">架空</span> ${esc(f.surface)}</div>
            <div class="rank-meta">${esc(f.title)}（${esc(f.author)}）— ${esc(f.reason)}</div>
          </div>
        `;
        fictEl.appendChild(li);
      });
    }

    render();
  </script>
</body>
</html>
"""


def main() -> None:
    data = build_map_data()
    html_out = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(data, ensure_ascii=False))
    OUT_HTML.write_text(html_out, encoding="utf-8")
    print(f"Built interactive map prototype -> {OUT_HTML} ({OUT_HTML.stat().st_size:,} bytes)")
    print(f"Plottable mentions: {len(data['mentions']):,} | Fictional entries: {len(data['fictional']):,}")


if __name__ == "__main__":
    main()
