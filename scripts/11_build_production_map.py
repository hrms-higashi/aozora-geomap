"""Build the production interactive Aozora literary map HTML:
- Classic 5 historical era categories (明治前期 / 明治後期 / 大正 / 昭和戦前 / 昭和戦後)
- 1-year-step Western calendar slider (1885–1965) with selectable rolling window (5y / 10y / 15y / 20y) to smooth sparse years like 1870s
- Afterglow / Trail animation mode showing fading remnants of recently active literary places as years advance
- Single-author filtering seamlessly combinable with era/year/tag/level filters
- 100% filter-synchronized sample quotes inside popups (strictly reflects era, year window, author, setting/primary/mention)
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

import pandas as pd

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
OUT_DIR = GEOMAP_DIR / "data/output"
MAP_HTML = GEOMAP_DIR / "reports/aozora_literary_map.html"
DOCS_HTML = GEOMAP_DIR / "docs/index.html"
MAP_HTML.parent.mkdir(parents=True, exist_ok=True)
DOCS_HTML.parent.mkdir(parents=True, exist_ok=True)

ERAS = ["明治前期", "明治後期", "大正", "昭和戦前", "昭和戦後"]
ERA_IDX_MAP = {e: i for i, e in enumerate(ERAS)}


def build_payload() -> dict[str, Any]:
    df_m = pd.read_parquet(OUT_DIR / "mentions_all.parquet")
    df_w = pd.read_parquet(OUT_DIR / "works_geo_summary.parquet")
    df_era = pd.read_parquet(OUT_DIR / "agg_era_place.parquet")
    df_fict = pd.read_parquet(OUT_DIR / "fictional_places.parquet")

    # Map rare "明治以前" (1 work, 0 mentions) safely into 明治前期 for era indexing
    df_w["era_idx"] = df_w["era"].map(ERA_IDX_MAP).fillna(0).astype(int)
    df_m["era_idx"] = df_m["era"].map(ERA_IDX_MAP).fillna(0).astype(int)
    df_w["work_year"] = df_w["work_year"].astype(int)
    df_m["work_year"] = df_m["work_year"].astype(int)

    # 1. Places master (all unique canonical places with >=2 mentions or primary setting)
    place_tot = (
        df_m.groupby("canonical", as_index=False)
        .agg(
            country=("country", lambda s: s.mode().iloc[0] if len(s) else ""),
            level=("level", lambda s: s.mode().iloc[0] if len(s) else "L3"),
            total=("work_id", "size"),
            primary_n=("is_primary_setting", "sum"),
            lat=("lat", "median"),
            lon=("lon", "median"),
        )
        .sort_values("total", ascending=False)
    )
    keep_places = place_tot[(place_tot["total"] >= 2) | (place_tot["primary_n"] >= 1)].reset_index(drop=True)
    keep_set = set(keep_places["canonical"])
    pid_map = {r.canonical: i for i, r in enumerate(keep_places.itertuples(index=False))}

    places = [
        [r.canonical, r.country, r.level, round(float(r.lat), 4), round(float(r.lon), 4)]
        for r in keep_places.itertuples(index=False)
    ]

    # 2. Authors master
    auth_df = (
        df_w.groupby("author_name", as_index=False)
        .agg(
            works=("work_id", "count"),
            chars=("char_count", "sum"),
            mentions=("real_mentions", "sum"),
            foreign=("foreign_mentions", "sum"),
            min_y=("work_year", "min"),
            max_y=("work_year", "max"),
        )
        .sort_values("mentions", ascending=False)
        .reset_index(drop=True)
    )
    aid_map = {r.author_name: i for i, r in enumerate(auth_df.itertuples(index=False))}
    authors = [
        [
            r.author_name,
            int(r.works),
            int(r.chars),
            int(r.mentions),
            round(r.foreign / max(r.mentions, 1) * 100, 1),
            int(r.min_y),
            int(r.max_y),
        ]
        for r in auth_df.itertuples(index=False)
    ]

    # 3. Era metadata & per-year char/work totals for exact rolling-window normalization
    era_meta = []
    for i, e in enumerate(ERAS):
        sw = df_w[df_w["era_idx"] == i]
        sm = df_m[df_m["era_idx"] == i]
        era_meta.append(
            {
                "era": e,
                "works": int(len(sw)),
                "authors": int(sw["author_name"].nunique()),
                "chars": int(sw["char_count"].sum()),
                "mentions": int(len(sm)),
            }
        )

    # Exact char count & work count per year (for 1-year rolling window per_100k!)
    year_stats: dict[str, list[int]] = {}  # year_str -> [works, chars]
    for yr, grp_w in df_w.groupby("work_year"):
        year_stats[str(int(yr))] = [int(len(grp_w)), int(grp_w["char_count"].sum())]

    # Per (aid, era_idx) char count
    ae_chars: dict[str, int] = {}
    for (aname, eidx), grp_w in df_w.groupby(["author_name", "era_idx"]):
        if aname in aid_map:
            ae_chars[f"{aid_map[aname]}_{int(eidx)}"] = int(grp_w["char_count"].sum())

    # Per (aid, year) char count (compact list per author for rolling window normalization)
    ay_chars: dict[str, list[list[int]]] = defaultdict(list)
    for (aname, yr), grp_w in df_w.groupby(["author_name", "work_year"]):
        if aname in aid_map:
            ay_chars[str(aid_map[aname])].append([int(yr), int(grp_w["char_count"].sum())])

    # 4. Exact 1-year resolution cross-tab records:
    # [pid, year, era_idx, aid, cnt, set_cnt, pri_cnt, men_cnt, nw]
    sub_m = df_m[df_m["canonical"].isin(keep_set)].copy()
    sub_m["pid"] = sub_m["canonical"].map(pid_map)
    sub_m["aid"] = sub_m["author_name"].map(aid_map)
    sub_m["is_set"] = (sub_m["mention_tag"] == "setting").astype(int)
    sub_m["is_pri"] = sub_m["is_primary_setting"].astype(int)
    sub_m["is_men"] = (sub_m["mention_tag"] == "mention").astype(int)

    grp = sub_m.groupby(["pid", "work_year", "era_idx", "aid"], as_index=False).agg(
        cnt=("work_id", "size"),
        set_cnt=("is_set", "sum"),
        pri_cnt=("is_pri", "sum"),
        men_cnt=("is_men", "sum"),
        nw=("work_id", "nunique"),
    )
    records = [
        [
            int(r.pid),
            int(r.work_year),
            int(r.era_idx),
            int(r.aid),
            int(r.cnt),
            int(r.set_cnt),
            int(r.pri_cnt),
            int(r.men_cnt),
            int(r.nw),
        ]
        for r in grp.itertuples(index=False)
    ]

    # 5. Era Log-Odds z-scores (classic 5 historical eras)
    era_log_odds: dict[str, dict[int, float]] = {str(i): {} for i in range(len(ERAS))}
    for r in df_era.itertuples(index=False):
        if r.era in ERA_IDX_MAP and r.canonical in pid_map and pd.notna(getattr(r, "log_odds_z", None)):
            z = round(float(r.log_odds_z), 2)
            if z > 0.5:
                era_log_odds[str(ERA_IDX_MAP[r.era])][pid_map[r.canonical]] = z

    # 6. Filter-synchronized quotes at 1-year resolution!
    # Deduplicate to 1 best quote per (pid, work_year, aid, tag_flag) so EVERY filter
    # (era, 1-year rolling window, single author, setting/primary/mention) matches exact quotes!
    sub_m["tag_flag"] = (sub_m["is_set"] + sub_m["is_pri"]).clip(upper=2)
    sub_m["_ctx_len"] = sub_m["context"].astype(str).str.len()
    q_df = (
        sub_m.sort_values(["tag_flag", "_ctx_len"], ascending=[False, False])
        .drop_duplicates(subset=["pid", "work_year", "aid", "tag_flag"], keep="first")
    )

    unique_titles = sorted(q_df["title"].unique())
    tid_map = {t: i for i, t in enumerate(unique_titles)}

    # quotes_by_pid[pid] = [[year, era_idx, aid, tag_flag, tid, surface, ruby, ctx], ...]
    quotes_by_pid: dict[str, list[list[Any]]] = defaultdict(list)
    for r in q_df.itertuples(index=False):
        ctx_clean = str(r.context).strip()
        s = str(r.surface)
        pos = ctx_clean.find(s)
        if pos != -1 and len(ctx_clean) > 90:
            lo = max(0, pos - 38)
            hi = min(len(ctx_clean), pos + len(s) + 42)
            ctx_clean = ("…" if lo > 0 else "") + ctx_clean[lo:hi] + ("…" if hi < len(ctx_clean) else "")
        elif len(ctx_clean) > 90:
            ctx_clean = ctx_clean[:90] + "…"
        quotes_by_pid[str(int(r.pid))].append(
            [
                int(r.work_year),
                int(r.era_idx),
                int(r.aid),
                int(r.tag_flag),
                tid_map[r.title],
                s,
                str(r.ruby or ""),
                ctx_clean,
            ]
        )

    # 7. Fictional places with exact year, era_idx, aid
    fict_list = []
    if len(df_fict) > 0:
        df_fict["era_idx"] = df_fict["era"].map(ERA_IDX_MAP).fillna(0).astype(int)
        fg = (
            df_fict.groupby(["surface", "work_year", "era_idx", "author_name"], as_index=False)
            .agg(cnt=("work_id", "size"), title=("title", "first"))
            .sort_values("cnt", ascending=False)
            .head(300)
        )
        for r in fg.itertuples(index=False):
            if r.author_name not in aid_map:
                continue
            fict_list.append(
                [r.surface, int(r.work_year), int(r.era_idx), aid_map[r.author_name], int(r.cnt), r.title]
            )

    return {
        "meta": {
            "total_works": int(len(df_w)),
            "total_authors": int(len(authors)),
            "total_chars": int(df_w["char_count"].sum()),
            "total_mentions": int(len(df_m)),
            "total_places_all": int(df_m["canonical"].nunique()),
            "total_places_plotted": len(places),
            "setting_pct": round(float((df_m["mention_tag"] == "setting").mean() * 100), 1),
            "min_year": int(df_w["work_year"].min()),
            "max_year": int(df_w["work_year"].max()),
        },
        "eras": ERAS,
        "era_meta": era_meta,
        "year_stats": year_stats,
        "ae_chars": ae_chars,
        "ay_chars": dict(ay_chars),
        "places": places,
        "authors": authors,
        "titles": unique_titles,
        "records": records,
        "era_log_odds": era_log_odds,
        "quotes": dict(quotes_by_pid),
        "fictional": fict_list,
    }


HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="ja">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <meta name="author" content="Yotaro_Higashi" />
  <meta name="description" content="青空文庫4,412作品（229作家・約1.05億文字）から地名を抽出し、時代・西暦・作家ごとに世界地図へプロットしたインタラクティブ文学地図。Created by Yotaro_Higashi." />
  <title>青空文庫 文学地図（全4,412作品・時代区分×西暦1年刻み）| Yotaro_Higashi</title>
  <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="" />
  <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
  <style>
    :root {
      color-scheme: dark;
      --bg: #0b1016;
      --panel: #131a23;
      --panel-2: #1a2330;
      --border: #2a3647;
      --text: #ebf0f5;
      --muted: #8f9eb3;
      --accent: #f59e0b;
      --setting: #ef4444;
      --mention: #38bdf8;
      --fictional: #c084fc;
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
      grid-template-columns: 390px 1fr;
      overflow: hidden;
    }
    aside {
      background: var(--panel);
      border-right: 1px solid var(--border);
      display: flex;
      flex-direction: column;
      overflow-y: auto;
      padding: 14px;
      gap: 11px;
    }
    header h1 { font-size: 1.05rem; margin: 0 0 3px; }
    header p { margin: 0; font-size: 0.74rem; color: var(--muted); line-height: 1.4; }
    .card {
      background: var(--panel-2);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 11px;
    }
    .card h2 {
      margin: 0 0 8px;
      font-size: 0.75rem;
      color: var(--muted);
      letter-spacing: 0.04em;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }
    .btn-row { display: flex; flex-wrap: wrap; gap: 5px; }
    button.pill {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--text);
      border-radius: 999px;
      padding: 4px 9px;
      font-size: 0.74rem;
      cursor: pointer;
    }
    button.pill:hover { border-color: var(--accent); }
    button.pill.active { background: var(--accent); color: #111827; border-color: var(--accent); font-weight: 700; }
    .sub-tabs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; }
    .tab-btn {
      appearance: none;
      border: 1px solid var(--border);
      background: var(--panel);
      color: var(--muted);
      padding: 6px 4px;
      border-radius: 8px;
      font-size: 0.75rem;
      font-weight: 600;
      cursor: pointer;
    }
    .tab-btn.active { background: var(--accent); color: #111827; border-color: var(--accent); }
    select, input[type="search"] {
      width: 100%;
      background: var(--panel);
      color: var(--text);
      border: 1px solid var(--border);
      border-radius: 7px;
      padding: 6px 8px;
      font-size: 0.79rem;
    }
    select:focus-visible, input[type="search"]:focus-visible, button:focus-visible {
      outline: 2px solid var(--accent);
      outline-offset: 1px;
    }
    .visually-hidden {
      position: absolute;
      clip-path: inset(50%);
      overflow: hidden;
      width: 1px;
      height: 1px;
      margin: -1px;
      padding: 0;
      border: 0;
      white-space: nowrap;
    }
    .author-search-wrap { position: relative; margin-bottom: 6px; }
    .author-results {
      list-style: none;
      margin: 4px 0 0;
      padding: 4px;
      max-height: 190px;
      overflow-y: auto;
      background: var(--panel);
      border: 1px solid rgba(245, 158, 11, 0.55);
      border-radius: 7px;
      display: flex;
      flex-direction: column;
      gap: 3px;
    }
    .author-result-btn {
      width: 100%;
      text-align: left;
      appearance: none;
      background: transparent;
      color: var(--text);
      border: 1px solid transparent;
      border-radius: 6px;
      padding: 5px 7px;
      font-size: 0.76rem;
      cursor: pointer;
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }
    .author-result-btn:hover, .author-result-btn.is-active {
      background: var(--panel-2);
      border-color: var(--accent);
    }
    .author-result-meta { font-size: 0.67rem; color: var(--muted); white-space: nowrap; }
    label.fl { display: block; font-size: 0.72rem; color: var(--muted); margin: 8px 0 4px; }
    label.fl:first-of-type { margin-top: 0; }
    .year-box {
      margin-top: 9px;
      padding: 9px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 8px;
    }
    .year-box.active-mode { border-color: rgba(245,158,11,0.65); }
    .year-head {
      display: flex;
      justify-content: space-between;
      align-items: baseline;
      margin-bottom: 5px;
      gap: 6px;
    }
    .year-now { font-size: 1.02rem; font-weight: 700; color: var(--accent); }
    .year-sub { font-size: 0.7rem; color: var(--muted); }
    .slider-wrap { display: flex; align-items: center; gap: 8px; }
    input[type="range"] { flex: 1; accent-color: var(--accent); cursor: pointer; }
    .slider-ticks {
      display: flex;
      justify-content: space-between;
      font-size: 0.62rem;
      color: var(--muted);
      margin-top: 2px;
    }
    .win-row {
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 6px;
      margin-top: 8px;
      padding-top: 7px;
      border-top: 1px solid var(--border);
      font-size: 0.71rem;
      color: var(--muted);
    }
    .trail-toggle { display: inline-flex; align-items: center; gap: 4px; cursor: pointer; color: var(--text); font-size: 0.73rem; }
    .trail-toggle input { accent-color: var(--trail); cursor: pointer; }
    .author-info {
      margin-top: 7px;
      padding: 7px 9px;
      background: var(--panel);
      border: 1px solid var(--border);
      border-radius: 7px;
      font-size: 0.73rem;
      color: var(--muted);
      display: flex;
      justify-content: space-between;
      align-items: center;
      gap: 6px;
    }
    .author-info strong { color: var(--text); }
    .stats-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 6px; text-align: center; }
    .stat-box { background: var(--panel); border: 1px solid var(--border); border-radius: 7px; padding: 7px 4px; }
    .stat-num { font-size: 1.02rem; font-weight: 700; }
    .stat-lbl { font-size: 0.65rem; color: var(--muted); }
    .legend { display: flex; gap: 10px; font-size: 0.72rem; flex-wrap: wrap; margin-top: 8px; }
    .dot { display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }
    .rank-list {
      list-style: none; margin: 0; padding: 0;
      max-height: 230px; overflow-y: auto;
      display: flex; flex-direction: column; gap: 4px;
    }
    .rank-item {
      display: flex; justify-content: space-between; align-items: center;
      padding: 6px 8px; border-radius: 7px; background: var(--panel);
      border: 1px solid transparent; cursor: pointer; font-size: 0.78rem;
    }
    .rank-item:hover { border-color: var(--accent); }
    .rank-meta { font-size: 0.68rem; color: var(--muted); }
    .badge { font-size: 0.64rem; padding: 1px 6px; border-radius: 999px; font-weight: 600; white-space: nowrap; }
    .b-pri { background: rgba(239,68,68,0.32); color: #fecaca; border: 1px solid rgba(239,68,68,0.5); }
    .b-set { background: rgba(239,68,68,0.2); color: #fca5a5; }
    .b-men { background: rgba(56,189,248,0.2); color: #7dd3fc; }
    .b-fic { background: rgba(192,132,252,0.22); color: #e9d5ff; }
    #map { width: 100%; height: 100%; position: relative; }
    .year-watermark {
      position: absolute;
      bottom: 22px;
      left: 20px;
      z-index: 500;
      pointer-events: none;
      background: rgba(11, 16, 22, 0.76);
      backdrop-filter: blur(6px);
      border: 1px solid rgba(245, 158, 11, 0.45);
      border-radius: 10px;
      padding: 8px 14px;
      display: flex;
      flex-direction: column;
      gap: 2px;
    }
    .wm-year { font-size: 1.45rem; font-weight: 800; color: var(--accent); letter-spacing: 0.03em; line-height: 1.1; }
    .wm-sub { font-size: 0.72rem; color: var(--muted); }
    .leaflet-popup-content-wrapper { background: #131a23; color: #ebf0f5; border: 1px solid #2a3647; border-radius: 10px; }
    .leaflet-popup-tip { background: #131a23; }
    .leaflet-overlay-pane svg path.aozora-dot {
      transition: fill 320ms ease, stroke 320ms ease;
    }
    .popup-box { max-width: 345px; font-size: 0.77rem; line-height: 1.45; }
    .popup-title { font-size: 0.96rem; font-weight: 700; margin-bottom: 2px; }
    .popup-sub { color: var(--muted); font-size: 0.7rem; margin-bottom: 7px; }
    .filter-pill-note {
      display: inline-block;
      background: rgba(245,158,11,0.16);
      color: #fde68a;
      border: 1px solid rgba(245,158,11,0.35);
      border-radius: 6px;
      padding: 2px 7px;
      font-size: 0.68rem;
      margin-bottom: 6px;
    }
    .mini-chart {
      display: grid; grid-template-columns: repeat(5, 1fr); gap: 5px;
      align-items: end; height: 52px; padding: 5px 6px; margin-bottom: 8px;
      background: #0b1016; border-radius: 6px; border: 1px solid var(--border);
    }
    .mc-col { display: flex; flex-direction: column; align-items: center; justify-content: flex-end; height: 100%; gap: 2px; }
    .mc-bar { width: 100%; max-width: 28px; background: #475569; border-radius: 3px 3px 0 0; min-height: 2px; }
    .mc-bar.active-era { background: var(--accent); }
    .mc-lbl { font-size: 0.58rem; color: var(--muted); }
    .quote-list { max-height: 220px; overflow-y: auto; display: flex; flex-direction: column; gap: 5px; }
    .quote-item {
      background: #0b1016; border-left: 3px solid var(--mention);
      padding: 5px 7px; border-radius: 4px; font-size: 0.72rem;
    }
    .quote-item.is-setting { border-left-color: var(--setting); }
    .quote-head { font-weight: 700; margin-bottom: 2px; display: flex; justify-content: space-between; align-items: center; gap: 4px; }
    .hl { background: rgba(245,158,11,0.3); color: #fde68a; padding: 0 2px; border-radius: 2px; }
    .credit-footer {
      margin-top: auto;
      padding: 8px 4px 2px;
      font-size: 0.7rem;
      color: var(--muted);
      text-align: center;
      border-top: 1px solid var(--border);
      line-height: 1.5;
    }
    .credit-footer strong { color: var(--text); }
    .credit-footer a { color: var(--accent); text-decoration: none; }
    .credit-footer a:hover { text-decoration: underline; }
    .hidden { display: none !important; }
    @media (max-width: 860px) {
      body { grid-template-columns: 1fr; grid-template-rows: 48dvh 52dvh; }
      aside { border-right: none; border-bottom: 1px solid var(--border); }
    }
  </style>
</head>
<body>
  <aside aria-label="青空文庫 文学地図コントロール">
    <header>
      <h1>青空文庫 文学地図</h1>
      <p id="headerSubtitle"></p>
      <p style="margin-top:3px;font-size:0.72rem;">Created by <a href="https://note.com/yotaro_higashi" target="_blank" rel="noopener" style="color:var(--accent);text-decoration:none;font-weight:700;">Yotaro_Higashi</a></p>
    </header>

    <section class="card">
      <h2>エリア切替</h2>
      <div class="btn-row">
        <button type="button" class="pill active" data-view="japan">日本</button>
        <button type="button" class="pill" data-view="world">世界</button>
        <button type="button" class="pill" data-view="eastasia">東アジア</button>
        <button type="button" class="pill" data-view="europe">欧米</button>
        <button type="button" class="pill" data-view="tokyo">東京</button>
        <button type="button" class="pill" data-view="osaka">関西</button>
      </div>
    </section>

    <section class="card">
      <h2>
        <span>時代区分 / 西暦タイムライン</span>
        <button type="button" class="pill" id="playBtn">▶ 1年再生</button>
      </h2>
      <!-- Classic 5 Historical Eras -->
      <div class="btn-row" id="eraButtons" role="group" aria-label="時代区分フィルタ"></div>

      <!-- 1-year step Western calendar slider (1885–1965) with rolling window & afterglow trail -->
      <div class="year-box" id="yearBox">
        <div class="year-head">
          <span class="year-now" id="yearLabel">西暦スライダー（未選択）</span>
          <span class="year-sub" id="yearSub">動かすと1年刻み表示</span>
        </div>
        <div class="slider-wrap">
          <input type="range" id="yearSlider" min="1885" max="1965" step="1" value="1925" aria-label="西暦1年刻みスライダー" />
        </div>
        <div class="slider-ticks">
          <span>1885</span><span>1900</span><span>1915</span><span>1930</span><span>1945</span><span>1965</span>
        </div>
        <div class="win-row">
          <div class="btn-row" id="winButtons" aria-label="移動ウィンドウ幅">
            <span style="align-self:center;">窓幅:</span>
            <button type="button" class="pill" data-win="10">10年</button>
            <button type="button" class="pill active" data-win="15">15年</button>
            <button type="button" class="pill" data-win="20">20年</button>
          </div>
        </div>
      </div>
    </section>

    <section class="card">
      <h2>
        <span>作家フィルタ（単独）</span>
        <button type="button" class="pill hidden" id="clearAuthorBtn">解除</button>
      </h2>
      <search class="author-search-wrap">
        <label for="authorSearch" class="visually-hidden">作家名で検索</label>
        <input
          type="search"
          id="authorSearch"
          name="authorSearch"
          placeholder="作家名で検索（例: 漱石, 中島敦, 太宰）"
          autocomplete="off"
          autocorrect="off"
          autocapitalize="none"
          spellcheck="false"
          enterkeyhint="search"
          aria-controls="authorResults"
          aria-expanded="false"
        />
        <ul id="authorResults" class="author-results hidden" role="listbox" aria-label="作家検索候補"></ul>
      </search>
      <label for="authorSelect" class="visually-hidden">作家を一覧から選択</label>
      <select id="authorSelect" name="authorSelect"></select>
      <div class="btn-row" id="authorChips" style="margin-top:7px;"></div>
      <div class="author-info hidden" id="authorInfo" role="status" aria-live="polite"></div>
    </section>

    <section class="card">
      <h2>詳細フィルタ・指標</h2>
      <label class="fl" for="metricSelect">バブルサイズ・並び順の指標</label>
      <select id="metricSelect">
        <option value="per_100k">10万字あたり頻度（年代・作家規模補正）</option>
        <option value="count">出現回数</option>
        <option value="n_works">出現作品数</option>
        <option value="log_odds">時代特徴度（Log-Odds z値・時代選択時）</option>
      </select>

      <label class="fl">言及タイプ（地図とサンプル文の両方に反映）</label>
      <div class="btn-row" id="tagButtons">
        <button type="button" class="pill active" data-tag="ALL">すべて</button>
        <button type="button" class="pill" data-tag="setting">舞台 (setting)</button>
        <button type="button" class="pill" data-tag="primary">主要舞台のみ</button>
        <button type="button" class="pill" data-tag="mention">言及のみ</button>
      </div>

      <label class="fl">空間粒度</label>
      <div class="btn-row" id="levelButtons">
        <button type="button" class="pill active" data-level="ALL">全粒度</button>
        <button type="button" class="pill" data-level="L1">L1 国</button>
        <button type="button" class="pill" data-level="L2">L2 県/旧国</button>
        <button type="button" class="pill" data-level="L3">L3 都市/区</button>
        <button type="button" class="pill" data-level="L4">L4 町/川/名所</button>
      </div>
    </section>

    <section class="card">
      <div class="stats-grid">
        <div class="stat-box"><div class="stat-num" id="st1">-</div><div class="stat-lbl">表示地点</div></div>
        <div class="stat-box"><div class="stat-num" id="st2">-</div><div class="stat-lbl">該当出現数</div></div>
        <div class="stat-box"><div class="stat-num" id="st3">-</div><div class="stat-lbl">海外比率</div></div>
      </div>
      <div class="legend">
        <span><i class="dot" style="background:var(--setting)"></i>舞台中心</span>
        <span><i class="dot" style="background:var(--mention)"></i>言及中心</span>
        <span><i class="dot" style="background:var(--accent)"></i>混在</span>
      </div>
    </section>

    <section class="card">
      <div class="sub-tabs" style="margin-bottom:8px;">
        <button type="button" class="tab-btn active" data-list="rank">上位地名</button>
        <button type="button" class="tab-btn" data-list="distinct">時代特徴</button>
        <button type="button" class="tab-btn" data-list="fict">架空空間</button>
      </div>
      <search>
        <label for="searchBox" class="visually-hidden">地名で絞り込み</label>
        <input type="search" id="searchBox" name="placeSearch" placeholder="地名で絞り込み（例: 銀座, ベルリン, 桜木町）" autocomplete="off" autocorrect="off" autocapitalize="none" spellcheck="false" enterkeyhint="search" style="margin-bottom:8px;" />
      </search>
      <ul class="rank-list" id="sideList"></ul>
    </section>

    <footer class="credit-footer">
      Created by <a href="https://note.com/yotaro_higashi" target="_blank" rel="noopener"><strong>Yotaro_Higashi</strong></a> ·
      <a href="https://github.com/hrms-higashi/aozora-geomap" target="_blank" rel="noopener">GitHub</a>
      <p style="margin:6px 0 0;font-size:0.65rem;line-height:1.5;text-align:left;">
        本サイト／分析は <a href="https://www.aozora.gr.jp/" target="_blank" rel="noopener">青空文庫</a> の著作権消滅作品データを使用しています。<br />
        地名座標データの一部に「<a href="https://geoshape.ex.nii.ac.jp/city/" target="_blank" rel="noopener">歴史的行政区域データセットβ版</a>」（ROIS-DS人文学オープンデータ共同利用センター / CC BY 4.0）、GeoNames（CC BY 4.0）、および Wikidata（CC0）を使用しています。地図タイル：国土地理院 / OpenStreetMap contributors / Esri。
      </p>
    </footer>
  </aside>

  <main id="map" aria-label="青空文庫インタラクティブ文学地図">
    <div class="year-watermark hidden" id="yearWatermark">
      <div class="wm-year" id="wmYear">1925</div>
      <div class="wm-sub" id="wmSub">1911–1925（15年窓）</div>
    </div>
  </main>

  <script>
    const DATA = __DATA_JSON__;
    const SLIDER_MIN = 1885;
    const SLIDER_MAX = 1965;

    document.getElementById("headerSubtitle").textContent =
      `全${DATA.meta.total_works.toLocaleString()}作品（${DATA.meta.min_year}–${DATA.meta.max_year}年）・${DATA.meta.total_authors}作家・${DATA.meta.total_mentions.toLocaleString()}件の地名`;

    const VIEWS = {
      world: { center: [26, 120], zoom: 2 },
      japan: { center: [36.2, 137.8], zoom: 5 },
      eastasia: { center: [34.5, 125.0], zoom: 4 },
      europe: { center: [46.5, 6.0], zoom: 3 },
      tokyo: { center: [35.695, 139.755], zoom: 12 },
      osaka: { center: [34.685, 135.505], zoom: 12 },
    };

    const map = L.map("map", { zoomControl: true, worldCopyJump: true }).setView(VIEWS.japan.center, VIEWS.japan.zoom);

    const esriDark = L.layerGroup([
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Base/MapServer/tile/{z}/{y}/{x}", { attribution: "Tiles &copy; Esri", maxZoom: 16 }),
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Dark_Gray_Reference/MapServer/tile/{z}/{y}/{x}", { maxZoom: 16, opacity: 0.85 }),
    ]);
    const gsiPale = L.tileLayer("https://cyberjapandata.gsi.go.jp/xyz/pale/{z}/{x}/{y}.png", { attribution: '<a href="https://maps.gsi.go.jp/" target="_blank">国土地理院</a>', maxZoom: 18 });
    const esriLight = L.layerGroup([
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}", { attribution: "Tiles &copy; Esri", maxZoom: 16 }),
      L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}", { maxZoom: 16, opacity: 0.9 }),
    ]);
    const osmStd = L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", { attribution: "&copy; OpenStreetMap", maxZoom: 19 });

    esriDark.addTo(map);
    L.control.layers(
      { "ダーク世界地図 (Esri Dark)": esriDark, "地理院 淡色 (日本詳細)": gsiPale, "ライト白地図 (Esri Light)": esriLight, "OpenStreetMap": osmStd },
      null,
      { position: "topright", collapsed: false }
    ).addTo(map);

    const canvasRenderer = L.canvas({ padding: 0.5 });
    const markerLayer = L.layerGroup().addTo(map);

    // Persistent marker pool for smooth rAF radius/opacity morphing (fade-in, resize, fade-out)
    const activePool = new Map();
    let animFrameId = null;
    let animStartTs = 0;
    const ANIM_DURATION_MS = 320;

    function easeOutCubic(t) {
      return 1 - Math.pow(1 - t, 3);
    }

    let animTargets = [];

    function stepMarkerAnimation(ts) {
      const elapsed = ts - animStartTs;
      const rawT = Math.min(1, elapsed / ANIM_DURATION_MS);
      const t = easeOutCubic(rawT);

      for (let i = 0; i < animTargets.length; i++) {
        const [pid, item] = animTargets[i];
        const r = item.fromR + (item.toR - item.fromR) * t;
        const fo = item.fromFillOp + (item.toFillOp - item.fromFillOp) * t;
        const so = item.fromStrokeOp + (item.toStrokeOp - item.fromStrokeOp) * t;
        item.curR = r;
        item.curFillOp = fo;
        item.curStrokeOp = so;
        item.mk.setRadius(Math.max(0.1, r));
        item.mk.setStyle({ fillOpacity: Math.max(0, fo), opacity: Math.max(0, so) });
        if (rawT >= 1 && item.removing) {
          markerLayer.removeLayer(item.mk);
          activePool.delete(pid);
        }
      }

      if (rawT < 1) {
        animFrameId = requestAnimationFrame(stepMarkerAnimation);
      } else {
        animFrameId = null;
        animTargets = [];
      }
    }

    function kickAnimation() {
      if (animFrameId !== null) {
        cancelAnimationFrame(animFrameId);
        animFrameId = null;
      }
      const changed = [];
      for (const entry of activePool.entries()) {
        const item = entry[1];
        if (
          item.removing ||
          Math.abs(item.toR - item.fromR) > 0.05 ||
          Math.abs(item.toFillOp - item.fromFillOp) > 0.01 ||
          Math.abs(item.toStrokeOp - item.fromStrokeOp) > 0.01
        ) {
          changed.push(entry);
        }
      }
      if (!changed.length) return;
      // Instant Canvas update for huge bulk transitions (e.g. 全時代 5,000+ bubbles), smooth rAF morph otherwise
      if (changed.length > 1500) {
        for (let i = 0; i < changed.length; i++) {
          const [pid, item] = changed[i];
          if (item.removing) {
            markerLayer.removeLayer(item.mk);
            activePool.delete(pid);
          } else {
            item.curR = item.toR;
            item.curFillOp = item.toFillOp;
            item.curStrokeOp = item.toStrokeOp;
            item.mk.setRadius(Math.max(0.1, item.toR));
            item.mk.setStyle({ fillOpacity: item.toFillOp, opacity: item.toStrokeOp });
          }
        }
        return;
      }
      animTargets = changed;
      animStartTs = performance.now();
      animFrameId = requestAnimationFrame(stepMarkerAnimation);
    }

    const state = {
      timeMode: "era",   // "era" | "year"
      eraIdx: -1,        // -1 = 全時代, 0..4 = 明治前期..昭和戦後
      year: 1925,        // active slider end-year (1885..1965)
      windowYears: 15,   // 10 | 15 | 20
      authorIdx: -1,     // -1 = 全作家, 0..N = specific single author
      metric: "per_100k",
      tag: "ALL",        // ALL | setting | primary | mention
      level: "ALL",      // ALL | L1 | L2 | L3 | L4
      listTab: "rank",   // rank | distinct | fict
      query: "",
      playTimer: null,
    };

    function esc(s) {
      return String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
    }
    function hl(ctx, surf) {
      const a = esc(ctx), b = esc(surf);
      return b ? a.split(b).join(`<span class="hl">${b}</span>`) : a;
    }

    function eraNameForYear(y) {
      if (y <= 1890) return "明治前期";
      if (y <= 1912) return "明治後期";
      if (y <= 1926) return "大正";
      if (y <= 1945) return "昭和戦前";
      return "昭和戦後";
    }

    function getYearRange() {
      const endY = state.year;
      const startY = endY - state.windowYears + 1;
      return [startY, endY];
    }

    function getDenominatorChars() {
      if (state.timeMode === "era") {
        if (state.eraIdx === -1 && state.authorIdx === -1) return DATA.meta.total_chars || 1;
        if (state.eraIdx !== -1 && state.authorIdx === -1) return DATA.era_meta[state.eraIdx].chars || 1;
        if (state.eraIdx === -1 && state.authorIdx !== -1) return DATA.authors[state.authorIdx][2] || 1;
        return DATA.ae_chars[`${state.authorIdx}_${state.eraIdx}`] || 1;
      } else {
        const [sy, ey] = getYearRange();
        let sum = 0;
        if (state.authorIdx === -1) {
          for (let y = sy; y <= ey; y++) {
            const st = DATA.year_stats[String(y)];
            if (st) sum += st[1];
          }
        } else {
          for (const [y, ch] of DATA.ay_chars[String(state.authorIdx)] || []) {
            if (y >= sy && y <= ey) sum += ch;
          }
        }
        return sum || 1;
      }
    }

    function getWindowWorkCount() {
      const [sy, ey] = getYearRange();
      let sum = 0;
      for (let y = sy; y <= ey; y++) {
        const st = DATA.year_stats[String(y)];
        if (st) sum += st[0];
      }
      return sum;
    }

    function activeFilterLabel() {
      const parts = [];
      if (state.timeMode === "era") {
        parts.push(state.eraIdx === -1 ? "全時代" : DATA.eras[state.eraIdx]);
      } else {
        const [sy, ey] = getYearRange();
        parts.push(`${sy}–${ey}年 (${state.windowYears}年窓)`);
      }
      if (state.authorIdx !== -1) parts.push(DATA.authors[state.authorIdx][0]);
      const tagMap = { ALL: "舞台＋言及", setting: "舞台のみ", primary: "主要舞台のみ", mention: "言及のみ" };
      parts.push(tagMap[state.tag]);
      return parts.join(" / ");
    }

    // Build filter-synchronized popup dynamically on click!
    function buildPopup(pid, statsRow) {
      const p = DATA.places[pid]; // [c, cc, lv, lat, lon]
      // 5 historical era density bar chart (respecting current author & tag filter)
      const eraCounts = [0, 0, 0, 0, 0];
      for (const r of DATA.records) {
        // r = [pid, year, era_idx, aid, cnt, set_cnt, pri_cnt, men_cnt, nw]
        if (r[0] !== pid) continue;
        if (state.authorIdx !== -1 && r[3] !== state.authorIdx) continue;
        const c = state.tag === "setting" ? r[5] : state.tag === "primary" ? r[6] : state.tag === "mention" ? r[7] : r[4];
        eraCounts[r[2]] += c;
      }
      const eraRates = eraCounts.map((c, eIdx) => {
        const denom = state.authorIdx === -1
          ? (DATA.era_meta[eIdx].chars || 1)
          : (DATA.ae_chars[`${state.authorIdx}_${eIdx}`] || 0);
        return denom > 0 ? (c / denom) * 100000 : 0;
      });
      const maxRate = Math.max(...eraRates, 0.01);
      const shortEras = ["明治前", "明治後", "大正", "昭和前", "昭和後"];
      const activeEra = state.timeMode === "era" ? state.eraIdx : DATA.eras.indexOf(eraNameForYear(state.year));

      const bars = eraRates.map((val, i) => {
        const h = val > 0 ? Math.max(4, Math.round((val / maxRate) * 34)) : 2;
        const isCur = activeEra === i;
        return `<div class="mc-col" title="${DATA.eras[i]}: ${eraCounts[i]}回 (${val.toFixed(1)}/10万字)">
          <div class="mc-bar ${isCur ? "active-era" : ""}" style="height:${h}px;opacity:${val > 0 ? 1 : 0.25}"></div>
          <div class="mc-lbl">${shortEras[i]}</div>
        </div>`;
      }).join("");

      // Filter quotes strictly by current era OR year rolling window, author, and tag!
      const [sy, ey] = getYearRange();
      const rawQuotes = DATA.quotes[String(pid)] || [];
      const matched = rawQuotes.filter((q) => {
        // q = [year, era_idx, aid, tag_flag, tid, surface, ruby, ctx]
        if (state.timeMode === "era") {
          if (state.eraIdx !== -1 && q[1] !== state.eraIdx) return false;
        } else {
          if (q[0] < sy || q[0] > ey) return false;
        }
        if (state.authorIdx !== -1 && q[2] !== state.authorIdx) return false;
        if (state.tag === "primary" && q[3] !== 2) return false;
        if (state.tag === "setting" && q[3] < 1) return false;
        if (state.tag === "mention" && q[3] !== 0) return false;
        return true;
      });

      // In year mode, sort newest (closest to current year) first; otherwise primary setting then chronological
      if (state.timeMode === "year") {
        matched.sort((a, b) => (b[0] - a[0]) || (b[3] - a[3]));
      } else {
        matched.sort((a, b) => (b[3] - a[3]) || (a[0] - b[0]));
      }

      const quotesHtml = matched.slice(0, 8).map((q) => {
        const title = DATA.titles[q[4]] || "";
        const author = DATA.authors[q[2]][0] || "";
        const year = q[0];
        const surf = q[5];
        const rb = q[6] ? `《${esc(q[6])}》` : "";
        const ctx = q[7];
        const isSet = q[3] >= 1;
        const badge = q[3] === 2
          ? `<span class="badge b-pri">主要舞台</span>`
          : q[3] === 1
            ? `<span class="badge b-set">舞台</span>`
            : `<span class="badge b-men">言及</span>`;
        return `<div class="quote-item ${isSet ? "is-setting" : ""}">
          <div class="quote-head"><span>${esc(title)}（${esc(author)}・${year}年）</span>${badge}</div>
          <div>${hl(ctx, surf)} <span style="color:#8f9eb3">${rb}</span></div>
        </div>`;
      }).join("");

      const filterBadge = `<div class="filter-pill-note">表示条件: ${esc(activeFilterLabel())}（一致サンプル ${matched.length}件）</div>`;

      return `<div class="popup-box">
        <div class="popup-title">${esc(p[0])}</div>
        <div class="popup-sub">${esc(p[1])} / 粒度 ${esc(p[2])} / 該当 ${statsRow.valCount.toLocaleString()}回（${statsRow.per100k}/10万字・${statsRow.nw}作品）</div>
        <div style="font-size:0.65rem;color:#8f9eb3;margin-bottom:3px;">時代別出現密度（10万字あたり）</div>
        <div class="mini-chart">${bars}</div>
        ${filterBadge}
        <div class="quote-list">${quotesHtml || '<div style="color:#8f9eb3">このフィルタ条件に一致する原文サンプルはありません</div>'}</div>
      </div>`;
    }

    // Build Classic 5 Era Buttons
    const eraBtns = document.getElementById("eraButtons");
    const eraEntries = [[-1, "全時代"], ...DATA.eras.map((e, i) => [i, e])];
    eraEntries.forEach(([idx, label]) => {
      const b = document.createElement("button");
      b.type = "button";
      b.className = "pill" + (idx === -1 ? " active" : "");
      b.textContent = label;
      b.dataset.eidx = String(idx);
      b.addEventListener("click", () => {
        if (state.playTimer) togglePlay();
        setEraMode(idx);
      });
      eraBtns.appendChild(b);
    });

    const yearSlider = document.getElementById("yearSlider");
    const yearBox = document.getElementById("yearBox");
    const yearLabel = document.getElementById("yearLabel");
    const yearSub = document.getElementById("yearSub");
    const wm = document.getElementById("yearWatermark");
    const wmYear = document.getElementById("wmYear");
    const wmSub = document.getElementById("wmSub");

    function setEraMode(eIdx) {
      state.timeMode = "era";
      state.eraIdx = eIdx;
      eraBtns.querySelectorAll("button").forEach((b) => b.classList.toggle("active", Number(b.dataset.eidx) === eIdx));
      yearBox.classList.remove("active-mode");
      yearLabel.textContent = "西暦スライダー（待機中）";
      yearSub.textContent = "動かすと1年刻み移動窓に切替";
      wm.classList.add("hidden");
      render();
    }

    function setYearMode(yr) {
      state.timeMode = "year";
      state.year = yr;
      yearSlider.value = String(yr);
      eraBtns.querySelectorAll("button").forEach((b) => b.classList.remove("active"));
      yearBox.classList.add("active-mode");
      const [sy, ey] = getYearRange();
      const eName = eraNameForYear(ey);
      const nw = getWindowWorkCount();
      yearLabel.textContent = `${ey}年（${eName}）`;
      yearSub.textContent = `${sy}–${ey}年窓・${nw.toLocaleString()}作品`;
      wm.classList.remove("hidden");
      wmYear.textContent = `${ey}年`;
      wmSub.textContent = `${eName} ｜ ${sy}–${ey}年（${state.windowYears}年窓）`;
      render();
    }

    yearSlider.addEventListener("input", (e) => {
      if (state.playTimer) togglePlay();
      setYearMode(Number(e.target.value));
    });

    // Window width selector (10 / 15 / 20 years)
    document.querySelectorAll("#winButtons button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.windowYears = Number(btn.dataset.win);
        document.querySelectorAll("#winButtons button").forEach((b) => b.classList.toggle("active", b === btn));
        if (state.timeMode === "year") setYearMode(state.year);
      });
    });

    // 1-year step smooth animation with afterglow trail!
    const playBtn = document.getElementById("playBtn");
    function togglePlay() {
      if (state.playTimer) {
        clearInterval(state.playTimer);
        state.playTimer = null;
        playBtn.textContent = "▶ 1年再生";
        playBtn.classList.remove("active");
        return;
      }
      playBtn.textContent = "■ 停止";
      playBtn.classList.add("active");
      let cur = (state.timeMode === "year" && state.year < SLIDER_MAX) ? state.year : SLIDER_MIN;
      setYearMode(cur);
      state.playTimer = setInterval(() => {
        cur = cur >= SLIDER_MAX ? SLIDER_MIN : cur + 1;
        setYearMode(cur);
      }, 360);
    }
    playBtn.addEventListener("click", togglePlay);

    // Author single-select & search controls
    const authorSel = document.getElementById("authorSelect");
    const authorSearch = document.getElementById("authorSearch");
    const authorResults = document.getElementById("authorResults");
    const clearAuthBtn = document.getElementById("clearAuthorBtn");
    const authorInfo = document.getElementById("authorInfo");

    function normAuthorKey(s) {
      return String(s || "").replace(/[\s\u3000]+/g, "").toLowerCase();
    }

    const authorIndex = DATA.authors.map((a, idx) => ({
      idx,
      name: a[0],
      norm: normAuthorKey(a[0]),
      works: a[1],
      chars: a[2],
      mentions: a[3],
      foreignPct: a[4],
      minY: a[5],
      maxY: a[6],
    }));

    function populateAuthorSelect(list, queryText) {
      authorSel.innerHTML = "";
      const allOpt = document.createElement("option");
      allOpt.value = "-1";
      allOpt.textContent = queryText
        ? `検索結果（${list.length}名）— すべて表示`
        : `すべての作家（${DATA.authors.length}名）`;
      authorSel.appendChild(allOpt);

      list.forEach((a) => {
        const opt = document.createElement("option");
        opt.value = String(a.idx);
        opt.textContent = `${a.name}（${a.minY}–${a.maxY} / ${a.works}作 / ${a.mentions.toLocaleString()}件）`;
        authorSel.appendChild(opt);
      });

      // Keep currently selected author present if not in filtered list
      if (state.authorIdx !== -1 && !list.some((a) => a.idx === state.authorIdx)) {
        const cur = authorIndex[state.authorIdx];
        if (cur) {
          const opt = document.createElement("option");
          opt.value = String(cur.idx);
          opt.textContent = `${cur.name}（選択中 / ${cur.works}作）`;
          authorSel.appendChild(opt);
        }
      }
      authorSel.value = String(state.authorIdx);
    }

    populateAuthorSelect(authorIndex, "");

    let currentAuthorMatches = authorIndex;

    function renderAuthorSearchResults(rawQuery) {
      const q = normAuthorKey(rawQuery);
      if (!q) {
        currentAuthorMatches = authorIndex;
        populateAuthorSelect(authorIndex, "");
        authorResults.innerHTML = "";
        authorResults.classList.add("hidden");
        authorSearch.setAttribute("aria-expanded", "false");
        return;
      }
      const matches = authorIndex.filter((a) => a.norm.includes(q));
      currentAuthorMatches = matches;
      populateAuthorSelect(matches, rawQuery.trim());
      authorResults.innerHTML = "";
      if (!matches.length) {
        const li = document.createElement("li");
        li.className = "rank-meta";
        li.style.padding = "5px 7px";
        li.textContent = `「${rawQuery.trim()}」に一致する作家は見つかりません`;
        authorResults.appendChild(li);
      } else {
        matches.slice(0, 12).forEach((a) => {
          const li = document.createElement("li");
          li.setAttribute("role", "option");
          li.setAttribute("aria-selected", String(state.authorIdx === a.idx));
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "author-result-btn" + (state.authorIdx === a.idx ? " is-active" : "");
          btn.innerHTML = `<span>${esc(a.name)}</span><span class="author-result-meta">${a.works}作・${a.mentions.toLocaleString()}件</span>`;
          btn.addEventListener("click", () => {
            authorSearch.value = "";
            renderAuthorSearchResults("");
            setAuthor(a.idx);
          });
          li.appendChild(btn);
          authorResults.appendChild(li);
        });
      }
      authorResults.classList.remove("hidden");
      authorSearch.setAttribute("aria-expanded", "true");
    }

    authorSearch.addEventListener("input", (e) => renderAuthorSearchResults(e.target.value));
    authorSearch.addEventListener("keydown", (e) => {
      if (e.isComposing) return;
      if (e.key === "Enter") {
        e.preventDefault();
        if (authorSearch.value.trim() && currentAuthorMatches.length > 0) {
          const pick = currentAuthorMatches[0].idx;
          authorSearch.value = "";
          renderAuthorSearchResults("");
          setAuthor(pick);
        }
      } else if (e.key === "Escape") {
        authorSearch.value = "";
        renderAuthorSearchResults("");
      }
    });
    document.addEventListener("click", (e) => {
      if (!e.target.closest(".author-search-wrap")) {
        authorResults.classList.add("hidden");
        authorSearch.setAttribute("aria-expanded", "false");
      }
    });
    authorSearch.addEventListener("focus", () => {
      if (authorSearch.value.trim()) renderAuthorSearchResults(authorSearch.value);
    });

    const quickAuthors = ["夏目 漱石", "永井 荷風", "森 鴎外", "芥川 竜之介", "太宰 治", "織田 作之助", "坂口 安吾", "谷崎 潤一郎", "林 芙美子", "横光 利一", "宮沢 賢治", "江戸川 乱歩"];
    const chipWrap = document.getElementById("authorChips");
    const nameToAid = new Map(DATA.authors.map((a, i) => [a[0], i]));
    quickAuthors.forEach((name) => {
      if (!nameToAid.has(name)) return;
      const aid = nameToAid.get(name);
      const b = document.createElement("button");
      b.type = "button";
      b.className = "pill";
      b.textContent = name.replace(" ", "");
      b.dataset.aid = String(aid);
      b.addEventListener("click", () => setAuthor(state.authorIdx === aid ? -1 : aid));
      chipWrap.appendChild(b);
    });

    function setAuthor(aid) {
      state.authorIdx = aid;
      authorSel.value = String(aid);
      clearAuthBtn.classList.toggle("hidden", aid === -1);
      chipWrap.querySelectorAll("button").forEach((b) => b.classList.toggle("active", Number(b.dataset.aid) === aid));
      if (aid === -1) {
        authorInfo.classList.add("hidden");
        render();
      } else {
        const a = DATA.authors[aid];
        authorInfo.classList.remove("hidden");
        authorInfo.innerHTML = `<span><strong>${esc(a[0])}</strong>（${a[5]}–${a[6]}年）</span><span>${a[1]}作品・海外${a[4]}%</span>`;
        // Auto-reset era/year filter to 全時代 when selecting an author so the author's full map is immediately shown
        if (state.playTimer) togglePlay();
        setEraMode(-1);
      }
    }
    authorSel.addEventListener("change", () => setAuthor(Number(authorSel.value)));
    clearAuthBtn.addEventListener("click", () => {
      authorSearch.value = "";
      renderAuthorSearchResults("");
      setAuthor(-1);
    });

    // Other filter listeners
    document.querySelectorAll("[data-view]").forEach((btn) => {
      btn.addEventListener("click", () => {
        document.querySelectorAll("[data-view]").forEach((b) => b.classList.remove("active"));
        btn.classList.add("active");
        const v = VIEWS[btn.dataset.view];
        map.flyTo(v.center, v.zoom, { duration: 0.65 });
      });
    });
    document.getElementById("metricSelect").addEventListener("change", (e) => { state.metric = e.target.value; render(); });
    document.querySelectorAll("#tagButtons button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.tag = btn.dataset.tag;
        document.querySelectorAll("#tagButtons button").forEach((b) => b.classList.toggle("active", b === btn));
        render();
      });
    });
    document.querySelectorAll("#levelButtons button").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.level = btn.dataset.level;
        document.querySelectorAll("#levelButtons button").forEach((b) => b.classList.toggle("active", b === btn));
        render();
      });
    });
    document.querySelectorAll("[data-list]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.listTab = btn.dataset.list;
        document.querySelectorAll("[data-list]").forEach((b) => b.classList.toggle("active", b === btn));
        render();
      });
    });
    document.getElementById("searchBox").addEventListener("input", (e) => { state.query = e.target.value.trim(); render(); });

    function render() {
      const denomChars = getDenominatorChars();
      const [sy, ey] = getYearRange();
      const logOddsMap = (state.timeMode === "era" && state.eraIdx !== -1)
        ? (DATA.era_log_odds[String(state.eraIdx)] || {})
        : {};

      const agg = new Map();

      for (const r of DATA.records) {
        // r = [pid, year, era_idx, aid, cnt, set_cnt, pri_cnt, men_cnt, nw]
        if (state.authorIdx !== -1 && r[3] !== state.authorIdx) continue;
        const pid = r[0];
        const p = DATA.places[pid];
        if (state.level !== "ALL" && p[2] !== state.level) continue;
        if (state.query && !p[0].includes(state.query) && !p[1].includes(state.query)) continue;

        const valCount = state.tag === "setting" ? r[5] : state.tag === "primary" ? r[6] : state.tag === "mention" ? r[7] : r[4];
        if (valCount <= 0) continue;

        const yr = r[1];
        if (state.timeMode === "era") {
          if (state.eraIdx !== -1 && r[2] !== state.eraIdx) continue;
        } else {
          if (yr < sy || yr > ey) continue;
        }

        let entry = agg.get(pid);
        if (!entry) {
          entry = { pid, p, count: 0, set: 0, pri: 0, men: 0, nw: 0, valCount: 0, latestYear: yr, z: logOddsMap[pid] || 0 };
          agg.set(pid, entry);
        }
        entry.count += r[4];
        entry.set += r[5];
        entry.pri += r[6];
        entry.men += r[7];
        entry.nw += r[8];
        entry.valCount += valCount;
        if (yr > entry.latestYear) entry.latestYear = yr;
      }

      const rows = Array.from(agg.values()).map((e) => {
        const raw = (e.valCount / denomChars) * 100000;
        e.per100kRaw = raw;
        e.per100k = raw >= 1 ? raw.toFixed(1) : raw >= 0.01 ? raw.toFixed(2) : raw.toFixed(3);
        return e;
      });

      const getScore = (r) => {
        if (state.metric === "per_100k") return r.per100kRaw;
        if (state.metric === "n_works") return r.nw;
        if (state.metric === "log_odds" && state.timeMode === "era" && state.eraIdx !== -1) return r.z;
        return r.valCount;
      };

      rows.sort((a, b) => getScore(b) - getScore(a) || b.valCount - a.valCount);
      const maxScore = Math.max(...rows.slice(0, 1).map(getScore), 0.1);

      // Update active marker pool for ALL matched places (Canvas renderer handles 3,000+ smoothly with no 500-cap)
      let sumCount = 0, foreignCount = 0;
      rows.forEach((r) => {
        sumCount += r.valCount;
        if (r.p[1] !== "JP") foreignCount += r.valCount;
      });

      const nextActivePids = new Set();
      const markersByPid = new Map();

      rows.forEach((r) => {
        const sc = getScore(r);
        if (sc <= 0 && state.metric === "log_odds" && state.timeMode === "era" && state.eraIdx !== -1) return;
        nextActivePids.add(r.pid);

        const ratio = r.set / Math.max(r.count, 1);
        const color = state.tag === "mention"
          ? "#38bdf8"
          : (state.tag === "setting" || state.tag === "primary" || ratio >= 0.55)
            ? "#ef4444"
            : ratio <= 0.25 ? "#38bdf8" : "#f59e0b";
        const radius = Math.max(4.5, Math.min(25, 4.5 + Math.sqrt(Math.max(sc, 0) / maxScore) * 20));
        const fillOp = 0.48;
        const strokeOp = 0.85;

        let item = activePool.get(r.pid);
        if (!item) {
          // Smooth birth from radius 0.5 and opacity 0 on Canvas renderer
          const mk = L.circleMarker([r.p[3], r.p[4]], {
            renderer: canvasRenderer,
            radius: 0.5,
            color,
            fillColor: color,
            fillOpacity: 0,
            opacity: 0,
            weight: 1.3,
          }).addTo(markerLayer);
          item = { mk, curR: 0.5, curFillOp: 0, curStrokeOp: 0, color, row: r };
          mk.bindPopup(() => buildPopup(r.pid, item.row), { maxWidth: 365 });
          activePool.set(r.pid, item);
        } else {
          item.row = r;
          if (item.color !== color) {
            item.color = color;
            item.mk.setStyle({ color, fillColor: color });
          }
        }
        item.fromR = item.curR;
        item.fromFillOp = item.curFillOp;
        item.fromStrokeOp = item.curStrokeOp;
        item.toR = radius;
        item.toFillOp = fillOp;
        item.toStrokeOp = strokeOp;
        item.removing = false;
        markersByPid.set(r.pid, item.mk);
      });

      for (const [pid, item] of activePool.entries()) {
        if (!nextActivePids.has(pid)) {
          item.fromR = item.curR;
          item.fromFillOp = item.curFillOp;
          item.fromStrokeOp = item.curStrokeOp;
          item.toR = 0.5;
          item.toFillOp = 0;
          item.toStrokeOp = 0;
          item.removing = true;
        }
      }

      kickAnimation();

      document.getElementById("st1").textContent = rows.length.toLocaleString();
      document.getElementById("st2").textContent = sumCount.toLocaleString();
      document.getElementById("st3").textContent = sumCount ? `${Math.round((foreignCount / sumCount) * 100)}%` : "0%";

      renderSideList(rows, markersByPid);
    }

    function renderSideList(rows, markersByPid) {
      const ul = document.getElementById("sideList");
      ul.innerHTML = "";
      const [sy, ey] = getYearRange();

      if (state.listTab === "fict") {
        const matched = DATA.fictional.filter((f) => {
          // f = [surface, year, era_idx, aid, cnt, title]
          if (state.timeMode === "era") {
            if (state.eraIdx !== -1 && f[2] !== state.eraIdx) return false;
          } else {
            if (f[1] < sy || f[1] > ey) return false;
          }
          if (state.authorIdx !== -1 && f[3] !== state.authorIdx) return false;
          if (state.query && !f[0].includes(state.query) && !f[5].includes(state.query)) return false;
          return true;
        });
        if (!matched.length) {
          ul.innerHTML = `<li class="rank-meta" style="padding:8px;">条件に一致する架空地名はありません</li>`;
          return;
        }
        matched.slice(0, 50).forEach((f) => {
          const li = document.createElement("li");
          li.className = "rank-item";
          li.style.cursor = "default";
          const aname = DATA.authors[f[3]][0];
          li.innerHTML = `<div><div><span class="badge b-fic">架空</span> ${esc(f[0])}</div><div class="rank-meta">${esc(f[5])}（${esc(aname)}・${f[1]}年）</div></div><strong>${f[4]}</strong>`;
          ul.appendChild(li);
        });
        return;
      }

      let listRows = [...rows];
      if (state.listTab === "distinct") {
        if (state.timeMode !== "era" || state.eraIdx === -1) {
          ul.innerHTML = `<li class="rank-meta" style="padding:8px;">上の時代区分ボタン（明治前期〜昭和戦後）を選ぶと、その時代に特徴的な地名（Log-Odds順）が表示されます。</li>`;
          return;
        }
        listRows = listRows.filter((r) => r.z > 0).sort((a, b) => b.z - a.z);
      }

      if (!listRows.length) {
        ul.innerHTML = `<li class="rank-meta" style="padding:8px;">条件に一致する地名はありません</li>`;
        return;
      }

      listRows.slice(0, 45).forEach((r) => {
        const li = document.createElement("li");
        li.className = "rank-item";
        const rightMain = state.listTab === "distinct"
          ? `z=${r.z}`
          : state.metric === "per_100k"
            ? `${r.per100k}`
            : state.metric === "n_works" ? `${r.nw}作` : `${r.valCount}`;
        const rightSub = state.listTab === "distinct"
          ? `${r.valCount}回`
          : state.metric === "per_100k" ? `/10万字` : `舞台${r.set}`;
        li.innerHTML = `
          <div>
            <div>${esc(r.p[0])}</div>
            <div class="rank-meta">${esc(r.p[1])}・${esc(r.p[2])}・${r.nw}作</div>
          </div>
          <div style="text-align:right">
            <strong>${esc(rightMain)}</strong>
            <div class="rank-meta">${esc(rightSub)}</div>
          </div>`;
        li.addEventListener("click", () => {
          const z = r.p[2] === "L4" ? 13 : r.p[2] === "L3" ? 9 : 5;
          map.flyTo([r.p[3], r.p[4]], Math.max(map.getZoom(), z), { duration: 0.6 });
          const mk = markersByPid.get(r.pid);
          if (mk) mk.openPopup();
        });
        ul.appendChild(li);
      });
    }

    setEraMode(-1);
  </script>
</body>
</html>
"""


def main() -> None:
    payload = build_payload()
    html_text = HTML_TEMPLATE.replace("__DATA_JSON__", json.dumps(payload, ensure_ascii=False))
    MAP_HTML.write_text(html_text, encoding="utf-8")
    DOCS_HTML.write_text(html_text, encoding="utf-8")
    (DOCS_HTML.parent / ".nojekyll").write_text("", encoding="utf-8")
    size_mb = MAP_HTML.stat().st_size / (1024 * 1024)
    total_quotes = sum(len(v) for v in payload["quotes"].values())
    print(f"Built updated production map -> {MAP_HTML} & {DOCS_HTML} ({size_mb:.2f} MB)")
    print(
        f"Summary: places={len(payload['places']):,}, 1y-records={len(payload['records']):,}, "
        f"1y filter-synced quotes={total_quotes:,}, fictional={len(payload['fictional']):,}"
    )


if __name__ == "__main__":
    main()
