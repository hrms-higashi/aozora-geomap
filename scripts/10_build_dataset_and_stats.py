"""Production Step 5a: Merge local extraction + Gemini caches into structured Parquet datasets and spatial statistics."""

from __future__ import annotations

import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
FULL_DIR = GEOMAP_DIR / "data/full"
OUT_DIR = GEOMAP_DIR / "data/output"
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOCAL_JSONL = FULL_DIR / "local_extracted.jsonl"
TASK_A_CACHE = FULL_DIR / "gemini_task_a_cache.jsonl"
TASK_A_REFINE_CACHE = FULL_DIR / "gemini_task_a_refine_cache.jsonl"
TASK_B_CACHE = FULL_DIR / "gemini_task_b_cache.jsonl"


def load_cache(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    out = {}
    if not path.exists():
        return out
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
                if key_field in o:
                    out[str(o[key_field])] = o
            except Exception:
                continue
    return out


def compute_log_odds_by_era(df_real: pd.DataFrame) -> pd.DataFrame:
    """Monroe et al. (2008) informative Dirichlet prior log-odds z-score per era."""
    eras = ["明治前期", "明治後期", "大正", "昭和戦前", "昭和戦後"]
    sub = df_real[df_real["era"].isin(eras)]
    bg = sub["canonical"].value_counts()
    alpha_0 = float(bg.sum()) * 0.05  # weak informative prior
    rows = []
    for era in eras:
        in_e = sub[sub["era"] == era]["canonical"].value_counts()
        out_e = sub[sub["era"] != era]["canonical"].value_counts()
        n_in = float(in_e.sum())
        n_out = float(out_e.sum())
        if n_in == 0 or n_out == 0:
            continue
        for place, c_in in in_e.items():
            if c_in < 5:
                continue
            c_out = float(out_e.get(place, 0))
            prior = max(1.0, float(bg.get(place, 1)) * 0.05)
            num_in = c_in + prior
            den_in = n_in + alpha_0 - num_in
            num_out = c_out + prior
            den_out = n_out + alpha_0 - num_out
            if den_in <= 0 or den_out <= 0:
                continue
            delta = math.log(num_in / den_in) - math.log(num_out / den_out)
            var = (1.0 / num_in) + (1.0 / num_out)
            z = delta / math.sqrt(var)
            rows.append({"era": era, "canonical": place, "count": int(c_in), "log_odds_z": round(z, 3)})
    return pd.DataFrame(rows)


def postprocess_mentions(df: pd.DataFrame) -> pd.DataFrame:
    """Apply audit-driven high-precision post-processing (Japanese display normalization & known collision fixes)."""
    if len(df) == 0:
        return df

    df = df.copy()

    # 1. Remove confirmed non-place literary/common-noun collisions discovered in full-corpus audit
    common_noun_drop_surfaces = {
        "テンピ",   # cooking oven (食道楽) -> Tempe, AZ
        "万象",     # 森羅万象 -> Vientiane
        "行方",     # ゆくえ -> 行方市
        "大分",     # だいぶ -> 大分県 (keep 大分県)
        "河岸",     # かし -> 河岸(愛知)
        "養父",     # ようふ -> 養父市
        "見附",     # みつけ -> 見附市
        "朝霧",     # あさぎり -> 朝霧(福岡)
        "胎内",     # たいない -> 胎内市
        "警固",     # けいご -> 警固(福岡)
        "四辻",     # よつつじ -> 四辻(京都)
        "裾野",     # すその -> 裾野市
        "南国",     # なんごく -> 南国市
        "座間",     # 古語ざま/人名 -> 座間市
        "三次",     # 江戸人名さんじ -> 三次市
    }
    drop_mask = (
        df["surface"].isin(common_noun_drop_surfaces)
        | ((df["title"] == "籠釣瓶") & (df["surface"] == "八橋"))
        | ((df["title"] == "カイロ団長") & (df["surface"] == "カイロ"))
    )
    dropped = int(drop_mask.sum())
    df = df[~drop_mask].copy()

    # 2. Fix known historical Japanese places missing from GeoNames JP or mapped to wrong prefecture
    magome_mask = df["surface"].isin({"馬籠", "馬籠村", "馬籠町"}) & (df["lat"] < 33.0)
    df.loc[magome_mask, ["canonical", "country", "level", "lat", "lon"]] = [
        "馬籠宿 (岐阜県/旧信濃国)", "JP", "L4", 35.5269, 137.5673
    ]

    mikawa_mask = (df["surface"] == "三河町") & (df["canonical"] == "三河町 (山口県)")
    df.loc[mikawa_mask, ["canonical", "country", "level", "lat", "lon"]] = [
        "神田三河町 (東京都)", "JP", "L4", 35.6915, 139.7662
    ]

    ichigaya_mask = (df["surface"] == "市ヶ谷") & (df["canonical"] == "市ヶ谷 (千葉県)")
    df.loc[ichigaya_mask, ["canonical", "country", "level", "lat", "lon"]] = [
        "市ヶ谷 (東京都)", "JP", "L4", 35.6910, 139.7356
    ]

    tenma_mask = (df["surface"] == "伝馬町") & (df["canonical"] == "伝馬町 (愛知県)")
    df.loc[tenma_mask, ["canonical", "country", "level", "lat", "lon"]] = [
        "伝馬町 (東京都)", "JP", "L4", 35.6914, 139.7798
    ]

    hanyu_mask = (df["surface"] == "羽生村") & (df["title"] == "真景累ヶ淵")
    df.loc[hanyu_mask, ["canonical", "country", "level", "lat", "lon"]] = [
        "羽生村 (茨城県/旧下総国)", "JP", "L4", 36.0462, 139.9690
    ]

    # 3. Unify synonymous / non-Japanese canonical variants for famous Japanese places
    canon_unify = {
        "东京站 (東京都)": "東京駅 (東京都)",
        "東京都千代田区神田小川町": "神田小川町 (東京都)",
        "東京都千代田区小川町": "神田小川町 (東京都)",
        "小川町 (東京都)": "神田小川町 (東京都)",
        "東京都小川町": "神田小川町 (東京都)",
        "東京都上野桜木町": "上野桜木町 (東京都)",
        "東京都台東区上野桜木": "上野桜木町 (東京都)",
        "東京都台東区上野桜木町": "上野桜木町 (東京都)",
    }
    df["canonical"] = df["canonical"].replace(canon_unify)

    # 4. Replace Chinese/non-Japanese GeoNames display names for foreign cities (e.g. 华沙 (PL) -> ワルシャワ (PL))
    #    with the most frequent natural Japanese surface observed in Aozora Bunko for that (canonical, country).
    foreign_mask = (df["country"] != "JP") & df["canonical"].str.contains(r"\([A-Z]{2}\)$", regex=True, na=False)
    if foreign_mask.any():
        fsub = df[foreign_mask]
        rename_map = {}
        for (canon, cc), grp in fsub.groupby(["canonical", "country"]):
            base_name = canon.rsplit(" (", 1)[0]
            top_surf = grp["surface"].value_counts().index[0]
            # Replace if base_name differs from top_surf and top_surf is natural Japanese (katakana or standard kanji)
            if top_surf != base_name and len(top_surf) >= 2:
                rename_map[canon] = f"{top_surf} ({cc})"
        if rename_map:
            df.loc[foreign_mask, "canonical"] = df.loc[foreign_mask, "canonical"].replace(rename_map)

    print(
        f"Post-processing: dropped {dropped} confirmed collisions, fixed 馬籠({int(magome_mask.sum())})/三河町({int(mikawa_mask.sum())})/羽生村({int(hanyu_mask.sum())}), normalized foreign display names."
    )
    return df


def main() -> None:
    task_a1 = load_cache(TASK_A_CACHE, "id")
    task_a2 = load_cache(TASK_A_REFINE_CACHE, "id")
    # Pass 2 (full gemini-3.5-flash) overrides Pass 1 where available!
    task_a = {**task_a1, **task_a2}
    task_b = load_cache(TASK_B_CACHE, "wid")

    print(f"Loaded caches: TaskA1={len(task_a1):,}, TaskA2(FlashRefine)={len(task_a2):,}, TaskB={len(task_b):,}")

    mention_rows = []
    work_rows = []
    fictional_rows = []
    seen_wids = set()

    with LOCAL_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            w = json.loads(line)
            if w.get("status") != "ok":
                continue
            wid = str(w["work_id"])
            if wid in seen_wids:
                continue
            seen_wids.add(wid)

            wb = task_b.get(wid, {})
            primary_set = set(wb.get("primary", []))
            is_fict_work = bool(wb.get("fictional", False))
            setting_summary = wb.get("summary", "")

            w_real = 0
            w_jp = 0
            w_foreign = 0
            w_setting = 0
            w_fict = 0
            place_ctr = Counter()

            for m in w["mentions"]:
                if not m.get("needs_llm"):
                    verdict = "real"
                    resolved_by = "rule"
                    canon = m["canonical"]
                    cc = m.get("country", "")
                    lv = m.get("level", "L3")
                    lat = m.get("lat")
                    lon = m.get("lon")
                    role = m.get("role", "mention")
                else:
                    key = f"{wid}::{m['surface']}"
                    r = task_a.get(key)
                    if not r:
                        verdict = "unresolved"
                        resolved_by = "missing"
                        canon = m["canonical"]
                        cc = m.get("country", "")
                        lv = m.get("level", "L3")
                        lat = None
                        lon = None
                        role = m.get("role", "mention")
                    else:
                        verdict = r.get("v", "common")
                        resolved_by = r.get("_model", "llm")
                        role = r.get("role", "keep")
                        if role == "keep":
                            role = m.get("role", "mention")
                        if verdict == "real":
                            idx = r.get("idx", -1)
                            cands = m.get("top_candidates", [])
                            if 0 <= idx < len(cands):
                                ch = cands[idx]
                                canon = ch["canonical"]
                                cc = ch.get("country", "")
                                lv = ch.get("level", m.get("level", "L3"))
                                lat = ch["lat"]
                                lon = ch["lon"]
                            else:
                                canon = r.get("name") or m["canonical"]
                                cc = r.get("cc") or m.get("country", "")
                                r_lv = r.get("lv")
                                lv = r_lv if r_lv in {"L1", "L2", "L3", "L4"} else (m.get("level") if m.get("level") != "UNREG" else "L4")
                                lat = r.get("lat")
                                lon = r.get("lon")
                        else:
                            canon = r.get("name") or m["surface"]
                            cc = ""
                            lv = "FICT" if verdict == "fictional" else ""
                            lat = None
                            lon = None

                if verdict == "fictional":
                    w_fict += 1
                    fictional_rows.append(
                        {
                            "work_id": wid,
                            "title": w["title"],
                            "author_name": w["author_name"],
                            "era": w["era"],
                            "work_year": w.get("work_year"),
                            "ndc": w.get("ndc", ""),
                            "surface": m["surface"],
                            "canonical": canon,
                            "context": m.get("context", ""),
                        }
                    )
                    continue

                if verdict != "real" or lat is None or lon is None:
                    continue

                # Sanity check coordinate bounds
                lat_f, lon_f = float(lat), float(lon)
                if not (-90.0 <= lat_f <= 90.0 and -180.0 <= lon_f <= 180.0):
                    continue

                is_primary = canon in primary_set
                mention_tag = "setting" if (role == "setting" or is_primary) else "mention"
                is_k913 = "K913" in str(w.get("ndc", ""))

                w_real += 1
                if cc == "JP":
                    w_jp += 1
                else:
                    w_foreign += 1
                if mention_tag == "setting":
                    w_setting += 1
                place_ctr[canon] += 1

                mention_rows.append(
                    {
                        "work_id": wid,
                        "title": w["title"],
                        "author_name": w["author_name"],
                        "era": w["era"],
                        "work_year": w.get("work_year"),
                        "ndc": w.get("ndc", ""),
                        "is_juvenile": is_k913,
                        "gender": w.get("gender", "unknown"),
                        "surface": m["surface"],
                        "canonical": canon,
                        "country": cc,
                        "level": lv,
                        "lat": round(lat_f, 4),
                        "lon": round(lon_f, 4),
                        "ruby": m.get("ruby", ""),
                        "mention_tag": mention_tag,
                        "is_primary_setting": is_primary,
                        "resolved_by": resolved_by,
                        "context": m.get("context", ""),
                    }
                )

            work_rows.append(
                {
                    "work_id": wid,
                    "title": w["title"],
                    "author_name": w["author_name"],
                    "era": w["era"],
                    "work_year": w.get("work_year"),
                    "ndc": w.get("ndc", ""),
                    "is_juvenile": "K913" in str(w.get("ndc", "")),
                    "gender": w.get("gender", "unknown"),
                    "char_count": w.get("char_count", 0),
                    "real_mentions": w_real,
                    "jp_mentions": w_jp,
                    "foreign_mentions": w_foreign,
                    "setting_mentions": w_setting,
                    "fictional_mentions": w_fict,
                    "primary_settings": "|".join(wb.get("primary", [])),
                    "is_primarily_fictional": is_fict_work,
                    "setting_summary": setting_summary,
                    "top_place": place_ctr.most_common(1)[0][0] if place_ctr else "",
                }
            )

    df_mentions = postprocess_mentions(pd.DataFrame(mention_rows))
    df_works = pd.DataFrame(work_rows)
    df_fict = pd.DataFrame(fictional_rows)

    df_mentions.to_parquet(OUT_DIR / "mentions_all.parquet", index=False)
    df_works.to_parquet(OUT_DIR / "works_geo_summary.parquet", index=False)
    df_fict.to_parquet(OUT_DIR / "fictional_places.parquet", index=False)

    # Era-level normalized aggregation (per 100k chars, doc frequency, author macro average)
    era_chars = df_works.groupby("era")["char_count"].sum().to_dict()
    era_nworks = df_works.groupby("era")["work_id"].nunique().to_dict()
    era_nauthors = df_works.groupby("era")["author_name"].nunique().to_dict()

    agg_era = (
        df_mentions.groupby(["era", "canonical", "country", "level"], as_index=False)
        .agg(
            count=("work_id", "size"),
            setting_count=("mention_tag", lambda s: int((s == "setting").sum())),
            primary_work_count=("is_primary_setting", lambda s: int(s.sum() > 0)),
            n_works=("work_id", "nunique"),
            n_authors=("author_name", "nunique"),
            lat=("lat", "median"),
            lon=("lon", "median"),
        )
    )
    agg_era["per_100k_chars"] = agg_era.apply(
        lambda r: round(r["count"] / max(era_chars.get(r["era"], 1), 1) * 100_000, 3), axis=1
    )
    agg_era["work_coverage_pct"] = agg_era.apply(
        lambda r: round(r["n_works"] / max(era_nworks.get(r["era"], 1), 1) * 100, 2), axis=1
    )
    agg_era["author_coverage_pct"] = agg_era.apply(
        lambda r: round(r["n_authors"] / max(era_nauthors.get(r["era"], 1), 1) * 100, 2), axis=1
    )

    # Merge Log-Odds distinctive score
    lo_df = compute_log_odds_by_era(df_mentions)
    if len(lo_df) > 0:
        agg_era = agg_era.merge(lo_df[["era", "canonical", "log_odds_z"]], on=["era", "canonical"], how="left")
    agg_era.to_parquet(OUT_DIR / "agg_era_place.parquet", index=False)

    # Author-level normalized aggregation
    author_chars = df_works.groupby("author_name")["char_count"].sum().to_dict()
    author_nworks = df_works.groupby("author_name")["work_id"].nunique().to_dict()
    agg_author = (
        df_mentions.groupby(["author_name", "canonical", "country", "level"], as_index=False)
        .agg(
            count=("work_id", "size"),
            setting_count=("mention_tag", lambda s: int((s == "setting").sum())),
            n_works=("work_id", "nunique"),
            lat=("lat", "median"),
            lon=("lon", "median"),
        )
    )
    agg_author["per_100k_chars"] = agg_author.apply(
        lambda r: round(r["count"] / max(author_chars.get(r["author_name"], 1), 1) * 100_000, 3), axis=1
    )
    agg_author["work_coverage_pct"] = agg_author.apply(
        lambda r: round(r["n_works"] / max(author_nworks.get(r["author_name"], 1), 1) * 100, 2), axis=1
    )
    agg_author.to_parquet(OUT_DIR / "agg_author_place.parquet", index=False)

    print("\n=== Production Dataset Summary ===")
    print(f"Works processed       : {len(df_works):,}")
    print(f"Real-place mentions   : {len(df_mentions):,} (unique places: {df_mentions['canonical'].nunique():,})")
    print(f"Fictional mentions    : {len(df_fict):,} (unique: {df_fict['surface'].nunique() if len(df_fict) else 0:,})")
    print(f"Tags                  : {df_mentions['mention_tag'].value_counts().to_dict()}")
    print(f"Countries top 10      : {df_mentions['country'].value_counts().head(10).to_dict()}")
    print(f"Saved all outputs -> {OUT_DIR}")


if __name__ == "__main__":
    main()
