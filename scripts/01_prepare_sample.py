"""Step 1: Prepare stratified 20-work research sample with ruby index and summary stats."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path("/Users/hiro/Documents/Novels/Aozora_project")
STYLOMETRY_DIR = ROOT / "aozora_stylometry"
GEOMAP_DIR = ROOT / "aozora_geomap"
sys.path.insert(0, str(GEOMAP_DIR))

from src.aozora_loader import parse_aozora_with_ruby  # noqa: E402

SAMPLE_SPEC = [
    ("042349", "歴史・旧国名"),
    ("002710", "地方・宿場"),
    ("058126", "海外・漢字表記"),
    ("000752", "東京・地方・人名衝突"),
    ("050556", "東京下町・自然"),
    ("001293", "江戸旧地名"),
    ("000332", "地方・東京"),
    ("045245", "京都・歴史"),
    ("043015", "海外・中国古典"),
    ("043016", "地方近郊"),
    ("056650", "東京・伏せ字・人名"),
    ("000429", "地方都市"),
    ("043737", "架空・海外混在"),
    ("000545", "関西・同名異地"),
    ("050899", "海外・東アジア"),
    ("001743", "海外・南洋欧米"),
    ("001567", "海外・古代地中海"),
    ("042621", "東京・戦時戦後"),
    ("059364", "東京・戦後郊外"),
    ("000301", "地方〜東京移動"),
]


def main() -> None:
    catalog = pd.read_parquet(STYLOMETRY_DIR / "data/processed/catalog_enriched.parquet")
    sample_ids = [wid for wid, _ in SAMPLE_SPEC]
    tag_map = dict(SAMPLE_SPEC)

    sub = catalog[catalog["work_id"].isin(sample_ids)].copy()
    sub["sample_category"] = sub["work_id"].map(tag_map)
    sub["order"] = sub["work_id"].map({wid: i for i, wid in enumerate(sample_ids)})
    sub = sub.sort_values("order").drop(columns=["order"]).reset_index(drop=True)

    out_dir = GEOMAP_DIR / "data/eval/sample_works"
    out_dir.mkdir(parents=True, exist_ok=True)

    records = []
    for row in sub.itertuples(index=False):
        raw_path = STYLOMETRY_DIR / str(row.raw_file_path)
        parsed = parse_aozora_with_ruby(raw_path, encoding_hint=str(row.text_encoding))

        # Sanity-check offset integrity
        mismatch = sum(
            1 for s in parsed.ruby_spans if parsed.text[s.start : s.end] != s.surface
        )

        # Save structured json per work
        work_payload = {
            "work_id": row.work_id,
            "title": row.title,
            "author_name": row.author_name,
            "era": row.era,
            "work_year": int(row.work_year) if pd.notna(row.work_year) else None,
            "sample_category": row.sample_category,
            "char_count": len(parsed.text),
            "ruby_count": len(parsed.ruby_spans),
            "text": parsed.text,
            "ruby_spans": [
                {
                    "start": s.start,
                    "end": s.end,
                    "surface": s.surface,
                    "reading": s.reading,
                }
                for s in parsed.ruby_spans
            ],
        }
        (out_dir / f"{row.work_id}.json").write_text(
            json.dumps(work_payload, ensure_ascii=False), encoding="utf-8"
        )

        # Collect interesting geographic-looking ruby examples (katakana reading on kanji, or notable readings)
        katakana_rubies = [
            f"{s.surface}《{s.reading}》"
            for s in parsed.ruby_spans
            if any("\u30a0" <= ch <= "\u30ff" for ch in s.reading)
        ]
        records.append(
            {
                "work_id": row.work_id,
                "author_name": row.author_name,
                "title": row.title,
                "era": row.era,
                "work_year": row.work_year,
                "sample_category": row.sample_category,
                "char_count": len(parsed.text),
                "ruby_count": len(parsed.ruby_spans),
                "offset_mismatches": mismatch,
                "katakana_ruby_examples": ", ".join(dict.fromkeys(katakana_rubies[:8])),
            }
        )

    summary_df = pd.DataFrame(records)
    summary_df.to_csv(GEOMAP_DIR / "data/eval/sample_20_summary.csv", index=False)
    print(summary_df[["work_id", "author_name", "title", "era", "char_count", "ruby_count", "offset_mismatches"]].to_string(index=False))
    print("\nTotal sample chars:", summary_df["char_count"].sum(), "Total rubies:", summary_df["ruby_count"].sum())
    print("\nKatakana ruby examples (great for foreign place names!):")
    for _, r in summary_df.iterrows():
        if r["katakana_ruby_examples"]:
            print(f"  [{r['title']}] {r['katakana_ruby_examples']}")


if __name__ == "__main__":
    main()
