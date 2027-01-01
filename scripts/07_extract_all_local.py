"""Production Step 2: Parallel local extraction (GiNZA + Production Gazetteer + Ruby + Spatial Disambiguation) for all 4,412 works with resume support."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path("/Users/hiro/Documents/Novels/Aozora_project")
STYLOMETRY_DIR = ROOT / "aozora_stylometry"
GEOMAP_DIR = ROOT / "aozora_geomap"
sys.path.insert(0, str(GEOMAP_DIR))

from src.aozora_loader import parse_aozora_with_ruby  # noqa: E402
from src.geoparser_proto import GazetteerIndex, load_ginza, process_work  # noqa: E402

OUT_DIR = GEOMAP_DIR / "data/full"
OUT_JSONL = OUT_DIR / "local_extracted.jsonl"
OUT_STATS = OUT_DIR / "local_extraction_summary.json"

# Per-worker globals (initialized once per process)
_NLP = None
_GAZ = None


def _init_worker() -> None:
    global _NLP, _GAZ
    _GAZ = GazetteerIndex()
    _NLP = load_ginza()


def _process_one(row_dict: dict[str, Any]) -> dict[str, Any]:
    wid = str(row_dict["work_id"])
    raw_path = STYLOMETRY_DIR / str(row_dict["raw_file_path"])
    try:
        parsed = parse_aozora_with_ruby(raw_path, encoding_hint=str(row_dict.get("text_encoding", "")))
        work_payload = {
            "work_id": wid,
            "title": row_dict["title"],
            "author_name": row_dict["author_name"],
            "era": row_dict["era"],
            "work_year": row_dict["work_year"],
            "text": parsed.text,
            "ruby_spans": [
                {"start": s.start, "end": s.end, "surface": s.surface, "reading": s.reading}
                for s in parsed.ruby_spans
            ],
        }
        res = process_work(work_payload, _NLP, _GAZ)

        # Keep concise excerpts (opening 350 chars + midpoint 200 chars) for Task B primary setting inference
        txt = parsed.text.replace("\n", " ")
        mid = len(txt) // 2
        res["opening_excerpt"] = txt[:350]
        res["mid_excerpt"] = txt[mid : mid + 200] if len(txt) > 700 else ""
        res["char_count"] = len(parsed.text)
        res["work_year"] = row_dict["work_year"]
        res["ndc"] = row_dict["ndc"]
        res["gender"] = row_dict["gender"]
        res["status"] = "ok"
        return res
    except Exception as exc:
        return {
            "work_id": wid,
            "title": row_dict.get("title", ""),
            "author_name": row_dict.get("author_name", ""),
            "era": row_dict.get("era", ""),
            "status": "error",
            "error": str(exc),
            "mentions": [],
        }


def load_done_ids(jsonl_path: Path) -> set[str]:
    done = set()
    if not jsonl_path.exists():
        return done
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if obj.get("status") == "ok":
                    done.add(str(obj["work_id"]))
            except Exception:
                continue
    return done


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=3, help="Parallel worker processes (3 is optimal for 8GB M1)")
    parser.add_argument("--limit", type=int, default=0, help="Optional limit for smoke testing")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    catalog = pd.read_parquet(STYLOMETRY_DIR / "data/processed/catalog_enriched.parquet")
    if args.limit > 0:
        catalog = catalog.head(args.limit)

    done_ids = load_done_ids(OUT_JSONL)
    todo_df = catalog[~catalog["work_id"].astype(str).isin(done_ids)].copy()

    # Sort largest works first for better load balancing across workers
    todo_df = todo_df.sort_values("cleaned_char_count", ascending=False)
    rows = [
        {
            "work_id": str(r.work_id),
            "title": str(r.title),
            "author_name": str(r.author_name),
            "era": str(r.era),
            "work_year": int(r.work_year) if pd.notna(r.work_year) else None,
            "ndc": str(r.ndc) if pd.notna(r.ndc) else "",
            "gender": str(r.gender) if pd.notna(r.gender) else "unknown",
            "raw_file_path": str(r.raw_file_path),
            "text_encoding": str(r.text_encoding) if pd.notna(r.text_encoding) else "ShiftJIS",
        }
        for r in todo_df.itertuples(index=False)
    ]

    print(
        f"Total catalog: {len(catalog):,} | Already done: {len(done_ids):,} | Remaining: {len(rows):,} | Workers: {args.workers}",
        flush=True,
    )
    if not rows:
        print("All works already extracted!", flush=True)
        return

    t0 = time.time()
    processed = 0
    errors = 0
    total_mentions = 0
    total_llm = 0
    total_chars = 0

    with OUT_JSONL.open("a", encoding="utf-8") as fout:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers, initializer=_init_worker
        ) as ex:
            for res in ex.map(_process_one, rows, chunksize=4):
                fout.write(json.dumps(res, ensure_ascii=False) + "\n")
                processed += 1
                if res.get("status") == "ok":
                    ms = res["mentions"]
                    total_mentions += len(ms)
                    total_llm += sum(1 for m in ms if m.get("needs_llm"))
                    total_chars += res.get("char_count", 0)
                else:
                    errors += 1

                if processed % 100 == 0 or processed == len(rows):
                    fout.flush()
                    el = time.time() - t0
                    rate = total_chars / max(el, 0.1)
                    pct = (len(done_ids) + processed) / len(catalog) * 100
                    eta_min = ((len(rows) - processed) / max(processed / el, 1e-6)) / 60
                    print(
                        f"[{len(done_ids)+processed:4d}/{len(catalog)}] ({pct:5.1f}%) "
                        f"el={el/60:5.1f}m | rate={rate:,.0f} ch/s | mentions={total_mentions:,} "
                        f"| llm={total_llm:,} ({total_llm/max(total_mentions,1)*100:4.1f}%) | err={errors} | ETA={eta_min:4.1f}m",
                        flush=True,
                    )

    summary = {
        "total_catalog": len(catalog),
        "processed_this_run": processed,
        "errors": errors,
        "elapsed_sec": round(time.time() - t0, 1),
        "total_chars_this_run": total_chars,
        "total_mentions_this_run": total_mentions,
        "total_llm_routed_this_run": total_llm,
        "llm_route_ratio": round(total_llm / max(total_mentions, 1), 4),
    }
    OUT_STATS.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\nLocal extraction finished:", json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
