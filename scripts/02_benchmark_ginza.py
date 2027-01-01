"""Step 2: Benchmark GiNZA (ja_ginza) speed, memory, entity labels, and error modes on 20 sample works."""

from __future__ import annotations

import json
import resource
import time
from collections import Counter, defaultdict
from pathlib import Path

import spacy

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
SAMPLE_DIR = GEOMAP_DIR / "data/eval/sample_works"

# Labels in GiNZA ENE schema that represent geographic / spatial entities
GEO_LABELS = {
    "Country",
    "Province",
    "City",
    "District",
    "GPE_Other",
    "Continental_Region",
    "Domestic_Region",
    "Region_Other",
    "Location_Other",
    "Mountain",
    "Island",
    "River",
    "Lake",
    "Sea",
    "Bay",
    "Natural_Object_Other",
    "Station",
    "Airport",
    "Port",
    "Road",
    "Bridge",
    "Park",
    "GPE",
    "LOC",
    "FAC",
}


def load_ginza():
    try:
        return spacy.load("ja_ginza")
    except Exception:
        return spacy.load(
            "ja_ginza",
            config={"components": {"compound_splitter": {"split_mode": "A"}}},
        )


def chunk_paragraphs(text: str, max_chars: int = 800) -> list[str]:
    chunks: list[str] = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        if len(para) <= max_chars:
            chunks.append(para)
        else:
            # Split long paragraph by sentence boundary 。
            buf = ""
            for sent in para.split("。"):
                part = sent + "。" if sent else ""
                if len(buf) + len(part) > max_chars and buf:
                    chunks.append(buf)
                    buf = part
                else:
                    buf += part
            if buf:
                chunks.append(buf)
    return chunks


def main() -> None:
    t_load = time.time()
    nlp = load_ginza()
    print(f"Loaded ja_ginza in {time.time() - t_load:.2f}s | pipes={nlp.pipe_names}")

    t0 = time.time()
    total_chars = 0
    label_counts = Counter()
    geo_counts = Counter()
    geo_by_label: dict[str, Counter] = defaultdict(Counter)
    per_work_summary = []

    for p in sorted(SAMPLE_DIR.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        text = d["text"]
        total_chars += len(text)
        chunks = chunk_paragraphs(text)

        work_geo = Counter()
        work_person = Counter()

        for doc in nlp.pipe(chunks, batch_size=32):
            for ent in doc.ents:
                label_counts[ent.label_] += 1
                if ent.label_ == "Person" or ent.label_ == "PERSON":
                    work_person[ent.text] += 1
                if ent.label_ in GEO_LABELS:
                    work_geo[ent.text] += 1
                    geo_counts[ent.text] += 1
                    geo_by_label[ent.label_][ent.text] += 1

        # Check overlap between Person and Geo in the same work!
        overlap = sorted(set(work_geo.keys()) & set(work_person.keys()))
        per_work_summary.append(
            {
                "work_id": d["work_id"],
                "title": d["title"],
                "era": d["era"],
                "geo_total": sum(work_geo.values()),
                "geo_unique": len(work_geo),
                "top_geo": [f"{k}({v})" for k, v in work_geo.most_common(7)],
                "top_person": [f"{k}({v})" for k, v in work_person.most_common(4)],
                "person_geo_overlap": overlap[:6],
            }
        )

    dt = time.time() - t0
    rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)
    chars_per_sec = total_chars / dt
    est_min = 103_000_000 / chars_per_sec / 60

    print(
        f"\nGiNZA speed: {total_chars:,} chars in {dt:.2f}s ({chars_per_sec:,.0f} chars/s) "
        f"| est 103M chars (1 proc): {est_min:.1f} min | max RSS: {rss_mb:.1f} MB"
    )
    print(f"Total geo entities: {sum(geo_counts.values()):,} | Unique: {len(geo_counts):,}")

    print("\n--- Top 25 All Entity Labels ---")
    for lbl, cnt in label_counts.most_common(25):
        mark = "*" if lbl in GEO_LABELS else " "
        print(f"  {mark} {lbl:24s}: {cnt:6d}")

    print("\n--- Top 10 Examples per Geo Label ---")
    for lbl, ctr in sorted(geo_by_label.items(), key=lambda kv: -sum(kv[1].values())):
        ex = ", ".join(f"{k}({v})" for k, v in ctr.most_common(8))
        print(f"  {lbl:20s} ({sum(ctr.values()):4d}): {ex}")

    print("\n--- Per-Work Top Geo & Person-Geo Overlap ---")
    for item in per_work_summary:
        print(
            f"  {item['title']:12s} | geo={item['geo_total']:4d} (uniq={item['geo_unique']:3d}) | "
            + ", ".join(item["top_geo"])
        )
        if item["person_geo_overlap"]:
            print(f"      [Person∩Geo overlap]: {', '.join(item['person_geo_overlap'])}")

    out_path = GEOMAP_DIR / "data/eval/ginza_20_benchmark.json"
    out_path.write_text(
        json.dumps(
            {
                "total_chars": total_chars,
                "elapsed_sec": round(dt, 2),
                "chars_per_sec": round(chars_per_sec, 1),
                "est_full_corpus_min_1proc": round(est_min, 1),
                "max_rss_mb": round(rss_mb, 1),
                "label_counts": dict(label_counts.most_common()),
                "geo_top_100": geo_counts.most_common(100),
                "per_work": per_work_summary,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved benchmark -> {out_path}")


if __name__ == "__main__":
    main()
