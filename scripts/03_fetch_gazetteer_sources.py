"""Step 2/3: Download and inspect open Gazetteer sources (CODH Geoshape, GeoNames, Wikidata)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pandas as pd
import requests

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
RAW_GAZ_DIR = GEOMAP_DIR / "data/gazetteer/raw"
RAW_GAZ_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "AozoraGeoMapResearch/0.1 (academic literary cartography research)"}

DOWNLOADS = {
    "geoshape_city.csv": "https://geonlp.ex.nii.ac.jp/dictionary/geoshape-city/geoshape-city-geolod.csv",
    "geonames_countryInfo.txt": "https://download.geonames.org/export/dump/countryInfo.txt",
    "geonames_cities15000.zip": "https://download.geonames.org/export/dump/cities15000.zip",
    "geonames_JP.zip": "https://download.geonames.org/export/dump/JP.zip",
}

WIKIDATA_ENDPOINT = "https://query.wikidata.org/sparql"

# Compact SPARQL queries for Japanese historical provinces, famous landmarks/rivers/mountains,
# and East Asian / World historical names with Japanese aliases.
WIKIDATA_QUERIES = {
    "jp_old_provinces": """
SELECT ?item ?itemLabel ?altLabel ?coord WHERE {
  ?item wdt:P31 wd:Q860290 .
  OPTIONAL { ?item wdt:P625 ?coord . }
  OPTIONAL { ?item skos:altLabel ?altLabel . FILTER(LANG(?altLabel) = "ja") }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "ja,en" . }
}
""",
    "jp_former_tokyo_wards": """
SELECT ?item ?itemLabel ?altLabel ?coord WHERE {
  { ?item wdt:P31 wd:Q11523057 . }
  UNION
  { ?item wdt:P31 wd:Q308891 . }
  OPTIONAL { ?item wdt:P625 ?coord . }
  OPTIONAL { ?item skos:altLabel ?altLabel . FILTER(LANG(?altLabel) = "ja") }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "ja,en" . }
}
""",
    "world_countries_ja": """
SELECT ?item ?itemLabel ?altLabel ?coord ?iso2 WHERE {
  { ?item wdt:P31 wd:Q6256 . }
  UNION
  { ?item wdt:P31 wd:Q3024240 . ?item wdt:P17|wdt:P30 ?any . }
  OPTIONAL { ?item wdt:P625 ?coord . }
  OPTIONAL { ?item wdt:P297 ?iso2 . }
  OPTIONAL { ?item skos:altLabel ?altLabel . FILTER(LANG(?altLabel) = "ja") }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "ja" . }
}
LIMIT 5000
""",
}


def download_file(name: str, url: str) -> Path | None:
    out = RAW_GAZ_DIR / name
    if out.exists() and out.stat().st_size > 0:
        print(f"[cached] {name} ({out.stat().st_size:,} bytes)")
        return out
    print(f"[fetch]  {name} <- {url}")
    try:
        r = requests.get(url, headers=HEADERS, timeout=60, stream=True)
        r.raise_for_status()
        with out.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 64):
                if chunk:
                    f.write(chunk)
        print(f"   -> OK ({out.stat().st_size:,} bytes)")
        return out
    except Exception as exc:
        print(f"   -> FAILED: {exc}")
        return None


def fetch_wikidata(name: str, sparql: str) -> Path | None:
    out = RAW_GAZ_DIR / f"wikidata_{name}.json"
    if out.exists() and out.stat().st_size > 0:
        print(f"[cached] {out.name} ({out.stat().st_size:,} bytes)")
        return out
    print(f"[sparql] {name} ...")
    try:
        r = requests.get(
            WIKIDATA_ENDPOINT,
            params={"query": sparql, "format": "json"},
            headers={**HEADERS, "Accept": "application/sparql-results+json"},
            timeout=60,
        )
        r.raise_for_status()
        out.write_bytes(r.content)
        data = r.json()
        rows = len(data.get("results", {}).get("bindings", []))
        print(f"   -> OK ({rows:,} rows, {out.stat().st_size:,} bytes)")
        return out
    except Exception as exc:
        print(f"   -> FAILED: {exc}")
        return None


def inspect_sources() -> None:
    print("\n=== Source Inspection ===")
    geo_csv = RAW_GAZ_DIR / "geoshape_city.csv"
    if geo_csv.exists():
        df = pd.read_csv(geo_csv, low_memory=False)
        print(f"geoshape_city.csv: shape={df.shape}")
        print("  columns:", list(df.columns)[:15])
        print(df.head(3).to_string())

    for zname, inner in [
        ("geonames_cities15000.zip", "cities15000.txt"),
        ("geonames_JP.zip", "JP.txt"),
    ]:
        zp = RAW_GAZ_DIR / zname
        if zp.exists():
            with zipfile.ZipFile(zp) as zf:
                with zf.open(inner) as f:
                    lines = f.read().decode("utf-8").splitlines()
            # Count how many rows contain Japanese characters in alternatenames (col 3)
            ja_rows = 0
            for ln in lines:
                cols = ln.split("\t")
                if len(cols) > 3 and any("\u3040" <= c <= "\u9fff" for c in cols[3]):
                    ja_rows += 1
            print(f"{zname} ({inner}): total_rows={len(lines):,}, rows_with_ja_altname={ja_rows:,}")


def main() -> None:
    for name, url in DOWNLOADS.items():
        download_file(name, url)
    for name, q in WIKIDATA_QUERIES.items():
        fetch_wikidata(name, q)
    inspect_sources()


if __name__ == "__main__":
    main()
