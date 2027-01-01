"""Step 4: Detailed error analysis, homonym check, setting/mention audit, and full-corpus LLM cost estimation."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
RES_PATH = GEOMAP_DIR / "data/eval/proto_20_results.json"


def main() -> None:
    data = json.loads(RES_PATH.read_text(encoding="utf-8"))

    print("=== 1. Critical Test Cases Check ===")
    by_title = {w["title"]: w for w in data}

    # Test A: 夫婦善哉 -> 日本橋 should resolve to Osaka
    if "夫婦善哉" in by_title:
        nb = [m for m in by_title["夫婦善哉"]["mentions"] if m["surface"] == "日本橋"]
        print("[夫婦善哉 / 日本橋]:", Counter((m["canonical"], m["needs_llm"]) for m in nb))

    # Test B: 舞姫 -> Meiji literary foreign places recovered by gaz_recall
    if "舞姫" in by_title:
        mh = Counter((m["surface"], m["canonical"], m["source_detector"]) for m in by_title["舞姫"]["mentions"])
        print("[舞姫 recovered]:", mh.most_common(12))

    # Test C: すみだ川 -> Tokyo downtown places
    if "すみだ川" in by_title:
        sg = Counter((m["surface"], m["canonical"]) for m in by_title["すみだ川"]["mentions"] if not m["needs_llm"])
        print("[すみだ川 auto-resolved]:", sg.most_common(10))

    # Test D: 上海 -> 山口 routed to LLM / rejected?
    if "上海" in by_title:
        sh_y = [m for m in by_title["上海"]["mentions"] if m["surface"] == "山口"]
        print(f"[上海 / 山口]: count={len(sh_y)}, needs_llm={sum(m['needs_llm'] for m in sh_y)}, reasons={Counter(tuple(m['llm_reasons']) for m in sh_y)}")

    # Test E: 白痴 -> サイパン/ラバウル (mention) vs 東京 (setting/mention)
    if "白痴" in by_title:
        hk = [(m["surface"], m["canonical"], m["role"], m["context"][:40]) for m in by_title["白痴"]["mentions"][:12]]
        print("[白痴 sample]:")
        for row in hk:
            print("  ", row)

    # Test F: 坊っちゃん -> 東京 + 松山/道後/四国/延岡
    if "坊っちゃん" in by_title:
        bc = Counter((m["canonical"], m["role"]) for m in by_title["坊っちゃん"]["mentions"] if not m["needs_llm"])
        print("[坊っちゃん auto-resolved]:", bc.most_common(12))

    print("\n=== 2. Sample Setting vs Mention Contexts ===")
    settings, mentions = [], []
    for w in data:
        for m in w["mentions"]:
            if m["needs_llm"]:
                continue
            item = (w["title"], m["surface"], m["canonical"], m["context"])
            if m["role"] == "setting" and len(settings) < 10:
                settings.append(item)
            elif m["role"] == "mention" and len(mentions) < 10:
                mentions.append(item)
    print("-- Setting examples --")
    for t, s, c, ctx in settings:
        print(f"  [{t}] {s}->{c} | {ctx}")
    print("-- Mention examples --")
    for t, s, c, ctx in mentions:
        print(f"  [{t}] {s}->{c} | {ctx}")

    print("\n=== 3. Sample LLM-Routed Cases ===")
    llm_cases = []
    for w in data:
        for m in w["mentions"]:
            if m["needs_llm"]:
                llm_cases.append((w["title"], m["surface"], m["canonical"], m["llm_reasons"], m["context"]))
    print(f"Total LLM-routed mentions in 20 works (711,677 chars): {len(llm_cases):,}")
    # Also compute unique (work_id, surface) pairs for work-level caching/dedup!
    uniq_work_surf = {(w["work_id"], m["surface"]) for w in data for m in w["mentions"] if m["needs_llm"]}
    print(f"Unique (work_id, surface) LLM pairs: {len(uniq_work_surf):,} (compression ratio: {len(llm_cases)/max(len(uniq_work_surf),1):.2f}x)")
    for item in llm_cases[:15]:
        print(f"  [{item[0]}] {item[1]} ({item[3]}) | {item[4]}")

    print("\n=== 4. Full-Corpus (4,412 works / 103M chars) Scaling & Cost Estimate ===")
    scale = 103_067_555 / 711_677
    est_total_mentions = int(sum(len(w["mentions"]) for w in data) * scale)
    est_llm_mentions = int(len(llm_cases) * scale)
    est_llm_dedup = int(len(uniq_work_surf) * scale)

    # Batching 20 ambiguous items per LLM call (~120 input tokens + 30 output tokens per item)
    # Using representative low-cost model pricing (e.g., Gemini 2.5 Flash-Lite / Flash batch ~ $0.10-$0.30/1M in, $0.40-$1.25/1M out)
    in_tok_raw = est_llm_mentions * 140
    out_tok_raw = est_llm_mentions * 35
    in_tok_dedup = est_llm_dedup * 220  # send 2-3 representative snippets per (work, surface)
    out_tok_dedup = est_llm_dedup * 45

    print(f"Scale factor: {scale:.1f}x")
    print(f"Est. total mentions (full corpus)       : ~{est_total_mentions:,}")
    print(f"Est. LLM mentions (per-occurrence)      : ~{est_llm_mentions:,} ({in_tok_raw/1e6:.1f}M in / {out_tok_raw/1e6:.1f}M out tokens)")
    print(f"Est. LLM queries (deduped work+surface) : ~{est_llm_dedup:,} ({in_tok_dedup/1e6:.1f}M in / {out_tok_dedup/1e6:.1f}M out tokens)")
    print(f"Est. API cost (Flash-class batch, dedup): ~${(in_tok_dedup/1e6)*0.15 + (out_tok_dedup/1e6)*0.60:.2f} USD")
    print(f"Est. API cost (Flash-class per-occ)     : ~${(in_tok_raw/1e6)*0.15 + (out_tok_raw/1e6)*0.60:.2f} USD")


if __name__ == "__main__":
    main()
