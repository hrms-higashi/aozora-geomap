"""Gemini API hybrid resolver: Task A (ambiguous mention disambiguation) + Task B (work primary settings) + exact cost estimator."""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
PROTO_PATH = GEOMAP_DIR / "data/eval/proto_20_results.json"
SAMPLE_DIR = GEOMAP_DIR / "data/eval/sample_works"
OUT_RESOLVED = GEOMAP_DIR / "data/eval/resolved_20_gemini.json"
OUT_COST = GEOMAP_DIR / "data/eval/cost_estimate_report.json"

# Official paid-tier pricing (USD per 1M tokens, ai.google.dev)
PRICING = {
    "gemini-3.5-flash-lite": {
        "std_in": 0.30,
        "std_out": 2.50,
        "batch_in": 0.15,
        "batch_out": 1.25,
    },
    "gemini-3.5-flash": {
        "std_in": 1.50,
        "std_out": 9.00,
        "batch_in": 0.75,
        "batch_out": 4.50,
    },
}


# --- Pydantic schemas for Structured Output ---
class AmbiguousResolution(BaseModel):
    item_id: str = Field(description="Input item_id verbatim")
    verdict: Literal["real_place", "fictional_place", "person", "common_noun", "mixed"]
    selected_candidate_idx: int = Field(
        description="0-based index from provided candidates, or -1 if none matches or not a real_place"
    )
    canonical_name: str = Field(description="Normalized place name (empty if person/common_noun)")
    country: str = Field(description="ISO-2 country code like JP, GB, CN, US, or empty")
    lat: float | None = Field(default=None, description="Latitude if selected_candidate_idx == -1 and real_place")
    lon: float | None = Field(default=None, description="Longitude if selected_candidate_idx == -1 and real_place")
    role_hint: Literal["setting", "mention", "keep"] = Field(
        description="setting if characters are physically there, mention if only referenced/metaphor, keep to retain rule tag"
    )
    reason: str = Field(description="Brief Japanese reason (<=20 chars)")


class AmbiguousBatchResponse(BaseModel):
    results: list[AmbiguousResolution]


class WorkSettingItem(BaseModel):
    work_id: str
    primary_settings: list[str] = Field(
        description="Up to 5 canonical place names from the work's top_places where the story physically takes place"
    )
    is_primarily_fictional: bool = Field(
        description="True if the story's primary setting is fictional/fantasy (e.g. Galactic Railroad)"
    )
    setting_summary: str = Field(description="Brief Japanese summary of story setting (<=30 chars)")


class WorkSettingBatchResponse(BaseModel):
    results: list[WorkSettingItem]


def build_task_a_items(works_data: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Group ambiguous mentions by (work_id, surface) with up to 3 representative contexts."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    work_meta: dict[str, dict[str, Any]] = {}
    for w in works_data:
        wid = w["work_id"]
        work_meta[wid] = {
            "title": w["title"],
            "author_name": w["author_name"],
            "era": w["era"],
            "top_confirmed": [
                k for k, _ in Counter(
                    m["canonical"] for m in w["mentions"] if not m["needs_llm"]
                ).most_common(6)
            ],
        }
        for m in w["mentions"]:
            if m["needs_llm"]:
                grouped[(wid, m["surface"])].append(m)

    items = []
    for (wid, surf), mlist in sorted(grouped.items()):
        meta = work_meta[wid]
        # Pick up to 3 evenly spaced contexts
        idxs = [0] if len(mlist) == 1 else sorted({0, len(mlist) // 2, len(mlist) - 1})
        snippets = [mlist[i]["context"] for i in idxs[:3]]
        cands = mlist[0].get("top_candidates", [])
        rubies = sorted({m["ruby"] for m in mlist if m.get("ruby")})
        items.append(
            {
                "item_id": f"{wid}::{surf}",
                "work_id": wid,
                "title": meta["title"],
                "author": meta["author_name"],
                "era": meta["era"],
                "work_confirmed_places": meta["top_confirmed"],
                "surface": surf,
                "ruby": rubies[:2],
                "count_in_work": len(mlist),
                "reasons": mlist[0].get("llm_reasons", []),
                "candidates": cands,
                "contexts": snippets,
            }
        )
    return items


def run_task_a(
    client: genai.Client,
    model: str,
    items: list[dict[str, Any]],
    batch_size: int = 12,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    resolved_map: dict[str, dict[str, Any]] = {}
    usage = {"calls": 0, "prompt_tokens": 0, "output_tokens": 0}

    system_prompt = (
        "あなたは近代日本文学（青空文庫）のジオパーシング専門判定器です。\n"
        "各 item について、作品の時代・著者・確定地名・前後文脈から対象語(surface)を判定してください。\n"
        "ルール:\n"
        "- 人名（登場人物・歴史人物）なら verdict='person'。\n"
        "- 普通名詞・慣用表現・事物（例: 日光=太陽光, 横手=側面, 石垣=壁, 額面通り, 藍大島=着物）なら verdict='common_noun'。\n"
        "- 架空地名・天体・比喩空間（例: 銀河鉄道の白鳥/天の川）なら verdict='fictional_place'。\n"
        "- 実在地名なら verdict='real_place' とし、candidates の中に適切な候補があればその idx(0〜3) を selected_candidate_idx に指定。"
        "candidates に無い実在地名（例: ラバウル、博多、紙屋川、聖天町）は selected_candidate_idx=-1 として canonical_name, country, lat, lon を正確に補完。\n"
        "- role_hint: 登場人物がその場所に実際にいる/訪れる文脈なら 'setting'、会話・回想・ニュース・比喩・出身地のみなら 'mention'。"
    )

    for i in range(0, len(items), batch_size):
        batch = items[i : i + batch_size]
        payload = json.dumps(batch, ensure_ascii=False)
        resp = client.models.generate_content(
            model=model,
            contents=f"以下の {len(batch)} 件を判定し JSON で返してください:\n{payload}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=AmbiguousBatchResponse,
                temperature=0.0,
            ),
        )
        usage["calls"] += 1
        if resp.usage_metadata:
            usage["prompt_tokens"] += resp.usage_metadata.prompt_token_count or 0
            usage["output_tokens"] += resp.usage_metadata.candidates_token_count or 0

        parsed = AmbiguousBatchResponse.model_validate_json(resp.text)
        for r in parsed.results:
            resolved_map[r.item_id] = r.model_dump()
        print(
            f"  [Task A] batch {i // batch_size + 1}/{(len(items) + batch_size - 1) // batch_size} "
            f"done ({len(parsed.results)} items, cum_in={usage['prompt_tokens']:,}, cum_out={usage['output_tokens']:,})"
        )
    return resolved_map, usage


def run_task_b(
    client: genai.Client,
    model: str,
    works_data: list[dict[str, Any]],
    task_a_map: dict[str, dict[str, Any]],
    batch_size: int = 10,
) -> tuple[dict[str, dict[str, Any]], dict[str, int]]:
    """Determine work-level primary_settings using top resolved places + opening excerpt."""
    work_inputs = []
    for w in works_data:
        wid = w["work_id"]
        # Collect resolved real places for this work
        ctr = Counter()
        for m in w["mentions"]:
            if not m["needs_llm"]:
                ctr[m["canonical"]] += 1
            else:
                res = task_a_map.get(f"{wid}::{m['surface']}")
                if res and res["verdict"] == "real_place" and res.get("canonical_name"):
                    ctr[res["canonical_name"]] += 1

        # Read opening 450 chars from sample work JSON
        raw_json = SAMPLE_DIR / f"{wid}.json"
        excerpt = ""
        if raw_json.exists():
            txt = json.loads(raw_json.read_text(encoding="utf-8"))["text"]
            excerpt = txt[:450].replace("\n", " ")

        work_inputs.append(
            {
                "work_id": wid,
                "title": w["title"],
                "author": w["author_name"],
                "era": w["era"],
                "top_places": [f"{k}({v})" for k, v in ctr.most_common(15)],
                "opening_excerpt": excerpt,
            }
        )

    system_prompt = (
        "あなたは近代日本文学の専門家です。各作品のタイトル・著者・出現地名上位・冒頭文から、"
        "その作品の『主要な実在舞台（登場人物が実際に滞在・行動する場所）』を top_places 内の正規地名から最大5件選んでください。\n"
        "ニュース・会話・比喩・出身地として言及されただけの場所（例: 坂口安吾『白痴』のサイパン/ラバウル）は primary_settings に含めないでください。"
    )

    out_map: dict[str, dict[str, Any]] = {}
    usage = {"calls": 0, "prompt_tokens": 0, "output_tokens": 0}

    for i in range(0, len(work_inputs), batch_size):
        batch = work_inputs[i : i + batch_size]
        resp = client.models.generate_content(
            model=model,
            contents=f"以下の {len(batch)} 作品の主要舞台を判定してください:\n{json.dumps(batch, ensure_ascii=False)}",
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                response_mime_type="application/json",
                response_schema=WorkSettingBatchResponse,
                temperature=0.0,
            ),
        )
        usage["calls"] += 1
        if resp.usage_metadata:
            usage["prompt_tokens"] += resp.usage_metadata.prompt_token_count or 0
            usage["output_tokens"] += resp.usage_metadata.candidates_token_count or 0

        parsed = WorkSettingBatchResponse.model_validate_json(resp.text)
        for r in parsed.results:
            out_map[r.work_id] = r.model_dump()
        print(
            f"  [Task B] batch {i // batch_size + 1}/{(len(work_inputs) + batch_size - 1) // batch_size} "
            f"done ({len(parsed.results)} works)"
        )
    return out_map, usage


def merge_results(
    works_data: list[dict[str, Any]],
    task_a_map: dict[str, dict[str, Any]],
    task_b_map: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    merged_works = []
    for w in works_data:
        wid = w["work_id"]
        wb = task_b_map.get(wid, {})
        primary_set = set(wb.get("primary_settings", []))
        final_mentions = []

        for m in w["mentions"]:
            item = dict(m)
            if not m["needs_llm"]:
                item["verdict"] = "real_place"
                item["resolved_by"] = "rule"
            else:
                res = task_a_map.get(f"{wid}::{m['surface']}")
                if not res:
                    item["verdict"] = "unresolved"
                    item["resolved_by"] = "llm_missing"
                else:
                    item["verdict"] = res["verdict"]
                    item["llm_reason"] = res["reason"]
                    item["resolved_by"] = "llm"
                    if res["verdict"] == "real_place":
                        idx = res["selected_candidate_idx"]
                        cands = m.get("top_candidates", [])
                        if 0 <= idx < len(cands):
                            chosen = cands[idx]
                            item["canonical"] = chosen["canonical"]
                            item["country"] = chosen["country"]
                            item["level"] = chosen["level"]
                            item["lat"] = chosen["lat"]
                            item["lon"] = chosen["lon"]
                        else:
                            if res.get("canonical_name"):
                                item["canonical"] = res["canonical_name"]
                            if res.get("country"):
                                item["country"] = res["country"]
                            if res.get("lat") is not None and res.get("lon") is not None:
                                item["lat"] = round(float(res["lat"]), 4)
                                item["lon"] = round(float(res["lon"]), 4)
                        if res["role_hint"] in {"setting", "mention"}:
                            item["role"] = res["role_hint"]
                    else:
                        item["lat"] = None
                        item["lon"] = None

            item["is_primary_setting"] = (
                item.get("verdict") == "real_place"
                and item.get("canonical") in primary_set
            )
            # Upgrade role to setting if work primary setting and non-derived
            item["mention_tag"] = (
                "setting"
                if (item.get("role") == "setting" or item["is_primary_setting"])
                else "mention"
            )
            item.pop("top_candidates", None)
            final_mentions.append(item)

        merged_works.append(
            {
                "work_id": wid,
                "title": w["title"],
                "author_name": w["author_name"],
                "era": w["era"],
                "primary_settings": wb.get("primary_settings", []),
                "is_primarily_fictional": wb.get("is_primarily_fictional", False),
                "setting_summary": wb.get("setting_summary", ""),
                "mentions": final_mentions,
            }
        )
    return merged_works


def compute_cost_report(
    model: str,
    usage_a: dict[str, int],
    usage_b: dict[str, int],
    sample_chars: int = 711_677,
    full_chars: int = 103_067_555,
    sample_works: int = 20,
    full_works: int = 4412,
    usd_jpy: float = 155.0,
) -> dict[str, Any]:
    char_scale = full_chars / sample_chars
    work_scale = full_works / sample_works

    # Task A scales with text length (conservative: char_scale); Task B scales strictly with number of works (work_scale)
    est_in_full = int(usage_a["prompt_tokens"] * char_scale + usage_b["prompt_tokens"] * work_scale)
    est_out_full = int(usage_a["output_tokens"] * char_scale + usage_b["output_tokens"] * work_scale)

    sample_in = usage_a["prompt_tokens"] + usage_b["prompt_tokens"]
    sample_out = usage_a["output_tokens"] + usage_b["output_tokens"]

    estimates = {}
    for mname, p in PRICING.items():
        std_usd = (est_in_full / 1e6) * p["std_in"] + (est_out_full / 1e6) * p["std_out"]
        batch_usd = (est_in_full / 1e6) * p["batch_in"] + (est_out_full / 1e6) * p["batch_out"]
        sample_usd = (sample_in / 1e6) * p["std_in"] + (sample_out / 1e6) * p["std_out"]
        estimates[mname] = {
            "sample_20_std_usd": round(sample_usd, 5),
            "sample_20_std_jpy": round(sample_usd * usd_jpy, 2),
            "full_4412_std_usd": round(std_usd, 2),
            "full_4412_std_jpy": round(std_usd * usd_jpy, 0),
            "full_4412_batch_usd": round(batch_usd, 2),
            "full_4412_batch_jpy": round(batch_usd * usd_jpy, 0),
        }

    return {
        "measured_model": model,
        "sample_usage": {
            "task_a": usage_a,
            "task_b": usage_b,
            "total_prompt_tokens": sample_in,
            "total_output_tokens": sample_out,
        },
        "full_corpus_projected_tokens": {
            "char_scale_factor": round(char_scale, 2),
            "work_scale_factor": round(work_scale, 2),
            "projected_prompt_tokens": est_in_full,
            "projected_output_tokens": est_out_full,
        },
        "usd_jpy_rate_used": usd_jpy,
        "cost_estimates": estimates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="gemini-2.5-flash-lite", help="Gemini model ID")
    args = parser.parse_args()

    load_dotenv(GEOMAP_DIR / ".env")
    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key or api_key == "your_api_key_here":
        raise SystemExit(
            "ERROR: GEMINI_API_KEY が未設定です。aozora_geomap/.env に GEMINI_API_KEY=... を設定するか、"
            "シェルで export GEMINI_API_KEY=... を実行してください。"
        )

    client = genai.Client(api_key=api_key)
    works_data = json.loads(PROTO_PATH.read_text(encoding="utf-8"))

    t0 = time.time()
    task_a_items = build_task_a_items(works_data)
    print(f"Running Gemini ({args.model}) on 20 works: Task A = {len(task_a_items)} unique (work, surface) items, Task B = {len(works_data)} works")

    task_a_map, usage_a = run_task_a(client, args.model, task_a_items)
    task_b_map, usage_b = run_task_b(client, args.model, works_data, task_a_map)

    merged = merge_results(works_data, task_a_map, task_b_map)
    OUT_RESOLVED.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")

    cost_report = compute_cost_report(args.model, usage_a, usage_b)
    OUT_COST.write_text(json.dumps(cost_report, ensure_ascii=False, indent=2), encoding="utf-8")

    # Print summary
    verdicts = Counter()
    tags = Counter()
    for w in merged:
        for m in w["mentions"]:
            verdicts[(m["resolved_by"], m["verdict"])] += 1
            if m["verdict"] == "real_place":
                tags[m["mention_tag"]] += 1

    print(f"\n=== Gemini Validation Complete ({time.time() - t0:.1f}s) ===")
    print("Verdicts by resolver:", dict(verdicts))
    print("Real-place mention tags:", dict(tags))
    print("\n--- Sample LLM Decisions (Task A) ---")
    for k, v in list(task_a_map.items())[:15]:
        print(f"  {k:22s} -> {v['verdict']:15s} | idx={v['selected_candidate_idx']} | {v['canonical_name']} ({v['country']}) | {v['reason']}")
    print("\n--- Work Primary Settings (Task B) ---")
    for w in merged:
        print(f"  {w['title']:12s} | fictional={str(w['is_primarily_fictional']):5s} | primary={w['primary_settings']} | {w['setting_summary']}")
    print("\n--- Actual Tokens & Full 4,412-Work Cost Estimate ---")
    print(json.dumps(cost_report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
