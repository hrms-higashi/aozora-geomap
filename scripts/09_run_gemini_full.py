"""Production Step 4: Full-corpus Gemini context resolution with budget hard-cap, checkpointing, and Batch/Cascade modes."""

from __future__ import annotations

import argparse
import concurrent.futures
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
FULL_DIR = GEOMAP_DIR / "data/full"
LOCAL_JSONL = FULL_DIR / "local_extracted.jsonl"
TASK_A_CACHE = FULL_DIR / "gemini_task_a_cache.jsonl"
TASK_A_REFINE_CACHE = FULL_DIR / "gemini_task_a_refine_cache.jsonl"
TASK_B_CACHE = FULL_DIR / "gemini_task_b_cache.jsonl"
USAGE_LOG = FULL_DIR / "gemini_usage_summary.json"

PRICING = {
    "gemini-3.5-flash-lite": {"std_in": 0.30, "std_out": 2.50, "batch_in": 0.15, "batch_out": 1.25},
    "gemini-3.5-flash": {"std_in": 1.50, "std_out": 9.00, "batch_in": 0.75, "batch_out": 4.50},
}


class TaskAItemOut(BaseModel):
    id: str = Field(description="Input id verbatim")
    v: Literal["real", "fictional", "person", "common", "mixed"]
    idx: int = Field(description="0-based index in cands ONLY IF prefecture/country/coords match; else -1")
    name: str = Field(description="Normalized Japanese place name (with prefecture if JP L3/L4), empty if person/common")
    cc: str = Field(description="ISO-2 country code (JP, CN, GB, US, etc.) or empty")
    lv: Literal["L1", "L2", "L3", "L4", "NONE"] = "NONE"
    lat: float | None = None
    lon: float | None = None
    role: Literal["setting", "mention", "keep"] = "keep"


class TaskABatchOut(BaseModel):
    results: list[TaskAItemOut]


class TaskBWorkOut(BaseModel):
    wid: str = Field(description="Input wid verbatim")
    primary: list[str] = Field(description="Up to 5 canonical place names where the story physically takes place")
    fictional: bool = Field(description="True if primarily fictional/fantasy setting")
    summary: str = Field(description="Concise Japanese setting summary (<=25 chars)")


class TaskBBatchOut(BaseModel):
    results: list[TaskBWorkOut]


SYS_TASK_A = (
    "近代日本文学（青空文庫）の厳密なジオパーシング判定器。\n"
    "各アイテムの surface を作品・時代・確定アンカー地名・前後文脈から判定し JSON で返答:\n"
    "- 人名→v='person'、普通名詞/方位/側面/事物(例:御所の横手,小倉の袴,白馬,銚子=酒器,日光=太陽光)→v='common'、"
    "架空地名/天体/小説内仮名(例:坊っちゃんの住田,ターナー島,銀河鉄道の白鳥/天の川,イーハトーブ)→v='fictional'。\n"
    "- 実在地名→v='real'。cands の都道府県(admin1)・座標が文脈と厳密に一致する場合のみ idx(0〜) を選択。"
    "例:「上野の桜木町」「神田の小川町」等に対し別県候補しかない場合は絶対に選ばず idx=-1 とし、"
    "正しい name(日本L3/L4は都道府県付き)・cc・lv(L1国/L2県旧国/L3市区町村都市/L4町川名所)・lat・lon を出力。\n"
    "- role: 登場人物が実在滞在/移動→'setting'、単なる言及/回想/比喩/出身→'mention'。"
)

SYS_TASK_B = (
    "近代日本文学の専門家として、各作品のタイトル・著者・時代・上位出現地名・冒頭/中盤抜粋から、"
    "『登場人物が実際に滞在・行動する主要な実在舞台』を top 内の正規地名から最大5件選んでください。\n"
    "ニュース・会話・比喩・出身地として言及されただけの場所は primary に含めないでください。"
    "童話・幻想・SF等で実在地が主舞台でない場合は fictional=true, primary=[]。"
)


def load_jsonl_cache(path: Path, key_field: str) -> dict[str, dict[str, Any]]:
    cache: dict[str, dict[str, Any]] = {}
    if not path.exists():
        return cache
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                k = obj.get(key_field)
                if k:
                    cache[str(k)] = obj
            except Exception:
                continue
    return cache


def load_local_works() -> list[dict[str, Any]]:
    works = []
    seen = set()
    with LOCAL_JSONL.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            wid = str(obj["work_id"])
            if obj.get("status") == "ok" and wid not in seen:
                seen.add(wid)
                works.append(obj)
    return works


def build_task_a_items(works: list[dict[str, Any]]) -> list[dict[str, Any]]:
    items = []
    for w in works:
        wid = str(w["work_id"])
        anchors = [
            k for k, _ in Counter(
                m["canonical"] for m in w["mentions"] if not m.get("needs_llm")
            ).most_common(6)
        ]
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for m in w["mentions"]:
            if m.get("needs_llm"):
                grouped[m["surface"]].append(m)

        for surf, mlist in sorted(grouped.items()):
            idxs = [0] if len(mlist) == 1 else sorted({0, len(mlist) // 2, len(mlist) - 1})
            ctxs = [mlist[i]["context"] for i in idxs[:3]]
            cands = [
                {
                    "idx": c["idx"],
                    "name": c["canonical"],
                    "admin1": c.get("admin1", ""),
                    "cc": c.get("country", ""),
                    "lat": c["lat"],
                    "lon": c["lon"],
                }
                for c in mlist[0].get("top_candidates", [])[:5]
            ]
            rubies = sorted({m["ruby"] for m in mlist if m.get("ruby")})[:2]
            item = {
                "id": f"{wid}::{surf}",
                "title": w["title"],
                "author": w["author_name"],
                "era": w["era"],
                "anchors": anchors,
                "surface": surf,
                "n": len(mlist),
                "cands": cands,
                "ctx": ctxs,
            }
            if rubies:
                item["ruby"] = rubies
            items.append(item)
    return items


def build_task_b_items(
    works: list[dict[str, Any]], task_a_map: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    items = []
    for w in works:
        wid = str(w["work_id"])
        ctr = Counter()
        for m in w["mentions"]:
            if not m.get("needs_llm"):
                ctr[m["canonical"]] += 1
            else:
                r = task_a_map.get(f"{wid}::{m['surface']}")
                if r and r.get("v") == "real":
                    idx = r.get("idx", -1)
                    cands = m.get("top_candidates", [])
                    if 0 <= idx < len(cands):
                        ctr[cands[idx]["canonical"]] += 1
                    elif r.get("name"):
                        ctr[r["name"]] += 1
        # Only works with >=1 candidate real place need LLM primary setting extraction;
        # works with 0 real places can be marked automatically without spending tokens.
        if not ctr:
            continue
        items.append(
            {
                "wid": wid,
                "title": w["title"],
                "author": w["author_name"],
                "era": w["era"],
                "top": [f"{k}({v})" for k, v in ctr.most_common(12)],
                "open": w.get("opening_excerpt", "")[:320],
                "mid": w.get("mid_excerpt", "")[:160],
            }
        )
    return items


def _call_batch_standard(
    client: genai.Client,
    model: str,
    sys_prompt: str,
    schema_cls,
    batch: list[dict[str, Any]],
    thinking_level: types.ThinkingLevel,
    max_retries: int = 4,
) -> tuple[list[dict[str, Any]], int, int]:
    payload = json.dumps(batch, ensure_ascii=False)
    for attempt in range(max_retries):
        try:
            resp = client.models.generate_content(
                model=model,
                contents=payload,
                config=types.GenerateContentConfig(
                    system_instruction=sys_prompt,
                    response_mime_type="application/json",
                    response_schema=schema_cls,
                    temperature=0.0,
                    thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
                ),
            )
            parsed = schema_cls.model_validate_json(resp.text)
            um = resp.usage_metadata
            in_tok = (um.prompt_token_count or 0) if um else 0
            out_tok = ((um.candidates_token_count or 0) + (getattr(um, "thoughts_token_count", 0) or 0)) if um else 0
            return [r.model_dump() for r in parsed.results], in_tok, out_tok
        except Exception as exc:
            if any(code in str(exc) for code in ("400", "401", "403")):
                raise
            wait = 2.0 * (2 ** attempt)
            if attempt == max_retries - 1:
                print(f"  [ERROR] batch failed permanently ({len(batch)} items): {exc}", flush=True)
                return [], 0, 0
            time.sleep(wait)
    return [], 0, 0


def run_parallel_standard(
    client: genai.Client,
    model: str,
    sys_prompt: str,
    schema_cls,
    items: list[dict[str, Any]],
    cache_path: Path,
    key_field: str,
    batch_size: int,
    thinking_level: types.ThinkingLevel,
    max_workers: int,
    budget_remaining_usd: float,
    label: str,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    cache = load_jsonl_cache(cache_path, key_field)
    todo = [it for it in items if str(it[key_field]) not in cache]
    print(f"[{label}] model={model} ({thinking_level.value}) | total={len(items):,} | cached={len(cache):,} | todo={len(todo):,}", flush=True)

    usage = {"model": model, "calls": 0, "in_tokens": 0, "out_tokens": 0, "usd": 0.0, "budget_stopped": False}
    if not todo:
        return cache, usage

    batches = [todo[i : i + batch_size] for i in range(0, len(todo), batch_size)]
    p_in = PRICING[model]["std_in"]
    p_out = PRICING[model]["std_out"]
    t0 = time.time()

    with cache_path.open("a", encoding="utf-8") as fout:
        # Process in waves so budget hard-cap is enforced cleanly between waves
        wave_size = max_workers * 3
        for w_start in range(0, len(batches), wave_size):
            if usage["usd"] >= budget_remaining_usd:
                usage["budget_stopped"] = True
                print(f"  [{label}] BUDGET CAP reached (${usage['usd']:.2f} >= ${budget_remaining_usd:.2f}). Stopping cleanly.", flush=True)
                break
            wave = batches[w_start : w_start + wave_size]
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                futs = [
                    ex.submit(_call_batch_standard, client, model, sys_prompt, schema_cls, b, thinking_level)
                    for b in wave
                ]
                for fut in concurrent.futures.as_completed(futs):
                    res_list, in_t, out_t = fut.result()
                    usage["calls"] += 1
                    usage["in_tokens"] += in_t
                    usage["out_tokens"] += out_t
                    usage["usd"] = (usage["in_tokens"] / 1e6) * p_in + (usage["out_tokens"] / 1e6) * p_out
                    for rec in res_list:
                        rec["_model"] = model
                        k = str(rec.get(key_field, ""))
                        if k:
                            cache[k] = rec
                            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
            done_b = min(w_start + wave_size, len(batches))
            el = time.time() - t0
            print(
                f"  [{label}] batches {done_b:4d}/{len(batches)} | resolved={len(cache):,}/{len(items):,} "
                f"| in={usage['in_tokens']/1e6:.2f}M out={usage['out_tokens']/1e6:.2f}M "
                f"| cost=${usage['usd']:.2f} | el={el:.0f}s",
                flush=True,
            )

    return cache, usage


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Only compute exact counts and cost projection without calling API")
    parser.add_argument("--max-usd", type=float, default=19.0, help="Hard budget cap in USD (default $19 ~ 2,945 JPY, safely under 3,990 JPY)")
    parser.add_argument("--workers", type=int, default=8, help="Concurrent API threads")
    parser.add_argument("--skip-refine", action="store_true", help="Skip Flash second-opinion pass on hard/custom-coord Task A items")
    args = parser.parse_args()

    load_dotenv(GEOMAP_DIR / ".env")
    works = load_local_works()
    task_a_items = build_task_a_items(works)
    works_with_places = sum(1 for w in works if len(w["mentions"]) > 0)

    print(f"Loaded {len(works):,} extracted works | works_with_mentions={works_with_places:,} | Task A unique items={len(task_a_items):,}")

    # Conservative cost projection for Cascade High-Quality Strategy:
    # 1. Task A Pass 1: gemini-3.5-flash-lite (thinking=LOW, batch=20)
    # 2. Task A Pass 2 (Refinement): gemini-3.5-flash (thinking=MINIMAL) on hard items (idx=-1 real, mixed, or count>=5 in work) ~25% of items
    # 3. Task B (Primary settings): gemini-3.5-flash (thinking=MINIMAL, batch=15) for ALL works with places!
    est_a1_in = len(task_a_items) * 205
    est_a1_out = len(task_a_items) * 68
    est_a1_usd = (est_a1_in / 1e6) * 0.30 + (est_a1_out / 1e6) * 2.50

    est_a2_n = int(len(task_a_items) * 0.25)
    est_a2_in = est_a2_n * 210
    est_a2_out = est_a2_n * 68
    est_a2_usd = (est_a2_in / 1e6) * 1.50 + (est_a2_out / 1e6) * 9.00

    est_b_in = works_with_places * 420
    est_b_out = works_with_places * 75
    est_b_usd = (est_b_in / 1e6) * 1.50 + (est_b_out / 1e6) * 9.00

    est_total = est_a1_usd + est_a2_usd + est_b_usd
    print(
        f"Projected Cascade High-Quality Cost (Standard immediate):\n"
        f"  Task A1 (flash-lite LOW, all {len(task_a_items):,} items)   : ~${est_a1_usd:.2f}\n"
        f"  Task A2 (flash MINIMAL, ~{est_a2_n:,} hard items) : ~${est_a2_usd:.2f}\n"
        f"  Task B  (flash MINIMAL, {works_with_places:,} works)      : ~${est_b_usd:.2f}\n"
        f"  TOTAL PROJECTED                                : ~${est_total:.2f} USD (~{est_total*155:.0f} JPY) | Hard Cap: ${args.max_usd:.2f} USD"
    )
    if args.dry_run:
        return

    api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not api_key:
        raise SystemExit("GEMINI_API_KEY not found.")
    client = genai.Client(api_key=api_key)

    spent = 0.0
    summary: dict[str, Any] = {"hard_cap_usd": args.max_usd}

    # 1. Task A Pass 1: gemini-3.5-flash-lite (LOW) on all ambiguous items
    task_a_map, usage_a1 = run_parallel_standard(
        client=client,
        model="gemini-3.5-flash-lite",
        sys_prompt=SYS_TASK_A,
        schema_cls=TaskABatchOut,
        items=task_a_items,
        cache_path=TASK_A_CACHE,
        key_field="id",
        batch_size=20,
        thinking_level=types.ThinkingLevel.LOW,
        max_workers=args.workers,
        budget_remaining_usd=args.max_usd - spent,
        label="TaskA-Pass1-FlashLite",
    )
    spent += usage_a1["usd"]
    summary["task_a_pass1"] = usage_a1

    # 2. Task B: gemini-3.5-flash (MINIMAL) on ALL works with places (top priority for literary setting quality!)
    task_b_items = build_task_b_items(works, task_a_map)
    task_b_map, usage_b = run_parallel_standard(
        client=client,
        model="gemini-3.5-flash",
        sys_prompt=SYS_TASK_B,
        schema_cls=TaskBBatchOut,
        items=task_b_items,
        cache_path=TASK_B_CACHE,
        key_field="wid",
        batch_size=15,
        thinking_level=types.ThinkingLevel.MINIMAL,
        max_workers=args.workers,
        budget_remaining_usd=args.max_usd - spent,
        label="TaskB-PrimarySettings-Flash",
    )
    spent += usage_b["usd"]
    summary["task_b"] = usage_b

    # 3. Task A Pass 2 (Second-opinion Quality Upgrade): Use full gemini-3.5-flash (MINIMAL)
    #    on high-impact / hard items (new custom coords idx=-1 real, mixed, fictional, or high-frequency n>=4 in work)
    if not args.skip_refine and (args.max_usd - spent) > 1.0:
        hard_items = []
        for it in task_a_items:
            r1 = task_a_map.get(it["id"])
            if not r1:
                hard_items.append(it)
                continue
            is_hard = (
                (r1.get("v") == "real" and r1.get("idx", -1) == -1)
                or r1.get("v") in {"mixed", "fictional"}
                or it["n"] >= 4
            )
            if is_hard:
                hard_items.append(it)
        print(f"\nSelected {len(hard_items):,} high-impact/hard items for gemini-3.5-flash refinement (remaining budget: ${args.max_usd - spent:.2f})")
        _, usage_a2 = run_parallel_standard(
            client=client,
            model="gemini-3.5-flash",
            sys_prompt=SYS_TASK_A,
            schema_cls=TaskABatchOut,
            items=hard_items,
            cache_path=TASK_A_REFINE_CACHE,
            key_field="id",
            batch_size=20,
            thinking_level=types.ThinkingLevel.MINIMAL,
            max_workers=args.workers,
            budget_remaining_usd=args.max_usd - spent,
            label="TaskA-Pass2-FlashRefine",
        )
        spent += usage_a2["usd"]
        summary["task_a_pass2_refine"] = usage_a2

    summary["total_spent_usd"] = round(spent, 3)
    summary["total_spent_jpy_est"] = round(spent * 155.0, 0)
    USAGE_LOG.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n=== FULL GEMINI RESOLUTION SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
