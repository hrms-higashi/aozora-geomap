"""Step 3: Micro-benchmark Gemini 3.5 Flash-Lite vs Flash (with ThinkingLevel + admin1-enriched candidates) on hard literary cases."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel, Field

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
load_dotenv(GEOMAP_DIR / ".env")


class HardItemVerdict(BaseModel):
    id: str
    v: Literal["real", "fictional", "person", "common", "mixed"] = Field(
        description="real=real place, fictional=fictional/fantasy/pseudonym place, person=person name, common=common noun/idiom"
    )
    idx: int = Field(description="0-based index in cands ONLY IF prefecture/country/coords match context; else -1")
    name: str = Field(description="Normalized Japanese place name (e.g. 上野桜木町 (東京都)), empty if person/common")
    cc: str = Field(description="ISO-2 country code (JP, GB, CN, etc.) or empty")
    lat: float | None = None
    lon: float | None = None
    role: Literal["setting", "mention", "keep"] = "keep"


class HardBatchOut(BaseModel):
    results: list[HardItemVerdict]


HARD_CASES = [
    {
        "id": "000301::桜木町",
        "title": "人間失格", "author": "太宰 治", "era": "昭和戦後",
        "anchors": ["東京都", "京橋 (東京都)", "銀座 (東京都)", "高円寺 (東京都)"],
        "surface": "桜木町",
        "cands": [
            {"idx": 0, "name": "桜木町 (神奈川県)", "admin1": "神奈川県", "lat": 35.4508, "lon": 139.6313},
            {"idx": 1, "name": "桜木町 (埼玉県)", "admin1": "埼玉県", "lat": 35.9072, "lon": 139.6203},
        ],
        "ctx": ["自分の父は、東京に用事の多いひとでしたので、上野の桜木町に別荘を持っていて、月の大半は東京のその別荘で暮していました。"],
    },
    {
        "id": "000752::小川町",
        "title": "坊っちゃん", "author": "夏目 漱石", "era": "明治後期",
        "anchors": ["東京都", "延岡市 (宮崎県)", "大分県"],
        "surface": "小川町",
        "cands": [
            {"idx": 0, "name": "オガワ (埼玉県)", "admin1": "埼玉県", "lat": 36.0534, "lon": 139.2661},
            {"idx": 1, "name": "小川町 (三重県)", "admin1": "三重県", "lat": 34.48, "lon": 136.71},
        ],
        "ctx": ["親父が死んでから、兄と二人で暮らしていたが、神田の小川町に下宿を移して物理学校へ通った。"],
    },
    {
        "id": "000752::住田",
        "title": "坊っちゃん", "author": "夏目 漱石", "era": "明治後期",
        "anchors": ["東京都", "四国地方", "延岡市 (宮崎県)"],
        "surface": "住田",
        "cands": [
            {"idx": 0, "name": "住田町 (岩手県)", "admin1": "岩手県", "lat": 39.1419, "lon": 141.5761},
        ],
        "ctx": ["ここから十町ばかり行くと住田という所があって、そこに温泉がある。毎日赤手拭を提げて汽車で住田の温泉へ通った。"],
    },
    {
        "id": "000545::日本橋",
        "title": "夫婦善哉", "author": "織田 作之助", "era": "昭和戦前",
        "anchors": ["梅田 (大阪府)", "千日前 (大阪府)", "道頓堀 (大阪府)"],
        "surface": "日本橋",
        "cands": [
            {"idx": 0, "name": "日本橋 (大阪府)", "admin1": "大阪府", "lat": 34.6666, "lon": 135.5063},
            {"idx": 1, "name": "日本橋 (東京都)", "admin1": "東京都", "lat": 35.6840, "lon": 139.7745},
        ],
        "ctx": ["日本橋の御蔵跡公園裏に世帯を持って、千日前や道頓堀を歩き回った。"],
    },
    {
        "id": "050899::山口",
        "title": "上海", "author": "横光 利一", "era": "昭和戦前",
        "anchors": ["上海", "中国", "日本"],
        "surface": "山口",
        "cands": [{"idx": 0, "name": "山口県", "admin1": "山口県", "lat": 34.186, "lon": 131.471}],
        "ctx": ["山口は参木の肩を叩いて笑った。山口の顔にはアジア主義者の熱気があった。"],
    },
    {
        "id": "000332::横手",
        "title": "酒中日記", "author": "国木田 独歩", "era": "明治後期",
        "anchors": ["東京都", "赤坂 (東京都)"],
        "surface": "横手",
        "cands": [{"idx": 0, "name": "横手市 (秋田県)", "admin1": "秋田県", "lat": 39.313, "lon": 140.567}],
        "ctx": ["東宮御所の横手まで来ると突然「大河君」と呼ぶ者がある。土手について右に廻り青山の原に出た。"],
    },
    {
        "id": "000545::法善寺",
        "title": "夫婦善哉", "author": "織田 作之助", "era": "昭和戦前",
        "anchors": ["梅田 (大阪府)", "千日前 (大阪府)", "道頓堀 (大阪府)"],
        "surface": "法善寺",
        "cands": [],
        "ctx": ["法善寺境内のめおと善哉で二人はぜんざいをすすった。"],
    },
    {
        "id": "043737::白鳥",
        "title": "銀河鉄道の夜", "author": "宮沢 賢治", "era": "大正",
        "anchors": [],
        "surface": "白鳥",
        "cands": [{"idx": 0, "name": "白鳥町 (岐阜県)", "admin1": "岐阜県", "lat": 35.887, "lon": 136.863}],
        "ctx": ["汽車は銀河の岸を走って、白鳥の停車場に着いた。ジョバンニは窓から外を見た。"],
    },
]

SYS_PROMPT = (
    "近代日本文学（青空文庫）の厳密なジオパーシング判定器。\n"
    "各アイテムの surface を文脈・作品・確定アンカー地名から判定し JSON で返答:\n"
    "- 人名→v='person'、普通名詞/方位/側面/事物(例:御所の横手,小倉の袴,白馬)→v='common'、架空/天体/小説内仮名(例:坊っちゃんの住田=道後のモデル仮名,銀河鉄道の白鳥)→v='fictional'。\n"
    "- 実在地名→v='real'。cands の都道府県(admin1)・座標が文脈と厳密に一致する場合のみ idx(0〜) を選択。"
    "例:「上野の桜木町」や「神田の小川町」に対し埼玉・神奈川候補しかない場合は絶対にその候補を選ばず idx=-1 とし、正しい name(都道府県付き)・cc・lat・lon を出力。\n"
    "- role: 登場人物が実在滞在/移動→'setting'、単なる言及/回想/比喩→'mention'。"
)


def test_model(client: genai.Client, model: str, thinking_level: types.ThinkingLevel) -> None:
    print(f"\n=== Model: {model} | thinking_level={thinking_level.value} ===")
    resp = client.models.generate_content(
        model=model,
        contents=json.dumps(HARD_CASES, ensure_ascii=False),
        config=types.GenerateContentConfig(
            system_instruction=SYS_PROMPT,
            response_mime_type="application/json",
            response_schema=HardBatchOut,
            temperature=0.0,
            thinking_config=types.ThinkingConfig(thinking_level=thinking_level),
        ),
    )
    um = resp.usage_metadata
    print(
        f"Tokens: prompt={um.prompt_token_count}, candidates={um.candidates_token_count}, "
        f"thoughts={getattr(um, 'thoughts_token_count', None)}, total={um.total_token_count}"
    )
    parsed = HardBatchOut.model_validate_json(resp.text)
    for r in parsed.results:
        print(f"  {r.id:16s} | v={r.v:9s} | idx={r.idx:2d} | {r.name:18s} ({r.lat},{r.lon}) | role={r.role}")


def main() -> None:
    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    for model, lvl in [
        ("gemini-3.5-flash-lite", types.ThinkingLevel.MINIMAL),
        ("gemini-3.5-flash-lite", types.ThinkingLevel.LOW),
        ("gemini-3.5-flash", types.ThinkingLevel.MINIMAL),
        ("gemini-3.5-flash", types.ThinkingLevel.LOW),
    ]:
        try:
            test_model(client, model, lvl)
        except Exception as e:
            print(f"  FAILED {model}/{lvl}: {e}")


if __name__ == "__main__":
    main()
