"""Build production-grade unified multi-layer Gazetteer (World + Japan + Historical + Literary aliases) with full JP admin1 coverage."""

from __future__ import annotations

import json
import math
import re
import zipfile
from pathlib import Path

import pandas as pd

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
RAW_DIR = GEOMAP_DIR / "data/gazetteer/raw"
OUT_PARQUET = GEOMAP_DIR / "data/gazetteer/unified_gazetteer.parquet"

_RE_JA = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")
_RE_KANJI_OR_KATA = re.compile(r"[\u30a0-\u30ff\u4e00-\u9fff]")
_RE_HIRAGANA_ONLY = re.compile(r"^[ぁ-んー]+$")
_RE_WKT_POINT = re.compile(r"Point\(\s*([+-]?\d+(?:\.\d+)?)\s+([+-]?\d+(?:\.\d+)?)\s*\)")

# Exact GeoNames JP admin1_code (col 10) -> Japanese Prefecture name
GEONAMES_JP_ADM1 = {
    "01": "愛知県", "02": "秋田県", "03": "青森県", "04": "千葉県", "05": "愛媛県",
    "06": "福井県", "07": "福岡県", "08": "福島県", "09": "岐阜県", "10": "群馬県",
    "11": "広島県", "12": "北海道", "13": "兵庫県", "14": "茨城県", "15": "石川県",
    "16": "岩手県", "17": "香川県", "18": "鹿児島県", "19": "神奈川県", "20": "高知県",
    "21": "熊本県", "22": "京都府", "23": "三重県", "24": "宮城県", "25": "宮崎県",
    "26": "長野県", "27": "長崎県", "28": "奈良県", "29": "新潟県", "30": "大分県",
    "31": "岡山県", "32": "大阪府", "33": "佐賀県", "34": "埼玉県", "35": "滋賀県",
    "36": "島根県", "37": "静岡県", "38": "栃木県", "39": "徳島県", "40": "東京都",
    "41": "鳥取県", "42": "富山県", "43": "和歌山県", "44": "山形県", "45": "山口県",
    "46": "山梨県", "47": "沖縄県",
}

JP_PREFECTURES = [
    ("北海道", "北海道", 43.0642, 141.3469),
    ("青森", "青森県", 40.8244, 140.7400),
    ("岩手", "岩手県", 39.7036, 141.1527),
    ("宮城", "宮城県", 38.2688, 140.8721),
    ("秋田", "秋田県", 39.7186, 140.1024),
    ("山形", "山形県", 38.2404, 140.3633),
    ("福島", "福島県", 37.7503, 140.4676),
    ("茨城", "茨城県", 36.3418, 140.4468),
    ("栃木", "栃木県", 36.5657, 139.8836),
    ("群馬", "群馬県", 36.3911, 139.0608),
    ("埼玉", "埼玉県", 35.8569, 139.6489),
    ("千葉", "千葉県", 35.6074, 140.1065),
    ("東京", "東京都", 35.6895, 139.6917),
    ("神奈川", "神奈川県", 35.4478, 139.6425),
    ("新潟", "新潟県", 37.9026, 139.0236),
    ("富山", "富山県", 36.6953, 137.2113),
    ("石川", "石川県", 36.5947, 136.6256),
    ("福井", "福井県", 36.0652, 136.2216),
    ("山梨", "山梨県", 35.6642, 138.5684),
    ("長野", "長野県", 36.6513, 138.1810),
    ("岐阜", "岐阜県", 35.3912, 136.7223),
    ("静岡", "静岡県", 34.9769, 138.3831),
    ("愛知", "愛知県", 35.1802, 136.9066),
    ("三重", "三重県", 34.7303, 136.5086),
    ("滋賀", "滋賀県", 35.0045, 135.8686),
    ("京都", "京都府", 35.0212, 135.7556),
    ("大阪", "大阪府", 34.6863, 135.5200),
    ("兵庫", "兵庫県", 34.6913, 135.1830),
    ("奈良", "奈良県", 34.6851, 135.8327),
    ("和歌山", "和歌山県", 34.2260, 135.1675),
    ("鳥取", "鳥取県", 35.5039, 134.2383),
    ("島根", "島根県", 35.4723, 133.0505),
    ("岡山", "岡山県", 34.6618, 133.9344),
    ("広島", "広島県", 34.3966, 132.4596),
    ("山口", "山口県", 34.1860, 131.4706),
    ("徳島", "徳島県", 34.0658, 134.5593),
    ("香川", "香川県", 34.3401, 134.0434),
    ("愛媛", "愛媛県", 33.8416, 132.7657),
    ("高知", "高知県", 33.5597, 133.5311),
    ("福岡", "福岡県", 33.6064, 130.4183),
    ("佐賀", "佐賀県", 33.2494, 130.2988),
    ("長崎", "長崎県", 32.7448, 129.8737),
    ("熊本", "熊本県", 32.7898, 130.7417),
    ("大分", "大分県", 33.2382, 131.6126),
    ("宮崎", "宮崎県", 31.9111, 131.4239),
    ("鹿児島", "鹿児島県", 31.5602, 130.5581),
    ("沖縄", "沖縄県", 26.2124, 127.6809),
]

# Expanded curated anchors: Regions, Tokyo historical districts/neighborhoods, Kansai/Kyoto/Regional literary landmarks, World & East Asian cities
JP_REGIONS_AND_EXTRA = [
    # Macro Japan / Regions
    ("日本", "日本", "JP", "", "L1", 36.2048, 138.2529, 99.0, False),
    ("内地", "日本", "JP", "", "L1", 36.2048, 138.2529, 80.0, True),
    ("東北", "東北地方", "JP", "東北", "L2", 38.9000, 140.7000, 84.0, False),
    ("奥州", "奥州 (東北)", "JP", "東北", "L2", 38.9000, 140.7000, 80.0, True),
    ("みちのく", "みちのく (東北)", "JP", "東北", "L2", 38.9000, 140.7000, 78.0, True),
    ("関東", "関東地方", "JP", "関東", "L2", 35.9000, 139.7000, 86.0, False),
    ("中部", "中部地方", "JP", "中部", "L2", 36.0000, 137.5000, 78.0, False),
    ("北陸", "北陸地方", "JP", "北陸", "L2", 36.7000, 137.0000, 80.0, False),
    ("信越", "信越地方", "JP", "信越", "L2", 37.0000, 138.5000, 78.0, False),
    ("信州", "信濃国", "JP", "長野県", "L2", 36.4000, 138.1000, 82.0, True),
    ("甲州", "甲斐国", "JP", "山梨県", "L2", 35.6642, 138.5684, 80.0, True),
    ("上州", "上野国", "JP", "群馬県", "L2", 36.3911, 139.0608, 80.0, True),
    ("武州", "武蔵国", "JP", "東京都", "L2", 35.7500, 139.5500, 78.0, True),
    ("房州", "安房国", "JP", "千葉県", "L2", 35.0000, 139.8700, 78.0, True),
    ("紀州", "紀伊国", "JP", "和歌山県", "L2", 34.0000, 135.5000, 80.0, True),
    ("播州", "播磨国", "JP", "兵庫県", "L2", 34.8300, 134.6900, 80.0, True),
    ("江州", "近江国", "JP", "滋賀県", "L2", 35.1500, 136.1000, 78.0, True),
    ("濃州", "美濃国", "JP", "岐阜県", "L2", 35.4800, 136.8500, 78.0, True),
    ("尾州", "尾張国", "JP", "愛知県", "L2", 35.2200, 136.9000, 78.0, True),
    ("東海", "東海地方", "JP", "東海", "L2", 35.0000, 137.5000, 80.0, False),
    ("東海道", "東海道", "JP", "東海", "L2", 35.0500, 138.4000, 80.0, True),
    ("中仙道", "中山道", "JP", "長野県", "L2", 36.0500, 138.0500, 78.0, True),
    ("中山道", "中山道", "JP", "長野県", "L2", 36.0500, 138.0500, 78.0, True),
    ("関西", "関西地方", "JP", "関西", "L2", 34.7000, 135.5000, 86.0, False),
    ("近畿", "近畿地方", "JP", "近畿", "L2", 34.7000, 135.5000, 82.0, False),
    ("上方", "上方 (関西)", "JP", "関西", "L2", 34.8000, 135.6000, 80.0, True),
    ("四国", "四国地方", "JP", "四国", "L2", 33.7500, 133.5000, 86.0, False),
    ("九州", "九州地方", "JP", "九州", "L2", 32.8000, 130.8000, 86.0, False),
    ("山陰", "山陰地方", "JP", "山陰", "L2", 35.4000, 133.3000, 78.0, False),
    ("山陽", "山陽地方", "JP", "山陽", "L2", 34.5000, 133.2000, 78.0, False),
    ("津軽", "津軽 (青森県)", "JP", "青森県", "L2", 40.7500, 140.4600, 82.0, False),
    ("蝦夷", "北海道", "JP", "北海道", "L2", 43.0642, 141.3469, 80.0, True),
    ("琉球", "沖縄県", "JP", "沖縄県", "L2", 26.2124, 127.6809, 82.0, True),
    ("大坂", "大阪府", "JP", "大阪府", "L2", 34.6863, 135.5200, 90.0, True),
    ("東京府", "東京都", "JP", "東京都", "L2", 35.6895, 139.6917, 94.0, True),
    ("東京市", "東京都", "JP", "東京都", "L2", 35.6895, 139.6917, 94.0, True),
    ("江戸", "東京都", "JP", "東京都", "L2", 35.6895, 139.6917, 90.0, True),
    ("帝都", "東京都", "JP", "東京都", "L2", 35.6895, 139.6917, 88.0, True),
    ("お江戸", "東京都", "JP", "東京都", "L2", 35.6895, 139.6917, 86.0, True),
    # Tokyo Literary Neighborhoods & Former Wards (L4/L3)
    ("銀座", "銀座 (東京都)", "JP", "東京都", "L4", 35.6717, 139.7649, 88.0, False),
    ("浅草", "浅草 (東京都)", "JP", "東京都", "L4", 35.7148, 139.7967, 88.0, False),
    ("深川", "深川 (東京都)", "JP", "東京都", "L4", 35.6729, 139.8174, 85.0, False),
    ("神田", "神田 (東京都)", "JP", "東京都", "L4", 35.6977, 139.7554, 86.0, False),
    ("本郷", "本郷 (東京都)", "JP", "東京都", "L4", 35.7081, 139.7640, 86.0, False),
    ("小石川", "小石川 (東京都)", "JP", "東京都", "L4", 35.7145, 139.7478, 84.0, True),
    ("牛込", "牛込 (東京都)", "JP", "東京都", "L4", 35.7054, 139.7267, 84.0, True),
    ("四谷", "四谷 (東京都)", "JP", "東京都", "L4", 35.6860, 139.7302, 84.0, True),
    ("麹町", "麹町 (東京都)", "JP", "東京都", "L4", 35.6845, 139.7387, 83.0, True),
    ("赤坂", "赤坂 (東京都)", "JP", "東京都", "L4", 35.6762, 139.7366, 84.0, False),
    ("麻布", "麻布 (東京都)", "JP", "東京都", "L4", 35.6586, 139.7336, 84.0, True),
    ("京橋", "京橋 (東京都)", "JP", "東京都", "L4", 35.6768, 139.7706, 84.0, True),
    ("下谷", "下谷 (東京都)", "JP", "東京都", "L4", 35.7195, 139.7820, 83.0, True),
    ("本所", "本所 (東京都)", "JP", "東京都", "L4", 35.7023, 139.8005, 83.0, True),
    ("向島", "向島 (東京都)", "JP", "東京都", "L4", 35.7165, 139.8112, 82.0, False),
    ("日本橋", "日本橋 (東京都)", "JP", "東京都", "L4", 35.6840, 139.7745, 84.0, False),
    ("日本橋", "日本橋 (大阪府)", "JP", "大阪府", "L4", 34.6666, 135.5063, 82.0, False),
    ("上野", "上野 (東京都)", "JP", "東京都", "L4", 35.7138, 139.7773, 85.0, False),
    ("上野桜木町", "上野桜木町 (東京都)", "JP", "東京都", "L4", 35.7212, 139.7720, 80.0, True),
    ("神田小川町", "神田小川町 (東京都)", "JP", "東京都", "L4", 35.6955, 139.7640, 80.0, False),
    ("丸の内", "丸の内 (東京都)", "JP", "東京都", "L4", 35.6812, 139.7649, 84.0, False),
    ("日比谷", "日比谷 (東京都)", "JP", "東京都", "L4", 35.6745, 139.7568, 83.0, False),
    ("有楽町", "有楽町 (東京都)", "JP", "東京都", "L4", 35.6751, 139.7634, 82.0, False),
    ("新橋", "新橋 (東京都)", "JP", "東京都", "L4", 35.6664, 139.7583, 84.0, False),
    ("築地", "築地 (東京都)", "JP", "東京都", "L4", 35.6655, 139.7707, 83.0, False),
    ("月島", "月島 (東京都)", "JP", "東京都", "L4", 35.6645, 139.7845, 80.0, False),
    ("両国", "両国 (東京都)", "JP", "東京都", "L4", 35.6960, 139.7932, 82.0, False),
    ("吉原", "吉原 (東京都)", "JP", "東京都", "L4", 35.7240, 139.7950, 82.0, True),
    ("山谷", "山谷 (東京都)", "JP", "東京都", "L4", 35.7277, 139.8005, 76.0, False),
    ("葭町", "葭町・人形町 (東京都)", "JP", "東京都", "L4", 35.6860, 139.7824, 78.0, True),
    ("番町", "番町 (東京都)", "JP", "東京都", "L4", 35.6870, 139.7385, 78.0, False),
    ("神楽坂", "神楽坂 (東京都)", "JP", "東京都", "L4", 35.7016, 139.7405, 82.0, False),
    ("早稲田", "早稲田 (東京都)", "JP", "東京都", "L4", 35.7090, 139.7195, 82.0, False),
    ("駿河台", "駿河台 (東京都)", "JP", "東京都", "L4", 35.6994, 139.7618, 82.0, False),
    ("お茶の水", "御茶ノ水 (東京都)", "JP", "東京都", "L4", 35.6996, 139.7649, 82.0, False),
    ("御茶ノ水", "御茶ノ水 (東京都)", "JP", "東京都", "L4", 35.6996, 139.7649, 82.0, False),
    ("谷中", "谷中 (東京都)", "JP", "東京都", "L4", 35.7240, 139.7680, 80.0, False),
    ("根津", "根津 (東京都)", "JP", "東京都", "L4", 35.7175, 139.7656, 80.0, False),
    ("千駄木", "千駄木 (東京都)", "JP", "東京都", "L4", 35.7253, 139.7634, 80.0, False),
    ("駒込", "駒込 (東京都)", "JP", "東京都", "L4", 35.7365, 139.7469, 80.0, False),
    ("巣鴨", "巣鴨 (東京都)", "JP", "東京都", "L4", 35.7335, 139.7393, 80.0, False),
    ("池袋", "池袋 (東京都)", "JP", "東京都", "L4", 35.7295, 139.7109, 82.0, False),
    ("新宿", "新宿 (東京都)", "JP", "東京都", "L4", 35.6938, 139.7034, 86.0, False),
    ("渋谷", "渋谷 (東京都)", "JP", "東京都", "L4", 35.6580, 139.7016, 84.0, False),
    ("青山", "青山 (東京都)", "JP", "東京都", "L4", 35.6680, 139.7180, 80.0, False),
    ("六本木", "六本木 (東京都)", "JP", "東京都", "L4", 35.6628, 139.7314, 80.0, False),
    ("品川", "品川 (東京都)", "JP", "東京都", "L4", 35.6285, 139.7388, 83.0, False),
    ("目黒", "目黒 (東京都)", "JP", "東京都", "L4", 35.6340, 139.7158, 82.0, False),
    ("大森", "大森 (東京都)", "JP", "東京都", "L4", 35.5884, 139.7279, 80.0, False),
    ("蒲田", "蒲田 (東京都)", "JP", "東京都", "L4", 35.5625, 139.7161, 80.0, False),
    ("高円寺", "高円寺 (東京都)", "JP", "東京都", "L4", 35.7053, 139.6497, 80.0, False),
    ("阿佐ヶ谷", "阿佐ヶ谷 (東京都)", "JP", "東京都", "L4", 35.7049, 139.6358, 80.0, False),
    ("荻窪", "荻窪 (東京都)", "JP", "東京都", "L4", 35.7045, 139.6201, 80.0, False),
    ("吉祥寺", "吉祥寺 (東京都)", "JP", "東京都", "L4", 35.7033, 139.5798, 82.0, False),
    ("千住", "千住 (東京都)", "JP", "東京都", "L4", 35.7495, 139.8050, 80.0, False),
    ("柴又", "柴又 (東京都)", "JP", "東京都", "L4", 35.7580, 139.8758, 78.0, False),
    ("沼袋", "沼袋 (東京都)", "JP", "東京都", "L4", 35.7192, 139.6645, 76.0, False),
    ("広小路", "上野広小路 (東京都)", "JP", "東京都", "L4", 35.7076, 139.7729, 74.0, False),
    # Kansai / Kyoto / Regional Literary Landmarks
    ("梅田", "梅田 (大阪府)", "JP", "大阪府", "L4", 34.7025, 135.4959, 84.0, False),
    ("難波", "難波 (大阪府)", "JP", "大阪府", "L4", 34.6660, 135.5010, 84.0, False),
    ("心斎橋", "心斎橋 (大阪府)", "JP", "大阪府", "L4", 34.6751, 135.5005, 83.0, False),
    ("道頓堀", "道頓堀 (大阪府)", "JP", "大阪府", "L4", 34.6687, 135.5013, 83.0, False),
    ("千日前", "千日前 (大阪府)", "JP", "大阪府", "L4", 34.6660, 135.5030, 82.0, False),
    ("法善寺", "法善寺 (大阪府)", "JP", "大阪府", "L4", 34.6685, 135.5032, 80.0, False),
    ("新地", "北新地 (大阪府)", "JP", "大阪府", "L4", 34.6977, 135.4974, 74.0, False),
    ("北新地", "北新地 (大阪府)", "JP", "大阪府", "L4", 34.6977, 135.4974, 80.0, False),
    ("船場", "船場 (大阪府)", "JP", "大阪府", "L4", 34.6845, 135.5045, 80.0, False),
    ("天王寺", "天王寺 (大阪府)", "JP", "大阪府", "L4", 34.6475, 135.5133, 82.0, False),
    ("祇園", "祇園 (京都府)", "JP", "京都府", "L4", 35.0037, 135.7785, 83.0, False),
    ("先斗町", "先斗町 (京都府)", "JP", "京都府", "L4", 35.0063, 135.7711, 80.0, False),
    ("嵐山", "嵐山 (京都府)", "JP", "京都府", "L4", 35.0116, 135.6762, 82.0, False),
    ("伏見", "伏見 (京都府)", "JP", "京都府", "L4", 34.9362, 135.7614, 80.0, False),
    ("芦屋", "芦屋市 (兵庫県)", "JP", "兵庫県", "L3", 34.7270, 135.3042, 80.0, False),
    ("木曽", "木曽 (長野県)", "JP", "長野県", "L3", 35.8475, 137.6908, 78.0, False),
    ("木曾", "木曽 (長野県)", "JP", "長野県", "L3", 35.8475, 137.6908, 78.0, True),
    ("道後", "道後温泉 (愛媛県)", "JP", "愛媛県", "L4", 33.8520, 132.7864, 80.0, False),
    ("道後温泉", "道後温泉 (愛媛県)", "JP", "愛媛県", "L4", 33.8520, 132.7864, 82.0, False),
    ("軽井沢", "軽井沢 (長野県)", "JP", "長野県", "L3", 36.3489, 138.6347, 82.0, False),
    ("箱根", "箱根 (神奈川県)", "JP", "神奈川県", "L3", 35.2324, 139.1069, 82.0, False),
    ("熱海", "熱海市 (静岡県)", "JP", "静岡県", "L3", 35.0963, 139.0717, 82.0, False),
    ("伊豆", "伊豆 (静岡県)", "JP", "静岡県", "L2", 34.9700, 138.9400, 82.0, False),
    ("鎌倉", "鎌倉市 (神奈川県)", "JP", "神奈川県", "L3", 35.3192, 139.5467, 84.0, False),
    ("博多", "博多 (福岡県)", "JP", "福岡県", "L3", 33.5902, 130.4207, 82.0, False),
    ("富士山", "富士山", "JP", "静岡県", "L4", 35.3606, 138.7274, 86.0, False),
    ("琵琶湖", "琵琶湖 (滋賀県)", "JP", "滋賀県", "L4", 35.3333, 136.1667, 82.0, False),
    ("瀬戸内海", "瀬戸内海", "JP", "", "L2", 34.2000, 133.2000, 80.0, False),
    ("瀬戸内", "瀬戸内海", "JP", "", "L2", 34.2000, 133.2000, 78.0, False),
    # World Continents, Countries & Key Literary Foreign Cities
    ("西洋", "西洋 (欧米)", "EU", "", "L1", 48.8566, 9.0000, 80.0, False),
    ("東洋", "東洋 (アジア)", "ASIA", "", "L1", 34.0000, 115.0000, 80.0, False),
    ("欧州", "ヨーロッパ", "EU", "", "L1", 50.1109, 8.6821, 84.0, False),
    ("ヨーロッパ", "ヨーロッパ", "EU", "", "L1", 50.1109, 8.6821, 86.0, False),
    ("欧米", "欧米", "EU", "", "L1", 48.8566, -15.0000, 82.0, False),
    ("アフリカ", "アフリカ", "AF", "", "L1", 1.6508, 17.6800, 84.0, False),
    ("アジア", "アジア", "ASIA", "", "L1", 34.0479, 100.6197, 84.0, False),
    ("南洋", "南洋諸島", "OC", "", "L1", 7.5000, 145.0000, 82.0, True),
    ("アメリカ", "アメリカ合衆国", "US", "", "L1", 37.0902, -95.7129, 94.0, False),
    ("イギリス", "イギリス", "GB", "", "L1", 55.3781, -3.4360, 92.0, False),
    ("フランス", "フランス", "FR", "", "L1", 46.2276, 2.2137, 92.0, False),
    ("ドイツ", "ドイツ", "DE", "", "L1", 51.1657, 10.4515, 92.0, False),
    ("ロシア", "ロシア", "RU", "", "L1", 61.5240, 105.3188, 92.0, False),
    ("ソ連", "ロシア", "RU", "", "L1", 61.5240, 105.3188, 88.0, True),
    ("ソヴィエト", "ロシア", "RU", "", "L1", 61.5240, 105.3188, 86.0, True),
    ("中国", "中国", "CN", "", "L1", 35.8617, 104.1954, 92.0, False),
    ("インド", "インド", "IN", "", "L1", 20.5937, 78.9629, 90.0, False),
    ("イタリア", "イタリア", "IT", "", "L1", 41.8719, 12.5674, 90.0, False),
    ("スペイン", "スペイン", "ES", "", "L1", 40.4637, -3.7492, 88.0, False),
    ("オランダ", "オランダ", "NL", "", "L1", 52.1326, 5.2913, 88.0, False),
    ("スイス", "スイス", "CH", "", "L1", 46.8182, 8.2275, 88.0, False),
    ("ギリシャ", "ギリシャ", "GR", "", "L1", 39.0742, 21.8243, 88.0, False),
    ("エジプト", "エジプト", "EG", "", "L1", 26.8206, 30.8025, 88.0, False),
    ("トルコ", "トルコ", "TR", "", "L1", 38.9637, 35.2433, 88.0, False),
    ("台湾", "台湾", "TW", "", "L1", 23.6978, 120.9605, 88.0, False),
    ("シベリア", "シベリア", "RU", "", "L2", 60.0000, 105.0000, 84.0, False),
    ("西比利亜", "シベリア", "RU", "", "L2", 60.0000, 105.0000, 82.0, True),
    ("スコットランド", "スコットランド", "GB", "Scotland", "L2", 56.4907, -4.2026, 84.0, False),
    ("ウポル島", "ウポル島", "WS", "Upolu", "L3", -13.9167, -171.7500, 76.0, False),
    ("ベルリン", "ベルリン", "DE", "", "L3", 52.5200, 13.4050, 90.0, False),
    ("ロンドン", "ロンドン", "GB", "", "L3", 51.5074, -0.1278, 92.0, False),
    ("パリ", "パリ", "FR", "", "L3", 48.8566, 2.3522, 92.0, False),
    ("ニューヨーク", "ニューヨーク", "US", "", "L3", 40.7128, -74.0060, 92.0, False),
    ("ローマ", "ローマ", "IT", "", "L3", 41.9028, 12.4964, 90.0, False),
    ("ウィーン", "ウィーン", "AT", "", "L3", 48.2082, 16.3738, 88.0, False),
    ("モスクワ", "モスクワ", "RU", "", "L3", 55.7558, 37.6173, 90.0, False),
    ("上海", "上海", "CN", "", "L3", 31.2304, 121.4737, 92.0, False),
    ("北京", "北京", "CN", "", "L3", 39.9042, 116.4074, 90.0, False),
    ("北平", "北京", "CN", "", "L3", 39.9042, 116.4074, 86.0, True),
    ("南京", "南京", "CN", "", "L3", 32.0603, 118.7969, 88.0, False),
    ("天津", "天津", "CN", "", "L3", 39.3434, 117.3616, 86.0, False),
    ("漢口", "武漢 (漢口)", "CN", "", "L3", 30.5928, 114.3055, 84.0, True),
    ("青島", "青島", "CN", "", "L3", 36.0671, 120.3826, 84.0, False),
    ("香港", "香港", "HK", "", "L3", 22.3193, 114.1694, 88.0, False),
    ("台北", "台北", "TW", "", "L3", 25.0330, 121.5654, 86.0, False),
    ("釜山", "釜山", "KR", "", "L3", 35.1796, 129.0756, 84.0, False),
    ("平壌", "平壌", "KP", "", "L3", 39.0392, 125.7625, 84.0, False),
    ("旅順", "旅順 (大連)", "CN", "", "L3", 38.8072, 121.2535, 84.0, True),
    ("ハルビン", "ハルビン", "CN", "", "L3", 45.8038, 126.5350, 84.0, False),
    ("ウラジオストク", "ウラジオストク", "RU", "", "L3", 43.1155, 131.8855, 84.0, False),
    ("浦塩斯徳", "ウラジオストク", "RU", "", "L3", 43.1155, 131.8855, 82.0, True),
    ("シンガポール", "シンガポール", "SG", "", "L3", 1.3521, 103.8198, 88.0, False),
    ("新嘉坡", "シンガポール", "SG", "", "L3", 1.3521, 103.8198, 84.0, True),
    ("マニラ", "マニラ", "PH", "", "L3", 14.5995, 120.9842, 86.0, False),
    ("ジャワ", "ジャワ島", "ID", "", "L2", -7.6145, 110.7122, 84.0, False),
    ("爪哇", "ジャワ島", "ID", "", "L2", -7.6145, 110.7122, 82.0, True),
    ("太平洋", "太平洋", "INTL", "", "L1", 0.0, -160.0, 80.0, False),
    ("日本海", "日本海", "INTL", "", "L1", 40.0, 135.0, 78.0, False),
    ("大西洋", "大西洋", "INTL", "", "L1", 25.0, -40.0, 78.0, False),
    ("インド洋", "インド洋", "INTL", "", "L1", -20.0, 80.0, 78.0, False),
    ("地中海", "地中海", "INTL", "", "L1", 35.0, 18.0, 78.0, False),
]


def _is_valid_ja_surface(s: str) -> bool:
    if not s or len(s) < 2 or len(s) > 20:
        return False
    if not _RE_JA.search(s):
        return False
    if _RE_HIRAGANA_ONLY.match(s) and len(s) <= 3:
        return False
    if any(ch in s for ch in "()（）[]「」/,、。0123456789"):
        return False
    return True


def _pick_best_ja_name(ja_alts: list[str]) -> str:
    """Prefer Kanji/Katakana Japanese name over hiragana reading."""
    kanji_kata = [a for a in ja_alts if _RE_KANJI_OR_KATA.search(a) and not _RE_HIRAGANA_ONLY.match(a)]
    if kanji_kata:
        # Prefer shortest natural Kanji/Katakana name (usually standard Japanese)
        return sorted(kanji_kata, key=lambda x: (len(x), x))[0]
    return ja_alts[0]


def parse_year(val: object) -> int | None:
    if pd.isna(val):
        return None
    m = re.match(r"(\d{4})", str(val))
    return int(m.group(1)) if m else None


def load_curated() -> list[dict]:
    rows = []
    cur = json.loads(
        (GEOMAP_DIR / "data/gazetteer/curated_modern_literature_aliases.json").read_text(
            encoding="utf-8"
        )
    )
    # Canonical normalization map for curated entries so 東京都/東京, ベルリン etc. unify cleanly
    canon_norm = {
        "東京": "東京都",
        "大阪": "大阪府",
        "京都": "京都府",
    }
    for item in cur["aliases"]:
        canon = canon_norm.get(item["canonical"], item["canonical"])
        rows.append(
            {
                "gaz_id": f"cur:{item['surface']}:{canon}",
                "surface": item["surface"],
                "canonical": canon,
                "country": item["country"],
                "admin1": "東京都" if canon == "東京都" else "",
                "level": item["level"],
                "lat": float(item["lat"]),
                "lon": float(item["lon"]),
                "prominence": 90.0,
                "valid_from": None,
                "valid_to": None,
                "is_historical": bool(item.get("historical", False)),
                "source": "curated",
            }
        )

    for short, full, lat, lon in JP_PREFECTURES:
        prom = 96.0 if short in {"東京", "大阪", "京都"} else 90.0
        for surf in {short, full}:
            rows.append(
                {
                    "gaz_id": f"pref:{full}",
                    "surface": surf,
                    "canonical": full,
                    "country": "JP",
                    "admin1": full,
                    "level": "L2",
                    "lat": lat,
                    "lon": lon,
                    "prominence": prom,
                    "valid_from": 1871,
                    "valid_to": None,
                    "is_historical": False,
                    "source": "jp_pref",
                }
            )

    for surf, canon, country, admin1, level, lat, lon, prom, hist in JP_REGIONS_AND_EXTRA:
        rows.append(
            {
                "gaz_id": f"extra:{surf}:{canon}",
                "surface": surf,
                "canonical": canon,
                "country": country,
                "admin1": admin1,
                "level": level,
                "lat": lat,
                "lon": lon,
                "prominence": prom,
                "valid_from": None,
                "valid_to": None,
                "is_historical": hist,
                "source": "curated_anchor",
            }
        )
    return rows


def load_geoshape() -> list[dict]:
    df = pd.read_csv(RAW_DIR / "geoshape_city.csv", low_memory=False)
    rows = []
    for r in df.itertuples(index=False):
        if pd.isna(r.latitude) or pd.isna(r.longitude):
            continue
        body = str(r.body).strip() if pd.notna(r.body) else ""
        suffix_raw = str(r.suffix).strip() if pd.notna(r.suffix) else ""
        suffixes = [s for s in suffix_raw.split("/") if s]
        pref = str(r.prefname).split("/")[0] if pd.notna(r.prefname) else ""
        is_tokyo_ward = ("東京" in str(r.prefname)) and ("区" in suffixes)
        is_city = ("市" in suffixes) or ("政令指定都市" in str(r.ne_class))
        is_ward = "区" in suffixes
        is_town = "町" in suffixes

        if is_tokyo_ward:
            prom = 76.0
        elif is_city:
            prom = 72.0
        elif is_ward:
            prom = 66.0
        elif is_town:
            prom = 52.0
        else:
            prom = 40.0

        vfrom = parse_year(r.valid_from)
        vto = parse_year(r.valid_to)
        is_hist = vto is not None

        canonical = f"{body}{suffixes[0]}" if suffixes else body
        surfaces = set()
        if suffixes:
            for suf in suffixes:
                surfaces.add(f"{body}{suf}")
        if len(body) >= 2:
            surfaces.add(body)
        if pd.notna(r.body_variants):
            for v in str(r.body_variants).split("/"):
                v = v.strip()
                if len(v) >= 2:
                    surfaces.add(v)
                    if suffixes:
                        surfaces.add(f"{v}{suffixes[0]}")

        for surf in surfaces:
            if not _is_valid_ja_surface(surf):
                continue
            rows.append(
                {
                    "gaz_id": f"gs:{r.entry_id}",
                    "surface": surf,
                    "canonical": f"{canonical} ({pref})" if pref else canonical,
                    "country": "JP",
                    "admin1": pref,
                    "level": "L3",
                    "lat": float(r.latitude),
                    "lon": float(r.longitude),
                    "prominence": prom,
                    "valid_from": vfrom,
                    "valid_to": vto,
                    "is_historical": is_hist,
                    "source": "geoshape_city",
                }
            )
    return rows


def load_geonames_world() -> list[dict]:
    rows = []
    with zipfile.ZipFile(RAW_DIR / "geonames_cities15000.zip") as zf:
        lines = zf.read("cities15000.txt").decode("utf-8").splitlines()
    for ln in lines:
        cols = ln.split("\t")
        if len(cols) < 15:
            continue
        gid, name, _, alts, lat, lon, fclass, fcode, cc = (
            cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7], cols[8]
        )
        if cc == "JP":
            continue
        pop = int(cols[14]) if cols[14].isdigit() else 0
        ja_alts = [a.strip() for a in alts.split(",") if _is_valid_ja_surface(a.strip())]
        if not ja_alts:
            continue
        best_ja = _pick_best_ja_name(ja_alts)
        prom = 45.0 + min(35.0, math.log10(max(pop, 1000)) * 5.0)
        if fcode == "PPLC":
            prom += 8.0
        for surf in set(ja_alts):
            rows.append(
                {
                    "gaz_id": f"gnw:{gid}",
                    "surface": surf,
                    "canonical": f"{best_ja} ({cc})",
                    "country": cc,
                    "admin1": cc,
                    "level": "L3",
                    "lat": float(lat),
                    "lon": float(lon),
                    "prominence": round(min(89.0, prom), 1),
                    "valid_from": None,
                    "valid_to": None,
                    "is_historical": False,
                    "source": "geonames_world",
                }
            )
    return rows


def load_geonames_jp() -> list[dict]:
    rows = []
    keep_classes = {"P", "T", "H", "S", "A"}
    with zipfile.ZipFile(RAW_DIR / "geonames_JP.zip") as zf:
        lines = zf.read("JP.txt").decode("utf-8").splitlines()

    for ln in lines:
        cols = ln.split("\t")
        if len(cols) < 15:
            continue
        gid, name, _, alts, lat, lon, fclass, fcode, cc, _, adm1_code = (
            cols[0], cols[1], cols[2], cols[3], cols[4], cols[5], cols[6], cols[7], cols[8], cols[9], cols[10]
        )
        if fclass not in keep_classes:
            continue
        if fclass == "S" and fcode not in {"RSTN", "TMPL", "SHRN", "CSTL", "BDG", "PRK", "SPA"}:
            continue
        ja_alts = [a.strip() for a in alts.split(",") if _is_valid_ja_surface(a.strip())]
        if not ja_alts:
            continue
        pop = int(cols[14]) if cols[14].isdigit() else 0
        pref = GEONAMES_JP_ADM1.get(adm1_code, "")
        best_ja = _pick_best_ja_name(ja_alts)

        if fclass == "A":
            level = "L3"
            prom = 55.0
        elif fclass == "P":
            level = "L3" if pop >= 30000 else "L4"
            prom = 48.0 + min(24.0, math.log10(max(pop, 100)) * 4.0)
        elif fclass in {"T", "H"}:
            level = "L4"
            prom = 54.0
        else:
            level = "L4"
            prom = 50.0

        canon = f"{best_ja} ({pref})" if pref else f"{best_ja} ({name})"
        for surf in set(ja_alts):
            rows.append(
                {
                    "gaz_id": f"gnjp:{gid}",
                    "surface": surf,
                    "canonical": canon,
                    "country": "JP",
                    "admin1": pref,
                    "level": level,
                    "lat": float(lat),
                    "lon": float(lon),
                    "prominence": round(prom, 1),
                    "valid_from": None,
                    "valid_to": None,
                    "is_historical": False,
                    "source": "geonames_jp",
                }
            )
    return rows


def load_wikidata_provinces() -> list[dict]:
    rows = []
    data = json.loads((RAW_DIR / "wikidata_jp_old_provinces.json").read_text(encoding="utf-8"))
    seen = set()
    for b in data["results"]["bindings"]:
        coord = b.get("coord", {}).get("value", "")
        m = _RE_WKT_POINT.search(coord)
        if not m:
            continue
        lon, lat = float(m.group(1)), float(m.group(2))
        label = b.get("itemLabel", {}).get("value", "")
        alt = b.get("altLabel", {}).get("value", "")
        qid = b["item"]["value"].rsplit("/", 1)[-1]
        cands = {label}
        if alt:
            cands.add(alt)
        if label.endswith("国") and len(label) >= 3:
            cands.add(label[:-1])
        for surf in cands:
            if not _is_valid_ja_surface(surf):
                continue
            key = (qid, surf)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "gaz_id": f"wd:{qid}",
                    "surface": surf,
                    "canonical": label,
                    "country": "JP",
                    "admin1": label,
                    "level": "L2",
                    "lat": lat,
                    "lon": lon,
                    "prominence": 74.0,
                    "valid_from": 700,
                    "valid_to": 1871,
                    "is_historical": True,
                    "source": "wikidata_province",
                }
            )
    return rows


def load_wikidata_countries() -> list[dict]:
    rows = []
    data = json.loads((RAW_DIR / "wikidata_world_countries_ja.json").read_text(encoding="utf-8"))
    seen = set()
    for b in data["results"]["bindings"]:
        coord = b.get("coord", {}).get("value", "")
        m = _RE_WKT_POINT.search(coord)
        if not m:
            continue
        lon, lat = float(m.group(1)), float(m.group(2))
        label = b.get("itemLabel", {}).get("value", "")
        alt = b.get("altLabel", {}).get("value", "")
        iso2 = b.get("iso2", {}).get("value", "")
        qid = b["item"]["value"].rsplit("/", 1)[-1]
        for surf in {label, alt}:
            if not _is_valid_ja_surface(surf):
                continue
            key = (qid, surf)
            if key in seen:
                continue
            seen.add(key)
            rows.append(
                {
                    "gaz_id": f"wdc:{qid}",
                    "surface": surf,
                    "canonical": label,
                    "country": iso2 or "INTL",
                    "admin1": "",
                    "level": "L1",
                    "lat": lat,
                    "lon": lon,
                    "prominence": 82.0 if iso2 else 68.0,
                    "valid_from": None,
                    "valid_to": None,
                    "is_historical": not bool(iso2),
                    "source": "wikidata_country",
                }
            )
    return rows


def main() -> None:
    all_rows = []
    for name, fn in [
        ("curated", load_curated),
        ("geoshape_city", load_geoshape),
        ("geonames_world", load_geonames_world),
        ("geonames_jp", load_geonames_jp),
        ("wikidata_province", load_wikidata_provinces),
        ("wikidata_country", load_wikidata_countries),
    ]:
        part = fn()
        print(f"Loaded {name:18s}: {len(part):7,d} entries")
        all_rows.extend(part)

    df = pd.DataFrame(all_rows)
    source_rank = {
        "curated": 7,
        "jp_pref": 6,
        "curated_anchor": 6,
        "wikidata_province": 5,
        "geoshape_city": 4,
        "geonames_world": 3,
        "wikidata_country": 2,
        "geonames_jp": 1,
    }
    df["_src_rank"] = df["source"].map(source_rank).fillna(0)

    # 1. Deduplicate L1 countries per (surface, country) keeping curated/highest prominence
    l1_mask = df["level"] == "L1"
    df_l1 = (
        df[l1_mask]
        .sort_values(["prominence", "_src_rank"], ascending=[False, False])
        .drop_duplicates(subset=["surface", "country"], keep="first")
    )
    l1_major_surfaces = set(df_l1[df_l1["prominence"] >= 82.0]["surface"])

    df_other = df[~l1_mask].copy()
    df_other = df_other[
        ~(df_other["surface"].isin(l1_major_surfaces) & (df_other["prominence"] < 80.0))
    ]
    df = pd.concat([df_l1, df_other], ignore_index=True)

    # 2. Deduplicate near-identical (surface, 0.15-deg grid ~15km) preferring higher prominence & curated/geoshape
    df["lat_r"] = (df["lat"] / 0.15).round()
    df["lon_r"] = (df["lon"] / 0.15).round()
    df = df.sort_values(["prominence", "_src_rank"], ascending=[False, False]).drop_duplicates(
        subset=["surface", "lat_r", "lon_r"], keep="first"
    )
    df = df.drop(columns=["lat_r", "lon_r", "_src_rank"]).reset_index(drop=True)

    df.to_parquet(OUT_PARQUET, index=False)
    print(f"\nProduction Gazetteer saved -> {OUT_PARQUET}")
    print(f"Total entries: {len(df):,} | Unique surfaces: {df['surface'].nunique():,}")
    jp_df = df[df["country"] == "JP"]
    print(f"JP admin1 filled: {(jp_df['admin1'].astype(str).str.len() > 0).mean()*100:.1f}%")
    print("\nSample check (桜木町, 小川町, ベルリン):")
    for s in ["桜木町", "小川町", "ベルリン", "日本橋"]:
        print(f"  {s}:", df[df["surface"] == s][["canonical", "admin1", "prominence", "source"]].head(3).to_dict("records"))


if __name__ == "__main__":
    main()
