"""Prototype multi-stage literary geoparser (NER + Gazetteer + Ruby + Spatial Disambiguation + Role Tagging + LLM Routing)."""

from __future__ import annotations

import json
import math
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import ahocorasick
import pandas as pd
import spacy

GEOMAP_DIR = Path("/Users/hiro/Documents/Novels/Aozora_project/aozora_geomap")
GAZ_PATH = GEOMAP_DIR / "data/gazetteer/unified_gazetteer.parquet"

GEO_LABELS = {
    "Country", "Province", "City", "District", "GPE_Other",
    "Continental_Region", "Domestic_Region", "Region_Other", "Location_Other",
    "Mountain", "Island", "River", "Lake", "Sea", "Bay", "Natural_Object_Other",
    "Station", "Airport", "Port", "Road", "Bridge", "Park", "GPE", "LOC", "FAC",
}

# Suffixes strongly indicating a person or shop/org rather than a location
PERSON_FOLLOW_RE = re.compile(
    r"^(?:さん|君|氏|殿|先生|様|ちゃん|夫人|夫婦|嬢|老|翁|婆|屋|商店|組|家|派|流|教授|博士|警部|巡査|刑事|大佐|少佐|中尉|大尉|将軍|伯爵|男爵|子爵|侯爵)"
)
DERIVED_FOLLOW_RE = re.compile(
    r"^(?:っ子|風|前|焼|焼き|芋|海老|カステラ|人形|言葉|弁|訛|訛り|語|人|兵|軍|艦|船|製|産|物|式|調|流|生れ|生まれ|育ち|出身)"
)
GEO_SUFFIX_RE = re.compile(r"(?:都|道|府|県|市|区|町|村|郡|国|川|河|山|岳|峠|島|湾|海|湖|駅|橋|港|坂|街道|温泉|公園|寺|神社|城|岬|半島|海峡|停車場)$")
# Prefixes right before surface indicating non-place (e.g., お銚子 = sake flask)
NON_GEO_PREFIX_SURFACES = {"銚子", "江戸"}  # お銚子 -> reject; お江戸 -> keep!
HONORIFIC_O_REJECT_RE = re.compile(r"(?:お|御)$")
COMPOUND_ADDR_RE = re.compile(r"^(.{2,3}[都道府県])(.{2,6}[市区町村郡])$")

# Setting (narrative presence/movement) vs Mention (reference/metaphor) verb/context patterns
SETTING_VERBS = {
    "行く", "来る", "着く", "発つ", "帰る", "住む", "暮らす", "居る", "いる", "ある",
    "歩く", "通る", "出る", "入る", "降りる", "乗る", "泊まる", "立つ", "座る", "眺める",
    "渡る", "向かう", "戻る", "赴く", "寄る", "辿る", "たどる", "逃げる", "落ちる",
    "歩く", "散歩", "滞在", "上京", "帰郷", "下る", "登る", "越える", "過ぎる", "引き返す",
    "住まう", "暮す", "訪ねる", "訪れる", "見物", "遊ぶ", "働く", "勤める", "通う",
}
MENTION_CUES_RE = re.compile(
    r"(?:のよう|みたい|ような|らしく|出身|生れ|生まれ|育ち|という|と聞く|聞いた|の話|の噂|の新聞|の雑誌|から手紙|の手紙|を思い出|思い出し|行ってみたい|行きたい|憧れ|憧れる|昔|歴史|物語|伝説|戦争|土産|名物)"
)
NON_GEO_RUBY_RE = re.compile(r"^(?:メートル|センチ|ミリ|キロ|ヤード|フィート|マイル|ポンド|ドル|フラン|マーク|シリング)$")

# High-risk Japanese surnames/common words that frequently collide with place names
HIGH_RISK_SURNAME_WORDS = {
    "山口", "山田", "中村", "中島", "中野", "大島", "大野", "丸山", "新田", "馬場",
    "石川", "秋田", "小林", "高橋", "田中", "佐藤", "鈴木", "伊藤", "伊東", "渡辺",
    "山本", "加藤", "吉田", "佐々木", "松本", "井上", "木村", "林", "清水", "山崎",
    "池田", "阿部", "森", "橋本", "山下", "前田", "藤田", "小川", "岡田", "長谷川",
    "村上", "近藤", "石井", "斉藤", "坂本", "遠藤", "青木", "藤井", "西村", "福田",
    "太田", "三浦", "藤原", "岡本", "松田", "中川", "原田", "小野", "田村", "竹内",
    "金子", "和田", "中山", "石田", "上田", "森田", "原", "柴田", "酒井", "工藤",
    "横山", "宮崎", "宮本", "内田", "高木", "安藤", "谷口", "今井",
    "河野", "藤本", "村田", "武田", "上野", "杉山", "増田", "平野", "大塚", "千葉",
    "久保", "松井", "小山", "松村", "小幡", "古賀", "石山", "明智", "戸塚", "足利",
    "世良田", "新町", "本町", "中央", "栄町", "横手", "白馬", "飛鳥", "桂", "大路",
    "白鳥", "一条", "大熊", "羽田", "瀬戸", "住田", "高野", "白河", "小倉", "大津",
    # Common-noun / literary-idiom collisions found in Step 4 error analysis
    "甲斐", "日光", "石垣", "出水", "観音", "北斗", "都", "北海", "南海", "中間",
    "金山", "大町", "古川", "小川町", "桜木町", "青山", "角屋", "升屋", "四五町",
    "始終川", "藍大島", "大河", "天の川", "あまのがわ",
}

# Reading hints for famous homonyms (surface -> {reading_prefix: preferred_admin1_or_canonical_substr})
HOMONYM_RUBY_HINTS = {
    "日本橋": {"にほんばし": "東京", "にっぽんばし": "大阪"},
    "上野": {"うえの": "東京", "こうずけ": "上野国", "かうづけ": "上野国"},
    "府中": {"ふちゅう": "東京"},
    "大坂": {"おおさか": "大阪"},
}


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(min(1.0, math.sqrt(a)))


class GazetteerIndex:
    def __init__(self, parquet_path: Path = GAZ_PATH) -> None:
        self.df = pd.read_parquet(parquet_path)
        self.by_surface: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in self.df.to_dict("records"):
            self.by_surface[rec["surface"]].append(rec)

        # Build high-precision Aho-Corasick automaton for curated/historical/major places
        # so literary Meiji/Taisho names missed by GiNZA (e.g. 伯林, 独逸, 普魯西, 須原, 馬籠) are recalled.
        self.automaton = ahocorasick.Automaton()
        added = 0
        for surf, cands in self.by_surface.items():
            if len(surf) < 2:
                continue
            if surf in HIGH_RISK_SURNAME_WORDS:
                continue
            top = cands[0]  # sorted by prominence desc
            is_recall_target = (
                top["source"] in {"curated", "curated_anchor", "jp_pref", "wikidata_province"}
                or (top["source"] == "geoshape_city" and top["prominence"] >= 70.0)
                or (top["source"] == "geonames_world" and top["prominence"] >= 76.0)
            )
            if is_recall_target:
                self.automaton.add_word(surf, surf)
                added += 1
        self.automaton.make_automaton()
        self.automaton_size = added

    def lookup(self, surface: str) -> list[dict[str, Any]]:
        if surface in self.by_surface:
            return self.by_surface[surface]
        # Compound Prefecture + City/Ward/Town (e.g. 千葉県船橋市 -> 船橋市 in 千葉県)
        m_comp = COMPOUND_ADDR_RE.match(surface)
        if m_comp:
            pref, muni = m_comp.group(1), m_comp.group(2)
            sub_cands = self.by_surface.get(muni) or self.by_surface.get(muni[:-1], [])
            # Prefer geoshape_city / official admin1 match
            filtered = [c for c in sub_cands if pref[:2] in str(c.get("admin1", ""))]
            if filtered:
                return sorted(filtered, key=lambda c: (c["source"] != "geoshape_city", -c["prominence"]))
            if sub_cands:
                return sorted(sub_cands, key=lambda c: (c["source"] != "geoshape_city", -c["prominence"]))
        # Fallback: strip trailing 都/道/府/県/市/区/町/村/国 if not directly found
        if len(surface) >= 3 and surface[-1] in "都府県市区町村国":
            base = surface[:-1]
            if base in self.by_surface:
                return self.by_surface[base]
        return []


def load_ginza():
    try:
        return spacy.load("ja_ginza")
    except Exception:
        return spacy.load(
            "ja_ginza",
            config={"components": {"compound_splitter": {"split_mode": "A"}}},
        )


def split_chunks_with_offsets(text: str, max_chars: int = 800) -> list[tuple[int, str]]:
    """Split text into chunks while preserving exact character start offsets."""
    chunks: list[tuple[int, str]] = []
    pos = 0
    for para in text.split("\n"):
        para_len = len(para)
        if para.strip():
            if para_len <= max_chars:
                chunks.append((pos, para))
            else:
                sub_start = 0
                cur_len = 0
                for m in re.finditer(r"[^。]*。|[^。]+$", para):
                    seg = m.group(0)
                    if cur_len > 0 and cur_len + len(seg) > max_chars:
                        chunks.append((pos + sub_start, para[sub_start : sub_start + cur_len]))
                        sub_start = m.start()
                        cur_len = len(seg)
                    else:
                        cur_len += len(seg)
                if cur_len > 0:
                    chunks.append((pos + sub_start, para[sub_start : sub_start + cur_len]))
        pos += para_len + 1
    return chunks


def _get_ruby_at(ruby_spans: list[dict], start: int, end: int) -> str:
    readings = []
    for s in ruby_spans:
        if s["end"] <= start:
            continue
        if s["start"] >= end:
            break
        readings.append(s["reading"])
    return "".join(readings)


def _is_kanji(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def _is_katakana(ch: str) -> bool:
    return "\u30a0" <= ch <= "\u30ff" or ch == "ー"


def _boundary_ok(text: str, start: int, end: int) -> bool:
    """Prevent partial substring match inside a longer Kanji or Katakana word."""
    surf = text[start:end]
    if start > 0:
        prev = text[start - 1]
        if _is_kanji(surf[0]) and _is_kanji(prev):
            return False
        if _is_katakana(surf[0]) and _is_katakana(prev):
            return False
    if end < len(text):
        nxt = text[end]
        if _is_kanji(surf[-1]) and _is_kanji(nxt):
            return False
        if _is_katakana(surf[-1]) and _is_katakana(nxt):
            return False
    return True


def _extract_sentence_context(text: str, start: int, end: int, radius: int = 90) -> str:
    left = max(0, start - radius)
    right = min(len(text), end + radius)
    return text[left:right].replace("\n", " ")


def _classify_mention_role(
    context: str,
    after_text: str,
    head_lemma: str,
    following_particle: str,
    is_derived: bool,
) -> tuple[str, float]:
    """Classify into 'setting' (actual location/movement) vs 'mention' (reference/metaphor)."""
    if is_derived:
        return "mention", 0.90
    if MENTION_CUES_RE.search(context):
        return "mention", 0.80
    if following_particle in {"へ", "に", "で", "から", "まで", "を"} and head_lemma in SETTING_VERBS:
        return "setting", 0.85
    if re.match(r"^(?:へ|に|で|から|まで)(?:行|来|着|帰|住|暮|居|歩|出|入|泊|立|向|戻|下|登|寄|渡|越|通|赴|下宿|疎開|滞在|上京|帰郷)", after_text):
        return "setting", 0.85
    if re.match(r"^の(?:町|街|村|駅|港|宿|川|山|橋|通|坂|方|辺|あたり|郊外|下宿|家|宿屋|茶屋|バー|酒場|病院|学校|公園|裏|通り|横丁|別荘|アパート|ホテル|停車場|岸|河岸)", after_text):
        return "setting", 0.78
    if re.match(r"^(?:で|に|へ|から|まで)", after_text) and any(v in context for v in ("行った", "来た", "帰った", "着いた", "住んで", "歩いて", "向かった", "下宿", "泊まった", "出かけた", "降りた", "渡った", "暮らして")):
        return "setting", 0.74
    return "mention", 0.55


def process_work(
    work_json: dict[str, Any],
    nlp,
    gaz: GazetteerIndex,
) -> dict[str, Any]:
    text: str = work_json["text"]
    ruby_spans: list[dict] = work_json.get("ruby_spans", [])
    work_year: int | None = work_json.get("work_year")

    chunks = split_chunks_with_offsets(text)
    chunk_texts = [c[1] for c in chunks]

    # Pass 1: Run GiNZA and collect both Geo candidates and Person registry
    person_counts = Counter()
    geo_ner_counts = Counter()
    raw_mentions: list[dict[str, Any]] = []
    occupied_spans: list[tuple[int, int]] = []

    for (base_off, chunk_str), doc in zip(chunks, nlp.pipe(chunk_texts, batch_size=32)):
        for ent in doc.ents:
            if ent.label_ in {"Person", "PERSON"}:
                person_counts[ent.text] += 1
            elif ent.label_ in GEO_LABELS:
                s_off = base_off + ent.start_char
                e_off = base_off + ent.end_char
                geo_ner_counts[ent.text] += 1

                # Dependency cues for setting vs mention
                root = ent.root
                head_lemma = root.head.lemma_ if root.head != root else ""
                next_tok = doc[ent.end].text if ent.end < len(doc) else ""

                raw_mentions.append(
                    {
                        "surface": ent.text,
                        "start": s_off,
                        "end": e_off,
                        "source_detector": "ginza",
                        "ner_label": ent.label_,
                        "head_lemma": head_lemma,
                        "next_particle": next_tok,
                    }
                )
                occupied_spans.append((s_off, e_off))

        # Pass 1b: Aho-Corasick recall supplement on the same chunk (for Meiji literary / historical places)
        matches = []
        for end_idx, surf in gaz.automaton.iter(chunk_str):
            s_local = end_idx - len(surf) + 1
            e_local = end_idx + 1
            if not _boundary_ok(chunk_str, s_local, e_local):
                continue
            matches.append((s_local, e_local, surf))
        # Longest-first non-overlapping selection
        matches.sort(key=lambda x: (-(x[1] - x[0]), x[0]))
        for s_local, e_local, surf in matches:
            s_off = base_off + s_local
            e_off = base_off + e_local
            if any(not (e_off <= os_ or s_off >= oe_) for os_, oe_ in occupied_spans):
                continue
            raw_mentions.append(
                {
                    "surface": surf,
                    "start": s_off,
                    "end": e_off,
                    "source_detector": "gaz_recall",
                    "ner_label": "GAZ_MATCH",
                    "head_lemma": "",
                    "next_particle": chunk_str[e_local : e_local + 2],
                }
            )
            occupied_spans.append((s_off, e_off))

    raw_mentions.sort(key=lambda m: m["start"])

    # Pass 2: Geo vs Non-Geo filtering & Gazetteer candidate lookup
    filtered: list[dict[str, Any]] = []
    rejected_stats = Counter()

    for m in raw_mentions:
        surf = m["surface"]
        after = text[m["end"] : m["end"] + 12]
        ruby = _get_ruby_at(ruby_spans, m["start"], m["end"])

        # Rule 1: Ruby disqualifier (e.g., 米《メートル》)
        if ruby and NON_GEO_RUBY_RE.match(ruby):
            rejected_stats["ruby_non_geo"] += 1
            continue

        # Rule 1b: Honorific prefix 'お/御' before common-noun homonyms like お銚子 (sake flask)
        prev_char = text[m["start"] - 1] if m["start"] > 0 else ""
        if prev_char in {"お", "御"} and surf in {"銚子", "国", "城", "宮", "寺", "山", "川", "湯"}:
            rejected_stats["honorific_common_noun"] += 1
            continue

        # Rule 2: Person / shop suffix right after mention
        if PERSON_FOLLOW_RE.match(after):
            rejected_stats["person_suffix"] += 1
            continue

        # Rule 3: Derived / specialty adjective (e.g., 江戸っ子, 英国人)
        is_derived = bool(DERIVED_FOLLOW_RE.match(after))

        # Gazetteer lookup (also try ruby reading if kanji ateji not found)
        cands = gaz.lookup(surf)
        if not cands and ruby:
            cands = gaz.lookup(ruby)

        if not cands:
            if GEO_SUFFIX_RE.search(surf) and m["source_detector"] == "ginza":
                # Keep unregistered/fictional place with geo suffix for separate tracking
                m["status"] = "unregistered_or_fictional"
                m["candidates"] = []
                m["ruby"] = ruby
                m["is_derived"] = is_derived
                filtered.append(m)
            else:
                rejected_stats["not_in_gazetteer"] += 1
            continue

        # Rule 4: Document-level Person vs Geo conflict detection
        p_cnt = person_counts.get(surf, 0)
        g_cnt = geo_ner_counts.get(surf, 0)
        is_high_risk = surf in HIGH_RISK_SURNAME_WORDS

        # Strong person dominance in this work -> reject outright if no spatial cue
        if p_cnt >= 3 and p_cnt >= g_cnt * 1.5 and not re.match(r"^(?:へ|から|まで|県|市|区|町|村)", after):
            rejected_stats["doc_person_dominant"] += 1
            continue

        needs_llm = False
        llm_reasons = []
        if p_cnt >= 1 and (is_high_risk or p_cnt >= g_cnt * 0.3):
            needs_llm = True
            llm_reasons.append(f"person_conflict(P={p_cnt},G={g_cnt})")
        elif is_high_risk and m["source_detector"] == "ginza" and not re.match(r"^(?:県|市|区|町|村|へ|から)", after):
            needs_llm = True
            llm_reasons.append("high_risk_surname")

        m["status"] = "candidate"
        m["candidates"] = cands
        m["ruby"] = ruby
        m["is_derived"] = is_derived
        m["needs_llm"] = needs_llm
        m["llm_reasons"] = llm_reasons
        filtered.append(m)

    # Pass 3: Build Work-level Spatial Anchors (unambiguous high-confidence places)
    anchors: list[tuple[float, float, float]] = []  # (lat, lon, weight)
    for m in filtered:
        if m["status"] != "candidate" or m.get("needs_llm"):
            continue
        cands = m["candidates"]
        if len(cands) == 1 and cands[0]["level"] in {"L2", "L3", "L4"}:
            anchors.append((cands[0]["lat"], cands[0]["lon"], 1.0))
        elif len(cands) >= 2 and (cands[0]["prominence"] - cands[1]["prominence"] >= 18.0) and cands[0]["level"] in {"L2", "L3", "L4"}:
            anchors.append((cands[0]["lat"], cands[0]["lon"], 0.7))

    # Pass 4: Toponym Resolution (Geo vs Geo disambiguation) + Mention Role Tagging
    resolved: list[dict[str, Any]] = []
    for m in filtered:
        ctx = _extract_sentence_context(text, m["start"], m["end"])
        after = text[m["end"] : m["end"] + 12]
        role, role_conf = _classify_mention_role(
            ctx, after, m["head_lemma"], m["next_particle"], m["is_derived"]
        )

        if m["status"] == "unregistered_or_fictional":
            resolved.append(
                {
                    "surface": m["surface"],
                    "start": m["start"],
                    "end": m["end"],
                    "canonical": m["surface"],
                    "level": "UNREG",
                    "country": "",
                    "lat": None,
                    "lon": None,
                    "ruby": m["ruby"],
                    "role": role,
                    "role_conf": role_conf,
                    "source_detector": m["source_detector"],
                    "needs_llm": True,
                    "llm_reasons": ["unregistered_geo_suffix"],
                    "top_candidates": [],
                    "context": ctx,
                }
            )
            continue

        cands = m["candidates"]
        scored = []
        ruby = m["ruby"]
        ruby_hint_target = None
        if m["surface"] in HOMONYM_RUBY_HINTS and ruby:
            for r_pref, target_sub in HOMONYM_RUBY_HINTS[m["surface"]].items():
                if ruby.startswith(r_pref):
                    ruby_hint_target = target_sub
                    break

        for c in cands:
            prom_score = float(c["prominence"])
            # Spatial proximity to work anchors
            if anchors:
                # Top-5 nearest anchors weighted sum -> handles multi-location novels (e.g. Tokyo + Matsuyama)
                dists = sorted(
                    (haversine_km(c["lat"], c["lon"], alat, alon), w)
                    for alat, alon, w in anchors
                )[:5]
                prox = sum(w * math.exp(-d / 45.0) for d, w in dists) / max(
                    sum(w for _, w in dists), 1e-6
                )
                spatial_score = prox * 100.0
            else:
                spatial_score = 50.0

            # Era fit bonus
            era_score = 50.0
            if work_year is not None:
                vf = c.get("valid_from")
                vt = c.get("valid_to")
                if pd.notna(vf) or pd.notna(vt):
                    lo = int(vf) if pd.notna(vf) else 0
                    hi = int(vt) if pd.notna(vt) else 2100
                    era_score = 100.0 if (lo - 5 <= work_year <= hi + 5) else 20.0

            ruby_bonus = 0.0
            if ruby_hint_target and (
                ruby_hint_target in str(c["canonical"]) or ruby_hint_target in str(c["admin1"])
            ):
                ruby_bonus = 40.0

            total_score = 0.45 * prom_score + 0.45 * spatial_score + 0.10 * era_score + ruby_bonus
            scored.append((total_score, c))

        scored.sort(key=lambda x: -x[0])
        best_score, best = scored[0]

        needs_llm = m["needs_llm"]
        llm_reasons = list(m["llm_reasons"])

        if len(scored) >= 2:
            second_score, second = scored[1]
            dist_12 = haversine_km(best["lat"], best["lon"], second["lat"], second["lon"])
            # Skip homonym routing only for unambiguous macro entities (L1 countries, 47 prefectures with high margin, or exact ruby disambiguation)
            is_unambiguous_macro = (
                best["level"] in {"L1", "L2"}
                and best["prominence"] >= 90.0
                and (best_score - second_score) >= 22.0
            )
            has_distinct_homonyms = any(
                haversine_km(best["lat"], best["lon"], c["lat"], c["lon"]) >= 25.0
                for _, c in scored[1:6]
            )
            # Route to LLM aggressively whenever multiple geographically distinct homonyms exist:
            # 1) Any L3/L4 place with >=5 homonymous locations nationwide (e.g., 桜木町, 八幡, 本町, 新町, 清水, 高田, 青山)
            # 2) Any homonym pair >=25km apart with score margin < 22.0 (lowered from 8.0)
            if not ruby_hint_target and not is_unambiguous_macro and has_distinct_homonyms:
                if best["level"] in {"L3", "L4"} and len(cands) >= 5:
                    needs_llm = True
                    llm_reasons.append(f"multi_homonym(n={len(cands)},top={best['canonical']})")
                elif dist_12 >= 25.0 and (best_score - second_score) < 22.0:
                    needs_llm = True
                    llm_reasons.append(f"homonym_tie({best['canonical']} vs {second['canonical']})")

        # Spatial outlier guard for minor L4 GeoNames places (catches missing-homonym bugs like 日吉橋(北海道), 市ヶ谷(千葉県), 馬籠(鹿児島県), 河岸(愛知県))
        if not needs_llm and best["level"] == "L4" and best["source"] == "geonames_jp" and best["prominence"] < 72.0:
            if anchors:
                min_anchor_dist = min(haversine_km(best["lat"], best["lon"], alat, alon) for alat, alon, _ in anchors)
                if min_anchor_dist >= 120.0:
                    needs_llm = True
                    llm_reasons.append(f"spatial_outlier_L4(dist={int(min_anchor_dist)}km,cand={best['canonical']})")
            else:
                needs_llm = True
                llm_reasons.append(f"unanchored_minor_L4({best['canonical']})")

        resolved.append(
            {
                "surface": m["surface"],
                "start": m["start"],
                "end": m["end"],
                "canonical": best["canonical"],
                "level": best["level"],
                "country": best["country"],
                "lat": round(float(best["lat"]), 4),
                "lon": round(float(best["lon"]), 4),
                "ruby": ruby,
                "role": role,
                "role_conf": role_conf,
                "source_detector": m["source_detector"],
                "needs_llm": needs_llm,
                "llm_reasons": llm_reasons,
                "top_candidates": [
                    {
                        "idx": i,
                        "canonical": c["canonical"],
                        "admin1": c["admin1"],
                        "country": c["country"],
                        "level": c["level"],
                        "lat": round(float(c["lat"]), 4),
                        "lon": round(float(c["lon"]), 4),
                        "score": round(sc, 1),
                    }
                    for i, (sc, c) in enumerate(scored[:5])
                ] if needs_llm else [],
                "context": ctx,
                "n_candidates": len(cands),
                "best_score": round(best_score, 1),
            }
        )

    return {
        "work_id": work_json["work_id"],
        "title": work_json["title"],
        "author_name": work_json["author_name"],
        "era": work_json["era"],
        "mentions": resolved,
        "rejected_stats": dict(rejected_stats),
        "n_anchors": len(anchors),
    }


def main() -> None:
    t0 = time.time()
    gaz = GazetteerIndex()
    nlp = load_ginza()
    print(f"Init done in {time.time() - t0:.2f}s | Gazetteer={len(gaz.df):,} (AC recall dict={gaz.automaton_size:,})")

    sample_dir = GEOMAP_DIR / "data/eval/sample_works"
    all_results = []
    tot_mentions = 0
    tot_needs_llm = 0
    tot_setting = 0
    tot_mention_only = 0
    reason_counts = Counter()
    rejected_total = Counter()
    detector_counts = Counter()

    t1 = time.time()
    for p in sorted(sample_dir.glob("*.json")):
        w = json.loads(p.read_text(encoding="utf-8"))
        res = process_work(w, nlp, gaz)
        all_results.append(res)
        rejected_total.update(res["rejected_stats"])

        ms = res["mentions"]
        tot_mentions += len(ms)
        w_llm = sum(1 for x in ms if x["needs_llm"])
        tot_needs_llm += w_llm
        w_set = sum(1 for x in ms if x["role"] == "setting")
        tot_setting += w_set
        tot_mention_only += len(ms) - w_set

        for x in ms:
            detector_counts[x["source_detector"]] += 1
            for r in x["llm_reasons"]:
                reason_counts[r.split("(")[0]] += 1

        top_places = Counter(x["canonical"] for x in ms if not x["needs_llm"]).most_common(6)
        llm_places = Counter(x["surface"] for x in ms if x["needs_llm"]).most_common(4)
        print(
            f"{res['title']:12s} | total={len(ms):4d} | setting={w_set:3d} | llm={w_llm:3d} ({(w_llm/max(len(ms),1))*100:4.1f}%) "
            f"| top: {', '.join(f'{k}({v})' for k,v in top_places)}"
        )
        if llm_places:
            print(f"    -> routed to LLM: {', '.join(f'{k}({v})' for k,v in llm_places)}")

    dt = time.time() - t1
    print(f"\n=== Summary (20 works, {dt:.2f}s) ===")
    print(f"Total extracted mentions : {tot_mentions:,}")
    print(f"  By detector            : {dict(detector_counts)}")
    print(f"  Role tags              : setting={tot_setting:,} ({tot_setting/max(tot_mentions,1)*100:.1f}%), mention={tot_mention_only:,} ({tot_mention_only/max(tot_mentions,1)*100:.1f}%)")
    print(f"  Auto-resolved (rules)  : {tot_mentions - tot_needs_llm:,} ({(1 - tot_needs_llm/max(tot_mentions,1))*100:.1f}%)")
    print(f"  Routed to LLM API      : {tot_needs_llm:,} ({tot_needs_llm/max(tot_mentions,1)*100:.1f}%)")
    print(f"  LLM routing reasons    : {dict(reason_counts)}")
    print(f"  Rule rejections        : {dict(rejected_total)}")

    # Save full prototype output for inspection & error analysis
    out_path = GEOMAP_DIR / "data/eval/proto_20_results.json"
    out_path.write_text(json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved detailed results -> {out_path}")


if __name__ == "__main__":
    main()
