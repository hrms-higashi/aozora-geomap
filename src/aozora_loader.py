"""Aozora Bunko loader that preserves clean text alongside exact-offset ruby annotations."""

from __future__ import annotations

import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_RE_DASH_LINE = re.compile(r"^-{10,}\s*$")
_RE_FOOTER_START = re.compile(
    r"^(?:底本[：:]|翻訳の底本[：:]|底本の親本[：:]|［＃本文終わり］)"
)
_RE_GAIJI_NOTE = re.compile(r"※［＃[^］]*］")
_RE_EDITOR_NOTE = re.compile(r"［＃[^］]*］")

# Match either explicit ｜base《ruby》 or implicit base《ruby》
# In Aozora Bunko without ｜, the base is the preceding run of Kanji (incl. 々ヶ〆〇),
# Katakana, Latin letters, or Hiragana.
_RE_RUBY_EXPLICIT = re.compile(r"｜([^｜《》\n]+)《([^》\n]+)》")
_RE_RUBY_IMPLICIT = re.compile(
    r"([一-龥々ヶ〆〇]+|[ァ-ヶー]+|[A-Za-zＡ-Ｚａ-ｚ]+|[ぁ-ん]+)《([^》\n]+)》"
)


@dataclass
class RubySpan:
    start: int
    end: int
    surface: str
    reading: str


@dataclass
class ParsedWork:
    text: str
    ruby_spans: list[RubySpan]
    encoding: str


def extract_raw_bytes(raw_path: Path) -> bytes:
    """Read raw text bytes from either a .zip archive or a plain .txt file."""
    if raw_path.suffix.lower() == ".zip":
        with zipfile.ZipFile(raw_path, "r") as zf:
            txt_members = [
                m
                for m in zf.namelist()
                if m.lower().endswith(".txt") and not m.startswith("__MACOSX")
            ]
            if not txt_members:
                raise ValueError(f"No .txt file inside zip archive: {raw_path}")
            best = max(txt_members, key=lambda name: zf.getinfo(name).file_size)
            return zf.read(best)
    return raw_path.read_bytes()


def decode_aozora_bytes(
    raw_bytes: bytes,
    encoding_hint: str | None = None,
) -> tuple[str, str]:
    hint_map = {
        "shiftjis": "cp932",
        "shift_jis": "cp932",
        "sjis": "cp932",
        "utf-8": "utf-8",
        "utf8": "utf-8",
        "euc-jp": "euc_jp",
    }
    candidates: list[str] = []
    if encoding_hint:
        mapped = hint_map.get(encoding_hint.strip().lower(), encoding_hint.strip().lower())
        candidates.append(mapped)
    for enc in ["cp932", "shift_jis", "utf-8", "euc_jp"]:
        if enc not in candidates:
            candidates.append(enc)
    for enc in candidates:
        try:
            return raw_bytes.decode(enc), enc
        except (UnicodeDecodeError, LookupError):
            continue
    return raw_bytes.decode("cp932", errors="replace"), "cp932(replace)"


def strip_header_footer(raw_text: str) -> str:
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")

    dash_indices = [
        idx for idx, line in enumerate(lines[:120]) if _RE_DASH_LINE.match(line.strip())
    ]
    if len(dash_indices) >= 2:
        lines = lines[dash_indices[1] + 1 :]

    footer_idx: int | None = None
    for idx in range(len(lines) - 1, -1, -1):
        stripped = lines[idx].strip()
        if _RE_FOOTER_START.match(stripped):
            footer_idx = idx
        elif footer_idx is not None:
            if stripped and not re.match(
                r"^(?:底本|翻訳|入力|校正|初出|※|親本|\d{4}年|青空文庫)", stripped
            ):
                break
    if footer_idx is not None:
        lines = lines[:footer_idx]

    body = "\n".join(lines)
    body = _RE_GAIJI_NOTE.sub("", body)
    body = _RE_EDITOR_NOTE.sub("", body)
    return body


def _parse_line_with_ruby(line: str, base_offset: int) -> tuple[str, list[RubySpan]]:
    """Strip ruby markup from a single line while recording exact character spans."""
    out_chars: list[str] = []
    spans: list[RubySpan] = []
    pos = 0
    n = len(line)
    cur_len = 0

    while pos < n:
        # Check for explicit ruby starting at pos
        if line[pos] == "｜":
            m = _RE_RUBY_EXPLICIT.match(line, pos)
            if m:
                surface, reading = m.group(1), m.group(2)
                start = base_offset + cur_len
                out_chars.append(surface)
                cur_len += len(surface)
                spans.append(RubySpan(start=start, end=start + len(surface), surface=surface, reading=reading))
                pos = m.end()
                continue
            # Stray ｜ without ruby: skip it
            pos += 1
            continue

        # Look ahead for next 《 or ｜
        next_ruby = line.find("《", pos)
        next_bar = line.find("｜", pos)

        if next_ruby == -1 and next_bar == -1:
            chunk = line[pos:]
            out_chars.append(chunk)
            cur_len += len(chunk)
            break

        # If ｜ appears before 《 (or no 《), advance to ｜
        if next_bar != -1 and (next_ruby == -1 or next_bar < next_ruby):
            chunk = line[pos:next_bar]
            out_chars.append(chunk)
            cur_len += len(chunk)
            pos = next_bar
            continue

        # Otherwise next_ruby comes first: handle implicit ruby base before 《
        close_ruby = line.find("》", next_ruby)
        if close_ruby == -1:
            chunk = line[pos:]
            out_chars.append(chunk)
            cur_len += len(chunk)
            break

        prefix = line[pos:next_ruby]
        reading = line[next_ruby + 1 : close_ruby]
        # Find base run at the end of prefix
        m_base = re.search(
            r"([一-龥々ヶ〆〇]+|[ァ-ヶー]+|[A-Za-zＡ-Ｚａ-ｚ]+|[ぁ-ん]+)$", prefix
        )
        if m_base:
            before_base = prefix[: m_base.start()]
            surface = m_base.group(1)
            out_chars.append(before_base)
            cur_len += len(before_base)
            start = base_offset + cur_len
            out_chars.append(surface)
            cur_len += len(surface)
            spans.append(RubySpan(start=start, end=start + len(surface), surface=surface, reading=reading))
        else:
            out_chars.append(prefix)
            cur_len += len(prefix)
        pos = close_ruby + 1

    return "".join(out_chars), spans


def parse_aozora_with_ruby(raw_path: Path, encoding_hint: str | None = None) -> ParsedWork:
    raw_bytes = extract_raw_bytes(raw_path)
    raw_text, enc = decode_aozora_bytes(raw_bytes, encoding_hint=encoding_hint)
    body = strip_header_footer(raw_text)

    cleaned_lines: list[str] = []
    all_spans: list[RubySpan] = []
    offset = 0

    for raw_line in body.split("\n"):
        stripped = raw_line.strip(" \t\u3000")
        if not stripped:
            continue
        line_text, line_spans = _parse_line_with_ruby(stripped, offset)
        line_text = line_text.strip(" \t\u3000")
        if not line_text:
            continue
        cleaned_lines.append(line_text)
        all_spans.extend(line_spans)
        offset += len(line_text) + 1  # +1 for '\n'

    return ParsedWork(
        text="\n".join(cleaned_lines),
        ruby_spans=all_spans,
        encoding=enc,
    )


def build_ruby_lookup(ruby_spans: list[RubySpan]) -> dict[tuple[int, int], str]:
    """Exact span -> reading mapping."""
    return {(s.start, s.end): s.reading for s in ruby_spans}


def find_ruby_for_span(
    ruby_spans: list[RubySpan], start: int, end: int
) -> list[dict[str, Any]]:
    """Return ruby spans overlapping [start, end)."""
    matches = []
    for s in ruby_spans:
        if s.end <= start:
            continue
        if s.start >= end:
            break
        matches.append(
            {"start": s.start, "end": s.end, "surface": s.surface, "reading": s.reading}
        )
    return matches
