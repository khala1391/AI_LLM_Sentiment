"""Thai text preprocessing utilities."""
from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser
from typing import Optional

EMOJI_MAP: dict[str, str] = {
    "😊": "ยิ้ม", "😃": "ยิ้ม", "😄": "ยิ้ม", "😁": "ยิ้ม", "🙂": "ยิ้ม",
    "❤️": "หัวใจ", "❤": "หัวใจ", "💖": "หัวใจ", "💕": "หัวใจ", "🥰": "รัก",
    "👍": "ถูกใจ", "👏": "ปรบมือ", "🙏": "ขอบคุณ",
    "😢": "เสียใจ", "😭": "ร้องไห้", "😡": "โกรธ", "😠": "โกรธ",
    "😤": "หัวร้อน", "🤬": "โกรธมาก", "😒": "ไม่พอใจ",
    "⭐": "ดาว", "🌟": "ดาว", "✨": "ดาว",
    "😍": "ชอบมาก", "🎉": "ดีใจ", "🎊": "ดีใจ",
    "👎": "ไม่ถูกใจ", "🚫": "ไม่ดี", "❌": "ผิด",
    "✅": "ถูกต้อง", "💯": "ร้อยเปอร์เซ็นต์",
}


class _HTMLStripper(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.reset()
        self._parts: list[str] = []

    def handle_data(self, d: str) -> None:
        self._parts.append(d)

    def get_text(self) -> str:
        return " ".join(self._parts)


def _strip_html(text: str) -> str:
    s = _HTMLStripper()
    s.feed(text)
    return s.get_text()


def clean_text(
    text: str,
    map_emojis: bool = True,
    remove_html: bool = True,
    min_length: int = 0,
) -> str:
    if not isinstance(text, str):
        return ""

    text = unicodedata.normalize("NFC", text)

    if remove_html:
        text = _strip_html(text)

    if map_emojis:
        for emoji_char, thai_word in EMOJI_MAP.items():
            text = text.replace(emoji_char, f" {thai_word} ")

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Remove non-printable / control characters (keep Thai U+0E00–U+0E7F, ASCII, common punctuation)
    text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", "", text)

    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()

    if min_length and len(text) < min_length:
        return ""

    return text


def word_count(text: str) -> int:
    if not isinstance(text, str):
        return 0
    return len(text.split())


def detect_language(text: str) -> str:
    """Return ISO 639-1 language code, or 'unknown' on failure."""
    try:
        from langdetect import detect
        return detect(text)
    except Exception:
        # Heuristic: if text contains Thai characters, call it 'th'
        if re.search(r"[฀-๿]", text):
            return "th"
        return "unknown"
