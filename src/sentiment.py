"""Thai sentiment analysis — lexicon-based (default) with optional HF transformer."""
from __future__ import annotations

from typing import List, Tuple

# Longer / more-specific phrases first (checked before shorter substrings)
_POSITIVE_WORDS: list[str] = [
    "ยอดเยี่ยมมาก", "ดีเยี่ยม", "ดีมากเลย", "ประทับใจมาก", "เกินความคาดหวัง",
    "เกินคาดมาก", "สุดยอดมาก", "คุ้มค่ามาก", "คุณภาพดีมาก", "บริการดีมาก",
    "ส่งไวมาก", "ส่งเร็วมาก", "ราคาดีมาก", "ชอบมากเลย", "แนะนำเลย",
    "ยอดเยี่ยม", "สุดยอด", "ประทับใจ", "เกินคาด", "คุ้มค่า", "คุ้มมาก",
    "คุณภาพดี", "บริการดี", "ส่งเร็ว", "ส่งไว", "ราคาดี", "ราคาถูก",
    "ราคาเหมาะสม", "ราคาสมเหตุสมผล", "ราคาคุ้มค่า", "ใช้งานง่าย",
    "สะดวกมาก", "ทนทานมาก", "สวยงามมาก", "ดีใจมาก", "พอใจมาก",
    "ดีมาก", "ชอบมาก", "แนะนำ", "ขอบคุณ", "ตรงปก", "ครบถ้วน",
    "สมบูรณ์", "ปลอดภัย", "รวดเร็ว", "ประณีต", "พรีเมียม", "สมราคา",
    "ใช้งานดี", "สวยงาม", "น่ารัก", "สะดวก", "ทนทาน", "คุ้ม",
    "ดี", "โอเค", "ได้เรื่อง", "พอใจ", "ดีใจ", "ชอบ", "สวย",
]

_NEGATIVE_WORDS: list[str] = [
    "แย่มากเลย", "ผิดหวังมากเลย", "ไม่ประทับใจเลย", "ไม่พอใจเลย",
    "เครียดมากเลย", "หัวร้อนมาก", "น่าหงุดหงิดมาก", "หงุดหงิดมาก",
    "ไม่คุ้มค่าเลย", "คุณภาพแย่มาก", "บริการแย่มาก", "ส่งช้ามาก",
    "รอนานมาก", "เสียหายมาก", "ไม่ตรงปกเลย", "โกหกลูกค้า",
    "ราคาแพงเกินไป", "แพงมากเกินไป", "ยุ่งยากมาก", "ผิดหวังมาก",
    "ไม่คุ้มค่า", "ไม่ประทับใจ", "ไม่พอใจ", "คุณภาพแย่", "บริการแย่",
    "ส่งช้า", "รอนาน", "เสียหาย", "ไม่ตรงปก", "โกหก", "โกง",
    "หลอก", "แพงเกิน", "ยุ่งยาก", "ไม่ได้เรื่อง", "ไม่น่าเชื่อถือ",
    "เสียเงินฟรี", "เสียเวลา", "น่าเสียดาย", "น่าเสียใจ", "น่าหงุดหงิด",
    "หงุดหงิด", "เครียด", "รำคาญ", "หัวร้อน", "ผิดหวัง", "แย่",
    "พัง", "เสีย", "แตก", "หัก", "บุบ", "ล่ม", "ค้าง", "ช้า", "แพง",
]

_POS_SORTED = sorted(_POSITIVE_WORDS, key=len, reverse=True)
_NEG_SORTED = sorted(_NEGATIVE_WORDS, key=len, reverse=True)


class SentimentAnalyzer:
    """Fast lexicon-based Thai sentiment analyser."""

    def __init__(self, mode: str = "lexicon") -> None:
        self.mode = mode
        self._hf_pipeline = None

    def _load_hf(self) -> None:
        if self._hf_pipeline is not None:
            return
        from transformers import pipeline
        self._hf_pipeline = pipeline(
            "text-classification",
            model="cardiffnlp/twitter-xlm-roberta-base-sentiment-multilingual",
            top_k=1,
            truncation=True,
            max_length=512,
        )

    def analyze_text(self, text: str) -> Tuple[str, float]:
        """Return (label, confidence) for a single text."""
        if self.mode == "hf_transformer":
            return self._analyze_hf(text)
        return self._analyze_lexicon(text)

    def analyze_batch(self, texts: List[str]) -> List[Tuple[str, float]]:
        if self.mode == "hf_transformer":
            return [self._analyze_hf(t) for t in texts]
        return [self._analyze_lexicon(t) for t in texts]

    def _analyze_lexicon(self, text: str) -> Tuple[str, float]:
        if not isinstance(text, str) or not text.strip():
            return "neutral", 0.50

        pos = sum(1 for w in _POS_SORTED if w in text)
        neg = sum(1 for w in _NEG_SORTED if w in text)
        total = pos + neg

        if total == 0:
            return "neutral", 0.50

        ratio = (pos - neg) / total  # -1 … +1

        if ratio > 0.2:
            conf = min(0.95, 0.60 + abs(ratio) * 0.35)
            return "positive", round(conf, 4)
        elif ratio < -0.2:
            conf = min(0.95, 0.60 + abs(ratio) * 0.35)
            return "negative", round(conf, 4)
        return "neutral", 0.50

    def _analyze_hf(self, text: str) -> Tuple[str, float]:
        if not isinstance(text, str) or not text.strip():
            return "neutral", 0.50
        try:
            self._load_hf()
            result = self._hf_pipeline(text[:512])[0][0]
            raw_label = result["label"].lower()
            score = round(float(result["score"]), 4)
            label_map = {"positive": "positive", "negative": "negative", "neutral": "neutral"}
            label = label_map.get(raw_label, "neutral")
            return label, score
        except Exception:
            return self._analyze_lexicon(text)
