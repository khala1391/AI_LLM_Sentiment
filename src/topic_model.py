"""BERTopic wrapper with keyword-based fallback."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

_KEYWORD_TOPICS: dict[str, list[str]] = {
    "คุณภาพสินค้า": ["คุณภาพ", "วัสดุ", "ทนทาน", "แตก", "พัง", "เสีย", "ตำหนิ", "สมบูรณ์", "ตรงปก", "ดีไซน์", "สี"],
    "การจัดส่ง": ["ส่ง", "จัดส่ง", "ขนส่ง", "รอ", "ช้า", "เร็ว", "พัสดุ", "แทร็ก", "หาย", "สถานะ"],
    "บรรจุภัณฑ์": ["กล่อง", "บรรจุ", "แพ็ค", "ห่อ", "บุบ", "สวยงาม", "ของขวัญ", "โบว์", "ฟอง"],
    "ราคาและโปรโมชั่น": ["ราคา", "แพง", "ถูก", "คุ้ม", "ค่าส่ง", "ประหยัด", "โปรโมชั่น", "ส่วนลด", "แฟลชเซล"],
    "บริการลูกค้า": ["บริการ", "พนักงาน", "แก้ปัญหา", "ตอบ", "call", "โทร", "แอดมิน", "เจ้าหน้าที่", "รับประกัน"],
    "แอปและเว็บ": ["แอป", "เว็บ", "ระบบ", "ล็อกอิน", "ชำระเงิน", "ค้าง", "ล่ม", "โหลด", "ui", "ฟีเจอร์"],
}


class TopicModeler:
    """BERTopic-based topic modeler with keyword-fallback."""

    def __init__(
        self,
        embedding_model: str = "paraphrase-multilingual-MiniLM-L12-v2",
        min_topic_size: int = 5,
        save_path: str = "models/bertopic_model",
    ) -> None:
        self.embedding_model_name = embedding_model
        self.min_topic_size = min_topic_size
        self.save_path = Path(save_path)
        self._model = None

    def fit_transform(self, texts: List[str]) -> Tuple[List[int], List[str], List[str]]:
        """Fit model on texts and return (topic_ids, topic_labels, topic_keywords)."""
        if self.save_path.exists() and any(self.save_path.iterdir()):
            try:
                return self._load_and_transform(texts)
            except Exception:
                pass

        try:
            return self._fit_bertopic(texts)
        except Exception:
            return self._fallback(texts)

    def transform(self, texts: List[str]) -> Tuple[List[int], List[str], List[str]]:
        """Transform new texts using a previously fitted model."""
        if self._model is not None:
            return self._transform_with_model(texts, self._model)
        if self.save_path.exists():
            try:
                return self._load_and_transform(texts)
            except Exception:
                pass
        return self._fallback(texts)

    def _fit_bertopic(self, texts: List[str]) -> Tuple[List[int], List[str], List[str]]:
        from bertopic import BERTopic
        from sentence_transformers import SentenceTransformer

        embedding_model = SentenceTransformer(self.embedding_model_name)
        model = BERTopic(
            embedding_model=embedding_model,
            min_topic_size=self.min_topic_size,
            verbose=False,
            calculate_probabilities=False,
        )
        topics, _ = model.fit_transform(texts)
        self._model = model

        self.save_path.mkdir(parents=True, exist_ok=True)
        model.save(str(self.save_path), serialization="pickle", save_ctfidf=True)

        return self._format(topics, model)

    def _load_and_transform(self, texts: List[str]) -> Tuple[List[int], List[str], List[str]]:
        from bertopic import BERTopic

        model = BERTopic.load(str(self.save_path))
        self._model = model
        topics, _ = model.transform(texts)
        return self._format(topics, model)

    def _transform_with_model(self, texts: List[str], model) -> Tuple[List[int], List[str], List[str]]:
        topics, _ = model.transform(texts)
        return self._format(topics, model)

    def _format(self, topics: List[int], model) -> Tuple[List[int], List[str], List[str]]:
        label_map: dict[int, str] = {}
        kw_map: dict[int, str] = {}

        for row in model.get_topic_info().itertuples():
            tid = row.Topic
            if tid == -1:
                label_map[tid] = "อื่นๆ"
                kw_map[tid] = ""
            else:
                words = model.get_topic(tid) or []
                kws = [w for w, _ in words[:5]]
                label_map[tid] = f"{', '.join(kws[:2])}" if kws else f"Topic {tid}"
                kw_map[tid] = ", ".join(kws)

        # Resolve outlier (-1) to most common non-outlier topic
        non_outlier = [t for t in topics if t != -1]
        fallback_tid = max(set(non_outlier), key=non_outlier.count) if non_outlier else 0

        ids, labels, kws = [], [], []
        for t in topics:
            resolved = t if t != -1 else fallback_tid
            ids.append(resolved)
            labels.append(label_map.get(resolved, f"Topic {resolved}"))
            kws.append(kw_map.get(resolved, ""))

        return ids, labels, kws

    def _fallback(self, texts: List[str]) -> Tuple[List[int], List[str], List[str]]:
        """Keyword-based topic assignment — no external dependencies required."""
        topic_names = list(_KEYWORD_TOPICS.keys())
        ids, labels, kws = [], [], []

        for text in texts:
            t = str(text).lower()
            best_id, best_name, best_kw, best_score = len(topic_names), "อื่นๆ", "", 0

            for idx, (name, keywords) in enumerate(_KEYWORD_TOPICS.items()):
                score = sum(1 for kw in keywords if kw in t)
                if score > best_score:
                    best_score = score
                    best_id = idx
                    best_name = name
                    best_kw = ", ".join(keywords[:5])

            ids.append(best_id)
            labels.append(best_name)
            kws.append(best_kw)

        return ids, labels, kws
