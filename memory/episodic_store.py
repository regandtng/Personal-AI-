"""
episodic_store.py
Bộ nhớ Sự kiện theo thời gian (Episodic Memory).
Ghi nhận các mốc: quyết định (decision), sự cố/lỗi (issue),
hoàn thành (milestone), tiến độ dở dang (task_progress),
kèm thực thể tham gia và truy vấn theo thời gian + ngữ nghĩa.
"""
import re
from datetime import datetime, timezone
from typing import List, Dict, Any, Optional, Tuple
from database.sqlite_db import db
from memory.semantic_store import semantic_store, strip_accents
from services.logger import logger


class EpisodicStore:
    """Lưu trữ và truy xuất các sự kiện theo dòng thời gian."""

    EVENT_PATTERNS: List[Tuple[str, Tuple[str, ...], float]] = [
        ("issue", ("phát hiện lỗi", "bị lỗi", "gặp lỗi", "sự cố", "không nhận diện", "bị sai", "crash", "bug"), 0.85),
        ("milestone", ("đã hoàn thành", "hoàn thành", "đã xong", "pass 100%", "thành công", "chạy ổn", "xong rồi"), 0.90),
        ("decision", ("chốt", "quyết định", "chọn phương án", "thống nhất", "áp dụng hướng", "sẽ dùng"), 0.88),
        ("task_progress", ("đang làm", "chưa xong", "đang viết", "đang phát triển", "còn thiếu", "đang test"), 0.78),
    ]

    def extract_and_save(
        self,
        session_id: str,
        user_message: str,
        assistant_reply: str = "",
        project_id: str = "default",
        entities: Optional[List[str]] = None,
    ) -> Optional[int]:
        text = (user_message or "").strip()
        if not text or text.endswith("?") or len(text) < 12:
            return None

        lowered = text.lower()
        matched_type: Optional[str] = None
        importance = 0.7

        for ev_type, keywords, imp in self.EVENT_PATTERNS:
            if any(kw in lowered for kw in keywords):
                matched_type = ev_type
                importance = imp
                break

        if not matched_type:
            return None

        summary = re.sub(r"\s+", " ", text)
        if len(summary) > 220:
            summary = summary[:217] + "..."

        vec = semantic_store.encode_text(summary)
        ep_id = db.add_episode(
            session_id=session_id,
            summary=summary,
            event_type=matched_type,
            project_id=project_id or "default",
            entities=entities or [],
            importance=importance,
            embedding=semantic_store.serialize(vec),
            embedding_dim=int(vec.size),
        )
        logger.debug(f"[EpisodicStore] Saved episode [{matched_type}] id={ep_id}: {summary[:50]}")
        return ep_id

    @staticmethod
    def _time_window_days(query: str) -> Optional[int]:
        q = strip_accents(query or "")
        if "hom nay" in q or "vua nay" in q or "luc nay" in q:
            return 1
        if "hom qua" in q:
            return 3
        if "tuan truoc" in q or "tuan nay" in q or "hom truoc" in q:
            return 14
        if "thang truoc" in q or "thang nay" in q:
            return 45
        return None

    def query_episodes(
        self,
        query: str,
        project_id: Optional[str] = None,
        limit: int = 4,
    ) -> List[Dict[str, Any]]:
        episodes = db.list_episodes(project_id=project_id, limit=60, include_vectors=True)
        if not episodes:
            return []

        max_days = self._time_window_days(query)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        q_vec = semantic_store.encode_text(query)

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ep in episodes:
            # Tính tuổi sự kiện
            age_days = 0.0
            try:
                ts = datetime.strptime(str(ep.get("occurred_at", ""))[:19], "%Y-%m-%d %H:%M:%S")
                age_days = max(0.0, (now - ts).total_seconds() / 86400.0)
            except Exception:
                pass

            if max_days is not None and age_days > max_days:
                continue

            ep_vec = semantic_store.deserialize(ep.get("embedding"), int(ep.get("embedding_dim") or 0))
            if ep_vec is None or ep_vec.shape != q_vec.shape:
                ep_vec = semantic_store.encode_text(ep.get("summary", ""))
            sim = semantic_store.cosine_similarity(q_vec, ep_vec)

            recency = 1.0 / (1.0 + age_days / 7.0)
            total = 0.55 * sim + 0.25 * recency + 0.20 * float(ep.get("importance", 0.7))

            if sim >= 0.08 or max_days is not None:
                clean_ep = {k: v for k, v in ep.items() if k not in ("embedding", "embedding_dim")}
                clean_ep["score"] = round(total, 4)
                scored.append((total, clean_ep))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:limit]]

    @staticmethod
    def format_episodes_context(episodes: List[Dict[str, Any]]) -> str:
        if not episodes:
            return ""
        type_vi = {
            "milestone": "Cột mốc",
            "issue": "Sự cố/Lỗi",
            "decision": "Quyết định",
            "task_progress": "Đang làm",
        }
        lines = []
        for ep in episodes:
            t_label = type_vi.get(ep.get("event_type", "milestone"), "Sự kiện")
            date_str = str(ep.get("occurred_at", ""))[:16]
            lines.append(f"• [{t_label} | {date_str}] {ep['summary']}")
        return "\n".join(lines)


episodic_store = EpisodicStore()
