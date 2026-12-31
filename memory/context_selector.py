"""
context_selector.py
Chọn thông tin liên quan từ lịch sử hội thoại và bộ nhớ dài hạn
để tối ưu hóa kích thước ngữ cảnh gửi tới LLM.
"""
import re
from typing import List, Dict, Any, Optional
from core.config import settings
from services.logger import logger

VI_QUERY_STOPWORDS = {
    "là", "của", "và", "hoặc", "nhưng", "nếu", "thì", "đã", "đang", "sẽ",
    "tôi", "bạn", "mình", "có", "không", "gì", "nào", "sao", "thế", "vậy",
    "nhé", "nhỉ", "ạ", "cho", "về", "với", "từ", "đến", "ở", "trong", "này", "đó",
}


class ContextSelector:
    """
    Lọc và sắp xếp thứ tự ưu tiên các đoạn ngữ cảnh (history + memory)
    dựa trên mức độ liên quan đến câu hỏi hiện tại.
    """

    def __init__(self):
        self.max_history_tokens = int(settings.context_max_history_tokens)
        self.keep_recent = int(settings.context_keep_recent_messages)
        self.max_memory_items = int(settings.context_max_memory_items)

    @staticmethod
    def _extract_keywords(query: str) -> List[str]:
        tokens = re.findall(r"[^\W_]+", (query or "").lower())
        meaningful = [w for w in tokens if len(w) > 1 and w not in VI_QUERY_STOPWORDS]
        return meaningful if meaningful else [w for w in tokens if len(w) > 1]

    def select_relevant_history(
        self,
        history: List[Dict[str, Any]],
        query: str,
        max_items: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Chọn các tin nhắn lịch sử liên quan nhất.
        Luôn giữ các tin nhắn gần nhất (keep_recent) và bổ sung các tin
        cũ chứa từ khóa trùng với query theo đúng thứ tự thời gian.
        """
        if not history:
            return []

        query_words = self._extract_keywords(query)

        # Luôn giữ keep_recent tin cuối cùng
        recent = history[-self.keep_recent:] if len(history) > self.keep_recent else history[:]
        older = history[:-self.keep_recent] if len(history) > self.keep_recent else []

        # Nếu không có từ khóa query, chỉ trả về recent
        if not query_words or not older:
            return recent

        # Tìm các tin cũ có chứa từ khóa query (giữ index gốc để bảo toàn trình tự thời gian)
        scored_older = []
        for idx, msg in enumerate(older):
            content_lower = msg.get("content", "").lower()
            score = sum(1 for w in query_words if w in content_lower)
            if score > 0:
                scored_older.append((idx, score, msg))

        # Chọn tối đa các tin cũ điểm cao nhất (ưu tiên tin mới hơn nếu đồng điểm), rồi sắp lại theo thời gian
        older_limit = max(1, max_items - len(recent)) if max_items else 16
        scored_older.sort(key=lambda x: (x[1], x[0]), reverse=True)
        top_older = sorted(scored_older[:older_limit], key=lambda x: x[0])
        selected_older = [msg for _, _, msg in top_older]

        # Gộp: older được chọn (đầu) + recent (cuối), giữ thứ tự thời gian
        selected = selected_older + recent
        logger.debug(
            f"[ContextSelector] History selected: {len(selected)}/{len(history)} "
            f"(older={len(selected_older)}, recent={len(recent)})"
        )
        return selected

    def select_relevant_memories(
        self,
        memories: List[Dict[str, Any]],
        query: str,
        max_items: Optional[int] = None,
        fts_ids: Optional[Dict[int, float]] = None,
        entity_terms: Optional[List[str]] = None,
        session_project_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Intelligent Retrieval: xếp hạng đa tiêu chí kết hợp:
        - Độ tương đồng ngữ nghĩa (Semantic Vector)
        - SQLite FTS5 BM25 / từ khóa chính xác
        - Khớp thực thể trong Entity Graph
        - Độ mới (Recency decay) & Độ tin cậy (Confidence)
        - Độ khớp Project Memory
        """
        if not memories:
            return []

        import math
        from datetime import datetime, timezone
        from memory.semantic_store import semantic_store

        limit = max_items or self.max_memory_items
        query_words = self._extract_keywords(query)
        q_vec = semantic_store.encode_local(query)
        fts_map = fts_ids or {}
        ent_terms = [t.lower() for t in (entity_terms or []) if t]
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        scope_proj = (session_project_id or "default").strip() or "default"

        def score(mem: Dict[str, Any]) -> float:
            if mem.get("status", "active") != "active":
                return -10.0

            content = mem.get("content", "")
            keywords = mem.get("keywords", "")
            combined_lower = f"{content} {keywords}".lower()

            # 1. Semantic similarity (0..1)
            blob = mem.get("embedding")
            dim = int(mem.get("embedding_dim") or 0)
            m_vec = semantic_store.deserialize(blob, dim) if blob else None
            if m_vec is None or m_vec.shape != q_vec.shape:
                m_vec = semantic_store.encode_local(f"{content} {keywords}".strip())
            sem_score = semantic_store.cosine_similarity(q_vec, m_vec)

            # 2. FTS5 / exact keyword overlap (0..1)
            mem_id = mem.get("id")
            fts_score = fts_map.get(mem_id, 0.0) if mem_id is not None else 0.0
            if query_words:
                kw_hits = sum(1 for w in query_words if w in combined_lower)
                kw_ratio = min(1.0, kw_hits / max(1, min(len(query_words), 3)))
            else:
                kw_ratio = 0.0
            lexical_score = max(fts_score, kw_ratio)

            # 3. Entity graph hit (0..1)
            entity_score = 1.0 if (ent_terms and any(t in combined_lower for t in ent_terms)) else 0.0

            # 4. Recency decay (0..1)
            recency_score = 0.7
            ts_str = str(mem.get("updated_at") or mem.get("created_at") or "")[:19]
            if ts_str:
                try:
                    dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                    age_days = max(0.0, (now - dt).total_seconds() / 86400.0)
                    recency_score = math.exp(-age_days / 30.0)
                except Exception:
                    pass

            # 5. Confidence & Category/Project priority
            conf = float(mem.get("confidence", 0.85))
            total = (
                0.40 * sem_score
                + 0.22 * lexical_score
                + 0.16 * entity_score
                + 0.12 * recency_score
                + 0.10 * conf
            )

            # Ưu tiên user_profile cốt lõi và dự án khớp scope
            if mem.get("category") == "user_profile":
                total += 0.18
            elif mem.get("category") == "preference" and (sem_score > 0.12 or lexical_score > 0):
                total += 0.08
            if scope_proj not in ("default", "global") and mem.get("project_id") == scope_proj:
                total += 0.15

            return total

        scored = sorted(memories, key=score, reverse=True)
        selected = scored[:limit]
        # Loại bỏ các trường binary nội bộ khỏi object trả về
        clean_selected = [
            {k: v for k, v in m.items() if k not in ("embedding",)}
            for m in selected
        ]
        logger.debug(
            f"[ContextSelector] Intelligent retrieval selected: {len(clean_selected)}/{len(memories)}"
        )
        return clean_selected

    def estimate_tokens(self, text: str) -> int:
        """
        Ước lượng số tokens đơn giản (không dùng tokenizer bên ngoài
        để giữ biệt lập hoàn toàn, chạy offline).
        Quy tắcExperiement: 1 token ≈ 4 ký tự tiếng Việt / Anh.
        """
        if not text:
            return 0
        return max(1, len(text) // 4)

selector = ContextSelector()
