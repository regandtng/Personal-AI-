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
        max_items: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Lọc và sắp xếp memories theo mức độ khớp với query.
        Ưu tiên user_profile trước, sau đó preference/project/fact.
        """
        if not memories:
            return []

        limit = max_items or self.max_memory_items
        query_words = self._extract_keywords(query)

        def score(mem: Dict[str, Any]) -> int:
            content = (mem.get("content", "") + " " + mem.get("keywords", "")).lower()
            base = 0
            if mem.get("category") == "user_profile":
                base += 10
            elif mem.get("category") == "preference":
                base += 5
            if query_words:
                base += sum(2 for w in query_words if w in content)
            return base

        scored = sorted(memories, key=score, reverse=True)
        selected = scored[:limit]
        logger.debug(
            f"[ContextSelector] Memories selected: {len(selected)}/{len(memories)}"
        )
        return selected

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
