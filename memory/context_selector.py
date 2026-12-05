"""
context_selector.py
Chọn thông tin liên quan từ lịch sử hội thoại và bộ nhớ dài hạn
để tối ưu hóa kích thước ngữ cảnh gửi tới LLM.
"""
from typing import List, Dict, Any, Optional
from core.config import settings
from services.logger import logger


class ContextSelector:
    """
    Lọc và sắp xếp thứ tự ưu tiên các đoạn ngữ cảnh (history + memory)
    dựa trên mức độ liên quan đến câu hỏi hiện tại.
    """

    def __init__(self):
        self.max_history_tokens = int(settings.context_max_history_tokens)
        self.keep_recent = int(settings.context_keep_recent_messages)
        self.max_memory_items = int(settings.context_max_memory_items)

    def select_relevant_history(
        self,
        history: List[Dict[str, Any]],
        query: str,
        max_items: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Chọn các tin nhắn lịch sử liên quan nhất.
        Luôn giữ các tin nhắn gần nhất (keep_recent) và bổ sung các tin
        cũ chứa từ khóa trùng với query.
        """
        if not history:
            return []

        limit = max_items or self.keep_recent
        query_words = [w.lower() for w in query.split() if len(w) > 1]

        # Luôn giữ keep_recent tin cuối cùng
        recent = history[-self.keep_recent:] if len(history) > self.keep_recent else history[:]
        older = history[:-self.keep_recent] if len(history) > self.keep_recent else []

        # Nếu không có từ khóa query, chỉ trả về recent
        if not query_words or not older:
            return recent

        # Tìm các tin cũ có chứa từ khóa query
        scored_older = []
        for msg in older:
            content_lower = msg.get("content", "").lower()
            score = sum(1 for w in query_words if w in content_lower)
            if score > 0:
                scored_older.append((score, msg))

        scored_older.sort(key=lambda x: x[0], reverse=True)
        # Luôn bao gồm các tin cũ khớp từ khóa (quan trọng cho fidelity),
        # không bị giới hạn bởi limit - len(recent).
        selected_older = [msg for _, msg in scored_older]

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
        query_words = [w.lower() for w in query.split() if len(w) > 1]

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
