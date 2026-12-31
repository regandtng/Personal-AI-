"""
context_retriever.py (nâng cấp)
Truy xuất và tổng hợp ngữ cảnh từ:
- Lịch sử hội thoại ngắn hạn (short-term history)
- Bộ nhớ dài hạn (long-term memory)
- Kết quả giải quyết đại từ/thực thể (entity resolution)

Là điểm truy xuất duy nhất cho pipeline Context Management.
"""
from typing import List, Dict, Any, Optional, Tuple
from database.sqlite_db import db
from memory.memory_manager import memory_manager
from memory.entity_resolver import resolver
from memory.context_selector import selector
from services.logger import logger


class ContextRetriever:
    """
    Truy xuất ngữ cảnh liên quan cho một phiên hội thoại.
    """

    def __init__(self):
        pass

    def get_conversation_context(
        self,
        session_id: str,
        user_query: str,
        history_limit: int = 50,
        memory_limit: int = 6,
        exclude_message_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Trả về dict chứa:
        - history: danh sách tin nhắn đã được chọn/lọc
        - memories: danh sách ký ức dài hạn liên quan
        - entities: kết quả giải quyết đại từ (nếu có)
        - raw_history: toàn bộ lịch sử gốc (để tính toán/tóm tắt sau)
        """
        # 1. Lấy lịch sử từ DB (loại trừ tin nhắn mới vừa lưu nếu có exclude_message_id)
        raw_history = db.get_messages(
            session_id,
            limit=history_limit,
            exclude_message_id=exclude_message_id,
        )
        history = [{"role": m["role"], "content": m["content"]} for m in raw_history]

        # 2. Chọn lịch sử liên quan
        selected_history = selector.select_relevant_history(
            history=history,
            query=user_query,
            max_items=None
        )

        # 3. Truy xuất memory dài hạn
        all_memories = memory_manager.list_all_memories()
        selected_memories = selector.select_relevant_memories(
            memories=all_memories,
            query=user_query,
            max_items=memory_limit
        )

        # 4. Giải quyết đại từ / thực thể
        resolved_message, resolutions = resolver.resolve_pronouns(user_query, history)

        logger.debug(
            f"[ContextRetriever] session={session_id[:8]} | "
            f"history={len(selected_history)}/{len(history)} | "
            f"memories={len(selected_memories)} | "
            f"resolutions={len(resolutions)}"
        )

        return {
            "history": selected_history,
            "raw_history": history,
            "memories": selected_memories,
            "resolved_message": resolved_message,
            "resolutions": resolutions,
            "aggregation_needed": resolver.detect_aggregation(user_query),
            "numbers_found": resolver.extract_numbers(history),
        }

    def get_history(self, session_id: str, limit: int = 30) -> List[Dict[str, str]]:
        """Backward-compatible: lấy lịch sử thuần từ DB."""
        raw = db.get_messages(session_id, limit=limit)
        return [{"role": m["role"], "content": m["content"]} for m in raw]

    def get_memory_context(self, query: str) -> Optional[str]:
        """Backward-compatible: lấy chuỗi ký ức dài hạn liên quan."""
        return memory_manager.get_relevant_memory_context(query)

context_retriever = ContextRetriever()
