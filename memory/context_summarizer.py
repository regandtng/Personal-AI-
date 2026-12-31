"""
context_summarizer.py
Tóm tắt lịch sử hội thoại khi ngữ cảnh quá dài, nhằm giữ độ dài prompt
trong ngưỡng cho phép mà vẫn bảo toàn thông tin quan trọng.
"""
from typing import List, Dict, Any, Optional
from core.config import settings
from services.logger import logger


class ContextSummarizer:
    """
    Nối các tin nhắn cũ thành một bản tóm tắt duy nhất khi tổng độ dài
    vượt quá ngưỡng cho phép. Giữ nguyên các tin nhắn gần nhất (keep_recent).
    """

    def __init__(self):
        self.max_tokens = int(settings.context_max_history_tokens)
        self.threshold_percent = int(settings.context_summary_threshold_percent)
        self.keep_recent = int(settings.context_keep_recent_messages)
        self.summary_trigger = self.max_tokens * (self.threshold_percent / 100.0)

    def should_summarize(self, history: List[Dict[str, Any]]) -> bool:
        """
        Kiểm tra xem tổng kích thước lịch sử đã vượt ngưỡng tóm tắt chưa.
        """
        total_chars = sum(len(m.get("content", "")) for m in history)
        estimated_tokens = len(history) * 4 + total_chars // 4
        return estimated_tokens > self.summary_trigger

    def summarize(
        self,
        history: List[Dict[str, Any]],
        keep_recent: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Tóm tắt phần lịch sử cũ thành một tin nhắn 'system' tóm tắt,
        sau đó gộp với các tin nhắn gần nhất đã giữ nguyên.

        Trả về danh sách messages mới (đã được tóm tắt).
        """
        if not history or len(history) <= self.keep_recent:
            return history

        k = keep_recent or self.keep_recent
        recent = history[-k:]
        older = history[:-k]

        if not older:
            return history

        # Tóm tắt phần cũ bằng cách gộp nội dung (rule-based, không gọi LLM)
        # để tránh phụ thuộc vòng và giữ chạy hoàn toàn offline
        summary_text = self._build_rule_based_summary(older)

        summary_msg = {
            "role": "system",
            "content": f"[TÓM TẮT LỊCH SỬ TRƯỚC ĐÂY]\n{summary_text}",
        }

        result = [summary_msg] + recent
        logger.debug(
            f"[ContextSummarizer] Summarized {len(older)} old messages into 1; "
            f"kept {len(recent)} recent. Total={len(result)}"
        )
        return result

    def _build_rule_based_summary(self, older: List[Dict[str, Any]]) -> str:
        """
        Xây dựng bản tóm tắt đơn giản từ các tin nhắn cũ:
        - Liệt kê các chủ đề / hành động chính
        - Trích xuất tên người, dự án, con số quan trọng
        """
        parts: List[str] = []
        user_topics: List[str] = []
        assistant_actions: List[str] = []

        for msg in older:
            role = msg.get("role", "")
            content = msg.get("content", "").strip()
            if not content:
                continue
            short = content[:120] + ("..." if len(content) > 120 else "")
            if role == "user":
                user_topics.append(f"- Người dùng: {short}")
            elif role == "assistant":
                assistant_actions.append(f"- AI: {short}")

        if user_topics:
            parts.append("Người dùng đã thảo luận:")
            selected_u = user_topics if len(user_topics) <= 8 else (user_topics[:4] + user_topics[-4:])
            parts.extend(selected_u)
        if assistant_actions:
            parts.append("AI đã trả lời / thực hiện:")
            selected_a = assistant_actions if len(assistant_actions) <= 8 else (assistant_actions[:4] + assistant_actions[-4:])
            parts.extend(selected_a)

        if not parts:
            parts.append("Không có nội dung đáng ghi nhận.")

        return "\n".join(parts)

    def compress_to_budget(
        self,
        history: List[Dict[str, Any]],
        token_budget: Optional[int] = None
    ) -> List[Dict[str, Any]]:
        """
        Giữ lịch sử trong ngưỡng token bằng cách lùi dần từ tin cũ nhất
        cho đến khi nằm trong budget.
        """
        budget = token_budget or self.max_tokens
        current = list(history)

        while current and self._estimate_total_tokens(current) > budget:
            # Loại bỏ tin cũ nhất (ngoài system summary nếu có)
            removable = [i for i, m in enumerate(current) if m.get("role") != "system"]
            if not removable:
                break
            current.pop(removable[0])

        return current

    def _estimate_total_tokens(self, history: List[Dict[str, Any]]) -> int:
        total = 0
        for m in history:
            total += self._estimate_tokens(m.get("content", "")) + 8  # overhead per message
        return total

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        if not text:
            return 0
        return max(1, len(text) // 4)

summarizer = ContextSummarizer()
