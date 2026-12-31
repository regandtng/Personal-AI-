"""
context_manager.py
Điều phối toàn bộ pipeline quản lý ngữ cảnh (Context Management Pipeline).

Luồng xử lý:
1. ContextRetriever: truy xuất history + memory + giải quyết đại từ
2. ContextSummarizer: tóm tắt nếu context quá dài
3. ToolRouter: kiểm tra xem có cần gọi calculator / tool khác không
4. ContextBuilder: ghép thành prompt cuối cùng gửi LLM
"""
from typing import List, Dict, Any, Optional
from core.config import settings
from memory.context_retriever import context_retriever
from memory.context_selector import selector
from memory.context_summarizer import summarizer
from memory.context_builder import builder
from memory.tool_router import tool_router
from services.logger import logger


class ContextManager:
    """
    Trung tâm điều phối ngữ cảnh cho mỗi lượt chat.
    """

    def __init__(self):
        self.max_history_tokens = int(settings.context_max_history_tokens)
        self.summary_threshold_percent = int(settings.context_summary_threshold_percent)
        self.enable_tool_router = bool(getattr(settings, "context_enable_tool_router", True))

    def build_context(
        self,
        session_id: str,
        user_message: str,
        history_limit: int = 50,
        memory_limit: int = 6,
        exclude_message_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Xây dựng ngữ cảnh hoàn chỉnh cho một lượt hội thoại.

        Trả về dict:
        - messages: danh sách prompt cuối cùng gửi LLM
        - resolved_message: câu hỏi sau khi giải quyết đại từ
        - memories: ký ức dài hạn đã chọn
        - resolutions: ghi chú giải quyết đại từ
        - tool_result: kết quả từ tool (nếu có)
        - aggregation_note: ghi chú yêu cầu tính toán
        - numbers_found: danh sách con số trong ngữ cảnh
        """
        # 1. Truy xuất ngữ cảnh thô
        ctx = context_retriever.get_conversation_context(
            session_id=session_id,
            user_query=user_message,
            history_limit=history_limit,
            memory_limit=memory_limit,
            exclude_message_id=exclude_message_id,
        )

        history = ctx["history"]
        raw_history = ctx["raw_history"]
        memories = ctx["memories"]
        resolved_message = ctx["resolved_message"]
        resolutions = ctx["resolutions"]
        aggregation_needed = ctx["aggregation_needed"]
        numbers_found = ctx["numbers_found"]

        # 2. Tóm tắt nếu lịch sử quá dài và ép vừa ngân sách token của context window
        if summarizer.should_summarize(history):
            history = summarizer.summarize(history)
            logger.debug("[ContextManager] Applied history summarization")

        # 3. Định dạng memory thành chuỗi context & tính ngân sách token còn lại cho history
        memory_context = self._format_memory_context(memories)
        reserved_tokens = (
            selector.estimate_tokens(settings.system_prompt)
            + selector.estimate_tokens(memory_context or "")
            + selector.estimate_tokens(user_message)
            + 512  # Dành sẵn headroom cho output và system notes
        )
        history_budget = max(800, self.max_history_tokens - reserved_tokens)
        history = summarizer.compress_to_budget(history, token_budget=history_budget)

        # 4. Tool Router (calculator, ...)
        tool_result = None
        if self.enable_tool_router:
            tool_result = tool_router.route(resolved_message, {
                "numbers_found": numbers_found,
                "aggregation_needed": aggregation_needed,
            })

        aggregation_note = None
        if aggregation_needed:
            aggregation_note = aggregation_needed
        if tool_result and tool_result.get("tool") == "calculator":
            aggregation_note = f"{aggregation_needed or 'tính toán'} → kết quả: {tool_result['output']}"

        # 5. Xây dựng prompt cuối cùng (luôn giữ nguyên câu hỏi gốc của người dùng để tránh làm méo nghĩa)
        messages = builder.build(
            new_user_message=user_message,
            history=history,
            memory_context=memory_context,
            resolutions=resolutions,
            aggregation_note=aggregation_note,
            numbers=numbers_found,
        )

        return {
            "messages": messages,
            "resolved_message": resolved_message,
            "memories": memories,
            "resolutions": resolutions,
            "tool_result": tool_result,
            "aggregation_note": aggregation_note,
            "numbers_found": numbers_found,
            "history_used": history,
        }

    def _format_memory_context(
        self,
        memories: List[Dict[str, Any]]
    ) -> Optional[str]:
        """
        Định dạng danh sách memory thành chuỗi block cho system prompt.
        """
        if not memories:
            return None

        lines: List[str] = []
        for mem in memories:
            category = mem.get("category", "fact")
            content = mem.get("content", "")
            lines.append(f"• [{category}] {content}")

        return "\n".join(lines)

    def get_context_stats(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """
        Trả về thống kê ngữ cảnh để hiển thị / debug (tokens, số lượng, ...)
        """
        messages = context.get("messages", [])
        total_chars = sum(len(m.get("content", "")) for m in messages)
        return {
            "message_count": len(messages),
            "estimated_chars": total_chars,
            "estimated_tokens": max(1, total_chars // 4),
            "memory_count": len(context.get("memories", [])),
            "resolution_count": len(context.get("resolutions", [])),
            "tool_used": context.get("tool_result") is not None,
        }

context_manager = ContextManager()
