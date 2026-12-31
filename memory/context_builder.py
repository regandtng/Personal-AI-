"""
context_builder.py
Xây dựng danh sách messages cuối cùng (prompt) gửi tới LLM,
bao gồm: system prompt, ngữ cảnh ký ức, thực thể đã giải quyết,
lịch sử đã tóm tắt, và câu hỏi người dùng.
"""
from typing import List, Dict, Any, Optional
from core.config import settings
from core.prompt_manager import PromptManager
from memory.context_summarizer import summarizer
from services.logger import logger


class ContextBuilder:
    """
    Ghép các thành phần ngữ cảnh thành prompt cuối cùng theo thứ tự:
    1. System message (base prompt + memory block)
    2. Entity resolution notes (nếu có)
    3. Summarized conversation history
    4. Latest user message
    """

    def __init__(self):
        self.prompt_manager = PromptManager(base_system_prompt=settings.system_prompt)

    def build(
        self,
        new_user_message: str,
        history: List[Dict[str, Any]],
        memory_context: Optional[str] = None,
        resolutions: Optional[List[Dict[str, str]]] = None,
        aggregation_note: Optional[str] = None,
        numbers: Optional[List[Any]] = None,
        graph_context: Optional[str] = None,
        episodic_context: Optional[str] = None,
        project_id: Optional[str] = None,
    ) -> List[Dict[str, str]]:
        """
        Xây dựng danh sách messages cuối cùng.
        """
        messages: List[Dict[str, str]] = []

        # 1. System message
        full_system = settings.system_prompt

        if project_id and project_id not in ("default", "global"):
            full_system += f"\n\n[DỰ ÁN ĐANG THẢO LUẬN]: {project_id}"

        # Thêm block ký ức phân cấp (Dài hạn / Dự án / Ngắn hạn)
        if memory_context:
            full_system += (
                f"\n\n[KÝ ỨC DÀI HẠN VỀ NGƯỜI DÙNG & DỰ ÁN]:\n"
                f"{memory_context}\n"
                "-> Hãy áp dụng thông tin trên để xưng hô và cá nhân hóa phản hồi."
            )

        # Thêm đồ thị Thực thể & Quan hệ
        if graph_context:
            full_system += (
                f"\n\n[THỰC THỂ & QUAN HỆ LIÊN QUAN]:\n"
                f"{graph_context}\n"
                "-> Dùng thông tin quan hệ trên để liên kết chính xác đối tượng người dùng đang nhắc tới."
            )

        # Thêm Bộ nhớ Sự kiện theo thời gian (Episodic Memory)
        if episodic_context:
            full_system += (
                f"\n\n[SỰ KIỆN & TIẾN ĐỘ GẦN ĐÂY]:\n"
                f"{episodic_context}"
            )

        # Thêm ghi chú giải quyết đại từ (dạng gợi ý, không ép nếu câu hỏi đã có chủ ngữ rõ)
        if resolutions:
            resolution_lines = "\n".join(
                f"- '{r['pronoun']}' có thể đang nhắc tới: {r['referent']}"
                for r in resolutions
            )
            full_system += (
                f"\n\n[GỢI Ý NGỮ CẢNH THAM CHIẾU]:\n"
                f"{resolution_lines}\n"
                "-> Chỉ tham khảo gợi ý trên nếu đại từ trong câu hỏi chưa rõ nghĩa; luôn ưu tiên đọc toàn bộ lịch sử hội thoại."
            )

        # Thêm ghi chú cộng dồn con số
        if aggregation_note:
            full_system += (
                f"\n\n[YÊU CẦU TÍNH TOÁN / CỘNG DÔN]:\n"
                f"Người dùng yêu cầu: {aggregation_note}.\n"
                f"Con số đã tìm trong ngữ cảnh: {numbers if numbers else 'không có'}.\n"
                "-> Hãy tính toán chính xác dựa trên các con số đã ghi trong lịch sử."
            )

        messages.append({"role": "system", "content": full_system})

        # 2. Lịch sử hội thoại (đã qua xử lý chọn lọc / tóm tắt)
        for msg in history:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if role in ("user", "assistant", "system"):
                messages.append({"role": role, "content": content})

        # 3. Câu hỏi người dùng cuối cùng
        messages.append({"role": "user", "content": new_user_message})

        logger.debug(
            f"[ContextBuilder] Built prompt with {len(messages)} messages "
            f"(system=1, history={len(history)}, user=1)"
        )
        return messages

builder = ContextBuilder()
