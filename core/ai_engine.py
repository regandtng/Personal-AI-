import time
from typing import AsyncGenerator, Dict, Any, List
from core.ollama_client import ollama_client
from core.prompt_manager import prompt_manager
from core.config import settings
from database.sqlite_db import db
from memory.memory_manager import memory_manager
from services.resource_manager import resource_manager
from services.logger import logger

class AIEngine:
    def __init__(self):
        self.default_model = settings.default_model

    async def generate_response_stream(
        self,
        session_id: str,
        user_message: str,
        model: str | None = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        selected_model = model or self.default_model

        # 1. Resource check
        metrics = resource_manager.get_metrics()
        if metrics["is_memory_critical"]:
            yield {
                "type": "warning",
                "content": f"[Cảnh báo bộ nhớ] RAM đang ở mức {metrics['ram_percent']}%. Tốc độ phản hồi có thể bị ảnh hưởng."
            }

        # 2. Check Ollama daemon health
        is_alive = await ollama_client.is_alive()
        if not is_alive:
            err_msg = (
                "Lỗi kết nối: Không tìm thấy dịch vụ Ollama cục bộ đang chạy tại "
                f"{ollama_client.base_url}.\n\n"
                "Vui lòng đảm bảo bạn đã khởi động Ollama trên máy tính bằng lệnh:\n"
                "`ollama serve` hoặc mở ứng dụng Ollama."
            )
            yield {"type": "error", "content": err_msg}
            return

        # 3. Retrieve past history from DB (most recent 30 messages)
        raw_history = db.get_messages(session_id, limit=30)
        history = [{"role": m["role"], "content": m["content"]} for m in raw_history]

        # 4. Save user message to database
        db.add_message(session_id=session_id, role="user", content=user_message, model=selected_model)

        # 5. Extract and update Long-term Memory if user asked to remember
        extracted_mem = memory_manager.extract_from_user_message(user_message)
        if extracted_mem:
            yield {
                "type": "memory_saved",
                "content": f"Đã lưu vào bộ nhớ: {extracted_mem['content']}"
            }

        # 6. Retrieve relevant memory context for the prompt
        memory_context = memory_manager.get_relevant_memory_context(user_message)

        # 7. Build prompt with memory context injected
        messages = prompt_manager.build_prompt_context(
            history=history,
            new_user_message=user_message,
            memory_context=memory_context
        )

        # 8. Stream tokens from Ollama
        start_time = time.time()
        full_assistant_reply = ""
        tokens_in = 0
        tokens_out = 0

        try:
            async for chunk in ollama_client.chat_stream(messages, model=selected_model):
                delta = chunk.get("message", {}).get("content", "")
                if delta:
                    full_assistant_reply += delta
                    yield {"type": "token", "content": delta}

                if chunk.get("done", False):
                    tokens_in = chunk.get("prompt_eval_count", 0)
                    tokens_out = chunk.get("eval_count", 0)

            duration_ms = int((time.time() - start_time) * 1000)

            # 7. Save assistant reply to database
            db.add_message(
                session_id=session_id,
                role="assistant",
                content=full_assistant_reply,
                model=selected_model,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                duration_ms=duration_ms
            )

            # Send completion stats
            yield {
                "type": "done",
                "stats": {
                    "tokens_in": tokens_in,
                    "tokens_out": tokens_out,
                    "duration_ms": duration_ms,
                    "model": selected_model
                }
            }

        except Exception as e:
            logger.error(f"Error during AI response generation: {e}")
            yield {"type": "error", "content": f"Đã xảy ra lỗi khi tạo phản hồi: {str(e)}"}

ai_engine = AIEngine()
