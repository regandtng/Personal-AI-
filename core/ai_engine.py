import json
import time
from typing import AsyncGenerator, Dict, Any, List, Optional
from core.ollama_client import ollama_client
from core.config import settings
from database.sqlite_db import db
from memory.memory_manager import memory_manager
from memory.context_manager import context_manager
from services.resource_manager import resource_manager
from services.vision_service import vision_service
from services.logger import logger

class AIEngine:
    def __init__(self):
        self.default_model = settings.default_model

    async def generate_response_stream(
        self,
        session_id: str,
        user_message: str,
        model: str | None = None,
        images: Optional[List[str]] = None,
        auto_screen: bool = False,
        screen_window: Optional[str] = None,
        open_windows: Optional[List[Dict[str, Any]]] = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        selected_model = model or self.default_model
        effective_message = (user_message or "").strip()

        prepared_images = vision_service.prepare_images(images)
        if prepared_images and not effective_message:
            effective_message = "Hãy mô tả và phân tích chi tiết nội dung trong hình ảnh này bằng tiếng Việt."

        if prepared_images and not vision_service.is_vision_model(selected_model):
            if vision_service.is_vision_model(self.default_model):
                yield {
                    "type": "warning",
                    "content": f"[Vision] Mô hình '{selected_model}' không hỗ trợ đọc ảnh, tự động chuyển sang '{self.default_model}' cho lượt này."
                }
                selected_model = self.default_model
            else:
                yield {
                    "type": "error",
                    "content": f"Mô hình '{selected_model}' không hỗ trợ Vision. Vui lòng chọn model có Vision (ví dụ: gemma3:4b)."
                }
                return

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

        # 3. Lưu tin nhắn người dùng vào DB (kèm thumbnail hoặc metadata quan sát màn hình)
        thumbnails = [vision_service.make_thumbnail_data_url(b64) for b64 in prepared_images] if prepared_images else []
        if thumbnails and auto_screen:
            images_json = json.dumps({
                "mode": "auto_screen",
                "window": screen_window or "Màn hình Desktop",
                "images": thumbnails,
            })
        elif thumbnails:
            images_json = json.dumps(thumbnails)
        else:
            images_json = ""
        db.add_message(
            session_id=session_id,
            role="user",
            content=effective_message,
            model=selected_model,
            images_json=images_json
        )

        # 4. Extract and save new long-term memory from this message (if any)
        extracted_mem = memory_manager.extract_from_user_message(effective_message)
        if extracted_mem:
            yield {
                "type": "memory_saved",
                "content": f"Đã lưu vào bộ nhớ: {extracted_mem['content']}"
            }

        # 5. Build full context via Context Manager
        context = context_manager.build_context(
            session_id=session_id,
            user_message=effective_message,
            history_limit=50,
            memory_limit=int(settings.context_max_memory_items),
        )

        messages: List[Dict[str, Any]] = context["messages"]
        tool_result = context.get("tool_result")

        # Nếu Tool Router có kết quả (ví dụ calculator), inject vào prompt
        if tool_result and tool_result.get("tool") == "calculator":
            calc_note = (
                f"[KẾT QUẢ CÔNG CỤ CALCULATOR]\n"
                f"Biểu thức: {tool_result['input']}\n"
                f"Kết quả: {tool_result['output']}\n"
                f"Ghi chú: {tool_result.get('note', '')}\n"
                "-> Hãy sử dụng kết quả trên để trả lời người dùng."
            )
            messages.insert(-1, {"role": "system", "content": calc_note})

        # Đính kèm ảnh vào user message cuối cùng nếu có (chuẩn Ollama Vision API)
        if prepared_images and messages and messages[-1].get("role") == "user":
            if auto_screen:
                win_hint = f"\n- Cửa sổ chính đang hiển thị: {screen_window}" if screen_window else ""
                windows_block = ""
                if open_windows:
                    visible_list = []
                    minimized_list = []
                    background_list = []
                    for w in open_windows:
                        label = f"{w.get('app', 'App')} — {w.get('title', '')}"
                        st = w.get("state") or ("minimized" if w.get("minimized") else "visible")
                        if st == "background":
                            background_list.append(label)
                        elif st == "minimized":
                            minimized_list.append(label)
                        else:
                            visible_list.append(label)

                    sections = [
                        f"\n- Đang hiển thị trên màn hình ({len(visible_list)}): "
                        + ("; ".join(visible_list) if visible_list else "Không có"),
                        f"\n- Đang thu nhỏ dưới Taskbar ({len(minimized_list)}): "
                        + ("; ".join(minimized_list) if minimized_list else "Không có"),
                        f"\n- Đang chạy ngầm/ẩn của Windows ({len(background_list)}): "
                        + ("; ".join(background_list) if background_list else "Không có"),
                    ]
                    windows_block = "".join(sections)
                messages.insert(-1, {
                    "role": "system",
                    "content": (
                        f"[NGỮ CẢNH MÀN HÌNH & ỨNG DỤNG ĐANG MỞ]:{win_hint}{windows_block}\n"
                        "-> Ảnh đính kèm là toàn bộ màn hình hiện tại của người dùng. "
                        "Hãy kết hợp danh sách ứng dụng trên và hình ảnh để trả lời chính xác người dùng đang mở bao nhiêu ứng dụng, đang hiển thị ở app nào, hoặc giải thích nội dung trên màn hình."
                    )
                })
            messages[-1] = {**messages[-1], "images": prepared_images}

        # 6. Stream tokens from Ollama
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
                    "model": selected_model,
                    "context": context_manager.get_context_stats(context),
                }
            }

        except Exception as e:
            logger.error(f"Error during AI response generation: {e}")
            yield {"type": "error", "content": f"Đã xảy ra lỗi khi tạo phản hồi: {str(e)}"}

ai_engine = AIEngine()
