import asyncio
import json
import time
from typing import AsyncGenerator, Dict, Any, List, Optional
from core.ollama_client import ollama_client
from core.config import settings
from database.sqlite_db import db
from memory.memory_manager import memory_manager
from memory.memory_hierarchy import memory_hierarchy
from memory.memory_reflector import memory_reflector
from memory.context_manager import context_manager
from services.resource_manager import resource_manager
from services.vision_service import vision_service
from services.logger import logger

class AIEngine:
    def __init__(self):
        self.default_model = settings.default_model
        self._bg_tasks: set[asyncio.Task] = set()

    def _schedule_bg(self, coro):
        task = asyncio.create_task(coro)
        self._bg_tasks.add(task)

        def _done(t: asyncio.Task):
            self._bg_tasks.discard(t)
            if t.cancelled():
                return
            exc = t.exception()
            if exc:
                logger.debug(f"Background reflection task error: {exc}")

        task.add_done_callback(_done)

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

        max_img_dim = 768 if auto_screen else 1024
        prepared_images = vision_service.prepare_images(images, max_dim=max_img_dim, quality=80 if auto_screen else 85)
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
        user_msg_id = db.add_message(
            session_id=session_id,
            role="user",
            content=effective_message,
            model=selected_model,
            images_json=images_json
        )

        # 4. Extract and save new explicit long-term memory from this message (if any)
        session_project_id = memory_hierarchy.resolve_session_project(session_id)
        mem_scope_proj = "global" if session_project_id == "default" else session_project_id
        extracted_mem = memory_manager.extract_from_user_message(effective_message, project_id=mem_scope_proj)
        if extracted_mem:
            yield {
                "type": "memory_saved",
                "content": f"Đã lưu vào bộ nhớ: {extracted_mem['content']}"
            }

        # Fast-path chính xác 100% khi người dùng hỏi danh sách / trạng thái ứng dụng đang mở trên máy
        if self._is_window_inventory_query(effective_message):
            inv_windows = open_windows if open_windows is not None else vision_service.get_open_windows_summary()
            if inv_windows:
                start_time = time.time()
                reply_text = self._format_window_inventory_reply(inv_windows, screen_window)
                duration_ms = int((time.time() - start_time) * 1000)
                db.add_message(
                    session_id=session_id,
                    role="assistant",
                    content=reply_text,
                    model="windows-api",
                    tokens_in=0,
                    tokens_out=len(reply_text.split()),
                    duration_ms=duration_ms,
                )
                yield {"type": "token", "content": reply_text}
                yield {
                    "type": "done",
                    "stats": {
                        "tokens_in": 0,
                        "tokens_out": len(reply_text.split()),
                        "duration_ms": duration_ms,
                        "model": "windows-api",
                    }
                }
                return

        # 5. Build full context via Context Manager (loại trừ user_msg_id vừa lưu để không gửi lặp 2 lần)
        context = context_manager.build_context(
            session_id=session_id,
            user_message=effective_message,
            history_limit=50,
            memory_limit=int(settings.context_max_memory_items),
            exclude_message_id=user_msg_id,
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
                        "-> CHỈ mô tả và trả lời dựa trên những gì nhìn thấy rõ ràng trong ảnh hiện tại và danh sách trên. "
                        "Tuyệt đối KHÔNG suy diễn lỗi code hoặc bịa tên thư viện không có trong ảnh; nếu chữ quá nhỏ hoặc mờ, hãy nói thật và gợi ý người dùng cắt vùng đó bằng Win+Shift+S rồi dán Ctrl+V."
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

            # 8. Memory Reflection chạy nền tự động sau lượt chat (không chặn stream)
            if getattr(settings, "memory_auto_reflect", True):
                self._schedule_bg(
                    memory_reflector.reflect_turn_async(
                        session_id=session_id,
                        user_message=effective_message,
                        assistant_reply=full_assistant_reply,
                        already_extracted_content=extracted_mem["content"] if extracted_mem else None,
                    )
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

        except asyncio.CancelledError:
            # Người dùng bấm Dừng hoặc ngắt kết nối: lưu phần phản hồi đã sinh nếu có rồi thoát gọn
            if full_assistant_reply.strip():
                duration_ms = int((time.time() - start_time) * 1000)
                db.add_message(
                    session_id=session_id,
                    role="assistant",
                    content=full_assistant_reply.strip() + " *(đã dừng)*",
                    model=selected_model,
                    tokens_in=tokens_in,
                    tokens_out=tokens_out,
                    duration_ms=duration_ms
                )
            logger.info(f"Streaming cancelled by client for session {session_id[:8]}...")
            raise
        except Exception as e:
            err_detail = str(e).strip() or type(e).__name__
            if "Timeout" in type(e).__name__:
                err_detail = "Quá thời gian chờ phản hồi từ Ollama (hãy thử tắt bớt ứng dụng nặng hoặc tắt 'Nhìn màn hình' khi chat chữ)."
            logger.error(f"Error during AI response generation: {type(e).__name__}: {e}")
            yield {"type": "error", "content": f"Đã xảy ra lỗi khi tạo phản hồi: {err_detail}"}

    @staticmethod
    def _is_window_inventory_query(text: str) -> bool:
        """Nhận diện câu hỏi hỏi danh sách / số lượng / trạng thái ứng dụng đang mở trên máy."""
        lowered = (text or "").lower()
        inventory_hints = (
            "ứng dụng nào", "mấy ứng dụng", "bao nhiêu ứng dụng",
            "chương trình nào", "mấy chương trình", "bao nhiêu chương trình",
            "cửa sổ nào", "mấy cửa sổ", "bao nhiêu cửa sổ",
            "đang chạy ngầm", "đang hiển thị ở", "đang mở những", "đang mở mấy",
        )
        deep_vision_hints = ("lỗi", "tóm tắt", "giải thích", "đọc chữ", "nội dung", "dịch", "nút", "code")
        return any(h in lowered for h in inventory_hints) and not any(d in lowered for d in deep_vision_hints)

    @staticmethod
    def _format_window_inventory_reply(
        open_windows: List[Dict[str, Any]],
        screen_window: Optional[str] = None,
    ) -> str:
        """Tạo câu trả lời chính xác 100% từ dữ liệu cửa sổ thật của Windows."""
        visible_list = []
        minimized_list = []
        background_list = []
        for w in open_windows:
            app = w.get("app") or "Ứng dụng"
            title = w.get("title") or ""
            item = f"- {app}: {title}" if title else f"- {app}"
            st = w.get("state") or ("minimized" if w.get("minimized") else "visible")
            if st == "background":
                background_list.append(item)
            elif st == "minimized":
                minimized_list.append(item)
            else:
                visible_list.append(item)

        active_count = len(visible_list) + len(minimized_list)
        header = (
            f"Hiện máy bạn đang mở {active_count} ứng dụng trên màn hình/Taskbar "
            f"({len(visible_list)} đang hiển thị, {len(minimized_list)} đang thu nhỏ)"
            + (f" và {len(background_list)} cửa sổ chạy ngầm:" if background_list else ":")
        )
        parts = [header]
        parts.append(f"\n1. Đang hiển thị trên màn hình ({len(visible_list)}):")
        parts.append("\n".join(visible_list) if visible_list else "- Không có")
        parts.append(f"\n2. Đang thu nhỏ dưới Taskbar ({len(minimized_list)}):")
        parts.append("\n".join(minimized_list) if minimized_list else "- Không có")
        parts.append(f"\n3. Đang chạy ngầm / ẩn của Windows ({len(background_list)}):")
        parts.append("\n".join(background_list) if background_list else "- Không có")
        if visible_list:
            parts.append(f"\nỨng dụng nổi bật phía trước hiện tại: {visible_list[0][2:]}.")
        return "\n".join(parts)

ai_engine = AIEngine()
