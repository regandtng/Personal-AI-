import uuid
from typing import AsyncGenerator, Dict, Any, List
from core.ai_engine import ai_engine
from core.ollama_client import ollama_client
from database.sqlite_db import db
from services.resource_manager import resource_manager

DEFAULT_SESSION_TITLES = {"Cuộc trò chuyện mới", "Hội thoại mới", "Hội thoại đầu tiên"}


class Orchestrator:
    def __init__(self):
        pass

    @staticmethod
    def _build_session_title(message: str, has_images: bool = False) -> str:
        clean_msg = " ".join((message or "").split()).strip()
        if not clean_msg:
            return "Phân tích hình ảnh" if has_images else "Cuộc trò chuyện mới"
        if len(clean_msg) <= 36:
            return clean_msg
        cut = clean_msg[:36].rsplit(" ", 1)[0].strip()
        return (cut if len(cut) >= 12 else clean_msg[:36].strip()) + "..."

    def get_system_status(self) -> Dict[str, Any]:
        metrics = resource_manager.get_metrics()
        return {
            "resources": metrics,
            "status": "operational" if not metrics["is_memory_critical"] else "warning"
        }

    async def get_available_models(self) -> List[Dict[str, Any]]:
        return await ollama_client.list_models()

    def create_new_session(self, title: str | None = None, project_id: str = "default") -> Dict[str, Any]:
        session_id = str(uuid.uuid4())
        session_title = title or "Cuộc trò chuyện mới"
        return db.create_session(session_id, session_title, project_id=project_id or "default")

    def list_sessions(self, query: str | None = None) -> List[Dict[str, Any]]:
        return db.list_sessions(query=query)

    def rename_session(self, session_id: str, title: str):
        clean_title = " ".join((title or "").split()).strip()
        if clean_title:
            db.update_session_title(session_id, clean_title[:80])

    def set_session_project(self, session_id: str, project_id: str):
        db.update_session_project(session_id, project_id)

    def get_session_messages(
        self,
        session_id: str,
        limit: int = 100,
        before_id: int | None = None,
    ) -> List[Dict[str, Any]]:
        return db.get_messages(session_id, limit=limit, before_id=before_id)

    def count_session_messages(self, session_id: str) -> int:
        return db.count_messages(session_id)

    def delete_session(self, session_id: str):
        db.delete_session(session_id)

    async def handle_user_chat(
        self,
        session_id: str,
        message: str,
        model: str | None = None,
        images: List[str] | None = None,
        auto_screen: bool = False,
        screen_window: str | None = None,
        open_windows: List[Dict[str, Any]] | None = None
    ) -> AsyncGenerator[Dict[str, Any], None]:
        # Ensure session exists & tự đặt tên gọn từ tin nhắn đầu tiên nếu đang để tên mặc định
        session = db.get_session(session_id)
        auto_title = self._build_session_title(message, has_images=bool(images))
        if not session:
            db.create_session(session_id, auto_title)
        elif session.get("title") in DEFAULT_SESSION_TITLES and db.count_messages(session_id) == 0:
            if auto_title not in DEFAULT_SESSION_TITLES:
                db.update_session_title(session_id, auto_title)

        async for chunk in ai_engine.generate_response_stream(
            session_id,
            message,
            model,
            images=images,
            auto_screen=auto_screen,
            screen_window=screen_window,
            open_windows=open_windows
        ):
            yield chunk

orchestrator = Orchestrator()
