import uuid
from typing import AsyncGenerator, Dict, Any, List
from core.ai_engine import ai_engine
from core.ollama_client import ollama_client
from database.sqlite_db import db
from services.resource_manager import resource_manager

class Orchestrator:
    def __init__(self):
        pass

    def get_system_status(self) -> Dict[str, Any]:
        metrics = resource_manager.get_metrics()
        return {
            "resources": metrics,
            "status": "operational" if not metrics["is_memory_critical"] else "warning"
        }

    async def get_available_models(self) -> List[Dict[str, Any]]:
        return await ollama_client.list_models()

    def create_new_session(self, title: str | None = None) -> Dict[str, Any]:
        session_id = str(uuid.uuid4())
        session_title = title or "Cuộc trò chuyện mới"
        return db.create_session(session_id, session_title)

    def list_sessions(self) -> List[Dict[str, Any]]:
        return db.list_sessions()

    def get_session_messages(self, session_id: str) -> List[Dict[str, Any]]:
        return db.get_messages(session_id)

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
        # Ensure session exists
        session = db.get_session(session_id)
        if not session:
            clean_msg = (message or "").strip()
            short_title = clean_msg[:30] + ("..." if len(clean_msg) > 30 else "")
            if not short_title and images:
                short_title = "Phân tích hình ảnh"
            db.create_session(session_id, short_title or "Cuộc trò chuyện mới")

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
