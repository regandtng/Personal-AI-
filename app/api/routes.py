import asyncio
import json
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse, Response
from pydantic import BaseModel
from typing import Optional, List

from core.orchestrator import orchestrator
from core.ollama_client import ollama_client
from services.resource_manager import resource_manager
from services.voice_service import voice_service
from services.vision_service import vision_service

router = APIRouter(prefix="/api")

class ChatRequest(BaseModel):
    session_id: str
    message: str = ""
    model: Optional[str] = None
    images: Optional[List[str]] = None
    auto_screen: bool = False
    screen_window: Optional[str] = None
    open_windows: Optional[List[dict]] = None

class CaptureScreenRequest(BaseModel):
    auto_screen: bool = False
    hide_self: bool = False
    focus_window: bool = False

class NewSessionRequest(BaseModel):
    title: Optional[str] = None

class RenameSessionRequest(BaseModel):
    title: str

class UnloadModelRequest(BaseModel):
    model_name: str

class AddMemoryRequest(BaseModel):
    category: str
    content: str
    keywords: Optional[str] = ""

class TTSRequest(BaseModel):
    text: str

@router.get("/status")
async def get_status():
    ollama_alive = await ollama_client.is_alive()
    ollama_ver = await ollama_client.get_version() if ollama_alive else None
    metrics = resource_manager.get_metrics()
    
    return {
        "ollama": {
            "connected": ollama_alive,
            "version": ollama_ver,
            "base_url": ollama_client.base_url
        },
        "resources": metrics
    }

@router.get("/models")
async def get_models():
    from core.config import settings
    models = await orchestrator.get_available_models()
    return {"models": models, "default_model": settings.default_model}

@router.post("/models/unload")
async def unload_model(req: UnloadModelRequest):
    success = await ollama_client.unload_model(req.model_name)
    return {"success": success, "model": req.model_name}

@router.get("/sessions")
def list_sessions(q: Optional[str] = None):
    return {"sessions": orchestrator.list_sessions(query=q)}

@router.post("/sessions")
def create_session(req: NewSessionRequest):
    new_sess = orchestrator.create_new_session(req.title)
    return new_sess

@router.patch("/sessions/{session_id}")
def rename_session(session_id: str, req: RenameSessionRequest):
    if not req.title.strip():
        raise HTTPException(status_code=400, detail="Tên hội thoại không được để trống")
    orchestrator.rename_session(session_id, req.title)
    return {"success": True, "title": req.title.strip()[:80]}

@router.get("/sessions/{session_id}/messages")
def get_session_messages(session_id: str, limit: int = 100, before_id: Optional[int] = None):
    safe_limit = max(1, min(limit, 500))
    rows = orchestrator.get_session_messages(session_id, limit=safe_limit + 1, before_id=before_id)
    has_more = len(rows) > safe_limit
    messages = rows[1:] if has_more else rows
    total = orchestrator.count_session_messages(session_id)
    return {"messages": messages, "has_more": has_more, "total": total}

@router.delete("/sessions/{session_id}")
def delete_session(session_id: str):
    orchestrator.delete_session(session_id)
    return {"success": True}

# --- Memory API Endpoints ---
@router.get("/memories")
def get_memories(category: Optional[str] = None):
    from memory.memory_manager import memory_manager
    memories = memory_manager.list_all_memories(category)
    return {"memories": memories}

@router.post("/memories")
def create_memory(req: AddMemoryRequest):
    from memory.memory_manager import memory_manager
    mem_id = memory_manager.add_memory(req.category, req.content, req.keywords or "")
    return {"id": mem_id, "success": True}

@router.delete("/memories/{memory_id}")
def delete_memory(memory_id: int):
    from memory.memory_manager import memory_manager
    memory_manager.remove_memory(memory_id)
    return {"success": True}

@router.post("/chat")
async def chat_endpoint(req: ChatRequest, request: Request):
    if not req.message.strip() and not req.images:
        raise HTTPException(status_code=400, detail="Tin nhắn hoặc hình ảnh không được để trống")

    async def event_generator():
        stream = orchestrator.handle_user_chat(
            session_id=req.session_id,
            message=req.message,
            model=req.model,
            images=req.images,
            auto_screen=req.auto_screen,
            screen_window=req.screen_window,
            open_windows=req.open_windows
        )
        try:
            async for chunk in stream:
                if await request.is_disconnected():
                    break
                # Server-Sent Event format: data: {json}\n\n
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        except asyncio.CancelledError:
            pass
        finally:
            await stream.aclose()

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )

# --- Voice API Endpoints (100% Offline STT & TTS) ---
@router.get("/voice/status")
def get_voice_status():
    return voice_service.get_status()

@router.post("/voice/stt")
async def speech_to_text(request: Request):
    wav_bytes = await request.body()
    if not wav_bytes:
        raise HTTPException(status_code=400, detail="Không nhận được dữ liệu âm thanh")
    try:
        text = voice_service.transcribe(wav_bytes, language="vi")
        return {"text": text}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@router.post("/voice/tts")
def text_to_speech(req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Nội dung đọc không được để trống")
    try:
        wav_bytes = voice_service.synthesize(req.text)
        return Response(content=wav_bytes, media_type="audio/wav")
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

# --- Vision API Endpoints (100% Offline Image & Screen Understanding) ---
@router.get("/vision/status")
def get_vision_status():
    return vision_service.get_status()

@router.post("/vision/capture")
def capture_screen(req: Optional[CaptureScreenRequest] = None):
    try:
        if req and req.auto_screen:
            # Dùng PrintWindow chụp thẳng cửa sổ nền ở mức 768px (tối ưu tốc độ CPU) + fallback toàn màn hình
            return vision_service.capture_screen(max_dim=768, quality=80, hide_self=False, focus_window=True)
        if req:
            return vision_service.capture_screen(hide_self=False, focus_window=req.focus_window)
        return vision_service.capture_screen()
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Không thể chụp màn hình: {str(e)}")
