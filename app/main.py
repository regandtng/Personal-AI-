from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from pathlib import Path
import uvicorn

from core.config import settings, PROJECT_ROOT
from services.logger import logger
from app.api.routes import router as api_router

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="Local-first, 100% Offline Personal AI Assistant"
)

# Only allow localhost connections (any port on loopback)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://127.0.0.1:8000", "http://localhost:8000"],
    allow_origin_regex=r"^https?://(127\.0\.0\.1|localhost)(:\d+)?$",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include API router
app.include_router(api_router)

# Mount Static UI directory
static_dir = PROJECT_ROOT / "app" / "ui" / "static"
static_dir.mkdir(parents=True, exist_ok=True)
app.mount("/", StaticFiles(directory=str(static_dir), html=True), name="static")

@app.on_event("startup")
async def on_startup():
    logger.info("=" * 60)
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    logger.info(f"Offline Mode: {settings.offline_mode}")
    logger.info(f"Listening on: http://{settings.host}:{settings.port}")
    logger.info(f"Local Ollama Endpoint: {settings.ollama_base_url}")
    logger.info("=" * 60)

if __name__ == "__main__":
    uvicorn.run(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        reload=settings.debug
    )
