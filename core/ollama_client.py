import asyncio
import json
import weakref
import httpx
from typing import AsyncGenerator, Dict, Any, List, Optional
from core.config import settings
from services.logger import logger

class OllamaClient:
    def __init__(self, base_url: str = settings.ollama_base_url, timeout: float = settings.ollama_timeout):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self._clients: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, httpx.AsyncClient]" = weakref.WeakKeyDictionary()

    def _get_client(self) -> httpx.AsyncClient:
        """Tái sử dụng httpx.AsyncClient theo event loop hiện tại để giảm chi phí tạo kết nối TCP."""
        loop = asyncio.get_running_loop()
        client = self._clients.get(loop)
        if client is None or client.is_closed:
            client = httpx.AsyncClient(
                timeout=httpx.Timeout(self.timeout, connect=5.0),
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
            self._clients[loop] = client
        return client

    async def is_alive(self) -> bool:
        """Check if local Ollama process is up and responding."""
        try:
            client = self._get_client()
            res = await client.get(f"{self.base_url}/api/version", timeout=2.0)
            return res.status_code == 200
        except Exception:
            return False

    async def get_version(self) -> Optional[str]:
        try:
            client = self._get_client()
            res = await client.get(f"{self.base_url}/api/version", timeout=2.0)
            if res.status_code == 200:
                return res.json().get("version")
        except Exception:
            pass
        return None

    async def list_models(self) -> List[Dict[str, Any]]:
        """List all models currently installed in local Ollama storage."""
        try:
            client = self._get_client()
            res = await client.get(f"{self.base_url}/api/tags", timeout=5.0)
            if res.status_code == 200:
                return res.json().get("models", [])
        except Exception as e:
            logger.error(f"Error fetching Ollama models: {e}")
        return []

    async def unload_model(self, model_name: str) -> bool:
        """
        Unload model from RAM immediately by calling generate with keep_alive=0.
        Essential for resource-constrained systems.
        """
        try:
            client = self._get_client()
            payload = {
                "model": model_name,
                "keep_alive": 0
            }
            res = await client.post(f"{self.base_url}/api/generate", json=payload, timeout=5.0)
            logger.info(f"Unloaded model '{model_name}' from RAM (Status: {res.status_code})")
            return res.status_code == 200
        except Exception as e:
            logger.error(f"Failed to unload model '{model_name}': {e}")
            return False

    async def chat_stream(
        self,
        messages: List[Dict[str, Any]],
        model: str = settings.default_model,
        keep_alive: str = settings.ollama_keep_alive
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Stream chat responses from local Ollama using /api/chat.
        Yields chunks containing token text and statistics when done.
        """
        url = f"{self.base_url}/api/chat"
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "keep_alive": keep_alive,
            "options": {
                "temperature": 0.3,
                "repeat_penalty": 1.15,
                "num_thread": 8,
                "num_ctx": 4096
            }
        }

        client = self._get_client()
        async with client.stream("POST", url, json=payload, timeout=httpx.Timeout(self.timeout, connect=5.0)) as response:
            if response.status_code != 200:
                error_detail = await response.aread()
                raise RuntimeError(f"Ollama error ({response.status_code}): {error_detail.decode('utf-8')}")

            async for line in response.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    yield chunk
                except json.JSONDecodeError:
                    continue

ollama_client = OllamaClient()
