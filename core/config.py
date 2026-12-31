import os
import sys
from pathlib import Path

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib

PROJECT_ROOT = Path(__file__).resolve().parent.parent

class Settings:
    def __init__(self, config_file: Path | None = None):
        if config_file is None:
            config_file = PROJECT_ROOT / "config" / "settings.toml"
        self.config_file = config_file
        self._load()

    def _load(self):
        if not self.config_file.exists():
            raise FileNotFoundError(f"Config file not found at {self.config_file}")
        
        with open(self.config_file, "rb") as f:
            data = tomllib.load(f)

        self.app_name = data.get("app", {}).get("name", "Personal AI")
        self.app_version = data.get("app", {}).get("version", "0.1.0")
        self.host = data.get("app", {}).get("host", "127.0.0.1")
        self.port = data.get("app", {}).get("port", 8000)
        self.debug = data.get("app", {}).get("debug", False)
        self.offline_mode = data.get("app", {}).get("offline_mode", True)

        self.ollama_base_url = data.get("ollama", {}).get("base_url", "http://127.0.0.1:11434")
        self.default_model = data.get("ollama", {}).get("default_model", "qwen2.5:3b")
        self.ollama_timeout = data.get("ollama", {}).get("timeout_seconds", 120)
        self.ollama_keep_alive = data.get("ollama", {}).get("keep_alive", "10m")

        self.max_ram_percent = data.get("resources", {}).get("max_ram_percent", 85.0)
        self.warning_ram_percent = data.get("resources", {}).get("warning_ram_percent", 75.0)

        rel_db = data.get("database", {}).get("db_path", "data/personal_ai.db")
        self.db_path = (PROJECT_ROOT / rel_db).resolve()

        self.system_prompt = data.get("ai", {}).get("system_prompt", "Bạn là Personal AI trợ lý cục bộ.")

        # Context Management settings
        ctx = data.get("context", {})
        self.context_max_history_tokens = ctx.get("max_history_tokens", 4000)
        self.context_summary_threshold_percent = ctx.get("summary_threshold_percent", 80)
        self.context_keep_recent_messages = ctx.get("keep_recent_messages", 10)
        self.context_max_memory_items = ctx.get("max_memory_items", 6)
        self.context_enable_tool_router = ctx.get("enable_tool_router", True)
        self.context_calculator_enabled = ctx.get("calculator_enabled", True)

        # Agentic Memory settings
        mem = data.get("memory", {})
        self.memory_embedding_model = mem.get("embedding_model", "")
        self.memory_semantic_dim = int(mem.get("semantic_dim", 384))
        self.memory_auto_reflect = bool(mem.get("auto_reflect", True))
        self.memory_min_relevance_score = float(mem.get("min_relevance_score", 0.08))

settings = Settings()
