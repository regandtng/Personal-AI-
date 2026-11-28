import psutil
from typing import Dict, Any
from core.config import settings
from services.logger import logger

class ResourceManager:
    """
    Monitors host RAM and CPU to ensure local models and processes
    do not freeze or exhaust system memory.
    """
    def __init__(self):
        self.warning_ram_percent = settings.warning_ram_percent
        self.max_ram_percent = settings.max_ram_percent

    def get_metrics(self) -> Dict[str, Any]:
        vm = psutil.virtual_memory()
        cpu_usage = psutil.cpu_percent(interval=None)

        return {
            "ram_total_gb": round(vm.total / (1024 ** 3), 2),
            "ram_used_gb": round(vm.used / (1024 ** 3), 2),
            "ram_available_gb": round(vm.available / (1024 ** 3), 2),
            "ram_percent": vm.percent,
            "cpu_percent": cpu_usage,
            "is_memory_critical": vm.percent >= self.max_ram_percent,
            "is_memory_warning": vm.percent >= self.warning_ram_percent,
        }

    def is_safe_to_load(self, required_gb: float = 2.5) -> bool:
        """
        Check if system has enough free RAM to safely load a model without swapping.
        """
        metrics = self.get_metrics()
        available_gb = metrics["ram_available_gb"]
        
        # Keep at least 1.5GB buffer for Windows OS stability
        safe_available = available_gb - 1.5
        is_safe = safe_available >= required_gb and not metrics["is_memory_critical"]
        
        if not is_safe:
            logger.warning(
                f"[Resource Alert] Not safe to load model requiring {required_gb}GB. "
                f"Available RAM: {available_gb}GB, Current usage: {metrics['ram_percent']}%"
            )
        return is_safe

resource_manager = ResourceManager()
