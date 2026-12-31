"""
memory_hierarchy.py
Quản lý Bộ nhớ Phân cấp (Hierarchical Memory):
1. Working Memory   - Lịch sử hội thoại đang trao đổi + thực thể đang active
2. Short-term Memory- Tóm tắt phiên gần đây + ký ức ngắn hạn + sự kiện mới
3. Project Memory   - Tri thức, thực thể, sự kiện riêng của từng dự án (cách ly theo project_id)
4. Long-term Memory - Hồ sơ cá nhân, sở thích, kiến thức bền vững (global)
"""
import re
from typing import List, Dict, Any, Optional
from database.sqlite_db import db


class MemoryHierarchy:
    """Điều phối phân tầng và cách ly ngữ cảnh theo dự án."""

    TIER_LABELS = {
        "working": "Ngữ cảnh tức thời",
        "short_term": "Ngắn hạn",
        "project": "Dự án",
        "long_term": "Dài hạn",
    }

    @staticmethod
    def resolve_session_project(session_id: str) -> str:
        sess = db.get_session(session_id) if session_id else None
        proj = (sess or {}).get("project_id") or "default"
        return proj.strip() or "default"

    @staticmethod
    def filter_by_project_scope(
        memories: List[Dict[str, Any]],
        session_project_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Cô lập Project Memory:
        - Ký ức 'global' luôn khả dụng cho mọi phiên.
        - Ký ức thuộc project X chỉ xuất hiện trong phiên có project_id == X
          (không rò rỉ sang project Y hay phiên default khác).
        """
        scope = (session_project_id or "default").strip() or "default"
        allowed: List[Dict[str, Any]] = []
        for mem in memories:
            if mem.get("status", "active") != "active":
                continue
            mem_proj = (mem.get("project_id") or "global").strip() or "global"
            if mem_proj == "global":
                allowed.append(mem)
            elif mem_proj == scope:
                allowed.append(mem)
            elif scope == "default" and mem_proj == "default":
                allowed.append(mem)
        return allowed

    @staticmethod
    def partition_by_tier(memories: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
        buckets: Dict[str, List[Dict[str, Any]]] = {
            "short_term": [],
            "project": [],
            "long_term": [],
        }
        for mem in memories:
            tier = mem.get("tier") or ("project" if mem.get("category") == "project" else "long_term")
            if tier in buckets:
                buckets[tier].append(mem)
            else:
                buckets["long_term"].append(mem)
        return buckets

    @staticmethod
    def detect_project_tag(text: str) -> Optional[str]:
        m = re.search(r"(?:dự án|project)\s+([A-Za-z0-9À-ỹ_\- ]{2,35})", text or "", re.IGNORECASE)
        if not m:
            return None
        name = re.split(r"\s*(?:[,\.\!\?]|bằng|với|dùng|có|để|cho)\s*", m.group(1).strip(), maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if len(name) < 2 or name.lower() in {"này", "đó", "gì", "nào"}:
            return None
        return re.sub(r"\s+", "-", name.lower())


memory_hierarchy = MemoryHierarchy()
