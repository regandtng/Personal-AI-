import re
from typing import List, Dict, Any, Optional
from database.sqlite_db import db
from memory.semantic_store import semantic_store
from services.logger import logger

class MemoryManager:
    """
    Manages hierarchical personal AI memory:
    - user_profile: User name, role, personal info (long_term)
    - preference: Coding styles, communication preferences (long_term)
    - project: Active projects, technologies, progress (project)
    - fact: General facts, notes, explicit memories (long_term / short_term)
    """
    def __init__(self):
        pass

    @staticmethod
    def infer_tier(category: str, content: str = "", explicit_tier: Optional[str] = None) -> str:
        if explicit_tier in ("working", "short_term", "long_term", "project"):
            return explicit_tier
        if category == "project":
            return "project"
        lowered = (content or "").lower()
        if any(k in lowered for k in ("hôm nay", "tạm thời", "lúc nãy", "đang làm dở", "chưa xong")):
            return "short_term"
        return "long_term"

    def add_memory(
        self,
        category: str,
        content: str,
        keywords: str = "",
        tier: Optional[str] = None,
        project_id: str = "global",
        confidence: float = 0.88,
    ) -> int:
        clean_content = content.strip()
        resolved_tier = self.infer_tier(category, clean_content, tier)

        # Kiểm tra trùng lặp chính xác trong các memory đang active cùng project/global
        existing = db.list_memories()
        for m in existing:
            if m["content"].lower().strip() == clean_content.lower():
                logger.info(f"Memory already exists: {clean_content}")
                return m["id"]

        vec = semantic_store.encode_text(f"{clean_content} {keywords}".strip())
        return db.add_memory(
            category=category,
            content=clean_content,
            keywords=keywords,
            tier=resolved_tier,
            project_id=project_id or "global",
            confidence=confidence,
            status="active",
            embedding=semantic_store.serialize(vec),
            embedding_dim=int(vec.size),
        )

    def list_all_memories(
        self,
        category: Optional[str] = None,
        tier: Optional[str] = None,
        project_id: Optional[str] = None,
        include_inactive: bool = False,
    ) -> List[Dict[str, Any]]:
        return db.list_memories(
            category=category,
            tier=tier,
            project_id=project_id,
            include_inactive=include_inactive,
        )

    def remove_memory(self, memory_id: int):
        db.delete_memory(memory_id)

    def extract_from_user_message(
        self, message: str, project_id: str = "global"
    ) -> Optional[Dict[str, str]]:
        """
        Detects explicit memory requests or profile declarations in user's prompt.
        """
        msg_lower = message.lower().strip()

        # 1. Explicit remember command
        explicit_match = re.search(
            r"^(?:hãy\s+)?(?:ghi\s+)?nhớ\s+(?:rằng|là|giúp\s+tôi\s+là)?\s*[:,-]?\s*(.+)",
            message,
            re.IGNORECASE
        )
        if explicit_match:
            raw_fact = explicit_match.group(1).strip()
            category = "fact"
            if any(k in raw_fact.lower() for k in ["tên tôi", "tôi tên", "gọi tôi là"]):
                category = "user_profile"
            elif any(k in raw_fact.lower() for k in ["sở thích", "tôi thích", "không thích", "thích dùng"]):
                category = "preference"
            elif any(k in raw_fact.lower() for k in ["dự án", "đang làm", "đang phát triển", "project"]):
                category = "project"

            self.add_memory(category=category, content=raw_fact, project_id=project_id, confidence=0.95)
            return {"category": category, "content": raw_fact}

        # 2. Name & identity declarations
        is_question = (
            message.strip().endswith("?") or
            any(q in msg_lower for q in ["bạn biết", "có biết", "tôi là ai", "tôi tên gì", "biết tôi", "nhớ tôi"])
        )

        if not is_question:
            name_match = re.search(
                r"^(?:chào(?:\s+bạn)?,\s*)?(?:tôi\s+(?:tên\s+)?là|mình\s+(?:tên\s+)?là|tên\s+(?:tôi|mình)\s+là)\s+([^,.\n]+)(?:,\s*(.+))?",
                message,
                re.IGNORECASE
            )
            if name_match:
                name = name_match.group(1).strip()
                extra = name_match.group(2).strip() if name_match.group(2) else ""
                name_words = name.lower().split()
                invalid_words = ["ai", "gì", "không", "sao", "nào", "thế", "người", "ai đó"]
                if not any(qw in name_words for qw in invalid_words):
                    if len(name.split()) <= 6:
                        fact = f"Tên người dùng là {name}"
                        if extra:
                            fact += f" ({extra})"
                        self.add_memory(category="user_profile", content=fact, keywords=name, confidence=0.95)
                        return {"category": "user_profile", "content": fact}
                elif "người" in name_words and extra == "":
                    fact = f"Người dùng là {name}"
                    self.add_memory(category="user_profile", content=fact, keywords="tác giả người tạo", confidence=0.92)
                    return {"category": "user_profile", "content": fact}

        # 3. Project declarations
        proj_match = re.search(r"(?:tôi\s+đang\s+(?:làm|phát\s+triển)\s+dự\s+án)\s+(.+)", message, re.IGNORECASE)
        if proj_match:
            proj_desc = proj_match.group(1).strip()
            fact = f"Người dùng đang phát triển dự án {proj_desc}"
            self.add_memory(
                category="project",
                content=fact,
                keywords="dự án project",
                tier="project",
                project_id=project_id,
                confidence=0.90,
            )
            return {"category": "project", "content": fact}

        return None

    def get_relevant_memory_context(self, user_query: str) -> str:
        """
        Assemble relevant memory strings into a concise context block.
        """
        memories = []
        profiles = db.list_memories(category="user_profile")
        for p in profiles[:3]:
            memories.append(f"• Hồ sơ người dùng: {p['content']}")

        relevant = db.search_memories_fts(user_query, limit=4) or db.search_memories(user_query, limit=4)
        for r in relevant:
            entry = f"• [{r['category']}]: {r['content']}"
            if entry not in memories:
                memories.append(entry)

        return "\n".join(memories) if memories else ""

memory_manager = MemoryManager()
