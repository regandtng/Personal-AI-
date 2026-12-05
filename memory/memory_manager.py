import re
from typing import List, Dict, Any, Optional
from database.sqlite_db import db
from services.logger import logger

class MemoryManager:
    """
    Manages long-term personal AI memory:
    - user_profile: User name, role, personal info
    - preference: Coding styles, communication preferences
    - project: Active projects, technologies, progress
    - fact: General facts, notes, explicit memories
    """
    def __init__(self):
        pass

    def add_memory(self, category: str, content: str, keywords: str = "") -> int:
        # Check if identical content already exists
        existing = db.list_memories()
        for m in existing:
            if m["content"].lower().strip() == content.lower().strip():
                logger.info(f"Memory already exists: {content}")
                return m["id"]
        return db.add_memory(category=category, content=content, keywords=keywords)

    def list_all_memories(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        return db.list_memories(category)

    def remove_memory(self, memory_id: int):
        db.delete_memory(memory_id)

    def extract_from_user_message(self, message: str) -> Optional[Dict[str, str]]:
        """
        Detects explicit memory requests or profile declarations in user's prompt.
        Examples:
        - "Hãy nhớ là tôi tên là Nam"
        - "Ghi nhớ rằng tôi đang làm dự án Personal AI bằng Python"
        - "Sở thích của tôi là lập trình"
        """
        msg_lower = message.lower().strip()

        # 1. Explicit remember command
        # "hãy nhớ là...", "ghi nhớ là...", "nhớ rằng...", "lưu ý rằng..."
        explicit_match = re.search(
            r"^(?:hãy\s+)?(?:ghi\s+)?nhớ\s+(?:rằng|là|giúp\s+tôi\s+là)?\s*[:,-]?\s*(.+)",
            message,
            re.IGNORECASE
        )
        if explicit_match:
            raw_fact = explicit_match.group(1).strip()
            # Determine category
            category = "fact"
            if any(k in raw_fact.lower() for k in ["tên tôi", "tôi tên", "gọi tôi là"]):
                category = "user_profile"
            elif any(k in raw_fact.lower() for k in ["sở thích", "tôi thích", "không thích", "thích dùng"]):
                category = "preference"
            elif any(k in raw_fact.lower() for k in ["dự án", "đang làm", "đang phát triển", "project"]):
                category = "project"

            self.add_memory(category=category, content=raw_fact)
            return {"category": category, "content": raw_fact}

        # 2. Name & identity declarations: "Tôi là...", "Tôi tên là...", "Mình là..."
        # Ignore if it's a question (e.g. "bạn biết tôi là ai không?", "tôi là ai")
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
                # Ensure it doesn't contain interrogative words or generic role words
                invalid_words = ["ai", "gì", "không", "sao", "nào", "thế", "người", "ai đó"]
                if not any(qw in name_words for qw in invalid_words):
                    if len(name.split()) <= 6:
                        fact = f"Tên người dùng là {name}"
                        if extra:
                            fact += f" ({extra})"
                        self.add_memory(category="user_profile", content=fact, keywords=name)
                        return {"category": "user_profile", "content": fact}
                elif "người" in name_words and extra == "":
                    # If user says "mình là người tạo ra bạn"
                    fact = f"Người dùng là {name}"
                    self.add_memory(category="user_profile", content=fact, keywords="tác giả người tạo")
                    return {"category": "user_profile", "content": fact}

        # 3. Project declarations: "Tôi đang làm dự án [X]"
        proj_match = re.search(r"(?:tôi\s+đang\s+(?:làm|phát\s+triển)\s+dự\s+án)\s+(.+)", message, re.IGNORECASE)
        if proj_match:
            proj_desc = proj_match.group(1).strip()
            fact = f"Người dùng đang phát triển dự án {proj_desc}"
            self.add_memory(category="project", content=fact, keywords="dự án project")
            return {"category": "project", "content": fact}

        return None

    def get_relevant_memory_context(self, user_query: str) -> str:
        """
        Assemble relevant memory strings into a concise context block for PromptManager.
        Includes user profile + search results matching the query.
        """
        memories = []

        # 1. Always fetch primary user profile memories (name, preferences)
        profiles = db.list_memories(category="user_profile")
        for p in profiles[:3]:
            memories.append(f"• Hồ sơ người dùng: {p['content']}")

        # 2. Search for query-relevant memories
        relevant = db.search_memories(user_query, limit=4)
        for r in relevant:
            entry = f"• [{r['category']}]: {r['content']}"
            if entry not in memories:
                memories.append(entry)

        if not memories:
            return ""

        return "\n".join(memories)

memory_manager = MemoryManager()
