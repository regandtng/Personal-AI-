"""
entity_graph.py
Bộ nhớ Thực thể & Quan hệ (Entity & Relationship Memory).
Lưu các thực thể (thiết bị, dự án, công cụ, người, khái niệm) và bộ ba quan hệ
(Subject -> Relation -> Object) trong SQLite để liên kết ngữ nghĩa xuyên phiên
và hỗ trợ giải quyết đại từ chính xác.
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from database.sqlite_db import db
from memory.semantic_store import strip_accents
from services.logger import logger


DEVICE_BRAND_PATTERN = re.compile(
    r"\b((?:asus|lenovo|dell|hp|acer|msi|macbook|iphone|samsung|xiaomi|oppo|thinkpad|vivobook|zenbook|ideapad)"
    r"(?:\s+[A-Za-z0-9\-\+]{1,20}){0,3})",
    re.IGNORECASE,
)

TECH_CATALOG: Dict[str, str] = {
    "python": "tool",
    "fastapi": "tool",
    "sqlite": "tool",
    "ollama": "tool",
    "qwen2.5": "tool",
    "gemma3": "tool",
    "whisper": "tool",
    "piper": "tool",
    "javascript": "tool",
    "docker": "tool",
    "windows 11": "tool",
    "windows 10": "tool",
    "ubuntu": "tool",
    "linux": "tool",
}


class EntityGraph:
    """Trích xuất, lưu trữ và truy vấn đồ thị thực thể - quan hệ."""

    @staticmethod
    def canonicalize(name: str) -> str:
        clean = strip_accents(name or "")
        clean = re.sub(r"[^\w\s\.\-\+]", " ", clean)
        return re.sub(r"\s+", " ", clean).strip()

    @staticmethod
    def _build_device_aliases(name: str) -> List[str]:
        canon = EntityGraph.canonicalize(name)
        parts = canon.split()
        aliases = {canon, name.lower().strip()}
        if parts:
            aliases.add(parts[0])
            aliases.add(f"may {parts[0]}")
            aliases.add(f"laptop {parts[0]}")
            aliases.add(f"con may {parts[0]}")
            if len(parts) > 1:
                aliases.add(parts[1])
                aliases.add(" ".join(parts[:2]))
        return sorted(a for a in aliases if len(a) >= 2)

    def register_entity(
        self,
        name: str,
        entity_type: str = "concept",
        aliases: Optional[List[str]] = None,
        attributes: Optional[Dict[str, Any]] = None,
        project_id: str = "global",
        confidence: float = 0.85,
    ) -> int:
        clean_name = re.sub(r"[\?\!\.\,\;]+$", "", (name or "").strip())
        canon = self.canonicalize(clean_name)
        if not canon or len(canon) < 2:
            return 0
        all_aliases = list(aliases or []) + [canon]
        if entity_type == "device":
            all_aliases.extend(self._build_device_aliases(clean_name))
        return db.upsert_entity(
            name=clean_name,
            canonical_name=canon,
            entity_type=entity_type,
            aliases=all_aliases,
            attributes=attributes,
            project_id=project_id,
            confidence=confidence,
        )

    def add_relation(
        self,
        subject_name: str,
        relation: str,
        object_name: str,
        subject_type: str = "concept",
        object_type: str = "concept",
        project_id: str = "global",
        session_id: str = "",
        confidence: float = 0.85,
    ) -> Optional[int]:
        sid = self.register_entity(subject_name, entity_type=subject_type, project_id=project_id, confidence=confidence)
        oid = self.register_entity(object_name, entity_type=object_type, project_id=project_id, confidence=confidence)
        if not sid or not oid or sid == oid:
            return None
        return db.add_entity_relation(sid, relation, oid, confidence=confidence, session_id=session_id)

    def extract_and_save(
        self,
        text: str,
        session_id: str = "",
        project_id: str = "global",
    ) -> List[Dict[str, Any]]:
        """Trích xuất thực thể và quan hệ từ câu người dùng bằng luật ngữ pháp Việt-Anh."""
        if not text or not text.strip() or text.strip().endswith("?"):
            return []

        lowered = text.lower()
        created_items: List[Dict[str, Any]] = []
        primary_devices: List[str] = []

        # 1. Thiết bị / Laptop / Điện thoại (Asus Vivobook, ThinkPad X1 Carbon, ...)
        for match in DEVICE_BRAND_PATTERN.finditer(text):
            raw_dev = match.group(1).strip()
            # Cắt bỏ động từ / giới từ nối đuôi nếu bị regex nuốt nhầm
            raw_dev = re.split(r"\s+(?:để|cho|thuộc|là|có|nên|rất|bị|dùng|chạy|này|đó|hôm|với|và)\b", raw_dev, maxsplit=1, flags=re.IGNORECASE)[0].strip()
            if len(raw_dev) < 3:
                continue
            eid = self.register_entity(raw_dev, entity_type="device", project_id=project_id, confidence=0.9)
            if eid:
                primary_devices.append(raw_dev)
                created_items.append({"entity": raw_dev, "type": "device"})
                # Tự suy loại nếu có từ khóa loại máy
                if any(k in lowered for k in ("laptop", "vivobook", "thinkpad", "zenbook", "macbook", "ideapad", "máy tính")):
                    self.add_relation(raw_dev, "là", "laptop", subject_type="device", object_type="concept", project_id=project_id, session_id=session_id)
                elif any(k in lowered for k in ("điện thoại", "iphone", "smartphone")):
                    self.add_relation(raw_dev, "là", "điện thoại", subject_type="device", object_type="concept", project_id=project_id, session_id=session_id)

        # 2. Dự án ("dự án X", "project X")
        project_names: List[str] = []
        proj_pattern = re.compile(r"(?:dự án|project)\s+([A-Za-z0-9À-ỹ_\- ]{2,40})", re.IGNORECASE)
        for m in proj_pattern.finditer(text):
            proj = re.split(r"\s*(?:[,\.\!\?]|bằng|với|dùng|có|để|cho|và|nhưng|nên)\s*", m.group(1).strip(), maxsplit=1, flags=re.IGNORECASE)[0].strip()
            if len(proj) >= 2 and proj.lower() not in {"này", "đó", "gì", "nào"}:
                self.register_entity(proj, entity_type="project", aliases=[f"dự án {proj.lower()}"], project_id=project_id, confidence=0.9)
                project_names.append(proj)
                created_items.append({"entity": proj, "type": "project"})

        # 3. Công nghệ / OS / Tool
        found_techs: List[str] = []
        for tech, ttype in TECH_CATALOG.items():
            if re.search(r"\b" + re.escape(tech) + r"\b", lowered):
                display = tech.title() if tech not in ("sqlite", "fastapi", "ollama", "qwen2.5", "gemma3") else {
                    "sqlite": "SQLite", "fastapi": "FastAPI", "ollama": "Ollama", "qwen2.5": "Qwen2.5", "gemma3": "Gemma3"
                }[tech]
                self.register_entity(display, entity_type=ttype, project_id=project_id, confidence=0.85)
                found_techs.append(display)

        # 4. Quan hệ rõ nghĩa giữa các thực thể
        # 4a. "<Device> ... thuộc dự án <Project>" hoặc "cho dự án <Project>"
        rel_proj = re.search(
            r"(?:thuộc|cho|phục vụ)\s+(dự án\s+[A-Za-z0-9À-ỹ_\- ]{2,35})",
            text,
            re.IGNORECASE,
        )
        if rel_proj and primary_devices:
            target_proj = re.split(r"[,\.\!\?]", rel_proj.group(1).strip())[0].strip()
            self.add_relation(
                primary_devices[0], "thuộc_dự_án", target_proj,
                subject_type="device", object_type="project",
                project_id=project_id, session_id=session_id, confidence=0.92,
            )

        # 4b. "<Device> ... dùng để <Mục đích>"
        rel_purpose = re.search(
            r"(?:dùng để|để)\s+(học tập|code|lập trình|làm việc|chạy AI cục bộ|thiết kế|nghiên cứu|[A-Za-z0-9À-ỹ ]{3,30})",
            text,
            re.IGNORECASE,
        )
        if rel_purpose and primary_devices:
            purpose = re.split(r"[,\.\!\?]", rel_purpose.group(1).strip())[0].strip()
            if purpose and len(purpose) >= 3:
                self.add_relation(
                    primary_devices[0], "dùng_cho", purpose,
                    subject_type="device", object_type="concept",
                    project_id=project_id, session_id=session_id, confidence=0.88,
                )

        # 4c. "<Project> ... bằng/dùng <Tech>"
        if project_names and found_techs:
            for tech in found_techs:
                self.add_relation(
                    project_names[0], "sử_dụng", tech,
                    subject_type="project", object_type="tool",
                    project_id=project_id, session_id=session_id, confidence=0.88,
                )

        # 4d. Quan hệ tường minh "X thuộc Y", "X là Y"
        explicit_rel = re.search(
            r"([A-ZÀ-Ỹ][A-Za-z0-9À-ỹ_\- ]{1,35})\s+(thuộc dự án|thuộc|dùng để|dùng cho)\s+([A-Za-z0-9À-ỹ_\- ]{2,40})",
            text,
        )
        if explicit_rel:
            subj = explicit_rel.group(1).strip()
            rel_word = explicit_rel.group(2).strip().lower().replace(" ", "_")
            obj = re.split(r"[,\.\!\?]", explicit_rel.group(3).strip())[0].strip()
            if len(subj) >= 2 and len(obj) >= 2:
                self.add_relation(subj, rel_word, obj, project_id=project_id, session_id=session_id, confidence=0.88)

        if created_items:
            logger.debug(f"[EntityGraph] Extracted {len(created_items)} entities from turn")
        return created_items

    def find_matching_entities(
        self,
        query: str,
        project_id: Optional[str] = None,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        """Tìm các thực thể trong đồ thị liên quan tới câu hỏi (kể cả qua alias)."""
        entities = db.list_entities(project_id=project_id, limit=120)
        if not entities or not query:
            return []

        q_canon = self.canonicalize(query)
        q_tokens = {t for t in q_canon.split() if len(t) >= 2}

        scored: List[Tuple[float, Dict[str, Any]]] = []
        for ent in entities:
            aliases = [self.canonicalize(a) for a in ent.get("aliases", [])]
            aliases.append(ent["canonical_name"])
            aliases = [a for a in aliases if a]

            best = 0.0
            for alias in aliases:
                if alias in q_canon:
                    best = max(best, 1.0 + 0.05 * len(alias.split()))
                else:
                    a_tokens = set(alias.split())
                    overlap = len(q_tokens & a_tokens)
                    if overlap > 0:
                        best = max(best, overlap / max(1, len(a_tokens)))

            if best >= 0.45:
                rels = db.list_entity_relations(entity_id=ent["id"], limit=6)
                ent_copy = dict(ent)
                ent_copy["relations"] = rels
                ent_copy["match_score"] = best
                scored.append((best, ent_copy))

        scored.sort(key=lambda x: (x[0], x[1].get("mention_count", 1)), reverse=True)
        return [item for _, item in scored[:limit]]

    def format_graph_context(self, entities: List[Dict[str, Any]]) -> str:
        """Biểu diễn gọn các thực thể và mối quan hệ để đưa vào System Prompt."""
        if not entities:
            return ""
        lines: List[str] = []
        for ent in entities:
            rels = ent.get("relations", [])
            if rels:
                rel_strs = []
                for r in rels[:4]:
                    if r["subject_id"] == ent["id"]:
                        rel_strs.append(f"{r['relation']} → {r['object_name']}")
                    else:
                        rel_strs.append(f"{r['subject_name']} → {r['relation']} → {ent['name']}")
                lines.append(f"• {ent['name']} ({ent['entity_type']}): {'; '.join(rel_strs)}")
            else:
                lines.append(f"• {ent['name']} ({ent['entity_type']})")
        return "\n".join(lines)

    def get_recent_entity_by_hint(
        self,
        hint_text: str = "",
        project_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Tìm thực thể gần nhất theo gợi ý loại ('máy', 'dự án', ...) khi giải quyết đại từ."""
        entities = db.list_entities(project_id=project_id, limit=30)
        if not entities:
            return None

        h_canon = self.canonicalize(hint_text)
        wanted_type: Optional[str] = None
        if any(k in h_canon for k in ("may", "laptop", "dien thoai", "thiet bi")):
            wanted_type = "device"
        elif any(k in h_canon for k in ("du an", "project")):
            wanted_type = "project"

        # Ưu tiên khớp loại hoặc alias trước, sau đó lấy thực thể được nhắc gần nhất
        for ent in entities:
            if wanted_type and ent.get("entity_type") == wanted_type:
                ent_copy = dict(ent)
                ent_copy["relations"] = db.list_entity_relations(entity_id=ent["id"], limit=4)
                return ent_copy

        if not wanted_type:
            top = dict(entities[0])
            top["relations"] = db.list_entity_relations(entity_id=top["id"], limit=4)
            return top
        return None


entity_graph = EntityGraph()
