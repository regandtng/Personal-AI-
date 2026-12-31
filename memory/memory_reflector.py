"""
memory_reflector.py
Memory Reflection – Tự phản tư & củng cố bộ nhớ sau mỗi lượt hội thoại:
1. Phát hiện thông tin đáng lưu mới (thiết bị, sở thích, công việc, hệ điều hành, ghi chú).
2. Phát hiện mâu thuẫn & tự động cập nhật (đánh dấu bản cũ superseded -> bản mới).
3. Gộp các thông tin trùng lặp ngữ nghĩa cao (merged).
4. Ghi nhận thực thể/quan hệ vào EntityGraph & sự kiện vào EpisodicStore.
5. Lưu nhật ký reflection_logs minh bạch (cho phép hoàn tác nếu cần).
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from database.sqlite_db import db
from memory.semantic_store import semantic_store, strip_accents
from memory.entity_graph import entity_graph
from memory.episodic_store import episodic_store
from memory.memory_hierarchy import memory_hierarchy
from services.logger import logger


# Các cặp mẫu nhận diện phát biểu sự thật có tính cập nhật / thay đổi trạng thái
CONTRADICTION_SLOTS: List[Tuple[str, Tuple[str, ...]]] = [
    ("user_name", ("tên người dùng là", "tên tôi là", "tên mình là")),
    ("os", ("windows 10", "windows 11", "ubuntu", "linux", "macos", "hệ điều hành")),
    ("primary_laptop", ("laptop", "asus", "vivobook", "thinkpad", "macbook", "dell", "hp", "lenovo", "máy tính")),
    ("color_code", ("mã màu là", "màu yêu thích là")),
    ("city", ("sống ở", "đang ở", "chuyển đến", "làm việc tại")),
    ("editor", ("vs code", "vscode", "pycharm", "cursor", "neovim", "vim")),
    ("model_pref", ("ưu tiên model", "dùng model", "chạy model", "gemma3", "qwen2.5")),
]

UPDATE_MARKERS = (
    "mới chuyển sang", "chuyển sang", "đổi sang", "mới đổi", "mới nâng cấp",
    "mới mua", "không còn dùng", "thay vì", "hiện tại là", "bây giờ dùng", "giờ dùng", "cập nhật",
)


class MemoryReflector:
    """Tự động phản tư và bảo trì chất lượng bộ nhớ dài hạn."""

    @staticmethod
    def _detect_slot(text: str) -> Optional[str]:
        lowered = (text or "").lower()
        for slot_name, cues in CONTRADICTION_SLOTS:
            if any(c in lowered for c in cues):
                return slot_name
        return None

    def _extract_candidate_facts(
        self, user_message: str, project_id: str
    ) -> List[Dict[str, Any]]:
        """Trích xuất thêm các thông tin ngầm đáng lưu (ngoài lệnh 'hãy nhớ...')."""
        text = (user_message or "").strip()
        if not text or text.endswith("?") or len(text) < 8:
            return []

        lowered = text.lower()
        candidates: List[Dict[str, Any]] = []

        # 1. Sở thích / phong cách ("mình thích...", "tôi thích...", "tôi ưu tiên...", "mình không thích...")
        pref_match = re.search(
            r"(?:tôi|mình)\s+(?:rất\s+)?(thích|không thích|ưu tiên|hay dùng)\s+([^,\.\!\?\n]{3,90})",
            text,
            re.IGNORECASE,
        )
        if pref_match:
            verb = pref_match.group(1).strip().lower()
            obj = pref_match.group(2).strip()
            if not any(q in obj.lower() for q in ("gì", "nào", "không", "sao")):
                candidates.append({
                    "category": "preference",
                    "content": f"Người dùng {verb} {obj}",
                    "keywords": obj,
                    "tier": "long_term",
                    "confidence": 0.84,
                })

        # 2. Thay đổi / sử dụng thiết bị, hệ điều hành, công cụ ("mình mới chuyển sang...", "mình đang dùng Asus Vivobook...")
        dev_or_change = re.search(
            r"(?:tôi|mình)\s+(?:mới\s+(?:mua|chuyển sang|đổi sang|nâng cấp lên)|đang\s+dùng|dùng)\s+([^,\.\!\?\n]{3,90})",
            text,
            re.IGNORECASE,
        )
        if dev_or_change:
            body = dev_or_change.group(1).strip()
            if len(body.split()) >= 2 and not body.lower().endswith(("gì", "không", "nào")):
                cat = "project" if ("dự án" in body.lower() or (project_id not in ("default", "global"))) else "fact"
                tier = "project" if cat == "project" else "long_term"
                candidates.append({
                    "category": cat,
                    "content": f"Người dùng dùng {body}" if "mới" not in lowered else text,
                    "keywords": body,
                    "tier": tier,
                    "confidence": 0.88 if any(m in lowered for m in UPDATE_MARKERS) else 0.82,
                })

        # 3. Khai báo dạng "X của tôi/mình là Y" hoặc "Mã màu là Y"
        attr_match = re.search(
            r"^([A-Za-zÀ-ỹ0-9 ]{2,35}(?:của\s+(?:tôi|mình))?)\s+là\s+([^,\.\!\?\n]{1,60})",
            text,
            re.IGNORECASE,
        )
        if attr_match:
            subj = attr_match.group(1).strip()
            val = attr_match.group(2).strip()
            if subj.lower() not in ("đây", "đó", "nó", "tôi", "mình", "bạn") and val.lower() not in ("gì", "ai", "sao"):
                candidates.append({
                    "category": "fact",
                    "content": f"{subj} là {val}",
                    "keywords": f"{subj} {val}",
                    "tier": "long_term",
                    "confidence": 0.85,
                })

        return candidates

    def consolidate_memory(
        self,
        session_id: str,
        category: str,
        content: str,
        keywords: str = "",
        tier: str = "long_term",
        project_id: str = "global",
        confidence: float = 0.85,
        source_text: str = "",
    ) -> Dict[str, Any]:
        """
        Kiểm tra mâu thuẫn & trùng lặp trước khi lưu, tự động cập nhật DB & ghi reflection_logs.
        """
        clean_content = content.strip()
        new_vec = semantic_store.encode_text(f"{clean_content} {keywords}".strip())
        new_slot = self._detect_slot(clean_content)
        has_update_cue = any(m in (source_text or clean_content).lower() for m in UPDATE_MARKERS)

        active_memories = db.list_memories_with_vectors(include_inactive=False)

        superseded_ids: List[int] = []
        merged_into_id: Optional[int] = None

        for old in active_memories:
            old_proj = old.get("project_id") or "global"
            if old_proj not in (project_id, "global") and project_id != "global":
                continue

            old_content = old["content"]
            if old_content.lower().strip() == clean_content.lower().strip():
                return {"action": "unchanged", "memory_id": old["id"]}

            old_vec = semantic_store.deserialize(old.get("embedding"), int(old.get("embedding_dim") or 0))
            if old_vec is None or old_vec.shape != new_vec.shape:
                old_vec = semantic_store.encode_text(f"{old_content} {old.get('keywords', '')}".strip())

            sim = semantic_store.cosine_similarity(new_vec, old_vec)
            old_slot = self._detect_slot(old_content)

            # A. Phát hiện mâu thuẫn / cập nhật thông tin đã thay đổi
            same_slot = new_slot is not None and new_slot == old_slot
            # Ví dụ: "Mã màu là đỏ" vs "Mã màu là xanh", hoặc "dùng Windows 10" vs "chuyển sang Windows 11"
            prefix_a = strip_accents(clean_content).split(" la ")[0] if " la " in strip_accents(clean_content) else ""
            prefix_b = strip_accents(old_content).split(" la ")[0] if " la " in strip_accents(old_content) else ""
            same_predicate = bool(prefix_a and prefix_a == prefix_b)

            if same_predicate or (same_slot and (has_update_cue or sim >= 0.45)):
                superseded_ids.append(old["id"])
                continue

            # B. Phát hiện trùng lặp ngữ nghĩa rất cao (không mâu thuẫn) -> Gộp
            if sim >= 0.88 and old.get("category") == category:
                merged_into_id = old["id"]
                merged_kw = ", ".join(sorted({
                    k.strip()
                    for k in (old.get("keywords", "") + "," + keywords).split(",")
                    if k.strip()
                }))
                # Giữ bản chi tiết/dài hơn
                best_content = clean_content if len(clean_content) > len(old_content) else old_content
                best_vec = semantic_store.encode_text(f"{best_content} {merged_kw}".strip())
                db.update_memory(
                    merged_into_id,
                    content=best_content,
                    keywords=merged_kw,
                    confidence=min(0.98, max(float(old.get("confidence", 0.85)), confidence) + 0.04),
                    embedding=semantic_store.serialize(best_vec),
                    embedding_dim=int(best_vec.size),
                )
                db.add_reflection_log(
                    session_id=session_id,
                    action_type="merged",
                    summary=f"Gộp ký ức trùng lặp: '{best_content[:70]}'",
                    detail={"kept_id": merged_into_id, "old_content": old_content, "new_content": clean_content},
                )
                return {"action": "merged", "memory_id": merged_into_id}

        # Lưu bản mới
        new_id = db.add_memory(
            category=category,
            content=clean_content,
            keywords=keywords,
            tier=tier,
            project_id=project_id,
            confidence=confidence,
            status="active",
            embedding=semantic_store.serialize(new_vec),
            embedding_dim=int(new_vec.size),
        )

        # Đánh dấu các bản mâu thuẫn cũ là superseded
        for old_id in superseded_ids:
            db.update_memory(old_id, status="superseded", superseded_by=new_id)
            db.add_reflection_log(
                session_id=session_id,
                action_type="superseded",
                summary=f"Cập nhật thay đổi: '{clean_content[:70]}'",
                detail={"old_id": old_id, "new_id": new_id},
            )
            logger.info(f"[MemoryReflector] Superseded memory id={old_id} -> id={new_id}")

        if not superseded_ids:
            db.add_reflection_log(
                session_id=session_id,
                action_type="added",
                summary=f"Tự động lưu [{category}]: {clean_content[:70]}",
                detail={"memory_id": new_id, "category": category, "tier": tier},
            )

        return {
            "action": "superseded" if superseded_ids else "added",
            "memory_id": new_id,
            "superseded_ids": superseded_ids,
        }

    def reflect_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_reply: str = "",
        already_extracted_content: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Thực thi trọn vẹn Memory Reflection cho 1 lượt hội thoại (chạy đồng bộ hoặc qua background task).
        """
        session_proj = memory_hierarchy.resolve_session_project(session_id)
        detected_proj = memory_hierarchy.detect_project_tag(user_message)
        mem_project_id = detected_proj or ("global" if session_proj == "default" else session_proj)

        report: Dict[str, Any] = {
            "entities_added": 0,
            "episode_id": None,
            "memory_actions": [],
        }

        try:
            # 1. Trích xuất thực thể & quan hệ (Entity Graph)
            extracted_entities = entity_graph.extract_and_save(
                user_message, session_id=session_id, project_id=mem_project_id
            )
            entity_names = [e["entity"] for e in extracted_entities]
            report["entities_added"] = len(extracted_entities)

            # 2. Ghi nhận sự kiện theo thời gian (Episodic Memory)
            ep_id = episodic_store.extract_and_save(
                session_id=session_id,
                user_message=user_message,
                assistant_reply=assistant_reply,
                project_id=session_proj,
                entities=entity_names,
            )
            report["episode_id"] = ep_id

            # 3. Trích xuất & hợp nhất ký ức (mâu thuẫn / trùng lặp / mới)
            # Nếu extract_from_user_message vừa lưu 1 fact tường minh, đối chiếu mâu thuẫn với ký ức cũ
            if already_extracted_content:
                self._reconcile_existing_entry(session_id, already_extracted_content, user_message)

            candidates = self._extract_candidate_facts(user_message, project_id=mem_project_id)
            for cand in candidates:
                if already_extracted_content and cand["content"].lower() == already_extracted_content.lower():
                    continue
                res = self.consolidate_memory(
                    session_id=session_id,
                    category=cand["category"],
                    content=cand["content"],
                    keywords=cand.get("keywords", ""),
                    tier=cand.get("tier", "long_term"),
                    project_id=mem_project_id if cand["category"] == "project" else "global",
                    confidence=cand.get("confidence", 0.84),
                    source_text=user_message,
                )
                report["memory_actions"].append(res)

            logger.debug(f"[MemoryReflector] Turn reflection complete: {report}")
        except Exception as e:
            logger.error(f"[MemoryReflector] Reflection failed: {e}")

        return report

    def _reconcile_existing_entry(self, session_id: str, saved_content: str, source_text: str):
        """Đối chiếu một ký ức vừa lưu bởi extract_from_user_message để tự động supersede bản cũ nếu mâu thuẫn."""
        active = db.list_memories_with_vectors(include_inactive=False)
        target = next((m for m in active if m["content"].strip().lower() == saved_content.strip().lower()), None)
        if not target:
            return
        new_slot = self._detect_slot(saved_content)
        new_vec = semantic_store.encode_text(saved_content)
        has_update_cue = any(m in (source_text or saved_content).lower() for m in UPDATE_MARKERS)
        prefix_new = strip_accents(saved_content).split(" la ")[0] if " la " in strip_accents(saved_content) else ""

        for old in active:
            if old["id"] == target["id"]:
                continue
            old_slot = self._detect_slot(old["content"])
            prefix_old = strip_accents(old["content"]).split(" la ")[0] if " la " in strip_accents(old["content"]) else ""
            old_vec = semantic_store.deserialize(old.get("embedding"), int(old.get("embedding_dim") or 0))
            if old_vec is None or old_vec.shape != new_vec.shape:
                old_vec = semantic_store.encode_text(old["content"])
            sim = semantic_store.cosine_similarity(new_vec, old_vec)

            if (prefix_new and prefix_new == prefix_old) or (new_slot and new_slot == old_slot and (has_update_cue or sim >= 0.45)):
                db.update_memory(old["id"], status="superseded", superseded_by=target["id"])
                db.add_reflection_log(
                    session_id=session_id,
                    action_type="superseded",
                    summary=f"Cập nhật thay đổi: '{saved_content[:70]}'",
                    detail={"old_id": old["id"], "new_id": target["id"]},
                )

    async def reflect_turn_async(
        self,
        session_id: str,
        user_message: str,
        assistant_reply: str = "",
        already_extracted_content: Optional[str] = None,
    ):
        """Phiên bản async chạy nền sau khi stream hoàn tất."""
        import asyncio
        await asyncio.to_thread(
            self.reflect_turn,
            session_id,
            user_message,
            assistant_reply,
            already_extracted_content,
        )


memory_reflector = MemoryReflector()
