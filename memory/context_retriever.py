"""
context_retriever.py (nâng cấp)
Truy xuất và tổng hợp ngữ cảnh từ:
- Lịch sử hội thoại ngắn hạn (short-term history)
- Bộ nhớ dài hạn (long-term memory)
- Kết quả giải quyết đại từ/thực thể (entity resolution)

Là điểm truy xuất duy nhất cho pipeline Context Management.
"""
from typing import List, Dict, Any, Optional, Tuple
from database.sqlite_db import db
from memory.memory_manager import memory_manager
from memory.memory_hierarchy import memory_hierarchy
from memory.entity_graph import entity_graph
from memory.episodic_store import episodic_store
from memory.entity_resolver import resolver
from memory.context_selector import selector
from services.logger import logger


class ContextRetriever:
    """
    Truy xuất thông minh toàn bộ ngữ cảnh phân cấp cho một phiên hội thoại:
    Working History + Hierarchical Memories + Entity Graph + Episodic Events.
    """

    def __init__(self):
        pass

    def get_conversation_context(
        self,
        session_id: str,
        user_query: str,
        history_limit: int = 50,
        memory_limit: int = 6,
        exclude_message_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """
        Trả về dict chứa:
        - history: danh sách tin nhắn đã được chọn/lọc (Working Memory)
        - memories: ký ức đã xếp hạng theo Semantic + FTS5 + Entity + Recency + Project
        - graph_entities: thực thể & quan hệ khớp ngữ nghĩa
        - episodes: sự kiện liên quan theo thời gian
        - project_id: mã dự án của phiên
        - resolved_message / resolutions: giải quyết đại từ
        """
        project_id = memory_hierarchy.resolve_session_project(session_id)

        # 1. Working Memory: lịch sử từ DB (loại trừ tin nhắn vừa lưu nếu có exclude_message_id)
        raw_history = db.get_messages(
            session_id,
            limit=history_limit,
            exclude_message_id=exclude_message_id,
        )
        history = [{"role": m["role"], "content": m["content"]} for m in raw_history]

        selected_history = selector.select_relevant_history(
            history=history,
            query=user_query,
            max_items=None
        )

        # 2. Giải quyết đại từ & tìm thực thể liên quan từ Entity Graph
        resolved_message, resolutions = resolver.resolve_pronouns(
            user_query, history, project_id=project_id
        )
        graph_query = resolved_message if resolved_message != user_query else user_query
        graph_entities = entity_graph.find_matching_entities(
            graph_query, project_id=project_id, limit=4
        )
        entity_terms = [e["name"] for e in graph_entities]
        for r in resolutions:
            if r.get("referent"):
                entity_terms.append(r["referent"])

        # 3. Intelligent Retrieval cho Hierarchical Memories (FTS5 + Semantic Vector + Project Scope)
        all_memories_raw = db.list_memories_with_vectors(include_inactive=False)
        scoped_memories = memory_hierarchy.filter_by_project_scope(
            all_memories_raw, session_project_id=project_id
        )

        fts_hits = db.search_memories_fts(graph_query, limit=12)
        fts_ids: Dict[int, float] = {}
        for idx, hit in enumerate(fts_hits):
            # bm25() âm hơn -> tốt hơn; chuẩn hóa theo thứ hạng [0.4 .. 1.0]
            fts_ids[hit["id"]] = max(0.4, 1.0 - idx * 0.05)

        selected_memories = selector.select_relevant_memories(
            memories=scoped_memories,
            query=graph_query,
            max_items=memory_limit,
            fts_ids=fts_ids,
            entity_terms=entity_terms,
            session_project_id=project_id,
        )
        touched_ids = [m["id"] for m in selected_memories if isinstance(m.get("id"), int)]
        if touched_ids:
            db.touch_memories(touched_ids)

        # 4. Episodic Memory: các sự kiện / quyết định / lỗi liên quan
        episodes = episodic_store.query_episodes(
            graph_query, project_id=project_id, limit=3
        )

        logger.debug(
            f"[ContextRetriever] session={session_id[:8]} proj={project_id} | "
            f"history={len(selected_history)}/{len(history)} | "
            f"memories={len(selected_memories)} | entities={len(graph_entities)} | "
            f"episodes={len(episodes)} | resolutions={len(resolutions)}"
        )

        return {
            "project_id": project_id,
            "history": selected_history,
            "raw_history": history,
            "memories": selected_memories,
            "graph_entities": graph_entities,
            "episodes": episodes,
            "resolved_message": resolved_message,
            "resolutions": resolutions,
            "aggregation_needed": resolver.detect_aggregation(user_query),
            "numbers_found": resolver.extract_numbers(history),
        }

    def get_history(self, session_id: str, limit: int = 30) -> List[Dict[str, str]]:
        """Backward-compatible: lấy lịch sử thuần từ DB."""
        raw = db.get_messages(session_id, limit=limit)
        return [{"role": m["role"], "content": m["content"]} for m in raw]

    def get_memory_context(self, query: str) -> Optional[str]:
        """Backward-compatible: lấy chuỗi ký ức dài hạn liên quan."""
        return memory_manager.get_relevant_memory_context(query)

context_retriever = ContextRetriever()
