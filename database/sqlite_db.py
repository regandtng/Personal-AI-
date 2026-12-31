import json
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any, Optional
from core.config import settings
from services.logger import logger

class Database:
    def __init__(self, db_path: Path = settings.db_path):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _get_connection(self):
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("PRAGMA busy_timeout=15000")
        try:
            yield conn
        finally:
            conn.close()

    def _init_db(self):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            
            # Sessions Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # Messages Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('system', 'user', 'assistant')),
                content TEXT NOT NULL,
                model TEXT,
                tokens_in INTEGER DEFAULT 0,
                tokens_out INTEGER DEFAULT 0,
                duration_ms INTEGER DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (session_id) REFERENCES sessions(id) ON DELETE CASCADE
            )
            """)

            # Key-Value Config / State Table
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS key_value_store (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # Memories Table (Long-term, Preferences, Project, Facts)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                category TEXT NOT NULL CHECK(category IN ('user_profile', 'preference', 'project', 'fact')),
                content TEXT NOT NULL,
                keywords TEXT DEFAULT '',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # Migration nhẹ: bổ sung cột images_json cho bảng messages nếu DB cũ chưa có
            cursor.execute("PRAGMA table_info(messages)")
            msg_cols = {row["name"] for row in cursor.fetchall()}
            if "images_json" not in msg_cols:
                cursor.execute("ALTER TABLE messages ADD COLUMN images_json TEXT DEFAULT ''")

            # Migration bảng sessions: hỗ trợ Project Memory (project_id)
            cursor.execute("PRAGMA table_info(sessions)")
            sess_cols = {row["name"] for row in cursor.fetchall()}
            if "project_id" not in sess_cols:
                cursor.execute("ALTER TABLE sessions ADD COLUMN project_id TEXT DEFAULT 'default'")

            # Migration bảng memories: hỗ trợ Hierarchical, Semantic & Reflection
            cursor.execute("PRAGMA table_info(memories)")
            mem_cols = {row["name"] for row in cursor.fetchall()}
            mem_migrations = {
                "tier": "TEXT DEFAULT 'long_term'",
                "project_id": "TEXT DEFAULT 'global'",
                "confidence": "REAL DEFAULT 0.85",
                "status": "TEXT DEFAULT 'active'",
                "superseded_by": "INTEGER DEFAULT NULL",
                "embedding": "BLOB DEFAULT NULL",
                "embedding_dim": "INTEGER DEFAULT 0",
                "last_accessed_at": "TIMESTAMP DEFAULT NULL",
            }
            for col_name, col_def in mem_migrations.items():
                if col_name not in mem_cols:
                    cursor.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_def}")

            # Bảng FTS5 cho tìm kiếm BM25 tiếng Việt tốc độ cao
            cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                content,
                keywords,
                tokenize='unicode61'
            )
            """)
            cursor.execute("""
            INSERT OR REPLACE INTO memories_fts(rowid, content, keywords)
            SELECT id, content, COALESCE(keywords, '')
            FROM memories
            WHERE COALESCE(status, 'active') = 'active'
              AND id NOT IN (SELECT rowid FROM memories_fts)
            """)

            # Bảng Thực thể & Quan hệ (Entity & Relationship Memory)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS entities (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                canonical_name TEXT NOT NULL UNIQUE,
                entity_type TEXT DEFAULT 'concept',
                aliases_json TEXT DEFAULT '[]',
                attributes_json TEXT DEFAULT '{}',
                project_id TEXT DEFAULT 'global',
                confidence REAL DEFAULT 0.85,
                mention_count INTEGER DEFAULT 1,
                last_mentioned_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            cursor.execute("""
            CREATE TABLE IF NOT EXISTS entity_relations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                subject_id INTEGER NOT NULL,
                relation TEXT NOT NULL,
                object_id INTEGER NOT NULL,
                confidence REAL DEFAULT 0.85,
                session_id TEXT DEFAULT '',
                status TEXT DEFAULT 'active',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (subject_id) REFERENCES entities(id) ON DELETE CASCADE,
                FOREIGN KEY (object_id) REFERENCES entities(id) ON DELETE CASCADE
            )
            """)

            # Bảng Sự kiện theo thời gian (Episodic Memory)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS episodes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT DEFAULT '',
                project_id TEXT DEFAULT 'default',
                event_type TEXT DEFAULT 'milestone',
                summary TEXT NOT NULL,
                entities_json TEXT DEFAULT '[]',
                importance REAL DEFAULT 0.7,
                embedding BLOB DEFAULT NULL,
                embedding_dim INTEGER DEFAULT 0,
                occurred_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # Nhật ký phản tư & củng cố bộ nhớ (Memory Reflection Audit Log)
            cursor.execute("""
            CREATE TABLE IF NOT EXISTS reflection_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT DEFAULT '',
                action_type TEXT NOT NULL,
                summary TEXT NOT NULL,
                detail_json TEXT DEFAULT '{}',
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """)

            # Commit DDL/DML trước khi chỉnh PRAGMA journal_mode / synchronous
            conn.commit()
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA temp_store=MEMORY")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON sessions(updated_at DESC)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_memories_status_tier ON memories(status, tier, project_id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_entities_canonical ON entities(canonical_name)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_relations_subject ON entity_relations(subject_id, status)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_episodes_session_proj ON episodes(session_id, project_id, occurred_at DESC)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_reflection_created ON reflection_logs(created_at DESC)")

            conn.commit()
            logger.info(f"Database initialized at {self.db_path}")

    def create_session(
        self, session_id: str, title: str = "Hội thoại mới", project_id: str = "default"
    ) -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO sessions (id, title, project_id) VALUES (?, ?, ?)",
                (session_id, title, project_id or "default")
            )
            conn.commit()
            return {"id": session_id, "title": title, "project_id": project_id or "default"}

    def list_sessions(self, query: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            q = (query or "").strip()
            if q:
                like = f"%{q}%"
                cursor.execute("""
                SELECT DISTINCT s.id, s.title, COALESCE(s.project_id, 'default') AS project_id,
                       s.created_at, s.updated_at
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                WHERE s.title LIKE ? OR m.content LIKE ?
                ORDER BY s.updated_at DESC
                """, (like, like))
            else:
                cursor.execute("""
                SELECT id, title, COALESCE(project_id, 'default') AS project_id,
                       created_at, updated_at
                FROM sessions
                ORDER BY updated_at DESC
                """)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, title, COALESCE(project_id, 'default') AS project_id,
                       created_at, updated_at
                FROM sessions WHERE id = ?
                """,
                (session_id,)
            )
            row = cursor.fetchone()
            return dict(row) if row else None

    def update_session_title(self, session_id: str, title: str):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE sessions SET title = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (title, session_id)
            )
            conn.commit()

    def update_session_project(self, session_id: str, project_id: str):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "UPDATE sessions SET project_id = ?, updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                ((project_id or "default").strip() or "default", session_id)
            )
            conn.commit()

    def delete_session(self, session_id: str):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))
            cursor.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
            conn.commit()

    def add_message(
        self,
        session_id: str,
        role: str,
        content: str,
        model: Optional[str] = None,
        tokens_in: int = 0,
        tokens_out: int = 0,
        duration_ms: int = 0,
        images_json: str = ""
    ) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO messages (session_id, role, content, model, tokens_in, tokens_out, duration_ms, images_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (session_id, role, content, model, tokens_in, tokens_out, duration_ms, images_json))
            
            # Update session timestamp
            cursor.execute(
                "UPDATE sessions SET updated_at = CURRENT_TIMESTAMP WHERE id = ?",
                (session_id,)
            )
            conn.commit()
            return cursor.lastrowid

    def get_messages(
        self,
        session_id: str,
        limit: int = 50,
        before_id: Optional[int] = None,
        exclude_message_id: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            conditions = ["session_id = ?"]
            params: List[Any] = [session_id]
            if before_id is not None:
                conditions.append("id < ?")
                params.append(before_id)
            if exclude_message_id is not None:
                conditions.append("id != ?")
                params.append(exclude_message_id)
            where_sql = " AND ".join(conditions)
            params.append(limit)
            cursor.execute(f"""
            SELECT * FROM (
                SELECT id, role, content, model, tokens_in, tokens_out, duration_ms, created_at,
                       COALESCE(images_json, '') AS images_json
                FROM messages
                WHERE {where_sql}
                ORDER BY id DESC
                LIMIT ?
            ) ORDER BY id ASC
            """, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def count_messages(self, session_id: str) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT COUNT(*) AS cnt FROM messages WHERE session_id = ?", (session_id,))
            row = cursor.fetchone()
            return int(row["cnt"]) if row else 0

    # --- Memory Management Methods ---
    def add_memory(
        self,
        category: str,
        content: str,
        keywords: str = "",
        tier: str = "long_term",
        project_id: str = "global",
        confidence: float = 0.85,
        status: str = "active",
        embedding: Optional[bytes] = None,
        embedding_dim: int = 0,
    ) -> int:
        clean_content = content.strip()
        clean_kw = keywords.strip()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO memories (
                category, content, keywords, tier, project_id,
                confidence, status, embedding, embedding_dim, last_accessed_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            """, (
                category, clean_content, clean_kw, tier, project_id,
                confidence, status, embedding, embedding_dim
            ))
            mem_id = cursor.lastrowid
            if status == "active":
                cursor.execute(
                    "INSERT OR REPLACE INTO memories_fts(rowid, content, keywords) VALUES (?, ?, ?)",
                    (mem_id, clean_content, clean_kw),
                )
            conn.commit()
            logger.info(f"Memory added [{category}/{tier}]: {clean_content[:40]}...")
            return mem_id

    def update_memory(
        self,
        memory_id: int,
        content: Optional[str] = None,
        keywords: Optional[str] = None,
        tier: Optional[str] = None,
        project_id: Optional[str] = None,
        confidence: Optional[float] = None,
        status: Optional[str] = None,
        superseded_by: Optional[int] = None,
        embedding: Optional[bytes] = None,
        embedding_dim: Optional[int] = None,
    ):
        fields: List[str] = []
        params: List[Any] = []
        if content is not None:
            fields.append("content = ?")
            params.append(content.strip())
        if keywords is not None:
            fields.append("keywords = ?")
            params.append(keywords.strip())
        if tier is not None:
            fields.append("tier = ?")
            params.append(tier)
        if project_id is not None:
            fields.append("project_id = ?")
            params.append(project_id)
        if confidence is not None:
            fields.append("confidence = ?")
            params.append(confidence)
        if status is not None:
            fields.append("status = ?")
            params.append(status)
        if superseded_by is not None:
            fields.append("superseded_by = ?")
            params.append(superseded_by)
        if embedding is not None:
            fields.append("embedding = ?")
            params.append(embedding)
        if embedding_dim is not None:
            fields.append("embedding_dim = ?")
            params.append(embedding_dim)
        if not fields:
            return

        fields.append("updated_at = CURRENT_TIMESTAMP")
        params.append(memory_id)

        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"UPDATE memories SET {', '.join(fields)} WHERE id = ?", params)
            cursor.execute(
                "SELECT id, content, COALESCE(keywords, '') AS keywords, COALESCE(status, 'active') AS status FROM memories WHERE id = ?",
                (memory_id,),
            )
            row = cursor.fetchone()
            if row:
                if row["status"] == "active":
                    cursor.execute(
                        "INSERT OR REPLACE INTO memories_fts(rowid, content, keywords) VALUES (?, ?, ?)",
                        (row["id"], row["content"], row["keywords"]),
                    )
                else:
                    cursor.execute("DELETE FROM memories_fts WHERE rowid = ?", (row["id"],))
            conn.commit()

    def touch_memories(self, memory_ids: List[int]):
        if not memory_ids:
            return
        with self._get_connection() as conn:
            cursor = conn.cursor()
            placeholders = ",".join("?" for _ in memory_ids)
            cursor.execute(
                f"UPDATE memories SET last_accessed_at = CURRENT_TIMESTAMP WHERE id IN ({placeholders})",
                memory_ids,
            )
            conn.commit()

    def list_memories(
        self,
        category: Optional[str] = None,
        tier: Optional[str] = None,
        project_id: Optional[str] = None,
        include_inactive: bool = False,
    ) -> List[Dict[str, Any]]:
        """Trả về danh sách memories JSON-safe (không kèm binary embedding)."""
        conditions = []
        params: List[Any] = []
        if not include_inactive:
            conditions.append("COALESCE(status, 'active') = 'active'")
        if category:
            conditions.append("category = ?")
            params.append(category)
        if tier:
            conditions.append("COALESCE(tier, 'long_term') = ?")
            params.append(tier)
        if project_id:
            conditions.append("COALESCE(project_id, 'global') = ?")
            params.append(project_id)

        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
            SELECT id, category, content, COALESCE(keywords, '') AS keywords,
                   COALESCE(tier, 'long_term') AS tier,
                   COALESCE(project_id, 'global') AS project_id,
                   COALESCE(confidence, 0.85) AS confidence,
                   COALESCE(status, 'active') AS status,
                   superseded_by,
                   COALESCE(embedding_dim, 0) AS embedding_dim,
                   last_accessed_at, created_at, updated_at
            FROM memories
            {where_sql}
            ORDER BY updated_at DESC, id DESC
            """, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def list_memories_with_vectors(self, include_inactive: bool = False) -> List[Dict[str, Any]]:
        where_sql = "" if include_inactive else "WHERE COALESCE(status, 'active') = 'active'"
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
            SELECT id, category, content, COALESCE(keywords, '') AS keywords,
                   COALESCE(tier, 'long_term') AS tier,
                   COALESCE(project_id, 'global') AS project_id,
                   COALESCE(confidence, 0.85) AS confidence,
                   COALESCE(status, 'active') AS status,
                   superseded_by, embedding, COALESCE(embedding_dim, 0) AS embedding_dim,
                   last_accessed_at, created_at, updated_at
            FROM memories
            {where_sql}
            ORDER BY updated_at DESC, id DESC
            """)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def delete_memory(self, memory_id: int):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memories_fts WHERE rowid = ?", (memory_id,))
            cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
            logger.info(f"Memory deleted id={memory_id}")

    def search_memories_fts(self, query: str, limit: int = 12) -> List[Dict[str, Any]]:
        """Tìm kiếm memories nhanh bằng SQLite FTS5 BM25."""
        tokens = re.findall(r"[^\W_]+", (query or "").lower())
        tokens = [t for t in tokens if len(t) > 1]
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"*' for t in tokens[:10])
        with self._get_connection() as conn:
            cursor = conn.cursor()
            try:
                cursor.execute("""
                SELECT m.id, m.category, m.content, COALESCE(m.keywords, '') AS keywords,
                       COALESCE(m.tier, 'long_term') AS tier,
                       COALESCE(m.project_id, 'global') AS project_id,
                       COALESCE(m.confidence, 0.85) AS confidence,
                       COALESCE(m.status, 'active') AS status,
                       m.created_at, m.updated_at,
                       bm25(memories_fts) AS bm25_score
                FROM memories_fts f
                JOIN memories m ON m.id = f.rowid
                WHERE memories_fts MATCH ? AND COALESCE(m.status, 'active') = 'active'
                ORDER BY bm25_score ASC
                LIMIT ?
                """, (fts_query, limit))
                rows = cursor.fetchall()
                return [dict(row) for row in rows]
            except sqlite3.OperationalError:
                return self.search_memories(query, limit=limit)

    def search_memories(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Search active memories by matching tokens/keywords in content and keywords columns.
        """
        words = [w.strip() for w in query.lower().split() if len(w.strip()) > 1]
        if not words:
            return self.list_memories()[:limit]

        with self._get_connection() as conn:
            cursor = conn.cursor()
            like_clauses = " OR ".join(["content LIKE ? OR keywords LIKE ?" for _ in words])
            params: List[Any] = []
            for w in words:
                params.extend([f"%{w}%", f"%{w}%"])

            sql = f"""
            SELECT id, category, content, COALESCE(keywords, '') AS keywords,
                   COALESCE(tier, 'long_term') AS tier,
                   COALESCE(project_id, 'global') AS project_id,
                   COALESCE(confidence, 0.85) AS confidence,
                   COALESCE(status, 'active') AS status,
                   created_at, updated_at
            FROM memories
            WHERE COALESCE(status, 'active') = 'active' AND ({like_clauses})
            ORDER BY updated_at DESC
            LIMIT ?
            """
            params.append(limit)
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    # --- Entity & Relationship Memory Methods ---
    def upsert_entity(
        self,
        name: str,
        canonical_name: str,
        entity_type: str = "concept",
        aliases: Optional[List[str]] = None,
        attributes: Optional[Dict[str, Any]] = None,
        project_id: str = "global",
        confidence: float = 0.85,
    ) -> int:
        aliases_list = [a.strip().lower() for a in (aliases or []) if a and a.strip()]
        attrs_dict = attributes or {}
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id, aliases_json, attributes_json, entity_type, mention_count FROM entities WHERE canonical_name = ?",
                (canonical_name,),
            )
            existing = cursor.fetchone()
            if existing:
                old_aliases = json.loads(existing["aliases_json"] or "[]")
                merged_aliases = sorted(set(old_aliases) | set(aliases_list))
                old_attrs = json.loads(existing["attributes_json"] or "{}")
                merged_attrs = {**old_attrs, **attrs_dict}
                next_type = entity_type if existing["entity_type"] == "concept" else existing["entity_type"]
                cursor.execute("""
                UPDATE entities
                SET name = CASE WHEN LENGTH(?) > LENGTH(name) THEN ? ELSE name END,
                    entity_type = ?,
                    aliases_json = ?,
                    attributes_json = ?,
                    confidence = MAX(confidence, ?),
                    mention_count = mention_count + 1,
                    last_mentioned_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """, (
                    name, name, next_type,
                    json.dumps(merged_aliases, ensure_ascii=False),
                    json.dumps(merged_attrs, ensure_ascii=False),
                    confidence, existing["id"],
                ))
                conn.commit()
                return int(existing["id"])

            cursor.execute("""
            INSERT INTO entities (
                name, canonical_name, entity_type, aliases_json,
                attributes_json, project_id, confidence
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, (
                name.strip(),
                canonical_name,
                entity_type,
                json.dumps(sorted(set(aliases_list)), ensure_ascii=False),
                json.dumps(attrs_dict, ensure_ascii=False),
                project_id,
                confidence,
            ))
            conn.commit()
            return cursor.lastrowid

    def add_entity_relation(
        self,
        subject_id: int,
        relation: str,
        object_id: int,
        confidence: float = 0.85,
        session_id: str = "",
    ) -> int:
        rel_clean = relation.strip().lower()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT id FROM entity_relations
            WHERE subject_id = ? AND relation = ? AND object_id = ? AND status = 'active'
            """, (subject_id, rel_clean, object_id))
            row = cursor.fetchone()
            if row:
                cursor.execute("""
                UPDATE entity_relations
                SET confidence = MAX(confidence, ?), updated_at = CURRENT_TIMESTAMP
                WHERE id = ?
                """, (confidence, row["id"]))
                conn.commit()
                return int(row["id"])

            cursor.execute("""
            INSERT INTO entity_relations (subject_id, relation, object_id, confidence, session_id, status)
            VALUES (?, ?, ?, ?, ?, 'active')
            """, (subject_id, rel_clean, object_id, confidence, session_id))
            conn.commit()
            return cursor.lastrowid

    def list_entities(self, project_id: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if project_id and project_id != "all":
                cursor.execute("""
                SELECT * FROM entities
                WHERE project_id IN (?, 'global')
                ORDER BY last_mentioned_at DESC, mention_count DESC
                LIMIT ?
                """, (project_id, limit))
            else:
                cursor.execute("""
                SELECT * FROM entities
                ORDER BY last_mentioned_at DESC, mention_count DESC
                LIMIT ?
                """, (limit,))
            rows = cursor.fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["aliases"] = json.loads(item.pop("aliases_json", "[]") or "[]")
                item["attributes"] = json.loads(item.pop("attributes_json", "{}") or "{}")
                out.append(item)
            return out

    def list_entity_relations(
        self, entity_id: Optional[int] = None, limit: int = 100
    ) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            where = "WHERE r.status = 'active'"
            params: List[Any] = []
            if entity_id is not None:
                where += " AND (r.subject_id = ? OR r.object_id = ?)"
                params.extend([entity_id, entity_id])
            params.append(limit)
            cursor.execute(f"""
            SELECT r.id, r.subject_id, s.name AS subject_name, s.entity_type AS subject_type,
                   r.relation, r.object_id, o.name AS object_name, o.entity_type AS object_type,
                   r.confidence, r.session_id, r.status, r.created_at, r.updated_at
            FROM entity_relations r
            JOIN entities s ON s.id = r.subject_id
            JOIN entities o ON o.id = r.object_id
            {where}
            ORDER BY r.updated_at DESC, r.id DESC
            LIMIT ?
            """, params)
            rows = cursor.fetchall()
            return [dict(r) for r in rows]

    # --- Episodic Memory Methods ---
    def add_episode(
        self,
        session_id: str,
        summary: str,
        event_type: str = "milestone",
        project_id: str = "default",
        entities: Optional[List[str]] = None,
        importance: float = 0.7,
        embedding: Optional[bytes] = None,
        embedding_dim: int = 0,
    ) -> int:
        clean_summary = summary.strip()
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "SELECT id FROM episodes WHERE session_id = ? AND LOWER(summary) = LOWER(?)",
                (session_id, clean_summary),
            )
            existing = cursor.fetchone()
            if existing:
                return int(existing["id"])

            cursor.execute("""
            INSERT INTO episodes (
                session_id, project_id, event_type, summary,
                entities_json, importance, embedding, embedding_dim
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                session_id,
                project_id or "default",
                event_type,
                clean_summary,
                json.dumps(entities or [], ensure_ascii=False),
                importance,
                embedding,
                embedding_dim,
            ))
            conn.commit()
            return cursor.lastrowid

    def list_episodes(
        self,
        project_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 50,
        include_vectors: bool = False,
    ) -> List[Dict[str, Any]]:
        conditions = []
        params: List[Any] = []
        if project_id and project_id not in ("all", "default"):
            conditions.append("project_id IN (?, 'default', 'global')")
            params.append(project_id)
        if session_id:
            conditions.append("session_id = ?")
            params.append(session_id)
        where_sql = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        params.append(limit)
        vec_cols = ", embedding, embedding_dim" if include_vectors else ""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(f"""
            SELECT id, session_id, project_id, event_type, summary, entities_json,
                   importance, occurred_at{vec_cols}
            FROM episodes
            {where_sql}
            ORDER BY occurred_at DESC, id DESC
            LIMIT ?
            """, params)
            rows = cursor.fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["entities"] = json.loads(item.pop("entities_json", "[]") or "[]")
                out.append(item)
            return out

    # --- Memory Reflection Logs ---
    def add_reflection_log(
        self,
        session_id: str,
        action_type: str,
        summary: str,
        detail: Optional[Dict[str, Any]] = None,
    ) -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO reflection_logs (session_id, action_type, summary, detail_json)
            VALUES (?, ?, ?, ?)
            """, (
                session_id,
                action_type,
                summary.strip(),
                json.dumps(detail or {}, ensure_ascii=False),
            ))
            conn.commit()
            return cursor.lastrowid

    def list_reflection_logs(self, limit: int = 40) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            SELECT id, session_id, action_type, summary, detail_json, created_at
            FROM reflection_logs
            ORDER BY created_at DESC, id DESC
            LIMIT ?
            """, (limit,))
            rows = cursor.fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item["detail"] = json.loads(item.pop("detail_json", "{}") or "{}")
                out.append(item)
            return out

    def undo_reflection_log(self, log_id: int) -> bool:
        """Hoàn tác thao tác superseded hoặc merged do Memory Reflection tự động cập nhật."""
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM reflection_logs WHERE id = ?", (log_id,))
            row = cursor.fetchone()
            if not row:
                return False
            detail = json.loads(row["detail_json"] or "{}")
            action = row["action_type"]

            if action == "superseded":
                old_id = detail.get("old_id")
                new_id = detail.get("new_id")
                if old_id:
                    cursor.execute(
                        "UPDATE memories SET status = 'active', superseded_by = NULL WHERE id = ?",
                        (old_id,),
                    )
                    cursor.execute("SELECT id, content, COALESCE(keywords, '') AS kw FROM memories WHERE id = ?", (old_id,))
                    m_old = cursor.fetchone()
                    if m_old:
                        cursor.execute(
                            "INSERT OR REPLACE INTO memories_fts(rowid, content, keywords) VALUES (?, ?, ?)",
                            (m_old["id"], m_old["content"], m_old["kw"]),
                        )
                if new_id:
                    cursor.execute("DELETE FROM memories_fts WHERE rowid = ?", (new_id,))
                    cursor.execute("UPDATE memories SET status = 'reverted' WHERE id = ?", (new_id,))
            elif action == "added":
                new_id = detail.get("memory_id")
                if new_id:
                    cursor.execute("DELETE FROM memories_fts WHERE rowid = ?", (new_id,))
                    cursor.execute("DELETE FROM memories WHERE id = ?", (new_id,))
            else:
                return False

            cursor.execute("DELETE FROM reflection_logs WHERE id = ?", (log_id,))
            conn.commit()
            return True

db = Database()
