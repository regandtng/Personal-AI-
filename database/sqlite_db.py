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
            cols = {row["name"] for row in cursor.fetchall()}
            if "images_json" not in cols:
                cursor.execute("ALTER TABLE messages ADD COLUMN images_json TEXT DEFAULT ''")

            # Bật WAL mode & tạo index để tăng tốc đọc/ghi lịch sử hội thoại
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=NORMAL")
            cursor.execute("PRAGMA temp_store=MEMORY")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_messages_session_id ON messages(session_id, id)")
            cursor.execute("CREATE INDEX IF NOT EXISTS idx_sessions_updated_at ON sessions(updated_at DESC)")

            conn.commit()
            logger.info(f"Database initialized at {self.db_path}")

    def create_session(self, session_id: str, title: str = "Hội thoại mới") -> Dict[str, Any]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute(
                "INSERT INTO sessions (id, title) VALUES (?, ?)",
                (session_id, title)
            )
            conn.commit()
            return {"id": session_id, "title": title}

    def list_sessions(self, query: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            q = (query or "").strip()
            if q:
                like = f"%{q}%"
                cursor.execute("""
                SELECT DISTINCT s.id, s.title, s.created_at, s.updated_at
                FROM sessions s
                LEFT JOIN messages m ON m.session_id = s.id
                WHERE s.title LIKE ? OR m.content LIKE ?
                ORDER BY s.updated_at DESC
                """, (like, like))
            else:
                cursor.execute("SELECT id, title, created_at, updated_at FROM sessions ORDER BY updated_at DESC")
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT id, title, created_at, updated_at FROM sessions WHERE id = ?", (session_id,))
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
    def add_memory(self, category: str, content: str, keywords: str = "") -> int:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
            INSERT INTO memories (category, content, keywords)
            VALUES (?, ?, ?)
            """, (category, content.strip(), keywords.strip()))
            conn.commit()
            logger.info(f"Memory added [{category}]: {content[:40]}...")
            return cursor.lastrowid

    def list_memories(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._get_connection() as conn:
            cursor = conn.cursor()
            if category:
                cursor.execute("""
                SELECT id, category, content, keywords, created_at, updated_at
                FROM memories
                WHERE category = ?
                ORDER BY updated_at DESC, id DESC
                """, (category,))
            else:
                cursor.execute("""
                SELECT id, category, content, keywords, created_at, updated_at
                FROM memories
                ORDER BY updated_at DESC, id DESC
                """)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

    def delete_memory(self, memory_id: int):
        with self._get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.commit()
            logger.info(f"Memory deleted id={memory_id}")

    def search_memories(self, query: str, limit: int = 5) -> List[Dict[str, Any]]:
        """
        Search memories by matching tokens/keywords in content and keywords columns.
        """
        words = [w.strip() for w in query.lower().split() if len(w.strip()) > 1]
        if not words:
            return self.list_memories()[:limit]

        with self._get_connection() as conn:
            cursor = conn.cursor()
            # Simple, effective multi-keyword matching
            like_clauses = " OR ".join(["content LIKE ? OR keywords LIKE ?" for _ in words])
            params = []
            for w in words:
                params.extend([f"%{w}%", f"%{w}%"])
            
            sql = f"""
            SELECT id, category, content, keywords, created_at, updated_at
            FROM memories
            WHERE {like_clauses}
            ORDER BY updated_at DESC
            LIMIT ?
            """
            params.append(limit)
            cursor.execute(sql, params)
            rows = cursor.fetchall()
            return [dict(row) for row in rows]

db = Database()
