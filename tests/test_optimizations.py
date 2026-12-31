import asyncio
import contextlib
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

_TEMP_DIR = tempfile.TemporaryDirectory()
TEST_DB = Path(_TEMP_DIR.name) / "test_opt.db"

import core.config as core_config

core_config.settings.db_path = TEST_DB

import httpx
from app.main import app
from core.ai_engine import ai_engine
from core.ollama_client import ollama_client
from core.orchestrator import orchestrator
from database.sqlite_db import db
from memory.context_manager import context_manager
from memory.context_selector import selector
from memory.context_summarizer import summarizer
from memory.memory_manager import memory_manager


class TestOptimizations(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        db.db_path = TEST_DB
        db._init_db()

    @classmethod
    def tearDownClass(cls):
        try:
            _TEMP_DIR.cleanup()
        except Exception:
            pass

    def _clear_tables(self):
        with contextlib.closing(sqlite3.connect(TEST_DB)) as conn:
            conn.execute("DELETE FROM messages")
            conn.execute("DELETE FROM sessions")
            conn.execute("DELETE FROM memories")
            conn.commit()

    def test_01_sqlite_wal_indexes_and_pagination(self):
        self._clear_tables()
        with contextlib.closing(sqlite3.connect(TEST_DB)) as conn:
            journal_mode = conn.execute("PRAGMA journal_mode").fetchone()[0]
            indexes = {
                row[0]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='index'"
                ).fetchall()
            }
        self.assertEqual(journal_mode.lower(), "wal")
        self.assertIn("idx_messages_session_id", indexes)
        self.assertIn("idx_sessions_updated_at", indexes)

        db.create_session("s1", "Python Local AI")
        db.create_session("s2", "Mua sắm siêu thị")

        filtered = db.list_sessions(query="Python")
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["id"], "s1")

        ids = []
        for i in range(5):
            msg_id = db.add_message("s1", "user" if i % 2 == 0 else "assistant", f"msg-{i}")
            ids.append(msg_id)

        self.assertEqual(db.count_messages("s1"), 5)

        latest_two = db.get_messages("s1", limit=2)
        self.assertEqual([m["content"] for m in latest_two], ["msg-3", "msg-4"])

        older_two = db.get_messages("s1", limit=2, before_id=latest_two[0]["id"])
        self.assertEqual([m["content"] for m in older_two], ["msg-1", "msg-2"])

        excluded = db.get_messages("s1", limit=10, exclude_message_id=ids[-1])
        self.assertEqual([m["content"] for m in excluded], ["msg-0", "msg-1", "msg-2", "msg-3"])

    def test_02_orchestrator_auto_title_and_api_pagination(self):
        self._clear_tables()
        db.create_session("auto_s1", "Cuộc trò chuyện mới")

        async def _fake_stream(*args, **kwargs):
            yield {"event": "token", "content": "Xin chào!"}
            yield {"event": "done", "duration": 0.1, "eval_count": 3}

        async def _run():
            with patch.object(ai_engine, "generate_response_stream", side_effect=_fake_stream):
                events = []
                async for ev in orchestrator.handle_user_chat(
                    "auto_s1", "   Hôm nay   trời   nắng   đẹp   quá bạn ơi   "
                ):
                    events.append(ev)
                self.assertTrue(any(e["event"] == "done" for e in events))

            sessions = db.list_sessions(query="nắng đẹp")
            self.assertEqual(len(sessions), 1)
            self.assertTrue(sessions[0]["title"].startswith("Hôm nay trời nắng đẹp"))

            for i in range(4):
                db.add_message("auto_s1", "user", f"history-{i}")

            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_search = await client.get("/api/sessions", params={"q": "nắng đẹp"})
                self.assertEqual(r_search.status_code, 200)
                self.assertEqual(len(r_search.json()["sessions"]), 1)

                r_patch = await client.patch(
                    "/api/sessions/auto_s1", json={"title": "Tiêu đề đã đổi"}
                )
                self.assertEqual(r_patch.status_code, 200)
                self.assertEqual(r_patch.json()["title"], "Tiêu đề đã đổi")

                r_page1 = await client.get(
                    "/api/sessions/auto_s1/messages", params={"limit": 2}
                )
                self.assertEqual(r_page1.status_code, 200)
                p1 = r_page1.json()
                self.assertEqual(p1["total"], 4)
                self.assertTrue(p1["has_more"])
                self.assertEqual([m["content"] for m in p1["messages"]], ["history-2", "history-3"])

                first_id = p1["messages"][0]["id"]
                r_page2 = await client.get(
                    "/api/sessions/auto_s1/messages",
                    params={"limit": 2, "before_id": first_id},
                )
                self.assertEqual(r_page2.status_code, 200)
                p2 = r_page2.json()
                self.assertFalse(p2["has_more"])
                self.assertEqual([m["content"] for m in p2["messages"]], ["history-0", "history-1"])

        asyncio.run(_run())

    def test_03_context_deduplication_and_no_duplicate_user_msg(self):
        self._clear_tables()
        db.create_session("ctx_s1", "Context Test")
        db.add_message("ctx_s1", "user", "Mình thích màu xanh")
        db.add_message("ctx_s1", "assistant", "Mình đã ghi nhớ bạn thích màu xanh.")

        captured_messages = []

        async def _fake_chat_stream(messages, model=None, **kwargs):
            captured_messages.extend(messages)
            yield {"message": {"content": "Màu xanh rất đẹp."}, "done": False}
            yield {"message": {"content": ""}, "done": True, "eval_count": 5}

        async def _run():
            with (
                patch.object(ollama_client, "is_alive", return_value=True),
                patch.object(ollama_client, "chat_stream", side_effect=_fake_chat_stream),
                patch.object(memory_manager, "extract_from_user_message", return_value=[]),
            ):
                tokens = []
                async for ev in ai_engine.generate_response_stream(
                    "ctx_s1", "Mình thích màu gì?"
                ):
                    if ev.get("type") == "token":
                        tokens.append(ev["content"])
                self.assertEqual("".join(tokens), "Màu xanh rất đẹp.")

        asyncio.run(_run())

        user_msgs = [m for m in captured_messages if m.get("role") == "user"]
        occurrences = sum(1 for m in user_msgs if "Mình thích màu gì?" in m.get("content", ""))
        self.assertEqual(occurrences, 1, f"Expected user message once, got {captured_messages}")

    def test_04_context_selector_punctuation_and_summarizer_budget(self):
        history = [
            {"role": "user", "content": f"Chủ đề sớm số {i}: thảo luận về python và fastapi."}
            if i == 0
            else {"role": "user", "content": f"Tin nhắn nhiễu số {i} không liên quan gì cả."}
            for i in range(18)
        ]
        history[2] = {"role": "user", "content": "Chi tiết thêm về cấu hình database sqlite."}
        history[16] = {"role": "assistant", "content": "Đã xong phần kiểm thử cuối."}
        history[17] = {"role": "user", "content": "Tin nhắn gần nhất."}

        selected = selector.select_relevant_history(
            history, "Cấu hình python? sqlite!"
        )
        contents = [m["content"] for m in selected]
        self.assertTrue(any("python" in c for c in contents))
        self.assertTrue(any("sqlite" in c for c in contents))
        # Chronological order preserved
        indices = [history.index(m) for m in selected]
        self.assertEqual(indices, sorted(indices))

        # Summarizer preserves both early and late topics
        long_history = []
        for i in range(14):
            long_history.append({"role": "user", "content": f"EarlyOrLateTopic-{i}"})
            long_history.append({"role": "assistant", "content": f"Reply-{i}"})
        summarized = summarizer.summarize(long_history, keep_recent=4)
        self.assertEqual(summarized[0]["role"], "system")
        self.assertIn("EarlyOrLateTopic-0", summarized[0]["content"])
        self.assertIn("EarlyOrLateTopic-11", summarized[0]["content"])
        self.assertEqual(len(summarized), 5)

        # Context manager budget enforcement
        self._clear_tables()
        db.create_session("budget_s1", "Budget Test")
        for i in range(20):
            db.add_message("budget_s1", "user", f"Nội dung dài dòng thứ {i} " + ("abc " * 40))
            db.add_message("budget_s1", "assistant", f"Phản hồi dài dòng thứ {i} " + ("xyz " * 40))

        prev_budget = context_manager.max_history_tokens
        try:
            context_manager.max_history_tokens = 1100
            ctx = context_manager.build_context(
                "budget_s1",
                "Tóm tắt lại giúp mình nhé",
                history_limit=40,
            )
        finally:
            context_manager.max_history_tokens = prev_budget

        total_tokens = sum(selector.estimate_tokens(m.get("content", "")) for m in ctx["messages"])
        self.assertLessEqual(total_tokens, 1300)

    def test_05_ollama_client_pooling_and_stream_cancellation(self):
        async def _check_pool():
            c1 = ollama_client._get_client()
            c2 = ollama_client._get_client()
            self.assertIs(c1, c2)

        asyncio.run(_check_pool())

        self._clear_tables()
        db.create_session("cancel_s1", "Cancel Test")

        async def _slow_stream(*args, **kwargs):
            yield {"message": {"content": "Một nửa "}, "done": False}
            await asyncio.sleep(0.01)
            raise asyncio.CancelledError()

        async def _run_cancel():
            with (
                patch.object(ollama_client, "is_alive", return_value=True),
                patch.object(ollama_client, "chat_stream", side_effect=_slow_stream),
                patch.object(memory_manager, "extract_from_user_message", return_value=[]),
            ):
                gen = ai_engine.generate_response_stream("cancel_s1", "Hãy viết một đoạn dài")
                first = await gen.__anext__()
                self.assertEqual(first["content"], "Một nửa ")
                with self.assertRaises(asyncio.CancelledError):
                    await gen.__anext__()

        asyncio.run(_run_cancel())

        msgs = db.get_messages("cancel_s1", limit=10)
        assistant_msgs = [m for m in msgs if m["role"] == "assistant"]
        self.assertEqual(len(assistant_msgs), 1)
        self.assertIn("Một nửa", assistant_msgs[0]["content"])
        self.assertIn("*(đã dừng)*", assistant_msgs[0]["content"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
