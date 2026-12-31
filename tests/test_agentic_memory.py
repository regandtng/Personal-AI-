import asyncio
import contextlib
import os
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

_TEMP_DIR = tempfile.TemporaryDirectory()
TEST_DB = Path(_TEMP_DIR.name) / "test_agentic.db"

import core.config as core_config

core_config.settings.db_path = TEST_DB

import httpx
from app.main import app
from database.sqlite_db import db
from memory.context_manager import context_manager
from memory.entity_graph import entity_graph
from memory.entity_resolver import resolver
from memory.episodic_store import episodic_store
from memory.memory_manager import memory_manager
from memory.memory_reflector import memory_reflector
from memory.semantic_store import semantic_store


class TestAgenticMemory(unittest.TestCase):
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

    def setUp(self):
        with contextlib.closing(sqlite3.connect(TEST_DB)) as conn:
            for tbl in ("messages", "sessions", "memories", "memories_fts", "entity_relations", "entities", "episodes", "reflection_logs"):
                conn.execute(f"DELETE FROM {tbl}")
            conn.commit()

    def test_01_semantic_memory_meaning_matching(self):
        id_asus = memory_manager.add_memory(
            "fact",
            "Mình dùng chiếc Asus Vivobook để học tập và code Python",
            keywords="laptop asus",
        )
        memory_manager.add_memory("fact", "Hôm qua đi siêu thị mua cam và sữa tươi", keywords="mua sắm")
        memory_manager.add_memory("fact", "Thứ sáu đi đá bóng lúc 18h", keywords="thể thao")

        db.create_session("sem_s1", "Semantic Test")
        ctx = context_manager.build_context(
            "sem_s1",
            "Con máy Asus hôm trước cấu hình ổn không?",
            memory_limit=2,
        )
        contents = [m["content"] for m in ctx["memories"]]
        self.assertTrue(any("Asus Vivobook" in c for c in contents), f"Got {contents}")

        # Truy vấn không lặp từ 'Asus', chỉ dùng khái niệm tương đương 'laptop học tập'
        sim_asus = semantic_store.score_text("chiếc laptop học tập", "Asus Vivobook dùng để học tập")
        sim_fruit = semantic_store.score_text("chiếc laptop học tập", "đi siêu thị mua cam và sữa tươi")
        self.assertGreater(sim_asus, sim_fruit)
        self.assertGreater(id_asus, 0)

    def test_02_entity_graph_and_cross_session_pronoun_resolution(self):
        entity_graph.extract_and_save(
            "Laptop Asus Vivobook của mình thuộc dự án học tập.",
            session_id="ent_s1",
            project_id="global",
        )
        matches = entity_graph.find_matching_entities("con máy Asus hôm trước", limit=3)
        self.assertTrue(matches)
        self.assertIn("Asus Vivobook", matches[0]["name"])
        rels = matches[0]["relations"]
        self.assertTrue(any(r["relation"] in ("thuộc_dự_án", "là") for r in rels), f"Relations: {rels}")

        # Phiên mới hoàn toàn không có working history -> giải quyết đại từ 'Nó' từ EntityGraph
        db.create_session("ent_s2", "New Session")
        resolved, resolutions = resolver.resolve_pronouns("Con máy đó có đủ RAM không?", [])
        self.assertIn("Asus Vivobook", resolved)
        self.assertTrue(resolutions)

        ctx = context_manager.build_context("ent_s2", "Con máy Asus hôm trước dùng làm gì?")
        sys_prompt = ctx["messages"][0]["content"]
        self.assertIn("[THỰC THỂ & QUAN HỆ LIÊN QUAN]", sys_prompt)
        self.assertIn("Asus Vivobook", sys_prompt)

    def test_03_episodic_memory_timeline(self):
        db.create_session("ep_s1", "Episode Session")
        ep_id = episodic_store.extract_and_save(
            session_id="ep_s1",
            user_message="Tuần trước chúng ta đã hoàn thành kiểm thử Memory và phát hiện lỗi nhận diện đại từ.",
            project_id="default",
            entities=["Memory"],
        )
        self.assertIsNotNone(ep_id)

        found = episodic_store.query_episodes("Tuần trước đã phát hiện lỗi gì?", limit=3)
        self.assertTrue(found)
        self.assertIn("kiểm thử Memory", found[0]["summary"])

        ctx = context_manager.build_context("ep_s1", "Tuần trước chúng ta hoàn thành gì và lỗi gì?")
        sys_prompt = ctx["messages"][0]["content"]
        self.assertIn("[SỰ KIỆN & TIẾN ĐỘ GẦN ĐÂY]", sys_prompt)

    def test_04_hierarchical_memory_project_isolation(self):
        db.create_session("proj_a_sess", "Alpha", project_id="proj-alpha")
        db.create_session("proj_b_sess", "Beta", project_id="proj-beta")

        memory_manager.add_memory("user_profile", "Tên người dùng là Đạt", project_id="global")
        memory_manager.add_memory("project", "Dự án Alpha viết bằng Rust và WebAssembly", tier="project", project_id="proj-alpha")
        memory_manager.add_memory("project", "Dự án Beta viết bằng Go", tier="project", project_id="proj-beta")

        ctx_a = context_manager.build_context("proj_a_sess", "Dự án dùng ngôn ngữ gì?", memory_limit=5)
        ctx_b = context_manager.build_context("proj_b_sess", "Dự án dùng ngôn ngữ gì?", memory_limit=5)

        a_text = " ".join(m["content"] for m in ctx_a["memories"])
        b_text = " ".join(m["content"] for m in ctx_b["memories"])

        self.assertIn("Đạt", a_text)
        self.assertIn("Rust", a_text)
        self.assertNotIn("viết bằng Go", a_text)

        self.assertIn("Đạt", b_text)
        self.assertIn("viết bằng Go", b_text)
        self.assertNotIn("Rust", b_text)

    def test_05_intelligent_retrieval_scoring(self):
        # Lưu 1 ký ức cũ, tin cậy thấp và 1 ký ức mới, tin cậy cao, khớp ngữ nghĩa + FTS5
        old_id = db.add_memory(
            "fact",
            "Máy tính văn phòng cũ chạy khá chậm",
            keywords="máy tính",
            confidence=0.35,
        )
        with contextlib.closing(sqlite3.connect(TEST_DB)) as conn:
            conn.execute("UPDATE memories SET updated_at = '2024-01-01 00:00:00' WHERE id = ?", (old_id,))
            conn.commit()

        memory_manager.add_memory(
            "fact",
            "Laptop chính hiện tại là Asus Vivobook 16GB RAM dùng FastAPI rất mượt",
            keywords="laptop asus fastapi",
            confidence=0.96,
        )
        memory_manager.add_memory("fact", "Hôm nay trời nắng đẹp", keywords="thời tiết", confidence=0.90)

        db.create_session("ir_s1", "IR Test")
        ctx = context_manager.build_context("ir_s1", "Laptop Asus chạy FastAPI thế nào?", memory_limit=1)
        self.assertEqual(len(ctx["memories"]), 1)
        self.assertIn("Asus Vivobook", ctx["memories"][0]["content"])

    def test_06_memory_reflection_contradiction_merge_and_undo_api(self):
        db.create_session("ref_s1", "Reflection Test")

        # Turn 1: lưu hệ điều hành ban đầu
        r1 = memory_reflector.reflect_turn("ref_s1", "Mình đang dùng Windows 10 để lập trình.")
        self.assertTrue(r1["memory_actions"])

        # Turn 2: cập nhật hệ điều hành mới -> tự phát hiện mâu thuẫn & supersede Windows 10
        r2 = memory_reflector.reflect_turn("ref_s1", "Mình mới chuyển sang Windows 11 rồi.")
        self.assertTrue(any(a["action"] == "superseded" for a in r2["memory_actions"]), f"Got {r2}")

        active = memory_manager.list_all_memories()
        active_text = " ".join(m["content"] for m in active)
        self.assertIn("Windows 11", active_text)
        self.assertNotIn("Windows 10", active_text)

        # Kiểm tra API overview + undo
        async def _check_api():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                r_patch = await client.patch("/api/sessions/ref_s1", json={"project_id": "PersonalAI"})
                self.assertEqual(r_patch.status_code, 200)
                self.assertEqual(r_patch.json()["project_id"], "PersonalAI")

                r_over = await client.get("/api/memory/overview")
                self.assertEqual(r_over.status_code, 200)
                data = r_over.json()
                self.assertIn("entities", data)
                self.assertIn("episodes", data)
                self.assertIn("reflection_logs", data)
                sup_log = next(l for l in data["reflection_logs"] if l["action_type"] == "superseded")

                r_undo = await client.post(f"/api/memory/undo/{sup_log['id']}")
                self.assertEqual(r_undo.status_code, 200)

        asyncio.run(_check_api())

        restored_text = " ".join(m["content"] for m in memory_manager.list_all_memories())
        self.assertIn("Windows 10", restored_text)
        self.assertNotIn("Windows 11", restored_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
