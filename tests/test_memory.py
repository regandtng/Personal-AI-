import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from database.sqlite_db import Database
from memory.memory_manager import MemoryManager

class TestMemorySystem(unittest.TestCase):
    def setUp(self):
        self.test_db_path = ROOT / "data" / "test_memory.db"
        self.db = Database(self.test_db_path)
        self.manager = MemoryManager()
        # Point manager to test db
        import memory.memory_manager
        memory.memory_manager.db = self.db

    def tearDown(self):
        import gc
        del self.db
        gc.collect()
        try:
            if self.test_db_path.exists():
                self.test_db_path.unlink()
        except PermissionError:
            pass

    def test_01_add_and_list_memories(self):
        m1 = self.manager.add_memory("user_profile", "Người dùng tên là Nam", "Nam profile")
        m2 = self.manager.add_memory("project", "Dự án Personal AI chạy bằng Python", "project python")

        memories = self.manager.list_all_memories()
        self.assertEqual(len(memories), 2)
        self.assertEqual(memories[0]["category"], "project")
        self.assertEqual(memories[1]["category"], "user_profile")

    def test_02_search_and_context(self):
        self.manager.add_memory("user_profile", "Người dùng tên là Minh")
        self.manager.add_memory("project", "Dự án AgriAI dùng Flutter và FastAPI")
        self.manager.add_memory("preference", "Thích trả lời ngắn gọn súc tích")

        # Test search
        results = self.db.search_memories("AgriAI")
        self.assertTrue(len(results) >= 1)
        self.assertIn("AgriAI", results[0]["content"])

        # Test relevant context assembly
        context = self.manager.get_relevant_memory_context("Tiến độ AgriAI như thế nào?")
        self.assertIn("Minh", context)
        self.assertIn("AgriAI", context)

    def test_03_extract_from_user_message(self):
        # 1. Name extract
        extracted = self.manager.extract_from_user_message("Tôi tên là Tuấn.")
        self.assertIsNotNone(extracted)
        self.assertEqual(extracted["category"], "user_profile")
        self.assertIn("Tuấn", extracted["content"])

        # 2. Project extract
        extracted_proj = self.manager.extract_from_user_message("Tôi đang làm dự án Smart Home bằng ESP32")
        self.assertIsNotNone(extracted_proj)
        self.assertEqual(extracted_proj["category"], "project")
        self.assertIn("Smart Home", extracted_proj["content"])

        # 3. Explicit command
        extracted_cmd = self.manager.extract_from_user_message("Hãy nhớ rằng tôi thích code bằng Python")
        self.assertIsNotNone(extracted_cmd)
        self.assertEqual(extracted_cmd["category"], "preference")

if __name__ == "__main__":
    unittest.main()
