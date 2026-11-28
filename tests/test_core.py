import sys
import unittest
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from core.config import settings
from database.sqlite_db import Database
from services.resource_manager import resource_manager
from core.prompt_manager import prompt_manager

class TestPersonalAICore(unittest.TestCase):
    def test_01_config_loaded(self):
        self.assertEqual(settings.app_name, "Personal AI")
        self.assertEqual(settings.offline_mode, True)
        self.assertEqual(settings.host, "127.0.0.1")
        self.assertEqual(settings.port, 8000)

    def test_02_resource_manager_metrics(self):
        metrics = resource_manager.get_metrics()
        self.assertIn("ram_total_gb", metrics)
        self.assertIn("ram_used_gb", metrics)
        self.assertIn("ram_percent", metrics)
        self.assertIn("cpu_percent", metrics)
        self.assertGreater(metrics["ram_total_gb"], 0)
        print(f"\n[Test System Stats] RAM: {metrics['ram_used_gb']}/{metrics['ram_total_gb']}GB ({metrics['ram_percent']}%) | CPU: {metrics['cpu_percent']}%")

    def test_03_sqlite_database(self):
        test_db_path = ROOT / "data" / "test_suite.db"
        test_db = Database(test_db_path)

        # Create session
        sess = test_db.create_session("test-session-123", "Test Conversation")
        self.assertEqual(sess["id"], "test-session-123")

        # Add message
        test_db.add_message(
            session_id="test-session-123",
            role="user",
            content="Xin chào Personal AI",
            model="qwen2.5:3b"
        )
        test_db.add_message(
            session_id="test-session-123",
            role="assistant",
            content="Chào bạn, tôi là Personal AI.",
            model="qwen2.5:3b"
        )

        messages = test_db.get_messages("test-session-123")
        self.assertEqual(len(messages), 2)
        self.assertEqual(messages[0]["content"], "Xin chào Personal AI")
        self.assertEqual(messages[1]["content"], "Chào bạn, tôi là Personal AI.")

        # Cleanup
        test_db.delete_session("test-session-123")
        import gc
        del test_db
        gc.collect()
        try:
            if test_db_path.exists():
                test_db_path.unlink()
        except PermissionError:
            pass

    def test_04_prompt_manager(self):
        history = [{"role": "user", "content": "Hôm nay thời tiết sao?"}]
        messages = prompt_manager.build_prompt_context(
            history=history,
            new_user_message="Bạn có khỏe không?"
        )
        self.assertEqual(messages[0]["role"], "system")
        self.assertEqual(messages[1]["role"], "user")
        self.assertEqual(messages[2]["role"], "user")

if __name__ == "__main__":
    unittest.main()
