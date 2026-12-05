"""
tests/test_context_management.py
Kiểm thử hệ thống Memory & Context Management (Giai đoạn 2.1–2.4):

- Test 1: Entity Resolver + Conversation Context (giải quyết đại từ)
- Test 2: Context Fidelity + Calculator Tool (tính toán, giữ tính trung thành ngữ cảnh)
- Test 3: Context Retrieval + Content Transformation (truy xuất + tóm tắt)

Chạy: python -m unittest tests.test_context_management -v
"""
import os
import sys
import unittest
import tempfile
from pathlib import Path

# Đảm bảo import được từ root project
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Override db_path trước khi import các module dùng Database
import core.config as core_config
core_config.settings.db_path = Path(tempfile.gettempdir()) / "test_personal_ai_ctx.db"

from database.sqlite_db import db
from memory.memory_manager import memory_manager
from memory.context_selector import selector
from memory.entity_resolver import resolver
from memory.context_summarizer import summarizer
from memory.context_builder import builder
from memory.tool_router import tool_router
from memory.context_manager import context_manager


class BaseTestCase(unittest.TestCase):
    """SetUp: xóa bảng test và tạo dữ liệu mẫu."""

    def setUp(self):
        # Xóa bộ nhớ test cũ
        try:
            os.remove(core_config.settings.db_path)
        except FileNotFoundError:
            pass
        db._init_db()

        self.session_id = "test-session-001"
        db.create_session(self.session_id, "Phiên kiểm thử")

        # Thêm vài memory mẫu
        memory_manager.add_memory("user_profile", "Tên người dùng là An", keywords="An tên")
        memory_manager.add_memory("preference", "Thích lập trình Python", keywords="python sở thích")
        memory_manager.add_memory("project", "Đang phát triển Personal AI", keywords="dự án personal ai")

        # Thêm lịch sử hội thoại mẫu
        msgs = [
            ("user", "Tôi đang mua táo 5 kg và chuối 3 kg."),
            ("assistant", "Bạn đã mua táo 5 kg và chuối 3 kg. Tổng cộng 8 kg hoa quả."),
            ("user", "Cái đó giá bao nhiêu?"),
            ("assistant", "Táo 5 kg giá 75.000đ, chuối 3 kg giá 30.000đ."),
            ("user", "Tính tổng tiền tôi phải trả."),
        ]
        for role, content in msgs:
            db.add_message(self.session_id, role, content)


class TestEntityResolverAndConversationContext(BaseTestCase):
    """Test 1: Entity Resolver + Conversation Context."""

    def test_resolve_pronoun_cai_do(self):
        """'cái đó' trong câu hỏi thứ 5 nên được giải quyết thành 'táo 5 kg và chuối 3 kg'."""
        history = db.get_messages(self.session_id)
        history = [{"role": m["role"], "content": m["content"]} for m in history]

        resolved, resolutions = resolver.resolve_pronouns("Cái đó giá bao nhiêu?", history)
        self.assertTrue(len(resolutions) > 0, "Expected at least one pronoun resolution")
        # Đã giải quyết 'cái đó' thành thực thể cụ thể (không còn đại từ)
        self.assertNotIn("cái đó", resolved.lower())
        self.assertTrue("táo" in resolved.lower() or "chuối" in resolved.lower(), f"Resolved: {resolved}")

    def test_detect_aggregation(self):
        """Phát hiện yêu cầu cộng dồn 'tổng tiền'."""
        self.assertEqual(resolver.detect_aggregation("Tính tổng tiền tôi phải trả."), "tổng tiền")

    def test_extract_numbers_from_history(self):
        """Trích xuất con số từ lịch sử: 5, 3, 75.000, 30.000."""
        history = db.get_messages(self.session_id)
        history = [{"role": m["role"], "content": m["content"]} for m in history]
        numbers = resolver.extract_numbers(history)
        values = [n[1] for n in numbers]
        self.assertIn(5.0, values)
        self.assertIn(3.0, values)
        self.assertIn(75.0, values)   # 75.000đ -> 75.0 (dấu chấm là thập phân)
        self.assertIn(30.0, values)   # 30.000đ -> 30.0


class TestContextFidelityAndCalculatorTool(BaseTestCase):
    """Test 2: Context Fidelity + Calculator Tool."""

    def test_calculator_route(self):
        """Tool router detect yêu cầu tính toán và trả về kết quả."""
        ctx = {
            "numbers_found": [
                ("75.000đ", 75000.0, "đ"),
                ("30.000đ", 30000.0, "đ"),
            ],
            "aggregation_needed": "tổng tiền",
        }
        result = tool_router.route("Tính tổng tiền tôi phải trả.", ctx)
        self.assertIsNotNone(result, "Expected a calculator tool result")
        self.assertEqual(result["tool"], "calculator")
        self.assertIn("105000", result["output"])  # 75000 + 30000

    def test_context_preserves_key_facts(self):
        """Ngữ cảnh xây dựng vẫn giữ tên người dùng và dự án (fidelity)."""
        context = context_manager.build_context(
            session_id=self.session_id,
            user_message="Bạn biết tôi đang làm dự án gì không?",
            history_limit=50,
            memory_limit=6,
        )
        system_text = " ".join(m["content"] for m in context["messages"] if m["role"] == "system")
        self.assertIn("Personal AI", system_text)
        self.assertIn("An", system_text)

    def test_no_calculator_when_not_needed(self):
        """Câu hỏi thông thường không kích hoạt calculator."""
        result = tool_router.route("Bạn là ai?", {})
        self.assertIsNone(result)


class TestContextRetrievalAndTransformation(BaseTestCase):
    """Test 3: Context Retrieval + Content Transformation (tóm tắt)."""

    def test_retrieval_returns_history_and_memory(self):
        context_retrieval = context_retriever_get_context(self.session_id, "táo chuối")
        self.assertIsInstance(context_retrieval["history"], list)
        self.assertIsInstance(context_retrieval["memories"], list)
        self.assertGreater(len(context_retrieval["memories"]), 0)

    def test_summarizer_shrinks_long_history(self):
        """Khi lịch sử dài quá ngưỡng, summarizer gộp tin cũ thành 1 tin system."""
        # Thêm nhiều tin nhắn để vượt ngưỡng tóm tắt
        for i in range(20):
            db.add_message(self.session_id, "user", f"Nội dung thử nghiệm thứ {i} về dự án Personal AI và lập trình Python.")
            db.add_message(self.session_id, "assistant", f"Trả lời cho nội dung thứ {i}, tôi đã ghi nhận yêu cầu của bạn.")

        history = db.get_messages(self.session_id)
        history = [{"role": m["role"], "content": m["content"]} for m in history]

        original_count = len(history)
        summarized = summarizer.summarize(history, keep_recent=4)
        self.assertLess(len(summarized), original_count)
        # Phải có ít nhất 1 tin system tóm tắt + 4 tin recent
        self.assertGreaterEqual(len(summarized), 5)

    def test_builder_includes_memory_and_entity(self):
        """ContextBuilder ghép memory + realtion + history thành prompt."""
        history = [
            {"role": "user", "content": "Tôi tên là Lan."},
            {"role": "assistant", "content": "Chào bạn Lan, rất vui được gặp bạn."},
        ]
        messages = builder.build(
            new_user_message="Cái đó là gì?",
            history=history,
            memory_context="• [user_profile] Tên người dùng là Lan",
            resolutions=[{"pronoun": "cái đó", "referent": "Personal AI", "context": "test"}],
        )
        roles = [m["role"] for m in messages]
        self.assertEqual(roles[0], "system")
        self.assertEqual(roles[-1], "user")
        system_text = messages[0]["content"]
        self.assertIn("Lan", system_text)
        self.assertIn("cái đó", system_text.lower())


def context_retriever_get_context(session_id: str, query: str):
    """Helper: gọi trực tiếp ContextRetriever.get_conversation_context."""
    from memory.context_retriever import context_retriever
    return context_retriever.get_conversation_context(session_id, query)


class TestSelector(unittest.TestCase):
    def test_select_relevant_history_keeps_recent(self):
        history = [
            {"role": "user", "content": f"Tin nhắn thu {i}"} for i in range(20)
        ]
        selected = selector.select_relevant_history(history, query="xyz")
        # Giữ 10 tin gần nhất (keep_recent default)
        self.assertLessEqual(len(selected), 10)

    def test_select_relevant_memories_limits(self):
        memories = [
            {"category": "fact", "content": f"Fact {i}", "keywords": ""} for i in range(20)
        ]
        selected = selector.select_relevant_memories(memories, query="Fact", max_items=5)
        self.assertEqual(len(selected), 5)


if __name__ == "__main__":
    unittest.main()
