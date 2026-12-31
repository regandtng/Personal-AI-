import asyncio
import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import core.config as core_config
TEST_DB = Path(tempfile.gettempdir()) / f"test_vision_{os.getpid()}.db"
core_config.settings.db_path = TEST_DB

from database.sqlite_db import db
from core.ai_engine import ai_engine
from core.ollama_client import ollama_client
from services.vision_service import vision_service


def _make_sample_png_data_url(width=2000, height=1000, color=(30, 144, 255, 255)) -> str:
    img = Image.new("RGBA", (width, height), color)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/png;base64,{b64}"


class TestVisionServiceAndPipeline(unittest.TestCase):
    def setUp(self):
        try:
            os.remove(TEST_DB)
        except FileNotFoundError:
            pass
        db._init_db()
        self.session_id = "vision-test-session"
        db.create_session(self.session_id, "Kiểm thử Vision")

    def tearDown(self):
        try:
            os.remove(TEST_DB)
        except FileNotFoundError:
            pass

    def test_01_status_ready(self):
        status = vision_service.get_status()
        self.assertTrue(status["vision_ready"])
        self.assertTrue(status["screen_capture_ready"])

    def test_02_is_vision_model(self):
        self.assertTrue(vision_service.is_vision_model("gemma3:4b"))
        self.assertTrue(vision_service.is_vision_model("llava:latest"))
        self.assertFalse(vision_service.is_vision_model("qwen2.5:3b"))
        self.assertFalse(vision_service.is_vision_model("gemma3:1b"))

    def test_03_prepare_image_resize_and_strip_prefix(self):
        raw_url = _make_sample_png_data_url(2000, 1000)
        prepared_b64 = vision_service.prepare_image_base64(raw_url, max_dim=1024)
        self.assertFalse(prepared_b64.startswith("data:"))

        decoded = base64.b64decode(prepared_b64)
        with Image.open(io.BytesIO(decoded)) as out_img:
            self.assertEqual(out_img.format, "JPEG")
            self.assertEqual(out_img.mode, "RGB")
            self.assertLessEqual(max(out_img.size), 1024)
            self.assertEqual(out_img.size, (1024, 512))

    def test_04_make_thumbnail(self):
        raw_url = _make_sample_png_data_url(1200, 800)
        clean_b64 = vision_service.prepare_image_base64(raw_url)
        thumb_url = vision_service.make_thumbnail_data_url(clean_b64, max_dim=360)
        self.assertTrue(thumb_url.startswith("data:image/jpeg;base64,"))
        raw_thumb = base64.b64decode(thumb_url.split(",", 1)[1])
        with Image.open(io.BytesIO(raw_thumb)) as img:
            self.assertLessEqual(max(img.size), 360)

    def test_05_capture_screen(self):
        fake_screen = Image.new("RGB", (1920, 1080), (20, 30, 40))
        with patch("PIL.ImageGrab.grab", return_value=fake_screen):
            result = vision_service.capture_screen(max_dim=1280)
        self.assertIn("image_b64", result)
        self.assertTrue(result["data_url"].startswith("data:image/jpeg;base64,"))
        self.assertEqual(result["width"], 1280)
        self.assertEqual(result["height"], 720)

    def test_06_db_images_json_persistence(self):
        thumb = "data:image/jpeg;base64,abc123"
        db.add_message(
            session_id=self.session_id,
            role="user",
            content="Xem ảnh này giúp tôi",
            model="gemma3:4b",
            images_json=json.dumps([thumb]),
        )
        msgs = db.get_messages(self.session_id)
        self.assertEqual(len(msgs), 1)
        self.assertEqual(json.loads(msgs[0]["images_json"]), [thumb])

    def test_07_ai_engine_vision_pipeline_and_fallback(self):
        captured_calls = []

        async def fake_alive():
            return True

        async def fake_stream(messages, model=None, **kwargs):
            captured_calls.append({"messages": messages, "model": model})
            yield {"message": {"content": "Đây là hình ảnh màu xanh dương."}, "done": True, "prompt_eval_count": 10, "eval_count": 8}

        sample_url = _make_sample_png_data_url(800, 600)

        async def run_chat():
            events = []
            async for ev in ai_engine.generate_response_stream(
                session_id=self.session_id,
                user_message="",
                model="qwen2.5:3b",
                images=[sample_url],
            ):
                events.append(ev)
            return events

        with patch.object(ollama_client, "is_alive", new=fake_alive), \
             patch.object(ollama_client, "chat_stream", new=fake_stream):
            events = asyncio.run(run_chat())

        types = [e["type"] for e in events]
        self.assertIn("warning", types)
        self.assertIn("token", types)
        self.assertIn("done", types)
        self.assertEqual(len(captured_calls), 1)
        self.assertEqual(captured_calls[0]["model"], core_config.settings.default_model)

        last_msg = captured_calls[0]["messages"][-1]
        self.assertEqual(last_msg["role"], "user")
        self.assertIn("images", last_msg)
        self.assertEqual(len(last_msg["images"]), 1)
        self.assertTrue(len(last_msg["content"]) > 0)

        saved_msgs = db.get_messages(self.session_id)
        self.assertEqual(len(saved_msgs), 2)
        self.assertTrue(len(json.loads(saved_msgs[0]["images_json"])) == 1)

    def test_08_auto_screen_vision_context(self):
        captured_calls = []

        async def fake_alive():
            return True

        async def fake_stream(messages, model=None, **kwargs):
            captured_calls.append({"messages": messages, "model": model})
            yield {"message": {"content": "Màn hình đang mở trình soạn thảo code."}, "done": True, "prompt_eval_count": 12, "eval_count": 10}

        sample_url = _make_sample_png_data_url(1280, 720)

        async def run_chat():
            events = []
            async for ev in ai_engine.generate_response_stream(
                session_id=self.session_id,
                user_message="Trên màn hình VS Code đang mở file gì? Hãy giải thích nội dung giúp tôi.",
                model="gemma3:4b",
                images=[sample_url],
                auto_screen=True,
                screen_window="Visual Studio Code - app.js (2 cửa sổ)",
                open_windows=[
                    {"app": "Visual Studio Code", "title": "app.js - Visual Studio Code", "state": "visible", "minimized": False},
                    {"app": "Google Chrome", "title": "YouTube - Google Chrome", "state": "minimized", "minimized": True},
                    {"app": "Windows Settings", "title": "Settings", "state": "background", "minimized": False},
                ],
            ):
                events.append(ev)
            return events

        with patch.object(ollama_client, "is_alive", new=fake_alive), \
             patch.object(ollama_client, "chat_stream", new=fake_stream):
            asyncio.run(run_chat())

        msgs = captured_calls[0]["messages"]
        self.assertEqual(msgs[-2]["role"], "system")
        self.assertIn("NGỮ CẢNH MÀN HÌNH", msgs[-2]["content"])
        self.assertIn("Đang hiển thị trên màn hình (1)", msgs[-2]["content"])
        self.assertIn("Đang thu nhỏ dưới Taskbar (1)", msgs[-2]["content"])
        self.assertIn("Đang chạy ngầm/ẩn của Windows (1)", msgs[-2]["content"])
        self.assertIn("YouTube - Google Chrome", msgs[-2]["content"])
        self.assertIn("images", msgs[-1])

        saved = db.get_messages(self.session_id)
        meta = json.loads(saved[0]["images_json"])
        self.assertEqual(meta["mode"], "auto_screen")
        self.assertEqual(meta["window"], "Visual Studio Code - app.js (2 cửa sổ)")

    def test_09_capture_screen_printwindow_no_hide_and_skip_cloaked_and_cmd(self):
        calls = []

        class FakeWindow:
            def hide(self):
                calls.append("hide")

            def show(self):
                calls.append("show")

        fake_win_img = Image.new("RGB", (1200, 800), (45, 90, 140))
        fake_windows = [
            {"hwnd": 100, "app_name": "ApplicationFrameHost.exe", "title": "Settings", "rect": (0, 0, 1000, 700), "minimized": False, "state": "background"},
            {"hwnd": 111, "app_name": "cmd.exe", "title": "Command Prompt - python run.py", "rect": (0, 0, 800, 500), "minimized": False, "state": "visible"},
            {"hwnd": 222, "app_name": "Code.exe", "title": "app.js - Visual Studio Code", "rect": (100, 50, 1300, 850), "minimized": False, "state": "visible"},
            {"hwnd": 333, "app_name": "chrome.exe", "title": "Google Chrome", "rect": (0, 0, 1920, 1080), "minimized": True, "state": "minimized"},
        ]

        vision_service.register_window(FakeWindow())
        try:
            with patch.object(vision_service, "get_open_windows", return_value=fake_windows), \
                 patch.object(vision_service, "_capture_window_printwindow", return_value=fake_win_img) as mock_pw:
                res = vision_service.capture_screen(hide_self=False, focus_window=True)
        finally:
            vision_service.register_window(None)

        self.assertEqual(calls, [])
        mock_pw.assert_called_once_with(222, (100, 50, 1300, 850))
        self.assertEqual(res["app_name"], "Code.exe")
        self.assertEqual(res["open_windows_count"], 4)
        self.assertIn("3 cửa sổ", res["window_label"])
        self.assertEqual(res["width"], 1024)
        self.assertEqual(res["open_windows"][1]["app"], "Command Prompt")
        self.assertEqual(res["open_windows"][2]["app"], "Visual Studio Code")

    def test_10_window_inventory_fast_path(self):
        async def fake_alive():
            return True

        async def fail_if_called(*args, **kwargs):
            raise AssertionError("Fast-path không được gọi ollama_client.chat_stream")
            yield {}

        sample_url = _make_sample_png_data_url(800, 600)
        open_wins = [
            {"app": "Visual Studio Code", "title": "app.js - PersonalAI", "state": "visible", "minimized": False},
            {"app": "Cốc Cốc", "title": "New Tab", "state": "minimized", "minimized": True},
            {"app": "Settings", "title": "Settings", "state": "background", "minimized": False},
        ]

        async def run_chat():
            events = []
            async for ev in ai_engine.generate_response_stream(
                session_id=self.session_id,
                user_message="Mình đang mở những ứng dụng nào, cái nào đang hiển thị và cái nào đang chạy ngầm?",
                model="gemma3:4b",
                images=[sample_url],
                auto_screen=True,
                screen_window="app.js - PersonalAI (2 cửa sổ)",
                open_windows=open_wins,
            ):
                events.append(ev)
            return events

        with patch.object(ollama_client, "is_alive", new=fake_alive), \
             patch.object(ollama_client, "chat_stream", new=fail_if_called):
            events = asyncio.run(run_chat())

        tokens = "".join(e["content"] for e in events if e.get("type") == "token")
        done_ev = [e for e in events if e.get("type") == "done"][0]
        self.assertEqual(done_ev["stats"]["model"], "windows-api")
        self.assertIn("2 ứng dụng trên màn hình/Taskbar (1 đang hiển thị, 1 đang thu nhỏ)", tokens)
        self.assertIn("1 cửa sổ chạy ngầm", tokens)
        self.assertIn("Visual Studio Code", tokens)
        self.assertIn("Cốc Cốc", tokens)

    def test_11_vision_routes_registered_once_and_capture_works(self):
        import httpx
        from app.main import app
        from app.api.routes import router as api_router

        vision_paths = [
            (r.path, tuple(sorted(r.methods or [])))
            for r in api_router.routes
            if getattr(r, "path", "").startswith("/api/vision")
        ]
        self.assertEqual(len(vision_paths), 2, f"Duplicate vision routes detected: {vision_paths}")

        fake_capture = {
            "image_b64": "abc",
            "data_url": "data:image/jpeg;base64,abc",
            "width": 768,
            "height": 432,
            "window_title": "PersonalAI",
            "app_name": "Code.exe",
            "window_label": "PersonalAI",
            "open_windows": [],
            "open_windows_count": 0,
        }

        async def test_http():
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                r1 = await client.get("/api/vision/status")
                r2 = await client.post("/api/vision/capture")
                r3 = await client.post("/api/vision/capture", json={"auto_screen": True})
            return r1, r2, r3

        with patch.object(vision_service, "capture_screen", return_value=fake_capture):
            r1, r2, r3 = asyncio.run(test_http())

        self.assertEqual(r1.status_code, 200)
        self.assertEqual(r2.status_code, 200)
        self.assertEqual(r3.status_code, 200)


if __name__ == "__main__":
    unittest.main()
