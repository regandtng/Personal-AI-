import ctypes
import ctypes.wintypes
import socket
import sys
import threading
import time
import uvicorn
import webview

from core.config import settings
from services.logger import logger
from services.vision_service import vision_service


def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) == 0


def start_backend_server():
    config = uvicorn.Config(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        log_level="warning",
        access_log=False
    )
    server = uvicorn.Server(config)
    server.run()


def _get_work_area():
    """Lấy kích thước vùng làm việc màn hình (trừ Taskbar) trên Windows."""
    if sys.platform == "win32":
        try:
            rect = ctypes.wintypes.RECT()
            ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0)
            return rect.left, rect.top, rect.right, rect.bottom
        except Exception:
            pass
    return 0, 0, 1366, 768


class DesktopBridge:
    """API cầu nối giữa giao diện WebView2 và cửa sổ Native Desktop."""

    def __init__(self):
        self.window = None
        self.is_compact = False

    def attach(self, window):
        self.window = window

    def toggle_compact_pin(self):
        if self.window is None:
            return {"pinned": False, "supported": False}

        left, top, right, bottom = _get_work_area()
        work_w = right - left
        work_h = bottom - top

        self.is_compact = not self.is_compact
        if self.is_compact:
            w = 430
            h = min(700, max(540, work_h - 32))
            self.window.on_top = True
            self.window.resize(w, h)
            self.window.move(max(left, right - w - 16), top + 16)
        else:
            w = min(1100, work_w - 40)
            h = min(740, work_h - 40)
            self.window.on_top = False
            self.window.resize(w, h)
            self.window.move(left + max(0, (work_w - w) // 2), top + max(0, (work_h - h) // 2))

        return {"pinned": self.is_compact, "supported": True}


def main():
    use_web_only = "--web" in sys.argv or "--server" in sys.argv
    debug_mode = "--debug" in sys.argv

    if use_web_only:
        logger.info(f"Khởi chạy Personal AI ở chế độ Web Server: http://{settings.host}:{settings.port}")
        uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=settings.debug)
        return

    logger.info("Đang khởi động ứng dụng Windows Desktop Personal AI...")

    server_thread = threading.Thread(target=start_backend_server, daemon=True)
    server_thread.start()

    target_url = f"http://{settings.host}:{settings.port}"
    for _ in range(30):
        if is_port_in_use(settings.port, settings.host):
            break
        time.sleep(0.1)

    bridge = DesktopBridge()
    window = webview.create_window(
        title="Personal AI - Trợ lý Cục bộ",
        url=target_url,
        width=1100,
        height=740,
        min_size=(400, 520),
        text_select=True,
        confirm_close=False,
        js_api=bridge
    )
    bridge.attach(window)
    vision_service.register_window(window)

    webview.start(gui="edgechromium", debug=debug_mode)


if __name__ == "__main__":
    main()
