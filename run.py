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
        s.settimeout(0.15)
        return s.connect_ex((host, port)) == 0


def pick_available_port(preferred_port: int, host: str = "127.0.0.1") -> int:
    """Ưu tiên cổng mặc định (8000); nếu đang bận thì tự chọn cổng trống kế tiếp."""
    for candidate in range(preferred_port, preferred_port + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    return preferred_port


def start_backend_server(port: int, state: dict):
    try:
        config = uvicorn.Config(
            "app.main:app",
            host=settings.host,
            port=port,
            log_level="warning",
            access_log=False
        )
        server = uvicorn.Server(config)
        state["server"] = server
        server.run()
    except Exception as exc:
        state["error"] = exc
        logger.error(f"Backend server failed to start on port {port}: {exc}")


class DesktopBridge:
    """API cầu nối giữa giao diện WebView2 và cửa sổ Native Desktop."""

    def __init__(self):
        self.window = None
        self.is_pinned = False

    def attach(self, window):
        self.window = window

    def _run_on_ui(self, fn):
        """Thực thi an toàn trên luồng WinForms UI."""
        native = getattr(self.window, "native", None) if self.window is not None else None
        if native is not None and getattr(native, "InvokeRequired", False):
            try:
                import webview.platforms.winforms as wf
                native.Invoke(wf.Func[wf.Type](fn))
                return True
            except Exception:
                pass
        fn()
        return True

    def toggle_pin(self):
        """Chỉ bật/tắt Always-on-Top (giữ nguyên kích thước & vị trí cửa sổ của người dùng)."""
        if self.window is None:
            return {"pinned": False, "supported": False}

        self.is_pinned = not self.is_pinned
        native = getattr(self.window, "native", None)

        def _apply():
            if native is not None:
                try:
                    native.TopMost = self.is_pinned
                    return
                except Exception:
                    pass
            self.window.on_top = self.is_pinned

        self._run_on_ui(_apply)
        return {"pinned": self.is_pinned, "supported": True}

    def toggle_compact_pin(self):
        return self.toggle_pin()


def main():
    use_web_only = "--web" in sys.argv or "--server" in sys.argv
    debug_mode = "--debug" in sys.argv

    if use_web_only:
        logger.info(f"Khởi chạy Personal AI ở chế độ Web Server: http://{settings.host}:{settings.port}")
        uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=settings.debug)
        return

    logger.info("Đang khởi động ứng dụng Windows Desktop Personal AI...")

    active_port = pick_available_port(settings.port, settings.host)
    if active_port != settings.port:
        logger.warning(f"Cổng {settings.port} đang bận, tự động chuyển sang cổng {active_port}")

    server_state: dict = {"server": None, "error": None}
    server_thread = threading.Thread(
        target=start_backend_server,
        args=(active_port, server_state),
        daemon=True,
    )
    server_thread.start()

    # Đợi chính xác tới khi uvicorn bind socket thành công (tối đa 30s), tránh mở WebView quá sớm
    deadline = time.time() + 30.0
    while time.time() < deadline:
        srv = server_state.get("server")
        if srv is not None and getattr(srv, "started", False):
            break
        if server_state.get("error") is not None:
            break
        time.sleep(0.05)

    target_url = f"http://{settings.host}:{active_port}"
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

    try:
        webview.start(gui="edgechromium", debug=debug_mode)
    finally:
        srv = server_state.get("server")
        if srv is not None:
            srv.should_exit = True


if __name__ == "__main__":
    main()
