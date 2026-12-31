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


def _get_logical_work_area(window=None):
    """
    Lấy vùng làm việc màn hình (trừ Taskbar) tính theo logical pixels
    khớp hoàn toàn với hệ tọa độ resize/move của pywebview (EdgeWebView2 DPI-aware).
    """
    if sys.platform == "win32":
        try:
            scale = 1.0
            hwnd = None
            native = getattr(window, "native", None) if window is not None else None
            if native is not None:
                scale = float(getattr(native, "_scale", 1.0) or 1.0)
                try:
                    hwnd = native.Handle.ToInt32()
                except Exception:
                    hwnd = None

            class MONITORINFO(ctypes.Structure):
                _fields_ = [
                    ("cbSize", ctypes.wintypes.DWORD),
                    ("rcMonitor", ctypes.wintypes.RECT),
                    ("rcWork", ctypes.wintypes.RECT),
                    ("dwFlags", ctypes.wintypes.DWORD),
                ]

            if hwnd:
                hmon = ctypes.windll.user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
                mi = MONITORINFO()
                mi.cbSize = ctypes.sizeof(MONITORINFO)
                if ctypes.windll.user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                    r = mi.rcWork
                    return (
                        int(r.left / scale),
                        int(r.top / scale),
                        int(r.right / scale),
                        int(r.bottom / scale),
                    )

            rect = ctypes.wintypes.RECT()
            ctypes.windll.user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0)
            return (
                int(rect.left / scale),
                int(rect.top / scale),
                int(rect.right / scale),
                int(rect.bottom / scale),
            )
        except Exception:
            pass
    return 0, 0, 1366, 768


class DesktopBridge:
    """API cầu nối giữa giao diện WebView2 và cửa sổ Native Desktop."""

    def __init__(self):
        self.window = None
        self.is_compact = False
        self._saved_bounds = None
        self._was_maximized = False

    def attach(self, window):
        self.window = window
        try:
            window.events.maximized += self._on_window_maximized
        except Exception:
            pass

    def _get_hwnd(self):
        try:
            native = getattr(self.window, "native", None)
            return native.Handle.ToInt32() if native is not None else None
        except Exception:
            return None

    def _on_window_maximized(self):
        """Nếu người dùng nhấn nút phóng to (□) khi đang Ghim, tự thoát chế độ ghim gọn."""
        if self.is_compact:
            self.is_compact = False
            try:
                self.window.on_top = False
                self.window.evaluate_js("window.syncPinState && window.syncPinState(false)")
            except Exception:
                pass

    def unpin_if_compact(self):
        if not self.is_compact or self.window is None:
            return {"pinned": False}
        self.is_compact = False
        try:
            self.window.on_top = False
        except Exception:
            pass
        return {"pinned": False}

    def toggle_compact_pin(self):
        if self.window is None:
            return {"pinned": False, "supported": False}

        left, top, right, bottom = _get_logical_work_area(self.window)
        work_w = max(480, right - left)
        work_h = max(520, bottom - top)
        hwnd = self._get_hwnd()

        self.is_compact = not self.is_compact
        if self.is_compact:
            is_max = False
            if sys.platform == "win32" and hwnd:
                try:
                    is_max = bool(ctypes.windll.user32.IsZoomed(hwnd))
                except Exception:
                    is_max = False
            self._was_maximized = is_max

            if is_max:
                self._saved_bounds = None
                try:
                    self.window.restore()
                    time.sleep(0.06)
                except Exception:
                    pass
            else:
                try:
                    self._saved_bounds = (
                        int(self.window.x),
                        int(self.window.y),
                        int(self.window.width),
                        int(self.window.height),
                    )
                except Exception:
                    self._saved_bounds = None

            w = min(430, max(380, work_w - 24))
            h = min(700, max(520, work_h - 24))
            target_x = max(left + 8, right - w - 12)
            target_y = top + 12
            self.window.on_top = True
            self.window.resize(w, h)
            self.window.move(target_x, target_y)
        else:
            self.window.on_top = False
            if self._was_maximized:
                self._was_maximized = False
                try:
                    self.window.maximize()
                except Exception:
                    pass
            elif self._saved_bounds and self._saved_bounds[2] >= 500:
                sx, sy, sw, sh = self._saved_bounds
                sw = min(sw, work_w - 16)
                sh = min(sh, work_h - 16)
                sx = max(left, min(sx, right - sw))
                sy = max(top, min(sy, bottom - sh))
                self.window.resize(sw, sh)
                self.window.move(sx, sy)
            else:
                w = min(1100, work_w - 40)
                h = min(740, work_h - 40)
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
