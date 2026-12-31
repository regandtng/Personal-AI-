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
        self.pin_mode = "normal"  # "normal" | "pinned" | "mini"
        self.is_compact = False
        self._saved_bounds = None
        self._was_maximized = False

    def attach(self, window):
        self.window = window

    def _run_on_ui(self, fn):
        """Thực thi an toàn trên luồng WinForms UI (tránh xung đột cross-thread)."""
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

    def unpin_if_compact(self):
        if self.pin_mode == "normal" or self.window is None:
            return {"mode": "normal", "pinned": False}
        self.pin_mode = "normal"
        self.is_compact = False
        self._was_maximized = False
        native = getattr(self.window, "native", None)

        def _clear_topmost():
            if native is not None:
                try:
                    native.TopMost = False
                    return
                except Exception:
                    pass
            self.window.on_top = False

        self._run_on_ui(_clear_topmost)
        return {"mode": "normal", "pinned": False}

    def set_pin_mode(self, target_mode: str):
        if self.window is None:
            return {"mode": "normal", "pinned": False, "supported": False}

        mode = target_mode if target_mode in ("normal", "pinned", "mini") else "normal"
        left, top, right, bottom = _get_logical_work_area(self.window)
        work_w = max(480, right - left)
        work_h = max(520, bottom - top)
        native = getattr(self.window, "native", None)
        scale = float(getattr(native, "_scale", 1.0) or 1.0) if native is not None else 1.0

        prev_mode = self.pin_mode
        self.pin_mode = mode
        self.is_compact = mode != "normal"

        if mode in ("pinned", "mini"):
            def _apply_compact():
                import webview.platforms.winforms as wf
                if prev_mode == "normal":
                    is_max = False
                    if native is not None:
                        try:
                            is_max = native.WindowState == wf.WinForms.FormWindowState.Maximized
                        except Exception:
                            is_max = False
                    self._was_maximized = is_max
                    if is_max:
                        self._saved_bounds = None
                        if native is not None:
                            native.WindowState = wf.WinForms.FormWindowState.Normal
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

                if mode == "mini":
                    w = min(360, max(320, work_w - 24))
                    h = 112
                else:
                    w = min(390, max(340, work_w - 24))
                    h = min(540, max(440, work_h - 48))

                # Neo ở góc DƯỚI-PHẢI (ngay trên Taskbar) để không che nút đóng/menu của app phía sau
                target_x = max(left + 8, right - w - 16)
                target_y = max(top + 8, bottom - h - 14)

                if native is not None:
                    native.TopMost = True
                    hwnd = native.Handle.ToInt32()
                    ctypes.windll.user32.SetWindowPos(
                        hwnd,
                        -1,  # HWND_TOPMOST
                        int(target_x * scale),
                        int(target_y * scale),
                        int(w * scale),
                        int(h * scale),
                        0x0040,  # SWP_SHOWWINDOW
                    )
                else:
                    self.window.on_top = True
                    self.window.resize(w, h)
                    self.window.move(target_x, target_y)

            self._run_on_ui(_apply_compact)
        else:
            def _unpin():
                import webview.platforms.winforms as wf
                if native is not None:
                    native.TopMost = False
                else:
                    self.window.on_top = False

                if self._was_maximized:
                    self._was_maximized = False
                    if native is not None:
                        native.WindowState = wf.WinForms.FormWindowState.Maximized
                    else:
                        self.window.maximize()
                else:
                    if self._saved_bounds and self._saved_bounds[2] >= 500:
                        sx, sy, sw, sh = self._saved_bounds
                        sw = min(sw, work_w - 16)
                        sh = min(sh, work_h - 16)
                        sx = max(left, min(sx, right - sw))
                        sy = max(top, min(sy, bottom - sh))
                    else:
                        sw = min(1100, work_w - 40)
                        sh = min(740, work_h - 40)
                        sx = left + max(0, (work_w - sw) // 2)
                        sy = top + max(0, (work_h - sh) // 2)

                    if native is not None:
                        hwnd = native.Handle.ToInt32()
                        ctypes.windll.user32.SetWindowPos(
                            hwnd,
                            -2,  # HWND_NOTOPMOST
                            int(sx * scale),
                            int(sy * scale),
                            int(sw * scale),
                            int(sh * scale),
                            0x0040,
                        )
                    else:
                        self.window.resize(sw, sh)
                        self.window.move(sx, sy)

            self._run_on_ui(_unpin)

        return {"mode": self.pin_mode, "pinned": self.is_compact, "supported": True}

    def toggle_compact_pin(self):
        next_mode = "pinned" if self.pin_mode == "normal" else "normal"
        return self.set_pin_mode(next_mode)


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
        min_size=(320, 96),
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
