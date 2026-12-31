"""
services/vision_service.py
Dịch vụ Xử lý Ảnh & Màn hình 100% Offline (Giai đoạn 4 - Vision / Screen Copilot):
- Chuẩn hóa, resize & nén ảnh tối ưu cho CPU/16GB RAM trước khi gửi vào LLM (gemma3:4b)
- Liệt kê toàn bộ cửa sổ ứng dụng đang mở trên Windows theo Z-order (biết rõ số lượng & ứng dụng nào đang hiển thị)
- Chụp toàn màn hình sạch không bị Personal AI che khuất
"""
import base64
import ctypes
import ctypes.wintypes
import io
import sys
import time
from typing import Dict, Any, List, Optional

from services.logger import logger

VISION_MODEL_HINTS = (
    "gemma3",
    "llava",
    "bakllava",
    "moondream",
    "minicpm-v",
    "llama3.2-vision",
    "qwen2.5vl",
    "qwen2-vl",
    "qwen3-vl",
    "granite3.2-vision",
)

IGNORED_WINDOW_TITLES = {
    "Program Manager",
    "Default IME",
    "MSCTFIME UI",
    "Windows Input Experience",
    "Microsoft Text Input Application",
    "DesktopWindowXamlSource",
    "PopupHost",
}

IGNORED_PROCESS_NAMES = {
    "textinputhost.exe",
    "shellexperiencehost.exe",
    "searchhost.exe",
    "startmenuexperiencehost.exe",
    "lockapp.exe",
}

TERMINAL_LAUNCHER_PROCESSES = {
    "cmd.exe",
    "powershell.exe",
    "pwsh.exe",
    "windowsterminal.exe",
    "conhost.exe",
}

FRIENDLY_APP_NAMES = {
    "code": "Visual Studio Code",
    "winword": "Microsoft Word",
    "excel": "Microsoft Excel",
    "powerpnt": "Microsoft PowerPoint",
    "msedge": "Microsoft Edge",
    "chrome": "Google Chrome",
    "browser": "Cốc Cốc",
    "coccoc": "Cốc Cốc",
    "firefox": "Mozilla Firefox",
    "explorer": "File Explorer",
    "windowsterminal": "Windows Terminal",
    "cmd": "Command Prompt",
    "powershell": "PowerShell",
    "pwsh": "PowerShell",
    "notepad": "Notepad",
    "applicationframehost": "Windows App",
    "systemsettings": "Windows Settings",
    "taskmgr": "Task Manager",
}


class VisionService:
    """Quản lý xử lý hình ảnh, nhận diện cửa sổ ứng dụng và chụp màn hình cục bộ."""

    def __init__(self):
        self._desktop_window: Optional[Any] = None

    def register_window(self, window: Any) -> None:
        """Đăng ký cửa sổ pywebview để hỗ trợ tạm ẩn trong tích tắc khi tự chụp màn hình."""
        self._desktop_window = window

    def get_status(self) -> Dict[str, Any]:
        """Kiểm tra Pillow đã sẵn sàng cho xử lý ảnh & chụp màn hình chưa."""
        try:
            from PIL import Image, ImageGrab  # noqa: F401
            pillow_ready = True
        except ImportError:
            pillow_ready = False
        return {
            "vision_ready": pillow_ready,
            "screen_capture_ready": pillow_ready,
            "desktop_window_attached": self._desktop_window is not None,
        }

    @staticmethod
    def is_vision_model(model_name: str) -> bool:
        """Kiểm tra nhanh model có hỗ trợ Vision theo tên hoặc gia đình model."""
        if not model_name:
            return False
        lowered = model_name.lower()
        if "gemma3:1b" in lowered:
            return False
        return any(hint in lowered for hint in VISION_MODEL_HINTS)

    @staticmethod
    def _strip_data_url_prefix(image_str: str) -> str:
        s = image_str.strip()
        if s.startswith("data:") and ";base64," in s:
            return s.split(";base64,", 1)[1]
        return s

    def prepare_image_base64(
        self,
        image_input: str,
        max_dim: int = 1280,
        quality: int = 85,
    ) -> str:
        """
        Giải mã ảnh base64 / data URL, thu nhỏ về tối đa max_dim và nén JPEG
        để giảm tiêu tốn RAM/CPU khi đưa vào model Vision cục bộ.
        """
        from PIL import Image

        clean_b64 = self._strip_data_url_prefix(image_input)
        raw_bytes = base64.b64decode(clean_b64)
        if not raw_bytes:
            raise ValueError("Dữ liệu ảnh trống.")

        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.mode in ("RGBA", "LA", "P"):
                background = Image.new("RGB", img.size, (255, 255, 255))
                if img.mode == "P":
                    img = img.convert("RGBA")
                if "A" in img.getbands():
                    background.paste(img, mask=img.split()[-1])
                else:
                    background.paste(img)
                img = background
            elif img.mode != "RGB":
                img = img.convert("RGB")

            if max(img.size) > max_dim:
                img.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

            out = io.BytesIO()
            img.save(out, format="JPEG", quality=quality, optimize=True)
            return base64.b64encode(out.getvalue()).decode("ascii")

    def make_thumbnail_data_url(
        self,
        clean_b64: str,
        max_dim: int = 360,
        quality: int = 70,
    ) -> str:
        """Tạo thumbnail nhỏ dạng data URL để lưu gọn vào SQLite hiển thị lịch sử."""
        thumb_b64 = self.prepare_image_base64(clean_b64, max_dim=max_dim, quality=quality)
        return f"data:image/jpeg;base64,{thumb_b64}"

    def prepare_images(
        self,
        images: Optional[List[str]],
        max_dim: int = 1024,
        quality: int = 85,
    ) -> List[str]:
        """Chuẩn hóa danh sách ảnh gửi từ client."""
        if not images:
            return []
        prepared: List[str] = []
        for idx, raw_img in enumerate(images[:4]):
            if not raw_img or not isinstance(raw_img, str):
                continue
            try:
                prepared.append(self.prepare_image_base64(raw_img, max_dim=max_dim, quality=quality))
            except Exception as e:
                logger.warning(f"[VisionService] Bỏ qua ảnh #{idx} không hợp lệ: {e}")
        return prepared

    @staticmethod
    def _ensure_windows_dpi_aware():
        """Đảm bảo ImageGrab và Win32 Rect dùng tọa độ vật lý chính xác khi bật DPI Scaling."""
        if sys.platform != "win32":
            return
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    def get_open_windows(self, exclude_prefix: str = "Personal AI") -> List[Dict[str, Any]]:
        """
        Liệt kê cửa sổ ứng dụng trên Windows theo Z-order và phân loại 3 trạng thái:
        - visible: Đang hiển thị trên màn hình (DWMWA_CLOAKED == 0, không minimized)
        - minimized: Đang mở nhưng thu nhỏ dưới Taskbar (IsIconic)
        - background: Đang chạy ngầm / ẩn (DWMWA_CLOAKED != 0, ví dụ app UWP như Settings)
        """
        if sys.platform != "win32":
            return []

        self._ensure_windows_dpi_aware()
        user32 = ctypes.windll.user32
        dwmapi = getattr(ctypes.windll, "dwmapi", None)
        windows: List[Dict[str, Any]] = []
        seen_cloaked_titles = set()

        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

        def enum_cb(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title or title in IGNORED_WINDOW_TITLES or title.startswith(exclude_prefix):
                return True

            cloaked_val = 0
            if dwmapi is not None:
                try:
                    cloaked = ctypes.c_int(0)
                    hr = dwmapi.DwmGetWindowAttribute(hwnd, 14, ctypes.byref(cloaked), ctypes.sizeof(cloaked))
                    if hr == 0:
                        cloaked_val = cloaked.value
                except Exception:
                    pass

            minimized = bool(user32.IsIconic(hwnd))
            rect = ctypes.wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            width = rect.right - rect.left
            height = rect.bottom - rect.top
            if not minimized and cloaked_val == 0 and (width < 220 or height < 150):
                return True

            pid = ctypes.wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            app_name = ""
            try:
                import psutil
                app_name = psutil.Process(pid.value).name()
            except Exception:
                pass

            if app_name.lower() in IGNORED_PROCESS_NAMES:
                return True

            if cloaked_val != 0:
                state = "background"
                # Gộp trùng cửa sổ UWP lồng nhau (ví dụ ApplicationFrameHost + SystemSettings cùng title)
                key = title.lower()
                if key in seen_cloaked_titles:
                    return True
                seen_cloaked_titles.add(key)
            elif minimized:
                state = "minimized"
            else:
                state = "visible"

            windows.append({
                "hwnd": int(hwnd),
                "app_name": app_name,
                "title": title,
                "rect": (rect.left, rect.top, rect.right, rect.bottom),
                "minimized": minimized,
                "cloaked": cloaked_val != 0,
                "state": state,
            })
            return True

        try:
            user32.EnumWindows(WNDENUMPROC(enum_cb), 0)
        except Exception as e:
            logger.debug(f"[VisionService] EnumWindows error: {e}")

        return windows

    def get_active_background_window(self, exclude_prefix: str = "Personal AI") -> Optional[Dict[str, Any]]:
        """
        Chọn cửa sổ ứng dụng thực sự đang hiển thị trên màn hình (state == 'visible'),
        ưu tiên app làm việc trước khi xét tới CMD/Terminal khởi chạy.
        """
        windows = self.get_open_windows(exclude_prefix=exclude_prefix)
        visible = [w for w in windows if w.get("state", "visible" if not w.get("minimized") else "minimized") == "visible"]
        if not visible:
            return None

        non_terminal = [
            w for w in visible
            if w.get("app_name", "").lower() not in TERMINAL_LAUNCHER_PROCESSES
        ]
        return non_terminal[0] if non_terminal else visible[0]

    def get_open_windows_summary(self, exclude_prefix: str = "Personal AI", limit: int = 15) -> List[Dict[str, Any]]:
        """Trả về danh sách tóm tắt các cửa sổ đang mở với tên ứng dụng thân thiện."""
        open_windows = self.get_open_windows(exclude_prefix=exclude_prefix)
        return [
            {
                "app": self.friendly_app_name(w.get("app_name", ""), w.get("title", "")),
                "title": w.get("title", ""),
                "minimized": bool(w.get("minimized", False)),
                "state": w.get("state", "minimized" if w.get("minimized") else "visible"),
            }
            for w in open_windows[:limit]
        ]

    @staticmethod
    def friendly_app_name(exe_name: str, title: str = "") -> str:
        """Chuyển tên tiến trình (.exe) sang tên ứng dụng thân thiện dễ đọc."""
        raw = (exe_name or "").strip()
        if raw.lower().endswith(".exe"):
            raw = raw[:-4]
        key = raw.lower()
        if key == "applicationframehost" and title:
            return title.split(" - ")[0].strip() or "Windows App"
        return FRIENDLY_APP_NAMES.get(key, raw or "Ứng dụng")

    @staticmethod
    def format_window_label(win_info: Optional[Dict[str, Any]], total_count: int = 0) -> str:
        """Định dạng nhãn ngắn gọn về màn hình & số lượng ứng dụng đang mở."""
        base = "Màn hình Desktop"
        if win_info:
            title = win_info.get("title", "").strip()
            app_name = win_info.get("app_name", "").replace(".exe", "").strip()
            if title:
                base = title if len(title) <= 42 else title[:39] + "..."
            elif app_name:
                base = app_name
        if total_count > 1:
            return f"{base} ({total_count} cửa sổ)"
        return base

    @staticmethod
    def _capture_window_printwindow(hwnd: int, rect: tuple) -> Optional[Any]:
        """
        Chụp nội dung cửa sổ nền trực tiếp qua Win32 PrintWindow (PW_RENDERFULLCONTENT=2)
        mà không cần ẩn hoặc chuyển khỏi cửa sổ Personal AI.
        """
        if sys.platform != "win32" or not hwnd:
            return None

        from PIL import Image

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", ctypes.wintypes.DWORD),
                ("biWidth", ctypes.wintypes.LONG),
                ("biHeight", ctypes.wintypes.LONG),
                ("biPlanes", ctypes.wintypes.WORD),
                ("biBitCount", ctypes.wintypes.WORD),
                ("biCompression", ctypes.wintypes.DWORD),
                ("biSizeImage", ctypes.wintypes.DWORD),
                ("biXPelsPerMeter", ctypes.wintypes.LONG),
                ("biYPelsPerMeter", ctypes.wintypes.LONG),
                ("biClrUsed", ctypes.wintypes.DWORD),
                ("biClrImportant", ctypes.wintypes.DWORD),
            ]

        w = rect[2] - rect[0]
        h = rect[3] - rect[1]
        if w < 100 or h < 100:
            return None

        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        hwnd_dc = user32.GetWindowDC(hwnd)
        if not hwnd_dc:
            return None

        mem_dc = None
        bitmap = None
        old_obj = None
        try:
            mem_dc = gdi32.CreateCompatibleDC(hwnd_dc)
            bitmap = gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
            if not mem_dc or not bitmap:
                return None
            old_obj = gdi32.SelectObject(mem_dc, bitmap)

            # PW_RENDERFULLCONTENT = 2: chụp cả nội dung hardware-accelerated của cửa sổ phía sau
            ok = user32.PrintWindow(hwnd, mem_dc, 2)
            if not ok:
                ok = user32.PrintWindow(hwnd, mem_dc, 0)
            if not ok:
                return None

            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h  # Top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0  # BI_RGB

            buf = ctypes.create_string_buffer(w * h * 4)
            lines = gdi32.GetDIBits(mem_dc, bitmap, 0, h, buf, ctypes.byref(bmi), 0)
            if lines != h:
                return None

            img = Image.frombuffer("RGB", (w, h), buf, "raw", "BGRX", 0, 1).copy()
            # Kiểm tra nếu ảnh bị đen/trắng hoàn toàn (app chặn PrintWindow) -> trả None để fallback
            extrema = img.getextrema()
            if all(lo == hi for lo, hi in extrema):
                return None
            return img
        except Exception as e:
            logger.debug(f"[VisionService] PrintWindow error: {e}")
            return None
        finally:
            if old_obj and mem_dc:
                gdi32.SelectObject(mem_dc, old_obj)
            if bitmap:
                gdi32.DeleteObject(bitmap)
            if mem_dc:
                gdi32.DeleteDC(mem_dc)
            user32.ReleaseDC(hwnd, hwnd_dc)

    def capture_screen(
        self,
        max_dim: int = 1024,
        quality: int = 80,
        hide_self: bool = False,
        focus_window: bool = False,
    ) -> Dict[str, Any]:
        """
        Chụp màn hình hoặc chụp trực tiếp cửa sổ nền qua PrintWindow (không ẩn, không chuyển cửa sổ)
        kèm danh sách toàn bộ ứng dụng phân loại rõ: Đang hiển thị / Thu nhỏ / Chạy ngầm.
        """
        from PIL import Image, ImageGrab

        self._ensure_windows_dpi_aware()
        open_windows = self.get_open_windows()
        visible_windows = [
            w for w in open_windows
            if w.get("state", "minimized" if w.get("minimized") else "visible") == "visible"
        ]
        non_terminal = [
            w for w in visible_windows
            if w.get("app_name", "").lower() not in TERMINAL_LAUNCHER_PROCESSES
        ]
        bg_win = non_terminal[0] if non_terminal else (visible_windows[0] if visible_windows else None)

        screenshot = None
        # Khi focus_window=True, ưu tiên chụp trực tiếp cửa sổ phía sau bằng PrintWindow (không làm nháy Personal AI)
        if focus_window and bg_win and bg_win.get("hwnd") and bg_win.get("rect"):
            screenshot = self._capture_window_printwindow(bg_win["hwnd"], bg_win["rect"])

        if screenshot is None:
            try:
                screenshot = ImageGrab.grab(all_screens=False)
            except OSError:
                screenshot = ImageGrab.grab(all_screens=True)

            if focus_window and bg_win and bg_win.get("rect"):
                l, t, r, b = bg_win["rect"]
                sw, sh = screenshot.size
                cl, ct, cr, cb = max(0, l), max(0, t), min(sw, r), min(sh, b)
                if (cr - cl) >= 400 and (cb - ct) >= 300:
                    screenshot = screenshot.crop((cl, ct, cr, cb))

        if screenshot.mode != "RGB":
            screenshot = screenshot.convert("RGB")
        if max(screenshot.size) > max_dim:
            screenshot.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        out = io.BytesIO()
        screenshot.save(out, format="JPEG", quality=quality, optimize=True)
        b64_str = base64.b64encode(out.getvalue()).decode("ascii")
        width, height = screenshot.size

        summary_windows = [
            {
                "app": self.friendly_app_name(w.get("app_name", ""), w.get("title", "")),
                "title": w.get("title", ""),
                "minimized": bool(w.get("minimized", False)),
                "state": w.get("state", "minimized" if w.get("minimized") else "visible"),
            }
            for w in open_windows[:15]
        ]
        active_or_minimized_count = sum(1 for w in summary_windows if w["state"] != "background")
        win_label = self.format_window_label(bg_win, total_count=active_or_minimized_count or len(open_windows))
        logger.info(f"[VisionService] Captured '{win_label}' ({width}x{height}, open={len(open_windows)})")
        return {
            "image_b64": b64_str,
            "data_url": f"data:image/jpeg;base64,{b64_str}",
            "width": width,
            "height": height,
            "window_title": bg_win.get("title", "") if bg_win else "",
            "app_name": bg_win.get("app_name", "") if bg_win else "",
            "window_label": win_label,
            "open_windows": summary_windows,
            "open_windows_count": len(open_windows),
        }


vision_service = VisionService()
