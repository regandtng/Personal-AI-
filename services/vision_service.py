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

    def prepare_images(self, images: Optional[List[str]]) -> List[str]:
        """Chuẩn hóa danh sách ảnh gửi từ client."""
        if not images:
            return []
        prepared: List[str] = []
        for idx, raw_img in enumerate(images[:4]):
            if not raw_img or not isinstance(raw_img, str):
                continue
            try:
                prepared.append(self.prepare_image_base64(raw_img))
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
        Liệt kê toàn bộ cửa sổ ứng dụng đang mở trên Windows theo Z-order (từ trên xuống dưới).
        Mỗi phần tử: {app_name, title, rect, minimized}.
        """
        if sys.platform != "win32":
            return []

        self._ensure_windows_dpi_aware()
        user32 = ctypes.windll.user32
        windows: List[Dict[str, Any]] = []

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

            minimized = bool(user32.IsIconic(hwnd))
            rect = ctypes.wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            width = rect.right - rect.left
            height = rect.bottom - rect.top
            if not minimized and (width < 220 or height < 150):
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

            windows.append({
                "app_name": app_name,
                "title": title,
                "rect": (rect.left, rect.top, rect.right, rect.bottom),
                "minimized": minimized,
            })
            return True

        try:
            user32.EnumWindows(WNDENUMPROC(enum_cb), 0)
        except Exception as e:
            logger.debug(f"[VisionService] EnumWindows error: {e}")

        return windows

    def get_active_background_window(self, exclude_prefix: str = "Personal AI") -> Optional[Dict[str, Any]]:
        """
        Chọn cửa sổ ứng dụng hiển thị nổi bật nhất (ưu tiên ứng dụng thực tế thay vì cửa sổ CMD/Terminal
        khởi chạy nếu phía sau còn có ứng dụng khác đang hiển thị).
        """
        windows = self.get_open_windows(exclude_prefix=exclude_prefix)
        visible = [w for w in windows if not w.get("minimized")]
        if not visible:
            return None

        non_terminal = [
            w for w in visible
            if w.get("app_name", "").lower() not in TERMINAL_LAUNCHER_PROCESSES
        ]
        return non_terminal[0] if non_terminal else visible[0]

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

    def capture_screen(
        self,
        max_dim: int = 1400,
        quality: int = 85,
        hide_self: bool = False,
        focus_window: bool = False,
    ) -> Dict[str, Any]:
        """
        Chụp toàn màn hình (hoặc cửa sổ đích nếu focus_window=True) kèm danh sách các ứng dụng đang mở.
        Khi hide_self=True, tạm ẩn cửa sổ Personal AI ~0.16s để không tự che nội dung phía sau.
        """
        from PIL import Image, ImageGrab

        self._ensure_windows_dpi_aware()
        hid_window = False
        try:
            if hide_self and self._desktop_window is not None:
                try:
                    self._desktop_window.hide()
                    hid_window = True
                    time.sleep(0.16)
                except Exception as e:
                    logger.debug(f"[VisionService] Không thể tạm ẩn cửa sổ: {e}")

            open_windows = self.get_open_windows()
            visible_windows = [w for w in open_windows if not w.get("minimized")]
            non_terminal = [
                w for w in visible_windows
                if w.get("app_name", "").lower() not in TERMINAL_LAUNCHER_PROCESSES
            ]
            bg_win = non_terminal[0] if non_terminal else (visible_windows[0] if visible_windows else None)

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
        finally:
            if hid_window and self._desktop_window is not None:
                try:
                    self._desktop_window.show()
                except Exception as e:
                    logger.debug(f"[VisionService] Không thể hiện lại cửa sổ: {e}")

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
                "app": w.get("app_name", "").replace(".exe", "") or "App",
                "title": w.get("title", ""),
                "minimized": bool(w.get("minimized", False)),
            }
            for w in open_windows[:15]
        ]
        win_label = self.format_window_label(bg_win, total_count=len(open_windows))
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
