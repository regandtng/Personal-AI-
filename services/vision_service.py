"""
services/vision_service.py
Dịch vụ Xử lý Ảnh & Màn hình 100% Offline (Giai đoạn 4 - Vision / Screen Copilot):
- Chuẩn hóa, resize & nén ảnh tối ưu cho CPU/16GB RAM trước khi gửi vào LLM (gemma3:4b)
- Nhận diện cửa sổ ứng dụng đang làm việc qua Windows API (Active Window Awareness)
- Chụp màn hình / cửa sổ đang mở mà không bị chính Personal AI che khuất
"""
import base64
import ctypes
import ctypes.wintypes
import io
import sys
import time
from typing import Dict, Any, List, Optional, Tuple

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
}


class VisionService:
    """Quản lý xử lý hình ảnh, nhận diện cửa sổ và chụp màn hình cục bộ."""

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
        max_dim: int = 1024,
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

    def get_active_background_window(self, exclude_prefix: str = "Personal AI") -> Optional[Dict[str, Any]]:
        """
        Tìm cửa sổ ứng dụng trên cùng (không tính Personal AI) theo Z-order Windows.
        Trả về {app_name, title, rect: (left, top, right, bottom)} hoặc None.
        """
        if sys.platform != "win32":
            return None

        self._ensure_windows_dpi_aware()
        user32 = ctypes.windll.user32
        found: List[Dict[str, Any]] = []

        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM)

        def enum_cb(hwnd, _lparam):
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title or title in IGNORED_WINDOW_TITLES or title.startswith(exclude_prefix):
                return True

            rect = ctypes.wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return True
            width = rect.right - rect.left
            height = rect.bottom - rect.top
            if width < 300 or height < 200:
                return True

            pid = ctypes.wintypes.DWORD()
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            app_name = ""
            try:
                import psutil
                app_name = psutil.Process(pid.value).name()
            except Exception:
                pass

            found.append({
                "app_name": app_name,
                "title": title,
                "rect": (rect.left, rect.top, rect.right, rect.bottom),
            })
            return False  # Dừng ngay khi gặp cửa sổ hợp lệ đầu tiên trên cùng

        try:
            user32.EnumWindows(WNDENUMPROC(enum_cb), 0)
        except Exception as e:
            logger.debug(f"[VisionService] EnumWindows error: {e}")
            return None

        return found[0] if found else None

    @staticmethod
    def format_window_label(win_info: Optional[Dict[str, Any]]) -> str:
        """Định dạng tên ngắn gọn của cửa sổ đang quan sát."""
        if not win_info:
            return "Màn hình Desktop"
        title = win_info.get("title", "").strip()
        app_name = win_info.get("app_name", "").replace(".exe", "").strip()
        if title:
            short_title = title if len(title) <= 48 else title[:45] + "..."
            return short_title
        return app_name or "Màn hình Desktop"

    def capture_screen(
        self,
        max_dim: int = 1280,
        quality: int = 85,
        hide_self: bool = False,
        focus_window: bool = False,
    ) -> Dict[str, Any]:
        """
        Chụp màn hình (hoặc cửa sổ đang mở phía sau) và trả về bản nén kèm thông tin cửa sổ.
        Khi hide_self=True và có cửa sổ Desktop gắn kết, tạm ẩn cửa sổ Personal AI ~0.15s
        để không tự che mất nội dung phía sau.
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

            bg_win = self.get_active_background_window()

            try:
                screenshot = ImageGrab.grab(all_screens=False)
            except OSError:
                screenshot = ImageGrab.grab(all_screens=True)

            # Nếu bật focus_window và cửa sổ nền có tọa độ hợp lệ trong màn hình chính, crop để chữ sắc nét hơn
            if focus_window and bg_win and bg_win.get("rect"):
                l, t, r, b = bg_win["rect"]
                sw, sh = screenshot.size
                cl = max(0, l)
                ct = max(0, t)
                cr = min(sw, r)
                cb = min(sh, b)
                if (cr - cl) >= 400 and (cb - ct) >= 300:
                    screenshot = screenshot.crop((cl, ct, cr, cb))
                    max_dim = max(max_dim, 1400)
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
        win_label = self.format_window_label(bg_win)
        logger.info(f"[VisionService] Captured '{win_label}' ({width}x{height}, {len(b64_str)} b64 chars)")
        return {
            "image_b64": b64_str,
            "data_url": f"data:image/jpeg;base64,{b64_str}",
            "width": width,
            "height": height,
            "window_title": bg_win.get("title", "") if bg_win else "",
            "app_name": bg_win.get("app_name", "") if bg_win else "",
            "window_label": win_label,
        }


vision_service = VisionService()
