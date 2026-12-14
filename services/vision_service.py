"""
services/vision_service.py
Dịch vụ Xử lý Ảnh & Màn hình 100% Offline (Giai đoạn 4 - Vision):
- Chuẩn hóa, resize & nén ảnh tối ưu cho CPU/16GB RAM trước khi gửi vào LLM (gemma3:4b)
- Chụp ảnh màn hình Windows cục bộ (trả về preview cho người dùng xác nhận)
- Kiểm tra khả năng Vision của mô hình Ollama
"""
import base64
import ctypes
import io
import sys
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


class VisionService:
    """Quản lý xử lý hình ảnh và chụp màn hình cục bộ."""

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
        }

    @staticmethod
    def is_vision_model(model_name: str) -> bool:
        """Kiểm tra nhanh model có hỗ trợ Vision theo tên hoặc gia đình model."""
        if not model_name:
            return False
        lowered = model_name.lower()
        # gemma3:1b không hỗ trợ vision, gemma3:4b/12b/27b hỗ trợ vision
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
        for idx, raw_img in enumerate(images[:4]):  # Giới hạn tối đa 4 ảnh/lượt để bảo vệ RAM
            if not raw_img or not isinstance(raw_img, str):
                continue
            try:
                prepared.append(self.prepare_image_base64(raw_img))
            except Exception as e:
                logger.warning(f"[VisionService] Bỏ qua ảnh #{idx} không hợp lệ: {e}")
        return prepared

    @staticmethod
    def _ensure_windows_dpi_aware():
        """Đảm bảo ImageGrab chụp trọn vẹn màn hình khi Windows bật DPI Scaling (125%/150%)."""
        if sys.platform != "win32":
            return
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            try:
                ctypes.windll.user32.SetProcessDPIAware()
            except Exception:
                pass

    def capture_screen(self, max_dim: int = 1280, quality: int = 85) -> Dict[str, Any]:
        """Chụp màn hình hiện tại và trả về bản nén kèm data_url xem trước."""
        from PIL import Image, ImageGrab

        self._ensure_windows_dpi_aware()
        try:
            screenshot = ImageGrab.grab(all_screens=False)
        except OSError:
            screenshot = ImageGrab.grab(all_screens=True)
        if screenshot.mode != "RGB":
            screenshot = screenshot.convert("RGB")
        if max(screenshot.size) > max_dim:
            screenshot.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)

        out = io.BytesIO()
        screenshot.save(out, format="JPEG", quality=quality, optimize=True)
        b64_str = base64.b64encode(out.getvalue()).decode("ascii")
        width, height = screenshot.size
        logger.info(f"[VisionService] Captured screen ({width}x{height}, {len(b64_str)} b64 chars)")
        return {
            "image_b64": b64_str,
            "data_url": f"data:image/jpeg;base64,{b64_str}",
            "width": width,
            "height": height,
        }


vision_service = VisionService()
