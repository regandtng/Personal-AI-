"""
tool_router.py
Dẫn nhập yêu cầu của người dùng sang công cụ phù hợp (calculator, retrieval, ...).
Hiện tại hỗ trợ:
- Calculator: tính toán các phép toán đơn giản từ con số trong ngữ cảnh
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from core.config import settings
from services.logger import logger


def _vn_float(s):
    """Chuyển chuỗi số tiếng Việt (dấu . là nghìn, , là thập phân) sang float."""
    s = s.strip()
    if "." in s and "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif "," in s:
        s = s.replace(",", ".")
    elif "." in s:
        parts = s.split(".")
        if len(parts[-1]) == 3 and len(parts) > 1:
            s = s.replace(".", "")
    try:
        return float(s)
    except ValueError:
        return None


class ToolRouter:
    """
    Kiểm tra xem câu hỏi người dùng có cần gọi công cụ bên ngoài hay không.
    Nếu có, thực thi công cụ và trả về kết quả để ContextBuilder đưa vào prompt.
    """

    def __init__(self):
        self.enabled = settings.context_enable_tool_router if hasattr(settings, "context_enable_tool_router") else True
        self.calculator_enabled = settings.context_calculator_enabled if hasattr(settings, "context_calculator_enabled") else True

    def route(
        self,
        user_message: str,
        context: Optional[Dict[str, Any]] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Đối lập câu hỏi với các tool có sẵn.
        Trả về dict kết quả tool nếu matches, ngược lại None.
        """
        if not self.enabled:
            return None

        lowered = user_message.lower()

        # 1. Calculator
        if self.calculator_enabled and self._is_calculation_request(lowered):
            numbers = []
            if context and "numbers_found" in context:
                numbers = context["numbers_found"]
            result = self._run_calculator(user_message, numbers)
            if result is not None:
                return {
                    "tool": "calculator",
                    "input": user_message,
                    "output": result,
                    "note": "Đã tính toán dựa trên các con số trong ngữ cảnh hội thoại."
                }

        # 2. Retrieval (tìm kiếm lại ký ức) - có thể mở rộng sau
        # if self._is_memory_retrieval_request(lowered): ...

        return None

    def _is_calculation_request(self, text: str) -> bool:
        """
        Phát hiện yêu cầu tính toán: chứa các ký hiệu phép toán hoặc từ khóa
        như "tổng", "cộng", "trừ", "nhân", "chia", "tính", "bao nhiêu".
        """
        calc_signs = re.search(r"[\d\s]*[+\-*/×÷][\d\s]*", text)
        if calc_signs:
            return True

        keywords = ["tính", "tổng", "cộng", "trừ", "nhân", "chia", "bằng bao nhiêu", "kết quả là", "tổng cộng"]
        return any(kw in text for kw in keywords)

    def _run_calculator(
        self,
        expression: str,
        numbers_found: List[Tuple[str, float, str]]
    ) -> Optional[str]:
        """
        Thực hiện phép tính đơn giản, an toàn (không dùng eval với input thô).
        Hỗ trợ cộng, trừ, nhân, chia trên các con số được trích từ ngữ cảnh
        hoặc con số trong chuỗi expression.
        """
        try:
            # Trích tất cả số trong expression
            raw_nums = re.findall(r"\d+(?:[.,]\d+)?", expression)
            nums = []
            for n in raw_nums:
                v = _vn_float(n)
                if v is not None:
                    nums.append(v)

            if not nums and numbers_found:
                nums = [n[1] for n in numbers_found]

            if not nums:
                return None

            has_operator = bool(re.search(r"[+\-*/×÷]", expression))

            # Nếu không có toán tử rõ ràng:
            # - Nếu text có từ "và", "cộng", "tổng" -> cong dồn tat ca so
            # - Neu co tu so luong ("quyen", "cai", "cay", "kg", "chiec")
            #   va so phan tu chan -> coi la cap (so_luong x don_gia)
            # - Nguoc lai -> cong dồn tat ca
            if not has_operator:
                sum_keywords = {"và", "cộng", "tổng", "tổng tiền", "tổng cộng"}
                qty_words = {"quyển", "cái", "cây", "kg", "chiếc", "cỗ", "ly", "chai"}
                has_sum_kw = any(kw in expression.lower() for kw in sum_keywords)
                has_qty_kw = any(kw in expression.lower() for kw in qty_words)

                if has_sum_kw and not has_qty_kw:
                    total = sum(nums)
                    return f"{total:g}"
                if len(nums) >= 2 and len(nums) % 2 == 0 and has_qty_kw:
                    total = 0.0
                    for i in range(0, len(nums), 2):
                        total += nums[i] * nums[i + 1]
                    return f"{total:g}"
                total = sum(nums)
                return f"{total:g}"

            # Chuẩn hóa các ký hiệu nhân/chia về Python
            safe_expr = expression
            safe_expr = safe_expr.replace("×", "*").replace("÷", "/")
            # Thay các số tiếng Việt bằng giá trị float đã chuẩn hóa
            # Sắp xếp dài trước để tránh thay thế một phần số
            for n in sorted(raw_nums, key=len, reverse=True):
                v = _vn_float(n)
                if v is not None:
                    safe_expr = safe_expr.replace(n, str(v), 1)
            # Giữ lại chỉ số, dấu phép toán, khoảng trắng, chấm, ngoặc
            safe_expr = re.sub(r"[^0-9.\s+\-*/()]", "", safe_expr)
            # Loại bỏ dấu chấm cuối câu (ví dụ "5 + 3." -> "5 + 3")
            safe_expr = safe_expr.rstrip(".")
            if not safe_expr.strip():
                return None

            # Whitelist an toàn: chỉ cho phép các ký tự số và phép toán cơ bản
            if not re.fullmatch(r"[\d.\s+\-*/()]+", safe_expr):
                return None

            result = eval(safe_expr, {"__builtins__": {}}, {})
            return f"{result:g}"
        except Exception as e:
            logger.warning(f"[ToolRouter] Calculator error: {e}")
            return None

tool_router = ToolRouter()
