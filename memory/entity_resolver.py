"""
entity_resolver.py
Xác định và giải quyết đại từ, thực thể được nhắc tới trong câu hỏi
dựa trên ngữ cảnh hội thoại gần nhất (short-term context).

Ví dụ:
- "nó", "cái đó", "món đó", "chuyện đó" -> tra cứu danh từ gần nhất
- "số tiền trên", "tổng cộng" -> cộng dồn con số đã đề cập
"""
import re
from typing import List, Dict, Any, Optional, Tuple
from services.logger import logger


class EntityResolver:
    """
    Giải quyết các đại từ m指向 và thực thể tham chiếu trong câu hỏi
    người dùng bằng cách quét lịch sử hội thoại gần nhất.
    """

    # Đại từ chỉ định cần giải quyết
    PRONOUNS = {
        "nó", "cái đó", "món đó", "chuyện đó", "đó", "này",
        "cái này", "món này", "chuyện này", "vật đó", "vật này",
        "con máy đó", "chiếc máy đó", "máy đó", "máy lúc nãy", "dự án đó", "dự án này"
    }

    # Từ khóa tín hiệu yêu cầu cộng dồn / tính tổng
    AGGREGATION_KEYWORDS = {
        "tổng cộng", "tổng số", "tất cả", "cộng dồn", "tính lại",
        "tổng tiền", "tổng lượng", "tổng cộng là"
    }

    def __init__(self):
        pass

    def resolve_pronouns(
        self,
        user_message: str,
        history: List[Dict[str, Any]],
        project_id: Optional[str] = None,
    ) -> Tuple[str, List[Dict[str, str]]]:
        """
        Thay thế các đại từ trong user_message bằng thực thể cụ thể
        được trích từ history gần nhất hoặc từ EntityGraph dài hạn.

        Trả về:
        - resolved_message: câu hỏi đã được thay thế đại từ (hoặc gốc nếu không thay được)
        - resolutions: danh sách {pronoun, referent, context} để đưa vào prompt
        """
        resolved = user_message
        resolutions: List[Dict[str, str]] = []

        # Ưu tiên 1: thực thể từ working history gần nhất (giữ tương thích Gate F & C)
        last_entity = self._find_last_entity(history)
        graph_context_note = "Đã giải quyết từ đại từ trong câu hỏi trước"

        # Ưu tiên 2: Nếu working history không có hoặc câu nhắc rõ thực thể dài hạn trong EntityGraph
        from memory.entity_graph import entity_graph
        matched_entities = entity_graph.find_matching_entities(user_message, project_id=project_id, limit=2)
        if not last_entity:
            if matched_entities:
                ent = matched_entities[0]
                last_entity = ent["name"]
                graph_context_note = "Liên kết từ Entity Graph theo ngữ nghĩa"
            else:
                hinted = entity_graph.get_recent_entity_by_hint(user_message, project_id=project_id)
                if hinted:
                    last_entity = hinted["name"]
                    graph_context_note = f"Thực thể '{hinted['entity_type']}' gần nhất trong Entity Graph"

        if not last_entity:
            return resolved, resolutions

        lowered = user_message.lower()
        found_any = False

        for pronoun in sorted(self.PRONOUNS, key=len, reverse=True):
            # Tìm đại từ đứng đơn lẻ (không phải một phần của từ khác)
            pattern = r"\b" + re.escape(pronoun) + r"\b"
            if re.search(pattern, lowered, re.IGNORECASE):
                resolved = re.sub(
                    pattern,
                    last_entity,
                    resolved,
                    flags=re.IGNORECASE
                )
                lowered = resolved.lower()
                resolutions.append({
                    "pronoun": pronoun,
                    "referent": last_entity,
                    "context": graph_context_note,
                })
                found_any = True

        # Trường hợp cụm tham chiếu không dùng đại từ chuẩn như "con máy Asus hôm trước"
        if not found_any and matched_entities:
            ent = matched_entities[0]
            if ent["name"].lower() not in user_message.lower():
                resolutions.append({
                    "pronoun": user_message.strip(),
                    "referent": ent["name"],
                    "context": "Khớp thực thể ngữ nghĩa từ Entity Graph",
                })
                found_any = True

        if found_any:
            logger.debug(f"[EntityResolver] Resolved pronouns -> '{resolved}'")
        return resolved, resolutions

    def _find_last_entity(self, history: List[Dict[str, Any]]) -> Optional[str]:
        """
        Tìm danh từ thực thể gần nhất được nhắc tới.
        Quét tin nhắn user trước (người đưa ra thực thể),
        sau mới quét assistant (phản hồi).
        """
        if not history:
            return None

        # Lần quét 1: tin nhắn user (người thường đưa ra tên thực thể)
        for msg in reversed(history):
            if msg.get("role") != "user":
                continue
            content = msg.get("content", "").strip()
            if not content:
                continue
            lowered = content.lower()
            # Bỏ qua câu hỏi/yêu cầu tính tổng hoặc câu chỉ chứa đại từ tham chiếu
            if self.detect_aggregation(content):
                continue
            if any(re.search(r"\b" + re.escape(p) + r"\b", lowered) for p in self.PRONOUNS):
                continue
            entity = self._extract_last_noun_phrase(content)
            if entity:
                return entity

        # Lần quét 2: tin nh assistant (phan hoi)
        for msg in reversed(history):
            if msg.get("role") != "assistant":
                continue
            content = msg.get("content", "").strip()
            if not content:
                continue
            entity = self._extract_last_noun_phrase(content)
            if entity:
                return entity

        return None

    def _extract_last_noun_phrase(self, text: str) -> Optional[str]:
        """
        Trích xuất cụm danh từ ý nghĩa gần cuối câu.
        Loại bỏ stopwords, so, don vi, tro tu cuoi cau.
        """
        cleaned = re.sub(r"[\?\!\.\,\;\:]+$", "", text.strip())
        tokens = cleaned.split()
        if not tokens:
            return None

        stopwords = {
            "là", "của", "và", "hoặc", "nhưng", "nếu", "thì", "đã", "đang", "sẽ",
            "tôi", "bạn", "mình", "kg", "g", "đ", "vnđ", "đồng", "cái", "chiếc",
            "tổng", "tiền", "giá",
            # Common verbs & modal/question words
            "ghi", "nhận", "tìm", "mua", "dùng", "làm", "viết", "chơi", "xem",
            "học", "tạo", "sửa", "xóa", "thêm", "bỏ", "cung", "cấp", "trả",
            "lời", "đưa", "ra", "cho", "biết", "nói", "hiện", "thị", "đồng",
            "đồng ý", "xác nhận", "luôn", "nên", "có thể", "không",
            "phải", "tính", "cần", "muốn", "bị", "được", "hỏi", "giúp", "hãy",
            "bao", "nhiêu", "gì", "nào", "sao", "nhé", "nhỉ", "ạ",
            # Con bo doc than
            "một", "hai", "ba", "bốn", "năm", "sáu", "bảy", "tám", "chín", "mười",
            "cái", "chiếc", "con", "chiếc",
        }
        # Quet tu cuoi ve dau, lay cac tu khong phai stopword/so
        meaningful: List[str] = []
        for tok in reversed(tokens):
            t = tok.lower().strip(".,;:")
            if t in stopwords:
                continue
            if re.fullmatch(r"\d+([.,]\d+)?", t):
                continue
            meaningful.insert(0, t)
            if len(meaningful) >= 3:
                break

        if not meaningful:
            return None
        return " ".join(meaningful)

    def detect_aggregation(self, user_message: str) -> Optional[str]:
        """
        Phát hiện yêu cầu cộng dồn / tính tổng con số trong hội thoại.
        Trả về loại aggregation nếu phát hiện, ngược lại None.
        """
        lowered = user_message.lower()
        for kw in self.AGGREGATION_KEYWORDS:
            if kw in lowered:
                return kw
        return None

    def extract_numbers(self, history: List[Dict[str, Any]]) -> List[Tuple[str, float, str]]:
        """
        Trích xuất các con số đã xuất hiện trong lịch sử cùng với đơn vị /
        ngữ cảnh đi kèm, phục vụ cho tính toán cộng dồn sau này.
        """
        numbers: List[Tuple[str, float, str]] = []
        number_pattern = re.compile(r"(\d+(?:[.,]\d+)?)\s*([^\d\s]{0,10})?")
        for msg in history:
            content = msg.get("content", "")
            for match in number_pattern.finditer(content):
                raw_val = match.group(1).replace(",", ".")
                try:
                    val = float(raw_val)
                except ValueError:
                    continue
                unit = (match.group(2) or "").strip()
                numbers.append((match.group(0), val, unit))
        return numbers

resolver = EntityResolver()
