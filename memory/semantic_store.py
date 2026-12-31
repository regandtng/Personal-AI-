"""
semantic_store.py
Kho biểu diễn ngữ nghĩa cục bộ (Semantic Memory) không phụ thuộc thư viện nặng:
- Luôn sẵn sàng: Vector lai 384 chiều dùng NumPy (feature hashing trên từ có dấu,
  từ không dấu tiếng Việt, word bigram, character 3-gram và concept đồng nghĩa).
- Tùy chọn: Gọi Ollama /api/embed nếu người dùng cấu hình embedding_model trong settings.toml,
  có fallback tự động về vector NumPy khi Ollama không bật hoặc chưa có model embedding.
"""
import hashlib
import re
import unicodedata
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from core.config import settings
from services.logger import logger


# Bảng nhóm khái niệm đồng nghĩa / liên hệ ngữ nghĩa tiếng Việt-Anh phổ biến
CONCEPT_GROUPS: Dict[str, Tuple[str, ...]] = {
    "__concept_laptop__": (
        "laptop", "may tinh xach tay", "notebook", "vivobook", "thinkpad",
        "macbook", "ideapad", "zenbook", "xps", "inspiron", "pavilion",
        "may asus", "may dell", "may hp", "may lenovo", "con may", "chiec may", "may",
    ),
    "__concept_asus__": ("asus", "vivobook", "zenbook", "rog", "tuf"),
    "__concept_lenovo__": ("lenovo", "thinkpad", "ideapad", "legion", "yoga"),
    "__concept_phone__": ("dien thoai", "smartphone", "iphone", "samsung", "xiaomi", "oppo", "mobile"),
    "__concept_coding__": (
        "code", "lap trinh", "dev", "developer", "phat trien", "phan mem",
        "du an", "project", "python", "fastapi", "sqlite", "javascript", "backend", "frontend",
    ),
    "__concept_study__": ("hoc tap", "hoc", "nghien cuu", "bai tap", "sinh vien", "do an", "study"),
    "__concept_work__": ("cong viec", "lam viec", "van phong", "bao cao", "du an", "work"),
    "__concept_bug__": ("loi", "bug", "su co", "hong", "crash", "vang", "cham", "lag", "fix"),
    "__concept_voice__": ("giong", "noi", "doc", "tts", "stt", "whisper", "piper", "micro", "loa"),
    "__concept_vision__": ("anh", "hinh", "man hinh", "screenshot", "vision", "chup"),
    "__concept_preference__": ("thich", "so thich", "uu tien", "chuong", "yeu thich", "phong cach"),
    "__concept_profile__": ("ten", "ho ten", "tuoi", "nghe nghiep", "song o", "que", "nguoi tao"),
    "__concept_os__": ("windows", "ubuntu", "linux", "macos", "he dieu hanh"),
    "__concept_time_past__": ("hom truoc", "bua truoc", "tuan truoc", "truoc do", "luc nay", "vua roi", "hom qua"),
}

STOPWORDS = {
    "la", "cua", "va", "hoac", "nhung", "neu", "thi", "da", "dang", "se",
    "toi", "ban", "minh", "co", "khong", "gi", "nao", "sao", "the", "vay",
    "nhe", "nhi", "a", "cho", "ve", "voi", "tu", "den", "o", "trong", "nay",
    "do", "con", "chiec", "cai", "mot", "nhung", "cac", "duoc", "bi", "bi",
}


def strip_accents(text: str) -> str:
    """Chuyển chuỗi tiếng Việt có dấu thành không dấu lowercase để matching bền vững."""
    text = (text or "").replace("đ", "d").replace("Đ", "D")
    nfd = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn").lower()


class SemanticStore:
    """Mã hóa văn bản thành vector chuẩn hóa L2 và tính độ tương đồng ngữ nghĩa."""

    def __init__(self, dim: int = 384):
        self.dim = max(64, int(dim or settings.memory_semantic_dim))

    @staticmethod
    def _hash_bucket(feature: str, dim: int) -> Tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest[:4], "little")
        sign = 1.0 if (digest[4] & 1) == 0 else -1.0
        return val % dim, sign

    def _extract_weighted_features(self, text: str) -> List[Tuple[str, float]]:
        raw_lower = (text or "").lower().strip()
        if not raw_lower:
            return []

        raw_tokens = re.findall(r"[^\W_]+", raw_lower)
        ascii_text = strip_accents(raw_lower)
        ascii_tokens = re.findall(r"[a-z0-9]+", ascii_text)

        features: List[Tuple[str, float]] = []

        # 1. Exact tokens + unaccented tokens
        meaningful_raw = [t for t in raw_tokens if len(t) > 1]
        meaningful_ascii = [t for t in ascii_tokens if len(t) > 1 and t not in STOPWORDS]
        if not meaningful_ascii:
            meaningful_ascii = [t for t in ascii_tokens if len(t) > 1]

        for tok in meaningful_raw:
            features.append((f"w:{tok}", 2.2))

        for tok in meaningful_ascii:
            features.append((f"a:{tok}", 2.0))
            # Character 3-gram cho khả năng chịu biến thể/lỗi gõ nhẹ
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append((f"c:{tok[i:i+3]}", 0.65))

        # 2. Word bigrams (nắm cụm "asus vivobook", "hoc tap", "du an")
        for i in range(len(meaningful_ascii) - 1):
            features.append((f"bg:{meaningful_ascii[i]}_{meaningful_ascii[i+1]}", 2.4))

        # 3. Concept group expansion (cầu nối ngữ nghĩa "con máy" <-> "Asus Vivobook")
        padded_ascii = f" {' '.join(ascii_tokens)} "
        for concept_tag, phrases in CONCEPT_GROUPS.items():
            matched = False
            for phrase in phrases:
                if f" {phrase} " in padded_ascii:
                    matched = True
                    break
            if matched:
                features.append((f"sem:{concept_tag}", 2.6))

        return features

    def encode_local(self, text: str) -> np.ndarray:
        """Tạo vector float32 chuẩn hóa L2 hoàn toàn cục bộ bằng NumPy."""
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, weight in self._extract_weighted_features(text):
            idx, sign = self._hash_bucket(feat, self.dim)
            vec[idx] += sign * weight

        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return vec

    async def encode_async(self, text: str) -> np.ndarray:
        """Dùng Ollama embedding nếu được cấu hình, tự động fallback sang encode_local."""
        model_name = (getattr(settings, "memory_embedding_model", "") or "").strip()
        if model_name:
            try:
                from core.ollama_client import ollama_client
                client = ollama_client._get_client()
                res = await client.post(
                    f"{ollama_client.base_url}/api/embed",
                    json={"model": model_name, "input": text},
                    timeout=8.0,
                )
                if res.status_code == 200:
                    data = res.json()
                    embeddings = data.get("embeddings") or []
                    if embeddings and isinstance(embeddings[0], list):
                        arr = np.asarray(embeddings[0], dtype=np.float32)
                        norm = float(np.linalg.norm(arr))
                        if norm > 1e-8:
                            return arr / norm
            except Exception as e:
                logger.debug(f"[SemanticStore] Ollama embed fallback to local vector: {e}")
        return self.encode_local(text)

    def encode_text(self, text: str) -> np.ndarray:
        return self.encode_local(text)

    @staticmethod
    def serialize(vec: np.ndarray) -> bytes:
        arr = np.asarray(vec, dtype=np.float32)
        return arr.tobytes()

    @staticmethod
    def deserialize(blob: Optional[bytes], dim: int = 0) -> Optional[np.ndarray]:
        if not blob:
            return None
        try:
            arr = np.frombuffer(blob, dtype=np.float32)
            if dim and arr.size != dim:
                return None
            return arr
        except Exception:
            return None

    @staticmethod
    def cosine_similarity(vec_a: Optional[np.ndarray], vec_b: Optional[np.ndarray]) -> float:
        if vec_a is None or vec_b is None:
            return 0.0
        if vec_a.shape != vec_b.shape or vec_a.size == 0:
            return 0.0
        score = float(np.dot(vec_a, vec_b))
        return max(0.0, min(1.0, score))

    def score_text(self, query: str, target_text: str, target_blob: Optional[bytes] = None, target_dim: int = 0) -> float:
        q_vec = self.encode_local(query)
        t_vec = self.deserialize(target_blob, target_dim) if target_blob else None
        if t_vec is None or t_vec.shape != q_vec.shape:
            t_vec = self.encode_local(target_text)
        return self.cosine_similarity(q_vec, t_vec)

    def semantic_rank(
        self,
        query: str,
        items: List[Dict[str, Any]],
        text_key: str = "content",
    ) -> List[Tuple[Dict[str, Any], float]]:
        q_vec = self.encode_local(query)
        ranked: List[Tuple[Dict[str, Any], float]] = []
        for item in items:
            blob = item.get("embedding")
            dim = int(item.get("embedding_dim") or 0)
            t_vec = self.deserialize(blob, dim) if blob else None
            if t_vec is None or t_vec.shape != q_vec.shape:
                combined_text = f"{item.get(text_key, '')} {item.get('keywords', '')}".strip()
                t_vec = self.encode_local(combined_text)
            sim = self.cosine_similarity(q_vec, t_vec)
            ranked.append((item, sim))
        ranked.sort(key=lambda x: x[1], reverse=True)
        return ranked


semantic_store = SemanticStore(dim=settings.memory_semantic_dim)
