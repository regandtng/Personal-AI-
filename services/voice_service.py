"""
services/voice_service.py
Dịch vụ Giọng nói 100% Offline cho Personal AI:
- STT (Speech-to-Text): dùng pywhispercpp + model Whisper (ggml-base.bin)
- TTS (Text-to-Speech): dùng Piper standalone (piper.exe + vi_VN-25hours_single-low.onnx)
"""
import io
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict, Any, Optional

import numpy as np
from services.logger import logger

BASE_DIR = Path(__file__).resolve().parent.parent
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class VoiceService:
    """Quản lý STT và TTS cục bộ không cần Internet."""

    def __init__(self, base_dir: Path = BASE_DIR):
        self.base_dir = Path(base_dir)
        self.whisper_model_path = self.base_dir / "models" / "whisper" / "ggml-small-q5_1.bin"
        self.piper_exe = self.base_dir / "bin" / "piper" / "piper" / "piper.exe"
        self.piper_model = self.base_dir / "models" / "piper" / "vi_VN-25hours_single-low.onnx"
        self._whisper_model: Optional[Any] = None

    def get_status(self) -> Dict[str, Any]:
        """Kiểm tra trạng thái sẵn sàng của STT và TTS cục bộ."""
        stt_ready = self.whisper_model_path.exists()
        tts_ready = self.piper_exe.exists() and self.piper_model.exists()
        return {
            "stt_ready": stt_ready,
            "tts_ready": tts_ready,
            "stt_model": self.whisper_model_path.name if stt_ready else None,
            "tts_voice": self.piper_model.stem if tts_ready else None,
        }

    def _get_whisper_model(self):
        if self._whisper_model is None:
            if not self.whisper_model_path.exists():
                raise RuntimeError("STT cục bộ chưa sẵn sàng (thiếu model ggml-base.bin).")
            from pywhispercpp.model import Model
            self._whisper_model = Model(str(self.whisper_model_path), print_realtime=False, print_progress=False)
            logger.info(f"[VoiceService] Loaded Whisper STT model: {self.whisper_model_path.name}")
        return self._whisper_model

    def transcribe(self, wav_bytes: bytes, language: str = "vi") -> str:
        """Nhận diện giọng nói từ dữ liệu WAV PCM 16-bit mono thành văn bản bằng Whisper."""
        if not wav_bytes:
            raise ValueError("Dữ liệu âm thanh rỗng.")

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                raise ValueError("Âm thanh phải ở định dạng WAV PCM 16-bit mono.")
            src_rate = wf.getframerate()
            raw_frames = wf.readframes(wf.getnframes())

        samples = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
        if len(samples) == 0:
            return ""

        if src_rate != 16000:
            target_len = int(len(samples) * 16000 / src_rate)
            if target_len == 0:
                return ""
            x_old = np.linspace(0, len(samples) - 1, num=len(samples))
            x_new = np.linspace(0, len(samples) - 1, num=target_len)
            samples = np.interp(x_new, x_old, samples).astype(np.float32)

        # Chống Whisper hallucination (bịa câu YouTube) khi im lặng hoặc đoạn thu quá ngắn
        rms = float(np.sqrt(np.mean(samples ** 2)))
        peak = float(np.max(np.abs(samples)))
        if len(samples) < 4800 or (rms < 0.006 and peak < 0.03):
            logger.debug(f"[VoiceService] Silence detected (len={len(samples)}, rms={rms:.5f}, peak={peak:.4f}), skipping STT")
            return ""

        # Thêm 0.3s im lặng ở đầu và cuối để Whisper không bị mất âm đầu/âm cuối
        pad = np.zeros(int(16000 * 0.3), dtype=np.float32)
        padded_samples = np.concatenate([pad, samples, pad])

        model = self._get_whisper_model()
        segments = model.transcribe(
            padded_samples,
            language=language,
            initial_prompt="Xin chào, đây là câu hỏi tiếng Việt có dấu."
        )
        text = " ".join(seg.text.strip() for seg in segments if seg.text and seg.text.strip()).strip()
        text = re.sub(r"\[BLANK_AUDIO\]|\(âm thanh\)|\[âm thanh\]", "", text, flags=re.IGNORECASE).strip()

        # Lọc các câu hallucination kinh điển của Whisper khi năng lượng âm thanh rất yếu
        hallucination_patterns = (
            "la la school",
            "hãy subscribe cho kênh",
            "để không bỏ lỡ những video hấp dẫn",
            "hãy đăng ký kênh",
        )
        if rms < 0.015 and any(p in text.lower() for p in hallucination_patterns):
            return ""

        return text

    def synthesize(self, text: str, length_scale: float = 0.8) -> bytes:
        """Chuyển văn bản tiếng Việt thành dữ liệu âm thanh WAV bằng Piper TTS."""
        if not (self.piper_exe.exists() and self.piper_model.exists()):
            raise RuntimeError("TTS cục bộ chưa sẵn sàng (thiếu piper.exe hoặc model tiếng Việt).")

        clean_text = self._clean_text_for_tts(text)
        if not clean_text:
            raise ValueError("Nội dung đọc rỗng.")

        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = tmp.name

            cmd = [
                str(self.piper_exe),
                "--model", str(self.piper_model),
                "--length_scale", str(length_scale),
                "--output_file", tmp_path,
            ]
            proc = subprocess.run(
                cmd,
                input=clean_text.encode("utf-8"),
                cwd=str(self.piper_exe.parent),
                capture_output=True,
                timeout=60,
                creationflags=CREATE_NO_WINDOW,
            )
            if proc.returncode != 0 or not os.path.exists(tmp_path):
                err = proc.stderr.decode("utf-8", errors="replace")[:300]
                logger.error(f"[VoiceService] Piper error: {err}")
                raise RuntimeError("Không thể tổng hợp giọng nói.")

            with open(tmp_path, "rb") as f:
                return f.read()
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass

    @staticmethod
    def _clean_text_for_tts(text: str) -> str:
        """Loại bỏ ký tự Markdown để đọc mượt mà hơn."""
        if not text:
            return ""
        cleaned = re.sub(r"```[\s\S]*?```", " đoạn mã ", text)
        cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
        cleaned = re.sub(r"[*_#>~]+", " ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip()
        return cleaned


voice_service = VoiceService()
