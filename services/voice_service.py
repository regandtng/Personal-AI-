"""
services/voice_service.py
Dịch vụ Giọng nói 100% Offline cho Personal AI:
- STT (Speech-to-Text): dùng Vosk in-process + model tiếng Việt (vosk-model-vn-0.4)
- TTS (Text-to-Speech): dùng Piper standalone (piper.exe + vi_VN-25hours_single-low.onnx)
"""
import io
import json
import os
import re
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Dict, Any, Optional

from services.logger import logger

BASE_DIR = Path(__file__).resolve().parent.parent
CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class VoiceService:
    """Quản lý STT và TTS cục bộ không cần Internet."""

    def __init__(self, base_dir: Path = BASE_DIR):
        self.base_dir = Path(base_dir)
        self.vosk_model_dir = self.base_dir / "models" / "vosk" / "vosk-model-vn-0.4"
        self.piper_exe = self.base_dir / "bin" / "piper" / "piper" / "piper.exe"
        self.piper_model = self.base_dir / "models" / "piper" / "vi_VN-25hours_single-low.onnx"
        self._vosk_model: Optional[Any] = None

    def get_status(self) -> Dict[str, Any]:
        """Kiểm tra trạng thái sẵn sàng của STT và TTS cục bộ."""
        stt_ready = self.vosk_model_dir.exists()
        tts_ready = self.piper_exe.exists() and self.piper_model.exists()
        return {
            "stt_ready": stt_ready,
            "tts_ready": tts_ready,
            "stt_model": self.vosk_model_dir.name if stt_ready else None,
            "tts_voice": self.piper_model.stem if tts_ready else None,
        }

    def _get_vosk_model(self):
        if self._vosk_model is None:
            if not self.vosk_model_dir.exists():
                raise RuntimeError("STT cục bộ chưa sẵn sàng (thiếu model vosk-model-vn-0.4).")
            import vosk
            vosk.SetLogLevel(-1)
            self._vosk_model = vosk.Model(str(self.vosk_model_dir))
            logger.info(f"[VoiceService] Loaded Vosk STT model: {self.vosk_model_dir.name}")
        return self._vosk_model

    def transcribe(self, wav_bytes: bytes, language: str = "vi") -> str:
        """Nhận diện giọng nói từ dữ liệu WAV PCM 16-bit mono thành văn bản."""
        if not wav_bytes:
            raise ValueError("Dữ liệu âm thanh rỗng.")

        import vosk
        model = self._get_vosk_model()

        with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
            if wf.getnchannels() != 1 or wf.getsampwidth() != 2:
                raise ValueError("Âm thanh phải ở định dạng WAV PCM 16-bit mono.")

            rec = vosk.KaldiRecognizer(model, wf.getframerate())
            parts = []
            while True:
                data = wf.readframes(4000)
                if not data:
                    break
                if rec.AcceptWaveform(data):
                    res = json.loads(rec.Result())
                    if res.get("text"):
                        parts.append(res["text"])

            final_res = json.loads(rec.FinalResult())
            if final_res.get("text"):
                parts.append(final_res["text"])

        return " ".join(parts).strip()

    def synthesize(self, text: str) -> bytes:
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
