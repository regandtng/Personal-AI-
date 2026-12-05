import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from services.voice_service import voice_service


class TestVoiceService(unittest.TestCase):
    def test_01_voice_status_ready(self):
        status = voice_service.get_status()
        self.assertTrue(status["stt_ready"], "Whisper STT binary/model phải sẵn sàng")
        self.assertTrue(status["tts_ready"], "Piper TTS binary/model phải sẵn sàng")

    def test_02_tts_and_stt_roundtrip_offline(self):
        sample_text = "Xin chào, tôi là trợ lý cá nhân cục bộ."
        wav_bytes = voice_service.synthesize(sample_text)
        self.assertIsInstance(wav_bytes, bytes)
        self.assertGreater(len(wav_bytes), 10000)
        self.assertEqual(wav_bytes[:4], b"RIFF")

        recognized = voice_service.transcribe(wav_bytes, language="vi")
        print(f"\n[Voice Roundtrip] Original: {sample_text}")
        print(f"[Voice Roundtrip] Whisper : {recognized}")
        self.assertTrue(len(recognized) > 0, "Whisper phải nhận diện được văn bản từ file WAV")

    def test_03_silence_returns_empty(self):
        import io
        import wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00\x00" * 16000)  # 1 giây im lặng tuyệt đối
        result = voice_service.transcribe(buf.getvalue(), language="vi")
        self.assertEqual(result, "", "Âm thanh im lặng phải trả về rỗng, không được bịa chữ")


if __name__ == "__main__":
    unittest.main()
