# Personal AI (Local-first & 100% Offline-capable)

Personal AI là trợ lý trí tuệ nhân tạo cá nhân chạy trực tiếp và độc lập trên máy tính cá nhân (Windows 11, CPU/16GB RAM).

## Nguyên tắc cốt lõi
1. **Local-first & Offline-capable**: Mọi tính toán, lưu trữ, bộ nhớ và giọng nói đều hoạt động cục bộ. Không gửi dữ liệu người dùng ra bên ngoài.
2. **Resource-aware (Bảo vệ tài nguyên máy)**: Tích hợp `Resource Manager` theo dõi RAM và CPU liên tục, hỗ trợ giải phóng/hoán đổi model và cân bằng luồng CPU (`num_thread=8`, `num_ctx=4096`) cho máy 16GB RAM.
3. **Modular & Expandable**: Kiến trúc tách biệt rõ ràng giữa Core, Memory & Context, Voice, và định hướng mở rộng sang Vision/Agent.
4. **Human-in-the-loop**: Các tác vụ thay đổi hệ thống bắt buộc phải có sự xác nhận của người dùng.

---

## Tính năng đã hoàn thành
- **Giai đoạn 1 (AI Core & Desktop App):** Giao diện Desktop Windows (WebView2), streaming SSE từ Ollama, lưu lịch sử phiên SQLite, theo dõi RAM/CPU và nút giải phóng RAM.
- **Giai đoạn 2 (Memory & Context Management):** Ký ức dài hạn bền vững, trích xuất thông tin tự động, quản lý ngữ cảnh hội thoại (8 module trong `memory/`: chọn lọc lịch sử/ký ức, tóm tắt hội thoại dài, nhận diện tham chiếu, Tool Router Calculator cộng dồn).
- **Giai đoạn 3 (Voice 100% Offline):**
  - **STT (Nghe tiếng Việt):** `pywhispercpp` + model Whisper Small (`ggml-small-q5_1.bin`), lọc khoảng lặng chống bịa chữ và giữ buffer chống cụt âm cuối.
  - **TTS (Đọc tiếng Việt):** Piper TTS (`piper.exe`) + giọng tiếng Việt (`vi_VN-25hours_single-low.onnx`), hỗ trợ nút nghe từng câu và chế độ Tự đọc.
- **Giai đoạn 4 (Vision & Screen Copilot 100% Offline):**
  - Đính kèm ảnh từ máy, chụp ảnh màn hình trực tiếp, dán ảnh bằng `Ctrl+V` hoặc kéo thả vào khung chat.
  - Tự động nén/resize ảnh tối ưu RAM/CPU qua `Pillow`, phân tích hình ảnh cục bộ bằng `gemma3:4b`, lưu thumbnail lịch sử trong SQLite và xem ảnh phóng to.
  - Chế độ **Nhìn màn hình (Screen Copilot)** & **Ghim gọn (`Always-on-Top`)**: chụp cửa sổ nền qua Win32 `PrintWindow` không chớp màn hình, phân biệt ứng dụng đang hiển thị / thu nhỏ / chạy ngầm (`DWMWA_CLOAKED`) với fast-path trả lời tức thì danh sách ứng dụng đang mở.

---

## Cấu trúc thư mục

```text
PersonalAI/
├── app/
│   ├── main.py                  # FastAPI server (127.0.0.1:8000)
│   ├── api/routes.py            # API: /chat, /models, /sessions, /memories, /voice/*, /vision/*
│   └── ui/static/               # Giao diện WebUI 100% offline (HTML, CSS, JS thuần)
├── core/
│   ├── orchestrator.py          # Điều phối phiên chat
│   ├── ai_engine.py             # Streaming pipeline + tích hợp Context Manager
│   ├── ollama_client.py         # Kết nối Ollama local & tinh chỉnh CPU/context
│   ├── prompt_manager.py        # System prompt tiếng Việt
│   └── config.py                # Đọc cấu hình từ config/settings.toml
├── database/
│   └── sqlite_db.py             # SQLite lưu sessions, messages, memories
├── memory/
│   ├── memory_manager.py        # CRUD & trích xuất ký ức phân tầng
│   ├── semantic_store.py        # Vector lai NumPy + concept đồng nghĩa (Semantic Memory)
│   ├── entity_graph.py          # Đồ thị Thực thể & Quan hệ (Entity & Relationship Memory)
│   ├── episodic_store.py        # Bộ nhớ Sự kiện theo thời gian (Episodic Memory)
│   ├── memory_hierarchy.py      # Phân tầng Working/Short/Project/Long-term Memory
│   ├── memory_reflector.py      # Tự phản tư, phát hiện mâu thuẫn & gộp trùng lặp
│   ├── context_manager.py       # Điều phối pipeline ngữ cảnh
│   ├── context_retriever.py     # Truy xuất thông minh đa tầng + đồ thị + sự kiện
│   ├── context_selector.py      # Chấm điểm đa tiêu chí (Semantic/FTS5/Entity/Recency)
│   ├── context_summarizer.py    # Tóm tắt hội thoại dài
│   ├── context_builder.py       # Xây dựng prompt cuối cùng
│   ├── entity_resolver.py       # Giải quyết đại từ & trích số
│   └── tool_router.py           # Calculator cộng dồn an toàn
├── services/
│   ├── voice_service.py         # STT (Whisper) & TTS (Piper) 100% offline
│   ├── vision_service.py        # Xử lý ảnh & chụp màn hình 100% offline
│   ├── resource_manager.py      # Giám sát RAM & CPU (psutil)
│   └── logger.py                # Ghi log nội bộ vào logs/
├── config/
│   └── settings.toml            # Cấu hình toàn cục
├── tests/
│   ├── test_core.py
│   ├── test_memory.py
│   ├── test_context_management.py
│   ├── test_exit_gate.py
│   ├── test_voice.py
│   ├── test_vision.py
│   ├── test_optimizations.py
│   └── test_agentic_memory.py
├── bin/                         # (Local, gitignored) Binary Piper Windows
├── models/                      # (Local, gitignored) Model Whisper & Piper
├── requirements.txt
└── run.py                       # Điểm khởi chạy Desktop App
```

---

## Hướng dẫn cài đặt & Chạy

### 1. Cài đặt Python Dependencies
```bash
python -m pip install -r requirements.txt
```

### 2. Cài đặt Ollama & Tải Model Local
1. Tải và cài đặt Ollama cho Windows: [https://ollama.com/download](https://ollama.com/download)
2. Tải mô hình mặc định (`gemma3:4b` tiếng Việt mượt, hoặc `qwen2.5:3b` nhẹ RAM hơn):
   ```bash
   ollama pull gemma3:4b
   ```

### 3. Chuẩn bị tài nguyên Voice Offline (tuỳ chọn nếu dùng Micro & Loa)
- Đặt binary Windows của `piper` tại `bin/piper/piper/piper.exe`.
- Đặt model STT Whisper tại `models/whisper/ggml-small-q5_1.bin`.
- Đặt model giọng đọc Piper tiếng Việt tại `models/piper/vi_VN-25hours_single-low.onnx` (kèm `.onnx.json`).

### 4. Khởi chạy Personal AI (Windows Desktop App)
```bash
python run.py
```
*(Nếu muốn chạy ở chế độ Web server để mở bằng trình duyệt: `python run.py --web`)*

---

## Kiểm thử
```bash
python tests/test_core.py
python tests/test_memory.py
python tests/test_context_management.py
python tests/test_exit_gate.py
python tests/test_voice.py
python tests/test_vision.py
python tests/test_optimizations.py
python tests/test_agentic_memory.py
```
