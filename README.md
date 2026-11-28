# Personal AI (Local-first & 100% Offline-capable)

Personal AI là trợ lý trí tuệ nhân tạo cá nhân chạy trực tiếp và độc lập trên máy tính cá nhân (Windows).

## Nguyên tắc cốt lõi
1. **Local-first & Offline-capable**: Mọi tính toán, lưu trữ và mô hình AI đều hoạt động cục bộ. Không gửi dữ liệu người dùng ra bên ngoài.
2. **Resource-aware (Bảo vệ tài nguyên máy)**: Tích hợp `Resource Manager` theo dõi RAM và CPU liên tục, hỗ trợ giải phóng/hoán đổi model trên các máy cấu hình 16GB RAM.
3. **Modular & Expandable**: Kiến trúc tách biệt rõ ràng giữa Core, Memory, Voice, Vision và Agent.
4. **Human-in-the-loop**: Các tác vụ thay đổi hệ thống bắt buộc phải có sự xác nhận của người dùng.

---

## Cấu trúc thư mục (Phiên bản v0.1)

```text
PersonalAI/
├── app/
│   ├── main.py              # FastAPI server (lắng nghe 127.0.0.1:8000)
│   ├── api/routes.py        # Các API: /chat (SSE stream), /models, /status, /sessions
│   └── ui/static/           # Giao diện WebUI 100% offline (HTML, CSS, JS thuần)
├── core/
│   ├── orchestrator.py      # Điều phối chung
│   ├── ai_engine.py         # Streaming pipeline và ghi nhận thống kê tokens
│   ├── ollama_client.py     # Kết nối Ollama local & lệnh giải phóng model
│   ├── prompt_manager.py    # Xử lý ngữ cảnh và system prompt tiếng Việt
│   └── config.py            # Đọc cấu hình từ settings.toml
├── database/
│   └── sqlite_db.py         # SQLite lưu trữ phiên và tin nhắn
├── services/
│   ├── resource_manager.py  # Giám sát RAM & CPU (psutil)
│   └── logger.py            # Ghi log nội bộ
├── config/
│   └── settings.toml        # Cấu hình toàn cục
├── tests/
│   └── test_core.py         # Kiểm thử tự động
├── requirements.txt
└── run.py                   # Điểm khởi chạy 1-click
```

---

## Hướng dẫn cài đặt & Chạy

### 1. Cài đặt Python Dependencies
```bash
pip install -r requirements.txt
```

### 2. Cài đặt Ollama & Tải Model Local
1. Tải và cài đặt Ollama cho Windows từ trang chủ: [https://ollama.com/download](https://ollama.com/download)
2. Mở Command Prompt hoặc PowerShell, chạy lệnh:
   ```bash
   ollama pull qwen2.5:3b
   ```
*(Qwen2.5 3B là mô hình được tối ưu rất tốt cho tiếng Việt, tốn chỉ ~2.2 GB RAM).*

### 3. Khởi chạy Personal AI (Windows Desktop App)
Chỉ cần chạy lệnh:
```bash
python run.py
```
Ứng dụng sẽ tự động mở lên dưới dạng một **cửa sổ phần mềm Windows Desktop độc lập** (sử dụng Microsoft Edge WebView2 cực nhẹ, tốn chỉ ~35MB RAM).

*(Nếu muốn chạy ở chế độ Web server truyền thống để mở bằng trình duyệt: `python run.py --web`)*

---

## Đóng gói thành file cài đặt Windows (.exe)
Khi muốn phân phối hoặc chạy 1-click mà không cần mở terminal:
```bash
pip install pyinstaller
pyinstaller --noconfirm --onedir --windowed --add-data "config;config" --add-data "app/ui/static;app/ui/static" run.py -n PersonalAI
```
File thực thi sẽ nằm trong thư mục `dist/PersonalAI/PersonalAI.exe`.
