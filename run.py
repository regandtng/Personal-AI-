import sys
import threading
import time
import socket
import uvicorn
import webview

from core.config import settings
from services.logger import logger

def is_port_in_use(port: int, host: str = "127.0.0.1") -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex((host, port)) == 0

def start_backend_server():
    config = uvicorn.Config(
        "app.main:app",
        host=settings.host,
        port=settings.port,
        log_level="warning",
        access_log=False
    )
    server = uvicorn.Server(config)
    server.run()

def main():
    use_web_only = "--web" in sys.argv or "--server" in sys.argv
    debug_mode = "--debug" in sys.argv

    if use_web_only:
        logger.info(f"Khởi chạy Personal AI ở chế độ Web Server: http://{settings.host}:{settings.port}")
        uvicorn.run("app.main:app", host=settings.host, port=settings.port, reload=settings.debug)
        return

    logger.info("Đang khởi động ứng dụng Windows Desktop Personal AI...")
    
    # Khởi động backend API ngầm trong thread riêng
    server_thread = threading.Thread(target=start_backend_server, daemon=True)
    server_thread.start()

    # Đợi backend khởi động
    target_url = f"http://{settings.host}:{settings.port}"
    for _ in range(30):
        if is_port_in_use(settings.port, settings.host):
            break
        time.sleep(0.1)

    # Khởi tạo cửa sổ Desktop Windows dùng WebView2
    window = webview.create_window(
        title="Personal AI - Trợ lý Cục bộ",
        url=target_url,
        width=1100,
        height=740,
        min_size=(850, 550),
        text_select=True,
        confirm_close=False
    )
    
    # Khởi chạy cửa sổ Native Windows (tắt debug để không tự động mở DevTools)
    webview.start(gui="edgechromium", debug=debug_mode)

if __name__ == "__main__":
    main()
