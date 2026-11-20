import http.server
import threading

from models.model_catalog import download_with_resume

PAYLOAD = bytes(range(256)) * 4000  # ~1 MB


class FlakyRangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves PAYLOAD with Range support but drops every connection after 300 KB."""

    drops = 0

    def do_GET(self):
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].rstrip("-"))
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(PAYLOAD) - 1}/{len(PAYLOAD)}")
        else:
            self.send_response(200)
        body = PAYLOAD[start:]
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        cut = min(len(body), 300_000)
        self.wfile.write(body[:cut])
        self.wfile.flush()
        if cut < len(body):
            FlakyRangeHandler.drops += 1
            self.connection.close()  # simulate a dropped connection

    def log_message(self, *a):
        pass


def test_download_resumes_after_drops(tmp_path):
    server = http.server.HTTPServer(("127.0.0.1", 0), FlakyRangeHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}/model.gguf"
        dest = tmp_path / "model.gguf"
        out = download_with_resume(url, dest, expected_min_bytes=len(PAYLOAD), timeout=5, retry_delay=0)
        assert out == dest and dest.read_bytes() == PAYLOAD
        assert FlakyRangeHandler.drops >= 3
        assert not dest.with_name("model.gguf.part").exists()
    finally:
        server.shutdown()
