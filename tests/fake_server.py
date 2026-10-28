"""테스트용 가짜 OpenAI 호환 스트리밍 서버 (표준 라이브러리만).

요청의 max_tokens만큼 토큰 조각을 보낸다. 토큰 하나는 TOKEN 문자열이고, 조각 사이에 delay초를 쉰다.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

TOKEN = "가나"


def make_handler(delay: float, fail_every: int = 0):
    count = {"n": 0}
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *args):  # 조용히
            pass

        def _chunk(self, data: str) -> None:
            raw = data.encode()
            self.wfile.write(f"{len(raw):x}\r\n".encode() + raw + b"\r\n")
            self.wfile.flush()

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            with lock:
                count["n"] += 1
                n = count["n"]
            if fail_every and n % fail_every == 0:
                self.send_response(500)
                self.send_header("Content-Length", "4")
                self.end_headers()
                self.wfile.write(b"fail")
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            prompt = body["messages"][0]["content"]
            k = body["max_tokens"]
            self._chunk('data: {"choices":[{"delta":{"role":"assistant","content":""}}]}\n\n')
            for _ in range(k):
                time.sleep(delay)
                msg = {"choices": [{"delta": {"content": TOKEN}}]}
                self._chunk(f"data: {json.dumps(msg, ensure_ascii=False)}\n\n")
            usage = {"prompt_tokens": len(prompt), "completion_tokens": k}
            self._chunk(f"data: {json.dumps({'choices': [], 'usage': usage})}\n\n")
            self._chunk("data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

    return Handler


def start(delay: float = 0.001, fail_every: int = 0) -> tuple[ThreadingHTTPServer, str]:
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(delay, fail_every))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/v1"
