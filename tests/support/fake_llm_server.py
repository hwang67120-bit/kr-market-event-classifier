"""시험용 가짜 Ollama. 이 컴퓨터 안에서만 열리고, 미리 넣어 둔 답을 차례로 돌려준다.

Ollama의 주소 세 개만 흉내 낸다: GET /api/tags (모델 목록), POST /api/chat (물음),
POST /api/generate (모델 내리기).

맨 처음 물음(실행마다 늘 먼저 보내는 물음, configs/base.toml 의 llm.first_question)에는
넣어 둔 답을 쓰지 않고 빈 답을 돌려준다. 시험이 넣어 둔 답은 제목이나 말을 물을 때만 쓰인다.
"""
import json
import socket
import threading
import time
import tomllib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

_REAL_BASE_SETTINGS = Path(__file__).resolve().parents[2] / "configs" / "base.toml"
MODEL = "fake-model:1b"                # 시험에서 칸을 고르는 모델
CONFIRM_MODEL = "fake-confirmer:1b"    # 시험에서 확인하는 모델
FIRST_QUESTION = tomllib.loads(_REAL_BASE_SETTINGS.read_text(encoding="utf-8"))["llm"]["first_question"]


def chat_reply(content: str) -> tuple[int, bytes]:
    """모델이 content라고 답한 것처럼 꾸민 응답."""
    body = {"model": "fake", "message": {"role": "assistant", "content": content},
            "done": True, "done_reason": "stop"}
    return 200, json.dumps(body, ensure_ascii=False).encode("utf-8")


def error_reply(status: int, reason: str) -> tuple[int, bytes]:
    return status, json.dumps({"error": reason}, ensure_ascii=False).encode("utf-8")


def unload_reply() -> tuple[int, bytes]:
    """모델을 내렸다는 응답."""
    return 200, json.dumps({"model": "fake", "response": "", "done": True, "done_reason": "unload"}).encode("utf-8")


def is_first_question(path: str, body: dict | None) -> bool:
    """맨 처음 물음인가. 지시문은 무엇이든 되고, 물음의 글이 정해 둔 그 글이면 된다."""
    return path == "/api/chat" and body["messages"][1]["content"] == FIRST_QUESTION


class _Handler(BaseHTTPRequestHandler):
    def _serve(self) -> None:
        length = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(length)) if length else None
        server: FakeLlmServer = self.server
        server.received.append((self.command, self.path, body))
        time.sleep(server.delay_seconds)
        if self.path == "/api/tags":
            status, payload = 200, json.dumps({"models": server.models}).encode("utf-8")
        elif self.path == "/api/generate":
            status, payload = unload_reply()
        elif is_first_question(self.path, body):
            status, payload = chat_reply("")
        elif server.chat_replies:
            status, payload = server.chat_replies.pop(0)
        else:
            status, payload = error_reply(500, "시험이 답을 준비해 두지 않았습니다")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    do_GET = do_POST = _serve

    def log_message(self, *args) -> None:   # 시험 출력에 접속 기록을 찍지 않는다
        pass


def unused_local_url() -> str:
    """아무것도 듣고 있지 않은 이 컴퓨터의 주소. 꺼진 Ollama를 흉내 낼 때 쓴다."""
    with socket.socket() as probe:           # 비어 있는 포트 번호를 하나 얻고 바로 닫는다
        probe.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{probe.getsockname()[1]}"


class FakeLlmServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, model: str = MODEL):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.models = [{"name": model, "digest": "sha256:fake-digest"},
                       {"name": CONFIRM_MODEL, "digest": "sha256:fake-confirmer-digest"}]
        self.chat_replies: list[tuple[int, bytes]] = []   # 물음이 올 때마다 앞에서부터 하나씩 쓴다
        self.received: list[tuple[str, str, dict | None]] = []   # (방식, 주소, 받은 내용)
        self.delay_seconds = 0.0

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}"

    @property
    def chat_bodies(self) -> list[dict]:
        """제목이나 말을 물은 것. 맨 처음 물음은 뺀다."""
        return [body for _, path, body in self.received
                if path == "/api/chat" and not is_first_question(path, body)]

    def settings_text(self, model: str = MODEL) -> str:
        """이 가짜 Ollama를 보게 하는 local.toml 의 글. 끝이 [theme] 표라서, 뒤에 [theme] 항목을 이어 적을 수 있다."""
        return (f'[llm]\nbase_url = "{self.url}"\nmodel = "{model}"\nretry_wait_seconds = 0\n'
                f'\n[theme]\nconfirm_model = "{CONFIRM_MODEL}"\n')

    @property
    def first_question_bodies(self) -> list[dict]:
        return [body for _, path, body in self.received if is_first_question(path, body)]

    @property
    def steps(self) -> list[str]:
        """받은 것을 차례대로, 종류만: "모델 목록", "모델 내리기", "맨 처음 물음", "물음"."""
        kinds = {"/api/tags": "모델 목록", "/api/generate": "모델 내리기"}
        return ["맨 처음 물음" if is_first_question(path, body) else kinds.get(path, "물음")
                for _, path, body in self.received]

    def handle_error(self, request, client_address) -> None:
        pass   # 상대가 먼저 끊은 경우(시간 초과 시험)의 오류를 찍지 않는다

    def start(self) -> "FakeLlmServer":
        # 끌 때 오래 기다리지 않도록, 꺼졌는지를 자주(0.01초마다) 확인하게 한다.
        threading.Thread(target=self.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()
