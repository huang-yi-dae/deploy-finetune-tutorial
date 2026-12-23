"""测试支持：合成 fixture、假 Ollama、隔离的 app 实例。"""
from __future__ import annotations

import dataclasses
import json
import shutil
import socket
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

TESTS_DIR = Path(__file__).resolve().parent
REPO = TESTS_DIR.parent
FIXTURES = TESTS_DIR / "fixtures"
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import app  # noqa: E402
import rag  # noqa: E402

BASE_DIGEST = "fixture-base-digest"
EMBED_DIGEST = "fixture-embed-digest"
LORA_DIGEST = "fixture-lora-digest"


def fixture_vector(text: str, dimension: int = 8) -> list[float]:
    vector = [0.0] * dimension
    for index, char in enumerate(text):
        vector[index % dimension] += (ord(char) % 17) + 1
    if not any(vector):
        vector[0] = 1.0
    return vector


def fixture_embed(texts) -> list[list[float]]:
    return [fixture_vector(text) for text in texts]


class FakeBudgeter:
    def __init__(self, value: int = 12):
        self.value = value
        self.calls = 0

    def warm_up(self) -> None:
        return

    def count_messages(self, messages) -> int:
        self.calls += 1
        return self.value


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        return


class FakeOllama:
    def __init__(self, base_name: str = "qwen3:0.6b", embed_name: str = "qwen3-embedding:0.6b"):
        self.lock = threading.Lock()
        self.models = [
            {"name": base_name, "digest": BASE_DIGEST, "size": 1},
            {"name": embed_name, "digest": EMBED_DIGEST, "size": 1},
        ]
        self.embed_calls = 0
        self.embed_texts: list[str] = []
        self.embed_bodies: list[dict] = []
        self.chat_calls = 0
        self.chat_bodies: list[dict] = []
        self.tags_calls = 0
        self.embed_mode = "ok"
        self.embed_delay = 0.0
        self.chat_mode = "fast"
        self.chat_delay = 0.0
        self.preload_bodies: list[dict] = []
        self.chat_chunks = ["第一段<切分>第二段"]
        self.hang_seconds = 3.0
        self.server = QuietThreadingHTTPServer(("127.0.0.1", 0), self._handler())
        self._stopped = False
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def url(self) -> str:
        host, port = self.server.server_address
        return f"http://{host}:{port}"

    def _handler(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, fmt, *args):
                return

            def _body(self) -> bytes:
                length = int(self.headers.get("Content-Length", "0"))
                return self.rfile.read(length)

            def _json(self, status: int, payload: dict) -> None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    with outer.lock:
                        outer.tags_calls += 1
                        models = list(outer.models)
                    self._json(200, {"models": models})
                    return
                self._json(404, {"error": "not found"})

            def do_POST(self):
                if self.path == "/api/generate":
                    payload = json.loads(self._body().decode("utf-8"))
                    with outer.lock:
                        outer.preload_bodies.append(payload)
                    self._json(
                        200,
                        {
                            "model": payload.get("model", ""),
                            "response": "",
                            "done": True,
                            "done_reason": "load",
                        },
                    )
                    return
                if self.path == "/api/embed":
                    payload = json.loads(self._body().decode("utf-8"))
                    texts = payload.get("input") or []
                    with outer.lock:
                        outer.embed_calls += 1
                        outer.embed_texts.extend(texts)
                        outer.embed_bodies.append(payload)
                        mode = outer.embed_mode
                        delay = outer.embed_delay
                    if delay:
                        time.sleep(delay)
                    if mode == "error":
                        self._json(500, {"error": "fixture embed failed"})
                        return
                    if mode == "zero":
                        vectors = [[0.0] * 8 for _ in texts]
                    elif mode == "count":
                        vectors = [fixture_vector(texts[0])] if texts else []
                    elif mode == "dim":
                        vectors = [[1.0, 0.0, 0.0, 0.0] for _ in texts]
                    else:
                        vectors = [fixture_vector(text) for text in texts]
                    self._json(200, {"embeddings": vectors})
                    return
                if self.path == "/api/chat":
                    payload = json.loads(self._body().decode("utf-8"))
                    with outer.lock:
                        outer.chat_calls += 1
                        outer.chat_bodies.append(payload)
                        mode = outer.chat_mode
                        delay = outer.chat_delay
                        chunks = list(outer.chat_chunks)
                    if mode == "http_error":
                        self._json(500, {"error": "fixture chat failed"})
                        return
                    if mode == "hang":
                        time.sleep(outer.hang_seconds)
                    self.send_response(200)
                    self.send_header("Content-Type", "application/x-ndjson")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.close_connection = True
                    model = payload.get("model", "")

                    def send_line(obj: dict) -> None:
                        self.wfile.write(
                            (json.dumps(obj, ensure_ascii=False) + "\n").encode("utf-8")
                        )
                        self.wfile.flush()

                    def content_line(text: str) -> None:
                        send_line(
                            {
                                "model": model,
                                "message": {"role": "assistant", "content": text},
                                "done": False,
                            }
                        )

                    if mode == "error_chunk":
                        send_line({"error": "fixture chat error"})
                        return
                    if mode == "disconnect":
                        content_line("断流前")
                        try:
                            self.connection.close()
                        except OSError:
                            pass
                        return
                    if mode == "no_done":
                        for chunk in chunks:
                            content_line(chunk)
                            if delay:
                                time.sleep(delay)
                        return
                    if mode == "empty":
                        send_line(
                            {
                                "model": model,
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "done_reason": "stop",
                            }
                        )
                        return
                    if mode == "length":
                        content_line("部分回复")
                        send_line(
                            {
                                "model": model,
                                "message": {"role": "assistant", "content": ""},
                                "done": True,
                                "done_reason": "length",
                            }
                        )
                        return
                    for chunk in chunks:
                        content_line(chunk)
                        if delay:
                            time.sleep(delay)
                    send_line(
                        {
                            "model": model,
                            "message": {"role": "assistant", "content": ""},
                            "done": True,
                            "done_reason": "stop",
                            "eval_count": 10,
                        }
                    )
                    return
                self._json(404, {"error": "not found"})

        return Handler

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def parse_sse(text: str) -> list[dict]:
    events: list[dict] = []
    current: dict = {}
    for raw_line in text.splitlines():
        line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if line == "":
            if current.get("event") and current.get("data") is not None:
                try:
                    payload = json.loads(current["data"])
                except json.JSONDecodeError:
                    payload = current["data"]
                events.append({"event": current["event"], "data": payload})
            current = {}
            continue
        if line.startswith(":"):
            continue
        if line.startswith("id:"):
            current["id"] = line[3:].strip()
        elif line.startswith("event:"):
            current["event"] = line[6:].strip()
        elif line.startswith("data:"):
            value = line[5:]
            if value.startswith(" "):
                value = value[1:]
            current["data"] = value if current.get("data") is None else current["data"] + "\n" + value
    return events


def wait_for(predicate, timeout: float = 5.0, interval: float = 0.02) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(interval)
    return predicate()


@dataclasses.dataclass
class HttpResult:
    status: int
    text: str
    events: list[dict]
    payload: dict | None


class TestEnv:
    def __init__(self, root: Path, fake: FakeOllama, config, runtime, server, budgeter):
        self.root = root
        self.fake = fake
        self.config = config
        self.runtime = runtime
        self.server = server
        self.budgeter = budgeter
        host, port = server.server_address
        self.host = host
        self.port = port
        self.url = f"http://{host}:{port}"
        self._thread = None

    def start(self) -> "TestEnv":
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        if self._thread:
            self._thread.join(timeout=5)
        self.fake.stop()

    def get_status(self) -> dict:
        with urlopen(self.url + "/api/status", timeout=5) as response:
            return json.loads(response.read().decode("utf-8"))

    def post(self, body: dict, timeout: float = 15.0) -> HttpResult:
        request = Request(
            self.url + "/api/chat",
            data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=timeout) as response:
                text = response.read().decode("utf-8")
                return HttpResult(response.status, text, parse_sse(text), None)
        except HTTPError as error:
            text = error.read().decode("utf-8")
            try:
                payload = json.loads(text)
            except json.JSONDecodeError:
                payload = None
            return HttpResult(error.code, text, [], payload)

    def log(self, request_id: str) -> dict:
        return json.loads(
            (self.root / "output" / "demo_runs" / f"{request_id}.json").read_text(
                encoding="utf-8"
            )
        )

    def log_path(self, request_id: str) -> Path:
        return self.root / "output" / "demo_runs" / f"{request_id}.json"

    def rewrite_corpus(self, transform) -> None:
        path = self.root / "knowledge_base" / "corpus.json"
        corpus = json.loads(path.read_text(encoding="utf-8"))
        transform(corpus)
        path.write_text(json.dumps(corpus, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def make_env(**overrides):
    fake = FakeOllama()
    temp = tempfile.TemporaryDirectory()
    root = Path(temp.name)
    try:
        (root / "knowledge_base" / "raw").mkdir(parents=True)
        shutil.copy(
            FIXTURES / "raw" / "fixture_chat_01.txt",
            root / "knowledge_base" / "raw" / "fixture_chat_01.txt",
        )
        shutil.copy(FIXTURES / "corpus_min.json", root / "knowledge_base" / "corpus.json")
        (root / "data").mkdir()
        (root / "data" / "finetune.json").write_text(
            json.dumps(
                [
                    {
                        "instruction": "测试 instruction：只输出正文。",
                        "input": "",
                        "output": "测试",
                    }
                ],
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        (root / "web").mkdir()
        (root / "web" / "index.html").write_text(
            "<!doctype html><html><body>fixture</body></html>", encoding="utf-8"
        )
        config = app.load_config(REPO / "app.yaml", root=root)
        options = {
            "ollama_url": fake.url,
            "connect_timeout_s": 1.0,
            "read_timeout_s": 1.0,
            "request_timeout_s": 5.0,
            "min_item_score": -1.0,
        }
        options.update(overrides)
        config = dataclasses.replace(config, **options)
        rag.build_index(
            config.corpus_path,
            config.raw_dir,
            config.index_path,
            fixture_embed,
            {"name": config.embedding_model, "digest": EMBED_DIGEST},
        )
        budgeter = FakeBudgeter()
        runtime = app.Runtime(config, budgeter=budgeter)
        server = app.make_server(runtime, port=0)
        env = TestEnv(root, fake, config, runtime, server, budgeter).start()
        yield env
    finally:
        try:
            if "env" in locals():
                env.stop()
        finally:
            temp.cleanup()


def chat_body(
    request_id: str,
    model: str = "base",
    rag_enabled: bool = True,
    history=None,
    message: str = "测试问题",
) -> dict:
    return {
        "request_id": request_id,
        "model": model,
        "rag_enabled": rag_enabled,
        "history": history or [],
        "message": message,
    }


def free_port() -> int:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port
