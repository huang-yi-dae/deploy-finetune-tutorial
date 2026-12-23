"""本地 Ollama HTTP 接口：模型列表、Embedding 与流式聊天解码。"""
from __future__ import annotations

import http.client
import json
import socket
import time
from dataclasses import dataclass
from typing import Iterator, Sequence
from urllib.parse import urlsplit

LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}


class OllamaError(RuntimeError):
    code = "OLLAMA_ERROR"
    retryable = False

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class OllamaUnavailableError(OllamaError):
    code = "OLLAMA_UNAVAILABLE"


class ModelNotFoundError(OllamaError):
    code = "MODEL_NOT_READY"


class UpstreamTimeoutError(OllamaError):
    code = "UPSTREAM_TIMEOUT"
    retryable = True


class UpstreamDisconnectedError(OllamaError):
    code = "UPSTREAM_DISCONNECTED"
    retryable = True


class UpstreamProtocolError(OllamaError):
    code = "UPSTREAM_DISCONNECTED"


def _classify_http_error(status: int, raw: bytes) -> OllamaError:
    message = f"Ollama 返回 HTTP {status}"
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        payload = None
    if isinstance(payload, dict) and isinstance(payload.get("error"), str):
        message = payload["error"]
    if status == 404 or "not found" in message.lower():
        return ModelNotFoundError(message)
    return OllamaUnavailableError(message)


@dataclass(frozen=True)
class ModelInfo:
    name: str
    digest: str | None
    size: int | None = None
    modified_at: str | None = None


@dataclass(frozen=True)
class ChatChunk:
    content: str
    done: bool
    done_reason: str | None
    raw: dict


class OllamaClient:
    def __init__(
        self,
        base_url: str,
        connect_timeout_s: float = 5.0,
        read_timeout_s: float = 300.0,
        request_timeout_s: float = 900.0,
    ):
        parts = urlsplit(base_url)
        if parts.scheme != "http" or parts.hostname not in LOOPBACK_HOSTS:
            raise ValueError("Ollama 地址必须是本机 http 回环地址")
        if not parts.port:
            raise ValueError("Ollama 地址必须显式包含端口")
        self.host = parts.hostname
        self.port = parts.port
        self.connect_timeout_s = float(connect_timeout_s)
        self.read_timeout_s = float(read_timeout_s)
        self.request_timeout_s = float(request_timeout_s)

    def _open(
        self,
        method: str,
        path: str,
        payload: dict | None,
        deadline: float | None,
        read_timeout: float | None = None,
    ) -> tuple[http.client.HTTPConnection, http.client.HTTPResponse]:
        timeout = self.connect_timeout_s
        conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        try:
            conn.connect()
        except (socket.timeout, TimeoutError) as exc:
            conn.close()
            raise UpstreamTimeoutError("连接 Ollama 超时") from exc
        except OSError as exc:
            conn.close()
            raise OllamaUnavailableError(f"无法连接 Ollama：{exc}") from exc
        try:
            effective_read = read_timeout if read_timeout is not None else self.read_timeout_s
            if deadline is not None:
                remaining = deadline - time.perf_counter()
                if remaining <= 0:
                    raise UpstreamTimeoutError("请求超过总时限")
                effective_read = min(effective_read, remaining)
            conn.sock.settimeout(effective_read)
            headers = {"Accept": "application/json"}
            body = None
            if payload is not None:
                body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                headers["Content-Type"] = "application/json"
            conn.request(method, path, body=body, headers=headers)
            response = conn.getresponse()
            return conn, response
        except UpstreamTimeoutError:
            conn.close()
            raise
        except (socket.timeout, TimeoutError) as exc:
            conn.close()
            raise UpstreamTimeoutError("等待 Ollama 响应超时") from exc
        except (ConnectionError, http.client.HTTPException, OSError) as exc:
            conn.close()
            raise UpstreamDisconnectedError(f"与 Ollama 的连接中断：{exc}") from exc

    def _read_json_response(
        self, conn: http.client.HTTPConnection, response: http.client.HTTPResponse
    ) -> dict:
        try:
            raw = response.read()
        except (socket.timeout, TimeoutError) as exc:
            raise UpstreamTimeoutError("读取 Ollama 响应超时") from exc
        except (ConnectionError, http.client.HTTPException, OSError) as exc:
            raise UpstreamDisconnectedError(f"读取 Ollama 响应中断：{exc}") from exc
        finally:
            conn.close()
        if response.status >= 400:
            raise _classify_http_error(response.status, raw)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise UpstreamProtocolError("Ollama 返回了非 JSON 响应") from exc
        if not isinstance(payload, dict):
            raise UpstreamProtocolError("Ollama 返回的 JSON 顶层不是对象")
        if isinstance(payload.get("error"), str):
            message = payload["error"]
            if "not found" in message.lower():
                raise ModelNotFoundError(message)
            raise OllamaError(message)
        return payload

    def list_models(self, timeout_s: float | None = None) -> list[ModelInfo]:
        deadline = time.perf_counter() + (timeout_s or self.connect_timeout_s * 2)
        conn, response = self._open(
            "GET", "/api/tags", None, deadline, read_timeout=timeout_s
        )
        payload = self._read_json_response(conn, response)
        models = payload.get("models")
        if not isinstance(models, list):
            raise UpstreamProtocolError("Ollama tags 响应缺少 models 数组")
        result: list[ModelInfo] = []
        for entry in models:
            if not isinstance(entry, dict) or not isinstance(entry.get("name"), str):
                continue
            digest = entry.get("digest")
            result.append(
                ModelInfo(
                    name=entry["name"],
                    digest=digest if isinstance(digest, str) else None,
                    size=entry.get("size") if isinstance(entry.get("size"), int) else None,
                    modified_at=entry.get("modified_at")
                    if isinstance(entry.get("modified_at"), str)
                    else None,
                )
            )
        return result

    def embed(
        self,
        model: str,
        texts: Sequence[str],
        truncate: bool = False,
        keep_alive: int | str | None = None,
        deadline: float | None = None,
    ) -> list[list[float]]:
        payload: dict = {
            "model": model,
            "input": list(texts),
            "truncate": bool(truncate),
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        conn, response = self._open(
            "POST", "/api/embed", payload, deadline, read_timeout=self.read_timeout_s
        )
        data = self._read_json_response(conn, response)
        embeddings = data.get("embeddings")
        if not isinstance(embeddings, list):
            raise UpstreamProtocolError("Ollama embed 响应缺少 embeddings 数组")
        result: list[list[float]] = []
        for vector in embeddings:
            if not isinstance(vector, list):
                raise UpstreamProtocolError("Ollama embed 返回的向量不是数组")
            result.append(vector)
        return result

    def preload(
        self,
        model: str,
        keep_alive: int | str | None = None,
        deadline: float | None = None,
    ) -> None:
        """让 Ollama 把模型加载进内存但不生成内容（空 prompt）。

        实测冷加载一次约 3.3 秒，返回 done_reason="load"、response 为空。
        用于启动预热：否则服务启动后第一条消息要多等 3—7 秒。
        """
        payload: dict = {"model": model, "prompt": "", "stream": False}
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        conn, response = self._open(
            "POST", "/api/generate", payload, deadline, read_timeout=self.read_timeout_s
        )
        self._read_json_response(conn, response)

    def chat_stream(
        self,
        model: str,
        messages: list[dict],
        options: dict,
        think: bool = False,
        keep_alive: int | str | None = None,
        deadline: float | None = None,
    ) -> Iterator[ChatChunk]:
        payload = {
            "model": model,
            "messages": messages,
            "stream": True,
            "think": bool(think),
            "options": dict(options),
        }
        if keep_alive is not None:
            payload["keep_alive"] = keep_alive
        conn, response = self._open(
            "POST", "/api/chat", payload, deadline, read_timeout=self.read_timeout_s
        )
        try:
            if response.status >= 400:
                try:
                    raw = response.read()
                except (socket.timeout, TimeoutError) as exc:
                    raise UpstreamTimeoutError("读取 Ollama 错误响应超时") from exc
                except (ConnectionError, http.client.HTTPException, OSError) as exc:
                    raise UpstreamDisconnectedError("读取 Ollama 错误响应中断") from exc
                raise _classify_http_error(response.status, raw)
            while True:
                if deadline is not None:
                    remaining = deadline - time.perf_counter()
                    if remaining <= 0:
                        raise UpstreamTimeoutError("请求超过总时限")
                    if conn.sock is not None:
                        conn.sock.settimeout(min(self.read_timeout_s, remaining))
                try:
                    raw_line = response.readline()
                except (socket.timeout, TimeoutError) as exc:
                    raise UpstreamTimeoutError("等待聊天流数据超时") from exc
                except (ConnectionError, http.client.HTTPException, OSError) as exc:
                    raise UpstreamDisconnectedError(f"聊天流连接中断：{exc}") from exc
                if not raw_line:
                    break
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise UpstreamProtocolError("聊天流中出现无法解析的行") from exc
                if not isinstance(data, dict):
                    raise UpstreamProtocolError("聊天流 JSON 不是对象")
                if isinstance(data.get("error"), str):
                    message = data["error"]
                    if "not found" in message.lower():
                        raise ModelNotFoundError(message)
                    raise OllamaError(message)
                message = data.get("message")
                content = ""
                if isinstance(message, dict) and isinstance(message.get("content"), str):
                    content = message["content"]
                done = data.get("done") is True
                done_reason = data.get("done_reason")
                yield ChatChunk(
                    content=content,
                    done=done,
                    done_reason=done_reason if isinstance(done_reason, str) else None,
                    raw=data,
                )
                if done:
                    break
        finally:
            try:
                response.close()
            finally:
                conn.close()
