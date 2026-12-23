"""本地聊天与两层检索的 HTTP 入口。

只提供 GET /、GET /api/status、GET /web 静态资源、POST /api/chat。
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import queue
import re
import select
import socket
import sys
import tempfile
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

import rag
from ollama_client import (
    ChatChunk,
    ModelNotFoundError,
    OllamaClient,
    OllamaError,
    OllamaUnavailableError,
    UpstreamDisconnectedError,
    UpstreamProtocolError,
    UpstreamTimeoutError,
)

ROOT = Path(__file__).resolve().parent
# 应用版本：唯一来源就是这一行（x.y.z）。改动时同步 README 的“当前版本”行，
# tests/test_app.py 的 VersionTests 会比对两者，避免文档与实际漂移。
APP_VERSION = "0.33.7"
MAX_BODY_BYTES = 128 * 1024
MAX_MESSAGE_CODEPOINTS = 1000
MAX_HISTORY_ITEMS = 40
MAX_HISTORY_CODEPOINTS = 2000
HEARTBEAT_SECONDS = 15
# 闲置后模型被 Ollama 卸载会让下一条回复多付重新加载的代价（实测 generation 6.6s vs 0.25s），
# 因此聊天与查询 Embedding 都显式保活；数值只影响本机常驻时间，不改变生成参数。
OLLAMA_KEEP_ALIVE = "30m"
SPLIT_MARKER = "<切分>"
CLOSING_SPLIT_MARKER = "</切分>"
MAX_REPLY_SEGMENTS = 3
SENTENCE_SPLIT = re.compile(r"(?<=[。！？])|(?<=…)(?!…)|\n+")
LOOPBACK_HOSTS = {"127.0.0.1", "localhost", "::1"}
STATIC_CONTENT_TYPES = {
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
    ".png": "image/png",
    ".ico": "image/x-icon",
    ".webmanifest": "application/manifest+json; charset=utf-8",
}
EXPERIMENT_MODEL_ALIASES = ("v31", "retrieval", "multiturn")
EXPERIMENT_MODEL_LABELS = {
    "v31": "实验版 · v3.1 纯风格",
    "retrieval": "实验版 · 检索 epoch",
    "multiturn": "实验版 · 多轮 epoch",
}
EXPERIMENT_MODEL_SHORT_LABELS = {
    "v31": "实验 v3.1",
    "retrieval": "实验 检索",
    "multiturn": "实验 多轮",
}


# ---------------------------------------------------------------- 配置


@dataclass(frozen=True)
class AppConfig:
    root: Path
    host: str
    port: int
    ollama_url: str
    connect_timeout_s: float
    read_timeout_s: float
    request_timeout_s: float
    base_model: str | None
    lora_model: str | None
    experiment_models: dict[str, str]
    embedding_model: str | None
    topic_k: int
    item_k: int
    min_item_score: float
    context_max_chars: int
    think: bool
    temperature: float
    top_p: float
    top_k: int
    seed: int
    num_ctx: int
    num_predict: int
    prompt_max_tokens: int
    stage_min_ms: int

    @property
    def raw_dir(self) -> Path:
        return self.root / "knowledge_base" / "raw"

    @property
    def corpus_path(self) -> Path:
        return self.root / "knowledge_base" / "corpus.json"

    @property
    def index_path(self) -> Path:
        return self.root / "knowledge_base" / "index.json"

    @property
    def log_dir(self) -> Path:
        return self.root / "output" / "demo_runs"

    @property
    def web_root(self) -> Path:
        return self.root / "web"

    @property
    def web_path(self) -> Path:
        return self.web_root / "index.html"

    @property
    def finetune_path(self) -> Path:
        return self.root / "data" / "finetune.json"

    @property
    def lock_path(self) -> Path:
        return self.root / "knowledge_base" / ".serve.lock"

    @property
    def model_dir(self) -> Path:
        return self.root / "models" / "Qwen3-0.6B"

    def generation_options(self) -> dict:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
            "seed": self.seed,
            "num_ctx": self.num_ctx,
            "num_predict": self.num_predict,
        }

    def generation_status(self) -> dict:
        return {
            "think": self.think,
            **self.generation_options(),
            "prompt_max_tokens": self.prompt_max_tokens,
        }

    def model_aliases(self) -> tuple[str, ...]:
        aliases = ["base", "lora"]
        aliases.extend(alias for alias in EXPERIMENT_MODEL_ALIASES if alias in self.experiment_models)
        return tuple(aliases)

    def model_name_for(self, alias: str) -> str | None:
        if alias == "base":
            return self.base_model
        if alias == "lora":
            return self.lora_model
        return self.experiment_models.get(alias)

    def model_label(self, alias: str) -> str:
        if alias == "base":
            return "原始模型"
        if alias == "lora":
            return "LoRA · 旧 130 步"
        return EXPERIMENT_MODEL_LABELS.get(alias, alias)

    def model_short_label(self, alias: str) -> str:
        if alias == "base":
            return "原始模型"
        if alias == "lora":
            return "LoRA 旧版"
        return EXPERIMENT_MODEL_SHORT_LABELS.get(alias, alias)

    def model_is_experimental(self, alias: str) -> bool:
        return alias in self.experiment_models


def _require_mapping(value: object, name: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"app.yaml 的 {name} 必须是映射")
    return value


def _number(section: dict, key: str, where: str, *, integer: bool = False) -> float | int:
    value = section.get(key)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{where}.{key} 必须是数字")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"{where}.{key} 必须是有限数字")
    if integer:
        if not isinstance(value, int):
            raise ValueError(f"{where}.{key} 必须是整数")
        return value
    return float(value)


def load_config(path: Path | None = None, root: Path | None = None) -> AppConfig:
    root = Path(root) if root is not None else ROOT
    path = Path(path) if path is not None else root / "app.yaml"
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("缺少 PyYAML，无法读取 app.yaml") from exc
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"缺少配置文件：{path}") from exc
    if not isinstance(data, dict):
        raise ValueError("app.yaml 顶层必须是映射")
    server = _require_mapping(data.get("server"), "server")
    ollama = _require_mapping(data.get("ollama"), "ollama")
    ollama_url = str(ollama.get("url") or "")
    try:
        ollama_parts = urlsplit(ollama_url)
        ollama_port = ollama_parts.port
    except ValueError as exc:
        raise ValueError("ollama.url 必须是带有效端口的本机 HTTP 回环地址") from exc
    if (
        ollama_parts.scheme != "http"
        or ollama_parts.hostname not in LOOPBACK_HOSTS
        or ollama_port is None
        or ollama_parts.path not in {"", "/"}
        or ollama_parts.query
        or ollama_parts.fragment
        or ollama_parts.username is not None
        or ollama_parts.password is not None
    ):
        raise ValueError("ollama.url 必须是带有效端口的本机 HTTP 回环地址，且不能含路径、查询、片段或凭据")
    models = _require_mapping(data.get("models"), "models")
    retrieval = _require_mapping(data.get("retrieval"), "retrieval")
    generation = _require_mapping(data.get("generation"), "generation")
    presentation = _require_mapping(data.get("presentation"), "presentation")

    host = server.get("host")
    if host not in LOOPBACK_HOSTS:
        raise ValueError("server.host 只允许本机回环地址")
    port = _number(server, "port", "server", integer=True)
    if not 1 <= port <= 65535:
        raise ValueError("server.port 必须在 1—65535")
    if generation.get("think") is not False:
        raise ValueError("generation.think 固定为 false")
    topic_k = _number(retrieval, "topic_k", "retrieval", integer=True)
    item_k = _number(retrieval, "item_k", "retrieval", integer=True)
    if topic_k != 2 or item_k != 3:
        raise ValueError("首版 retrieval.topic_k/item_k 固定为 2/3")

    def model_name(key: str) -> str | None:
        value = models.get(key)
        if value is None:
            return None
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"models.{key} 必须是非空字符串或 null")
        return value

    base_model = model_name("base")
    if base_model is None:
        raise ValueError("models.base 必须配置")
    raw_experiments = models.get("experiments", {})
    if raw_experiments is None:
        raw_experiments = {}
    if not isinstance(raw_experiments, dict):
        raise ValueError("models.experiments 必须是映射")
    experiment_models: dict[str, str] = {}
    for alias, value in raw_experiments.items():
        if alias not in EXPERIMENT_MODEL_ALIASES:
            raise ValueError(f"models.experiments.{alias} 不是支持的模型别名")
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"models.experiments.{alias} 必须是非空字符串")
        experiment_models[alias] = value
    min_item_score = float(_number(retrieval, "min_item_score", "retrieval"))
    if not -1.0 <= min_item_score <= 1.0:
        raise ValueError("retrieval.min_item_score 必须在 [-1, 1]")
    context_max_chars = _number(retrieval, "context_max_chars", "retrieval", integer=True)
    prompt_max_tokens = _number(generation, "prompt_max_tokens", "generation", integer=True)
    stage_min_ms = _number(presentation, "stage_min_ms", "presentation", integer=True)
    if context_max_chars <= 0 or prompt_max_tokens <= 0 or stage_min_ms < 0:
        raise ValueError("检索预算、token 预算与展示时长必须为非负数")
    connect_timeout_s = float(_number(ollama, "connect_timeout_s", "ollama"))
    read_timeout_s = float(_number(ollama, "read_timeout_s", "ollama"))
    request_timeout_s = float(_number(ollama, "request_timeout_s", "ollama"))
    if connect_timeout_s <= 0 or read_timeout_s <= 0 or request_timeout_s <= 0:
        raise ValueError("ollama.connect_timeout_s/read_timeout_s/request_timeout_s 必须是正数")

    return AppConfig(
        root=root,
        host=host,
        port=port,
        ollama_url=ollama_url,
        connect_timeout_s=connect_timeout_s,
        read_timeout_s=read_timeout_s,
        request_timeout_s=request_timeout_s,
        base_model=base_model,
        lora_model=model_name("lora"),
        experiment_models=experiment_models,
        embedding_model=model_name("embedding"),
        topic_k=topic_k,
        item_k=item_k,
        min_item_score=min_item_score,
        context_max_chars=context_max_chars,
        think=False,
        temperature=float(_number(generation, "temperature", "generation")),
        top_p=float(_number(generation, "top_p", "generation")),
        top_k=_number(generation, "top_k", "generation", integer=True),
        seed=_number(generation, "seed", "generation", integer=True),
        num_ctx=_number(generation, "num_ctx", "generation", integer=True),
        num_predict=_number(generation, "num_predict", "generation", integer=True),
        prompt_max_tokens=prompt_max_tokens,
        stage_min_ms=stage_min_ms,
    )


# ---------------------------------------------------------------- 提示词与切分


def load_instruction(path: Path) -> str:
    try:
        rows = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError as exc:
        raise ValueError(f"微调数据不存在：{path}") from exc
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取微调数据：{exc}") from exc
    if not isinstance(rows, list) or not rows:
        raise ValueError("微调数据必须是非空数组")
    instructions: set[str] = set()
    for index, row in enumerate(rows):
        if not isinstance(row, dict) or not isinstance(row.get("instruction"), str):
            raise ValueError(f"微调样本 {index} 缺少 instruction")
        if not row["instruction"].strip():
            raise ValueError(f"微调样本 {index} 的 instruction 为空")
        instructions.add(row["instruction"])
    if len(instructions) != 1:
        raise ValueError("微调数据的 instruction 不一致")
    return instructions.pop()


class TokenBudgeter:
    """只加载 tokenizer，不加载模型权重，按非思考聊天模板计数。"""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self._tokenizer = None
        self._lock = threading.Lock()

    def _get(self):
        if self._tokenizer is not None:
            return self._tokenizer
        with self._lock:
            if self._tokenizer is None:
                try:
                    from transformers import AutoTokenizer
                except ImportError as exc:
                    raise RuntimeError("transformers 不可用，无法检查 token 预算") from exc
                tokenizer = AutoTokenizer.from_pretrained(
                    str(self.model_dir), trust_remote_code=False
                )
                if not callable(getattr(tokenizer, "apply_chat_template", None)):
                    raise RuntimeError("tokenizer 缺少聊天模板")
                self._tokenizer = tokenizer
        return self._tokenizer

    def warm_up(self) -> None:
        self._get()

    def count_messages(self, messages: list[dict]) -> int:
        tokenizer = self._get()
        try:
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError as exc:
            raise RuntimeError("tokenizer 不支持非思考聊天模板") from exc
        if not isinstance(rendered, str):
            raise RuntimeError("聊天模板没有返回文本")
        encoded = tokenizer(rendered, add_special_tokens=False)
        ids = encoded.get("input_ids")
        if not isinstance(ids, list):
            raise RuntimeError("tokenizer 未返回 input_ids")
        return len(ids)


class InputTooLongError(ValueError):
    pass


def build_query(history: list[dict], message: str) -> str:
    parts: list[str] = []
    if history:
        recent = history[-2:]
        lines = [f"{entry['role']}: {entry['content'][:200]}" for entry in recent]
        parts.append("最近对话：\n" + "\n".join(lines))
    parts.append("当前提问：\n" + message)
    return "\n".join(parts)


def _compose_background(history: list[dict], message: str, memory_context: str) -> str:
    parts: list[str] = []
    if memory_context:
        parts.append(memory_context)
    for entry in history:
        parts.append(f"{entry['role']}: {entry['content']}")
    parts.append(f"user: {message}")
    return "\n".join(parts)


@dataclass
class PromptSnapshot:
    background: str
    messages: list[dict]
    used_history: list[dict]
    removed_turns: int
    token_count: int

    def as_log(self, instruction: str, prompt_max_tokens: int) -> dict:
        return {
            "instruction": instruction,
            "background": self.background,
            "messages": self.messages,
            "used_history": self.used_history,
            "removed_turns": self.removed_turns,
            "token_count": self.token_count,
            "prompt_max_tokens": prompt_max_tokens,
        }


def build_prompt(
    instruction: str,
    history: list[dict],
    message: str,
    memory_context: str,
    count_messages,
    max_tokens: int,
) -> PromptSnapshot:
    used = [dict(entry) for entry in history]
    removed_turns = 0
    while True:
        background = _compose_background(used, message, memory_context)
        messages = [{"role": "user", "content": instruction + "\n" + background}]
        token_count = int(count_messages(messages))
        if token_count <= max_tokens:
            return PromptSnapshot(
                background=background,
                messages=messages,
                used_history=used,
                removed_turns=removed_turns,
                token_count=token_count,
            )
        if len(used) >= 2:
            used = used[2:]
            removed_turns += 1
            continue
        raise InputTooLongError(
            f"输入 {token_count} tokens 超过上限 {max_tokens}，且无法再移除完整回合"
        )


def split_reply(text: str) -> list[str]:
    cleaned = text.replace(CLOSING_SPLIT_MARKER, "")
    if SPLIT_MARKER in cleaned:
        parts = cleaned.split(SPLIT_MARKER)
    else:
        parts = SENTENCE_SPLIT.split(cleaned)
    segments = [segment.strip() for segment in parts if segment.strip()]
    if len(segments) > MAX_REPLY_SEGMENTS:
        segments = segments[: MAX_REPLY_SEGMENTS - 1] + [
            "".join(segments[MAX_REPLY_SEGMENTS - 1 :])
        ]
    return segments


# ---------------------------------------------------------------- 请求校验


@dataclass
class ChatRequest:
    request_id: str
    model: str
    rag_enabled: bool
    history: list[dict]
    message: str


@dataclass
class ApiError:
    status: int
    code: str
    message: str
    retryable: bool = False


def parse_uuid(value: object) -> str | None:
    if not isinstance(value, str):
        return None
    try:
        return str(uuid.UUID(value))
    except (ValueError, AttributeError, TypeError):
        return None


def _contains_surrogate(text: str) -> bool:
    return any(0xD800 <= ord(char) <= 0xDFFF for char in text)


def validate_chat_payload(
    payload: object, allowed_models: set[str] | tuple[str, ...] | None = None
) -> tuple[ChatRequest | None, ApiError | None, str | None]:
    request_id_hint = None
    if isinstance(payload, dict):
        request_id_hint = parse_uuid(payload.get("request_id"))
    if not isinstance(payload, dict):
        return None, ApiError(400, "INVALID_REQUEST", "请求体必须是 JSON 对象"), None
    required = {"request_id", "model", "rag_enabled", "history", "message"}
    unknown = set(payload) - required
    missing = required - set(payload)
    if unknown:
        if any(_contains_surrogate(key) for key in unknown):
            return None, ApiError(
                400, "INVALID_REQUEST", "未知字段名包含非法 Unicode 代理项"
            ), request_id_hint
        return None, ApiError(
            400, "INVALID_REQUEST", f"未知字段：{', '.join(sorted(unknown))}"
        ), request_id_hint
    if missing:
        return None, ApiError(
            400, "INVALID_REQUEST", f"缺少字段：{', '.join(sorted(missing))}"
        ), request_id_hint
    request_id = parse_uuid(payload.get("request_id"))
    if request_id is None:
        return None, ApiError(400, "INVALID_REQUEST", "request_id 必须是合法 UUID"), None
    model = payload.get("model")
    allowed = set(allowed_models) if allowed_models is not None else {"base", "lora"}
    if not isinstance(model, str) or model not in allowed:
        return None, ApiError(
            400, "INVALID_REQUEST", f"model 只允许 {', '.join(sorted(allowed))}"
        ), request_id
    rag_enabled = payload.get("rag_enabled")
    if not isinstance(rag_enabled, bool):
        return None, ApiError(400, "INVALID_REQUEST", "rag_enabled 必须是布尔值"), request_id
    message = payload.get("message")
    if not isinstance(message, str):
        return None, ApiError(400, "INVALID_REQUEST", "message 必须是字符串"), request_id
    message = message.strip()
    if not message:
        return None, ApiError(400, "INVALID_REQUEST", "message 不能为空"), request_id
    if _contains_surrogate(message):
        return None, ApiError(
            400, "INVALID_REQUEST", "message 包含非法 Unicode 代理项"
        ), request_id
    if len(message) > MAX_MESSAGE_CODEPOINTS:
        return None, ApiError(
            400,
            "INPUT_TOO_LONG",
            f"message 超过 {MAX_MESSAGE_CODEPOINTS} 个码点",
        ), request_id
    history = payload.get("history")
    if not isinstance(history, list):
        return None, ApiError(400, "INVALID_REQUEST", "history 必须是数组"), request_id
    if len(history) > MAX_HISTORY_ITEMS or len(history) % 2 != 0:
        return None, ApiError(
            400,
            "INVALID_REQUEST",
            f"history 必须是最多 {MAX_HISTORY_ITEMS} 条的 user/assistant 成对回合",
        ), request_id
    clean_history: list[dict] = []
    for index, entry in enumerate(history):
        if not isinstance(entry, dict) or set(entry) != {"role", "content"}:
            return None, ApiError(
                400, "INVALID_REQUEST", f"history[{index}] 只能含 role 与 content"
            ), request_id
        expected_role = "user" if index % 2 == 0 else "assistant"
        if entry.get("role") != expected_role:
            return None, ApiError(
                400,
                "INVALID_REQUEST",
                f"history[{index}] 角色必须为 {expected_role}",
            ), request_id
        content = entry.get("content")
        if not isinstance(content, str) or not content.strip():
            return None, ApiError(
                400, "INVALID_REQUEST", f"history[{index}].content 不能为空"
            ), request_id
        if _contains_surrogate(content):
            return None, ApiError(
                400,
                "INVALID_REQUEST",
                f"history[{index}].content 包含非法 Unicode 代理项",
            ), request_id
        if len(content) > MAX_HISTORY_CODEPOINTS:
            return None, ApiError(
                400, "INVALID_REQUEST", f"history[{index}].content 过长"
            ), request_id
        clean_history.append({"role": expected_role, "content": content})
    return ChatRequest(
        request_id=request_id,
        model=model,
        rag_enabled=rag_enabled,
        history=clean_history,
        message=message,
    ), None, request_id


# ---------------------------------------------------------------- 并发准入


class Admission:
    def __init__(self, recent_limit: int = 100):
        self._lock = threading.Lock()
        self._active_id: str | None = None
        self._recent: list[str] = []
        self._recent_set: set[str] = set()
        self._limit = recent_limit

    def reserve(self, request_id: str) -> str | None:
        with self._lock:
            if request_id in self._recent_set:
                return "DUPLICATE_REQUEST"
            if self._active_id is not None:
                return "CHAT_BUSY"
            self._active_id = request_id
            return None

    def accept(self, request_id: str) -> None:
        with self._lock:
            if request_id in self._recent_set:
                return
            self._recent.append(request_id)
            self._recent_set.add(request_id)
            while len(self._recent) > self._limit:
                dropped = self._recent.pop(0)
                self._recent_set.discard(dropped)

    def busy(self) -> bool:
        """有请求正在受理或处理中：此时不该做预热，否则会和它抢 Ollama。"""
        with self._lock:
            return self._active_id is not None

    def drop(self, request_id: str) -> None:
        with self._lock:
            if self._active_id == request_id:
                self._active_id = None

    def release(self, request_id: str) -> None:
        with self._lock:
            if self._active_id == request_id:
                self._active_id = None


# ---------------------------------------------------------------- 事件与运行


class EventEmitter:
    def __init__(self, request_id: str, started_at: float | None = None):
        self.request_id = request_id
        # 用"受理时刻"而不是建对象时刻：否则冻结阶段的准备时间在 elapsed_ms 里凭空消失。
        self.started_at = time.perf_counter() if started_at is None else started_at
        self.seq = 0
        self.queue: queue.Queue = queue.Queue()

    def emit(self, event: str, payload: dict, elapsed_ms: int | None = None) -> None:
        self.seq += 1
        # 终态事件允许指定 elapsed_ms：total_ms 是在落盘之前量的，而默认的
        # elapsed 会落在落盘之后，同一轮就会报出两个不同的总耗时（实测 0 vs 15ms）。
        if elapsed_ms is None:
            elapsed_ms = int((time.perf_counter() - self.started_at) * 1000)
        self.queue.put(
            {
                "request_id": self.request_id,
                "seq": self.seq,
                "event": event,
                "elapsed_ms": elapsed_ms,
                "payload": payload,
            }
        )

    def close(self) -> None:
        self.queue.put(None)


class RunFailure(Exception):
    def __init__(self, code: str, stage: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.stage = stage
        self.message = message
        self.retryable = retryable


class ClientDisconnected(Exception):
    pass


@dataclass
class FrozenRequest:
    model_alias: str
    model_name: str
    model_digest: str | None
    rag_enabled: bool
    embedding_name: str | None
    embedding_digest: str | None
    index: rag.LoadedIndex | None
    index_version: str | None
    instruction: str
    budgeter: object


@dataclass
class ParsedBody:
    request: ChatRequest


class Runtime:
    def __init__(
        self,
        config: AppConfig,
        client: OllamaClient | None = None,
        budgeter: object | None = None,
    ):
        self.config = config
        self.client = client or OllamaClient(
            config.ollama_url,
            connect_timeout_s=config.connect_timeout_s,
            read_timeout_s=config.read_timeout_s,
            request_timeout_s=config.request_timeout_s,
        )
        self.admission = Admission()
        self._injected_budgeter = budgeter
        self._budgeter = None
        self._budgeter_error: str | None = None
        self._instruction: str | None = None
        self._index_cache: tuple[tuple, rag.LoadedIndex] | None = None
        self._index_lock = threading.Lock()
        # 预热状态：idle（没预热过）/ loading / ready / failed。
        # 只有 loading 才需要告诉用户"本地模型还在加载"，其余都按可用处理。
        self.warm_state = "idle"
        self._lock = threading.Lock()

    def _raw_fingerprint(self) -> tuple:
        """raw/ 下各来源文件的身份 (文件名, mtime_ns, size)，只列顶层普通文件。

        validate_corpus 只接受 raw/ 顶层的直接子文件，所以这里不递归；
        目录不可读时返回空元组，真正的错误由 rag.load_index 报出。
        """
        try:
            entries = sorted(os.scandir(self.config.raw_dir), key=lambda entry: entry.name)
        except OSError:
            return ()
        fingerprint = []
        for entry in entries:
            try:
                if not entry.is_file():
                    continue
                info = entry.stat(follow_symlinks=False)
            except OSError:
                continue
            fingerprint.append((entry.name, info.st_mtime_ns, info.st_size))
        return tuple(fingerprint)

    def load_index(self, model_info: dict) -> rag.LoadedIndex:
        """按文件身份缓存索引：index/corpus/raw 的 mtime+size 或 embedding digest 变了才重读。

        每次请求重读 825KB 索引并逐条归一化校验实测约需 130ms（命中缓存后约 0.5ms）；
        文件是原子替换的，所以 (mtime, size) 变化足以判定需要重载。
        raw/ 下的来源文件参与存在性与行数校验，所以同样进缓存键。
        """
        try:
            index_stat = self.config.index_path.stat()
            corpus_stat = self.config.corpus_path.stat()
        except OSError:
            # 文件不在时不做缓存，交给 rag.load_index 给出明确错误。
            return rag.load_index(
                self.config.corpus_path,
                self.config.raw_dir,
                self.config.index_path,
                model_info=model_info,
            )
        key = (
            index_stat.st_mtime_ns,
            index_stat.st_size,
            corpus_stat.st_mtime_ns,
            corpus_stat.st_size,
            self._raw_fingerprint(),
            model_info.get("name"),
            model_info.get("digest"),
        )
        # 用独立的锁：tokenizer 预热会在 self._lock 里停留数秒，
        # 若共用这把锁，/api/status 会跟着卡住（实测 8.0s）。
        with self._index_lock:
            cached = self._index_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        loaded = rag.load_index(
            self.config.corpus_path,
            self.config.raw_dir,
            self.config.index_path,
            model_info=model_info,
        )
        with self._index_lock:
            self._index_cache = (key, loaded)
        return loaded

    def get_instruction(self) -> str:
        with self._lock:
            if self._instruction is not None:
                return self._instruction
            # 失败不锁存：这个文件只有十几 KB、重读不到 1ms，
            # 用户改好微调数据后无需重启服务就能恢复。成功才缓存。
            self._instruction = load_instruction(self.config.finetune_path)
            return self._instruction

    def get_budgeter(self):
        if self._injected_budgeter is not None:
            return self._injected_budgeter
        with self._lock:
            if self._budgeter is not None:
                return self._budgeter
            if self._budgeter_error is not None:
                raise RuntimeError(self._budgeter_error)
            try:
                budgeter = TokenBudgeter(self.config.model_dir)
                budgeter.warm_up()
                self._budgeter = budgeter
            except Exception as exc:  # tokenizer 缺失属于配置错误
                # 失败结果有意锁存：加载要数秒，每个请求都重试一遍只会拖垮服务；
                # 修好 tokenizer 后需要重启服务。
                self._budgeter_error = str(exc)
                raise RuntimeError(self._budgeter_error) from exc
            return self._budgeter

    def _tags(self, timeout_s: float) -> list:
        return self.client.list_models(timeout_s=timeout_s)

    def get_status(self) -> dict:
        tags = []
        ollama_ready = False
        try:
            tags = self._tags(timeout_s=min(5.0, self.config.request_timeout_s))
            ollama_ready = True
        except Exception:
            tags = []
        by_name = {model.name: model for model in tags}

        def describe(name: str | None) -> dict:
            info = by_name.get(name) if name else None
            return {
                "name": name,
                "available": info is not None,
                "digest": info.digest if info is not None else None,
            }

        models_payload: dict[str, dict] = {}
        model_options: list[dict] = []
        for alias in self.config.model_aliases():
            item = describe(self.config.model_name_for(alias))
            models_payload[alias] = item
            model_options.append(
                {
                    "id": alias,
                    "label": self.config.model_label(alias),
                    "short_label": self.config.model_short_label(alias),
                    "name": item["name"],
                    "available": item["available"],
                    "digest": item["digest"],
                    "experimental": self.config.model_is_experimental(alias),
                }
            )
        embedding = describe(self.config.embedding_model)
        models_payload["embedding"] = embedding
        index_payload = {
            "ready": False,
            "reason": None,
            "topic_count": 0,
            "item_count": 0,
            "version": None,
        }
        if not embedding["available"]:
            index_payload["reason"] = "Embedding 模型不可用"
        else:
            try:
                loaded = self.load_index(
                    {"name": embedding["name"], "digest": embedding["digest"]}
                )
                index_payload.update(
                    {
                        "ready": True,
                        "topic_count": len(loaded.topics),
                        "item_count": len(loaded.active_items),
                        "version": loaded.version,
                    }
                )
            except rag.IndexNotReadyError as exc:
                index_payload["reason"] = str(exc)
            except rag.IndexStaleError as exc:
                index_payload["reason"] = f"索引不可用：{exc}"
            except rag.CorpusError as exc:
                index_payload["reason"] = f"人工语料校验失败：{exc}"
            except Exception as exc:
                index_payload["reason"] = f"索引检查失败：{exc}"
        return {
            "version": APP_VERSION,
            "warmup": {
                "state": self.warm_state,
                "ready": self.warm_state != "loading",
            },
            "ollama_ready": ollama_ready,
            "models": models_payload,
            "model_options": model_options,
            "index": index_payload,
            "settings": {
                "topic_k": self.config.topic_k,
                "item_k": self.config.item_k,
                "min_item_score": self.config.min_item_score,
                "context_max_chars": self.config.context_max_chars,
                "stage_min_ms": self.config.stage_min_ms,
            },
            "generation": self.config.generation_status(),
        }

    def freeze(self, request: ChatRequest) -> tuple[FrozenRequest | None, ApiError | None]:
        try:
            tags = self._tags(timeout_s=min(5.0, self.config.request_timeout_s))
        except OllamaError as exc:
            return None, ApiError(503, "OLLAMA_UNAVAILABLE", f"Ollama 不可用：{exc.message}")
        except Exception as exc:
            return None, ApiError(503, "OLLAMA_UNAVAILABLE", f"Ollama 不可用：{exc}")
        by_name = {model.name: model for model in tags}
        model_name = self.config.model_name_for(request.model)
        label = self.config.model_label(request.model)
        if not model_name:
            return None, ApiError(
                503,
                "MODEL_NOT_READY",
                f"{label} 尚未配置；不会回落到其他模型",
            )
        if model_name not in by_name:
            return None, ApiError(
                503, "MODEL_NOT_READY", f"{label} {model_name} 不在 Ollama 中"
            )
        model_info = by_name[model_name]
        embedding_name = None
        embedding_digest = None
        loaded_index = None
        if request.rag_enabled:
            embedding_name = self.config.embedding_model
            if not embedding_name or embedding_name not in by_name:
                return None, ApiError(
                    503,
                    "MODEL_NOT_READY",
                    f"Embedding 模型 {embedding_name or '未配置'} 不可用",
                )
            embedding_digest = by_name[embedding_name].digest
            try:
                loaded_index = self.load_index(
                    {"name": embedding_name, "digest": embedding_digest}
                )
            except rag.IndexNotReadyError as exc:
                return None, ApiError(503, "INDEX_NOT_READY", str(exc))
            except rag.IndexStaleError as exc:
                return None, ApiError(503, "INDEX_STALE", str(exc))
            except rag.CorpusError as exc:
                return None, ApiError(503, "DATA_INVALID", f"人工语料校验失败：{exc}")
        try:
            instruction = self.get_instruction()
        except ValueError as exc:
            return None, ApiError(503, "DATA_INVALID", str(exc))
        try:
            budgeter = self.get_budgeter()
        except RuntimeError as exc:
            return None, ApiError(503, "DATA_INVALID", str(exc))
        return (
            FrozenRequest(
                model_alias=request.model,
                model_name=model_name,
                model_digest=model_info.digest,
                rag_enabled=request.rag_enabled,
                embedding_name=embedding_name,
                embedding_digest=embedding_digest,
                index=loaded_index,
                index_version=loaded_index.version if loaded_index else None,
                instruction=instruction,
                budgeter=budgeter,
            ),
            None,
        )

    def execute(
        self,
        frozen: FrozenRequest,
        request: ChatRequest,
        emitter: EventEmitter,
        cancel: threading.Event,
        started_at: float | None = None,
    ) -> None:
        run = ChatRun(self, frozen, request, emitter, cancel, started_at=started_at)
        try:
            run.run()
        except RunFailure as failure:
            run.fail(failure.code, failure.stage, failure.message, failure.retryable)
        except ClientDisconnected:
            run.disconnect()
        except Exception as exc:
            run.fail("INTERNAL_ERROR", "internal", f"内部错误：{exc}", False)
        finally:
            emitter.close()
            self.admission.release(request.request_id)


def _map_ollama_error(exc: OllamaError, stage: str) -> RunFailure:
    if isinstance(exc, UpstreamTimeoutError):
        return RunFailure("UPSTREAM_TIMEOUT", stage, exc.message, True)
    if isinstance(exc, UpstreamDisconnectedError):
        return RunFailure("UPSTREAM_DISCONNECTED", stage, exc.message, True)
    if isinstance(exc, ModelNotFoundError):
        return RunFailure("MODEL_NOT_READY", stage, exc.message, False)
    if isinstance(exc, OllamaUnavailableError):
        return RunFailure("OLLAMA_UNAVAILABLE", stage, exc.message, False)
    if isinstance(exc, UpstreamProtocolError):
        return RunFailure("UPSTREAM_DISCONNECTED", stage, exc.message, True)
    return RunFailure("UPSTREAM_DISCONNECTED", stage, exc.message, False)


class ChatRun:
    def __init__(
        self,
        runtime: Runtime,
        frozen: FrozenRequest,
        request: ChatRequest,
        emitter: EventEmitter,
        cancel: threading.Event,
        started_at: float | None = None,
    ):
        self.runtime = runtime
        self.config = runtime.config
        self.client = runtime.client
        self.frozen = frozen
        self.request = request
        self.emitter = emitter
        self.cancel = cancel
        now = time.perf_counter()
        # started_at 取受理时刻：total_ms 才是用户感知的真实总耗时（含冻结准备）。
        self.started_at = now if started_at is None else started_at
        self.deadline = now + self.config.request_timeout_s
        # prepare_ms 恒定存在：之前只在 started_at < now 时写入，而 Windows 上
        # time.monotonic() 粒度约 15.6ms，两者常常相等，字段就随机消失（8 次里 3 次）。
        self.timings: dict = {"prepare_ms": max(0, int((now - self.started_at) * 1000))}
        self.query_text: str | None = None
        self.query_embedding_text: str | None = None
        self.topics: list[rag.TopicScore] = []
        self.items: list[rag.ItemScore] = []
        self.selection: rag.Selection | None = None
        self.prompt: PromptSnapshot | None = None
        self.retrieval_ms: int | None = None
        self.raw_answer = ""
        self.segments: list[str] = []
        self.error: dict | None = None
        self.terminal = "running"

    # -- helpers -------------------------------------------------
    def emit(self, event: str, payload: dict, elapsed_ms: int | None = None) -> None:
        if self.cancel.is_set():
            raise ClientDisconnected()
        self.emitter.emit(event, payload, elapsed_ms=elapsed_ms)

    def check_cancel(self) -> None:
        if self.cancel.is_set():
            raise ClientDisconnected()

    def check_deadline(self, stage: str) -> None:
        if time.perf_counter() > self.deadline:
            raise RunFailure("UPSTREAM_TIMEOUT", stage, "请求超过总时限", True)

    # -- workflow ------------------------------------------------
    def run(self) -> None:
        self.check_cancel()
        self.emit(
            "request.started",
            {
                "model": self.frozen.model_alias,
                "model_name": self.frozen.model_name,
                "model_digest": self.frozen.model_digest,
                "rag_enabled": self.frozen.rag_enabled,
                "index_version": self.frozen.index_version,
            },
        )
        if self.frozen.rag_enabled:
            self.run_retrieval()
        else:
            self.emit("retrieval.skipped", {"reason": "rag_disabled"})
        self.check_cancel()
        self.check_deadline("prompt")
        self.build_prompt()
        if self.frozen.rag_enabled:
            self.emit_memory_selected()
        self.generate()
        self.check_cancel()
        self.complete()

    def run_retrieval(self) -> None:
        index = self.frozen.index
        if index is None:
            raise RunFailure("INDEX_NOT_READY", "topics", "知识索引不可用")
        self.check_deadline("query_embedding")
        self.query_text = build_query(self.request.history, self.request.message)
        self.query_embedding_text = index.query_prefix + self.query_text
        self.emit("retrieval.started", {"query": self.query_text})
        retrieval_started = time.perf_counter()
        embed_started = time.perf_counter()
        try:
            vectors = self.client.embed(
                self.frozen.embedding_name,
                [self.query_embedding_text],
                truncate=False,
                keep_alive=OLLAMA_KEEP_ALIVE,
                deadline=self.deadline,
            )
        except OllamaError as exc:
            raise _map_ollama_error(exc, "query_embedding") from exc
        self.timings["query_embedding_ms"] = int(
            (time.perf_counter() - embed_started) * 1000
        )
        self.check_cancel()
        if not isinstance(vectors, list) or len(vectors) != 1:
            raise RunFailure(
                "EMBEDDING_INVALID", "query_embedding", "查询 Embedding 返回数量不符"
            )
        try:
            query_vector = rag.score_vector(vectors[0], index)
        except rag.EmbeddingInvalidError as exc:
            raise RunFailure("EMBEDDING_INVALID", "query_embedding", str(exc)) from exc

        topics_started = time.perf_counter()
        self.topics = rag.rank_topics(query_vector, index, k=self.config.topic_k)
        self.timings["topics_ms"] = int((time.perf_counter() - topics_started) * 1000)
        selected_ids = [topic.id for topic in self.topics if topic.selected]
        self.emit(
            "topics.ranked",
            {
                "topics": [dataclasses.asdict(topic) for topic in self.topics],
                "selected_topic_ids": selected_ids,
            },
        )
        items_started = time.perf_counter()
        self.items = rag.rank_items(query_vector, index, selected_ids)
        self.timings["items_ms"] = int((time.perf_counter() - items_started) * 1000)
        self.emit(
            "items.ranked",
            {
                "items": [dataclasses.asdict(item) for item in self.items],
                "selected_topic_ids": selected_ids,
            },
        )
        selection_started = time.perf_counter()
        self.selection = rag.select_memory(
            self.items,
            k=self.config.item_k,
            min_score=self.config.min_item_score,
            context_budget=self.config.context_max_chars,
        )
        self.timings["selection_ms"] = int(
            (time.perf_counter() - selection_started) * 1000
        )
        self.retrieval_ms = int((time.perf_counter() - retrieval_started) * 1000)
        self.timings["retrieval_ms"] = self.retrieval_ms

    def emit_memory_selected(self) -> None:
        if self.selection is None:
            return
        self.emit(
            "memory.selected",
            {
                "selected_ids": self.selection.selected_ids,
                "context": self.selection.context,
                "decisions": [
                    dataclasses.asdict(decision)
                    for decision in self.selection.decisions
                ],
                "retrieval_ms": self.retrieval_ms,
            },
        )

    def build_prompt(self) -> None:
        memory_context = ""
        if self.selection is not None:
            memory_context = self.selection.context
        prompt_started = time.perf_counter()
        try:
            self.prompt = build_prompt(
                self.frozen.instruction,
                self.request.history,
                self.request.message,
                memory_context,
                self.frozen.budgeter.count_messages,
                self.config.prompt_max_tokens,
            )
        except InputTooLongError as exc:
            raise RunFailure("INPUT_TOO_LONG", "prompt", str(exc)) from exc
        except Exception as exc:
            raise RunFailure(
                "INTERNAL_ERROR", "prompt", f"token 预算检查失败：{exc}"
            ) from exc
        self.timings["prompt_ms"] = int((time.perf_counter() - prompt_started) * 1000)

    def generate(self) -> None:
        self.check_cancel()
        self.check_deadline("generation")
        self.emit(
            "response.started",
            {
                "model_name": self.frozen.model_name,
                "model_digest": self.frozen.model_digest,
            },
        )
        generated_started = time.perf_counter()
        done_seen = False
        done_reason: str | None = None
        try:
            stream = self.client.chat_stream(
                self.frozen.model_name,
                self.prompt.messages,
                self.config.generation_options(),
                think=self.config.think,
                keep_alive=OLLAMA_KEEP_ALIVE,
                deadline=self.deadline,
            )
            for chunk in stream:
                self.check_cancel()
                if chunk.content:
                    self.raw_answer += chunk.content
                    self.emit("response.delta", {"text": chunk.content})
                if chunk.done:
                    done_seen = True
                    done_reason = chunk.done_reason
                    break
        except OllamaError as exc:
            raise _map_ollama_error(exc, "generation") from exc
        self.timings["generation_ms"] = int(
            (time.perf_counter() - generated_started) * 1000
        )
        if not done_seen:
            raise RunFailure(
                "UPSTREAM_DISCONNECTED", "generation", "聊天流结束但没有 done"
            )
        if done_reason == "length":
            raise RunFailure(
                "GENERATION_TRUNCATED",
                "generation",
                "生成达到长度上限，回复不完整",
                False,
            )
        if done_reason != "stop":
            raise RunFailure(
                "UPSTREAM_DISCONNECTED",
                "generation",
                f"聊天流以异常原因结束：{done_reason}",
                True,
            )
        if not self.raw_answer.strip():
            raise RunFailure("EMPTY_REPLY", "generation", "模型返回空回复", False)
        self.segments = split_reply(self.raw_answer)
        if not self.segments:
            raise RunFailure("EMPTY_REPLY", "generation", "切分后没有可见回复", False)
        self.emit(
            "response.completed",
            {
                "text": self.raw_answer,
                "segments": self.segments,
                "done_reason": done_reason,
                "generation_ms": self.timings["generation_ms"],
                # token 预算裁掉的轮数，前端据此明说"较早对话已省略"，不假装全文都在上下文里。
                "removed_turns": self.prompt.removed_turns if self.prompt else 0,
            },
        )

    def complete(self) -> None:
        total_ms = int((time.perf_counter() - self.started_at) * 1000)
        self.timings["total_ms"] = total_ms
        self.terminal = "completed"
        log_saved, log_error = self.save_log()
        self.emit(
            "request.completed",
            {
                "total_ms": total_ms,
                "log_saved": log_saved,
                "log_error": log_error,
            },
            # 与 total_ms 同口径：都在落盘之前量，避免末帧 elapsed 比 total 还大。
            elapsed_ms=total_ms,
        )

    def fail(self, code: str, stage: str, message: str, retryable: bool) -> None:
        if self.terminal != "running":
            return
        self.terminal = "error"
        self.error = {
            "code": code,
            "stage": stage,
            "message": message,
            "retryable": retryable,
        }
        total_ms = int((time.perf_counter() - self.started_at) * 1000)
        self.timings["total_ms"] = total_ms
        self.save_log()
        if not self.cancel.is_set():
            try:
                # 事件里补上真实总耗时：失败时结果屏也要能显示"这一轮花了多久"。
                # 日志里的 error 仍只保留 code/stage/message/retryable，耗时看 timings。
                self.emitter.emit(
                    "request.error", {**self.error, "total_ms": total_ms}, elapsed_ms=total_ms
                )
            except Exception:
                pass

    def disconnect(self) -> None:
        if self.terminal != "running":
            return
        self.terminal = "client_disconnected"
        total_ms = int((time.perf_counter() - self.started_at) * 1000)
        self.timings["total_ms"] = total_ms
        self.error = {
            "code": "CLIENT_DISCONNECTED",
            "stage": "internal",
            "message": "客户端断开，已停止本轮生成",
            "retryable": False,
        }
        self.save_log()

    def save_log(self) -> tuple[bool, str | None]:
        log = {
            "schema_version": 1,
            "request_id": self.request.request_id,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "terminal": self.terminal,
            "mode": {
                "model": self.frozen.model_alias,
                "model_name": self.frozen.model_name,
                "model_digest": self.frozen.model_digest,
                "rag_enabled": self.frozen.rag_enabled,
            },
            "generation": {
                "think": self.config.think,
                **self.config.generation_options(),
                "prompt_max_tokens": self.config.prompt_max_tokens,
            },
            "index": None
            if not self.frozen.rag_enabled or self.frozen.index is None
            else {
                "version": self.frozen.index.version,
                "corpus_sha256": self.frozen.index.corpus_sha256,
                "embedding_model": self.frozen.index.embedding_model,
                "embedding_digest": self.frozen.index.embedding_digest,
            },
            "request": {
                "history": self.request.history,
                "message": self.request.message,
            },
            "actual_history": self.prompt.used_history if self.prompt else [],
            "query": None
            if not self.frozen.rag_enabled
            else {
                "text": self.query_text,
                "embedding_input": self.query_embedding_text,
            },
            "topics": [dataclasses.asdict(topic) for topic in self.topics],
            "items": [dataclasses.asdict(item) for item in self.items],
            "selected_ids": self.selection.selected_ids if self.selection else [],
            "context": self.selection.context if self.selection else "",
            "decisions": [
                dataclasses.asdict(decision)
                for decision in (self.selection.decisions if self.selection else [])
            ],
            "prompt": None
            if self.prompt is None
            else self.prompt.as_log(
                self.frozen.instruction, self.config.prompt_max_tokens
            ),
            "raw_answer": self.raw_answer,
            "segments": self.segments,
            "timings": dict(self.timings),
            "error": self.error,
        }
        try:
            log_dir = self.config.log_dir
            log_dir.mkdir(parents=True, exist_ok=True)
            payload = json.dumps(log, ensure_ascii=False, indent=1).encode("utf-8")
            handle = tempfile.NamedTemporaryFile(
                mode="wb",
                dir=log_dir,
                prefix=f".{self.request.request_id}.",
                suffix=".tmp",
                delete=False,
            )
            temp_path = Path(handle.name)
            try:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
                handle.close()
                os.replace(temp_path, log_dir / f"{self.request.request_id}.json")
            except BaseException:
                handle.close()
                try:
                    temp_path.unlink()
                except FileNotFoundError:
                    pass
                raise
            return True, None
        except Exception as exc:
            return False, f"运行记录未保存：{exc}"


# ---------------------------------------------------------------- HTTP


def _json_bytes(payload: object) -> bytes:
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def resolve_static(web_root: Path, url_path: str) -> tuple[Path, str] | None:
    """把 URL 路径解析为 web 目录内的静态文件，越界、目录、点文件与非白名单后缀一律拒绝。"""
    if not url_path.startswith("/") or url_path == "/":
        return None
    relative = url_path[1:]
    if "\\" in relative or "\x00" in relative:
        return None
    parts = relative.split("/")
    if any(part in ("", ".", "..") or part.startswith(".") for part in parts):
        return None
    target = web_root.joinpath(*parts)
    content_type = STATIC_CONTENT_TYPES.get(target.suffix.lower())
    if content_type is None:
        return None
    try:
        resolved_root = web_root.resolve(strict=True)
        resolved = target.resolve(strict=True)
    except OSError:
        return None
    if resolved_root not in resolved.parents or not resolved.is_file():
        return None
    return resolved, content_type


def make_handler(runtime: Runtime):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = f"llm-demo/{APP_VERSION}"

        def log_message(self, fmt: str, *args) -> None:  # 不把私人内容写进访问日志
            return

        def _send_json(self, status: int, payload: object) -> None:
            body = _json_bytes(payload)
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _send_file(self, path: Path, content_type: str) -> None:
            try:
                body = path.read_bytes()
            except OSError:
                self._send_error_payload(
                    ApiError(500, "INTERNAL_ERROR", "静态文件读取失败"), None
                )
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def _send_error_payload(
            self,
            api_error: ApiError,
            request_id: str | None,
            allow: str | None = None,
        ) -> None:
            body = _json_bytes(
                {
                    "request_id": request_id,
                    "error": {
                        "code": api_error.code,
                        "message": api_error.message,
                        "retryable": api_error.retryable,
                    },
                }
            )
            self.send_response(api_error.status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            if allow is not None:
                self.send_header("Allow", allow)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def do_GET(self) -> None:
            path = urlsplit(self.path).path
            if path in ("/", "/index.html"):
                try:
                    runtime.config.web_path.read_bytes()
                except OSError:
                    self._send_error_payload(
                        ApiError(500, "INTERNAL_ERROR", "页面文件缺失"), None
                    )
                    return
                self._send_file(
                    runtime.config.web_path, "text/html; charset=utf-8"
                )
                return
            if path == "/api/status":
                try:
                    payload = runtime.get_status()
                except Exception as exc:
                    self._send_error_payload(
                        ApiError(500, "INTERNAL_ERROR", f"状态检查失败：{exc}"), None
                    )
                    return
                self._send_json(200, payload)
                return
            static = resolve_static(runtime.config.web_root, path)
            if static is not None:
                self._send_file(*static)
                return
            if path == "/api/chat":
                # 路径存在但方法不对：404 会误导调用方以为接口不存在。
                self._send_error_payload(
                    ApiError(405, "METHOD_NOT_ALLOWED", "该路径只接受 POST"),
                    None,
                    allow="POST",
                )
                return
            self._send_error_payload(
                ApiError(404, "INVALID_REQUEST", "未知路径"), None
            )

        def do_POST(self) -> None:
            path = urlsplit(self.path).path
            if path != "/api/chat":
                if path in ("/", "/index.html", "/api/status") or resolve_static(
                    runtime.config.web_root, path
                ) is not None:
                    self._send_error_payload(
                        ApiError(405, "METHOD_NOT_ALLOWED", "该路径只接受 GET"),
                        None,
                        allow="GET",
                    )
                    return
                self._send_error_payload(
                    ApiError(404, "INVALID_REQUEST", "未知路径"), None
                )
                return
            content_type = self.headers.get("Content-Type", "")
            media_type = content_type.split(";", 1)[0].strip().lower()
            if media_type != "application/json":
                self._send_error_payload(
                    ApiError(415, "UNSUPPORTED_MEDIA_TYPE", "Content-Type 必须为 application/json"),
                    None,
                )
                return
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                self._send_error_payload(
                    ApiError(400, "INVALID_REQUEST", "缺少 Content-Length"), None
                )
                return
            try:
                length = int(length_header)
            except ValueError:
                self._send_error_payload(
                    ApiError(400, "INVALID_REQUEST", "Content-Length 非法"), None
                )
                return
            if length < 0:
                self._send_error_payload(
                    ApiError(400, "INVALID_REQUEST", "Content-Length 非法"), None
                )
                return
            if length > MAX_BODY_BYTES:
                # 排空略超限的请求体，避免 Windows 在客户端读完 413 前重置连接。
                try:
                    self.rfile.read(min(length, MAX_BODY_BYTES + 1))
                except OSError:
                    pass
                self.close_connection = True
                self._send_error_payload(
                    ApiError(413, "REQUEST_TOO_LARGE", "请求体超过 128 KiB"), None
                )
                return
            try:
                raw = self.rfile.read(length)
            except OSError:
                self.close_connection = True
                return
            try:
                payload = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                self._send_error_payload(
                    ApiError(400, "INVALID_REQUEST", "请求体不是合法 UTF-8 JSON"), None
                )
                return
            request, error, request_id_hint = validate_chat_payload(
                payload, runtime.config.model_aliases()
            )
            if error is not None or request is None:
                self._send_error_payload(error, request_id_hint)
                return
            # 运行记录的文件名就是 request_id，而 Admission 的重复判定只在内存里：
            # 进程重启后同一个 id 会被重新受理，save_log 的 os.replace 会把上一轮的
            # 证据直接覆盖掉（实测 200 受理、旧记录丢失）。所以受理前用磁盘兜一层。
            if (runtime.config.log_dir / f"{request.request_id}.json").exists():
                self._send_error_payload(
                    ApiError(
                        409,
                        "DUPLICATE_REQUEST",
                        "该 request_id 已有运行记录；重试请使用新的 request_id",
                    ),
                    request.request_id,
                )
                return
            accepted_at = time.perf_counter()
            reserved = runtime.admission.reserve(request.request_id)
            if reserved == "DUPLICATE_REQUEST":
                self._send_error_payload(
                    ApiError(409, "DUPLICATE_REQUEST", "request_id 已受理过"),
                    request.request_id,
                )
                return
            if reserved == "CHAT_BUSY":
                self._send_error_payload(
                    ApiError(
                        409,
                        "CHAT_BUSY",
                        "上一轮仍在后台收尾，稍后点重试即可",
                        True,
                    ),
                    request.request_id,
                )
                return
            try:
                frozen, cap_error = runtime.freeze(request)
            except Exception as exc:
                runtime.admission.drop(request.request_id)
                self._send_error_payload(
                    ApiError(503, "INTERNAL_ERROR", f"能力检查失败：{exc}"),
                    request.request_id,
                )
                return
            if cap_error is not None or frozen is None:
                runtime.admission.drop(request.request_id)
                self._send_error_payload(cap_error, request.request_id)
                return
            runtime.admission.accept(request.request_id)
            emitter = EventEmitter(request.request_id, started_at=accepted_at)
            cancel = threading.Event()
            worker = threading.Thread(
                target=runtime.execute,
                args=(frozen, request, emitter, cancel, accepted_at),
                name=f"chat-{request.request_id}",
                daemon=True,
            )
            try:
                worker.start()
            except Exception as exc:
                runtime.admission.release(request.request_id)
                self._send_error_payload(
                    ApiError(500, "INTERNAL_ERROR", f"无法启动工作线程：{exc}"),
                    request.request_id,
                )
                return
            self._stream(emitter, cancel)

        def _stream(self, emitter: EventEmitter, cancel: threading.Event) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            stream_done = threading.Event()

            def watch_client() -> None:
                while not stream_done.wait(0.2):
                    try:
                        readable, _, _ = select.select([self.connection], [], [], 0)
                        if readable and self.connection.recv(1, socket.MSG_PEEK) == b"":
                            cancel.set()
                            return
                    except (OSError, ValueError):
                        cancel.set()
                        return

            watcher = threading.Thread(target=watch_client, daemon=True)
            watcher.start()
            try:
                while True:
                    try:
                        record = emitter.queue.get(timeout=HEARTBEAT_SECONDS)
                    except queue.Empty:
                        self.wfile.write(b": heartbeat\n\n")
                        self.wfile.flush()
                        continue
                    if record is None:
                        break
                    frame = (
                        f"id: {record['seq']}\n"
                        f"event: {record['event']}\n"
                        f"data: {json.dumps(record, ensure_ascii=False, separators=(',', ':'))}\n\n"
                    )
                    self.wfile.write(frame.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                cancel.set()
            finally:
                stream_done.set()
                cancel.set()

    return Handler


class DemoServer(ThreadingHTTPServer):
    """只对客户端主动断开静音，其余异常照旧打印完整堆栈。"""

    daemon_threads = True

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        # 关标签页、刷新、网络中断都会让服务端在读写时收到 RST/EPIPE，
        # 这属于预期情况（实测刷新即触发 ConnectionResetError）。
        # 其余异常必须原样打印，否则真 bug 会被静音。
        if isinstance(exc, ConnectionError):
            return
        super().handle_error(request, client_address)


def make_server(runtime: Runtime, port: int | None = None) -> ThreadingHTTPServer:
    host = runtime.config.host
    bind_port = runtime.config.port if port is None else port
    return DemoServer((host, bind_port), make_handler(runtime))


# ---------------------------------------------------------------- 命令


def _wait_for_status(url: str, timeout_s: float = 15.0) -> bool:
    deadline = time.perf_counter() + timeout_s
    while time.perf_counter() < deadline:
        try:
            with urlopen(url + "/api/status", timeout=2) as response:
                payload = json.loads(response.read().decode("utf-8"))
                if isinstance(payload, dict) and "ollama_ready" in payload:
                    return True
        except Exception:
            time.sleep(0.2)
    return False


def _warm_runtime(runtime: Runtime) -> None:
    """启动时后台预热 tokenizer、instruction、Embedding 与基座模型，避免第一条请求独自承担首次加载。"""
    runtime.warm_state = "loading"
    tokenizer_ok = True
    try:
        runtime.get_budgeter()
        runtime.get_instruction()
    except Exception:
        # 预热失败不改变行为：请求路径会给出明确错误，而不是在这里静默降级。
        # 注意不能提前 return：模型预载与它们的成败无关。
        tokenizer_ok = False
    try:
        # 有请求在受理或处理中就先不做预载：实测两者并发时首条回复反而更慢
        #（generation 5405ms → 9484ms）。此时让请求自己去加载模型才是最优。
        if runtime.admission.busy():
            return
        # Embedding 模型不预热的话，服务启动后第一条带 RAG 的问题要多等好几秒：
        # 实测冷加载 retrieval 2610ms，热态 77ms。
        embedding = runtime.config.embedding_model
        if embedding:
            try:
                runtime.client.embed(embedding, ["预热"], keep_alive=OLLAMA_KEEP_ALIVE)
            except Exception:
                # Ollama 未启动或模型缺失都属预期：请求路径会给出明确错误。
                pass
        # 基座模型同理：不预载的话第一条消息要独自承担模型加载。
        # 实测冷加载 generation 3671ms，预载后首条只剩几百毫秒。
        base = runtime.config.base_model
        if base:
            try:
                runtime.client.preload(base, keep_alive=OLLAMA_KEEP_ALIVE)
            except Exception:
                pass
    finally:
        runtime.warm_state = "ready" if tokenizer_ok else "failed"


def serve(config: AppConfig, open_browser: bool = True) -> int:
    runtime = Runtime(config)
    lock = rag.ProcessLock(config.lock_path)
    try:
        lock.__enter__()
    except rag.LockBusyError as exc:
        print(f"启动失败：{exc}。已有本项目服务或建库进程在运行。", file=sys.stderr)
        return 3
    try:
        try:
            server = make_server(runtime)
        except OSError as exc:
            print(f"端口 {config.port} 不可用：{exc}", file=sys.stderr)
            return 4
        url = f"http://{config.host}:{config.port}"
        print(f"服务已启动：{url}")
        print("按 Ctrl+C 停止本项目 HTTP 服务（不会停止 Ollama）。")
        threading.Thread(
            target=_warm_runtime, args=(runtime,), name="warm-up", daemon=True
        ).start()
        if open_browser:
            def open_when_ready() -> None:
                if _wait_for_status(url):
                    webbrowser.open(url)

            threading.Thread(target=open_when_ready, daemon=True).start()
        try:
            server.serve_forever(poll_interval=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
        return 0
    finally:
        lock.__exit__(None, None, None)


def build_index_command(config: AppConfig) -> int:
    client = OllamaClient(
        config.ollama_url,
        connect_timeout_s=config.connect_timeout_s,
        read_timeout_s=config.read_timeout_s,
        request_timeout_s=config.request_timeout_s,
    )
    try:
        tags = client.list_models(timeout_s=min(5.0, config.request_timeout_s))
    except Exception as exc:
        print(f"建库失败：无法访问 Ollama：{exc}", file=sys.stderr)
        return 2
    by_name = {model.name: model for model in tags}
    embedding = by_name.get(config.embedding_model or "")
    if embedding is None:
        print(
            f"建库失败：Embedding 模型 {config.embedding_model or '未配置'} 不可用",
            file=sys.stderr,
        )
        return 2
    lock = rag.ProcessLock(config.lock_path)
    try:
        lock.__enter__()
    except rag.LockBusyError as exc:
        print(f"建库失败：{exc}。服务运行期间拒绝重建索引。", file=sys.stderr)
        return 3
    try:
        def embed_fn(texts):
            return client.embed(
                embedding.name,
                texts,
                truncate=False,
                keep_alive="5m",
                deadline=time.perf_counter() + config.request_timeout_s,
            )

        summary = rag.build_index(
            config.corpus_path,
            config.raw_dir,
            config.index_path,
            embed_fn,
            {"name": embedding.name, "digest": embedding.digest},
        )
        print(
            f"索引已写入：{summary.path}\n"
            f"topic_count={summary.topic_count} item_count={summary.item_count} "
            f"dimension={summary.dimension}\nversion={summary.version}"
        )
        return 0
    except (rag.CorpusError, rag.EmbeddingInvalidError, OllamaError) as exc:
        print(f"建库失败：{exc}", file=sys.stderr)
        return 2
    except Exception as exc:
        print(f"建库失败：{exc}", file=sys.stderr)
        return 2
    finally:
        lock.__exit__(None, None, None)


def _harden_stdio() -> None:
    """让命令行输出永不因编码崩掉。

    Windows 控制台的编码常是 GBK（cp936）；一旦 stdout 被重定向，
    Python 会按该编码写字节，遇到 emoji 或生僻字就抛 UnicodeEncodeError
    并把"一行提示"变成 traceback。改成 errors="replace" 后最多显示成 ?，
    但命令不会因此失败。
    """
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(errors="replace")
            except (OSError, ValueError):
                pass


def main(argv: list[str] | None = None) -> int:
    _harden_stdio()
    parser = argparse.ArgumentParser(description="本地聊天与两层检索演示")
    parser.add_argument("command", nargs="?", choices=["serve", "index"], default="serve")
    parser.add_argument("--config", default=str(ROOT / "app.yaml"))
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    try:
        config = load_config(Path(args.config), root=ROOT)
    except ValueError as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2
    if args.command == "index":
        return build_index_command(config)
    return serve(config, open_browser=not args.no_browser)


if __name__ == "__main__":
    raise SystemExit(main())
