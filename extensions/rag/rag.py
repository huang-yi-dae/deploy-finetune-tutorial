"""人工知识库校验、离线向量索引与两层余弦检索。

本模块不直接访问 HTTP：向量由调用方传入的 embed_fn 提供。
"""
from __future__ import annotations

import datetime
import hashlib
import json
import math
import os
import re
import tempfile
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

SCHEMA_VERSION = 1
TOPIC_IDS = ("identity", "relationships", "experiences", "courses", "preferences")
QUERY_PREFIX = "Instruct: Retrieve passages that answer the question.\nQuery: "
NORMALIZATION = "l2"
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

EmbedFn = Callable[[Sequence[str]], list[list[float]]]


class CorpusError(ValueError):
    """corpus 字段、来源或行号不合法。"""


class IndexNotReadyError(RuntimeError):
    """索引文件不存在或无法解析。"""


class IndexStaleError(RuntimeError):
    """索引与当前语料／模型／查询约定不一致。"""


class EmbeddingInvalidError(RuntimeError):
    """Embedding 返回零向量、非有限值、数量或维数不符。"""


class LockBusyError(RuntimeError):
    """另一个进程正在建库或服务正在运行。"""


@dataclass(frozen=True)
class TopicScore:
    id: str
    title: str
    description: str
    score: float
    rank: int
    selected: bool


@dataclass(frozen=True)
class ItemScore:
    id: str
    topic_id: str
    title: str
    text: str
    recorded_at: str | None
    validity: str
    source: dict
    score: float
    rank: int


@dataclass(frozen=True)
class Decision:
    id: str
    selected: bool
    reason: str | None


@dataclass(frozen=True)
class Selection:
    selected_ids: list[str]
    context: str
    decisions: list[Decision]


@dataclass(frozen=True)
class IndexSummary:
    path: str
    version: str
    corpus_sha256: str
    embedding_model: str
    embedding_digest: str
    dimension: int
    topic_count: int
    item_count: int


@dataclass
class LoadedIndex:
    path: Path
    corpus: dict
    topics: dict[str, dict]
    active_items: dict[str, dict]
    topic_vectors: dict[str, list[float]]
    item_vectors: dict[str, list[float]]
    corpus_sha256: str
    embedding_model: str
    embedding_digest: str
    dimension: int
    query_prefix: str
    version: str


def _require_text(value: object, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CorpusError(f"{where} 必须是非空字符串")
    return value


def _require_bool(value: object, where: str) -> bool:
    if not isinstance(value, bool):
        raise CorpusError(f"{where} 必须是布尔值")
    return value


def _require_keys(obj: dict, allowed: set[str], where: str) -> None:
    unknown = set(obj) - allowed
    if unknown:
        raise CorpusError(f"{where} 含未知字段：{', '.join(sorted(unknown))}")


def _line_count(path: Path) -> int:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CorpusError(f"来源文件不是 UTF-8：{path.name}") from exc
    except OSError as exc:
        raise CorpusError(f"无法读取来源文件：{path.name}") from exc
    return len(text.splitlines())


def _validate_date(value: str, where: str) -> None:
    try:
        datetime.date.fromisoformat(value)
    except ValueError as exc:
        raise CorpusError(f"{where}.recorded_at 不是有效日期：{value}") from exc


def validate_corpus(corpus: object, raw_dir: Path) -> dict:
    """严格校验 corpus；任何错误都抛出 CorpusError，不静默跳过。"""
    if not isinstance(corpus, dict):
        raise CorpusError("corpus 顶层必须是对象")
    _require_keys(corpus, {"schema_version", "topics", "items"}, "corpus")
    if corpus.get("schema_version") != SCHEMA_VERSION:
        raise CorpusError(f"schema_version 必须为 {SCHEMA_VERSION}")
    topics = corpus.get("topics")
    items = corpus.get("items")
    if not isinstance(topics, list) or not isinstance(items, list):
        raise CorpusError("topics 与 items 必须是数组")

    topic_by_id: dict[str, dict] = {}
    for index, topic in enumerate(topics):
        where = f"topics[{index}]"
        if not isinstance(topic, dict):
            raise CorpusError(f"{where} 必须是对象")
        _require_keys(topic, {"id", "title", "description"}, where)
        topic_id = _require_text(topic.get("id"), f"{where}.id")
        if topic_id in topic_by_id:
            raise CorpusError(f"主题 id 重复：{topic_id}")
        _require_text(topic.get("title"), f"{where}.title")
        _require_text(topic.get("description"), f"{where}.description")
        topic_by_id[topic_id] = topic
    if set(topic_by_id) != set(TOPIC_IDS):
        missing = sorted(set(TOPIC_IDS) - set(topic_by_id))
        extra = sorted(set(topic_by_id) - set(TOPIC_IDS))
        raise CorpusError(f"主题必须恰为 5 类；缺少 {missing}，多余 {extra}")

    raw_root = Path(raw_dir).resolve()
    item_ids: set[str] = set()
    active_counts = {topic_id: 0 for topic_id in TOPIC_IDS}
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            raise CorpusError(f"items[{index}] 必须是对象")
        item_id = item.get("id")
        where = f"items[{index}]"
        if isinstance(item_id, str) and item_id:
            where = f"条目 {item_id}"
        _require_keys(
            item,
            {
                "id",
                "topic_id",
                "title",
                "text",
                "recorded_at",
                "validity",
                "active",
                "source",
            },
            where,
        )
        item_id = _require_text(item.get("id"), f"{where}.id")
        if item_id in item_ids or item_id in topic_by_id:
            raise CorpusError(f"id 重复：{item_id}")
        item_ids.add(item_id)
        topic_id = _require_text(item.get("topic_id"), f"{where}.topic_id")
        if topic_id not in topic_by_id:
            raise CorpusError(f"{where} 的 topic_id 不存在：{topic_id}")
        _require_text(item.get("title"), f"{where}.title")
        _require_text(item.get("text"), f"{where}.text")
        _require_text(item.get("validity"), f"{where}.validity")
        recorded_at = item.get("recorded_at")
        if recorded_at is not None and (
            not isinstance(recorded_at, str) or not DATE_RE.match(recorded_at)
        ):
            raise CorpusError(f"{where}.recorded_at 必须是 YYYY-MM-DD 或 null")
        if isinstance(recorded_at, str):
            _validate_date(recorded_at, where)
        active = _require_bool(item.get("active"), f"{where}.active")

        source = item.get("source")
        if not isinstance(source, dict):
            raise CorpusError(f"{where}.source 必须是对象")
        _require_keys(source, {"file", "lines"}, f"{where}.source")
        file_name = _require_text(source.get("file"), f"{where}.source.file")
        if Path(file_name).name != file_name or file_name in {".", ".."}:
            raise CorpusError(f"{where}.source.file 必须是 raw/ 下的文件名")
        raw_path = (raw_root / file_name).resolve()
        if raw_path.parent != raw_root:
            raise CorpusError(f"{where}.source.file 越出 raw/：{file_name}")
        if not raw_path.is_file():
            raise CorpusError(f"{where}.source.file 不存在：{file_name}")
        limit = _line_count(raw_path)
        lines = source.get("lines")
        if not isinstance(lines, list) or not lines:
            raise CorpusError(f"{where}.source.lines 必须是非空数组")
        if any(not isinstance(line, int) or isinstance(line, bool) for line in lines):
            raise CorpusError(f"{where}.source.lines 只能是整数行号")
        if lines != sorted(set(lines)):
            raise CorpusError(f"{where}.source.lines 必须去重且升序")
        if lines[0] < 1 or lines[-1] > limit:
            raise CorpusError(
                f"{where}.source.lines 越界：{file_name} 共 {limit} 行"
            )
        if active:
            active_counts[topic_id] += 1

    for topic_id, count in active_counts.items():
        if count < 1 or count > 10:
            raise CorpusError(f"主题 {topic_id} 的 active 条目必须为 1—10 条，实际 {count}")
    return corpus


def canonical_bytes(value: object) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def corpus_digest(corpus: dict) -> str:
    return hashlib.sha256(canonical_bytes(corpus)).hexdigest()


def load_corpus(corpus_path: Path, raw_dir: Path) -> dict:
    try:
        text = Path(corpus_path).read_text(encoding="utf-8-sig")
    except FileNotFoundError as exc:
        raise IndexNotReadyError("人工 corpus 不存在") from exc
    except OSError as exc:
        raise IndexNotReadyError(f"无法读取人工 corpus：{exc}") from exc
    try:
        corpus = json.loads(text)
    except json.JSONDecodeError as exc:
        raise CorpusError(f"corpus JSON 解析失败：{exc}") from exc
    return validate_corpus(corpus, raw_dir)


def topic_text(topic: dict) -> str:
    return f"{topic['title']}\n{topic['description']}"


def item_text(item: dict) -> str:
    recorded = item.get("recorded_at") or "未知"
    return (
        f"{item['title']}\n{item['text']}\n记录时间：{recorded}\n"
        f"适用范围：{item['validity']}"
    )


def normalize_vector(vector: Sequence[float]) -> list[float]:
    try:
        raw_values = list(vector)
    except TypeError as exc:
        raise EmbeddingInvalidError("向量必须是数值数组") from exc
    if not raw_values:
        raise EmbeddingInvalidError("向量为空")
    if any(
        isinstance(value, bool) or not isinstance(value, (int, float))
        for value in raw_values
    ):
        raise EmbeddingInvalidError("向量包含非数值")
    try:
        values = [float(value) for value in raw_values]
    except (OverflowError, ValueError) as exc:
        raise EmbeddingInvalidError("向量包含无法转换的数值") from exc
    if any(not math.isfinite(value) for value in values):
        raise EmbeddingInvalidError("向量包含非有限数值")
    norm = math.sqrt(sum(value * value for value in values))
    if norm == 0.0:
        raise EmbeddingInvalidError("向量为零向量")
    return [value / norm for value in values]


def _validate_batch(vectors: object, expected: int, dimension: int | None) -> list[list[float]]:
    if not isinstance(vectors, list) or len(vectors) != expected:
        count = len(vectors) if isinstance(vectors, list) else "非数组"
        raise EmbeddingInvalidError(
            f"Embedding 返回数量不符：期望 {expected}，实际 {count}"
        )
    normalized: list[list[float]] = []
    for vector in vectors:
        if not isinstance(vector, list) or not vector:
            raise EmbeddingInvalidError("Embedding 返回了空向量")
        if dimension is not None and len(vector) != dimension:
            raise EmbeddingInvalidError(
                f"Embedding 维数不一致：期望 {dimension}，实际 {len(vector)}"
            )
        normalized.append(normalize_vector(vector))
    return normalized


def _atomic_write(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle = tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=f".{path.name}.", suffix=".tmp", delete=False
    )
    temp_path = Path(handle.name)
    try:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())
        handle.close()
        os.replace(temp_path, path)
    except BaseException:
        handle.close()
        try:
            temp_path.unlink()
        except FileNotFoundError:
            pass
        raise


def _index_bytes(index: dict) -> bytes:
    return json.dumps(
        index, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def build_index(
    corpus_path: Path,
    raw_dir: Path,
    index_path: Path,
    embed_fn: EmbedFn,
    model_info: dict,
    batch_size: int = 8,
) -> IndexSummary:
    """校验 corpus、批量编码并原子替换索引。失败时保留旧索引。"""
    if batch_size < 1 or batch_size > 8:
        raise ValueError("batch_size 必须在 1—8 之间")
    corpus = load_corpus(corpus_path, raw_dir)
    model_name = model_info.get("name")
    model_digest = model_info.get("digest")
    if not isinstance(model_name, str) or not model_name:
        raise EmbeddingInvalidError("Embedding 模型名称缺失")
    if not isinstance(model_digest, str) or not model_digest:
        raise EmbeddingInvalidError("Embedding 模型 digest 缺失")

    topics = corpus["topics"]
    active_items = [item for item in corpus["items"] if item["active"]]
    texts = [topic_text(topic) for topic in topics] + [item_text(item) for item in active_items]
    vectors: list[list[float]] = []
    dimension: int | None = None
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        batch_vectors = _validate_batch(embed_fn(batch), len(batch), dimension)
        if dimension is None:
            dimension = len(batch_vectors[0])
        vectors.extend(batch_vectors)
    if dimension is None:
        raise EmbeddingInvalidError("没有可编码的文本")

    topic_vectors = {
        topic["id"]: vector for topic, vector in zip(topics, vectors[: len(topics)])
    }
    item_vectors = {
        item["id"]: vector
        for item, vector in zip(active_items, vectors[len(topics) :])
    }
    index = {
        "schema_version": SCHEMA_VERSION,
        "corpus_sha256": corpus_digest(corpus),
        "embedding_model": model_name,
        "embedding_digest": model_digest,
        "dimension": dimension,
        "query_prefix": QUERY_PREFIX,
        "normalization": NORMALIZATION,
        "topic_vectors": topic_vectors,
        "item_vectors": item_vectors,
    }
    payload = _index_bytes(index)
    _atomic_write(Path(index_path), payload)
    version = "sha256:" + hashlib.sha256(payload).hexdigest()
    return IndexSummary(
        path=str(Path(index_path)),
        version=version,
        corpus_sha256=index["corpus_sha256"],
        embedding_model=model_name,
        embedding_digest=model_digest,
        dimension=dimension,
        topic_count=len(topic_vectors),
        item_count=len(item_vectors),
    )


def _check_vector_map(
    vectors: object, expected_ids: Iterable[str], dimension: int, where: str
) -> dict[str, list[float]]:
    if not isinstance(vectors, dict):
        raise IndexStaleError(f"索引 {where} 必须是 id 到向量的映射")
    expected = set(expected_ids)
    if set(vectors) != expected:
        missing = sorted(expected - set(vectors))
        extra = sorted(set(vectors) - expected)
        raise IndexStaleError(
            f"索引 {where} 与语料不一致；缺少 {missing}，多余 {extra}"
        )
    result: dict[str, list[float]] = {}
    for key, vector in vectors.items():
        if not isinstance(vector, list) or len(vector) != dimension:
            raise IndexStaleError(f"索引 {where} 中 {key} 的维数不符")
        try:
            normalized = normalize_vector(vector)
            stored_norm = math.sqrt(sum(float(value) * float(value) for value in vector))
        except (EmbeddingInvalidError, TypeError, ValueError, OverflowError) as exc:
            raise IndexStaleError(f"索引 {where} 中 {key} 不是有效向量") from exc
        if abs(stored_norm - 1.0) > 1e-3:
            raise IndexStaleError(f"索引 {where} 中 {key} 未归一化")
        result[key] = normalized
    return result


def load_index(
    corpus_path: Path,
    raw_dir: Path,
    index_path: Path,
    model_info: dict | None = None,
) -> LoadedIndex:
    corpus = load_corpus(corpus_path, raw_dir)
    path = Path(index_path)
    try:
        payload = path.read_bytes()
    except FileNotFoundError as exc:
        raise IndexNotReadyError("知识索引尚未构建") from exc
    except OSError as exc:
        raise IndexNotReadyError(f"无法读取知识索引：{exc}") from exc
    try:
        index = json.loads(payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IndexStaleError(f"索引文件无法解析：{exc}") from exc
    if not isinstance(index, dict):
        raise IndexStaleError("索引顶层必须是对象")
    if index.get("schema_version") != SCHEMA_VERSION:
        raise IndexStaleError("索引 schema_version 不符")
    if index.get("query_prefix") != QUERY_PREFIX:
        raise IndexStaleError("索引查询前缀与当前约定不符")
    if index.get("normalization") != NORMALIZATION:
        raise IndexStaleError("索引归一化方式不符")
    if model_info is not None:
        if index.get("embedding_model") != model_info.get("name"):
            raise IndexStaleError("索引使用的 Embedding 模型与当前配置不符")
        if index.get("embedding_digest") != model_info.get("digest"):
            raise IndexStaleError("Embedding 模型 digest 已变化，请重新建库")
    if index.get("corpus_sha256") != corpus_digest(corpus):
        raise IndexStaleError("语料已变化，索引过期")

    dimension = index.get("dimension")
    if not isinstance(dimension, int) or isinstance(dimension, bool) or dimension <= 0:
        raise IndexStaleError("索引 dimension 非法")
    topics = {topic["id"]: topic for topic in corpus["topics"]}
    active_items = {
        item["id"]: item for item in corpus["items"] if item["active"]
    }
    topic_vectors = _check_vector_map(
        index.get("topic_vectors"), topics.keys(), dimension, "topic_vectors"
    )
    item_vectors = _check_vector_map(
        index.get("item_vectors"), active_items.keys(), dimension, "item_vectors"
    )
    return LoadedIndex(
        path=path,
        corpus=corpus,
        topics=topics,
        active_items=active_items,
        topic_vectors=topic_vectors,
        item_vectors=item_vectors,
        corpus_sha256=index["corpus_sha256"],
        embedding_model=index["embedding_model"],
        embedding_digest=index["embedding_digest"],
        dimension=dimension,
        query_prefix=index["query_prefix"],
        version="sha256:" + hashlib.sha256(payload).hexdigest(),
    )


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    score = sum(x * y for x, y in zip(a, b))
    return max(-1.0, min(1.0, score))


def score_vector(query: Sequence[float], index: LoadedIndex) -> list[float]:
    if len(query) != index.dimension:
        raise EmbeddingInvalidError(
            f"查询向量维数 {len(query)} 与索引维数 {index.dimension} 不符"
        )
    return normalize_vector(query)


def rank_topics(query_vector: Sequence[float], index: LoadedIndex, k: int = 2) -> list[TopicScore]:
    if k < 1 or k > len(index.topics):
        raise ValueError("topic_k 超出主题数量")
    query = score_vector(query_vector, index)
    scored = []
    for topic_id, topic in index.topics.items():
        scored.append((_dot(query, index.topic_vectors[topic_id]), topic_id, topic))
    scored.sort(key=lambda row: (-row[0], row[1]))
    selected = {topic_id for _, topic_id, _ in scored[:k]}
    return [
        TopicScore(
            id=topic_id,
            title=topic["title"],
            description=topic["description"],
            score=score,
            rank=position,
            selected=topic_id in selected,
        )
        for position, (score, topic_id, topic) in enumerate(scored, start=1)
    ]


def rank_items(
    query_vector: Sequence[float],
    index: LoadedIndex,
    topic_ids: Sequence[str],
    max_candidates: int = 20,
) -> list[ItemScore]:
    unknown = [topic_id for topic_id in topic_ids if topic_id not in index.topics]
    if unknown:
        raise ValueError(f"未知主题：{unknown}")
    if len(topic_ids) > 2:
        raise ValueError("首版只允许检索两个主题")
    query = score_vector(query_vector, index)
    candidates = [
        item
        for item in index.active_items.values()
        if item["topic_id"] in set(topic_ids)
    ]
    if len(candidates) > max_candidates:
        raise ValueError(
            f"候选条目 {len(candidates)} 超过上限 {max_candidates}，请先整理 corpus"
        )
    scored = [
        (_dot(query, index.item_vectors[item["id"]]), item["id"], item)
        for item in candidates
    ]
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [
        ItemScore(
            id=item["id"],
            topic_id=item["topic_id"],
            title=item["title"],
            text=item["text"],
            recorded_at=item.get("recorded_at"),
            validity=item["validity"],
            source=item["source"],
            score=score,
            rank=position,
        )
        for position, (score, _, item) in enumerate(scored, start=1)
    ]


def memory_block(item: ItemScore) -> str:
    recorded = item.recorded_at or "未知"
    text = item.text.strip()
    if text.endswith("。"):
        text = text[:-1]
    return (
        f"检索记忆（记录于 {recorded}）：{item.title}。{text}。"
        f"适用范围：{item.validity}"
    )


def select_memory(
    items: Sequence[ItemScore],
    k: int = 3,
    min_score: float = 0.5,
    context_budget: int = 600,
) -> Selection:
    decisions: list[Decision] = []
    selected_ids: list[str] = []
    blocks: list[str] = []
    for item in items:
        if item.score < min_score:
            decisions.append(Decision(item.id, False, "below_threshold"))
            continue
        if len(selected_ids) >= k:
            decisions.append(Decision(item.id, False, "top_k_limit"))
            continue
        block = memory_block(item)
        candidate_context = "\n".join(blocks + [block])
        if len(candidate_context) > context_budget:
            decisions.append(Decision(item.id, False, "context_budget"))
            continue
        selected_ids.append(item.id)
        blocks.append(block)
        decisions.append(Decision(item.id, True, None))
    return Selection(
        selected_ids=selected_ids,
        context="\n".join(blocks),
        decisions=decisions,
    )


def selection_asdict(selection: Selection) -> dict:
    return {
        "selected_ids": selection.selected_ids,
        "context": selection.context,
        "decisions": [asdict(decision) for decision in selection.decisions],
    }


class ProcessLock(AbstractContextManager):
    """跨进程非阻塞锁；Windows 使用 msvcrt，其他平台使用 flock。"""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._handle = None

    def __enter__(self) -> "ProcessLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle = self.path.open("a+b")
        try:
            self._handle.seek(0)
            try:
                if self._handle.read(1) == b"":
                    self._handle.write(b"\0")
                    self._handle.flush()
            except OSError as exc:
                raise LockBusyError("另一个建库或服务进程正持有锁") from exc
            self._handle.seek(0)
            try:
                if os.name == "nt":
                    import msvcrt

                    msvcrt.locking(self._handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(self._handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as exc:
                raise LockBusyError("另一个建库或服务进程正持有锁") from exc
        except BaseException:
            self._handle.close()
            self._handle = None
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._handle is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._handle.seek(0)
                msvcrt.locking(self._handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._handle.fileno(), fcntl.LOCK_UN)
        finally:
            self._handle.close()
            self._handle = None
