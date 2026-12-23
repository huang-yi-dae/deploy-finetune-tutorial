import contextlib
import http.client
import re
import io
import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

sys.path.insert(0, str(Path(__file__).resolve().parent))
from support import (  # noqa: E402
    EMBED_DIGEST,
    FakeBudgeter,
    chat_body,
    make_env,
    wait_for,
)

import app  # noqa: E402
import rag  # noqa: E402


def rng():
    return str(uuid.uuid4())


def names(result):
    return [event["event"] for event in result.events]


def payloads(result, name):
    return [event["data"]["payload"] for event in result.events if event["event"] == name]


def one_payload(result, name):
    values = payloads(result, name)
    assert len(values) == 1, f"expected one {name}, got {len(values)}"
    return values[0]


def raw_post(env, body: bytes, content_type: str = "application/json", timeout: float = 10.0):
    request = Request(
        env.url + "/api/chat",
        data=body,
        headers={"Content-Type": content_type},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return response.status, response.read().decode("utf-8")
    except HTTPError as error:
        return error.code, error.read().decode("utf-8")


class ProtocolTests(unittest.TestCase):
    def assert_sequence(self, result, request_id):
        self.assertEqual(result.status, 200)
        self.assertTrue(result.events)
        records = [event["data"] for event in result.events]
        self.assertEqual([record["seq"] for record in records], list(range(1, len(records) + 1)))
        elapsed = [record["elapsed_ms"] for record in records]
        self.assertEqual(elapsed, sorted(elapsed), "elapsed_ms 必须是单调累计值")
        self.assertGreaterEqual(min(elapsed), 0, "elapsed_ms 不能为负")
        # total_ms 与终态事件的 elapsed_ms 必须同口径。
        # 曾经不同：total 在落盘前量、elapsed 在落盘后打戳，同一轮报出 0ms 与 15ms 两个数。
        completed = [record for record in records if record["event"] == "request.completed"]
        self.assertEqual(len(completed), 1)
        self.assertGreaterEqual(
            completed[0]["payload"]["total_ms"],
            max(elapsed),
            "total_ms 不能小于已完成时刻的 elapsed_ms",
        )
        self.assertEqual(
            completed[0]["elapsed_ms"],
            completed[0]["payload"]["total_ms"],
            "终态事件的 elapsed_ms 必须等于 total_ms（同一时刻量的同一个值）",
        )
        for record in records:
            self.assertEqual(record["request_id"], request_id)
            self.assertEqual(record["event"], [event["event"] for event in result.events][record["seq"] - 1])
            self.assertEqual(record["seq"], record["seq"])
        self.assertEqual(records[-1]["event"], "request.completed")

    def test_terminal_error_uses_the_same_clock_as_total_ms(self):
        # 失败事件也带 total_ms；它的 elapsed_ms 必须与之同口径（同样在落盘前量）。
        with make_env() as env:
            env.fake.chat_mode = "http_error"
            result = env.post(chat_body(rng(), rag_enabled=False))
            self.assertEqual(result.status, 200)
            errors = [event["data"] for event in result.events if event["event"] == "request.error"]
            self.assertEqual(len(errors), 1)
            self.assertEqual(errors[0]["elapsed_ms"], errors[0]["payload"]["total_ms"])

    def test_a08_rag_off_skips_embedding_and_clears_memory(self):
        with make_env() as env:
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=False, message="不检索直接聊"))
            self.assert_sequence(result, request_id)
            self.assertEqual(
                [name for name in names(result) if name != "response.delta"],
                [
                    "request.started",
                    "retrieval.skipped",
                    "response.started",
                    "response.completed",
                    "request.completed",
                ],
            )
            self.assertEqual(env.fake.embed_calls, 0)
            self.assertEqual(env.fake.chat_calls, 1)
            skipped = one_payload(result, "retrieval.skipped")
            self.assertEqual(skipped, {"reason": "rag_disabled"})
            log = env.log(request_id)
            self.assertEqual(log["terminal"], "completed")
            self.assertIsNone(log["query"])
            self.assertEqual(log["topics"], [])
            self.assertEqual(log["items"], [])
            self.assertEqual(log["selected_ids"], [])
            self.assertEqual(log["context"], "")
            self.assertNotIn("检索记忆", log["prompt"]["background"])
            self.assertTrue(log["prompt"]["background"].endswith("user: 不检索直接聊"))

    def test_rag_on_sequence_scores_context_and_log(self):
        with make_env() as env:
            request_id = rng()
            history = [
                {"role": "user", "content": "早先的问题"},
                {"role": "assistant", "content": "早先的回答"},
            ]
            result = env.post(
                chat_body(
                    request_id,
                    rag_enabled=True,
                    history=history,
                    message="测试问题",
                )
            )
            self.assert_sequence(result, request_id)
            self.assertEqual(
                [name for name in names(result) if name != "response.delta"],
                [
                    "request.started",
                    "retrieval.started",
                    "topics.ranked",
                    "items.ranked",
                    "memory.selected",
                    "response.started",
                    "response.completed",
                    "request.completed",
                ],
            )
            started = one_payload(result, "request.started")
            self.assertEqual(started["rag_enabled"], True)
            self.assertIsNotNone(started["index_version"])
            self.assertEqual(started["model"], "base")
            retrieval = one_payload(result, "retrieval.started")
            self.assertIn("最近对话：", retrieval["query"])
            self.assertIn("user: 早先的问题", retrieval["query"])
            self.assertIn("assistant: 早先的回答", retrieval["query"])
            self.assertIn("当前提问：\n测试问题", retrieval["query"])
            topics = one_payload(result, "topics.ranked")["topics"]
            self.assertEqual(len(topics), 5)
            self.assertEqual(sum(1 for topic in topics if topic["selected"]), 2)
            self.assertEqual([topic["rank"] for topic in topics], [1, 2, 3, 4, 5])
            selected_ids = [topic["id"] for topic in topics if topic["selected"]]
            items = one_payload(result, "items.ranked")["items"]
            self.assertTrue(items)
            self.assertEqual({item["topic_id"] for item in items}, set(selected_ids))
            memory = one_payload(result, "memory.selected")
            self.assertEqual(len(memory["selected_ids"]), 3)
            self.assertEqual(len(memory["decisions"]), len(items))
            self.assertTrue(memory["context"])
            self.assertIsInstance(memory["retrieval_ms"], int)
            completed = one_payload(result, "response.completed")
            self.assertEqual(completed["text"], "第一段<切分>第二段")
            self.assertEqual(completed["segments"], ["第一段", "第二段"])
            self.assertEqual(completed["done_reason"], "stop")
            final = one_payload(result, "request.completed")
            self.assertTrue(final["log_saved"])
            self.assertIsNone(final["log_error"])
            log = env.log(request_id)
            self.assertEqual(log["terminal"], "completed")
            self.assertEqual(log["query"]["text"], retrieval["query"])
            self.assertIn(rag.QUERY_PREFIX, log["query"]["embedding_input"])
            self.assertEqual(log["topics"], topics)
            self.assertEqual(log["items"], items)
            self.assertEqual(log["selected_ids"], memory["selected_ids"])
            self.assertEqual(log["context"], memory["context"])
            self.assertTrue(log["prompt"]["background"].startswith(memory["context"] + "\n"))
            self.assertEqual(log["prompt"]["messages"], env.fake.chat_bodies[-1]["messages"])
            self.assertEqual(len(log["prompt"]["messages"]), 1)
            self.assertEqual(log["prompt"]["messages"][0]["role"], "user")
            self.assertTrue(
                log["prompt"]["messages"][0]["content"].startswith(
                    "测试 instruction：只输出正文。\n"
                )
            )
            self.assertIn(memory["context"], log["prompt"]["messages"][0]["content"])
            self.assertEqual(log["actual_history"], history)
            self.assertEqual(log["timings"]["total_ms"], final["total_ms"])
            self.assertEqual(log["timings"]["generation_ms"], completed["generation_ms"])
            self.assertEqual(log["raw_answer"], completed["text"])
            self.assertEqual(log["segments"], completed["segments"])
            self.assertEqual(env.fake.embed_calls, 1)
            self.assertEqual(env.fake.chat_calls, 1)
            self.assertIn("测试问题", env.fake.embed_texts[-1])
            self.assertEqual(
                env.get_status()["index"]["version"], started["index_version"]
            )

    def test_status_has_no_private_body_or_vectors(self):
        with make_env() as env:
            status = env.get_status()
            encoded = json.dumps(status, ensure_ascii=False)
            self.assertNotIn("测试身份第一条", encoded)
            self.assertNotIn("topic_vectors", encoded)
            self.assertNotIn("item_vectors", encoded)
            self.assertEqual(status["models"]["lora"]["available"], False)
            self.assertEqual(status["models"]["base"]["available"], True)
            self.assertEqual(status["models"]["embedding"]["available"], True)
            self.assertTrue(status["index"]["ready"])
            self.assertEqual(status["index"]["topic_count"], 5)
            self.assertEqual(status["index"]["item_count"], 10)
            self.assertEqual(status["settings"]["topic_k"], 2)
            self.assertEqual(status["settings"]["item_k"], 3)
            self.assertEqual(status["generation"]["think"], False)


class ExperimentModelTests(unittest.TestCase):
    def test_status_lists_experiment_models(self):
        with make_env() as env:
            options = env.get_status()["model_options"]
            self.assertEqual(
                [option["id"] for option in options],
                ["base", "lora", "v31", "retrieval", "multiturn"],
            )
            experiments = [option for option in options if option["experimental"]]
            self.assertEqual(
                [option["id"] for option in experiments],
                ["v31", "retrieval", "multiturn"],
            )
            for option in experiments:
                self.assertFalse(option["available"])
            self.assertEqual(
                options[2]["name"], env.config.experiment_models["v31"]
            )
            self.assertEqual(options[2]["label"], "实验版 · v3.1 纯风格")

    def test_experiment_chat_uses_configured_model(self):
        with make_env() as env:
            name = env.config.experiment_models["v31"]
            env.fake.models.append(
                {"name": name, "digest": "fixture-experiment-digest", "size": 1}
            )
            request_id = rng()
            result = env.post(chat_body(request_id, model="v31", rag_enabled=False))
            self.assertEqual(result.status, 200)
            started = one_payload(result, "request.started")
            self.assertEqual(started["model"], "v31")
            self.assertEqual(env.fake.chat_bodies[-1]["model"], name)
            self.assertEqual(env.log(request_id)["mode"]["model_name"], name)

    def test_missing_experiment_model_is_503_without_fallback(self):
        with make_env() as env:
            result = env.post(
                chat_body(rng(), model="retrieval", rag_enabled=False)
            )
            self.assertEqual(result.status, 503)
            self.assertEqual(result.payload["error"]["code"], "MODEL_NOT_READY")
            self.assertEqual(env.fake.chat_calls, 0)


class CapabilityErrorTests(unittest.TestCase):
    def test_a09_lora_missing_is_503_and_never_falls_back(self):
        with make_env(lora_model="qwen3-lora:test") as env:
            result = env.post(chat_body(rng(), model="lora", rag_enabled=True))
            self.assertEqual(result.status, 503)
            self.assertEqual(result.payload["error"]["code"], "MODEL_NOT_READY")
            self.assertFalse(result.payload["error"]["retryable"])
            self.assertEqual(env.fake.chat_calls, 0)
            self.assertEqual(env.fake.embed_calls, 0)

    def test_a09_missing_index_is_503_only_for_rag(self):
        with make_env() as env:
            (env.root / "knowledge_base" / "index.json").unlink()
            status = env.get_status()
            self.assertFalse(status["index"]["ready"])
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=True))
            self.assertEqual(result.status, 503)
            self.assertEqual(result.payload["error"]["code"], "INDEX_NOT_READY")
            self.assertEqual(env.fake.chat_calls, 0)
            fallback = env.post(chat_body(rng(), rag_enabled=False, message="关闭 RAG"))
            self.assertEqual(fallback.status, 200)
            self.assertEqual(env.fake.chat_calls, 1)

    def test_a02_stale_corpus_is_503_and_no_generation(self):
        with make_env() as env:
            env.rewrite_corpus(
                lambda corpus: corpus["items"][0].__setitem__(
                    "text", "修改后的测试身份第一条。"
                )
            )
            status = env.get_status()
            self.assertFalse(status["index"]["ready"])
            self.assertIn("索引", status["index"]["reason"])
            result = env.post(chat_body(rng(), rag_enabled=True))
            self.assertEqual(result.status, 503)
            self.assertEqual(result.payload["error"]["code"], "INDEX_STALE")
            self.assertEqual(env.fake.chat_calls, 0)
            self.assertEqual(env.fake.embed_calls, 0)

    def test_ollama_down_is_503_and_status_reports_it(self):
        with make_env() as env:
            env.fake.stop()
            result = env.post(chat_body(rng(), rag_enabled=False))
            self.assertEqual(result.status, 503)
            self.assertEqual(result.payload["error"]["code"], "OLLAMA_UNAVAILABLE")
            status = env.get_status()
            self.assertFalse(status["ollama_ready"])
            self.assertFalse(status["index"]["ready"])

    def test_inconsistent_instruction_is_data_invalid(self):
        with make_env() as env:
            (env.root / "data" / "finetune.json").write_text(
                json.dumps(
                    [
                        {"instruction": "A", "input": "", "output": "x"},
                        {"instruction": "B", "input": "", "output": "y"},
                    ],
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            result = env.post(chat_body(rng(), rag_enabled=False))
            self.assertEqual(result.status, 503)
            self.assertEqual(result.payload["error"]["code"], "DATA_INVALID")

    def test_query_embedding_invalid_is_stream_error_without_chat(self):
        with make_env() as env:
            env.fake.embed_mode = "zero"
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=True))
            self.assertEqual(result.status, 200)
            self.assertEqual(names(result)[0], "request.started")
            self.assertEqual(names(result)[-1], "request.error")
            error = one_payload(result, "request.error")
            self.assertEqual(error["code"], "EMBEDDING_INVALID")
            self.assertEqual(error["stage"], "query_embedding")
            self.assertNotIn("response.started", names(result))
            self.assertNotIn("request.completed", names(result))
            self.assertEqual(env.fake.chat_calls, 0)
            log = env.log(request_id)
            self.assertEqual(log["terminal"], "error")
            self.assertEqual(log["error"]["code"], "EMBEDDING_INVALID")


class ValidationTests(unittest.TestCase):
    def test_validation_and_http_statuses(self):
        with make_env() as env:
            valid = chat_body(rng(), rag_enabled=False, message="合法")
            cases = []
            extra = dict(valid)
            extra["unknown"] = 1
            cases.append((400, "INVALID_REQUEST", json.dumps(extra).encode("utf-8")))
            cases.append(
                (
                    400,
                    "INVALID_REQUEST",
                    json.dumps({**valid, "rag_enabled": "true"}).encode("utf-8"),
                )
            )
            cases.append(
                (
                    400,
                    "INVALID_REQUEST",
                    json.dumps({**valid, "history": [{"role": "user", "content": "x"}]}).encode(
                        "utf-8"
                    ),
                )
            )
            cases.append(
                (
                    400,
                    "INVALID_REQUEST",
                    json.dumps({**valid, "history": [{"role": "assistant", "content": "x"}]}).encode(
                        "utf-8"
                    ),
                )
            )
            cases.append((400, "INVALID_REQUEST", json.dumps({**valid, "message": "  "}).encode("utf-8")))
            cases.append(
                (400, "INPUT_TOO_LONG", json.dumps({**valid, "message": "字" * 1001}).encode("utf-8"))
            )
            cases.append((400, "INVALID_REQUEST", json.dumps({**valid, "request_id": "not-a-uuid"}).encode("utf-8")))
            cases.append((400, "INVALID_REQUEST", b"{not json"))
            for status, code, body in cases:
                actual_status, text = raw_post(env, body)
                self.assertEqual(actual_status, status, text)
                self.assertEqual(json.loads(text)["error"]["code"], code)

            self.assertEqual(env.fake.chat_calls, 0)
            status, _ = raw_post(env, json.dumps(valid).encode("utf-8"), content_type="text/plain")
            self.assertEqual(status, 415)
            big = json.dumps({"padding": "x" * (128 * 1024 + 1)}).encode("utf-8")
            status, text = raw_post(env, big)
            self.assertEqual(status, 413)
            self.assertEqual(json.loads(text)["error"]["code"], "REQUEST_TOO_LARGE")

            accepted = env.post(valid)
            self.assertEqual(accepted.status, 200)
            self.assertEqual(env.fake.chat_calls, 1)

    def test_non_string_model_is_invalid_request(self):
        with make_env() as env:
            for model in ([], {}, 1, True, None):
                with self.subTest(model=model):
                    body = chat_body(rng(), rag_enabled=False)
                    body["model"] = model
                    status, text = raw_post(env, json.dumps(body).encode("utf-8"))
                    self.assertEqual(status, 400, text)
                    self.assertEqual(json.loads(text)["error"]["code"], "INVALID_REQUEST")
            self.assertEqual(env.fake.chat_calls, 0)

    def test_lone_surrogates_are_invalid_request(self):
        with make_env() as env:
            bodies = []
            for message in ("\ud800", "\udfff"):
                bodies.append(chat_body(rng(), rag_enabled=False, message=message))
            history_body = chat_body(rng(), rag_enabled=False, message="合法")
            history_body["history"] = [
                {"role": "user", "content": "\ud800"},
                {"role": "assistant", "content": "正常回复"},
            ]
            bodies.append(history_body)
            unknown_body = chat_body(rng(), rag_enabled=False, message="合法")
            unknown_body["\ud800"] = "unknown"
            bodies.append(unknown_body)
            for body in bodies:
                with self.subTest(body=body):
                    status, text = raw_post(env, json.dumps(body).encode("utf-8"))
                    self.assertEqual(status, 400, text)
                    self.assertEqual(json.loads(text)["error"]["code"], "INVALID_REQUEST")
            self.assertEqual(env.fake.chat_calls, 0)

            accepted = env.post(chat_body(rng(), rag_enabled=False, message="合法😀"))
            self.assertEqual(accepted.status, 200)
            self.assertEqual(env.fake.chat_calls, 1)

    def test_invalid_request_does_not_consume_uuid(self):
        with make_env() as env:
            request_id = rng()
            invalid = chat_body(request_id, rag_enabled=False)
            invalid["model"] = "other"
            first = env.post(invalid)
            self.assertEqual(first.status, 400)
            valid = env.post(chat_body(request_id, rag_enabled=False))
            self.assertEqual(valid.status, 200)
            self.assertEqual(env.fake.chat_calls, 1)

    def test_get_pages_and_unknown_paths(self):
        with make_env() as env:
            with urlopen(env.url + "/", timeout=5) as response:
                self.assertEqual(response.status, 200)
                self.assertIn("text/html", response.headers.get("Content-Type", ""))
            with urlopen(env.url + "/index.html", timeout=5) as response:
                self.assertEqual(response.status, 200)
                self.assertIn("text/html", response.headers.get("Content-Type", ""))
            with self.assertRaises(HTTPError) as context:
                urlopen(env.url + "/nope", timeout=5)
            self.assertEqual(context.exception.code, 404)

    def test_wrong_method_on_known_paths_is_405(self):
        with make_env() as env:
            host, port = env.server.server_address

            def call(method: str, path: str) -> tuple[int, str | None, dict]:
                connection = http.client.HTTPConnection(host, port, timeout=5)
                try:
                    connection.request(method, path)
                    reply = connection.getresponse()
                    body = reply.read().decode("utf-8")
                    allow = reply.getheader("Allow")
                    return reply.status, allow, json.loads(body)
                finally:
                    connection.close()

            status, allow, payload = call("GET", "/api/chat")
            self.assertEqual(status, 405)
            self.assertEqual(allow, "POST")
            self.assertEqual(payload["error"]["code"], "METHOD_NOT_ALLOWED")

            # 夹具环境默认只有 index.html；先放一个真实静态资源，验证"存在的资源用错方法"也是 405。
            (env.root / "web" / "capabilities.js").write_text(
                "window.Capabilities = {};\n", encoding="utf-8"
            )
            for path in ("/api/status", "/", "/index.html", "/capabilities.js"):
                status, allow, payload = call("POST", path)
                with self.subTest(path=path):
                    self.assertEqual(status, 405)
                    self.assertEqual(allow, "GET")
                    self.assertEqual(payload["error"]["code"], "METHOD_NOT_ALLOWED")

            # 未知路径仍是 404，不因方法不同而变成 405。
            for method in ("GET", "POST"):
                status, allow, _ = call(method, "/nope")
                self.assertEqual(status, 404, method)
                self.assertIsNone(allow)

    def test_static_asset_is_served_and_traversal_is_rejected(self):
        with make_env() as env:
            script = env.root / "web" / "segmentation.js"
            content = "window.Segmentation = {};\n"
            script.write_text(content, encoding="utf-8")
            (env.root / "web" / "notes.txt").write_text("未列入白名单", encoding="utf-8")
            with urlopen(env.url + "/segmentation.js", timeout=5) as response:
                self.assertEqual(response.status, 200)
                self.assertIn(
                    "text/javascript", response.headers.get("Content-Type", "")
                )
                self.assertEqual(response.headers.get("Cache-Control"), "no-store")
                self.assertEqual(response.read(), script.read_bytes())

            host, port = env.server.server_address

            def raw_get(path: str) -> tuple[int, str]:
                connection = http.client.HTTPConnection(host, port, timeout=5)
                try:
                    connection.request("GET", path)
                    reply = connection.getresponse()
                    body = reply.read().decode("utf-8")
                    return reply.status, body
                finally:
                    connection.close()

            for path in (
                "/app.yaml",
                "/../app.yaml",
                "/%2e%2e/app.yaml",
                "/..%2fapp.yaml",
                "/segmentation.js/",
                "/missing.js",
                "/notes.txt",
            ):
                status, _ = raw_get(path)
                self.assertEqual(status, 404, path)


class PromptTrimOrderTests(unittest.TestCase):
    """裁剪必须丢最早的回合；用按字符计数的预算器才能区分顺序。"""

    INSTRUCTION = "你是练习用的对话助手"
    MESSAGE = "我现在问的问题"
    OLD = [
        {"role": "user", "content": "很久以前的问题"},
        {"role": "assistant", "content": "很久以前的回答"},
    ]
    NEW = [
        {"role": "user", "content": "刚才的问题"},
        {"role": "assistant", "content": "刚才的回答"},
    ]

    @staticmethod
    def count(messages):
        return sum(len(message["content"]) for message in messages)

    def budget_for(self, history):
        background = app._compose_background(history, self.MESSAGE, "")
        return self.count([{"role": "user", "content": self.INSTRUCTION + "\n" + background}])

    def test_oldest_turn_is_dropped_and_newest_kept(self):
        budget = self.budget_for(self.NEW)
        snapshot = app.build_prompt(
            self.INSTRUCTION, self.OLD + self.NEW, self.MESSAGE, "", self.count, budget
        )
        self.assertEqual(snapshot.used_history, self.NEW)
        self.assertEqual(snapshot.removed_turns, 1)
        self.assertLessEqual(snapshot.token_count, budget)

    def test_many_turns_drops_exactly_the_leading_pairs(self):
        history = []
        for index in range(20):
            history.append({"role": "user", "content": f"历史问题{index}"})
            history.append({"role": "assistant", "content": f"历史回答{index}"})
        # 预算只够放最后一对
        budget = self.budget_for(history[-2:])
        snapshot = app.build_prompt(
            self.INSTRUCTION, history, self.MESSAGE, "", self.count, budget
        )
        self.assertEqual(snapshot.removed_turns, 19)
        self.assertEqual(snapshot.used_history, history[-2:])
        self.assertLessEqual(snapshot.token_count, budget)
        self.assertTrue(
            snapshot.background.startswith("user: 历史问题19"),
            "背景必须从保留下来的第一轮开始，不能残留被裁掉的内容",
        )


    def test_no_room_for_any_turn_raises(self):
        budget = self.budget_for([]) - 1
        with self.assertRaises(app.InputTooLongError):
            app.build_prompt(
                self.INSTRUCTION, self.OLD + self.NEW, self.MESSAGE, "", self.count, budget
            )


class SplitReplyTests(unittest.TestCase):
    def test_sentence_split_merges_overflow_into_third_segment(self):
        self.assertEqual(
            app.split_reply("甲。乙？丙！丁。"),
            ["甲。", "乙？", "丙！丁。"],
        )

    def test_marker_split_merges_overflow_into_third_segment(self):
        self.assertEqual(
            app.split_reply("甲<切分>乙<切分>丙<切分>丁"),
            ["甲", "乙", "丙丁"],
        )

    def test_legacy_closing_marker_is_stripped(self):
        self.assertEqual(app.split_reply("甲</切分>"), ["甲"])

    def test_blank_input_has_no_segments(self):
        self.assertEqual(app.split_reply("   \n  "), [])


class IndexCacheTests(unittest.TestCase):
    """索引按文件身份缓存：未变则复用，变了必须重读，且不能掩盖语料失效。"""

    def setUp(self):
        self.calls = {"count": 0}
        self.original = rag.load_index
        counter = self.calls
        original = self.original

        def counting(*args, **kwargs):
            counter["count"] += 1
            return original(*args, **kwargs)

        rag.load_index = counting

    def tearDown(self):
        rag.load_index = self.original

    def test_reuse_then_reload_on_change(self):
        with make_env() as env:
            self.assertTrue(env.runtime.get_status()["index"]["ready"])
            self.assertEqual(self.calls["count"], 1)

            env.runtime.get_status()
            self.assertEqual(self.calls["count"], 1, "文件未变时应复用缓存")

            # 聊天请求走的 freeze 也应命中同一份缓存
            env.post(chat_body(rng()))
            self.assertEqual(self.calls["count"], 1, "聊天请求不应重新加载索引")

            os.utime(env.config.index_path)  # 仅改 mtime 也要重读
            env.runtime.get_status()
            self.assertEqual(self.calls["count"], 2)

    def test_corpus_change_is_not_hidden_by_cache(self):
        with make_env() as env:
            self.assertTrue(env.runtime.get_status()["index"]["ready"])
            corpus = json.loads(env.config.corpus_path.read_text(encoding="utf-8"))
            corpus["items"][0]["text"] = corpus["items"][0]["text"] + "（改动）"
            env.config.corpus_path.write_text(
                json.dumps(corpus, ensure_ascii=False, indent=1), encoding="utf-8"
            )
            status = env.runtime.get_status()
            self.assertEqual(self.calls["count"], 2, "语料变化后必须重读索引")
            self.assertFalse(status["index"]["ready"])
            self.assertIn("索引不可用", status["index"]["reason"])

    def test_embedding_model_identity_change_bypasses_cache(self):
        # 重新 pull 同一个 tag 会换 digest：缓存必须失效，否则会拿旧向量继续检索，
        # 而索引其实已经与当前 Embedding 模型不匹配。
        with make_env() as env:
            self.assertTrue(env.runtime.get_status()["index"]["ready"])
            self.assertEqual(self.calls["count"], 1)

            other_digest = {
                "name": env.config.embedding_model,
                "digest": "f" * 64,
            }
            self.assertNotEqual(other_digest["digest"], EMBED_DIGEST)
            with self.assertRaises(rag.IndexStaleError):
                env.runtime.load_index(other_digest)
            self.assertEqual(self.calls["count"], 2, "digest 变化必须重读索引")

            other_name = {"name": "qwen3-embedding:other", "digest": EMBED_DIGEST}
            with self.assertRaises(rag.IndexStaleError):
                env.runtime.load_index(other_name)
            self.assertEqual(self.calls["count"], 3, "模型名变化必须重读索引")

    def test_raw_source_change_is_not_hidden_by_cache(self):
        # corpus.json / index.json 都没变，只有 raw/ 下的来源文件变了：
        # load_index 仍会用它做存在性与行数校验，缓存键必须覆盖到。
        with make_env() as env:
            self.assertTrue(env.runtime.get_status()["index"]["ready"])
            raw_file = env.config.raw_dir / "fixture_chat_01.txt"

            os.utime(raw_file)  # 只动 mtime 也应触发重读
            env.runtime.get_status()
            self.assertEqual(self.calls["count"], 2, "来源文件变化后必须重读索引")

            with raw_file.open("a", encoding="utf-8") as handle:  # 变长：仍然有效
                handle.write("\n补充一行。\n")
            self.assertTrue(env.runtime.get_status()["index"]["ready"])

            self.calls["count"] = 0
            raw_file.unlink()  # 来源消失：必须判定索引不可用
            status = env.runtime.get_status()
            self.assertGreaterEqual(self.calls["count"], 1, "来源文件被删不能被缓存掩盖")
            self.assertFalse(status["index"]["ready"])
            self.assertIn("不存在", status["index"]["reason"])


class IndexCacheLockIsolationTests(unittest.TestCase):
    """索引缓存的锁必须独立：tokenizer 预热占锁数秒时 /api/status 不能被拖住。"""

    def test_status_stays_fast_while_tokenizer_warmup_holds_lock(self):
        started = threading.Event()
        release = threading.Event()
        original = app.TokenBudgeter

        class SlowBudgeter:
            def __init__(self, model_dir):
                pass

            def warm_up(self):
                started.set()
                release.wait(10)

        app.TokenBudgeter = SlowBudgeter
        worker = None
        try:
            with make_env() as env:
                # 用未注入 FakeBudgeter 的 Runtime，才会真正走 TokenBudgeter 预热路径
                runtime = app.Runtime(env.config, client=env.runtime.client)
                worker = threading.Thread(target=runtime.get_budgeter, daemon=True)
                worker.start()
                self.assertTrue(started.wait(5), "预热线程应已进入加载")
                began = time.perf_counter()
                status = runtime.get_status()
                elapsed = time.perf_counter() - began
                release.set()
                self.assertTrue(status["index"]["ready"])
                self.assertLess(
                    elapsed,
                    1.0,
                    f"预热期间 /api/status 用了 {elapsed * 1000:.0f}ms，说明索引缓存与 tokenizer 仍在抢同一把锁",
                )
        finally:
            release.set()
            app.TokenBudgeter = original
            if worker is not None:
                worker.join(10)


class MalformedPayloadTests(unittest.TestCase):
    """畸形请求体只能拿到 4xx：校验路径不该被打成 5xx。"""

    BODIES = [
        b"",
        b"not json",
        b"{}",
        b"[]",
        b"null",
        b'"text"',
        b"123",
        b'{"request_id": null, "model": "base", "rag_enabled": false, "history": [], "message": "x"}',
        b'{"request_id": "not-a-uuid", "model": "base", "rag_enabled": false, "history": [], "message": "x"}',
        b'{"request_id": "3f2b8c1e-1111-4222-8333-444455556666", "model": "nope", "rag_enabled": false, "history": [], "message": "x"}',
        b'{"request_id": "3f2b8c1e-1111-4222-8333-444455556666", "model": "base", "rag_enabled": 1, "history": [], "message": "x"}',
        b'{"request_id": "3f2b8c1e-1111-4222-8333-444455556666", "model": "base", "rag_enabled": false, "history": [{"role": "system", "content": "x"}], "message": "x"}',
        b'{"request_id": "3f2b8c1e-1111-4222-8333-444455556666", "model": "base", "rag_enabled": false, "history": [null], "message": "x"}',
        b'{"request_id": "3f2b8c1e-1111-4222-8333-444455556666", "model": "base", "rag_enabled": false, "history": "x", "message": "x"}',
        b'{"request_id": "3f2b8c1e-1111-4222-8333-444455556666", "model": "base", "rag_enabled": false, "history": [], "message": "   "}',
        b'{"request_id": "3f2b8c1e-1111-4222-8333-444455556666", "model": "base", "rag_enabled": false, "history": [], "message": NaN}',
        b'{"request_id": "3f2b8c1e-1111-4222-8333-444455556666", "model": "base", "rag_enabled": false, "history": [], "message": "\\ud800"}',
        b'{"model": "base", "rag_enabled": false, "history": [], "message": "x"}',
    ]

    def test_bad_bodies_get_client_errors_only(self):
        with make_env() as env:
            for body in self.BODIES:
                status, text = raw_post(env, body)
                shown = body[:60].decode("utf-8", "replace")
                self.assertGreaterEqual(status, 400, f"{shown!r} 不该被接受（{status}）")
                self.assertLess(
                    status, 500, f"{shown!r} 被打成服务端错误 {status}：{text[:120]}"
                )
                self.assertIn("error", json.loads(text), shown)


class ServerErrorHandlingTests(unittest.TestCase):
    """客户端断开属预期（刷新/关标签页），不该刷堆栈；真 bug 必须照旧打印。"""

    def test_client_disconnect_is_silenced(self):
        with make_env() as env:
            captured = io.StringIO()
            try:
                raise ConnectionResetError("远程主机强迫关闭了一个现有的连接。")
            except ConnectionResetError:
                with contextlib.redirect_stderr(captured):
                    env.server.handle_error(None, ("127.0.0.1", 1))
            self.assertEqual(
                captured.getvalue(), "", "客户端断开不该打印 traceback"
            )

    def test_unexpected_error_is_still_reported(self):
        with make_env() as env:
            captured = io.StringIO()
            try:
                raise ValueError("真的有问题")
            except ValueError:
                with contextlib.redirect_stderr(captured):
                    env.server.handle_error(None, ("127.0.0.1", 1))
            output = captured.getvalue()
            self.assertIn("Traceback", output, "真异常必须保留堆栈")
            self.assertIn("ValueError", output)


class VersionTests(unittest.TestCase):
    """版本号唯一来源是 app.APP_VERSION；格式、状态字段、Server 头与 README 必须一致。"""

    def test_version_is_three_part_numeric(self):
        self.assertRegex(app.APP_VERSION, r"^\d+\.\d+\.\d+$")

    def test_status_exposes_the_version(self):
        with make_env() as env:
            self.assertEqual(env.runtime.get_status()["version"], app.APP_VERSION)

    def test_server_header_and_readme_match_version(self):
        with make_env() as env:
            with urlopen(env.url + "/api/status", timeout=5) as response:
                # BaseHTTPRequestHandler 会再追加 " Python/x.y.z"，这里只认前缀
                self.assertTrue(
                    response.headers.get("Server", "").startswith(
                        f"llm-demo/{app.APP_VERSION}"
                    ),
                    response.headers.get("Server"),
                )
        readme = (Path(__file__).resolve().parents[1] / "README.md").read_text(
            encoding="utf-8"
        )
        self.assertTrue(
            f"当前版本：v{app.APP_VERSION}" in readme,
            "README 顶部的版本行必须与 app.APP_VERSION 一致",
        )


class HeartbeatTests(unittest.TestCase):
    """生成期间必须发心跳注释行：代理或浏览器会把长时间无数据的流当成卡死。"""

    def test_slow_generation_emits_heartbeat_comment(self):
        original = app.HEARTBEAT_SECONDS
        app.HEARTBEAT_SECONDS = 0.15  # 只在测试里缩短，避免真等 15 秒
        try:
            with make_env() as env:
                env.fake.chat_chunks = ["一", "二", "三", "四"]
                env.fake.chat_delay = 0.3
                result = env.post(chat_body(rng(), rag_enabled=False), timeout=30)
                self.assertEqual(result.status, 200)
                self.assertIn(": heartbeat", result.text, "生成较慢时应当发心跳")
                # 心跳是注释行，不能影响正常事件解析
                types = [event["event"] for event in result.events]
                self.assertIn("request.completed", types)
        finally:
            app.HEARTBEAT_SECONDS = original


class LatchedErrorRecoveryTests(unittest.TestCase):
    """首次加载失败不能永久锁存：用户修好文件后无需重启服务就应恢复。"""

    def _runtime_without_injected_budgeter(self, env) -> "app.Runtime":
        return app.Runtime(env.config, client=env.runtime.client)

    def test_instruction_recovers_after_file_is_fixed(self):
        with make_env() as env:
            runtime = self._runtime_without_injected_budgeter(env)
            path = env.config.finetune_path
            good = path.read_bytes()

            path.write_bytes(b"[]")  # 空数组：load_instruction 拒绝
            with self.assertRaises(ValueError):
                runtime.get_instruction()

            path.write_bytes(good)
            self.assertEqual(
                runtime.get_instruction(),
                json.loads(good.decode("utf-8"))[0]["instruction"],
                "微调数据修好后仍沿用旧的失败结果",
            )

    def test_budgeter_failure_is_latched_on_purpose(self):
        # 与 instruction 相反：tokenizer 加载要数秒，失败结果有意锁存，
        # 否则每个请求都会重试一遍昂贵且注定失败的加载。
        with make_env() as env:
            runtime = self._runtime_without_injected_budgeter(env)
            original = app.TokenBudgeter
            attempts = {"count": 0}

            class FlakyBudgeter:
                def __init__(self, model_dir):
                    pass

                def warm_up(self):
                    attempts["count"] += 1
                    raise RuntimeError("tokenizer 文件读不到")

            app.TokenBudgeter = FlakyBudgeter
            try:
                for _ in range(3):
                    with self.assertRaises(RuntimeError):
                        runtime.get_budgeter()
                self.assertEqual(attempts["count"], 1, "锁存后不应重复尝试加载")
            finally:
                app.TokenBudgeter = original


class TotalTimingTests(unittest.TestCase):
    """总耗时必须从"受理"起算，不能把冻结准备时间藏起来。"""

    def test_total_ms_includes_preparation_time(self):
        with make_env() as env:
            original_freeze = env.runtime.freeze

            def slow_freeze(request):
                # Windows 计时器粒度约 15ms，sleep(0.3) 实际可能 296ms，断言留余量。
                time.sleep(0.4)
                return original_freeze(request)

            SLACK_MS = 300

            env.runtime.freeze = slow_freeze
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=False))
            self.assertEqual(result.status, 200)
            completed = one_payload(result, "request.completed")
            self.assertGreaterEqual(completed["total_ms"], SLACK_MS)
            log = env.log(request_id)
            self.assertGreaterEqual(log["timings"]["prepare_ms"], SLACK_MS)
            self.assertGreaterEqual(log["timings"]["total_ms"], SLACK_MS)
            # 首个事件的 elapsed_ms 也从受理时刻算起，而不是从建对象那刻。
            self.assertGreaterEqual(result.events[0]["data"]["elapsed_ms"], SLACK_MS)


class ErrorTimingTests(unittest.TestCase):
    def test_request_error_carries_real_total_ms(self):
        with make_env() as env:
            env.fake.chat_mode = "empty"
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=False))
            error = one_payload(result, "request.error")
            self.assertEqual(error["code"], "EMPTY_REPLY")
            self.assertIsInstance(error["total_ms"], int)
            self.assertGreaterEqual(error["total_ms"], 0)
            log = env.log(request_id)
            self.assertEqual(error["total_ms"], log["timings"]["total_ms"])
            # 日志里的 error 仍只有错误四要素，耗时统一看 timings。
            self.assertNotIn("total_ms", log["error"])


class TrimmingReportTests(unittest.TestCase):
    def test_response_completed_reports_removed_turns(self):
        with make_env() as env:
            request_id = rng()
            history = [
                {"role": "user", "content": "早先的问题"},
                {"role": "assistant", "content": "早先的回答"},
            ]
            result = env.post(
                chat_body(request_id, rag_enabled=False, history=history)
            )
            self.assertEqual(result.status, 200)
            completed = one_payload(result, "response.completed")
            self.assertIn("removed_turns", completed)
            self.assertEqual(completed["removed_turns"], 0)
            log = env.log(request_id)
            self.assertEqual(
                completed["removed_turns"], log["prompt"]["removed_turns"]
            )


class KeepAliveTests(unittest.TestCase):
    def test_chat_and_query_embedding_request_keep_alive(self):
        with make_env() as env:
            result = env.post(chat_body(rng()))
            self.assertEqual(result.status, 200)
            self.assertEqual(
                env.fake.chat_bodies[-1].get("keep_alive"), app.OLLAMA_KEEP_ALIVE
            )
            self.assertEqual(
                env.fake.embed_bodies[-1].get("keep_alive"), app.OLLAMA_KEEP_ALIVE
            )

    def test_keep_alive_is_not_part_of_generation_options(self):
        with make_env() as env:
            env.post(chat_body(rng()))
            options = env.fake.chat_bodies[-1].get("options", {})
            self.assertNotIn("keep_alive", options)
            self.assertEqual(options, env.runtime.config.generation_options())


class WarmUpTests(unittest.TestCase):
    def test_warm_up_prepares_budgeter_and_instruction(self):
        with make_env() as env:
            calls: list[str] = []
            env.runtime.get_budgeter = lambda: calls.append("budgeter")
            env.runtime.get_instruction = lambda: calls.append("instruction")
            app._warm_runtime(env.runtime)
            self.assertEqual(calls, ["budgeter", "instruction"])

    def test_warm_up_failure_does_not_raise(self):
        with make_env() as env:
            def boom():
                raise RuntimeError("tokenizer 缺失")

            env.runtime.get_budgeter = boom
            env.runtime.get_instruction = boom
            app._warm_runtime(env.runtime)


    def test_warm_up_preloads_embedding_model(self):
        with make_env() as env:
            env.fake.embed_bodies.clear()
            app._warm_runtime(env.runtime)
            self.assertTrue(env.fake.embed_bodies, "启动预热应加载 Embedding 模型")
            body = env.fake.embed_bodies[-1]
            self.assertEqual(body.get("model"), env.config.embedding_model)
            self.assertEqual(body.get("keep_alive"), app.OLLAMA_KEEP_ALIVE)

    def test_embedding_warm_up_failure_does_not_raise(self):
        with make_env() as env:
            def boom(*args, **kwargs):
                raise app.OllamaError("Ollama 未启动")

            env.runtime.client.embed = boom
            app._warm_runtime(env.runtime)  # 不应抛出

    def test_tokenizer_failure_does_not_skip_embedding_warm_up(self):
        with make_env() as env:
            def boom():
                raise RuntimeError("tokenizer 缺失")

            env.runtime.get_budgeter = boom
            env.fake.embed_bodies.clear()
            app._warm_runtime(env.runtime)
            self.assertTrue(
                env.fake.embed_bodies, "tokenizer 预热失败不该连带跳过 Embedding 预热"
            )


    def test_warm_up_preloads_base_chat_model(self):
        with make_env() as env:
            env.fake.preload_bodies.clear()
            app._warm_runtime(env.runtime)
            self.assertTrue(env.fake.preload_bodies, "启动预热应预载基座聊天模型")
            body = env.fake.preload_bodies[-1]
            self.assertEqual(body.get("model"), env.config.base_model)
            self.assertEqual(body.get("prompt"), "", "预载不该让模型真的生成内容")
            self.assertIs(body.get("stream"), False)
            self.assertEqual(body.get("keep_alive"), app.OLLAMA_KEEP_ALIVE)

    def test_chat_model_preload_failure_does_not_raise(self):
        with make_env() as env:
            def boom(*args, **kwargs):
                raise app.OllamaError("Ollama 未启动")

            env.runtime.client.preload = boom
            app._warm_runtime(env.runtime)  # 不应抛出


    def test_warm_up_skips_model_preload_while_a_request_is_active(self):
        # 有请求在受理/处理中时预热会与它抢 Ollama，实测让首条回复更慢：
        # generation 5405ms → 9484ms。此时必须跳过预热。
        with make_env() as env:
            env.fake.embed_bodies.clear()
            env.fake.preload_bodies.clear()
            reserved = str(uuid.uuid4())
            self.assertFalse(env.runtime.admission.busy())
            env.runtime.admission.reserve(reserved)
            try:
                self.assertTrue(env.runtime.admission.busy())
                app._warm_runtime(env.runtime)
            finally:
                env.runtime.admission.drop(reserved)
            self.assertEqual(env.fake.embed_bodies, [], "有请求在跑时不该预热 Embedding")
            self.assertEqual(env.fake.preload_bodies, [], "有请求在跑时不该预载聊天模型")
            self.assertFalse(env.runtime.admission.busy())


class WarmStateTests(unittest.TestCase):
    """预热状态要如实暴露：只有 loading 才让前端说“模型还在加载”。"""

    def test_idle_runtime_reports_ready(self):
        with make_env() as env:
            warmup = env.runtime.get_status()["warmup"]
            self.assertEqual(warmup["state"], "idle")
            self.assertTrue(warmup["ready"], "没跑过预热（idle）不该被当成还在加载")

    def test_loading_state_reports_not_ready(self):
        with make_env() as env:
            env.runtime.warm_state = "loading"
            warmup = env.runtime.get_status()["warmup"]
            self.assertEqual(warmup["state"], "loading")
            self.assertFalse(warmup["ready"])

    def test_warm_up_marks_state_ready_or_failed(self):
        with make_env() as env:
            app._warm_runtime(env.runtime)
            self.assertEqual(env.runtime.warm_state, "ready")
            def boom():
                raise RuntimeError("tokenizer 缺失")
            env.runtime.get_budgeter = boom
            env.runtime.get_instruction = boom
            app._warm_runtime(env.runtime)
            self.assertEqual(env.runtime.warm_state, "failed")


class StatusContractTests(unittest.TestCase):
    """/api/status 的字段集合契约：增删字段必须同步 SPEC 6.1 与前端。"""

    def test_top_level_keys_match_the_documented_set(self):
        with make_env() as env:
            payload = env.runtime.get_status()
        self.assertEqual(
            set(payload),
            {
                "version",
                "warmup",
                "ollama_ready",
                "models",
                "model_options",
                "index",
                "settings",
                "generation",
            },
            "字段集合变了：请同步 SPEC.md 6.1 的字段表与 web/index.html 的读取点",
        )

    def test_sub_objects_keep_their_documented_shape(self):
        with make_env() as env:
            payload = env.runtime.get_status()
        self.assertEqual(set(payload["warmup"]), {"state", "ready"})
        self.assertEqual(
            set(payload["index"]),
            {"ready", "reason", "topic_count", "item_count", "version"},
        )
        self.assertEqual(
            set(payload["settings"]),
            {"topic_k", "item_k", "min_item_score", "context_max_chars", "stage_min_ms"},
        )
        option = payload["model_options"][0]
        self.assertEqual(
            set(option),
            {
                "id",
                "label",
                "short_label",
                "name",
                "available",
                "digest",
                "experimental",
            },
        )


class BuildIndexCommandTests(unittest.TestCase):
    """app.py index 的入口此前没有任何自动化覆盖：成功、锁被占、缺 Embedding。"""

    def run_command(self, config):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = app.build_index_command(config)
        return code, out.getvalue(), err.getvalue()

    def test_writes_index_and_reports_counts(self):
        with make_env() as env:
            code, out, err = self.run_command(env.config)
            self.assertEqual(code, 0, err)
            self.assertIn("topic_count=", out)
            self.assertIn("item_count=", out)
            self.assertIn("dimension=", out)
            self.assertTrue(env.config.index_path.is_file())

    def test_refuses_while_another_process_holds_the_lock(self):
        with make_env() as env:
            lock = rag.ProcessLock(env.config.lock_path)
            lock.__enter__()
            try:
                code, _out, err = self.run_command(env.config)
            finally:
                lock.__exit__(None, None, None)
            self.assertEqual(code, 3)
            self.assertIn("建库失败", err)
            self.assertIn("服务运行期间拒绝重建索引", err)

    def test_reports_missing_embedding_model(self):
        with make_env() as env:
            env.fake.models = [
                model
                for model in env.fake.models
                if model["name"] != env.config.embedding_model
            ]
            code, _out, err = self.run_command(env.config)
            self.assertEqual(code, 2)
            self.assertIn("Embedding 模型", err)


class TimingConsistencyTests(unittest.TestCase):
    """日志里的阶段耗时关系：retrieval_ms 是聚合值，排他阶段之和不超 total_ms。"""

    def test_rag_on_timings_are_consistent(self):
        with make_env() as env:
            # 让 Embedding 真的花时间：否则 query_embedding_ms 也是 0，
            # 下面那条 >= 断言会变成 0 >= 0 的空转（这条用例第一版就栽在这里）。
            env.fake.embed_delay = 0.05
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=True))
            self.assertEqual(result.status, 200)
            timings = env.log(request_id)["timings"]
            self.assertIsInstance(timings.get("retrieval_ms"), int)
            self.assertGreaterEqual(
                timings.get("query_embedding_ms", 0),
                40,
                "假上游被拖慢后，Embedding 耗时应可见（否则本用例没有意义）",
            )
            self.assertGreaterEqual(
                timings["retrieval_ms"],
                timings["query_embedding_ms"],
                "retrieval_ms 是整段检索耗时，不能小于其中的 Embedding 耗时",
            )
            exclusive = sum(
                timings.get(key, 0)
                for key in ("prepare_ms", "retrieval_ms", "prompt_ms", "generation_ms")
            )
            self.assertLessEqual(
                exclusive, timings["total_ms"], "排他阶段之和不能超过 total_ms"
            )

    def test_rag_off_has_no_retrieval_timings(self):
        with make_env() as env:
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=False))
            self.assertEqual(result.status, 200)
            timings = env.log(request_id)["timings"]
            self.assertNotIn("retrieval_ms", timings)
            self.assertNotIn("query_embedding_ms", timings)
            exclusive = timings.get("prepare_ms", 0) + timings.get("prompt_ms", 0) + timings.get("generation_ms", 0)
            self.assertLessEqual(exclusive, timings["total_ms"])


class HistoryLimitTests(unittest.TestCase):
    """历史上限是产品约定：条数与单条码点都必须是代码里那个常量在生效。"""

    def history(self, items, content="hi"):
        return [
            {"role": "user" if index % 2 == 0 else "assistant", "content": content}
            for index in range(items)
        ]

    def test_exactly_max_items_is_accepted(self):
        with make_env() as env:
            result = env.post(
                chat_body(rng(), rag_enabled=False, history=self.history(app.MAX_HISTORY_ITEMS))
            )
            self.assertEqual(result.status, 200)

    def test_one_item_over_the_limit_is_rejected(self):
        with make_env() as env:
            result = env.post(
                chat_body(
                    rng(), rag_enabled=False, history=self.history(app.MAX_HISTORY_ITEMS + 2)
                )
            )
            self.assertEqual(result.status, 400)
            self.assertIn(str(app.MAX_HISTORY_ITEMS), result.payload["error"]["message"])

    def test_single_history_content_at_the_codepoint_limit(self):
        with make_env() as env:
            at_limit = "a" * app.MAX_HISTORY_CODEPOINTS
            ok = env.post(
                chat_body(
                    rng(),
                    rag_enabled=False,
                    history=[{"role": "user", "content": at_limit}, {"role": "assistant", "content": "ok"}],
                )
            )
            self.assertEqual(ok.status, 200)
            over = env.post(
                chat_body(
                    rng(),
                    rag_enabled=False,
                    history=[
                        {"role": "user", "content": "a" * (app.MAX_HISTORY_CODEPOINTS + 1)},
                        {"role": "assistant", "content": "ok"},
                    ],
                )
            )
            self.assertEqual(over.status, 400)
            self.assertIn("过长", over.payload["error"]["message"])

    def test_limits_match_the_spec_numbers(self):
        # SPEC 第 218 行：history 最多 40 条、每条最多 2000 个 Unicode 码点。
        # 上面几条用的是"相对常量"断言，常量本身被改时它们会跟着变、抓不到；
        # 所以这里把文档承诺的数值钉死，改值必须同时改 SPEC 与这里。
        self.assertEqual(app.MAX_HISTORY_ITEMS, 40)
        self.assertEqual(app.MAX_HISTORY_CODEPOINTS, 2000)

    def test_keep_alive_value_is_the_documented_thirty_minutes(self):
        # 现有用例只能证明"请求里带的就是这个常量"，改值本身没人看；
        # README 与 AGENTS 写的是 30 分钟，这里把值钉住。
        self.assertEqual(app.OLLAMA_KEEP_ALIVE, "30m")


class DocumentedLimitTests(unittest.TestCase):
    """SPEC 写明的数值必须与代码一致，且前端那份副本不能和 Python 漂移。"""

    def test_numbers_match_the_spec(self):
        # SPEC：message 最多 1000 码点（第 6 节请求校验）、请求体上限 128 KiB（413）、
        # 每 15 秒无业务输出发心跳（第 7 节）。改这些值必须同时改 SPEC 与这里。
        self.assertEqual(app.MAX_MESSAGE_CODEPOINTS, 1000)
        self.assertEqual(app.MAX_BODY_BYTES, 128 * 1024)
        self.assertEqual(app.HEARTBEAT_SECONDS, 15)

    def test_frontend_copy_of_the_message_limit_does_not_drift(self):
        html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(
            encoding="utf-8"
        )
        match = re.search(r"const MAX_MESSAGE_CODEPOINTS = (\d+);", html)
        self.assertIsNotNone(match, "页面里找不到 MAX_MESSAGE_CODEPOINTS 常量")
        self.assertEqual(
            int(match.group(1)),
            app.MAX_MESSAGE_CODEPOINTS,
            "页面的码点上限与后端不一致：用户会被允许输入后端必然拒绝的长度",
        )
        # 页面上还硬编码了两处显示文案，同样不能漂移。
        limit = app.MAX_MESSAGE_CODEPOINTS
        self.assertIn(f"{limit} 码点以内", html)
        self.assertIn(f"0/{limit}", html)

    def test_body_size_limit_is_enforced_at_the_boundary(self):
        with make_env() as env:
            over = b"{" + b" " * app.MAX_BODY_BYTES + b"}"
            status, text = raw_post(env, over)
            self.assertEqual(status, 413)
            self.assertIn("128 KiB", text)
            prefix, suffix = b'{"pad": "', b'"}'
            pad = app.MAX_BODY_BYTES - len(prefix) - len(suffix)
            at_limit = prefix + b"a" * pad + suffix
            self.assertEqual(len(at_limit), app.MAX_BODY_BYTES)
            status, _text = raw_post(env, at_limit)
            self.assertEqual(status, 400, "正好等于上限时不该按 413 拒绝，而是走 JSON 校验")


class HistoryCommitRuleTests(unittest.TestCase):
    """SPEC 第 306 行：只有收到 request.completed 才把本轮加入成功历史。

    这条规则靠“唯一调用点在 request.completed 分支里”保证；前端没有 DOM 测试，
    所以这里直接检查页面源码里的调用位置，防止以后有人把它挪到 response.completed。
    """

    def setUp(self):
        self.html = (Path(__file__).resolve().parents[1] / "web" / "index.html").read_text(
            encoding="utf-8"
        )

    def test_commit_history_is_only_called_inside_request_completed(self):
        calls = [index for index in range(len(self.html)) if self.html.startswith("commitHistory(", index)]
        self.assertEqual(len(calls), 2, f"期望一处定义加一处调用，实际 {len(calls)} 处")

        # 调用点可能出现在定义之前（函数提升），所以按"是否带 function 前缀"区分。
        definitions = [c for c in calls if self.html[max(0, c - 9) : c].endswith("function ")]
        self.assertEqual(len(definitions), 1, "应恰有一处 commitHistory 定义")

        start = self.html.find("case 'request.completed':")
        self.assertGreater(start, 0, "页面里找不到 request.completed 分支")
        end = self.html.find("case '", start + len("case 'request.completed':"))
        self.assertGreater(end, start, "定位不到 request.completed 分支的结束位置")

        inside = [c for c in calls if start < c < end]
        self.assertEqual(
            inside,
            [c for c in calls if c not in definitions],
            "commitHistory 只能在 request.completed 分支内调用；"
            "挪到 response.completed 会把失败轮也写进历史",
        )

    def test_commit_requires_completed_segments(self):
        start = self.html.find("function commitHistory(run) {")
        self.assertGreater(start, 0, "找不到 commitHistory 定义")
        body = self.html[start : start + 600]
        self.assertIn("run.committed", body)
        self.assertIn("run.data.completed", body)
        self.assertIn("segments", body)


@unittest.skipUnless(os.name == "nt", "run.ps1 只在 Windows 可用")
class RunScriptTests(unittest.TestCase):
    """统一入口的预期内失败要一行说清，不能打 PowerShell 的 ValidateSet 长错误。"""

    def run_script(self, *args):
        script = Path(__file__).resolve().parents[1] / "run.ps1"
        return subprocess.run(
            ["powershell", "-NoProfile", "-File", str(script), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )

    def test_unknown_action_prints_one_line_and_exits_nonzero(self):
        completed = self.run_script("-Action", "bogus")
        self.assertNotEqual(completed.returncode, 0, "非法 -Action 必须非零退出")
        lines = [
            line
            for line in (completed.stdout + completed.stderr).splitlines()
            if line.strip()
        ]
        self.assertEqual(len(lines), 1, f"预期一行提示，实际：{lines}")
        self.assertIn("check, finetune, index, serve", lines[0])
        self.assertNotIn("CategoryInfo", completed.stdout + completed.stderr)


    def test_missing_venv_prints_one_line(self):
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp) / "run.ps1"
            copy.write_bytes(
                (Path(__file__).resolve().parents[1] / "run.ps1").read_bytes()
            )
            completed = subprocess.run(
                ["powershell", "-NoProfile", "-File", str(copy), "-Action", "check"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        output = completed.stdout + completed.stderr
        self.assertEqual(completed.returncode, 1, output)
        lines = [line for line in output.splitlines() if line.strip()]
        self.assertEqual(len(lines), 1, f"预期一行提示，实际：{lines}")
        self.assertIn(".venv", lines[0])
        self.assertNotIn("CategoryInfo", output)

    def test_script_has_no_throw_statements(self):
        text = (Path(__file__).resolve().parents[1] / "run.ps1").read_text(
            encoding="utf-8-sig"
        )
        offenders = [
            line.strip()
            for line in text.splitlines()
            if line.strip().startswith("throw ")
        ]
        self.assertEqual(
            offenders,
            [],
            "run.ps1 不要用 throw：会打出 PowerShell 长错误，"
            "预期内失败请用一行 Write-Host + 退出码",
        )


class StdioEncodingTests(unittest.TestCase):
    """Windows 控制台多为 GBK：输出含 emoji 时不能崩成 traceback。"""

    def run_with_cp936(self, snippet):
        env = dict(os.environ, PYTHONIOENCODING="cp936")
        return subprocess.run(
            [sys.executable, "-c", snippet],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=False,
            env=env,
        )

    def test_app_hardens_stdout(self):
        completed = self.run_with_cp936(
            "import app; app._harden_stdio(); print('emoji', '\U0001f600')"
        )
        stderr = completed.stderr.decode("utf-8", "replace")
        self.assertEqual(completed.returncode, 0, stderr)
        self.assertNotIn("UnicodeEncodeError", stderr)

    def test_check_data_hardens_stdout(self):
        completed = self.run_with_cp936(
            "import check_data; check_data._harden_stdio(); print('emoji', '\U0001f600')"
        )
        stderr = completed.stderr.decode("utf-8", "replace")
        self.assertEqual(completed.returncode, 0, stderr)
        self.assertNotIn("UnicodeEncodeError", stderr)

    def test_without_hardening_the_same_print_fails(self):
        # 对照组：证明上面两条不是因为 cp936 恰好能编码 emoji。
        completed = self.run_with_cp936("print('emoji', '\U0001f600')")
        self.assertNotEqual(completed.returncode, 0)
        self.assertIn("UnicodeEncodeError", completed.stderr.decode("utf-8", "replace"))


    def test_import_scripts_harden_stdout(self):
        # 只对 bake 做动态验证：merge_lora 会 import torch，为一行加固逻辑付十几秒不划算。
        snippet = (
            "import importlib.util;"
            "from pathlib import Path;"
            "spec=importlib.util.spec_from_file_location('bake',"
            " Path('tools/ollama_import/bake_merged_gguf.py'));"
            "m=importlib.util.module_from_spec(spec);"
            "spec.loader.exec_module(m);"
            "m._harden_stdio();"
            "print('wrote', '\U0001f600.gguf')"
        )
        completed = self.run_with_cp936(snippet)
        stderr = completed.stderr.decode("utf-8", "replace")
        self.assertEqual(completed.returncode, 0, stderr)
        self.assertNotIn("UnicodeEncodeError", stderr)

    def test_import_scripts_define_and_call_harden_stdio(self):
        for relative in (
            "tools/ollama_import/merge_lora.py",
            "tools/ollama_import/bake_merged_gguf.py",
        ):
            text = (Path(__file__).resolve().parents[1] / relative).read_text(
                encoding="utf-8"
            )
            self.assertIn("def _harden_stdio()", text, relative)
            self.assertEqual(
                text.count("_harden_stdio()"),
                2,
                f"{relative} 应有一处定义 + main() 里一处调用",
            )


class FrontendModuleContractTests(unittest.TestCase):
    """页面里 `Module.member` 的每个调用，都必须在对应模块文件里有定义。

    这类错误在浏览器里是运行时 TypeError，而前端没有 DOM 测试，只能靠源码检查兜住。
    """

    MODULES = {
        "Capabilities": "web/capabilities.js",
        "Protocol": "web/protocol.js",
        "Segmentation": "web/segmentation.js",
    }

    def test_every_used_member_is_defined(self):
        root = Path(__file__).resolve().parents[1]
        html = (root / "web" / "index.html").read_text(encoding="utf-8")
        for module, relative in self.MODULES.items():
            source = (root / relative).read_text(encoding="utf-8")
            used = sorted(set(re.findall(module + r"\.([A-Za-z_][A-Za-z0-9_]*)", html)))
            self.assertTrue(used, f"页面没有用到 {module}？")
            defined = set()
            defined |= set(re.findall(r"function\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", source))
            defined |= set(re.findall(r"class\s+([A-Za-z_][A-Za-z0-9_]*)", source))
            defined |= set(re.findall(r"(?:const|let|var)\s+([A-Za-z_][A-Za-z0-9_]*)\s*=", source))
            missing = [name for name in used if name not in defined]
            self.assertEqual(
                missing,
                [],
                f"页面调用了 {module}.{missing}，但 {relative} 里没有定义"
                "（浏览器会在运行时抛 TypeError）",
            )


class ErrorBodyContractTests(unittest.TestCase):
    """错误体形状是契约：request_id 回显、error 含 code/message/retryable 三键且类型固定。"""

    def assert_error_body(self, result, status, code, request_id=None):
        self.assertEqual(result.status, status)
        payload = result.payload
        self.assertIsNotNone(payload, "错误响应必须是 JSON")
        self.assertEqual(set(payload), {"request_id", "error"}, f"{code}: 顶层键")
        self.assertEqual(payload["request_id"], request_id, f"{code}: request_id 应回显")
        self.assertEqual(set(payload["error"]), {"code", "message", "retryable"}, code)
        self.assertEqual(payload["error"]["code"], code)
        self.assertIsInstance(payload["error"]["message"], str)
        self.assertTrue(payload["error"]["message"], f"{code}: message 不能为空")
        self.assertIsInstance(payload["error"]["retryable"], bool)

    def test_capability_errors_follow_the_contract(self):
        with make_env() as env:
            request_id = rng()
            (env.root / "knowledge_base" / "index.json").unlink()
            self.assert_error_body(
                env.post(chat_body(request_id, rag_enabled=True)), 503, "INDEX_NOT_READY", request_id
            )

    def test_stale_index_error_body(self):
        with make_env() as env:
            request_id = rng()
            env.rewrite_corpus(
                lambda corpus: corpus["items"][0].__setitem__("text", "改动后的内容。")
            )
            self.assert_error_body(
                env.post(chat_body(request_id, rag_enabled=True)), 503, "INDEX_STALE", request_id
            )

    def test_missing_model_error_body(self):
        with make_env() as env:
            request_id = rng()
            env.fake.models = []
            self.assert_error_body(
                env.post(chat_body(request_id, rag_enabled=False)), 503, "MODEL_NOT_READY", request_id
            )

    def test_busy_error_body_is_retryable(self):
        with make_env() as env:
            env.runtime.admission.reserve(rng())
            try:
                request_id = rng()
                result = env.post(chat_body(request_id, rag_enabled=False))
                self.assert_error_body(result, 409, "CHAT_BUSY", request_id)
                self.assertTrue(result.payload["error"]["retryable"], "CHAT_BUSY 应可重试")
            finally:
                env.runtime.admission._active_id = None

    def test_validation_error_echoes_request_id_when_known(self):
        with make_env() as env:
            request_id = rng()
            body = chat_body(request_id, rag_enabled=False)
            body["message"] = "   "
            result = env.post(body)
            self.assert_error_body(result, 400, "INVALID_REQUEST", request_id)
            # 没有合法 request_id 时该字段必须是 null（SPEC：无合法 request_id 时为 null）
            broken = raw_post(env, b"{ not json")
            self.assertEqual(json.loads(broken[1])["request_id"], None)


class DemoPrivacyScanTests(unittest.TestCase):
    """README 承诺 demo/ 是“自编、无隐私”：用正则持续保证这个说法。

    扫的是 demo/ 下全部 JSON/文本：手机号、身份证、email、非回环 IPv4、外链。
    命中即失败——演示语料里不该出现任何真实联系方式或外部地址。
    """

    PATTERNS = {
        "手机号": r"(?<!\d)1[3-9]\d{9}(?!\d)",
        "身份证": r"(?<!\d)\d{17}[0-9Xx](?!\d)",
        "email": r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}",
        "IPv4 非回环": r"(?<![\d.])(?!127\.)(?!0\.)(?!255\.)(?:\d{1,3}\.){3}\d{1,3}(?![\d.])",
        "http 外链": r"https?://(?!127\.0\.0\.1|localhost)",
    }

    def test_demo_corpus_has_no_private_or_external_data(self):
        root = Path(__file__).resolve().parents[1] / "demo"
        scanned = 0
        violations = []
        for path in sorted(root.rglob("*")):
            if not path.is_file() or path.suffix not in {
                ".json", ".md", ".txt", ".yaml", ".yml", ".js", ".py"
            }:
                continue
            scanned += 1
            text = path.read_text(encoding="utf-8", errors="replace")
            for label, pattern in self.PATTERNS.items():
                for match in re.finditer(pattern, text):
                    violations.append(
                        f"{label}: {path.relative_to(root.parent)} -> {match.group(0)[:50]}"
                    )
        self.assertGreaterEqual(scanned, 4, "demo/ 下应至少有 4 个文本文件")
        self.assertEqual(
            violations,
            [],
            "演示语料命中了隐私/外部地址规则：" + "; ".join(violations[:8]),
        )


class EmbeddingFailureMidflightTests(unittest.TestCase):
    """RAG 开着但 Embedding 在受理后失败：走流内错误，不崩线程、不进聊天、锁要释放。"""

    def test_embed_500_maps_to_stream_error_and_releases_lock(self):
        with make_env() as env:
            env.fake.embed_mode = "error"
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=True))
            self.assertEqual(result.status, 200)
            events = names(result)
            self.assertIn("retrieval.started", events)
            self.assertNotIn("topics.ranked", events, "Embedding 失败后不应再排主题")
            self.assertNotIn("response.started", events)
            error = one_payload(result, "request.error")
            # 假上游回 500，_classify_http_error 归类为 OllamaUnavailableError，
            # 进而映射成 OLLAMA_UNAVAILABLE（retryable=False）。
            self.assertEqual(error["code"], "OLLAMA_UNAVAILABLE")
            self.assertEqual(error["stage"], "query_embedding")
            self.assertFalse(error["retryable"])
            log = env.log(request_id)
            self.assertEqual(log["terminal"], "error")
            self.assertTrue(log["timings"].get("total_ms") is not None)

    def test_lock_is_released_after_embed_failure(self):
        with make_env() as env:
            env.fake.embed_mode = "error"
            first = env.post(chat_body(rng(), rag_enabled=True))
            self.assertEqual(first.status, 200)
            self.assertIn("request.error", names(first))
            # 客户端收到 request.error 时服务端可能还在 finally 收尾，
            # 所以这里等锁释放，而不是断言"此刻一定已释放"。
            self.assertTrue(
                wait_for(lambda: not env.runtime.admission.busy(), timeout=5),
                "失败后锁必须释放",
            )
            # 第二条应能正常受理（用另一轮把 embed 修好）
            env.fake.embed_mode = "fixture"
            second = env.post(chat_body(rng(), rag_enabled=True))
            self.assertEqual(second.status, 200)
            self.assertEqual(names(second)[-1], "request.completed")

    def test_embed_dimension_mismatch_is_stream_error(self):
        with make_env() as env:
            env.fake.embed_mode = "dim"
            result = env.post(chat_body(rng(), rag_enabled=True))
            error = one_payload(result, "request.error")
            self.assertEqual(error["code"], "EMBEDDING_INVALID")
            self.assertEqual(error["stage"], "query_embedding")


class LogEvidenceIntegrityTests(unittest.TestCase):
    """运行记录是证据：进程重启后同一 request_id 不能再受理，否则 os.replace 会抹掉上一轮。"""

    def test_existing_log_record_rejects_the_same_request_id(self):
        with make_env() as env:
            request_id = rng()
            first = env.post(chat_body(request_id, rag_enabled=False, message="第一次请求"))
            self.assertEqual(first.status, 200)
            path = env.log_path(request_id)
            before = path.read_bytes()

            # 模拟进程重启：内存里的已受理 id 全部丢失
            env.runtime.admission._recent_set.clear()
            env.runtime.admission._recent.clear()

            second = env.post(chat_body(request_id, rag_enabled=False, message="重启后同 id"))
            self.assertEqual(second.status, 409)
            self.assertEqual(second.payload["error"]["code"], "DUPLICATE_REQUEST")
            self.assertEqual(second.payload["request_id"], request_id)
            self.assertEqual(path.read_bytes(), before, "旧运行记录不能被覆盖")
            self.assertIn("新的 request_id", second.payload["error"]["message"])

    def test_new_request_id_still_works_after_that_rejection(self):
        with make_env() as env:
            used = rng()
            self.assertEqual(env.post(chat_body(used, rag_enabled=False)).status, 200)
            env.runtime.admission._recent_set.clear()
            second = env.post(chat_body(used, rag_enabled=False))
            self.assertEqual(second.status, 409)
            fresh = env.post(chat_body(rng(), rag_enabled=False))
            self.assertEqual(fresh.status, 200, "换成新 id 必须能正常受理")
            self.assertEqual(names(fresh)[-1], "request.completed")


class LogInvariantTests(unittest.TestCase):
    """运行记录的不变量：真实 HTTP 路径产出，而不是只靠 logger 单测。

    覆盖 RAG 开/关两种形态的字段契约、耗时账目、分段与原文一致、裁剪计数自洽。
    """

    def fetch_log(self, env, rag_enabled, history=None, message="不变量检查"):
        request_id = rng()
        result = env.post(chat_body(request_id, rag_enabled=rag_enabled, history=history or [], message=message))
        self.assertEqual(result.status, 200)
        self.assertEqual(names(result)[-1], "request.completed")
        return env.log(request_id)

    def assert_common_invariants(self, log):
        timings = log["timings"]
        self.assertEqual(log["schema_version"], 1)
        self.assertEqual(log["terminal"], "completed")
        self.assertIsInstance(timings["prepare_ms"], int)
        self.assertIsInstance(timings["total_ms"], int)
        exclusive = sum(
            timings.get(key, 0)
            for key in ("prepare_ms", "retrieval_ms", "prompt_ms", "generation_ms")
        )
        self.assertLessEqual(exclusive, timings["total_ms"])
        joined = "".join(log["segments"]).strip()
        stripped = log["raw_answer"].replace("<切分>", "").replace("</切分>", "").strip()
        self.assertEqual(joined, stripped, "segments 拼接必须等于去掉标记后的原文")
        prompt = log["prompt"]
        self.assertEqual(
            len(log["request"]["history"]) - len(prompt["used_history"]),
            2 * prompt["removed_turns"],
            "removed_turns 必须与被裁掉的历史条数自洽",
        )

    def test_rag_on_log_invariants(self):
        with make_env() as env:
            log = self.fetch_log(env, rag_enabled=True)
            self.assert_common_invariants(log)
            self.assertEqual(len(log["topics"]), 5)
            self.assertTrue(log["query"])
            self.assertTrue(log["items"])
            self.assertLessEqual(len(log["context"]), 600)
            self.assertLessEqual(set(log["selected_ids"]), {item["id"] for item in log["items"]})
            self.assertIn(log["context"], log["prompt"]["background"])

    def test_rag_off_log_invariants(self):
        with make_env() as env:
            log = self.fetch_log(env, rag_enabled=False)
            self.assert_common_invariants(log)
            self.assertIsNone(log["query"])
            self.assertEqual(log["topics"], [])
            self.assertEqual(log["items"], [])
            self.assertEqual(log["selected_ids"], [])
            self.assertEqual(log["context"], "")
            self.assertNotIn("retrieval_ms", log["timings"])

    def test_history_trimming_is_reported_in_the_log(self):
        with make_env() as env:
            history = []
            for index in range(3):
                history += [
                    {"role": "user", "content": f"历史问题{index}"},
                    {"role": "assistant", "content": f"历史回答{index}"},
                ]
            log = self.fetch_log(env, rag_enabled=False, history=history)
            self.assert_common_invariants(log)


    def test_duration_clock_is_high_resolution(self):
        # Windows 上 time.monotonic() 粒度约 15.6ms（实测 2 万次调用零增量），
        # 用它算耗时会量化成 0/15/31ms，prepare_ms 甚至随机缺失。必须用 perf_counter。
        root = Path(__file__).resolve().parents[1]
        for relative in ("app.py", "ollama_client.py"):
            text = (root / relative).read_text(encoding="utf-8")
            # 跳过注释行：注释里提到这个函数名是允许的。
            code = "\n".join(
                line for line in text.splitlines() if not line.strip().startswith("#")
            )
            self.assertFalse(
                "time.monotonic()" in code,
                f"{relative} 里不要用 time.monotonic() 量耗时（Windows 粒度 15.6ms）",
            )
            self.assertIn("time.perf_counter()", text)
        distinct = len({time.perf_counter() for _ in range(200)})
        self.assertGreater(distinct, 50, "perf_counter 分辨率异常")


class FailureAndConcurrencyTests(unittest.TestCase):
    def test_a14_empty_reply(self):
        with make_env() as env:
            env.fake.chat_mode = "empty"
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=False))
            self.assertEqual(result.status, 200)
            self.assertEqual(names(result)[-1], "request.error")
            error = one_payload(result, "request.error")
            self.assertEqual(error["code"], "EMPTY_REPLY")
            self.assertEqual(error["stage"], "generation")
            self.assertNotIn("response.completed", names(result))
            self.assertEqual(env.log(request_id)["terminal"], "error")

    def test_a14_length_limit_keeps_partial_but_fails(self):
        with make_env() as env:
            env.fake.chat_mode = "length"
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=False))
            self.assertEqual(names(result)[-1], "request.error")
            deltas = "".join(payload["text"] for payload in payloads(result, "response.delta"))
            self.assertEqual(deltas, "部分回复")
            error = one_payload(result, "request.error")
            self.assertEqual(error["code"], "GENERATION_TRUNCATED")
            self.assertNotIn("response.completed", names(result))
            log = env.log(request_id)
            self.assertEqual(log["raw_answer"], "部分回复")
            self.assertEqual(log["segments"], [])
            self.assertEqual(log["terminal"], "error")

    def test_a14_missing_done_and_http_error_and_error_chunk(self):
        with make_env() as env:
            env.fake.chat_mode = "no_done"
            result = env.post(chat_body(rng(), rag_enabled=False))
            self.assertEqual(one_payload(result, "request.error")["code"], "UPSTREAM_DISCONNECTED")
            self.assertNotIn("response.completed", names(result))

        with make_env() as env:
            env.fake.chat_mode = "http_error"
            result = env.post(chat_body(rng(), rag_enabled=False))
            self.assertEqual(one_payload(result, "request.error")["code"], "OLLAMA_UNAVAILABLE")

        with make_env() as env:
            env.fake.chat_mode = "error_chunk"
            result = env.post(chat_body(rng(), rag_enabled=False))
            self.assertEqual(one_payload(result, "request.error")["code"], "UPSTREAM_DISCONNECTED")

    def test_a14_timeout_releases_lock(self):
        with make_env(read_timeout_s=0.4, request_timeout_s=2.0) as env:
            env.fake.chat_mode = "hang"
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=False), timeout=10)
            self.assertEqual(result.status, 200)
            error = one_payload(result, "request.error")
            self.assertEqual(error["code"], "UPSTREAM_TIMEOUT")
            self.assertTrue(error["retryable"])
            env.fake.chat_mode = "fast"
            second = env.post(chat_body(rng(), rag_enabled=False))
            self.assertEqual(second.status, 200)
            self.assertIn("request.completed", names(second))

    def test_input_too_long_before_generation(self):
        with make_env(prompt_max_tokens=5) as env:
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=False))
            self.assertEqual(names(result)[-1], "request.error")
            error = one_payload(result, "request.error")
            self.assertEqual(error["code"], "INPUT_TOO_LONG")
            self.assertEqual(error["stage"], "prompt")
            self.assertNotIn("memory.selected", names(result))
            self.assertEqual(env.fake.chat_calls, 0)

    def test_a07_empty_selection_still_generates(self):
        with make_env(min_item_score=1.0) as env:
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=True))
            self.assertEqual(result.status, 200)
            memory = one_payload(result, "memory.selected")
            self.assertEqual(memory["selected_ids"], [])
            self.assertEqual(memory["context"], "")
            self.assertIn("response.completed", names(result))
            self.assertIn("request.completed", names(result))
            self.assertEqual(env.fake.chat_calls, 1)
            log = env.log(request_id)
            self.assertEqual(log["selected_ids"], [])
            self.assertFalse(log["prompt"]["background"].startswith("检索记忆"))

    def test_a15_duplicate_request_id_generates_once(self):
        with make_env() as env:
            request_id = rng()
            first = env.post(chat_body(request_id, rag_enabled=False))
            self.assertEqual(first.status, 200)
            second = env.post(chat_body(request_id, rag_enabled=False))
            self.assertEqual(second.status, 409)
            self.assertEqual(second.payload["error"]["code"], "DUPLICATE_REQUEST")
            self.assertEqual(env.fake.chat_calls, 1)

    def test_a15_concurrent_second_request_is_busy(self):
        with make_env() as env:
            env.fake.chat_delay = 0.4
            env.fake.chat_chunks = ["一", "二", "三"]
            first_result = {}
            thread = threading.Thread(
                target=lambda: first_result.update(
                    result=env.post(chat_body(rng(), rag_enabled=False), timeout=15)
                )
            )
            thread.start()
            self.assertTrue(wait_for(lambda: env.fake.chat_calls == 1, timeout=5))
            second = env.post(chat_body(rng(), rag_enabled=False))
            self.assertEqual(second.status, 409)
            self.assertEqual(second.payload["error"]["code"], "CHAT_BUSY")
            error = second.payload["error"]
            self.assertIn("重试", error["message"])
            self.assertTrue(error["retryable"])
            thread.join(timeout=15)
            self.assertEqual(first_result["result"].status, 200)
            self.assertEqual(env.fake.chat_calls, 1)

    def test_a18_log_write_failure_does_not_hide_reply(self):
        with make_env() as env:
            (env.root / "output").mkdir()
            (env.root / "output" / "demo_runs").write_text("not a directory", encoding="utf-8")
            request_id = rng()
            result = env.post(chat_body(request_id, rag_enabled=False))
            self.assertEqual(result.status, 200)
            final = one_payload(result, "request.completed")
            self.assertFalse(final["log_saved"])
            self.assertTrue(final["log_error"])
            self.assertIn("response.completed", names(result))

    def test_a18_client_disconnect_releases_lock_and_saves_failure(self):
        with make_env() as env:
            env.fake.chat_chunks = ["一"] * 20
            env.fake.chat_delay = 0.15
            request_id = rng()
            body = json.dumps(chat_body(request_id, rag_enabled=False)).encode("utf-8")
            connection = http.client.HTTPConnection(env.host, env.port, timeout=5)
            connection.connect()
            client_socket = connection.sock
            connection.request(
                "POST",
                "/api/chat",
                body=body,
                headers={"Content-Type": "application/json"},
            )
            # 等待工作线程开始后直接 RST，模拟浏览器关闭标签页。
            time.sleep(0.2)
            client_socket.setsockopt(
                socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
            )
            connection.close()
            self.assertTrue(
                wait_for(lambda: env.log_path(request_id).exists(), timeout=8),
                "failure log was not written",
            )
            log = env.log(request_id)
            self.assertEqual(log["terminal"], "client_disconnected")
            env.fake.chat_mode = "fast"
            env.fake.chat_delay = 0.0
            env.fake.chat_chunks = ["恢复<切分>正常"]
            deadline = time.monotonic() + 8
            recovered = None
            while time.monotonic() < deadline:
                recovered = env.post(chat_body(rng(), rag_enabled=False))
                if recovered.status == 200:
                    break
                time.sleep(0.1)
            self.assertEqual(recovered.status, 200)
            self.assertIn("request.completed", names(recovered))


class FilesAndHistoryTests(unittest.TestCase):
    def test_history_validation_and_prompt(self):
        with make_env() as env:
            request_id = rng()
            history = [
                {"role": "user", "content": "上一轮问题"},
                {"role": "assistant", "content": "上一轮回答"},
            ]
            result = env.post(
                chat_body(request_id, rag_enabled=False, history=history, message="这一轮")
            )
            self.assertEqual(result.status, 200)
            log = env.log(request_id)
            self.assertEqual(log["request"]["history"], history)
            self.assertEqual(log["actual_history"], history)
            background = log["prompt"]["background"]
            self.assertIn("user: 上一轮问题", background)
            self.assertIn("assistant: 上一轮回答", background)
            self.assertTrue(background.endswith("user: 这一轮"))
            self.assertEqual(len(log["prompt"]["messages"]), 1)
            self.assertEqual(log["prompt"]["messages"][0]["role"], "user")

    def test_invalid_model_alias(self):
        with make_env() as env:
            for alias in ("base-lora", "v99"):
                status, text = raw_post(
                    env,
                    json.dumps(chat_body(rng(), model=alias)).encode("utf-8"),
                )
                self.assertEqual(status, 400)
                self.assertEqual(json.loads(text)["error"]["code"], "INVALID_REQUEST")


if __name__ == "__main__":
    unittest.main()
