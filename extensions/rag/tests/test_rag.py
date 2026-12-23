import dataclasses
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from support import EMBED_DIGEST, FIXTURES, REPO, fixture_embed, fixture_vector  # noqa: E402

import app  # noqa: E402
import rag  # noqa: E402


def synthetic_corpus():
    topics = [
        {"id": topic_id, "title": topic_id, "description": topic_id}
        for topic_id in rag.TOPIC_IDS
    ]
    items = []
    for topic_id in rag.TOPIC_IDS:
        for number in (1, 2):
            items.append(
                {
                    "id": f"{topic_id}-{number}",
                    "topic_id": topic_id,
                    "title": f"{topic_id} {number}",
                    "text": f"{topic_id} text {number}",
                    "recorded_at": None,
                    "validity": "fixture",
                    "source": {"file": "fixture_chat_01.txt", "lines": [1]},
                    "active": True,
                }
            )
    return {"schema_version": 1, "topics": topics, "items": items}


def loaded_index(topic_vectors, item_vectors, corpus=None):
    corpus = corpus or synthetic_corpus()
    topics = {topic["id"]: topic for topic in corpus["topics"]}
    active = {item["id"]: item for item in corpus["items"] if item["active"]}
    normalized_topics = {
        key: rag.normalize_vector(value) for key, value in topic_vectors.items()
    }
    normalized_items = {
        key: rag.normalize_vector(value) for key, value in item_vectors.items()
    }
    dimension = len(next(iter(normalized_topics.values())))
    return rag.LoadedIndex(
        path=Path("memory"),
        corpus=corpus,
        topics=topics,
        active_items=active,
        topic_vectors=normalized_topics,
        item_vectors=normalized_items,
        corpus_sha256="fixture-corpus",
        embedding_model="fixture-embedding",
        embedding_digest="fixture-digest",
        dimension=dimension,
        query_prefix=rag.QUERY_PREFIX,
        version="fixture-version",
    )


def item_score(identifier, score, text, rank=1):
    return rag.ItemScore(
        id=identifier,
        topic_id="courses",
        title=identifier,
        text=text,
        recorded_at=None,
        validity="fixture",
        source={"file": "fixture_chat_01.txt", "lines": [1]},
        score=score,
        rank=rank,
    )


class RagBuildTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        (self.root / "raw").mkdir()
        shutil.copy(
            FIXTURES / "raw" / "fixture_chat_01.txt",
            self.root / "raw" / "fixture_chat_01.txt",
        )
        shutil.copy(FIXTURES / "corpus_min.json", self.root / "corpus.json")
        self.corpus_path = self.root / "corpus.json"
        self.index_path = self.root / "index.json"
        self.raw_dir = self.root / "raw"

    def tearDown(self):
        self.temp.cleanup()

    def build(self, embed_fn=fixture_embed):
        return rag.build_index(
            self.corpus_path,
            self.raw_dir,
            self.index_path,
            embed_fn,
            {"name": "qwen3-embedding:0.6b", "digest": EMBED_DIGEST},
        )

    def test_a01_build_and_stable_ranking(self):
        summary = self.build()
        self.assertEqual(summary.topic_count, 5)
        self.assertEqual(summary.item_count, 10)
        self.assertEqual(summary.dimension, 8)
        self.assertTrue(summary.version.startswith("sha256:"))
        loaded = rag.load_index(
            self.corpus_path,
            self.raw_dir,
            self.index_path,
            {"name": "qwen3-embedding:0.6b", "digest": EMBED_DIGEST},
        )
        self.assertEqual(set(loaded.topic_vectors), set(rag.TOPIC_IDS))
        self.assertEqual(
            set(loaded.item_vectors),
            {item["id"] for item in loaded.corpus["items"] if item["active"]},
        )
        for item in loaded.corpus["items"]:
            self.assertTrue((self.raw_dir / item["source"]["file"]).is_file())
            self.assertGreaterEqual(len(item["source"]["lines"]), 1)
        query = rag.normalize_vector(fixture_vector("重复查询"))
        first = rag.rank_topics(query, loaded, 2)
        second = rag.rank_topics(query, loaded, 2)
        self.assertEqual([dataclasses.asdict(t) for t in first], [dataclasses.asdict(t) for t in second])
        self.assertEqual(sum(1 for topic in first if topic.selected), 2)
        self.assertEqual([t.rank for t in first], [1, 2, 3, 4, 5])

    def test_failed_embedding_keeps_previous_index(self):
        self.build()
        before = self.index_path.read_bytes()
        calls = {"count": 0}

        def flaky_embed(texts):
            calls["count"] += 1
            if calls["count"] == 2:
                raise rag.EmbeddingInvalidError("fixture embed failure")
            return fixture_embed(texts)

        with self.assertRaises(rag.EmbeddingInvalidError):
            self.build(flaky_embed)
        self.assertEqual(self.index_path.read_bytes(), before)
        leftovers = [path.name for path in self.root.iterdir() if path.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_replace_failure_keeps_previous_index_and_cleans_temp(self):
        self.build()
        before = self.index_path.read_bytes()
        original_replace = rag.os.replace

        def failing_replace(src, dst):
            raise OSError("fixture replace failure")

        rag.os.replace = failing_replace
        try:
            with self.assertRaises(OSError):
                self.build()
        finally:
            rag.os.replace = original_replace
        self.assertEqual(self.index_path.read_bytes(), before)
        leftovers = [path.name for path in self.root.iterdir() if path.name.endswith(".tmp")]
        self.assertEqual(leftovers, [])

    def test_corpus_validation_errors_name_the_item(self):
        corpus = json.loads(self.corpus_path.read_text(encoding="utf-8"))
        corpus["items"][0]["source"]["lines"] = [999]
        with self.assertRaises(rag.CorpusError) as context:
            rag.validate_corpus(corpus, self.raw_dir)
        self.assertIn("identity-1", str(context.exception))
        self.assertIn("越界", str(context.exception))

        corpus = json.loads(self.corpus_path.read_text(encoding="utf-8"))
        for number in range(3, 12):
            item = dict(corpus["items"][0])
            item["id"] = f"identity-extra-{number}"
            corpus["items"].append(item)
        with self.assertRaises(rag.CorpusError) as context:
            rag.validate_corpus(corpus, self.raw_dir)
        self.assertIn("identity", str(context.exception))
        self.assertIn("1—10", str(context.exception))

        corpus = json.loads(self.corpus_path.read_text(encoding="utf-8"))
        corpus["items"][0]["recorded_at"] = "2025-99-99"
        with self.assertRaises(rag.CorpusError) as context:
            rag.validate_corpus(corpus, self.raw_dir)
        self.assertIn("recorded_at", str(context.exception))

    def test_a02_stale_index_on_corpus_model_and_prefix(self):
        self.build()
        original_corpus = self.corpus_path.read_bytes()
        original_index = self.index_path.read_bytes()
        self.build()
        rag.load_index(
            self.corpus_path,
            self.raw_dir,
            self.index_path,
            {"name": "qwen3-embedding:0.6b", "digest": EMBED_DIGEST},
        )
        corpus = json.loads(original_corpus.decode("utf-8"))
        corpus["items"][0]["text"] = "修改后的测试身份第一条。"
        self.corpus_path.write_text(json.dumps(corpus, ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(rag.IndexStaleError):
            rag.load_index(
                self.corpus_path,
                self.raw_dir,
                self.index_path,
                {"name": "qwen3-embedding:0.6b", "digest": EMBED_DIGEST},
            )
        self.corpus_path.write_bytes(original_corpus)

        with self.assertRaises(rag.IndexStaleError):
            rag.load_index(
                self.corpus_path,
                self.raw_dir,
                self.index_path,
                {"name": "qwen3-embedding:0.6b", "digest": "changed-digest"},
            )

        indexed = json.loads(original_index.decode("utf-8"))
        indexed["query_prefix"] = "wrong prefix"
        self.index_path.write_text(json.dumps(indexed, ensure_ascii=False), encoding="utf-8")
        with self.assertRaises(rag.IndexStaleError):
            rag.load_index(
                self.corpus_path,
                self.raw_dir,
                self.index_path,
                {"name": "qwen3-embedding:0.6b", "digest": EMBED_DIGEST},
            )

    def test_load_index_rejects_unnormalized_vectors(self):
        self.build()
        original = json.loads(self.index_path.read_text(encoding="utf-8"))
        for field, key in (("topic_vectors", "identity"), ("item_vectors", "identity-1")):
            with self.subTest(field=field):
                indexed = json.loads(json.dumps(original))
                indexed[field][key] = [value * 2 for value in indexed[field][key]]
                self.index_path.write_text(
                    json.dumps(indexed, ensure_ascii=False), encoding="utf-8"
                )
                with self.assertRaisesRegex(rag.IndexStaleError, "未归一化"):
                    rag.load_index(
                        self.corpus_path,
                        self.raw_dir,
                        self.index_path,
                        {"name": "qwen3-embedding:0.6b", "digest": EMBED_DIGEST},
                    )

    def test_a03_bad_embeddings_keep_old_index(self):
        self.build()
        good = self.index_path.read_bytes()

        def zero_embed(texts):
            return [[0.0] * 8 for _ in texts]

        def short_embed(texts):
            return fixture_embed(texts)[:-1] if len(texts) > 1 else []

        calls = {"count": 0}

        def mixed_dimension(texts):
            calls["count"] += 1
            dimension = 8 if calls["count"] == 1 else 4
            return [[1.0] + [0.0] * (dimension - 1) for _ in texts]

        for embed_fn in (zero_embed, short_embed, mixed_dimension):
            with self.assertRaises(rag.EmbeddingInvalidError):
                self.build(embed_fn)
            self.assertEqual(self.index_path.read_bytes(), good)

        loaded = rag.load_index(
            self.corpus_path,
            self.raw_dir,
            self.index_path,
            {"name": "qwen3-embedding:0.6b", "digest": EMBED_DIGEST},
        )
        with self.assertRaises(rag.EmbeddingInvalidError):
            rag.score_vector([0.0] * 8, loaded)
        with self.assertRaises(rag.EmbeddingInvalidError):
            rag.score_vector([1.0, 0.0], loaded)

    def test_missing_index_is_not_ready(self):
        with self.assertRaises(rag.IndexNotReadyError):
            rag.load_index(
                self.corpus_path,
                self.raw_dir,
                self.index_path,
                {"name": "qwen3-embedding:0.6b", "digest": EMBED_DIGEST},
            )

    def test_process_lock_is_exclusive(self):
        lock_path = self.root / ".lock"
        first = rag.ProcessLock(lock_path)
        second = rag.ProcessLock(lock_path)
        first.__enter__()
        try:
            with self.assertRaises(rag.LockBusyError):
                second.__enter__()
        finally:
            first.__exit__(None, None, None)
        second.__enter__()
        second.__exit__(None, None, None)

    def test_index_rejects_non_numeric_vectors(self):
        self.build()
        indexed = json.loads(self.index_path.read_text(encoding="utf-8"))
        indexed["item_vectors"]["identity-1"][0] = "1"
        self.index_path.write_text(json.dumps(indexed, ensure_ascii=False), encoding="utf-8")
        with self.assertRaisesRegex(rag.IndexStaleError, "不是有效向量"):
            rag.load_index(
                self.corpus_path,
                self.raw_dir,
                self.index_path,
                {"name": "qwen3-embedding:0.6b", "digest": EMBED_DIGEST},
            )


class VectorValidationTests(unittest.TestCase):
    def test_normalize_vector_rejects_non_numeric_values(self):
        vectors = (
            ["1", 0],
            [True, False],
            [None, 0],
            [object(), 0],
        )
        for vector in vectors:
            with self.subTest(vector=vector):
                with self.assertRaises(rag.EmbeddingInvalidError):
                    rag.normalize_vector(vector)

    def test_normalize_vector_accepts_finite_numbers(self):
        self.assertEqual(rag.normalize_vector([3, 4]), [0.6, 0.8])


class RankingTests(unittest.TestCase):
    def test_a04_exact_ties_sort_by_id(self):
        corpus = synthetic_corpus()
        topic_vectors = {topic_id: [1.0, 0.0] for topic_id in rag.TOPIC_IDS}
        item_vectors = {
            item["id"]: [1.0, 0.0] for item in corpus["items"] if item["active"]
        }
        index = loaded_index(topic_vectors, item_vectors, corpus)
        topics = rag.rank_topics([1.0, 0.0], index, 2)
        self.assertEqual(
            [topic.id for topic in topics],
            ["courses", "experiences", "identity", "preferences", "relationships"],
        )
        self.assertEqual([topic.rank for topic in topics], [1, 2, 3, 4, 5])
        selected = [topic.id for topic in topics if topic.selected]
        items = rag.rank_items([1.0, 0.0], index, selected)
        self.assertEqual(
            [item.id for item in items],
            ["courses-1", "courses-2", "experiences-1", "experiences-2"],
        )

    def test_a05_unselected_topic_high_item_is_not_retrieved(self):
        corpus = synthetic_corpus()
        topic_vectors = {
            "identity": [1.0, 0.0],
            "relationships": [0.95, 0.05],
            "courses": [0.8, 0.2],
            "experiences": [0.6, 0.4],
            "preferences": [0.4, 0.6],
        }
        item_vectors = {}
        for item in corpus["items"]:
            if item["id"] == "courses-1":
                item_vectors[item["id"]] = [1.0, 0.0]
            else:
                item_vectors[item["id"]] = [0.2, 1.0]
        index = loaded_index(topic_vectors, item_vectors, corpus)
        topics = rag.rank_topics([1.0, 0.0], index, 2)
        selected = [topic.id for topic in topics if topic.selected]
        self.assertEqual(selected, ["identity", "relationships"])
        items = rag.rank_items([1.0, 0.0], index, selected)
        self.assertNotIn("courses-1", [item.id for item in items])
        self.assertEqual({item.topic_id for item in items}, {"identity", "relationships"})

    def test_a06_budget_and_decisions_are_consistent(self):
        first = item_score("a", 0.9, "甲" * 30, 1)
        second = item_score("b", 0.8, "乙" * 400, 2)
        third = item_score("c", 0.7, "丙" * 15, 3)
        fourth = item_score("d", 0.6, "丁" * 15, 4)
        fifth = item_score("e", 0.55, "戊", 5)
        sixth = item_score("f", 0.2, "己", 6)
        budget = 240
        self.assertGreater(len(rag.memory_block(second)), budget)
        selection = rag.select_memory(
            [first, second, third, fourth, fifth, sixth],
            k=3,
            min_score=0.5,
            context_budget=budget,
        )
        self.assertEqual(selection.selected_ids, ["a", "c", "d"])
        reasons = {decision.id: decision.reason for decision in selection.decisions}
        self.assertIsNone(reasons["a"])
        self.assertEqual(reasons["b"], "context_budget")
        self.assertIsNone(reasons["c"])
        self.assertIsNone(reasons["d"])
        self.assertEqual(reasons["e"], "top_k_limit")
        self.assertEqual(reasons["f"], "below_threshold")
        expected = "\n".join(
            rag.memory_block(item) for item in (first, third, fourth)
        )
        self.assertEqual(selection.context, expected)
        self.assertLessEqual(len(selection.context), budget)

    def test_memory_block_does_not_double_full_stop(self):
        block = rag.memory_block(item_score("a", 0.9, "正文。", 1))
        self.assertNotIn("。。", block)
        self.assertIn("正文。适用范围", block)

    def test_a07_all_below_threshold_selects_nothing(self):
        items = [item_score(f"x{i}", 0.1, "文字", i + 1) for i in range(4)]
        selection = rag.select_memory(items, k=3, min_score=0.5, context_budget=600)
        self.assertEqual(selection.selected_ids, [])
        self.assertEqual(selection.context, "")
        self.assertTrue(
            all(decision.reason == "below_threshold" for decision in selection.decisions)
        )


class PromptTests(unittest.TestCase):
    def test_query_uses_last_two_messages_and_truncates_to_200(self):
        history = [
            {"role": "user", "content": "old user"},
            {"role": "assistant", "content": "old assistant"},
            {"role": "user", "content": "u" * 250},
            {"role": "assistant", "content": "a" * 250},
        ]
        query = app.build_query(history, "当前问题")
        self.assertNotIn("old user", query)
        self.assertNotIn("old assistant", query)
        self.assertIn("最近对话：", query)
        self.assertIn("user: " + "u" * 200, query)
        self.assertIn("assistant: " + "a" * 200, query)
        self.assertIn("当前提问：\n当前问题", query)
        self.assertNotIn("**" * 10, query)
        self.assertEqual(app.build_query([], "只有当前"), "当前提问：\n只有当前")

    def test_prompt_preserves_memory_history_order_and_trims_oldest_turn(self):
        instruction = "测试 instruction"
        history = [
            {"role": "user", "content": "第一轮用户" * 8},
            {"role": "assistant", "content": "第一轮回复" * 8},
            {"role": "user", "content": "第二轮用户"},
            {"role": "assistant", "content": "第二轮回复"},
        ]
        memory = "检索记忆（记录于 未知）：标题。正文。适用范围：测试"

        def counter(messages):
            return len(messages[0]["content"])

        limit = len(instruction) + 1 + len(memory) + 1 + len("user: 第二轮用户") + 1 + len("assistant: 第二轮回复") + 1 + len("user: 当前问题") + 1
        snapshot = app.build_prompt(instruction, history, "当前问题", memory, counter, limit)
        self.assertEqual(snapshot.removed_turns, 1)
        self.assertEqual(len(snapshot.used_history), 2)
        self.assertEqual(snapshot.used_history[0]["content"], "第二轮用户")
        self.assertEqual(len(snapshot.messages), 1)
        self.assertEqual(snapshot.messages[0]["role"], "user")
        self.assertTrue(snapshot.messages[0]["content"].startswith(instruction + "\n"))
        background = snapshot.background
        self.assertTrue(background.startswith(memory + "\n"))
        self.assertIn("user: 第二轮用户", background)
        self.assertIn("assistant: 第二轮回复", background)
        self.assertTrue(background.endswith("user: 当前问题"))
        self.assertNotIn("第一轮", background)

    def test_prompt_rejects_too_long_without_removable_history(self):
        with self.assertRaises(app.InputTooLongError):
            app.build_prompt("instruction", [], "当前问题", "", lambda messages: 9999, 10)

    def test_split_reply(self):
        self.assertEqual(app.split_reply("甲<切分> 乙 <切分><切分>丙"), ["甲", "乙", "丙"])
        self.assertEqual(app.split_reply("<切分>"), [])
        self.assertEqual(app.split_reply("没有标记"), ["没有标记"])

    def test_split_reply_uses_sentence_punctuation(self):
        self.assertEqual(app.split_reply("甲，乙。丙？丁…"), ["甲，乙。", "丙？", "丁…"])
        self.assertEqual(app.split_reply("甲。\n乙"), ["甲。", "乙"])
        self.assertEqual(app.split_reply("甲……乙"), ["甲……", "乙"])
        self.assertEqual(app.split_reply("甲</切分>"), ["甲"])

    def test_split_reply_caps_at_three_segments(self):
        self.assertEqual(app.split_reply("甲。乙。丙。丁。"), ["甲。", "乙。", "丙。丁。"])


class SelectionBoundaryTests(unittest.TestCase):
    """阈值与预算的“等于”语义：等于门槛要选中，正好占满预算要放得下。"""

    def make_item(self, item_id, score, text="内容"):
        return rag.ItemScore(
            id=item_id,
            topic_id="identity",
            title="标题",
            text=text,
            recorded_at="2025-01-01",
            validity="长期有效",
            source={"file": "x.txt", "lines": [1]},
            score=score,
            rank=1,
        )

    def test_score_equal_to_threshold_is_selected(self):
        selection = rag.select_memory(
            [self.make_item("a", 0.5)], k=3, min_score=0.5, context_budget=600
        )
        self.assertEqual(selection.selected_ids, ["a"], "等于门槛不应算“低于门槛”")
        self.assertIsNone(selection.decisions[0].reason)

    def test_score_below_threshold_is_rejected(self):
        selection = rag.select_memory(
            [self.make_item("a", 0.4999)], k=3, min_score=0.5, context_budget=600
        )
        self.assertEqual(selection.selected_ids, [])
        self.assertEqual(selection.decisions[0].reason, "below_threshold")

    def test_context_exactly_at_budget_still_fits(self):
        item = self.make_item("a", 0.9)
        exact = len(rag.memory_block(item))
        fits = rag.select_memory(
            [item], k=3, min_score=0.5, context_budget=exact
        )
        self.assertEqual(fits.selected_ids, ["a"], "正好占满预算不算“超出预算”")
        overflow = rag.select_memory(
            [item], k=3, min_score=0.5, context_budget=exact - 1
        )
        self.assertEqual(overflow.selected_ids, [])
        self.assertEqual(overflow.decisions[0].reason, "context_budget")

    def test_top_k_keeps_first_k_and_marks_the_rest(self):
        items = [self.make_item(x, 0.9 - index * 0.01) for index, x in enumerate("abcd")]
        selection = rag.select_memory(
            items, k=3, min_score=0.5, context_budget=10000
        )
        self.assertEqual(selection.selected_ids, ["a", "b", "c"])
        self.assertEqual(selection.decisions[3].reason, "top_k_limit")

if __name__ == "__main__":
    unittest.main()
