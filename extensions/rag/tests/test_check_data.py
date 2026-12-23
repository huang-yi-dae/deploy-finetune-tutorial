import ast
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "check_data.py"


class NoAssertTests(unittest.TestCase):
    """预检脚本不能用 assert：python -O / PYTHONOPTIMIZE=1 会把断言整条移除。"""

    def test_script_has_no_assert_statements(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(
            asserts,
            [],
            "check_data.py 里不能出现 assert：加 -O 运行时它们会被静默移除，坏数据会假通过",
        )


class BrokenDatasetTests(unittest.TestCase):
    """数据与确认版本不一致时，任何运行方式都必须失败。"""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        data_dir = self.root / "data"
        data_dir.mkdir()
        (self.root / "check_data.py").write_text(
            SCRIPT.read_text(encoding="utf-8"), encoding="utf-8"
        )
        (self.root / "finetune.yaml").write_text(
            "\n".join(
                [
                    "model_name_or_path: models/unused",
                    "dataset_dir: data",
                    "dataset: unit_fixture",
                    "template: qwen3_nothink",
                    "cutoff_len: 128",
                    "",
                ]
            ),
            encoding="utf-8",
        )
        (data_dir / "dataset_info.json").write_text(
            json.dumps(
                {
                    "unit_fixture": {
                        "file_name": "rows.json",
                        "formatting": "alpaca",
                        "columns": {
                            "prompt": "instruction",
                            "query": "input",
                            "response": "output",
                        },
                    }
                }
            ),
            encoding="utf-8",
        )
        rows = [
            {"instruction": "只输出正文。", "input": "user: 你好", "output": "你好。"}
        ]
        (data_dir / "rows.json").write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf-8"
        )
        (data_dir / "samples.md").write_text("快照\n", encoding="utf-8")
        # 记录里的摘要故意与真实文件不一致：模拟"确认之后又被改过"
        (data_dir / "manifest.json").write_text(
            json.dumps(
                {
                    "sample_count": 1,
                    "dataset_sha256": "0" * 64,
                    "source_file": "samples.md",
                    "snapshot_sha256": "0" * 64,
                }
            ),
            encoding="utf-8",
        )

    def tearDown(self):
        self.temp.cleanup()

    def run_script(self, *flags, env=None):
        return subprocess.run(
            [sys.executable, *flags, str(self.root / "check_data.py")],
            cwd=self.root,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )

    def assert_failed_cleanly(self, result):
        self.assertNotEqual(result.returncode, 0, "坏数据必须返回非零退出码")
        self.assertNotIn("检查通过", result.stdout, "坏数据不能打印检查通过")
        self.assertIn("预检失败：", result.stderr)
        lines = [line for line in result.stderr.strip().splitlines() if line.strip()]
        self.assertEqual(len(lines), 1, f"预期失败只应有一行，实际：{lines}")
        self.assertNotIn("Traceback", result.stderr)

    def test_plain_run_fails_cleanly(self):
        self.assert_failed_cleanly(self.run_script())

    def test_optimized_run_still_fails(self):
        # -O 会移除 assert；改用显式检查后这里的结论必须与普通运行一致
        self.assert_failed_cleanly(self.run_script("-O"))

    def test_pythonoptimize_env_still_fails(self):
        import os

        env = dict(os.environ, PYTHONOPTIMIZE="1")
        self.assert_failed_cleanly(self.run_script(env=env))


if __name__ == "__main__":
    unittest.main()
