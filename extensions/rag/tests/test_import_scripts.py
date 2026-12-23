import ast
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOLS = REPO / "tools" / "ollama_import"


class NoAssertTests(unittest.TestCase):
    """导入/烘焙脚本的校验不能用 assert：-O 或 PYTHONOPTIMIZE=1 会把它们静默移除。"""

    def test_tool_scripts_have_no_assert_statements(self):
        offenders = {}
        for path in sorted(TOOLS.glob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            asserts = [node for node in ast.walk(tree) if isinstance(node, ast.Assert)]
            if asserts:
                offenders[path.name] = len(asserts)
        self.assertEqual(
            offenders,
            {},
            f"这些脚本里的 assert 在 -O 下会被移除，校验会静默失效：{offenders}",
        )


class BakeGuardTests(unittest.TestCase):
    """非 GGUF 输入必须在 -O 下也报错退出，而不是继续烘焙。"""

    SNIPPET = "\n".join(
        [
            "import importlib.util, sys",
            "from pathlib import Path",
            "spec = importlib.util.spec_from_file_location('bake', sys.argv[1])",
            "module = importlib.util.module_from_spec(spec)",
            "spec.loader.exec_module(module)",
            "module.parse_base(Path(sys.argv[2]))",
            "print('NO_FAILURE')",
        ]
    )

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bad = self.root / "not-a-gguf.bin"
        self.bad.write_bytes(b"NOPE")

    def tearDown(self):
        self.temp.cleanup()

    def run_snippet(self, *flags):
        return subprocess.run(
            [sys.executable, *flags, "-c", self.SNIPPET, str(TOOLS / "bake_merged_gguf.py"), str(self.bad)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            cwd=REPO,
        )

    def assert_rejected(self, result):
        self.assertNotEqual(result.returncode, 0, "非 GGUF 输入必须失败")
        self.assertNotIn("NO_FAILURE", result.stdout, "解析失败时不能继续往下走")
        self.assertIn("检查失败：", result.stderr)

    def test_plain_run_rejects_bad_file(self):
        self.assert_rejected(self.run_snippet())

    def test_optimized_run_also_rejects_bad_file(self):
        # 这是回归重点：assert 版本在 -O 下会一路跑到 "NO_FAILURE"
        self.assert_rejected(self.run_snippet("-O"))


if __name__ == "__main__":
    unittest.main()
