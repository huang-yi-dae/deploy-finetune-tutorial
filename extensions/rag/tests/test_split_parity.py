import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SEGMENTATION_JS = (REPO / "web" / "segmentation.js").as_posix()

# 同一批输入分别喂给 Python 的 split_reply 与 JS 的 visibleSegments：
# 两条实现必须给出同样结果，否则流式显示与最终分段会不一致。
CASES = [
    "甲。乙。丙。丁。",
    "甲。乙？丙！丁",
    "甲<切分>乙<切分>丙<切分>丁",
    "甲<切分>乙</切分>丙",
    "第一句……第二句",
    "甲…乙…丙…丁…",
    "甲！？乙",
    "甲\n\n乙\n丙",
    "甲。 乙。  丙",
    "甲😀。乙😀😀。丙",
    "  甲。乙  ",
    "",
    "   ",
    "甲",
    "甲<切分>",
    "甲。乙<切分>丙。丁。戊",
    "（甲。）乙。",
    "他说：“甲。乙。”丙。",
    "。甲",
    "甲。乙。丙。",
    "甲<切分>乙",
    "甲。乙。丙。丁。戊。己。",
]


class SplitParityTests(unittest.TestCase):
    """Python 的 split_reply 与前端 segmentation.js 的 visibleSegments 必须同结果。"""

    def js_results(self, cases):
        if shutil.which("node") is None:
            self.skipTest("本机没有 node，无法做跨语言对照")
        script = (
            f"const S = require('{SEGMENTATION_JS}');"
            "const data = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
            "process.stdout.write(JSON.stringify(data.map(t => S.visibleSegments(t))));"
        )
        completed = subprocess.run(
            ["node", "-e", script],
            input=json.dumps(cases, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(completed.stdout)

    def test_python_and_javascript_agree_on_all_cases(self):
        expected = [app.split_reply(text) for text in CASES]
        actual = self.js_results(CASES)
        mismatches = [
            (text, py, js)
            for text, py, js in zip(CASES, expected, actual)
            if py != js
        ]
        self.assertEqual(
            mismatches,
            [],
            "分段实现出现分歧（文本, Python, JavaScript）："
            + json.dumps(mismatches, ensure_ascii=False),
        )

    def test_cap_rule_keeps_three_segments_at_most(self):
        for text in CASES:
            self.assertLessEqual(len(app.split_reply(text)), 3)


if __name__ == "__main__":
    unittest.main()
