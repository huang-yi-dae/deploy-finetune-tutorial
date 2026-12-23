"""网页静态资源与页面结构回归：引用的脚本必须能被服务端提供，id 引用必须真实存在。"""
from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from support import REPO  # noqa: E402

import app  # noqa: E402

ASSET_REF = re.compile(r"""(?:src|href)\s*=\s*["']([^"']+)["']""")
EXTERNAL = ("http://", "https://", "//", "data:", "mailto:", "#")
ID_ATTR = re.compile(r'\bid="([A-Za-z0-9_-]+)"')
ID_TEXT = re.compile(r"[A-Za-z0-9_-]+")


def element_ids(page: str) -> list[str]:
    return ID_ATTR.findall(page)


def dollar_id_refs(script: str) -> set[str]:
    """解析 $('id') / $("id")，不依赖正则转义。"""
    refs: set[str] = set()
    index = 0
    while True:
        start = script.find("$(", index)
        if start < 0:
            break
        index = start + 2
        rest = script[index : index + 80].lstrip()
        if not rest or rest[0] not in "'\"":
            continue
        quote = rest[0]
        end = rest.find(quote, 1)
        if end < 2:
            continue
        candidate = rest[1:end]
        # 选择器形如 "#alpha"：去掉 '#' 后再校验身份字符。
        if candidate.startswith("#") and ID_TEXT.fullmatch(candidate[1:]):
            refs.add(candidate[1:])
    return refs


class WebAssetTests(unittest.TestCase):
    def setUp(self) -> None:
        self.web_root = REPO / "web"
        self.page = (self.web_root / "index.html").read_text(encoding="utf-8")

    def inline_script(self) -> str:
        blocks = re.findall(r"<script(?![^>]*src=)[^>]*>(.*?)</script>", self.page, re.S)
        self.assertTrue(blocks, "页面缺少内联脚本")
        return "\n".join(blocks)

    def test_page_script_and_style_references_are_served(self):
        references = [
            ref for ref in ASSET_REF.findall(self.page)
            if not ref.startswith(EXTERNAL)
        ]
        self.assertIn("segmentation.js", references)
        for ref in references:
            path = ref.split("?", 1)[0].split("#", 1)[0]
            with self.subTest(ref=ref):
                resolved = app.resolve_static(self.web_root, "/" + path.lstrip("/"))
                self.assertIsNotNone(resolved, f"页面引用的 {ref} 无法被服务端提供")
                self.assertTrue(resolved[0].is_file())

    def test_segmentation_script_defines_the_frontend_api(self):
        script = (self.web_root / "segmentation.js").read_text(encoding="utf-8")
        self.assertIn("root.Segmentation = api", script)
        self.assertIn("capSegments", script)
        self.assertIn("visibleSegments", script)

    def test_index_page_references_the_shared_segmentation_module(self):
        self.assertIn('<script src="segmentation.js"></script>', self.page)

    def test_element_ids_are_unique(self):
        ids = element_ids(self.page)
        self.assertTrue(ids)
        duplicates = sorted({value for value in ids if ids.count(value) > 1})
        self.assertEqual(duplicates, [], f"页面存在重复 id：{duplicates}")

    def test_script_id_references_exist_in_markup(self):
        # 写错 id 只会让对应控件在某条路径上静默失效，页面照样能加载。
        declared = set(element_ids(self.page))
        referenced = dollar_id_refs(self.inline_script())
        self.assertTrue(referenced, "没有解析到任何元素引用，检查解析器")
        self.assertEqual(sorted(referenced - declared), [], "脚本引用了不存在的元素 id")


class DollarIdRefTests(unittest.TestCase):
    def test_both_quote_styles_and_ignored_noise(self):
        script = "const a = $('#alpha'); const b = $(\"#beta\"); $('not an id'); $(1); $('#alpha')"
        self.assertEqual(dollar_id_refs(script), {"alpha", "beta"})
        self.assertEqual(dollar_id_refs("nothing here"), set())


if __name__ == "__main__":
    unittest.main()
