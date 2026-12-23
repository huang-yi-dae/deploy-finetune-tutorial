import copy
import tempfile
import unittest
from pathlib import Path

import yaml

import app


REPO = Path(__file__).resolve().parents[1]


class ConfigValidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.config_path = Path(self.temp.name) / "app.yaml"
        self.base = yaml.safe_load((REPO / "app.yaml").read_text(encoding="utf-8"))

    def tearDown(self):
        self.temp.cleanup()

    def write_config(self, data):
        self.config_path.write_text(
            yaml.safe_dump(data, allow_unicode=True, sort_keys=False),
            encoding="utf-8",
        )

    def test_valid_config_loads(self):
        self.write_config(self.base)
        config = app.load_config(self.config_path, root=REPO)
        self.assertEqual(config.connect_timeout_s, 5.0)
        self.assertEqual(config.read_timeout_s, 300.0)
        self.assertEqual(config.request_timeout_s, 900.0)
        self.assertEqual(config.temperature, 0.7)
        self.assertEqual(config.top_p, 0.8)

    def test_non_finite_numbers_are_rejected(self):
        fields = (
            ("ollama", "connect_timeout_s"),
            ("ollama", "read_timeout_s"),
            ("ollama", "request_timeout_s"),
            ("generation", "temperature"),
            ("generation", "top_p"),
        )
        for section, key in fields:
            for value in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(section=section, key=key, value=value):
                    data = copy.deepcopy(self.base)
                    data[section][key] = value
                    self.write_config(data)
                    with self.assertRaisesRegex(ValueError, "有限"):
                        app.load_config(self.config_path, root=REPO)

    def test_ollama_timeouts_must_be_positive(self):
        for key in ("connect_timeout_s", "read_timeout_s", "request_timeout_s"):
            for value in (0, -1):
                with self.subTest(key=key, value=value):
                    data = copy.deepcopy(self.base)
                    data["ollama"][key] = value
                    self.write_config(data)
                    with self.assertRaisesRegex(ValueError, "正数"):
                        app.load_config(self.config_path, root=REPO)

    def test_invalid_ollama_urls_are_rejected(self):
        urls = (
            "",
            "https://127.0.0.1:11434",
            "http://0.0.0.0:11434",
            "http://127.0.0.1",
            "http://127.0.0.1:abc",
            "http://127.0.0.1:70000",
            "http://127.0.0.1:11434/api",
            "http://127.0.0.1:11434?x=1",
            "http://127.0.0.1:11434#fragment",
        )
        for url in urls:
            with self.subTest(url=url):
                data = copy.deepcopy(self.base)
                data["ollama"]["url"] = url
                self.write_config(data)
                with self.assertRaisesRegex(ValueError, "ollama.url"):
                    app.load_config(self.config_path, root=REPO)

    def test_valid_ollama_urls_load(self):
        for url in (
            "http://127.0.0.1:11434",
            "http://localhost:11434/",
            "http://[::1]:11434",
        ):
            with self.subTest(url=url):
                data = copy.deepcopy(self.base)
                data["ollama"]["url"] = url
                self.write_config(data)
                config = app.load_config(self.config_path, root=REPO)
                self.assertEqual(config.ollama_url, url)


if __name__ == "__main__":
    unittest.main()
