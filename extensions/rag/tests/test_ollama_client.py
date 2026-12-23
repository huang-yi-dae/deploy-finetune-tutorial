import json
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import ollama_client


class FakeOllamaHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def do_GET(self):
        self._respond()

    def do_POST(self):
        length = int(self.headers.get("Content-Length", "0"))
        if length:
            self.rfile.read(length)
        self._respond()

    def _respond(self):
        status, content_type, body = self.server.response
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        declared_length = len(body) + (10 if getattr(self.server, "truncate_body", False) else 0)
        self.send_header("Content-Length", str(declared_length))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def log_message(self, fmt, *args):
        return


class OllamaClientErrorTests(unittest.TestCase):
    def setUp(self):
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), FakeOllamaHandler)
        self.server.daemon_threads = True
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        host, port = self.server.server_address
        self.client = ollama_client.OllamaClient(
            f"http://{host}:{port}",
            connect_timeout_s=1.0,
            read_timeout_s=1.0,
            request_timeout_s=2.0,
        )

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    def set_response(self, status, body, content_type="application/json"):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.server.response = (status, content_type, body)
        self.server.truncate_body = False

    def test_plain_text_http_500_is_ollama_unavailable(self):
        self.set_response(500, "upstream exploded", "text/plain; charset=utf-8")
        with self.assertRaises(ollama_client.OllamaUnavailableError) as context:
            self.client.list_models()
        self.assertEqual(context.exception.code, "OLLAMA_UNAVAILABLE")
        self.assertFalse(context.exception.retryable)
        self.assertIn("500", str(context.exception))

    def test_json_404_is_model_not_ready(self):
        self.set_response(404, json.dumps({"error": "model 'fixture' not found"}))
        with self.assertRaises(ollama_client.ModelNotFoundError) as context:
            self.client.list_models()
        self.assertEqual(context.exception.code, "MODEL_NOT_READY")
        self.assertIn("not found", str(context.exception))

    def test_plain_text_http_404_is_model_not_ready(self):
        self.set_response(404, "not found", "text/plain")
        with self.assertRaises(ollama_client.ModelNotFoundError):
            self.client.list_models()

    def test_non_json_success_is_protocol_error(self):
        self.set_response(200, "ok", "text/plain")
        with self.assertRaises(ollama_client.UpstreamProtocolError):
            self.client.list_models()

    def test_json_http_500_preserves_upstream_message(self):
        self.set_response(500, json.dumps({"error": "fixture unavailable"}))
        with self.assertRaises(ollama_client.OllamaUnavailableError) as context:
            self.client.list_models()
        self.assertIn("fixture unavailable", str(context.exception))

    def consume_chat_stream(self):
        return list(
            self.client.chat_stream(
                "fixture",
                [{"role": "user", "content": "hello"}],
                {},
            )
        )

    def test_chat_plain_text_http_404_is_model_not_ready(self):
        self.set_response(404, "not found", "text/plain")
        with self.assertRaises(ollama_client.ModelNotFoundError):
            self.consume_chat_stream()

    def test_chat_json_http_404_preserves_message(self):
        self.set_response(404, json.dumps({"error": "model 'fixture' not found"}))
        with self.assertRaises(ollama_client.ModelNotFoundError) as context:
            self.consume_chat_stream()
        self.assertIn("not found", str(context.exception))

    def test_chat_plain_text_http_500_is_ollama_unavailable(self):
        self.set_response(500, "upstream exploded", "text/plain")
        with self.assertRaises(ollama_client.OllamaUnavailableError) as context:
            self.consume_chat_stream()
        self.assertIn("500", str(context.exception))

    def test_chat_json_http_500_preserves_message(self):
        self.set_response(500, json.dumps({"error": "fixture unavailable"}))
        with self.assertRaises(ollama_client.OllamaUnavailableError) as context:
            self.consume_chat_stream()
        self.assertIn("fixture unavailable", str(context.exception))

    def test_chat_truncated_error_body_is_upstream_disconnected(self):
        self.set_response(500, "upstream exploded", "text/plain")
        self.server.truncate_body = True
        with self.assertRaises(ollama_client.UpstreamDisconnectedError):
            self.consume_chat_stream()


if __name__ == "__main__":
    unittest.main()
