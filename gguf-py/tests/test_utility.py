#!/usr/bin/env python3

import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import os
import sys

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent))

from gguf.utility import SafetensorRemote


class _RangeHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        range_header = self.headers.get("Range")
        self.server.requests.append(range_header)
        data = self.server.data
        if range_header:
            start, end = range_header.removeprefix("bytes=").split("-")
            data = data[int(start):int(end) + 1]
        self.send_response(206 if range_header else 200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, format, *args):
        pass


class TestSafetensorRemote(unittest.TestCase):

    def setUp(self):
        self.server = HTTPServer(("127.0.0.1", 0), _RangeHandler)
        self.server.data = bytes(range(32))
        self.server.requests = []
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_port}/model.safetensors"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()
        self.server.requests.clear()

    def test_range_header_is_inclusive(self):
        data = SafetensorRemote.get_data_by_range(self.url, start=4, size=10)
        self.assertEqual(data, bytes(range(4, 14)))
        self.assertEqual(self.server.requests, ["bytes=4-13"])

    def test_zero_size_does_not_request(self):
        data = SafetensorRemote.get_data_by_range(self.url, start=4, size=0)
        self.assertEqual(data, b"")
        self.assertEqual(self.server.requests, [])


if __name__ == "__main__":
    unittest.main()
