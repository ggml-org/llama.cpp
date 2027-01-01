#!/usr/bin/env python3

import os
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

import requests

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent))

from gguf.utility import SafetensorRemote


class TestSafetensorRemote(unittest.TestCase):

    @patch("gguf.utility.time.sleep")
    @patch("requests.get")
    def test_retries_transient_failures(self, mock_get, mock_sleep):
        unavailable = Mock()
        unavailable.raise_for_status.side_effect = requests.HTTPError(
            response=Mock(status_code=503))
        success = Mock()
        success.content = b"payload"
        mock_get.side_effect = [requests.ConnectionError("temporary"), unavailable, success]

        data = SafetensorRemote.get_data_by_range("https://example.com/model.safetensors", 0, 7)

        self.assertEqual(data, b"payload")
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_sleep.call_args_list, [call(0.5), call(1.0)])
        self.assertEqual(mock_get.call_args.kwargs["timeout"], 60)

    @patch("gguf.utility.time.sleep")
    @patch("requests.get")
    def test_does_not_retry_permanent_http_error(self, mock_get, mock_sleep):
        not_found = Mock()
        not_found.raise_for_status.side_effect = requests.HTTPError(
            response=Mock(status_code=404))
        mock_get.return_value = not_found

        with self.assertRaises(requests.HTTPError):
            SafetensorRemote.get_data_by_range("https://example.com/model.safetensors", 0, 7)

        mock_get.assert_called_once()
        mock_sleep.assert_not_called()

    @patch("gguf.utility.time.sleep")
    @patch("requests.get")
    def test_raises_after_retries_are_exhausted(self, mock_get, mock_sleep):
        error = requests.Timeout("temporary")
        mock_get.side_effect = error

        with self.assertRaises(requests.Timeout) as raised:
            SafetensorRemote.get_data_by_range("https://example.com/model.safetensors", 0, 7)

        self.assertIs(raised.exception, error)
        self.assertEqual(mock_get.call_count, 3)
        self.assertEqual(mock_sleep.call_args_list, [call(0.5), call(1.0)])


if __name__ == "__main__":
    unittest.main()
