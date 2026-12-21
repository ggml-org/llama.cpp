import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.get_chat_template import get_chat_template


class TestGetChatTemplate(unittest.TestCase):
    def test_hub_standalone(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "tokenizer_config.json").write_text("{}", encoding="utf-8")
            (root / "chat_template.jinja").write_text("{{ messages }}\n", encoding="utf-8")
            hub = Mock()
            hub.hf_hub_download.side_effect = lambda repo_id, filename: root / filename
            utils = Mock(EntryNotFoundError=FileNotFoundError)
            with patch.dict(sys.modules, {"huggingface_hub": hub, "huggingface_hub.utils": utils}):
                self.assertEqual(get_chat_template("org/model"), "{{ messages }}\n")
                with self.assertRaisesRegex(ValueError, "Variant tool_use not found"):
                    get_chat_template("org/model", "tool_use")

    def test_http_standalone(self):
        requests = Mock()
        requests.get.side_effect = [
            Mock(status_code=200, content=b'{"chat_template": null}'),
            Mock(status_code=200, content=b"{{ messages }}\n"),
        ]
        with patch.dict(sys.modules, {"huggingface_hub": None, "requests": requests}):
            self.assertEqual(get_chat_template("org/model"), "{{ messages }}\n")
            requests.get.assert_called_with("https://huggingface.co/org/model/resolve/main/chat_template.jinja")

    def test_missing_template(self):
        requests = Mock()
        requests.get.side_effect = [Mock(status_code=200, content=b"{}"), Mock(status_code=404)]
        with patch.dict(sys.modules, {"huggingface_hub": None, "requests": requests}):
            with self.assertRaisesRegex(FileNotFoundError, "chat_template.jinja not found in org/model"):
                get_chat_template("org/model")

    def test_embedded_templates(self):
        requests = Mock()
        requests.get.side_effect = [
            Mock(status_code=200, content=b'{"chat_template": "inline"}'),
            Mock(status_code=200, content=b'{"chat_template": [{"name": "tool_use", "template": "tools"}]}'),
        ]
        with patch.dict(sys.modules, {"huggingface_hub": None, "requests": requests}):
            self.assertEqual(get_chat_template("org/model"), "inline")
            self.assertEqual(get_chat_template("org/model", "tool_use"), "tools")
