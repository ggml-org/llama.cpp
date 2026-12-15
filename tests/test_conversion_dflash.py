"""Test the DFlash draft converter metadata with small synthetic configs; no GPU, weights or downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_dflash.py' -v

The cases come from the review of #33879 by @mercant1982.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from conversion.base import gguf
from conversion.qwen import DFlashModel

KEY = 'dflash.target.feature_source'
KEYS = ('feature_source', 'feature_tap_mode', 'qwen4_hc_tap')
ALIASES = {
    'attn_mix': 'attn_mix', 'mixed': 'attn_mix', 'post_next_hc_mix': 'attn_mix',
    'mean': 'mean', 'hc_mean': 'mean', 'stream_mean': 'mean',
}


def written_source(dflash_config, big_endian=False):
    """Convert a metadata-only DFlash draft and return the feature source its GGUF declares."""
    hparams = {
        'architectures': ['DFlashDraftModel'], 'model_type': 'dflash', 'num_hidden_layers': 1, 'hidden_size': 16,
        'intermediate_size': 32, 'num_attention_heads': 2, 'num_key_value_heads': 1, 'head_dim': 8,
        'vocab_size': 32, 'max_position_embeddings': 128, 'rms_norm_eps': 1e-06, 'dflash_config': dflash_config,
    }
    fixture = Path(tempfile.mkdtemp())
    try:
        (fixture / 'config.json').write_text(json.dumps(hparams))
        output = fixture / 'metadata.gguf'
        model = DFlashModel(fixture, gguf.LlamaFileType.MOSTLY_F16, output, is_big_endian=big_endian, hparams=hparams)
        model.set_gguf_parameters()
        writer = model.gguf_writer
        writer.write_header_to_file(path=output)
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file(progress=False)
        writer.close()
        reader = gguf.GGUFReader(output)
        field = reader.get_field(KEY)
        value = None if field is None else bytes(field.parts[field.data[0]]).decode('utf-8')
        del field, reader
        gc.collect()   # release the memory map before the temporary directory is removed
        return value
    finally:
        shutil.rmtree(fixture, ignore_errors=True)


class DFlashFeatureSourceTest(unittest.TestCase):
    def test_aliases(self):
        for big_endian in (False, True):
            for key in KEYS:
                for alias, expected in ALIASES.items():
                    with self.subTest(big_endian=big_endian, key=key, alias=alias):
                        self.assertEqual(written_source({key: alias}, big_endian), expected)

    def test_precedence(self):
        self.assertEqual(written_source({'feature_source': 'mean', 'feature_tap_mode': 'mixed', 'qwen4_hc_tap': 'mixed'}), 'mean')
        self.assertEqual(written_source({'feature_tap_mode': 'mixed', 'qwen4_hc_tap': 'mean'}), 'attn_mix')

    def test_missing_and_null(self):
        self.assertIsNone(written_source({}))
        self.assertIsNone(written_source({'feature_source': None}))

    def test_unknown(self):
        for key in KEYS:
            with self.subTest(key=key), self.assertRaises(ValueError):
                written_source({key: 'unrecognized'})


if __name__ == '__main__':
    unittest.main()
