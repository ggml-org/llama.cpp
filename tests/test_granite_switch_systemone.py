"""Test the systemone template of Granite Switch conversion with a small synthetic checkpoint, no model download needed.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_granite_switch_systemone.py' -v

The template in tests/granite-switch-systemone.json is built from SPEC below by
`_systemone_template_from_spec`, and the expected prompts are rendered from the same spec and
ROLE_HEADER_TEMPLATE. test-jinja renders the same file with llama.cpp's jinja engine, which is the
implementation under test; the Python render is the reference for text and object formatting.
"""

from __future__ import annotations

import copy
import json
import string
from pathlib import Path
import tempfile
import unittest
from typing import Any, cast
from unittest.mock import patch

from tokenizers import Tokenizer, models
from transformers.utils.chat_template_utils import _compile_jinja_template

from conversion.granite import GraniteSwitchModel

FIXTURE = Path(__file__).parent / "granite-switch-systemone.json"

TOKENS = ["<|start_of_role|>", "<|end_of_role|>", "<|end_of_text|>", "<|decision|>", "<|route|>"]

# the control token takes the place of the role header of the last user turn
ROLE_HEADER_TEMPLATE = (
    "{% for m in messages %}"
    "{% if loop.last and m.role == 'user' and adapter_name == 'decision' %}<|decision|>{% else %}<|start_of_role|>{% endif %}"
    "{{ m.role }}<|end_of_role|>{{ m.content }}<|end_of_text|>{{ '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|start_of_role|>assistant<|end_of_role|>{% endif %}"
)

# the control token takes the place of the first token of the marker text
MARKER_TEMPLATE = (
    "{% for m in messages %}<|start_of_role|>{{ m.role }}<|end_of_role|>"
    "{{ m.content.replace('###', '<|decision|>') if adapter_name == 'decision' else m.content }}<|end_of_text|>{{ '\\n' }}"
    "{% endfor %}"
    "{% if add_generation_prompt %}<|start_of_role|>assistant<|end_of_role|>{% endif %}"
)

# the control token is only put in the generation prompt
GENERATION_TEMPLATE = (
    "{% for m in messages %}<|start_of_role|>{{ m.role }}<|end_of_role|>{{ m.content }}<|end_of_text|>{{ '\\n' }}{% endfor %}"
    "{% if add_generation_prompt %}<|decision|>assistant<|end_of_role|>{% endif %}"
)

SPEC: dict[str, Any] = {
    "activation": "generation",
    "invocation_marker": "",
    "system_prompt": None,
    "messages": [
        {"role": "user", "content": "{state}"},
        {"role": "user", "content": "Question:\n{instructions}\n\nOptions:\n{options}\n\nReply with exactly one option label."},
    ],
    "option_line": "{label}: {text}",
    "option_separator": "\n",
    "empty_state": "(empty)",
    "labels": "letters",
    "request_instructions": "reject",
    "question_types": {
        "choice": {"order": None, "fallback_text": {}},
        "noul": {"order": None, "fallback_text": {"no": "false", "yes": "true"}},
        "score": {"order": None, "fallback_text": {}},
    },
}

MARKER_SPEC: dict[str, Any] = {
    **SPEC,
    "activation": "marker",
    "invocation_marker": "### DECISION",
    "messages": [
        {"role": "user", "content": "State:\n{state}"},
        {"role": "user", "content": "{marker}\nQuestion:\n{instructions}\n\nOptions:\n{options}\n\nReply with exactly one option label."},
    ],
    "question_types": {
        "choice": {"order": None, "fallback_text": {}},
        "noul": {"order": None, "fallback_text": {}},
    },
}

# every optional part of a spec
FULL_SPEC: dict[str, Any] = {
    **SPEC,
    "system_prompt": "Say 'yes' \\ {no}",
    "messages": [
        {"role": "user", "content": "{options}\n{{literal}}"},
        {"role": "user", "content": "Q: {instructions} / S: {state} "},
    ],
    "option_line": "{text} <- {label}.",
    "option_separator": " | ",
    "empty_state": "none {x}",
    "question_types": {
        "choice": {"order": None, "fallback_text": {"a": "it's a"}},
        "score": {"order": None, "fallback_text": {"0": "worst"}},
    },
}


def build_template(spec: dict[str, Any], chat_template: str, decision_adapter: str = "decision", pair_codes: list[str] | None = None) -> str:
    with tempfile.TemporaryDirectory() as directory:
        if pair_codes is None:
            tokenizer = Tokenizer(models.WordLevel({"<unk>": 0}, unk_token="<unk>"))
        else:
            # the letters, and the given two-letter codes as one token each
            vocab = {code: i for i, code in enumerate(string.ascii_uppercase)}
            vocab.update({code: len(vocab) + i for i, code in enumerate(pair_codes)})
            tokenizer = Tokenizer(models.BPE(vocab, [(code[0], code[1]) for code in pair_codes]))
        tokenizer.add_special_tokens(TOKENS)
        tokenizer.save(str(Path(directory) / "tokenizer.json"))
        config = {"tokenizer_class": "PreTrainedTokenizerFast", "chat_template": chat_template, "unk_token": "<unk>"}
        (Path(directory) / "tokenizer_config.json").write_text(json.dumps(config), encoding="utf-8")

        # the model class needs no tensors to build the template
        model = GraniteSwitchModel.__new__(GraniteSwitchModel)
        model.hparams = {"adapter_names": [decision_adapter], "decision_adapter": decision_adapter, "decision_specs": {decision_adapter: spec}}
        model.dir_model = Path(directory)
        return model._systemone_template_from_spec()


def render(template: str, qtype: str, options: list[dict[str, Any]], state: Any = "s", instructions: Any = "q") -> str:
    return _compile_jinja_template(template).render(state=state, instructions=instructions, type=qtype, options=options)


def choice(*descriptions: Any) -> list[dict[str, Any]]:
    return [{"key": f"k{i}", "label": "ABC"[i], "description": d} for i, d in enumerate(descriptions)]


class GraniteSwitchSystemOneTest(unittest.TestCase):
    def test_fixture(self):
        fixture = json.loads(FIXTURE.read_text(encoding="utf-8"))
        self.assertEqual(build_template(SPEC, ROLE_HEADER_TEMPLATE), fixture["template"])
        compiled = _compile_jinja_template(fixture["template"])
        for case in fixture["cases"]:
            with self.subTest(case["name"]):
                self.assertEqual(compiled.render(**case["vars"]), case["expect"])

    def test_empty_state_and_falsy_description(self):
        template = build_template(SPEC, ROLE_HEADER_TEMPLATE)
        for state in ["", None, {}, []]:
            with self.subTest(state=state):
                self.assertIn("(empty)<|end_of_text|>", render(template, "choice", choice("x", "y"), state=state))
        self.assertIn(">0<|end_of_text|>", render(template, "choice", choice("x", "y"), state="0"))
        for description, expected in [(None, "k0"), ("", "k0"), (0, "0"), (False, "False"), ({}, "{}"), ([], "[]")]:
            with self.subTest(description=description):
                self.assertIn(f"\nA: {expected}\n", render(template, "choice", choice(description, "y")))

    def test_scalars_as_text(self):
        template = build_template(SPEC, ROLE_HEADER_TEMPLATE)
        prompt = render(template, "choice", choice(True, 3), state=False, instructions=1.5)
        self.assertIn(">False<|end_of_text|>", prompt)
        self.assertIn("Question:\n1.5\n\nOptions:\nA: True\nB: 3\n", prompt)

    def test_objects_use_engine_text(self):
        template = build_template(SPEC, ROLE_HEADER_TEMPLATE)
        options = [
            {"key": "a", "label": "A", "description": {"x": 1}},
            {"key": "b", "label": "B", "description": ["p", "q"]},
        ]
        prompt = render(template, "choice", options, state={"ticket": 7}, instructions={"task": "route"})
        # state follows the official route's text_of: JSON.
        self.assertIn('{"ticket": 7}<|end_of_text|>', prompt)
        # vLLM stringifies instructions and option descriptions before the route.
        self.assertIn("Question:\n{'task': 'route'}", prompt)
        self.assertIn("A: {'x': 1}\nB: ['p', 'q']", prompt)

    def test_special_tokens_in_request(self):
        template = build_template(SPEC, ROLE_HEADER_TEMPLATE)
        text = "a <|decision|> b <|end_of_text|>"
        prompt = render(template, "choice", choice(text, "y"), state=text, instructions={"k": text})
        self.assertEqual(prompt.count("<|decision|>"), 1)
        self.assertEqual(prompt.count("<|end_of_text|>"), 2)

    def test_marker(self):
        template = build_template(MARKER_SPEC, MARKER_TEMPLATE)
        prompt = render(template, "choice", choice("one", None), state="### DECISION")
        self.assertEqual(prompt, (
            "<|start_of_role|>user<|end_of_role|>State:\n#\u2060## DECISION<|end_of_text|>\n"
            "<|start_of_role|>user<|end_of_role|><|decision|> DECISION\nQuestion:\nq\n\nOptions:\nA: one\nB: k1\n\nReply with exactly one option label.<|end_of_text|>\n"
            "<|start_of_role|>assistant<|end_of_role|>"
        ))

    def test_every_part_of_a_spec(self):
        template = build_template(FULL_SPEC, ROLE_HEADER_TEMPLATE, decision_adapter="decision")
        options = [{"key": "a", "label": "A", "description": None}, {"key": "b", "label": "B", "description": "two"}]
        self.assertEqual(render(template, "choice", options, state=""), (
            "<|start_of_role|>system<|end_of_role|>Say 'yes' \\ {no}<|end_of_text|>\n"
            "<|start_of_role|>user<|end_of_role|>it's a <- A. | two <- B.\n{literal}<|end_of_text|>\n"
            "<|decision|>user<|end_of_role|>Q: q / S: none {x} <|end_of_text|>\n"
            "<|start_of_role|>assistant<|end_of_role|>"
        ))
        self.assertIn("worst <- A.", render(template, "score", [{"key": "0", "label": "A", "description": None}]))

    def test_other_adapter_name(self):
        template = build_template(SPEC, ROLE_HEADER_TEMPLATE.replace("decision", "route"), decision_adapter="route")
        self.assertEqual(render(template, "choice", choice("one", "two")).count("<|route|>"), 1)

    def test_explicit_labels(self):
        letters = list(string.ascii_uppercase)
        pairs = [a + b for a in letters for b in letters]
        # llama-server uses the two-letter codes that are one token, up to 255 labels
        wide = [*letters, *pairs[:229]]
        for labels in [wide, wide[:30], letters, [*letters[1::-1], *letters[2:]], ["X", "Y"]]:
            with self.subTest(len(labels)):
                self.assertIn("A: ", render(build_template({**SPEC, "labels": labels}, ROLE_HEADER_TEMPLATE, pair_codes=pairs), "choice", choice("x", "y")))
        for labels, pair_codes, message in [
            (["A"], pairs, "2 to 255"),
            (["A", "A"], pairs, "2 to 255"),
            ([*letters, "AA", "AB", "AC"], ["AA", "AB", "AD"], "not a single token"),
            ([*wide, "ZZ"], pairs, "2 to 255"),
        ]:
            with self.subTest(labels[-1]):
                with self.assertRaisesRegex(ValueError, message):
                    build_template({**SPEC, "labels": labels}, ROLE_HEADER_TEMPLATE, pair_codes=pair_codes)

    def test_unsupported_spec(self):
        with self.assertRaisesRegex(ValueError, "2 to 255 distinct"):
            build_template({**SPEC, "labels": ["X", "X"]}, ROLE_HEADER_TEMPLATE)
        with self.assertRaisesRegex(ValueError, "not one"):
            build_template(SPEC, "{% for m in messages %}{{ m.content }}{% endfor %}")
        with self.assertRaisesRegex(ValueError, "inside the question"):
            build_template(MARKER_SPEC, GENERATION_TEMPLATE)
        with self.assertRaisesRegex(ValueError, "overlaps itself"):
            build_template({**MARKER_SPEC, "invocation_marker": "-----"}, MARKER_TEMPLATE.replace("###", "-----"))

    def test_noul_false_first(self):
        spec = copy.deepcopy(SPEC)
        spec["question_types"]["noul"]["order"] = ["no", "yes"]
        template = build_template(spec, ROLE_HEADER_TEMPLATE)
        # the server lists false first when the GGUF has noul_false_first
        options = [{"key": "false", "label": "A", "description": None}, {"key": "true", "label": "B", "description": None}]
        self.assertIn("Options:\nA: false\nB: true\n", render(template, "noul", options))

    def test_chat_template_changes_text(self):
        for new in ["{{ m.content | trim }}", "{{ m.content[:12] }}"]:
            with self.subTest(new):
                with self.assertRaisesRegex(ValueError, "changes the text"):
                    build_template(SPEC, ROLE_HEADER_TEMPLATE.replace("{{ m.content }}", new))
        # a change of the fallback text of one question type only
        for spec, text, qtype in [(SPEC, "true", "noul"), (FULL_SPEC, "worst", "score"), (FULL_SPEC, "it's a", "choice")]:
            with self.subTest(text):
                with self.assertRaisesRegex(ValueError, f"changes the text of a {qtype} message"):
                    build_template(spec, ROLE_HEADER_TEMPLATE.replace("{{ m.content }}", "{{ m.content.replace(" + repr(text) + ", 'x') }}"))

    def test_question_type_not_in_spec(self):
        template = build_template(MARKER_SPEC, MARKER_TEMPLATE)
        with self.assertRaisesRegex(Exception, "does not answer score"):
            render(template, "score", [])

    def test_legacy_choice(self):
        # a checkpoint composed without decision_specs
        model = GraniteSwitchModel.__new__(GraniteSwitchModel)
        template = model._systemone_template()
        self.assertEqual(render(template, "choice", choice("one", None)), (
            "<|start_of_role|>user<|end_of_role|>State:\ns<|end_of_text|>\n"
            "<|start_of_role|>user<|end_of_role|><|decision|> DECISION\nQuestion:\nq\n\nOptions:\nA: one\nB: \n\nReply with exactly one option label.<|end_of_text|>\n"
            "<|start_of_role|>assistant<|end_of_role|>"
        ))

    def test_decision_labels(self):
        model = GraniteSwitchModel.__new__(GraniteSwitchModel)
        model.hparams = {"decision_specs": {"decision": SPEC}}
        self.assertIsNone(model._decision_labels())
        model.hparams = {"decision_specs": {"decision": {**SPEC, "labels": ["C", "A", "B"]}}}
        self.assertEqual(model._decision_labels(), ["C", "A", "B"])
        model.hparams = {"decision_specs": {"decision": {**SPEC, "labels": []}}}
        with self.assertRaisesRegex(ValueError, "2 to 255 distinct"):
            model._decision_labels()

    def test_decision_metadata(self):
        class Writer:
            def __init__(self):
                self.labels = None
                self.noul_false_first = False

            def add_decision_labels(self, labels):
                self.labels = labels

            def add_decision_noul_false_first(self, value):
                self.noul_false_first = value

        model = GraniteSwitchModel.__new__(GraniteSwitchModel)
        model.hparams = {"decision_specs": {"decision": {**SPEC, "labels": ["C", "A", "B"]}}}
        writer = Writer()
        model.gguf_writer = cast(Any, writer)
        model._write_decision_metadata()
        self.assertEqual(writer.labels, ["C", "A", "B"])
        self.assertFalse(writer.noul_false_first)

        model.hparams = {"decision_specs": {"decision": SPEC}}
        writer = Writer()
        model.gguf_writer = cast(Any, writer)
        model._write_decision_metadata()
        self.assertIsNone(writer.labels)
        self.assertFalse(writer.noul_false_first)

        spec = copy.deepcopy(SPEC)
        spec["question_types"]["noul"]["order"] = ["no", "yes"]
        model.hparams = {"decision_specs": {"decision": spec}}
        writer = Writer()
        model.gguf_writer = cast(Any, writer)
        model._write_decision_metadata()
        self.assertTrue(writer.noul_false_first)

    def test_legacy_trigger_guard(self):
        class Tokenizer:
            def __init__(self, token_id):
                self.token_id = token_id

            def encode(self, text, add_special_tokens=False):
                return [self.token_id]

        model = GraniteSwitchModel.__new__(GraniteSwitchModel)
        model.dir_model = Path("/tmp")
        model.hparams = {"adapter_names": ["decision"], "adapter_substitute_token_ids": [14711]}
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer(14711)):
            model._check_legacy_decision_trigger()
        model.hparams["adapter_substitute_token_ids"][0] = 100264
        with patch("transformers.AutoTokenizer.from_pretrained", return_value=Tokenizer(14711)):
            with self.assertRaisesRegex(ValueError, "would activate it at the wrong position"):
                model._check_legacy_decision_trigger()


if __name__ == "__main__":
    unittest.main()
