import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from gguf import GGUFReader, GGUFValueType, GGUFWriter
from gguf.scripts import gguf_new_metadata

SCRIPT_PATH = Path(gguf_new_metadata.__file__)


def _create_sample_gguf(path: Path) -> np.ndarray:
    data = np.arange(32, dtype=np.float32).reshape(1, 32)
    writer = GGUFWriter(path, "llama")
    writer.add_name("original-model")
    writer.add_string("general.license", "mit")
    writer.add_string("general.url", "https://example.com/model")
    writer.add_uint32("llama.context_length", 4096)
    writer.add_bool("tokenizer.ggml.add_eos_token", True)
    writer.add_float32("llama.rope.freq_base", 10000.0)
    writer.add_array("general.tags", ["tag1", "tag2"])
    writer.add_tensor("blk.0.weight", data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return data


def _create_multi_chat_template_gguf(path: Path) -> None:
    writer = GGUFWriter(path, "llama")
    writer.add_name("chat-model")
    writer.add_chat_template([
        {"name": "default", "template": "old_default"},
        {"name": "tool_use", "template": "old_tool"},
    ])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _create_zero_tensor_gguf(path: Path) -> None:
    writer = GGUFWriter(path, "llama")
    writer.add_name("meta-only")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def _run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT_PATH), *args],
        input="",
        capture_output=True,
        text=True,
    )


@pytest.mark.parametrize("type_name,raw_value,expected_type,expected_value", [
    ("u8", "0", GGUFValueType.UINT8, 0),
    ("u8", "255", GGUFValueType.UINT8, 255),
    ("UINT8", "42", GGUFValueType.UINT8, 42),
    ("i8", "-128", GGUFValueType.INT8, -128),
    ("i8", "127", GGUFValueType.INT8, 127),
    ("u16", "0", GGUFValueType.UINT16, 0),
    ("u16", "65535", GGUFValueType.UINT16, 65535),
    ("i16", "-32768", GGUFValueType.INT16, -32768),
    ("i16", "32767", GGUFValueType.INT16, 32767),
    ("u32", "0", GGUFValueType.UINT32, 0),
    ("u32", "4294967295", GGUFValueType.UINT32, 4294967295),
    ("uint32", "32768", GGUFValueType.UINT32, 32768),
    ("i32", "-2147483648", GGUFValueType.INT32, -2147483648),
    ("i32", "2147483647", GGUFValueType.INT32, 2147483647),
    ("u64", "0", GGUFValueType.UINT64, 0),
    ("u64", "18446744073709551615", GGUFValueType.UINT64, 18446744073709551615),
    ("i64", "-9223372036854775808", GGUFValueType.INT64, -9223372036854775808),
    ("i64", "9223372036854775807", GGUFValueType.INT64, 9223372036854775807),
    ("f32", "-0.5", GGUFValueType.FLOAT32, -0.5),
    ("float32", "1e-6", GGUFValueType.FLOAT32, 1e-6),
    ("f64", "1e300", GGUFValueType.FLOAT64, 1e300),
    ("FLOAT64", "-3.141592653589793", GGUFValueType.FLOAT64, -3.141592653589793),
    ("bool", "true", GGUFValueType.BOOL, True),
    ("BOOL", "True", GGUFValueType.BOOL, True),
    ("bool", "1", GGUFValueType.BOOL, True),
    ("bool", "false", GGUFValueType.BOOL, False),
    ("bool", "FALSE", GGUFValueType.BOOL, False),
    ("bool", "0", GGUFValueType.BOOL, False),
    ("bool", "", GGUFValueType.BOOL, False),
    ("str", "apache-2.0", GGUFValueType.STRING, "apache-2.0"),
    ("string", "", GGUFValueType.STRING, ""),
])
def test_parse_scalar_value_valid(type_name, raw_value, expected_type, expected_value):
    details = gguf_new_metadata.parse_scalar_value(type_name, raw_value)
    assert details.type == expected_type
    assert details.value == expected_value


def test_parse_scalar_value_special_floats():
    pos_inf = gguf_new_metadata.parse_scalar_value("f32", "inf")
    assert pos_inf.type == GGUFValueType.FLOAT32
    assert math.isinf(pos_inf.value) and pos_inf.value > 0

    neg_inf = gguf_new_metadata.parse_scalar_value("f64", "-inf")
    assert neg_inf.type == GGUFValueType.FLOAT64
    assert math.isinf(neg_inf.value) and neg_inf.value < 0

    nan_val = gguf_new_metadata.parse_scalar_value("f32", "nan")
    assert nan_val.type == GGUFValueType.FLOAT32
    assert math.isnan(nan_val.value)


@pytest.mark.parametrize("type_name,raw_value", [
    ("unknown", "1"),
    ("int", "1"),
    ("float", "1.0"),
    ("array", "1"),
    ("ARRAY", "1"),
    ("u8", "-1"),
    ("u8", "256"),
    ("i8", "-129"),
    ("i8", "128"),
    ("u16", "-1"),
    ("u16", "65536"),
    ("i16", "-32769"),
    ("i16", "32768"),
    ("u32", "-1"),
    ("u32", "4294967296"),
    ("i32", "-2147483649"),
    ("i32", "2147483648"),
    ("u64", "-1"),
    ("u64", "18446744073709551616"),
    ("i64", "-9223372036854775809"),
    ("i64", "9223372036854775808"),
    ("u32", "1.5"),
    ("i32", "abc"),
    ("u32", ""),
    ("bool", "yes"),
    ("bool", "no"),
    ("bool", "2"),
    ("bool", " false "),
    ("f32", "not-a-float"),
    ("f32", "1e40"),
    ("f32", "-1e40"),
    ("f64", "1e400"),
    ("f64", "-1e400"),
])
def test_parse_scalar_value_invalid(type_name, raw_value):
    with pytest.raises(ValueError):
        gguf_new_metadata.parse_scalar_value(type_name, raw_value)


def test_cli_add_new_scalar_keys(tmp_path):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    tensor_data = _create_sample_gguf(src)

    result = _run_cli(
        str(src), str(dst),
        "--set", "tokenizer.ggml.add_bos_token", "bool", "false",
        "--set", "custom.empty_bool", "bool", "",
        "--set", "custom.str", "str", "hello",
        "--set", "custom.empty_str", "str", "",
        "--set", "custom.u8", "u8", "255",
        "--set", "custom.i8", "i8", "-128",
        "--set", "custom.u64", "u64", "18446744073709551615",
        "--set", "custom.i64", "i64", "-9223372036854775808",
        "--set", "custom.f32", "f32", "-0.25",
        "--set", "custom.f64", "f64", "0.123456789012345",
    )
    assert result.returncode == 0, result.stderr

    reader = GGUFReader(dst)
    assert reader.fields["tokenizer.ggml.add_bos_token"].types == [GGUFValueType.BOOL]
    assert reader.fields["tokenizer.ggml.add_bos_token"].contents() is False
    assert reader.fields["custom.empty_bool"].types == [GGUFValueType.BOOL]
    assert reader.fields["custom.empty_bool"].contents() is False
    assert reader.fields["custom.str"].types == [GGUFValueType.STRING]
    assert reader.fields["custom.str"].contents() == "hello"
    assert reader.fields["custom.empty_str"].types == [GGUFValueType.STRING]
    assert reader.fields["custom.empty_str"].contents() == ""
    assert reader.fields["custom.u8"].types == [GGUFValueType.UINT8]
    assert reader.fields["custom.u8"].contents() == 255
    assert reader.fields["custom.i8"].types == [GGUFValueType.INT8]
    assert reader.fields["custom.i8"].contents() == -128
    assert reader.fields["custom.u64"].types == [GGUFValueType.UINT64]
    assert reader.fields["custom.u64"].contents() == 18446744073709551615
    assert reader.fields["custom.i64"].types == [GGUFValueType.INT64]
    assert reader.fields["custom.i64"].contents() == -9223372036854775808
    assert reader.fields["custom.f32"].types == [GGUFValueType.FLOAT32]
    assert reader.fields["custom.f32"].contents() == pytest.approx(-0.25)
    assert reader.fields["custom.f64"].types == [GGUFValueType.FLOAT64]
    assert reader.fields["custom.f64"].contents() == pytest.approx(0.123456789012345)

    # Existing metadata and tensors remain intact
    assert reader.fields["general.name"].contents() == "original-model"
    assert reader.fields["general.tags"].contents() == ["tag1", "tag2"]
    assert len(reader.tensors) == 1
    np.testing.assert_array_equal(reader.tensors[0].data, tensor_data)


def test_cli_set_dash_and_negative_values(tmp_path):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    _create_sample_gguf(src)

    result = _run_cli(
        str(src), str(dst),
        "--set", "custom.sci", "f32", "-1e-5",
        "--set", "custom.neginf", "f64", "-inf",
        "--set", "custom.negnan", "f32", "-nan",
        "--set", "custom.negdot", "f32", "-1.",
        "--set", "custom.negunder", "i32", "-1_000",
        "--set", "custom.dash", "str", "-foo",
        "--set", "custom.ddash", "str", "--bar",
        "--set", "custom.set_val", "str", "--set",
        "--general-name=--set",
    )
    assert result.returncode == 0, result.stderr

    reader = GGUFReader(dst)
    assert reader.fields["custom.sci"].contents() == pytest.approx(-1e-5)
    assert math.isinf(reader.fields["custom.neginf"].contents()) and reader.fields["custom.neginf"].contents() < 0
    assert math.isnan(reader.fields["custom.negnan"].contents())
    assert reader.fields["custom.negdot"].contents() == pytest.approx(-1.0)
    assert reader.fields["custom.negunder"].contents() == -1000
    assert reader.fields["custom.dash"].contents() == "-foo"
    assert reader.fields["custom.ddash"].contents() == "--bar"
    assert reader.fields["custom.set_val"].contents() == "--set"
    assert reader.fields["general.name"].contents() == "--set"


def test_cli_set_preparse_edge_cases(tmp_path):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    _create_sample_gguf(src)

    help_res = _run_cli("--help")
    assert help_res.returncode == 0
    assert "--set KEY TYPE VALUE" in help_res.stdout

    incomplete = _run_cli(str(src), str(dst), "--set", "custom.key", "str")
    assert incomplete.returncode != 0
    assert "expected 3 arguments" in incomplete.stderr

    after_dashdash = _run_cli("--set", "custom.key", "str", "-foo", "--", str(src), str(dst))
    assert after_dashdash.returncode == 0, after_dashdash.stderr
    assert GGUFReader(dst).fields["custom.key"].contents() == "-foo"

    literal_set_src = tmp_path / "--set"
    literal_set_dst = tmp_path / "dash_out.gguf"
    _create_sample_gguf(literal_set_src)
    literal_set_res = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--set", "custom.key", "str", "-foo", "--", "--set", str(literal_set_dst)],
        cwd=tmp_path,
        input="",
        capture_output=True,
        text=True,
    )
    assert literal_set_res.returncode == 0, literal_set_res.stderr
    assert GGUFReader(literal_set_dst).fields["custom.key"].contents() == "-foo"

    flag_arity = _run_cli(str(src), str(dst), "--general-name", "--set", "custom.key", "str", "val")
    assert flag_arity.returncode != 0
    assert "expected one argument" in flag_arity.stderr


def test_cli_update_existing_scalar_keys_and_change_type(tmp_path):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    _create_sample_gguf(src)

    result = _run_cli(
        str(src), str(dst),
        "--set", "general.license", "str", "apache-2.0",
        "--set", "llama.context_length", "u32", "16384",
        "--set", "llama.context_length", "u64", "32768",
        "--set", "tokenizer.ggml.add_eos_token", "bool", "0",
        "--set", "llama.rope.freq_base", "f64", "500000.5",
    )
    assert result.returncode == 0, result.stderr

    reader = GGUFReader(dst)
    assert reader.fields["general.license"].types == [GGUFValueType.STRING]
    assert reader.fields["general.license"].contents() == "apache-2.0"
    assert reader.fields["llama.context_length"].types == [GGUFValueType.UINT64]
    assert reader.fields["llama.context_length"].contents() == 32768
    assert reader.fields["tokenizer.ggml.add_eos_token"].types == [GGUFValueType.BOOL]
    assert reader.fields["tokenizer.ggml.add_eos_token"].contents() is False
    assert reader.fields["llama.rope.freq_base"].types == [GGUFValueType.FLOAT64]
    assert reader.fields["llama.rope.freq_base"].contents() == pytest.approx(500000.5)


def test_cli_set_chat_template_preserves_siblings(tmp_path):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    _create_multi_chat_template_gguf(src)

    result = _run_cli(
        str(src), str(dst),
        "--set", "tokenizer.chat_template", "str", "new_default",
    )
    assert result.returncode == 0, result.stderr

    reader = GGUFReader(dst)
    assert reader.fields["tokenizer.chat_template"].contents() == "new_default"
    assert reader.fields["tokenizer.chat_templates"].contents() == ["tool_use"]
    assert reader.fields["tokenizer.chat_template.tool_use"].contents() == "old_tool"


def test_cli_chat_template_file_empty_clears_templates(tmp_path):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    empty_jinja = tmp_path / "empty.jinja"
    empty_jinja.write_text("", encoding="utf-8")
    _create_multi_chat_template_gguf(src)

    result = _run_cli(
        str(src), str(dst),
        "--chat-template-file", str(empty_jinja),
    )
    assert result.returncode == 0, result.stderr

    reader = GGUFReader(dst)
    assert "tokenizer.chat_template" not in reader.fields
    assert "tokenizer.chat_templates" not in reader.fields
    assert "tokenizer.chat_template.tool_use" not in reader.fields


def test_cli_set_alignment_on_zero_tensor_gguf(tmp_path):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    _create_zero_tensor_gguf(src)

    result = _run_cli(
        str(src), str(dst),
        "--set", "general.alignment", "u32", "1024",
    )
    assert result.returncode == 0, result.stderr
    assert dst.stat().st_size >= 1024
    assert dst.stat().st_size % 1024 == 0

    reader = GGUFReader(dst)
    assert reader.alignment == 1024
    assert reader.fields["general.alignment"].contents() == 1024
    assert len(reader.tensors) == 0


def test_cli_interactions_with_existing_flags_and_special_keys(tmp_path):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    tensor_data = _create_sample_gguf(src)
    dst.write_bytes(b"stale")

    result = _run_cli(
        str(src), str(dst),
        "--general-name", "renamed-model",
        "--remove-metadata", "general.url",
        "--set", "general.architecture", "str", "qwen2",
        "--set", "general.alignment", "u32", "64",
        "--set", "tokenizer.chat_template", "str", "",
        "--set", "custom.flag", "bool", "1",
        "--force",
        "--verbose",
    )
    assert result.returncode == 0, result.stderr

    reader = GGUFReader(dst)
    assert reader.fields["general.name"].contents() == "renamed-model"
    assert "general.url" not in reader.fields
    assert reader.fields["general.architecture"].contents() == "qwen2"
    assert reader.fields["general.alignment"].contents() == 64
    assert reader.alignment == 64
    assert reader.fields["tokenizer.chat_template"].contents() == ""
    assert reader.fields["custom.flag"].contents() is True
    np.testing.assert_array_equal(reader.tensors[0].data, tensor_data)


@pytest.mark.parametrize("cli_args,expected_err", [
    (["--remove-metadata", "general.license", "--set", "general.license", "str", "apache-2.0"], "cannot both remove and set"),
    (["--general-name", "foo", "--set", "general.name", "str", "bar"], "--general-name"),
    (["--general-description", "desc", "--set", "general.description", "str", "bar"], "--general-description"),
    (["--pre-tokenizer", "gpt2", "--set", "tokenizer.ggml.pre", "str", "llama3"], "--pre-tokenizer"),
    (["--chat-template", "tpl", "--set", "tokenizer.chat_template", "str", "other"], "--chat-template"),
    (["--chat-template", "tpl", "--set", "tokenizer.chat_templates", "str", "other"], "--chat-template"),
    (["--chat-template", "tpl", "--set", "tokenizer.chat_template.tool_use", "str", "other"], "--chat-template"),
    (["--chat-template-file", "missing.jinja", "--set", "tokenizer.chat_template", "str", "other"], "--chat-template-file"),
    (["--chat-template-config", "missing.json", "--set", "tokenizer.chat_template.rag", "str", "other"], "--chat-template-config"),
    (["--special-token", "bos", "<s>", "--set", "tokenizer.ggml.bos_token_id", "u32", "1"], "--special-token"),
    (["--special-token-by-id", "eos", "2", "--set", "tokenizer.ggml.eos_token_id", "u32", "2"], "--special-token-by-id"),
])
def test_cli_conflicts_rejected_before_prompt_or_io(tmp_path, cli_args, expected_err):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    _create_sample_gguf(src)
    sentinel = b"existing-output-untouched"
    dst.write_bytes(sentinel)

    result = _run_cli(str(src), str(dst), *cli_args)
    assert result.returncode != 0
    assert expected_err in result.stderr
    assert dst.read_bytes() == sentinel


@pytest.mark.parametrize("set_args,expected_err", [
    (["custom.key", "bogus", "1"], "Unknown scalar type"),
    (["custom.key", "array", "1"], "Unknown scalar type"),
    (["custom.key", "u8", "256"], "out of range"),
    (["custom.key", "u32", "-1"], "out of range"),
    (["custom.key", "bool", "yes"], "Invalid bool value"),
    (["custom.key", "f32", "1e40"], "out of range"),
    (["", "str", "val"], "must not be empty"),
    (["GGUF.version", "u32", "2"], "virtual GGUF header field"),
    (["general.architecture", "u32", "1"], "must be a non-empty str"),
    (["general.architecture", "str", ""], "must be a non-empty str"),
    (["general.alignment", "u32", "0"], "non-zero power-of-two u32"),
    (["general.alignment", "u32", "48"], "non-zero power-of-two u32"),
    (["general.alignment", "str", "64"], "non-zero power-of-two u32"),
    (["general.tags", "str", "not-an-array"], "cannot set array metadata key"),
])
def test_cli_errors_leave_output_untouched(tmp_path, set_args, expected_err):
    src = tmp_path / "in.gguf"
    dst = tmp_path / "out.gguf"
    _create_sample_gguf(src)
    sentinel = b"existing-output-untouched"
    dst.write_bytes(sentinel)

    result = _run_cli(str(src), str(dst), "--force", "--set", *set_args)
    assert result.returncode != 0
    assert expected_err in result.stderr
    assert dst.read_bytes() == sentinel
