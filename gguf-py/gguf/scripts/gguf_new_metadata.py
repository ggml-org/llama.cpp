#!/usr/bin/env python3
from __future__ import annotations

import logging
import argparse
import math
import os
import struct
import sys
import json
from pathlib import Path

from tqdm import tqdm
from typing import Any, Sequence, NamedTuple

# Necessary to load the local gguf package
if "NO_LOCAL_GGUF" not in os.environ and (Path(__file__).parent.parent.parent.parent / 'gguf-py').exists():
    sys.path.insert(0, str(Path(__file__).parent.parent.parent))

import gguf

logger = logging.getLogger("gguf-new-metadata")

SCALAR_VALUE_TYPES: dict[str, gguf.GGUFValueType] = {
    'u8':   gguf.GGUFValueType.UINT8,
    'i8':   gguf.GGUFValueType.INT8,
    'u16':  gguf.GGUFValueType.UINT16,
    'i16':  gguf.GGUFValueType.INT16,
    'u32':  gguf.GGUFValueType.UINT32,
    'i32':  gguf.GGUFValueType.INT32,
    'u64':  gguf.GGUFValueType.UINT64,
    'i64':  gguf.GGUFValueType.INT64,
    'f32':  gguf.GGUFValueType.FLOAT32,
    'f64':  gguf.GGUFValueType.FLOAT64,
    'bool': gguf.GGUFValueType.BOOL,
    'str':  gguf.GGUFValueType.STRING,
}

INT_BOUNDS: dict[gguf.GGUFValueType, tuple[int, int]] = {
    gguf.GGUFValueType.UINT8:  (0, (1 << 8) - 1),
    gguf.GGUFValueType.INT8:   (-(1 << 7), (1 << 7) - 1),
    gguf.GGUFValueType.UINT16: (0, (1 << 16) - 1),
    gguf.GGUFValueType.INT16:  (-(1 << 15), (1 << 15) - 1),
    gguf.GGUFValueType.UINT32: (0, (1 << 32) - 1),
    gguf.GGUFValueType.INT32:  (-(1 << 31), (1 << 31) - 1),
    gguf.GGUFValueType.UINT64: (0, (1 << 64) - 1),
    gguf.GGUFValueType.INT64:  (-(1 << 63), (1 << 63) - 1),
}


class MetadataDetails(NamedTuple):
    type: gguf.GGUFValueType
    value: Any
    description: str = ''
    sub_type: gguf.GGUFValueType | None = None


def parse_scalar_type(type_name: str) -> gguf.GGUFValueType:
    val_type = SCALAR_VALUE_TYPES.get(type_name.lower())
    if val_type is None:
        member = gguf.GGUFValueType.__members__.get(type_name.upper())
        if member is not None and member != gguf.GGUFValueType.ARRAY:
            val_type = member
    if val_type is None:
        valid = ', '.join(SCALAR_VALUE_TYPES)
        raise ValueError(f'Unknown scalar type {type_name!r}, expected one of: {valid}')
    return val_type


def parse_scalar_value(type_name: str, raw_value: str) -> MetadataDetails:
    val_type = parse_scalar_type(type_name)

    if val_type == gguf.GGUFValueType.STRING:
        return MetadataDetails(val_type, raw_value)

    if val_type == gguf.GGUFValueType.BOOL:
        lowered = raw_value.lower()
        if lowered not in ('true', 'false', '1', '0', ''):
            raise ValueError(f'Invalid bool value {raw_value!r}, expected true/false or 1/0')
        return MetadataDetails(val_type, lowered in ('true', '1'))

    if val_type in INT_BOUNDS:
        try:
            parsed_int = int(raw_value)
        except ValueError as exc:
            raise ValueError(f'Invalid {type_name} value {raw_value!r}') from exc
        min_val, max_val = INT_BOUNDS[val_type]
        if not (min_val <= parsed_int <= max_val):
            raise ValueError(f'Value {raw_value!r} out of range for {type_name} ({min_val}..{max_val})')
        return MetadataDetails(val_type, parsed_int)

    try:
        parsed_float = float(raw_value)
    except ValueError as exc:
        raise ValueError(f'Invalid {type_name} value {raw_value!r}') from exc
    if math.isinf(parsed_float) and raw_value.strip().lower() not in ('inf', '+inf', '-inf', 'infinity', '+infinity', '-infinity'):
        raise ValueError(f'Value {raw_value!r} out of range for {type_name}')
    if val_type == gguf.GGUFValueType.FLOAT32:
        try:
            struct.pack('<f', parsed_float)
        except OverflowError as exc:
            raise ValueError(f'Value {raw_value!r} out of range for {type_name}') from exc
    return MetadataDetails(val_type, parsed_float)


def extract_set_args(parser: argparse.ArgumentParser, argv: Sequence[str]) -> tuple[list[str], list[tuple[str, str, str]]]:
    # Extract --set triplets before argparse so negative floats and dash-prefixed values are not treated as options.
    option_arities: dict[str, int] = {}
    for action in parser._actions:
        if not action.option_strings:
            continue
        if action.nargs is None:
            arity = 1
        elif isinstance(action.nargs, int):
            arity = action.nargs
        else:
            arity = 0
        for opt in action.option_strings:
            option_arities[opt] = arity

    remaining: list[str] = []
    set_args: list[tuple[str, str, str]] = []
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == '--':
            remaining.extend(argv[i:])
            break

        matched_opt: str | None = None
        if tok in option_arities:
            matched_opt = tok
        elif parser.allow_abbrev and tok.startswith('--') and '=' not in tok:
            matches = [opt for opt in option_arities if opt.startswith(tok)]
            if len(matches) == 1:
                matched_opt = matches[0]

        if matched_opt == '--set':
            if i + 3 < len(argv):
                set_args.append((argv[i + 1], argv[i + 2], argv[i + 3]))
                i += 4
                continue
            remaining.extend(argv[i:])
            break

        if matched_opt is not None:
            end = min(i + 1 + option_arities[matched_opt], len(argv))
            remaining.extend(argv[i:end])
            i = end
            continue

        remaining.append(tok)
        i += 1

    return remaining, set_args


def is_chat_template_key(key: str) -> bool:
    return (
        key == gguf.Keys.Tokenizer.CHAT_TEMPLATE
        or key == gguf.Keys.Tokenizer.CHAT_TEMPLATES
        or key.startswith(f'{gguf.Keys.Tokenizer.CHAT_TEMPLATE}.')
    )


def get_field_data(reader: gguf.GGUFReader, key: str) -> Any:
    field = reader.get_field(key)

    return field.contents() if field else None


def find_token(token_list: Sequence[int], token: str) -> Sequence[int]:
    token_ids = [index for index, value in enumerate(token_list) if value == token]

    if len(token_ids) == 0:
        raise LookupError(f'Unable to find "{token}" in token list!')

    return token_ids


def copy_with_new_metadata(reader: gguf.GGUFReader, writer: gguf.GGUFWriter, new_metadata: dict[str, MetadataDetails], remove_metadata: Sequence[str], replace_chat_templates: bool = True) -> None:
    for field in reader.fields.values():
        # Suppress virtual fields and fields written by GGUFWriter
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith('GGUF.'):
            logger.debug(f'Suppressing {field.name}')
            continue

        # Skip old chat templates if we have new ones
        if replace_chat_templates and field.name.startswith(gguf.Keys.Tokenizer.CHAT_TEMPLATE) and gguf.Keys.Tokenizer.CHAT_TEMPLATE in new_metadata:
            logger.debug(f'Skipping {field.name}')
            continue

        if field.name in remove_metadata:
            logger.debug(f'Removing {field.name}')
            continue

        val_type = field.types[0]
        sub_type = field.types[-1] if val_type == gguf.GGUFValueType.ARRAY else None
        old_val = MetadataDetails(val_type, field.contents(), sub_type=sub_type)
        val = new_metadata.get(field.name, old_val)

        if field.name in new_metadata:
            logger.debug(f'Modifying {field.name}: "{old_val.value}" -> "{val.value}" {val.description}')
            del new_metadata[field.name]
        elif val.value is not None:
            logger.debug(f'Copying {field.name}')

        if val.value is not None:
            writer.add_key_value(field.name, val.value, val.type, sub_type=sub_type if val.sub_type is None else val.sub_type)

    if replace_chat_templates and gguf.Keys.Tokenizer.CHAT_TEMPLATE in new_metadata:
        logger.debug('Adding chat template(s)')
        writer.add_chat_template(new_metadata[gguf.Keys.Tokenizer.CHAT_TEMPLATE].value)
        del new_metadata[gguf.Keys.Tokenizer.CHAT_TEMPLATE]

    for key, val in new_metadata.items():
        logger.debug(f'Adding {key}: "{val.value}" {val.description}')
        writer.add_key_value(key, val.value, val.type)

    total_bytes = 0

    for tensor in reader.tensors:
        total_bytes += tensor.n_bytes
        writer.add_tensor_info(tensor.name, tensor.data.shape, tensor.data.dtype, tensor.data.nbytes, tensor.tensor_type)

    bar = tqdm(desc="Writing", total=total_bytes, unit="byte", unit_scale=True)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()

    if writer.fout is not None:
        for fout in writer.fout:
            writer.write_padding(fout, fout.tell())

    for tensor in reader.tensors:
        writer.write_tensor_data(tensor.data, tensor_endianess=reader.endianess)
        bar.update(tensor.n_bytes)

    writer.close()


def main() -> None:
    tokenizer_metadata = (getattr(gguf.Keys.Tokenizer, n) for n in gguf.Keys.Tokenizer.__dict__.keys() if not n.startswith('_'))
    token_names = dict((n.split('.')[-1][:-len('_token_id')], n) for n in tokenizer_metadata if n.endswith('_token_id'))

    parser = argparse.ArgumentParser(description="Make a copy of a GGUF file with new metadata")
    parser.add_argument("input",                                       type=Path, help="GGUF format model input filename")
    parser.add_argument("output",                                      type=Path, help="GGUF format model output filename")
    parser.add_argument("--general-name",                              type=str,  help="The models general.name", metavar='"name"')
    parser.add_argument("--general-description",                       type=str,  help="The models general.description", metavar='"Description ..."')
    parser.add_argument("--chat-template",                             type=str,  help="Chat template string (or JSON string containing templates)", metavar='"{% ... %} ..."')
    parser.add_argument("--chat-template-config",                      type=Path, help="Config file containing chat template(s)", metavar='tokenizer_config.json')
    parser.add_argument("--chat-template-file",                        type=Path, help="Jinja file containing chat template", metavar='chat_template.jinja')
    parser.add_argument("--pre-tokenizer",                             type=str,  help="The models tokenizer.ggml.pre", metavar='"pre tokenizer"')
    parser.add_argument("--remove-metadata",      action="append",     type=str,  help="Remove metadata (by key name) from output model", metavar='general.url')
    parser.add_argument("--set",                  action="append",     type=str,  help=f"Set or add a scalar metadata key (types: {', '.join(SCALAR_VALUE_TYPES)})", nargs=3, metavar=('KEY', 'TYPE', 'VALUE'))
    parser.add_argument("--special-token",        action="append",     type=str,  help="Special token by value", nargs=2, metavar=(' | '.join(token_names.keys()), '"<token>"'))
    parser.add_argument("--special-token-by-id",  action="append",     type=str,  help="Special token by id", nargs=2, metavar=(' | '.join(token_names.keys()), '0'))
    parser.add_argument("--force",                action="store_true",            help="Bypass warnings without confirmation")
    parser.add_argument("--verbose",              action="store_true",            help="Increase output verbosity")
    raw_argv = sys.argv[1:] if len(sys.argv) > 2 else ["--help"]
    remaining_argv, set_args = extract_set_args(parser, raw_argv)
    args = parser.parse_args(remaining_argv)

    if args.output.exists() and args.input.samefile(args.output):
        parser.error("input and output must be different files")

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)

    new_metadata: dict[str, MetadataDetails] = {}
    remove_metadata = args.remove_metadata or []
    remove_metadata_set = set(remove_metadata)

    dedicated_flags: dict[str, str] = {}
    if args.general_name is not None:
        dedicated_flags[gguf.Keys.General.NAME] = '--general-name'
    if args.general_description is not None:
        dedicated_flags[gguf.Keys.General.DESCRIPTION] = '--general-description'
    if args.pre_tokenizer is not None:
        dedicated_flags[gguf.Keys.Tokenizer.PRE] = '--pre-tokenizer'
    for name, _ in args.special_token or []:
        if name in token_names:
            dedicated_flags[token_names[name]] = '--special-token'
    for name, _ in args.special_token_by_id or []:
        if name in token_names:
            dedicated_flags[token_names[name]] = '--special-token-by-id'

    chat_template_flag: str | None = None
    if args.chat_template is not None:
        chat_template_flag = '--chat-template'
    elif args.chat_template_config is not None:
        chat_template_flag = '--chat-template-config'
    elif args.chat_template_file is not None:
        chat_template_flag = '--chat-template-file'

    set_metadata: dict[str, MetadataDetails] = {}
    set_keys: list[str] = []
    for key, type_name, raw_value in set_args:
        if not key:
            parser.error("metadata key must not be empty")
        if key.startswith('GGUF.'):
            parser.error(f'cannot set virtual GGUF header field {key!r}')
        if key in remove_metadata_set:
            parser.error(f'cannot both remove and set metadata key {key!r}')
        if key in dedicated_flags:
            parser.error(f'cannot set {key!r} with both --set and {dedicated_flags[key]}')
        if chat_template_flag is not None and is_chat_template_key(key):
            parser.error(f'cannot set {key!r} with both --set and {chat_template_flag}')
        try:
            details = parse_scalar_value(type_name, raw_value)
        except ValueError as exc:
            parser.error(f'--set {key}: {exc}')
        if key == gguf.Keys.General.ARCHITECTURE and (details.type != gguf.GGUFValueType.STRING or not details.value):
            parser.error(f'{gguf.Keys.General.ARCHITECTURE!r} must be a non-empty str')
        if key == gguf.Keys.General.ALIGNMENT and (details.type != gguf.GGUFValueType.UINT32 or details.value == 0 or (details.value & (details.value - 1)) != 0):
            parser.error(f'{gguf.Keys.General.ALIGNMENT!r} must be a non-zero power-of-two u32')
        set_metadata[key] = details
        if key not in set_keys:
            set_keys.append(key)

    replace_chat_templates = False

    if args.general_name:
        new_metadata[gguf.Keys.General.NAME] = MetadataDetails(gguf.GGUFValueType.STRING, args.general_name)

    if args.general_description:
        new_metadata[gguf.Keys.General.DESCRIPTION] = MetadataDetails(gguf.GGUFValueType.STRING, args.general_description)

    if args.chat_template:
        new_metadata[gguf.Keys.Tokenizer.CHAT_TEMPLATE] = MetadataDetails(gguf.GGUFValueType.STRING, json.loads(args.chat_template) if args.chat_template.startswith('[') else args.chat_template)
        replace_chat_templates = True

    if args.chat_template_config:
        with open(args.chat_template_config, 'r', encoding='utf-8') as fp:
            config = json.load(fp)
            template = config.get('chat_template')
            if template:
                new_metadata[gguf.Keys.Tokenizer.CHAT_TEMPLATE] = MetadataDetails(gguf.GGUFValueType.STRING, template)
                replace_chat_templates = True

    if args.chat_template_file:
        with open(args.chat_template_file, 'r', encoding='utf-8') as fp:
            template = fp.read()
            new_metadata[gguf.Keys.Tokenizer.CHAT_TEMPLATE] = MetadataDetails(gguf.GGUFValueType.STRING, template)
            replace_chat_templates = True

    if args.pre_tokenizer:
        new_metadata[gguf.Keys.Tokenizer.PRE] = MetadataDetails(gguf.GGUFValueType.STRING, args.pre_tokenizer)

    new_metadata.update(set_metadata)

    if remove_metadata:
        logger.warning('*** Warning *** Warning *** Warning **')
        logger.warning('* Most metadata is required for a fully functional GGUF file,')
        logger.warning('* removing crucial metadata may result in a corrupt output file!')

        if not args.force:
            logger.warning('* Enter exactly YES if you are positive you want to proceed:')
            response = input('YES, I am sure> ')
            if response != 'YES':
                logger.info("You didn't enter YES. Okay then, see ya!")
                sys.exit(0)

    logger.info(f'* Loading: {args.input}')
    reader = gguf.GGUFReader(args.input, 'r')

    for key in set_keys:
        existing = reader.get_field(key)
        if existing is not None and existing.types and existing.types[0] == gguf.GGUFValueType.ARRAY:
            parser.error(f'cannot set array metadata key {key!r} with --set')

    arch = get_field_data(reader, gguf.Keys.General.ARCHITECTURE)
    if gguf.Keys.General.ARCHITECTURE in new_metadata:
        arch = new_metadata.pop(gguf.Keys.General.ARCHITECTURE).value

    token_list = get_field_data(reader, gguf.Keys.Tokenizer.LIST) or []

    for name, token in args.special_token or []:
        if name not in token_names:
            logger.warning(f'Unknown special token "{name}", ignoring...')
        else:
            ids = find_token(token_list, token)
            new_metadata[token_names[name]] = MetadataDetails(gguf.GGUFValueType.UINT32, ids[0], f'= {token}')

            if len(ids) > 1:
                logger.warning(f'Multiple "{token}" tokens found, choosing ID {ids[0]}, use --special-token-by-id if you want another:')
                logger.warning(', '.join(str(i) for i in ids))

    for name, id_string in args.special_token_by_id or []:
        if name not in token_names:
            logger.warning(f'Unknown special token "{name}", ignoring...')
        elif not id_string.isdecimal():
            raise LookupError(f'Token ID "{id_string}" is not a valid ID!')
        else:
            id_int = int(id_string)

            if id_int >= 0 and id_int < len(token_list):
                new_metadata[token_names[name]] = MetadataDetails(gguf.GGUFValueType.UINT32, id_int, f'= {token_list[id_int]}')
            else:
                raise LookupError(f'Token ID {id_int} is not within token list!')

    if os.path.isfile(args.output) and not args.force:
        logger.warning('*** Warning *** Warning *** Warning **')
        logger.warning(f'* The "{args.output}" GGUF file already exists, it will be overwritten!')
        logger.warning('* Enter exactly YES if you are positive you want to proceed:')
        response = input('YES, I am sure> ')
        if response != 'YES':
            logger.info("You didn't enter YES. Okay then, see ya!")
            sys.exit(0)

    logger.info(f'* Writing: {args.output}')
    writer = gguf.GGUFWriter(args.output, arch=arch, endianess=reader.endianess)

    if gguf.Keys.General.ALIGNMENT in new_metadata:
        alignment = new_metadata[gguf.Keys.General.ALIGNMENT].value
    else:
        alignment = get_field_data(reader, gguf.Keys.General.ALIGNMENT)
    if alignment is not None:
        logger.debug(f'Setting custom alignment: {alignment}')
        writer.data_alignment = alignment

    copy_with_new_metadata(reader, writer, new_metadata, remove_metadata, replace_chat_templates=replace_chat_templates)


if __name__ == '__main__':
    main()
