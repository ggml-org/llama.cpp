#!/usr/bin/env python3

import argparse
import concurrent.futures
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from analyze_calls import (
    clean_arguments,
    in_analysis_scope,
    validate_cmake_arguments,
)
from analyze_files import graph_metrics, render_metrics, write_json

LINE_MARKER = re.compile(r'^#\s+(\d+)\s+"((?:\\.|[^"\\])*)"')
SCOPE_NODES = {"namespace_definition", "class_specifier", "struct_specifier", "union_specifier"}
DECLARATOR_NODES = {
    "function_declarator",
    "pointer_declarator",
    "reference_declarator",
    "parenthesized_declarator",
    "array_declarator",
}


class SourceMap:
    def __init__(self, text, default_file):
        self.rows = []
        current_file = default_file
        next_line = 1
        for line in text.splitlines():
            match = LINE_MARKER.match(line)
            if match:
                self.rows.append((current_file, next_line))
                current_file = match.group(2).replace('\\"', '"').replace("\\\\", "\\")
                next_line = int(match.group(1))
            else:
                self.rows.append((current_file, next_line))
                next_line += 1

    def location(self, row, directory):
        if self.rows:
            index = min(row, len(self.rows) - 1)
            file, line = self.rows[index]
            if index != row:
                line += row - index
        else:
            file, line = directory, row + 1
        path = Path(file)
        if not path.is_absolute():
            path = directory / path
        return path, line


def text(node):
    return node.text.decode("utf-8", errors="replace")


def declarator_name(node):
    if node is None:
        return None
    if node.type in {"identifier", "field_identifier", "destructor_name", "operator_name"}:
        return text(node)
    if node.type == "qualified_identifier":
        return text(node)
    if node.type == "template_function":
        name = node.child_by_field_name("name")
        return declarator_name(name) if name else None
    if node.type in DECLARATOR_NODES:
        declarator = node.child_by_field_name("declarator")
        return declarator_name(declarator) if declarator else None
    for child in node.children:
        if child.type in DECLARATOR_NODES or child.type == "template_function":
            name = declarator_name(child)
            if name:
                return name
    return None


def function_name(node):
    declarator = node.child_by_field_name("declarator")
    return declarator_name(declarator)


def scope_name(node):
    name = node.child_by_field_name("name")
    return text(name) if name else None


def call_name(node):
    function = node.child_by_field_name("function")
    if function is None:
        return None
    if function.type in {"identifier", "qualified_identifier"}:
        return text(function)
    if function.type == "field_expression":
        field = function.child_by_field_name("field")
        return text(field) if field else None
    if function.type == "template_function":
        name = function.child_by_field_name("name")
        return declarator_name(name) if name else None
    return None


def qualify(scope, name):
    if "::" in name:
        return name
    return "::".join([*scope, name]) if scope else name


def call_candidates(name, scope):
    last = name.split("::")[-1]
    candidates = []
    if "::" in name:
        candidates.append(name)
    if scope:
        candidates.append("::".join([*scope, last]))
    candidates.append(last)
    return list(dict.fromkeys(candidates))


def preprocess(job):
    root, source, directory, arguments, scope_dirs, scope_files, build_root = job
    compiler = "clang" if source.suffix == ".c" else "clang++"
    result = subprocess.run(
        [compiler, "-E", *arguments, str(source)],
        cwd=directory,
        capture_output=True,
        timeout=180,
        check=False,
    )
    if result.returncode:
        diagnostic = result.stderr.decode("utf-8", errors="replace")[-2000:]
        raise ValueError(f"cannot preprocess {source}: {diagnostic}")
    return result.stdout.decode("utf-8", errors="replace")


def extract(job, preprocessed):
    root, source, directory, arguments, scope_dirs, scope_files, build_root = job
    if source.suffix == ".c":
        import tree_sitter_c
        language = tree_sitter_c.language()
    else:
        import tree_sitter_cpp
        language = tree_sitter_cpp.language()
    from tree_sitter import Language, Parser

    parser = Parser(Language(language))
    tree = parser.parse(preprocessed.encode())
    source_map = SourceMap(preprocessed, source)
    functions = {}
    raw_calls = []
    stack = [(tree.root_node, [], None)]
    while stack:
        node, scope, current = stack.pop()
        child_scope = scope
        if node.type in SCOPE_NODES:
            name = scope_name(node)
            if name:
                child_scope = [*scope, name]
        child_current = current
        if node.type == "function_definition":
            name = function_name(node)
            if name:
                full_name = qualify(child_scope, name)
                location, _ = source_map.location(node.start_point.row, directory)
                if in_analysis_scope(root, location, scope_dirs, scope_files, build_root):
                    functions[full_name] = full_name
                    child_current = full_name
                else:
                    child_current = None
        if node.type == "call_expression" and child_current:
            name = call_name(node)
            location, _ = source_map.location(node.start_point.row, directory)
            if name and in_analysis_scope(root, location, scope_dirs, scope_files, build_root):
                raw_calls.append(
                    (child_current, call_candidates(name, child_scope), "::" not in name)
                )
        stack.extend(
            (child, child_scope, child_current)
            for child in reversed(node.children)
        )
    return functions, raw_calls


def parse_translation_unit(job):
    print(f"code-stats: tree-sitter parsing {job[1]}", flush=True)
    return extract(job, preprocess(job))


def resolve_calls(functions, raw_calls):
    functions_by_last = defaultdict(list)
    for name in functions:
        functions_by_last[name.split("::")[-1]].append(name)
    calls = set()
    for caller, candidates, unqualified in raw_calls:
        if caller not in functions:
            continue
        resolved = None
        for candidate in candidates:
            if candidate in functions:
                resolved = candidate
                break
        if resolved is None and unqualified:
            for candidate in candidates:
                if "::" in candidate:
                    continue
                matches = functions_by_last.get(candidate, [])
                if len(matches) == 1:
                    resolved = matches[0]
                    break
        if resolved is not None:
            calls.add((caller, resolved))
    return calls


def create_call_snapshot(
    root,
    compile_commands,
    scope_dirs=(),
    scope_files=(),
    jobs=1,
    cmake_build_root=None,
):
    if not 1 <= jobs <= 32:
        raise ValueError("jobs must be between 1 and 32")
    root = root.resolve()
    entries = json.loads(compile_commands.read_text())
    prepared = []
    for entry in entries:
        directory = Path(entry["directory"])
        source = Path(entry["file"])
        if not source.is_absolute():
            source = directory / source
        if not in_analysis_scope(root, source, scope_dirs, scope_files, cmake_build_root):
            continue
        arguments = clean_arguments(entry, source)
        validate_cmake_arguments(arguments)
        prepared.append(
            (root, source, directory, arguments, scope_dirs, scope_files, cmake_build_root)
        )
    if jobs == 1:
        results = [parse_translation_unit(job) for job in prepared]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as executor:
            results = list(executor.map(parse_translation_unit, prepared))
    functions = {}
    raw_calls = []
    for local_functions, local_calls in results:
        functions.update(local_functions)
        raw_calls.extend(local_calls)
    calls = resolve_calls(functions, raw_calls)
    return {
        "version": 1,
        "kind": "calls",
        "root": str(root),
        "scope": {
            "mode": "tree-sitter-direct-calls",
            "scope_dirs": [Path(value).as_posix() for value in scope_dirs],
            "scope_files": [Path(value).as_posix() for value in scope_files],
        },
        "graph": {
            "nodes": [
                {"id": usr, "name": name}
                for usr, name in sorted(functions.items())
            ],
            "edges": [list(edge) for edge in sorted(calls)],
        },
    }


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Build a Tree-sitter direct-call graph")
    parser.add_argument("root", type=Path)
    parser.add_argument("--compile-commands", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--scope-dir", action="append", default=[])
    parser.add_argument("--scope-file", action="append", default=[])
    parser.add_argument("--jobs", type=int, default=1)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        snapshot = create_call_snapshot(
            args.root,
            args.compile_commands,
            scope_dirs=args.scope_dir,
            scope_files=args.scope_file,
            jobs=args.jobs,
        )
        write_json(args.output, snapshot)
        print(render_metrics("calls", graph_metrics(snapshot["graph"], detailed=False)), end="")
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"analyze_tree_sitter: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
