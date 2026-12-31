#!/usr/bin/env python3

import argparse
import concurrent.futures
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path

from analyze_files import (
    graph_metrics,
    in_scope,
    relative_path,
    render_metrics,
    write_json,
)

FUNCTION_KINDS = {"FUNCTION_DECL", "CXX_METHOD", "CONSTRUCTOR", "DESTRUCTOR"}
CALL_KINDS = {"CALL_EXPR", "CXX_OPERATOR_CALL_EXPR", "CXX_CONSTRUCT_EXPR"}


def load_clang(libclang):
    try:
        from clang import cindex
    except ImportError as error:
        raise ValueError("install the optional libclang Python bindings") from error
    if libclang:
        configured = cindex.Config.library_file
        requested = os.fspath(libclang)
        if cindex.Config.loaded and configured != requested:
            raise ValueError("libclang is already loaded from a different path")
        if not cindex.Config.loaded and configured != requested:
            cindex.Config.set_library_file(requested)
    return cindex


def command_parts(entry):
    arguments = entry.get("arguments") or shlex.split(entry["command"])
    while arguments and Path(arguments[0]).name in {"ccache", "sccache", "distcc"}:
        arguments = arguments[1:]
    return arguments[0], arguments[1:]


def clean_arguments(entry, source):
    _, arguments = command_parts(entry)
    directory = Path(entry["directory"])
    cleaned = []
    index = 0
    while index < len(arguments):
        argument = arguments[index]
        if argument in {"-o", "-MF", "-MT", "-dependency-file"}:
            index += 2
            continue
        if argument in {"-c", "-MMD", "-MP", "-MD"}:
            index += 1
            continue
        if not argument.startswith("-"):
            candidate = Path(argument)
            if not candidate.is_absolute():
                candidate = directory / candidate
            if candidate.resolve() == source.resolve():
                index += 1
                continue
        cleaned.append(argument)
        index += 1
    return cleaned


def system_arguments(compiler, source, extra):
    language = "c" if source.suffix == ".c" else "c++"
    result = subprocess.run(
        [compiler, "-E", "-x", language, "-", "-v"],
        input="",
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if result.returncode:
        raise ValueError(f"cannot detect system includes for {compiler}")
    arguments = []
    active = False
    for line in result.stderr.splitlines():
        if line.startswith("#include <...> search starts here:"):
            active = True
        elif line.startswith("End of search list."):
            active = False
        elif active:
            path = line.strip().removesuffix(" (framework directory)")
            if Path(path).is_dir():
                arguments.extend(("-isystem", path))
    for path in extra:
        arguments.extend(("-isystem", str(path)))
    return arguments


def cursor_kind_name(cursor):
    try:
        return cursor.kind.name
    except ValueError:
        return ""


def qualified_name(cursor):
    parts = []
    while cursor and cursor_kind_name(cursor) != "TRANSLATION_UNIT":
        if cursor.spelling:
            parts.append(cursor.spelling)
        cursor = cursor.semantic_parent
    return "::".join(reversed(parts))


def referenced_callee(cursor):
    if cursor.referenced is not None:
        return cursor.referenced
    for child in cursor.get_children():
        if child.referenced is not None:
            return child.referenced
    return None


def path_in_target(root, path, scope_dirs, scope_files):
    relative = relative_path(root, path)
    return relative is not None and in_scope(relative, scope_dirs, scope_files)


def is_cmake_unity_source(path, build_root):
    if build_root is None:
        return False
    try:
        relative = path.resolve().relative_to(build_root.resolve())
    except ValueError:
        return False
    return any(part.endswith(".dir") for part in relative.parts) and "Unity" in relative.parts


def in_analysis_scope(root, path, scope_dirs, scope_files, build_root):
    return path_in_target(root, path, scope_dirs, scope_files) or is_cmake_unity_source(
        path, build_root
    )


def validate_cmake_arguments(arguments):
    for index, argument in enumerate(arguments):
        if argument.startswith("-fplugin") or argument in {"-B", "-wrapper"}:
            raise ValueError(f"unsafe CMake compiler argument: {argument}")
        if argument == "-Xclang" and index + 1 < len(arguments) and arguments[index + 1] == "load":
            raise ValueError("unsafe CMake clang plugin argument")


def parse_translation_unit(job):
    root, source, directory, arguments, libclang, scope_dirs, scope_files, build_root = job
    cindex = load_clang(libclang)
    try:
        index = cindex.Index.create()
    except cindex.LibclangError as error:
        raise ValueError(f"cannot load libclang: {error}") from error
    previous = Path.cwd()
    os.chdir(directory)
    try:
        print(f"code-stats: parsing {source}", flush=True)
        translation_unit = index.parse(str(source), args=arguments)
        errors = [
            diagnostic
            for diagnostic in translation_unit.diagnostics
            if diagnostic.severity >= cindex.Diagnostic.Error
        ]
        if errors:
            raise ValueError(f"cannot parse {source}: {errors[0].spelling}")
    except cindex.LibclangError as error:
        raise ValueError(f"cannot parse {source}: {error}") from error
    finally:
        os.chdir(previous)
    functions = {}
    calls = set()
    stack = [(translation_unit.cursor, None)]
    while stack:
        cursor, current = stack.pop()
        kind = cursor_kind_name(cursor)
        location = cursor.location.file
        location_path = Path(location.name) if location else None
        if location_path and not location_path.is_absolute():
            location_path = directory / location_path
        if kind in FUNCTION_KINDS and cursor.is_definition():
            if location_path and in_analysis_scope(
                root, location_path, scope_dirs, scope_files, build_root
            ):
                usr = cursor.get_usr()
                functions[usr] = qualified_name(cursor)
                current = usr
            else:
                current = None
        if (
            location_path
            and in_analysis_scope(root, location_path, scope_dirs, scope_files, build_root)
            and current
            and kind in CALL_KINDS
        ):
            callee = referenced_callee(cursor)
            if callee is not None:
                calls.add((current, callee.get_usr()))
        stack.extend((child, current) for child in cursor.get_children())
    return functions, calls


def create_call_snapshot(
    root,
    compile_commands,
    libclang=None,
    system_includes=(),
    scope_dirs=(),
    scope_files=(),
    jobs=1,
    cmake_build_root=None,
    trusted_compiler=False,
):
    if not 1 <= jobs <= 32:
        raise ValueError("jobs must be between 1 and 32")
    root = root.resolve()
    entries = json.loads(compile_commands.read_text())
    prepared = []
    system_cache = {}
    for entry in entries:
        directory = Path(entry["directory"])
        source = Path(entry["file"])
        if not source.is_absolute():
            source = directory / source
        if not in_analysis_scope(root, source, scope_dirs, scope_files, cmake_build_root):
            continue
        if trusted_compiler:
            compiler = "cc" if source.suffix == ".c" else "c++"
        else:
            compiler, _ = command_parts(entry)
        cache_key = (compiler, source.suffix)
        if cache_key not in system_cache:
            system_cache[cache_key] = system_arguments(
                compiler, source, system_includes
            )
        arguments = clean_arguments(entry, source)
        if trusted_compiler:
            validate_cmake_arguments(arguments)
        arguments += system_cache[cache_key]
        prepared.append(
            (root, source, directory, arguments, libclang, scope_dirs, scope_files, cmake_build_root)
        )
    if jobs == 1:
        results = [parse_translation_unit(job) for job in prepared]
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=jobs) as executor:
            results = list(executor.map(parse_translation_unit, prepared))
    functions = {}
    calls = set()
    for local_functions, local_calls in results:
        functions.update(local_functions)
        calls.update(local_calls)
    calls = {
        (caller, callee)
        for caller, callee in calls
        if caller in functions and callee in functions
    }
    return {
        "version": 1,
        "kind": "calls",
        "root": str(root),
        "scope": {
            "mode": "libclang-direct-calls",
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
    parser = argparse.ArgumentParser(
        description="Build a direct-call graph from a C/C++ compilation database."
    )
    parser.add_argument("root", type=Path)
    parser.add_argument("--compile-commands", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--libclang")
    parser.add_argument("--system-include", action="append", default=[])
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
            args.libclang,
            args.system_include,
            scope_dirs=args.scope_dir,
            scope_files=args.scope_file,
            jobs=args.jobs,
        )
        write_json(args.output, snapshot)
        print(render_metrics("calls", graph_metrics(snapshot["graph"])), end="")
        return 0
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        print(f"analyze_calls: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
