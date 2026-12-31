#!/usr/bin/env python3

import argparse
import io
import json
import sys
import tarfile
from pathlib import Path

SOURCE_TOKEN = "@CODE_STATS_SOURCE@"
BUILD_TOKEN = "@CODE_STATS_BUILD@"
FORMAT = "code-stats-cmake-v1"


def normalize(value, source, build):
    if isinstance(value, str):
        sources = [source] if isinstance(source, (str, Path)) else list(source)
        builds = [build] if isinstance(build, (str, Path)) else list(build)
        for original in sorted((str(item) for item in builds), key=len, reverse=True):
            value = value.replace(original, BUILD_TOKEN)
        for original in sorted((str(item) for item in sources), key=len, reverse=True):
            value = value.replace(original, SOURCE_TOKEN)
        return value
    if isinstance(value, list):
        return [normalize(item, source, build) for item in value]
    if isinstance(value, dict):
        return {
            normalize(key, source, build): normalize(item, source, build)
            for key, item in value.items()
        }
    return value


def add_bytes(bundle, name, data):
    info = tarfile.TarInfo(name)
    info.size = len(data)
    info.mtime = 0
    bundle.addfile(info, io.BytesIO(data))


def main(argv=None):
    parser = argparse.ArgumentParser(description="Package CMake output for code-stats analysis")
    parser.add_argument("source", type=Path)
    parser.add_argument("build", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        source = args.source.resolve()
        build = args.build.resolve()
        source_variants = {str(args.source), str(args.source.absolute()), str(source)}
        build_variants = {str(args.build), str(args.build.absolute()), str(build)}
        database = build / "compile_commands.json"
        entries = json.loads(database.read_text())
        normalized = normalize(entries, source_variants, build_variants)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(args.output, "w:gz") as bundle:
            add_bytes(bundle, "format.json", json.dumps({"format": FORMAT}).encode())
            add_bytes(
                bundle,
                "compile_commands.json",
                (json.dumps(normalized, indent=2) + "\n").encode(),
            )
            for path in sorted(build.rglob("*")):
                if path == database or path.is_symlink() or not path.is_file():
                    continue
                relative = path.relative_to(build)
                arcname = str(Path("build") / relative)
                try:
                    text = path.read_text()
                except UnicodeDecodeError:
                    text = None
                if text is not None:
                    data = normalize(text, source_variants, build_variants).encode()
                    if data != path.read_bytes() or path.suffix in {".c", ".C", ".cc", ".cpp", ".cxx"}:
                        info = tarfile.TarInfo(arcname)
                        info.size = len(data)
                        info.mtime = 0
                        bundle.addfile(info, io.BytesIO(data))
                        continue
                bundle.add(path, arcname=arcname, recursive=False)
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"prepare_cmake_artifact: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
