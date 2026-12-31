#!/usr/bin/env python3

import argparse
import json
import math
import re
import sys
from collections import defaultdict
from pathlib import Path

SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".C", ".h", ".hh", ".hpp", ".hxx", ".H"}
EXCLUDED = {".git", "build", "vendor", "vendored", "third_party", "third-party"}
TEST_PARTS = {"test", "tests", "testing"}
INCLUDE_RE = re.compile(r"(?m)^[ \t]*#[ \t]*include[ \t]*([<\"])([^>\"\n]+)[>\"]")
SUMMARY_METRICS = (
    "nodes",
    "edges",
    "cyclic_nodes",
    "cyclic_edges",
    "cyclomatic_complexity",
    "mean_impact",
)


def relative_path(root, path, include_tests=False):
    root = root.resolve()
    try:
        relative = path.resolve().relative_to(root)
    except ValueError:
        return None
    parts = {part.lower() for part in relative.parts[:-1]}
    if parts & EXCLUDED or (not include_tests and parts & TEST_PARTS):
        return None
    if path.suffix not in SUFFIXES:
        return None
    return relative.as_posix()


def in_scope(relative, scope_dirs=(), scope_files=()):
    if not scope_dirs and not scope_files:
        return True
    relative = Path(relative)
    scope_dirs = [Path(value) for value in scope_dirs]
    scope_files = {Path(value) for value in scope_files}
    return relative in scope_files or any(
        relative == directory or directory in relative.parents
        for directory in scope_dirs
    )


def source_files(root, include_tests=False, scope_dirs=(), scope_files=()):
    files = {}
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = relative_path(root, path, include_tests)
        if relative is not None and in_scope(relative, scope_dirs, scope_files):
            files[relative] = path
    return files


def read_includes(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    text = re.sub(r"//[^\n]*", "", text)
    return INCLUDE_RE.findall(text)


def create_file_snapshot(
    root, include_dirs=(), include_tests=False, scope_dirs=(), scope_files=()
):
    root = root.resolve()
    directories = [root / "include", root / "src", root]
    directories.extend(
        path if path.is_absolute() else root / path
        for path in (Path(value) for value in include_dirs)
    )
    directories = list(dict.fromkeys(path.resolve() for path in directories))
    target_scope_dirs = [Path(value).as_posix() for value in scope_dirs]
    target_scope_files = [Path(value).as_posix() for value in scope_files]
    files = source_files(root, include_tests, target_scope_dirs, target_scope_files)
    by_name = defaultdict(list)
    for relative in files:
        by_name[Path(relative).name].append(relative)
    edges = set()
    unresolved = set()
    for relative, path in files.items():
        for delimiter, name in read_includes(path):
            name = name.replace("\\", "/")
            candidates = [path.parent / name]
            candidates.extend(directory / name for directory in directories)
            target = None
            for candidate in candidates:
                candidate_relative = relative_path(root, candidate, include_tests)
                if candidate_relative in files:
                    target = candidate_relative
                    break
            if target is None:
                matches = by_name.get(Path(name).name, [])
                if len(matches) == 1:
                    target = matches[0]
            if target is not None:
                edges.add((relative, target))
            elif delimiter == '"':
                unresolved.add((relative, name))
    scope_dirs = []
    for directory in directories:
        try:
            scope_dirs.append(directory.relative_to(root).as_posix())
        except ValueError:
            scope_dirs.append(str(directory))
    return {
        "version": 1,
        "kind": "files",
        "root": str(root),
        "scope": {
            "include_dirs": scope_dirs,
            "include_tests": include_tests,
            "scope_dirs": target_scope_dirs,
            "scope_files": target_scope_files,
        },
        "graph": {
            "nodes": sorted(files),
            "edges": [list(edge) for edge in sorted(edges)],
        },
        "unresolved_quoted_includes": len(unresolved),
    }


def normalize_graph(graph):
    names = {}
    for node in graph["nodes"]:
        if isinstance(node, str):
            names[node] = node
        else:
            names[node["id"]] = node.get("name", node["id"])
    edges = set()
    for edge in graph["edges"]:
        if isinstance(edge, dict):
            edges.add((edge["from"], edge["to"]))
        else:
            edges.add((edge[0], edge[1]))
    nodes = set(names)
    edges = {(source, target) for source, target in edges if source in nodes and target in nodes}
    return nodes, names, edges


def reachable(adjacency, start):
    seen = set()
    pending = list(adjacency[start])
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        pending.extend(adjacency[node])
    return seen


def rounded(value):
    return round(value, 6) if isinstance(value, float) and math.isfinite(value) else value


def graph_metrics(graph, detailed=True):
    nodes, _, edges = normalize_graph(graph)
    adjacency = {node: set() for node in nodes}
    reverse = {node: set() for node in nodes}
    for source, target in edges:
        adjacency[source].add(target)
        reverse[target].add(source)
    undirected = {node: adjacency[node] | reverse[node] for node in nodes}
    remaining = set(nodes)
    weak_components = 0
    while remaining:
        start = min(remaining)
        remaining -= reachable(undirected, start) | {start}
        weak_components += 1
    metrics = {
        "nodes": len(nodes),
        "edges": len(edges),
        "weak_components": weak_components,
        "cyclomatic_complexity": len(edges) - len(nodes) + 2 * weak_components,
    }
    if not detailed:
        return metrics
    forward = {node: reachable(adjacency, node) for node in nodes}
    cyclic_nodes = {node for node in nodes if node in forward[node]}
    cyclic_edges = {
        (source, target)
        for source, target in edges
        if target in forward[source] and source in forward[target]
    }
    impact = {node: len(reachable(reverse, node) - {node}) for node in nodes}
    metrics.update({
        "cyclic_nodes": len(cyclic_nodes),
        "cyclic_edges": len(cyclic_edges),
        "mean_impact": rounded(sum(impact.values()) / len(nodes) if nodes else 0.0),
        "max_impact": max(impact.values(), default=0),
    })
    return metrics


def edge_samples(edges, names):
    return [
        {"from": names.get(source, source), "to": names.get(target, target)}
        for source, target in sorted(edges)[:20]
    ]


def compare_graphs(base, head):
    base_nodes, base_names, base_edges = normalize_graph(base)
    head_nodes, head_names, head_edges = normalize_graph(head)
    base_metrics = graph_metrics(base)
    head_metrics = graph_metrics(head)
    added_nodes = head_nodes - base_nodes
    removed_nodes = base_nodes - head_nodes
    added_edges = head_edges - base_edges
    removed_edges = base_edges - head_edges
    return {
        "base": base_metrics,
        "head": head_metrics,
        "delta": {
            key: rounded(head_metrics[key] - base_metrics[key])
            for key in base_metrics
        },
        "added_nodes": {
            "count": len(added_nodes),
            "samples": [head_names[node] for node in sorted(added_nodes)[:20]],
        },
        "removed_nodes": {
            "count": len(removed_nodes),
            "samples": [base_names[node] for node in sorted(removed_nodes)[:20]],
        },
        "added_edges": {
            "count": len(added_edges),
            "samples": edge_samples(added_edges, head_names),
        },
        "removed_edges": {
            "count": len(removed_edges),
            "samples": edge_samples(removed_edges, base_names),
        },
    }


def compare_snapshots(base, head):
    if base["kind"] != head["kind"]:
        raise ValueError("graph kinds differ")
    if base.get("scope") != head.get("scope"):
        raise ValueError("snapshot scopes differ")
    return {
        "version": 1,
        "kind": head["kind"],
        "base_root": base["root"],
        "head_root": head["root"],
        "scope": head.get("scope"),
        "graph": compare_graphs(base["graph"], head["graph"]),
    }


def format_value(value):
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def format_cell(comparison, metric):
    base = comparison["base"][metric]
    head = comparison["head"][metric]
    delta = comparison["delta"][metric]
    return f"{format_value(base)} → {format_value(head)} ({delta:+})"


def header():
    return [
        "| Graph | Nodes | Edges | Cyclic nodes | Cyclic edges | Cyclomatic | Mean impact |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]


def render_metrics(kind, metrics):
    lines = header()
    lines.append(
        f"| {kind} | "
        + " | ".join(format_value(metrics[key]) for key in SUMMARY_METRICS)
        + " |"
    )
    return "\n".join(lines) + "\n"


def render_comparison(comparison):
    lines = header()
    graph = comparison["graph"]
    lines.append(
        f"| {comparison['kind']} | "
        + " | ".join(format_cell(graph, key) for key in SUMMARY_METRICS)
        + " |"
    )
    return "\n".join(lines) + "\n"


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Measure C/C++ file dependency graphs and compare snapshots."
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    snapshot = subparsers.add_parser("snapshot")
    snapshot.add_argument("root", type=Path)
    snapshot.add_argument("--output", required=True, type=Path)
    snapshot.add_argument("--include-dir", action="append", default=[])
    snapshot.add_argument("--include-tests", action="store_true")
    snapshot.add_argument("--scope-dir", action="append", default=[])
    snapshot.add_argument("--scope-file", action="append", default=[])
    compare = subparsers.add_parser("compare")
    compare.add_argument("base", type=Path)
    compare.add_argument("head", type=Path)
    compare.add_argument("--output", type=Path)
    compare.add_argument("--format", choices=("markdown", "json"), default="markdown")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.command == "snapshot":
            snapshot = create_file_snapshot(
                args.root,
                args.include_dir,
                args.include_tests,
                args.scope_dir,
                args.scope_file,
            )
            write_json(args.output, snapshot)
            print(render_metrics("files", graph_metrics(snapshot["graph"])), end="")
            return 0
        base = json.loads(args.base.read_text())
        head = json.loads(args.head.read_text())
        comparison = compare_snapshots(base, head)
        if args.output:
            write_json(args.output, comparison)
        if args.format == "json":
            print(json.dumps(comparison, indent=2, sort_keys=True))
        else:
            print(render_comparison(comparison), end="")
        return 0
    except (OSError, ValueError, KeyError) as error:
        print(f"analyze_files: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
