#!/usr/bin/env python3

import argparse
import json
import math
import re
import sys
from pathlib import Path

import report

SHA_RE = re.compile(r"^[0-9a-f]{40}$")
ROLES = {"master", "merge-base", "master+merge-base", "pr-head"}


def validated_number(value, label, allow_none=False):
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"invalid metric: {label}")
    return value


def clean_identity(entry):
    if entry.get("role") not in ROLES or not SHA_RE.fullmatch(entry.get("sha", "")):
        raise ValueError("invalid entry identity")
    if not isinstance(entry.get("subject"), str) or len(entry["subject"]) > 500:
        raise ValueError("invalid entry subject")
    if not isinstance(entry.get("committed_at"), str):
        raise ValueError("invalid entry date")
    return {key: entry[key] for key in report.IDENTITY_FIELDS}


def clean_node_counts(entry, item):
    for field, metrics_key in (
        (report.FILE_NODES_FIELD, "metrics"),
        (report.CALL_NODES_FIELD, "call_metrics"),
    ):
        value = entry.get(field)
        if value is None and isinstance(entry.get(metrics_key), dict):
            value = entry[metrics_key].get("nodes")
        item[field] = validated_number(value, field, allow_none=True)


def clean_target_entries(entries, data):
    if not isinstance(entries, list) or not 1 <= len(entries) <= 2:
        raise ValueError("target artifact must contain at most two entries")
    cleaned = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("invalid target entry")
        item = clean_identity(entry)
        for metric in report.TRACKED_METRICS:
            if metric not in entry:
                raise ValueError(f"missing metric: {metric}")
            item[metric] = validated_number(
                entry.get(metric),
                metric,
                allow_none=metric == "function_cyclomatic_complexity",
            )
        clean_node_counts(entry, item)
        cleaned.append(item)
    head = cleaned[-1]
    if head["role"] != "pr-head" or head["sha"] != data["head"]:
        raise ValueError("last target entry must be the PR head")
    if len(cleaned) == 2:
        merge_base = cleaned[0]
        if (
            merge_base["role"] != "merge-base"
            or merge_base["sha"] != data["merge_base"]
            or merge_base["sha"] == head["sha"]
        ):
            raise ValueError("invalid target merge-base")
    elif head["sha"] != data["merge_base"]:
        raise ValueError("single target entry must be both merge-base and PR head")
    return cleaned


def clean_multi_target_data(data):
    if "entries" in data:
        raise ValueError("multi-target artifact must use targets")
    targets = data.get("targets")
    if not isinstance(targets, list) or not 1 <= len(targets) <= 16:
        raise ValueError("invalid target list")
    names = set()
    cleaned_targets = []
    for target in targets:
        if not isinstance(target, dict) or set(target) != {"name", "entries"}:
            raise ValueError("invalid target artifact")
        name = report.validate_target_name(target.get("name"))
        if name in names:
            raise ValueError(f"duplicate target: {name}")
        names.add(name)
        cleaned_targets.append({
            "name": name,
            "entries": clean_target_entries(target.get("entries"), data),
        })
    return {
        "schema_version": report.TARGET_SCHEMA_VERSION,
        "base": data["base"],
        "head": data["head"],
        "merge_base": data["merge_base"],
        "targets": cleaned_targets,
    }


def clean_data(data, head_sha=None, base_sha=None):
    version = data.get("schema_version")
    if version not in (1, 2, 3, 4):
        raise ValueError("unsupported metrics schema")
    for key in ("base", "head", "merge_base"):
        if not SHA_RE.fullmatch(data.get(key, "")):
            raise ValueError(f"invalid {key}")
    if head_sha and data["head"] != head_sha:
        raise ValueError("artifact head is stale")
    if base_sha and data["base"] != base_sha:
        raise ValueError("artifact base is stale")
    if version == 4:
        return clean_multi_target_data(data)
    entries = data.get("entries")
    if version < 3:
        if not isinstance(data.get("commits"), int) or not 1 <= data["commits"] <= 100:
            raise ValueError("invalid commit count")
        if not isinstance(entries, list) or not 1 <= len(entries) <= 102:
            raise ValueError("invalid entries")
    else:
        if "commits" in data:
            raise ValueError("commit count is not tracked")
        if not isinstance(entries, list) or not 1 <= len(entries) <= 2:
            raise ValueError("compact artifact must contain at most two entries")
    clean_entries = []
    for entry in entries:
        cleaned = clean_identity(entry)
        if version == 1:
            metrics = entry.get("metrics")
            if not isinstance(metrics, dict):
                raise ValueError("missing file metrics")
            file_value = validated_number(
                metrics.get("cyclomatic_complexity"),
                "file_cyclomatic_complexity",
            )
            calls = entry.get("call_metrics")
            if calls is not None and not isinstance(calls, dict):
                raise ValueError("invalid function metrics")
            function_value = validated_number(
                calls.get("cyclomatic_complexity") if calls else None,
                "function_cyclomatic_complexity",
                allow_none=True,
            )
        else:
            for metric in report.TRACKED_METRICS:
                if metric not in entry:
                    raise ValueError(f"missing metric: {metric}")
            file_value = validated_number(
                entry.get("file_cyclomatic_complexity"),
                "file_cyclomatic_complexity",
            )
            function_value = validated_number(
                entry.get("function_cyclomatic_complexity"),
                "function_cyclomatic_complexity",
                allow_none=True,
            )
        cleaned["file_cyclomatic_complexity"] = file_value
        cleaned["function_cyclomatic_complexity"] = function_value
        clean_node_counts(entry, cleaned)
        clean_entries.append(cleaned)
    head = clean_entries[-1]
    if head["role"] != "pr-head" or head["sha"] != data["head"]:
        raise ValueError("last entry must be the PR head")
    if version < 3:
        if head["sha"] == data["merge_base"]:
            clean_entries = [head]
        else:
            merge_base = next(
                (entry for entry in clean_entries[:-1] if entry["sha"] == data["merge_base"]),
                None,
            )
            if merge_base is None:
                raise ValueError("merge-base is missing")
            merge_base["role"] = "merge-base"
            clean_entries = [merge_base, head]
    elif len(clean_entries) == 2:
        merge_base = clean_entries[0]
        if merge_base["role"] != "merge-base" or merge_base["sha"] != data["merge_base"]:
            raise ValueError("first entry must be the merge-base")
        if merge_base["sha"] == head["sha"]:
            raise ValueError("duplicate compact entries")
    elif head["sha"] != data["merge_base"]:
        raise ValueError("single compact entry must be both merge-base and PR head")
    return {
        "schema_version": report.SCHEMA_VERSION,
        "base": data["base"],
        "head": data["head"],
        "merge_base": data["merge_base"],
        "entries": clean_entries,
    }


def load_validated(input_dir, head_sha=None, base_sha=None):
    input_dir = input_dir.resolve()
    files = [path for path in input_dir.rglob("*") if path.is_file() or path.is_symlink()]
    if len(files) != 1 or files[0].name != "metrics.json" or files[0].parent != input_dir:
        raise ValueError("artifact must contain only metrics.json")
    path = files[0]
    if path.is_symlink() or path.stat().st_size > 10_000_000:
        raise ValueError("invalid metrics artifact file")
    return clean_data(json.loads(path.read_text()), head_sha, base_sha)


def validate(args):
    data = load_validated(args.input_dir, args.head_sha, args.base_sha)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.joinpath("metrics.json").write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    report.write_csv(args.output_dir / "metrics.csv", data.get("entries"), data.get("targets"))


def body(args):
    data = clean_data(json.loads(args.input.read_text()))
    metadata = {
        "base": data["base"],
        "head": data["head"],
        "merge_base": data["merge_base"],
    }
    report.write_report(
        args.output,
        metadata,
        data.get("entries", []),
        args.artifact_base_url,
        args.run_url,
        args.commit_url,
        target=args.target_name,
        targets=data.get("targets"),
    )


def parse_args(argv):
    parser = argparse.ArgumentParser(description="Validate and publish compact cyclomatic complexity artifacts")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate_parser = subparsers.add_parser("validate")
    validate_parser.add_argument("input_dir", type=Path)
    validate_parser.add_argument("output_dir", type=Path)
    validate_parser.add_argument("--head-sha", required=True)
    validate_parser.add_argument("--base-sha", required=True)
    body_parser = subparsers.add_parser("body")
    body_parser.add_argument("input", type=Path)
    body_parser.add_argument("output", type=Path)
    body_parser.add_argument("--artifact-base-url", required=True)
    body_parser.add_argument("--run-url", default="")
    body_parser.add_argument("--commit-url", default="")
    body_parser.add_argument("--target-name", default="project")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    try:
        if args.command == "validate":
            validate(args)
        else:
            body(args)
        return 0
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(f"publish_report: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
