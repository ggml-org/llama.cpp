#!/usr/bin/env python3
"""Resolve the Hexagon toolchain belonging to this ggml source tree."""

import argparse
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys


def read_json(path):
    try:
        with Path(path).open(encoding="utf-8") as file:
            value = json.load(file)
        if not isinstance(value, dict):
            raise ValueError("expected an object")
        return value
    except (OSError, ValueError) as err:
        raise RuntimeError(f"Cannot read {path}: {err}") from err


def load_manifest(path=None):
    path = Path(path) if path else Path(__file__).with_suffix(".json")
    data = read_json(path)
    try:
        if type(data["schema_version"]) is not int or data["schema_version"] != 1:
            raise ValueError("unsupported schema_version")
        hexagon = data["hexagon"]
        for key in ("sdk_repository", "sdk_version", "tools_version"):
            if not isinstance(hexagon[key], str) or not hexagon[key].strip():
                raise ValueError(f"invalid hexagon.{key}")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", hexagon["sdk_repository"]):
            raise ValueError("invalid hexagon.sdk_repository")
        for key, pattern in (("sdk_version", r"\d+\.\d+\.\d+\.\d+"), ("tools_version", r"\d+\.\d+\.\d+")):
            if not re.fullmatch(pattern, hexagon[key]):
                raise ValueError(f"invalid hexagon.{key}")
        builds = hexagon["sdk_builds"]
        if not isinstance(builds, list) or not builds or any(not isinstance(v, str) or not re.fullmatch(r"\d+\.\d+\.\d+\.\d+", v) for v in builds):
            raise ValueError("invalid hexagon.sdk_builds")
        for target in ("android", "linux"):
            image = data["targets"][target]["image"]
            if not isinstance(image, str) or not re.fullmatch(r"[\w./:-]+@sha256:[0-9a-f]{64}", image):
                raise ValueError(f"{target}.image must include a SHA-256 digest")
        android = data["targets"]["android"]
        if type(android["ndk_major"]) is not int or android["ndk_major"] <= 0:
            raise ValueError("invalid android.ndk_major")
        if data["targets"]["windows"]["native"] is not True:
            raise ValueError("windows.native must be true")
    except (KeyError, TypeError, ValueError) as err:
        raise RuntimeError(f"Invalid Hexagon toolchain manifest {path}: {err}") from err
    return data


def container_image(manifest, version=None, registry=None, image=None, target="android"):
    target = "linux" if target == "ubuntu" else target
    if target not in ("android", "linux"):
        raise RuntimeError(f"No container image for Hexagon toolchain target: {target}")
    for value in (version, registry, image):
        if value is not None and not value.strip():
            raise RuntimeError("Container overrides cannot be empty")
    if image is not None:
        if version is not None or registry is not None:
            raise RuntimeError("An image override cannot be combined with a version or registry override")
        selected = image
    else:
        selected = manifest["targets"][target]["image"]
        base, digest = selected.split("@", 1)
        if registry:
            base = registry.rstrip("/") + "/" + base.rsplit("/", 1)[-1]
        if version:
            if ":" in base.rsplit("/", 1)[-1]:
                base = base.rsplit(":", 1)[0]
            selected = f"{base}:{version}"
        else:
            selected = f"{base}@{digest}"
    if not re.fullmatch(r"[\w./:@+-]+", selected):
        raise RuntimeError(f"Invalid container image reference: {selected!r}")
    return selected


def validate_toolchain(manifest, target=None, sdk_root=None, tools_root=None, ndk_root=None):
    target = "linux" if target == "ubuntu" else target
    if target not in (None, "android", "linux", "windows"):
        raise RuntimeError(f"Unsupported Hexagon toolchain target: {target}")
    sdk_root = sdk_root if sdk_root is not None else os.environ.get("HEXAGON_SDK_ROOT")
    if not sdk_root:
        raise RuntimeError("Set HEXAGON_SDK_ROOT to the installed Hexagon SDK")
    sdk = Path(sdk_root).expanduser().resolve()
    metadata = read_json(sdk / "hexagon_sdk.json")
    expected = manifest["hexagon"]
    try:
        build = metadata["root"]["info"]["build"]
        if build not in expected["sdk_builds"]:
            raise RuntimeError(f"Hexagon SDK build {build!r} is unsupported; expected {expected['sdk_builds']} (package {expected['sdk_version']})")
        tools_root = tools_root if tools_root is not None else os.environ.get("HEXAGON_TOOLS_ROOT")
        if not tools_root:
            entries = metadata["root"]["tools"]["info"]
            matches = [entry for entry in entries if entry["name"] == "Hexagon Tools" and entry["build"] == expected["tools_version"]]
            if len(matches) != 1:
                raise RuntimeError("SDK metadata must identify one compatible Hexagon Tools installation")
            tools_root = sdk / matches[0]["path"]
    except (KeyError, TypeError) as err:
        raise RuntimeError(f"Invalid Hexagon SDK metadata in {sdk}: {err}") from err
    tools = Path(tools_root).expanduser().resolve()
    suffix = ".exe" if os.name == "nt" else ""
    compiler = tools / "Tools" / "bin" / ("hexagon-clang" + suffix)
    try:
        result = subprocess.run([str(compiler), "--version"], capture_output=True, text=True, check=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as err:
        raise RuntimeError(f"Cannot query Hexagon compiler {compiler}: {err}") from err
    match = re.search(r"Hexagon Clang version (\d+\.\d+\.\d+)", result.stdout)
    if not match or match[1] != expected["tools_version"]:
        raise RuntimeError(f"Hexagon compiler {compiler} does not match Tools {expected['tools_version']}: {result.stdout.strip()}")
    paths = {"HEXAGON_SDK_ROOT": str(sdk), "HEXAGON_TOOLS_ROOT": str(tools)}
    if target == "android":
        ndk_root = ndk_root if ndk_root is not None else os.environ.get("ANDROID_NDK_ROOT") or os.environ.get("ANDROID_NDK_HOME")
        if not ndk_root:
            raise RuntimeError("Set ANDROID_NDK_ROOT or ANDROID_NDK_HOME to the installed Android NDK")
        ndk = Path(ndk_root).expanduser().resolve()
        try:
            properties = (ndk / "source.properties").read_text(encoding="utf-8")
        except OSError as err:
            raise RuntimeError(f"Cannot read Android NDK metadata in {ndk}: {err}") from err
        revision = re.search(r"^Pkg\.Revision\s*=\s*(\d+)\.", properties, re.M)
        if not revision or int(revision[1]) != manifest["targets"]["android"]["ndk_major"]:
            raise RuntimeError(f"Android NDK {ndk} does not match required major version {manifest['targets']['android']['ndk_major']}")
        if not (ndk / "build" / "cmake" / "android.toolchain.cmake").is_file():
            raise RuntimeError(f"Android NDK is incomplete: {ndk}")
        paths.update(ANDROID_NDK_ROOT=str(ndk), ANDROID_NDK_HOME=str(ndk))
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("show", "image", "validate"))
    parser.add_argument("--manifest", type=Path, help="Explicit manifest override")
    parser.add_argument("--target", choices=("android", "linux", "ubuntu", "windows"))
    parser.add_argument("--version", help="Container tag override")
    parser.add_argument("--registry", help="Container registry/namespace override")
    parser.add_argument("--image", help="Full container image override")
    parser.add_argument("--sdk-root")
    parser.add_argument("--tools-root")
    parser.add_argument("--ndk-root")
    parser.add_argument("--format", choices=("json", "shell"), default="json")
    args = parser.parse_args()
    try:
        manifest = load_manifest(args.manifest)
        if args.command == "show":
            sys.stdout.write(json.dumps(manifest, indent=2) + "\n")
        elif args.command == "image":
            sys.stdout.write(container_image(manifest, args.version, args.registry, args.image, args.target) + "\n")
        else:
            paths = validate_toolchain(manifest, args.target, args.sdk_root, args.tools_root, args.ndk_root)
            if args.format == "shell":
                for key, value in paths.items():
                    sys.stdout.write(f"export {key}={shlex.quote(value)}\n")
            else:
                sys.stdout.write(json.dumps(paths) + "\n")
    except RuntimeError as err:
        parser.error(str(err))


if __name__ == "__main__":
    main()
