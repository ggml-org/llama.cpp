import os
from pathlib import Path
import runpy


def load_hexagon_toolchain():
    path = Path(__file__).resolve().parents[2] / "ggml/src/ggml-hexagon/toolchain.py"
    try:
        return runpy.run_path(str(path))
    except OSError as err:
        raise RuntimeError(f"Cannot load the local ggml Hexagon toolchain resolver {path}: {err}") from err


def get_hexagon_sdk_config():
    manifest = load_hexagon_toolchain()["load_manifest"]()
    return dict(SDK_CONFIGS[0], repo=manifest["hexagon"]["sdk_repository"], default_version=manifest["hexagon"]["sdk_version"])


SDK_CONFIGS = (
    {
        "name": "Hexagon SDK",
        "parent_dir": "Hexagon_SDK",
        "archive_prefix": "hexagon-sdk-v",
        "markers": ("hexagon_sdk.json",),
    },
    {
        "name": "OpenCL SDK",
        "repo": "snapdragon-toolchain/opencl-sdk",
        "default_version": "2.3.2",
        "parent_dir": "OpenCL_SDK",
        "archive_prefix": "adreno-opencl-sdk-v",
        "markers": ("include/CL", "lib/OpenCL.lib"),
    },
)


def is_valid_sdk(config, target_dir):
    return target_dir.is_dir() and all((target_dir / marker).exists() for marker in config["markers"])


def get_hexagon_tools_dir(hexagon_dir):
    toolchain = load_hexagon_toolchain()
    paths = toolchain["validate_toolchain"](toolchain["load_manifest"](), target="windows", sdk_root=hexagon_dir, tools_root="")
    return Path(paths["HEXAGON_TOOLS_ROOT"])


def validate_windows_sdks(hex_only=False, opencl_only=False, hex_stub=False):
    opencl_config = SDK_CONFIGS[1]
    opencl_dir = os.environ.get("OPENCL_SDK_ROOT")
    missing = []

    paths = {}
    if not opencl_only and not hex_stub:
        toolchain = load_hexagon_toolchain()
        paths = toolchain["validate_toolchain"](toolchain["load_manifest"](), target="windows")
    if not hex_only and (not opencl_dir or not is_valid_sdk(opencl_config, Path(opencl_dir))):
        missing.append("OPENCL_SDK_ROOT")
    if missing:
        raise RuntimeError(
            f"Missing or invalid Windows SDK paths: {', '.join(missing)}. "
            "Run scripts/snapdragon/setup-sdk.py first."
        )
    return paths
