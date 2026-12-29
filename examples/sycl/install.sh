#!/usr/bin/env bash

#  MIT license
#  Copyright (C) 2026 The ggml authors
#  SPDX-License-Identifier: MIT

set -euo pipefail

REPO="ggml-org/llama.cpp"
DEFAULT_INSTALL_DIR="${HOME}/.local/share/llama.cpp-sycl"
DEFAULT_BIN_LINK_DIR="${HOME}/.local/bin"
MARKER_BEGIN="# >>> llama.cpp SYCL installer >>>"
MARKER_END="# <<< llama.cpp SYCL installer <<<"

VERSION=""
VARIANT="auto"
INSTALL_DIR="${DEFAULT_INSTALL_DIR}"
BIN_LINK_DIR="${DEFAULT_BIN_LINK_DIR}"
UPDATE_PATH=1
DETECT_GPU=1
REMOVE_MODE=0
DRY_RUN=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Download and install the official llama.cpp SYCL binary release package on Ubuntu/Linux,
or remove a previous installation.

Options:
  -v, --version <tag>       Release tag to install (e.g. b13801). Default: latest SYCL release.
      --variant <mode>      Ubuntu SYCL package variant: auto (default), fp16, or fp32.
                            'auto' prefers a unified sycl package if available, otherwise fp16.
  -d, --dir <path>          Installation directory (default: ${DEFAULT_INSTALL_DIR}).
      --bin-dir <path>      Symlink directory on PATH (default: ${DEFAULT_BIN_LINK_DIR}).
      --no-path             Do not modify shell profile PATH entries or create symlinks.
      --no-gpu-detect       Skip optional GPU detection after installation.
      --dry-run             Resolve release and print planned actions without downloading.
      --remove              Uninstall llama.cpp SYCL binaries and clean up PATH entries.
  -h, --help                Show this help message and exit.

Notes:
  - Ubuntu SYCL binary packages require matching Intel GPU drivers and Intel oneAPI runtime
    libraries (source /opt/intel/oneapi/setvars.sh before running llama-cli / llama-server).
  - After installation, download a GGUF model and launch llama-cli or llama-server manually.
EOF
}

log() {
    printf '[llama-sycl] %s\n' "$*"
}

die() {
    printf '[llama-sycl] ERROR: %s\n' "$*" >&2
    exit 1
}

need_cmd() {
    command -v "$1" >/dev/null 2>&1 || die "Required command not found: $1"
}

validate_install_dir() {
    local dir="$1"
    [[ -n "${dir}" ]] || die "Install directory cannot be empty."
    local norm="${dir%/}"
    [[ -n "${norm}" ]] || die "Refusing to use '/' as install directory."
    if [[ "${norm}" == "." || "${norm}" == ".." || "${norm}" == "${HOME%/}" ]]; then
        die "Refusing to use unsafe install directory: ${dir}"
    fi
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        -v|--version)
            [[ $# -ge 2 ]] || die "Missing value for $1"
            VERSION="$2"
            shift 2
            ;;
        --variant)
            [[ $# -ge 2 ]] || die "Missing value for $1"
            VARIANT="$2"
            case "${VARIANT}" in
                auto|fp16|fp32) ;;
                *) die "Invalid --variant '${VARIANT}' (expected: auto, fp16, fp32)" ;;
            esac
            shift 2
            ;;
        -d|--dir)
            [[ $# -ge 2 ]] || die "Missing value for $1"
            INSTALL_DIR="$2"
            shift 2
            ;;
        --bin-dir)
            [[ $# -ge 2 ]] || die "Missing value for $1"
            BIN_LINK_DIR="$2"
            shift 2
            ;;
        --no-path)
            UPDATE_PATH=0
            shift
            ;;
        --no-gpu-detect)
            DETECT_GPU=0
            shift
            ;;
        --dry-run)
            DRY_RUN=1
            shift
            ;;
        --remove|--uninstall)
            REMOVE_MODE=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            die "Unknown option: $1 (use --help for usage)"
            ;;
    esac
done

remove_path_block() {
    local rc_file="$1"
    [[ -f "${rc_file}" ]] || return 0
    if grep -Fq "${MARKER_BEGIN}" "${rc_file}"; then
        local tmp_rc
        tmp_rc="$(mktemp)"
        awk -v b="${MARKER_BEGIN}" -v e="${MARKER_END}" '
            $0 == b { skip=1; next }
            $0 == e { skip=0; next }
            !skip { print }
        ' "${rc_file}" > "${tmp_rc}"
        mv "${tmp_rc}" "${rc_file}"
        log "Removed PATH block from ${rc_file}"
    fi
}

do_remove() {
    validate_install_dir "${INSTALL_DIR}"
    log "Removing llama.cpp SYCL installation from ${INSTALL_DIR}"

    if [[ -d "${BIN_LINK_DIR}" && -f "${INSTALL_DIR}/.installed-symlinks" ]]; then
        while IFS= read -r link_name; do
            [[ -n "${link_name}" ]] || continue
            local link_path="${BIN_LINK_DIR}/${link_name}"
            if [[ -L "${link_path}" ]]; then
                rm -f "${link_path}"
            fi
        done < "${INSTALL_DIR}/.installed-symlinks"
        log "Removed symlinks from ${BIN_LINK_DIR}"
    fi

    if [[ -d "${INSTALL_DIR}" ]]; then
        rm -rf "${INSTALL_DIR}"
        log "Deleted ${INSTALL_DIR}"
    else
        log "Install directory not found (${INSTALL_DIR}); nothing to delete."
    fi

    remove_path_block "${HOME}/.bashrc"
    remove_path_block "${HOME}/.profile"
    remove_path_block "${HOME}/.zshrc"
    log "Uninstall complete."
}

if [[ "${REMOVE_MODE}" -eq 1 ]]; then
    do_remove
    exit 0
fi

need_cmd curl
need_cmd tar

resolve_release() {
    local api_url
    if [[ -n "${VERSION}" ]]; then
        api_url="https://api.github.com/repos/${REPO}/releases/tags/${VERSION}"
    else
        # llama.cpp publishes binary b-tags as pre-releases; query recent releases directly.
        api_url="https://api.github.com/repos/${REPO}/releases?per_page=25"
    fi

    local json_tmp
    json_tmp="$(mktemp)"
    local curl_args=(-fsSL -H "Accept: application/vnd.github+json" -H "User-Agent: llama.cpp-sycl-installer")
    if [[ -n "${GITHUB_TOKEN:-}" ]]; then
        curl_args+=(-H "Authorization: Bearer ${GITHUB_TOKEN}")
    fi

    if ! curl "${curl_args[@]}" "${api_url}" -o "${json_tmp}"; then
        rm -f "${json_tmp}"
        die "Failed to query GitHub releases API (${api_url}). Check network or --version tag."
    fi

    local resolved=""
    if command -v python3 >/dev/null 2>&1; then
        resolved="$(python3 - "${json_tmp}" "${VARIANT}" <<'PY'
import json, re, sys

with open(sys.argv[1], "r", encoding="utf-8") as f:
    data = json.load(f)
variant = sys.argv[2]

releases = data if isinstance(data, list) else [data]

if variant == "auto":
    patterns = [
        r"^llama-.*-bin-ubuntu-sycl-x64\.tar\.(gz|xz|zst)$",
        r"^llama-.*-bin-ubuntu-sycl-fp16-x64\.tar\.(gz|xz|zst)$",
        r"^llama-.*-bin-ubuntu-sycl-fp32-x64\.tar\.(gz|xz|zst)$",
    ]
elif variant == "fp16":
    patterns = [
        r"^llama-.*-bin-ubuntu-sycl-fp16-x64\.tar\.(gz|xz|zst)$",
        r"^llama-.*-bin-ubuntu-sycl-x64\.tar\.(gz|xz|zst)$",
    ]
else:
    patterns = [
        r"^llama-.*-bin-ubuntu-sycl-fp32-x64\.tar\.(gz|xz|zst)$",
        r"^llama-.*-bin-ubuntu-sycl-x64\.tar\.(gz|xz|zst)$",
    ]

for rel in releases:
    if not isinstance(rel, dict) or rel.get("draft"):
        continue
    tag = rel.get("tag_name", "")
    assets = rel.get("assets") or []
    for pat in patterns:
        for asset in assets:
            name = asset.get("name", "")
            url = asset.get("browser_download_url", "")
            if re.match(pat, name) and url:
                print(f"{tag}\t{name}\t{url}")
                sys.exit(0)
sys.exit(1)
PY
        )" || true
    else
        # Fallback without python3: extract matching browser_download_url directly.
        local pat
        case "${VARIANT}" in
            auto) pat='https://github\.com/[^"]*bin-ubuntu-sycl(-fp16)?-x64\.tar\.gz' ;;
            fp16) pat='https://github\.com/[^"]*bin-ubuntu-sycl(-fp16)?-x64\.tar\.gz' ;;
            fp32) pat='https://github\.com/[^"]*bin-ubuntu-sycl-fp32-x64\.tar\.gz' ;;
        esac
        local url
        url="$(grep -Eo "${pat}" "${json_tmp}" | head -n 1 || true)"
        if [[ -n "${url}" ]]; then
            local name tag
            name="$(basename "${url}")"
            tag="$(printf '%s' "${url}" | sed -E 's#.*/releases/download/([^/]+)/.*#\1#')"
            resolved="${tag}"$'\t'"${name}"$'\t'"${url}"
        fi
    fi

    rm -f "${json_tmp}"
    [[ -n "${resolved}" ]] || die "No Ubuntu SYCL release package found (version='${VERSION:-latest}', variant='${VARIANT}')."
    printf '%s\n' "${resolved}"
}

detect_gpus() {
    log "Detecting Intel/SYCL GPUs..."
    local ls_dev="${INSTALL_DIR}/bin/llama-ls-sycl-device"
    if [[ ! -x "${ls_dev}" && -x "${INSTALL_DIR}/llama-ls-sycl-device" ]]; then
        ls_dev="${INSTALL_DIR}/llama-ls-sycl-device"
    fi

    if [[ -x "${ls_dev}" ]]; then
        local sycl_out=""
        if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
            # Run in subshell so setvars.sh cannot alter installer environment.
            if sycl_out="$(
                set +u
                # shellcheck disable=SC1091
                source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
                "${ls_dev}" 2>/dev/null
            )"; then
                printf '%s\n' "${sycl_out}"
                return 0
            fi
        else
            if sycl_out="$("${ls_dev}" 2>/dev/null)"; then
                printf '%s\n' "${sycl_out}"
                return 0
            fi
        fi
        log "llama-ls-sycl-device could not run (load Intel oneAPI via 'source /opt/intel/oneapi/setvars.sh' first); falling back to system GPU detection."
    fi

    if command -v sycl-ls >/dev/null 2>&1; then
        sycl-ls || true
        return 0
    fi

    if command -v lspci >/dev/null 2>&1; then
        local gpus
        gpus="$(lspci | grep -iE 'VGA|3D|Display' || true)"
        if [[ -n "${gpus}" ]]; then
            printf '%s\n' "${gpus}"
        else
            log "No GPU devices reported by lspci."
        fi
    else
        log "Skipping GPU detection (neither llama-ls-sycl-device, sycl-ls, nor lspci runnable)."
    fi
}

update_shell_path() {
    local target_bin="$1"
    mkdir -p "${BIN_LINK_DIR}"

    local manifest="${INSTALL_DIR}/.installed-symlinks"
    : > "${manifest}"
    local exe
    for exe in "${target_bin}"/llama-*; do
        [[ -f "${exe}" && -x "${exe}" ]] || continue
        local name
        name="$(basename "${exe}")"
        ln -sf "${exe}" "${BIN_LINK_DIR}/${name}"
        printf '%s\n' "${name}" >> "${manifest}"
    done

    local rc_file="${HOME}/.bashrc"
    if [[ "${SHELL:-}" == *"zsh"* ]]; then
        rc_file="${HOME}/.zshrc"
    elif [[ ! -f "${rc_file}" && -f "${HOME}/.profile" ]]; then
        rc_file="${HOME}/.profile"
    fi

    remove_path_block "${rc_file}"
    if [[ -s "${rc_file}" ]] && [[ -n "$(tail -n 1 "${rc_file}")" ]]; then
        printf '\n' >> "${rc_file}"
    fi
    {
        printf '%s\n' "${MARKER_BEGIN}"
        printf 'export PATH="%s:%s:$PATH"\n' "${BIN_LINK_DIR}" "${target_bin}"
        printf '%s\n' "${MARKER_END}"
    } >> "${rc_file}"

    log "Linked llama-* tools in ${BIN_LINK_DIR} and updated ${rc_file}"
}

validate_install_dir "${INSTALL_DIR}"
RESOLVED="$(resolve_release)"
IFS=$'\t' read -r TAG ASSET_NAME DOWNLOAD_URL <<< "${RESOLVED}"

log "Resolved release : ${TAG}"
log "Package          : ${ASSET_NAME}"
log "Download URL     : ${DOWNLOAD_URL}"
log "Install dir      : ${INSTALL_DIR}"

if [[ "${DRY_RUN}" -eq 1 ]]; then
    log "Dry run complete (no files modified)."
    exit 0
fi

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "${TMP_DIR}"' EXIT

ARCHIVE_PATH="${TMP_DIR}/${ASSET_NAME}"
log "Downloading ${ASSET_NAME}..."
curl -fL --retry 3 --retry-delay 2 "${DOWNLOAD_URL}" -o "${ARCHIVE_PATH}"

EXTRACT_DIR="${TMP_DIR}/extracted"
mkdir -p "${EXTRACT_DIR}"
log "Extracting archive..."
tar -xf "${ARCHIVE_PATH}" -C "${EXTRACT_DIR}"

# Flatten single top-level directory if present in archive
SRC_ROOT="${EXTRACT_DIR}"
TOP_ENTRIES=("${EXTRACT_DIR}"/*)
if [[ ${#TOP_ENTRIES[@]} -eq 1 && -d "${TOP_ENTRIES[0]}" ]]; then
    SRC_ROOT="${TOP_ENTRIES[0]}"
fi

rm -rf "${INSTALL_DIR}"
mkdir -p "${INSTALL_DIR}"
cp -a "${SRC_ROOT}/." "${INSTALL_DIR}/"
printf '%s\n' "${TAG}" > "${INSTALL_DIR}/.version"
printf '%s\n' "${ASSET_NAME}" > "${INSTALL_DIR}/.asset"

BIN_DIR="${INSTALL_DIR}"
if [[ -d "${INSTALL_DIR}/bin" ]]; then
    BIN_DIR="${INSTALL_DIR}/bin"
fi

if [[ "${UPDATE_PATH}" -eq 1 ]]; then
    update_shell_path "${BIN_DIR}"
fi

if [[ "${DETECT_GPU}" -eq 1 ]]; then
    detect_gpus
fi

cat <<EOF

[llama-sycl] Installation complete (${TAG})!
  Installed to : ${INSTALL_DIR}
  Binaries     : ${BIN_DIR}

Next steps:
  1. Ensure Intel GPU drivers and oneAPI runtime are loaded:
       source /opt/intel/oneapi/setvars.sh
  2. Reload your shell (or run: export PATH="${BIN_DIR}:\$PATH")
  3. Download a GGUF model and run llama.cpp manually, for example:
       llama-cli -m /path/to/model.gguf -ngl 99 -p "Hello"
       llama-server -m /path/to/model.gguf -ngl 99 --port 8080

To uninstall later:
  $(basename "$0") --remove --dir "${INSTALL_DIR}"
EOF
