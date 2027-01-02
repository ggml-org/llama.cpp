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
  -d, --dir <path>          Installation directory (default: ${DEFAULT_INSTALL_DIR}).
      --bin-dir <path>      Symlink directory on PATH (default: ${DEFAULT_BIN_LINK_DIR}).
      --no-path             Do not modify shell profile PATH entries or create symlinks.
      --no-gpu-detect       Skip optional GPU detection after installation.
      --dry-run             Resolve release and print planned actions without downloading.
      --remove              Uninstall llama.cpp SYCL binaries and clean up PATH entries.
  -h, --help                Show this help message and exit.

Notes:
  - Selects the unified Ubuntu SYCL package when available, otherwise the fp32 SYCL package.
  - Queries https://github.com directly (no api.github.com calls) to avoid shared-proxy rate limits.
  - Ubuntu SYCL binary packages require matching Intel GPU drivers and Intel oneAPI runtime
    libraries (source /opt/intel/oneapi/setvars.sh before running llama).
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

find_asset_in_tag() {
    local tag="$1"
    local assets_url="https://github.com/${REPO}/releases/expanded_assets/${tag}"
    local html_tmp
    html_tmp="$(mktemp)"

    if ! curl -fsSL -H "User-Agent: llama.cpp-sycl-installer" "${assets_url}" -o "${html_tmp}"; then
        rm -f "${html_tmp}"
        return 1
    fi

    local pat rel_path=""
    for pat in \
        "/${REPO}/releases/download/[^\"<> ]+/llama-[^\"<> ]*-bin-ubuntu-sycl-x64\\.tar\\.(gz|xz|zst)" \
        "/${REPO}/releases/download/[^\"<> ]+/llama-[^\"<> ]*-bin-ubuntu-sycl-fp32-x64\\.tar\\.(gz|xz|zst)"; do
        rel_path="$(grep -Eo "${pat}" "${html_tmp}" | head -n 1 || true)"
        if [[ -n "${rel_path}" ]]; then
            break
        fi
    done

    rm -f "${html_tmp}"
    [[ -n "${rel_path}" ]] || return 1

    local name
    name="$(basename "${rel_path}")"
    printf '%s\t%s\thttps://github.com%s\n' "${tag}" "${name}" "${rel_path}"
    return 0
}

resolve_release() {
    local resolved=""
    if [[ -n "${VERSION}" ]]; then
        resolved="$(find_asset_in_tag "${VERSION}" || true)"
        [[ -n "${resolved}" ]] || die "No Ubuntu SYCL (unified or fp32) package found for tag '${VERSION}' on https://github.com/${REPO}/releases."
        printf '%s\n' "${resolved}"
        return 0
    fi

    # Query github.com release pages directly so shared proxies do not hit api.github.com rate limits.
    local releases_url="https://github.com/${REPO}/releases"
    local page_tmp
    page_tmp="$(mktemp)"
    if ! curl -fsSL -H "User-Agent: llama.cpp-sycl-installer" "${releases_url}" -o "${page_tmp}"; then
        rm -f "${page_tmp}"
        die "Failed to fetch ${releases_url}. Check network or proxy settings."
    fi

    local tags=()
    local tag
    while IFS= read -r tag; do
        [[ -n "${tag}" ]] || continue
        tags+=("${tag}")
    done < <(grep -Eo "/${REPO}/releases/tag/[A-Za-z0-9._-]+" "${page_tmp}" | sed -E 's#.*/tag/##' | awk '!seen[$0]++')
    rm -f "${page_tmp}"

    local checked=0
    for tag in "${tags[@]}"; do
        if resolved="$(find_asset_in_tag "${tag}")"; then
            printf '%s\n' "${resolved}"
            return 0
        fi
        checked=$((checked + 1))
        if [[ "${checked}" -ge 15 ]]; then
            break
        fi
    done

    die "No Ubuntu SYCL (unified or fp32) release package found in recent releases on https://github.com/${REPO}/releases."
}

run_with_oneapi() {
    if [[ -f /opt/intel/oneapi/setvars.sh ]]; then
        # Run in subshell so setvars.sh cannot alter installer environment.
        (
            set +u
            # shellcheck disable=SC1091
            source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1 || true
            "$@" 2>/dev/null
        )
    else
        "$@" 2>/dev/null
    fi
}

detect_gpus() {
    log "Detecting Intel/SYCL GPUs..."
    local llama_bin=""
    local llama_args=()

    if [[ -x "${BIN_DIR}/llama" ]]; then
        llama_bin="${BIN_DIR}/llama"
        llama_args=(cli --list-devices)
    elif [[ -x "${BIN_DIR}/llama-cli" ]]; then
        llama_bin="${BIN_DIR}/llama-cli"
        llama_args=(--list-devices)
    fi

    if [[ -n "${llama_bin}" ]]; then
        local sycl_out=""
        if sycl_out="$(run_with_oneapi "${llama_bin}" "${llama_args[@]}")" && [[ -n "${sycl_out}" ]]; then
            printf '%s\n' "${sycl_out}"
            return 0
        fi
        log "$(basename "${llama_bin}") ${llama_args[*]} could not list SYCL devices (load Intel oneAPI via 'source /opt/intel/oneapi/setvars.sh' first); falling back to system GPU detection."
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
        log "Skipping GPU detection (neither llama, sycl-ls, nor lspci runnable)."
    fi
}

update_shell_path() {
    local target_bin="$1"
    mkdir -p "${BIN_LINK_DIR}"

    local manifest="${INSTALL_DIR}/.installed-symlinks"
    : > "${manifest}"
    local exe
    for exe in "${target_bin}/llama" "${target_bin}"/llama-*; do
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

    log "Linked llama tools in ${BIN_LINK_DIR} and updated ${rc_file}"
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
  3. List devices or run a GGUF model, for example:
       llama cli --list-devices
       llama cli -m /path/to/model.gguf -ngl 99 -p "Hello"
       llama server -m /path/to/model.gguf -ngl 99 --port 8080

To uninstall later:
  $(basename "$0") --remove --dir "${INSTALL_DIR}"
EOF
