#!/bin/bash
# Copy assets from a nightly GitHub release onto a semver release.
#
# Usage:
#   attach-nightly-assets.sh --check <nightly-tag>
#   attach-nightly-assets.sh [--dry-run] <nightly-tag> <version-tag>
#
# --check exits 0 when the nightly release has at least one .zip or .tar.gz
# asset. --dry-run prints the assets and does not download or upload.
# The default mode downloads each nightly asset and uploads it to <version-tag>.
# File names are kept as published (llama-b<build>-...).
#
# Env:
#   GITHUB_REPOSITORY: owner/repo (required)
#   GH_TOKEN: token with contents: write, required except for --check and --dry-run
set -euo pipefail

usage() {
    echo "Usage: $(basename "$0") --check <nightly-tag>"
    echo "       $(basename "$0") [--dry-run] <nightly-tag> <version-tag>"
}

DRY_RUN=false
CHECK_ONLY=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    shift
elif [[ "${1:-}" == "--check" ]]; then
    CHECK_ONLY=true
    shift
fi

if [[ "${CHECK_ONLY}" == "true" && $# -ne 1 ]]; then
    usage
    exit 1
fi
if [[ "${CHECK_ONLY}" == "false" && $# -ne 2 ]]; then
    usage
    exit 1
fi

NIGHTLY_TAG="$1"
VERSION_TAG="${2:-}"

if [[ -z "${GITHUB_REPOSITORY:-}" ]]; then
    echo "Error: GITHUB_REPOSITORY is not set"
    exit 1
fi

if [[ "${CHECK_ONLY}" == "false" && "${DRY_RUN}" == "false" && -z "${GH_TOKEN:-}" ]]; then
    echo "Error: GH_TOKEN is not set"
    exit 1
fi

# Refuse asset names that are not a single path segment.
asset_name_ok() {
    case "$1" in
        ""|.|..|*/*|*\\*|*$'\n'*|*$'\t'*)
            return 1
            ;;
    esac
    return 0
}

if ! RELEASE_ID=$(gh api "repos/${GITHUB_REPOSITORY}/releases/tags/${NIGHTLY_TAG}" --jq '.id'); then
    echo "Error: could not read nightly release ${NIGHTLY_TAG}"
    exit 1
fi
if [[ -z "${RELEASE_ID}" || "${RELEASE_ID}" == "null" ]]; then
    echo "Error: nightly release ${NIGHTLY_TAG} was not found"
    exit 1
fi

# One "id<TAB>name" line per asset. --paginate applies jq per page.
MAP=$(gh api --paginate "repos/${GITHUB_REPOSITORY}/releases/${RELEASE_ID}/assets?per_page=100" \
    --jq '.[] | [.id, .name] | @tsv')

if [[ -z "${MAP}" ]]; then
    echo "Error: nightly release ${NIGHTLY_TAG} has no assets"
    exit 1
fi

BIN_COUNT=0
TOTAL=0
while IFS=$'\t' read -r ASSET_ID ASSET_NAME; do
    if [[ -z "${ASSET_ID}" || -z "${ASSET_NAME}" ]]; then
        echo "Error: malformed asset entry from ${NIGHTLY_TAG}"
        exit 1
    fi
    if ! asset_name_ok "${ASSET_NAME}"; then
        echo "Error: refusing asset name '${ASSET_NAME}'"
        exit 1
    fi
    # nightly-tag.txt is written by make-release.yml itself
    if [[ "${ASSET_NAME}" == "nightly-tag.txt" ]]; then
        continue
    fi
    TOTAL=$((TOTAL + 1))
    case "${ASSET_NAME}" in
        *.zip|*.tar.gz) BIN_COUNT=$((BIN_COUNT + 1)) ;;
    esac
done <<< "${MAP}"

if [[ "${BIN_COUNT}" -eq 0 ]]; then
    echo "Error: nightly release ${NIGHTLY_TAG} has no .zip or .tar.gz assets"
    exit 1
fi

if [[ "${CHECK_ONLY}" == "true" ]]; then
    echo "Nightly release ${NIGHTLY_TAG} has ${BIN_COUNT} binary assets - OK"
    exit 0
fi

if [[ "${DRY_RUN}" == "true" ]]; then
    while IFS=$'\t' read -r ASSET_ID ASSET_NAME; do
        if [[ "${ASSET_NAME}" == "nightly-tag.txt" ]]; then
            continue
        fi
        echo "Would attach ${ASSET_NAME} (asset ${ASSET_ID})"
    done <<< "${MAP}"
    echo "Dry run: ${TOTAL} assets would be copied from ${NIGHTLY_TAG} to ${VERSION_TAG}"
    exit 0
fi

WORKDIR=$(mktemp -d)
trap 'rm -rf "${WORKDIR}"' EXIT

uploaded=0
while IFS=$'\t' read -r ASSET_ID ASSET_NAME; do
    if [[ "${ASSET_NAME}" == "nightly-tag.txt" ]]; then
        continue
    fi
    DEST="${WORKDIR}/${ASSET_NAME}"
    echo "Downloading ${ASSET_NAME}"
    download_ok=false
    for attempt in 1 2 3; do
        if curl -fsSL --retry 3 --retry-delay 5 \
            -H "Authorization: Bearer ${GH_TOKEN}" \
            -H "Accept: application/octet-stream" \
            -o "${DEST}" \
            "https://api.github.com/repos/${GITHUB_REPOSITORY}/releases/assets/${ASSET_ID}"; then
            download_ok=true
            break
        fi
        echo "Download failed for ${ASSET_NAME} (attempt ${attempt})"
        rm -f "${DEST}"
        sleep $((attempt * 5))
    done
    if [[ "${download_ok}" != "true" ]]; then
        echo "Error: failed to download ${ASSET_NAME} from ${NIGHTLY_TAG}"
        exit 1
    fi

    echo "Uploading ${ASSET_NAME} to ${VERSION_TAG}"
    upload_ok=false
    for attempt in 1 2 3; do
        if gh release upload "${VERSION_TAG}" "${DEST}" --repo "${GITHUB_REPOSITORY}"; then
            upload_ok=true
            break
        fi
        # A previous attempt may have stored the asset before reporting failure.
        if gh release view "${VERSION_TAG}" --repo "${GITHUB_REPOSITORY}" --json assets \
            --jq '.assets[].name' | grep -Fxq "${ASSET_NAME}"; then
            echo "${ASSET_NAME} is already attached"
            upload_ok=true
            break
        fi
        echo "Upload failed for ${ASSET_NAME} (attempt ${attempt})"
        sleep $((attempt * 5))
    done
    if [[ "${upload_ok}" != "true" ]]; then
        echo "Error: failed to upload ${ASSET_NAME} to ${VERSION_TAG}"
        exit 1
    fi
    rm -f "${DEST}"
    uploaded=$((uploaded + 1))
done <<< "${MAP}"

echo "Attached ${uploaded} assets from ${NIGHTLY_TAG} to ${VERSION_TAG}"
