# Release process

llama.cpp uses [semantic versioning](https://semver.org) (`MAJOR.MINOR.PATCH`).

## Version bump guidelines

| Change type | Version component |
|---|---|
| Breaking change to the public C API (`include/llama.h`)         | `MAJOR` |
| Backward-compatible features, model support, or API addition    | `MINOR` |
| Bug fix with no API change                                      | `PATCH` |

The version is set in the three variables at the top of the root `CMakeLists.txt`:

```cmake
set(LLAMA_VERSION_MAJOR 0)
set(LLAMA_VERSION_MINOR 1)
set(LLAMA_VERSION_PATCH 0)
```

_A version bump should be included in the PR that introduces the change, or in a
dedicated bump commit merged before the release is cut._

_TODO: add PR labels (`semver: patch`, `semver: minor`, `semver: major`) to help
identify which PRs require a version bump before cutting a release._

## Making a release

Releases are created by running the [make-release](.github/workflows/make-release.yml)
which is a manual workflow.

The workflow runs against the branch selected in the "Run workflow" dialog
(default `master`) and takes an optional `commit` SHA. When a commit is given,
the workflow validates that the commit belongs to the branch and is not older
than 3 days from the branch HEAD, then releases that commit instead of the
branch HEAD.

The workflow creates an annotated git tag (e.g. `v0.1.0`) and pushes it to the
remote. It also opens a GitHub Release for that tag and attaches the prebuilt
binaries from the nightly release of the same commit. Those files keep their
nightly names (`llama-b<build>-...`). The release also gets `nightly-tag.txt`,
which contains that nightly tag.

## Building a release

By default, `LLAMA_BUILD_IS_DEV=ON` which appends a `-dev` suffix to `LLAMA_VERSION`,
marking the build as a nightly/development build. Distributors building from a
release tag must pass `-DLLAMA_BUILD_IS_DEV=OFF` to produce a clean version string
(e.g. `0.1.0` instead of `0.1.0-dev`).

## How releases reach users

Download the binaries from the GitHub Release for the semver tag. They are the
nightly builds of that commit, so the version string inside those binaries
still uses the nightly tag. Other ways to use a release:

- **Package managers** - consume the git tag directly.
- **Build from source** - clone the repo and check out the tag, and pass
  `-DLLAMA_BUILD_IS_DEV=OFF` for a version string with no `-dev` suffix.
