# Code stats

Code stats compares file-include and direct-call graphs between a merge-base and a PR head. CI tracks `libggml-base`, `libllama`, `libcommon`, and `tools/server`; their scopes are defined in [targets.json](targets.json).

## Metrics

- **Files**: cyclomatic complexity `E − N + 2P` on the file-include graph.
- **Calls**: cyclomatic complexity `E − N + 2P` on the direct-call graph.

See the [metric definitions](../../docs/metrics.md). Metrics are review signals, not a composite score.

## CI

1. `code-stats-compile` configures the merge-base and PR head and uploads compile commands and generated build files.
2. `code-stats-compute` analyzes those inputs with the trusted analyzer.
3. `code-stats-publish` validates the results and updates only the marked PR stats block.

Call analysis uses Tree-sitter with `clang -E` by default. Use `--libclang /path/to/libclang` for semantic libclang analysis; CI enables it with `CODE_STATS_USE_LIBCLANG=1`. Tree-sitter resolution is syntactic, so its call metrics are approximate.

## Local use

Run the same multi-target report with:

```sh
python3 scripts/code-stats/report.py . \
  --base <base-sha> --head <head-sha> \
  --output-dir /tmp/code-stats \
  --targets scripts/code-stats/targets.json
```

Add `--calls` for file and function metrics. For one target, use `--scope-dir` and `--scope-file` instead of `--targets`.

CI uses normalized CMake artifacts; local call analysis generates compile commands when needed.

## Tests

```sh
python3 -m unittest discover -s scripts/code-stats -v
```

Set `ANALYZE_LIBCLANG` to include optional libclang tests.
