# Metric definitions

The PR report tracks exactly two graph-level metrics. Both use the same formula:

```text
cyclomatic complexity = E − N + 2P
```

- `N` is the number of graph nodes.
- `E` is the number of unique directed edges.
- `P` is the number of weakly connected components in the underlying undirected graph.

Direction is ignored only when finding `P`; `E` still counts directed edges. To find each weak component, start with an unvisited node and traverse both outgoing and incoming edges until no more nodes are reachable. Repeat until every node is visited. An isolated node is one component; an empty graph has `P = 0` and complexity `0`.

The PR report tracks `libggml-base`, `libllama`, `libcommon`, and `tools/server`. Each target has independent file and call scopes defined in `scripts/code-stats/targets.json`; headers outside a target scope are used for parsing but are not graph nodes.

| Graph | N | E | P | Complexity |
| --- | ---: | ---: | ---: | ---: |
| `A → B` | 2 | 1 | 1 | 1 |
| `A → B → A` | 2 | 2 | 1 | 2 |
| Two isolated nodes | 2 | 0 | 2 | 2 |
| `A → B` plus isolated `C` | 3 | 1 | 2 | 2 |
| One self-loop | 1 | 1 | 1 | 2 |

## File cyclomatic complexity

The file graph contains the C and C++ source and header files in the selected target scope. A directed edge represents a resolved textual `#include` from one target file to another. Conditional include branches are unioned, and unresolved quoted includes do not add an edge.

The metric is `E − N + 2P` on that file-include graph. It describes dependency structure, not the McCabe complexity of an individual function. Base and head must use the same file scope and include directories.

## Function cyclomatic complexity

The function graph contains definitions of target functions found by Tree-sitter (the default) or libclang in the selected production sources. A directed edge represents a resolved direct call from one defined target function to another. Declarations, calls outside the resolved target set, and indirect calls do not add nodes or edges. A self-recursive call is a self-loop.

The metric is `E − N + 2P` on that direct-call graph. It is a graph-level structural metric, not the traditional McCabe complexity computed from an individual function's branches. CI uses CMake compile commands for the configured target sources with the trusted analyzer; it does not execute PR CMake or build scripts.

## Interpretation

Compare values only at equivalent target scopes. Added features can legitimately increase either metric, and a lower value is not automatically better. Use the merge-base-to-PR comparison to identify structural changes for source review; there is no composite quality score.
