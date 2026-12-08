# llama.cpp server: the grammar in /models

- Upstream: `ggml-org/llama.cpp`, tip `8c9895f` (master).
- Deliverable: `models-metadata.patch` (plus `gen-table.sh`, which regenerates the embedded table).
- Integration point: `get_router_models` in `tools/server/server-models.cpp`, just before
  `models_json.push_back(model_info)`.
- Behavior: every /models item gets `describedby`: an OCI content descriptor for the grammar
  (`mediaType` `text/tab-separated-values`, the table's sha256 and size, its URL). The same item is
  then checked with the oracle and each warning goes to `SRV_WRN`. The oracle
  (`tools/server/models-metadata.h`) is header only, never throws, and the item is served as built.
- Verification: the headers compile with `g++ -std=c++17 -Wall -Wextra` against the vendored
  nlohmann json, and a small program confirms the descriptor is attached, warns nothing on a clean
  item, and reports `describedby.bogus` for an unknown key. `git apply --check --reverse` passes.
  The full server binary was not built in this checkout.

- Draft PR: https://github.com/ggml-org/llama.cpp/pull/33638
