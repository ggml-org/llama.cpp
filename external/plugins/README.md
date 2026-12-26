# Deterministic Regex Plugin

A minimal reference plugin for the deterministic-draft SDK. It filters draft tokens using a letter-and-whitespace predicate, so generated text is limited to letters, spaces, newlines, tabs, and carriage returns.

## Files

- `deterministic_regex_plugin.h` -- Plugin contract header
- `deterministic_regex_plugin.c` -- Plugin implementation
- `CMakeLists.txt` -- Build rules

## Usage

```bash
# Build SDK + plugin
cmake --build build/ --target deterministic_draft_spec_plugin

# Load plugin with llama-server
llama-server -m <model> --spec-type draft-mtp --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so
```

## Compatibility

Works with: MTP, DSPARK, DFLASH, EAGLE3.

## Filter

Filter: admits only letters and whitespace (`' '`, `'\n'`, `'\t'`, `'\r'`); rejects digits, punctuation, and all other bytes. The `is_alpha_token` predicate in `deterministic_regex_plugin.c` implements this.

## Declining rounds

The rule applies to letters, so it doesn't mention numeric answers. Instead of forcing a truncation of every draft -- which would tempt the model to emit rule content and squeeze the bonus token -- the plugin returns `DETERMINISTIC_DRAFT_REST_SKIP`, and the host runs that round as plain speculative decoding.

The plugin decides based on its own match rate over a rolling window. It starts with no preference, enables enforcement once a window of drafts is mostly rule-valid, and disables it again when the match rate drops.

| Environment variable | Default | Meaning |
|---|---|---|
| `DET_DRAFT_REGEX_WINDOW` | `256` | Draft tokens per window. `0` disables the check (always enforce). |
| `DET_DRAFT_REGEX_MIN_MATCH` | `0.5` | Fraction of a window that must be rule-valid to enforce. |

The window is a proxy: even a weak drafter can lower the rate, and output that follows the rules but is semantically wrong keeps the rate high.
