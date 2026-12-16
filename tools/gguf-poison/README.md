# gguf_poison

Poison one scalar GGUF metadata KV in place to test loader refusals; tensor
bytes untouched.

Loader-refusal testing needs files where ONE field lies and everything else
(including every tensor byte) stays true. Rebuilding a GGUF shifts the tensor
data section; patching the value bytes in place does not, so tensor offsets
stay valid and the only difference between the clean file and the poisoned one
is the single value under test.

Scalar numeric KVs only (`u8/i8/u16/i16/u32/i32/f32/bool/u64/i64/f64`) — same
type, same byte length, by construction. Strings and arrays are refused.

## Usage

```sh
# list every KV: offset, type, value
python3 gguf_poison.py list model.gguf

# write a poisoned copy (tensor data copied verbatim)
python3 gguf_poison.py set model.gguf attention.layer_norm_rms_epsilon 1.0 -o bad.gguf

# or patch the file in place
python3 gguf_poison.py set model.gguf attention.layer_norm_rms_epsilon 1.0 --in-place
```

Example: poisoning `attention.layer_norm_rms_epsilon` to `1.0` produces a file
that a loader without a bounds check accepts silently — a useful regression
input for asserting that the loader REFUSES such files (naming the field and
both numbers) instead of misloading them.

Stdlib-only Python; no build changes.
