# Reference checkouts

The drift test in `tests/` compares this tree against upstream llama.cpp. That checkout is
**not** vendored here — a copy would freeze at the day it was taken and the test would compare
this tree with itself.

`tests/test-vocab-kv-drift.py` resolves the reference at run time, in this order:

1. `--reference PATH`
2. `$LLAMA_CPP_REF`
3. `references/llama.cpp` (this directory — symlink or clone your reference here)
4. `../third_party/llama.cpp` (the engine's pin, next to a checkout of the engine repo)
5. `~/projects/1bit-MONSTER/third_party/llama.cpp`

A directory only counts when it contains both `gguf-py/gguf/constants.py` and
`src/llama-arch.cpp`. With none present the test prints `SKIP` and exits 0, the same way the
load tests skip on an absent binary.

    ln -s /path/to/upstream/llama.cpp references/llama.cpp
    python3 tests/test-vocab-kv-drift.py
