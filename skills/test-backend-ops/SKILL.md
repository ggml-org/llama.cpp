---
name: test-backend-ops
description: Run and debug the `test-backend-ops` correctness, gradient, performance, and backend-support tests. Use when validating ggml operators or backend implementations.
---

# Test backend ops

Build the tool and run the default correctness tests:

```sh
cmake --build build --target test-backend-ops -j
./build/bin/test-backend-ops
```

Use `-j <n>` to run test cases with `<n>` parallel worker threads. Prefer this over serial execution when the machine and backend can handle the extra workers; the default is `-j 1`. The option applies only to `test` mode.

```sh
./build/bin/test-backend-ops -j 8
./build/bin/test-backend-ops -b CUDA0 -o MUL_MAT -j 8
```

Useful options and modes:

- `-b <backend>` selects a backend, such as `CPU`, `MTL0`, or `CUDA0`.
- `-o <op|regex,..>` filters operations by exact name, full test case string, or regex.
- `-p <params regex>` filters cases by their parameters.
- `test` (default) compares results with the CPU reference; `grad` checks gradients, `perf` measures performance, and `support` probes operation support.
- `--output <console|sql|csv>` selects the output format.

For example, run a focused performance check with:

```sh
./build/bin/test-backend-ops perf -o MUL_MAT
```
