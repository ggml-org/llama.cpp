# FA-vec sweep logs

Verbatim stderr archives of `ggml-metal-tuning fa-vec`, one file per device.
`fa_vec_tuned_table` in `ggml/src/ggml-metal/ggml-metal-tuning.cpp` is produced from exactly these files by `ggml-metal-tuning fa-vec --pool`, so the table can be rebuilt and scored without owning any of the hardware.

```bash
./build/bin/ggml-metal-tuning fa-vec --pool tools/tuning/data/*.log
```

A file name is both the `--pool` argument and the name that appears in the segment header the tool prints above each family's rows.

| log | device | family | cells | dropped | archived | source |
|---|---|---|---|---|---|---|
| `M1.log` | M1 | Apple7 | 2146 | 14 | 2026-08-31 | [#28078](https://github.com/ggml-org/llama.cpp/pull/28078) |
| `M1_ultra.log` | M1 Ultra | Apple7 | 2160 | 0 | 2026-09-01 | [#28088](https://github.com/ggml-org/llama.cpp/pull/28088) |
| `M2.log` | M2 | Apple8 | 2158 | 2 | 2026-08-31 | [#27940](https://github.com/ggml-org/llama.cpp/pull/27940), [#28017](https://github.com/ggml-org/llama.cpp/pull/28017) |
| `M2_pro.log` | M2 Pro | Apple8 | 2158 | 2 | 2026-09-02 | [#28122](https://github.com/ggml-org/llama.cpp/pull/28122) |
| `M2_max.log` | M2 Max | Apple8 | 2118 | 42 | 2026-09-08 | [#27668](https://github.com/ggml-org/llama.cpp/discussions/27668#discussioncomment-18310155), [#27668](https://github.com/ggml-org/llama.cpp/discussions/27668#discussioncomment-18217966) |
| `M3_pro.log` | M3 Pro | Apple9 | 2159 | 1 | 2026-08-31 | [#27963](https://github.com/ggml-org/llama.cpp/pull/27963) |
| `M3_max.log` | M3 Max | Apple9 | 2160 | 0 | 2026-09-08 | [#27668](https://github.com/ggml-org/llama.cpp/discussions/27668#discussioncomment-18220383), [#27668](https://github.com/ggml-org/llama.cpp/discussions/27668#discussioncomment-18283467) |
| `M3_ultra.log` | M3 Ultra | Apple9 | 2160 | 0 | 2026-08-31 | [#27999](https://github.com/ggml-org/llama.cpp/pull/27999) |
| `M4.log` | M4 | Apple9 | 2160 | 0 | 2026-08-31 | [#27875](https://github.com/ggml-org/llama.cpp/pull/27875) |
| `M4_pro.log` | M4 Pro | Apple9 | 2160 | 0 | 2026-08-31 | [#27824](https://github.com/ggml-org/llama.cpp/pull/27824), [#27915](https://github.com/ggml-org/llama.cpp/pull/27915#issuecomment-5476022938) |
| `M4_max.log` | M4 Max | Apple9 | 2160 | 0 | 2026-08-21 | [#26570](https://github.com/ggml-org/llama.cpp/pull/26570) |
| `M5_max.log` | M5 Max | Apple10 | 2159 | 1 | 2026-09-08 | [#28534](https://github.com/ggml-org/llama.cpp/pull/28534#issuecomment-5584217009) |
| `M5_ultra.log` | M5 Ultra | Apple10 | 2160 | 0 | 2026-12-29 | [#27668](https://github.com/ggml-org/llama.cpp/discussions/27668#discussioncomment-20827954) |
| `M6.log` | M6 | Apple11 | 2160 | 0 | 2026-12-29 | [#27668](https://github.com/ggml-org/llama.cpp/discussions/27668#discussioncomment-20043912) |
| `A18_pro.log` | A18 Pro | Apple9 | 2160 | 0 | 2026-09-02 | [#28152](https://github.com/ggml-org/llama.cpp/pull/28152) |

`archived` is the date the log was added here, which is not always the date it was swept.
`source` links the post each shard of the log was attached to, in the order the shards were concatenated; the M4 Max log is the sweep whose rows landed in #26570.

The full grid is 2160 cells (6 dtypes x 10 head sizes x 4 KV depths x 9 batch widths).
A device below that lost cells to thermal throttling, and every one of them is a `DROP untrusted cell` line in its own log; see the Thermal throttling section of `../README.md`.
`cells` plus `dropped` is 2160 for every device here, so no cell is missing for any other reason.

Some of these devices were swept in several runs, split by `--dtype` or `--dk`; the shards were concatenated into one file per device.
`--pool` merges by the `device token:` line rather than by file, so re-splitting them would change nothing.

## Contributing a device

Add one new file, and do not edit the existing ones.
Keep the backend's init output at the top: the `MTLGPUFamilyApple<N>` line is where `--pool` reads the family from, and without it the log is rejected.
`../README.md` describes the sweep itself and what has to be re-run once a family gains a device.
