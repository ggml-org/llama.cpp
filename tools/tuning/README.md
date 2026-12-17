# ggml-metal-tuning

Offline kernel tuner for the Metal backend.
It sweeps a kernel's config grid on the machine it runs on and prints pasteable table rows for `ggml/src/ggml-metal/ggml-metal-tuning.cpp`.

This is not a test: it never reports pass/fail on performance.
A non-zero exit code means bad arguments or a wrong environment (no Metal device, missing proc bridges), never a perf result.

| tuner | tunes | table |
|---|---|---|
| `fa-vec` | flash-attn vec `(Q, NE)` per `(dtype, head size, KV depth, batch width)` | `fa_vec_tuned_table` |
| `mma-rows` | few-row MMA mat-mul row cap per src0 type | `mma_rows_tuned_table` |

## Adding a device to the FA-vec table

Build on the target machine:

```bash
cmake -B build -DGGML_METAL=ON
cmake --build build --target ggml-metal-tuning -j
cmake --build build --target test-backend-ops -j
```

Sweep the grid (6 dtypes x 10 head sizes x 4 KV depths x 9 batch widths; a few hours):

```bash
./build/bin/ggml-metal-tuning fa-vec > fa_vec_rows.txt 2> fa_vec_sweep.log
```

`fa_vec_rows.txt` holds nothing but table rows: the min-max-regret target, the aggregate benefit gate, the short-KV drop and the pointwise compression are already applied.
Your family number is on the `MTLGPUFamilyApple<N>` line the backend logs at init, near the top of `fa_vec_sweep.log`; `N` is the value, and the `MTLGPUFamilyCommon`/`MTLGPUFamilyMetal` lines beside it are not it.
A config represents a bucket only if it is no slower than the baseline config at every point that bucket covers, so a config that wins on average but loses at one batch width leaves its bucket at baseline.
`fa_vec_sweep.log` holds the per-cell timings, bucket coverage, noise floor, any cooldown activity, and every config the no-harm rule refused together with the point that refused it.

The log, not `fa_vec_rows.txt`, is what you contribute.
`fa_vec_tuned_table` is keyed by Apple GPU family and is rebuilt from the logs archived under `data/` by `--pool`, which is also what writes the family number into the first column, so nothing has to be retagged by hand.
Add your log to `data/` as `data/README.md` describes, then recompute your family's segment with `--pool` and replace it whole.

Long sweeps can be split.
`--dtype f16,q4_0` and `--dk 128,192` restrict the grid, and the emitted rows for one `(dtype, head size)` do not depend on the others.
Concatenating the shard outputs in the order the full grid would visit them gives the same rows a single run prints.

Then validate the numerics, where Metal is compared against the CPU reference:

```bash
./build/bin/test-backend-ops test -o FLASH_ATTN_EXT -b MTL0
```

This forces every legal `(Q, NE)` on `dk=128` and `dk=576`.
The tuner itself does no numerical checks, so the other head sizes have no automated numerical coverage.

If the device is not in `enum ggml_metal_device_id` yet, register it in `ggml/src/ggml-metal/ggml-metal-device.{h,m}` first.
The tuner emits whatever token the runtime reports for the machine, so an unregistered device emits `GGML_METAL_DEVICE_GENERIC` and its rows would apply to every unknown device.

## Pooling several devices into one family

`fa_vec_tuned_table` is keyed by Apple GPU family, not by SKU, so one segment often has to serve several machines.
`--pool` reads any number of sweep logs, groups the devices by the family each log reports, and emits one segment per family:

```bash
./build/bin/ggml-metal-tuning fa-vec --pool tools/tuning/data/*.log --family 9
```

`--family` restricts the output to one family; without it every family found in the logs is emitted.
The family is read from each log's `MTLGPUFamilyApple<N>` line, so it is never passed in.
A device swept in several shards is merged by its `device token:` line rather than by file name, and a cell measured in more than one shard is an error, so a re-run shard replaces the old one rather than being added next to it.
`--dtype` and `--dk` narrow the pooled cells as they narrow a sweep, so a segment recomputed with either is only part of one and must not replace it whole.

Pooling is not averaging.
The rule that a config must be no slower than baseline at every point it covers is applied to the pooled points, so it becomes "no slower on every device in the family", and a config that any one machine dislikes is refused for all of them.
More devices therefore means a stricter gate and fewer surviving exception rows: the seven devices of Apple9 leave 254 rows, while the single M5 Max of Apple10 leaves 366.
That is also why adding a device means recomputing its whole family segment rather than appending to it.

`--pool` needs no Metal device, so a segment can be recomputed anywhere.
Feeding it one device's log reproduces the rows the sweep printed on that machine, with the family number in place of the SKU token: both paths run the same emit code over the same measurements, and the only thing the round trip loses is the 0.1 us the log rounds each candidate time to.

## Checking what the table costs

`--evaluate` replays a table over the measured points and scores it against what per-device tables could have achieved:

```bash
./build/bin/ggml-metal-tuning fa-vec \
    --evaluate ggml/src/ggml-metal/ggml-metal-tuning.cpp \
    tools/tuning/data/*.log
```

The table can be the backend source itself or any `--pool` output, and `--family`, `--dtype` and `--dk` narrow the scored cells as they do for `--pool`.

```
rows     = 1033
points   = 28018
geo      = 1.3852
oracle   = 1.4057
geoRatio = 98.5%
harm     = 0
worst    = 1.000
```

`geo` is the geometric-mean speedup the table achieves over the baseline config across every measured point.
`oracle` is the same measure for a per-device table, built by feeding the same criteria one device at a time, which is the most a table keyed any finer than this one could deliver.
`geoRatio` is their ratio, so it reads as the share of per-device tuning the family-keyed table keeps.
`harm` counts cells the table made more than 2% slower than baseline, and `worst` is the lowest single ratio.
Scored against the logs the table was pooled from, both are fixed: the no-harm rule refuses any config that loses at a point it covers, so a `harm` above 0 or a `worst` below 1.000 is a defect to find rather than headroom to chase.
That is an identity on those logs, not a promise about a device whose log is not among them.

The block above is the current table, measured over all 13 archived logs.
Rerun it after changing a segment and compare.

## Adding a device to the MMA row-cap table

Build `ggml-metal-tuning` as above, then run:

```bash
./build/bin/ggml-metal-tuning mma-rows > mma_rows.txt 2> mma_rows_sweep.log
```

For each src0 type, the tuner times the few-row MMA kernel against the default dispatch at 17, 24 and 32 src1 rows on four matrix shapes.
A type gets a row (cap 32 instead of the default 16) only if MMA is no slower at every sampled point and at least 5% faster in aggregate.
Each cell times both caps back to back in 5 shuffled rounds and decides on the median per-round ratio, so a clock change between rounds cancels out.
Before each cell the tuner waits, up to `--cool-max-wait` seconds, until a fixed reference cell runs at its best time again; a cell whose round ratios disagree is re-measured up to `--cool-max-retry` times, then dropped, and its type keeps the default.
`mma_rows.txt` holds nothing but rows keyed by the device token the runtime reported; paste them into `mma_rows_tuned_table`.
Post both files. Run on AC power with other apps closed: memory pressure and background load make cells disagree, and the tuner then emits fewer rows.
On a fanless machine, `--cool-max-wait 300` gives the GPU more time to recover between cells; tuning a few types at a time with `--dtype` also helps.

Then validate the numerics:

```bash
./build/bin/test-backend-ops test -o MUL_MAT -b MTL0
./build/bin/test-backend-ops test -o MUL_MAT_ADD -b MTL0
```

## Thermal throttling

Long sweeps heat the GPU, and a throttled measurement is indistinguishable from a slow kernel.
The tuner re-measures a fixed baseline config every four candidates as an anchor.
When the anchor drifts more than `--cool-drift` (10% by default) from the coolest anchor seen in that cell, the tuner:

1. discards every candidate measured since the last clean anchor,
2. sleeps with exponential backoff until the anchor comes back within `--cool-eps` (3%),
3. re-measures the discarded candidates.

If it cannot cool down within `--cool-max-wait` seconds, or a cell needs more than `--cool-max-retry` rounds, that cell is dropped from the table and reported on stderr.

`--no-cooldown` only warns on drift and keeps the measurement.
Use it to reproduce a sweep taken without cooling.
