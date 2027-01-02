# ggml-metal-tuning

Offline kernel tuner for the Metal backend.
It sweeps a kernel's config grid on the machine it runs on and prints pasteable table rows for `ggml/src/ggml-metal/ggml-metal-tuning.cpp`.

This is not a test: it never reports pass/fail on performance.
A non-zero exit code means bad arguments or a wrong environment (no Metal device, missing proc bridges), never a perf result.

| tuner | tunes | table |
|---|---|---|
| `fa-vec` | flash-attn vec `(Q, NE)` per `(dtype, head size, KV depth, batch width)` | `fa_vec_tuned_table` |

## Adding a device to the FA-vec table

Before building, look up your GPU in the `k_metal_devices` table in [ggml-metal-device.m](../../ggml/src/ggml-metal/ggml-metal-device.m).
Use the name Metal reports without the `Apple ` prefix. For example, `Apple A19 Pro GPU` becomes `A19 Pro GPU`.
If your GPU is missing, add it to the table and to `enum ggml_metal_device_id` in [ggml-metal-device.h](../../ggml/src/ggml-metal/ggml-metal-device.h).
Unregistered devices all report `GGML_METAL_DEVICE_GENERIC`, so `--pool` cannot tell them apart.

For iOS, see [Running FA-vec on an iPhone](#running-fa-vec-on-an-iphone). On macOS, build on the target machine.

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

## Running FA-vec on an iPhone

[Check that your GPU is registered](#adding-a-device-to-the-fa-vec-table) before building the app. A full sweep can take hours.

On a Mac with Xcode, run the following commands from the repository root.
Replace `yourname` with your GitHub username to give the app a unique bundle ID for Xcode signing.

```bash
BUNDLE_ID=io.github.yourname.metal-tuning
cmake -S . -B build-ios -G Xcode -DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_SYSROOT=iphoneos \
    -DCMAKE_OSX_ARCHITECTURES=arm64 -DCMAKE_OSX_DEPLOYMENT_TARGET=16.4 \
    -DCMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY -DBUILD_SHARED_LIBS=OFF \
    -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DGGML_NATIVE=OFF -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF \
    -DLLAMA_BUILD_APP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_CONNECT=OFF \
    -DGGML_METAL_TUNING_BUNDLE_ID="$BUNDLE_ID"
open build-ios/llama.cpp.xcodeproj
```

In Xcode, select the `ggml-metal-tuning` target and choose your team under Signing & Capabilities.
Select the `ggml-metal-tuning` scheme and a physical iPhone. Set the scheme's Run configuration to Release.
Both examples below sweep the full grid. To [run a single shard](#run-a-single-shard), use the same `--dtype` and `--dk` filters as on macOS.
Keep the app in the foreground until it finishes.

### Run from Xcode

In Product > Scheme > Edit Scheme > Run > Arguments, add `fa-vec` as the only launch argument and run the app.
In Files > On My iPhone > ggml-metal-tuning, open the folder named on screen.

The app passes launch arguments to the same parser as the Mac tool.
For a quick launch check without a sweep, use `--help` alone. The tuner list should appear in `rows.txt`.
To check error handling, pass `-Dk 32 fa-vec --help` as four arguments. Expect a nonzero `exit` in `result.json` and an error about `-Dk` in `sweep.log`.

### Run with `devicectl`

Run the app once from Xcode without launch arguments to install it. It stays idle until you stop it.
Use the same `BUNDLE_ID` as above and a new UUID per launch.
Setting `GGML_TUNING_RUN` names the result folder and makes the app exit when the run finishes, so `--console` returns.

```bash
xcrun devicectl list devices
DEVICE=your-device-identifier
RUN=$(uuidgen)
xcrun devicectl device process launch --console --device "$DEVICE" \
    --environment-variables "{\"GGML_TUNING_RUN\":\"$RUN\"}" "$BUNDLE_ID" -- fa-vec
```

Copy the results back to the Mac and check the run ID, status and file sizes.
If a copy fails, repeat this block with the same `RUN` without relaunching the app.

```bash
(
    set -e
    out=$(mktemp -d "./$RUN.XXXXXX")
    echo "$out"
    for file in result.json sweep.log rows.txt; do
        xcrun devicectl device copy from --device "$DEVICE" --domain-type appDataContainer \
            --domain-identifier "$BUNDLE_ID" --source "Documents/$RUN/$file" --destination "$out/$file"
    done
    plutil -p "$out/result.json"
    check_tuning_field() {
        local key=$1 kind=$2 expected=$3 actual
        if ! actual=$(plutil -extract "$key" raw -expect "$kind" "$out/result.json") || [ "$actual" != "$expected" ]; then
            echo "Unexpected or missing $key in result.json (expected $expected)" >&2
            exit 1
        fi
    }
    check_tuning_field run string "$RUN"
    check_tuning_field exit integer 0
    check_tuning_field interrupted bool false
    check_tuning_field 'sizes.sweep\.log' integer "$(stat -f %z "$out/sweep.log")"
    check_tuning_field 'sizes.rows\.txt' integer "$(stat -f %z "$out/rows.txt")"
    grep -Ec '^# (dtype=|DROP )' "$out/sweep.log"
)
```

### Run a single shard

For example, the `f16` shard with `dk=32` covers 36 cells.

- In Xcode, enter `fa-vec`, `--dtype`, `f16`, `--dk` and `32` as five separate launch arguments.
- With `devicectl`, replace `-- fa-vec` at the end of the launch command with `-- fa-vec --dtype f16 --dk 32`.

### Check the results

Each run writes `sweep.log` (stderr, including Metal initialization), `rows.txt` (stdout) and `result.json` (arguments, OS, commit, elapsed seconds, file sizes and status).
Check `result.json` even if `devicectl --console` returns zero. A short run can fail before the console reports its exit status.
Discard a run if `exit` is nonzero or `interrupted` is true. Losing the foreground invalidates a run even if the tuner finishes.
For Xcode runs, compare both file sizes with `sizes` in `result.json`.
For either method, verify the launch arguments in `result.json` and the GPU name, family and device token in `sweep.log`.
For the full grid, expect 2160 measurement and `DROP` lines in total. Only the measurement lines contain usable timings.
If you split the sweep, check the combined count across all shards. A filter that matches no cells can still return exit code 0.
Use the Mac build for `--pool` and `--evaluate`.
