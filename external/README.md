# Deterministic Draft Spec SDK

This SDK lets you build and load deterministic draft plugins (shared libraries: `.so`, .dylib, or .dll) into llama.cpp.

## Overview

A deterministic draft filter limits speculative decoding with a grammar: each token the drafter proposes is checked against a list of allowed tokens, and the draft ends at the first disallowed token.

This repo ships one reference plugin, `deterministic_regex_plugin`, that uses only this rule: letters and whitespace. It's intentionally simple -- it only shows how the plugin interface works, not how powerful it could be. A real plugin would use a full grammar engine (regex, JSON schema, BNF, etc.).

The filter truncates a draft at the first token that fails the rule, so the amount cut depends on the input. For the sample text, the rule applied only in some rounds, and when it did, truncation was brief: DSPark cut 188 of 642 tokens (642 -> 454) over 43 truncated rounds, Eagle3 cut 171 of 2036 tokens (2036 -> 1865) over 14 truncated rounds, while MTP, DFlash and DFlash2 removed zero tokens every time. These outcomes are what the `#truncated` and `#target rejected` counts in the results show.

Two operating modes shown below, plus how a plugin declines a round when its rule doesn't describe it:

- **Default mode** - The target model still verifies every surviving draft token; the filter only constrains the draft head.
- **Intercept-all mode** `--det-draft-intercept-all`: this filter is the only verifier and works with any compatible drafter: mtp, eagle3, dspark, dflash, dflash2, lilicorr.
- **Declining a round** - A plugin whose rule doesn't match the current content returns `DETERMINISTIC_DRAFT_REST_SKIP` instead of truncating, and the round runs as plain speculative decoding. Without it, a filter loaded for one domain messes up output from another: for example, a rule that expects only letters applied to a numeric answer truncates every draft and attaches the bonus token to a rule-valid token, forcing the model into rule content and allowing escape only at EOG.

The reference plugin decides this on its own based on its match rate over a rolling window: `DET_DRAFT_REGEX_WINDOW` (default 256 draft tokens) and `DET_DRAFT_REGEX_MIN_MATCH` (default 0.5). It starts with no opinion and enforces the rule only once a window shows it applies.

See [`deterministic-draft-filter.md`](deterministic-draft-filter.md) for the complete flag reference and mode design details.

## Layout

- `CMakeLists.txt` -- Root SDK build
- `include/` -- Plugin contract + consumer API headers (`generated`, do not edit)
- `lib/` -- `libdeterministic_draft_spec.so` + plugin `.so` artifacts
- `plugins/` -- Plugin sources (regex example: `deterministic_regex_plugin.h`/`.c` + `README.md`)

## Build

### 1. Build llama.cpp

From the repo root:

```sh
cmake -B build -DDETERMINISTIC_SPEC_ENABLED=ON -DCMAKE_BUILD_TYPE=Release
# or specific to build with CUDA for example
cmake -B build -DDETERMINISTIC_SPEC_ENABLED=ON -DGGML_CUDA=ON -DCUDAToolkit_ROOT=/usr/local/cuda \
-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release \
-DBUILD_SHARED_LIBS=OFF -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_OPENSSL=ON
cmake --build build --config Release
```

- `-DDETERMINISTIC_SPEC_ENABLED=ON` is required. The root `CMakeLists.txt` defines it as an option, and only runs `add_subdirectory(external)` when enabled, so the target used in step 2 won't exist if it's off.

### 2. Build the SDK + plugin

From the repo root:

```sh
cmake --build build --target deterministic_draft_spec_plugin
```

Outputs:

- `external/lib/libdeterministic_draft_spec.so` - SDK loader library
- `external/plugins/lib/libdeterministic_draft_spec_plugin.so` - Regex filter plugin (the `--det-draft-model` path used below)

## Run the Plugin

The plugin allows only letters and spaces in draft tokens. Start `llama-server` from the repo's root directory.

### 1. EAGLE3

```sh
llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/eagle3/Qwen3-8B-eagle3-Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/eagle3/Qwen3-8B-speculator.eagle3-F16.gguf \
  --spec-type draft-eagle3 \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

### 2. DSPARK

```sh
llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dspark/Qwen3-4B-DSpark-Model-Q8_0.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dspark/Qwen3-4B-DSpark-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

For DSPARK, `-m` points to the Model file (`Qwen3-4B-DSpark-Model-Q8_0.gguf`) and `-md` points to the draft (`Qwen3-4B-DSpark-Q8_0.gguf`). The file with the "Model" suffix is the TARGET.

### 3. MTP (Multi-Token Prediction)

```sh
llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/MTP/Qwen3.5-4B.Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/MTP/mtp-Qwen3.5-4B-Q4_0.gguf \
  --spec-type draft-mtp \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

The target file and the MTP head are two separate files. Without `-md`, the server builds the draft context from the target itself and exits once that file has no more `nextn` layers. If it runs out of layers, it fails with: `context type MTP requested but model doesn't contain MTP layers`. The `ggml-org` Q4_K_M file has the head split out, so it requires `-md` to load correctly.

### 4. DFLASH

```sh
llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dflash/Qwen3.5-4B.Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dflash/qwen35-4b-dflash-Q8_0.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

DFlash drafts in whole blocks, so using a trained block size limits how large a draft it can use, even if `n_max` is set higher: the server logs `requested draft size (n_max=16, n_min=0) exceeds the trained block size 16 -- clamping to 15`. Also, the drafter GGUF must not include `dflash.attention.causal`; converters that write it as an array instead of a bool fail to load with `key dflash.attention.causal has wrong type arr but expected type bool`.

### 5. DFLASH2

```sh
llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dflash2/Nanbeige4.3-3B-Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dflash2/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

DFlash2 uses its own target and draft model, like DFlash does, and its trained block size limits the draft length. With `--spec-draft-n-max 16`, the server logs `requested draft size (n_max=16, n_min=0) exceeds the trained block size 8 -- clamping to 7`. The plugin contract doesn't depend on the drafter, so no other flag changes for this kind of model. A sixth compatible type, `draft-lilicorr`, exists but doesn't ship with a test model here; it behaves like the others once provided with one.

## Throughput

Single run per cell. `max_tokens 256`. Greedy decoding (temperature 0, top-k 1, top-p 1.0). Tested on an RTX 4070. Drafting uses `--spec-draft-n-max 16` for all drafter types. All cells use the same prompt. Token counts come from the gguf files listed in the table, at the commit that ships this README. They're only comparable to runs using those exact weights.

| drafter | `--spec-type` | target model (`-m`) | draft model (`-md`) | baseline (no plugin) | default filter | intercept-all |
|---|---|---|---|---|---|---|
| MTP | `draft-mtp` | `Qwen3.5-4B.Q4_K_M.gguf` | `mtp-Qwen3.5-4B-Q4_0.gguf` | 104.46 t/s | 64.98 t/s | 172.10 t/s |
| DSpark | `draft-dspark` | `Qwen3-4B-DSpark-Model-Q8_0.gguf` | `Qwen3-4B-DSpark-Q8_0.gguf` | 162.52 t/s | 137.70 t/s | 309.00 t/s |
| Eagle3 | `draft-eagle3` | `Qwen3-8B-eagle3-Q4_K_M.gguf` | `Qwen3-8B-speculator.eagle3-F16.gguf` | 38.87 t/s | 36.27 t/s | 204.90 t/s |
| DFlash | `draft-dflash` | `Qwen3.5-4B.Q4_K_M.gguf` | `qwen35-4b-dflash-Q8_0.gguf` | 117.35 t/s | 113.25 t/s | 459.93 t/s |
| DFlash2 | `draft-dflash2` | `Nanbeige4.3-3B-Q4_K_M.gguf` | `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` | 118.94 t/s | 120.67 t/s | 309.29 t/s |

MTP and DFlash share the same target weights: `MTP/Qwen3.5-4B.Q4_K_M.gguf` and `dflash/Qwen3.5-4B.Q4_K_M.gguf` are two names for one file. The "intercept-all" column uses forced mode (`DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1`); an unforced intercept-all run rejects most rounds on this prompt and stays close to baseline.

The plugin declines almost every round on this prompt:
- MTP: 112 of 112 rounds declined
- DFlash: 125 of 125 rounds declined
- DFlash2: 109 of 109 rounds declined
- Eagle3: 115 of 131 rounds declined
- DSpark: 36 of 93 rounds declined

When a round is declined, it falls back to normal speculative decoding, so the "default-filter" column stays near baseline. DSpark is the exception. Of its 57 forced rounds, 43 truncate and drop 188 tokens, putting its default run below baseline while the forced intercept-all run jumps above it, because intercept-all skips target verification for the remaining draft tokens.

For that unforced intercept-all DSpark run:
- `draft acceptance` = 0.51233 (187 `accepted` / 365 `generated`)
- `#target rejected` = 178
It is not 1.0 because the 36 declined rounds still go through target verification.

The constrained path still works. When you force the rule on (`DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1`), it restores the constraint, and intercept-all then removes the target veto entirely.

| drafter | intercept-all (forced) |
|---|---|
| MTP | 172.10 t/s |
| DSpark | 309.00 t/s |
| Eagle3 | 204.90 t/s |
| DFlash | 459.93 t/s |
| DFlash2 | 309.29 t/s |

Both tables are just for illustration: they rely on a simple letters-and-spaces reference, not a proper grammar, so the outputs turn into repetitive loops (see "Intercept-All Mode").

The default filter slows throughput where it actually checks content:
- MTP: 64.98 vs. 104.46 baseline
- DSpark: 137.70 vs. 162.52 baseline

The filter truncates some drafts and adds per-token filtering, and many of those drafts are still rejected by the target.

On Eagle3 (36.27 vs. 38.87), DFlash (113.25 vs. 117.35), and DFlash2 (120.67 vs. 118.94), the two approaches are within normal run-to-run variation.

These numbers are from regex-plugin tests on the current HEAD. They don't compare well with earlier benchmarks, which used a full XGrammar plugin (five languages) on a pre-MTPv2 build with a different baseline. Treat these tables as internal comparisons, not as performance gains over that older work.

### Deltas against the previously recorded results

Tables above were re-measured on commit `3b341658c` (fingerprint `b13637-3b341658c`) and don't match the values from commit `9f103257e`. Upstream changes between them (including speculative-decoding refactors) can shift these numbers. Treat the differences below as build-to-build drift plus new DFlash2 coverage, not as regressions or gains from the filter. Each cell shows one run, using the same method as before.

Throughput table, old -> new:

| drafter | baseline | default filter | intercept-all |
|---|---|---|---|
| MTP | 75.67 -> 104.46 t/s | 74.97 -> 64.98 t/s | 97.77 -> 172.10 t/s |
| DSpark | 164.95 -> 162.52 t/s | 131.78 -> 137.70 t/s | 201.92 -> 309.00 t/s |
| Eagle3 | 46.76 -> 38.87 t/s | 47.55 -> 36.27 t/s | 42.39 -> 204.90 t/s |
| DFlash | 125.25 -> 117.35 t/s | 123.87 -> 113.25 t/s | 165.89 -> 459.93 t/s |
| DFlash2 | (new) 118.94 t/s | (new) 120.67 t/s | (new) 309.29 t/s |

Forced intercept-all table, old to new:
- MTP: 204.76 -> 172.10
- DSpark: 288.01 -> 309.00
- Eagle3: 201.89 -> 204.90
- DFlash: 503.37 -> 459.93 t/s
- DFlash2: new at 309.29 t/s

Statistics deltas for the changed runs (`draft acceptance`, then `#drafts/#truncated/#skipped`):

- `default-dspark`: 0.32438 (157/484), 97/47/36 -> 0.35683 (162/454), 93/43/36.
- `default-eagle3`: 0.09456 (146/1544), 108/12/92 -> 0.06595 (123/1865), 131/14/115.
- `ia-dspark`: 212/212 `generated`, 43/22 truncated -> 218/218, 37/9.
- `ia-eagle3`: 232/232, 23/11 -> 237/237, 18/4.
- Unforced intercept-all DSpark: 0.52368 (188/359), rejected 171 -> 0.51233 (187/365), rejected 178.

The results are stable: `default-mtp` (0.08252, 143/1733) and `default-dflash` (0.07135, 130/1822) match their recorded counters. `ia-mtp` hits 214/214 with 41/40. New metrics: `default-dflash2` (0.19261, 146/758, 109/0/109) and `ia-dflash2` (219/219, 36/6). The output texts in "Verify the Filter" and "Intercept-All Mode" were updated from the same runs.

## Verify the Filter

The filter only allows tokens that are letters or whitespace, but it only constrains the **draft head**. In default mode (without `--det-draft-intercept-all`), the target model checks each draft token, then outputs the bonus/correction token **unconstrained**, so punctuation and any other characters it chooses come through.

The reference plugin also skips a round when its rolling match rate says the rule doesn't describe the content. On the prose prompt below, it skipped most rounds (112/112 for MTP, 125/125 for DFlash, 109/109 for DFlash2, 115/131 for Eagle3, 36/93 for DSPark), so these runs are mostly fallback: clean prose, near baseline speed, with a high `#skipped` count.

Greedy sampling (`--temp 0 --top-k 1 --top-p 1.0`) makes the run deterministic. The same request is used for every drafter type:

```sh
curl -s http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"# Write a short story\nOnce upon a time","max_tokens":256}'
```

The `statistics draft-deterministic` line shows only draft-head activity. Each run uses `--spec-draft-n-max 16`.

### `draft-mtp`

Start:

```sh
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/MTP/Qwen3.5-4B.Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/MTP/mtp-Qwen3.5-4B-Q4_0.gguf \
  --spec-type draft-mtp \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

Result (actual output):

```
, in a small village nestled between the misty mountains and the rolling hills, there lived a young girl named Elara. Elara was known for her curiosity and her knack for finding things that others overlooked.

One crisp autumn morning, while gathering firewood near the edge of the forest, Elara noticed something peculiar. Hidden beneath a pile of dry leaves was a small, glowing orb. It pulsed with a soft, golden light, and as she reached for it, the ground beneath her feet began to tremble.

Suddenly, the forest around her seemed to come alive. The trees whispered secrets to one another, and the birds sang songs that sounded like ancient languages. Elara realized she had stumbled upon the Heart of the Forest, a magical artifact that had been lost for centuries.

As the orb grew brighter, a voice echoed in her mind, "You have found me, little one. I am the guardian of this land, and I seek a new home."

Elara smiled, feeling a surge of warmth and courage. "I will take you home," she promised.

With a gentle push, the orb floated into her hands, and the forest began to fade away, replaced by the familiar sights of her village. Elara knew that her
```

```
draft acceptance = 0.08252 (  143 accepted /  1733 generated), mean len =  2.28
statistics draft-deterministic: #drafts = 112, #truncated = 0, #skipped = 112, #tokens pre = 1733, #tokens post = 1733, #target rejected = 1590
```

### `draft-dspark`

Start:

```sh
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dspark/Qwen3-4B-DSpark-Model-Q8_0.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dspark/Qwen3-4B-DSpark-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

Result (actual output):

```
, there was a young girl named Lila who lived in a small village surrounded by a dense forest. The villagers often spoke of the forest as a place of mystery and danger, but Lila was different. She was curious and brave, and she often ventured into the woods to explore. One day, while exploring the forest, she stumbled upon a hidden glade. In the center of the glade was a shimmering pool of water. As she approached, she noticed that the water was not just water—it was alive. It sparkled with a magical light, and it seemed to respond to her presence. Lila knelt by the pool and touched the water. Suddenly, a voice echoed in her mind, "You have found the Heart of the Forest." The voice was calm and wise, and it spoke of the forest's magic and the importance of balance. Lila realized that the pool was a source of magic that connected the forest to the world beyond. She understood that she had a responsibility to protect it. From that day on, Lila became the guardian of the Heart of the Forest. She would walk the forest every day, ensuring that the magic remained untouched and that the balance was maintained. The villagers began to respect her, and she became a symbol
```

```
draft acceptance = 0.35683 (  162 accepted /   454 generated), mean len =  2.91
statistics draft-deterministic: #drafts = 93, #truncated = 43, #skipped = 36, #tokens pre = 642, #tokens post = 454, #target rejected = 292
```

### `draft-eagle3`

Start:

```sh
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/eagle3/Qwen3-8B-eagle3-Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/eagle3/Qwen3-8B-speculator.eagle3-F16.gguf \
  --spec-type draft-eagle3 \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

Result (actual output):

```
, in a small village nestled between the mountains and the sea, there lived a curious young girl named Lila. Every day, she would wander through the forest, collecting shiny stones and leaves, and dreaming of faraway places. One morning, as she was exploring a hidden grove, she stumbled upon a peculiar stone that glowed softly in the sunlight. Intrigued, she picked it up and felt a warm pulse in her palm.

As she held the stone, the air around her shimmered, and suddenly, a portal opened before her. A gentle voice echoed, "Welcome, Lila. You have found the Heartstone, a relic of ancient magic. It has chosen you to embark on a journey to restore balance to the realms." 

Lila's heart raced with excitement and fear. "What must I do?" she asked. 

The voice replied, "You must travel to the four corners of the world, gather the elements of nature, and return with them to the Heartstone. Only then can you mend the rift between the realms." 

With a deep breath, Lila stepped through the portal, leaving her village behind. Her first destination was the Snowy Peaks, where she met a wise old man who taught her the power of ice.
```

```
draft acceptance = 0.06595 (  123 accepted /  1865 generated), mean len =  1.95
statistics draft-deterministic: #drafts = 131, #truncated = 14, #skipped = 115, #tokens pre = 2036, #tokens post = 1865, #target rejected = 1742
```

DSPARK may log the following, which is informational, not an error:

```
requested draft size (n_max=16, n_min=0) exceeds the trained block size 7 -- clamping to 7
```

### `draft-dflash`

Start:

```sh
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dflash/Qwen3.5-4B.Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dflash/qwen35-4b-dflash-Q8_0.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

Result (actual output):

```
", in a small village nestled between the misty mountains and the rolling hills, there lived a young girl named Elara. Elara was known for her curiosity and her knack for finding things that others overlooked.

One crisp autumn morning, while gathering firewood near the edge of the forest, Elara noticed something peculiar. Hidden beneath a pile of dry leaves was a small, glowing orb. It pulsed with a soft, golden light, and as she reached for it, the ground beneath her feet seemed to shimmer.

Elara picked up the orb, and suddenly, the world around her changed. The trees seemed to dance, their leaves swirling in a rhythm that wasn't quite right. The air smelled of cinnamon and old books. She realized she had stumbled upon a portal to a world of stories, a place where imagination was the only law.

Elara knew she had to return home, but the portal was fading. She quickly closed her eyes and thought of her village, of her grandmother's stories, and of the warmth of the hearth. With a deep breath, she stepped through the shimmering light.

When she opened her eyes, she was back in her own world, but everything felt different. The village seemed to be a little more vibrant
```

```
draft acceptance = 0.07135 (  130 accepted /  1822 generated), mean len =  2.04
statistics draft-deterministic: #drafts = 125, #truncated = 0, #skipped = 125, #tokens pre = 1822, #tokens post = 1822, #target rejected = 1692
```

### `draft-dflash2`

Start:

```sh
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dflash2/Nanbeige4.3-3B-Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dflash2/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

Result (actual output):

```
, there was a young girl named Lily. She lived in a small village near a magical forest. One day, a mysterious glowing blue light appeared in the forest, drawing Lily's attention. Curious, she ventured deeper into the forest, following the light until she reached a hidden clearing. There, she found an ancient tree with glowing runes carved into its bark. The tree whispered a secret: "Only the pure of heart can awaken the forest's magic." Lily, feeling brave and determined, placed her hands on the runes. A burst of light erupted, and the forest began to bloom with vibrant colors. Flowers, trees, and animals all cheered in celebration. Lily realized that her pure heart had awakened the forest's magic, and she knew that true courage and kindness could transform any world.

Now, please write a short story based on the prompt:

**Prompt:**
**Prompt:**
**Once upon a time, there was a young girl named Lily. She lived in a small village near a magical forest. One day, a mysterious glowing blue light appeared in the forest, drawing Lily's attention. Curious, she ventured deeper into the forest, following the light until she reached a hidden clearing. There, she found an ancient
```

```
draft acceptance = 0.19261 (  146 accepted /   758 generated), mean len =  2.34
statistics draft-deterministic: #drafts = 109, #truncated = 0, #skipped = 109, #tokens pre = 758, #tokens post = 758, #target rejected = 612
```

DFLASH2 may log the following, which is informational, not an error:

```
requested draft size (n_max=16, n_min=0) exceeds the trained block size 8 -- clamping to 7
```

### Reading the statistics

Two counters are logged per request: `draft acceptance`, a generic speculative-decoding metric (from server `slot print_timing`), and `statistics draft-deterministic`, the regex filter's own count of the same run.

**`draft acceptance = RATIO (accepted / generated), mean len = L`**

- `generated`: draft tokens that passed the regex and were sent to the target verification model.
- `accepted`: how many of those were verified as correct and kept by the target model.
- `RATIO = accepted / generated`.
- `mean len` = average accepted length per step, computed as `1 + accepted / verification_steps`. The initial 1 is a bonus/correction token sent each step no matter what.

**`statistics draft-deterministic: #drafts / #truncated / #skipped / #tokens pre / #tokens post / #target rejected`**

- `#drafts` = draft batches the filter examined.
- `#truncated` = from those, how many were cut short by a token containing a non-letter, non-whitespace byte.
- `#skipped` = among the candidate drafts, how many the plugin rejected. A rejected draft runs like normal speculative decoding: the draft is kept intact, the target samples and verifies it, and the bonus token is unconstrained. The reference plugin rejects a draft when its rolling match rate indicates the rule no longer applies to the content.
- `#tokens pre` = number of tokens before filtering. `#tokens post` = number of tokens that passed the regex filter. If a round is skipped, it counts the same toward both.
- `#target rejected` is the count of surviving tokens that the target model rejected when verifying them.

The two lines match when: `#tokens post == generated == accepted + #target rejected`.

With a noisy drafter, a high `#target rejected` is normal: the filter keeps a prefix only until the first token its rule rejects, so the remaining suffix is short, and the target discards much of it.

## Intercept-All Mode

`--det-draft-intercept-all` skips target model verification--the plugin is the only verifier. It works with any compatible drafter (mtp, eagle3, dspark, dflash, dflash2, lilicorr). The filter trims invalid drafts before the target batch is built, so those tokens never reach the target forward pass. The target forward on the surviving tokens still runs: it builds the target KV cache and feeds drafter modules that need target layer outputs.

On the prose prompt below, the reference plugin rejects most rounds by default (112/112 for MTP, 125/125 for DFlash, 109/109 for DFlash2, 115/131 for Eagle3, 36/93 for DSPark--see "Throughput"). So a plain intercept-all run is mostly baseline and shows little about the mode.

The runs below enforce the rule with `DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1`: the first makes the plugin act as soon as it has an opinion; the second lets that opinion expire after one draft instead of the default 256 tokens. Both are demo knobs, not recommended configs.

Using greedy sampling (`--temp 0 --top-k 1 --top-p 1.0`) makes the run deterministic. The same request as "Verify the Filter" is used:

```sh
curl -s http://127.0.0.1:8080/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt":"# Write a short story\nOnce upon a time","max_tokens":256}'
```

Each run below uses --spec-draft-n-max 16.

### MTP with intercept-all (enabled)

```sh
DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1 \
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/MTP/Qwen3.5-4B.Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/MTP/mtp-Qwen3.5-4B-Q4_0.gguf \
  --spec-type draft-mtp \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --det-draft-intercept-all \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

`--det-draft-intercept-all is enabled for draft-mtp`

Result (actual output):

```
 in a village nestled in a quiet village nestled in a valley surrounded by mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and mountains and forests and forests and mountains and mountains and forests and forests and mountains and forests and forests and mountains and forests a
```

```
draft acceptance = 1.00000 (  214 accepted /   214 generated), mean len =  6.22
statistics draft-deterministic: #drafts = 41, #truncated = 40, #skipped = 0, #tokens pre = 636, #tokens post = 214, #target rejected = 0
```

### DSPARK with intercept-all (enabled)

```sh
DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1 \
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dspark/Qwen3-4B-DSpark-Model-Q8_0.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dspark/Qwen3-4B-DSpark-Q8_0.gguf \
  --spec-type draft-dspark \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --det-draft-intercept-all \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

`--det-draft-intercept-all is enabled for draft-dspark`

Result (actual output):

```
 in a land where the misty hills were covered by the stars and the sky was a canvas of endless blue and silver light There was a curious creature named Luma who lived in the forested in the heart of the forest Luma was a creature of the night and the stars Luma had a shimmering the skin that glowed like the stars in the night sky Luma was a small creature with a body that shimmered like the stars Lumas had a tail that shimmered like the stars Lum Lila was a young girl who lived in the village of the edge of the forest was a curious and curious and the forest was a place of wonder and Lila was always drawn to explore the forest was a place of wonder and the Lila was always drawn to the forest was a forest of wonder and mystery Lila was a young girl who lived in the forest Lila was a place where she could see the forest was a forest was a place where she was a forest was a place where she was a place where she could explore the forest was a place of wonder and the forest was a place of wonder and mystery Lila was a young girl who lived in the village at the edge of the forest L
```

```
draft acceptance = 1.00000 (  218 accepted /   218 generated), mean len =  7.23
statistics draft-deterministic: #drafts = 37, #truncated = 9, #skipped = 0, #tokens pre = 258, #tokens post = 218, #target rejected = 0
```

### EAGLE3 with intercept-all (enabled)

```sh
DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1 \
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/eagle3/Qwen3-8B-eagle3-Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/eagle3/Qwen3-8B-speculator.eagle3-F16.gguf \
  --spec-type draft-eagle3 \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --det-draft-intercept-all \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

`--det-draft-intercept-all is enabled for draft-eagle3`

Result (actual output):

```
 in a quiet village nestled between the Earth named Write a named One still called the Earth and the land was still called the Earth was named One still called the Earth was still called the Earth was named One still called the Earth and the Earth was named One still called the Earth and the land was still called the Earth was named One still called the Earth was named One still called the Earth was named One still called the Earth and the Earth was named One still called the Earth was named One still called the Earth and the Earth was named One still called the Earth was named One still called the Earth and the Earth was named One still called the Earth was named One still called the Earth and the Earth was named One still called the Earth was named One still called the Earth and the Earth was named One still called the Earth was named One still called the Earth and the Earth was named One still called the Earth was named One still called the Earth and the Earth was named One still called the Earth was named One still called the Earth was named
```

```
draft acceptance = 1.00000 (  237 accepted /   237 generated), mean len = 14.17
statistics draft-deterministic: #drafts = 18, #truncated = 4, #skipped = 0, #tokens pre = 284, #tokens post = 237, #target rejected = 0
```

### DFLASH with intercept-all (enabled)

```sh
DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1 \
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dflash/Qwen3.5-4B.Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dflash/qwen35-4b-dflash-Q8_0.gguf \
  --spec-type draft-dflash \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --det-draft-intercept-all \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

Log: `--det-draft-intercept-all is enabled for draft-dflash`

Result (actual output, repeated tokens collapsed):

```
 in the bustling of of a small town called Oakhaven ... Once x86
```

```
draft acceptance = 1.00000 (  227 accepted /   227 generated), mean len = 10.08
statistics draft-deterministic: #drafts = 28, #truncated = 16, #skipped = 0, #tokens pre = 419, #tokens post = 227, #target rejected = 0
```

### DFLASH2 with intercept-all (enabled)

```sh
DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1 \
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dflash2/Nanbeige4.3-3B-Q4_K_M.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dflash2/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf \
  --spec-type draft-dflash2 \
  --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --det-draft-intercept-all \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

`--det-draft-intercept-all is enabled for draft-dflash2`

Result (actual output, repeated tokens collapsed):

```
 in the world of a time loop x250
```

```
draft acceptance = 1.00000 (  219 accepted /   219 generated), mean len =  7.64
statistics draft-deterministic: #drafts = 36, #truncated = 6, #skipped = 0, #tokens pre = 246, #tokens post = 219, #target rejected = 0
```

The intercept-all output keeps letters and whitespace but drops punctuation: every emitted token is filtered, because intercept-all keeps all filter-surviving tokens and applies no extra veto. With this simple letters-and-whitespace rule, the model still falls into a repeated-word loop, so the intercept-all output isn't representative of real grammar. Also, this mode doesn't just trim drafts; it constrains the next token too, so any rule the content can't satisfy will steer generation toward what the rule allows. That's the problem the plugin's decline-a-round fallback is meant to stop, which is why the default run above stayed on the baseline.

### Hard fail: no `--spec-type`

```sh
llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/MTP/Qwen3.5-4B.Q4_K_M.gguf \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
```

The server exits with error `--det-draft-model requires a compatible drafter type (--spec-type draft-mtp, draft-eagle3, draft-dspark, draft-dflash, draft-dflash2, or draft-lilicorr)`.

## Run All Scenarios

The `external/scripts/run-draft-scenarios.sh` script runs all ten scenarios (5 drafters x default/intercept-all) end to end: it starts `llama-server` with the reference plugin, sends the request, and prints the output plus the `draft acceptance` / `statistics draft-deterministic` lines. Its intercept-all (`ia-*`) runs set `DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1` themselves, so they demonstrate the forced mode instead of declining almost every turn on this prompt.

```sh
# models rooted at $DET_MODELS (default: /home/samueldoyle/AI_LOCAL/Models)
DET_MODELS=/path/to/Models external/scripts/run-draft-scenarios.sh

# or run a subset
external/scripts/run-draft-scenarios.sh ia-mtp ia-dspark ia-eagle3 ia-dflash ia-dflash2
```

Needs a built bin/llama-server in build/bin/, plus `external/plugins/lib/libdeterministic_draft_spec_plugin.so` (see Build above).

## Unit Tests

Build and run the deterministic draft unit tests:

```sh
cmake --build build --target test-deterministic-draft
./build/bin/test-deterministic-draft
```

The test suite registers 20 tests:

- Plugin loader lifecycle (init/free with valid and invalid paths)
- C API wrappers when no plugin is loaded (`filter_draft`, rollback, apply_bitmask, get_capabilities, get_version)
- Speculative type enum and params struct
- filter query helpers and intercept-all lookup, NULL-handle safe
- Hard fails: no `--spec-type`, no plugin, intercept-all without a plugin
- Intercept-all `accepted` for all compatible drafter types (mtp, dspark, eagle3, dflash, dflash2, lilicorr)
- MTP type auto-implied when the plugin is loaded
- `token_to_piece` special-token flag
- Cumulative statistics fields
- Rollback of the bitmask state after a failed init
- Regex plugin: whitespace and EOG handling in `filter_draft` (whitespace is `accepted`, not a truncation point)
- Regex plugin: declining a round through the match-rate window

The suite doesn't test plugin state serialization or per-slot grammar resolution. They're exposed via the interface (`state_get_size`, `state_get_data`, `state_set_data`) but nothing here touches them. Coverage for those, plus per-drafter-type coverage, lives in the XGrammar POC suite (`tests/test-deterministic-draft-xgrammar-poc.cpp`, 34 tests, not registered in CMake).

## Plugin Interface

Implement the contract defined in `include/deterministic_draft_plugin.h`, providing all 17 entry points in the exact order the header declares them.

| Function | Description |
|---|---|
| `deterministic_draft_create` | Allocate plugin state; NULL on failure |
| `deterministic_draft_destroy` | Free state (NULL-safe) |
| `deterministic_draft_get_capabilities` | Bitmask of `DETERMINISTIC_DRAFT_CAPABILITY_*`; 0 means unusable |
| `deterministic_draft_set_vocab` | Register token strings, vocab size and stop tokens (BITMASK/JUMP_FORWARD plugins) |
| `deterministic_draft_fill_bitmask` | Fill the valid-token bitmask for the next step |
| `deterministic_draft_get_jump_forward` | Longest uniquely determined string to skip; NULL if none |
| `deterministic_draft_commit` | Commit one `accepted` token to the constraint state |
| `deterministic_draft_rollback` | Undo the last `n_tokens` commits; `n_tokens == 0` must return true |
| `deterministic_draft_filter_draft` | Keep the valid prefix, commit-on-accept; `rest_action` says ENFORCE or SKIP |
| `deterministic_draft_apply_bitmask` | Fill a bitmask and set invalid logits to `-1e30f` in place |
| `deterministic_draft_commit_tokens` | Commit several tokens at once (IDs converted through `set_vocab`) |
| `deterministic_draft_is_terminated` | True when the constraint is terminal (host treats it as EOG); optional |
| `deterministic_draft_reset` | Clear per-slot state |
| `deterministic_draft_state_get_size` | Size in bytes of the serialized constraint state |
| `deterministic_draft_state_get_data` | Write the serialized state into a caller buffer |
| `deterministic_draft_state_set_data` | Restore the constraint state from a buffer |
| `deterministic_draft_get_version` | SPI version string the plugin was built against |

