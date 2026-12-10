# Elbrus (e2k) launch scripts

Tested on Elbrus E16C (8 cores, ALT Linux 11) with the optimized lcc build
(x86 SIMD path + `GGML_OPENMP=OFF`, see `docs/backend/ELBRUS.md`).

Install on the target machine:

```sh
cp scripts/elbrus/llama-run.sh       ~/bin/llama-run
cp scripts/elbrus/llama-stop.sh      ~/bin/llama-stop
cp scripts/elbrus/llama-chat.py      ~/bin/llama-chat
cp scripts/elbrus/llama-bench-run.sh ~/bin/llama-bench-run
cp scripts/elbrus/e2top.py           ~/bin/e2top
chmod +x ~/bin/llama-run ~/bin/llama-stop ~/bin/llama-chat ~/bin/llama-bench-run ~/bin/e2top
```

## llama-run - start the server (detached, optimal flags)

```sh
llama-run                # Qwen4-35B-A3B UD-IQ2_XXS (default): tg ~3.8, pp ~13.9 t/s
llama-run 35bq4          # same model in Q4_K_M shards (slower: tg 3.2, pp 5.1)
llama-run 30b            # Qwen3-30B-A3B MoE (~6.9 t/s) - GGUF removed from the box (disk)
llama-run 27b chat       # dense 27B (adds -nr) - GGUF removed from the box (disk)
CTX=16384 llama-run 35b chat 9090
```

Waits for `/health` == ok, writes pid to `~/.llama-server-<port>.pid`
and log to `~/.llama-server-<port>.log`. Server binds 127.0.0.1 only;
reach it over a tunnel: `ssh -p22014 -L 8080:localhost:8080 user@host`.
Chat mode sets `--reasoning off` except Qwen4, which defaults to `auto`
(its thinking channel is streamed by llama-chat; force with REASONING=off).

## llama-stop

```sh
llama-stop        # port 8080
llama-stop 9090
```

## llama-chat - talk to the server (stdlib python3 only)

```sh
llama-chat "What is 17 times 23?"          # one-shot
llama-chat                                      # interactive REPL with history
llama-chat --no-think "quick answer please"     # skip the reasoning phase
```

Streams the answer live: reasoning ("thinking") is shown dim while generated,
then the answer, with a live token counter and per-call timing summary
(prompt/eval t/s, cache hit). Russian input works under the C/POSIX locale:
the REPL reads raw bytes and auto-detects utf-8/cp1251/koi8-r per line
(force with `--enc koi8-r`).

## e2top - htop-like monitor with GPU (works on e2k, x86, arm)

```sh
e2top              # interactive: q quit, up/down, c/m sort by cpu/mem
e2top -b -n 3 -d 2 # batch mode: 3 snapshots, 2 s apart (pipe-friendly)
```

Stdlib only, no curses (raw ANSI + termios), pure ASCII output so it renders
under the POSIX locale. Shows per-core CPU + MHz, mem/swap/cache, thermal
sensors, GPU (PCI class scan + amdgpu sysfs busy/vram/temp, nvidia-smi
fallback), per-disk r/w + util, per-net ifaces, process table.

## llama-bench-run - reproduce the published numbers

```sh
llama-bench-run 30b     # tg64, pp512, pp2048 (refuses to run if a server is up)
```
