#!/bin/bash
set -o pipefail
cd /home/bcloud/.cache/wt-ergo || exit 1
exec systemd-run --user --scope --quiet -p MemoryMax=3G \
  taskset -c 0-3 nice -n 10 env PYTHONPATH=/home/bcloud/.cache/wt-ergo/gguf-py \
  /home/bcloud/hf-stage/conv-venv/bin/python convert_hf_to_gguf.py /tmp/ergo-fixture/tiny \
    --outfile /tmp/ergo-fixture/tiny.gguf --outtype f32
