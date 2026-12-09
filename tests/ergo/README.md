# ergo: load and generate test

The published Ergo checkpoints are 1.3 T parameters (the smallest public quant,
`antirez/ergo-gguf` `Ergo-IQ2_XXS-Q2_K.gguf`, is 368 GB), so correctness of the
port is checked on a shrunken checkpoint that keeps the **real tensor names**,
the real metadata keys and the real 262 144 token sentencepiece. The graph runs
the same code path as the full model; only the dimensions are small.

Manual, not part of CI, because the fixture is built from the network:

```bash
# 1. once: fetch the real tensor index + tokenizer and write the tiny checkpoint
python3 tests/ergo/make_fixture.py            # -> /tmp/ergo-fixture/tiny

# 2. once: convert it with this tree
PYTHONPATH=gguf-py python3 convert_hf_to_gguf.py /tmp/ergo-fixture/tiny \
    --outfile /tmp/ergo-fixture/tiny.gguf --outtype f32

# 3. every build: load it and generate
tests/ergo/load-test.sh build/bin/llama-cli /tmp/ergo-fixture/tiny.gguf
```

`load-test.sh` passes when the arquitecture loads (`general.architecture = ergo`,
the iswa pattern and the expert counts are read back), the process exits 0 and
tokens are generated.

The fixture carries no `tokenizer.chat_template`: Ergo's template uses a
`dict(x, **{k: v})` kwargs splat, which `common/jinja` in this tree cannot parse
(see the issue references in the pull request). Templates are engine-level, not
arquitecture-level, so the fixture drops the field rather than papering over it.
