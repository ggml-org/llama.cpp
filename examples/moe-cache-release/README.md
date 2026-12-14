# MoE cache release

`--moe-cache-mib` allocates a device buffer that keeps recently used experts of host-resident MoE layers. The buffer is sized when the context is created, so before this change the only way to give the memory back was to destroy the context, which also discards the KV of every slot.

`llama_moe_cache_release()` frees the buffer and `llama_moe_cache_restore()` allocates it again. Both return `false` when there was nothing to do (no cache configured, or already released or restored). The context keeps its weights, its KV and its configuration; the graph takes the host experts while the cache is released, so generation is slower but the sequence continues exactly where it was.

```sh
llama-moe-cache-release model.gguf --moe-cache-mib 2048
```

The MoE cache is used for small ubatches only, so this example decodes with `n_ubatch = 2` for the difference to show. The model's experts are kept in host memory (`llm_ffn_exps_cpu_override()`), which is the configuration the cache exists for: decoding reads them from the device cache while it is allocated and falls back to host memory while it is released. The cache needs a GPU backend, so run it with at least one layer offloaded.

`llama_moe_cache_get_state()` and `llama_moe_cache_size()` report the current state and the bytes the cache holds, so an external scheduler can confirm that the memory is actually back before loading another model.

A server can use the pair to lend its cache memory to another process: release it when a different model needs the device memory, restore it when that model is done.
