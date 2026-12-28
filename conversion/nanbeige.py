from __future__ import annotations

from .base import ModelBase, gguf, logger
from .llama import LlamaModel


@ModelBase.register("NanbeigeForCausalLM")
@ModelBase.example("Nanbeige/Nanbeige4.2-3B")
class NanbeigeModel(LlamaModel):
    model_arch = gguf.MODEL_ARCH.NANBEIGE
    undo_permute = True

    def _set_vocab_llama_hf(self):
        # the token embeddings are padded to config.vocab_size, pad the token list to match
        vocab = gguf.LlamaHfVocab(self.dir_model)
        vocab_size = int(self.hparams.get("vocab_size", vocab.vocab_size))

        tokens: list[bytes] = []
        scores: list[float] = []
        toktypes: list[int] = []
        for text, score, toktype in vocab.all_tokens():
            tokens.append(text)
            scores.append(score)
            toktypes.append(toktype)

        if len(tokens) > vocab_size:
            raise ValueError(f"token count ({len(tokens)}) exceeds vocab_size ({vocab_size})")
        for i in range(len(tokens), vocab_size):
            tokens.append(f"[PAD{i}]".encode("utf-8"))
            scores.append(-10000.0)
            toktypes.append(gguf.TokenType.UNUSED)

        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)

        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        hparams = self.hparams

        n_loops = int(hparams.get("num_loops", 1) or 1)
        if n_loops < 1:
            n_loops = 1
        self.gguf_writer.add_num_loops(n_loops)
        logger.info(f"gguf: num_loops = {n_loops}")

        skip_loop_final_norm = bool(hparams.get("skip_loop_final_norm", False))
        self.gguf_writer.add_skip_loop_final_norm(skip_loop_final_norm)
        logger.info(f"gguf: skip_loop_final_norm = {skip_loop_final_norm}")

        n_layer_all = int(hparams["num_hidden_layers"]) * n_loops

        # optional hybrid-KV metadata: per-logical-slot attention type, sink tokens and loop-KV sharing
        sliding_window = hparams.get("sliding_window")
        sliding_window_pattern = hparams.get("sliding_window_pattern")
        if sliding_window is not None and sliding_window_pattern is not None:
            if len(sliding_window_pattern) != n_layer_all:
                raise ValueError(f"sliding_window_pattern has {len(sliding_window_pattern)} entries, expected {n_layer_all}")
            self.gguf_writer.add_sliding_window(int(sliding_window))
            self.gguf_writer.add_sliding_window_pattern([bool(x) for x in sliding_window_pattern])

            sink_tokens = int(hparams.get("sliding_window_sink_tokens", 0) or 0)
            if sink_tokens > 0:
                self.gguf_writer.add_sliding_window_sink_tokens(sink_tokens)
            logger.info(f"gguf: sliding_window = {sliding_window}, sink_tokens = {sink_tokens}, sliding slots = {sum(bool(x) for x in sliding_window_pattern)}/{n_layer_all}")

        shared_kv_from = hparams.get("shared_kv_from")
        if shared_kv_from is not None:
            if len(shared_kv_from) != n_layer_all:
                raise ValueError(f"shared_kv_from has {len(shared_kv_from)} entries, expected {n_layer_all}")
            kv_source = []
            for il, src in enumerate(shared_kv_from):
                if src is None:
                    kv_source.append(il)
                else:
                    src = int(src)
                    if not 0 <= src < il:
                        raise ValueError(f"shared_kv_from[{il}] = {src} must be in [0, {il})")
                    kv_source.append(src)
            if any(src != il for il, src in enumerate(kv_source)):
                self.gguf_writer.add_kv_source_map(kv_source)
            logger.info(f"gguf: shared KV slots = {sum(src != il for il, src in enumerate(kv_source))}/{n_layer_all}")
