from __future__ import annotations

from typing import Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf, logger


@ModelBase.register("OblikForCausalLM")
@ModelBase.example("raihan-js/oblik")
class OblikModel(TextModel):
    """Oblik: a Bengali + English Mixture-of-Experts language model.

    The reference implementation (FM repo, model/oblik_model.py) is a plain
    PyTorch module rather than a transformers class, so this converter is
    self-contained: it reads oblik's config.json directly and maps tensor
    names explicitly.

    Architecture (16 layers, untied embeddings):
      - GQA attention: 16 query heads, 4 key/value heads, head_dim 128,
        no bias anywhere. RoPE rotates consecutive pairs (theta 10000).
        RMSNorm with eps 1e-6.
      - The first moe_start_layer (2) layers use a dense SwiGLU FFN
        (intermediate size dense_dim = 4096).
      - The remaining 14 layers are MoE: 8 routed experts (intermediate
        size expert_dim = 768) with softmax gating over all experts,
        top-2 selection and weights renormalized after selection, plus
        1 ungated shared expert added plainly to the routed output.

    Tensor orientation: the GGUF writer reverses dimensions at write time,
    so tensors are yielded in their source (HF-style) orientation and
    stacked along dim 0; no transposes are needed. The router
    (moe.gate.weight, [n_expert, n_embd]) becomes ffn_gate_inp
    [n_embd, n_expert] purely through the writer's dim reversal.
    """

    model_arch = gguf.MODEL_ARCH.OBLIK

    _experts: list[dict[str, Tensor]] | None = None

    def set_gguf_parameters(self):
        h = self.hparams

        self.gguf_writer.add_block_count(self.block_count)              # n_layers = 16
        self.gguf_writer.add_vocab_size(h["vocab_size"])                 # 65536
        self.gguf_writer.add_context_length(h["max_seq_len"])            # 4096
        self.gguf_writer.add_embedding_length(h["d_model"])              # 2048
        self.gguf_writer.add_feed_forward_length(h["dense_dim"])         # 4096 (dense FFN layers)
        self.gguf_writer.add_head_count(h["n_heads"])                    # 16
        self.gguf_writer.add_head_count_kv(h["n_kv_heads"])              # 4
        self.gguf_writer.add_rope_dimension_count(h["head_dim"])         # 128
        self.gguf_writer.add_rope_freq_base(h.get("rope_theta", 10000.0))
        self.gguf_writer.add_layer_norm_rms_eps(1e-6)                    # reference RMSNorm default

        # MoE parameters
        self.gguf_writer.add_expert_count(h["n_experts"])                    # 8
        self.gguf_writer.add_expert_feed_forward_length(h["expert_dim"])     # 768
        self.gguf_writer.add_expert_shared_count(h["n_shared_experts"])      # 1
        self.gguf_writer.add_expert_used_count(h["top_k"])                   # 2
        self.gguf_writer.add_leading_dense_block_count(h["moe_start_layer"]) # 2
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SOFTMAX)
        # expert_weights_scale is intentionally not written: oblik renormalizes
        # the selected expert weights (build_moe_ffn norm_w = true) instead of
        # scaling them, which matches the C++ default of 0.0 (no scaling).

        self.gguf_writer.add_file_type(self.ftype)
        logger.info(f"gguf: file type = {self.ftype}")

    def get_vocab_base_pre(self, tokenizer) -> str:
        # oblik uses a default BertPreTokenizer (split on whitespace) whose
        # hash is not in the base table. It is equivalent to llama.cpp's
        # "whitespace" pre-type for this vocab: no merge pair in the 58731
        # merges has a punctuation character at its junction, so BPE can
        # never merge across a punctuation boundary and the two splitters
        # produce identical segments.
        return "whitespace"

    def set_vocab(self):
        # oblik ships a BertPreTokenizer-based BPE tokenizer.json; the base
        # helper pins tokenizer.ggml.model/pre = "whitespace", writes the
        # token list/types and the merges, and marks the four added tokens
        # (<pad>/<unk>/<bos>/<eos>, all special) as CONTROL.
        self._set_vocab_whitespace()
        # llama.cpp's whitespace tokenizer concatenates pieces with no
        # separator; HF decodes with a single-space join (skip_special_tokens
        # semantics). This flag makes detokenize match the reference; it also
        # selects literal (non-byte-escaped) piece rendering in the C++ side.
        self.gguf_writer.add_space_join(True)
        # BPE models default to cleaning up punctuation spaces at decode
        # time (" ," -> ","). oblik's tokenizer config does not enable
        # clean_up_tokenization_spaces and the reference decode keeps " ,"
        # as-is, so write the flag explicitly. Models without the key (e.g.
        # jina-v2-base-zh) keep the BPE default, as before.
        self.gguf_writer.add_clean_spaces(False)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # embeddings and final norm (untied)
        if name == "tok_emb.weight":
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.TOKEN_EMBD), bid)
            return
        if name == "ln_f.weight":
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT_NORM), bid)
            return
        if name == "lm_head.weight":
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.OUTPUT), bid)
            return

        # per-layer norms and attention (all 16 layers)
        if name.endswith(".ln1.weight"):
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_NORM, bid), bid)
            return
        if name.endswith(".ln2.weight"):
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.FFN_NORM, bid), bid)
            return
        if name.endswith(".attn.wq.weight"):
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_Q, bid), bid)
            return
        if name.endswith(".attn.wk.weight"):
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_K, bid), bid)
            return
        if name.endswith(".attn.wv.weight"):
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_V, bid), bid)
            return
        if name.endswith(".attn.wo.weight"):
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.ATTN_OUT, bid), bid)
            return

        # dense FFN layers (the first moe_start_layer blocks)
        if ".ffn." in name:
            if name.endswith(".ffn.gate.weight"):
                yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE, bid), bid)
            elif name.endswith(".ffn.up.weight"):
                yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.FFN_UP, bid), bid)
            elif name.endswith(".ffn.down.weight"):
                yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN, bid), bid)
            else:
                raise ValueError(f"Unexpected dense FFN tensor {name!r}")
            return

        # MoE router: [n_expert, n_embd] -> ffn_gate_inp [n_embd, n_expert]
        # (the writer's dim reversal performs the transpose)
        if name.endswith(".moe.gate.weight"):
            yield from super().modify_tensors(data_torch, self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_INP, bid), bid)
            return

        # routed + shared experts: buffer per layer, then stack along dim 0
        if ".moe.experts." in name or ".moe.shared." in name:
            assert bid is not None
            if self._experts is None:
                self._experts = [{} for _ in range(self.block_count)]
            self._experts[bid][name] = data_torch

            n_experts = self.hparams["n_experts"]
            n_shared = self.hparams["n_shared_experts"]
            if len(self._experts[bid]) >= 3 * (n_experts + n_shared):
                for suffix, tname in (("gate", gguf.MODEL_TENSOR.FFN_GATE_EXP),
                                      ("up",   gguf.MODEL_TENSOR.FFN_UP_EXP),
                                      ("down", gguf.MODEL_TENSOR.FFN_DOWN_EXP)):
                    datas = [self._experts[bid].pop(f"blocks.{bid}.moe.experts.{e}.{suffix}.weight")
                             for e in range(n_experts)]
                    yield from super().modify_tensors(torch.stack(datas, dim=0), self.format_tensor_name(tname, bid), bid)

                for suffix, tname in (("gate", gguf.MODEL_TENSOR.FFN_GATE_SHEXP),
                                      ("up",   gguf.MODEL_TENSOR.FFN_UP_SHEXP),
                                      ("down", gguf.MODEL_TENSOR.FFN_DOWN_SHEXP)):
                    datas = [self._experts[bid].pop(f"blocks.{bid}.moe.shared.{s}.{suffix}.weight")
                             for s in range(n_shared)]
                    shared = torch.stack(datas, dim=0)
                    if shared.shape[0] == 1:
                        shared = shared[0]  # a single shared expert is a plain 2D tensor
                    yield from super().modify_tensors(shared, self.format_tensor_name(tname, bid), bid)
            return

        raise ValueError(f"Unexpected tensor {name!r}")

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._experts is not None:
            experts = [k for d in self._experts for k in d.keys()]
            if len(experts) > 0:
                raise ValueError(f"Unprocessed experts: {experts}")