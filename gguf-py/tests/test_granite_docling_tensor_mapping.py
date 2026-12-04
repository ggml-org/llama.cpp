from gguf import MODEL_ARCH, get_tensor_name_map


def test_granite_maps_docling_mtp_tensors():
    tensor_map = get_tensor_name_map(MODEL_ARCH.GRANITE, 31)

    suffix = (".weight",)
    assert tensor_map.get_name("mtp.layers.28.eh_proj.weight", suffix) == "blk.28.nextn.eh_proj.weight"
    assert tensor_map.get_name("mtp.layers.28.enorm.weight", suffix) == "blk.28.nextn.enorm.weight"
    assert tensor_map.get_name("mtp.layers.30.post_attention_layernorm.weight", suffix) == "blk.30.nextn.post_attention_layernorm.weight"


def test_granite_maps_every_docling_mtp_projection():
    tensor_map = get_tensor_name_map(MODEL_ARCH.GRANITE, 31)
    suffix = (".weight",)
    mappings = {
        "self_attn.q_proj": "attn_q",
        "self_attn.k_proj": "attn_k",
        "self_attn.v_proj": "attn_v",
        "self_attn.o_proj": "attn_output",
        "mlp.gate_proj": "ffn_gate",
        "mlp.up_proj": "ffn_up",
        "mlp.down_proj": "ffn_down",
        "eh_proj": "nextn.eh_proj",
        "enorm": "nextn.enorm",
        "hnorm": "nextn.hnorm",
        "input_layernorm": "nextn.input_layernorm",
        "post_attention_layernorm": "nextn.post_attention_layernorm",
        "post_norm": "nextn.post_norm",
    }

    for layer in range(28, 31):
        for source, target in mappings.items():
            assert tensor_map.get_name(f"mtp.layers.{layer}.{source}.weight", suffix) == f"blk.{layer}.{target}.weight"
