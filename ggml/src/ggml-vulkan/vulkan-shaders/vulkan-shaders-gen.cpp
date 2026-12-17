#include <algorithm>
#include <array>
#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct shader_source_info {
    std::string source;
    bool spv16;
    std::map<std::string, std::string> defines;
};
std::map<std::string, shader_source_info> shader_source_infos;

const std::vector<std::string> type_names = {
    "f32",
    "f16",
    "q1_0",
    "q2_0",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "q8_0",
    "q2_k",
    "q3_k",
    "q4_k",
    "q5_k",
    "q6_k",
    "iq1_s",
    "iq1_m",
    "iq2_xxs",
    "iq2_xs",
    "iq2_s",
    "iq3_xxs",
    "iq3_s",
    "iq4_xs",
    "iq4_nl",
    "mxfp4",
    "nvfp4",
    "tq1_0",
    "tq2_0",
    "bf16",
    "f8_e4m3",
};

enum MatMulIdType {
    NONE,
    DEFAULT,
    SUBGROUP,
};

std::string to_uppercase(const std::string& input) {
    std::string result = input;
    for (char& c : result) {
        c = std::toupper(c);
    }
    return result;
}

bool string_starts_with(const std::string& str, const std::string& prefix) {
    if (prefix.size() > str.size()) {
        return false;
    }
    return std::equal(prefix.begin(), prefix.end(), str.begin());
}

bool string_ends_with(const std::string& str, const std::string& suffix) {
    if (suffix.size() > str.size()) {
        return false;
    }
    return std::equal(suffix.rbegin(), suffix.rend(), str.rbegin());
}

bool is_legacy_quant(const std::string& type_name) {
    return type_name == "q2_0" || type_name == "q4_0" || type_name == "q4_1" || type_name == "q5_0" || type_name == "q5_1" || type_name == "q8_0";
}

bool is_k_quant(const std::string& type_name) {
    return string_ends_with(type_name, "_k");
}

bool has_mmvq_shader(const std::string& type_name) {
    return is_legacy_quant(type_name) || is_k_quant(type_name) || type_name == "mxfp4" ||
           type_name == "iq1_s" || type_name == "iq1_m" || type_name == "iq2_xxs" || type_name == "iq2_xs" ||
           type_name == "iq2_s" || type_name == "iq3_xxs" || type_name == "iq3_s" || type_name == "iq4_xs" ||
           type_name == "iq4_nl";
}

bool is_iq_quant(const std::string& type_name) {
    return string_starts_with(type_name, "iq");
}

bool is_lut_quant(const std::string& type_name) {
    return is_iq_quant(type_name) || type_name == "mxfp4" || type_name == "nvfp4";
}

std::string lut_load_vec_a(const std::string& type_name) {
    if (type_name == "iq1_s" || type_name == "iq1_m" || type_name == "iq2_xxs" || type_name == "iq2_xs" || type_name == "iq2_s" || type_name == "iq3_xxs" || type_name == "iq3_s" || type_name == "iq4_xs") {
        return "8";
    }
    return "4";
}

std::map<std::string, std::string> merge_maps(const std::map<std::string, std::string>& a, const std::map<std::string, std::string>& b) {
    std::map<std::string, std::string> result = a;
    result.insert(b.begin(), b.end());
    return result;
}

// Record the inputs used to compile this SPIR-V variant on first use.
void string_to_spv(std::string name, const std::string& source, const std::map<std::string, std::string>& defines, bool fp16 = true, bool coopmat = false, bool coopmat2 = false, bool f16acc = false, const std::string& suffix = "") {
    name = name + (f16acc ? "_f16acc" : "") + (coopmat ? "_cm1" : "") + (coopmat2 ? "_cm2" : (fp16 ? "" : "_fp32")) + suffix;

    // coopmat2 and the maintenance1 GDN coopmat1 variants need SPIR-V 1.6 (vulkan1.3)
    const bool needs_spv16 = name.find("_cm2") != std::string::npos ||
                             name.find("gated_delta_net_f32_cm1") != std::string::npos;

    if (!shader_source_infos.emplace(name, shader_source_info{ source, needs_spv16, defines }).second) {
        throw std::runtime_error("duplicate shader variant " + name);
    }
}

void matmul_shaders(bool fp16, MatMulIdType matmul_id_type, bool coopmat, bool coopmat2, bool f16acc, bool dot2 = false) {
    std::string load_vec = coopmat2 ? "1" : fp16 ? "8" : "4";
    std::string aligned_b_type_f32 = coopmat2 ? "float" : fp16 ? "mat2x4" : "vec4";
    std::string aligned_b_type_f16 = coopmat2 ? "float16_t" : fp16 ? "f16mat2x4" : "f16vec4";
    std::string dot2_sfx = dot2 ? "_dot2" : "";

    std::map<std::string, std::string> base_dict;
    std::string shader_name = "matmul";

    if (matmul_id_type == MatMulIdType::DEFAULT) {
        base_dict["MUL_MAT_ID"] = "1";
        shader_name = "matmul_id";
    } else if (matmul_id_type == MatMulIdType::SUBGROUP) {
        base_dict["MUL_MAT_ID"] = "1";
        base_dict["MUL_MAT_ID_USE_SUBGROUPS"] = "1";
        shader_name = "matmul_id_subgroup";
    }

    if (fp16) {
        base_dict["FLOAT16"] = "1";
    }

    base_dict["ACC_TYPE"     ] = f16acc ? "float16_t" : "float";
    base_dict["ACC_TYPEV2"   ] = f16acc ? "f16vec2"   : "vec2";
    base_dict["ACC_TYPE_VEC4"] = f16acc ? "f16vec4"   : "vec4";
    if (f16acc) {
        base_dict["ACC_TYPE_MAX"] = "float16_t(65504.0)";
        base_dict["ACC_F16"] = "1";
    }

    if (coopmat) {
        base_dict["COOPMAT"] = "1";
    }
    if (coopmat2) {
        base_dict["GGML_VULKAN_COOPMAT2_DECODE_VECTOR"] = "1";
    }

    if (dot2) {
        base_dict["DOT2_F16"] = "1";
    }

    const std::string source_name = coopmat2 ? "mul_mm_cm2.comp" : "mul_mm.comp";

    // Both output variants use the selected accumulator precision and f32 scratch.
    auto const &string_to_spv_dst = [&](const std::string &name, const std::string &source,
            std::map<std::string, std::string> dict) {
        string_to_spv(name, source, dict, fp16, coopmat, coopmat2, f16acc);
        // the native bf16-dst variant converts with a single OpFConvert
        dict["D_TYPE"] = dict.count("USE_NATIVE_BF16") ? "bfloat16_t" : "uint16_t";
        dict["DATA_D_BF16"] = "1";
        string_to_spv(name, source, dict, fp16, coopmat, coopmat2, f16acc, "_bf16");
    };

    auto const &FLOAT_TYPE = [&](int vec, const std::string &t) -> std::string {
        switch (vec) {
        case 1:
            if (t == "bf16") {
                // scalar path promotes to float
                if (!coopmat && !coopmat2) {
                    return "float";
                }
                return "bfloat16_t";
            }
            if (coopmat2 || fp16) {
                return "float16_t";
            }
            return "float";
        case 2:
            if (t == "bf16") {
                // scalar path promotes to float
                if (!coopmat && !coopmat2) {
                    return "vec2";
                }
                return "bf16vec2";
            }
            if (coopmat2 || fp16) {
                return "f16vec2";
            }
            return "vec2";
        case 4:
            if (t == "bf16") {
                // scalar path promotes to float
                if (!coopmat && !coopmat2) {
                    return "vec4";
                }
                return "bf16vec4";
            }
            if (coopmat2 || fp16) {
                return "f16vec4";
            }
            return "vec4";
        case 8:
            if (t == "bf16") {
                // scalar path promotes to float
                if (!coopmat && !coopmat2) {
                    return "mat2x4";
                }
                throw std::runtime_error("bf16 vec8 not supported");
            }
            if (coopmat2 || fp16) {
                return "f16mat2x4";
            }
            return "mat2x4";
        default:
            throw std::runtime_error("invalid vector size");
        }
    };

    const std::map<std::string, std::string> float_type_dict_f16 = {
        {"FLOAT_TYPE",   FLOAT_TYPE(1, "f16")},
        {"FLOAT_TYPEV2", FLOAT_TYPE(2, "f16")},
        {"FLOAT_TYPEV4", FLOAT_TYPE(4, "f16")},
        {"FLOAT_TYPEV8", FLOAT_TYPE(8, "f16")},
    };

    // Shaders with f16 B_TYPE
    string_to_spv_dst(shader_name + "_f32_f16" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict_f16), {{"DATA_A_F32", "1"}, {"LOAD_VEC_A", load_vec}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f16}, {"B_TYPE_SCALAR", "float16_t"}, {"B_TYPEV4", "f16vec4"}, {"D_TYPE", "float"}}));

    string_to_spv_dst(shader_name + "_f16" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict_f16), {{"DATA_A_F16", "1"}, {"LOAD_VEC_A", load_vec}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f16}, {"B_TYPE_SCALAR", "float16_t"}, {"B_TYPEV4", "f16vec4"}, {"D_TYPE", "float"}}));

    // bf16
    {
        // For aligned matmul loads
        std::string load_vec_a = coopmat2 ? "1" : "4";

        // scalar path promotes to float
        std::string to_float_type = (coopmat || coopmat2) ? "uintBitsToBFloat16EXT" : "bf16_to_fp32";

        const std::map<std::string, std::string> float_type_dict_bf16 = {
            {"FLOAT_TYPE",   FLOAT_TYPE(1, "bf16")},
            {"FLOAT_TYPEV2", FLOAT_TYPE(2, "bf16")},
            {"FLOAT_TYPEV4", FLOAT_TYPE(4, "bf16")},
        };

        // If bfloat16 is not supported, then only compile the scalar (promote to fp32) shader
        {
            if (!dot2) {
                string_to_spv_dst(shader_name + "_bf16", source_name, merge_maps(merge_maps(base_dict, float_type_dict_bf16), {{"TO_FLOAT_TYPE", to_float_type}, {"DATA_A_BF16", "1"}, {"LOAD_VEC_A", load_vec_a}, {"LOAD_VEC_B", "4"}, {"B_TYPE", coopmat2 ? "bfloat16_t" : "u16vec4"}, {"B_TYPE_SCALAR", coopmat2 ? "bfloat16_t" : "uint16_t"}, {"B_TYPEV4", "bf16vec4"}, {"D_TYPE", "float"}, {"B_IS_FLOAT", "1"}, {"DATA_B_BF16", "1"}}));
            }
        }

        // Native bf16 buffers: TO_FLOAT_TYPE is the identity macro, so the
        // FLOAT_TYPEVx constructor performs the conversion (vector OpFConvert on
        // the scalar path, identity on coopmat1). A bare scalar type would make
        // glslang splat component 0 of the vector loads. Coopmat2 already
        // declares bfloat16_t natively.
        if (!coopmat2 && !dot2 && !f16acc) {
            string_to_spv_dst(shader_name + "_bf16_native", source_name, merge_maps(merge_maps(base_dict, float_type_dict_bf16), {{"TO_FLOAT_TYPE(x)", "(x)"}, {"DATA_A_BF16", "1"}, {"LOAD_VEC_A", load_vec_a}, {"LOAD_VEC_B", "4"}, {"B_TYPE", "bf16vec4"}, {"B_TYPE_SCALAR", "bfloat16_t"}, {"B_TYPEV4", "bf16vec4"}, {"D_TYPE", "float"}, {"B_IS_FLOAT", "1"}, {"DATA_B_BF16", "1"}, {"USE_NATIVE_BF16", "1"}}));
        }
    }

    for (const auto& tname : type_names) {
        if (tname == "bf16") {
            continue;
        }

        // Float types keep per-type compilation (different accumulation loop structure)
        if (tname == "f32" || tname == "f16") {
            std::string data_a_key = "DATA_A_" + to_uppercase(tname);

            const std::map<std::string, std::string> float_type_dict = {
                {"FLOAT_TYPE",   FLOAT_TYPE(1, tname)},
                {"FLOAT_TYPEV2", FLOAT_TYPE(2, tname)},
                {"FLOAT_TYPEV4", FLOAT_TYPE(4, tname)},
                {"FLOAT_TYPEV8", FLOAT_TYPE(8, tname)},
            };

            if (!coopmat2) {
                string_to_spv_dst(shader_name + "_" + tname + "_f32" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"LOAD_VEC_A", load_vec}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f32}, {"B_TYPE_SCALAR", "float"}, {"B_TYPEV4", "vec4"}, {"D_TYPE", "float"}}));
            }
            continue;
        }

        std::string data_a_key = "DATA_A_" + to_uppercase(tname);
        const std::map<std::string, std::string> float_type_dict = {
            {"FLOAT_TYPE",   FLOAT_TYPE(1, tname)},
            {"FLOAT_TYPEV2", FLOAT_TYPE(2, tname)},
            {"FLOAT_TYPEV4", FLOAT_TYPE(4, tname)},
            {"FLOAT_TYPEV8", FLOAT_TYPE(8, tname)},
        };

        if (tname == "f8_e4m3") {
            const std::string load_vec_a = coopmat2 ? "1" : "4";
            if (!coopmat2) {
                string_to_spv_dst(shader_name + "_f8_e4m3_f32" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"LOAD_VEC_A", load_vec_a}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f32}, {"B_TYPE_SCALAR", "float"}, {"B_TYPEV4", "vec4"}, {"D_TYPE", "float"}}));
            }
            string_to_spv_dst(shader_name + "_f8_e4m3_f16" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"LOAD_VEC_A", load_vec_a}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f16}, {"B_TYPE_SCALAR", "float16_t"}, {"B_TYPEV4", "f16vec4"}, {"D_TYPE", "float"}}));
            continue;
        }

        // Types with an MMQ block_a layout.
        const bool mmq_iq = tname == "iq2_s" || tname == "iq2_xs" || tname == "iq2_xxs" || tname == "iq1_s" || tname == "iq1_m";
        if (!f16acc && !coopmat && !coopmat2 && !dot2 && (is_legacy_quant(tname) || is_k_quant(tname) || tname == "mxfp4" || tname == "iq3_s" || tname == "iq4_nl" || tname == "iq4_xs" || mmq_iq)) {
            string_to_spv_dst(shader_name + "_" + tname + "_q8_1", "mul_mmq.comp", merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"D_TYPE", "float"},}));
        }

        if (!f16acc && coopmat && (tname == "q4_0" || tname == "q4_1" || tname == "q5_0" || tname == "q5_1" || tname == "q8_0" || tname == "iq4_nl" || tname == "iq4_xs" || tname == "mxfp4"
                     || tname == "q3_k" || tname == "q4_k" || tname == "q5_k" || tname == "q6_k" || tname == "nvfp4")) {
            string_to_spv_dst(shader_name + "_" + tname + "_q8_1", "mul_mmq_cm1.comp", merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"D_TYPE", "float"}, {"D_TYPE_VEC4", "vec4"}}));
        }

        if (is_lut_quant(tname)) {
            std::string lva = lut_load_vec_a(tname);

            string_to_spv_dst(shader_name + "_" + tname + "_f16" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"LOAD_VEC_A", lva}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f16}, {"B_TYPE_SCALAR", "float16_t"}, {"B_TYPEV4", "f16vec4"}, {"D_TYPE", "float"}}));

            if (!coopmat2) {
                string_to_spv_dst(shader_name + "_" + tname + "_f32" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"LOAD_VEC_A", lva}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f32}, {"B_TYPE_SCALAR", "float"}, {"B_TYPEV4", "vec4"}, {"D_TYPE", "float"}}));
            }

            if ((tname == "mxfp4" || tname == "nvfp4") && (coopmat || coopmat2)) {
                string_to_spv_dst(shader_name + "_" + tname + "_f16_ocp" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"USE_OCP_FP4", "1"}, {"LOAD_VEC_A", lva}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f16}, {"B_TYPE_SCALAR", "float16_t"}, {"B_TYPEV4", "f16vec4"}, {"D_TYPE", "float"}}));
                if (!coopmat2) {
                    string_to_spv_dst(shader_name + "_" + tname + "_f32_ocp" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"USE_OCP_FP4", "1"}, {"LOAD_VEC_A", lva}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f32}, {"B_TYPE_SCALAR", "float"}, {"B_TYPEV4", "vec4"}, {"D_TYPE", "float"}}));
                }
            }
            continue;
        }

        // dedicated shader needed due to regression on Ampere
        if (coopmat2 && (tname == "q4_k" || tname == "q5_k")) {
            string_to_spv_dst(shader_name + "_" + tname + "_f16" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, float_type_dict), {{data_a_key, "1"}, {"LOAD_VEC_A", load_vec}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f16}, {"B_TYPE_SCALAR", "float16_t"}, {"B_TYPEV4", "f16vec4"}, {"D_TYPE", "float"}}));
        }
    }

    // Quant shader: one SPIR-V for all quant types, selected via MmTypeA spec constant
    {
        const std::map<std::string, std::string> quant_float_type_dict = {
            {"FLOAT_TYPE",   FLOAT_TYPE(1, "q4_0")},
            {"FLOAT_TYPEV2", FLOAT_TYPE(2, "q4_0")},
            {"FLOAT_TYPEV4", FLOAT_TYPE(4, "q4_0")},
            {"FLOAT_TYPEV8", FLOAT_TYPE(8, "q4_0")},
        };

        string_to_spv_dst(shader_name + "_quant_f16" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, quant_float_type_dict), {{"MULMAT_QUANT", "1"}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f16}, {"B_TYPE_SCALAR", "float16_t"}, {"B_TYPEV4", "f16vec4"}, {"D_TYPE", "float"}}));

        if (!coopmat2) {
            string_to_spv_dst(shader_name + "_quant_f32" + dot2_sfx, source_name, merge_maps(merge_maps(base_dict, quant_float_type_dict), {{"MULMAT_QUANT", "1"}, {"LOAD_VEC_B", load_vec}, {"B_TYPE", aligned_b_type_f32}, {"B_TYPE_SCALAR", "float"}, {"B_TYPEV4", "vec4"}, {"D_TYPE", "float"}}));
        }
    }
}

void process_shaders() {
    // matmul
    for (const MatMulIdType& matmul_id_type : {MatMulIdType::NONE, MatMulIdType::DEFAULT, MatMulIdType::SUBGROUP}) {
        // No coopmats
        // fp32
        matmul_shaders(false, matmul_id_type, false, false, false);

        // fp16, fp32acc and fp16acc
        matmul_shaders(true, matmul_id_type, false, false, false);
        matmul_shaders(true, matmul_id_type, false, false, true);

        // dot2 variants (scalar fp16 only)
        matmul_shaders(true, matmul_id_type, false, false, false, true);
        matmul_shaders(true, matmul_id_type, false, false, true,  true);

        if (matmul_id_type != MatMulIdType::DEFAULT) {
            // Coopmat, fp32acc and fp16acc
            matmul_shaders(true, matmul_id_type, true, false, false);
            matmul_shaders(true, matmul_id_type, true, false, true);

            // Coopmat2, fp32acc and fp16acc
            matmul_shaders(true, matmul_id_type, false, true, false);
            matmul_shaders(true, matmul_id_type, false, true, true);
        }
    }

    for (const bool& fp16 : {false, true}) {
        std::map<std::string, std::string> base_dict;
        if (fp16) {
            base_dict = {{"FLOAT_TYPE", "float16_t"}, {"FLOAT_TYPEV2", "f16vec2"}, {"FLOAT_TYPEV4", "f16vec4"}, {"FLOAT16", "1"}, {"FLOAT_TYPE_MAX", "float16_t(65504.0)"}};
        } else {
            base_dict = {{"FLOAT_TYPE", "float"}, {"FLOAT_TYPEV2", "vec2"}, {"FLOAT_TYPEV4", "vec4"}};
        }

        // flash attention
        for (const bool& f16acc : {false, true}) {
            std::map<std::string, std::string> fa_base_dict = base_dict;
            fa_base_dict["ACC_TYPE"] = fp16 && f16acc ? "float16_t" : "float";
            fa_base_dict["ACC_TYPEV2"] = fp16 && f16acc ? "f16vec2" : "vec2";
            fa_base_dict["ACC_TYPEV4"] = fp16 && f16acc ? "f16vec4" : "vec4";
            // Compile IQ4_NL support into all FA variants so its shared LUT is available when K or V uses it.
            fa_base_dict["DATA_A_IQ4_NL"] = "1";
            if (fp16 && f16acc) {
                fa_base_dict["ACC_TYPE_MAX"] = "float16_t(65504.0)";
            }

            if (fp16) {
                string_to_spv("flash_attn_f32_f16", "flash_attn_cm2.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}}), fp16, false, true, f16acc);
                string_to_spv("flash_attn_f32_f16", "flash_attn_cm2.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"FA_BIAS_STAGE", "1"}}), fp16, false, true, f16acc, "_bias");
                string_to_spv("flash_attn_f32_f16", "flash_attn_cm2.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"FA_KV_ROWS_SHMEM", "1"}}), fp16, false, true, f16acc, "_rows");
                string_to_spv("flash_attn_f32_f16", "flash_attn_cm2.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"USE_NATIVE_FP8", "1"}}), fp16, false, true, f16acc, "_native");
                string_to_spv("flash_attn_f32_f16", "flash_attn_cm2.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"FA_BIAS_STAGE", "1"}, {"USE_NATIVE_FP8", "1"}}), fp16, false, true, f16acc, "_bias_native");
                string_to_spv("flash_attn_f32_f16", "flash_attn_cm2.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"FA_KV_ROWS_SHMEM", "1"}, {"USE_NATIVE_FP8", "1"}}), fp16, false, true, f16acc, "_rows_native");

                string_to_spv("flash_attn_f32_f16", "flash_attn_cm1.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}}), fp16, true, false, f16acc);
                string_to_spv("flash_attn_f32_f16", "flash_attn_cm1.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}, {"V_INTEL_LAYOUT", "1"}}), fp16, true, false, f16acc, "_intel");
                string_to_spv("flash_attn_f32_f16", "flash_attn_cm1.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}, {"USE_NATIVE_FP8", "1"}}), fp16, true, false, f16acc, "_native");

                std::map<std::string, std::string> fa_flip_dict = fa_base_dict;
                fa_flip_dict.erase("DATA_A_IQ4_NL");
                string_to_spv("flash_attn_f32_f16_flip", "flash_attn_cm1_flip.comp",
                    merge_maps(fa_flip_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}}), fp16, true, false, f16acc);
                if (!f16acc) {
                    string_to_spv("flash_attn_f32_f16_tile_reuse", "flash_attn_cm1_tile_reuse.comp",
                        merge_maps(fa_flip_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}}), fp16, true, false, f16acc);
                    // the shared LUT slows down the other types
                    string_to_spv("flash_attn_f32_f16_tile_reuse", "flash_attn_cm1_tile_reuse.comp",
                        merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}}), fp16, true, false, f16acc, "_iq4_nl");
                }
            }

            string_to_spv("flash_attn_f32_f16", "flash_attn.comp",
                merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}}), fp16, false, false, f16acc);

            if (fp16) {
                string_to_spv("flash_attn_f32_f16", "flash_attn.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"USE_NATIVE_FP8", "1"}}), fp16, false, false, f16acc, "_native");
                string_to_spv("flash_attn_f32_f16_dot2", "flash_attn.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"DOT2_F16", "1"}}), fp16, false, false, f16acc);
                string_to_spv("flash_attn_f32_f16_dot2", "flash_attn.comp",
                    merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"DOT2_F16", "1"}, {"USE_NATIVE_FP8", "1"}}), fp16, false, false, f16acc, "_native");
            }

            string_to_spv("flash_attn_f32_f16", "flash_attn.comp",
                merge_maps(fa_base_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"MMQ", "1"}, {"FA_MMQ_MIXED", "1"}}), fp16, false, false, f16acc, "_int8");
        }
    }

    const std::map<std::string, std::string> fa_bf16_dict = {
        {"FLOAT_TYPE",   "bfloat16_t"},
        {"FLOAT_TYPEV2", "bf16vec2"},
        {"FLOAT_TYPEV4", "bf16vec4"},
        {"ACC_TYPE",     "float"},
        {"ACC_TYPEV2",   "vec2"},
        {"ACC_TYPEV4",   "vec4"},
        {"BFLOAT16",     "1"},
    };

    string_to_spv("flash_attn_f32_f16_bf16", "flash_attn_cm1.comp",
        merge_maps(fa_bf16_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}}),
        true, true, false, false);
    string_to_spv("flash_attn_f32_f16_bf16", "flash_attn_cm1.comp",
        merge_maps(fa_bf16_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}, {"V_INTEL_LAYOUT", "1"}}),
        true, true, false, false, "_intel");
    string_to_spv("flash_attn_f32_f16_bf16_flip", "flash_attn_cm1_flip.comp",
        merge_maps(fa_bf16_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}}),
        true, true, false, false);

    string_to_spv("flash_attn_f32_f16_bf16_tile_reuse", "flash_attn_cm1_tile_reuse.comp",
        merge_maps(fa_bf16_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"COOPMAT", "1"}}),
        true, true, false, false);

    // fp8 QK and PV
    std::map<std::string, std::string> fa_fp8_dict = {
        {"FLOAT_TYPE",   "float16_t"},
        {"FLOAT_TYPEV2", "f16vec2"},
        {"FLOAT_TYPEV4", "f16vec4"},
        {"FLOAT16",      "1"},
        {"FLOAT_TYPE_MAX", "float16_t(65504.0)"},
        {"ACC_TYPE",     "float"},
        {"ACC_TYPEV2",   "vec2"},
        {"ACC_TYPEV4",   "vec4"},
        {"Q_TYPE",       "float"},
        {"D_TYPE",       "float"},
        {"D_TYPEV4",     "vec4"},
        {"DATA_A_IQ4_NL", "1"},
        {"COOPMAT",      "1"},
        {"FA_FP8",       "1"},
        {"FA_FP8_O_F32", "1"},
        {"USE_NATIVE_FP8", "1"},
    };
    string_to_spv("flash_attn_f32_f16_f8", "flash_attn_cm1.comp", fa_fp8_dict, true, true);
    // f8_flip: fp8 QK and PV with flipped ownership, each subgroup owns 16 Q rows.
    std::map<std::string, std::string> fa_fp8_flip_dict = fa_fp8_dict;
    for (const char * key : {"DATA_A_IQ4_NL", "FA_FP8_O_F32"}) {
        fa_fp8_flip_dict.erase(key);
    }
    string_to_spv("flash_attn_f32_f16_f8_flip", "flash_attn_cm1_flip.comp", fa_fp8_flip_dict, true, true);
    std::map<std::string, std::string> fa_fp8_cm2_dict = fa_fp8_dict;
    fa_fp8_cm2_dict.erase("COOPMAT");
    string_to_spv("flash_attn_f32_f16_f8", "flash_attn_cm2.comp", fa_fp8_cm2_dict, true, false, true);

    string_to_spv("flash_attn_f32_f16_bf16", "flash_attn_cm2.comp",
        merge_maps(fa_bf16_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}}),
        true, false, true, false);
    string_to_spv("flash_attn_f32_f16_bf16", "flash_attn_cm2.comp",
        merge_maps(fa_bf16_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"FA_BIAS_STAGE", "1"}}),
        true, false, true, false, "_bias");
    string_to_spv("flash_attn_f32_f16_bf16", "flash_attn_cm2.comp",
        merge_maps(fa_bf16_dict, {{"Q_TYPE", "float"}, {"D_TYPE", "float"}, {"D_TYPEV4", "vec4"}, {"FA_KV_ROWS_SHMEM", "1"}}),
        true, false, true, false, "_rows");

    std::map<std::string, std::string> base_dict = {{"FLOAT_TYPE", "float"}, {"FLOAT_TYPEV2", "vec2"}};
    // bf16 dst variants of the mat-vec shaders (same kernels, one F32->BF16 rounding at the store)
    const std::map<std::string, std::string> dmmv_bf16_dict = {{"DATA_D_BF16", "1"}, {"D_TYPE", "uint16_t"}};

    for (const auto& tname : type_names) {
        // mul mat vec
        std::string data_a_key = "DATA_A_" + to_uppercase(tname);
        std::string shader = (string_ends_with(tname, "_k") || string_starts_with(tname, "iq1_") || string_starts_with(tname, "iq2_") || string_starts_with(tname, "iq3_") || tname == "iq4_xs" || tname == "tq2_0" || tname == "tq1_0") ? "mul_mat_vec_" + tname + ".comp" : "mul_mat_vec.comp";

        // The MoE kernels, for every type with a dequantize4, which leaves out the ternary types.
        if (tname != "tq1_0" && tname != "tq2_0") {
            for (const std::string b_sfx : {"f32", "bf16"}) {
                for (const std::string d_sfx : {"f32", "bf16"}) {
                    std::map<std::string, std::string> dict = d_sfx == "f32" ? std::map<std::string, std::string>{{"D_TYPE", "float"}} : dmmv_bf16_dict;
                    dict[data_a_key] = "1";
                    if (b_sfx == "bf16") dict["DATA_B_BF16"] = "1";
                    const std::string name = "mul_mat_vec_moe_" + tname + "_" + b_sfx + "_" + d_sfx;
                    string_to_spv(name, "mul_mat_vec_moe.comp", merge_maps(base_dict, dict));
                    if (tname == "mxfp4" || tname == "nvfp4") {
                        dict["USE_OCP_FP4"] = "1";
                        string_to_spv(name + "_ocp", "mul_mat_vec_moe.comp", merge_maps(base_dict, dict));
                    }
                }
            }
        }

        auto const &dmmv_spv = [&](const std::string& b_sfx, const std::string& d_sfx, const std::string& sub_sfx,
                                   const std::map<std::string, std::string>& b_dict, bool id, const std::string& variant_suffix) {
            std::map<std::string, std::string> d_dict;
            if (d_sfx == "f32") {
                d_dict = {{"D_TYPE", "float"}};
            } else if (variant_suffix == "_native" && tname == "bf16") {
                d_dict = {{"DATA_D_BF16", "1"}, {"D_TYPE", "bfloat16_t"}};
            } else {
                d_dict = dmmv_bf16_dict;
            }
            std::map<std::string, std::string> dict = {{data_a_key, "1"}};
            if (id) dict["MUL_MAT_ID"] = "1";
            if (b_sfx == "f32") dict["MAT_VEC_BF16_INPUT"] = "1";
            if (variant_suffix == "_ocp") dict["USE_OCP_FP4"] = "1";
            if (variant_suffix == "_native") dict[tname == "f8_e4m3" ? "USE_NATIVE_FP8" : "USE_NATIVE_BF16"] = "1";
            std::map<std::string, std::string> sub_dict;
            if (sub_sfx == "_subgroup") sub_dict["USE_SUBGROUP_ADD"] = "1";
            if (sub_sfx == "_subgroup_no_shmem") sub_dict["USE_SUBGROUP_ADD_NO_SHMEM"] = "1";
            string_to_spv(std::string("mul_mat_vec") + (id ? "_id" : "") + "_" + tname + "_" + b_sfx + "_" + d_sfx + variant_suffix + sub_sfx, shader,
                          merge_maps(merge_maps(merge_maps(merge_maps(base_dict, d_dict), dict), b_dict), sub_dict));
        };

        for (const auto& [b_sfx, b_dict] : std::map<std::string, std::map<std::string, std::string>>{
                {"f32", {{"B_TYPE", "float"}, {"B_TYPEV2", "vec2"}, {"B_TYPEV4", "vec4"}}},
                {"f16", {{"B_TYPE", "float16_t"}, {"B_TYPEV2", "f16vec2"}, {"B_TYPEV4", "f16vec4"}}}}) {
            for (const auto& d_sfx : {"f32", "bf16"}) {
                for (const auto& sub_sfx : {"", "_subgroup", "_subgroup_no_shmem"}) {
                    dmmv_spv(b_sfx, d_sfx, sub_sfx, b_dict, false, "");
                    if (tname == "mxfp4" || tname == "nvfp4") {
                        dmmv_spv(b_sfx, d_sfx, sub_sfx, b_dict, false, "_ocp");
                    } else if (tname == "f8_e4m3" || tname == "bf16") {
                        dmmv_spv(b_sfx, d_sfx, sub_sfx, b_dict, false, "_native");
                    }
                }
            }
        }
        for (const auto& d_sfx : {"f32", "bf16"}) {
            for (const auto& sub_sfx : {"", "_subgroup", "_subgroup_no_shmem"}) {
                dmmv_spv("f32", d_sfx, sub_sfx, {{"B_TYPE", "float"}, {"B_TYPEV2", "vec2"}, {"B_TYPEV4", "vec4"}}, true, "");
                if (tname == "mxfp4" || tname == "nvfp4") {
                    dmmv_spv("f32", d_sfx, sub_sfx, {{"B_TYPE", "float"}, {"B_TYPEV2", "vec2"}, {"B_TYPEV4", "vec4"}}, true, "_ocp");
                } else if (tname == "f8_e4m3" || tname == "bf16") {
                    dmmv_spv("f32", d_sfx, sub_sfx, {{"B_TYPE", "float"}, {"B_TYPEV2", "vec2"}, {"B_TYPEV4", "vec4"}}, true, "_native");
                }
            }
        }

        if (has_mmvq_shader(tname)) {
            auto const &mmvq_spv = [&](const std::string& d_sfx, const std::string& sub_sfx, bool id) {
                std::map<std::string, std::string> d_dict = d_sfx == "f32" ? std::map<std::string, std::string>{{"D_TYPE", "float"}} : dmmv_bf16_dict;
                std::map<std::string, std::string> dict = {{data_a_key, "1"}, {"FLOAT_TYPEV2", "vec2"}, {"ACC_TYPE", "float"}, {"FLOAT_TYPE", "float"}};
                if (id) dict["MUL_MAT_ID"] = "1";
                if (sub_sfx == "_subgroup") dict["USE_SUBGROUP_ADD"] = "1";
                if (sub_sfx == "_subgroup_no_shmem") dict["USE_SUBGROUP_ADD_NO_SHMEM"] = "1";
                string_to_spv(std::string("mul_mat_vec") + (id ? "_id" : "") + "_" + tname + "_q8_1_" + d_sfx + sub_sfx, "mul_mat_vecq.comp",
                              merge_maps(merge_maps(base_dict, d_dict), dict));
            };
            for (const auto& d_sfx : {"f32", "bf16"}) {
                for (const auto& sub_sfx : {"", "_subgroup", "_subgroup_no_shmem"}) {
                    mmvq_spv(d_sfx, sub_sfx, false);
                    mmvq_spv(d_sfx, sub_sfx, true);
                }
            }
        }

        // Dequant shaders
        if (tname != "f16" && tname != "bf16") {
            string_to_spv("dequant_" + tname, "dequant_" + tname + ".comp", merge_maps(base_dict, {{data_a_key, "1"}, {"D_TYPE", "float16_t"}}));
            if (tname == "f8_e4m3") {
                string_to_spv("dequant_f8_e4m3_native", "dequant_f8_e4m3.comp", merge_maps(base_dict, {{data_a_key, "1"}, {"D_TYPE", "float16_t"}, {"USE_NATIVE_FP8", "1"}}));
            }
        }
        // Fused dequant+transpose variant for FA quant-KV (per-head-contiguous f16 scratch).
        // A single shader reuses the dequantize4()/get_dm() callbacks from
        // dequant_funcs.glsl; the transpose indexing lives only there.
        if (tname == "q8_0" || tname == "q4_0" || tname == "q5_1" || tname == "q5_0" ||
            tname == "q4_1" || tname == "iq4_nl" || tname == "f8_e4m3") {
            string_to_spv("dequant_" + tname + "_transpose", "dequant_transpose.comp", merge_maps(base_dict, {{data_a_key, "1"}}));
            if (tname == "f8_e4m3") {
                string_to_spv("dequant_f8_e4m3_transpose_native", "dequant_transpose.comp", merge_maps(base_dict, {{data_a_key, "1"}, {"USE_NATIVE_FP8", "1"}}));
            }
        }

        shader = (tname == "f32" || tname == "f16" || tname == "bf16" || tname == "f8_e4m3") ? "get_rows.comp" : "get_rows_quant.comp";

        // f32 and f16 rows can also be copied four values at a time
        std::map<std::string, std::string> vec4_f16_dst, vec4_f32_dst;
        if (tname == "f32" || tname == "f16") {
            const std::string a_vec4 = tname == "f32" ? "vec4" : "f16vec4";
            vec4_f16_dst = {{"A_TYPE_VEC4", a_vec4}, {"D_TYPE_VEC4", "f16vec4"}};
            vec4_f32_dst = {{"A_TYPE_VEC4", a_vec4}, {"D_TYPE_VEC4", "vec4"}};
        }
        if (tname == "f16") {
            string_to_spv("get_rows_" + tname, shader, merge_maps(merge_maps(base_dict, {{"TEMP_TYPE", "FLOAT_TYPE"}, {data_a_key, "1"}, {"B_TYPE", "int"}, {"D_TYPE", "float16_t"}, {"OPTIMIZATION_ERROR_WORKAROUND", "1"}}), vec4_f16_dst));
        } else {
            string_to_spv("get_rows_" + tname, shader, merge_maps(merge_maps(base_dict, {{"TEMP_TYPE", "FLOAT_TYPE"}, {data_a_key, "1"}, {"B_TYPE", "int"}, {"D_TYPE", "float16_t"}}), vec4_f16_dst));
        }
        string_to_spv("get_rows_" + tname + "_f32", shader, merge_maps(merge_maps(base_dict, {{"TEMP_TYPE", "FLOAT_TYPE"}, {data_a_key, "1"}, {"B_TYPE", "int"}, {"D_TYPE", "float"}}), vec4_f32_dst));
    }

    string_to_spv("get_rows_i32", "get_rows.comp", {{"TEMP_TYPE", "uint"}, {"A_TYPE", "uint"}, {"B_TYPE", "int"}, {"D_TYPE", "uint"}});

    // F32 or BF16 src1 and dst, F32 x F32 has no suffix
    const std::map<std::string, std::string> act_b_f32  = {{"B_TYPE", "float"}, {"B_TYPEV4", "vec4"}};
    const std::map<std::string, std::string> act_b_bf16 = {{"B_TYPE", "uint16_t"}, {"B_TYPEV4", "u16vec4"}, {"DATA_B_BF16", "1"}};
    const std::map<std::string, std::string> act_d_f32  = {{"D_TYPE", "float"}};
    const std::map<std::string, std::string> act_d_bf16 = {{"D_TYPE", "uint16_t"}, {"DATA_D_BF16", "1"}};
    const std::vector<std::pair<std::string, std::map<std::string, std::string>>> act_variants = {
        {"",           merge_maps(act_b_f32,  act_d_f32)},
        {"_f32_bf16",  merge_maps(act_b_f32,  act_d_bf16)},
        {"_bf16_f32",  merge_maps(act_b_bf16, act_d_f32)},
        {"_bf16_bf16", merge_maps(act_b_bf16, act_d_bf16)},
    };

    for (const auto & [act_sfx, act_dict] : act_variants) {
        const std::string sfx = act_sfx.empty() ? "_f32" : act_sfx;
        const auto dict = merge_maps(act_dict, {{"A_TYPE", "float16_t"}, {"A_TYPEV4", "f16vec4"}});
        string_to_spv("mul_mat_vec_p021_f16" + sfx + "_subgroup_add", "mul_mat_vec_p021.comp", merge_maps(dict, {{"USE_SUBGROUP_ADD", "1"}}));
        string_to_spv("mul_mat_vec_p021_f16" + sfx, "mul_mat_vec_p021.comp", dict);
        string_to_spv("mul_mat_vec_nc_f16" + sfx, "mul_mat_vec_nc.comp", dict);
    }

    // Norms
    string_to_spv("norm_f32", "norm.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("group_norm_f32", "group_norm.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
    for (bool use_subgroups : {false, true}) {
        const std::string suffix = use_subgroups ? "_subgroup" : "";
        const auto rms_dict = merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"C_TYPE", "float"}, {"D_TYPE", "float"}, {"USE_SUBGROUP_ADD", use_subgroups ? "1" : "0"}});
        const auto rms_bf16_dict = merge_maps(base_dict, {{"A_TYPE", "uint16_t"}, {"B_TYPE", "float"}, {"C_TYPE", "float"}, {"D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}, {"USE_SUBGROUP_ADD", use_subgroups ? "1" : "0"}});
        string_to_spv("rms_norm_f32" + suffix, "rms_norm.comp", rms_dict);
        string_to_spv("rms_norm_bf16" + suffix, "rms_norm.comp", rms_bf16_dict);
        string_to_spv("rms_norm_mul_add_f32" + suffix, "rms_norm.comp", merge_maps(rms_dict, {{"RMS_NORM_ADD_FUSION", "1"}}));
        string_to_spv("rms_norm_mul_add_bf16_f32" + suffix, "rms_norm.comp", merge_maps(rms_bf16_dict, {{"RMS_NORM_ADD_FUSION", "1"}}));
        string_to_spv("rms_norm_mul_add_bf16_bf16" + suffix, "rms_norm.comp", merge_maps({{"C_TYPE", "uint16_t"}, {"DATA_C_BF16", "1"}, {"RMS_NORM_ADD_FUSION", "1"}}, rms_bf16_dict));
        string_to_spv("rms_norm_set_rows_f32_f32" + suffix, "rms_norm.comp", merge_maps(rms_dict, {{"RMS_NORM_SET_ROWS_FUSION", "1"}}));
        string_to_spv("rms_norm_set_rows_f32_f16" + suffix, "rms_norm.comp", merge_maps({{"D_TYPE", "float16_t"}, {"RMS_NORM_SET_ROWS_FUSION", "1"}}, rms_dict)); // keep rms_dict last so 'merge_maps' overwrites the value for key 'D_TYPE'
        string_to_spv("rms_norm_mul_rope_f32_f32" + suffix, "rms_norm.comp", merge_maps(rms_dict, {{"ROPE_D_TYPE", "float"}, {"RMS_NORM_ROPE_FUSION", "1"}}));
        string_to_spv("rms_norm_mul_rope_f32_f16" + suffix, "rms_norm.comp", merge_maps(rms_dict, {{"ROPE_D_TYPE", "float16_t"}, {"RMS_NORM_ROPE_FUSION", "1"}}));
        // bf16 activations with an f32 weight: data_d is shared FLOAT_TYPE, the rope output is bf16 or an f16 KV row
        const auto rms_bf16_rope_dict = merge_maps(base_dict, {{"A_TYPE", "uint16_t"}, {"B_TYPE", "float"}, {"C_TYPE", "float"}, {"D_TYPE", "float"}, {"DATA_A_BF16", "1"}, {"USE_SUBGROUP_ADD", use_subgroups ? "1" : "0"}});
        string_to_spv("rms_norm_mul_rope_bf16_bf16" + suffix, "rms_norm.comp", merge_maps(rms_bf16_rope_dict, {{"ROPE_D_TYPE", "uint16_t"}, {"DATA_D_BF16", "1"}, {"RMS_NORM_ROPE_FUSION", "1"}}));
        string_to_spv("rms_norm_mul_rope_bf16_f16" + suffix, "rms_norm.comp", merge_maps(rms_bf16_rope_dict, {{"ROPE_D_TYPE", "float16_t"}, {"RMS_NORM_ROPE_FUSION", "1"}}));
    }
    string_to_spv("rms_norm_mul_add_partials_f32", "rms_norm_partials.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"RMS_NORM_ADD_FUSION", "1"}}));
    string_to_spv("rms_norm_partials_f32", "rms_norm_partials.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("rms_norm_back_f32", "rms_norm_back.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("l2_norm_f32", "l2_norm.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));

    string_to_spv("cpy_32", "copy.comp", {{"A_TYPE", "uint"}, {"D_TYPE", "uint"}});
    string_to_spv("cpy_f32_f16", "copy.comp", {{"A_TYPE", "float"}, {"D_TYPE", "float16_t"}});
    string_to_spv("cpy_16", "copy.comp", {{"A_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}});
    string_to_spv("cpy_f16_f32", "copy.comp", {{"A_TYPE", "float16_t"}, {"D_TYPE", "float"}, {"OPTIMIZATION_ERROR_WORKAROUND", "1"}});
    string_to_spv("cpy_f32_bf16","copy.comp", {{"A_TYPE", "float"}, {"D_TYPE", "uint16_t"}, {"DATA_D_BF16", "1"}});
    string_to_spv("cpy_bf16_f32","copy.comp", {{"A_TYPE", "uint16_t"}, {"D_TYPE", "float"}, {"DATA_A_BF16", "1"}});
    string_to_spv("cpy_bf16_f16","copy.comp", {{"A_TYPE", "uint16_t"}, {"D_TYPE", "float16_t"}, {"DATA_A_BF16", "1"}});
    string_to_spv("cpy_8", "copy.comp", {{"A_TYPE", "uint8_t"}, {"D_TYPE", "uint8_t"}});
    string_to_spv("cpy_f8_e4m3_f16", "copy.comp", {{"A_TYPE", "uint8_t"}, {"D_TYPE", "float16_t"}, {"DATA_A_F8_E4M3", "1"}});
    string_to_spv("cpy_f8_e4m3_f16_native", "copy.comp", {{"A_TYPE", "uint8_t"}, {"D_TYPE", "float16_t"}, {"DATA_A_F8_E4M3", "1"}, {"USE_NATIVE_FP8", "1"}});
    string_to_spv("contig_cpy_32", "contig_copy.comp", {{"A_TYPE", "uint"}, {"D_TYPE", "uint"}});
    string_to_spv("contig_cpy_f32_i32", "contig_copy.comp", {{"A_TYPE", "float"}, {"D_TYPE", "int"}});
    string_to_spv("contig_cpy_i32_f32", "contig_copy.comp", {{"A_TYPE", "int"}, {"D_TYPE", "float"}});
    string_to_spv("contig_cpy_f32_f16", "contig_copy.comp", {{"A_TYPE", "float"}, {"D_TYPE", "float16_t"}});
    string_to_spv("contig_cpy_16", "contig_copy.comp", {{"A_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}});
    string_to_spv("contig_cpy_f16_f32", "contig_copy.comp", {{"A_TYPE", "float16_t"}, {"D_TYPE", "float"}, {"OPTIMIZATION_ERROR_WORKAROUND", "1"}});
    string_to_spv("contig_cpy_f32_bf16","contig_copy.comp",{{"A_TYPE", "float"}, {"D_TYPE", "uint16_t"}, {"DATA_D_BF16", "1"}});
    string_to_spv("contig_cpy_bf16_f32","contig_copy.comp",{{"A_TYPE", "uint16_t"}, {"D_TYPE", "float"}, {"DATA_A_BF16", "1"}});
    string_to_spv("contig_cpy_bf16_f16","contig_copy.comp",{{"A_TYPE", "uint16_t"}, {"D_TYPE", "float16_t"}, {"DATA_A_BF16", "1"}});
    string_to_spv("contig_cpy_8", "contig_copy.comp", {{"A_TYPE", "uint8_t"}, {"D_TYPE", "uint8_t"}});
    string_to_spv("contig_cpy_f8_e4m3_f16", "contig_copy.comp", {{"A_TYPE", "uint8_t"}, {"D_TYPE", "float16_t"}, {"DATA_A_F8_E4M3", "1"}});
    string_to_spv("contig_cpy_f8_e4m3_f16_native", "contig_copy.comp", {{"A_TYPE", "uint8_t"}, {"D_TYPE", "float16_t"}, {"DATA_A_F8_E4M3", "1"}, {"USE_NATIVE_FP8", "1"}});
    string_to_spv("cpy_f32_i32", "copy.comp", {{"A_TYPE", "float"}, {"D_TYPE", "int"}});
    string_to_spv("cpy_i32_f32", "copy.comp", {{"A_TYPE", "int"}, {"D_TYPE", "float"}});

    string_to_spv("cpy_transpose_16", "copy_transpose.comp", {{"A_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}, {"SH_TYPE", "uint"}});
    string_to_spv("cpy_transpose_32", "copy_transpose.comp", {{"A_TYPE", "uint"}, {"D_TYPE", "uint"}, {"SH_TYPE", "uint"}});
    string_to_spv("cpy_transpose_f32_f16", "copy_transpose.comp", {{"A_TYPE", "float"}, {"D_TYPE", "float16_t"}, {"SH_TYPE", "float"}});
    string_to_spv("cpy_transpose_02_16", "copy_transpose_02.comp", {{"A_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}});
    string_to_spv("cpy_transpose_02_32", "copy_transpose_02.comp", {{"A_TYPE", "uint"}, {"D_TYPE", "uint"}});

    for (std::string t : {"q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl"}) {
        string_to_spv("cpy_f32_" + t, "copy_to_quant.comp", {{"DATA_A_" + to_uppercase(t), "1"}, {"S_TYPE", "float"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});
        string_to_spv("cpy_" + t + "_f32", "copy_from_quant.comp", {{"DATA_A_" + to_uppercase(t), "1"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});
    }

    for (auto src : {std::pair{"f32", "float"}, std::pair{"f16", "float16_t"}, std::pair{"bf16", "uint16_t"}}) {
        for (std::string dst : {"f32", "f16", "bf16", "q1_0", "q2_0", "q4_0", "q4_1", "q5_0", "q5_1", "q8_0", "iq4_nl", "f8_e4m3"}) {
            std::map<std::string, std::string> sr_dict = {{"SET_ROWS", "1"}, {"DATA_A_" + to_uppercase(dst), "1"}, {"S_TYPE", src.second}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}};
            if (std::string(src.first) == "bf16") {
                sr_dict["DATA_S_BF16"] = "1";
            }
            string_to_spv("set_rows_" + std::string(src.first) + "_" + dst + "_i32", "copy_to_quant.comp", merge_maps(sr_dict, {{"B_TYPE", "uint"}, {"B_SIZE", "32"}}));
            string_to_spv("set_rows_" + std::string(src.first) + "_" + dst + "_i64", "copy_to_quant.comp", merge_maps(sr_dict, {{"B_TYPE", "uvec2"}, {"B_SIZE", "64"}}));
            if (dst == "f8_e4m3") {
                string_to_spv("set_rows_" + std::string(src.first) + "_" + dst + "_i32_native", "copy_to_quant.comp", merge_maps(sr_dict, {{"B_TYPE", "uint"}, {"B_SIZE", "32"}, {"USE_NATIVE_FP8", "1"}}));
                string_to_spv("set_rows_" + std::string(src.first) + "_" + dst + "_i64_native", "copy_to_quant.comp", merge_maps(sr_dict, {{"B_TYPE", "uvec2"}, {"B_SIZE", "64"}, {"USE_NATIVE_FP8", "1"}}));
            }
        }
    }

    auto get_type_str = [](bool f16) {
        return f16 ? "float16_t" : "float";
    };
    auto get_suffix = [](bool src0_f16, bool src1_f16, bool dst_f16) {
        std::string s;
        s += std::string(src0_f16 ? "_f16" : "_f32");
        s += std::string(src1_f16 ? "_f16" : "_f32");
        s += std::string(dst_f16 ? "_f16" : "_f32");
        return s;
    };
    for (std::string op : {"add", "sub", "mul", "div", "add_rms", }) {
    for (auto src0_f16 : {false, true}) {
    for (auto src1_f16 : {false, true}) {
    for (auto dst_f16  : {false, true}) {
        auto source = op == "add_rms" ? std::string("add") : op;
        auto name = op + get_suffix(src0_f16, src1_f16, dst_f16);
        auto add_rms = op == "add_rms" ? "1" : "0";
        string_to_spv(name.c_str(), source + ".comp", {{"A_TYPE", get_type_str(src0_f16)}, {"B_TYPE", get_type_str(src1_f16)}, {"D_TYPE", get_type_str(dst_f16)}, {"FLOAT_TYPE", "float"}, {"ADD_RMS" , add_rms}});
    }
    }
    }
    }
    for (std::string op : {"add", "sub", "mul", "div"}) {
        string_to_spv(op + "_bf16_f32_bf16", op + ".comp", {{"A_TYPE", "uint16_t"}, {"B_TYPE", "float"}, {"D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}, {"FLOAT_TYPE", "float"}, {"ADD_RMS" , "0"}});
        string_to_spv(op + "_bf16_bf16_bf16", op + ".comp", {{"A_TYPE", "uint16_t"}, {"B_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_B_BF16", "1"}, {"DATA_D_BF16", "1"}, {"FLOAT_TYPE", "float"}, {"ADD_RMS" , "0"}});
    }

    string_to_spv("sub_f32", "sub.comp", {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});

    string_to_spv("acc_f32", "acc.comp", {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});

    string_to_spv("split_k_reduce", "mul_mat_split_k_reduce.comp", {});
    string_to_spv("stream_k_fixup", "mul_mat_stream_k_fixup.comp", {});
    string_to_spv("split_k_reduce_fp8", "mul_mat_split_k_reduce.comp", {{"FP8_ACTIVATIONS", "1"}});
    string_to_spv("stream_k_fixup_fp8", "mul_mat_stream_k_fixup.comp", {{"FP8_ACTIVATIONS", "1"}});
    string_to_spv("split_k_reduce_bf16", "mul_mat_split_k_reduce.comp", {{"DATA_D_BF16", "1"}, {"D_TYPE", "uint16_t"}});
    string_to_spv("stream_k_fixup_bf16", "mul_mat_stream_k_fixup.comp", {{"DATA_D_BF16", "1"}, {"D_TYPE", "uint16_t"}});
    string_to_spv("split_k_reduce_bf16_native", "mul_mat_split_k_reduce.comp", {{"DATA_D_BF16", "1"}, {"D_TYPE", "bfloat16_t"}, {"USE_NATIVE_BF16", "1"}});
    string_to_spv("stream_k_fixup_bf16_native", "mul_mat_stream_k_fixup.comp", {{"DATA_D_BF16", "1"}, {"D_TYPE", "bfloat16_t"}, {"USE_NATIVE_BF16", "1"}});
    string_to_spv("split_k_reduce_fp8_bf16", "mul_mat_split_k_reduce.comp", {{"DATA_D_BF16", "1"}, {"FP8_ACTIVATIONS", "1"}, {"D_TYPE", "uint16_t"}});
    string_to_spv("stream_k_fixup_fp8_bf16", "mul_mat_stream_k_fixup.comp", {{"DATA_D_BF16", "1"}, {"FP8_ACTIVATIONS", "1"}, {"D_TYPE", "uint16_t"}});
    string_to_spv("split_k_reduce_fp8_bf16_native", "mul_mat_split_k_reduce.comp", {{"DATA_D_BF16", "1"}, {"FP8_ACTIVATIONS", "1"}, {"D_TYPE", "bfloat16_t"}, {"USE_NATIVE_BF16", "1"}});
    string_to_spv("stream_k_fixup_fp8_bf16_native", "mul_mat_stream_k_fixup.comp", {{"DATA_D_BF16", "1"}, {"FP8_ACTIVATIONS", "1"}, {"D_TYPE", "bfloat16_t"}, {"USE_NATIVE_BF16", "1"}});
    string_to_spv("fa_split_k_reduce", "flash_attn_split_k_reduce.comp", {});

    string_to_spv("fa_mask_opt", "flash_attn_mask_opt.comp", {});

    string_to_spv("fa_decode_ph1", "flash_attn_decode_phase_1.comp", {}, true, true, false, false);
    string_to_spv("fa_decode_ph2", "flash_attn_decode_phase_2.comp", {}, true, true, false, false);
    string_to_spv("fa_decode_ph1", "flash_attn_decode_phase_1.comp", {{"KV_ROWS", "1"}}, true, true, false, false, "_rows");
    string_to_spv("fa_decode_ph2", "flash_attn_decode_phase_2.comp", {{"KV_ROWS", "1"}}, true, true, false, false, "_rows");
    string_to_spv("fa_decode_ph1_q8_0", "flash_attn_decode_phase_1.comp", {{"KV_Q8_0", "1"}}, true, true, false, false);
    string_to_spv("fa_decode_ph2_q8_0", "flash_attn_decode_phase_2.comp", {{"KV_Q8_0", "1"}}, true, true, false, false);
    string_to_spv("fa_decode_ph1_q4_0", "flash_attn_decode_phase_1.comp", {{"KV_Q4_0", "1"}}, true, true, false, false);
    string_to_spv("fa_decode_ph2_q4_0", "flash_attn_decode_phase_2.comp", {{"KV_Q4_0", "1"}}, true, true, false, false);
    string_to_spv("fa_prefill", "flash_attn_prefill.comp", {}, true, true, false, false);

    string_to_spv("fa_sparse_compact", "flash_attn_sparse_compact.comp", {});
    string_to_spv("fa_sparse_compact_subgroup", "flash_attn_sparse_compact.comp", {{"USE_SUBGROUPS", "1"}});
    string_to_spv("fa_kv_rows_copy", "flash_attn_kv_rows_copy.comp", {});

    string_to_spv("quantize_q8_1", "quantize_q8_1.comp", {});
    string_to_spv("quantize_q8_1_subgroup", "quantize_q8_1.comp", {{"USE_SUBGROUPS", "1"}});

    string_to_spv("quantize_q8_1_x4", "quantize_q8_1.comp", {{"QBLOCK_X4", "1"}});
    string_to_spv("quantize_q8_1_x4_subgroup", "quantize_q8_1.comp", {{"QBLOCK_X4", "1"}, {"USE_SUBGROUPS", "1"}});
    string_to_spv("quantize_q8_1_bf16_x4", "quantize_q8_1.comp", {{"QBLOCK_X4", "1"}, {"DATA_A_BF16", "1"}});
    string_to_spv("quantize_q8_1_bf16_x4_subgroup", "quantize_q8_1.comp", {{"QBLOCK_X4", "1"}, {"USE_SUBGROUPS", "1"}, {"DATA_A_BF16", "1"}});
    string_to_spv("quantize_q8_1_bf16_x4_native", "quantize_q8_1.comp", {{"QBLOCK_X4", "1"}, {"DATA_A_BF16", "1"}, {"USE_NATIVE_BF16", "1"}});
    string_to_spv("quantize_q8_1_bf16_x4_native_subgroup", "quantize_q8_1.comp", {{"QBLOCK_X4", "1"}, {"USE_SUBGROUPS", "1"}, {"DATA_A_BF16", "1"}, {"USE_NATIVE_BF16", "1"}});

    string_to_spv("matmul_f8_e4m3_f8_e4m3", "mul_mm_f8_cm1.comp", {}, true, true);
    string_to_spv("matmul_f8_e4m3_f8_e4m3", "mul_mm_f8_cm1.comp", {{"D_TYPE", "uint16_t"}, {"DATA_D_BF16", "1"}}, true, true, false, false, "_bf16");
    string_to_spv("matmul_id_f8_e4m3_f8_e4m3", "mul_mm_f8_cm1.comp", {{"MUL_MAT_ID", "1"}}, true, true);
    string_to_spv("matmul_id_f8_e4m3_f8_e4m3", "mul_mm_f8_cm1.comp", {{"MUL_MAT_ID", "1"}, {"D_TYPE", "uint16_t"}, {"DATA_D_BF16", "1"}}, true, true, false, false, "_bf16");
    string_to_spv("matmul_f8_e4m3_f8_e4m3", "mul_mm_cm2.comp", {{"DATA_A_F8_E4M3", "1"}, {"DATA_B_F8_E4M3", "1"}, {"ACC_TYPE", "float"}, {"ACC_TYPEV2", "vec2"}, {"ACC_TYPE_VEC4", "vec4"}, {"LOAD_VEC_A", "1"}, {"B_TYPE", "uvec4"}, {"B_TYPE_SCALAR", "uint8_t"}, {"B_TYPEV4", "uvec4"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}, {"FLOAT_TYPEV2", "vec2"}, {"FLOAT_TYPEV4", "vec4"}, {"FLOAT_TYPEV8", "mat2x4"}}, true, false, true);
    string_to_spv("matmul_f8_e4m3_f8_e4m3", "mul_mm_cm2.comp", {{"DATA_A_F8_E4M3", "1"}, {"DATA_B_F8_E4M3", "1"}, {"ACC_TYPE", "float"}, {"ACC_TYPEV2", "vec2"}, {"ACC_TYPE_VEC4", "vec4"}, {"LOAD_VEC_A", "1"}, {"B_TYPE", "uvec4"}, {"B_TYPE_SCALAR", "uint8_t"}, {"B_TYPEV4", "uvec4"}, {"D_TYPE", "uint16_t"}, {"DATA_D_BF16", "1"}, {"FLOAT_TYPE", "float"}, {"FLOAT_TYPEV2", "vec2"}, {"FLOAT_TYPEV4", "vec4"}, {"FLOAT_TYPEV8", "mat2x4"}}, true, false, true, false, "_bf16");
    string_to_spv("matmul_id_f8_e4m3_f8_e4m3", "mul_mm_cm2.comp", {{"DATA_A_F8_E4M3", "1"}, {"DATA_B_F8_E4M3", "1"}, {"ACC_TYPE", "float"}, {"ACC_TYPEV2", "vec2"}, {"ACC_TYPE_VEC4", "vec4"}, {"MUL_MAT_ID", "1"}, {"LOAD_VEC_A", "1"}, {"B_TYPE", "floate4m3_t"}, {"B_TYPE_SCALAR", "uint8_t"}, {"B_TYPEV4", "fe4m3vec4"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}, {"FLOAT_TYPEV2", "vec2"}, {"FLOAT_TYPEV4", "vec4"}, {"FLOAT_TYPEV8", "mat2x4"}}, true, false, true);
    string_to_spv("matmul_id_f8_e4m3_f8_e4m3", "mul_mm_cm2.comp", {{"DATA_A_F8_E4M3", "1"}, {"DATA_B_F8_E4M3", "1"}, {"ACC_TYPE", "float"}, {"ACC_TYPEV2", "vec2"}, {"ACC_TYPE_VEC4", "vec4"}, {"MUL_MAT_ID", "1"}, {"LOAD_VEC_A", "1"}, {"B_TYPE", "floate4m3_t"}, {"B_TYPE_SCALAR", "uint8_t"}, {"B_TYPEV4", "fe4m3vec4"}, {"D_TYPE", "uint16_t"}, {"DATA_D_BF16", "1"}, {"FLOAT_TYPE", "float"}, {"FLOAT_TYPEV2", "vec2"}, {"FLOAT_TYPEV4", "vec4"}, {"FLOAT_TYPEV8", "mat2x4"}}, true, false, true, false, "_bf16");
    string_to_spv("quantize_f8_e4m3_f32", "quantize_f8_e4m3.comp", {{"A_TYPE", "float"}, {"A_TYPEV4", "vec4"}});
    string_to_spv("quantize_f8_e4m3_f16", "quantize_f8_e4m3.comp", {{"A_TYPE", "float16_t"}, {"A_TYPEV4", "f16vec4"}, {"DATA_A_F16", "1"}});
    string_to_spv("quantize_f8_e4m3_bf16", "quantize_f8_e4m3.comp", {{"A_TYPE", "bfloat16_t"}, {"A_TYPEV4", "bf16vec4"}, {"DATA_A_BF16", "1"}});

    string_to_spv("mul_f32", "mul.comp", {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});

    string_to_spv("div_f32", "div.comp", {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});

    string_to_spv("repeat_i32", "repeat.comp", {{"A_TYPE", "int32_t"}, {"D_TYPE", "int32_t"}});
    string_to_spv("repeat_back_f32", "repeat_back.comp", {{"A_TYPE", "float"}, {"D_TYPE", "float"}});
    string_to_spv("get_rows_back_f32", "get_rows_back.comp", {{"A_TYPE", "float"}, {"B_TYPE", "int"}, {"D_TYPE", "float"}});

    string_to_spv("repeat_i16", "repeat.comp", {{"A_TYPE", "int16_t"}, {"D_TYPE", "int16_t"}});

    string_to_spv("mul_mat_scale_f32", "mul_mat_scale.comp", {});

    string_to_spv("pad_f32", "pad.comp", {{"A_TYPE", "float"}, {"D_TYPE", "float"}});
    string_to_spv("pad_reflect_1d_f32", "pad_reflect_1d.comp", {{"A_TYPE", "float"}, {"D_TYPE", "float"}});

    string_to_spv("concat_i8", "concat.comp", {{"A_TYPE", "uint8_t"}, {"B_TYPE", "uint8_t"}, {"D_TYPE", "uint8_t"}});
    string_to_spv("concat_i16", "concat.comp", {{"A_TYPE", "uint16_t"}, {"B_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}});
    string_to_spv("concat_i32", "concat.comp", {{"A_TYPE", "uint"}, {"B_TYPE", "uint"}, {"D_TYPE", "uint"}});
    string_to_spv("concat_i64", "concat.comp", {{"A_TYPE", "uvec2"}, {"B_TYPE", "uvec2"}, {"D_TYPE", "uvec2"}});
    string_to_spv("concat_transpose_i8", "concat_transpose.comp", {{"A_TYPE", "uint8_t"}, {"B_TYPE", "uint8_t"}, {"D_TYPE", "uint8_t"}});
    string_to_spv("concat_transpose_i16", "concat_transpose.comp", {{"A_TYPE", "uint16_t"}, {"B_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}});
    string_to_spv("concat_transpose_i32", "concat_transpose.comp", {{"A_TYPE", "uint"}, {"B_TYPE", "uint"}, {"D_TYPE", "uint"}});

    string_to_spv("upscale_f32", "upscale.comp", {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}});

    const std::vector<std::pair<std::string, std::map<std::string, std::string>>> float_types = {
        {"f32",  {{"A_TYPE", "float"},     {"D_TYPE", "float"}}},
        {"f16",  {{"A_TYPE", "float16_t"}, {"D_TYPE", "float16_t"}}},
        {"bf16", {{"A_TYPE", "uint16_t"},  {"D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}}},
    };
    for (const auto & [t, dict] : float_types) {
        for (const std::string op : {"exp", "expm1", "gelu", "gelu_erf", "gelu_quick", "silu", "relu", "sqr", "sqrt", "sin",
                                     "cos", "clamp", "leaky_relu", "neg", "tanh", "sigmoid", "hardsigmoid", "hardswish", "abs",
                                     "elu", "xielu", "sgn", "softplus", "step", "round", "ceil", "floor", "trunc"}) {
            string_to_spv(op + "_" + t, "unary.comp", merge_maps(dict, {{"OP", "op_" + op}}));
        }
        for (const std::string op : {"geglu", "reglu", "swiglu", "swiglu_oai", "swiglu_clamp", "geglu_erf", "geglu_quick"}) {
            string_to_spv(op + "_" + t, op + ".comp", dict);
        }
        string_to_spv("log_" + t, "log.comp", dict);
        string_to_spv("scale_" + t, "scale.comp", merge_maps(dict, {{"FLOAT_TYPE", "float"}}));

        auto mul_dict = merge_maps(dict, {{"B_TYPE", dict.at("A_TYPE")}, {"FLOAT_TYPE", "float"}, {"UNARY_MUL_FUSION", "1"}});
        if (t == "bf16") {
            mul_dict["DATA_B_BF16"] = "1";
        }
        for (const std::string op : {"gelu", "sigmoid", "silu", "softplus"}) {
            string_to_spv(op + "_mul_" + t, "unary.comp", merge_maps(mul_dict, {{"OP", "op_" + op}}));
        }
    }

    string_to_spv("tri_16",         "tri.comp",         {{"A_TYPE", "uint16_t"},    {"D_TYPE", "uint16_t"}});
    string_to_spv("tri_32",         "tri.comp",         {{"A_TYPE", "uint"},        {"D_TYPE", "uint"}});
    string_to_spv("diag_16",        "diag.comp",        {{"A_TYPE", "uint16_t"},    {"D_TYPE", "uint16_t"}});
    string_to_spv("diag_32",        "diag.comp",        {{"A_TYPE", "uint"},        {"D_TYPE", "uint"}});

    string_to_spv("add1_f16_f16",   "add1.comp",        {{"A_TYPE", "float16_t"},   {"B_TYPE", "float16_t"}, {"D_TYPE", "float16_t"}, {"FLOAT_TYPE", "float"}});
    string_to_spv("add1_f16_f32",   "add1.comp",        {{"A_TYPE", "float16_t"},   {"B_TYPE", "float"}, {"D_TYPE", "float16_t"}, {"FLOAT_TYPE", "float"}});
    string_to_spv("add1_f32_f32",   "add1.comp",        {{"A_TYPE", "float"},       {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});
    string_to_spv("arange_f32",     "arange.comp",      {{"A_TYPE", "float"},       {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});
    string_to_spv("fill_f32",       "fill.comp",        {{"D_TYPE", "float"},       {"FLOAT_TYPE", "float"}});
    string_to_spv("fill_f16",       "fill.comp",        {{"D_TYPE", "float16_t"},   {"FLOAT_TYPE", "float"}});
    string_to_spv("fill_bf16",      "fill.comp",        {{"D_TYPE", "uint16_t"},    {"FLOAT_TYPE", "float"}, {"DATA_D_BF16", "1"}});
    string_to_spv("sleep",          "sleep.comp",       {});

    string_to_spv("silu_back_f32",  "silu_back.comp",   {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}});

    string_to_spv("soft_max_f32", "soft_max.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("soft_max_f32_f16", "soft_max.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float16_t"}, {"D_TYPE", "float"}}));
    string_to_spv("soft_max_short_f32", "soft_max_short.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("soft_max_short_f32_f16", "soft_max_short.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float16_t"}, {"D_TYPE", "float"}}));
    string_to_spv("soft_max_back_f32", "soft_max_back.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));

    string_to_spv("soft_max_large1_f32", "soft_max_large1.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("soft_max_large2_f32", "soft_max_large2.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("soft_max_large3_f32", "soft_max_large3.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("soft_max_large1_f32_f16", "soft_max_large1.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float16_t"}, {"D_TYPE", "float"}}));
    string_to_spv("soft_max_large2_f32_f16", "soft_max_large2.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float16_t"}, {"D_TYPE", "float"}}));
    string_to_spv("soft_max_large3_f32_f16", "soft_max_large3.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float16_t"}, {"D_TYPE", "float"}}));

    string_to_spv("rope_norm_f32", "rope_norm.comp", {{"A_TYPE", "float"}, {"ROPE_D_TYPE", "float"}});
    string_to_spv("rope_norm_f16", "rope_norm.comp", {{"A_TYPE", "float16_t"}, {"ROPE_D_TYPE", "float16_t"}});
    string_to_spv("rope_norm_f32_f16", "rope_norm.comp", {{"A_TYPE", "float"}, {"ROPE_D_TYPE", "float16_t"}});

    string_to_spv("rope_neox_f32", "rope_neox.comp", {{"A_TYPE", "float"}, {"ROPE_D_TYPE", "float"}});
    string_to_spv("rope_neox_f16", "rope_neox.comp", {{"A_TYPE", "float16_t"}, {"ROPE_D_TYPE", "float16_t"}});
    string_to_spv("rope_neox_f32_f16", "rope_neox.comp", {{"A_TYPE", "float"}, {"ROPE_D_TYPE", "float16_t"}});

    string_to_spv("rope_multi_f32", "rope_multi.comp", {{"A_TYPE", "float"}, {"ROPE_D_TYPE", "float"}});
    string_to_spv("rope_multi_f16", "rope_multi.comp", {{"A_TYPE", "float16_t"}, {"ROPE_D_TYPE", "float16_t"}});
    string_to_spv("rope_multi_f32_f16", "rope_multi.comp", {{"A_TYPE", "float"}, {"ROPE_D_TYPE", "float16_t"}});

    string_to_spv("rope_norm_bf16", "rope_norm.comp", {{"A_TYPE", "uint16_t"}, {"ROPE_D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}});
    string_to_spv("rope_neox_bf16", "rope_neox.comp", {{"A_TYPE", "uint16_t"}, {"ROPE_D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}});
    string_to_spv("rope_multi_bf16", "rope_multi.comp", {{"A_TYPE", "uint16_t"}, {"ROPE_D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}});
    string_to_spv("rope_vision_bf16", "rope_vision.comp", {{"A_TYPE", "uint16_t"}, {"ROPE_D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}});
    // bf16 input, f16 KV cache written by the fused rope + set_rows
    string_to_spv("rope_norm_bf16_f16", "rope_norm.comp", {{"A_TYPE", "uint16_t"}, {"ROPE_D_TYPE", "float16_t"}, {"DATA_A_BF16", "1"}});
    string_to_spv("rope_neox_bf16_f16", "rope_neox.comp", {{"A_TYPE", "uint16_t"}, {"ROPE_D_TYPE", "float16_t"}, {"DATA_A_BF16", "1"}});
    string_to_spv("rope_multi_bf16_f16", "rope_multi.comp", {{"A_TYPE", "uint16_t"}, {"ROPE_D_TYPE", "float16_t"}, {"DATA_A_BF16", "1"}});

    string_to_spv("rope_vision_f32", "rope_vision.comp", {{"A_TYPE", "float"}, {"ROPE_D_TYPE", "float"}});
    string_to_spv("rope_vision_f16", "rope_vision.comp", {{"A_TYPE", "float16_t"}, {"ROPE_D_TYPE", "float16_t"}});

    string_to_spv("argsort_f32", "argsort.comp", {{"A_TYPE", "float"}});
    string_to_spv("argsort_large_f32", "argsort_large.comp", {{"A_TYPE", "float"}});

    string_to_spv("topk_argsort_f32", "topk_argsort.comp", {{"A_TYPE", "float"}});
    string_to_spv("topk_nary_search_f32", "topk_nary_search.comp", {{"A_TYPE", "float"}});
    string_to_spv("topk_radix_select_f32", "topk_radix_select.comp", {{"A_TYPE", "float"}});
    string_to_spv("topk_radix_select_f32_subgroup", "topk_radix_select.comp", {{"A_TYPE", "float"}, {"USE_SUBGROUPS", "1"}});

    string_to_spv("argmax_f32", "argmax.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "int"}}));
    string_to_spv("sum_rows_f32", "sum_rows.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("sum_rows_short_f32", "sum_rows_short.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("cross_entropy_loss_f32", "cross_entropy_loss.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("cross_entropy_loss_back_f32", "cross_entropy_loss_back.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));
    for (std::string t : {"f32", "f16", "bf16", "f8_e4m3"}) {
        for (const auto & [act_sfx, act_dict] : act_variants) {
            string_to_spv("mul_mat_small_k_" + t + act_sfx, "mul_mat_small_k.comp", merge_maps(act_dict, {{"DATA_A_" + to_uppercase(t), "1"}, {"FLOAT_TYPE", "float"}}));
        }
    }
    for (const auto & [a_sfx, a_dict] : std::map<std::string, std::map<std::string, std::string>>{
            {"_f32", {{"A_TYPE", "float"}}}, {"_f16", {{"A_TYPE", "float16_t"}}}, {"_bf16", {{"A_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}}}}) {
        for (bool d_bf16 : {false, true}) {
            const std::string sfx = a_sfx + (d_bf16 ? "_bf16" : "");
            const auto dict = merge_maps(a_dict, d_bf16 ? act_d_bf16 : act_d_f32);
            string_to_spv("fwht" + sfx, "fwht.comp", dict);
            string_to_spv("fwht_shmem" + sfx, "fwht.comp", merge_maps(dict, {{"FWHT_SHMEM", "1"}}));
        }
    }
    string_to_spv("count_equal_i32", "count_equal.comp", merge_maps(base_dict, {{"A_TYPE", "int"}, {"B_TYPE", "int"}, {"D_TYPE", "int"}}));
    string_to_spv("dsv4_hc_comb_f32", "dsv4_hc_comb.comp", {});
    string_to_spv("dsv4_hc_pre_f32",   "dsv4_hc_pre.comp",  {{"A_TYPE", "float"}, {"D_TYPE", "float"}});
    string_to_spv("dsv4_hc_pre_bf16",  "dsv4_hc_pre.comp",  {{"A_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}});
    string_to_spv("dsv4_hc_post_f32",  "dsv4_hc_post.comp", {{"A_TYPE", "float"}, {"D_TYPE", "float"}});
    string_to_spv("dsv4_hc_post_bf16", "dsv4_hc_post.comp", {{"A_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}});
    string_to_spv("top_k_mask_f16", "top_k_mask.comp", {{"MASK_TYPE", "uint16_t"}});
    string_to_spv("top_k_mask_f32", "top_k_mask.comp", {{"MASK_TYPE", "uint"}});
    string_to_spv("top_k_rows_i32", "top_k_rows.comp", {{"OUT_TYPE", "int"}, {"IS_LIST", "1"}});
    string_to_spv("top_k_rows_f16", "top_k_rows.comp", {{"OUT_TYPE", "uint16_t"}, {"IS_LIST", "0"}});
    string_to_spv("top_k_rows_f32", "top_k_rows.comp", {{"OUT_TYPE", "uint"}, {"IS_LIST", "0"}});
    string_to_spv("cumsum_f32", "cumsum.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("cumsum_multipass1_f32", "cumsum_multipass1.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("cumsum_multipass2_f32", "cumsum_multipass2.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));

    string_to_spv("count_experts", "count_experts.comp", merge_maps(base_dict, {{"DST_TYPE", "float"}}));
    string_to_spv("count_experts_subgroup", "count_experts.comp", merge_maps(base_dict, {{"DST_TYPE", "float"}, {"USE_SUBGROUPS", "1"}}));
    string_to_spv("count_experts_bf16", "count_experts.comp", merge_maps(base_dict, {{"DST_TYPE", "uint16_t"}}));
    string_to_spv("count_experts_subgroup_bf16", "count_experts.comp", merge_maps(base_dict, {{"DST_TYPE", "uint16_t"}, {"USE_SUBGROUPS", "1"}}));

    string_to_spv("cache_assign",   "cache_assign.comp", {});
    string_to_spv("cache_book",     "cache_book.comp",   {});
    string_to_spv("cache_fill_v4",  "cache_fill.comp",   {{"UNIT", "uvec4"}, {"UNIT_SIZE", "16"}});
    string_to_spv("cache_fill_u32", "cache_fill.comp",   {{"UNIT", "uint"},  {"UNIT_SIZE", "4"}});
    string_to_spv("host_call",      "host_call.comp",    {});
    string_to_spv("host_add_v4",    "host_add.comp",     {{"UNIT", "vec4"},  {"UNIT_SIZE", "16"}});
    string_to_spv("host_add_f32",   "host_add.comp",     {{"UNIT", "float"}, {"UNIT_SIZE", "4"}});

    for (std::string dim_str : {"", "_3d"}) {
        for (bool bda : {false, true}) {
            std::string bda_str = bda ? "_bda" : "";
            std::string bda_def = bda ? "1" : "0";
            string_to_spv("im2col" + dim_str + "_f32" + bda_str, "im2col" + dim_str + ".comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}, {"D_SIZE", "4"}, {"BDA", bda_def}}));
            string_to_spv("im2col" + dim_str + "_f32_f16" + bda_str, "im2col" + dim_str + ".comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float16_t"}, {"D_SIZE", "2"}, {"BDA", bda_def}}));
        }
    }

    string_to_spv("out_prod_f32", "out_prod.comp", {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}});

    string_to_spv("timestep_embedding_f32", "timestep_embedding.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));

    string_to_spv("conv_transpose_1d_f32", "conv_transpose_1d.comp", {{"A_TYPE", "float"},  {"B_TYPE", "float"}, {"D_TYPE", "float"}});
    string_to_spv("col2im_1d_f32",  "col2im_1d.comp", {{"DATA_A_F32", "1"},  {"A_TYPE", "float"},     {"D_TYPE", "float"}});
    string_to_spv("col2im_1d_f16",  "col2im_1d.comp", {{"DATA_A_F16", "1"},  {"A_TYPE", "float16_t"}, {"D_TYPE", "float16_t"}});
    string_to_spv("col2im_1d_bf16", "col2im_1d.comp", {{"DATA_A_BF16", "1"}, {"A_TYPE", "uint16_t"},  {"D_TYPE", "uint16_t"}});

    string_to_spv("snake_f32",  "snake.comp", {{"DATA_A_F32", "1"},  {"A_TYPE", "float"},     {"D_TYPE", "float"}});
    string_to_spv("snake_f16",  "snake.comp", {{"DATA_A_F16", "1"},  {"A_TYPE", "float16_t"}, {"D_TYPE", "float16_t"}});
    string_to_spv("snake_bf16", "snake.comp", {{"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}, {"A_TYPE", "uint16_t"},  {"D_TYPE", "uint16_t"}});

    string_to_spv("pool1d_f32", "pool1d.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("pool1d_subgroup_f32", "pool1d.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}, {"USE_SUBGROUP", "1"}}));
    string_to_spv("pool2d_f32", "pool2d.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));
    string_to_spv("pool2d_subgroup_f32", "pool2d.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}, {"USE_SUBGROUP", "1"}}));

    string_to_spv("rwkv_wkv6_f32", "wkv6.comp", merge_maps(base_dict, {{"A_TYPE", "float"}}));

    string_to_spv("gated_linear_attn_f32", "gla.comp", merge_maps(base_dict, {{"A_TYPE", "float"}}));

    // Compile IQ4_NL support in so its shared LUT is available when K uses it.
    // K quant type is selected at runtime via the FaTypeK spec constant.
    for (const bool fp16 : {false, true}) {
        std::map<std::string, std::string> li_dict = {{"DATA_A_IQ4_NL", "1"}};
        if (fp16) {
            li_dict.insert({{"FLOAT_TYPE", "float16_t"}, {"FLOAT_TYPEV4", "f16vec4"}, {"FLOAT16", "1"}});
        } else {
            li_dict.insert({{"FLOAT_TYPE", "float"}, {"FLOAT_TYPEV4", "vec4"}});
        }
        string_to_spv("lightning_indexer_f32", "lightning_indexer.comp", li_dict, fp16);
    }

    string_to_spv("rwkv_wkv7_f32", "wkv7.comp", merge_maps(base_dict, {{"A_TYPE", "float"}}));

    for (bool bf16 : {false, true}) {
        const std::string qkv_suffix = bf16 ? "_bf16" : "";
        auto gdn_dict = base_dict;
        if (bf16) {
            gdn_dict["DATA_A_BF16"] = "1";
        }
        string_to_spv("gated_delta_net_f32" + qkv_suffix, "gated_delta_net.comp", merge_maps(gdn_dict, {{"FLOAT_TYPE", "float"}, {"USE_SUBGROUP_ADD", "1"}, {"USE_SUBGROUP_CLUSTERED", "1"}}));
        string_to_spv("gated_delta_net_f32_nocluster" + qkv_suffix, "gated_delta_net.comp", merge_maps(gdn_dict, {{"FLOAT_TYPE", "float"}, {"USE_SUBGROUP_ADD", "1"}, {"USE_SUBGROUP_CLUSTERED", "0"}}));
        string_to_spv("gated_delta_net_f32_shmem" + qkv_suffix, "gated_delta_net.comp", merge_maps(gdn_dict, {{"FLOAT_TYPE", "float"}, {"USE_SUBGROUP_ADD", "0"}, {"USE_SUBGROUP_CLUSTERED", "0"}}));

        string_to_spv("gated_delta_net_f32", "gated_delta_net_cm2.comp", gdn_dict, true, false, true, false, qkv_suffix);
        string_to_spv("gated_delta_net_f32", "gated_delta_net_cm2.comp", merge_maps(gdn_dict, {{"GDN_REPLAY", "1"}}), true, false, true, false, "_rep" + qkv_suffix);
        for (bool replay : {false, true}) {
            for (bool bf16acc : {false, true}) {
                auto defines = gdn_dict;
                if (replay) {
                    defines["GDN_REPLAY"] = "1";
                }
                if (bf16acc) {
                    defines["BF16ACC"] = "1";
                }
                const std::string acc_suffix = bf16acc ? "_bf16acc" : "";
                const std::string rep_suffix = (replay ? "_rep" : "") + qkv_suffix;
                string_to_spv("gated_delta_net_f32", "gated_delta_net_cm.comp", defines, true, true, false, false, acc_suffix + rep_suffix);
                string_to_spv("gated_delta_net_f32", "gated_delta_net_cm.comp", merge_maps(defines, {{"V", "32"}}), true, true, false, false, acc_suffix + "_v32" + rep_suffix);
                // The whole-head state mirror is too large for shared memory.
                string_to_spv("gated_delta_net_f32", "gated_delta_net_cm.comp", merge_maps(defines, {{"GMEM_MIRROR", "1"}, {"V", "128"}}), true, true, false, false, acc_suffix + "_v128" + rep_suffix);
            }
        }
    }

    string_to_spv("opt_step_adamw_f32", "opt_step_adamw.comp", merge_maps(base_dict, {{"A_TYPE", "float"}}));
    string_to_spv("opt_step_sgd_f32", "opt_step_sgd.comp", merge_maps(base_dict, {{"A_TYPE", "float"}}));

    string_to_spv("solve_tri_f32", "solve_tri.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));

    for (auto transpose : {false, true}) {
        for (auto unroll : {false, true}) {
            for (auto a_f16 : {false, true}) {
                std::map<std::string, std::string> defines = {
                    {"A_TYPE", a_f16 ? "float16_t" : "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"},
                    {"USE_COLLECTIVES", "1"}, {"UNROLL", unroll ? "[[unroll]]" : ""},
                };
                if (transpose) defines["TRANSPOSE"] = "1";
                std::string name = std::string(transpose ? "conv_transpose_2d": "conv2d")
                    + (a_f16 ? "_f16" : "") + "_f32";
                string_to_spv(name + (unroll ? "_unroll" : ""), "conv2d_mm.comp", defines);
                if (unroll) {
                    auto cm2_defines = defines;
                    cm2_defines["COOPMAT2"] = "1";
                    string_to_spv(name, "conv2d_mm.comp", cm2_defines, true, false, true);
                }
                if (unroll) {
                    auto cm1_defines = defines;
                    cm1_defines["COOPMAT"] = "1";
                    string_to_spv(name, "conv2d_mm.comp", cm1_defines, true, true, false);
                }
            }
        }
    }
    string_to_spv("conv2d_halo_f16_f32", "conv_halo.comp", {}, true, true, false);
    string_to_spv("conv3d_halo_f16_f32", "conv_halo.comp", {{"CONV3D", "1"}}, true, true, false);
    string_to_spv("conv2d_halo_n8_f16_f32", "conv_halo.comp", {{"FRAG_N8", "1"}}, true, true, false);
    string_to_spv("conv3d_halo_n8_f16_f32", "conv_halo.comp", {{"CONV3D", "1"}, {"FRAG_N8", "1"}}, true, true, false);

    for (auto unroll : {false, true}) {
        for (auto a_f16 : {false, true}) {
            std::map<std::string, std::string> defines = {
                {"A_TYPE", a_f16 ? "float16_t" : "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"},
                {"UNROLL", unroll ? "[[unroll]]" : ""},
            };
            std::string name = std::string("conv3d") + (a_f16 ? "_f16" : "") + "_f32";
            string_to_spv(name + (unroll ? "_unroll" : ""), "conv3d_mm.comp", defines);
            if (unroll) {
                auto cm2_defines = defines;
                cm2_defines["COOPMAT2"] = "1";
                string_to_spv(name, "conv3d_mm.comp", cm2_defines, true, false, true);
            }
            if (unroll) {
                auto cm1_defines = defines;
                cm1_defines["COOPMAT"] = "1";
                string_to_spv(name, "conv3d_mm.comp", cm1_defines, true, true, false);
            }
        }
    }

    string_to_spv("conv2d_dw_whcn_f32", "conv2d_dw.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"WHCN", "1"}}));
    string_to_spv("conv2d_dw_cwhn_f32", "conv2d_dw.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"CWHN", "1"}}));
    string_to_spv("conv2d_dw_whcn_f16_f32", "conv2d_dw.comp", merge_maps(base_dict, {{"A_TYPE", "float16_t"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"WHCN", "1"}}));
    string_to_spv("conv2d_dw_cwhn_f16_f32", "conv2d_dw.comp", merge_maps(base_dict, {{"A_TYPE", "float16_t"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"CWHN", "1"}}));
    string_to_spv("conv2d_dw_whcn_bf16_f32", "conv2d_dw.comp", merge_maps(base_dict, {{"A_TYPE", "uint16_t"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"DATA_A_BF16", "1"}, {"WHCN", "1"}}));
    string_to_spv("conv2d_dw_cwhn_bf16_f32", "conv2d_dw.comp", merge_maps(base_dict, {{"A_TYPE", "uint16_t"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"DATA_A_BF16", "1"}, {"CWHN", "1"}}));

    string_to_spv("roll_f32", "roll.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"D_TYPE", "float"}}));

    string_to_spv("add_id_f32", "add_id.comp", merge_maps(base_dict, {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}}));

    string_to_spv("multi_add_f32", "multi_add.comp", {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}, {"ADD_RMS" , "0"}});
    string_to_spv("multi_add_rms_f32", "multi_add.comp", {{"A_TYPE", "float"}, {"B_TYPE", "float"}, {"D_TYPE", "float"}, {"FLOAT_TYPE", "float"}, {"ADD_RMS" , "1"}});
    string_to_spv("multi_add_bf16", "multi_add.comp", {{"A_TYPE", "uint16_t"}, {"B_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}, {"FLOAT_TYPE", "float"}, {"ADD_RMS" , "0"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}});

    string_to_spv("ssm_scan_f32",          "ssm_scan.comp", {{"A_TYPE", "float"}});
    string_to_spv("ssm_scan_subgroup_f32", "ssm_scan.comp", {{"A_TYPE", "float"}, {"USE_SUBGROUP_ADD", "1"}});
    string_to_spv("ssm_scan_prefill_f32", "ssm_scan_prefill.comp", {});
    string_to_spv("ssm_scan_f32", "ssm_scan_cm2.comp", {}, true, false, true);

    string_to_spv("ssm_conv_f32",  "ssm_conv.comp", {{"A_TYPE", "float"}, {"D_TYPE", "float"}});
    string_to_spv("ssm_conv_bf16", "ssm_conv.comp", {{"A_TYPE", "uint16_t"}, {"D_TYPE", "uint16_t"}, {"DATA_A_BF16", "1"}, {"DATA_D_BF16", "1"}});

    string_to_spv("topk_moe_f32", "topk_moe.comp", {});

}

void write_output_files(const char * header, const char * source) {
    std::ofstream hdr;
    std::ofstream src;
    hdr.exceptions(std::ios::failbit | std::ios::badbit);
    src.exceptions(std::ios::failbit | std::ios::badbit);
    hdr.open(header);
    src.open(source);
    hdr << "#pragma once\n#include \"ggml-vulkan-shaderc.h\"\n\n";
    src << "#include \"ggml-vulkan-shaders.hpp\"\n\n";
    for (const auto & [name, info] : shader_source_infos) {
        std::string defines;
        for (const auto & d : info.defines) {
            defines += d.first + "=" + d.second + "\\n";
        }
        hdr << "extern const char " << name << "_data[];\n"
            << "extern const size_t " << name << "_len;\n";
        src << "const char " << name << "_data[] = \"" << name << " " << info.source << " "
            << info.spv16 << "\\n" << defines << "\";\n"
            << "const size_t " << name << "_len = sizeof(" << name << "_data) - 1;\n";
    }

    auto declare_table = [&](const std::string & field, const std::string & name, const char * dims) {
        const std::string decl = (field == "data" ? "const char * const " : "const size_t ") + name + "_" + field + dims;
        hdr << "extern " << decl << ";\n";
        src << decl << " = {";
    };

    for (const std::string op : {"add", "sub", "mul", "div", "add_rms"}) {
        for (const std::string field : {"data", "len"}) {
            declare_table(field, op, "[2][2][2]");
            for (const std::string a : {"_f32", "_f16"}) {
                src << "{";
                for (const std::string b : {"_f32", "_f16"}) {
                    const std::string prefix = op + a + b;
                    src << "{" << prefix << "_f32_" << field << ", " << prefix << "_f16_" << field << "},";
                }
                src << "},";
            }
            src << "};\n";
        }
    }

    hdr << "struct vk_mat_vec_shader {\n"
           "    const char * name;\n"
           "    uint64_t len;\n"
           "    const char * data;\n"
           "    const char * bf16_input_name;\n"
           "};\n";

    const auto write_mat_vec_shaders = [&](const std::string & type_a, const std::string & type_b, bool id, const char * variant_suffix) {
        const std::string variant = (id ? "id_" : "") + type_a + "_" + type_b;
        const std::string table_name = "arr_dmmv_" + variant + variant_suffix;
        hdr << "extern const vk_mat_vec_shader " << table_name << "[3][2];\n";

        src << "const vk_mat_vec_shader " << table_name << "[3][2] = {\n";
        for (const std::string reduction : {"", "_subgroup", "_subgroup_no_shmem"}) {
            src << "    {\n";
            for (const std::string type_d : {"f32", "bf16"}) {
                const std::string name = "mul_mat_vec_" + variant + "_" + type_d;
                const std::string pipeline_name = id && type_b == "f32" && type_d == "f32" ? "mul_mat_vec_" + variant : name;
                const std::string shader = name + variant_suffix + reduction;
                const std::string bf16_input_name = type_b == "f32" ? "\"" + pipeline_name + "_bf16_input\"" : "nullptr";
                src << "        {\"" << pipeline_name << "\", " << shader << "_len, " << shader << "_data, " << bf16_input_name << "},\n";
            }
            src << "    },\n";
        }
        src << "};\n";
    };

    for (const auto & tname : type_names) {
        write_mat_vec_shaders(tname, "f32", false, "");
        write_mat_vec_shaders(tname, "f16", false, "");
        write_mat_vec_shaders(tname, "f32", true, "");
        if (has_mmvq_shader(tname)) {
            write_mat_vec_shaders(tname, "q8_1", false, "");
            write_mat_vec_shaders(tname, "q8_1", true, "");
        }
        if (tname == "mxfp4" || tname == "nvfp4") {
            write_mat_vec_shaders(tname, "f32", false, "_ocp");
            write_mat_vec_shaders(tname, "f16", false, "_ocp");
            write_mat_vec_shaders(tname, "f32", true, "_ocp");
        } else if (tname == "f8_e4m3" || tname == "bf16") {
            write_mat_vec_shaders(tname, "f32", false, "_native");
            write_mat_vec_shaders(tname, "f16", false, "_native");
            write_mat_vec_shaders(tname, "f32", true, "_native");
        }
    }
    hdr.close();
    src.close();
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 3) {
        std::cerr << "Usage: vulkan-shaders-gen <header> <source>\n";
        return EXIT_FAILURE;
    }
    try {
        process_shaders();
        write_output_files(argv[1], argv[2]);
    } catch (const std::exception & e) {
        std::cerr << "vulkan-shaders-gen: " << e.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
