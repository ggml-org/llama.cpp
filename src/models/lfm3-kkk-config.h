#pragma once

#include <cstdint>
#include <algorithm>
#include <string>
#include <vector>
#include <cmath>
#include "../llama-vocab.h"

namespace lfm3_kkk {

// 1. Harbor, Fairway, and Triangular polynomial head geometry (v3.2)
constexpr int64_t KKK_DEFAULT_N_CTX         = 4096;
constexpr int64_t KKK_NOPE_DIM              = 64;
constexpr int64_t KKK_POLY_DIM              = 96;

// 2. Beacon geometry (16 head + 48 tail = 64) and overlap (72 = 64 + 8)
constexpr int64_t KKK_BEACON_HEAD_LEN       = 16;
constexpr int64_t KKK_BEACON_TAIL_LEN       = 48;
constexpr int64_t KKK_BEACON_TOKEN_LEN      = KKK_BEACON_HEAD_LEN + KKK_BEACON_TAIL_LEN; // 64
constexpr int32_t KKK_BEACON_ANCHOR_POS     = 0;

// 3. Beacon queue and deferred tournament (60 Group A + 4 Group B)
constexpr int64_t KKK_BEACON_QUEUE_SLOTS    = 64;
constexpr int64_t KKK_BEACON_GROUP_A_SIZE   = 60;
constexpr int64_t KKK_BEACON_GROUP_B_SIZE   = 4;
constexpr int64_t KKK_BEACON_CANDIDATES     = 4;
constexpr float   KKK_BEACON_RED_WEIGHT     = 25.0f;
constexpr float   KKK_BEACON_GROUP_A_BIAS   = 0.15f;

// 4. Time scales and thresholds
constexpr float   KKK_BG64_EMA_DECAY        = 0.98f;
constexpr float   KKK_NOVELTY_MIN           = 0.02f;
constexpr float   KKK_NOVELTY_MAX           = 1.50f;
constexpr float   KKK_OCEAN_TAU_BASE        = 120000.0f;
constexpr float   KKK_OCEAN_TAU_SLOPE       = 0.45f;
constexpr float   KKK_ACTIVATION_Z0         = 3584.0f;
constexpr float   KKK_DEFAULT_SYS_TEMP      = 0.10f;
constexpr int64_t KKK_SDPA_TOP_K_MIN        = 4;
constexpr int64_t KKK_SDPA_TOP_K_MAX        = 64;

inline float g_gguf_sys_temp = KKK_DEFAULT_SYS_TEMP;
inline float g_runtime_temp  = -1.0f;

inline void  set_gguf_sys_temp(float t) { g_gguf_sys_temp = t; }
inline float get_gguf_sys_temp()        { return g_gguf_sys_temp; }
inline void  set_runtime_temp(float t)  { g_runtime_temp  = t; }
inline float get_runtime_temp()         { return g_runtime_temp; }

inline int64_t compute_sdpa_top_k(float sys_temp = g_gguf_sys_temp, float runtime_temp = g_runtime_temp) {
    float t_eff = sys_temp;
    if (runtime_temp >= 0.0f) {
        t_eff = std::min(sys_temp, runtime_temp);
    }
    if (t_eff <= 0.025f) {
        return KKK_SDPA_TOP_K_MIN;
    }
    const int64_t k = static_cast<int64_t>(std::lround(160.0f * t_eff));
    return std::max<int64_t>(KKK_SDPA_TOP_K_MIN, std::min<int64_t>(k, KKK_SDPA_TOP_K_MAX));
}

// Vocabulary router (streaming ChatML system FSM + markup)
struct VocabRouter {
    std::vector<uint8_t> is_ws;
    std::vector<uint8_t> is_word_start;
    llama_token          im_start_id = -1;
    llama_token          im_end_id   = -1;
    std::vector<llama_token> system_seq;

    bool in_system     = false;
    bool pending_start = false;
    std::vector<llama_token> role_buf;

    void bind_vocab(const llama_vocab * vocab) {
        if (!vocab) return;
        const int32_t nv = vocab->n_tokens();
        is_ws.assign(nv, 0);
        is_word_start.assign(nv, 0);

        for (int32_t tid = 0; tid < nv; ++tid) {
            const std::string & p = vocab->token_to_piece(tid);
            if (p.empty()) continue;
            bool all_ws = true;
            for (unsigned char ch : p) {
                if (ch != '\n' && ch != '\r' && ch != '\t') {
                    all_ws = false;
                    break;
                }
            }
            if (all_ws) is_ws[tid] = 1;

            const unsigned char c0 = static_cast<unsigned char>(p[0]);
            if (c0 == ' ' || c0 == '\n' || c0 == '\r' || c0 == '\t' || c0 == '[' || c0 == '"' ||
                p.rfind("\xE2\x96\x81", 0) == 0 || p.rfind("\xC2\xAB", 0) == 0) {
                is_word_start[tid] = 1;
            }
        }

        auto tok_s = vocab->tokenize("<|im_start|>", false, true);
        auto tok_e = vocab->tokenize("<|im_end|>",   false, true);
        if (!tok_s.empty()) im_start_id = tok_s[0];
        if (!tok_e.empty()) im_end_id   = tok_e[0];
        system_seq = vocab->tokenize("system", false, false);
        reset_session();
    }

    void reset_session() {
        in_system     = false;
        pending_start = false;
        role_buf.clear();
    }

    void build_masks(
            const llama_token * tokens,
            int64_t n_tokens,
            std::vector<float> & m_sys,
            std::vector<float> & m_ws) {
        m_sys.assign(n_tokens, 0.0f);
        m_ws.assign(n_tokens, 1.0f);
        if (!tokens || is_ws.empty()) return;

        const size_t role_len = system_seq.size();
        for (int64_t idx = 0; idx < n_tokens; ++idx) {
            const llama_token tid = tokens[idx];
            if (tid >= 0 && static_cast<size_t>(tid) < is_ws.size()) {
                if (is_ws[tid]) m_ws[idx] = 0.0f;
            }

            if (im_start_id >= 0 && tid == im_start_id) {
                pending_start = true;
                in_system     = false;
                role_buf.clear();
                // Do not set m_sys=1 eagerly before confirming "system" role, avoiding user/assistant capture
                continue;
            }

            if (pending_start) {
                role_buf.push_back(tid);
                if (role_buf.size() >= role_len) {
                    bool is_sys_role = (role_buf == system_seq);
                    if (!is_sys_role && !system_seq.empty() && role_buf[0] == system_seq[0]) {
                        is_sys_role = true;
                    }
                    if (is_sys_role) {
                        in_system = true;
                        // Do not write "system" role header token into Harbor, only the directive text
                    } else if (idx >= static_cast<int64_t>(role_buf.size())) {
                        m_sys[idx - role_buf.size()] = 0.0f;
                    }
                    pending_start = false;
                    role_buf.clear();
                }
                continue;
            }

            if (in_system) {
                if (im_end_id >= 0 && tid == im_end_id) {
                    in_system = false;
                } else {
                    m_sys[idx] = 1.0f;
                }
            }
        }
    }
};

} // namespace lfm3_kkk
