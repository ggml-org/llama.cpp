#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine.h"
#include "expert-cache.h"
#include "qwen4_metal_shaders.inc"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unistd.h>
#include <vector>

namespace q4_metal {

bool probe_metal_device() {
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            return dev != nil && [dev supportsFamily:MTLGPUFamilyApple9];
        }
    }
    return false;
}

namespace {

enum prof_stage : uint32_t {
    PROF_EMBD = 0,
    PROF_PLE,
    PROF_HC_MIX,
    PROF_GDN,
    PROF_ATTN,
    PROF_MOE_ROUTER,
    PROF_MOE_GU,
    PROF_MOE_DOWN,
    PROF_LM_HEAD,
    PROF_MTP_DRAFT,
    PROF_COUNT,
};

static const char * k_prof_names[PROF_COUNT] = {
    "tok_embd",
    "ple",
    "hc_mix",
    "gdn",
    "attn",
    "moe_router",
    "moe_gate_up",
    "moe_down",
    "lm_head",
    "mtp_draft",
};

struct seq_meta {
    llama_pos pos_min = -1;
    llama_pos pos_max = -1;
    uint32_t  snap_ring_next = 0;
    llama_pos snap_pos[Q4M_GDN_SNAP_SLOTS];
    std::vector<llama_token> tok_hist;

    // MTP state tracking
    llama_pos mtp_kv_len    = 0;
    llama_pos h_pending_pos = -1;
    uint32_t  h_last_count  = 0;
    llama_pos h_last_pos[Q4M_GDN_SNAP_SLOTS];

    void reset(uint32_t kv_cap) {
        pos_min = -1;
        pos_max = -1;
        snap_ring_next = 0;
        mtp_kv_len    = 0;
        h_pending_pos = -1;
        h_last_count  = 0;
        for (uint32_t i = 0; i < Q4M_GDN_SNAP_SLOTS; ++i) {
            snap_pos[i]   = -1;
            h_last_pos[i] = -1;
        }
        tok_hist.assign(kv_cap, -1);
    }
};

} // namespace

struct distilled_context::impl {
    distilled_model * model = nullptr;
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      lib    = nil;
    id                  rset   = nil; // MTLResidencySet (macOS 15+)
    mutable id<MTLCommandBuffer> pending_rm_cb = nil;
    mutable bool                 has_error     = false;

    // Pipelines: Embedding & LM Head & Conversions
    id<MTLComputePipelineState> p_tok_embd_hc_q8_0 = nil;
    id<MTLComputePipelineState> p_tok_embd_hc_q6_K = nil;
    id<MTLComputePipelineState> p_f32_to_f16         = nil;
    id<MTLComputePipelineState> p_lm_head_q8_0       = nil;
    id<MTLComputePipelineState> p_lm_head_mma_q8_0   = nil;
    id<MTLComputePipelineState> p_lm_head_q6_K       = nil;

    // Pipelines: Generic GEMV, 8x8 MMA Multi-Token GEMV (T=2..8), & Metal 4 GEMM
    id<MTLComputePipelineState> p_gemv_q8_0      = nil;
    id<MTLComputePipelineState> p_gemv_q4_0      = nil;
    id<MTLComputePipelineState> p_gemv_iq4_nl    = nil;
    id<MTLComputePipelineState> p_gemv_q6_K      = nil;
    id<MTLComputePipelineState> p_gemv_bf16      = nil;
    id<MTLComputePipelineState> p_gemv_f16       = nil;
    id<MTLComputePipelineState> p_gemv_f32       = nil;
    id<MTLComputePipelineState> p_gemv_mma_q8_0  = nil;
    id<MTLComputePipelineState> p_gemv_mma_q4_0  = nil;
    id<MTLComputePipelineState> p_gemm_q8_0      = nil;
    id<MTLComputePipelineState> p_gemm_q4_0      = nil;
    id<MTLComputePipelineState> p_gemm_iq4_nl    = nil;
    id<MTLComputePipelineState> p_gemm_q6_K      = nil;
    id<MTLComputePipelineState> p_gemm_bf16      = nil;
    id<MTLComputePipelineState> p_gemm_f16       = nil;
    id<MTLComputePipelineState> p_gemm_f32       = nil;
    id<MTLComputePipelineState> p_gemm_f16acc_q8_0 = nil;
    id<MTLComputePipelineState> p_gemm_f16acc_q4_0 = nil;
    id<MTLComputePipelineState> p_gemm_f16acc_bf16 = nil;
    id<MTLComputePipelineState> p_gemm_f16acc_f16  = nil;
    id<MTLComputePipelineState> p_gemm_f16acc_f32  = nil;

    // Pipelines: HC & PLE
    id<MTLComputePipelineState> p_hc_norm                    = nil;
    id<MTLComputePipelineState> p_hc_down_inject_silu        = nil;
    id<MTLComputePipelineState> p_hc_down_inject_silu_mma_q8 = nil;
    id<MTLComputePipelineState> p_hc_down_inject_silu_mma_q4 = nil;
    id<MTLComputePipelineState> p_hc_scale_silu              = nil;
    id<MTLComputePipelineState> p_hc_up_mix_epilogue         = nil;
    id<MTLComputePipelineState> p_hc_up_mix                  = nil;
    id<MTLComputePipelineState> p_hc_up_mix_mma_q8           = nil;
    id<MTLComputePipelineState> p_hc_up_mix_mma_q4           = nil;
    id<MTLComputePipelineState> p_hc_combine                 = nil;
    id<MTLComputePipelineState> p_ple_gate_norm              = nil;
    id<MTLComputePipelineState> p_ple_conv_add               = nil;

    // Pipelines: Templated Fused MoE
    id<MTLComputePipelineState> p_moe_router_logits       = nil;
    id<MTLComputePipelineState> p_moe_router_logits_mt[3] = { nil, nil, nil };
    id<MTLComputePipelineState> p_moe_router_topk         = nil;
    id<MTLComputePipelineState> p_moe_router_dedup        = nil;
    id<MTLComputePipelineState> p_moe_gu_iq4nl_iq4nl      = nil;
    id<MTLComputePipelineState> p_moe_gu_iq4nl_q6k        = nil;
    id<MTLComputePipelineState> p_moe_gu_q6k_iq4nl        = nil;
    id<MTLComputePipelineState> p_moe_gu_q6k_q6k          = nil;
    id<MTLComputePipelineState> p_moe_gu_q40_q40          = nil;
    id<MTLComputePipelineState> p_moe_gu_q80_q80          = nil;
    id<MTLComputePipelineState> p_moe_gu_generic          = nil;
    id<MTLComputePipelineState> p_moe_gu_dedup_iq4nl_iq4nl = nil;
    id<MTLComputePipelineState> p_moe_gu_dedup_iq4nl_q6k   = nil;
    id<MTLComputePipelineState> p_moe_gu_dedup_q6k_iq4nl   = nil;
    id<MTLComputePipelineState> p_moe_gu_dedup_q6k_q6k     = nil;
    id<MTLComputePipelineState> p_moe_gu_dedup_q40_q40     = nil;
    id<MTLComputePipelineState> p_moe_gu_dedup_q80_q80     = nil;
    id<MTLComputePipelineState> p_moe_down_iq4nl          = nil;
    id<MTLComputePipelineState> p_moe_down_q6k            = nil;
    id<MTLComputePipelineState> p_moe_down_q40            = nil;
    id<MTLComputePipelineState> p_moe_down_q80            = nil;
    id<MTLComputePipelineState> p_moe_down_generic        = nil;
    id<MTLComputePipelineState> p_moe_down_dedup_iq4nl[3] = { nil, nil, nil };
    id<MTLComputePipelineState> p_moe_down_dedup_q6k[3]   = { nil, nil, nil };
    id<MTLComputePipelineState> p_moe_down_dedup_q40[3]            = { nil, nil, nil };
    id<MTLComputePipelineState> p_moe_down_dedup_q80[3]            = { nil, nil, nil };
    id<MTLComputePipelineState> p_moe_shexp_gate_prefill           = nil;
    id<MTLComputePipelineState> p_moe_prefill_group                = nil;
    id<MTLComputePipelineState> p_moe_shexp_gu_mma_q8              = nil;
    id<MTLComputePipelineState> p_moe_shexp_gu_mma_q4              = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_mma_iq4nl         = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_mma_q40           = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_mma_q80           = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_mixed_iq4nl_q6k   = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_mixed_q6k_iq4nl   = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_mixed_q6k_q6k     = nil;
    id<MTLComputePipelineState> p_moe_shexp_down_mma_q8            = nil;
    id<MTLComputePipelineState> p_moe_shexp_down_mma_q4            = nil;
    id<MTLComputePipelineState> p_moe_down_prefill_mma_iq4nl       = nil;
    id<MTLComputePipelineState> p_moe_down_prefill_mma_q40         = nil;
    id<MTLComputePipelineState> p_moe_down_prefill_mma_q80         = nil;
    id<MTLComputePipelineState> p_moe_down_prefill_q6k             = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_hot_iq4nl_iq4nl   = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_hot_iq4nl_q6k     = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_hot_q6k_iq4nl     = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_hot_q6k_q6k       = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_hot_q40_q40       = nil;
    id<MTLComputePipelineState> p_moe_gu_prefill_hot_q80_q80       = nil;
    id<MTLComputePipelineState> p_moe_down_prefill_hot_iq4nl       = nil;
    id<MTLComputePipelineState> p_moe_down_prefill_hot_q6k         = nil;
    id<MTLComputePipelineState> p_moe_down_prefill_hot_q40         = nil;
    id<MTLComputePipelineState> p_moe_down_prefill_hot_q80         = nil;

    // Pipelines: GDN
    id<MTLComputePipelineState> p_gdn_decode_fused       = nil;
    id<MTLComputePipelineState> p_gdn_prefill_conv_l2    = nil;
    id<MTLComputePipelineState> p_gdn_conv_state_save    = nil;
    id<MTLComputePipelineState> p_gdn_prefill_wy_prep    = nil;
    id<MTLComputePipelineState> p_gdn_prefill_wy_rec     = nil;
    id<MTLComputePipelineState> p_gdn_prefill_rec_norm   = nil;
    id<MTLComputePipelineState> p_gdn_prefill_gated_norm = nil;

    // Pipelines: Full-Attn + Sparse Indexer
    id<MTLComputePipelineState> p_attn_prep_rope_kv      = nil;
    id<MTLComputePipelineState> p_idx_k_store            = nil;
    id<MTLComputePipelineState> p_idx_k_pool             = nil;
    id<MTLComputePipelineState> p_idx_score_decode       = nil;
    id<MTLComputePipelineState> p_idx_q_prep_prefill     = nil;
    id<MTLComputePipelineState> p_idx_score_gemm_prefill = nil;
    id<MTLComputePipelineState> p_idx_topk_only          = nil;
    id<MTLComputePipelineState> p_attn_fa_decode_split   = nil;
    id<MTLComputePipelineState> p_attn_fa_decode_reduce  = nil;
    id<MTLComputePipelineState> p_attn_kv_dequant_q8_f16 = nil;
    id<MTLComputePipelineState> p_attn_fa_prefill_gated  = nil;
    id<MTLComputePipelineState> p_attn_fa_prefill_sparse = nil;

    // Pipelines: MTP & On-Device Sampling
    id<MTLComputePipelineState> p_mtp_prep_eh              = nil;
    id<MTLComputePipelineState> p_mtp_lm_head_q4_0_reduce  = nil;
    id<MTLComputePipelineState> p_sample_reduce_chunks     = nil;
    id<MTLComputePipelineState> p_sample_finalize          = nil;

    // State buffer layout
    id<MTLBuffer> state_buf = nil;
    size_t        state_bytes = 0;
    uint32_t      n_seq_max   = 1;
    uint32_t      kv_cap      = 0;
    uint32_t      n_batch_ctx = Q4M_MAX_UBATCH;
    uint32_t      snap_slots  = 0;
    bool          mtp_enabled = false;
    uint32_t      n_attn_total = Q4M_N_ATTN_LAYERS; // +1 if mtp_enabled
    bool          kv_f16       = true;
    size_t        kv_stride    = Q4M_KV_F16_STRIDE;
    size_t        seq_stride_bytes    = 0;
    size_t        conv_off_in_seq     = 0;
    size_t        conv_snap_off_in_seq = 0;
    size_t        ssm_off_in_seq      = 0;
    size_t        snap_off_in_seq     = 0;
    size_t        ple_conv_off_in_seq = 0;
    size_t        ple_snap_off_in_seq = 0;
    size_t        k_off_in_seq        = 0;
    size_t        v_off_in_seq        = 0;
    size_t        idx_raw_off_in_seq  = 0;
    size_t        idx_pool_off_in_seq = 0;
    size_t        h_pending_off_in_seq = 0;
    size_t        h_last_off_in_seq    = 0;

    // Compute scratch buffers
    id<MTLBuffer> buf_res_hc        = nil; // [ubatch, 8192] F32
    id<MTLBuffer> buf_hc_xn         = nil; // [ubatch, 8192] F32 (aliased with ple_key)
    id<MTLBuffer> buf_hc_xn_h       = nil; // [ubatch, 8192] F16
    id<MTLBuffer> buf_hc_lo         = nil; // [ubatch, 260] F32
    id<MTLBuffer> buf_hc_inj        = nil; // [ubatch, 4] F32
    id<MTLBuffer> buf_hc_mixed      = nil; // [ubatch, 2048] F32 (aliased with ple_val / block_out)
    id<MTLBuffer> buf_hc_mixed_h    = nil; // [ubatch, 2048] F16
    id<MTLBuffer> buf_ple_emb       = nil; // [ubatch, 2048] F32
    id<MTLBuffer> buf_qkvz          = nil; // [ubatch, 12288] F32 (aliased with attn qkvg / ple_norm / hc_lo_tmp)
    id<MTLBuffer> buf_ba            = nil; // [ubatch, 64] F32
    id<MTLBuffer> buf_gdn_conv      = nil; // [ubatch, 8192] F32 (aliased with attn q_gate & ple_gated)
    id<MTLBuffer> buf_gdn_out       = nil; // [ubatch, 4096] F32
    id<MTLBuffer> buf_gdn_wy        = nil; // Chunked WY / KV F16 dequant scratch
    id<MTLBuffer> buf_moe_logits    = nil; // [ubatch, 256] float
    id<MTLBuffer> buf_moe_ids       = nil; // [ubatch, 8] uint32
    id<MTLBuffer> buf_moe_wts       = nil; // [ubatch, 9] float
    id<MTLBuffer> buf_moe_dedup     = nil; // q4m_moe_dedup (1 KB)
    id<MTLBuffer> buf_moe_grp       = nil; // q4m_moe_grp (26 KB)
    id<MTLBuffer> buf_prefill_hist  = nil; // [41, 256] uint32 per-layer prefill routing histogram
    id<MTLBuffer> buf_moe_mid       = nil; // [ubatch, 9, 512] float
    id<MTLBuffer> buf_db_dedup      = nil; // [41] per-layer q4m_moe_dedup slices
    id<MTLBuffer> buf_exp_slots     = nil; // [41] per-layer q4m_layer_slot_table slices

    // Streaming expert cache + hardware doorbell events
    std::unique_ptr<expert_cache> exp_cache;
    id<MTLSharedEvent>            ev_gpu_to_cpu = nil;
    id<MTLSharedEvent>            ev_cpu_to_gpu = nil;
    uint64_t                      ev_g2c_val    = 0;
    uint64_t                      ev_c2g_val    = 0;
    id<MTLBuffer> buf_idx_k         = nil; // [ubatch, 128] float
    id<MTLBuffer> buf_idx_q         = nil; // [ubatch, 512] float
    id<MTLBuffer> buf_idx_scores    = nil; // [ubatch, kv_cap/4] half (only if kv_cap > 2048)
    id<MTLBuffer> buf_idx_top_pools = nil; // [ubatch, 512] uint32
    id<MTLBuffer> buf_fa_partial    = nil; // [Q4M_GDN_SNAP_SLOTS, 16, 16, 258] float
    id<MTLBuffer> buf_tokens        = nil; // [ubatch] int32
    id<MTLBuffer> buf_pos           = nil; // [ubatch] int32
    id<MTLBuffer> buf_out_ids       = nil; // [ubatch] int32
    id<MTLBuffer> buf_logits        = nil; // [logits_cap, 248320] F32
    uint32_t      logits_cap        = 0;

    // MTP scratch buffers (only allocated when w.has_mtp)
    id<MTLBuffer> buf_mtp_eh         = nil; // [ubatch, 4, 4096] F32
    id<MTLBuffer> buf_mtp_eh_h       = nil; // [ubatch, 4, 4096] F16
    id<MTLBuffer> buf_mtp_h_in       = nil; // [ubatch, 8192] F32
    id<MTLBuffer> buf_mtp_h0         = nil; // [8192] F32 (step 0 h_acc)
    id<MTLBuffer> buf_mtp_toks       = nil; // [ubatch] int32
    id<MTLBuffer> buf_mtp_pos        = nil; // [ubatch] int32
    id<MTLBuffer> buf_mtp_tok_curr   = nil; // [1] int32
    id<MTLBuffer> buf_mtp_pos_curr   = nil; // [32 * 256] bytes (256B-aligned per-step pos)
    id<MTLBuffer> buf_mtp_out_id0    = nil; // [1] int32 (= 0)
    id<MTLBuffer> buf_samp_stats     = nil; // [256] float2
    id<MTLBuffer> buf_samp_cand_id   = nil; // [256 * 16] uint32
    id<MTLBuffer> buf_samp_cand_val  = nil; // [256 * 16] float
    id<MTLBuffer> buf_draft_tokens   = nil; // [32] int32
    id<MTLBuffer> buf_draft_probs    = nil; // [32] float
    id<MTLBuffer> buf_draft_topk_ids = nil; // [32 * 16] int32
    id<MTLBuffer> buf_draft_topk_p   = nil; // [32 * 16] float

    size_t compute_bytes = 0;

    std::vector<seq_meta> seqs;
    float rope_freq_base = Q4M_ROPE_FREQ_BASE;

    // Runtime flags cached once in init()
    int  profile_mode    = 0;
    int  capture_compute = 0;
    bool capture_started = false;
    id<MTLCaptureScope> capture_scope = nil;

    double   prof_ms[PROF_COUNT] = {};
    uint64_t prof_dec_steps = 0;
    uint64_t prof_pre_steps = 0;
    uint64_t prof_mtp_calls = 0;

    ~impl() {
        if (exp_cache) {
            exp_cache->stop_doorbell();
        }
        drain_queue();
        if (exp_cache) {
            exp_cache->shutdown();
            exp_cache.reset();
        }
        ev_gpu_to_cpu = nil;
        ev_cpu_to_gpu = nil;
        if (@available(macOS 15.0, *)) {
            if (rset) {
                id<MTLResidencySet> rs = (id<MTLResidencySet>) rset;
                if (queue) {
                    [queue removeResidencySet:rs];
                }
                [rs endResidency];
                [rs removeAllAllocations];
                [rs commit];
                rset = nil;
            }
        }
        if (profile_mode > 0 && (prof_dec_steps > 0 || prof_pre_steps > 0 || prof_mtp_calls > 0)) {
            double tot = 0.0;
            for (uint32_t i = 0; i < PROF_COUNT; ++i) tot += prof_ms[i];
            const uint64_t main_steps = (profile_mode == 3) ? prof_pre_steps : prof_dec_steps;
            std::fprintf(stderr, "\n=== qwen4-35b-a3b-metal profile (%llu decode steps, %llu prefill steps, %llu mtp_draft calls, total %.2f ms) ===\n",
                    (unsigned long long) prof_dec_steps, (unsigned long long) prof_pre_steps, (unsigned long long) prof_mtp_calls, tot);
            for (uint32_t i = 0; i < PROF_COUNT; ++i) {
                if (prof_ms[i] > 0.0) {
                    const double denom = (i == PROF_MTP_DRAFT && prof_mtp_calls > 0)
                        ? (double) prof_mtp_calls
                        : (double) std::max<uint64_t>(1, main_steps);
                    std::fprintf(stderr, "  %-14s : %8.2f ms total | %7.3f ms/step (%5.1f%%)\n",
                            k_prof_names[i], prof_ms[i], prof_ms[i] / denom,
                            tot > 0.0 ? 100.0 * prof_ms[i] / tot : 0.0);
                }
            }
        }
    }

    void capture_begin() {
        if (capture_compute <= 0) {
            return;
        }
        if (--capture_compute != 0 || capture_started) {
            return;
        }
        NSString * path = [NSString stringWithFormat:@"/tmp/perf-metal-%d.gputrace", getpid()];
        std::fprintf(stderr, "qwen4-metal: capturing compute in %s\n", [path UTF8String]);
        capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];
        MTLCaptureDescriptor * desc = [[MTLCaptureDescriptor alloc] init];
        desc.captureObject = capture_scope;
        desc.destination   = MTLCaptureDestinationGPUTraceDocument;
        desc.outputURL     = [NSURL fileURLWithPath:path];
        NSError * err = nil;
        if (![[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:desc error:&err]) {
            std::fprintf(stderr, "qwen4-metal: unable to start capture '%s' (set METAL_CAPTURE_ENABLED=1)\n",
                         err ? [[err localizedDescription] UTF8String] : "unknown");
            capture_scope = nil;
        } else {
            [capture_scope beginScope];
            capture_started = true;
        }
    }

    void capture_end() {
        if (!capture_started) {
            return;
        }
        [capture_scope endScope];
        [[MTLCaptureManager sharedCaptureManager] stopCapture];
        capture_scope   = nil;
        capture_started = false;
    }

    bool load_pipelines(std::string & err) {
        MTLCompileOptions * opts = [[MTLCompileOptions alloc] init];
        opts.languageVersion = (MTLLanguageVersion) (4u << 16);
        if (@available(macOS 15.0, *)) {
            opts.mathMode = MTLMathModeFast;
        }

        NSError * ns_err = nil;
        NSString * ns_src = [NSString stringWithUTF8String:k_q4m_embedded_shaders];
        lib = [device newLibraryWithSource:ns_src options:opts error:&ns_err];
        if (!lib) {
            err = std::string("Metal shader compilation failed: ") +
                  (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown error");
            return false;
        }

        auto mk = [&](const char * name, __strong id<MTLComputePipelineState> & out_p) -> bool {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            if (!fn) {
                err = std::string("missing Metal kernel function: ") + name;
                return false;
            }
            NSError * perr = nil;
            out_p = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!out_p) {
                err = std::string("pipeline creation failed for ") + name + ": " +
                      (perr ? [[perr localizedDescription] UTF8String] : "unknown");
                return false;
            }
            return true;
        };

        return mk("kernel_tok_embd_hc_q8_0",        p_tok_embd_hc_q8_0)
            && mk("kernel_tok_embd_hc_q6_K",        p_tok_embd_hc_q6_K)
            && mk("kernel_f32_to_f16",              p_f32_to_f16)
            && mk("kernel_lm_head_q8_0",             p_lm_head_q8_0)
            && mk("kernel_lm_head_mma_q8_0",         p_lm_head_mma_q8_0)
            && mk("kernel_lm_head_q6_K",             p_lm_head_q6_K)
            && mk("kernel_gemv_q8_0",                p_gemv_q8_0)
            && mk("kernel_gemv_q4_0",                p_gemv_q4_0)
            && mk("kernel_gemv_iq4_nl",              p_gemv_iq4_nl)
            && mk("kernel_gemv_q6_K",                p_gemv_q6_K)
            && mk("kernel_gemv_bf16",                p_gemv_bf16)
            && mk("kernel_gemv_f16",                 p_gemv_f16)
            && mk("kernel_gemv_f32",                 p_gemv_f32)
            && mk("kernel_gemv_mma_q8_0",            p_gemv_mma_q8_0)
            && mk("kernel_gemv_mma_q4_0",            p_gemv_mma_q4_0)
            && mk("kernel_gemm_q8_0",                p_gemm_q8_0)
            && mk("kernel_gemm_q4_0",                p_gemm_q4_0)
            && mk("kernel_gemm_iq4_nl",              p_gemm_iq4_nl)
            && mk("kernel_gemm_q6_K",                p_gemm_q6_K)
            && mk("kernel_gemm_bf16",                p_gemm_bf16)
            && mk("kernel_gemm_f16",                 p_gemm_f16)
            && mk("kernel_gemm_f32",                 p_gemm_f32)
            && mk("kernel_gemm_f16acc_q8_0",         p_gemm_f16acc_q8_0)
            && mk("kernel_gemm_f16acc_q4_0",         p_gemm_f16acc_q4_0)
            && mk("kernel_gemm_f16acc_bf16",         p_gemm_f16acc_bf16)
            && mk("kernel_gemm_f16acc_f16",          p_gemm_f16acc_f16)
            && mk("kernel_gemm_f16acc_f32",          p_gemm_f16acc_f32)
            && mk("kernel_hc_norm",                  p_hc_norm)
            && mk("kernel_hc_down_inject_silu",      p_hc_down_inject_silu)
            && mk("kernel_hc_down_inject_silu_mma_q8_0", p_hc_down_inject_silu_mma_q8)
            && mk("kernel_hc_down_inject_silu_mma_q4_0", p_hc_down_inject_silu_mma_q4)
            && mk("kernel_hc_scale_silu",            p_hc_scale_silu)
            && mk("kernel_hc_up_mix_epilogue",       p_hc_up_mix_epilogue)
            && mk("kernel_hc_up_mix",                p_hc_up_mix)
            && mk("kernel_hc_up_mix_mma_q8_0",       p_hc_up_mix_mma_q8)
            && mk("kernel_hc_up_mix_mma_q4_0",       p_hc_up_mix_mma_q4)
            && mk("kernel_hc_combine",               p_hc_combine)
            && mk("kernel_ple_gate_norm",            p_ple_gate_norm)
            && mk("kernel_ple_conv_add",             p_ple_conv_add)
            && mk("kernel_moe_router_logits",        p_moe_router_logits)
            && mk("kernel_moe_router_logits_mt_t2",  p_moe_router_logits_mt[0])
            && mk("kernel_moe_router_logits_mt_t3",  p_moe_router_logits_mt[1])
            && mk("kernel_moe_router_logits_mt_t4",  p_moe_router_logits_mt[2])
            && mk("kernel_moe_router_topk",          p_moe_router_topk)
            && mk("kernel_moe_router_dedup",         p_moe_router_dedup)
            && mk("kernel_moe_gu_iq4nl_iq4nl",       p_moe_gu_iq4nl_iq4nl)
            && mk("kernel_moe_gu_iq4nl_q6k",         p_moe_gu_iq4nl_q6k)
            && mk("kernel_moe_gu_q6k_iq4nl",         p_moe_gu_q6k_iq4nl)
            && mk("kernel_moe_gu_q6k_q6k",           p_moe_gu_q6k_q6k)
            && mk("kernel_moe_gu_q40_q40",           p_moe_gu_q40_q40)
            && mk("kernel_moe_gu_q80_q80",           p_moe_gu_q80_q80)
            && mk("kernel_moe_gu_generic",           p_moe_gu_generic)
            && mk("kernel_moe_gu_dedup_iq4nl_iq4nl", p_moe_gu_dedup_iq4nl_iq4nl)
            && mk("kernel_moe_gu_dedup_iq4nl_q6k",   p_moe_gu_dedup_iq4nl_q6k)
            && mk("kernel_moe_gu_dedup_q6k_iq4nl",   p_moe_gu_dedup_q6k_iq4nl)
            && mk("kernel_moe_gu_dedup_q6k_q6k",     p_moe_gu_dedup_q6k_q6k)
            && mk("kernel_moe_gu_dedup_q40_q40",     p_moe_gu_dedup_q40_q40)
            && mk("kernel_moe_gu_dedup_q80_q80",     p_moe_gu_dedup_q80_q80)
            && mk("kernel_moe_down_iq4nl",           p_moe_down_iq4nl)
            && mk("kernel_moe_down_q6k",             p_moe_down_q6k)
            && mk("kernel_moe_down_q40",             p_moe_down_q40)
            && mk("kernel_moe_down_q80",             p_moe_down_q80)
            && mk("kernel_moe_down_generic",         p_moe_down_generic)
            && mk("kernel_moe_down_dedup_iq4nl_t2",  p_moe_down_dedup_iq4nl[0])
            && mk("kernel_moe_down_dedup_iq4nl_t3",  p_moe_down_dedup_iq4nl[1])
            && mk("kernel_moe_down_dedup_iq4nl_t4",  p_moe_down_dedup_iq4nl[2])
            && mk("kernel_moe_down_dedup_q6k_t2",    p_moe_down_dedup_q6k[0])
            && mk("kernel_moe_down_dedup_q6k_t3",    p_moe_down_dedup_q6k[1])
            && mk("kernel_moe_down_dedup_q6k_t4",    p_moe_down_dedup_q6k[2])
            && mk("kernel_moe_down_dedup_q40_t2",    p_moe_down_dedup_q40[0])
            && mk("kernel_moe_down_dedup_q40_t3",    p_moe_down_dedup_q40[1])
            && mk("kernel_moe_down_dedup_q40_t4",    p_moe_down_dedup_q40[2])
            && mk("kernel_moe_down_dedup_q80_t2",    p_moe_down_dedup_q80[0])
            && mk("kernel_moe_down_dedup_q80_t3",    p_moe_down_dedup_q80[1])
            && mk("kernel_moe_down_dedup_q80_t4",         p_moe_down_dedup_q80[2])
            && mk("kernel_moe_shexp_gate_prefill",        p_moe_shexp_gate_prefill)
            && mk("kernel_moe_prefill_group",             p_moe_prefill_group)
            && mk("kernel_moe_shexp_gu_mma_q8_0",         p_moe_shexp_gu_mma_q8)
            && mk("kernel_moe_shexp_gu_mma_q4_0",         p_moe_shexp_gu_mma_q4)
            && mk("kernel_moe_gu_prefill_mma_iq4nl",      p_moe_gu_prefill_mma_iq4nl)
            && mk("kernel_moe_gu_prefill_mma_q40",        p_moe_gu_prefill_mma_q40)
            && mk("kernel_moe_gu_prefill_mma_q80",        p_moe_gu_prefill_mma_q80)
            && mk("kernel_moe_gu_prefill_mixed_iq4nl_q6k", p_moe_gu_prefill_mixed_iq4nl_q6k)
            && mk("kernel_moe_gu_prefill_mixed_q6k_iq4nl", p_moe_gu_prefill_mixed_q6k_iq4nl)
            && mk("kernel_moe_gu_prefill_mixed_q6k_q6k",   p_moe_gu_prefill_mixed_q6k_q6k)
            && mk("kernel_moe_shexp_down_mma_q8_0",       p_moe_shexp_down_mma_q8)
            && mk("kernel_moe_shexp_down_mma_q4_0",       p_moe_shexp_down_mma_q4)
            && mk("kernel_moe_down_prefill_mma_iq4nl",    p_moe_down_prefill_mma_iq4nl)
            && mk("kernel_moe_down_prefill_mma_q40",      p_moe_down_prefill_mma_q40)
            && mk("kernel_moe_down_prefill_mma_q80",      p_moe_down_prefill_mma_q80)
            && mk("kernel_moe_down_prefill_q6k",          p_moe_down_prefill_q6k)
            && mk("kernel_moe_gu_prefill_hot_iq4nl_iq4nl", p_moe_gu_prefill_hot_iq4nl_iq4nl)
            && mk("kernel_moe_gu_prefill_hot_iq4nl_q6k",   p_moe_gu_prefill_hot_iq4nl_q6k)
            && mk("kernel_moe_gu_prefill_hot_q6k_iq4nl",   p_moe_gu_prefill_hot_q6k_iq4nl)
            && mk("kernel_moe_gu_prefill_hot_q6k_q6k",     p_moe_gu_prefill_hot_q6k_q6k)
            && mk("kernel_moe_gu_prefill_hot_q40_q40",     p_moe_gu_prefill_hot_q40_q40)
            && mk("kernel_moe_gu_prefill_hot_q80_q80",     p_moe_gu_prefill_hot_q80_q80)
            && mk("kernel_moe_down_prefill_hot_iq4nl",     p_moe_down_prefill_hot_iq4nl)
            && mk("kernel_moe_down_prefill_hot_q6k",       p_moe_down_prefill_hot_q6k)
            && mk("kernel_moe_down_prefill_hot_q40",       p_moe_down_prefill_hot_q40)
            && mk("kernel_moe_down_prefill_hot_q80",       p_moe_down_prefill_hot_q80)
            && mk("kernel_gdn_decode_fused",        p_gdn_decode_fused)
            && mk("kernel_gdn_prefill_conv_l2",     p_gdn_prefill_conv_l2)
            && mk("kernel_gdn_conv_state_save",     p_gdn_conv_state_save)
            && mk("kernel_gdn_prefill_wy_prep",     p_gdn_prefill_wy_prep)
            && mk("kernel_gdn_prefill_wy_rec",      p_gdn_prefill_wy_rec)
            && mk("kernel_gdn_prefill_rec_norm",    p_gdn_prefill_rec_norm)
            && mk("kernel_gdn_prefill_gated_norm",  p_gdn_prefill_gated_norm)
            && mk(kv_f16 ? "kernel_attn_prep_rope_kv_f16"     : "kernel_attn_prep_rope_kv_q8",     p_attn_prep_rope_kv)
            && mk("kernel_idx_k_store",             p_idx_k_store)
            && mk("kernel_idx_k_pool",              p_idx_k_pool)
            && mk("kernel_idx_score_decode",        p_idx_score_decode)
            && mk("kernel_idx_q_prep_prefill",      p_idx_q_prep_prefill)
            && mk("kernel_idx_score_gemm_prefill",  p_idx_score_gemm_prefill)
            && mk("kernel_idx_topk_only",           p_idx_topk_only)
            && mk(kv_f16 ? "kernel_attn_fa_decode_split_f16"  : "kernel_attn_fa_decode_split_q8",  p_attn_fa_decode_split)
            && mk("kernel_attn_fa_decode_reduce",   p_attn_fa_decode_reduce)
            && (kv_f16 || mk("kernel_attn_kv_dequant_q8_f16", p_attn_kv_dequant_q8_f16))
            && mk(kv_f16 ? "kernel_attn_fa_prefill_gated_f16" : "kernel_attn_fa_prefill_gated_q8", p_attn_fa_prefill_gated)
            && mk(kv_f16 ? "kernel_attn_fa_prefill_sparse_f16" : "kernel_attn_fa_prefill_sparse_q8", p_attn_fa_prefill_sparse)
            && mk("kernel_mtp_prep_eh",              p_mtp_prep_eh)
            && mk("kernel_mtp_lm_head_q4_0_reduce",  p_mtp_lm_head_q4_0_reduce)
            && mk("kernel_sample_reduce_chunks",     p_sample_reduce_chunks)
            && mk("kernel_sample_finalize",          p_sample_finalize);
    }

    bool ensure_logits_buf(uint32_t n_out) {
        if (n_out <= logits_cap && buf_logits) {
            return true;
        }
        const size_t old_nb = buf_logits ? (size_t) logits_cap * Q4M_N_VOCAB * sizeof(float) : 0u;
        const uint32_t new_cap = std::max(4u, n_out);
        const size_t new_nb = (size_t) new_cap * Q4M_N_VOCAB * sizeof(float);
        if (new_nb > (size_t) [device maxBufferLength]) {
            return false;
        }
        id<MTLBuffer> next = [device newBufferWithLength:new_nb options:MTLResourceStorageModeShared];
        if (!next) {
            return false;
        }
        id<MTLBuffer> prev = buf_logits;
        buf_logits = next;
        if (@available(macOS 15.0, *)) {
            if (rset) {
                id<MTLResidencySet> rs = (id<MTLResidencySet>) rset;
                if (prev) {
                    [rs removeAllocation:prev];
                }
                [rs addAllocation:next];
                [rs commit];
            }
        }
        compute_bytes = compute_bytes - old_nb + new_nb;
        logits_cap = new_cap;
        return true;
    }

    bool check_pending_rm_cb_nonblocking() const {
        if (has_error) {
            return false;
        }
        if (pending_rm_cb) {
            const MTLCommandBufferStatus st = [pending_rm_cb status];
            if (st == MTLCommandBufferStatusError) {
                NSError * cberr = [pending_rm_cb error];
                std::fprintf(stderr, "qwen4-metal: async mem_seq_rm blit failed: %s\n",
                        cberr ? [[cberr localizedDescription] UTF8String] : "unknown");
                pending_rm_cb = nil;
                has_error = true;
                return false;
            }
            if (st == MTLCommandBufferStatusCompleted) {
                pending_rm_cb = nil;
            }
        }
        return true;
    }

    bool check_pending_rm_cb() const {
        if (pending_rm_cb) {
            id<MTLCommandBuffer> cb = pending_rm_cb;
            pending_rm_cb = nil;
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError * cberr = [cb error];
                std::fprintf(stderr, "qwen4-metal: async mem_seq_rm blit failed: %s\n",
                        cberr ? [[cberr localizedDescription] UTF8String] : "unknown");
                has_error = true;
                return false;
            }
        }
        return !has_error;
    }

    bool drain_queue() const {
        bool ok = check_pending_rm_cb();
        if (queue) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!cb) {
                    has_error = true;
                    return false;
                }
                [cb commit];
                [cb waitUntilCompleted];
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    NSError * cberr = [cb error];
                    std::fprintf(stderr, "qwen4-metal: drain_queue command buffer failed: %s\n",
                            cberr ? [[cberr localizedDescription] UTF8String] : "unknown");
                    has_error = true;
                    return false;
                }
            }
        }
        return ok && !has_error;
    }

    size_t seq_base(uint32_t s) const {
        return (size_t) s * seq_stride_bytes;
    }

    uint64_t conv_state_off(uint32_t s, uint32_t gdn_ord) const {
        return (uint64_t) (seq_base(s) + conv_off_in_seq +
                (size_t) gdn_ord * Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float));
    }

    uint64_t conv_snap_off(uint32_t s, uint32_t gdn_ord) const {
        if (snap_slots == 0) return 0;
        const size_t per_layer = (size_t) snap_slots * Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float);
        return (uint64_t) (seq_base(s) + conv_snap_off_in_seq + (size_t) gdn_ord * per_layer);
    }

    uint64_t ssm_state_off(uint32_t s, uint32_t gdn_ord) const {
        return (uint64_t) (seq_base(s) + ssm_off_in_seq +
                (size_t) gdn_ord * Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t));
    }

    uint64_t snap_state_off(uint32_t s, uint32_t gdn_ord) const {
        if (snap_slots == 0) return 0;
        const size_t per_layer = (size_t) snap_slots * Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t);
        return (uint64_t) (seq_base(s) + snap_off_in_seq + (size_t) gdn_ord * per_layer);
    }

    uint64_t ple_conv_state_off(uint32_t s) const {
        return (uint64_t) (seq_base(s) + ple_conv_off_in_seq);
    }

    uint64_t ple_snap_state_off(uint32_t s) const {
        if (snap_slots == 0) return 0;
        return (uint64_t) (seq_base(s) + ple_snap_off_in_seq);
    }

    void zero_recurrent_state(uint32_t s) {
        if (!state_buf) return;
        uint8_t * base = (uint8_t *) [state_buf contents] + seq_base(s);
        std::memset(base + conv_off_in_seq,     0, (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float));
        std::memset(base + ssm_off_in_seq,      0, (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t));
        std::memset(base + ple_conv_off_in_seq, 0, (size_t) Q4M_PLE_CONV_HIST * Q4M_HC_DIM * sizeof(float));
    }

    uint64_t k_cache_off(uint32_t s, uint32_t attn_ord) const {
        return (uint64_t) (seq_base(s) + k_off_in_seq +
                (size_t) attn_ord * Q4M_ATTN_N_HEAD_KV * kv_cap * kv_stride);
    }

    uint64_t v_cache_off(uint32_t s, uint32_t attn_ord) const {
        return (uint64_t) (seq_base(s) + v_off_in_seq +
                (size_t) attn_ord * Q4M_ATTN_N_HEAD_KV * kv_cap * kv_stride);
    }

    uint64_t idx_raw_off(uint32_t s, uint32_t attn_ord) const {
        return (uint64_t) (seq_base(s) + idx_raw_off_in_seq +
                (size_t) attn_ord * kv_cap * Q4M_IDX_HEAD_DIM * sizeof(uint16_t));
    }

    uint64_t idx_pool_off(uint32_t s, uint32_t attn_ord) const {
        return (uint64_t) (seq_base(s) + idx_pool_off_in_seq +
                (size_t) attn_ord * (kv_cap / Q4M_IDX_KPOOL) * Q4M_IDX_HEAD_DIM * sizeof(uint16_t));
    }

    float * h_pending_ptr(uint32_t s) const {
        return (float *) ((uint8_t *) [state_buf contents] + seq_base(s) + h_pending_off_in_seq);
    }

    float * h_last_ptr(uint32_t s, uint32_t idx) const {
        return (float *) ((uint8_t *) [state_buf contents] + seq_base(s) + h_last_off_in_seq)
               + (size_t) idx * Q4M_HC_DIM;
    }

    id<MTLComputePipelineState> gemv_pipeline(uint32_t dtype) const {
        if (dtype == Q4M_TYPE_Q8_0)   return p_gemv_q8_0;
        if (dtype == Q4M_TYPE_Q4_0)   return p_gemv_q4_0;
        if (dtype == Q4M_TYPE_IQ4_NL) return p_gemv_iq4_nl;
        if (dtype == Q4M_TYPE_Q6_K)   return p_gemv_q6_K;
        if (dtype == Q4M_TYPE_BF16)   return p_gemv_bf16;
        if (dtype == Q4M_TYPE_F16)    return p_gemv_f16;
        return p_gemv_f32;
    }

    id<MTLComputePipelineState> gemm_pipeline(uint32_t dtype, bool f16_acc = false) const {
        if (f16_acc) {
            if (dtype == Q4M_TYPE_Q8_0) return p_gemm_f16acc_q8_0;
            if (dtype == Q4M_TYPE_Q4_0) return p_gemm_f16acc_q4_0;
            if (dtype == Q4M_TYPE_BF16) return p_gemm_f16acc_bf16;
            if (dtype == Q4M_TYPE_F16)  return p_gemm_f16acc_f16;
            if (dtype == Q4M_TYPE_F32)  return p_gemm_f16acc_f32;
        }
        if (dtype == Q4M_TYPE_Q8_0)   return p_gemm_q8_0;
        if (dtype == Q4M_TYPE_Q4_0)   return p_gemm_q4_0;
        if (dtype == Q4M_TYPE_IQ4_NL) return p_gemm_iq4_nl;
        if (dtype == Q4M_TYPE_Q6_K)   return p_gemm_q6_K;
        if (dtype == Q4M_TYPE_BF16)   return p_gemm_bf16;
        if (dtype == Q4M_TYPE_F16)    return p_gemm_f16;
        return p_gemm_f32;
    }

    id<MTLComputePipelineState> moe_gu_pipeline(uint32_t gd, uint32_t ud) const {
        if (gd == Q4M_TYPE_IQ4_NL && ud == Q4M_TYPE_IQ4_NL) return p_moe_gu_iq4nl_iq4nl;
        if (gd == Q4M_TYPE_IQ4_NL && ud == Q4M_TYPE_Q6_K)   return p_moe_gu_iq4nl_q6k;
        if (gd == Q4M_TYPE_Q6_K   && ud == Q4M_TYPE_IQ4_NL) return p_moe_gu_q6k_iq4nl;
        if (gd == Q4M_TYPE_Q6_K   && ud == Q4M_TYPE_Q6_K)   return p_moe_gu_q6k_q6k;
        if (gd == Q4M_TYPE_Q4_0   && ud == Q4M_TYPE_Q4_0)   return p_moe_gu_q40_q40;
        if (gd == Q4M_TYPE_Q8_0   && ud == Q4M_TYPE_Q8_0)   return p_moe_gu_q80_q80;
        return p_moe_gu_generic;
    }

    id<MTLComputePipelineState> moe_gu_dedup_pipeline(uint32_t gd, uint32_t ud) const {
        if (gd == Q4M_TYPE_IQ4_NL && ud == Q4M_TYPE_IQ4_NL) return p_moe_gu_dedup_iq4nl_iq4nl;
        if (gd == Q4M_TYPE_IQ4_NL && ud == Q4M_TYPE_Q6_K)   return p_moe_gu_dedup_iq4nl_q6k;
        if (gd == Q4M_TYPE_Q6_K   && ud == Q4M_TYPE_IQ4_NL) return p_moe_gu_dedup_q6k_iq4nl;
        if (gd == Q4M_TYPE_Q6_K   && ud == Q4M_TYPE_Q6_K)   return p_moe_gu_dedup_q6k_q6k;
        if (gd == Q4M_TYPE_Q4_0   && ud == Q4M_TYPE_Q4_0)   return p_moe_gu_dedup_q40_q40;
        if (gd == Q4M_TYPE_Q8_0   && ud == Q4M_TYPE_Q8_0)   return p_moe_gu_dedup_q80_q80;
        return nil;
    }

    id<MTLComputePipelineState> moe_down_pipeline(uint32_t dd) const {
        if (dd == Q4M_TYPE_IQ4_NL) return p_moe_down_iq4nl;
        if (dd == Q4M_TYPE_Q6_K)   return p_moe_down_q6k;
        if (dd == Q4M_TYPE_Q4_0)   return p_moe_down_q40;
        if (dd == Q4M_TYPE_Q8_0)   return p_moe_down_q80;
        return p_moe_down_generic;
    }

    id<MTLComputePipelineState> moe_down_dedup_pipeline(uint32_t dd, uint32_t T) const {
        if (T < 2u || T > 4u) return nil;
        const uint32_t idx = T - 2u;
        if (dd == Q4M_TYPE_IQ4_NL) return p_moe_down_dedup_iq4nl[idx];
        if (dd == Q4M_TYPE_Q6_K)   return p_moe_down_dedup_q6k[idx];
        if (dd == Q4M_TYPE_Q4_0)   return p_moe_down_dedup_q40[idx];
        if (dd == Q4M_TYPE_Q8_0)   return p_moe_down_dedup_q80[idx];
        return nil;
    }

    void encode_gemv(
            id<MTLComputeCommandEncoder> enc,
            id<MTLBuffer>                w_buf,
            const tensor_slice         & w,
            id<MTLBuffer>                src_x,
            id<MTLBuffer>                hc_inj,
            id<MTLBuffer>                dst,
            uint32_t                     n_tokens,
            uint32_t                     dst_stride,
            uint32_t                     flags) {
        q4m_kargs_gemv args = {};
        args.w_off      = w.off;
        args.ne00       = w.ne0;
        args.ne01       = w.ne1;
        args.n_tokens   = n_tokens;
        args.dst_stride = dst_stride;
        args.flags      = flags;

        const bool use_mma = (n_tokens >= 2u && n_tokens <= 8u) &&
                             (w.dtype == Q4M_TYPE_Q8_0 || w.dtype == Q4M_TYPE_Q4_0);
        if (use_mma) {
            id<MTLComputePipelineState> mp = (w.dtype == Q4M_TYPE_Q8_0) ? p_gemv_mma_q8_0 : p_gemv_mma_q4_0;
            [enc setComputePipelineState:mp];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:w_buf  offset:0 atIndex:1];
            [enc setBuffer:src_x  offset:0 atIndex:2];
            [enc setBuffer:(hc_inj ? hc_inj : buf_hc_inj) offset:0 atIndex:3];
            [enc setBuffer:dst    offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((w.ne1 + 15u) / 16u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            return;
        }

        [enc setComputePipelineState:gemv_pipeline(w.dtype)];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:w_buf  offset:0 atIndex:1];
        [enc setBuffer:src_x  offset:0 atIndex:2];
        [enc setBuffer:(hc_inj ? hc_inj : buf_hc_inj) offset:0 atIndex:3];
        [enc setBuffer:dst    offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((w.ne1 + 7u) / 8u, n_tokens, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    void encode_gemm(
            id<MTLComputeCommandEncoder> enc,
            id<MTLBuffer>                w_buf,
            const tensor_slice         & w,
            id<MTLBuffer>                src_x_f16,
            id<MTLBuffer>                dst_f32,
            uint32_t                     n_tokens,
            uint32_t                     dst_stride,
            uint32_t                     flags,
            bool                         f16_acc = false) {
        q4m_kargs_gemm args = {};
        args.w_off      = w.off;
        args.M          = w.ne1;
        args.N          = n_tokens;
        args.K          = w.ne0;
        args.dst_stride = dst_stride;
        args.flags      = flags;

        [enc setComputePipelineState:gemm_pipeline(w.dtype, f16_acc)];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:w_buf     offset:0 atIndex:1];
        [enc setBuffer:src_x_f16 offset:0 atIndex:2];
        [enc setBuffer:dst_f32   offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_tokens + 63u) / 64u, (w.ne1 + 63u) / 64u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    }

    void encode_f32_to_f16(
            id<MTLComputeCommandEncoder> enc,
            id<MTLBuffer>                src,
            id<MTLBuffer>                dst,
            uint32_t                     n_tokens,
            uint32_t                     dim) {
        q4m_kargs_embd args = { 0, n_tokens, dim };
        [enc setComputePipelineState:p_f32_to_f16];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:src offset:0 atIndex:1];
        [enc setBuffer:dst offset:0 atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake((dim + 255u) / 256u, n_tokens, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
    }

    void encode_hc_mix(
            id<MTLComputeCommandEncoder> enc,
            const hc_weights           & hc,
            uint32_t                     T,
            bool                         is_prefill) {
        const auto & w = model->weights;
        q4m_kargs_hc args = {};
        args.w_norm_off          = hc.norm.off;
        args.w_down_off          = hc.down_inject.off;
        args.w_up_off            = hc.up.off;
        args.w_inj_off           = hc.inject.off;
        args.n_tokens            = T;
        args.has_inject          = hc.has_inject ? 1u : 0u;
        args.has_merged_down_inj = hc.has_merged ? 1u : 0u;
        args.down_dtype          = hc.down_inject.dtype;
        args.up_dtype            = hc.up.dtype;
        args.inj_dtype           = hc.inject.dtype;
        const bool xn_f16_only = is_prefill && (!hc.has_inject || hc.has_merged);
        args.eps     = w.rms_eps;
        args.xn_mode = xn_f16_only ? 2u : (is_prefill ? 1u : 0u);

        [enc setComputePipelineState:p_hc_norm];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:w.trunk_buf offset:0 atIndex:1];
        [enc setBuffer:buf_res_hc  offset:0 atIndex:2];
        [enc setBuffer:buf_hc_xn   offset:0 atIndex:3];
        [enc setBuffer:buf_hc_xn_h offset:0 atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(Q4M_HC_MULT, T, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (!is_prefill) {
            const uint32_t n_rows = hc.has_inject ? Q4M_HC_DOWN_INJ_DIM : Q4M_HC_LR;
            const bool use_mma = (T >= 2u && T <= 8u) && (!hc.has_inject || hc.has_merged) &&
                                 (hc.down_inject.dtype == Q4M_TYPE_Q8_0 || hc.down_inject.dtype == Q4M_TYPE_Q4_0);
            if (use_mma) {
                id<MTLComputePipelineState> mp = (hc.down_inject.dtype == Q4M_TYPE_Q8_0)
                    ? p_hc_down_inject_silu_mma_q8 : p_hc_down_inject_silu_mma_q4;
                [enc setComputePipelineState:mp];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:w.trunk_buf offset:0 atIndex:1];
                [enc setBuffer:buf_hc_xn   offset:0 atIndex:2];
                [enc setBuffer:buf_hc_lo   offset:0 atIndex:3];
                [enc setBuffer:buf_hc_inj  offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_rows + 15u) / 16u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                [enc setComputePipelineState:p_hc_down_inject_silu];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:w.trunk_buf offset:0 atIndex:1];
                [enc setBuffer:buf_hc_xn   offset:0 atIndex:2];
                [enc setBuffer:buf_hc_lo   offset:0 atIndex:3];
                [enc setBuffer:buf_hc_inj  offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((n_rows + 7u) / 8u, T, 1u)
                    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            }
        } else {
            const uint32_t stride = hc.has_merged ? Q4M_HC_DOWN_INJ_DIM : Q4M_HC_LR;
            encode_gemm(enc, w.trunk_buf, hc.down_inject, buf_hc_xn_h, buf_qkvz, T, stride, 0u, true);
            if (hc.has_inject && !hc.has_merged) {
                encode_gemv(enc, w.trunk_buf, hc.inject, buf_hc_xn, nil, buf_hc_inj, T, Q4M_HC_MULT, 0u);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_hc_scale_silu];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:buf_qkvz   offset:0 atIndex:1];
            [enc setBuffer:buf_hc_lo  offset:0 atIndex:2];
            [enc setBuffer:buf_hc_inj offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(1u, T, 1u)
                threadsPerThreadgroup:MTLSizeMake(Q4M_HC_LR, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (is_prefill) {
            encode_f32_to_f16(enc, buf_hc_lo, buf_hc_mixed_h, T, Q4M_HC_LR);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_gemm(enc, w.trunk_buf, hc.up, buf_hc_mixed_h, buf_qkvz, T, Q4M_HC_DIM, 0u, true);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_hc_up_mix_epilogue];
            [enc setBytes:&args length:sizeof(args) atIndex:0];
            [enc setBuffer:buf_qkvz     offset:0 atIndex:1];
            [enc setBuffer:buf_hc_xn_h  offset:0 atIndex:2];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 256u, T, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            const bool use_mma_up = (T >= 2u) &&
                                    (hc.up.dtype == Q4M_TYPE_Q8_0 || hc.up.dtype == Q4M_TYPE_Q4_0);
            if (use_mma_up) {
                id<MTLComputePipelineState> mp = (hc.up.dtype == Q4M_TYPE_Q8_0) ? p_hc_up_mix_mma_q8 : p_hc_up_mix_mma_q4;
                [enc setComputePipelineState:mp];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
                [enc setBuffer:buf_hc_lo    offset:0 atIndex:2];
                [enc setBuffer:buf_hc_xn    offset:0 atIndex:3];
                [enc setBuffer:buf_hc_mixed offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 8u, (T + 7u) / 8u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                [enc setComputePipelineState:p_hc_up_mix];
                [enc setBytes:&args length:sizeof(args) atIndex:0];
                [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
                [enc setBuffer:buf_hc_lo    offset:0 atIndex:2];
                [enc setBuffer:buf_hc_xn    offset:0 atIndex:3];
                [enc setBuffer:buf_hc_mixed offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 8u, T, 1u)
                    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    void encode_hc_combine(
            id<MTLComputeCommandEncoder> enc,
            id<MTLBuffer>                block_out,
            uint32_t                     T) {
        q4m_kargs_embd args = { 0, T, Q4M_N_EMBD };
        [enc setComputePipelineState:p_hc_combine];
        [enc setBytes:&args length:sizeof(args) atIndex:0];
        [enc setBuffer:block_out  offset:0 atIndex:1];
        [enc setBuffer:buf_hc_inj offset:0 atIndex:2];
        [enc setBuffer:buf_res_hc offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 256u, T, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    void encode_full_attn(
            id<MTLComputeCommandEncoder> enc,
            const layer_weights        & lw,
            uint32_t                     sid,
            uint32_t                     a_ord,
            id<MTLBuffer>                pos_buf,
            NSUInteger                   pos_buf_off,
            uint32_t                     q_pos_base,
            uint32_t                     kv_len,
            uint32_t                     T,
            bool                         is_prefill) {
        const auto & w = model->weights;
        const bool is_sparse = (kv_len > Q4M_IDX_TOP_K);

        if (!is_prefill) {
            encode_gemv(enc, w.trunk_buf, lw.wqkvg,        buf_hc_mixed, nil, buf_qkvz,  T, Q4M_ATTN_QKVG_DIM, 0u);
            encode_gemv(enc, w.trunk_buf, lw.index_k_proj, buf_hc_mixed, nil, buf_idx_k, T, Q4M_IDX_HEAD_DIM,  0u);
            if (is_sparse) {
                encode_gemv(enc, w.trunk_buf, lw.index_q_proj, buf_hc_mixed, nil, buf_idx_q, T, Q4M_IDX_Q_DIM, 0u);
            }
        } else {
            encode_f32_to_f16(enc, buf_hc_mixed, buf_hc_mixed_h, T, Q4M_N_EMBD);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_gemm(enc, w.trunk_buf, lw.wqkvg,        buf_hc_mixed_h, buf_qkvz,  T, Q4M_ATTN_QKVG_DIM, 0u, true);
            encode_gemm(enc, w.trunk_buf, lw.index_k_proj, buf_hc_mixed_h, buf_idx_k, T, Q4M_IDX_HEAD_DIM,  0u, true);
            if (is_sparse) {
                encode_gemm(enc, w.trunk_buf, lw.index_q_proj, buf_hc_mixed_h, buf_idx_q, T, Q4M_IDX_Q_DIM, 0u, true);
            }
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        {
            q4m_kargs_attn_prep pa = {};
            pa.k_cache_off    = k_cache_off(sid, a_ord);
            pa.v_cache_off    = v_cache_off(sid, a_ord);
            pa.q_norm_off     = lw.attn_q_norm.off;
            pa.k_norm_off     = lw.attn_k_norm.off;
            pa.n_tokens       = T;
            pa.kv_cap         = kv_cap;
            pa.eps            = w.rms_eps;
            pa.rope_freq_base = rope_freq_base;

            [enc setComputePipelineState:p_attn_prep_rope_kv];
            [enc setBytes:&pa length:sizeof(pa) atIndex:0];
            [enc setBuffer:w.trunk_buf  offset:0           atIndex:1];
            [enc setBuffer:buf_qkvz     offset:0           atIndex:2];
            [enc setBuffer:pos_buf      offset:pos_buf_off atIndex:3];
            [enc setBuffer:buf_gdn_conv offset:0           atIndex:4];
            [enc setBuffer:state_buf    offset:0           atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(20u, T, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        }

        q4m_kargs_idx ia = {};
        ia.idx_raw_off    = idx_raw_off(sid, a_ord);
        ia.idx_pool_off   = idx_pool_off(sid, a_ord);
        ia.k_norm_off     = lw.index_k_norm.off;
        ia.q_norm_off     = lw.index_q_norm.off;
        ia.n_tokens       = T;
        ia.kv_len         = kv_len;
        ia.q_pos_base     = q_pos_base;
        ia.kv_cap         = kv_cap;
        ia.eps            = w.rms_eps;
        ia.rope_freq_base = rope_freq_base;

        [enc setComputePipelineState:p_idx_k_store];
        [enc setBytes:&ia length:sizeof(ia) atIndex:0];
        [enc setBuffer:buf_idx_k offset:0           atIndex:1];
        [enc setBuffer:pos_buf   offset:pos_buf_off atIndex:2];
        [enc setBuffer:state_buf offset:0           atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, T, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const uint32_t pool_start = q_pos_base / Q4M_IDX_KPOOL;
        const uint32_t pool_end   = kv_len / Q4M_IDX_KPOOL;
        if (pool_end > pool_start) {
            [enc setComputePipelineState:p_idx_k_pool];
            [enc setBytes:&ia length:sizeof(ia) atIndex:0];
            [enc setBuffer:w.trunk_buf offset:0 atIndex:1];
            [enc setBuffer:state_buf   offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(pool_end - pool_start, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        if (is_sparse) {
            const uint32_t n_pools_total = kv_len / Q4M_IDX_KPOOL;
            [enc setComputePipelineState:p_idx_q_prep_prefill];
            [enc setBytes:&ia length:sizeof(ia) atIndex:0];
            [enc setBuffer:w.trunk_buf offset:0           atIndex:1];
            [enc setBuffer:buf_idx_q   offset:0           atIndex:2];
            [enc setBuffer:pos_buf     offset:pos_buf_off atIndex:3];
            [enc setBuffer:buf_hc_xn_h offset:0           atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(T, Q4M_IDX_N_HEAD, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (n_pools_total > 0u) {
                if (is_prefill) {
                    [enc setComputePipelineState:p_idx_score_gemm_prefill];
                    [enc setBytes:&ia length:sizeof(ia) atIndex:0];
                    [enc setBuffer:state_buf      offset:0           atIndex:1];
                    [enc setBuffer:buf_hc_xn_h    offset:0           atIndex:2];
                    [enc setBuffer:pos_buf        offset:pos_buf_off atIndex:3];
                    [enc setBuffer:buf_idx_scores offset:0           atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((n_pools_total + 63u) / 64u, (T + 63u) / 64u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                } else {
                    [enc setComputePipelineState:p_idx_score_decode];
                    [enc setBytes:&ia length:sizeof(ia) atIndex:0];
                    [enc setBuffer:state_buf      offset:0           atIndex:1];
                    [enc setBuffer:buf_hc_xn_h    offset:0           atIndex:2];
                    [enc setBuffer:pos_buf        offset:pos_buf_off atIndex:3];
                    [enc setBuffer:buf_idx_scores offset:0           atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake((n_pools_total + 63u) / 64u, T, 1u)
                        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            [enc setComputePipelineState:p_idx_topk_only];
            [enc setBytes:&ia length:sizeof(ia) atIndex:0];
            [enc setBuffer:pos_buf           offset:pos_buf_off atIndex:1];
            [enc setBuffer:buf_idx_scores    offset:0           atIndex:2];
            [enc setBuffer:buf_idx_top_pools offset:0           atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        q4m_kargs_fa fa = {};
        fa.k_cache_off = k_cache_off(sid, a_ord);
        fa.v_cache_off = v_cache_off(sid, a_ord);
        fa.n_tokens    = T;
        fa.kv_len      = kv_len;
        fa.kv_cap      = kv_cap;
        fa.q_pos_base  = q_pos_base;
        fa.is_sparse   = is_sparse ? 1u : 0u;

        if (!is_prefill) {
            const uint32_t eff_kv = is_sparse ? Q4M_IDX_TOP_K : kv_len;
            const uint32_t n_splits = (eff_kv >= 512u) ? 16u : (eff_kv >= 128u ? 8u : 1u);
            fa.n_splits = n_splits;

            [enc setComputePipelineState:p_attn_fa_decode_split];
            [enc setBytes:&fa length:sizeof(fa) atIndex:0];
            [enc setBuffer:buf_gdn_conv      offset:0 atIndex:1];
            [enc setBuffer:state_buf         offset:0 atIndex:2];
            [enc setBuffer:buf_idx_top_pools offset:0 atIndex:3];
            [enc setBuffer:buf_fa_partial    offset:0 atIndex:4];
            [enc setBuffer:buf_gdn_out       offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(4u, n_splits, T)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (n_splits > 1u) {
                [enc setComputePipelineState:p_attn_fa_decode_reduce];
                [enc setBytes:&fa length:sizeof(fa) atIndex:0];
                [enc setBuffer:buf_fa_partial offset:0 atIndex:1];
                [enc setBuffer:buf_gdn_conv   offset:0 atIndex:2];
                [enc setBuffer:buf_gdn_out    offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_ATTN_N_HEAD, T, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            encode_gemv(enc, w.trunk_buf, lw.wo, buf_gdn_out, buf_hc_inj, buf_res_hc, T, Q4M_HC_DIM, 2u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            if (!is_sparse) {
                if (!kv_f16) {
                    [enc setComputePipelineState:p_attn_kv_dequant_q8_f16];
                    [enc setBytes:&fa length:sizeof(fa) atIndex:0];
                    [enc setBuffer:state_buf  offset:0 atIndex:1];
                    [enc setBuffer:buf_gdn_wy offset:0 atIndex:2];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4M_ATTN_N_HEAD_KV, kv_len, 2u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }

                [enc setComputePipelineState:p_attn_fa_prefill_gated];
                [enc setBytes:&fa length:sizeof(fa) atIndex:0];
                [enc setBuffer:buf_gdn_conv offset:0 atIndex:1];
                [enc setBuffer:(kv_f16 ? state_buf : buf_gdn_wy) offset:0 atIndex:2];
                [enc setBuffer:buf_hc_xn_h  offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_ATTN_N_HEAD, (T + 15u) / 16u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            } else {
                [enc setComputePipelineState:p_attn_fa_prefill_sparse];
                [enc setBytes:&fa length:sizeof(fa) atIndex:0];
                [enc setBuffer:buf_gdn_conv      offset:0 atIndex:1];
                [enc setBuffer:state_buf         offset:0 atIndex:2];
                [enc setBuffer:buf_idx_top_pools offset:0 atIndex:3];
                [enc setBuffer:buf_hc_xn_h       offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_ATTN_N_HEAD_KV, T, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_gemm(enc, w.trunk_buf, lw.wo, buf_hc_xn_h, buf_hc_mixed, T, Q4M_N_EMBD, 0u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_hc_combine(enc, buf_hc_mixed, T);
        }
    }

    q4m_kargs_moe make_moe_kargs(
            const layer_weights & lw,
            uint32_t              layer,
            uint32_t              T,
            bool                  cache_mode,
            uint32_t              phase_mask) const {
        const auto & w = model->weights;
        q4m_kargs_moe ma = {};
        ma.router_off    = lw.moe_router.off;
        ma.sh_gate_off   = lw.moe_sh_gate_w.off;
        if (cache_mode) {
            const auto & d = w.exp_desc[layer];
            ma.gate_exp_off = 0u;
            ma.up_exp_off   = d.slot_up_off;
            ma.down_exp_off = d.slot_down_off;
        } else {
            ma.gate_exp_off = lw.moe_gate_exps.off;
            ma.up_exp_off   = lw.moe_up_exps.off;
            ma.down_exp_off = lw.moe_down_exps.off;
        }
        ma.sh_g_off      = lw.moe_sh_gate.off;
        ma.sh_u_off      = lw.moe_sh_up.off;
        ma.sh_d_off      = lw.moe_sh_down.off;
        ma.n_tokens      = T;
        ma.gate_dtype    = lw.moe_gate_exps.dtype;
        ma.up_dtype      = lw.moe_merged_gu ? lw.moe_gate_exps.dtype : lw.moe_up_exps.dtype;
        ma.down_dtype    = lw.moe_down_exps.dtype;
        ma.sh_g_dtype    = lw.moe_sh_gate.dtype;
        ma.sh_u_dtype    = lw.moe_sh_up.dtype;
        ma.sh_d_dtype    = lw.moe_sh_down.dtype;
        ma.router_dtype  = lw.moe_router.dtype;
        ma.sh_gate_dtype = lw.moe_sh_gate_w.dtype;
        ma.is_merged_gu  = lw.moe_merged_gu ? 1u : 0u;
        ma.w_scale       = w.expert_weights_scale;
        ma.cache_mode    = cache_mode ? 1u : 0u;
        ma.phase_mask    = phase_mask;
        return ma;
    }

    struct prefill_moe_pipes {
        id<MTLComputePipelineState> sh_gu  = nil;
        id<MTLComputePipelineState> sh_dn  = nil;
        id<MTLComputePipelineState> gu     = nil;
        id<MTLComputePipelineState> gu_hot = nil;
        id<MTLComputePipelineState> dn     = nil;
        id<MTLComputePipelineState> dn_hot = nil;

        bool valid() const { return sh_gu && sh_dn && gu && dn; }
    };

    prefill_moe_pipes select_prefill_moe_pipes(const q4m_kargs_moe & ma) const {
        prefill_moe_pipes pp;
        pp.sh_gu = (ma.sh_g_dtype == Q4M_TYPE_Q8_0 && ma.sh_u_dtype == Q4M_TYPE_Q8_0) ? p_moe_shexp_gu_mma_q8 :
                   (ma.sh_g_dtype == Q4M_TYPE_Q4_0 && ma.sh_u_dtype == Q4M_TYPE_Q4_0) ? p_moe_shexp_gu_mma_q4 : nil;
        pp.sh_dn = (ma.sh_d_dtype == Q4M_TYPE_Q8_0) ? p_moe_shexp_down_mma_q8 :
                   (ma.sh_d_dtype == Q4M_TYPE_Q4_0) ? p_moe_shexp_down_mma_q4 : nil;

        if      (ma.gate_dtype == Q4M_TYPE_IQ4_NL && ma.up_dtype == Q4M_TYPE_IQ4_NL) { pp.gu = p_moe_gu_prefill_mma_iq4nl;        pp.gu_hot = p_moe_gu_prefill_hot_iq4nl_iq4nl; }
        else if (ma.gate_dtype == Q4M_TYPE_Q4_0   && ma.up_dtype == Q4M_TYPE_Q4_0)   { pp.gu = p_moe_gu_prefill_mma_q40;          pp.gu_hot = p_moe_gu_prefill_hot_q40_q40;     }
        else if (ma.gate_dtype == Q4M_TYPE_Q8_0   && ma.up_dtype == Q4M_TYPE_Q8_0)   { pp.gu = p_moe_gu_prefill_mma_q80;          pp.gu_hot = p_moe_gu_prefill_hot_q80_q80;     }
        else if (ma.gate_dtype == Q4M_TYPE_IQ4_NL && ma.up_dtype == Q4M_TYPE_Q6_K)   { pp.gu = p_moe_gu_prefill_mixed_iq4nl_q6k;  pp.gu_hot = p_moe_gu_prefill_hot_iq4nl_q6k;   }
        else if (ma.gate_dtype == Q4M_TYPE_Q6_K   && ma.up_dtype == Q4M_TYPE_IQ4_NL) { pp.gu = p_moe_gu_prefill_mixed_q6k_iq4nl;  pp.gu_hot = p_moe_gu_prefill_hot_q6k_iq4nl;   }
        else if (ma.gate_dtype == Q4M_TYPE_Q6_K   && ma.up_dtype == Q4M_TYPE_Q6_K)   { pp.gu = p_moe_gu_prefill_mixed_q6k_q6k;    pp.gu_hot = p_moe_gu_prefill_hot_q6k_q6k;     }

        if      (ma.down_dtype == Q4M_TYPE_IQ4_NL) { pp.dn = p_moe_down_prefill_mma_iq4nl; pp.dn_hot = p_moe_down_prefill_hot_iq4nl; }
        else if (ma.down_dtype == Q4M_TYPE_Q4_0)   { pp.dn = p_moe_down_prefill_mma_q40;   pp.dn_hot = p_moe_down_prefill_hot_q40;   }
        else if (ma.down_dtype == Q4M_TYPE_Q8_0)   { pp.dn = p_moe_down_prefill_mma_q80;   pp.dn_hot = p_moe_down_prefill_hot_q80;   }
        else if (ma.down_dtype == Q4M_TYPE_Q6_K)   { pp.dn = p_moe_down_prefill_q6k;       pp.dn_hot = p_moe_down_prefill_hot_q6k;   }
        return pp;
    }

    template <typename SyncFn>
    bool encode_moe_impl(
            __strong id<MTLComputeCommandEncoder> & enc,
            const layer_weights                   & lw,
            id<MTLBuffer>                           exp_buf,
            uint32_t                                T,
            SyncFn                               && sync_stage,
            NSUInteger                              exp_buf_off = 0u) {
        const auto & w = model->weights;
        q4m_kargs_moe ma = make_moe_kargs(lw, 0u, T, false, 0u);

        // Grouped 8x8 MMA prefill MoE for T > 4
        if (T > 4u) {
            const prefill_moe_pipes pp = select_prefill_moe_pipes(ma);
            if (pp.valid()) {
                const uint32_t n_t8           = (T + 7u) / 8u;
                const uint32_t max_cold_tiles = std::min<uint32_t>(Q4M_MOE_MAX_TILES, Q4M_N_EXPERT + (T * Q4M_N_EXPERT_USED + 7u) / 8u);
                const uint32_t max_hot_tiles  = std::min<uint32_t>(Q4M_MOE_MAX_HOT_TILES, (T * Q4M_N_EXPERT_USED) / 16u);

                encode_f32_to_f16(enc, buf_hc_mixed, buf_hc_mixed_h, T, Q4M_N_EMBD);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_gemm(enc, w.trunk_buf, lw.moe_router, buf_hc_mixed_h, buf_moe_logits, T, Q4M_N_EXPERT, 0u, true);
                [enc setComputePipelineState:p_moe_shexp_gate_prefill];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
                [enc setBuffer:buf_hc_mixed offset:0 atIndex:2];
                [enc setBuffer:buf_moe_wts  offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_moe_router_topk];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:buf_moe_logits offset:0 atIndex:1];
                [enc setBuffer:buf_moe_ids    offset:0 atIndex:2];
                [enc setBuffer:buf_moe_wts    offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_moe_prefill_group];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:buf_moe_ids      offset:0 atIndex:1];
                [enc setBuffer:buf_moe_grp      offset:0 atIndex:2];
                [enc setBuffer:buf_prefill_hist offset:(NSUInteger) Q4M_N_LAYER * Q4M_N_EXPERT * sizeof(uint32_t) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (!sync_stage(PROF_MOE_ROUTER)) return false;

                // Shared + hot routed + cold routed Gate+Up+SwiGLU run concurrently into disjoint slots of buf_moe_mid
                [enc setComputePipelineState:pp.sh_gu];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
                [enc setBuffer:buf_hc_mixed offset:0 atIndex:2];
                [enc setBuffer:buf_moe_mid  offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_SHEXP / 16u, n_t8, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                if (max_hot_tiles > 0u) {
                    [enc setComputePipelineState:pp.gu_hot];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                    [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:1];
                    [enc setBuffer:buf_hc_mixed  offset:0           atIndex:2];
                    [enc setBuffer:buf_moe_grp   offset:0           atIndex:3];
                    [enc setBuffer:buf_moe_mid   offset:0           atIndex:4];
                    [enc setBuffer:buf_exp_slots offset:0           atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_EXP / 64u, max_hot_tiles, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }

                [enc setComputePipelineState:pp.gu];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:1];
                [enc setBuffer:buf_hc_mixed  offset:0           atIndex:2];
                [enc setBuffer:buf_moe_grp   offset:0           atIndex:3];
                [enc setBuffer:buf_moe_mid   offset:0           atIndex:4];
                [enc setBuffer:buf_exp_slots offset:0           atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_EXP / 16u, max_cold_tiles, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                if (!sync_stage(PROF_MOE_GU)) return false;

                // Shared expert Down initializes buf_hc_mixed[T, 2048] (zero memset needed)
                [enc setComputePipelineState:pp.sh_dn];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
                [enc setBuffer:buf_moe_mid  offset:0 atIndex:2];
                [enc setBuffer:buf_moe_wts  offset:0 atIndex:3];
                [enc setBuffer:buf_hc_mixed offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 16u, n_t8, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                // Hot + cold routed experts Down atomically accumulate into buf_hc_mixed[T, 2048]
                if (max_hot_tiles > 0u) {
                    [enc setComputePipelineState:pp.dn_hot];
                    [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                    [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:1];
                    [enc setBuffer:buf_moe_mid   offset:0           atIndex:2];
                    [enc setBuffer:buf_moe_grp   offset:0           atIndex:3];
                    [enc setBuffer:buf_moe_wts   offset:0           atIndex:4];
                    [enc setBuffer:buf_hc_mixed  offset:0           atIndex:5];
                    [enc setBuffer:buf_exp_slots offset:0           atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 64u, max_hot_tiles, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }

                [enc setComputePipelineState:pp.dn];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:1];
                [enc setBuffer:buf_moe_mid   offset:0 atIndex:2];
                [enc setBuffer:buf_moe_grp   offset:0 atIndex:3];
                [enc setBuffer:buf_moe_wts   offset:0 atIndex:4];
                [enc setBuffer:buf_hc_mixed  offset:0 atIndex:5];
                [enc setBuffer:buf_exp_slots offset:0 atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 16u, max_cold_tiles, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_hc_combine(enc, buf_hc_mixed, T);
                return sync_stage(PROF_MOE_DOWN);
            }
        }

        {
            const bool use_mt = (T >= 2u && T <= 4u);
            [enc setComputePipelineState:(use_mt ? p_moe_router_logits_mt[T - 2u] : p_moe_router_logits)];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf    offset:0 atIndex:1];
            [enc setBuffer:buf_hc_mixed   offset:0 atIndex:2];
            [enc setBuffer:buf_moe_logits offset:0 atIndex:3];
            [enc setBuffer:buf_moe_wts    offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(65u, use_mt ? 1u : T, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:p_moe_router_topk];
        [enc setBytes:&ma length:sizeof(ma) atIndex:0];
        [enc setBuffer:buf_moe_logits offset:0 atIndex:1];
        [enc setBuffer:buf_moe_ids    offset:0 atIndex:2];
        [enc setBuffer:buf_moe_wts    offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        id<MTLComputePipelineState> dedup_gu = (T >= 2u && T <= 4u) ? moe_gu_dedup_pipeline(ma.gate_dtype, ma.up_dtype) : nil;
        if (dedup_gu) {
            [enc setComputePipelineState:p_moe_router_dedup];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:buf_moe_ids   offset:0 atIndex:1];
            [enc setBuffer:buf_moe_dedup offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (!sync_stage(PROF_MOE_ROUTER)) return false;

        if (dedup_gu) {
            [enc setComputePipelineState:dedup_gu];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf   offset:0           atIndex:1];
            [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:2];
            [enc setBuffer:buf_hc_mixed  offset:0           atIndex:3];
            [enc setBuffer:buf_moe_dedup offset:0           atIndex:4];
            [enc setBuffer:buf_moe_mid   offset:0           atIndex:5];
            [enc setBuffer:buf_exp_slots offset:0           atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_EXP / 4u, 33u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            [enc setComputePipelineState:moe_gu_pipeline(ma.gate_dtype, ma.up_dtype)];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf   offset:0           atIndex:1];
            [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:2];
            [enc setBuffer:buf_hc_mixed  offset:0           atIndex:3];
            [enc setBuffer:buf_moe_ids   offset:0           atIndex:4];
            [enc setBuffer:buf_moe_mid   offset:0           atIndex:5];
            [enc setBuffer:buf_exp_slots offset:0           atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_EXP / 4u, Q4M_N_EXPERT_SLOTS, T)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        if (!sync_stage(PROF_MOE_GU)) return false;

        id<MTLComputePipelineState> dedup_down = (dedup_gu != nil) ? moe_down_dedup_pipeline(ma.down_dtype, T) : nil;
        if (dedup_down) {
            [enc setComputePipelineState:dedup_down];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf   offset:0           atIndex:1];
            [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:2];
            [enc setBuffer:buf_moe_mid   offset:0           atIndex:3];
            [enc setBuffer:buf_moe_dedup offset:0           atIndex:4];
            [enc setBuffer:buf_moe_wts   offset:0           atIndex:5];
            [enc setBuffer:buf_hc_inj    offset:0           atIndex:6];
            [enc setBuffer:buf_res_hc    offset:0           atIndex:7];
            [enc setBuffer:buf_exp_slots offset:0           atIndex:8];
            [enc setBuffer:buf_gdn_out   offset:0           atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 8u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            [enc setComputePipelineState:moe_down_pipeline(ma.down_dtype)];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf   offset:0           atIndex:1];
            [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:2];
            [enc setBuffer:buf_moe_mid   offset:0           atIndex:3];
            [enc setBuffer:buf_moe_ids   offset:0           atIndex:4];
            [enc setBuffer:buf_moe_wts   offset:0           atIndex:5];
            [enc setBuffer:buf_hc_inj    offset:0           atIndex:6];
            [enc setBuffer:buf_res_hc    offset:0           atIndex:7];
            [enc setBuffer:buf_exp_slots offset:0           atIndex:8];
            [enc setBuffer:buf_gdn_out   offset:0           atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 8u, T, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
        return sync_stage(PROF_MOE_DOWN);
    }

    void encode_moe(
            id<MTLComputeCommandEncoder> enc,
            const layer_weights        & lw,
            id<MTLBuffer>                exp_buf,
            uint32_t                     T,
            NSUInteger                   exp_buf_off = 0u) {
        encode_moe_impl(enc, lw, exp_buf, T, [](prof_stage) { return true; }, exp_buf_off);
    }

    // Streaming prefill MoE Part 1: router + topk + group + shared expert Gate+Up (runs before/overlapped with SSD IO)
    void encode_moe_prefill_pre(
            id<MTLComputeCommandEncoder> enc,
            const layer_weights        & lw,
            uint32_t                     layer,
            uint32_t                     T,
            bool                         include_shexp_gu) {
        const auto & w = model->weights;
        q4m_kargs_moe ma = make_moe_kargs(lw, layer, T, false, 0u);
        const prefill_moe_pipes pp = select_prefill_moe_pipes(ma);
        if (pp.valid()) {
            encode_f32_to_f16(enc, buf_hc_mixed, buf_hc_mixed_h, T, Q4M_N_EMBD);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_gemm(enc, w.trunk_buf, lw.moe_router, buf_hc_mixed_h, buf_moe_logits, T, Q4M_N_EXPERT, 0u, true);
            [enc setComputePipelineState:p_moe_shexp_gate_prefill];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_moe_wts  offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        } else {
            [enc setComputePipelineState:p_moe_router_logits];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf    offset:0 atIndex:1];
            [enc setBuffer:buf_hc_mixed   offset:0 atIndex:2];
            [enc setBuffer:buf_moe_logits offset:0 atIndex:3];
            [enc setBuffer:buf_moe_wts    offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(65u, T, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:p_moe_router_topk];
        [enc setBytes:&ma length:sizeof(ma) atIndex:0];
        [enc setBuffer:buf_moe_logits offset:0 atIndex:1];
        [enc setBuffer:buf_moe_ids    offset:0 atIndex:2];
        [enc setBuffer:buf_moe_wts    offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        const NSUInteger hist_off = (NSUInteger) std::min<uint32_t>(layer, Q4M_N_LAYER) * Q4M_N_EXPERT * sizeof(uint32_t);
        [enc setComputePipelineState:p_moe_prefill_group];
        [enc setBytes:&ma length:sizeof(ma) atIndex:0];
        [enc setBuffer:buf_moe_ids      offset:0        atIndex:1];
        [enc setBuffer:buf_moe_grp      offset:0        atIndex:2];
        [enc setBuffer:buf_prefill_hist offset:hist_off atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        if (pp.valid() && include_shexp_gu) {
            const uint32_t n_t8 = (T + 7u) / 8u;
            [enc setComputePipelineState:pp.sh_gu];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_moe_mid  offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_SHEXP / 16u, n_t8, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    // Streaming prefill MoE Part 2: routed Gate+Up + shared/routed Down + hc_combine
    void encode_moe_prefill_routed(
            id<MTLComputeCommandEncoder> enc,
            const layer_weights        & lw,
            uint32_t                     layer,
            id<MTLBuffer>                exp_buf,
            NSUInteger                   exp_buf_off,
            bool                         cache_mode,
            NSUInteger                   slot_off,
            uint32_t                     T,
            bool                         shexp_gu_done) {
        const auto & w = model->weights;
        q4m_kargs_moe ma = make_moe_kargs(lw, layer, T, cache_mode, 0u);
        const prefill_moe_pipes pp = select_prefill_moe_pipes(ma);
        if (pp.valid()) {
            const uint32_t n_t8           = (T + 7u) / 8u;
            const uint32_t max_cold_tiles = std::min<uint32_t>(Q4M_MOE_MAX_TILES, Q4M_N_EXPERT + (T * Q4M_N_EXPERT_USED + 7u) / 8u);
            const uint32_t max_hot_tiles  = std::min<uint32_t>(Q4M_MOE_MAX_HOT_TILES, (T * Q4M_N_EXPERT_USED) / 16u);

            if (!shexp_gu_done) {
                [enc setComputePipelineState:pp.sh_gu];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
                [enc setBuffer:buf_hc_mixed offset:0 atIndex:2];
                [enc setBuffer:buf_moe_mid  offset:0 atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_SHEXP / 16u, n_t8, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }

            if (max_hot_tiles > 0u) {
                [enc setComputePipelineState:pp.gu_hot];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:1];
                [enc setBuffer:buf_hc_mixed  offset:0           atIndex:2];
                [enc setBuffer:buf_moe_grp   offset:0           atIndex:3];
                [enc setBuffer:buf_moe_mid   offset:0           atIndex:4];
                [enc setBuffer:buf_exp_slots offset:slot_off    atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_EXP / 64u, max_hot_tiles, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }

            [enc setComputePipelineState:pp.gu];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:1];
            [enc setBuffer:buf_hc_mixed  offset:0           atIndex:2];
            [enc setBuffer:buf_moe_grp   offset:0           atIndex:3];
            [enc setBuffer:buf_moe_mid   offset:0           atIndex:4];
            [enc setBuffer:buf_exp_slots offset:slot_off    atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_EXP / 16u, max_cold_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:pp.sh_dn];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
            [enc setBuffer:buf_moe_mid  offset:0 atIndex:2];
            [enc setBuffer:buf_moe_wts  offset:0 atIndex:3];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 16u, n_t8, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (max_hot_tiles > 0u) {
                [enc setComputePipelineState:pp.dn_hot];
                [enc setBytes:&ma length:sizeof(ma) atIndex:0];
                [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:1];
                [enc setBuffer:buf_moe_mid   offset:0           atIndex:2];
                [enc setBuffer:buf_moe_grp   offset:0           atIndex:3];
                [enc setBuffer:buf_moe_wts   offset:0           atIndex:4];
                [enc setBuffer:buf_hc_mixed  offset:0           atIndex:5];
                [enc setBuffer:buf_exp_slots offset:slot_off    atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 64u, max_hot_tiles, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            }

            [enc setComputePipelineState:pp.dn];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:1];
            [enc setBuffer:buf_moe_mid   offset:0           atIndex:2];
            [enc setBuffer:buf_moe_grp   offset:0           atIndex:3];
            [enc setBuffer:buf_moe_wts   offset:0           atIndex:4];
            [enc setBuffer:buf_hc_mixed  offset:0           atIndex:5];
            [enc setBuffer:buf_exp_slots offset:slot_off    atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 16u, max_cold_tiles, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            encode_hc_combine(enc, buf_hc_mixed, T);
        } else {
            [enc setComputePipelineState:moe_gu_pipeline(ma.gate_dtype, ma.up_dtype)];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf   offset:0           atIndex:1];
            [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:2];
            [enc setBuffer:buf_hc_mixed  offset:0           atIndex:3];
            [enc setBuffer:buf_moe_ids   offset:0           atIndex:4];
            [enc setBuffer:buf_moe_mid   offset:0           atIndex:5];
            [enc setBuffer:buf_exp_slots offset:slot_off    atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_EXP / 4u, Q4M_N_EXPERT_SLOTS, T)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:moe_down_pipeline(ma.down_dtype)];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf   offset:0           atIndex:1];
            [enc setBuffer:exp_buf       offset:exp_buf_off atIndex:2];
            [enc setBuffer:buf_moe_mid   offset:0        atIndex:3];
            [enc setBuffer:buf_moe_ids   offset:0        atIndex:4];
            [enc setBuffer:buf_moe_wts   offset:0        atIndex:5];
            [enc setBuffer:buf_hc_inj    offset:0        atIndex:6];
            [enc setBuffer:buf_res_hc    offset:0        atIndex:7];
            [enc setBuffer:buf_exp_slots offset:slot_off atIndex:8];
            [enc setBuffer:buf_gdn_out   offset:0        atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 8u, T, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }
    }

    doorbell_step make_doorbell_step(uint32_t layer, uint32_t T) const {
        const auto & lw = (layer < Q4M_N_LAYER) ? model->weights.layers[layer] : model->weights.mtp.layer;
        q4m_kargs_moe ma = make_moe_kargs(lw, layer, T, true, 0u);
        id<MTLComputePipelineState> dedup_gu   = (T >= 2u && T <= 4u) ? moe_gu_dedup_pipeline(ma.gate_dtype, ma.up_dtype) : nil;
        id<MTLComputePipelineState> dedup_down = (dedup_gu != nil) ? moe_down_dedup_pipeline(ma.down_dtype, T) : nil;
        doorbell_step st = {};
        st.layer      = layer;
        st.dedup_off  = layer * Q4M_MOE_DEDUP_STRIDE;
        st.slot_off   = layer * Q4M_LAYER_SLOT_TBL_STRIDE;
        st.use_ids_t1 = (T == 1u);
        st.routed_y   = dedup_gu ? (T * Q4M_N_EXPERT_USED) : Q4M_N_EXPERT_USED;
        st.routed_z   = dedup_gu ? 1u : T;
        st.dn_y       = dedup_down ? 1u : T;
        return st;
    }

    // Streaming decode/verify (T <= 4): 2-phase overlapped MTLSharedEvent doorbell MoE
    // Leaves `enc` open after MOE_DOWN so caller continues directly into next layer prefix or LM head.
    bool encode_moe_doorbell_decode(
            id<MTLCommandBuffer>                    cb,
            __strong id<MTLComputeCommandEncoder> & enc,
            const layer_weights                   & lw,
            uint32_t                                layer,
            uint32_t                                T,
            NSUInteger                              dedup_off,
            NSUInteger                              slot_off,
            uint64_t                                g2c_val,
            uint64_t                                c2g_hit_val,
            uint64_t                                c2g_miss_val) {
        const auto & w = model->weights;
        id<MTLBuffer> cbuf = exp_cache->cache_buf();
        q4m_kargs_moe ma = make_moe_kargs(lw, layer, T, true, 0u);

        id<MTLComputePipelineState> dedup_gu = (T >= 2u && T <= 4u) ? moe_gu_dedup_pipeline(ma.gate_dtype, ma.up_dtype) : nil;
        id<MTLComputePipelineState> gu_pipe  = dedup_gu ? dedup_gu : moe_gu_pipeline(ma.gate_dtype, ma.up_dtype);
        const uint32_t routed_z = dedup_gu ? 1u : T;

        auto dispatch_gu_phase = [&](id<MTLComputeCommandEncoder> e, uint32_t phase, NSUInteger ind_off) {
            q4m_kargs_moe pm = ma;
            pm.phase_mask = phase;
            [e setComputePipelineState:gu_pipe];
            [e setBytes:&pm length:sizeof(pm) atIndex:0];
            [e setBuffer:w.trunk_buf   offset:0        atIndex:1];
            [e setBuffer:cbuf          offset:0        atIndex:2];
            [e setBuffer:buf_hc_mixed  offset:0        atIndex:3];
            [e setBuffer:(dedup_gu ? buf_db_dedup : buf_moe_ids) offset:(dedup_gu ? dedup_off : 0) atIndex:4];
            [e setBuffer:buf_moe_mid   offset:0        atIndex:5];
            [e setBuffer:buf_exp_slots offset:slot_off atIndex:6];
            if (ind_off != NSNotFound) {
                [e dispatchThreadgroupsWithIndirectBuffer:buf_exp_slots
                                     indirectBufferOffset:ind_off
                                    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            } else {
                [e dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_EXP / 4u, 1u, routed_z)
                    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            }
        };

        id<MTLComputePipelineState> dedup_down = (dedup_gu != nil) ? moe_down_dedup_pipeline(ma.down_dtype, T) : nil;
        id<MTLComputePipelineState> down_pipe  = dedup_down ? dedup_down : moe_down_pipeline(ma.down_dtype);

        auto dispatch_down_phase = [&](id<MTLComputeCommandEncoder> e, uint32_t phase, NSUInteger ind_off) {
            q4m_kargs_moe pm = ma;
            pm.phase_mask = phase;
            [e setComputePipelineState:down_pipe];
            [e setBytes:&pm length:sizeof(pm) atIndex:0];
            [e setBuffer:w.trunk_buf   offset:0        atIndex:1];
            [e setBuffer:cbuf          offset:0        atIndex:2];
            [e setBuffer:buf_moe_mid   offset:0        atIndex:3];
            [e setBuffer:(dedup_down ? buf_db_dedup : buf_moe_ids) offset:(dedup_down ? dedup_off : 0) atIndex:4];
            [e setBuffer:buf_moe_wts   offset:0        atIndex:5];
            [e setBuffer:buf_hc_inj    offset:0        atIndex:6];
            [e setBuffer:buf_res_hc    offset:0        atIndex:7];
            [e setBuffer:buf_exp_slots offset:slot_off atIndex:8];
            [e setBuffer:buf_gdn_out   offset:0        atIndex:9];
            if (ind_off != NSNotFound) {
                [e dispatchThreadgroupsWithIndirectBuffer:buf_exp_slots
                                     indirectBufferOffset:ind_off
                                    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            } else {
                [e dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 8u, dedup_down ? 1u : T, 1u)
                    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
            }
        };

        {
            const bool use_mt = (T >= 2u && T <= 4u);
            [enc setComputePipelineState:(use_mt ? p_moe_router_logits_mt[T - 2u] : p_moe_router_logits)];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf    offset:0 atIndex:1];
            [enc setBuffer:buf_hc_mixed   offset:0 atIndex:2];
            [enc setBuffer:buf_moe_logits offset:0 atIndex:3];
            [enc setBuffer:buf_moe_wts    offset:0 atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(65u, use_mt ? 1u : T, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc setComputePipelineState:p_moe_router_topk];
        [enc setBytes:&ma length:sizeof(ma) atIndex:0];
        [enc setBuffer:buf_moe_logits offset:0 atIndex:1];
        [enc setBuffer:buf_moe_ids    offset:0 atIndex:2];
        [enc setBuffer:buf_moe_wts    offset:0 atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(T, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];

        // For T == 1, CPU reads buf_moe_ids directly (8 unique top-k experts); T = 2..4 runs dedup
        if (T > 1u) {
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            [enc setComputePipelineState:p_moe_router_dedup];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:buf_moe_ids  offset:0         atIndex:1];
            [enc setBuffer:buf_db_dedup offset:dedup_off atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        }
        [enc endEncoding];

        // Wake CPU doorbell thread immediately after routing completes
        [cb encodeSignalEvent:ev_gpu_to_cpu value:g2c_val];

        // Phase 1: Shared expert Gate+Up overlaps CPU wakeup, cache lookup, and initial SSD pread
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) { has_error = true; return false; }
        dispatch_gu_phase(enc, 1u, NSNotFound);
        [enc endEncoding];

        // Phase 2: Routed cache hits Gate+Up -> Hits+Shared Down (finalizes HC combine on 0-miss layers)
        [cb encodeWaitForEvent:ev_cpu_to_gpu value:c2g_hit_val];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) { has_error = true; return false; }
        dispatch_gu_phase(enc, 2u, slot_off + offsetof(q4m_layer_slot_table, ind_hit_gu));
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        dispatch_down_phase(enc, 2u, NSNotFound);
        [enc endEncoding];

        // Phase 3: Routed misses Gate+Up -> Down + HC combine (0 TGs via indirect buffer on 0-miss layers)
        [cb encodeWaitForEvent:ev_cpu_to_gpu value:c2g_miss_val];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) { has_error = true; return false; }
        dispatch_gu_phase(enc, 3u, slot_off + offsetof(q4m_layer_slot_table, ind_miss_gu));
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        dispatch_down_phase(enc, 3u,
                            slot_off + offsetof(q4m_layer_slot_table, ind_miss_dn));
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        return true;
    }

    // Streaming cache-only prefill (5 <= T <= 32, or low-cache fallback when !has_ring)
    bool encode_moe_cache_prefill(
            id<MTLCommandBuffer>                    cb,
            __strong id<MTLComputeCommandEncoder> & enc,
            const layer_weights                   & lw,
            uint32_t                                layer,
            uint32_t                                T,
            NSUInteger                              slot_off,
            uint64_t                                g2c_val,
            uint64_t                                c2g_val) {
        const auto & w = model->weights;
        q4m_kargs_moe ma = make_moe_kargs(lw, layer, T, true, 0u);
        const prefill_moe_pipes pp = select_prefill_moe_pipes(ma);

        encode_moe_prefill_pre(enc, lw, layer, T, false);
        [enc endEncoding];

        // Signal CPU to scan buf_moe_ids and fetch missing active experts
        [cb encodeSignalEvent:ev_gpu_to_cpu value:g2c_val];

        // Overlap shared expert Gate+Up while CPU fetches misses
        const bool ran_shexp_gu = pp.valid();
        if (ran_shexp_gu) {
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) { has_error = true; return false; }
            const uint32_t n_t8 = (T + 7u) / 8u;
            [enc setComputePipelineState:pp.sh_gu];
            [enc setBytes:&ma length:sizeof(ma) atIndex:0];
            [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:2];
            [enc setBuffer:buf_moe_mid  offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_FF_SHEXP / 16u, n_t8, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
            [enc endEncoding];
        }

        [cb encodeWaitForEvent:ev_cpu_to_gpu value:c2g_val];
        enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) { has_error = true; return false; }
        encode_moe_prefill_routed(enc, lw, layer, exp_cache->cache_buf(), 0u, true, slot_off, T, ran_shexp_gu);
        return true;
    }

    // Encode blk.40 MTP forward pass on (toks_buf, h_in_buf) at pos_buf (base q_pos_base, T tokens)
    // lm_mode: 0 = none, 1 = hc_head + standard Q8_0/Q6_K lm_head -> buf_logits, 2 = hc_head only (caller runs fused Q4_0)
    // When exp_buf_override != nil, uses that buffer with cache_mode = 0 (pinned/resident or ring_buf).
    // When exp_buf_override == nil, uses doorbell streaming against cache_buf (cb must be non-nil).
    bool encode_mtp_block(
            id<MTLCommandBuffer>                    cb,
            __strong id<MTLComputeCommandEncoder> & enc,
            uint32_t                                sid,
            id<MTLBuffer>                           toks_buf,
            id<MTLBuffer>                           h_in_buf,
            id<MTLBuffer>                           pos_buf,
            NSUInteger                              pos_buf_off,
            uint32_t                                q_pos_base,
            uint32_t                                kv_len,
            uint32_t                                T,
            int                                     lm_mode,
            id<MTLBuffer>                           exp_buf_override,
            uint64_t                                g2c_val,
            uint64_t                                c2g_hit_val,
            uint64_t                                c2g_miss_val,
            NSUInteger                              exp_buf_override_off = 0u,
            NSUInteger                              toks_buf_off         = 0u,
            NSUInteger                              h_in_buf_off         = 0u) {
        const auto & w  = model->weights;
        const auto & mw = w.mtp;
        const bool is_prefill = (T > Q4M_GDN_SNAP_SLOTS);

        // 1. Fused enorm(tok_embd) || hnorm(h_in) -> buf_mtp_eh[T * 4, 4096]
        q4m_kargs_mtp_eh ea = {};
        ea.tok_embd_off = w.tok_embd.off;
        ea.enorm_off    = mw.enorm.off;
        ea.hnorm_off    = mw.hnorm.off;
        ea.tok_dtype    = w.tok_embd.dtype;
        ea.n_tokens     = T;
        ea.eps          = w.rms_eps;

        [enc setComputePipelineState:p_mtp_prep_eh];
        [enc setBytes:&ea length:sizeof(ea) atIndex:0];
        [enc setBuffer:w.embd_buf  offset:0            atIndex:1];
        [enc setBuffer:w.trunk_buf offset:0            atIndex:2];
        [enc setBuffer:toks_buf    offset:toks_buf_off atIndex:3];
        [enc setBuffer:h_in_buf    offset:h_in_buf_off atIndex:4];
        [enc setBuffer:buf_mtp_eh  offset:0            atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(Q4M_HC_MULT, T, 1u)
            threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 2. eh_proj [4096 -> 2048] across all T * 4 streams -> buf_res_hc[T, 4, 2048]
        if (!is_prefill) {
            encode_gemv(enc, w.trunk_buf, mw.eh_proj, buf_mtp_eh, nil, buf_res_hc, T * Q4M_HC_MULT, Q4M_N_EMBD, 0u);
        } else {
            encode_f32_to_f16(enc, buf_mtp_eh, buf_mtp_eh_h, T * Q4M_HC_MULT, Q4M_N_EMBD * 2u);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            encode_gemm(enc, w.trunk_buf, mw.eh_proj, buf_mtp_eh_h, buf_res_hc, T * Q4M_HC_MULT, Q4M_N_EMBD, 0u);
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

        // 3. blk.40 HC Attn Mix + Full-Attn (a_ord = Q4M_N_ATTN_LAYERS) + HC FFN Mix + MoE
        encode_hc_mix(enc, mw.layer.hc_attn, T, is_prefill);
        encode_full_attn(enc, mw.layer, sid, Q4M_N_ATTN_LAYERS, pos_buf, pos_buf_off, q_pos_base, kv_len, T, is_prefill);
        encode_hc_mix(enc, mw.layer.hc_ffn, T, is_prefill);
        if (exp_buf_override != nil) {
            encode_moe(enc, mw.layer, exp_buf_override, T, exp_buf_override_off);
        } else if (!is_prefill) {
            const NSUInteger dedup_off = (NSUInteger) Q4M_N_LAYER * Q4M_MOE_DEDUP_STRIDE;
            const NSUInteger slot_off  = (NSUInteger) Q4M_N_LAYER * Q4M_LAYER_SLOT_TBL_STRIDE;
            if (!encode_moe_doorbell_decode(cb, enc, mw.layer, Q4M_N_LAYER, T, dedup_off, slot_off, g2c_val, c2g_hit_val, c2g_miss_val)) {
                return false;
            }
        } else {
            const NSUInteger slot_off = (NSUInteger) Q4M_N_LAYER * Q4M_LAYER_SLOT_TBL_STRIDE;
            if (!encode_moe_cache_prefill(cb, enc, mw.layer, Q4M_N_LAYER, T, slot_off, g2c_val, c2g_hit_val)) {
                return false;
            }
        }

        if (lm_mode > 0) {
            encode_hc_mix(enc, mw.hc_head, T, is_prefill);
            if (lm_mode == 1) {
                q4m_kargs_gemv la = {};
                la.w_off      = w.output.off;
                la.ne00       = Q4M_N_EMBD;
                la.ne01       = Q4M_N_VOCAB;
                la.n_tokens   = 1u;
                la.dst_stride = Q4M_N_VOCAB;
                la.flags      = 0u;
                [enc setComputePipelineState:(w.output.dtype == Q4M_TYPE_Q8_0 ? p_lm_head_q8_0 : p_lm_head_q6_K)];
                [enc setBytes:&la length:sizeof(la) atIndex:0];
                [enc setBuffer:w.embd_buf      offset:0 atIndex:1];
                [enc setBuffer:buf_hc_mixed    offset:0 atIndex:2];
                [enc setBuffer:buf_mtp_out_id0 offset:0 atIndex:3];
                [enc setBuffer:buf_logits      offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake((Q4M_N_VOCAB + 7u) / 8u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        }
        return true;
    }

    static void dequant_ple_row_cpu(
            const uint8_t * ple_ptr,
            uint32_t        dtype,
            uint64_t        table_rows,
            uint32_t        head_dim,
            float           scale,
            uint32_t        row,
            float         * out) {
        if (!ple_ptr || (uint64_t) row >= table_rows) {
            std::memset(out, 0, (size_t) head_dim * sizeof(float));
            return;
        }
        static constexpr float k_iq4nl[16] = {
            -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
               1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
        };
        if (dtype == Q4M_TYPE_IQ4_NL) {
            const uint32_t nb = head_dim / 32u;
            const uint8_t * src = ple_ptr + (size_t) row * nb * 18u;
            for (uint32_t ib = 0; ib < nb; ++ib) {
                const uint8_t * blk = src + (size_t) ib * 18u;
                __fp16 dh;
                std::memcpy(&dh, blk, sizeof(dh));
                const float d = (float) dh * scale;
                const uint8_t * qs = blk + 2u;
                float * dst = out + (size_t) ib * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint8_t q = qs[j];
                    dst[j]       = d * k_iq4nl[q & 0x0Fu];
                    dst[j + 16u] = d * k_iq4nl[q >> 4];
                }
            }
        } else if (dtype == Q4M_TYPE_Q4_0) {
            const uint32_t nb = head_dim / 32u;
            const uint8_t * src = ple_ptr + (size_t) row * nb * 18u;
            for (uint32_t ib = 0; ib < nb; ++ib) {
                const uint8_t * blk = src + (size_t) ib * 18u;
                __fp16 dh;
                std::memcpy(&dh, blk, sizeof(dh));
                const float d = (float) dh * scale;
                const uint8_t * qs = blk + 2u;
                float * dst = out + (size_t) ib * 32u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint8_t q = qs[j];
                    dst[j]       = d * (float) ((int) (q & 0x0Fu) - 8);
                    dst[j + 16u] = d * (float) ((int) (q >> 4) - 8);
                }
            }
        } else if (dtype == Q4M_TYPE_Q8_0) {
            const uint32_t nb = head_dim / 32u;
            const uint8_t * src = ple_ptr + (size_t) row * nb * 34u;
            for (uint32_t ib = 0; ib < nb; ++ib) {
                const uint8_t * blk = src + (size_t) ib * 34u;
                __fp16 dh;
                std::memcpy(&dh, blk, sizeof(dh));
                const float d = (float) dh * scale;
                const int8_t * qs = (const int8_t *) (blk + 2u);
                float * dst = out + (size_t) ib * 32u;
                for (uint32_t j = 0; j < 32u; ++j) {
                    dst[j] = d * (float) qs[j];
                }
            }
        } else if (dtype == Q4M_TYPE_F16) {
            const __fp16 * hp = (const __fp16 *) ple_ptr + (size_t) row * head_dim;
            for (uint32_t j = 0; j < head_dim; ++j) out[j] = (float) hp[j] * scale;
        } else if (dtype == Q4M_TYPE_BF16) {
            const uint16_t * bp = (const uint16_t *) ple_ptr + (size_t) row * head_dim;
            for (uint32_t j = 0; j < head_dim; ++j) {
                uint32_t u = (uint32_t) bp[j] << 16;
                float f;
                std::memcpy(&f, &u, sizeof(f));
                out[j] = f * scale;
            }
        } else if (dtype == Q4M_TYPE_F32) {
            const float * fp = (const float *) ple_ptr + (size_t) row * head_dim;
            for (uint32_t j = 0; j < head_dim; ++j) out[j] = fp[j] * scale;
        } else {
            std::memset(out, 0, (size_t) head_dim * sizeof(float));
        }
    }

    void prepare_ple_cpu(
            uint32_t            sid,
            const llama_token * toks,
            const llama_pos   * poss,
            uint32_t            T) {
        const auto & ple = model->weights.ple;
        if (!ple.enabled) {
            return;
        }
        const auto & sm = seqs[sid];

        float * out_emb          = (float *) [buf_ple_emb contents];
        const uint8_t * ple_ptr  = model->weights.ple_ptr;
        const uint32_t n_gram    = ple.ngram_size;
        const uint32_t n_heads   = ple.n_heads;
        const uint32_t head_dim  = ple.head_dim;
        const uint32_t per_gram  = ple.heads_per_ngram;
        const int64_t  eos       = (int64_t) ple.eos_token_id;
        const llama_token * hist = sm.tok_hist.data();
        const uint32_t cap       = kv_cap;

        auto do_token = [&](uint32_t i) {
            int64_t ctx[8];
            const llama_pos p = poss[i];
            ctx[0] = (int64_t) toks[i];
            bool cut = false;
            for (uint32_t s = 1; s < n_gram; ++s) {
                llama_token prev_t = -1;
                if (!cut && p >= (llama_pos) s) {
                    if (i >= s && poss[i - s] == p - (llama_pos) s) {
                        prev_t = toks[i - s];
                    } else if ((uint32_t) (p - (llama_pos) s) < cap) {
                        prev_t = hist[(size_t) (p - (llama_pos) s)];
                    }
                }
                cut = cut || prev_t < 0 || (int64_t) prev_t == eos;
                ctx[s] = cut ? eos : (int64_t) prev_t;
            }

            float * tok_out = out_emb + (size_t) i * n_heads * head_dim;
            for (uint32_t n = 2; n <= n_gram; ++n) {
                uint64_t mixed = (uint64_t) ctx[0] * ple.layer_multipliers[0];
                for (uint32_t j = 1; j < n; ++j) {
                    mixed ^= (uint64_t) ctx[j] * ple.layer_multipliers[j];
                }
                const uint32_t base = (n - 2u) * per_gram;
                for (uint32_t g = 0; g < per_gram; ++g) {
                    const uint32_t h_i = base + g;
                    const uint32_t row = (uint32_t) (mixed % ple.head_vocab_sizes[h_i] + ple.head_offsets[h_i]);
                    dequant_ple_row_cpu(ple_ptr, ple.table_dtype, ple.table_rows, head_dim, ple.table_scale,
                                        row, tok_out + (size_t) h_i * head_dim);
                }
            }
        };

        if (T >= 16u) {
            const uint32_t n_chunks = 8u;
            const uint32_t per = (T + n_chunks - 1u) / n_chunks;
            dispatch_apply(n_chunks, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t c) {
                const uint32_t i0 = (uint32_t) c * per;
                const uint32_t i1 = std::min<uint32_t>(T, i0 + per);
                for (uint32_t i = i0; i < i1; ++i) {
                    do_token(i);
                }
            });
        } else {
            for (uint32_t i = 0; i < T; ++i) {
                do_token(i);
            }
        }
    }

    const float * find_mtp_hidden(uint32_t sid, llama_pos target_p) const {
        const auto & sm = seqs[sid];
        if (sm.h_pending_pos == target_p) {
            return h_pending_ptr(sid);
        }
        for (uint32_t k = 0; k < sm.h_last_count; ++k) {
            if (sm.h_last_pos[k] == target_p) {
                return h_last_ptr(sid, k);
            }
        }
        return nullptr;
    }

    uint32_t pack_mtp_catchup(
            uint32_t            sid,
            llama_pos           end_pos,
            const llama_token * batch_toks,
            llama_pos           batch_pos0,
            uint32_t            batch_len,
            const float       * batch_res_hc) const {
        const auto & sm = seqs[sid];
        int32_t * cu_toks = (int32_t *) [buf_mtp_toks contents];
        int32_t * cu_pos  = (int32_t *) [buf_mtp_pos  contents];
        float   * cu_h    = (float   *) [buf_mtp_h_in contents];
        uint32_t  n_cu    = 0;

        for (llama_pos pos = sm.mtp_kv_len; pos < end_pos && n_cu < Q4M_MAX_UBATCH; ++pos) {
            const float * src_h = nullptr;
            if (batch_res_hc && pos >= batch_pos0 && pos < batch_pos0 + (llama_pos) batch_len) {
                src_h = batch_res_hc + (size_t) (pos - batch_pos0) * Q4M_HC_DIM;
            } else {
                src_h = find_mtp_hidden(sid, pos);
            }
            if (!src_h) {
                break;
            }

            llama_token next_tok = -1;
            const llama_pos next_p = pos + 1;
            if (batch_toks && next_p >= batch_pos0 && next_p < batch_pos0 + (llama_pos) batch_len) {
                next_tok = batch_toks[next_p - batch_pos0];
            } else if (next_p >= 0 && (uint32_t) next_p < kv_cap) {
                next_tok = sm.tok_hist[(size_t) next_p];
            }
            if (next_tok < 0) {
                break;
            }

            std::memcpy(cu_h + (size_t) n_cu * Q4M_HC_DIM, src_h, Q4M_HC_DIM * sizeof(float));
            cu_toks[n_cu] = next_tok;
            cu_pos[n_cu]  = (int32_t) pos;
            ++n_cu;
        }
        return n_cu;
    }

    bool rollback_recurrent_state_to_pos(uint32_t sid, llama_pos target_pos) {
        if (target_pos < 0 || snap_slots == 0u || !state_buf || !queue) {
            return false;
        }
        const auto & sm = seqs[sid];
        int found_slot = -1;
        for (uint32_t k = 0; k < Q4M_GDN_SNAP_SLOTS; ++k) {
            if (sm.snap_pos[k] == target_pos) {
                found_slot = (int) k;
                break;
            }
        }
        if (found_slot < 0) {
            return false;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) return false;
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            if (!blit) return false;
            const size_t ssm_layer_b  = (size_t) Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t);
            const size_t conv_layer_b = (size_t) Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float);
            for (uint32_t g = 0; g < Q4M_N_GDN_LAYERS; ++g) {
                [blit copyFromBuffer:state_buf
                        sourceOffset:(NSUInteger) (snap_state_off(sid, g) + (size_t) found_slot * ssm_layer_b)
                            toBuffer:state_buf
                   destinationOffset:(NSUInteger) ssm_state_off(sid, g)
                                size:ssm_layer_b];
                [blit copyFromBuffer:state_buf
                        sourceOffset:(NSUInteger) (conv_snap_off(sid, g) + (size_t) found_slot * conv_layer_b)
                            toBuffer:state_buf
                   destinationOffset:(NSUInteger) conv_state_off(sid, g)
                                size:conv_layer_b];
            }
            const size_t ple_b = (size_t) Q4M_PLE_CONV_HIST * Q4M_HC_DIM * sizeof(float);
            [blit copyFromBuffer:state_buf
                    sourceOffset:(NSUInteger) (ple_snap_state_off(sid) + (size_t) found_slot * ple_b)
                        toBuffer:state_buf
               destinationOffset:(NSUInteger) ple_conv_state_off(sid)
                            size:ple_b];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            return [cb status] == MTLCommandBufferStatusCompleted;
        }
    }

    void encode_tok_embd(id<MTLComputeCommandEncoder> enc, uint32_t T) {
        const auto & w = model->weights;
        q4m_kargs_embd ea = { w.tok_embd.off, T, Q4M_N_EMBD };
        if (w.tok_embd.dtype == Q4M_TYPE_Q8_0) {
            [enc setComputePipelineState:p_tok_embd_hc_q8_0];
            [enc setBytes:&ea length:sizeof(ea) atIndex:0];
            [enc setBuffer:w.embd_buf   offset:0 atIndex:1];
            [enc setBuffer:buf_tokens   offset:0 atIndex:2];
            [enc setBuffer:buf_res_hc   offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 32u, T, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        } else {
            [enc setComputePipelineState:p_tok_embd_hc_q6_K];
            [enc setBytes:&ea length:sizeof(ea) atIndex:0];
            [enc setBuffer:w.embd_buf   offset:0 atIndex:1];
            [enc setBuffer:buf_tokens   offset:0 atIndex:2];
            [enc setBuffer:buf_res_hc   offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_N_EMBD / 256u, T, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
        }
        [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }

    template <typename SyncFn>
    bool encode_layer_prefix_impl(
            __strong id<MTLComputeCommandEncoder> & enc,
            uint32_t                                il,
            uint32_t                                sid,
            uint32_t                                q_pos_base,
            uint32_t                                kv_len,
            uint32_t                                T,
            bool                                    is_prefill,
            bool                                    enable_snap,
            uint32_t                                snap_ring_start,
            SyncFn                               && sync_stage) {
        const auto & w  = model->weights;
        const auto & lw = w.layers[il];

        if (lw.is_ple) {
            if (!is_prefill) {
                encode_gemv(enc, w.trunk_buf, lw.ple_key,   buf_ple_emb, nil, buf_hc_xn,    T, Q4M_HC_DIM, 0u);
                encode_gemv(enc, w.trunk_buf, lw.ple_value, buf_ple_emb, nil, buf_hc_mixed, T, Q4M_N_EMBD, 0u);
            } else {
                encode_f32_to_f16(enc, buf_ple_emb, buf_hc_mixed_h, T, Q4M_PLE_EMB_DIM);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_gemm(enc, w.trunk_buf, lw.ple_key,   buf_hc_mixed_h, buf_hc_xn,    T, Q4M_HC_DIM, 0u);
                encode_gemm(enc, w.trunk_buf, lw.ple_value, buf_hc_mixed_h, buf_hc_mixed, T, Q4M_N_EMBD, 0u);
            }
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            q4m_kargs_ple pa = {};
            pa.norm_key_off   = lw.ple_norm_key.off;
            pa.norm_query_off = lw.ple_norm_query.off;
            pa.norm_conv_off  = lw.ple_norm_conv.off;
            pa.conv1d_off     = lw.ple_conv1d.off;
            pa.conv_st_off    = ple_conv_state_off(sid);
            pa.conv_snap_off  = ple_snap_state_off(sid);
            pa.n_tokens       = T;
            pa.conv1d_dtype   = lw.ple_conv1d.dtype;
            pa.snap_ring_idx  = snap_ring_start;
            pa.snap_enable    = enable_snap ? 1u : 0u;
            pa.eps            = w.rms_eps;

            [enc setComputePipelineState:p_ple_gate_norm];
            [enc setBytes:&pa length:sizeof(pa) atIndex:0];
            [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
            [enc setBuffer:buf_hc_xn    offset:0 atIndex:2];
            [enc setBuffer:buf_hc_mixed offset:0 atIndex:3];
            [enc setBuffer:buf_res_hc   offset:0 atIndex:4];
            [enc setBuffer:buf_gdn_conv offset:0 atIndex:5];
            [enc setBuffer:buf_qkvz     offset:0 atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_HC_MULT, T, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            [enc setComputePipelineState:p_ple_conv_add];
            [enc setBytes:&pa length:sizeof(pa) atIndex:0];
            [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
            [enc setBuffer:state_buf    offset:0 atIndex:2];
            [enc setBuffer:buf_gdn_conv offset:0 atIndex:3];
            [enc setBuffer:buf_qkvz     offset:0 atIndex:4];
            [enc setBuffer:buf_res_hc   offset:0 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(Q4M_HC_DIM / 256u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

            if (!sync_stage(PROF_PLE)) return false;
        }

        encode_hc_mix(enc, lw.hc_attn, T, is_prefill);
        if (!sync_stage(PROF_HC_MIX)) return false;

        if (lw.is_gdn) {
            const uint32_t g_ord = q4m_gdn_ord(il);
            if (!is_prefill) {
                encode_gemv(enc, w.trunk_buf, lw.wqkvz, buf_hc_mixed, nil, buf_qkvz, T, Q4M_GDN_QKVZ_DIM, 0u);
                encode_gemv(enc, w.trunk_buf, lw.wba,   buf_hc_mixed, nil, buf_ba,   T, Q4M_GDN_BA_DIM,   0u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                q4m_kargs_gdn ga = {};
                ga.conv_st_off   = conv_state_off(sid, g_ord);
                ga.ssm_st_off    = ssm_state_off(sid, g_ord);
                ga.snap_st_off   = snap_state_off(sid, g_ord);
                ga.conv_snap_off = conv_snap_off(sid, g_ord);
                ga.conv_w_off    = lw.ssm_conv1d.off;
                ga.ssm_a_off     = lw.ssm_a.off;
                ga.ssm_dt_off    = lw.ssm_dt.off;
                ga.ssm_norm_off  = lw.ssm_norm.off;
                ga.n_tokens      = T;
                ga.snap_ring_idx = snap_ring_start;
                ga.snap_enable   = enable_snap ? 1u : 0u;
                ga.eps           = w.rms_eps;

                [enc setComputePipelineState:p_gdn_decode_fused];
                [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                [enc setBuffer:w.trunk_buf offset:0 atIndex:1];
                [enc setBuffer:state_buf   offset:0 atIndex:2];
                [enc setBuffer:buf_qkvz    offset:0 atIndex:3];
                [enc setBuffer:buf_ba      offset:0 atIndex:4];
                [enc setBuffer:buf_gdn_out offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(Q4M_GDN_V_HEADS, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_gdn_conv_state_save];
                [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                [enc setBuffer:state_buf offset:0 atIndex:1];
                [enc setBuffer:buf_qkvz  offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                encode_gemv(enc, w.trunk_buf, lw.ssm_out, buf_gdn_out, buf_hc_inj, buf_res_hc, T, Q4M_HC_DIM, 2u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                encode_f32_to_f16(enc, buf_hc_mixed, buf_hc_mixed_h, T, Q4M_N_EMBD);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_gemm(enc, w.trunk_buf, lw.wqkvz, buf_hc_mixed_h, buf_qkvz, T, Q4M_GDN_QKVZ_DIM, 0u, true);
                encode_gemm(enc, w.trunk_buf, lw.wba,   buf_hc_mixed_h, buf_ba,   T, Q4M_GDN_BA_DIM,   0u, true);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                q4m_kargs_gdn ga = {};
                ga.conv_st_off  = conv_state_off(sid, g_ord);
                ga.ssm_st_off   = ssm_state_off(sid, g_ord);
                ga.conv_w_off   = lw.ssm_conv1d.off;
                ga.ssm_a_off    = lw.ssm_a.off;
                ga.ssm_dt_off   = lw.ssm_dt.off;
                ga.ssm_norm_off = lw.ssm_norm.off;
                ga.n_tokens     = T;
                ga.eps          = w.rms_eps;

                [enc setComputePipelineState:p_gdn_prefill_conv_l2];
                [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
                [enc setBuffer:state_buf    offset:0 atIndex:2];
                [enc setBuffer:buf_qkvz     offset:0 atIndex:3];
                [enc setBuffer:buf_ba       offset:0 atIndex:4];
                [enc setBuffer:buf_gdn_conv offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(64u, T, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                [enc setComputePipelineState:p_gdn_conv_state_save];
                [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                [enc setBuffer:state_buf offset:0 atIndex:1];
                [enc setBuffer:buf_qkvz  offset:0 atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(64u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

                if (T >= 16u) {
                    const uint32_t n_chunks = (T + 31u) / 32u;
                    [enc setComputePipelineState:p_gdn_prefill_wy_prep];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                    [enc setBuffer:buf_gdn_conv offset:0 atIndex:1];
                    [enc setBuffer:buf_ba       offset:0 atIndex:2];
                    [enc setBuffer:buf_gdn_wy   offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4M_GDN_V_HEADS, n_chunks, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_gdn_prefill_wy_rec];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                    [enc setBuffer:state_buf   offset:0 atIndex:1];
                    [enc setBuffer:buf_gdn_wy  offset:0 atIndex:2];
                    [enc setBuffer:buf_gdn_out offset:0 atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4M_GDN_V_HEADS, 4u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                    [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                    [enc setComputePipelineState:p_gdn_prefill_gated_norm];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                    [enc setBuffer:w.trunk_buf offset:0 atIndex:1];
                    [enc setBuffer:buf_qkvz    offset:0 atIndex:2];
                    [enc setBuffer:buf_gdn_out offset:0 atIndex:3];
                    [enc setBuffer:buf_hc_xn_h offset:0 atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4M_GDN_V_HEADS, T, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                } else {
                    [enc setComputePipelineState:p_gdn_prefill_rec_norm];
                    [enc setBytes:&ga length:sizeof(ga) atIndex:0];
                    [enc setBuffer:w.trunk_buf  offset:0 atIndex:1];
                    [enc setBuffer:state_buf    offset:0 atIndex:2];
                    [enc setBuffer:buf_gdn_conv offset:0 atIndex:3];
                    [enc setBuffer:buf_ba       offset:0 atIndex:4];
                    [enc setBuffer:buf_qkvz     offset:0 atIndex:5];
                    [enc setBuffer:buf_hc_xn_h  offset:0 atIndex:6];
                    [enc dispatchThreadgroups:MTLSizeMake(Q4M_GDN_V_HEADS, 1u, 1u)
                        threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
                }
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];

                encode_gemm(enc, w.trunk_buf, lw.ssm_out, buf_hc_xn_h, buf_hc_mixed, T, Q4M_N_EMBD, 0u);
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
                encode_hc_combine(enc, buf_hc_mixed, T);
            }
            if (!sync_stage(PROF_GDN)) return false;
        } else {
            encode_full_attn(enc, lw, sid, q4m_attn_ord(il), buf_pos, 0, q_pos_base, kv_len, T, is_prefill);
            if (!sync_stage(PROF_ATTN)) return false;
        }

        encode_hc_mix(enc, lw.hc_ffn, T, is_prefill);
        return sync_stage(PROF_HC_MIX);
    }

    void encode_layer_prefix(
            id<MTLComputeCommandEncoder> enc,
            uint32_t                     il,
            uint32_t                     sid,
            uint32_t                     q_pos_base,
            uint32_t                     kv_len,
            uint32_t                     T,
            bool                         is_prefill,
            bool                         enable_snap,
            uint32_t                     snap_ring_start) {
        encode_layer_prefix_impl(enc, il, sid, q_pos_base, kv_len, T, is_prefill, enable_snap, snap_ring_start,
                                 [](prof_stage) { return true; });
    }

    template <typename SyncFn>
    bool encode_lm_head_impl(
            __strong id<MTLComputeCommandEncoder> & enc,
            uint32_t                                T,
            uint32_t                                n_out,
            bool                                    is_prefill,
            SyncFn                               && sync_stage) {
        if (n_out == 0u) return true;
        const auto & w = model->weights;
        encode_hc_mix(enc, w.hc_head, T, is_prefill);
        if (!sync_stage(PROF_HC_MIX)) return false;

        q4m_kargs_gemv la = {};
        la.w_off      = w.output.off;
        la.ne00       = Q4M_N_EMBD;
        la.ne01       = Q4M_N_VOCAB;
        la.n_tokens   = n_out;
        la.dst_stride = Q4M_N_VOCAB;
        la.flags      = 0u;

        const bool use_mma_lm = (n_out >= 2u && n_out <= 8u && w.output.dtype == Q4M_TYPE_Q8_0);
        [enc setComputePipelineState:(use_mma_lm ? p_lm_head_mma_q8_0 :
                                      (w.output.dtype == Q4M_TYPE_Q8_0 ? p_lm_head_q8_0 : p_lm_head_q6_K))];
        [enc setBytes:&la length:sizeof(la) atIndex:0];
        [enc setBuffer:w.embd_buf   offset:0 atIndex:1];
        [enc setBuffer:buf_hc_mixed offset:0 atIndex:2];
        [enc setBuffer:buf_out_ids  offset:0 atIndex:3];
        [enc setBuffer:buf_logits   offset:0 atIndex:4];
        if (use_mma_lm) {
            [enc dispatchThreadgroups:MTLSizeMake((Q4M_N_VOCAB + 15u) / 16u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake((Q4M_N_VOCAB + 7u) / 8u, n_out, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
        }
        return true;
    }

    void encode_lm_head(id<MTLComputeCommandEncoder> enc, uint32_t T, uint32_t n_out, bool is_prefill) {
        encode_lm_head_impl(enc, T, n_out, is_prefill, [](prof_stage) { return true; });
    }

    bool run_mtp_catchup_cb(uint32_t sid, uint32_t cu_pos0, uint32_t cu_kv, uint32_t n_cu, bool prof_prefill) {
        const auto & w = model->weights;
        id<MTLBuffer> exp_override = w.mtp_expert_buf;
        NSUInteger exp_override_off = 0u;
        const bool unpinned_mtp = (exp_override == nil && exp_cache != nullptr);
        uint32_t max_slice = n_cu;

        if (unpinned_mtp && n_cu > exp_cache->max_cache_prefill_tokens()) {
            if (exp_cache->has_ring()) {
                exp_cache->evict_ring_tail_slots();
                if (!exp_cache->load_layer_to_ring(Q4M_N_LAYER, 0u)) {
                    std::fprintf(stderr, "qwen4-metal: failed to load blk.40 experts into ring buffer\n");
                    has_error = true;
                    return false;
                }
                exp_override     = exp_cache->ring_buf(0u);
                exp_override_off = (NSUInteger) exp_cache->ring_buf_off(0u);
            } else {
                max_slice = exp_cache->max_cache_prefill_tokens();
            }
        }

        const bool use_doorbell = (exp_override == nil && exp_cache != nullptr);

        for (uint32_t off = 0u; off < n_cu; ) {
            const uint32_t chunk_n    = std::min<uint32_t>(max_slice, n_cu - off);
            const uint32_t slice_pos0 = cu_pos0 + off;
            const uint32_t slice_kv   = (max_slice < n_cu) ? (slice_pos0 + chunk_n) : cu_kv;
            const bool     is_prefill = (chunk_n > Q4M_GDN_SNAP_SLOTS);

            @autoreleasepool {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!cb) {
                    has_error = true;
                    return false;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!enc) {
                    has_error = true;
                    return false;
                }

                uint64_t g2c_base = 0, c2g_base = 0;
                doorbell_step step = make_doorbell_step(Q4M_N_LAYER, chunk_n);
                if (use_doorbell) {
                    g2c_base = ev_g2c_val;
                    c2g_base = ev_c2g_val;
                    ev_g2c_val += 1u;
                    ev_c2g_val += is_prefill ? 1u : 2u;

                    const std::shared_ptr<std::atomic<bool>> abort_ptr = exp_cache->abort_flag_ptr();
                    [cb addCompletedHandler:^(id<MTLCommandBuffer> completed_cb) {
                        if ([completed_cb status] == MTLCommandBufferStatusError) {
                            abort_ptr->store(true, std::memory_order_release);
                        }
                    }];
                }

                const bool enc_ok = encode_mtp_block(
                    cb, enc, sid, buf_mtp_toks, buf_mtp_h_in, buf_mtp_pos,
                    (NSUInteger) off * sizeof(int32_t), slice_pos0, slice_kv, chunk_n, 0,
                    exp_override,
                    use_doorbell ? (g2c_base + 1u) : 0u,
                    use_doorbell ? (c2g_base + 1u) : 0u,
                    use_doorbell ? (c2g_base + 2u) : 0u,
                    exp_override_off,
                    (NSUInteger) off * sizeof(int32_t),
                    (NSUInteger) off * Q4M_HC_DIM * sizeof(float));
                if (!enc_ok) {
                    return false;
                }
                [enc endEncoding];

                if (use_doorbell) {
                    if (!is_prefill) {
                        exp_cache->start_decode_doorbell(
                            ev_gpu_to_cpu, ev_cpu_to_gpu, g2c_base, c2g_base,
                            (const uint8_t *) [buf_db_dedup contents],
                            (const uint32_t *) [buf_moe_ids contents],
                            (uint8_t *) [buf_exp_slots contents],
                            &step, 1u);
                    } else {
                        exp_cache->start_cache_prefill_doorbell(
                            ev_gpu_to_cpu, ev_cpu_to_gpu, g2c_base, c2g_base,
                            (const uint32_t *) [buf_moe_ids contents], chunk_n,
                            (uint8_t *) [buf_exp_slots contents],
                            &step, 1u);
                    }
                }

                [cb commit];
                [cb waitUntilCompleted];
                if (use_doorbell) {
                    exp_cache->stop_doorbell();
                }
                if (!check_pending_rm_cb()) {
                    return false;
                }
                if ((use_doorbell && exp_cache->had_io_error()) || [cb status] != MTLCommandBufferStatusCompleted) {
                    NSError * cberr = [cb error];
                    std::fprintf(stderr, "qwen4-metal: MTP catch-up command buffer failed: %s\n",
                            cberr ? [[cberr localizedDescription] UTF8String] : "io error");
                    has_error = true;
                    return false;
                }
                if (prof_prefill && profile_mode == 3) {
                    const double dt = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                    if (dt > 0.0) prof_ms[PROF_MTP_DRAFT] += dt;
                }
            }
            off += chunk_n;
        }
        return true;
    }

    bool run_streaming_decode_cb(
            uint32_t sid,
            uint32_t q_pos_base,
            uint32_t kv_len,
            uint32_t T,
            uint32_t n_out,
            bool     enable_snap,
            uint32_t snap_ring_start) {
        const bool is_prefill = (T > Q4M_GDN_SNAP_SLOTS);
        const uint64_t base_g2c = ev_g2c_val;
        const uint64_t base_c2g = ev_c2g_val;
        ev_g2c_val += Q4M_N_LAYER;
        ev_c2g_val += is_prefill ? Q4M_N_LAYER : (2u * Q4M_N_LAYER);

        doorbell_step steps[Q4M_N_LAYER];
        for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
            steps[il] = make_doorbell_step(il, T);
        }

        @autoreleasepool {
            capture_begin();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) {
                has_error = true;
                capture_end();
                return false;
            }
            const std::shared_ptr<std::atomic<bool>> abort_ptr = exp_cache->abort_flag_ptr();
            [cb addCompletedHandler:^(id<MTLCommandBuffer> completed_cb) {
                if ([completed_cb status] == MTLCommandBufferStatusError) {
                    abort_ptr->store(true, std::memory_order_release);
                }
            }];

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) {
                has_error = true;
                capture_end();
                return false;
            }

            encode_tok_embd(enc, T);

            for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
                encode_layer_prefix(enc, il, sid, q_pos_base, kv_len, T, is_prefill, enable_snap, snap_ring_start);
                if (!is_prefill) {
                    if (!encode_moe_doorbell_decode(
                            cb, enc, model->weights.layers[il], il, T,
                            (NSUInteger) steps[il].dedup_off,
                            (NSUInteger) steps[il].slot_off,
                            base_g2c + il + 1u,
                            base_c2g + 2u * il + 1u,
                            base_c2g + 2u * il + 2u)) {
                        capture_end();
                        return false;
                    }
                } else {
                    if (!encode_moe_cache_prefill(
                            cb, enc, model->weights.layers[il], il, T,
                            (NSUInteger) steps[il].slot_off,
                            base_g2c + il + 1u,
                            base_c2g + il + 1u)) {
                        capture_end();
                        return false;
                    }
                }
            }

            encode_lm_head(enc, T, n_out, is_prefill);
            [enc endEncoding];

            if (!is_prefill) {
                exp_cache->start_decode_doorbell(
                    ev_gpu_to_cpu, ev_cpu_to_gpu, base_g2c, base_c2g,
                    (const uint8_t *) [buf_db_dedup contents],
                    (const uint32_t *) [buf_moe_ids contents],
                    (uint8_t *) [buf_exp_slots contents],
                    steps, Q4M_N_LAYER);
            } else {
                exp_cache->start_cache_prefill_doorbell(
                    ev_gpu_to_cpu, ev_cpu_to_gpu, base_g2c, base_c2g,
                    (const uint32_t *) [buf_moe_ids contents], T,
                    (uint8_t *) [buf_exp_slots contents],
                    steps, Q4M_N_LAYER);
            }

            const auto wall_t0 = std::chrono::steady_clock::now();
            [cb commit];
            [cb waitUntilCompleted];
            exp_cache->stop_doorbell();
            capture_end();

            if (!check_pending_rm_cb()) {
                return false;
            }
            if (exp_cache->had_io_error() || [cb status] != MTLCommandBufferStatusCompleted) {
                NSError * cberr = [cb error];
                std::fprintf(stderr, "qwen4-metal: streaming command buffer failed: %s\n",
                        cberr ? [[cberr localizedDescription] UTF8String] : "io error");
                has_error = true;
                return false;
            }
            if (profile_mode > 0) {
                const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
                if (!is_prefill && (profile_mode == 1 || profile_mode == 2)) {
                    prof_ms[PROF_LM_HEAD] += dt;
                    ++prof_dec_steps;
                } else if (is_prefill && profile_mode == 3) {
                    prof_ms[PROF_LM_HEAD] += dt;
                    ++prof_pre_steps;
                }
            }
        }
        return true;
    }

    bool run_streaming_ring_prefill(
            uint32_t                sid,
            uint32_t                q_pos_base,
            uint32_t                kv_len,
            uint32_t                T,
            uint32_t                n_out,
            bool                    is_final_ring_chunk,
            const ring_layer_plan * prestarted_plan = nullptr) {
        ring_layer_plan local_plan[Q4M_N_LAYER];
        const ring_layer_plan * plan = prestarted_plan;
        if (!plan) {
            uint8_t * slot_tbl_base = (uint8_t *) [buf_exp_slots contents];
            uint32_t * hist_ptr = (uint32_t *) [buf_prefill_hist contents];
            if (is_final_ring_chunk) {
                std::memset(hist_ptr, 0, Q4M_N_LAYER * Q4M_N_EXPERT * sizeof(uint32_t));
            }
            exp_cache->build_ring_plan(local_plan, ev_g2c_val, slot_tbl_base, is_final_ring_chunk);
            exp_cache->start_ring_prefill(ev_gpu_to_cpu, local_plan, slot_tbl_base, is_final_ring_chunk, hist_ptr);
            plan = local_plan;
        }

        const auto wall_t0 = std::chrono::steady_clock::now();
        bool ok = true;

        @autoreleasepool {
            capture_begin();
            std::vector<id<MTLCommandBuffer>> cbs;
            cbs.reserve(Q4M_N_LAYER + 1u);
            const std::shared_ptr<std::atomic<bool>> abort_ptr = exp_cache->abort_flag_ptr();

            auto make_cb = [&]() -> id<MTLCommandBuffer> {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                if (!cb) {
                    has_error = true;
                    return nil;
                }
                const std::shared_ptr<std::atomic<bool>> cb_abort = abort_ptr;
                [cb addCompletedHandler:^(id<MTLCommandBuffer> completed_cb) {
                    if ([completed_cb status] == MTLCommandBufferStatusError) {
                        cb_abort->store(true, std::memory_order_release);
                    }
                }];
                return cb;
            };

            // Kick off tok_embd + Layer 0 prefix + router + shared expert immediately while SSD reads Layer 0
            {
                id<MTLCommandBuffer> cb0 = make_cb();
                if (!cb0) {
                    ok = false;
                } else {
                    id<MTLComputeCommandEncoder> enc = [cb0 computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    if (!enc) {
                        has_error = true;
                        ok = false;
                    } else {
                        encode_tok_embd(enc, T);
                        encode_layer_prefix(enc, 0u, sid, q_pos_base, kv_len, T, true, false, 0u);
                        encode_moe_prefill_pre(enc, model->weights.layers[0], 0u, T, true);
                        [enc endEncoding];
                        [cb0 commit];
                        cbs.push_back(cb0);
                    }
                }
            }

            for (uint32_t il = 0; il < Q4M_N_LAYER && ok; ++il) {
                if (!exp_cache->wait_ring_layer_ready(il)) {
                    ok = false;
                    break;
                }

                id<MTLCommandBuffer> cb = make_cb();
                if (!cb) {
                    ok = false;
                    break;
                }
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!enc) {
                    has_error = true;
                    ok = false;
                    break;
                }

                const auto & pl = plan[il];
                const bool use_cache = (pl.src == ring_layer_src::CACHED_HIT || pl.src == ring_layer_src::CACHE_FILL);
                id<MTLBuffer> exp_buf = exp_cache->cache_buf();
                const NSUInteger exp_buf_off = use_cache
                    ? 0u
                    : (NSUInteger) exp_cache->ring_buf_off(pl.ring_buf_idx);
                const NSUInteger slot_off = (NSUInteger) il * Q4M_LAYER_SLOT_TBL_STRIDE;

                encode_moe_prefill_routed(enc, model->weights.layers[il], il, exp_buf, exp_buf_off, use_cache, slot_off, T, true);

                // Release ring_buf[buf] immediately after routed MoE Down finishes
                // (also signal layer 39 Bresenham slab before lm_head so harvest overlaps with lm_head)
                if (!use_cache || (pl.done_event_val > 0u && il + 1u == Q4M_N_LAYER)) {
                    [enc endEncoding];
                    [cb encodeSignalEvent:ev_gpu_to_cpu value:pl.done_event_val];
                    enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    if (!enc) {
                        has_error = true;
                        ok = false;
                        break;
                    }
                }

                if (il + 1u < Q4M_N_LAYER) {
                    encode_layer_prefix(enc, il + 1u, sid, q_pos_base, kv_len, T, true, false, 0u);
                    encode_moe_prefill_pre(enc, model->weights.layers[il + 1u], il + 1u, T, true);
                } else {
                    encode_lm_head(enc, T, n_out, true);
                }

                [enc endEncoding];
                if (use_cache && pl.done_event_val > 0u && il + 1u < Q4M_N_LAYER) {
                    [cb encodeSignalEvent:ev_gpu_to_cpu value:pl.done_event_val];
                }
                [cb commit];
                cbs.push_back(cb);
            }

            if (!cbs.empty()) {
                [cbs.back() waitUntilCompleted];
            }
            bool gpu_ok = ok;
            for (id<MTLCommandBuffer> cb : cbs) {
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    gpu_ok = false;
                    break;
                }
            }
            if (gpu_ok && !exp_cache->had_io_error()) {
                exp_cache->finish_ring_prefill();
            } else {
                exp_cache->stop_doorbell();
            }
            capture_end();

            if (!check_pending_rm_cb()) {
                ok = false;
            }
            for (id<MTLCommandBuffer> cb : cbs) {
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    NSError * cberr = [cb error];
                    std::fprintf(stderr, "qwen4-metal: ring prefill command buffer failed: %s\n",
                            cberr ? [[cberr localizedDescription] UTF8String] : "unknown");
                    has_error = true;
                    ok = false;
                    break;
                }
            }
            if (exp_cache->had_io_error()) {
                std::fprintf(stderr, "qwen4-metal: ring prefill failed: io error\n");
                has_error = true;
                ok = false;
            }
            if (ok && profile_mode == 3) {
                const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
                prof_ms[PROF_LM_HEAD] += dt;
                ++prof_pre_steps;
            }
        }
        return ok;
    }

    int32_t decode_chunk(
            uint32_t            sid,
            const llama_token * toks,
            const llama_pos   * poss,
            uint32_t            T,
            const int32_t     * out_local_ids,
            uint32_t            n_out,
            float             * logits_dst,
            bool                has_more_in_batch = false) {
        if (!check_pending_rm_cb_nonblocking()) {
            return -1;
        }
        const auto & w = model->weights;
        const bool is_prefill = (T > Q4M_GDN_SNAP_SLOTS);
        const bool will_use_ring = (exp_cache != nullptr && is_prefill &&
                                    T > exp_cache->max_cache_prefill_tokens() && exp_cache->has_ring());
        const bool mtp_uses_cache = (mtp_enabled && seqs[sid].mtp_kv_len < poss[0] && !w.pin_mtp_exps);
        // Final ring chunk: explicit logits or llama-server's final checkpoint span (n_batch - 4)
        const bool is_final_ring_chunk = !has_more_in_batch &&
            ((n_out > 0u) || (n_batch_ctx > 4u && T == n_batch_ctx - 4u));
        const bool early_ring = will_use_ring && !mtp_uses_cache;
        ring_layer_plan early_plan[Q4M_N_LAYER];
        if (early_ring) {
            uint8_t * slot_tbl_base = (uint8_t *) [buf_exp_slots contents];
            uint32_t * hist_ptr = (uint32_t *) [buf_prefill_hist contents];
            if (is_final_ring_chunk) {
                std::memset(hist_ptr, 0, Q4M_N_LAYER * Q4M_N_EXPERT * sizeof(uint32_t));
            }
            exp_cache->build_ring_plan(early_plan, ev_g2c_val, slot_tbl_base, is_final_ring_chunk);
            exp_cache->start_ring_prefill(ev_gpu_to_cpu, early_plan, slot_tbl_base, is_final_ring_chunk, hist_ptr);
        }

        prepare_ple_cpu(sid, toks, poss, T);

        std::memcpy([buf_tokens contents], toks, (size_t) T * sizeof(int32_t));
        std::memcpy([buf_pos contents],    poss, (size_t) T * sizeof(int32_t));
        if (n_out > 0) {
            if (!ensure_logits_buf(n_out)) {
                if (early_ring) exp_cache->stop_doorbell();
                return -1;
            }
            std::memcpy([buf_out_ids contents], out_local_ids, (size_t) n_out * sizeof(int32_t));
        }

        // Before main forward writes buf_res_hc, catch up blk.40 KV on any pending hidden states before poss[0]
        if (mtp_enabled && seqs[sid].mtp_kv_len < poss[0]) {
            const uint32_t n_cu = pack_mtp_catchup(sid, poss[0], toks, poss[0], T, nullptr);
            if (n_cu > 0) {
                const uint32_t cu_pos0 = (uint32_t) ((const int32_t *) [buf_mtp_pos contents])[0];
                const uint32_t cu_kv   = cu_pos0 + n_cu;
                if (!run_mtp_catchup_cb(sid, cu_pos0, cu_kv, n_cu, is_prefill)) {
                    if (early_ring) exp_cache->stop_doorbell();
                    return -1;
                }
                seqs[sid].mtp_kv_len = (llama_pos) cu_kv;
            }
        }

        const uint32_t q_pos_base = (uint32_t) poss[0];
        const uint32_t kv_len     = std::max((uint32_t) (seqs[sid].pos_max + 1), q_pos_base + T);
        const bool     enable_snap = (!is_prefill && snap_slots > 0 && T <= snap_slots);
        const uint32_t snap_ring_start = seqs[sid].snap_ring_next;
        const bool     prof_on = (profile_mode == 1 && !is_prefill) || (profile_mode == 3 && is_prefill);

        if (exp_cache != nullptr) {
            bool stream_ok = false;
            if (!will_use_ring) {
                stream_ok = run_streaming_decode_cb(sid, q_pos_base, kv_len, T, n_out, enable_snap, snap_ring_start);
            } else {
                stream_ok = run_streaming_ring_prefill(sid, q_pos_base, kv_len, T, n_out, is_final_ring_chunk, early_ring ? early_plan : nullptr);
            }
            if (!stream_ok) {
                // Roll back recurrent GDN/PLE state to last committed position without corrupting seqs[sid]
                if (seqs[sid].pos_max >= 0) {
                    if (!rollback_recurrent_state_to_pos(sid, seqs[sid].pos_max)) {
                        has_error = true;
                    }
                } else {
                    zero_recurrent_state(sid);
                }
                return -1;
            }
        } else {
        @autoreleasepool {
            capture_begin();
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) {
                has_error = true;
                capture_end();
                return -1;
            }

            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) {
                has_error = true;
                capture_end();
                return -1;
            }

            auto sync_stage = [&](prof_stage st) -> bool {
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (!check_pending_rm_cb()) {
                    return false;
                }
                if ([cb status] != MTLCommandBufferStatusCompleted) {
                    NSError * cberr = [cb error];
                    std::fprintf(stderr, "qwen4-metal: stage %s command buffer failed: %s\n",
                            k_prof_names[st], cberr ? [[cberr localizedDescription] UTF8String] : "unknown");
                    has_error = true;
                    return false;
                }
                if (prof_on) {
                    const double dt = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                    if (dt > 0.0) prof_ms[st] += dt;
                }
                cb = [queue commandBuffer];
                if (!cb) {
                    has_error = true;
                    return false;
                }
                enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                if (!enc) {
                    has_error = true;
                    return false;
                }
                return true;
            };

            encode_tok_embd(enc, T);
            if (prof_on && !sync_stage(PROF_EMBD)) {
                capture_end();
                return -1;
            }

            for (uint32_t il = 0; il < Q4M_N_LAYER; ++il) {
                const auto & lw = w.layers[il];
                if (!prof_on) {
                    encode_layer_prefix(enc, il, sid, q_pos_base, kv_len, T, is_prefill, enable_snap, snap_ring_start);
                    encode_moe(enc, lw, w.expert_bufs[il], T);
                } else {
                    if (!encode_layer_prefix_impl(enc, il, sid, q_pos_base, kv_len, T, is_prefill, enable_snap, snap_ring_start, sync_stage) ||
                        !encode_moe_impl(enc, lw, w.expert_bufs[il], T, sync_stage)) {
                        capture_end();
                        return -1;
                    }
                }
            }

            if (!prof_on) {
                encode_lm_head(enc, T, n_out, is_prefill);
            } else if (!encode_lm_head_impl(enc, T, n_out, is_prefill, sync_stage)) {
                capture_end();
                return -1;
            }

            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            capture_end();
            if (!check_pending_rm_cb()) {
                return -1;
            }
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError * cberr = [cb error];
                std::fprintf(stderr, "qwen4-metal: command buffer failed: %s\n",
                        cberr ? [[cberr localizedDescription] UTF8String] : "unknown");
                has_error = true;
                return -1;
            }
            if (prof_on || (profile_mode == 2 && !is_prefill)) {
                const double dt = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
                if (dt > 0.0 && (n_out > 0 || profile_mode == 2)) prof_ms[PROF_LM_HEAD] += dt;
                if (is_prefill) {
                    ++prof_pre_steps;
                } else {
                    ++prof_dec_steps;
                }
            }
        }
        }

        // Update sequence metadata, token history, rollback snapshot ring, and on-device MTP h_nextn tracking
        auto & sm = seqs[sid];
        for (uint32_t t = 0; t < T; ++t) {
            if (poss[t] >= 0 && (uint32_t) poss[t] < kv_cap) {
                sm.tok_hist[(size_t) poss[t]] = toks[t];
            }
        }
        if (sm.pos_min < 0 || poss[0] < sm.pos_min) {
            sm.pos_min = poss[0];
        }
        if (poss[T - 1] > sm.pos_max) {
            sm.pos_max = poss[T - 1];
        }
        if (enable_snap) {
            for (uint32_t t = 0; t < T; ++t) {
                const uint32_t slot = (snap_ring_start + t) % Q4M_GDN_SNAP_SLOTS;
                sm.snap_pos[slot] = poss[t];
            }
            sm.snap_ring_next = (snap_ring_start + T) % Q4M_GDN_SNAP_SLOTS;
        }

        if (mtp_enabled) {
            const float * res_ptr = (const float *) [buf_res_hc contents];
            if (is_prefill) {
                // Only advance blk.40 KV across this prefill chunk when contiguous with mtp_kv_len
                if (sm.mtp_kv_len == (llama_pos) q_pos_base) {
                    const uint32_t n_cu = pack_mtp_catchup(sid, poss[T - 1u], toks, (llama_pos) q_pos_base, T, res_ptr);
                    if (n_cu > 0) {
                        const uint32_t cu_pos0 = (uint32_t) ((const int32_t *) [buf_mtp_pos contents])[0];
                        const uint32_t cu_kv   = cu_pos0 + n_cu;
                        if (!run_mtp_catchup_cb(sid, cu_pos0, cu_kv, n_cu, true)) {
                            return -1;
                        }
                        sm.mtp_kv_len = (llama_pos) cu_kv;
                    }
                }
                std::memcpy(h_pending_ptr(sid), res_ptr + (size_t) (T - 1u) * Q4M_HC_DIM, Q4M_HC_DIM * sizeof(float));
                sm.h_pending_pos = poss[T - 1u];
                sm.h_last_count  = 0;
                for (uint32_t k = 0; k < Q4M_GDN_SNAP_SLOTS; ++k) {
                    sm.h_last_pos[k] = -1;
                }
            } else {
                // Decode / verify (T <= Q4M_GDN_SNAP_SLOTS): save all T hidden states into h_last[0..T-1]
                const uint32_t n_save = std::min<uint32_t>(T, Q4M_GDN_SNAP_SLOTS);
                for (uint32_t t = 0; t < n_save; ++t) {
                    std::memcpy(h_last_ptr(sid, t), res_ptr + (size_t) t * Q4M_HC_DIM, Q4M_HC_DIM * sizeof(float));
                    sm.h_last_pos[t] = poss[t];
                }
                for (uint32_t t = n_save; t < Q4M_GDN_SNAP_SLOTS; ++t) {
                    sm.h_last_pos[t] = -1;
                }
                sm.h_last_count = n_save;
            }
        }

        if (n_out > 0 && logits_dst) {
            std::memcpy(logits_dst, [buf_logits contents], (size_t) n_out * Q4M_N_VOCAB * sizeof(float));
        }

        return 0;
    }
};

distilled_context::distilled_context() : p(new impl()) {}

distilled_context::~distilled_context() {
    delete p;
}

bool distilled_context::init(
        distilled_model                * model,
        const llama_distilled_exec_sig * sig,
        const llama_context_params     * params,
        std::string                    & err) {
    @autoreleasepool {
        if (!model || !sig) {
            err = "null model or exec sig";
            return false;
        }
        p->model          = model;
        p->n_seq_max      = std::max(1u, sig->n_seq_max);
        p->kv_cap         = (sig->n_ctx + 3u) & ~3u;
        p->n_batch_ctx    = (params && params->n_batch > 0u) ? params->n_batch : Q4M_MAX_UBATCH;
        p->rope_freq_base = sig->rope_freq_base > 0.0f ? sig->rope_freq_base : Q4M_ROPE_FREQ_BASE;
        p->snap_slots     = (p->n_seq_max <= 4u) ? Q4M_GDN_SNAP_SLOTS : 0u;
        p->mtp_enabled    = model->weights.has_mtp && (p->snap_slots > 0u);
        p->n_attn_total   = p->mtp_enabled ? (Q4M_N_ATTN_LAYERS + 1u) : Q4M_N_ATTN_LAYERS;
        p->kv_f16         = (sig->type_k == GGML_TYPE_F16 && sig->type_v == GGML_TYPE_F16);
        p->kv_stride      = p->kv_f16 ? Q4M_KV_F16_STRIDE : Q4M_KV_Q8_STRIDE;

        if (const char * pm = std::getenv("LLAMA_DISTILLED_PROFILE"); pm && pm[0] != '\0') {
            p->profile_mode = std::atoi(pm);
        }
        if (const char * ce = std::getenv("GGML_METAL_CAPTURE_COMPUTE"); ce && ce[0] != '\0') {
            p->capture_compute = std::atoi(ce);
        }

        p->seqs.resize(p->n_seq_max);
        for (auto & sm : p->seqs) {
            sm.reset(p->kv_cap);
        }

        const q4m_state_layout lay = q4m_calc_state_layout(
            p->n_seq_max, p->kv_cap, p->snap_slots, p->mtp_enabled, p->kv_f16);
        p->conv_off_in_seq      = lay.conv_off_in_seq;
        p->conv_snap_off_in_seq = lay.conv_snap_off_in_seq;
        p->ssm_off_in_seq       = lay.ssm_off_in_seq;
        p->snap_off_in_seq      = lay.snap_off_in_seq;
        p->ple_conv_off_in_seq  = lay.ple_conv_off_in_seq;
        p->ple_snap_off_in_seq  = lay.ple_snap_off_in_seq;
        p->k_off_in_seq         = lay.k_off_in_seq;
        p->v_off_in_seq         = lay.v_off_in_seq;
        p->idx_raw_off_in_seq   = lay.idx_raw_off_in_seq;
        p->idx_pool_off_in_seq  = lay.idx_pool_off_in_seq;
        p->h_pending_off_in_seq = lay.h_pending_off_in_seq;
        p->h_last_off_in_seq    = lay.h_last_off_in_seq;
        p->seq_stride_bytes     = lay.seq_stride_bytes;
        p->state_bytes          = lay.total_bytes;

        const size_t U = Q4M_MAX_UBATCH;
        const size_t max_pools = p->kv_cap / Q4M_IDX_KPOOL;
        const size_t wy_chunks = U / 32u;
        const size_t wy_bytes  = std::max<size_t>(
            4u * Q4M_GDN_V_HEADS * U * Q4M_GDN_HEAD_DIM * sizeof(uint16_t) +
            Q4M_GDN_V_HEADS * wy_chunks * 1024u * sizeof(uint16_t) +
            Q4M_GDN_V_HEADS * wy_chunks * sizeof(float),
            2u * Q4M_ATTN_N_HEAD_KV * Q4M_IDX_TOP_K * Q4M_ATTN_HEAD_DIM * sizeof(uint16_t));

        struct scratch_spec {
            __strong id<MTLBuffer> * dst;
            size_t                   nb;
        };
        std::vector<scratch_spec> specs = {
            { &p->buf_res_hc,        U * Q4M_HC_DIM * sizeof(float) },
            { &p->buf_hc_xn,         U * Q4M_HC_DIM * sizeof(float) },
            { &p->buf_hc_xn_h,       U * Q4M_HC_DIM * sizeof(uint16_t) },
            { &p->buf_hc_lo,         U * Q4M_HC_DOWN_INJ_DIM * sizeof(float) },
            { &p->buf_hc_inj,        U * Q4M_HC_MULT * sizeof(float) },
            { &p->buf_hc_mixed,      U * Q4M_N_EMBD * sizeof(float) },
            { &p->buf_hc_mixed_h,    U * Q4M_N_EMBD * sizeof(uint16_t) },
            { &p->buf_ple_emb,       U * Q4M_PLE_EMB_DIM * sizeof(float) },
            { &p->buf_qkvz,          U * Q4M_GDN_QKVZ_DIM * sizeof(float) },
            { &p->buf_ba,            U * Q4M_GDN_BA_DIM * sizeof(float) },
            { &p->buf_gdn_conv,      U * Q4M_GDN_CONV_CH * sizeof(float) },
            { &p->buf_gdn_out,       U * Q4M_GDN_D_INNER * sizeof(float) },
            { &p->buf_gdn_wy,        wy_bytes },
            { &p->buf_moe_logits,    U * Q4M_N_EXPERT * sizeof(float) },
            { &p->buf_moe_ids,       U * Q4M_N_EXPERT_USED * sizeof(uint32_t) },
            { &p->buf_moe_wts,       U * Q4M_N_EXPERT_SLOTS * sizeof(float) },
            { &p->buf_moe_dedup,     1024u },
            { &p->buf_moe_grp,       q4m_align256(sizeof(q4m_moe_grp)) },
            { &p->buf_prefill_hist,  Q4M_MAX_EXP_LAYER * Q4M_N_EXPERT * sizeof(uint32_t) },
            { &p->buf_moe_mid,       U * Q4M_N_EXPERT_SLOTS * Q4M_N_FF_EXP * sizeof(float) },
            { &p->buf_db_dedup,      Q4M_MAX_EXP_LAYER * Q4M_MOE_DEDUP_STRIDE },
            { &p->buf_exp_slots,     Q4M_MAX_EXP_LAYER * Q4M_LAYER_SLOT_TBL_STRIDE },
            { &p->buf_idx_k,         U * Q4M_IDX_HEAD_DIM * sizeof(float) },
            { &p->buf_idx_q,         U * Q4M_IDX_Q_DIM * sizeof(float) },
            { &p->buf_idx_top_pools, U * Q4M_IDX_TOP_POOLS * sizeof(uint32_t) },
            { &p->buf_fa_partial,    Q4M_GDN_SNAP_SLOTS * Q4M_ATTN_N_HEAD * Q4M_FA_DECODE_SPLITS * 258u * sizeof(float) },
            { &p->buf_tokens,        U * sizeof(int32_t) },
            { &p->buf_pos,           U * sizeof(int32_t) },
            { &p->buf_out_ids,       U * sizeof(int32_t) },
        };
        if (p->kv_cap > Q4M_IDX_TOP_K) {
            specs.push_back({ &p->buf_idx_scores, U * max_pools * sizeof(uint16_t) });
        }
        if (p->mtp_enabled) {
            specs.push_back({ &p->buf_mtp_eh,         U * Q4M_HC_MULT * Q4M_N_EMBD * 2u * sizeof(float) });
            specs.push_back({ &p->buf_mtp_eh_h,       U * Q4M_HC_MULT * Q4M_N_EMBD * 2u * sizeof(uint16_t) });
            specs.push_back({ &p->buf_mtp_h_in,       U * Q4M_HC_DIM * sizeof(float) });
            specs.push_back({ &p->buf_mtp_h0,         Q4M_HC_DIM * sizeof(float) });
            specs.push_back({ &p->buf_mtp_toks,       U * sizeof(int32_t) });
            specs.push_back({ &p->buf_mtp_pos,        U * sizeof(int32_t) });
            specs.push_back({ &p->buf_mtp_tok_curr,   sizeof(int32_t) });
            specs.push_back({ &p->buf_mtp_pos_curr,   Q4M_MTP_MAX_DRAFT * 256u });
            specs.push_back({ &p->buf_mtp_out_id0,    sizeof(int32_t) });
            specs.push_back({ &p->buf_samp_stats,     256u * 2u * sizeof(float) });
            specs.push_back({ &p->buf_samp_cand_id,   256u * 16u * sizeof(uint32_t) });
            specs.push_back({ &p->buf_samp_cand_val,  256u * 16u * sizeof(float) });
            specs.push_back({ &p->buf_draft_tokens,   Q4M_MTP_MAX_DRAFT * sizeof(int32_t) });
            specs.push_back({ &p->buf_draft_probs,    Q4M_MTP_MAX_DRAFT * sizeof(float) });
            specs.push_back({ &p->buf_draft_topk_ids, Q4M_MTP_MAX_DRAFT * 16u * sizeof(int32_t) });
            specs.push_back({ &p->buf_draft_topk_p,   Q4M_MTP_MAX_DRAFT * 16u * sizeof(float) });
        }

        p->compute_bytes = 0;
        for (const auto & sp : specs) {
            p->compute_bytes += q4m_align256(std::max<size_t>(sp.nb, 256u));
        }

        if (model->no_alloc) {
            p->compute_bytes += (size_t) 4u * Q4M_N_VOCAB * sizeof(float);
            if (model->weights.streaming_experts) {
                expert_cache probe_cache;
                id<MTLDevice> probe_dev = model->weights.device ? model->weights.device : MTLCreateSystemDefaultDevice();
                if (!probe_cache.init(probe_dev, &model->weights, /*no_alloc=*/true, err)) {
                    return false;
                }
                p->compute_bytes += probe_cache.total_bytes();
            }
            return true;
        }

        p->device = model->weights.device ? model->weights.device : MTLCreateSystemDefaultDevice();
        if (!p->device) {
            err = "no Metal device available";
            return false;
        }
        p->queue = [p->device newCommandQueue];
        if (!p->queue) {
            err = "failed to create Metal command queue";
            return false;
        }
        if (!p->load_pipelines(err)) {
            return false;
        }

        const size_t max_buf = (size_t) [p->device maxBufferLength];
        if (p->state_bytes == 0u || p->state_bytes > max_buf) {
            err = "Metal state buffer size exceeds maxBufferLength";
            return false;
        }
        p->state_buf = [p->device newBufferWithLength:p->state_bytes options:MTLResourceStorageModeShared];
        if (!p->state_buf) {
            err = "failed to allocate Metal state buffer";
            return false;
        }
        // newBufferWithLength returns zero-filled demand-paged VM; avoid faulting unused slots/KV pages up front

        for (const auto & sp : specs) {
            const size_t nb = q4m_align256(std::max<size_t>(sp.nb, 256u));
            if (nb > max_buf) {
                err = "Metal compute scratch buffer size exceeds maxBufferLength";
                return false;
            }
            *sp.dst = [p->device newBufferWithLength:nb options:MTLResourceStorageModeShared];
            if (!*sp.dst) {
                err = "failed to allocate Metal compute scratch buffer";
                return false;
            }
        }
        if (p->mtp_enabled) {
            *(int32_t *) [p->buf_mtp_out_id0 contents] = 0;
        }
        if (!p->ensure_logits_buf(4u)) {
            err = "failed to allocate Metal logits buffer";
            return false;
        }

        if (model->weights.streaming_experts) {
            p->exp_cache = std::make_unique<expert_cache>();
            if (!p->exp_cache->init(p->device, &model->weights, /*no_alloc=*/false, err)) {
                p->exp_cache.reset();
                return false;
            }
            p->ev_gpu_to_cpu = [p->device newSharedEvent];
            p->ev_cpu_to_gpu = [p->device newSharedEvent];
            if (!p->ev_gpu_to_cpu || !p->ev_cpu_to_gpu) {
                err = "failed to create Metal MTLSharedEvent for expert streaming";
                return false;
            }
            p->compute_bytes += p->exp_cache->total_bytes();
        }

        // Pin hot trunk, state, scratch, and streaming cache/ring buffers in MTLResidencySet.
        // Skip expert_bufs[0..39] in resident metal-v1 mode to avoid a 22 GB synchronous page-fault storm.
        if (@available(macOS 15.0, *)) {
            std::vector<id<MTLBuffer>> all_bufs;
            all_bufs.reserve(specs.size() + 12u);
            auto add_buf = [&](id<MTLBuffer> b) {
                if (b) all_bufs.push_back(b);
            };
            const auto & w = model->weights;
            add_buf(w.embd_buf);
            add_buf(w.trunk_buf);
            add_buf(w.mtp_output_q4_buf);
            add_buf(p->state_buf);
            for (const auto & sp : specs) {
                add_buf(*sp.dst);
            }
            add_buf(p->buf_logits);
            if (p->exp_cache) {
                add_buf(p->exp_cache->cache_buf());
                add_buf(w.mtp_expert_buf);
            }

            MTLResidencySetDescriptor * desc = [[MTLResidencySetDescriptor alloc] init];
            desc.label = @"qwen4_metal";
            desc.initialCapacity = (NSUInteger) all_bufs.size();
            NSError * rerr = nil;
            id<MTLResidencySet> rs = [p->device newResidencySetWithDescriptor:desc error:&rerr];
            if (rs) {
                for (id<MTLBuffer> b : all_bufs) {
                    [rs addAllocation:b];
                }
                [rs commit];
                [rs requestResidency];
                [p->queue addResidencySet:rs];
                p->rset = rs;
            }
        }

        return true;
    }
}

size_t distilled_context::state_bytes() const {
    return p->state_bytes;
}

size_t distilled_context::compute_bytes() const {
    return p->compute_bytes;
}

int32_t distilled_context::decode(const llama_distilled_batch_view * batch, float * logits_out) {
    if (!batch || batch->n_tokens <= 0 || batch->n_outputs < 0 || !batch->tokens || !batch->pos || !batch->n_seq_id || !batch->seq_id) {
        return -1;
    }
    if (p->has_error) {
        return -1;
    }

    const uint32_t n_tok = (uint32_t) batch->n_tokens;

    std::vector<int32_t> out_local;
    out_local.reserve(Q4M_MAX_UBATCH);
    uint32_t out_cursor = 0;

    uint32_t i = 0;
    while (i < n_tok) {
        if (batch->n_seq_id[i] != 1) {
            return -1;
        }
        const llama_seq_id sid_raw = batch->seq_id[i][0];
        if (sid_raw < 0 || (uint32_t) sid_raw >= p->n_seq_max) {
            return -1;
        }
        const uint32_t sid = (uint32_t) sid_raw;

        const auto & sm = p->seqs[sid];
        const llama_pos expected_pos = (sm.pos_max < 0) ? 0 : (sm.pos_max + 1);
        if (batch->pos[i] != expected_pos) {
            return -1;
        }

        const uint32_t max_chunk = (p->exp_cache && !p->exp_cache->has_ring())
            ? p->exp_cache->max_cache_prefill_tokens()
            : Q4M_MAX_UBATCH;
        uint32_t j = i + 1u;
        while (j < n_tok && (j - i) < max_chunk &&
               batch->n_seq_id[j] == 1 && batch->seq_id[j][0] == sid_raw &&
               batch->pos[j] == batch->pos[j - 1] + 1) {
            ++j;
        }

        const uint32_t T = j - i;
        if (batch->pos[i] < 0 || (uint64_t) batch->pos[i] + (uint64_t) T > (uint64_t) p->kv_cap) {
            return -1;
        }

        out_local.clear();
        for (uint32_t k = 0; k < T; ++k) {
            const bool want_out = batch->output ? (batch->output[i + k] != 0) : (i + k + 1u == n_tok);
            if (want_out) {
                out_local.push_back((int32_t) k);
            }
        }

        const uint32_t n_out = (uint32_t) out_local.size();
        if ((uint64_t) out_cursor + (uint64_t) n_out > (uint64_t) batch->n_outputs) {
            return -1;
        }
        float * dst = (n_out > 0 && logits_out) ? (logits_out + (size_t) out_cursor * Q4M_N_VOCAB) : nullptr;
        const bool has_more_in_batch = (j < n_tok);
        const int32_t rc = p->decode_chunk(sid, batch->tokens + i, batch->pos + i, T,
                                           out_local.data(), n_out, dst, has_more_in_batch);
        if (rc != 0) {
            return rc;
        }
        out_cursor += n_out;
        i = j;
    }

    return 0;
}

bool distilled_context::has_mtp() const {
    return p && p->mtp_enabled;
}

int32_t distilled_context::mtp_draft(const llama_distilled_mtp_draft_req * req, llama_distilled_mtp_draft_out * out) {
    if (!req || !out || !p->mtp_enabled || !p->check_pending_rm_cb_nonblocking()) {
        return -1;
    }
    if (req->seq_id < 0 || (uint32_t) req->seq_id >= p->n_seq_max) {
        return -1;
    }
    const uint32_t sid = (uint32_t) req->seq_id;
    const uint32_t n_draft = std::min<uint32_t>(req->n_draft_max, Q4M_MTP_MAX_DRAFT);
    if (n_draft == 0 || req->pos0 <= 0) {
        out->n_drafted = 0;
        return 0;
    }

    auto & sm = p->seqs[sid];
    const llama_pos p_acc = req->pos0 - 1;
    if ((uint64_t) p_acc + (uint64_t) n_draft >= (uint64_t) p->kv_cap) {
        out->n_drafted = 0;
        return 0;
    }

    const float * h_acc = p->find_mtp_hidden(sid, p_acc);
    if (!h_acc) {
        out->n_drafted = 0;
        return -1;
    }

    // Assemble blk.40 catch-up pairs for positions [sm.mtp_kv_len .. p_acc - 1]
    uint32_t n_cu = p->pack_mtp_catchup(sid, p_acc, nullptr, 0, 0, nullptr);
    if (sm.mtp_kv_len + (llama_pos) n_cu != p_acc) {
        out->n_drafted = 0;
        return 0;
    }

    const bool unpinned_mtp = (p->model->weights.mtp_expert_buf == nil && p->exp_cache != nullptr);
    if (unpinned_mtp && n_cu > Q4M_GDN_SNAP_SLOTS) {
        const uint32_t cu_pos0 = (uint32_t) ((const int32_t *) [p->buf_mtp_pos contents])[0];
        if (!p->run_mtp_catchup_cb(sid, cu_pos0, cu_pos0 + n_cu, n_cu, false)) {
            return -1;
        }
        sm.mtp_kv_len = (llama_pos) (cu_pos0 + n_cu);
        n_cu = 0u;
    }

    if (!p->ensure_logits_buf(1u)) {
        return -1;
    }

    // Stage initial draft step 0 input: (h[p_acc], last_token)
    float * h_pend = p->h_pending_ptr(sid);
    if (h_acc != h_pend) {
        std::memcpy(h_pend, h_acc, Q4M_HC_DIM * sizeof(float));
    }
    std::memcpy([p->buf_mtp_h0 contents], h_acc, Q4M_HC_DIM * sizeof(float));
    sm.h_pending_pos = p_acc;
    *(int32_t *) [p->buf_mtp_tok_curr contents] = req->last_token;

    uint8_t * step_pos_bytes = (uint8_t *) [p->buf_mtp_pos_curr contents];
    for (uint32_t s = 0; s < n_draft; ++s) {
        const int32_t ps = (int32_t) (p_acc + (llama_pos) s);
        std::memcpy(step_pos_bytes + (size_t) s * 256u, &ps, sizeof(ps));
    }

    const uint32_t sample_mode = req->sample_mode;
    const uint32_t top_k = std::max<uint32_t>(1u, std::min<uint32_t>(req->top_k ? req->top_k : 10u, 16u));

    // Encode catch-up + all n_draft autoregressive steps into ONE MTLCommandBuffer!
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [p->queue commandBuffer];
        if (!cb) {
            p->has_error = true;
            return -1;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        if (!enc) {
            p->has_error = true;
            return -1;
        }

        const uint32_t n_db_steps = unpinned_mtp ? ((n_cu > 0u ? 1u : 0u) + n_draft) : 0u;
        uint64_t g2c_base = 0, c2g_base = 0;
        std::vector<doorbell_step> db_steps;
        uint32_t db_k = 0u;
        if (unpinned_mtp) {
            g2c_base = p->ev_g2c_val;
            c2g_base = p->ev_c2g_val;
            p->ev_g2c_val += n_db_steps;
            p->ev_c2g_val += (uint64_t) n_db_steps * 2u;
            db_steps.assign(n_db_steps, p->make_doorbell_step(Q4M_N_LAYER, 1u));
            if (n_cu > 0u) {
                db_steps[0] = p->make_doorbell_step(Q4M_N_LAYER, n_cu);
            }
            const std::shared_ptr<std::atomic<bool>> abort_ptr = p->exp_cache->abort_flag_ptr();
            [cb addCompletedHandler:^(id<MTLCommandBuffer> completed_cb) {
                if ([completed_cb status] == MTLCommandBufferStatusError) {
                    abort_ptr->store(true, std::memory_order_release);
                }
            }];
        }

        id<MTLBuffer> mtp_exp_buf = p->model->weights.mtp_expert_buf;
        if (n_cu > 0) {
            const uint32_t cu_pos0 = (uint32_t) ((const int32_t *) [p->buf_mtp_pos contents])[0];
            const uint64_t g2c = unpinned_mtp ? (g2c_base + db_k + 1u) : 0u;
            const uint64_t c2g_h = unpinned_mtp ? (c2g_base + 2u * db_k + 1u) : 0u;
            const uint64_t c2g_m = unpinned_mtp ? (c2g_base + 2u * db_k + 2u) : 0u;
            if (!p->encode_mtp_block(cb, enc, sid, p->buf_mtp_toks, p->buf_mtp_h_in, p->buf_mtp_pos, 0,
                                     cu_pos0, cu_pos0 + n_cu, n_cu, 0, mtp_exp_buf, g2c, c2g_h, c2g_m)) {
                return -1;
            }
            if (unpinned_mtp) ++db_k;
        }

        const bool use_fused_q4 = (p->model->weights.mtp_output_q4_buf != nil) && (sample_mode == 0u);
        for (uint32_t step = 0; step < n_draft; ++step) {
            const uint32_t pos_step = (uint32_t) (p_acc + (llama_pos) step);
            id<MTLBuffer> h_in_step = (step == 0u) ? p->buf_mtp_h0 : p->buf_res_hc;
            const uint64_t g2c   = unpinned_mtp ? (g2c_base + db_k + 1u) : 0u;
            const uint64_t c2g_h = unpinned_mtp ? (c2g_base + 2u * db_k + 1u) : 0u;
            const uint64_t c2g_m = unpinned_mtp ? (c2g_base + 2u * db_k + 2u) : 0u;
            if (!p->encode_mtp_block(cb, enc, sid, p->buf_mtp_tok_curr, h_in_step,
                                     p->buf_mtp_pos_curr, (NSUInteger) step * 256u,
                                     pos_step, pos_step + 1u, 1u, use_fused_q4 ? 2 : 1,
                                     mtp_exp_buf, g2c, c2g_h, c2g_m)) {
                return -1;
            }
            if (unpinned_mtp) ++db_k;

            q4m_kargs_sample sa = {};
            sa.rng_seed    = req->rng_seed;
            sa.step        = step;
            sa.top_k       = top_k;
            sa.sample_mode = sample_mode;
            sa.n_vocab     = Q4M_N_VOCAB;

            if (use_fused_q4) {
                [enc setComputePipelineState:p->p_mtp_lm_head_q4_0_reduce];
                [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                [enc setBuffer:p->model->weights.mtp_output_q4_buf offset:0 atIndex:1];
                [enc setBuffer:p->buf_hc_mixed                     offset:0 atIndex:2];
                [enc setBuffer:p->buf_samp_stats                   offset:0 atIndex:3];
                [enc setBuffer:p->buf_samp_cand_id                 offset:0 atIndex:4];
                [enc setBuffer:p->buf_samp_cand_val                offset:0 atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(256u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            } else {
                [enc setComputePipelineState:p->p_sample_reduce_chunks];
                [enc setBytes:&sa length:sizeof(sa) atIndex:0];
                [enc setBuffer:p->buf_logits        offset:0 atIndex:1];
                [enc setBuffer:p->buf_samp_stats    offset:0 atIndex:2];
                [enc setBuffer:p->buf_samp_cand_id  offset:0 atIndex:3];
                [enc setBuffer:p->buf_samp_cand_val offset:0 atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(256u, 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
                [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }

            [enc setComputePipelineState:p->p_sample_finalize];
            [enc setBytes:&sa length:sizeof(sa) atIndex:0];
            [enc setBuffer:p->buf_samp_stats     offset:0 atIndex:1];
            [enc setBuffer:p->buf_samp_cand_id   offset:0 atIndex:2];
            [enc setBuffer:p->buf_samp_cand_val  offset:0 atIndex:3];
            [enc setBuffer:p->buf_mtp_tok_curr   offset:0 atIndex:4];
            [enc setBuffer:p->buf_draft_tokens   offset:0 atIndex:5];
            [enc setBuffer:p->buf_draft_probs    offset:0 atIndex:6];
            [enc setBuffer:p->buf_draft_topk_ids offset:0 atIndex:7];
            [enc setBuffer:p->buf_draft_topk_p   offset:0 atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(256u, 1u, 1u)];
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
        }

        [enc endEncoding];
        if (unpinned_mtp) {
            p->exp_cache->start_decode_doorbell(
                p->ev_gpu_to_cpu, p->ev_cpu_to_gpu, g2c_base, c2g_base,
                (const uint8_t *) [p->buf_db_dedup contents],
                (const uint32_t *) [p->buf_moe_ids contents],
                (uint8_t *) [p->buf_exp_slots contents],
                db_steps.data(), (uint32_t) db_steps.size());
        }
        const auto wall_t0 = std::chrono::steady_clock::now();
        [cb commit];
        [cb waitUntilCompleted];
        if (unpinned_mtp) {
            p->exp_cache->stop_doorbell();
        }
        if (!p->check_pending_rm_cb()) {
            return -1;
        }
        if ((unpinned_mtp && p->exp_cache->had_io_error()) || [cb status] != MTLCommandBufferStatusCompleted) {
            NSError * cberr = [cb error];
            std::fprintf(stderr, "qwen4-metal: MTP draft command buffer failed: %s\n",
                    cberr ? [[cberr localizedDescription] UTF8String] : "io error");
            p->has_error = true;
            return -1;
        }
        if (p->profile_mode > 0) {
            const double dt = unpinned_mtp
                ? std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count()
                : (([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0);
            if (dt > 0.0) p->prof_ms[PROF_MTP_DRAFT] += dt;
            ++p->prof_mtp_calls;
        }
    }

    sm.mtp_kv_len = p_acc;

    const int32_t * d_toks = (const int32_t *) [p->buf_draft_tokens contents];
    const float   * d_prbs = (const float   *) [p->buf_draft_probs  contents];
    const int32_t * d_tkid = (const int32_t *) [p->buf_draft_topk_ids contents];
    const float   * d_tkpr = (const float   *) [p->buf_draft_topk_p   contents];

    uint32_t drafted = 0;
    for (uint32_t s = 0; s < n_draft; ++s) {
        if (s > 0 && req->p_min > 0.0f && d_prbs[s] < req->p_min) {
            break;
        }
        out->tokens[s] = d_toks[s];
        if (out->probs) {
            out->probs[s] = d_prbs[s];
        }
        if (out->topk_stride > 0 && out->topk_tokens && out->topk_probs) {
            const uint32_t n_copy = std::min<uint32_t>(out->topk_stride, 16u);
            for (uint32_t k = 0; k < n_copy; ++k) {
                out->topk_tokens[(size_t) s * out->topk_stride + k] = d_tkid[s * 16u + k];
                out->topk_probs [(size_t) s * out->topk_stride + k] = d_tkpr[s * 16u + k];
            }
            for (uint32_t k = n_copy; k < out->topk_stride; ++k) {
                out->topk_tokens[(size_t) s * out->topk_stride + k] = -1;
                out->topk_probs [(size_t) s * out->topk_stride + k] = 0.0f;
            }
        }
        ++drafted;
    }
    out->n_drafted = drafted;
    return 0;
}

void distilled_context::mtp_accept(llama_seq_id seq_id, uint32_t /*n_accepted*/) {
    if (seq_id < 0 || (uint32_t) seq_id >= p->n_seq_max) return;
    // mem_seq_rm already rolled back pos_max and mtp_kv_len; nothing extra needed here
}

void distilled_context::mem_clear(bool /*data*/) {
    p->drain_queue();
    for (uint32_t s = 0; s < p->n_seq_max; ++s) {
        if (p->seqs[s].pos_max >= 0) {
            p->zero_recurrent_state(s);
        }
        p->seqs[s].reset(p->kv_cap);
    }
}

bool distilled_context::mem_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    auto clear_one = [&](uint32_t s) -> bool {
        auto & sm = p->seqs[s];
        if (sm.pos_max < 0 || p0 > sm.pos_max) {
            return true;
        }
        const bool rm_all = (p0 <= 0 && (p1 < 0 || p1 > sm.pos_max));
        if (rm_all) {
            p->drain_queue();
            p->zero_recurrent_state(s);
            sm.reset(p->kv_cap);
            return true;
        }
        // O(1) async GPU-blit tail rollback via GDN + PLE snapshot ring (zero CPU stall!)
        if (p0 > 0 && (p1 < 0 || p1 > sm.pos_max) && p->snap_slots > 0 && p->state_buf) {
            const llama_pos target_pos = p0 - 1;
            int found_slot = -1;
            for (uint32_t k = 0; k < Q4M_GDN_SNAP_SLOTS; ++k) {
                if (sm.snap_pos[k] == target_pos) {
                    found_slot = (int) k;
                    break;
                }
            }
            if (found_slot >= 0) {
                if (!p->queue || p->has_error || !p->check_pending_rm_cb()) {
                    return false;
                }
                id<MTLCommandBuffer> rm_cb = nil;
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [p->queue commandBuffer];
                    if (!cb) {
                        p->has_error = true;
                        return false;
                    }
                    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
                    if (!blit) {
                        p->has_error = true;
                        return false;
                    }
                    const size_t ssm_layer_b  = (size_t) Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t);
                    const size_t conv_layer_b = (size_t) Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float);
                    for (uint32_t g = 0; g < Q4M_N_GDN_LAYERS; ++g) {
                        [blit copyFromBuffer:p->state_buf
                                sourceOffset:(NSUInteger) (p->snap_state_off(s, g) + (size_t) found_slot * ssm_layer_b)
                                    toBuffer:p->state_buf
                           destinationOffset:(NSUInteger) p->ssm_state_off(s, g)
                                        size:ssm_layer_b];
                        [blit copyFromBuffer:p->state_buf
                                sourceOffset:(NSUInteger) (p->conv_snap_off(s, g) + (size_t) found_slot * conv_layer_b)
                                    toBuffer:p->state_buf
                           destinationOffset:(NSUInteger) p->conv_state_off(s, g)
                                        size:conv_layer_b];
                    }
                    const size_t ple_b = (size_t) Q4M_PLE_CONV_HIST * Q4M_HC_DIM * sizeof(float);
                    [blit copyFromBuffer:p->state_buf
                            sourceOffset:(NSUInteger) (p->ple_snap_state_off(s) + (size_t) found_slot * ple_b)
                                toBuffer:p->state_buf
                       destinationOffset:(NSUInteger) p->ple_conv_state_off(s)
                                    size:ple_b];
                    [blit endEncoding];
                    [cb commit];
                    rm_cb = cb;
                }
                p->pending_rm_cb = rm_cb;
                for (uint32_t k = 0; k < Q4M_GDN_SNAP_SLOTS; ++k) {
                    if (sm.snap_pos[k] > target_pos) {
                        sm.snap_pos[k] = -1;
                    }
                    if (sm.h_last_pos[k] > target_pos) {
                        sm.h_last_pos[k] = -1;
                    }
                }
                if (sm.h_pending_pos > target_pos) {
                    sm.h_pending_pos = -1;
                }
                sm.snap_ring_next = ((uint32_t) found_slot + 1u) % Q4M_GDN_SNAP_SLOTS;
                for (uint32_t pos = (uint32_t) p0; pos <= (uint32_t) sm.pos_max && pos < p->kv_cap; ++pos) {
                    sm.tok_hist[pos] = -1;
                }
                sm.pos_max = target_pos;
                if (sm.mtp_kv_len > target_pos) {
                    sm.mtp_kv_len = target_pos;
                }
                return true;
            }
        }
        return false;
    };

    if (seq_id < 0) {
        bool ok = true;
        for (uint32_t s = 0; s < p->n_seq_max; ++s) {
            ok = clear_one(s) && ok;
        }
        return ok;
    }
    if ((uint32_t) seq_id >= p->n_seq_max) {
        return false;
    }
    return clear_one((uint32_t) seq_id);
}

void distilled_context::mem_seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    if (src < 0 || dst < 0 || (uint32_t) src >= p->n_seq_max || (uint32_t) dst >= p->n_seq_max || src == dst) {
        return;
    }
    p->drain_queue();
    const auto & src_sm = p->seqs[(uint32_t) src];
    if (p0 > 0 || src_sm.pos_max < 0) {
        // Recurrent GDN state cannot start at a non-zero offset; reset dst cleanly
        mem_seq_rm(dst, -1, -1);
        return;
    }
    const uint32_t n_pos   = std::min<uint32_t>((uint32_t) (src_sm.pos_max + 1), p->kv_cap);
    const uint32_t n_pools = n_pos / Q4M_IDX_KPOOL;
    if (p->state_buf) {
        uint8_t * sb       = (uint8_t *) [p->state_buf contents];
        const uint8_t * sp = sb + p->seq_base((uint32_t) src);
        uint8_t       * dp = sb + p->seq_base((uint32_t) dst);

        const size_t conv_b     = (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float);
        const size_t ssm_b      = (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t);
        const size_t ple_conv_b = (size_t) Q4M_PLE_CONV_HIST * Q4M_HC_DIM * sizeof(float);
        std::memcpy(dp + p->conv_off_in_seq,     sp + p->conv_off_in_seq,     conv_b);
        std::memcpy(dp + p->ssm_off_in_seq,      sp + p->ssm_off_in_seq,      ssm_b);
        std::memcpy(dp + p->ple_conv_off_in_seq, sp + p->ple_conv_off_in_seq, ple_conv_b);
        if (p->snap_slots > 0u) {
            std::memcpy(dp + p->conv_snap_off_in_seq, sp + p->conv_snap_off_in_seq, (size_t) p->snap_slots * conv_b);
            std::memcpy(dp + p->snap_off_in_seq,      sp + p->snap_off_in_seq,      (size_t) p->snap_slots * ssm_b);
            std::memcpy(dp + p->ple_snap_off_in_seq,  sp + p->ple_snap_off_in_seq,  (size_t) p->snap_slots * ple_conv_b);
        }
        if (p->mtp_enabled) {
            std::memcpy(dp + p->h_pending_off_in_seq, sp + p->h_pending_off_in_seq, Q4M_HC_DIM * sizeof(float));
            std::memcpy(dp + p->h_last_off_in_seq,    sp + p->h_last_off_in_seq,    Q4M_GDN_SNAP_SLOTS * Q4M_HC_DIM * sizeof(float));
        }
        if (n_pos > 0u) {
            const size_t kv_row_b   = (size_t) n_pos   * p->kv_stride;
            const size_t kv_cap_b   = (size_t) p->kv_cap * p->kv_stride;
            const size_t raw_row_b  = (size_t) n_pos   * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
            const size_t raw_cap_b  = (size_t) p->kv_cap * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
            const size_t pool_row_b = (size_t) n_pools * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
            const size_t pool_cap_b = (size_t) (p->kv_cap / Q4M_IDX_KPOOL) * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
            for (uint32_t a = 0; a < p->n_attn_total; ++a) {
                for (uint32_t h = 0; h < Q4M_ATTN_N_HEAD_KV; ++h) {
                    const size_t off = ((size_t) a * Q4M_ATTN_N_HEAD_KV + h) * kv_cap_b;
                    std::memcpy(dp + p->k_off_in_seq + off, sp + p->k_off_in_seq + off, kv_row_b);
                    std::memcpy(dp + p->v_off_in_seq + off, sp + p->v_off_in_seq + off, kv_row_b);
                }
                std::memcpy(dp + p->idx_raw_off_in_seq  + (size_t) a * raw_cap_b,
                            sp + p->idx_raw_off_in_seq  + (size_t) a * raw_cap_b,  raw_row_b);
                if (pool_row_b > 0u) {
                    std::memcpy(dp + p->idx_pool_off_in_seq + (size_t) a * pool_cap_b,
                                sp + p->idx_pool_off_in_seq + (size_t) a * pool_cap_b, pool_row_b);
                }
            }
        }
    }
    p->seqs[(uint32_t) dst] = src_sm;
    const llama_pos src_max = src_sm.pos_max;
    if (p1 >= 0 && p1 <= src_max) {
        if (!mem_seq_rm(dst, p1, -1)) {
            mem_seq_rm(dst, -1, -1);
        }
    }
}

void distilled_context::mem_seq_keep(llama_seq_id seq_id) {
    for (uint32_t s = 0; s < p->n_seq_max; ++s) {
        if ((llama_seq_id) s != seq_id) {
            mem_seq_rm((llama_seq_id) s, -1, -1);
        }
    }
}

llama_pos distilled_context::mem_seq_pos_min(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= p->n_seq_max) return -1;
    return p->seqs[(uint32_t) seq_id].pos_min;
}

llama_pos distilled_context::mem_seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= p->n_seq_max) return -1;
    return p->seqs[(uint32_t) seq_id].pos_max;
}

namespace {
struct q4m_seq_state_hdr {
    uint32_t  magic;
    uint32_t  flags; // bit 0: has_mtp
    uint32_t  n_pos;
    uint32_t  kv_stride;
    llama_pos pos_min;
    llama_pos pos_max;
    llama_pos mtp_kv_len;
    llama_pos h_pending_pos;
    uint32_t  h_last_count;
    llama_pos h_last_pos[Q4M_GDN_SNAP_SLOTS];
};
constexpr uint32_t Q4M_SEQ_STATE_MAGIC = 0x51344D34u; // "Q4M4" compact live-prefix state
} // namespace

static size_t q4m_compact_state_bytes(uint32_t n_attn_total, bool has_mtp, uint32_t n_pos, size_t kv_stride) {
    const uint32_t n_pools   = n_pos / Q4M_IDX_KPOOL;
    const size_t conv_b      = (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float);
    const size_t ssm_b       = (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t);
    const size_t ple_conv_b  = (size_t) Q4M_PLE_CONV_HIST * Q4M_HC_DIM * sizeof(float);
    const size_t h_mtp_b     = has_mtp ? ((1u + Q4M_GDN_SNAP_SLOTS) * Q4M_HC_DIM * sizeof(float)) : 0u;
    const size_t kv_live_b   = 2u * (size_t) n_attn_total * Q4M_ATTN_N_HEAD_KV * n_pos * kv_stride;
    const size_t idx_raw_b   = (size_t) n_attn_total * n_pos   * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
    const size_t idx_pool_b  = (size_t) n_attn_total * n_pools * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
    return sizeof(q4m_seq_state_hdr) + (size_t) n_pos * sizeof(llama_token)
         + conv_b + ssm_b + ple_conv_b + h_mtp_b + kv_live_b + idx_raw_b + idx_pool_b;
}

size_t distilled_context::state_seq_get_size(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= p->n_seq_max || !p->state_buf) return 0;
    const auto & sm = p->seqs[(uint32_t) seq_id];
    const uint32_t n_pos = (sm.pos_max >= 0) ? std::min<uint32_t>((uint32_t) (sm.pos_max + 1), p->kv_cap) : 0u;
    return q4m_compact_state_bytes(p->n_attn_total, p->mtp_enabled, n_pos, p->kv_stride);
}

size_t distilled_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size) const {
    const size_t need = state_seq_get_size(seq_id);
    if (need == 0 || !dst || size < need) return 0;
    if (!p->drain_queue()) return 0;
    const uint32_t sid = (uint32_t) seq_id;
    const auto & sm = p->seqs[sid];
    const uint32_t n_pos   = (sm.pos_max >= 0) ? std::min<uint32_t>((uint32_t) (sm.pos_max + 1), p->kv_cap) : 0u;
    const uint32_t n_pools = n_pos / Q4M_IDX_KPOOL;

    q4m_seq_state_hdr hdr = {};
    hdr.magic          = Q4M_SEQ_STATE_MAGIC;
    hdr.flags          = p->mtp_enabled ? 1u : 0u;
    hdr.n_pos          = n_pos;
    hdr.kv_stride      = (uint32_t) p->kv_stride;
    hdr.pos_min        = sm.pos_min;
    hdr.pos_max        = sm.pos_max;
    hdr.mtp_kv_len     = sm.mtp_kv_len;
    hdr.h_pending_pos  = sm.h_pending_pos;
    hdr.h_last_count   = sm.h_last_count;
    for (uint32_t k = 0; k < Q4M_GDN_SNAP_SLOTS; ++k) {
        hdr.h_last_pos[k] = sm.h_last_pos[k];
    }

    uint8_t * cur = dst;
    auto put = [&](const void * src_p, size_t nb) {
        if (nb > 0) {
            std::memcpy(cur, src_p, nb);
            cur += nb;
        }
    };

    put(&hdr, sizeof(hdr));
    put(sm.tok_hist.data(), (size_t) n_pos * sizeof(llama_token));

    const uint8_t * sb = (const uint8_t *) [p->state_buf contents] + p->seq_base(sid);
    put(sb + p->conv_off_in_seq,     (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float));
    put(sb + p->ssm_off_in_seq,      (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t));
    put(sb + p->ple_conv_off_in_seq, (size_t) Q4M_PLE_CONV_HIST * Q4M_HC_DIM * sizeof(float));
    if (p->mtp_enabled) {
        put(sb + p->h_pending_off_in_seq, Q4M_HC_DIM * sizeof(float));
        put(sb + p->h_last_off_in_seq,    Q4M_GDN_SNAP_SLOTS * Q4M_HC_DIM * sizeof(float));
    }

    if (n_pos > 0) {
        const size_t kv_row_b   = (size_t) n_pos   * p->kv_stride;
        const size_t kv_cap_b   = (size_t) p->kv_cap * p->kv_stride;
        const size_t raw_row_b  = (size_t) n_pos   * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
        const size_t raw_cap_b  = (size_t) p->kv_cap * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
        const size_t pool_row_b = (size_t) n_pools * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
        const size_t pool_cap_b = (size_t) (p->kv_cap / Q4M_IDX_KPOOL) * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);

        const uint8_t * k_base = sb + p->k_off_in_seq;
        const uint8_t * v_base = sb + p->v_off_in_seq;
        for (uint32_t a = 0; a < p->n_attn_total; ++a) {
            for (uint32_t h = 0; h < Q4M_ATTN_N_HEAD_KV; ++h) {
                const size_t off = ((size_t) a * Q4M_ATTN_N_HEAD_KV + h) * kv_cap_b;
                put(k_base + off, kv_row_b);
                put(v_base + off, kv_row_b);
            }
        }
        const uint8_t * raw_base  = sb + p->idx_raw_off_in_seq;
        const uint8_t * pool_base = sb + p->idx_pool_off_in_seq;
        for (uint32_t a = 0; a < p->n_attn_total; ++a) {
            put(raw_base  + (size_t) a * raw_cap_b,  raw_row_b);
            put(pool_base + (size_t) a * pool_cap_b, pool_row_b);
        }
    }
    return need;
}

size_t distilled_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size) {
    if (seq_id < 0 || (uint32_t) seq_id >= p->n_seq_max || !p->state_buf || !src || size < sizeof(q4m_seq_state_hdr)) {
        return 0;
    }
    q4m_seq_state_hdr hdr = {};
    std::memcpy(&hdr, src, sizeof(hdr));
    const uint32_t expected_flags = p->mtp_enabled ? 1u : 0u;
    if (hdr.magic != Q4M_SEQ_STATE_MAGIC || hdr.flags != expected_flags ||
        hdr.n_pos > p->kv_cap || hdr.kv_stride != p->kv_stride ||
        hdr.h_last_count > Q4M_GDN_SNAP_SLOTS) {
        return 0;
    }
    if (hdr.n_pos == 0u) {
        if (hdr.pos_min != -1 || hdr.pos_max != -1 || hdr.mtp_kv_len != 0 ||
            hdr.h_pending_pos != -1 || hdr.h_last_count != 0u) {
            return 0;
        }
    } else {
        if (hdr.pos_min < 0 || hdr.pos_max < hdr.pos_min ||
            (uint64_t) hdr.pos_max >= (uint64_t) p->kv_cap ||
            hdr.n_pos != (uint32_t) (hdr.pos_max + 1) ||
            hdr.mtp_kv_len < 0 || hdr.mtp_kv_len > (llama_pos) hdr.n_pos ||
            hdr.h_pending_pos < -1 || hdr.h_pending_pos > hdr.pos_max) {
            return 0;
        }
        for (uint32_t k = 0; k < hdr.h_last_count; ++k) {
            if (hdr.h_last_pos[k] < -1 || hdr.h_last_pos[k] > hdr.pos_max) {
                return 0;
            }
        }
    }
    const size_t need = q4m_compact_state_bytes(p->n_attn_total, p->mtp_enabled, hdr.n_pos, p->kv_stride);
    if (size < need) return 0;

    if (!p->drain_queue()) return 0;
    const uint32_t sid = (uint32_t) seq_id;
    auto & sm = p->seqs[sid];
    sm.reset(p->kv_cap);
    sm.pos_min       = hdr.pos_min;
    sm.pos_max       = hdr.pos_max;
    sm.mtp_kv_len    = hdr.mtp_kv_len;
    sm.h_pending_pos = hdr.h_pending_pos;
    sm.h_last_count  = hdr.h_last_count;
    for (uint32_t k = 0; k < Q4M_GDN_SNAP_SLOTS; ++k) {
        sm.h_last_pos[k] = (k < hdr.h_last_count) ? hdr.h_last_pos[k] : -1;
    }

    const uint8_t * cur = src + sizeof(hdr);
    auto get = [&](void * dst_p, size_t nb) {
        if (nb > 0) {
            std::memcpy(dst_p, cur, nb);
            cur += nb;
        }
    };

    const uint32_t n_pos   = hdr.n_pos;
    const uint32_t n_pools = n_pos / Q4M_IDX_KPOOL;
    get(sm.tok_hist.data(), (size_t) n_pos * sizeof(llama_token));

    uint8_t * sb = (uint8_t *) [p->state_buf contents] + p->seq_base(sid);
    get(sb + p->conv_off_in_seq,     (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_CONV_HIST * Q4M_GDN_CONV_CH * sizeof(float));
    get(sb + p->ssm_off_in_seq,      (size_t) Q4M_N_GDN_LAYERS * Q4M_GDN_V_HEADS * Q4M_GDN_HEAD_DIM * Q4M_GDN_HEAD_DIM * sizeof(uint16_t));
    get(sb + p->ple_conv_off_in_seq, (size_t) Q4M_PLE_CONV_HIST * Q4M_HC_DIM * sizeof(float));
    if (p->mtp_enabled) {
        get(sb + p->h_pending_off_in_seq, Q4M_HC_DIM * sizeof(float));
        get(sb + p->h_last_off_in_seq,    Q4M_GDN_SNAP_SLOTS * Q4M_HC_DIM * sizeof(float));
    }

    if (n_pos > 0) {
        const size_t kv_row_b   = (size_t) n_pos   * p->kv_stride;
        const size_t kv_cap_b   = (size_t) p->kv_cap * p->kv_stride;
        const size_t raw_row_b  = (size_t) n_pos   * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
        const size_t raw_cap_b  = (size_t) p->kv_cap * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
        const size_t pool_row_b = (size_t) n_pools * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);
        const size_t pool_cap_b = (size_t) (p->kv_cap / Q4M_IDX_KPOOL) * Q4M_IDX_HEAD_DIM * sizeof(uint16_t);

        uint8_t * k_base = sb + p->k_off_in_seq;
        uint8_t * v_base = sb + p->v_off_in_seq;
        for (uint32_t a = 0; a < p->n_attn_total; ++a) {
            for (uint32_t h = 0; h < Q4M_ATTN_N_HEAD_KV; ++h) {
                const size_t off = ((size_t) a * Q4M_ATTN_N_HEAD_KV + h) * kv_cap_b;
                get(k_base + off, kv_row_b);
                get(v_base + off, kv_row_b);
            }
        }
        uint8_t * raw_base  = sb + p->idx_raw_off_in_seq;
        uint8_t * pool_base = sb + p->idx_pool_off_in_seq;
        for (uint32_t a = 0; a < p->n_attn_total; ++a) {
            get(raw_base  + (size_t) a * raw_cap_b,  raw_row_b);
            get(pool_base + (size_t) a * pool_cap_b, pool_row_b);
        }
    }
    return need;
}

} // namespace q4_metal
