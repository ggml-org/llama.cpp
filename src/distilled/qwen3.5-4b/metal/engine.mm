#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "engine.h"
#include "qwen35_metal_shaders.inc"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

namespace q35_metal {

bool probe_metal_device() {
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            // Require Apple9+ and MTLGPUFamilyMetal4 (5002) for Metal 4 tensor ops
            return dev != nil &&
                   [dev supportsFamily:MTLGPUFamilyApple9] &&
                   [dev supportsFamily:(MTLGPUFamily) 5002];
        }
    }
    return false;
}

namespace {

enum prof_stage : uint32_t {
    PROF_EMBD = 0,
    PROF_GDN_PROJ,
    PROF_GDN_CORE,
    PROF_GDN_OUT,
    PROF_ATTN_PROJ,
    PROF_ATTN_PREP,
    PROF_ATTN_FA,
    PROF_ATTN_OUT,
    PROF_FFN_GU,
    PROF_FFN_DOWN,
    PROF_LM_HEAD,
    PROF_COUNT,
};

static const char * k_prof_names[PROF_COUNT] = {
    "tok_embd",
    "gdn_proj",
    "gdn_core",
    "gdn_out",
    "attn_proj",
    "attn_prep",
    "attn_fa",
    "attn_out",
    "ffn_gate_up",
    "ffn_down",
    "lm_head",
};

struct seq_meta {
    llama_pos pos_min = -1;
    llama_pos pos_max = -1;
};

struct q35m_seq_state_hdr {
    uint32_t magic;
    uint32_t version;
    uint32_t kv_is_f16;
    uint32_t kv_len;
    seq_meta meta;
};
constexpr uint32_t Q35M_SEQ_STATE_MAGIC   = 0x5133354Du; // "Q35M"
constexpr uint32_t Q35M_SEQ_STATE_VERSION = 2u;

} // namespace

struct distilled_context::impl {
    distilled_model * model = nullptr;
    id<MTLDevice>       device = nil;
    id<MTLCommandQueue> queue  = nil;
    id<MTLLibrary>      lib    = nil;
    id                  rset   = nil;
    bool                has_error = false;

    // Pipelines
    id<MTLComputePipelineState> p_embd_q6k         = nil;
    id<MTLComputePipelineState> p_rmsnorm_f32      = nil;
    id<MTLComputePipelineState> p_rmsnorm_f16      = nil;

    // Decode GEMV pipelines
    id<MTLComputePipelineState> p_gemv_q4_0             = nil;
    id<MTLComputePipelineState> p_gemv_q4_1             = nil;
    id<MTLComputePipelineState> p_gemv_q8_0             = nil;
    id<MTLComputePipelineState> p_ffn_gu_swiglu_q4_0    = nil;
    id<MTLComputePipelineState> p_lm_head_q6k           = nil;

    // Prefill GEMM pipelines
    id<MTLComputePipelineState> p_gemm_q4_0               = nil;
    id<MTLComputePipelineState> p_gemm_q8_0               = nil;
    id<MTLComputePipelineState> p_gemm_q4_1               = nil;
    id<MTLComputePipelineState> p_gemm_ffn_gu_swiglu_q4_0 = nil;

    // GDN pipelines
    id<MTLComputePipelineState> p_gdn_decode_fused       = nil;
    id<MTLComputePipelineState> p_gdn_prefill_conv_l2    = nil;
    id<MTLComputePipelineState> p_gdn_conv_save          = nil;
    id<MTLComputePipelineState> p_gdn_prefill_wy_prep    = nil;
    id<MTLComputePipelineState> p_gdn_prefill_wy_rec     = nil;
    id<MTLComputePipelineState> p_gdn_prefill_rec_norm   = nil;
    id<MTLComputePipelineState> p_gdn_prefill_gated_norm = nil;

    // Full-Attn pipelines
    id<MTLComputePipelineState> p_attn_prep_rope_kv        = nil;
    id<MTLComputePipelineState> p_attn_kv_dequant_q8_f16   = nil;
    id<MTLComputePipelineState> p_attn_fa_decode_split     = nil;
    id<MTLComputePipelineState> p_attn_fa_decode_reduce    = nil;
    id<MTLComputePipelineState> p_attn_fa_prefill_gated    = nil;
    id<MTLComputePipelineState> p_attn_fa_prefill_gated_q8 = nil;

    // State buffer (per-seq conv_state, ssm_state, k_cache, v_cache)
    id<MTLBuffer> state_buf = nil;
    size_t        state_bytes = 0;
    uint32_t      n_seq_max = 1;
    uint32_t      kv_cap    = 0;
    bool          kv_is_f16 = true;
    size_t        kv_head_stride = Q35M_KV_F16_STRIDE;
    size_t        seq_stride_bytes = 0;
    size_t        conv_off_in_seq  = 0;
    size_t        ssm_off_in_seq   = 0;
    size_t        k_off_in_seq     = 0;
    size_t        v_off_in_seq     = 0;

    // Scratch buffers (compute arena)
    id<MTLBuffer> buf_h          = nil; // [ubatch, 2560] F32
    id<MTLBuffer> buf_norm       = nil; // [ubatch, 2560] F32
    id<MTLBuffer> buf_qkvz       = nil; // [ubatch, 12288] F32 (aliased with attn qkvg & ffn_mid)
    id<MTLBuffer> buf_ab         = nil; // [ubatch, 64] F32
    id<MTLBuffer> buf_gdn_conv   = nil; // [ubatch, 8192] F32 (aliased with GDN gated-norm F16 and attn Q_rope F16 + gate F32)
    id<MTLBuffer> buf_gdn_out    = nil; // [ubatch, 4096] F32 (aliased with attn_gated)
    id<MTLBuffer> buf_gdn_wy     = nil; // Chunked WY / KV F16 dequant scratch (34 MiB)
    id<MTLBuffer> buf_fa_partial = nil; // split-K partial buffer
    id<MTLBuffer> buf_tokens     = nil; // [ubatch] int32
    id<MTLBuffer> buf_pos        = nil; // [ubatch] int32
    id<MTLBuffer> buf_out_ids    = nil; // [ubatch] int32
    id<MTLBuffer> buf_logits     = nil; // [logits_cap, 248320] F32
    uint32_t      logits_cap     = 0;
    size_t        compute_bytes  = 0;

    std::vector<seq_meta> seqs;
    float rope_freq_base = Q35M_ROPE_FREQ_BASE;

    // Profiling and GPU capture
    int      profile_mode    = 0;
    int      capture_compute = 0;
    bool     capture_started = false;
    id<MTLCaptureScope> capture_scope = nil;
    double   prof_dec_ms[PROF_COUNT] = {};
    double   prof_pre_ms[PROF_COUNT] = {};
    uint64_t prof_dec_steps = 0;
    uint64_t prof_pre_steps = 0;

    ~impl() {
        if (profile_mode > 0 && (prof_dec_steps > 0 || prof_pre_steps > 0)) {
            print_profile();
        }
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
    }

    void print_profile() const {
        if (prof_pre_steps > 0) {
            double tot = 0.0;
            for (uint32_t i = 0; i < PROF_COUNT; ++i) tot += prof_pre_ms[i];
            std::fprintf(stderr, "\n=== qwen35-metal PREFILL profile (%llu steps, total %.2f ms) ===\n",
                    (unsigned long long) prof_pre_steps, tot);
            for (uint32_t i = 0; i < PROF_COUNT; ++i) {
                if (prof_pre_ms[i] > 0.0) {
                    std::fprintf(stderr, "  %-14s : %8.2f ms (%5.1f%%)\n",
                            k_prof_names[i], prof_pre_ms[i], tot > 0 ? 100.0 * prof_pre_ms[i] / tot : 0.0);
                }
            }
        }
        if (prof_dec_steps > 0) {
            double tot = 0.0;
            for (uint32_t i = 0; i < PROF_COUNT; ++i) tot += prof_dec_ms[i];
            std::fprintf(stderr, "\n=== qwen35-metal DECODE profile (%llu tokens, %.2f ms/tok) ===\n",
                    (unsigned long long) prof_dec_steps, tot / (double) prof_dec_steps);
            for (uint32_t i = 0; i < PROF_COUNT; ++i) {
                if (prof_dec_ms[i] > 0.0) {
                    std::fprintf(stderr, "  %-14s : %8.3f ms/tok (%5.1f%%)\n",
                            k_prof_names[i], prof_dec_ms[i] / (double) prof_dec_steps,
                            tot > 0 ? 100.0 * prof_dec_ms[i] / tot : 0.0);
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
        std::fprintf(stderr, "qwen35-metal: capturing compute in %s\n", [path UTF8String]);
        capture_scope = [[MTLCaptureManager sharedCaptureManager] newCaptureScopeWithDevice:device];
        MTLCaptureDescriptor * desc = [[MTLCaptureDescriptor alloc] init];
        desc.captureObject = capture_scope;
        desc.destination   = MTLCaptureDestinationGPUTraceDocument;
        desc.outputURL     = [NSURL fileURLWithPath:path];
        NSError * err = nil;
        if (![[MTLCaptureManager sharedCaptureManager] startCaptureWithDescriptor:desc error:&err]) {
            std::fprintf(stderr, "qwen35-metal: unable to start capture '%s' (set METAL_CAPTURE_ENABLED=1)\n",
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
        NSString * ns_src = [NSString stringWithUTF8String:k_q35m_embedded_shaders];
        lib = [device newLibraryWithSource:ns_src options:opts error:&ns_err];
        if (!lib) {
            err = std::string("Metal shader compilation failed: ") +
                  (ns_err ? [[ns_err localizedDescription] UTF8String] : "unknown error");
            return false;
        }

        auto mk = [&](const char * name, __strong id<MTLComputePipelineState> & out_p, NSUInteger required_tg) -> bool {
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
            if (out_p.threadExecutionWidth != 32u || out_p.maxTotalThreadsPerThreadgroup < required_tg) {
                err = std::string("unsupported pipeline limits for ") + name;
                out_p = nil;
                return false;
            }
            return true;
        };

        return mk("kernel_tok_embd_q6k",             p_embd_q6k,               256u)
            && mk("kernel_rmsnorm_f32",              p_rmsnorm_f32,            256u)
            && mk("kernel_rmsnorm_f16",              p_rmsnorm_f16,            256u)
            && mk("kernel_gemv_q4_0",                p_gemv_q4_0,               64u)
            && mk("kernel_gemv_q4_1",                p_gemv_q4_1,               64u)
            && mk("kernel_gemv_q8_0",                p_gemv_q8_0,               64u)
            && mk("kernel_ffn_gu_swiglu_q4_0",       p_ffn_gu_swiglu_q4_0,     128u)
            && mk("kernel_lm_head_q6k",              p_lm_head_q6k,             64u)
            && mk("kernel_gemm_q4_0",                p_gemm_q4_0,              128u)
            && mk("kernel_gemm_q4_1",                p_gemm_q4_1,              128u)
            && mk("kernel_gemm_q8_0",                p_gemm_q8_0,              128u)
            && mk("kernel_gemm_ffn_gu_swiglu_q4_0",  p_gemm_ffn_gu_swiglu_q4_0, 128u)
            && mk("kernel_gdn_decode_fused",         p_gdn_decode_fused,       128u)
            && mk("kernel_gdn_prefill_conv_l2",      p_gdn_prefill_conv_l2,    128u)
            && mk("kernel_gdn_conv_state_save",      p_gdn_conv_save,          128u)
            && mk("kernel_gdn_prefill_wy_prep",      p_gdn_prefill_wy_prep,    128u)
            && mk("kernel_gdn_prefill_wy_rec",       p_gdn_prefill_wy_rec,     128u)
            && mk("kernel_gdn_prefill_rec_norm",     p_gdn_prefill_rec_norm,   128u)
            && mk("kernel_gdn_prefill_gated_norm",   p_gdn_prefill_gated_norm, 128u)
            && mk(kv_is_f16 ? "kernel_attn_prep_rope_kv_f16"     : "kernel_attn_prep_rope_kv_q8",     p_attn_prep_rope_kv,     128u)
            && (kv_is_f16 || mk("kernel_attn_kv_dequant_q8_f16", p_attn_kv_dequant_q8_f16, 128u))
            && mk(kv_is_f16 ? "kernel_attn_fa_decode_split_f16"  : "kernel_attn_fa_decode_split_q8",  p_attn_fa_decode_split,  128u)
            && mk("kernel_attn_fa_decode_reduce",                p_attn_fa_decode_reduce, 128u)
            && mk(kv_is_f16 ? "kernel_attn_fa_prefill_gated_f16" : "kernel_attn_fa_prefill_gated_deq", p_attn_fa_prefill_gated, 128u)
            && (kv_is_f16 || mk("kernel_attn_fa_prefill_gated_q8", p_attn_fa_prefill_gated_q8, 128u));
    }

    bool init_residency_set(std::string & err) {
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor * desc = [[MTLResidencySetDescriptor alloc] init];
            desc.label = @"qwen35_metal";
            desc.initialCapacity = 16;
            NSError * rerr = nil;
            id<MTLResidencySet> rs = [device newResidencySetWithDescriptor:desc error:&rerr];
            if (!rs) {
                err = std::string("failed to create Metal residency set: ") +
                      (rerr ? [[rerr localizedDescription] UTF8String] : "unknown");
                return false;
            }
            id<MTLBuffer> bufs[] = {
                model->weights.embd_buf,
                model->weights.layers_buf,
                state_buf,
                buf_h,
                buf_norm,
                buf_qkvz,
                buf_ab,
                buf_gdn_conv,
                buf_gdn_out,
                buf_gdn_wy,
                buf_fa_partial,
                buf_tokens,
                buf_pos,
                buf_out_ids,
                buf_logits,
            };
            for (id<MTLBuffer> b : bufs) {
                if (b) {
                    [rs addAllocation:b];
                }
            }
            [rs commit];
            [rs requestResidency];
            [queue addResidencySet:rs];
            rset = rs;
        }
        return true;
    }

    bool ensure_logits_buf(uint32_t n_out) {
        if (n_out <= logits_cap && buf_logits) {
            return true;
        }
        const size_t old_nb = buf_logits ? (size_t) logits_cap * Q35M_N_VOCAB * sizeof(float) : 0u;
        const uint32_t new_cap = std::max(4u, n_out);
        const size_t new_nb = (size_t) new_cap * Q35M_N_VOCAB * sizeof(float);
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

    void zero_seq_recurrent(uint32_t s) {
        if (!state_buf) {
            return;
        }
        uint8_t * sb = (uint8_t *) [state_buf contents] + seq_base(s);
        std::memset(sb + conv_off_in_seq, 0, q35m_conv_state_bytes());
        std::memset(sb + ssm_off_in_seq,  0, q35m_ssm_state_bytes());
    }

    size_t compact_seq_state_bytes(uint32_t kv_len) const {
        const size_t kv_live = (size_t) 2u * Q35M_N_ATTN_LAYERS * Q35M_ATTN_N_HEAD_KV
                             * (size_t) kv_len * kv_head_stride;
        return sizeof(q35m_seq_state_hdr) + q35m_conv_state_bytes() + q35m_ssm_state_bytes() + kv_live;
    }

    size_t seq_base(uint32_t s) const {
        return (size_t) s * seq_stride_bytes;
    }

    uint64_t conv_state_off(uint32_t s, uint32_t gdn_ord) const {
        return (uint64_t) (seq_base(s) + conv_off_in_seq +
                (size_t) gdn_ord * Q35M_GDN_CONV_HIST * Q35M_GDN_CONV_CH * sizeof(float));
    }

    uint64_t ssm_state_off(uint32_t s, uint32_t gdn_ord) const {
        return (uint64_t) (seq_base(s) + ssm_off_in_seq +
                (size_t) gdn_ord * Q35M_GDN_V_HEADS * Q35M_GDN_HEAD_DIM * Q35M_GDN_HEAD_DIM * sizeof(uint16_t));
    }

    uint64_t k_cache_off(uint32_t s, uint32_t attn_ord) const {
        return (uint64_t) (seq_base(s) + k_off_in_seq +
                (size_t) attn_ord * Q35M_ATTN_N_HEAD_KV * kv_cap * kv_head_stride);
    }

    uint64_t v_cache_off(uint32_t s, uint32_t attn_ord) const {
        return (uint64_t) (seq_base(s) + v_off_in_seq +
                (size_t) attn_ord * Q35M_ATTN_N_HEAD_KV * kv_cap * kv_head_stride);
    }

    void dispatch_rmsnorm(
            id<MTLComputeCommandEncoder> e,
            id<MTLComputePipelineState> pipe,
            uint32_t T, uint32_t w_off,
            id<MTLBuffer> src, id<MTLBuffer> dst) {
        q35m_kargs_rmsnorm rn { T, Q35M_N_EMBD, Q35M_RMS_EPS, w_off };
        [e setComputePipelineState:pipe];
        [e setBytes:&rn length:sizeof(rn) atIndex:0];
        [e setBuffer:model->weights.layers_buf offset:0 atIndex:1];
        [e setBuffer:src offset:0 atIndex:2];
        [e setBuffer:dst offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(T, 1, 1)
          threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    void dispatch_gemv(
            id<MTLComputeCommandEncoder> e,
            id<MTLComputePipelineState> pipe,
            uint32_t K, uint32_t N, uint32_t T, uint32_t w_off,
            id<MTLBuffer> src, id<MTLBuffer> dst,
            uint32_t flags, uint32_t tg_threads = 64u) {
        q35m_kargs_gemv a { K, N, T, w_off, N, flags };
        [e setComputePipelineState:pipe];
        [e setBytes:&a length:sizeof(a) atIndex:0];
        [e setBuffer:model->weights.layers_buf offset:0 atIndex:1];
        [e setBuffer:src offset:0 atIndex:2];
        [e setBuffer:dst offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake(N / 8u, T, 1)
          threadsPerThreadgroup:MTLSizeMake(tg_threads, 1, 1)];
    }

    void dispatch_gemm(
            id<MTLComputeCommandEncoder> e,
            id<MTLComputePipelineState> pipe,
            uint32_t M, uint32_t N, uint32_t K, uint32_t w_off,
            id<MTLBuffer> src, id<MTLBuffer> dst,
            uint32_t flags, uint32_t tile_m = 64u) {
        q35m_kargs_gemm g { M, N, K, w_off, M, flags };
        [e setComputePipelineState:pipe];
        [e setBytes:&g length:sizeof(g) atIndex:0];
        [e setBuffer:model->weights.layers_buf offset:0 atIndex:1];
        [e setBuffer:src offset:0 atIndex:2];
        [e setBuffer:dst offset:0 atIndex:3];
        [e dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + tile_m - 1u) / tile_m, 1)
          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    // Helper: run a lambda either inside the active single encoder (fast path)
    // or in its own timed command buffer when LLAMA_DISTILLED_PROFILE=1.
    template <typename Fn>
    bool run_stage(
            id<MTLComputeCommandEncoder> enc,
            prof_stage stage,
            bool is_decode,
            Fn && fn) {
        if (profile_mode == 0) {
            fn(enc);
            [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
            return true;
        }
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            if (!cb) {
                std::fprintf(stderr, "qwen35-metal: commandBuffer returned nil\n");
                has_error = true;
                return false;
            }
            id<MTLComputeCommandEncoder> te = [cb computeCommandEncoder];
            if (!te) {
                std::fprintf(stderr, "qwen35-metal: computeCommandEncoder returned nil\n");
                has_error = true;
                return false;
            }
            fn(te);
            [te endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError * cberr = [cb error];
                std::fprintf(stderr, "qwen35-metal: stage %s command buffer failed: %s\n",
                        k_prof_names[stage],
                        cberr ? [[cberr localizedDescription] UTF8String] : "unknown");
                has_error = true;
                return false;
            }
            double ms = ([cb GPUEndTime] - [cb GPUStartTime]) * 1000.0;
            if (ms > 0.0) {
                if (is_decode) {
                    prof_dec_ms[stage] += ms;
                } else {
                    prof_pre_ms[stage] += ms;
                }
            }
            return true;
        }
    }

    bool encode_ubatch(
            uint32_t seq_id,
            uint32_t T,
            uint32_t q_pos_base,
            uint32_t kv_len,
            uint32_t n_out) {
        capture_begin();
        const bool is_decode = (T <= 4u);
        id<MTLBuffer> w_embd   = model->weights.embd_buf;
        id<MTLBuffer> w_layers = model->weights.layers_buf;

        id<MTLCommandBuffer> cb = nil;
        id<MTLComputeCommandEncoder> enc = nil;
        if (profile_mode == 0) {
            cb = [queue commandBuffer];
            if (!cb) {
                std::fprintf(stderr, "qwen35-metal: commandBuffer returned nil\n");
                capture_end();
                has_error = true;
                return false;
            }
            enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!enc) {
                std::fprintf(stderr, "qwen35-metal: computeCommandEncoder returned nil\n");
                capture_end();
                has_error = true;
                return false;
            }
        }

        auto barrier = [&](id<MTLComputeCommandEncoder> e) {
            if (profile_mode == 0) {
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
            }
        };

        // 1. Token embedding lookup -> buf_h [T, 2560]
        if (!run_stage(enc, PROF_EMBD, is_decode, [&](id<MTLComputeCommandEncoder> e) {
            q35m_kargs_embd args { T, Q35M_N_EMBD };
            [e setComputePipelineState:p_embd_q6k];
            [e setBytes:&args length:sizeof(args) atIndex:0];
            [e setBuffer:w_embd     offset:0 atIndex:1];
            [e setBuffer:buf_tokens offset:0 atIndex:2];
            [e setBuffer:buf_h      offset:0 atIndex:3];
            [e dispatchThreadgroups:MTLSizeMake(Q35M_N_EMBD / 256u, T, 1)
              threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        })) {
            capture_end();
            return false;
        }

        // 2. 32 transformer layers
        for (uint32_t il = 0; il < Q35M_N_LAYER; ++il) {
            const auto & lw = model->weights.layers[il];

            if (lw.is_gdn) {
                const uint32_t g_ord = q35m_gdn_ord(il);

                // 2a. GDN Projections: RMSNorm + QKVZ (12288) + AlphaBeta (64)
                if (!run_stage(enc, PROF_GDN_PROJ, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                    dispatch_rmsnorm(e, is_decode ? p_rmsnorm_f32 : p_rmsnorm_f16, T, lw.attn_norm.off, buf_h, buf_norm);
                    barrier(e);
                    if (is_decode) {
                        dispatch_gemv(e, p_gemv_q4_0, Q35M_N_EMBD, Q35M_GDN_QKVZ_DIM, T, lw.wqkvz.off, buf_norm, buf_qkvz, 0u);
                        dispatch_gemv(e, p_gemv_q8_0, Q35M_N_EMBD, Q35M_GDN_AB_DIM,   T, lw.wab.off,   buf_norm, buf_ab,   0u);
                    } else {
                        dispatch_gemm(e, p_gemm_q4_0, Q35M_GDN_QKVZ_DIM, T, Q35M_N_EMBD, lw.wqkvz.off, buf_norm, buf_qkvz, 0u);
                        dispatch_gemm(e, p_gemm_q8_0, Q35M_GDN_AB_DIM,   T, Q35M_N_EMBD, lw.wab.off,   buf_norm, buf_ab,   0u);
                    }
                })) {
                    capture_end();
                    return false;
                }

                // 2b. GDN Core (Conv1d + SiLU + L2Norm + Gates + Recurrence + Gated RMSNorm)
                if (!run_stage(enc, PROF_GDN_CORE, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                    q35m_kargs_gdn ga {
                        conv_state_off(seq_id, g_ord),
                        ssm_state_off(seq_id, g_ord),
                        T,
                        lw.ssm_conv1d.off,
                        lw.ssm_a.off,
                        lw.ssm_dt.off,
                        lw.ssm_norm.off,
                        Q35M_RMS_EPS
                    };
                    if (is_decode) {
                        [e setComputePipelineState:p_gdn_decode_fused];
                        [e setBytes:&ga length:sizeof(ga) atIndex:0];
                        [e setBuffer:w_layers    offset:0 atIndex:1];
                        [e setBuffer:state_buf   offset:0 atIndex:2];
                        [e setBuffer:buf_qkvz    offset:0 atIndex:3];
                        [e setBuffer:buf_ab      offset:0 atIndex:4];
                        [e setBuffer:buf_gdn_out offset:0 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(Q35M_GDN_V_HEADS, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier(e);

                        // Save conv_state after barrier to avoid cross-TG WAR race on shared Q/K heads
                        [e setComputePipelineState:p_gdn_conv_save];
                        [e setBytes:&ga length:sizeof(ga) atIndex:0];
                        [e setBuffer:state_buf offset:0 atIndex:1];
                        [e setBuffer:buf_qkvz  offset:0 atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(64, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [e setComputePipelineState:p_gdn_prefill_conv_l2];
                        [e setBytes:&ga length:sizeof(ga) atIndex:0];
                        [e setBuffer:w_layers     offset:0 atIndex:1];
                        [e setBuffer:state_buf    offset:0 atIndex:2];
                        [e setBuffer:buf_qkvz     offset:0 atIndex:3];
                        [e setBuffer:buf_ab       offset:0 atIndex:4];
                        [e setBuffer:buf_gdn_conv offset:0 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(64, T, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier(e);

                        // Save final 3 taps into conv_state after conv_l2 finishes reading it
                        [e setComputePipelineState:p_gdn_conv_save];
                        [e setBytes:&ga length:sizeof(ga) atIndex:0];
                        [e setBuffer:state_buf offset:0 atIndex:1];
                        [e setBuffer:buf_qkvz  offset:0 atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(64, 1, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        if (T >= 32u) {
                            const uint32_t n_chunks = (T + 31u) / 32u;
                            [e setComputePipelineState:p_gdn_prefill_wy_prep];
                            [e setBytes:&ga length:sizeof(ga) atIndex:0];
                            [e setBuffer:buf_gdn_conv offset:0 atIndex:1];
                            [e setBuffer:buf_ab       offset:0 atIndex:2];
                            [e setBuffer:buf_gdn_wy   offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(Q35M_GDN_V_HEADS, n_chunks, 1)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            barrier(e);

                            [e setComputePipelineState:p_gdn_prefill_wy_rec];
                            [e setBytes:&ga length:sizeof(ga) atIndex:0];
                            [e setBuffer:state_buf   offset:0 atIndex:1];
                            [e setBuffer:buf_gdn_wy  offset:0 atIndex:2];
                            [e setBuffer:buf_gdn_out offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(Q35M_GDN_V_HEADS, 4, 1)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [e setComputePipelineState:p_gdn_prefill_rec_norm];
                            [e setBytes:&ga length:sizeof(ga) atIndex:0];
                            [e setBuffer:state_buf    offset:0 atIndex:1];
                            [e setBuffer:buf_gdn_conv offset:0 atIndex:2];
                            [e setBuffer:buf_ab       offset:0 atIndex:3];
                            [e setBuffer:buf_gdn_out  offset:0 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(Q35M_GDN_V_HEADS, 4, 1)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                        barrier(e);

                        // Gated RMSNorm -> writes F16 into buf_gdn_conv (input to gdn_out)
                        [e setComputePipelineState:p_gdn_prefill_gated_norm];
                        [e setBytes:&ga length:sizeof(ga) atIndex:0];
                        [e setBuffer:w_layers     offset:0 atIndex:1];
                        [e setBuffer:buf_qkvz     offset:0 atIndex:2];
                        [e setBuffer:buf_gdn_out  offset:0 atIndex:3];
                        [e setBuffer:buf_gdn_conv offset:0 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(Q35M_GDN_V_HEADS, T, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                })) {
                    capture_end();
                    return false;
                }

                // 2c. GDN Output Projection (ssm_out, Q8_0) + Residual Add into buf_h
                if (!run_stage(enc, PROF_GDN_OUT, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                    if (is_decode) {
                        dispatch_gemv(e, p_gemv_q8_0, Q35M_GDN_D_INNER, Q35M_N_EMBD, T, lw.ssm_out.off, buf_gdn_out, buf_h, 1u);
                    } else {
                        dispatch_gemm(e, p_gemm_q8_0, Q35M_N_EMBD, T, Q35M_GDN_D_INNER, lw.ssm_out.off, buf_gdn_conv, buf_h, 1u);
                    }
                })) {
                    capture_end();
                    return false;
                }
            } else {
                const uint32_t a_ord = q35m_attn_ord(il);

                // 2a. Full-Attn Projection: RMSNorm + QG/K/V (10240, Q4_0)
                if (!run_stage(enc, PROF_ATTN_PROJ, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                    dispatch_rmsnorm(e, is_decode ? p_rmsnorm_f32 : p_rmsnorm_f16, T, lw.attn_norm.off, buf_h, buf_norm);
                    barrier(e);
                    if (is_decode) {
                        dispatch_gemv(e, p_gemv_q4_0, Q35M_N_EMBD, Q35M_ATTN_QKVG_DIM, T, lw.wqkvg.off, buf_norm, buf_qkvz, 0u);
                    } else {
                        dispatch_gemm(e, p_gemm_q4_0, Q35M_ATTN_QKVG_DIM, T, Q35M_N_EMBD, lw.wqkvg.off, buf_norm, buf_qkvz, 0u);
                    }
                })) {
                    capture_end();
                    return false;
                }

                // 2b. Fused Q/K RMSNorm + Partial NeoX RoPE (rot=64) + KV Cache Write (F16 or Planar Q8_0)
                if (!run_stage(enc, PROF_ATTN_PREP, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                    q35m_kargs_attn_prep pa {
                        k_cache_off(seq_id, a_ord),
                        v_cache_off(seq_id, a_ord),
                        T,
                        lw.attn_q_norm.off,
                        lw.attn_k_norm.off,
                        kv_cap,
                        Q35M_RMS_EPS,
                        rope_freq_base
                    };
                    [e setComputePipelineState:p_attn_prep_rope_kv];
                    [e setBytes:&pa length:sizeof(pa) atIndex:0];
                    [e setBuffer:w_layers     offset:0 atIndex:1];
                    [e setBuffer:buf_qkvz     offset:0 atIndex:2];
                    [e setBuffer:buf_pos      offset:0 atIndex:3];
                    [e setBuffer:buf_gdn_conv offset:0 atIndex:4];
                    [e setBuffer:state_buf    offset:0 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(24, T, 1)
                      threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                })) {
                    capture_end();
                    return false;
                }

                // 2c. Specialized hd=256 GQA FlashAttention + Fused Sigmoid Gate -> buf_gdn_out [T, 4096]
                if (!run_stage(enc, PROF_ATTN_FA, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                    q35m_kargs_fa fa {
                        k_cache_off(seq_id, a_ord),
                        v_cache_off(seq_id, a_ord),
                        T, kv_len, kv_cap, 1u, q_pos_base, 0u
                    };
                    if (is_decode) {
                        fa.n_splits = kv_len >= 256u ? Q35M_FA_DECODE_SPLITS :
                                     (kv_len >= 64u  ? 4u : 1u);
                        [e setComputePipelineState:p_attn_fa_decode_split];
                        [e setBytes:&fa length:sizeof(fa) atIndex:0];
                        [e setBuffer:buf_gdn_conv   offset:0 atIndex:1];
                        [e setBuffer:state_buf      offset:0 atIndex:2];
                        [e setBuffer:buf_fa_partial offset:0 atIndex:3];
                        [e setBuffer:buf_gdn_out    offset:0 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(Q35M_ATTN_N_HEAD_KV, fa.n_splits, T)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        if (fa.n_splits > 1u) {
                            barrier(e);
                            [e setComputePipelineState:p_attn_fa_decode_reduce];
                            [e setBytes:&fa length:sizeof(fa) atIndex:0];
                            [e setBuffer:buf_fa_partial offset:0 atIndex:1];
                            [e setBuffer:buf_gdn_conv   offset:0 atIndex:2];
                            [e setBuffer:buf_gdn_out    offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(Q35M_ATTN_N_HEAD, T, 1)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    } else if (kv_is_f16) {
                        [e setComputePipelineState:p_attn_fa_prefill_gated];
                        [e setBytes:&fa length:sizeof(fa) atIndex:0];
                        [e setBuffer:buf_gdn_conv offset:0 atIndex:1];
                        [e setBuffer:state_buf    offset:0 atIndex:2];
                        [e setBuffer:buf_gdn_out  offset:0 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(Q35M_ATTN_N_HEAD, (T + 15u) / 16u, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (kv_len <= 8704u) {
                        fa.n_splits = 0xFFu;
                        [e setComputePipelineState:p_attn_kv_dequant_q8_f16];
                        [e setBytes:&fa length:sizeof(fa) atIndex:0];
                        [e setBuffer:state_buf  offset:0 atIndex:1];
                        [e setBuffer:buf_gdn_wy offset:0 atIndex:2];
                        [e dispatchThreadgroups:MTLSizeMake(Q35M_ATTN_N_HEAD_KV, kv_len, 2)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        barrier(e);

                        [e setComputePipelineState:p_attn_fa_prefill_gated];
                        [e setBytes:&fa length:sizeof(fa) atIndex:0];
                        [e setBuffer:buf_gdn_conv offset:0 atIndex:1];
                        [e setBuffer:buf_gdn_wy   offset:0 atIndex:2];
                        [e setBuffer:buf_gdn_out  offset:0 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(Q35M_ATTN_N_HEAD, (T + 15u) / 16u, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (kv_len <= 34816u) {
                        for (uint32_t h_kv = 0; h_kv < Q35M_ATTN_N_HEAD_KV; ++h_kv) {
                            fa.n_splits = h_kv;
                            [e setComputePipelineState:p_attn_kv_dequant_q8_f16];
                            [e setBytes:&fa length:sizeof(fa) atIndex:0];
                            [e setBuffer:state_buf  offset:0 atIndex:1];
                            [e setBuffer:buf_gdn_wy offset:0 atIndex:2];
                            [e dispatchThreadgroups:MTLSizeMake(1, kv_len, 2)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            barrier(e);

                            [e setComputePipelineState:p_attn_fa_prefill_gated];
                            [e setBytes:&fa length:sizeof(fa) atIndex:0];
                            [e setBuffer:buf_gdn_conv offset:0 atIndex:1];
                            [e setBuffer:buf_gdn_wy   offset:0 atIndex:2];
                            [e setBuffer:buf_gdn_out  offset:0 atIndex:3];
                            [e dispatchThreadgroups:MTLSizeMake(4, (T + 15u) / 16u, 1)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            if (h_kv + 1u < Q35M_ATTN_N_HEAD_KV) {
                                barrier(e);
                            }
                        }
                    } else {
                        [e setComputePipelineState:p_attn_fa_prefill_gated_q8];
                        [e setBytes:&fa length:sizeof(fa) atIndex:0];
                        [e setBuffer:buf_gdn_conv offset:0 atIndex:1];
                        [e setBuffer:state_buf    offset:0 atIndex:2];
                        [e setBuffer:buf_gdn_out  offset:0 atIndex:3];
                        [e dispatchThreadgroups:MTLSizeMake(Q35M_ATTN_N_HEAD, (T + 15u) / 16u, 1)
                          threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                })) {
                    capture_end();
                    return false;
                }

                // 2d. Full-Attn Output Projection (wo, Q4_0) + Residual Add into buf_h
                if (!run_stage(enc, PROF_ATTN_OUT, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                    if (is_decode) {
                        dispatch_gemv(e, p_gemv_q4_0, Q35M_ATTN_Q_DIM, Q35M_N_EMBD, T, lw.wo.off, buf_gdn_out, buf_h, 1u);
                    } else {
                        dispatch_gemm(e, p_gemm_q4_0, Q35M_N_EMBD, T, Q35M_ATTN_Q_DIM, lw.wo.off, buf_gdn_out, buf_h, 1u);
                    }
                })) {
                    capture_end();
                    return false;
                }
            }

            // 3a. FFN: Post-RMSNorm + Gate/Up + SwiGLU -> buf_qkvz [T, 9216]
            if (!run_stage(enc, PROF_FFN_GU, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                dispatch_rmsnorm(e, is_decode ? p_rmsnorm_f32 : p_rmsnorm_f16, T, lw.post_norm.off, buf_h, buf_norm);
                barrier(e);
                if (is_decode) {
                    dispatch_gemv(e, p_ffn_gu_swiglu_q4_0, Q35M_N_EMBD, Q35M_N_FF, T, lw.wgate_up.off, buf_norm, buf_qkvz, 0u, 128u);
                } else {
                    dispatch_gemm(e, p_gemm_ffn_gu_swiglu_q4_0, Q35M_N_FF, T, Q35M_N_EMBD, lw.wgate_up.off, buf_norm, buf_qkvz, 0u, 32u);
                }
            })) {
                capture_end();
                return false;
            }

            // 3b. FFN Down (Q4_0 or Q4_1) + Residual Add into buf_h
            if (!run_stage(enc, PROF_FFN_DOWN, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                const bool is_q4_1 = (lw.wdown.dtype == Q35M_TYPE_Q4_1);
                if (is_decode) {
                    dispatch_gemv(e, is_q4_1 ? p_gemv_q4_1 : p_gemv_q4_0, Q35M_N_FF, Q35M_N_EMBD, T, lw.wdown.off, buf_qkvz, buf_h, 1u);
                } else {
                    dispatch_gemm(e, is_q4_1 ? p_gemm_q4_1 : p_gemm_q4_0, Q35M_N_EMBD, T, Q35M_N_FF, lw.wdown.off, buf_qkvz, buf_h, 1u);
                }
            })) {
                capture_end();
                return false;
            }
        }

        // 4. Final RMSNorm + Tied Q6_K LM Head (only for n_out requested tokens)
        if (n_out > 0u) {
            if (!run_stage(enc, PROF_LM_HEAD, is_decode, [&](id<MTLComputeCommandEncoder> e) {
                dispatch_rmsnorm(e, p_rmsnorm_f32, T, model->weights.output_norm.off, buf_h, buf_norm);
                barrier(e);

                q35m_kargs_gemv ah {
                    Q35M_N_EMBD, Q35M_N_VOCAB, n_out,
                    model->weights.output.off, Q35M_N_VOCAB, 0u
                };
                [e setComputePipelineState:p_lm_head_q6k];
                [e setBytes:&ah length:sizeof(ah) atIndex:0];
                [e setBuffer:w_embd      offset:0 atIndex:1];
                [e setBuffer:buf_norm    offset:0 atIndex:2];
                [e setBuffer:buf_out_ids offset:0 atIndex:3];
                [e setBuffer:buf_logits  offset:0 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(Q35M_N_VOCAB / 8u, n_out, 1)
                  threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            })) {
                capture_end();
                return false;
            }
        }

        if (profile_mode == 0) {
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            capture_end();
            if ([cb status] != MTLCommandBufferStatusCompleted) {
                NSError * cberr = [cb error];
                std::fprintf(stderr, "qwen35-metal: command buffer failed: %s\n",
                        cberr ? [[cberr localizedDescription] UTF8String] : "unknown");
                has_error = true;
                return false;
            }
        } else {
            capture_end();
            if (is_decode) {
                prof_dec_steps += T;
            } else {
                prof_pre_steps += 1;
            }
        }
        return true;
    }
};

distilled_context::distilled_context() : p(new impl()) {}
distilled_context::~distilled_context() {
    @autoreleasepool {
        delete p;
    }
}

bool distilled_context::init(
        distilled_model                * model,
        const llama_distilled_exec_sig * sig,
        const llama_context_params     * /*params*/,
        std::string                    & err) {
    @autoreleasepool {
        if (!model || !sig) {
            err = "invalid model or exec sig";
            return false;
        }
        p->model          = model;
        p->n_seq_max      = std::max(1u, std::min(Q35M_MAX_SEQS, sig->n_seq_max));
        p->kv_cap         = q35m_kv_cap_for_ctx(sig->n_ctx);
        p->rope_freq_base = sig->rope_freq_base > 0.0f ? sig->rope_freq_base : Q35M_ROPE_FREQ_BASE;
        p->kv_is_f16      = (sig->type_k == GGML_TYPE_F16 && sig->type_v == GGML_TYPE_F16);
        p->kv_head_stride = p->kv_is_f16 ? Q35M_KV_F16_STRIDE : Q35M_KV_Q8_STRIDE;

        const q35m_state_layout sl = q35m_calc_state_layout(p->n_seq_max, p->kv_cap, p->kv_is_f16);
        p->conv_off_in_seq  = sl.conv_off;
        p->ssm_off_in_seq   = sl.ssm_off;
        p->k_off_in_seq     = sl.k_off;
        p->v_off_in_seq     = sl.v_off;
        p->seq_stride_bytes = sl.seq_stride;
        p->state_bytes      = sl.total_bytes;

        id<MTLDevice> dev = model->weights.device;
        if (!dev && model->no_alloc) {
            dev = MTLCreateSystemDefaultDevice();
        }
        if (!dev) {
            err = "Metal device not initialized";
            return false;
        }

        const size_t scratch_b     = q35m_calc_scratch_bytes(4u);
        const size_t max_scratch_b = q35m_calc_max_scratch_buf_bytes(4u);
        const size_t max_buf       = (size_t) [dev maxBufferLength];
        if (p->state_bytes > max_buf || max_scratch_b > max_buf) {
            err = "context buffer exceeds Metal maxBufferLength";
            return false;
        }
        const size_t max_ws  = (size_t) [dev recommendedMaxWorkingSetSize];
        const size_t total_b = model->weights.embd_bytes + model->weights.layers_bytes + p->state_bytes + scratch_b;
        if (max_ws > 0u && total_b > max_ws) {
            err = "total Metal memory exceeds recommendedMaxWorkingSetSize";
            return false;
        }

        if (model->no_alloc) {
            p->compute_bytes = scratch_b;
            p->seqs.assign(p->n_seq_max, seq_meta{});
            return true;
        }
        p->device = dev;
        p->queue  = [p->device newCommandQueue];
        if (!p->queue) {
            err = "failed to create Metal command queue";
            return false;
        }

        if (const char * pe = std::getenv("LLAMA_DISTILLED_PROFILE")) {
            p->profile_mode = std::atoi(pe);
        }
        if (const char * ce = std::getenv("GGML_METAL_CAPTURE_COMPUTE")) {
            p->capture_compute = std::atoi(ce);
        }

        if (!p->load_pipelines(err)) {
            return false;
        }

        p->state_buf = [p->device newBufferWithLength:p->state_bytes options:MTLResourceStorageModeShared];
        if (!p->state_buf || ![p->state_buf contents]) {
            err = "failed to allocate Metal state_buf";
            return false;
        }
        // newBufferWithLength returns zero-filled demand-paged VM; avoid faulting unused KV pages up front

        auto alloc = [&](__strong id<MTLBuffer> & buf, size_t nb) -> bool {
            buf = [p->device newBufferWithLength:nb options:MTLResourceStorageModeShared];
            if (buf && [buf contents]) {
                p->compute_bytes += nb;
                return true;
            }
            buf = nil;
            return false;
        };

        const size_t U = Q35M_MAX_UBATCH;
        const size_t wy_bytes  = q35m_calc_wy_bytes();
        const size_t fa_part_b = q35m_calc_fa_partial_bytes();

        if (!alloc(p->buf_h,          U * Q35M_N_EMBD       * sizeof(float)) ||
            !alloc(p->buf_norm,       U * Q35M_N_EMBD       * sizeof(float)) ||
            !alloc(p->buf_qkvz,       U * Q35M_GDN_QKVZ_DIM * sizeof(float)) ||
            !alloc(p->buf_ab,         U * Q35M_GDN_AB_DIM   * sizeof(float)) ||
            !alloc(p->buf_gdn_conv,   U * Q35M_GDN_CONV_CH  * sizeof(float)) ||
            !alloc(p->buf_gdn_out,    U * Q35M_GDN_D_INNER  * sizeof(float)) ||
            !alloc(p->buf_gdn_wy,     wy_bytes) ||
            !alloc(p->buf_fa_partial, fa_part_b) ||
            !alloc(p->buf_tokens,     U * sizeof(int32_t)) ||
            !alloc(p->buf_pos,        U * sizeof(int32_t)) ||
            !alloc(p->buf_out_ids,    U * sizeof(int32_t)) ||
            !p->ensure_logits_buf(4u)) {
            err = "failed to allocate Metal scratch buffers";
            return false;
        }

        if (!p->init_residency_set(err)) {
            return false;
        }

        p->seqs.assign(p->n_seq_max, seq_meta{});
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
    @autoreleasepool {
        if (!batch || batch->n_tokens <= 0) {
            return 0;
        }
        if (p->has_error || !p->state_buf || !p->buf_tokens || !batch->tokens) {
            return -1;
        }

        auto resolve_sid = [&](int32_t i, llama_seq_id & out_sid) -> bool {
            if (batch->n_seq_id) {
                if (batch->n_seq_id[i] != 1 || !batch->seq_id || !batch->seq_id[i]) {
                    return false;
                }
                out_sid = batch->seq_id[i][0];
            } else if (batch->seq_id) {
                if (!batch->seq_id[i]) {
                    return false;
                }
                out_sid = batch->seq_id[i][0];
            } else {
                out_sid = 0;
            }
            return out_sid >= 0 && (uint32_t) out_sid < p->n_seq_max;
        };

        // Validate sequence IDs and strict position contiguity across the full batch before dispatching
        const int32_t total = batch->n_tokens;
        llama_pos next_pos[Q35M_MAX_SEQS];
        for (uint32_t s = 0; s < p->n_seq_max; ++s) {
            next_pos[s] = p->seqs[s].pos_max < 0 ? 0 : (p->seqs[s].pos_max + 1);
        }
        for (int32_t i = 0; i < total; ++i) {
            llama_seq_id sid = -1;
            if (!resolve_sid(i, sid)) {
                return -1;
            }
            const llama_pos expected = next_pos[sid];
            const llama_pos pos = batch->pos ? batch->pos[i] : expected;
            if (pos != expected || pos < 0 || (uint32_t) pos >= p->kv_cap) {
                return -1;
            }
            next_pos[sid] = pos + 1;
        }

        int32_t out_cursor = 0;
        int32_t idx = 0;

        while (idx < total) {
            llama_seq_id sid = 0;
            resolve_sid(idx, sid);

            // Group contiguous tokens of the same sequence up to Q35M_MAX_UBATCH
            int32_t end = idx + 1;
            while (end < total && (end - idx) < (int32_t) Q35M_MAX_UBATCH) {
                llama_seq_id nsid = 0;
                resolve_sid(end, nsid);
                if (nsid != sid) {
                    break;
                }
                ++end;
            }

            const uint32_t T = (uint32_t) (end - idx);
            auto * tok_ptr = (int32_t *) [p->buf_tokens contents];
            auto * pos_ptr = (int32_t *) [p->buf_pos contents];
            auto * oid_ptr = (int32_t *) [p->buf_out_ids contents];

            uint32_t n_out = 0;
            llama_pos max_pos = p->seqs[sid].pos_max;
            llama_pos min_pos = p->seqs[sid].pos_min;
            const uint32_t q_pos_base = (uint32_t) (max_pos < 0 ? 0 : (max_pos + 1));

            for (uint32_t t = 0; t < T; ++t) {
                const int32_t bi = idx + (int32_t) t;
                tok_ptr[t] = batch->tokens[bi];
                const llama_pos pos = (llama_pos) (q_pos_base + t);
                pos_ptr[t] = pos;
                if (min_pos < 0 || pos < min_pos) min_pos = pos;
                if (pos > max_pos) max_pos = pos;

                const bool want_out = batch->output ? (batch->output[bi] != 0)
                                                    : (batch->n_outputs > 0 && bi == total - 1);
                if (want_out) {
                    oid_ptr[n_out++] = (int32_t) t;
                }
            }

            if (n_out > 0 && !p->ensure_logits_buf(n_out)) {
                return -1;
            }

            const uint32_t kv_len = (uint32_t) (max_pos + 1);

            if (!p->encode_ubatch((uint32_t) sid, T, q_pos_base, kv_len, n_out)) {
                return -1;
            }

            p->seqs[sid].pos_min = min_pos;
            p->seqs[sid].pos_max = max_pos;

            if (n_out > 0 && logits_out) {
                const float * src = (const float *) [p->buf_logits contents];
                std::memcpy(logits_out + (size_t) out_cursor * Q35M_N_VOCAB,
                            src,
                            (size_t) n_out * Q35M_N_VOCAB * sizeof(float));
                out_cursor += (int32_t) n_out;
            }

            idx = end;
        }

        return 0;
    }
}

void distilled_context::mem_clear(bool data) {
    if (p->state_buf) {
        auto * base = (uint8_t *) [p->state_buf contents];
        for (uint32_t s = 0; s < p->n_seq_max; ++s) {
            if (p->seqs[s].pos_max >= 0) {
                p->zero_seq_recurrent(s);
                if (data) {
                    const size_t live_kv_b = (size_t) (p->seqs[s].pos_max + 1) * p->kv_head_stride;
                    for (uint32_t al = 0; al < Q35M_N_ATTN_LAYERS; ++al) {
                        const size_t k_layer = (size_t) p->k_cache_off(s, al);
                        const size_t v_layer = (size_t) p->v_cache_off(s, al);
                        for (uint32_t h = 0; h < Q35M_ATTN_N_HEAD_KV; ++h) {
                            const size_t hoff = (size_t) h * p->kv_cap * p->kv_head_stride;
                            std::memset(base + k_layer + hoff, 0, live_kv_b);
                            std::memset(base + v_layer + hoff, 0, live_kv_b);
                        }
                    }
                }
            }
        }
    }
    for (auto & s : p->seqs) {
        s.pos_min = -1;
        s.pos_max = -1;
    }
}

bool distilled_context::mem_seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (seq_id >= 0 && (uint32_t) seq_id >= p->n_seq_max) {
        return false;
    }
    if (p1 >= 0 && p0 >= p1) {
        return true;
    }

    auto is_noop = [&](uint32_t s) -> bool {
        const auto & sm = p->seqs[s];
        return sm.pos_max < 0 || p0 > sm.pos_max || (p1 >= 0 && p1 <= sm.pos_min);
    };
    auto can_clear = [&](uint32_t s) -> bool {
        const auto & sm = p->seqs[s];
        return p0 <= sm.pos_min && (p1 < 0 || p1 > sm.pos_max);
    };
    auto apply_clear = [&](uint32_t s) {
        if (!is_noop(s)) {
            p->seqs[s].pos_min = -1;
            p->seqs[s].pos_max = -1;
            p->zero_seq_recurrent(s);
        }
    };

    if (seq_id < 0) {
        for (uint32_t s = 0; s < p->n_seq_max; ++s) {
            if (!is_noop(s) && !can_clear(s)) {
                return false;
            }
        }
        for (uint32_t s = 0; s < p->n_seq_max; ++s) {
            apply_clear(s);
        }
        return true;
    }

    const uint32_t s = (uint32_t) seq_id;
    if (!is_noop(s) && !can_clear(s)) {
        return false;
    }
    apply_clear(s);
    return true;
}

void distilled_context::mem_seq_cp(llama_seq_id src, llama_seq_id dst, llama_pos p0, llama_pos p1) {
    if (src < 0 || dst < 0 || (uint32_t) src >= p->n_seq_max || (uint32_t) dst >= p->n_seq_max || src == dst) {
        return;
    }
    const uint32_t s_src = (uint32_t) src;
    const uint32_t s_dst = (uint32_t) dst;
    if (p->seqs[s_src].pos_max < 0) {
        if (p->seqs[s_dst].pos_max >= 0) {
            p->seqs[s_dst].pos_min = -1;
            p->seqs[s_dst].pos_max = -1;
            p->zero_seq_recurrent(s_dst);
        }
        return;
    }
    if (!(p0 <= 0 && (p1 < 0 || p1 > p->seqs[s_src].pos_max))) {
        return;
    }
    if (p->state_buf) {
        auto * base = (uint8_t *) [p->state_buf contents];
        const uint8_t * src_sb = base + p->seq_base(s_src);
        uint8_t       * dst_sb = base + p->seq_base(s_dst);
        std::memcpy(dst_sb + p->conv_off_in_seq, src_sb + p->conv_off_in_seq, q35m_conv_state_bytes());
        std::memcpy(dst_sb + p->ssm_off_in_seq,  src_sb + p->ssm_off_in_seq,  q35m_ssm_state_bytes());

        const size_t live_kv_b = (size_t) (p->seqs[s_src].pos_max + 1) * p->kv_head_stride;
        for (uint32_t al = 0; al < Q35M_N_ATTN_LAYERS; ++al) {
            const size_t sk = (size_t) p->k_cache_off(s_src, al);
            const size_t dk = (size_t) p->k_cache_off(s_dst, al);
            const size_t sv = (size_t) p->v_cache_off(s_src, al);
            const size_t dv = (size_t) p->v_cache_off(s_dst, al);
            for (uint32_t h = 0; h < Q35M_ATTN_N_HEAD_KV; ++h) {
                const size_t hoff = (size_t) h * p->kv_cap * p->kv_head_stride;
                std::memcpy(base + dk + hoff, base + sk + hoff, live_kv_b);
                std::memcpy(base + dv + hoff, base + sv + hoff, live_kv_b);
            }
        }
    }
    p->seqs[s_dst] = p->seqs[s_src];
}

void distilled_context::mem_seq_keep(llama_seq_id seq_id) {
    for (uint32_t s = 0; s < p->n_seq_max; ++s) {
        if ((llama_seq_id) s != seq_id && p->seqs[s].pos_max >= 0) {
            p->seqs[s].pos_min = -1;
            p->seqs[s].pos_max = -1;
            p->zero_seq_recurrent(s);
        }
    }
}

llama_pos distilled_context::mem_seq_pos_min(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= p->n_seq_max) {
        return -1;
    }
    return p->seqs[seq_id].pos_min;
}

llama_pos distilled_context::mem_seq_pos_max(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= p->n_seq_max) {
        return -1;
    }
    return p->seqs[seq_id].pos_max;
}

size_t distilled_context::state_seq_get_size(llama_seq_id seq_id) const {
    if (seq_id < 0 || (uint32_t) seq_id >= p->n_seq_max || p->seqs[seq_id].pos_max < 0) {
        return 0;
    }
    return p->compact_seq_state_bytes((uint32_t) (p->seqs[seq_id].pos_max + 1));
}

size_t distilled_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size) const {
    const size_t need = state_seq_get_size(seq_id);
    if (need == 0 || !dst || size < need || !p->state_buf) {
        return 0;
    }
    const uint32_t s = (uint32_t) seq_id;
    const uint32_t kv_len = (uint32_t) (p->seqs[s].pos_max + 1);
    q35m_seq_state_hdr hdr = {};
    hdr.magic     = Q35M_SEQ_STATE_MAGIC;
    hdr.version   = Q35M_SEQ_STATE_VERSION;
    hdr.kv_is_f16 = p->kv_is_f16 ? 1u : 0u;
    hdr.kv_len    = kv_len;
    hdr.meta      = p->seqs[s];

    uint8_t * out = dst;
    std::memcpy(out, &hdr, sizeof(hdr));
    out += sizeof(hdr);

    const auto * base = (const uint8_t *) [p->state_buf contents];
    const uint8_t * sb = base + p->seq_base(s);
    const size_t conv_b = q35m_conv_state_bytes();
    const size_t ssm_b  = q35m_ssm_state_bytes();
    std::memcpy(out, sb + p->conv_off_in_seq, conv_b);
    out += conv_b;
    std::memcpy(out, sb + p->ssm_off_in_seq, ssm_b);
    out += ssm_b;

    const size_t live_kv_b = (size_t) kv_len * p->kv_head_stride;
    for (uint32_t al = 0; al < Q35M_N_ATTN_LAYERS; ++al) {
        const size_t k_layer = (size_t) p->k_cache_off(s, al);
        const size_t v_layer = (size_t) p->v_cache_off(s, al);
        for (uint32_t h = 0; h < Q35M_ATTN_N_HEAD_KV; ++h) {
            const size_t hoff = (size_t) h * p->kv_cap * p->kv_head_stride;
            std::memcpy(out, base + k_layer + hoff, live_kv_b);
            out += live_kv_b;
            std::memcpy(out, base + v_layer + hoff, live_kv_b);
            out += live_kv_b;
        }
    }
    return need;
}

size_t distilled_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size) {
    if (seq_id < 0 || (uint32_t) seq_id >= p->n_seq_max || !p->state_buf) {
        return 0;
    }
    const uint32_t s = (uint32_t) seq_id;
    if (size == 0u) {
        if (p->seqs[s].pos_max >= 0) {
            p->zero_seq_recurrent(s);
        }
        p->seqs[s].pos_min = -1;
        p->seqs[s].pos_max = -1;
        return 0;
    }
    if (!src || size < sizeof(q35m_seq_state_hdr)) {
        return 0;
    }
    q35m_seq_state_hdr hdr = {};
    std::memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != Q35M_SEQ_STATE_MAGIC ||
        hdr.version != Q35M_SEQ_STATE_VERSION ||
        hdr.kv_is_f16 != (p->kv_is_f16 ? 1u : 0u)) {
        return 0;
    }
    uint32_t kv_len = 0u;
    if (hdr.meta.pos_max < 0) {
        if (hdr.meta.pos_min >= 0 || hdr.kv_len != 0u) {
            return 0;
        }
    } else {
        if (hdr.meta.pos_min < 0 || hdr.meta.pos_min > hdr.meta.pos_max ||
            (uint32_t) hdr.meta.pos_max >= p->kv_cap ||
            hdr.kv_len != (uint32_t) (hdr.meta.pos_max + 1)) {
            return 0;
        }
        kv_len = hdr.kv_len;
    }
    const size_t expected = p->compact_seq_state_bytes(kv_len);
    if (size < expected) {
        return 0;
    }

    if (hdr.meta.pos_max < 0) {
        if (p->seqs[s].pos_max >= 0) {
            p->zero_seq_recurrent(s);
        }
        p->seqs[s].pos_min = -1;
        p->seqs[s].pos_max = -1;
        return expected;
    }

    const uint8_t * in = src + sizeof(hdr);
    auto * base = (uint8_t *) [p->state_buf contents];
    uint8_t * sb = base + p->seq_base(s);
    const size_t conv_b = q35m_conv_state_bytes();
    const size_t ssm_b  = q35m_ssm_state_bytes();
    std::memcpy(sb + p->conv_off_in_seq, in, conv_b);
    in += conv_b;
    std::memcpy(sb + p->ssm_off_in_seq, in, ssm_b);
    in += ssm_b;

    const size_t live_kv_b = (size_t) kv_len * p->kv_head_stride;
    for (uint32_t al = 0; al < Q35M_N_ATTN_LAYERS; ++al) {
        const size_t k_layer = (size_t) p->k_cache_off(s, al);
        const size_t v_layer = (size_t) p->v_cache_off(s, al);
        for (uint32_t h = 0; h < Q35M_ATTN_N_HEAD_KV; ++h) {
            const size_t hoff = (size_t) h * p->kv_cap * p->kv_head_stride;
            std::memcpy(base + k_layer + hoff, in, live_kv_b);
            in += live_kv_b;
            std::memcpy(base + v_layer + hoff, in, live_kv_b);
            in += live_kv_b;
        }
    }
    p->seqs[s] = hdr.meta;
    return expected;
}

} // namespace q35_metal
