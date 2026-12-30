#pragma once

#include "ggml.h"
#include "openvino/runtime/core.hpp"

#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>

#include <map>
#include <memory>
#include <openvino/core/node.hpp>
#include <openvino/runtime/remote_context.hpp>
#include <openvino/runtime/tensor.hpp>
#include <optional>
#include <string>

// Requantization target formats. Q4_0_* and Q8_0_C are symmetric: signed i4/i8 weights and no zero point.
// Q4_1_64 is asymmetric: u4 weights with a scale and an integer zero point per group of 64.
// The model cache key hashes these values (utils.cpp), so do not change them.
enum class ExtraQuantType { F16 = 0, Q4_0_C = 1, Q4_0_128 = 3, Q8_0_C = 5, Q4_1_64 = 7 };

ov::Core & ov_singleton_core();

// Get the remote context for the device (returns empty optional for CPU)
std::optional<ov::RemoteContext> ggml_openvino_get_remote_context(const std::string & device);

// Get the compile config for the current device
const ov::AnyMap & ggml_openvino_get_compile_config();

// Get the OpenCL command queue of the device for GPU operations (returns nullptr for CPU/NPU)
cl_command_queue ggml_openvino_get_cl_queue(const std::string & device);

// Intel USM extension function type
typedef cl_int(CL_API_CALL * clEnqueueMemFillINTEL_fn)(cl_command_queue queue,
                                                       void * dst_ptr,
                                                       const void * pattern,
                                                       size_t pattern_size,
                                                       size_t size,
                                                       cl_uint num_events_in_wait_list,
                                                       const cl_event * event_wait_list,
                                                       cl_event * event);

typedef cl_int(CL_API_CALL * clEnqueueMemcpyINTEL_fn)(cl_command_queue queue,
                                                      cl_bool blocking,
                                                      void * dst_ptr,
                                                      const void * src_ptr,
                                                      size_t size,
                                                      cl_uint num_events_in_wait_list,
                                                      const cl_event * event_wait_list,
                                                      cl_event * event);

// Get the clEnqueueMemFillINTEL function pointer (returns nullptr if not available)
clEnqueueMemFillINTEL_fn ggml_openvino_get_clEnqueueMemFillINTEL();

// Get the clEnqueueMemcpyINTEL function pointer (returns nullptr if not available)
clEnqueueMemcpyINTEL_fn ggml_openvino_get_clEnqueueMemcpyINTEL();

// =====================================================
// Global Device Configuration (singleton)
// =====================================================
// Initialized once during backend init from GGML_OPENVINO_DEVICE env var

struct ggml_openvino_gpu_context {
    ov::RemoteContext remote_context;
    cl_command_queue cl_queue = nullptr;
    size_t max_alloc_size = SIZE_MAX;
};

struct ggml_openvino_device_config {
    std::string device_name = "CPU";
    std::vector<std::string> available_devices;
    std::vector<std::string> selected_devices;
    bool is_npu = false;
    bool initialized = false;
    std::map<std::string, ggml_openvino_gpu_context> gpu_contexts;
    ov::AnyMap compile_config;
    std::map<std::string, std::string, std::less<>> environment_variables;
    clEnqueueMemFillINTEL_fn cl_mem_fill_fn = nullptr;
    clEnqueueMemcpyINTEL_fn cl_mem_cpy_fn = nullptr;

    void init();
    ~ggml_openvino_device_config();
};

// Get the global device config singleton
ggml_openvino_device_config & ggml_openvino_get_device_config();

// Initialize device config (call during backend init)
void ggml_openvino_init_device_config();

// Get the device name
const std::string & ggml_openvino_get_device_name();

// Get all available physical OpenVINO devices
const std::vector<std::string> & ggml_openvino_get_available_devices();

// Check if the device is in GGML_OPENVINO_DEVICE
bool ggml_openvino_is_selected_device(const std::string & device);

// Human-readable device name, e.g. "Intel(R) AI Boost (NPU 4000)"; the device id if unavailable
std::string ggml_openvino_get_device_description(const std::string & device_name);

// Environment variable accessors. All GGML_OPENVINO_* env vars are read once
// during backend init and cached on the device config; consumers must go
// through these helpers (never call ::getenv directly) so behavior stays
// consistent and centralized. A variable must be in the table in
// ggml-openvino-extra.cpp, which gives its type: backend init stops on a value
// that does not fit the type (e.g. "1x" for a number, "on" for a toggle).
//
// Use ggml_openvino_getenv_str() for string / path values
// (e.g. GGML_OPENVINO_DEVICE, GGML_OPENVINO_CACHE_DIR). The optional
// default_value is returned when the var is unset or empty.
//
// Use ggml_openvino_getenv_int() for boolean toggles and integer settings.
// A toggle is cached as 1 (a positive value) or 0 (zero or a negative value),
// so `if (ggml_openvino_getenv_int(name))` is true iff it is on.
const char * ggml_openvino_getenv_str(const char * var, const char * default_value = nullptr);
// Returns default_value when the variable is unset or empty.
int ggml_openvino_getenv_int(const char * var, int default_value = 0);

// Apply plugin properties given as "KEY=VALUE,KEY=VALUE" (GGML_OPENVINO_NPU_CONFIG, GGML_OPENVINO_GPU_CONFIG,
// GGML_OPENVINO_CPU_CONFIG) to a compile config. They override what the config already holds.
void ggml_openvino_apply_config_overrides(ov::AnyMap & config, const char * spec, const char * device);
// The plugin properties the environment sets for the selected device, as "GGML_OPENVINO_GPU_CONFIG=..."; empty if none.
std::string ggml_openvino_config_overrides_in_use();

// Memory optimization toggles. GGML_OPENVINO_MEMORY_OPTIMIZE is an umbrella
// switch; the fine-grained env vars still override it when explicitly set.
bool ggml_openvino_reduce_compile_mem_enabled();
bool ggml_openvino_release_weights_enabled();
bool ggml_openvino_gpu_host_get_rows_enabled();
bool ggml_openvino_npu_release_weights_enabled();

// Check if running on NPU
bool ggml_openvino_is_npu();

// Static graphs: NPU, or any device with GGML_OPENVINO_FORCE_STATIC
bool ggml_openvino_is_static();

// KV-cache slicing: bind the KV cache, and size the KQ masks, at the attended length instead of the full context.
// One mechanism, two modes:
//   dynamic graphs (CPU/GPU): the KV input is a view over the cache; the graph is not recompiled.
//   static graphs (NPU, or any device with GGML_OPENVINO_FORCE_STATIC): the prefill graph is compiled at a KV window of
//   base*2^k rows (clamped to ctx) covering the attended length and recompiled when it changes; decode keeps the
//   full context unless NPU decode KV windows are on (see ggml_openvino_npu_decode_bucket).
// GGML_OPENVINO_KV_SLICE: unset or 1 = on with window base 1024, N (a multiple of 256) = on with window base N,
// 0 = off. CPU/GPU dynamic graphs only use it as on/off.
bool ggml_openvino_kv_slice_enabled();
// Static KV window base of GGML_OPENVINO_KV_SLICE, 0 = off.
int ggml_openvino_kv_slice_base();

// On by default: back NPU buffers with Level Zero host memory; GGML_OPENVINO_NPU_L0_HOST_TENSORS=0 turns it off.
bool ggml_openvino_npu_l0_host_tensors_enabled();

// On by default: build the static prefill mask directly in the input tensor; GGML_OPENVINO_NPU_FAST_MASK=0 turns it off.
bool ggml_openvino_npu_fast_mask_enabled();

// NPU-only performance toggles (defaults vary). Centralized here so each env-var name lives in one place; see docs/backend/OPENVINO.md for semantics.
bool ggml_openvino_npu_hfa_prefill_enabled();
// the single-token decode graph selects the routed experts on the device (opt-in); prefill stays host-routed
bool ggml_openvino_npu_moe_device_routed_enabled();
// the static decode graph skips the one-slot recurrent state copy and reset (opt-in)
bool ggml_openvino_npu_decode_lean_state_enabled();
bool ggml_openvino_npu_decode_unfold_enabled();
bool ggml_openvino_npu_decode_kv_rows_enabled();
// Static path (NPU, or any device with GGML_OPENVINO_FORCE_STATIC): prefill only the KV-writing part of the model
// and compute the logits with one decode step. Pays off for models whose tail layers share earlier layers' KV
// (Gemma 3n/4 E-series), where it skips those layers for prompt tokens. On by default (it only applies to graphs
// with KV-shared attention, at most one output token per batch, and no HFA prefill);
// GGML_OPENVINO_KV_ONLY_PREFILL=0 turns it off.
bool ggml_openvino_kv_only_prefill_enabled();
// Gather the rows of large embedding tables on the host and feed them to the static graph as an input, instead of
// binding the whole table to the NPU (NPUW lifts it to a function input, and gathering from an input that large
// costs about as much as streaming the table).
bool ggml_openvino_npu_host_gather_enabled();
// Where ROPE computes cos/sin (GGML_OPENVINO_ROPE_SINCOS): f16 loses whole radians of the angle at long positions, which breaks long-context recall.
// HOST: an f32 table built on the host (static graphs only), DEVICE: Sin/Cos on the device, DEVICE_F32: on the device with the angle kept in f32. "auto" is HOST on the NPU, else DEVICE.
enum class ggml_openvino_rope_sincos_mode { DEVICE = 0, HOST = 1, DEVICE_F32 = 2 };
ggml_openvino_rope_sincos_mode ggml_openvino_rope_sincos();

// GGML_OPENVINO_NPU_BLOB_PREBUILD (default 1), with GGML_OPENVINO_KV_SLICE on: static NPU decode also attends a KV
// window of base*2^k rows (clamped to ctx, base from GGML_OPENVINO_KV_SLICE) instead of the whole ctx, with one
// decode model per window, all built/imported with the prefill/decode pair.
// The prefill windows are aligned to the decode windows, and with the weightless bank the prefill models of every
// window are exported too (and preloaded with head-major KV).
// Returns the window base, 0 = off (GGML_OPENVINO_NPU_BLOB_PREBUILD=0 or GGML_OPENVINO_KV_SLICE=0: decode attends
// the full ctx).
int ggml_openvino_npu_decode_bucket();

// Smallest base*2^k covering rows, clamped to ctx.
int ggml_openvino_static_kv_window(int rows, int ctx, int base);

// Rows the dynamic GPU graph attends for a batch of n_tokens tokens per sequence, clamped to ctx. The GPU plugin keeps
// memory for each attended length, so a long context should use a few lengths:
//   prompt batches (more than 16 tokens): the next power of two, as ggml_openvino_static_kv_window(). The memory kept
//   per length grows with the batch size.
//   decode batches: the next multiple of 2^k / 4 (2^k <= rows < 2^(k+1)) and of 256, four lengths per power of two.
//   Decode reads every attended row, so it keeps the masked rows to at most 25% instead of up to 100%.
int ggml_openvino_gpu_kv_window(int rows, int ctx, int n_tokens);

// On-demand NPU KV cache (GGML_OPENVINO_NPU_KV_ON_DEMAND): the ggml KV buffer stays non-resident and the
// NPU binds per-tensor L0 storage that grows (base*2^k rows, base = KV_SLICE window base or 1024) with the rows in use.
bool ggml_openvino_npu_kv_on_demand_enabled();
// On-demand KV with BLOB_PREBUILD and KV_SLICE: K storage is [heads][rows][head_size] and V storage is
// [heads][head_size][rows] (head-major with heads * head_size channels); every static graph binds the whole storage
// as [1, heads, rows, head_size] / [1, heads, head_size, rows], and attention uses V^T.
bool ggml_openvino_npu_kv_head_major_enabled();

// NPU with GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR: graphs with a KV cache are cached as weightless blobs plus one
// shared weights file. Valid blobs are imported; otherwise the models are compiled and exported. The raw GGUF
// weights are kept, and requantization is skipped on a warm hit.
bool ggml_openvino_npu_weightless_cache_enabled();
// GGML_OPENVINO_SELF_CONTAINED_MMAP=1 with the NPU weightless cache
bool ggml_openvino_self_contained_mmap_enabled();
void ggml_openvino_kv_storage_register(void * data, size_t row_bytes, size_t rows);
void ggml_openvino_kv_storage_unregister(const void * base, size_t size);
// Storage address backing ggml address `ptr` with at least `bytes` valid (grown if needed);
// nullptr if `ptr` is not inside an on-demand KV tensor.
void * ggml_openvino_kv_storage(const void * ptr, size_t bytes);
// Grows the storage of the on-demand KV tensor at `data` to at least `rows` rows (head-major when heads > 0);
// true if existing storage moved.
bool ggml_openvino_kv_storage_reserve(const void * data, size_t rows, size_t heads = 0);
// Rows currently backed by storage for the on-demand KV tensor at `data` (0 if none).
size_t ggml_openvino_kv_storage_capacity(const void * data);
enum ggml_openvino_kv_copy_op { GGML_OPENVINO_KV_READ, GGML_OPENVINO_KV_WRITE, GGML_OPENVINO_KV_FILL };
// Host access by ggml address in the ggml row layout (FILL uses *host as the byte value); false if not on-demand KV.
bool ggml_openvino_kv_storage_copy(const void * ptr, void * host, size_t size, ggml_openvino_kv_copy_op op);
// Writes rows [dst_row, dst_row + n) of head-major storage of the KV tensor at `data` from `src`, laid out as
// [heads][src_stride] entries of (row_bytes / heads) bytes, starting at entry src_col of every head.
// False if `data` is not head-major on-demand KV.
bool ggml_openvino_kv_storage_write_rows(const void * data, const void * src, size_t src_stride, size_t src_col,
                                         size_t dst_row, size_t n);
void ggml_openvino_kv_storage_clear(const void * base, size_t size, uint8_t value);

// Check if running on a GPU (GPU, GPU.0, GPU.1, ...)
bool ggml_openvino_is_gpu();

// Read n_seq_active and attention_size(_swa) from the KQ mask shape (off with GGML_OPENVINO_DISABLE_SHAPE_FROM_MASK=1)
bool ggml_openvino_shape_from_mask_enabled();

// Manual GQA attention instead of SDPA (GGML_OPENVINO_MANUAL_GQA_ATTN, on GPU by default)
bool ggml_openvino_manual_gqa_enabled();

// Bind the stateless GPU KV cache in the 4-D in-place layout (see GgmlOvDecoder::is_kvcache_4d)
bool ggml_openvino_kv_4d_enabled();

// Load MXFP4 MoE experts as f4e2m1 weight and f32 scale planes for GatherMatmulCompressed, instead of raw blocks
bool ggml_openvino_mxfp4_gather_matmul_enabled();

// Load MXFP4 MoE experts as i4 with one f16 scale per MXFP4 block (GPU, without GGML_OPENVINO_ENABLE_MXFP4_GATHER_MATMUL)
bool ggml_openvino_mxfp4_experts_as_i4(const ggml_tensor * tensor);

// GDN q pre-scale for eligible graphs on the NPU static path. On by default;
// GGML_OPENVINO_GDN_Q_SCALE=0 (or a negative or non-numeric value) turns it off.
bool ggml_openvino_gdn_prescale_enabled();

// GDN q pre-scale factor (NPU static path, keeps the tiny GDN output above the
// f16 subnormal range). Defaults to 64.0f and is clamped to a minimum of
// 64.0f. Only consulted when ggml_openvino_gdn_prescale_enabled() is true.
float ggml_openvino_gdn_q_scale();

// Keep the GDN state in the OV op layout [B, H_v, key_dim, value_dim], skipping two transposes per layer.
// Only the OpenVINO backend may then read the state. NPU only, enabled when GGML_OPENVINO_GDN_NATIVE_STATE is a positive integer.
bool ggml_openvino_gdn_native_state_enabled();

// True when the device is an NPU with DEVICE_ARCHITECTURE 4000 (Lunar Lake).
bool ggml_openvino_npu_is_4000();

// Translate GATED_DELTA_NET into a MatMul decomposition instead of the GatedDeltaNet op: chunked for multi-token
// graphs (prefill), one step for single-token graphs (decode).
// The NPU4000 GDN prefill kernel drives the DPU from SHAVE, which the LNL firmware does not support. On Linux the
// decode kernel loses the device too (ZE_RESULT_ERROR_DEVICE_LOST).
// On by default for NPU4000. GGML_OPENVINO_GDN_DECOMPOSE=1 enables it on any NPU.
// Snapshot (MTP) graphs still use the op.
bool ggml_openvino_gdn_decompose_enabled();

// On GPU, a plain GATED_DELTA_NET on recurrent cache cells runs as a PagedGatedDeltaNet that updates the cache in place
// (openvino/paged_gdn_fusion.cpp). Default: on when the GPU plugin supports the op. GGML_OPENVINO_DISABLE_PAGED_GDN=1
// turns it off.
bool ggml_openvino_paged_gdn_enabled();

// Translate the MoE block of a model (router, experts, expert sum) into the batched form of the NPUW MoE support:
// every expert is computed (Tile + batched MatMul) and weighted by scattered router scores, and NPUW runs only the
// routed experts. The NPU has no GatherMatmul.
// On for the NPU, and with GGML_OPENVINO_FORCE_STATIC on the CPU or the GPU, which then computes every expert: that
// mode reproduces the NPU path to check the translation.
bool ggml_openvino_moe_tiled_enabled();

// Tokens per chunk of the decomposed GATED_DELTA_NET: GGML_OPENVINO_GDN_DECOMPOSE_CHUNK,
// a power of 2 in [2, 128], default 16.
int ggml_openvino_gdn_decompose_chunk();

// Tokens per expert call in the NPU MoE prefill (NPUW_MOE_TOKEN_CHUNK_SIZE): GGML_OPENVINO_NPU_MOE_TOKEN_CHUNK when it is positive.
// Default: 64 with a cache directory, otherwise 0 (NPUW compiles 8 sizes, 16 to 512, and picks one per call).
int ggml_openvino_npu_moe_token_chunk();

// Largest single memory object the device can allocate, SIZE_MAX when there is no known limit
size_t ggml_openvino_max_alloc_size(const std::string & device);

// Host weight-buffer release (GGML_OPENVINO_RELEASE_WEIGHTS, GPU and NPU).
// release: madvise(MADV_DONTNEED) the buffers whose weights all came from the model file, dropping their RSS.
// restore: write the released buffers again from the model file; false (logged) if the file cannot be read.
// keep: restore, and release nothing from then on (the weights are read at run time).
void ggml_openvino_unregister_weight_buffer(const void * data);
void ggml_openvino_release_weight_buffers();
bool ggml_openvino_restore_weight_buffers();
void ggml_openvino_keep_weight_buffers();

// With a GGML_OPENVINO_COMPILE_MEM_SPILL fraction, the limiters trim the spilled weights while the model loads, and while a scope is alive and for 10 s after; otherwise they sleep.
// Hold one around compile_model (it reads the weights back) and around rewriting released weights.
struct ggml_openvino_spill_trim_scope {
    ggml_openvino_spill_trim_scope();
    ~ggml_openvino_spill_trim_scope();
    ggml_openvino_spill_trim_scope(const ggml_openvino_spill_trim_scope &) = delete;
    ggml_openvino_spill_trim_scope & operator=(const ggml_openvino_spill_trim_scope &) = delete;
};

// While a scope with |defer| is alive, the GPU plugin's evict hints do not drop the weights it uploads (see ggml_openvino_weight_view).
struct ggml_openvino_evict_defer_scope {
    explicit ggml_openvino_evict_defer_scope(bool defer);
    ~ggml_openvino_evict_defer_scope();
    ggml_openvino_evict_defer_scope(const ggml_openvino_evict_defer_scope &) = delete;
    ggml_openvino_evict_defer_scope & operator=(const ggml_openvino_evict_defer_scope &) = delete;
};

// Group size of a 2-bit type that is loaded as u2 weights, 0 for other types
size_t ggml_openvino_u2_group_size(ggml_type type);

// true if non-ternary 2-bit weights must reach the GPU as u4 (see make_int2_weights)
bool ggml_openvino_gpu_u2_matmul_broken();

// Get requantization type for a tensor type (returns nullopt if no requant needed)
std::optional<ExtraQuantType> ggml_openvino_get_requant_type(const ggml_tensor * tensor, bool no_requant = false);

// True if an asymmetric weight keeps an exact f16 zero point instead of a rounded integer one.
// MoE expert weights (llama.cpp's *_exps / *_chexps tensors) always do, other 2D weights with GGML_OPENVINO_EXACT_ZERO_POINT.
// A requantized weight keeps an integer zero point, also a MoE expert that the GPU requantizes to Q4_1_64.
bool ggml_openvino_use_exact_zero_point(const ggml_tensor * tensor);

// True if a dense asymmetric weight keeps the rounded integer zero point, which the fast compressed MatMul of the GPU plugin needs, and MUL_MAT adds back the rounding error. GPU only, on by default for Q4_1, opt-in with GGML_OPENVINO_ZP_CORRECTION=1 for the other types, off with =0.
bool ggml_openvino_use_zp_correction(const ggml_tensor * tensor);

// rt_info key on the weight node: the node of the zero-point rounding error of each [row, group] (ggml-quants.cpp)
constexpr const char * GGML_OV_ZP_CORRECTION = "ggml_ov_zp_correction";
// on the f32 MatMul of raw target features (MUL_MAT op_case 6): a following RMS_NORM scales its input into f16 range
constexpr const char * GGML_OV_F32_FEATURES = "ggml_ov_f32_features";

// =====================================================
// OpenVINO Tensor Extra Types
// =====================================================
// These types are stored in tensor->extra by the OpenVINO backend buffer.
// They allow:
// 1. Pre-built ov::Constant nodes for weights (avoiding memcpy during graph construction)
// 2. ov::Tensor wrappers for KV cache / compute tensors (for direct use with infer_request)

// Base class for OpenVINO tensor extra data
struct ggml_openvino_extra_base {
    enum class Type { WEIGHT, QUANTIZED_WEIGHT, TENSOR };
    Type type;
    virtual ~ggml_openvino_extra_base() = default;
protected:
    explicit ggml_openvino_extra_base(Type t) : type(t) {}
};

// Extra data for F16/F32/BF16 weight tensors - stores the pre-built weight node
struct ggml_openvino_weight_extra : public ggml_openvino_extra_base {
    ov::Tensor weights;                     // The underlying weight data tensor
    std::shared_ptr<ov::Node> weight_node;  // Pre-built OpenVINO weight node

    ggml_openvino_weight_extra(ov::Tensor w, std::shared_ptr<ov::Node> n) :
        ggml_openvino_extra_base(Type::WEIGHT),
        weights(std::move(w)),
        weight_node(std::move(n)) {}
};

// Extra data for quantized weight tensors - stores extracted weights/scales/zp and weight node
struct ggml_openvino_quantized_weight_extra : public ggml_openvino_extra_base {
    ov::Tensor weights;                     // U4 or U8 extracted weights
    ov::Tensor scales;                      // F16 scales
    ov::Tensor zp;                          // U4 or U8 zero points, F16 when exact
    std::shared_ptr<ov::Node> weight_node;  // Pre-built OpenVINO weight subgraph

    ggml_openvino_quantized_weight_extra(ov::Tensor w, ov::Tensor s, ov::Tensor z, std::shared_ptr<ov::Node> n) :
        ggml_openvino_extra_base(Type::QUANTIZED_WEIGHT),
        weights(std::move(w)),
        scales(std::move(s)),
        zp(std::move(z)),
        weight_node(std::move(n)) {}
};

// Extra data for KV cache / compute tensors - stores ov::Tensor for infer_request
struct ggml_openvino_tensor_extra : public ggml_openvino_extra_base {
    std::shared_ptr<ov::Tensor> tensor;  // For direct use with infer_request
    const void * data;                   // tensor->data that `tensor` wraps

    ggml_openvino_tensor_extra(std::shared_ptr<ov::Tensor> t, const void * data) :
        ggml_openvino_extra_base(Type::TENSOR),
        tensor(std::move(t)),
        data(data) {}
};

// =====================================================
// Extracted Size Calculation for Quantized Tensors
// =====================================================
// For quantized tensors, we need extra space to store extracted weights, scales, and zero points.
// Returns the total size needed in the buffer for extracted data.

struct ggml_openvino_extracted_layout {
    size_t total_size = 0;      // Total bytes needed
    size_t weights_offset = 0;  // Offset to weights in buffer
    size_t weights_size = 0;    // Size of weights in bytes
    size_t scales_offset = 0;   // Offset to scales in buffer
    size_t scales_size = 0;     // Size of scales in bytes
    size_t zp_offset = 0;       // Offset to zero points in buffer
    size_t zp_size = 0;         // Size of zero points in bytes (U4 or U8, F16 when exact)
    bool is_u4;                 // true for U4 weights, false for U8
    bool is_u2 = false;         // true for 2-bit U2 weights (Q2_0); is_u4 is then false
    int64_t weights_per_block;  // weights per scale/zp block
    bool is_symmetric;          // true for symmetric quantization

    // Requantization info
    bool is_requant = false;                     // true if this tensor needs requantization
    std::optional<ExtraQuantType> requant_type;  // target requant type if is_requant
};

// Calculate the buffer layout for extracted quantized data
ggml_openvino_extracted_layout ggml_openvino_get_extracted_layout(const ggml_tensor * tensor, bool use_bias = false);

ggml_openvino_tensor_extra * ggml_openvino_create_tensor_extra(const ggml_tensor * tensor,
                                                               bool is_remote,
                                                               const std::string & device);

// Check if a tensor's buffer uses remote (device) memory (e.g. GPU USM)
bool ggml_openvino_buffer_is_remote(const ggml_tensor * tensor);

// Check if a tensor's buffer is GPU host memory (USM host): plain memory for the host, bound by the GPU plugin without a copy
bool ggml_openvino_buffer_is_usm_host(const ggml_tensor * tensor);

// Count a write into the tensor's buffer that does not go through the buffer interface (a graph output).
void ggml_openvino_buffer_mark_written(const ggml_tensor * tensor);

// The rows of one layer of a flat KV buffer in attention layout, [1, n_head, rows, head_size], copied from
// [rows][n_head][head_size] at |byte_offset| in |buf|. The buffer keeps the copy and refreshes it after a write.
ov::Tensor ggml_openvino_kv_heads_tensor(const ggml_tensor * buf,
                                         size_t byte_offset,
                                         size_t n_head,
                                         size_t rows,
                                         size_t head_size,
                                         const ov::element::Type & type,
                                         const void ** out_data = nullptr);

// Register an extra with the tensor's OpenVINO buffer context for proper lifetime management.
// This sets tensor->extra and tracks the extra in the buffer context for cleanup.
void ggml_openvino_buffer_register_extra(ggml_tensor * tensor, ggml_openvino_extra_base * extra);

// Tell the weight release that a weight was processed in place after its upload
void ggml_openvino_note_weight_repacked(const ggml_tensor * tensor, bool use_bias);

// Track flat 1-D transposed-V KV buffers that OpenVINO wrote in token-major layout (-nfa),
// so read-only consumers only reinterpret buffers produced by OpenVINO.
void ggml_openvino_mark_flat_kv_token_major(const ggml_tensor * base);
bool ggml_openvino_is_flat_kv_token_major(const ggml_tensor * base);

// =====================================================
// OpenVINO Backend Context and Interface
// =====================================================
struct ggml_backend_openvino_context {
    std::shared_ptr<void> runtime_context;
};
