#pragma once

// Compiled blobs include weights. Cache-only execution skips weight uploads and graph compilation.
// On NPU, GGML_OPENVINO_COMPILED_MODEL_CACHE_DIR imports the cached prefill/decode blobs when they are
// valid; otherwise it compiles them and exports weightless blobs plus ONE
// <weights_fp>-<weights_fp>.weights.bin shared by every prefill/decode pair of the model (pairs differ
// only in KV window), with a message. Import reads the weights from that file (ov::weights_path) and NPUW
// deduplicates all models into one bank, so the weights are stored once on disk and resident once.
// GGML_OPENVINO_SELF_CONTAINED_MMAP=1 additionally wraps the GGUF mmap instead of allocating the private
// OpenVINO model buffer. This mode is import-only and fails clearly if a required blob is missing.

#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ov {
class Model;
namespace op {
namespace v0 {
class Constant;
}
}  // namespace op
}  // namespace ov

bool ggml_openvino_model_cache_only();
void ggml_openvino_model_cache_init();

struct ggml_openvino_source_mapping {
    uintptr_t begin;
    uintptr_t end;
    uint64_t offset;
    uint64_t identity;
    // The mapping cannot be written, so its pages always hold the file's bytes.
    bool read_only;
    // The mapped file (UTF-8 on Windows), empty when unknown.
    std::string path;
};

// Identity of the open file, the same value find_source_mapping() stores; 0 if unknown.
#ifdef _WIN32
// |file| is a HANDLE with at least FILE_READ_ATTRIBUTES access.
uint64_t ggml_openvino_file_identity(void * file);
#else
uint64_t ggml_openvino_file_identity(int fd);  // Linux
#endif

// Find the file mapping that holds [data, data + size), or nullptr. Cache mappings for one buffer lifetime.
const ggml_openvino_source_mapping * ggml_openvino_find_source_mapping(const void * data, size_t size,
                                                                     std::vector<ggml_openvino_source_mapping> & mappings);
// Hash head and tail bytes of a host weight buffer (FNV-1a).
uint64_t ggml_openvino_content_fingerprint(const char * name, const void * data, size_t size);
// Identify mmap weights without reading their pages. Cache mappings for one buffer lifetime.
uint64_t ggml_openvino_source_fingerprint(const char * name,
                                          const void * data,
                                          size_t size,
                                          std::vector<ggml_openvino_source_mapping> & mappings);
uint64_t ggml_backend_openvino_weight_fingerprint(const ggml_tensor * tensor);

// Returns the subdirectory of this version in the compiled-model cache directory, or empty if unset.
std::string ggml_openvino_model_cache_dir();
std::string ggml_openvino_model_cache_temp_path(const std::string & path);
// The source manifest that an NPU weightless-bank compile publishes. Unique per process.
std::string ggml_openvino_model_cache_source_manifest_path(const std::string & manifest_path);
// Tells the user that a model is compiled because |dir| has no usable cached model. When |dir| has no blob yet, also reports the size of the cached models of other versions.
void ggml_openvino_model_cache_log_miss(const std::string & dir);
// Removes temporary files that an interrupted write left in the cache directory.
void ggml_openvino_model_cache_remove_stale_temps(const std::string & dir);

// Moves a written blob and its manifest to their final names, the manifest last, so a manifest always describes a
// complete blob. Removes the temporary files on failure.
bool ggml_openvino_model_cache_publish(const std::string & blob_tmp,
                                       const std::string & blob_path,
                                       const std::string & manifest_tmp,
                                       const std::string & manifest_path);

// Number of leading op_params that do not change with the batch. A translator can write them into the model as constants, so they are part of the cache keys.
size_t ggml_openvino_n_constant_op_params(const ggml_tensor * node);

// Hash backend sources, graph structure, source weight identities, configuration, and OpenVINO version.
uint64_t ggml_openvino_model_fingerprint(const ggml_cgraph * cgraph,
                                         const std::string & device,
                                         bool fa,
                                         const int32_t * rope_params,
                                         int rope_len,
                                         uint64_t extra_cfg,
                                         const std::string & graph_signature);

// Path to the compiled-blob file for a fingerprint (<dir>/<hex>.blob).
std::string ggml_openvino_model_cache_blob_path(const std::string & dir, uint64_t fingerprint);

// Path to the sidecar manifest (<dir>/<hex>.manifest) holding the per-weight
// fingerprints, used to re-verify a hit before trusting the blob.
std::string ggml_openvino_model_cache_manifest_path(const std::string & dir, uint64_t fingerprint);

// Record weight metadata and source identities. Returns false on I/O error.
bool ggml_openvino_model_cache_write_manifest(const std::string & path,
                                              const ggml_cgraph * cgraph,
                                              uint64_t fingerprint,
                                              const std::vector<std::string> & inputs,
                                              const std::vector<std::string> & outputs);

// Require all weight metadata and source identities to match the manifest.
bool ggml_openvino_model_cache_verify_manifest(const std::string & path,
                                               const ggml_cgraph * cgraph,
                                               uint64_t fingerprint,
                                               std::vector<std::string> & inputs,
                                               std::vector<std::string> & outputs);

// NPU cache: a weights file shared by weightless blobs. Every weightless-tagged
// Constant is one region keyed by its data pointer (NPUW maps a Constant to its file offset by pointer).
struct ggml_openvino_weights_layout {
    std::string path;
    // data pointer -> (offset, size) of its region in the file.
    std::unordered_map<const void *, std::pair<size_t, size_t>> regions;
    // Keeps the laid-out Constants alive so no other Constant can reuse one of their data pointers.
    std::vector<std::shared_ptr<ov::op::v0::Constant>> constants;
};

// <dir>/<a>-<b>.weights.bin (NPUW's weightless import needs the .bin extension).
std::string ggml_openvino_model_cache_weights_path(const std::string & dir, uint64_t fp_a, uint64_t fp_b);

enum class ggml_openvino_weights_status { written, reused, mismatch };

// Lay out all weightless-tagged Constants of |models| in one file, retag their WeightlessCacheAttribute with the
// real offsets and write the file. Call before compiling. Returns nullptr on I/O error.
// With |keep_existing|, a valid file at |path| is never rewritten: it is reused if its layout and content hash
// match (status reused), otherwise nullptr is returned (status mismatch).
std::shared_ptr<ggml_openvino_weights_layout> ggml_openvino_model_cache_write_weights(
    const std::string & path,
    const std::vector<std::shared_ptr<ov::Model>> & models,
    bool keep_existing = false,
    ggml_openvino_weights_status * status = nullptr);

// Point the tagged Constants of |model| that live in |layout| at their regions and untag the rest, which NPUW
// then embeds in the blob. Returns the number of Constants resolved through the file.
size_t ggml_openvino_model_cache_retag_weights(const std::shared_ptr<ov::Model> & model,
                                               const ggml_openvino_weights_layout & layout);

// True if the weights file is complete (its size matches the record written after it).
bool ggml_openvino_model_cache_weights_valid(const std::string & path);

// Remove a weights file and its size record.
void ggml_openvino_model_cache_remove_weights(const std::string & path);

// ggml_format_name formats "<base->name> (view)..." (and "(copy...)", "(reshaped)", "(cont)",
// "(permuted)", "(transposed)") at graph-build time; if the base leaf was unnamed until
// ggml_backend_sched_alloc_graph() named it, the first graph starts with " (" while subsequent
// graphs have "leaf_N (...". Prepending base->name restores the canonical (truncated) name
// without heap allocation.
static inline std::string_view ggml_openvino_canonical_node_name(const ggml_tensor * node,
                                                                 char (&buf)[GGML_MAX_NAME]) {
    if (node->name[0] == ' ' && node->name[1] == '(') {
        const ggml_tensor * base = node->view_src;
        if (!base) {
            if (node->op == GGML_OP_CPY && node->src[1]) {
                base = node->src[1]->view_src ? node->src[1]->view_src : node->src[1];
            } else if (node->src[0]) {
                base = node->src[0]->view_src ? node->src[0]->view_src : node->src[0];
            }
        }
        if (base && base->name[0] != '\0') {
            const size_t base_len = std::strlen(base->name);
            const size_t node_len = std::strlen(node->name);
            const size_t copy_base = std::min(base_len, static_cast<size_t>(GGML_MAX_NAME - 1));
            const size_t copy_node = std::min(node_len, static_cast<size_t>(GGML_MAX_NAME - 1) - copy_base);
            std::memcpy(buf, base->name, copy_base);
            std::memcpy(buf + copy_base, node->name, copy_node);
            buf[copy_base + copy_node] = '\0';
            return std::string_view(buf, copy_base + copy_node);
        }
    }
    return std::string_view(node->name);
}
