#pragma once

#include "ggml-decoder.h"
#include "ggml-impl.h"
#include "ggml-openvino-extra.h"
#include "ggml-openvino.h"
#include "model-cache.h"
#include "openvino/paged_gdn_fusion.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <openvino/runtime/core.hpp>
#include <openvino/runtime/infer_request.hpp>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

// Cache key for a translated/compiled graph. Node count plus the two end node names identify a
// graph during inference, where the same few graphs repeat for the whole session. The model inputs
// and outputs take their names from the tensors, so a hash of all node and leaf names is included. The list of
// external input names below tells those apart more precisely, but it walks every node and every
// src slot, so it is built only when GGML_OPENVINO_FULL_GRAPH_KEY is set. Sampler row names are
// always included, along with weight allocation generations. Static or unqualified image graphs
// also include input shapes. Op tests run many small graphs that can share a node count and end
// names, and need the full key.
struct graph_key {
    int n_nodes;
    int n_leaves;
    std::string first_node_name;
    std::string last_node_name;
    // External source descriptors, sampler row names and image shapes.
    std::vector<std::string> input_srcs;
    // Process-local identities used only by the private cache key.
    std::vector<size_t> weight_buffer_ids;
    // ggml names an unnamed node by its graph index (node_<n>), so these names can differ between graphs with the same ends.
    size_t names_hash = 0;
    // Constant operator parameters, for example the scale of a LoRA adapter, which llama-server can change for each request.
    size_t params_hash = 0;
    // Token count that the shapes of split inputs leave out, 0 if they hold no token count. Not part of the comparison, see decoder_runtime_ctx::fixed_tokens.
    int64_t split_tokens = 0;
    // A graph with one token and split inputs, see ov_runtime_context::use_prompt_key_locked(). Not part of the comparison.
    bool one_split_token = false;
    // The graph reads the result of another graph through a view without an op (whisper.cpp). Derived from the graph, not compared.
    bool reads_other_graph = false;

    graph_key(const ggml_cgraph * cgraph, bool is_static, bool include_inputs = false, bool dynamic_vision = false) :
        n_nodes(cgraph->n_nodes), n_leaves(cgraph->n_leafs) {
        char cname_buf[GGML_MAX_NAME];
        if (n_nodes > 0) {
            first_node_name = std::string(ggml_openvino_canonical_node_name(cgraph->nodes[0], cname_buf));
            last_node_name = std::string(ggml_openvino_canonical_node_name(cgraph->nodes[n_nodes - 1], cname_buf));
        }

        std::vector<const ggml_tensor *> graph_nodes(cgraph->nodes, cgraph->nodes + cgraph->n_nodes);
        std::sort(graph_nodes.begin(), graph_nodes.end());

        std::unordered_set<ggml_backend_buffer_t> weight_buffers;
        std::unordered_set<const ggml_tensor *> recorded_inp_raw;
        std::unordered_set<const ggml_tensor *> dynamic_activation_inputs;
        std::vector<std::pair<size_t, const ggml_tensor *>> external_inputs;
        int64_t n_tokens = 0;
        auto add_bytes = [](size_t & hash, std::string_view bytes) {
            hash ^= std::hash<std::string_view>{}(bytes) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        };
        for (int i = 0; i < n_leaves; ++i) {
            add_bytes(names_hash, cgraph->leafs[i]->name);
        }
        for (int i = 0; i < n_nodes; ++i) {
            const auto * node = cgraph->nodes[i];
            add_bytes(names_hash, ggml_openvino_canonical_node_name(node, cname_buf));
            add_bytes(params_hash, {reinterpret_cast<const char *>(node->op_params),
                                    ggml_openvino_n_constant_op_params(node) * sizeof(node->op_params[0])});
            if (!is_static && node->op == GGML_OP_ROPE) {
                n_tokens = node->src[1]->ne[0] / GgmlOvDecoder::get_inp_pos_n_planes(node);
            }
            // A later model load may use the same graph names and shapes but new
            // weights. Allocation generations survive pointer reuse, whereas
            // the lightweight topology key alone would select stale Constants.
            for (const auto * src : node->src) {
                if (!src) {
                    continue;
                }
                const auto * root = src->view_src ? src->view_src : src;
                if (!dynamic_vision && (root->flags & GGML_TENSOR_FLAG_INPUT) &&
                    std::strcmp(root->name, "inp_raw") == 0 && recorded_inp_raw.insert(root).second) {
                    std::string shape = "inp_raw:";
                    for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
                        shape += ":" + std::to_string(root->ne[dim]);
                    }
                    input_srcs.push_back(std::move(shape));
                }
                const auto buffer = root->buffer;
                if (buffer && buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
                    weight_buffers.insert(buffer).second) {
                    const auto id = ggml_backend_openvino_buffer_get_ctx_id(buffer);
                    if (id != 0) {
                        weight_buffer_ids.push_back(id);
                    }
                }
                // A LoRA adapter is not in a weight buffer, and another adapter can have the same tensor names. Its rank is part of the input shapes, and its quantized tensors and its experts are constants.
                if ((node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID || node->op == GGML_OP_GET_ROWS) &&
                    src == node->src[0] && src->op == GGML_OP_NONE && buffer &&
                    buffer->usage == GGML_BACKEND_BUFFER_USAGE_ANY) {
                    add_bytes(params_hash, {reinterpret_cast<const char *>(src->ne), sizeof(src->ne)});
                    if (ggml_is_quantized(src->type) || node->op == GGML_OP_MUL_MAT_ID) {
                        // a host buffer has no id, so use the address
                        size_t id = ggml_backend_openvino_buffer_get_ctx_id(buffer);
                        id = id != 0 ? id : reinterpret_cast<size_t>(src->data);
                        add_bytes(params_hash, {reinterpret_cast<const char *>(&id), sizeof(id)});
                    }
                }
                // whisper.cpp passes the result of one graph to the next one this way (ggml_view_tensor).
                const bool is_leaf_view = src->op == GGML_OP_NONE && src->view_src != nullptr;
                if ((src->op != GGML_OP_NONE || is_leaf_view || strchr(src->name, '#') != nullptr) &&
                    !std::binary_search(graph_nodes.begin(), graph_nodes.end(), src) &&
                    !(buffer && buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS)) {
                    reads_other_graph = reads_other_graph || is_leaf_view;
                    external_inputs.emplace_back(input_srcs.size(), src);
                    input_srcs.emplace_back();
                    if (!is_static && GgmlOvDecoder::is_dynamic_embedding_input(src, node)) {
                        dynamic_activation_inputs.insert(src);
                    }
                }
            }
            // The inputs for whisper's flat K and V depend on the kind of their buffer (pre-transposed kv_heads vs raw rows).
            if (node->op == GGML_OP_FLASH_ATTN_EXT) {
                for (const auto * src : {node->src[1], node->src[2]}) {
                    const auto * buf = src->view_src;
                    if (buf != nullptr && ggml_n_dims(buf) == 1 && !GgmlOvDecoder::can_keep_kv_heads(buf)) {
                        input_srcs.push_back("flat_kv_rows_" + std::to_string(i));
                    }
                }
            } else if (node->op == GGML_OP_MUL_MAT && node->src[0] != nullptr && node->src[0]->view_src != nullptr) {
                const auto * buf = node->src[0]->view_src;
                if (ggml_n_dims(buf) == 1 && !GgmlOvDecoder::can_keep_kv_heads(buf)) {
                    input_srcs.push_back("flat_kv_rows_" + std::to_string(i));
                }
            }
            if (GgmlOvDecoder::is_sampling_view(node)) {
                input_srcs.push_back("sampling_row_" + std::string(node->name) + "#n" + std::to_string(i));
            }
            // The output set is part of the model (one Result per output). Enabling outputs on an existing graph,
            // e.g. llama_set_embeddings_layer_inp() for a DFlash/DSpark drafter, changes only the flags.
            if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
                input_srcs.push_back("output_" + std::string(node->name) + "#n" + std::to_string(i));
            }
            // Qualified vision graphs reuse a fixed model configuration; only spatial sizes vary.
            // Static or unqualified image graphs keep their full input shape in the key.
            if (!dynamic_vision && (node->op == GGML_OP_CONV_2D || node->op == GGML_OP_CONV_2D_DW ||
                 node->op == GGML_OP_IM2COL) && node->src[1] != nullptr) {
                const auto * input = node->src[1];
                const auto * root = input->view_src ? input->view_src : input;
                // Gemma4 normalizes image pixels with SCALE before patch extraction.
                while (root->op == GGML_OP_SCALE && root->src[0]) {
                    root = root->src[0]->view_src ? root->src[0]->view_src : root->src[0];
                }
                if (root->flags & GGML_TENSOR_FLAG_INPUT) {
                    std::string shape = "image_input_" + std::to_string(i) + ":" + root->name;
                    for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
                        shape += ":" + std::to_string(root->ne[dim]);
                    }
                    input_srcs.push_back(std::move(shape));
                }
            }
            // On the static path, flat cross-attention KV slices (e.g. Whisper kv_cross) bake audio_ctx into
            // Parameter shapes (both -fa FLASH_ATTN_EXT and -nfa unfused MUL_MAT -> SOFT_MAX).
            if (is_static) {
                const ggml_tensor * cross_k_view = nullptr;
                if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[3] == nullptr) {
                    cross_k_view = node->src[1];
                } else if (node->op == GGML_OP_SOFT_MAX && node->src[1] == nullptr && node->src[0] != nullptr &&
                           node->src[0]->op == GGML_OP_MUL_MAT) {
                    cross_k_view = node->src[0]->src[0];
                }
                if (cross_k_view != nullptr && cross_k_view->op == GGML_OP_VIEW && cross_k_view->view_src != nullptr) {
                    const auto * base = cross_k_view->view_src;
                    if (base->op == GGML_OP_NONE && base->view_src == nullptr && base->ne[1] == 1 &&
                        base->ne[2] == 1 && base->ne[3] == 1) {
                        const std::string tag = "flat_kv_cross:" + std::to_string(cross_k_view->ne[1]);
                        if (std::find(input_srcs.begin(), input_srcs.end(), tag) == input_srcs.end()) {
                            input_srcs.push_back(tag);
                        }
                    }
                }
            }
        }

        // The decoder marks the token axis of external embedding inputs dynamic for all their consumers.
        // The other inputs leave out the token count too, so prompts of different lengths share a model.
        // The dims of size 1 do not tell which one is the token dim, so one token keeps its own key.
        one_split_token = n_tokens == 1 && !external_inputs.empty();
        for (const auto & [index, src] : external_inputs) {
            const bool dynamic_tokens = dynamic_activation_inputs.count(src) != 0;
            // Other dims can have the size of the token dim, e.g. the used experts in [n_embd, n_expert_used, n_tokens]. The token dim is the last one.
            int token_dim = 0;
            for (int dim = 1; dim < GGML_MAX_DIMS && n_tokens > 1; ++dim) {
                if (src->ne[dim] == n_tokens) {
                    token_dim = dim;
                    split_tokens = n_tokens;
                }
            }
            std::string shape = std::string("split_input_") + src->name;
            for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
                const bool is_token_dim = dim > 0 && (dim == token_dim || (dim == 1 && dynamic_tokens));
                shape += ":" + std::to_string(is_token_dim ? -1 : src->ne[dim]);
            }
            input_srcs[index] = std::move(shape);
        }

        static const bool full_key = ggml_openvino_getenv_int("GGML_OPENVINO_FULL_GRAPH_KEY") != 0;
        if (!full_key && !include_inputs) {
            return;
        }

        std::unordered_set<const ggml_tensor *> node_set;
        node_set.reserve(cgraph->n_nodes);
        for (int i = 0; i < cgraph->n_nodes; i++) {
            node_set.insert(cgraph->nodes[i]);
        }

        for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
            const ggml_tensor * node = cgraph->nodes[node_idx];
            for (int src_idx = 0; src_idx < GGML_MAX_SRC; src_idx++) {
                const ggml_tensor * src = node->src[src_idx];
                if (src == nullptr || src->buffer == nullptr || node_set.count(src) || src->buffer->usage == GGML_BACKEND_BUFFER_USAGE_WEIGHTS) {
                    continue;
                }
                input_srcs.push_back(GgmlOvDecoder::get_tensor_name(cgraph, src) + ":" + std::to_string(src_idx) +
                                          ":" + GgmlOvDecoder::compute_op_type(node));
            }
        }
    }

    bool operator==(const graph_key & other) const {
        return params_hash == other.params_hash && same_except_params(other);
    }

    bool same_except_params(const graph_key & other) const {
        return n_nodes == other.n_nodes && n_leaves == other.n_leaves &&
               first_node_name == other.first_node_name &&
               last_node_name == other.last_node_name && input_srcs == other.input_srcs &&
               weight_buffer_ids == other.weight_buffer_ids && names_hash == other.names_hash;
    }

    // Can a model converted from this graph, a prompt with split inputs, run the one-token graph `one`?
    bool runs_one_token(const graph_key & one) const {
        return split_tokens > 1 && names_hash == one.names_hash && params_hash == one.params_hash &&
               n_nodes == one.n_nodes && n_leaves == one.n_leaves && first_node_name == one.first_node_name &&
               last_node_name == one.last_node_name && weight_buffer_ids == one.weight_buffer_ids &&
               std::equal(input_srcs.begin(), input_srcs.end(), one.input_srcs.begin(), one.input_srcs.end(),
                          [](const std::string & any, const std::string & src) {
                              // a dim of any token count (-1) stands for the one token (1)
                              size_t i = 0;
                              size_t j = 0;
                              while (i < any.size() && j < src.size()) {
                                  if (any[i] == '-' && src[j] == '1') {
                                      i++;
                                  } else if (any[i++] != src[j++]) {
                                      return false;
                                  }
                              }
                              return i == any.size() && j == src.size();
                          });
    }
};

struct graph_key_hash {
    size_t operator()(const graph_key & key) const {
        size_t hash = std::hash<int>{}(key.n_nodes);
        hash ^= std::hash<int>{}(key.n_leaves) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        if (key.n_nodes > 0) {
            hash ^= std::hash<std::string>{}(key.first_node_name) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
            hash ^= std::hash<std::string>{}(key.last_node_name) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        for (const auto & s : key.input_srcs) {
            hash ^= std::hash<std::string>{}(s) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        for (const auto id : key.weight_buffer_ids) {
            hash ^= std::hash<size_t>{}(id) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        }
        hash ^= key.names_hash + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        hash ^= key.params_hash + 0x9e3779b9 + (hash << 6) + (hash >> 2);
        return hash;
    }
};

// One compiled model of a static graph: its phase, prefill chunk, KV window, SWA window and output count.
struct ov_static_variant_key {
    bool prefill = false;
    int prefill_chunk = 0;
    int attention_size = -1;
    int attention_size_swa = -1;
    int output_len = 1;

    bool operator<(const ov_static_variant_key & other) const {
        return std::tie(prefill, prefill_chunk, output_len, attention_size_swa, attention_size) <
               std::tie(other.prefill, other.prefill_chunk, other.output_len, other.attention_size_swa,
                        other.attention_size);
    }

    bool operator==(const ov_static_variant_key & other) const { return !(*this < other) && !(other < *this); }
};

struct ov_static_variant {
    ov::CompiledModel model;
    // Created on first use, so only the requests a run needs hold NPU memory.
    std::shared_ptr<ov::InferRequest> request;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    // the decode graph of a MoE model with GGML_OPENVINO_NPU_MOE_DEVICE_ROUTED
    bool device_routed = false;
};

struct decoder_runtime_ctx {
    decoder_runtime_ctx(std::shared_ptr<std::mutex> mutex) : mutex(std::move(mutex)) {}

    std::shared_ptr<std::mutex> mutex;
    std::shared_ptr<GgmlOvDecoder> ptr;
    // key of ptr's model in ov_compiled_model_cache, to drop it when the graph is converted again
    std::string shared_key;
    ov::frontend::ggml::PagedGdnBanks paged_gdn_banks;
    bool replay_state_alias_supported = false;

    // Dynamic path: the request of ptr's compiled model and the names of its inputs and outputs.
    std::shared_ptr<ov::InferRequest> infer_request;
    // The model runs only this token count, because a split input has a fixed shape. 0 for any count.
    int64_t fixed_tokens = 0;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;

    // Static path: the compiled models of this graph with their requests (ov_graph_compute_static).
    std::map<ov_static_variant_key, ov_static_variant> variants;
    // The prefill models only write the KV cache; logits come from one decode step (GGML_OPENVINO_KV_ONLY_PREFILL).
    bool kv_only_prefill = false;
    bool decode_unfold = false;
    uint64_t cache_base_extra = 0;
    // With a model cache, every window of a phase is exported (or imported) on the first call of that phase.
    bool prefill_prepared = false;
    bool decode_prepared = false;
    // NPU weightless bank: the weights file and NPUW bank of every blob of this graph, and the file's layout once
    // it is known in this process (new blobs resolve their weights through it).
    std::string weights_path;
    std::string weights_bank;
    std::shared_ptr<ggml_openvino_weights_layout> weights_layout;
};

struct ov_compiled_graph {
    ov::CompiledModel decode;
    std::vector<std::string> input_names;
    std::vector<std::string> output_names;
    bool replay_state_alias_supported = false;
};

// Only compilation and cache publication use this mutex. Requests, decoders and
// sequence state belong to individual backend contexts and never enter this cache.
struct ov_compiled_model_cache {
    std::mutex mutex;
    std::unordered_map<std::string, ov_compiled_graph> graphs;
    size_t backend_count = 0;
};

// Private to one backend instance. Only compiled_cache is shared with other
// instances; clearing these local caches cannot invalidate their requests.
struct ov_runtime_context {
    // Serializes calls on this backend only, not inference in other contexts.
    std::mutex execution_mutex;
    size_t profile_instance = 0;
    size_t profile_callback = 0;
    std::shared_ptr<ov_compiled_model_cache> compiled_cache;
    mutable std::mutex ctx_mutex;
    std::string device;
    bool stateful;
    // Static prefill chunk of this backend, set from its first graph, so all graphs of one model use the same size
    int prefill_chunk_size = 0;
    struct cache_slot {
        std::shared_ptr<decoder_runtime_ctx> ctx;
        std::list<graph_key>::iterator lru;
    };

    std::unordered_map<graph_key, cache_slot, graph_key_hash> decoder_cache;
    // LRU order of decoder_cache's keys, oldest (least recently used) at the front. A pipeline
    // that interleaves distinct graph shapes every call -- e.g. DFlash cycling target/draft/
    // injection graphs every round -- needs a slot per shape open at once; a single-entry cache
    // would evict and recompile all of them, every call, forever.
    std::list<graph_key> lru_keys;
    // A static entry can retain a full NPU encoder and its request for each image grid.
    static constexpr size_t max_static_graphs = 8;
    // On the dynamic path, -sm tensor needs 2 * n_layer + 1 fragments per device.
    static constexpr size_t max_dynamic_graphs = 256;
    // whisper.cpp's encoder and cross-attention graphs are compiled for one audio context length, each with its own copy of the weights. Keep the models of four lengths.
    static constexpr size_t max_graphs_reading_other = 8;
    // Graphs that differ only in constant operator parameters, for example in the scale of a LoRA adapter. Each compiled model holds its own copy of the weights. One for each of the four default slots of llama-server.
    static constexpr size_t max_graphs_other_params = 4;
    size_t stateful_kv_size;
    // cache hits since the last compile, see GGML_OPENVINO_RELEASE_WEIGHTS in ov_graph_compute_dynamic()
    size_t hits_since_compile = 0;
    std::map<std::string, std::string> kv_state_input_name_map;
    // compute-only copies of graphs that carry unselected ggml_build_forward_select() branches
    struct compute_graph {
        ggml_cgraph graph;
        std::vector<ggml_tensor *> nodes;
    };
    std::unordered_map<const ggml_cgraph *, compute_graph> compute_graphs;

    ov_runtime_context() : device("CPU"), stateful(false), stateful_kv_size(0) {}

    // Returns the entry of `key` and marks it as the most recently used, or nullptr when there is none.
    std::shared_ptr<decoder_runtime_ctx> find_locked(const graph_key & key) {
        auto it = decoder_cache.find(key);
        if (it == decoder_cache.end()) {
            return nullptr;
        }
        lru_keys.splice(lru_keys.end(), lru_keys, it->second.lru);
        return it->second.ctx;
    }

    // A one-token graph of a split model takes the key of the prompt graph, so both run on one compiled model and the device holds the weights once.
    void use_prompt_key_locked(graph_key & key) const {
        if (!key.one_split_token) {
            return;
        }
        for (const auto & [prompt, slot] : decoder_cache) {
            if (slot.ctx->fixed_tokens == 0 && prompt.runs_one_token(key)) {
                key = prompt;
                key.split_tokens = 0;
                return;
            }
        }
    }

    // Adds a new entry for `key`. A full cache first drops the graph shape that has gone longest unused.
    std::shared_ptr<decoder_runtime_ctx> add_locked(const graph_key & key, bool is_static) {
        const auto drop = [this](std::list<graph_key>::iterator oldest) {
            const auto slot = decoder_cache.find(*oldest);
            {
                // the shared cache would keep the compiled model alive
                std::lock_guard<std::mutex> lock(compiled_cache->mutex);
                compiled_cache->graphs.erase(slot->second.ctx->shared_key);
            }
            decoder_cache.erase(slot);
            lru_keys.erase(oldest);
        };
        const size_t limit = is_static ? max_static_graphs : max_dynamic_graphs;
        while (!lru_keys.empty() && decoder_cache.size() >= limit) {
            drop(lru_keys.begin());
        }
        const auto same_kind = [&key](const graph_key & k) {
            return key.reads_other_graph ? k.reads_other_graph : k.same_except_params(key);
        };
        const size_t max_same_kind = key.reads_other_graph ? max_graphs_reading_other : max_graphs_other_params;
        while (std::count_if(lru_keys.begin(), lru_keys.end(), same_kind) >= (ptrdiff_t) max_same_kind) {
            drop(std::find_if(lru_keys.begin(), lru_keys.end(), same_kind));
        }
        auto ctx = std::make_shared<decoder_runtime_ctx>(std::make_shared<std::mutex>());
        lru_keys.push_back(key);
        decoder_cache.insert_or_assign(key, cache_slot{ctx, std::prev(lru_keys.end())});
        return ctx;
    }

    void clear_caches_locked() {
        decoder_cache.clear();
        lru_keys.clear();
        kv_state_input_name_map.clear();
        stateful_kv_size = 0;
    }

    void clear_caches() {
        std::lock_guard<std::mutex> lock(ctx_mutex);
        clear_caches_locked();
    }
};

enum ggml_status ov_graph_compute(struct ggml_cgraph * cgraph, ggml_backend_t backend);

void print_input_tensor_info(const std::string & name, const ov::Tensor & tensor);

void print_output_tensor_info(const std::string & name, const ov::Tensor & tensor, const void * output_dst);

template <typename T>
std::vector<T> pad_input(const T * data,
                         size_t rows,
                         size_t cols,
                         size_t padded_rows,
                         size_t padded_cols,
                         T pad_value) {
    std::vector<T> padded(padded_rows * padded_cols, pad_value);

    for (size_t i = 0; i < std::min(rows, padded_rows); ++i) {
        for (size_t j = 0; j < std::min(cols, padded_cols); ++j) {
            padded[i * padded_cols + j] = data[i * cols + j];
        }
    }

    return padded;
}

const ggml_tensor * find_inp_pos_tensor(struct ggml_cgraph * cgraph);  // nullptr when the graph has none

const ggml_tensor * get_inp_pos_tensor(struct ggml_cgraph * cgraph);

int64_t get_inp_pos_n_tokens(struct ggml_cgraph * cgraph, const ggml_tensor * inp_pos);

bool get_is_prefill(struct ggml_cgraph * cgraph, const ggml_tensor * inp_pos);

bool is_naive(struct ggml_cgraph * cgraph, bool is_static);

/**
 * @brief Heuristically checks whether the given computation graph is a split-model fragment.
 * @param cgraph Pointer to the GGML computation graph to analyze.
 * @return true if the graph is identified as split; otherwise false.
 */
bool is_model_splitted(struct ggml_cgraph * cgraph);
