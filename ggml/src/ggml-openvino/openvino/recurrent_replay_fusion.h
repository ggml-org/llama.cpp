#pragma once
#include "../ggml-decoder.h"
#include "node_context.h"

#include <set>
#include <string_view>

namespace ov::recurrent_replay {
enum class BankWriteback;
struct ActiveReplayInputs;
}

namespace ov::frontend::ggml {
// Assign variables with this prefix opt a caller-owned remote bank into writable-input fusion.
inline constexpr std::string_view replay_cache_state_prefix = "__ggml_replay_cache_";
inline constexpr std::string_view replay_bank_input_prefix = "__ggml_replay_input_";
inline constexpr std::string_view replay_cache_rows_prefix = "__ggml_replay_rows_";
inline constexpr std::string_view replay_state_rows_prefix = "__ggml_replay_state_rows_";

bool can_write_replay_bank_rows(const ggml_tensor * bank, const std::string & device);

namespace op {
OutputVector translate_recurrent_gated_delta_net_replay(const NodeContext & context, const OutputVector & banks,
                                                       recurrent_replay::BankWriteback writeback,
                                                       const recurrent_replay::ActiveReplayInputs & active);
}

class RecurrentReplayFusion {
public:
    struct BankUpdate {
        Output<Node> value;
        std::string_view result_prefix;
    };

    RecurrentReplayFusion(const std::shared_ptr<GgmlDecoder> &, const std::shared_ptr<TensorMap> &);
    OutputVector translate(int index, const NodeContext & context, ParameterVector & params);

    const std::map<std::string, BankUpdate> & updated_banks() const { return m_updated_banks; }
private:
    struct Group {
        int compute = -1;
        bool conv = false;
        recurrent_replay::BankWriteback writeback{};
        const ggml_tensor * current = nullptr;
        std::vector<const ggml_tensor *> banks;
        std::set<const ggml_tensor *> consumed;
    };

    std::shared_ptr<GgmlDecoder> m_decoder;
    std::shared_ptr<TensorMap> m_tensors;
    const ggml_cgraph * m_graph = nullptr;
    std::vector<Group> m_groups;
    std::map<int, size_t> m_nodes;
    std::map<std::string, BankUpdate> m_updated_banks;
};
}  // namespace ov::frontend::ggml
