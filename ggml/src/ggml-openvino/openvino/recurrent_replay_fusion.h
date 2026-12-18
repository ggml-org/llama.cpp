#pragma once
#include "../ggml-decoder.h"
#include "node_context.h"

#include <set>
#include <string_view>

namespace ov::recurrent_replay {
struct ActiveReplayInputs;
}

namespace ov::frontend::ggml {
inline constexpr std::string_view replay_bank_input_prefix = "__ggml_replay_input_";
inline constexpr std::string_view replay_cache_rows_prefix = "__ggml_replay_rows_";

bool gdn_replay_pair_supported();

namespace op {
OutputVector translate_recurrent_gated_delta_net_replay(const NodeContext & context,
                                                        const OutputVector & banks,
                                                        const recurrent_replay::ActiveReplayInputs & active,
                                                        bool use_gdn_pair);
}

class RecurrentReplayFusion {
public:
    RecurrentReplayFusion(const std::shared_ptr<GgmlDecoder> &, const std::shared_ptr<TensorMap> &);
    OutputVector translate(int index, const NodeContext & context, ParameterVector & params);

    const std::map<std::string, Output<Node>> & updated_banks() const { return m_updated_banks; }
private:
    struct Group {
        int compute = -1;
        bool conv = false;
        const ggml_tensor * current = nullptr;
        std::vector<const ggml_tensor *> banks;
        std::set<const ggml_tensor *> consumed;
    };

    std::shared_ptr<TensorMap> m_tensors;
    const ggml_cgraph * m_graph = nullptr;
    std::vector<Group> m_groups;
    std::map<int, size_t> m_nodes;
    std::map<std::string, Output<Node>> m_updated_banks;
};
}  // namespace ov::frontend::ggml
