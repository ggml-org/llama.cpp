#pragma once

#include "../ggml-decoder.h"
#include "node_context.h"

#include <set>

namespace ov::frontend::ggml {
int64_t compact_recurrent_slot_begin(const GgmlOvDecoder & decoder);

class RecurrentStateRows {
public:
    RecurrentStateRows(const std::shared_ptr<GgmlDecoder> & decoder,
                       const TensorMap & tensors,
                       ParameterVector & params,
                       const std::set<std::string> & paged_banks);
    OutputVector translate(int index, const NodeContext & context);

    const std::map<std::string, Output<Node>> & updated_banks() const { return m_updated_banks; }

private:
    struct Group {
        std::string bank_name;
        std::string concat_name;
        Output<Node> bank;
        Output<Node> history;
        int read;
        int write;
        int64_t width;
        int64_t features;
    };

    const TensorMap & m_tensors;
    std::vector<Group> m_groups;
    std::map<int, size_t> m_nodes;
    std::map<std::string, Output<Node>> m_updated_banks;
};
}  // namespace ov::frontend::ggml
