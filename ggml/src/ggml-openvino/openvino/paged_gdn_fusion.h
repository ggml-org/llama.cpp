#pragma once
#include "../ggml-decoder.h"
#include "node_context.h"

#include <map>
#include <set>
#include <string>
#include <vector>

namespace ov::frontend::ggml {
// A plain GATED_DELTA_NET whose state is one cache row per sequence runs as a PagedGatedDeltaNet that updates the
// remote cache bank in place, so the bank is not a model output (see ggml_openvino_paged_gdn_enabled()).
struct PagedGdnGroup {
    int compute = -1;
    int write = -1;
    const ggml_tensor * bank = nullptr;
    // moves of the bank before the GDN, done by prepare_paged_gdn_banks: the reset and the s_copy row map
    const ggml_tensor * reset = nullptr;
    const ggml_tensor * copy = nullptr;
};

bool paged_gdn_enabled(const GgmlOvDecoder & decoder);
std::vector<PagedGdnGroup> find_paged_gdn_groups(const ggml_cgraph * graph);

struct PagedGdnBanks {
    std::vector<std::string> names;
    bool shared_row_map = false;
};

PagedGdnBanks get_paged_gdn_banks(const GgmlOvDecoder & decoder,
                                  const std::vector<std::string> & inputs,
                                  const std::vector<std::string> & outputs);
void prepare_paged_gdn_banks(const GgmlOvDecoder & decoder, const std::vector<std::string> & banks);

class PagedGdnFusion {
public:
    PagedGdnFusion(const std::shared_ptr<GgmlDecoder> &, const std::shared_ptr<TensorMap> &);
    OutputVector translate(int index, const NodeContext & context);

    const std::set<std::string> & inplace_banks() const { return m_banks; }
private:
    struct Group {
        int compute = -1;
        Output<Node> table;
        Output<Node> head;
    };

    std::vector<Group> m_groups;
    std::map<int, size_t> m_nodes;
    std::set<std::string> m_banks;
};
}  // namespace ov::frontend::ggml
