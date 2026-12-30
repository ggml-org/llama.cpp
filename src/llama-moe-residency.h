#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

struct llama_model;

// bounded resident cache for mmap-backed MoE expert weights, meant for machines where the experts do not fit in RAM
// keeps the hottest experts pinned in RAM within a fixed budget and releases the cold ones back to the OS,
// the released experts stream again from the GGUF file on the next access
class llama_moe_residency {
public:
    llama_moe_residency(const llama_model & model, size_t budget, const char * usage_file = nullptr);
    ~llama_moe_residency();

    llama_moe_residency(const llama_moe_residency &) = delete;
    llama_moe_residency & operator=(const llama_moe_residency &) = delete;

    // record that these experts of layer il were used in this turn
    // used by the MoE cache copy callback to build a usage histogram for persistence
    void record_usage(int32_t il, const int32_t * ids, size_t n);

    // sample the resident experts, pin the hot ones and release the cold ones to hold the budget
    // called after each graph compute, rate limited inside
    void update();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

// page rounding for the expert slices, kept here so tests can cover it
namespace llama_moe_residency_detail {
    // madvise needs a fully covered page range, round inward so neighbor slices stay untouched
    inline uintptr_t page_in_start(uintptr_t addr, uintptr_t page) { return (addr + page - 1) & ~(page - 1); }
    inline uintptr_t page_in_last (uintptr_t addr, uintptr_t size, uintptr_t page) { return (addr + size) & ~(page - 1); }
    // mincore counts every page the slice touches, round outward
    inline uintptr_t page_out_start(uintptr_t addr, uintptr_t page) { return addr & ~(page - 1); }
    inline uintptr_t page_out_last (uintptr_t addr, uintptr_t size, uintptr_t page) { return (addr + size + page - 1) & ~(page - 1); }
}
