#pragma once

// tape-follow-cell (B70-C30 / C33): when llama_memory_recurrent::tape_follow_tail may move a device
// checkpoint's save_cell to the sequence's current tail cell. A pure function, header only, so that the model-free
// unit test (test-server-component) can check it against the cell state the box logged (B70-R42).
//
// find_slot's "gather and re-order" swaps cell metadata so that a ubatch's sequences sit in contiguous cells; when the
// tails are not in ascending order this moves the tail of a sequence that is not in the ubatch (or of a ubatch member
// before its own state is written). The device checkpoint rows are indexed by seq_id, not by cell, so the saved state
// stays valid; the move is followed only when the new tail cell holds the sequence alone, has no pending copy from
// another cell (src unset or itself) and the sequence has no rollback plane selected (rs_idx 0).

#include <cstddef>
#include <cstdint>

struct llama_tape_follow_gate_in {
    bool     follow       = true;  // LLAMA_SPEC_TAPE_FOLLOW_CELL unset or != 0
    int32_t  tail         = -1;    // cells[seq_id].tail now
    uint32_t size         = 0;     // number of recurrent cells
    size_t   tail_n_seq   = 0;     // cells[tail].seq_id.size()
    bool     tail_has_seq = false; // cells[tail].has_seq_id(seq_id)
    int32_t  tail_src     = -1;    // cells[tail].src
    uint32_t rs_idx       = 0;     // rs_idx[seq_id]
};

// true = save_cell may follow the tail (the caller has already handled tail == save_cell)
static inline bool llama_tape_follow_ok(const llama_tape_follow_gate_in & g) {
    return g.follow && g.tail >= 0 && (uint32_t) g.tail < g.size && g.tail_n_seq == 1 && g.tail_has_seq &&
           (g.tail_src < 0 || g.tail_src == g.tail) && g.rs_idx == 0;
}
