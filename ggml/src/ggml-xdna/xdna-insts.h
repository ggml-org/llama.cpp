#pragma once

// NPU firmware transaction stream encoder and shim DMA descriptor/queue scheduler for AIE2P tiles.

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// where a tile is in the array: row 0 holds the shim tiles, row 1 the memory tiles and the rest the core tiles
struct xdna_tile {
    uint8_t column = 0;
    uint8_t row    = 0;
};

// direction of a DMA channel, with the numbers the firmware uses for it
enum xdna_direction : uint32_t {
    XDNA_DIRECTION_TO_MEMORY =
        0,  // from the streams of the array into memory: in a shim tile, into a buffer of the host
    XDNA_DIRECTION_FROM_MEMORY =
        1,  // from memory into the streams of the array: in a shim tile, from a buffer of the host
};

// One instruction stream being written.
class xdna_instructions {
  public:
    xdna_instructions();

    // the register reg_addr of tile takes value
    void write_reg(xdna_tile tile, uint32_t reg_addr, uint32_t value);
    // the bits of mask of the register take the ones of value
    void mask_write(xdna_tile tile, uint32_t reg_addr, uint32_t value, uint32_t mask);
    // waits until the bits of mask of the register are the ones of value
    void mask_poll(xdna_tile tile, uint32_t reg_addr, uint32_t value, uint32_t mask);
    // count consecutive registers, from reg_addr on, take the values of values
    void block_write(xdna_tile tile, uint32_t reg_addr, const uint32_t * values, size_t count);
    // the register takes the address of the buffer number buffer of the command, plus offset bytes
    void patch_address(xdna_tile tile, uint32_t reg_addr, uint32_t buffer, uint64_t offset);
    // waits for the token that a channel issues when it ends a task that asked for one
    void sync(xdna_tile tile, xdna_direction direction, uint32_t channel);

    // pre-allocates room for at least words 32-bit words to avoid reallocations on large streams
    void reserve(size_t words);

    // The stream, with its header. columns, rows and memory_rows describe the array it is for.
    std::vector<uint32_t> finish(uint32_t columns, uint32_t rows, uint32_t memory_rows) const;
    void finish_into(uint32_t columns, uint32_t rows, uint32_t memory_rows, std::vector<uint32_t> & stream);

  private:
    std::vector<uint32_t> words_arr;     // the operations, with room for the header at the front
    uint32_t              n_operations;  // how many there are
};

// times the queue of a channel of a shim tile can repeat one transfer
const uint32_t XDNA_SHIM_REPEAT_MAX = 256;

// limits of the patterns of a buffer descriptor of a shim tile: sizes of the two inner dimensions, iterations and
// strides (in 32-bit words)
const uint32_t XDNA_SHIM_SIZE_MAX       = 1023;
const uint32_t XDNA_SHIM_ITERATIONS_MAX = 64;
const uint32_t XDNA_SHIM_STRIDE_MAX     = 1u << 20;

// Shim DMA transfer descriptor (contiguous byte transfer when sizes[0] == 0, or 3D word-strided pattern with iterations).
struct xdna_shim_transfer {
    uint8_t        column           = 0;  // the shim tile
    xdna_direction direction        = XDNA_DIRECTION_FROM_MEMORY;
    uint8_t        channel          = 0;
    uint32_t       buffer           = 0;      // which buffer of the command
    uint64_t       offset           = 0;      // bytes from its start
    uint64_t       bytes            = 0;      // a multiple of 4; with iterations, the bytes of one iteration
    uint32_t       repeat           = 1;      // times the same bytes go (1 with iterations above 1)
    bool           token            = false;  // whether its end can be waited for
    uint32_t       sizes[2]         = { 0, 0 };
    uint32_t       strides[3]       = { 1, 1, 1 };
    uint32_t       iterations       = 1;
    uint32_t       iteration_stride = 1;
};

// A transfer that has a buffer descriptor, queued or not yet.
struct xdna_shim_task {
    uint8_t        column     = 0;
    xdna_direction direction  = XDNA_DIRECTION_FROM_MEMORY;
    uint8_t        channel    = 0;
    uint8_t        descriptor = 0;  // the buffer descriptor it holds
    bool           token      = false;
    uint32_t       runs       = 1;  // times the queue runs the descriptor
};

// Tracks the 16 shared buffer descriptors per shim tile and 4-entry channel queues, inserting completion waits before queue overflow.
class xdna_shim_dma {
  public:
    xdna_shim_dma(xdna_instructions & in_instructions, uint32_t columns);

    // Queues a transfer. False, with the reason in error, when it cannot be: no descriptor left, bad sizes.
    bool     push(const xdna_shim_transfer & transfer, xdna_shim_task & task, std::string & error);
    // The same in two steps: prepare writes the buffer descriptor of the transfer and start queues it, so that the
    // descriptors can be written while the array still works on what was queued before.
    bool     prepare(const xdna_shim_transfer & transfer, xdna_shim_task & task, std::string & error);
    void     start(const xdna_shim_task & task);
    // waits for the end of a task that was queued with a token
    void     await(const xdna_shim_task & task);
    // Every task queued on a channel is known to have ended, as the caller knows that what it fed was waited for: the
    // next pushes need not wait for room in its queue.
    void     settle(uint8_t column, xdna_direction direction, uint8_t channel);
    // gives the descriptor of a task back
    void     release(const xdna_shim_task & task);
    // the buffer descriptors of a shim tile that are free
    uint32_t count_free_descriptors(uint8_t column) const;

  private:
    // what is known about the queue of a channel: its pushes not known to have ended, oldest first
    struct xdna_queue {
        std::vector<bool> pushes;  // true: the push issues a token
        bool              unknown_tokens = false;
    };

    xdna_queue & get_queue(uint8_t column, xdna_direction direction, uint8_t channel);

    xdna_instructions &     instructions;
    std::vector<uint16_t>   free_descriptors;  // per shim tile, one bit per descriptor
    std::vector<xdna_queue> queues;            // per shim tile, direction and channel
};
