#include "xdna-insts.h"

namespace {

// operations of the transaction format of the firmware
const uint32_t XDNA_OP_WRITE       = 0;
const uint32_t XDNA_OP_BLOCK_WRITE = 1;
const uint32_t XDNA_OP_MASK_WRITE  = 3;
const uint32_t XDNA_OP_MASK_POLL   = 4;
const uint32_t XDNA_OP_SYNC        = 128;
const uint32_t XDNA_OP_PATCH       = 129;

const size_t   XDNA_HEADER_WORDS      = 4;
const uint32_t XDNA_DEVICE_GENERATION = 4;  // the NPU of AIE2P (npu2 of mlir-aie)
const uint32_t XDNA_VERSION_MAJOR     = 0;
const uint32_t XDNA_VERSION_MINOR     = 1;

// an address holds the column, the row and the register of the tile
const uint32_t XDNA_COLUMN_SHIFT = 25;
const uint32_t XDNA_ROW_SHIFT    = 20;

// DMA of a shim tile of AIE2P
const uint32_t XDNA_SHIM_DESCRIPTORS         = 16;       // buffer descriptors of a tile
const uint32_t XDNA_SHIM_DESCRIPTOR_BASE     = 0x1d000;  // registers of the first one
const uint32_t XDNA_SHIM_DESCRIPTOR_STEP     = 0x20;     // and bytes to the next
const uint32_t XDNA_SHIM_DESCRIPTOR_WORDS    = 8;
const uint32_t XDNA_SHIM_CHANNELS            = 2;        // per direction
const uint32_t XDNA_SHIM_CONTROL_TO_MEMORY   = 0x1d200;  // control register of channel 0; the queue is 4 bytes after it
const uint32_t XDNA_SHIM_CONTROL_FROM_MEMORY = 0x1d210;
const uint32_t XDNA_SHIM_CHANNEL_STEP        = 8;
const uint32_t XDNA_SHIM_STATUS_TO_MEMORY    = 0x1d220;  // status register of channel 0
const uint32_t XDNA_SHIM_STATUS_FROM_MEMORY  = 0x1d228;
const uint32_t XDNA_SHIM_STATUS_STEP         = 4;
const uint32_t XDNA_QUEUE_DEPTH              = 4;           // tasks a channel holds
const uint32_t XDNA_QUEUE_FULL_BIT           = 0x00400000;  // of the status register: 4 tasks queued
const uint32_t XDNA_QUEUE_TOKEN_BIT          = 0x80000000;  // of a push: issue a token at the end of the task
const uint32_t XDNA_QUEUE_REPEAT_SHIFT       = 16;
const uint32_t XDNA_SHIM_SIZE_SHIFT          = 20;          // of words 3, 4 and 6 of a descriptor: sizes and iterations
const uint32_t XDNA_CONTROLLER_MASK          = 0x00001f00;  // of the control register: who gets the tokens
const uint32_t XDNA_CONTROLLER_VALUE         = 0x00000f00;

// words 2 to 7 of a buffer descriptor of a transfer of consecutive bytes
const uint32_t XDNA_DESCRIPTOR_BURST = 0xc0000000;  // word 4: the longest bursts
const uint32_t XDNA_DESCRIPTOR_CACHE = 0x02000000;  // word 5
const uint32_t XDNA_DESCRIPTOR_VALID = 0x02000000;  // word 7: the descriptor is valid and has no successor

uint32_t xdna_insts_address(xdna_tile tile, uint32_t reg_addr) {
    return (uint32_t(tile.column) << XDNA_COLUMN_SHIFT) | (uint32_t(tile.row) << XDNA_ROW_SHIFT) | reg_addr;
}

}  // namespace

xdna_instructions::xdna_instructions() : words_arr(XDNA_HEADER_WORDS, 0), n_operations(0) {}

void xdna_instructions::reserve(size_t words) {
    words_arr.reserve(XDNA_HEADER_WORDS + words);
}

void xdna_instructions::write_reg(xdna_tile tile, uint32_t reg_addr, uint32_t value) {
    const uint32_t operation[6] = {
        XDNA_OP_WRITE, 0, xdna_insts_address(tile, reg_addr), 0, value, 6 * sizeof(uint32_t)
    };
    words_arr.insert(words_arr.end(), operation, operation + 6);
    n_operations++;
}

void xdna_instructions::mask_write(xdna_tile tile, uint32_t reg_addr, uint32_t value, uint32_t mask) {
    const uint32_t operation[7] = { XDNA_OP_MASK_WRITE,  0, xdna_insts_address(tile, reg_addr), 0, value, mask,
                                    7 * sizeof(uint32_t) };
    words_arr.insert(words_arr.end(), operation, operation + 7);
    n_operations++;
}

void xdna_instructions::mask_poll(xdna_tile tile, uint32_t reg_addr, uint32_t value, uint32_t mask) {
    const uint32_t operation[7] = { XDNA_OP_MASK_POLL,   0, xdna_insts_address(tile, reg_addr), 0, value, mask,
                                    7 * sizeof(uint32_t) };
    words_arr.insert(words_arr.end(), operation, operation + 7);
    n_operations++;
}

void xdna_instructions::block_write(xdna_tile tile, uint32_t reg_addr, const uint32_t * values, size_t count) {
    // the second word could name the tile again; mlir-aie leaves it at 0 and so does this
    const uint32_t header[4] = { XDNA_OP_BLOCK_WRITE, 0, xdna_insts_address(tile, reg_addr),
                                 uint32_t((4 + count) * sizeof(uint32_t)) };
    words_arr.insert(words_arr.end(), header, header + 4);
    words_arr.insert(words_arr.end(), values, values + count);
    n_operations++;
}

void xdna_instructions::patch_address(xdna_tile tile, uint32_t reg_addr, uint32_t buffer, uint64_t offset) {
    const uint32_t operation[12] = {
        XDNA_OP_PATCH,
        12 * sizeof(uint32_t),
        0,
        0,
        0,
        0,
        xdna_insts_address(tile, reg_addr),
        0,
        buffer,
        0,
        uint32_t(offset & 0xffffffffu),
        uint32_t(offset >> 32),
    };
    words_arr.insert(words_arr.end(), operation, operation + 12);
    n_operations++;
}

void xdna_instructions::sync(xdna_tile tile, xdna_direction direction, uint32_t channel) {
    // one tile: 1 column and 1 row
    const uint32_t operation[4] = {
        XDNA_OP_SYNC,
        4 * sizeof(uint32_t),
        uint32_t(direction) | (uint32_t(tile.row) << 8) | (uint32_t(tile.column) << 16),
        (1u << 8) | (1u << 16) | (channel << 24),
    };
    words_arr.insert(words_arr.end(), operation, operation + 4);
    n_operations++;
}

std::vector<uint32_t> xdna_instructions::finish(uint32_t columns, uint32_t rows, uint32_t memory_rows) const {
    std::vector<uint32_t> stream = words_arr;
    stream[0] = (rows << 24) | (XDNA_DEVICE_GENERATION << 16) | (XDNA_VERSION_MINOR << 8) | XDNA_VERSION_MAJOR;
    stream[1] = (memory_rows << 8) | columns;
    stream[2] = n_operations;
    stream[3] = uint32_t(stream.size() * sizeof(uint32_t));
    return stream;
}

void xdna_instructions::finish_into(uint32_t                columns,
                                    uint32_t                rows,
                                    uint32_t                memory_rows,
                                    std::vector<uint32_t> & stream) {
    stream    = std::move(words_arr);
    stream[0] = (rows << 24) | (XDNA_DEVICE_GENERATION << 16) | (XDNA_VERSION_MINOR << 8) | XDNA_VERSION_MAJOR;
    stream[1] = (memory_rows << 8) | columns;
    stream[2] = n_operations;
    stream[3] = uint32_t(stream.size() * sizeof(uint32_t));
    words_arr.assign(XDNA_HEADER_WORDS, 0);
    n_operations = 0;
}

xdna_shim_dma::xdna_shim_dma(xdna_instructions & in_instructions, uint32_t columns) :
    instructions(in_instructions),
    free_descriptors(columns, uint16_t((1u << XDNA_SHIM_DESCRIPTORS) - 1)),
    queues(size_t(columns) * 2 * XDNA_SHIM_CHANNELS) {}

xdna_shim_dma::xdna_queue & xdna_shim_dma::get_queue(uint8_t column, xdna_direction direction, uint8_t channel) {
    return queues[(size_t(column) * 2 + size_t(direction)) * XDNA_SHIM_CHANNELS + channel];
}

bool xdna_shim_dma::push(const xdna_shim_transfer & transfer, xdna_shim_task & task, std::string & error) {
    if (!prepare(transfer, task, error)) {
        return false;
    }
    start(task);
    return true;
}

bool xdna_shim_dma::prepare(const xdna_shim_transfer & transfer, xdna_shim_task & task, std::string & error) {
    if (transfer.column >= free_descriptors.size() || transfer.channel >= XDNA_SHIM_CHANNELS) {
        error = "a transfer names a shim channel that does not exist";
        return false;
    }
    if (transfer.bytes == 0 || transfer.bytes % 4 != 0 || transfer.offset % 4 != 0 ||
        transfer.bytes / 4 > 0xffffffffu) {
        error = "a transfer has to move a whole number of 32-bit words, at a 32-bit boundary of its buffer";
        return false;
    }
    if (transfer.repeat < 1 || transfer.repeat > XDNA_SHIM_REPEAT_MAX) {
        error = "a channel repeats a transfer " + std::to_string(XDNA_SHIM_REPEAT_MAX) + " times at most";
        return false;
    }
    // a pattern: inner dimensions, iterations or both (without inner dimensions, consecutive words every iteration)
    const bool pattern = transfer.sizes[0] != 0 || transfer.iterations > 1;
    if (pattern) {
        bool fits = transfer.sizes[0] <= XDNA_SHIM_SIZE_MAX && transfer.sizes[1] <= XDNA_SHIM_SIZE_MAX &&
                    (transfer.sizes[0] != 0 || transfer.sizes[1] == 0) && transfer.iterations >= 1 &&
                    transfer.iterations <= XDNA_SHIM_ITERATIONS_MAX &&
                    (transfer.iterations == 1 || transfer.repeat == 1) && transfer.iteration_stride >= 1 &&
                    transfer.iteration_stride <= XDNA_SHIM_STRIDE_MAX;
        for (uint32_t stride : transfer.strides) {
            fits = fits && stride >= 1 && stride <= XDNA_SHIM_STRIDE_MAX;
        }
        if (!fits) {
            error = "a pattern of a transfer does not fit in a buffer descriptor of a shim tile";
            return false;
        }
    }

    // the lowest free descriptor of the tile
    uint16_t & free_mask  = free_descriptors[transfer.column];
    uint32_t   descriptor = 0;
    while (descriptor < XDNA_SHIM_DESCRIPTORS && !(free_mask & (1u << descriptor))) {
        descriptor++;
    }
    if (descriptor == XDNA_SHIM_DESCRIPTORS) {
        error = "the shim tile of column " + std::to_string(transfer.column) + " has no buffer descriptor left";
        return false;
    }
    free_mask = uint16_t(free_mask & ~(1u << descriptor));

    const xdna_tile tile          = { transfer.column, 0 };
    const uint32_t  descriptor_at = XDNA_SHIM_DESCRIPTOR_BASE + descriptor * XDNA_SHIM_DESCRIPTOR_STEP;
    // The second word is the address: the firmware puts there the address of the buffer plus the offset. The offset
    // is written too, as mlir-aie does. A pattern goes in words 3 to 6 (sizes, and strides minus one), as mlir-aie
    // writes it; without one they are those of consecutive words.
    uint32_t        descriptor_arr[XDNA_SHIM_DESCRIPTOR_WORDS] = {
        uint32_t(transfer.bytes / 4),
        uint32_t(transfer.offset & 0xffffffffu),
        0,
        0,
        XDNA_DESCRIPTOR_BURST,
        XDNA_DESCRIPTOR_CACHE,
        0,
        XDNA_DESCRIPTOR_VALID,
    };
    if (pattern) {
        descriptor_arr[3] = (transfer.sizes[0] << XDNA_SHIM_SIZE_SHIFT) | (transfer.strides[0] - 1);
        descriptor_arr[4] =
            XDNA_DESCRIPTOR_BURST | (transfer.sizes[1] << XDNA_SHIM_SIZE_SHIFT) | (transfer.strides[1] - 1);
        descriptor_arr[5] = XDNA_DESCRIPTOR_CACHE | (transfer.strides[2] - 1);
        descriptor_arr[6] = ((transfer.iterations - 1) << XDNA_SHIM_SIZE_SHIFT) | (transfer.iteration_stride - 1);
    }
    instructions.block_write(tile, descriptor_at, descriptor_arr, XDNA_SHIM_DESCRIPTOR_WORDS);
    instructions.patch_address(tile, descriptor_at + 4, transfer.buffer, transfer.offset);

    task.column     = transfer.column;
    task.direction  = transfer.direction;
    task.channel    = transfer.channel;
    task.descriptor = uint8_t(descriptor);
    task.token      = transfer.token;
    task.runs       = pattern && transfer.iterations > 1 ? transfer.iterations : transfer.repeat;
    return true;
}

void xdna_shim_dma::start(const xdna_shim_task & task) {
    const xdna_tile tile      = { task.column, 0 };
    const bool      to_memory = task.direction == XDNA_DIRECTION_TO_MEMORY;
    const uint32_t  control   = (to_memory ? XDNA_SHIM_CONTROL_TO_MEMORY : XDNA_SHIM_CONTROL_FROM_MEMORY) +
                             task.channel * XDNA_SHIM_CHANNEL_STEP;
    const uint32_t status =
        (to_memory ? XDNA_SHIM_STATUS_TO_MEMORY : XDNA_SHIM_STATUS_FROM_MEMORY) + task.channel * XDNA_SHIM_STATUS_STEP;

    // A push onto a full queue is lost. When 4 pushes of the channel are not known to have ended, wait for room.
    xdna_queue & queue = get_queue(task.column, task.direction, task.channel);
    if (queue.pushes.size() >= XDNA_QUEUE_DEPTH) {
        instructions.mask_poll(tile, status, 0, XDNA_QUEUE_FULL_BIT);
        // room for one: the oldest pushes are gone, but not which of them issued tokens
        const size_t gone = queue.pushes.size() - (XDNA_QUEUE_DEPTH - 1);
        for (size_t i = 0; i < gone; i++) {
            queue.unknown_tokens = queue.unknown_tokens || queue.pushes[i];
        }
        queue.pushes.erase(queue.pushes.begin(), queue.pushes.begin() + gone);
        if (queue.unknown_tokens) {
            queue.pushes.assign(queue.pushes.size(), false);
        }
    }
    queue.pushes.push_back(task.token && !queue.unknown_tokens);

    if (task.token) {
        // the tokens of the channel go to the firmware
        instructions.mask_write(tile, control, XDNA_CONTROLLER_VALUE, XDNA_CONTROLLER_MASK);
    }
    uint32_t cur_push = task.descriptor | ((task.runs - 1) << XDNA_QUEUE_REPEAT_SHIFT);
    if (task.token) {
        cur_push |= XDNA_QUEUE_TOKEN_BIT;
    }
    instructions.write_reg(tile, control + 4, cur_push);
}

void xdna_shim_dma::settle(uint8_t column, xdna_direction direction, uint8_t channel) {
    xdna_queue & queue = get_queue(column, direction, channel);
    queue.pushes.clear();
    queue.unknown_tokens = false;
}

void xdna_shim_dma::await(const xdna_shim_task & task) {
    instructions.sync({ task.column, 0 }, task.direction, task.channel);
    // The channel gives its tokens in order: this one is of its oldest push with a token, and what was queued before
    // it has ended too.
    xdna_queue & queue = get_queue(task.column, task.direction, task.channel);
    if (queue.unknown_tokens) {
        return;
    }
    for (size_t i = 0; i < queue.pushes.size(); i++) {
        if (queue.pushes[i]) {
            queue.pushes.erase(queue.pushes.begin(), queue.pushes.begin() + i + 1);
            break;
        }
    }
}

void xdna_shim_dma::release(const xdna_shim_task & task) {
    free_descriptors[task.column] = uint16_t(free_descriptors[task.column] | (1u << task.descriptor));
}

uint32_t xdna_shim_dma::count_free_descriptors(uint8_t column) const {
    return column < free_descriptors.size() ? uint32_t(__builtin_popcount(free_descriptors[column])) : 0;
}
