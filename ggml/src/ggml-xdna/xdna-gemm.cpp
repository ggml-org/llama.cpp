#include "xdna-gemm.h"

#include "xdna-gdnp.h"
#include "xdna-glu.h"
#include "xdna-insts.h"
#include "xdna-workers.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <deque>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

#if defined(__x86_64__)
#    include <immintrin.h>
#endif

namespace {

const uint32_t XDNA_BLOCK       = 8;   // values of A and of B that share an exponent
const uint32_t XDNA_BLOCK_BYTES = 9;   // and the bytes they take
const uint32_t XDNA_PAIR        = 16;  // rows, columns and values of K the kernel takes at a time
const uint32_t XDNA_IN_FLIGHT = 4;  // row blocks whose transfers are queued at once: what the queue of a channel holds

// buffers of the command
const uint32_t XDNA_BUFFER_A = 0;
const uint32_t XDNA_BUFFER_B = 1;
const uint32_t XDNA_BUFFER_C = 2;

// the value of the lock number 0 of a core tile, and bytes to the next
const uint32_t XDNA_CORE_LOCK_BASE = 0x1f000;
const uint32_t XDNA_CORE_LOCK_STEP = 0x10;

// DMA and locks of a memory tile of AIE2P (read in the register database of mlir-aie)
const uint32_t XDNA_MEM_DESCRIPTOR_BASE     = 0xa0000;  // registers of the first buffer descriptor
const uint32_t XDNA_MEM_DESCRIPTOR_STEP     = 0x20;     // and bytes to the next
const uint32_t XDNA_MEM_DESCRIPTOR_LOCKS    = 0x1c;     // its last word: the locks it takes and gives
const uint32_t XDNA_MEM_CONTROL_TO_MEMORY   = 0xa0600;  // control register of channel 0; the queue is 4 bytes after it
const uint32_t XDNA_MEM_CONTROL_FROM_MEMORY = 0xa0630;
const uint32_t XDNA_MEM_CHANNEL_STEP        = 8;
const uint32_t XDNA_MEM_CHANNEL_RESET       = 0x2;      // of a control register
const uint32_t XDNA_MEM_LOCK_BASE           = 0xc0000;  // value of the lock number 0
const uint32_t XDNA_MEM_LOCK_STEP           = 0x10;
const uint32_t XDNA_MEM_OWN_LOCKS           = 64;       // a descriptor numbers the locks of its own tile from here
const uint32_t XDNA_MEM_LENGTH_MAX          = 0x1ffff;  // words of a descriptor
const uint32_t XDNA_MEM_SENDS_MAX           = 63;       // a lock counts up to here
const uint32_t XDNA_DESCRIPTOR_VALID        = 0x80000000;
const uint32_t XDNA_DESCRIPTOR_ACQUIRE      = 0x00008000;
const uint32_t XDNA_QUEUE_REPEAT_SHIFT      = 16;

// Sets, in the memory tile that keeps the band of A of a stream, how long the band is and how many times it goes
// to the cores before the next one may come in. The two channels of the band wait with what the overlay, or the
// multiplication before, left in them, so they are stopped, set and started again, in the order mlir-aie uses
// to re-arm a fifo that lives in a memory tile.
void xdna_gemm_arm_band(xdna_instructions &       instructions,
                        const xdna_overlay_band & band,
                        uint32_t                  words,
                        uint32_t                  sends) {
    const xdna_tile tile           = { band.tile_column, band.tile_row };
    const uint32_t  control_in     = XDNA_MEM_CONTROL_TO_MEMORY + band.channel_in * XDNA_MEM_CHANNEL_STEP;
    const uint32_t  control_out    = XDNA_MEM_CONTROL_FROM_MEMORY + band.channel_out * XDNA_MEM_CHANNEL_STEP;
    const uint32_t  descriptor_in  = XDNA_MEM_DESCRIPTOR_BASE + band.descriptor_in * XDNA_MEM_DESCRIPTOR_STEP;
    const uint32_t  descriptor_out = XDNA_MEM_DESCRIPTOR_BASE + band.descriptor_out * XDNA_MEM_DESCRIPTOR_STEP;

    // both channels stop and forget what they were waiting for
    instructions.mask_write(tile, control_in, XDNA_MEM_CHANNEL_RESET, XDNA_MEM_CHANNEL_RESET);
    instructions.mask_write(tile, control_in, 0, XDNA_MEM_CHANNEL_RESET);
    instructions.mask_write(tile, control_out, XDNA_MEM_CHANNEL_RESET, XDNA_MEM_CHANNEL_RESET);
    instructions.mask_write(tile, control_out, 0, XDNA_MEM_CHANNEL_RESET);

    // The band is words long, coming in and going out. The descriptor that receives it takes sends from the lock
    // of free sends and gives sends to the lock of owed sends; the one that sends it takes one and gives one back,
    // which the overlay already says.
    instructions.write_reg(tile, descriptor_in, words);
    instructions.write_reg(tile, descriptor_in + XDNA_MEM_DESCRIPTOR_LOCKS,
                           XDNA_DESCRIPTOR_VALID | (sends << 24) | ((XDNA_MEM_OWN_LOCKS + band.lock_full) << 16) |
                               XDNA_DESCRIPTOR_ACQUIRE | (((0u - sends) & 0x7f) << 8) |
                               (XDNA_MEM_OWN_LOCKS + band.lock_free));
    instructions.write_reg(tile, descriptor_out, words);

    // no send owed and all of them free: a band may come in
    instructions.write_reg(tile, XDNA_MEM_LOCK_BASE + band.lock_free * XDNA_MEM_LOCK_STEP, sends);
    instructions.write_reg(tile, XDNA_MEM_LOCK_BASE + band.lock_full * XDNA_MEM_LOCK_STEP, 0);

    // a channel of AIE2P starts when a task is queued
    instructions.write_reg(tile, control_in + 4, band.descriptor_in);
    instructions.write_reg(tile, control_out + 4, band.descriptor_out | ((sends - 1) << XDNA_QUEUE_REPEAT_SHIFT));
}

// bytes of sums sums of C, a multiple of 8, as the overlay gives them back
uint64_t xdna_gemm_output_bytes(const xdna_overlay & overlay, uint64_t sums) {
    switch (overlay.output) {
        case XDNA_GEMM_OUTPUT_BF16:
            return sums * 2;
        case XDNA_GEMM_OUTPUT_BFP16:
            return sums / XDNA_BLOCK * XDNA_BLOCK_BYTES;
        default:
            return sums * 4;
    }
}

}  // namespace

// Tiles of K every tile of C takes outside of the loop of a core: the first one, which starts the sums, and with C
// in bfloat16 also the last one, which writes them rounded.
uint32_t xdna_gemm_tiles_k_outside(const xdna_overlay & overlay) {
    return overlay.output == XDNA_GEMM_OUTPUT_F32 ? 1 : 2;
}

bool xdna_gemm_plan_fn(const xdna_overlay & overlay,
                       uint32_t             m,
                       uint32_t             k,
                       uint32_t             n,
                       xdna_gemm_plan &     plan,
                       std::string &        error,
                       xdna_prompt_format   format) {
    const uint32_t tile_m      = overlay.tile_m;
    const uint32_t tile_k      = overlay.tile_k;
    const uint32_t tile_n      = overlay.tile_n;
    const bool     by_columns  = overlay.layout == XDNA_GEMM_LAYOUT_COLUMNS;
    // A goes to one side of the grid of cores and B to the other; C comes back by columns of cores
    const uint32_t streams_a   = by_columns ? overlay.core_columns : overlay.core_rows;
    const uint32_t streams_b   = by_columns ? overlay.core_rows : overlay.core_columns;
    const uint32_t streams_c   = overlay.core_columns;
    // Split, every tile of B comes in pieces, each through a stream of its own (the pieces of the side s of the grid
    // go through the streams s * split ...), and the last row of cores sends its tiles of C straight to the host.
    const uint32_t split       = overlay.split;
    const bool     direct      = split == 2;
    const uint32_t rows_joined = overlay.core_rows - (direct ? 1 : 0);  // rows of cores whose C a memory tile joins

    if (overlay.streams_a.size() != streams_a || overlay.streams_b.size() != size_t(streams_b) * split ||
        overlay.streams_c.size() != streams_c || overlay.streams_d.size() != (direct ? streams_c : 0) ||
        (split != 1 && (!direct || !by_columns || rows_joined == 0))) {
        error = "the streams of the overlay do not match its layout";
        return false;
    }
    if (tile_m % XDNA_PAIR != 0 || tile_k % XDNA_PAIR != 0 || tile_n % XDNA_PAIR != 0) {
        error = "the tiles of the overlay are not multiples of " + std::to_string(XDNA_PAIR);
        return false;
    }
    if (m == 0 || k == 0 || n == 0 || m % (tile_m * streams_a) != 0 || k % tile_k != 0 ||
        n % (tile_n * streams_b) != 0) {
        error = "this overlay multiplies M in multiples of " + std::to_string(tile_m * streams_a) + ", K of " +
                std::to_string(tile_k) + " and N of " + std::to_string(tile_n * streams_b);
        return false;
    }
    const uint32_t outside = xdna_gemm_tiles_k_outside(overlay);
    if (k / tile_k < outside) {
        error = "this overlay multiplies K of " + std::to_string(outside) + " tiles of " + std::to_string(tile_k) +
                " at least";
        return false;
    }
    if ((overlay.fixed_k != 0 && overlay.fixed_k != k) || (overlay.fixed_n != 0 && overlay.fixed_n != n)) {
        error = "this overlay is built for K = " + std::to_string(overlay.fixed_k) +
                " and N = " + std::to_string(overlay.fixed_n);
        return false;
    }

    const uint64_t blocks    = m / (tile_m * streams_a);  // row blocks: each one is a pass of the whole B
    const uint64_t tiles_k   = k / tile_k;                // tiles a core adds up into one tile of C
    const uint64_t tiles_out = n / (tile_n * streams_b);  // tiles of C a core produces in one row block
    if (format != XDNA_PROMPT_FORMAT_BFP16) {
        if (overlay.comp_b != 1 || overlay.rows_c != 1 || split != 1 || !by_columns) {
            error = "this overlay does not decode compressed prompt weights (comp 1)";
            return false;
        }
        if (format == XDNA_PROMPT_FORMAT_Q6_K && (tiles_k < 4 || tiles_k % 4 != 0)) {
            error = "Q6_K prompt weights require K to be a multiple of 512";
            return false;
        }
    }
    const uint64_t objects_k    = format == XDNA_PROMPT_FORMAT_Q6_K ? (tiles_k / 4 * 3) : tiles_k;
    const uint64_t tile_bytes_a = uint64_t(tile_m) * tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const uint64_t tile_bytes_b = uint64_t(tile_k) * tile_n / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const uint64_t tile_bytes_c = xdna_gemm_output_bytes(overlay, uint64_t(tile_m) * tile_n);
    const uint64_t band_bytes   = tiles_k * tile_bytes_a;                        // a band of A: tile_m rows
    const uint64_t part_bytes_b = tiles_out * objects_k * tile_bytes_b / split;  // what a stream of B carries of B
    // what a column gives in a row block: through its memory tile, and, split, from its last core
    const uint64_t column_bytes = tiles_out * rows_joined * tile_bytes_c;
    const uint64_t direct_bytes = tiles_out * tile_bytes_c;
    // where the stretches of the last cores begin in C: after all the ones of the memory tiles
    const uint64_t direct_start = uint64_t(streams_c) * blocks * column_bytes;

    if (tile_bytes_b % (uint64_t(split) * 4) != 0) {
        error = "the pieces of a tile of B are not whole 32-bit words";
        return false;
    }
    if (tiles_k - outside > 0x7fffffffu || blocks * tiles_out > 0x7fffffffu) {
        error = "the multiplication is too large for the counters of the cores";
        return false;
    }
    // with strips of C, the turns of a row block are the iterations of the descriptor of its drain,
    // and 4 strips the step from one turn to the next
    if (overlay.rows_c == 1 &&
        (!by_columns || direct || tiles_out > XDNA_SHIM_ITERATIONS_MAX ||
         streams_b * xdna_gemm_output_bytes(overlay, uint64_t(m) * tile_n) / 4 > XDNA_SHIM_STRIDE_MAX)) {
        error =
            "strips of C take the layout columns, no split, N up to " +
            std::to_string(XDNA_SHIM_ITERATIONS_MAX * tile_n * streams_b) + " and M up to " +
            std::to_string(uint64_t(XDNA_SHIM_STRIDE_MAX) * 4 / (streams_b * xdna_gemm_output_bytes(overlay, tile_n)));
        return false;
    }
    // with the bands of A kept in memory tiles that the host can set, the band has to fit and the sends to count
    const bool arm_bands = by_columns && !overlay.bands.empty();
    if (arm_bands) {
        if (overlay.bands.size() != streams_a) {
            error = "the bands of the overlay do not match its layout";
            return false;
        }
        if (band_bytes / 4 > overlay.band_words || band_bytes / 4 > XDNA_MEM_LENGTH_MAX) {
            error = "a band of A for K = " + std::to_string(k) + " does not fit in the memory tiles of this overlay";
            return false;
        }
        if (tiles_out > XDNA_MEM_SENDS_MAX) {
            error = "this overlay multiplies N up to " + std::to_string(XDNA_MEM_SENDS_MAX * tile_n * streams_b);
            return false;
        }
    }

    plan.bytes_a = uint64_t(m) * k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    plan.bytes_b = uint64_t(streams_b) * split * part_bytes_b;
    plan.bytes_c = xdna_gemm_output_bytes(overlay, uint64_t(m) * n);

    xdna_instructions instructions;

    if (arm_bands) {
        for (const xdna_overlay_band & band : overlay.bands) {
            xdna_gemm_arm_band(instructions, band, uint32_t(band_bytes / 4), uint32_t(tiles_out));
        }
    }

    // Every core gets its two counters and then the lock that lets it start: the tiles of K of every tile of C that
    // go through its loop, and the tiles of C.
    for (uint32_t row = 0; row < overlay.core_rows; row++) {
        for (uint32_t column = 0; column < overlay.core_columns; column++) {
            const xdna_overlay_core & core = overlay.cores[size_t(row) * overlay.core_columns + column];
            const xdna_tile           tile = { core.tile_column, core.tile_row };
            if (format == XDNA_PROMPT_FORMAT_Q6_K) {
                instructions.write_reg(tile, core.parameters, 0);
                instructions.write_reg(tile, core.parameters + 4, 0);
                instructions.write_reg(tile, core.parameters + 16, uint32_t(blocks * tiles_out));
                instructions.write_reg(tile, core.parameters + 20, uint32_t(tiles_k / 4));
            } else if (format == XDNA_PROMPT_FORMAT_Q8_0) {
                instructions.write_reg(tile, core.parameters, 0);
                instructions.write_reg(tile, core.parameters + 4, 0);
                instructions.write_reg(tile, core.parameters + 20, uint32_t(tiles_k));
                instructions.write_reg(tile, core.parameters + 24, uint32_t(blocks * tiles_out));
            } else {
                instructions.write_reg(tile, core.parameters, uint32_t(tiles_k - outside));
                instructions.write_reg(tile, core.parameters + 4, uint32_t(blocks * tiles_out));
            }
            instructions.write_reg(tile, XDNA_CORE_LOCK_BASE + core.lock * XDNA_CORE_LOCK_STEP, 1);
        }
    }

    xdna_shim_dma dma(instructions, overlay.columns);

    // The transfers of a row block are queued together, and those of XDNA_IN_FLIGHT row blocks are in the queues at
    // once: the ones of a row block are waited for once the next XDNA_IN_FLIGHT - 1 have been queued.
    std::deque<std::vector<xdna_shim_task>> in_flight;
    auto                                    finish_fn = [&](const std::vector<xdna_shim_task> & tasks) {
        for (const xdna_shim_task & task : tasks) {
            if (task.token) {
                dma.await(task);
            }
        }
        for (const xdna_shim_task & task : tasks) {
            dma.release(task);
        }
    };

    for (uint64_t block = 0; block < blocks; block++) {
        std::vector<xdna_shim_task> tasks;
        auto push_fn = [&](const xdna_overlay_stream & in_stream, xdna_direction direction, uint32_t buffer,
                           uint64_t offset, uint64_t bytes, uint32_t repeat, bool token) {
            xdna_shim_transfer transfer;
            transfer.column    = in_stream.column;
            transfer.direction = direction;
            transfer.channel   = in_stream.channel;
            transfer.buffer    = buffer;
            transfer.offset    = offset;
            transfer.bytes     = bytes;
            transfer.repeat    = repeat;
            transfer.token     = token;
            xdna_shim_task task;
            if (!dma.push(transfer, task, error)) {
                return false;
            }
            tasks.push_back(task);
            return true;
        };
        // what a column of cores gives back in this row block: its part of C, which is waited for
        auto push_c_fn = [&](uint32_t in_column) {
            if (overlay.rows_c == 1) {
                // as strips of C, [N / tile_n][M][tile_n]. A turn is the tiles of the 4 rows of cores one
                // after the other, every tile as its rows, so every tile is its 64 rows of a strip, 8 KB in a row: the rows
                // of a tile go one after the other, every tile to the strip of the row of cores before plus one, and every
                // turn 4 strips on. (Written as the rows of C, in runs of one row of a tile, 128 bytes, the shims were 49 %
                // slower than one run a column, with 512 x 2560 x 9216.)
                const uint64_t     row_bytes   = xdna_gemm_output_bytes(overlay, tile_n);
                const uint64_t     strip_bytes = xdna_gemm_output_bytes(overlay, uint64_t(m) * tile_n);
                xdna_shim_transfer transfer;
                transfer.column           = overlay.streams_c[in_column].column;
                transfer.direction        = XDNA_DIRECTION_TO_MEMORY;
                transfer.channel          = overlay.streams_c[in_column].channel;
                transfer.buffer           = XDNA_BUFFER_C;
                transfer.offset           = (block * streams_a + in_column) * tile_m * row_bytes;
                transfer.bytes            = rows_joined * tile_bytes_c;
                transfer.token            = true;
                transfer.sizes[0]         = uint32_t(row_bytes / 4);
                transfer.sizes[1]         = tile_m;
                transfer.strides[0]       = 1;
                transfer.strides[1]       = uint32_t(row_bytes / 4);
                transfer.strides[2]       = uint32_t(strip_bytes / 4);
                transfer.iterations       = uint32_t(tiles_out);
                transfer.iteration_stride = uint32_t(streams_b * strip_bytes / 4);
                xdna_shim_task task;
                if (!dma.push(transfer, task, error)) {
                    return false;
                }
                tasks.push_back(task);
                return true;
            }
            return push_fn(overlay.streams_c[in_column], XDNA_DIRECTION_TO_MEMORY, XDNA_BUFFER_C,
                           (uint64_t(in_column) * blocks + block) * column_bytes, column_bytes, 1, true);
        };
        // split, what its last core gives back straight
        auto push_d_fn = [&](uint32_t in_column) {
            return push_fn(overlay.streams_d[in_column], XDNA_DIRECTION_TO_MEMORY, XDNA_BUFFER_C,
                           direct_start + (uint64_t(in_column) * blocks + block) * direct_bytes, direct_bytes, 1, true);
        };
        // the band of A of a stream in this row block
        auto push_a_fn = [&](uint32_t in_stream, uint32_t repeat) {
            return push_fn(overlay.streams_a[in_stream], XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_A,
                           (block * streams_a + in_stream) * band_bytes, band_bytes, repeat, false);
        };
        // the part of B of a stream (split, of a piece of every tile), whole, for every row block
        auto push_b_fn = [&](uint32_t in_stream) {
            return push_fn(overlay.streams_b[in_stream], XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_B,
                           uint64_t(in_stream) * part_bytes_b, part_bytes_b, 1, false);
        };

        bool ok = true;
        if (by_columns) {
            // the memory tile of every column keeps its band and repeats it: the host sends it once
            for (uint32_t column = 0; ok && column < streams_c; column++) {
                ok = push_c_fn(column) && (!direct || push_d_fn(column)) && push_a_fn(column, 1);
            }
            for (uint32_t stream = 0; ok && stream < streams_b * split; stream++) {
                ok = push_b_fn(stream);
            }
        } else {
            // the host sends the band of every row of cores once for every tile of C the cores produce with it
            if (tiles_out > 0xffffffffu) {
                error = "the multiplication is too large";
                return false;
            }
            for (uint32_t column = 0; ok && column < streams_c; column++) {
                ok = push_c_fn(column);
                if (ok && column < streams_a) {
                    ok = push_a_fn(column, uint32_t(tiles_out));
                }
                ok = ok && push_b_fn(column);
            }
        }
        if (!ok) {
            return false;
        }

        in_flight.push_back(tasks);
        if (in_flight.size() == XDNA_IN_FLIGHT) {
            finish_fn(in_flight.front());
            in_flight.pop_front();
        }
    }
    while (!in_flight.empty()) {
        finish_fn(in_flight.front());
        in_flight.pop_front();
    }
    if (format != XDNA_PROMPT_FORMAT_BFP16) {
        for (uint32_t row = 0; row < overlay.core_rows; row++) {
            for (uint32_t column = 0; column < overlay.core_columns; column++) {
                const xdna_overlay_core & core = overlay.cores[size_t(row) * overlay.core_columns + column];
                const xdna_tile           tile = { core.tile_column, core.tile_row };
                if (format == XDNA_PROMPT_FORMAT_Q6_K) {
                    instructions.write_reg(tile, core.parameters + 16, 0);
                    instructions.write_reg(tile, core.parameters + 20, 0);
                } else {
                    instructions.write_reg(tile, core.parameters + 20, 0);
                    instructions.write_reg(tile, core.parameters + 24, 0);
                }
            }
        }
    }

    plan.instructions_arr = instructions.finish(overlay.columns, overlay.rows, overlay.memory_rows);
    return true;
}

// see xdna-gemm.h
bool xdna_gdn_plan(const xdna_overlay & overlay,
                   uint32_t             rounds,
                   uint32_t             groups,
                   xdna_gemm_plan &     plan,
                   std::string &        error) {
    const uint32_t rows    = 4;
    const uint32_t columns = 8;
    if (overlay.gdn != 1 || overlay.layout != XDNA_GEMM_LAYOUT_COLUMNS || overlay.split != 1 ||
        overlay.core_rows != rows || overlay.core_columns != columns || overlay.tile_m != 64 || overlay.tile_k != 128 ||
        overlay.tile_n != 64 || overlay.output != XDNA_GEMM_OUTPUT_BF16 || overlay.streams_a.size() != columns ||
        overlay.streams_b.size() != rows || overlay.streams_c.size() != columns || !overlay.streams_d.empty()) {
        error =
            "this overlay does not run the recurrence (bfpmm_resident.py --gdn 1, tiles of 64 x 128 x 64, C in bf16)";
        return false;
    }
    if (rounds == 0 || groups == 0 || uint64_t(rounds) * groups > 0x7fffffffu) {
        error = "the recurrence needs rounds and groups";
        return false;
    }
    // with bands the host can set, a band of 6 objects sent once; without them, the overlay has to be built for it
    // (-K 768 -N 256, which the tests of bfpmm_resident.py --test gdn use)
    const uint32_t band_words = XDNA_GDN_BAND * XDNA_GDN_TILE / 4;
    const bool     arm_bands  = !overlay.bands.empty();
    if (arm_bands) {
        if (overlay.bands.size() != columns || band_words > overlay.band_words) {
            error = "the bands of the overlay do not take the ones of the recurrence";
            return false;
        }
    } else if (overlay.fixed_k != XDNA_GDN_BAND * overlay.tile_k || overlay.fixed_n != rows * overlay.tile_n) {
        error = "this overlay sets neither its bands nor the ones of the recurrence";
        return false;
    }

    const uint64_t n_chunks       = uint64_t(groups) * XDNA_GDN_CHUNKS_OUT;
    const uint64_t head_bytes     = n_chunks * 2 * XDNA_GDN_TILE;                      // the stream of a head of keys
    const uint64_t column_bytes_a = uint64_t(rounds) * XDNA_GDN_BAND * XDNA_GDN_TILE;  // the bands of a column
    const uint64_t column_bytes_c = uint64_t(rounds) * (groups + 1) * rows * XDNA_GDN_OBJECT_C;
    plan.bytes_a                  = columns * column_bytes_a;
    plan.bytes_b                  = 2 * uint64_t(rounds) * head_bytes;
    plan.bytes_c                  = columns * column_bytes_c;

    xdna_instructions instructions;
    if (arm_bands) {
        for (const xdna_overlay_band & band : overlay.bands) {
            xdna_gemm_arm_band(instructions, band, band_words, 1);
        }
    }
    // every core: no tile of the multiplication, the rounds and the groups, and the lock that lets it start
    for (uint32_t row = 0; row < rows; row++) {
        for (uint32_t column = 0; column < columns; column++) {
            const xdna_overlay_core & core = overlay.cores[size_t(row) * columns + column];
            const xdna_tile           tile = { core.tile_column, core.tile_row };
            instructions.write_reg(tile, core.parameters, 0);
            instructions.write_reg(tile, core.parameters + 4, 0);
            instructions.write_reg(tile, core.parameters + 8, rounds);
            instructions.write_reg(tile, core.parameters + 12, groups);
            instructions.write_reg(tile, XDNA_CORE_LOCK_BASE + core.lock * XDNA_CORE_LOCK_STEP, 1);
        }
    }

    xdna_shim_dma               dma(instructions, overlay.columns);
    std::vector<xdna_shim_task> tasks;
    auto push_fn = [&](const xdna_overlay_stream & stream, xdna_direction direction, uint32_t buffer, uint64_t offset,
                       uint64_t bytes, uint32_t iterations, uint64_t iteration_bytes, bool token) {
        xdna_shim_transfer transfer;
        transfer.column    = stream.column;
        transfer.direction = direction;
        transfer.channel   = stream.channel;
        transfer.buffer    = buffer;
        transfer.offset    = offset;
        transfer.bytes     = bytes;
        transfer.token     = token;
        if (iterations > 1) {
            transfer.iterations       = iterations;
            transfer.iteration_stride = uint32_t(iteration_bytes / 4);
        }
        xdna_shim_task task;
        if (!dma.push(transfer, task, error)) {
            return false;
        }
        tasks.push_back(task);
        return true;
    };
    // what every column gives back, then its bands, then the chunks of every row: those of the head of keys r / 2 of
    // every round, which both rows of a head of keys read
    for (uint32_t column = 0; column < columns; column++) {
        if (!push_fn(overlay.streams_c[column], XDNA_DIRECTION_TO_MEMORY, XDNA_BUFFER_C, column * column_bytes_c,
                     column_bytes_c, 1, 0, true)) {
            return false;
        }
    }
    for (uint32_t column = 0; column < columns; column++) {
        if (!push_fn(overlay.streams_a[column], XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_A, column * column_bytes_a,
                     column_bytes_a, 1, 0, false)) {
            return false;
        }
    }
    for (uint32_t row = 0; row < rows; row++) {
        if (!push_fn(overlay.streams_b[row], XDNA_DIRECTION_FROM_MEMORY, XDNA_BUFFER_B, (row / 2) * head_bytes,
                     head_bytes, rounds, 2 * head_bytes, false)) {
            return false;
        }
    }
    for (const xdna_shim_task & task : tasks) {
        if (task.token) {
            dma.await(task);
        }
    }
    for (const xdna_shim_task & task : tasks) {
        dma.release(task);
    }
    // the command has ended: the rounds and the groups back to 0
    for (uint32_t row = 0; row < rows; row++) {
        for (uint32_t column = 0; column < columns; column++) {
            const xdna_overlay_core & core = overlay.cores[size_t(row) * columns + column];
            const xdna_tile           tile = { core.tile_column, core.tile_row };
            instructions.write_reg(tile, core.parameters + 8, 0);
            instructions.write_reg(tile, core.parameters + 12, 0);
        }
    }
    plan.instructions_arr = instructions.finish(overlay.columns, overlay.rows, overlay.memory_rows);
    return true;
}

namespace {

// A goes to one side of the grid of cores and B to the other
uint32_t xdna_gemm_streams_a(const xdna_overlay & overlay) {
    return overlay.layout == XDNA_GEMM_LAYOUT_COLUMNS ? overlay.core_columns : overlay.core_rows;
}

uint32_t xdna_gemm_streams_b(const xdna_overlay & overlay) {
    return overlay.layout == XDNA_GEMM_LAYOUT_COLUMNS ? overlay.core_rows : overlay.core_columns;
}

// The order of the groups of 8 x 8 values in a tile of A or of B transposed, as the kernel of the overlay reads them
// (see its source). A group is 8 rows (of A, or of B transposed: outputs) by 8 values along K.
enum xdna_tile_order {
    XDNA_TILE_ORDER_PAIRS,  // xdna2_mm_bfp16: [rows / 16][K / 16][2 groups of rows][2 groups along K]
    XDNA_TILE_ORDER_ROWS,   // xdna2_mm_bfp16_s3, A: [rows / 8][K / 8]
    XDNA_TILE_ORDER_SETS,  // xdna2_mm_bfp16_s3, B: [sets of 3 groups of rows, the last one of 2][K / 8][groups of the set]
};

// whether the kernel of the overlay works in steps of three sets of sums (kernels/xdna2-mm-bfp16-s3.cc)
bool xdna_gemm_steps3_impl(const xdna_overlay & overlay) {
    return overlay.kernel == "xdna2_mm_bfp16_s3";
}

// Calls block(group of rows, group of columns) for every 8 x 8 of a tile of C, in the order the kernel of the
// overlay writes them: by pairs of groups (xdna2_mm_bfp16), or by groups of rows and sets of 3 groups of columns,
// with the last set of 2 after all of them (xdna2_mm_bfp16_s3).
template <typename F>
void xdna_gemm_for_each_block(bool steps3, uint32_t row_groups, uint32_t column_groups, F && block) {
    if (steps3) {
        const uint32_t sets = column_groups / 3;
        for (uint32_t row_group = 0; row_group < row_groups; row_group++) {
            for (uint32_t set = 0; set < sets; set++) {
                for (uint32_t j = 0; j < 3; j++) {
                    block(row_group, set * 3 + j);
                }
            }
        }
        for (uint32_t row_group = 0; row_group < row_groups; row_group++) {
            for (uint32_t j = 0; j < column_groups % 3; j++) {
                block(row_group, sets * 3 + j);
            }
        }
        return;
    }
    for (uint32_t row_pair = 0; row_pair < row_groups / 2; row_pair++) {
        for (uint32_t column_pair = 0; column_pair < column_groups / 2; column_pair++) {
            for (uint32_t row_group = 0; row_group < 2; row_group++) {
                for (uint32_t column_group = 0; column_group < 2; column_group++) {
                    block(row_pair * 2 + row_group, column_pair * 2 + column_group);
                }
            }
        }
    }
}

// value rounded up to a multiple of step; 0 when it does not fit in 32 bits
uint32_t xdna_gemm_round_up(uint32_t value, uint32_t step) {
    const uint64_t rounded = (uint64_t(value) + step - 1) / step * step;
    return rounded > 0xffffffffu ? 0 : uint32_t(rounded);
}

// Encodes the 8 values of a matrix of rows x columns floats, its rows stride floats apart, that start at the row
// row and the column in_column. What falls outside the matrix is zeros.
bool xdna_gemm_pack_block(const float *         matrix,
                          uint32_t              rows,
                          uint32_t              columns,
                          uint64_t              stride,
                          uint64_t              row,
                          uint64_t              column,
                          uint8_t *             block,
                          xdna_rounding         rounding,
                          const xdna_row_norm * norm = nullptr) {
    if (row < rows && column + XDNA_BLOCK <= columns) {
        if (norm == nullptr) {
            return xdna_bfp16_encode(matrix + row * stride + column, block, rounding);
        }
        float normed[XDNA_BLOCK];
        for (uint32_t i = 0; i < XDNA_BLOCK; i++) {
            normed[i] = (matrix[row * stride + column + i] * norm->scales[row]) * norm->weights[column + i];
        }
        return xdna_bfp16_encode(normed, block, rounding);
    }
    if (row >= rows || column >= columns) {
        // Outside the matrix: 8 zeros, which either rounding encodes as an exponent of 0 and mantissas of 0. Most of
        // a multiplication of a few rows is this, so it does not go through the encoder.
        std::memset(block, 0, XDNA_BLOCK_BYTES);
        return true;
    }
    float values[XDNA_BLOCK] = {};
    for (uint32_t i = 0; i < XDNA_BLOCK && column + i < columns; i++) {
        values[i] = matrix[row * stride + column + i];
        if (norm != nullptr) {
            values[i] = (values[i] * norm->scales[row]) * norm->weights[column + i];
        }
    }
    return xdna_bfp16_encode(values, block, rounding);
}

// Writes the tile of a matrix (its rows stride floats apart) whose first row is row and whose first column, along
// K, is in_column, group by group of 8 rows by 8 values of K in the order order (see xdna_tile_order), every group as
// its 8 rows. It returns where the next tile goes, or nullptr when a value is not finite.
uint8_t * xdna_gemm_pack_tile(const float *         matrix,
                              uint32_t              rows,
                              uint32_t              columns,
                              uint64_t              stride,
                              uint64_t              in_row,
                              uint64_t              in_column,
                              uint32_t              tile_rows,
                              uint32_t              tile_k,
                              uint8_t *             at,
                              xdna_rounding         rounding,
                              xdna_tile_order       order,
                              const xdna_row_norm * norm = nullptr) {
    if (in_row >= rows || in_column >= columns) {
        // the whole tile is outside the matrix: zeros
        const size_t bytes = size_t(tile_rows) * tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
        std::memset(at, 0, bytes);
        return at + bytes;
    }
    bool finite   = true;
    auto group_fn = [&](uint32_t in_row_group, uint32_t in_group_k) {
        const uint64_t row    = in_row + uint64_t(in_row_group) * XDNA_BLOCK;
        const uint64_t column = in_column + uint64_t(in_group_k) * XDNA_BLOCK;
        if (rounding == XDNA_ROUNDING_NEAREST && row + XDNA_BLOCK <= rows && column + XDNA_BLOCK <= columns) {
            // 8 rows of the same 8 columns, all of them inside the matrix: the fast encoder takes them at once
            if (norm != nullptr) {
                // normalised first, (value * scale of its row) * weight of its column, as the encoder reads them (llama.cpp-
                // xdna; before, value by value into a temporary, with scalar products)
                finite = xdna_bfp16_encode_nearest_normed(matrix + row * stride + column, stride, XDNA_BLOCK,
                                                          norm->scales + row, norm->weights + column, at) &&
                         finite;
            } else {
                finite = xdna_bfp16_encode_nearest(matrix + row * stride + column, stride, XDNA_BLOCK, at) && finite;
            }
            at += XDNA_BLOCK * XDNA_BLOCK_BYTES;
            return;
        }
        for (uint32_t line = 0; line < XDNA_BLOCK; line++) {
            finite =
                xdna_gemm_pack_block(matrix, rows, columns, stride, row + line, column, at, rounding, norm) && finite;
            at += XDNA_BLOCK_BYTES;
        }
    };
    const uint32_t row_groups = tile_rows / XDNA_BLOCK;
    const uint32_t groups_k   = tile_k / XDNA_BLOCK;
    switch (order) {
        case XDNA_TILE_ORDER_ROWS:
            for (uint32_t row_group = 0; row_group < row_groups; row_group++) {
                for (uint32_t group_k = 0; group_k < groups_k; group_k++) {
                    group_fn(row_group, group_k);
                }
            }
            break;
        case XDNA_TILE_ORDER_SETS:
            for (uint32_t first = 0; first < row_groups; first += 3) {
                const uint32_t count = std::min(3u, row_groups - first);
                for (uint32_t group_k = 0; group_k < groups_k; group_k++) {
                    for (uint32_t j = 0; j < count; j++) {
                        group_fn(first + j, group_k);
                    }
                }
            }
            break;
        default:
            for (uint32_t row_pair = 0; row_pair < row_groups / 2; row_pair++) {
                for (uint32_t pair_k = 0; pair_k < groups_k / 2; pair_k++) {
                    for (uint32_t row_group = 0; row_group < 2; row_group++) {
                        for (uint32_t group_k = 0; group_k < 2; group_k++) {
                            group_fn(row_pair * 2 + row_group, pair_k * 2 + group_k);
                        }
                    }
                }
            }
            break;
    }
    return finite ? at : nullptr;
}

// values from which a conversion is shared between the threads: under it, waking them costs more than it saves
const uint64_t XDNA_SHARED_VALUES = 1u << 18;

// Pieces to cut every one of parts parts of a conversion into, each of steps steps, so that the threads of workers
// get about 4 pieces each: with a batch of 512 rows a conversion has 8 parts (bands of A, columns of cores), one per
// thread, and the threads that run slower (half of the cores of this processor) left the others waiting.
uint32_t xdna_gemm_pieces(const xdna_workers * workers, uint32_t parts, uint32_t steps) {
    const uint32_t threads = workers != nullptr ? workers->get_threads() : 1;
    if (threads <= 1 || parts == 0 || steps <= 1) {
        return 1;
    }
    const uint32_t wanted = (4 * threads + parts - 1) / parts;
    return std::min(wanted, steps);
}

// runs task(0) ... task(count - 1): on the threads of workers when there are and shared says so
void xdna_gemm_for_each(xdna_workers *                        workers,
                        bool                                  shared,
                        uint32_t                              count,
                        const std::function<void(uint32_t)> & task) {
    if (workers != nullptr && shared) {
        workers->for_each(count, task);
        return;
    }
    for (uint32_t i = 0; i < count; i++) {
        task(i);
    }
}

}  // namespace

uint8_t * xdna_pack_tile_rows(const float * matrix,
                              uint32_t      rows,
                              uint32_t      columns,
                              uint64_t      row,
                              uint64_t      column,
                              uint32_t      tile_rows,
                              uint32_t      tile_k,
                              uint8_t *     at,
                              xdna_rounding rounding) {
    return xdna_gemm_pack_tile(matrix, rows, columns, columns, row, column, tile_rows, tile_k, at, rounding,
                               XDNA_TILE_ORDER_ROWS);
}

bool xdna_gemm_steps3(const xdna_overlay & overlay) {
    return xdna_gemm_steps3_impl(overlay);
}

uint8_t * xdna_pack_tile_a(const float * tile,
                           uint32_t      rows,
                           uint32_t      tile_m,
                           uint32_t      tile_k,
                           uint8_t *     at,
                           xdna_rounding rounding,
                           bool          steps3) {
    return xdna_gemm_pack_tile(tile, rows, tile_k, tile_k, 0, 0, tile_m, tile_k, at, rounding,
                               steps3 ? XDNA_TILE_ORDER_ROWS : XDNA_TILE_ORDER_PAIRS);
}

bool xdna_gemm_limits(const xdna_overlay & overlay, uint32_t & in_max_k, uint32_t & in_max_n, std::string & error) {
    const uint32_t streams_a = xdna_gemm_streams_a(overlay);
    const uint32_t streams_b = xdna_gemm_streams_b(overlay);
    if (overlay.tile_m == 0 || overlay.tile_k == 0 || overlay.tile_n == 0 || streams_a == 0 || streams_b == 0) {
        error = "the overlay has no tiles or no streams";
        return false;
    }
    if (overlay.fixed_k != 0 || overlay.fixed_n != 0) {
        error = "the overlay is built for K = " + std::to_string(overlay.fixed_k) +
                " and N = " + std::to_string(overlay.fixed_n) + " only";
        return false;
    }

    // what the counters of the cores and the sizes of the buffers hold with room to spare
    const uint64_t largest = 0x40000000u;
    const uint64_t step_n  = uint64_t(overlay.tile_n) * streams_b;
    uint64_t       max_k   = largest / overlay.tile_k * overlay.tile_k;
    uint64_t       max_n   = largest / step_n * step_n;

    uint64_t sends = XDNA_SHIM_REPEAT_MAX;  // with the bands of A coming from the host, it repeats every one
    if (overlay.layout == XDNA_GEMM_LAYOUT_COLUMNS) {
        if (overlay.bands.empty()) {
            error = "the overlay keeps the bands of A in its memory tiles but does not say how to set them";
            return false;
        }
        // A band of A, tile_m rows of K values, has to fit in the buffer of its memory tile and in the length of a
        // buffer descriptor, and a lock counts how many times it goes to the cores.
        const uint64_t words = overlay.band_words < XDNA_MEM_LENGTH_MAX ? overlay.band_words : XDNA_MEM_LENGTH_MAX;
        const uint64_t fits =
            words * 4 * XDNA_BLOCK / (uint64_t(XDNA_BLOCK_BYTES) * overlay.tile_m) / overlay.tile_k * overlay.tile_k;
        max_k = fits < max_k ? fits : max_k;
        sends = XDNA_MEM_SENDS_MAX;
    }
    max_n = sends * step_n < max_n ? sends * step_n : max_n;

    if (max_k == 0 || max_n == 0) {
        error = "the memory tiles of the overlay do not hold a band of A";
        return false;
    }
    in_max_k = uint32_t(max_k);
    in_max_n = uint32_t(max_n);
    return true;
}

bool xdna_gemm_shape_fn(const xdna_overlay & overlay,
                        uint32_t             m,
                        uint32_t             k,
                        uint32_t             n,
                        xdna_gemm_shape &    shape,
                        std::string &        error,
                        xdna_prompt_format   format) {
    if (m == 0 || k == 0 || n == 0) {
        error = "the sizes of a multiplication cannot be 0";
        return false;
    }
    if (overlay.tile_m == 0 || overlay.tile_k == 0 || overlay.tile_n == 0 || xdna_gemm_streams_a(overlay) == 0 ||
        xdna_gemm_streams_b(overlay) == 0) {
        error = "the overlay has no tiles or no streams";
        return false;
    }
    const uint32_t step_k = format == XDNA_PROMPT_FORMAT_Q6_K ? overlay.tile_k * 4 : overlay.tile_k;
    shape.m               = m;
    shape.k               = k;
    shape.n               = n;
    shape.padded_m        = xdna_gemm_round_up(m, overlay.tile_m * xdna_gemm_streams_a(overlay));
    // with fewer tiles of K than the cores take outside of their loop, the rest are zeros
    shape.padded_k = xdna_gemm_round_up(std::max(k, overlay.tile_k * xdna_gemm_tiles_k_outside(overlay)), step_k);
    shape.padded_n = xdna_gemm_round_up(n, overlay.tile_n * xdna_gemm_streams_b(overlay));
    if (shape.padded_m == 0 || shape.padded_k == 0 || shape.padded_n == 0) {
        error = "the multiplication is too large";
        return false;
    }
    return true;
}

uint64_t xdna_gemm_bytes_b(const xdna_overlay & overlay, const xdna_gemm_shape & shape, xdna_prompt_format format) {
    (void) overlay;
    const uint64_t bfp_bytes = uint64_t(shape.padded_k) * shape.padded_n / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    return format == XDNA_PROMPT_FORMAT_Q6_K ? bfp_bytes / 4 * 3 : bfp_bytes;
}

bool xdna_gemm_pack_a(const xdna_overlay &    overlay,
                      const xdna_gemm_shape & shape,
                      const float *           a,
                      uint8_t *               buffer,
                      xdna_rounding           rounding,
                      xdna_workers *          workers,
                      uint64_t                in_stride,
                      const xdna_row_norm *   norm) {
    const uint64_t    stride     = in_stride != 0 ? in_stride : shape.k;
    // [bands of tile_m rows][tiles along K][tile]: every band is a stretch of the buffer of its own
    const uint32_t    bands      = shape.padded_m / overlay.tile_m;
    const uint32_t    tiles      = shape.padded_k / overlay.tile_k;
    const uint64_t    tile_bytes = uint64_t(overlay.tile_m) * overlay.tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const uint64_t    band_bytes = uint64_t(tiles) * tile_bytes;
    const bool        shared     = uint64_t(shape.m) * shape.k >= XDNA_SHARED_VALUES;
    // every band in pieces of consecutive tiles along K, each a stretch of the buffer of its own
    const uint32_t    n_pieces   = shared ? xdna_gemm_pieces(workers, bands, tiles) : 1;
    const uint32_t    per_piece  = (tiles + n_pieces - 1) / n_pieces;
    std::atomic<bool> finite(true);
    auto              piece_fn = [&](uint32_t index) {
        const uint32_t band  = index / n_pieces;
        const uint32_t first = (index % n_pieces) * per_piece;
        const uint32_t end   = std::min(tiles, first + per_piece);
        uint8_t *      at    = buffer + band * band_bytes + first * tile_bytes;
        for (uint32_t tile = first; at != nullptr && tile < end; tile++) {
            at = xdna_gemm_pack_tile(a, shape.m, shape.k, stride, uint64_t(band) * overlay.tile_m,
                                                  uint64_t(tile) * overlay.tile_k, overlay.tile_m, overlay.tile_k, at, rounding,
                                     xdna_gemm_steps3_impl(overlay) ? XDNA_TILE_ORDER_ROWS : XDNA_TILE_ORDER_PAIRS,
                                                  norm);
        }
        if (at == nullptr) {
            finite = false;
        }
    };
    xdna_gemm_for_each(workers, shared, bands * n_pieces, piece_fn);
    return finite;
}

bool xdna_gemm_pack_b(const xdna_overlay &    overlay,
                      const xdna_gemm_shape & shape,
                      const float *           transposed_b,
                      uint8_t *               buffer,
                      xdna_rounding           rounding,
                      xdna_workers *          workers) {
    // [streams of B][turns of the stream][tiles along K][tile]: the stream s carries the tile columns s, s + streams...
    // Every tile column is a stretch of the buffer of its own. Split, [streams of B][pieces][turns][tiles along K]
    // [piece of a tile]: every piece of the tiles of a stream goes through a stream of the overlay of its own.
    const uint32_t        streams      = xdna_gemm_streams_b(overlay);
    const uint32_t        split        = overlay.split;
    const uint32_t        turns        = shape.padded_n / (overlay.tile_n * streams);
    const uint32_t        tiles        = shape.padded_k / overlay.tile_k;
    const uint64_t        tile_bytes   = uint64_t(overlay.tile_n) * overlay.tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const uint64_t        column_bytes = uint64_t(tiles) * tile_bytes;
    const uint64_t        piece_bytes  = tile_bytes / split;
    const uint64_t        piece_run    = uint64_t(turns) * tiles * piece_bytes;  // a piece of all the tiles of a stream
    const xdna_tile_order order        = xdna_gemm_steps3_impl(overlay) ? XDNA_TILE_ORDER_SETS : XDNA_TILE_ORDER_PAIRS;
    std::atomic<bool>     finite(true);
    auto                  column_fn = [&](uint32_t index) {
        const uint32_t stream      = index / turns;
        const uint32_t turn        = index % turns;
        const uint64_t column_of_b = (uint64_t(turn) * streams + stream) * overlay.tile_n;
        if (split == 1) {
            uint8_t * at = buffer + index * column_bytes;
            for (uint32_t tile = 0; at != nullptr && tile < tiles; tile++) {
                at = xdna_gemm_pack_tile(transposed_b, shape.n, shape.k, shape.k, column_of_b,
                                                          uint64_t(tile) * overlay.tile_k, overlay.tile_n, overlay.tile_k, at, rounding,
                                                          order);
            }
            if (at == nullptr) {
                finite = false;
            }
            return;
        }
        // split: every tile is written whole here and its pieces go to their places
        std::vector<uint8_t> tile_arr(tile_bytes);
        for (uint32_t tile = 0; tile < tiles; tile++) {
            if (xdna_gemm_pack_tile(transposed_b, shape.n, shape.k, shape.k, column_of_b,
                                                     uint64_t(tile) * overlay.tile_k, overlay.tile_n, overlay.tile_k, tile_arr.data(),
                                                     rounding, order) == nullptr) {
                finite = false;
                return;
            }
            for (uint32_t piece = 0; piece < split; piece++) {
                uint8_t * to = buffer + (uint64_t(stream) * split + piece) * piece_run +
                               (uint64_t(turn) * tiles + tile) * piece_bytes;
                std::memcpy(to, tile_arr.data() + piece * piece_bytes, piece_bytes);
            }
        }
    };
    xdna_gemm_for_each(workers, uint64_t(shape.n) * shape.k >= XDNA_SHARED_VALUES, streams * turns, column_fn);
    return finite;
}

bool xdna_gemm_pack_b_rows(const xdna_overlay &         overlay,
                           const xdna_gemm_shape &      shape,
                           const xdna_gemm_row_reader & read_row,
                           uint8_t *                    buffer,
                           xdna_rounding                rounding,
                           xdna_workers *               workers) {
    const uint32_t        streams      = xdna_gemm_streams_b(overlay);
    const uint32_t        split        = overlay.split;
    const uint32_t        turns        = shape.padded_n / (overlay.tile_n * streams);
    const uint32_t        tiles        = shape.padded_k / overlay.tile_k;
    const uint64_t        tile_bytes   = uint64_t(overlay.tile_n) * overlay.tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const uint64_t        column_bytes = uint64_t(tiles) * tile_bytes;
    const uint64_t        piece_bytes  = tile_bytes / split;
    const uint64_t        piece_run    = uint64_t(turns) * tiles * piece_bytes;
    const xdna_tile_order order        = xdna_gemm_steps3_impl(overlay) ? XDNA_TILE_ORDER_SETS : XDNA_TILE_ORDER_PAIRS;
    std::atomic<bool>     finite(true);
    auto                  column_fn = [&](uint32_t index) {
        const uint32_t stream      = index / turns;
        const uint32_t turn        = index % turns;
        const uint64_t column_of_b = (uint64_t(turn) * streams + stream) * overlay.tile_n;
        const uint32_t rows =
            column_of_b >= shape.n ? 0 : uint32_t(std::min<uint64_t>(overlay.tile_n, uint64_t(shape.n) - column_of_b));
        thread_local std::vector<float> strip;
        strip.resize(size_t(overlay.tile_n) * shape.k);
        for (uint32_t r = 0; r < rows; r++) {
            read_row(uint32_t(column_of_b + r), strip.data() + size_t(r) * shape.k);
        }
        if (split == 1) {
            uint8_t * at = buffer + index * column_bytes;
            for (uint32_t tile = 0; at != nullptr && tile < tiles; tile++) {
                at = xdna_gemm_pack_tile(strip.data(), rows, shape.k, shape.k, 0, uint64_t(tile) * overlay.tile_k,
                                                          overlay.tile_n, overlay.tile_k, at, rounding, order);
            }
            if (at == nullptr) {
                finite = false;
            }
            return;
        }
        std::vector<uint8_t> tile_arr(tile_bytes);
        for (uint32_t tile = 0; tile < tiles; tile++) {
            if (xdna_gemm_pack_tile(strip.data(), rows, shape.k, shape.k, 0, uint64_t(tile) * overlay.tile_k,
                                                     overlay.tile_n, overlay.tile_k, tile_arr.data(), rounding, order) == nullptr) {
                finite = false;
                return;
            }
            for (uint32_t piece = 0; piece < split; piece++) {
                uint8_t * to = buffer + (uint64_t(stream) * split + piece) * piece_run +
                               (uint64_t(turn) * tiles + tile) * piece_bytes;
                std::memcpy(to, tile_arr.data() + piece * piece_bytes, piece_bytes);
            }
        }
    };
    xdna_gemm_for_each(workers, uint64_t(shape.n) * shape.k >= XDNA_SHARED_VALUES, streams * turns, column_fn);
    return finite;
}

namespace {

uint16_t xdna_gemm_gemm_half_as_bf16(const uint8_t * from) {
    uint16_t half = 0;
    std::memcpy(&half, from, 2);
    return xdna_bf16_from_float(xdna_half_to_float(half));
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx2"))) void xdna_gemm_gemm_pack_slice_q6_k(__m128i lo, __m128i hi, uint32_t * out) {
    const __m128i pack = _mm_set1_epi16(0x1001);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(out),
                     _mm_packus_epi16(_mm_maddubs_epi16(lo, pack), _mm_maddubs_epi16(hi, pack)));
}

__attribute__((target("avx2"))) void xdna_gemm_pack_col_q6_k_avx2(const uint8_t * const * blocks,
                                                                  uint32_t                half,
                                                                  uint8_t *               col) {
    alignas(32) uint32_t low32[8][16];
    alignas(32) uint32_t top32[4][16];
    uint16_t             d[16] = {};
    const __m128i        mask4 = _mm_set1_epi8(0x0f);
    const __m256i        mask2 = _mm256_set1_epi8(0x03);
    std::memset(col + 32, 0, 64);
    for (uint32_t j = 0; j < 8; j++) {
        if (blocks[j] == nullptr) {
            std::memset(low32[j], 0, sizeof(low32[j]));
            continue;
        }
        const uint8_t * block = blocks[j];
        d[j]                  = xdna_gemm_gemm_half_as_bf16(block + 208);
        for (uint32_t s = 0; s < 8; s++) {
            col[32 + s * 8 + j] = block[192 + 8 * half + s];
        }
        const uint8_t * ql = block + 64 * half;
        const __m128i   q0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql));
        const __m128i   q1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql + 16));
        const __m128i   q2 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql + 32));
        const __m128i   q3 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(ql + 48));
        xdna_gemm_gemm_pack_slice_q6_k(_mm_and_si128(q0, mask4), _mm_and_si128(q1, mask4), &low32[j][0]);
        xdna_gemm_gemm_pack_slice_q6_k(_mm_and_si128(q2, mask4), _mm_and_si128(q3, mask4), &low32[j][4]);
        xdna_gemm_gemm_pack_slice_q6_k(_mm_and_si128(_mm_srli_epi16(q0, 4), mask4),
                                       _mm_and_si128(_mm_srli_epi16(q1, 4), mask4), &low32[j][8]);
        xdna_gemm_gemm_pack_slice_q6_k(_mm_and_si128(_mm_srli_epi16(q2, 4), mask4),
                                       _mm_and_si128(_mm_srli_epi16(q3, 4), mask4), &low32[j][12]);
    }
    for (uint32_t j = 0; j < 4; j++) {
        const __m256i lo        = blocks[j] != nullptr ?
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blocks[j] + 128 + 32 * half)) :
                                      _mm256_setzero_si256();
        const __m256i hi        = blocks[j + 4] != nullptr ?
                                      _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blocks[j + 4] + 128 + 32 * half)) :
                                      _mm256_setzero_si256();
        const __m256i fields[4] = {
            _mm256_or_si256(_mm256_and_si256(lo, mask2), _mm256_slli_epi16(_mm256_and_si256(hi, mask2), 2)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 2), mask2),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 2), mask2), 2)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 4), mask2),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 4), mask2), 2)),
            _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lo, 6), mask2),
                            _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hi, 6), mask2), 2)),
        };
        for (uint32_t k = 0; k < 4; k++) {
            xdna_gemm_gemm_pack_slice_q6_k(_mm256_castsi256_si128(fields[k]), _mm256_extracti128_si256(fields[k], 1),
                                           &top32[j][4 * k]);
        }
    }
    std::memcpy(col, d, sizeof(d));
    for (uint32_t group = 0; group < 16; group++) {
        uint32_t out_low[8];
        uint32_t out_top[4];
        for (uint32_t j = 0; j < 8; j++) {
            out_low[j] = low32[j][group];
        }
        for (uint32_t j = 0; j < 4; j++) {
            out_top[j] = top32[j][group];
        }
        std::memcpy(col + 96 + group * 32, out_low, sizeof(out_low));
        std::memcpy(col + 608 + group * 16, out_top, sizeof(out_top));
    }
}
#endif

void xdna_gemm_pack_col_q6_k(const uint8_t * const * blocks, uint32_t half, uint8_t * col) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    static const bool has_avx2 = __builtin_cpu_supports("avx2");
    if (has_avx2) {
        xdna_gemm_pack_col_q6_k_avx2(blocks, half, col);
        return;
    }
#endif
    uint8_t  low_arr[8][128] = {};
    uint8_t  top[8][128]     = {};
    uint16_t d[16]           = {};
    std::memset(col, 0, 864);
    for (uint32_t j = 0; j < 8; j++) {
        if (blocks[j] == nullptr) {
            continue;
        }
        const uint8_t * block = blocks[j];
        const uint8_t * ql    = block + 64 * half;
        const uint8_t * qh    = block + 128 + 32 * half;
        d[j]                  = xdna_gemm_gemm_half_as_bf16(block + 208);
        for (uint32_t s = 0; s < 8; s++) {
            col[32 + s * 8 + j] = block[192 + 8 * half + s];
        }
        for (uint32_t k = 0; k < 4; k++) {
            for (uint32_t l = 0; l < 32; l++) {
                const uint32_t v    = 32 * k + l;
                const uint8_t  byte = ql[(k % 2) * 32 + l];
                low_arr[j][v]       = k < 2 ? (byte & 0xf) : (byte >> 4);
                top[j][v]           = (qh[l] >> (2 * k)) & 3;
            }
        }
    }
    std::memcpy(col, d, sizeof(d));
    for (uint32_t group = 0; group < 16; group++) {
        uint8_t * to_low = col + 96 + group * 32;
        for (uint32_t n = 0; n < 64; n += 2) {
            const uint32_t first  = low_arr[n / 8][group * 8 + n % 8];
            const uint32_t second = low_arr[(n + 1) / 8][group * 8 + (n + 1) % 8];
            to_low[n / 2]         = uint8_t((first & 0xf) | ((second & 0xf) << 4));
        }
        uint8_t * to_top = col + 608 + group * 16;
        for (uint32_t k = 0; k < 32; k++) {
            const uint32_t low   = top[k / 8][group * 8 + k % 8];
            const uint32_t high  = top[(k + 32) / 8][group * 8 + (k + 32) % 8];
            const uint32_t field = low | (high << 2);
            to_top[k / 2] |= uint8_t(k % 2 == 0 ? field : field << 4);
        }
    }
}

}  // namespace

bool xdna_gemm_pack_bq6_k(const xdna_overlay &             overlay,
                          const xdna_gemm_shape &          shape,
                          const xdna_gemm_row_ptr_reader & row_ptr,
                          uint8_t *                        buffer,
                          xdna_workers *                   workers) {
    if (overlay.comp_b != 1 || overlay.split != 1 || overlay.tile_k != 128 || overlay.tile_n != 64 ||
        shape.k % 256 != 0 || shape.padded_k % 512 != 0) {
        return false;
    }
    const uint32_t streams      = xdna_gemm_streams_b(overlay);
    const uint32_t turns        = shape.padded_n / (overlay.tile_n * streams);
    const uint32_t tiles        = shape.padded_k / overlay.tile_k;
    const uint64_t tile_bytes   = 6912;
    const uint64_t column_bytes = uint64_t(tiles) * tile_bytes;
    const uint32_t supers_valid = shape.k / 256;
    auto           column_fn    = [&](uint32_t index) {
        const uint32_t  stream      = index / turns;
        const uint32_t  turn        = index % turns;
        const uint64_t  column_of_b = (uint64_t(turn) * streams + stream) * overlay.tile_n;
        const uint8_t * rows[64]    = {};
        for (uint32_t r = 0; r < 64; r++) {
            rows[r] = column_of_b + r < shape.n ? row_ptr(uint32_t(column_of_b + r)) : nullptr;
        }
        uint8_t * col_out = buffer + index * column_bytes;
        for (uint32_t tile = 0; tile < tiles; tile++) {
            uint8_t *      tile_at = col_out + uint64_t(tile) * tile_bytes;
            const uint32_t super   = tile / 2;
            const uint32_t half    = tile % 2;
            if (super >= supers_valid) {
                std::memset(tile_at, 0, tile_bytes);
                continue;
            }
            for (uint32_t g = 0; g < 8; g++) {
                const uint8_t * blocks[8];
                for (uint32_t j = 0; j < 8; j++) {
                    const uint8_t * row_base = rows[g * 8 + j];
                    blocks[j]                = row_base != nullptr ? row_base + size_t(super) * 210 : nullptr;
                }
                xdna_gemm_pack_col_q6_k(blocks, half, tile_at + g * 864);
            }
        }
    };
    xdna_gemm_for_each(workers, uint64_t(shape.n) * shape.k >= XDNA_SHARED_VALUES, streams * turns, column_fn);
    return true;
}

bool xdna_gemm_pack_bq8_0(const xdna_overlay &             overlay,
                          const xdna_gemm_shape &          shape,
                          const xdna_gemm_row_ptr_reader & row_ptr,
                          uint8_t *                        buffer,
                          xdna_workers *                   workers) {
    if (overlay.comp_b != 1 || overlay.split != 1 || overlay.tile_k != 128 || overlay.tile_n != 64 ||
        shape.k % 32 != 0) {
        return false;
    }
    const uint32_t streams      = xdna_gemm_streams_b(overlay);
    const uint32_t turns        = shape.padded_n / (overlay.tile_n * streams);
    const uint32_t tiles        = shape.padded_k / overlay.tile_k;
    const uint64_t tile_bytes   = 9216;
    const uint64_t column_bytes = uint64_t(tiles) * tile_bytes;
    const uint32_t subs_total   = shape.k / 32;
    auto           column_fn    = [&](uint32_t index) {
        const uint32_t  stream      = index / turns;
        const uint32_t  turn        = index % turns;
        const uint64_t  column_of_b = (uint64_t(turn) * streams + stream) * overlay.tile_n;
        const uint8_t * rows[64]    = {};
        for (uint32_t r = 0; r < 64; r++) {
            rows[r] = column_of_b + r < shape.n ? row_ptr(uint32_t(column_of_b + r)) : nullptr;
        }
        uint8_t * col_out = buffer + index * column_bytes;
        for (uint32_t tile = 0; tile < tiles; tile++) {
            uint8_t *      tile_at  = col_out + uint64_t(tile) * tile_bytes;
            const uint32_t sub_base = tile * 4;
            std::memset(tile_at + 8704, 0, 512);
            if (sub_base >= subs_total) {
                std::memset(tile_at, 0, 8704);
                continue;
            }
            const uint32_t valid_subs = std::min<uint32_t>(4u, subs_total - sub_base);
            for (uint32_t g = 0; g < 8; g++) {
                uint8_t *  col    = tile_at + g * 1088;
                uint16_t * scales = reinterpret_cast<uint16_t *>(col);
                uint64_t * values = reinterpret_cast<uint64_t *>(col + 64);
                for (uint32_t j = 0; j < 8; j++) {
                    const uint8_t * row_base = rows[g * 8 + j];
                    const uint32_t  sub_cnt  = row_base != nullptr ? valid_subs : 0u;
                    for (uint32_t s = 0; s < sub_cnt; s++) {
                        const uint8_t * block = row_base + size_t(sub_base + s) * 34;
                        scales[s * 8 + j]     = xdna_gemm_gemm_half_as_bf16(block);
                        uint64_t runs[4];
                        std::memcpy(runs, block + 2, 32);
                        values[(s * 4 + 0) * 8 + j] = runs[0];
                        values[(s * 4 + 1) * 8 + j] = runs[1];
                        values[(s * 4 + 2) * 8 + j] = runs[2];
                        values[(s * 4 + 3) * 8 + j] = runs[3];
                    }
                    for (uint32_t s = sub_cnt; s < 4; s++) {
                        scales[s * 8 + j]           = 0;
                        values[(s * 4 + 0) * 8 + j] = 0;
                        values[(s * 4 + 1) * 8 + j] = 0;
                        values[(s * 4 + 2) * 8 + j] = 0;
                        values[(s * 4 + 3) * 8 + j] = 0;
                    }
                }
            }
        }
    };
    xdna_gemm_for_each(workers, uint64_t(shape.n) * shape.k >= XDNA_SHARED_VALUES, streams * turns, column_fn);
    return true;
}

namespace {

// a sum of C, as the overlay gives it back, as a float
inline float xdna_gemm_sum_of(const float * at) {
    return *at;
}

inline float xdna_gemm_sum_of(const uint16_t * at) {
    return xdna_bf16_to_float(*at);
}

// Writes 8 sums of C as floats at to, which is aligned to 16 bytes: past the cache when it can, as C is written
// once and is larger than the cache, and a store into the cache first reads the line it goes to.
inline void xdna_gemm_write_eight(float * to, const float * from) {
#if defined(__x86_64__)
    _mm_stream_ps(to, _mm_loadu_ps(from));
    _mm_stream_ps(to + 4, _mm_loadu_ps(from + 4));
#else
    std::memcpy(to, from, 8 * sizeof(float));
#endif
}

inline void xdna_gemm_write_eight(float * to, const uint16_t * from) {
#if defined(__x86_64__)
    // a bfloat16 is the upper half of a float: next to a zero below it, it is the float
    const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from));
    const __m128i zero = _mm_setzero_si128();
    _mm_stream_ps(to, _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bits)));
    _mm_stream_ps(to + 4, _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bits)));
#else
    for (uint32_t i = 0; i < 8; i++) {
        to[i] = xdna_bf16_to_float(from[i]);
    }
#endif
}

// Adds 8 sums of C to the 8 floats at to: the pieces of a matrix along its inputs after the first, in the order
// they come (the first one is written, the others added one after the other).
inline void xdna_gemm_add_eight(float * to, const float * from) {
    for (uint32_t i = 0; i < 8; i++) {
        to[i] += from[i];
    }
}

inline void xdna_gemm_add_eight(float * to, const uint16_t * from) {
#if defined(__x86_64__)
    const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from));
    const __m128i zero = _mm_setzero_si128();
    _mm_storeu_ps(to, _mm_add_ps(_mm_loadu_ps(to), _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bits))));
    _mm_storeu_ps(to + 4, _mm_add_ps(_mm_loadu_ps(to + 4), _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bits))));
#else
    for (uint32_t i = 0; i < 8; i++) {
        to[i] += xdna_bf16_to_float(from[i]);
    }
#endif
}

// 8 sums of C with a residual sum: to[i] = (base[i] + sum) + also[i], or sum + also[i] when
// base is null (see xdna_gemm_target). to can be base or also: the 8 values are read before they are written.
inline void xdna_gemm_residual_eight(float * to, const float * base, const float * from, const float * also) {
    float values[8];
    for (uint32_t i = 0; i < 8; i++) {
        values[i] = base != nullptr ? base[i] + from[i] : from[i];
        values[i] = values[i] + also[i];
    }
    std::memcpy(to, values, sizeof(values));
}

inline void xdna_gemm_residual_eight(float * to, const float * base, const uint16_t * from, const float * also) {
#if defined(__x86_64__)
    const __m128i bits = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from));
    const __m128i zero = _mm_setzero_si128();
    __m128        low  = _mm_castsi128_ps(_mm_unpacklo_epi16(zero, bits));
    __m128        high = _mm_castsi128_ps(_mm_unpackhi_epi16(zero, bits));
    if (base != nullptr) {
        low  = _mm_add_ps(_mm_loadu_ps(base), low);
        high = _mm_add_ps(_mm_loadu_ps(base + 4), high);
    }
    low  = _mm_add_ps(low, _mm_loadu_ps(also));
    high = _mm_add_ps(high, _mm_loadu_ps(also + 4));
    _mm_storeu_ps(to, low);
    _mm_storeu_ps(to + 4, high);
#else
    float values[8];
    for (uint32_t i = 0; i < 8; i++) {
        values[i] = base != nullptr ? base[i] + xdna_bf16_to_float(from[i]) : xdna_bf16_to_float(from[i]);
        values[i] = values[i] + also[i];
    }
    std::memcpy(to, values, sizeof(values));
#endif
}

// the target that takes the output output, or none
inline const xdna_gemm_target * xdna_gemm_target_of(const xdna_gemm_target * targets,
                                                    uint32_t                 in_targets,
                                                    uint64_t                 output) {
    for (uint32_t i = 0; i < in_targets; i++) {
        if (output >= targets[i].first && output - targets[i].first < targets[i].count) {
            return &targets[i];
        }
    }
    return nullptr;
}

#if defined(__x86_64__)
const bool XDNA_HAS_GEMM_AVX2 = __builtin_cpu_supports("avx2") != 0;

__attribute__((target("avx2"))) inline void xdna_gemm_write_sixteen_bf16_avx2(float * to, const uint16_t * from) {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from + 8));
    _mm256_stream_ps(to, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(lo), 16)));
    _mm256_stream_ps(to + 8, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(hi), 16)));
}

__attribute__((target("avx2"))) inline void xdna_gemm_add_sixteen_bf16_avx2(float * to, const uint16_t * from) {
    const __m128i lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from));
    const __m128i hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(from + 8));
    _mm256_storeu_ps(
        to, _mm256_add_ps(_mm256_loadu_ps(to), _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(lo), 16))));
    _mm256_storeu_ps(to + 8, _mm256_add_ps(_mm256_loadu_ps(to + 8),
                                           _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(hi), 16))));
}

__attribute__((target("avx2"))) inline void xdna_gemm_residual_sixteen_bf16_avx2(float *          to,
                                                                                 const float *    base,
                                                                                 const uint16_t * from,
                                                                                 const float *    also) {
    __m256 lo = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(from))), 16));
    __m256 hi = _mm256_castsi256_ps(
        _mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i *>(from + 8))), 16));
    if (base != nullptr) {
        lo = _mm256_add_ps(_mm256_loadu_ps(base), lo);
        hi = _mm256_add_ps(_mm256_loadu_ps(base + 8), hi);
    }
    lo = _mm256_add_ps(lo, _mm256_loadu_ps(also));
    hi = _mm256_add_ps(hi, _mm256_loadu_ps(also + 8));
    _mm256_storeu_ps(to, lo);
    _mm256_storeu_ps(to + 8, hi);
}

__attribute__((target("avx2"))) inline void xdna_gemm_load_bf16_pair_run_avx2(const uint16_t * gate,
                                                                              const uint16_t * up,
                                                                              float *          gate_out,
                                                                              float *          up_out,
                                                                              uint32_t         run) {
    uint32_t i = 0;
    for (; i + 16 <= run; i += 16) {
        const __m128i g_lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(gate + i));
        const __m128i g_hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(gate + i + 8));
        const __m128i u_lo = _mm_loadu_si128(reinterpret_cast<const __m128i *>(up + i));
        const __m128i u_hi = _mm_loadu_si128(reinterpret_cast<const __m128i *>(up + i + 8));
        _mm256_storeu_ps(gate_out + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(g_lo), 16)));
        _mm256_storeu_ps(gate_out + i + 8, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(g_hi), 16)));
        _mm256_storeu_ps(up_out + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u_lo), 16)));
        _mm256_storeu_ps(up_out + i + 8, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u_hi), 16)));
    }
    for (; i + 8 <= run; i += 8) {
        const __m128i g = _mm_loadu_si128(reinterpret_cast<const __m128i *>(gate + i));
        const __m128i u = _mm_loadu_si128(reinterpret_cast<const __m128i *>(up + i));
        _mm256_storeu_ps(gate_out + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(g), 16)));
        _mm256_storeu_ps(up_out + i, _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(u), 16)));
    }
    for (; i < run; i++) {
        gate_out[i] = xdna_bf16_to_float(gate[i]);
        up_out[i]   = xdna_bf16_to_float(up[i]);
    }
}
#endif

// a row of count sums of C into the floats at to; past the cache from the first float aligned to
// 16 bytes (see xdna_gemm_write_eight)
template <typename T> void xdna_gemm_write_row(float * to, const T * from, uint64_t count) {
    uint64_t i = 0;
#if defined(__x86_64__)
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (XDNA_HAS_GEMM_AVX2) {
            for (; i < count && reinterpret_cast<uintptr_t>(to + i) % 32 != 0; i++) {
                to[i] = xdna_gemm_sum_of(from + i);
            }
            for (; i + 16 <= count; i += 16) {
                xdna_gemm_write_sixteen_bf16_avx2(to + i, from + i);
            }
        }
    }
#endif
    for (; i < count && reinterpret_cast<uintptr_t>(to + i) % 16 != 0; i++) {
        to[i] = xdna_gemm_sum_of(from + i);
    }
    for (; i + XDNA_BLOCK <= count; i += XDNA_BLOCK) {
        xdna_gemm_write_eight(to + i, from + i);
    }
    for (; i < count; i++) {
        to[i] = xdna_gemm_sum_of(from + i);
    }
}

// the same added to the floats at to
template <typename T> void xdna_gemm_add_row(float * to, const T * from, uint64_t count) {
    uint64_t i = 0;
#if defined(__x86_64__)
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (XDNA_HAS_GEMM_AVX2) {
            for (; i + 16 <= count; i += 16) {
                xdna_gemm_add_sixteen_bf16_avx2(to + i, from + i);
            }
        }
    }
#endif
    for (; i + XDNA_BLOCK <= count; i += XDNA_BLOCK) {
        xdna_gemm_add_eight(to + i, from + i);
    }
    for (; i < count; i++) {
        to[i] += xdna_gemm_sum_of(from + i);
    }
}

// the same with a residual sum: to[i] = (base[i] + sum) + also[i], or sum + also[i] when base is null, as
// xdna_gemm_residual_eight
template <typename T>
void xdna_gemm_residual_row(float * to, const float * base, const T * from, const float * also, uint64_t count) {
    uint64_t i = 0;
#if defined(__x86_64__)
    if constexpr (std::is_same_v<T, uint16_t>) {
        if (XDNA_HAS_GEMM_AVX2) {
            for (; i + 16 <= count; i += 16) {
                xdna_gemm_residual_sixteen_bf16_avx2(to + i, base != nullptr ? base + i : nullptr, from + i, also + i);
            }
        }
    }
#endif
    for (; i + XDNA_BLOCK <= count; i += XDNA_BLOCK) {
        xdna_gemm_residual_eight(to + i, base != nullptr ? base + i : nullptr, from + i, also + i);
    }
    for (; i < count; i++) {
        const float sum = base != nullptr ? base[i] + xdna_gemm_sum_of(from + i) : xdna_gemm_sum_of(from + i);
        to[i]           = sum + also[i];
    }
}

// C as strips of the width of a tile (xdna_overlay::rows_c), [padded N / width][padded M][width]
// sums: pieces of groups of XDNA_STRIP_GROUP strips and of their rows for the threads, about 4 a thread, and every piece
// calls run(first row, end row, first strip, end strip). A row of a group is then a run of XDNA_STRIP_GROUP * width
// values of its row of a target (2 KB of floats with tiles of 64), not one of width: a run of 256 bytes in every row
// read C 0.51 ms for 512 x 9216, the group of 8, 0.40.
constexpr uint64_t XDNA_STRIP_GROUP = 8;

template <typename F>
void xdna_gemm_for_each_strip(const xdna_gemm_shape & shape,
                              uint64_t                width,
                              xdna_workers *          workers,
                              bool                    align_gdn_chunks,
                              F &&                    run) {
    const uint64_t strips     = (shape.n + width - 1) / width;
    const uint64_t groups     = (strips + XDNA_STRIP_GROUP - 1) / XDNA_STRIP_GROUP;
    const bool     shared     = uint64_t(shape.m) * shape.n >= XDNA_SHARED_VALUES;
    const uint64_t threads    = shared && workers != nullptr ? workers->get_threads() : 1;
    const uint64_t row_blocks = (shape.m + XDNA_GDN_CHUNK - 1) / XDNA_GDN_CHUNK;
    uint64_t       n_chunks   = std::max<uint64_t>(
        1, std::min<uint64_t>(std::max<uint64_t>(1, shape.m / 64), (4 * threads + groups - 1) / groups));
    if (align_gdn_chunks) {
        n_chunks = std::max<uint64_t>(1, std::min<uint64_t>(n_chunks, row_blocks));
    }
    xdna_gemm_for_each(workers, shared, uint32_t(groups * n_chunks), [&](uint32_t piece) {
        const uint64_t group = piece / n_chunks;
        const uint64_t chunk = piece % n_chunks;
        const uint64_t first_row =
            align_gdn_chunks ? (row_blocks * chunk / n_chunks) * XDNA_GDN_CHUNK : uint64_t(shape.m) * chunk / n_chunks;
        const uint64_t end_row =
            align_gdn_chunks ? std::min<uint64_t>(shape.m, (row_blocks * (chunk + 1) / n_chunks) * XDNA_GDN_CHUNK) :
                               uint64_t(shape.m) * (chunk + 1) / n_chunks;
        if (first_row < end_row) {
            run(first_row, end_row, group * XDNA_STRIP_GROUP, std::min(strips, (group + 1) * XDNA_STRIP_GROUP));
        }
#if defined(__x86_64__)
        // what went past the cache is in memory before anyone reads it
        _mm_sfence();
#endif
    });
}

// the most columns a strip can have for the short convolution of a target (xdna_gemm_conv_strips)
constexpr uint64_t XDNA_CONV_MAX_WIDTH = 64;

// the short convolution of a target (xdna_gemm_target::conv_weights) and its SiLU for the rows
// first_row to end_row of the strips first_strip to end_strip, strip after strip: with bfloat16 and vectors, the rows
// from the fourth on in one call (xdna_conv_rows_bf16: every value of C read by the 4 rows whose tap it is, the 3 after
// the first time from the cache, and converted in the registers); the first 3 rows, which take the old states, and
// every row without such vectors, as floats one by one; and the last 3 rows as they are into conv_tail
template <typename T>
void xdna_gemm_conv_strips(const xdna_gemm_shape &  shape,
                           const T *                buffer,
                           uint64_t                 width,
                           const xdna_gemm_target & target,
                           uint64_t                 first_row,
                           uint64_t                 end_row,
                           uint64_t                 first_strip,
                           uint64_t                 end_strip) {
    alignas(64) float rows[4][XDNA_CONV_MAX_WIDTH];
    if (target.gdn_prepack != nullptr && width == XDNA_CONV_MAX_WIDTH && target.first == 0 && first_strip % 2 == 0 &&
        first_row % XDNA_GDN_CHUNK == 0) {
        alignas(64) float head[XDNA_GDN_CHUNK][XDNA_GDN_DIM];
        for (uint64_t strip = first_strip; strip + 1 < end_strip; strip += 2) {
            const uint64_t channel = strip * width;
            if (channel + XDNA_GDN_DIM > target.count || channel + XDNA_GDN_DIM > shape.n) {
                break;
            }
            for (uint64_t half = 0; half < 2; half++) {
                const uint64_t output   = channel + half * width;
                const T *      strip_at = buffer + (strip + half) * shape.padded_m * width;
                for (uint64_t row = std::max<uint64_t>(first_row, uint64_t(shape.m) - 3); row < end_row; row++) {
                    float *   tail = target.conv_tail + (row + 3 - uint64_t(shape.m)) * target.conv_stride + output;
                    const T * from = strip_at + row * width;
                    for (uint64_t i = 0; i < width; i++) {
                        tail[i] = xdna_gemm_sum_of(from + i);
                    }
                }
            }
            for (uint64_t chunk_row = first_row; chunk_row < end_row; chunk_row += XDNA_GDN_CHUNK) {
                const uint64_t chunk_end = std::min<uint64_t>(end_row, chunk_row + XDNA_GDN_CHUNK);
                for (uint64_t half = 0; half < 2; half++) {
                    const uint64_t output      = channel + half * width;
                    const T *      strip_at    = buffer + (strip + half) * shape.padded_m * width;
                    uint64_t       vector_from = chunk_end;
                    if constexpr (std::is_same_v<T, uint16_t>) {
                        const uint64_t from = std::max<uint64_t>(chunk_row, 3);
                        if (from < chunk_end &&
                            xdna_conv_chunk_bf16(strip_at, width, from, chunk_end, target.conv_weights + output,
                                                 target.conv_stride, &head[from - chunk_row][half * width],
                                                 XDNA_GDN_DIM, uint32_t(width))) {
                            vector_from = from;
                        }
                    }
                    for (uint64_t row = chunk_row; row < vector_from; row++) {
                        const float * taps[4];
                        for (uint64_t k = 0; k < 4; k++) {
                            if (row + k < 3) {
                                taps[k] = target.conv_head + (row + k) * target.conv_stride + output;
                                continue;
                            }
                            const T * from = strip_at + (row + k - 3) * width;
                            for (uint64_t i = 0; i < width; i++) {
                                rows[k][i] = xdna_gemm_sum_of(from + i);
                            }
                            taps[k] = rows[k];
                        }
                        xdna_conv_token(taps, target.conv_weights + output, target.conv_stride,
                                        &head[row - chunk_row][half * width], uint32_t(width), true);
                    }
                }
                xdna_gdn_pack_conv_head_chunk(*target.gdn_prepack, uint32_t(channel / XDNA_GDN_DIM),
                                              uint32_t(chunk_row / XDNA_GDN_CHUNK), &head[0][0], chunk_end == shape.m);
            }
        }
        return;
    }
    for (uint64_t strip = first_strip; strip < end_strip; strip++) {
        const uint64_t column = strip * width;
        const uint64_t begin  = std::max<uint64_t>(column, target.first);
        const uint64_t end    = std::min<uint64_t>({ column + width, target.first + target.count, uint64_t(shape.n) });
        if (begin >= end) {
            continue;
        }
        const uint64_t count       = end - begin;
        const uint64_t output      = begin - target.first;                                        // of the target
        const T *      strip_at    = buffer + strip * shape.padded_m * width + (begin - column);  // its row 0
        uint64_t       vector_from = end_row;  // the rows from here to end_row went by vectors
        if constexpr (std::is_same_v<T, uint16_t>) {
            const uint64_t from = std::max<uint64_t>(first_row, 3);
            if (from < end_row &&
                xdna_conv_rows_bf16(strip_at, width, from, end_row, target.conv_weights + output, target.conv_stride,
                                    target.data + output, target.stride, uint32_t(count), true)) {
                vector_from = from;
            }
        }
        for (uint64_t row = first_row; row < vector_from; row++) {
            const float * taps[4];
            for (uint64_t k = 0; k < 4; k++) {
                // tap k of row t is the row t + k - 3: before the first row, a row of the old states
                if (row + k < 3) {
                    taps[k] = target.conv_head + (row + k) * target.conv_stride + output;
                    continue;
                }
                const T * from = strip_at + (row + k - 3) * width;
                for (uint64_t i = 0; i < count; i++) {
                    rows[k][i] = xdna_gemm_sum_of(from + i);
                }
                taps[k] = rows[k];
            }
            xdna_conv_token(taps, target.conv_weights + output, target.conv_stride,
                            target.data + row * target.stride + output, uint32_t(count), true);
        }
        // the last 3 rows as they are, for the copy of the new states into the cache
        for (uint64_t row = std::max<uint64_t>(first_row, uint64_t(shape.m) - 3); row < end_row; row++) {
            float *   tail = target.conv_tail + (row + 3 - uint64_t(shape.m)) * target.conv_stride + output;
            const T * from = strip_at + row * width;
            for (uint64_t i = 0; i < count; i++) {
                tail[i] = xdna_gemm_sum_of(from + i);
            }
        }
    }
}

// every row of every target from its strips of C, with the same arithmetic as xdna_gemm_unpack_c_impl, so the same floats: a strip
// is read in order, and every row of it goes to a run of its row of a target
template <typename T>
void xdna_gemm_unpack_strips(const xdna_overlay &     overlay,
                             const xdna_gemm_shape &  shape,
                             const T *                buffer,
                             const xdna_gemm_target * targets,
                             uint32_t                 in_targets,
                             xdna_workers *           workers,
                             bool                     add) {
    const uint64_t width   = overlay.tile_n;
    bool           align16 = false;
    for (uint32_t t = 0; !add && t < in_targets; t++) {
        align16 = align16 || targets[t].gdn_prepack != nullptr;
    }
    xdna_gemm_for_each_strip(
        shape, width, workers, align16,
        [&](uint64_t first_row, uint64_t end_row, uint64_t first_strip, uint64_t end_strip) {
            for (uint32_t t = 0; t < in_targets; t++) {
                const xdna_gemm_target & target = targets[t];
                if (target.conv_weights != nullptr && !add && width <= XDNA_CONV_MAX_WIDTH) {
                    xdna_gemm_conv_strips(shape, buffer, width, target, first_row, end_row, first_strip, end_strip);
                    continue;
                }
                for (uint64_t row = first_row; row < end_row; row++) {
                    for (uint64_t strip = first_strip; strip < end_strip; strip++) {
                        const uint64_t column = strip * width;
                        const uint64_t begin  = std::max<uint64_t>(column, target.first);
                        const uint64_t end =
                            std::min<uint64_t>({ column + width, target.first + target.count, uint64_t(shape.n) });
                        if (begin >= end) {
                            continue;
                        }
                        const T *      from = buffer + (strip * shape.padded_m + row) * width + (begin - column);
                        const uint64_t at   = row * target.stride + (begin - target.first);
                        if (target.also != nullptr) {
                            const float * base = !add                   ? nullptr :
                                                 target.base != nullptr ? target.base + at :
                                                                          target.data + at;
                            xdna_gemm_residual_row(target.data + at, base, from, target.also + at, end - begin);
                        } else if (add) {
                            xdna_gemm_add_row(target.data + at, from, end - begin);
                        } else {
                            xdna_gemm_write_row(target.data + at, from, end - begin);
                        }
                    }
                }
            }
        });
}

// T is the type of a sum of C as the overlay gives it back: float, uint16_t for bfloat16, or uint8_t for block
// floating point, where every 8 x 8 sums are 8 blocks of 9 bytes, one for the 8 rows of every column.
template <typename T>
void xdna_gemm_unpack_c_impl(const xdna_overlay &     overlay,
                             const xdna_gemm_shape &  shape,
                             const T *                buffer,
                             const xdna_gemm_target * targets,
                             uint32_t                 in_targets,
                             xdna_workers *           workers,
                             bool                     add) {
    if constexpr (!std::is_same_v<T, uint8_t>) {
        if (overlay.rows_c == 1) {
            xdna_gemm_unpack_strips(overlay, shape, buffer, targets, in_targets, workers, add);
            return;
        }
    }
    // [columns of cores][row blocks][turns][rows of cores][tile], the tile as the kernel keeps it:
    // [rows / 16][columns / 16][2 groups of rows][2 groups of columns][8 rows][8 columns]
    // (in block floating point, [8 columns][8 rows] in every 8 x 8)
    // What a column of cores gives in a row block is a stretch of the buffer of its own, and so are the values of
    // C it holds: with A by columns, the rows of a band; with A by rows, the columns of its part of B.
    // Split, the last row of cores gives its tiles in stretches of their own, [columns of cores][row blocks][turns]
    // [tile], after all the others, which then hold the tiles of the other rows of cores.
    const bool         by_columns  = overlay.layout == XDNA_GEMM_LAYOUT_COLUMNS;
    const uint32_t     streams_a   = xdna_gemm_streams_a(overlay);
    const uint32_t     streams_b   = xdna_gemm_streams_b(overlay);
    const uint32_t     blocks      = shape.padded_m / (overlay.tile_m * streams_a);
    const uint32_t     turns       = shape.padded_n / (overlay.tile_n * streams_b);
    const uint32_t     rows_joined = overlay.core_rows - (overlay.split == 2 ? 1 : 0);
    constexpr bool     k_blocks    = std::is_same_v<T, uint8_t>;
    const bool         steps3      = xdna_gemm_steps3_impl(overlay);
    constexpr uint64_t block_items =
        k_blocks ? XDNA_BLOCK * XDNA_BLOCK_BYTES : XDNA_BLOCK * XDNA_BLOCK;  // items of an 8 x 8
    const uint64_t tile_sums    = uint64_t(overlay.tile_m) * overlay.tile_n / (XDNA_BLOCK * XDNA_BLOCK) * block_items;
    const uint64_t direct_start = uint64_t(overlay.core_columns) * blocks * turns * rows_joined * tile_sums;
    // the part of a column of cores in a row block, in pieces of consecutive turns, each to outputs of its own
    const bool     shared       = uint64_t(shape.m) * shape.n >= XDNA_SHARED_VALUES;
    const uint32_t parts        = overlay.core_columns * blocks;
    const uint32_t n_pieces     = shared ? xdna_gemm_pieces(workers, parts, turns) : 1;
    const uint32_t per_piece    = (turns + n_pieces - 1) / n_pieces;
    auto           part_fn      = [&](uint32_t piece) {
        const uint32_t part        = piece / n_pieces;
        const uint32_t core_column = part / blocks;
        const uint32_t block       = part % blocks;
        const uint32_t first_turn  = (piece % n_pieces) * per_piece;
        const uint32_t end_turn    = std::min(turns, first_turn + per_piece);
        float          decoded[XDNA_BLOCK * XDNA_BLOCK];  // in block floating point, the 8 x 8 sums, 8 rows of 8
        for (uint32_t turn = first_turn; turn < end_turn; turn++) {
            for (uint32_t core_row = 0; core_row < overlay.core_rows; core_row++) {
                // the core of this row and this column holds one band of A and one tile column of B
                const uint32_t stream_a    = by_columns ? core_column : core_row;
                const uint32_t stream_b    = by_columns ? core_row : core_column;
                const uint64_t tile_row    = (uint64_t(block) * streams_a + stream_a) * overlay.tile_m;
                const uint64_t tile_column = (uint64_t(turn) * streams_b + stream_b) * overlay.tile_n;
                if (tile_row >= shape.m || tile_column >= shape.n) {
                    continue;  // the whole tile is outside C
                }
                const T *  at = core_row < rows_joined ?
                                                   buffer + ((uint64_t(part) * turns + turn) * rows_joined + core_row) * tile_sums :
                                                   buffer + direct_start + (uint64_t(part) * turns + turn) * tile_sums;
                const bool inside = tile_row + overlay.tile_m <= shape.m && tile_column + overlay.tile_n <= shape.n;
                xdna_gemm_for_each_block(
                    steps3, overlay.tile_m / XDNA_BLOCK, overlay.tile_n / XDNA_BLOCK,
                    [&](uint32_t row_group, uint32_t column_group) {
                        const uint64_t           row      = tile_row + uint64_t(row_group) * XDNA_BLOCK;
                        const uint64_t           column   = tile_column + uint64_t(column_group) * XDNA_BLOCK;
                        const xdna_gemm_target * target   = xdna_gemm_target_of(targets, in_targets, column);
                        float *                  to       = target != nullptr ?
                                                                               target->data + row * target->stride + (column - target->first) :
                                                                               nullptr;
                        // the 8 x 8 sums, from from, 8 rows of 8, each row to its place
                        auto                     write_fn = [&](const auto * from) {
                            if (inside && target != nullptr && target->also != nullptr &&
                                column + XDNA_BLOCK - target->first <= target->count) {
                                const uint64_t offset = uint64_t(to - target->data);
                                for (uint32_t line = 0; line < XDNA_BLOCK; line++) {
                                    const uint64_t idx = offset + uint64_t(line) * target->stride;
                                    const float *  base = !add ? nullptr :
                                                                                             target->base != nullptr ? target->base + idx :
                                                                                                                       target->data + idx;
                                    xdna_gemm_residual_eight(target->data + idx, base, from + line * XDNA_BLOCK,
                                                                                                target->also + idx);
                                }
                                return;
                            }
                            if (inside && target != nullptr && column + XDNA_BLOCK - target->first <= target->count &&
                                reinterpret_cast<uintptr_t>(to) % 16 == 0 && target->stride % 4 == 0) {
                                for (uint32_t line = 0; line < XDNA_BLOCK; line++) {
                                    if (add) {
                                        xdna_gemm_add_eight(to + uint64_t(line) * target->stride,
                                                                                               from + line * XDNA_BLOCK);
                                    } else {
                                        xdna_gemm_write_eight(to + uint64_t(line) * target->stride,
                                                                                                 from + line * XDNA_BLOCK);
                                    }
                                }
                                return;
                            }
                            // at an edge of C or of a target: value by value
                            for (uint32_t i = 0; i < XDNA_BLOCK && column + i < shape.n; i++) {
                                const xdna_gemm_target * here = xdna_gemm_target_of(targets, in_targets, column + i);
                                if (here == nullptr) {
                                    continue;
                                }
                                for (uint32_t line = 0; line < XDNA_BLOCK && row + line < shape.m; line++) {
                                    const uint64_t idx = (row + line) * here->stride + (column + i - here->first);
                                    float &        value = here->data[idx];
                                    if (here->also != nullptr) {
                                        float sum = xdna_gemm_sum_of(from + line * XDNA_BLOCK + i);
                                        if (add) {
                                            sum = (here->base != nullptr ? here->base[idx] : value) + sum;
                                        }
                                        value = sum + here->also[idx];
                                    } else if (add) {
                                        value += xdna_gemm_sum_of(from + line * XDNA_BLOCK + i);
                                    } else {
                                        value = xdna_gemm_sum_of(from + line * XDNA_BLOCK + i);
                                    }
                                }
                            }
                        };
                        if constexpr (k_blocks) {
                            // 8 blocks, one for the 8 rows of every column
                            for (uint32_t j = 0; j < XDNA_BLOCK; j++) {
                                float column_arr[XDNA_BLOCK];
                                xdna_bfp16_decode(at + j * XDNA_BLOCK_BYTES, column_arr);
                                for (uint32_t r = 0; r < XDNA_BLOCK; r++) {
                                    decoded[r * XDNA_BLOCK + j] = column_arr[r];
                                }
                            }
                            write_fn(static_cast<const float *>(decoded));
                        } else {
                            write_fn(at);
                        }
                        at += block_items;
                    });
            }
        }
    };
    xdna_gemm_for_each(workers, shared, parts * n_pieces, [&](uint32_t index) {
        part_fn(index);
#if defined(__x86_64__)
        // what went past the cache is in memory before anyone reads it
        _mm_sfence();
#endif
    });
}

// The C of two multiplications of the same shape, the gate and the up of a feed-forward layer, read together: their
// buffers have the same layout, so every 8 x 8 of one is at the same place in the other. silu(gate) * up of every
// value goes into the target (see xdna_gemm_unpack_swiglu).
// the same for C as strips (xdna_overlay::rows_c): every run of a row of the target from the same
// run of the gate and of the up, made floats for xdna_swiglu, which picks the vector or the scalar arithmetic of
// every value by its column, so the runs give the same floats as the whole row
template <typename T>
void xdna_gemm_unpack_swiglu_strips(const xdna_overlay &     overlay,
                                    const xdna_gemm_shape &  shape,
                                    const T *                in_gate,
                                    const T *                in_up,
                                    const xdna_gemm_target & target,
                                    xdna_workers *           workers,
                                    uint64_t                 row_first,
                                    uint64_t                 row_length) {
    const uint64_t width = overlay.tile_n;
    xdna_gemm_for_each_strip(
        shape, width, workers, false,
        [&](uint64_t first_row, uint64_t end_row, uint64_t first_strip, uint64_t end_strip) {
            constexpr uint32_t run = 256;
            float              gate[run];
            float              up[run];
            for (uint64_t row = first_row; row < end_row; row++) {
                for (uint64_t strip = first_strip; strip < end_strip; strip++) {
                    const uint64_t column = strip * width;
                    const uint64_t begin  = std::max<uint64_t>(column, target.first);
                    const uint64_t end =
                        std::min<uint64_t>({ column + width, target.first + target.count, uint64_t(shape.n) });
                    if (begin >= end || end - begin > run) {
                        continue;  // the second never: a strip is the width of a tile
                    }
                    const uint32_t count = uint32_t(end - begin);
                    const uint64_t at    = (strip * shape.padded_m + row) * width + (begin - column);
                    float *        to    = target.data + row * target.stride + (begin - target.first);
                    if constexpr (std::is_same_v<T, float>) {
                        xdna_swiglu(in_gate + at, in_up + at, to, count, row_first + begin, row_length);
                    } else {
                        for (uint32_t i = 0; i < count; i++) {
                            gate[i] = xdna_gemm_sum_of(in_gate + at + i);
                            up[i]   = xdna_gemm_sum_of(in_up + at + i);
                        }
                        xdna_swiglu(gate, up, to, count, row_first + begin, row_length);
                    }
                }
            }
        });
}

template <typename T>
void xdna_gemm_unpack_swiglu_impl(const xdna_overlay &     overlay,
                                  const xdna_gemm_shape &  shape,
                                  const T *                in_gate,
                                  const T *                in_up,
                                  const xdna_gemm_target & target,
                                  xdna_workers *           workers,
                                  uint64_t                 row_first,
                                  uint64_t                 row_length) {
    if (overlay.rows_c == 1) {
        xdna_gemm_unpack_swiglu_strips(overlay, shape, in_gate, in_up, target, workers, row_first, row_length);
        return;
    }
    // the layout of xdna_gemm_unpack_c_impl
    const bool         by_columns  = overlay.layout == XDNA_GEMM_LAYOUT_COLUMNS;
    const uint32_t     streams_a   = xdna_gemm_streams_a(overlay);
    const uint32_t     streams_b   = xdna_gemm_streams_b(overlay);
    const uint32_t     blocks      = shape.padded_m / (overlay.tile_m * streams_a);
    const uint32_t     turns       = shape.padded_n / (overlay.tile_n * streams_b);
    const uint32_t     rows_joined = overlay.core_rows - (overlay.split == 2 ? 1 : 0);
    const bool         steps3      = xdna_gemm_steps3_impl(overlay);
    constexpr uint64_t block_items = XDNA_BLOCK * XDNA_BLOCK;
    const uint64_t     tile_sums = uint64_t(overlay.tile_m) * overlay.tile_n / (XDNA_BLOCK * XDNA_BLOCK) * block_items;
    const uint64_t     direct_start = uint64_t(overlay.core_columns) * blocks * turns * rows_joined * tile_sums;
    const bool         shared       = uint64_t(shape.m) * shape.n >= XDNA_SHARED_VALUES;
    const uint32_t     parts        = overlay.core_columns * blocks;
    const uint32_t     n_pieces     = shared ? xdna_gemm_pieces(workers, parts, turns) : 1;
    const uint32_t     per_piece    = (turns + n_pieces - 1) / n_pieces;
    auto               part_fn      = [&](uint32_t piece) {
        const uint32_t part        = piece / n_pieces;
        const uint32_t core_column = part / blocks;
        const uint32_t block       = part % blocks;
        const uint32_t first_turn  = (piece % n_pieces) * per_piece;
        const uint32_t end_turn    = std::min(turns, first_turn + per_piece);
        float          gate[XDNA_BLOCK * XDNA_BLOCK];
        float          up[XDNA_BLOCK * XDNA_BLOCK];
        for (uint32_t turn = first_turn; turn < end_turn; turn++) {
            for (uint32_t core_row = 0; core_row < overlay.core_rows; core_row++) {
                const uint32_t stream_a    = by_columns ? core_column : core_row;
                const uint32_t stream_b    = by_columns ? core_row : core_column;
                const uint64_t tile_row    = (uint64_t(block) * streams_a + stream_a) * overlay.tile_m;
                const uint64_t tile_column = (uint64_t(turn) * streams_b + stream_b) * overlay.tile_n;
                if (tile_row >= shape.m || tile_column >= shape.n) {
                    continue;
                }
                const uint64_t offset  = core_row < rows_joined ?
                                                                ((uint64_t(part) * turns + turn) * rows_joined + core_row) * tile_sums :
                                                                direct_start + (uint64_t(part) * turns + turn) * tile_sums;
                const T *      at_gate = in_gate + offset;
                const T *      at_up   = in_up + offset;
                xdna_gemm_for_each_block(
                    steps3, overlay.tile_m / XDNA_BLOCK, overlay.tile_n / XDNA_BLOCK,
                    [&](uint32_t row_group, uint32_t column_group) {
                        const uint64_t row    = tile_row + uint64_t(row_group) * XDNA_BLOCK;
                        const uint64_t column = tile_column + uint64_t(column_group) * XDNA_BLOCK;
                        if constexpr (std::is_same_v<T, uint16_t>) {
                            // a whole 8 x 8 inside C and inside the target, where the CPU backend uses vectors: at once
                            if (row + XDNA_BLOCK <= shape.m && column + XDNA_BLOCK <= shape.n &&
                                column >= target.first && column + XDNA_BLOCK <= target.first + target.count &&
                                xdna_swiglu_block_fits(row_first + column, row_length)) {
                                xdna_swiglu_block(at_gate, at_up,
                                                                     target.data + row * target.stride + (column - target.first),
                                                                     target.stride);
                                at_gate += block_items;
                                at_up += block_items;
                                return;
                            }
                        }
                        if (row < shape.m && column < shape.n && column >= target.first &&
                            column - target.first < target.count) {
                            for (uint32_t i = 0; i < XDNA_BLOCK * XDNA_BLOCK; i++) {
                                gate[i] = xdna_gemm_sum_of(at_gate + i);
                                up[i]   = xdna_gemm_sum_of(at_up + i);
                            }
                            const uint32_t count = uint32_t(std::min<uint64_t>(
                                { uint64_t(XDNA_BLOCK), shape.n - column, target.first + target.count - column }));
                            for (uint32_t line = 0; line < XDNA_BLOCK && row + line < shape.m; line++) {
                                float * to = target.data + (row + line) * target.stride + (column - target.first);
                                xdna_swiglu(gate + line * XDNA_BLOCK, up + line * XDNA_BLOCK, to, count,
                                                               row_first + column, row_length);
                            }
                        }
                        at_gate += block_items;
                        at_up += block_items;
                    });
            }
        }
    };
    xdna_gemm_for_each(workers, shared, parts * n_pieces, part_fn);
}

// whether a piece of the rows of a SwiGLU is whole tiles of K for m rows (see xdna_gemm_pack_swiglu),
// and its shape as A
bool xdna_gemm_swiglu_piece_shape(const xdna_overlay &      overlay,
                                  uint32_t                  m,
                                  const xdna_swiglu_piece & piece,
                                  xdna_gemm_shape &         shape_a) {
    std::string ignored;
    return piece.count > 0 && piece.count % overlay.tile_k == 0 && piece.first % overlay.tile_k == 0 &&
           xdna_gemm_shape_fn(overlay, m, piece.count, 1, shape_a, ignored) && shape_a.padded_k == piece.count;
}

// the tiles of K of a piece inside the columns row_first to row_first + outputs, first_tile to
// end_tile; false when one of them is only partly inside
bool xdna_gemm_swiglu_tiles(const xdna_overlay &      overlay,
                            const xdna_swiglu_piece & piece,
                            uint64_t                  row_first,
                            uint64_t                  outputs,
                            uint32_t &                first_tile,
                            uint32_t &                end_tile) {
    const uint64_t tile_k = overlay.tile_k;
    first_tile            = 0;
    end_tile              = 0;
    for (uint64_t t = 0; t < piece.count / tile_k; t++) {
        const uint64_t begin   = piece.first + t * tile_k;
        const uint64_t end     = begin + tile_k;
        const bool     inside  = begin >= row_first && end <= row_first + outputs;
        const bool     outside = end <= row_first || begin >= row_first + outputs;
        if (!inside && !outside) {
            return false;
        }
        if (inside) {
            if (end_tile == first_tile) {
                first_tile = uint32_t(t);
            }
            end_tile = uint32_t(t + 1);
        }
    }
    return true;
}

// see xdna_gemm_pack_swiglu. Every tile of A of a piece inside the columns of this C is a task: its
// rows, from the strips of the gate and the up in runs of a strip made floats, into xdna_swiglu by rows of a tile of K
// (which picks the vector or the scalar arithmetic of every value by its column, as xdna_gemm_unpack_swiglu_strips relies on), and
// the tile of floats into xdna_gemm_pack_tile as xdna_gemm_pack_a calls it, rows past shape.m as zeros.
template <typename T>
bool xdna_gemm_pack_swiglu_impl(const xdna_overlay &      overlay,
                                const xdna_gemm_shape &   shape,
                                const T *                 in_gate,
                                const T *                 in_up,
                                uint64_t                  row_first,
                                uint64_t                  row_length,
                                const xdna_swiglu_piece * pieces,
                                uint32_t                  in_pieces,
                                xdna_rounding             rounding,
                                xdna_workers *            workers) {
    const uint64_t        width      = overlay.tile_n;
    const uint32_t        tile_m     = overlay.tile_m;
    const uint32_t        tile_k     = overlay.tile_k;
    const uint64_t        tile_bytes = uint64_t(tile_m) * tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const xdna_tile_order order      = xdna_gemm_steps3_impl(overlay) ? XDNA_TILE_ORDER_ROWS : XDNA_TILE_ORDER_PAIRS;

    struct xdna_task {
        uint8_t * at;      // where the tile goes
        uint64_t  column;  // its first column in this C
        uint64_t  row;     // its first row
    };

    std::vector<xdna_task> tasks;
    for (uint32_t p = 0; p < in_pieces; p++) {
        xdna_gemm_shape shape_a;
        uint32_t        first_tile;
        uint32_t        end_tile;
        if (pieces[p].buffer == nullptr || !xdna_gemm_swiglu_piece_shape(overlay, shape.m, pieces[p], shape_a) ||
            !xdna_gemm_swiglu_tiles(overlay, pieces[p], row_first, shape.n, first_tile, end_tile)) {
            return false;
        }
        const uint64_t band_bytes = uint64_t(shape_a.padded_k / tile_k) * tile_bytes;
        for (uint32_t band = 0; band < shape_a.padded_m / tile_m; band++) {
            for (uint32_t t = first_tile; t < end_tile; t++) {
                tasks.push_back({ pieces[p].buffer + band * band_bytes + t * tile_bytes,
                                  pieces[p].first + uint64_t(t) * tile_k - row_first, uint64_t(band) * tile_m });
            }
        }
    }
    std::atomic<bool> finite(true);
    xdna_gemm_for_each(
        workers, uint64_t(shape.m) * shape.n >= XDNA_SHARED_VALUES, uint32_t(tasks.size()), [&](uint32_t in_task) {
            const xdna_task &               task = tasks[in_task];
            thread_local std::vector<float> tile;
            thread_local std::vector<float> gate;
            thread_local std::vector<float> up;
            tile.resize(size_t(tile_m) * tile_k);
            gate.resize(tile_k);
            up.resize(tile_k);
            const uint32_t rows =
                task.row >= shape.m ? 0 : uint32_t(std::min<uint64_t>(tile_m, uint64_t(shape.m) - task.row));
            for (uint32_t r = 0; r < rows; r++) {
                const uint64_t row = task.row + r;
                for (uint32_t j = 0; j < tile_k;) {
                    // a run inside one strip
                    const uint64_t column = task.column + j;
                    const uint32_t run    = uint32_t(std::min<uint64_t>(width - column % width, tile_k - j));
                    const uint64_t at     = ((column / width) * shape.padded_m + row) * width + column % width;
#if defined(__x86_64__)
                    if constexpr (std::is_same_v<T, uint16_t>) {
                        if (XDNA_HAS_GEMM_AVX2) {
                            xdna_gemm_load_bf16_pair_run_avx2(in_gate + at, in_up + at, gate.data() + j, up.data() + j,
                                                              run);
                            j += run;
                            continue;
                        }
                    }
#endif
                    for (uint32_t i = 0; i < run; i++) {
                        gate[j + i] = xdna_gemm_sum_of(in_gate + at + i);
                        up[j + i]   = xdna_gemm_sum_of(in_up + at + i);
                    }
                    j += run;
                }
                xdna_swiglu(gate.data(), up.data(), tile.data() + size_t(r) * tile_k, tile_k, row_first + task.column,
                            row_length);
            }
            if (xdna_gemm_pack_tile(tile.data(), rows, tile_k, tile_k, 0, 0, tile_m, tile_k, task.at, rounding,
                                    order) == nullptr) {
                finite = false;
            }
        });
    return finite;
}

}  // namespace

bool xdna_gemm_unpack_swiglu(const xdna_overlay &     overlay,
                             const xdna_gemm_shape &  shape,
                             const void *             gate,
                             const void *             up,
                             const xdna_gemm_target & target,
                             xdna_workers *           workers,
                             uint64_t                 row_first,
                             uint64_t                 in_row_length) {
    const uint64_t row_length = in_row_length != 0 ? in_row_length : shape.n;
    if (overlay.output == XDNA_GEMM_OUTPUT_BF16) {
        xdna_gemm_unpack_swiglu_impl(overlay, shape, static_cast<const uint16_t *>(gate),
                                     static_cast<const uint16_t *>(up), target, workers, row_first, row_length);
        return true;
    }
    if (overlay.output == XDNA_GEMM_OUTPUT_F32) {
        xdna_gemm_unpack_swiglu_impl(overlay, shape, static_cast<const float *>(gate), static_cast<const float *>(up),
                                     target, workers, row_first, row_length);
        return true;
    }
    return false;
}

bool xdna_gemm_pack_swiglu(const xdna_overlay &      overlay,
                           const xdna_gemm_shape &   shape,
                           const void *              gate,
                           const void *              up,
                           uint64_t                  row_first,
                           uint64_t                  in_row_length,
                           const xdna_swiglu_piece * pieces,
                           uint32_t                  in_pieces,
                           xdna_rounding             rounding,
                           xdna_workers *            workers) {
    const uint64_t row_length = in_row_length != 0 ? in_row_length : shape.n;
    if (overlay.rows_c != 1) {
        return false;
    }
    if (overlay.output == XDNA_GEMM_OUTPUT_BF16) {
        return xdna_gemm_pack_swiglu_impl(overlay, shape, static_cast<const uint16_t *>(gate),
                                          static_cast<const uint16_t *>(up), row_first, row_length, pieces, in_pieces,
                                          rounding, workers);
    }
    if (overlay.output == XDNA_GEMM_OUTPUT_F32) {
        return xdna_gemm_pack_swiglu_impl(overlay, shape, static_cast<const float *>(gate),
                                          static_cast<const float *>(up), row_first, row_length, pieces, in_pieces,
                                          rounding, workers);
    }
    return false;
}

bool xdna_gemm_pack_gated_norm(const xdna_overlay &    overlay,
                               const xdna_gemm_shape & shape,
                               const float *           o,
                               uint64_t                stride_o,
                               const float *           z,
                               uint64_t                stride_z,
                               const float *           w,
                               uint32_t                in_head,
                               float                   eps,
                               uint64_t                first,
                               uint8_t *               buffer,
                               xdna_rounding           rounding,
                               xdna_workers *          workers,
                               bool                    sigmoid) {
    const uint32_t tile_m = overlay.tile_m;
    const uint32_t tile_k = overlay.tile_k;
    if (in_head == 0 || tile_k % in_head != 0 || first % tile_k != 0 || shape.k % tile_k != 0 ||
        shape.padded_k != shape.k) {
        return false;
    }
    const uint64_t        tile_bytes = uint64_t(tile_m) * tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const uint32_t        tiles      = shape.padded_k / tile_k;
    const uint64_t        band_bytes = uint64_t(tiles) * tile_bytes;
    const xdna_tile_order order      = xdna_gemm_steps3_impl(overlay) ? XDNA_TILE_ORDER_ROWS : XDNA_TILE_ORDER_PAIRS;
    std::atomic<bool>     finite(true);
    xdna_gemm_for_each(
        workers, uint64_t(shape.m) * shape.k >= XDNA_SHARED_VALUES, (shape.padded_m / tile_m) * tiles,
        [&](uint32_t task) {
            const uint32_t                  band = task / tiles;
            const uint32_t                  tile = task % tiles;
            thread_local std::vector<float> tile_arr;
            thread_local std::vector<float> normed;
            thread_local std::vector<float> scales;
            tile_arr.resize(size_t(tile_m) * tile_k);
            normed.resize(in_head);
            scales.resize(tile_m);
            const uint64_t row0 = uint64_t(band) * tile_m;
            const uint32_t rows = row0 >= shape.m ? 0 : uint32_t(std::min<uint64_t>(tile_m, uint64_t(shape.m) - row0));
            for (uint32_t head = 0; rows > 0 && head < tile_k / in_head; head++) {
                const uint64_t column = first + uint64_t(tile) * tile_k + uint64_t(head) * in_head;  // in a row
                xdna_rms_scales(o + row0 * stride_o + column, rows, in_head, stride_o, eps, scales.data());
                for (uint32_t r = 0; r < rows; r++) {
                    const float * x     = o + (row0 + r) * stride_o + column;
                    const float   scale = scales[r];
                    for (uint32_t i = 0; i < in_head; i++) {
                        normed[i] = x[i] * scale * w[i];
                    }
                    float * dst = tile_arr.data() + size_t(r) * tile_k + size_t(head) * in_head;
                    if (sigmoid) {
                        xdna_sigmoid_mul(z + (row0 + r) * stride_z + column, normed.data(), dst, in_head, 0, in_head);
                    } else {
                        xdna_swiglu(z + (row0 + r) * stride_z + column, normed.data(), dst, in_head, 0, in_head);
                    }
                }
            }
            if (xdna_gemm_pack_tile(tile_arr.data(), rows, tile_k, tile_k, 0, 0, tile_m, tile_k,
                                    buffer + band * band_bytes + uint64_t(tile) * tile_bytes, rounding,
                                    order) == nullptr) {
                finite = false;
            }
        });
    return finite;
}

bool xdna_gemm_swiglu_fits(const xdna_overlay &      overlay,
                           uint32_t                  m,
                           uint64_t                  row_first,
                           uint64_t                  outputs,
                           const xdna_swiglu_piece * pieces,
                           uint32_t                  in_pieces) {
    if (overlay.rows_c != 1 || (overlay.output != XDNA_GEMM_OUTPUT_BF16 && overlay.output != XDNA_GEMM_OUTPUT_F32)) {
        return false;
    }
    for (uint32_t p = 0; p < in_pieces; p++) {
        xdna_gemm_shape shape_a;
        uint32_t        first_tile;
        uint32_t        end_tile;
        if (!xdna_gemm_swiglu_piece_shape(overlay, m, pieces[p], shape_a) ||
            !xdna_gemm_swiglu_tiles(overlay, pieces[p], row_first, outputs, first_tile, end_tile)) {
            return false;
        }
    }
    return true;
}

void xdna_gemm_unpack_c(const xdna_overlay &     overlay,
                        const xdna_gemm_shape &  shape,
                        const void *             buffer,
                        const xdna_gemm_target * targets,
                        uint32_t                 in_targets,
                        xdna_workers *           workers,
                        bool                     add) {
    if (overlay.output == XDNA_GEMM_OUTPUT_BF16) {
        xdna_gemm_unpack_c_impl(overlay, shape, static_cast<const uint16_t *>(buffer), targets, in_targets, workers,
                                add);
    } else if (overlay.output == XDNA_GEMM_OUTPUT_BFP16) {
        xdna_gemm_unpack_c_impl(overlay, shape, static_cast<const uint8_t *>(buffer), targets, in_targets, workers,
                                add);
    } else {
        xdna_gemm_unpack_c_impl(overlay, shape, static_cast<const float *>(buffer), targets, in_targets, workers, add);
    }
}

void xdna_gemm_unpack_c(const xdna_overlay &    overlay,
                        const xdna_gemm_shape & shape,
                        const void *            buffer,
                        float *                 c,
                        xdna_workers *          workers) {
    xdna_gemm_target whole;
    whole.data   = c;
    whole.stride = shape.n;
    whole.first  = 0;
    whole.count  = shape.n;
    xdna_gemm_unpack_c(overlay, shape, buffer, &whole, 1, workers);
}

// the attention of a batch (see xdna_attn_rows in xdna-gemm.h)

void xdna_attn_split(const float * values, uint32_t count, float * high, float * low) {
    // all the blocks of the row at once with the fast encoder (the same bytes as xdna_bfp16_encode to the nearest)
    thread_local std::vector<uint8_t> blocks_arr;
    const uint32_t                    blocks = count / XDNA_BLOCK;
    blocks_arr.resize(size_t(blocks) * XDNA_BLOCK_BYTES);
    if (!xdna_bfp16_encode_nearest(values, XDNA_BLOCK, blocks, blocks_arr.data())) {
        // a value that is not finite: the row goes whole into the high part, and the encoder of the tile says so
        std::memcpy(high, values, size_t(count) * sizeof(float));
        std::memset(low, 0, size_t(count) * sizeof(float));
        return;
    }
    for (uint32_t b = 0; b < blocks; b++) {
        xdna_bfp16_decode(blocks_arr.data() + size_t(b) * XDNA_BLOCK_BYTES, high + size_t(b) * XDNA_BLOCK);
    }
    for (uint32_t i = 0; i < blocks * XDNA_BLOCK; i++) {
        low[i] = values[i] - high[i];
    }
}

bool xdna_gemm_pack_attn_q(const xdna_overlay &    overlay,
                           const xdna_gemm_shape & shape,
                           const xdna_attn_rows &  in_rows,
                           uint8_t *               buffer,
                           xdna_rounding           rounding,
                           xdna_workers *          workers) {
    const uint32_t tile_m = overlay.tile_m;
    const uint32_t tile_k = overlay.tile_k;
    if (in_rows.q == nullptr || in_rows.heads == 0 || uint64_t(in_rows.tokens) * in_rows.heads != shape.m ||
        in_rows.dim == 0 || shape.k != (in_rows.split ? 3 * in_rows.dim : in_rows.dim) ||
        (in_rows.split && in_rows.dim % XDNA_BLOCK != 0)) {
        return false;
    }
    // [bands of tile_m rows][tiles along K][tile], as xdna_gemm_pack_a writes A: every tile is a task, its rows gathered
    // from Q (times the scale) into a tile of floats and converted from there as xdna_gemm_pack_a converts them
    const uint32_t        bands      = shape.padded_m / tile_m;
    const uint32_t        tiles      = shape.padded_k / tile_k;
    const uint64_t        tile_bytes = uint64_t(tile_m) * tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const uint64_t        band_bytes = uint64_t(tiles) * tile_bytes;
    const xdna_tile_order order      = xdna_gemm_steps3_impl(overlay) ? XDNA_TILE_ORDER_ROWS : XDNA_TILE_ORDER_PAIRS;
    std::atomic<bool>     finite(true);
    xdna_gemm_for_each(workers, uint64_t(shape.m) * shape.k >= XDNA_SHARED_VALUES, bands * tiles, [&](uint32_t task) {
        const uint32_t                  band = task / tiles;
        const uint32_t                  tile = task % tiles;
        thread_local std::vector<float> tile_arr;
        thread_local std::vector<float> parts;
        tile_arr.resize(size_t(tile_m) * tile_k);
        parts.resize(size_t(3) * in_rows.dim);
        const uint64_t row0    = uint64_t(band) * tile_m;
        const uint64_t column0 = uint64_t(tile) * tile_k;
        const uint32_t rows    = row0 >= shape.m ? 0 : uint32_t(std::min<uint64_t>(tile_m, uint64_t(shape.m) - row0));
        const uint32_t columns =
            column0 >= shape.k ? 0 : uint32_t(std::min<uint64_t>(tile_k, uint64_t(shape.k) - column0));
        for (uint32_t r = 0; r < rows; r++) {
            const uint64_t row = row0 + r;
            const float *  from =
                in_rows.q + (row / in_rows.heads) * in_rows.token_stride + (row % in_rows.heads) * in_rows.head_stride;
            float * to = tile_arr.data() + size_t(r) * tile_k;
            if (!in_rows.split) {
                for (uint32_t c = 0; c < columns; c++) {
                    to[c] = from[column0 + c] * in_rows.scale;
                }
                continue;
            }
            // [high, high, low]: the scaled row, then its two parts
            float * scaled = parts.data();
            float * high   = parts.data() + in_rows.dim;
            float * low    = parts.data() + 2 * size_t(in_rows.dim);
            for (uint32_t d = 0; d < in_rows.dim; d++) {
                scaled[d] = from[d] * in_rows.scale;
            }
            xdna_attn_split(scaled, in_rows.dim, high, low);
            for (uint32_t c = 0; c < columns; c++) {
                const uint64_t column = column0 + c;
                const uint64_t part   = column / in_rows.dim;
                to[c]                 = (part == 2 ? low : high)[column % in_rows.dim];
            }
        }
        if (xdna_gemm_pack_tile(tile_arr.data(), rows, columns, tile_k, 0, 0, tile_m, tile_k,
                                buffer + band * band_bytes + uint64_t(tile) * tile_bytes, rounding, order) == nullptr) {
            finite = false;
        }
    });
    return finite;
}

bool xdna_gemm_pack_b_halves(const xdna_overlay &    overlay,
                             const xdna_gemm_shape & shape,
                             const uint16_t *        data,
                             uint64_t                stride_n,
                             uint64_t                stride_k,
                             uint32_t                valid_k,
                             uint8_t *               buffer,
                             xdna_rounding           rounding,
                             xdna_workers *          workers,
                             uint32_t                split_dim) {
    if (overlay.split != 1 || data == nullptr || valid_k > shape.k ||
        (split_dim != 0 &&
         (stride_k != 1 || split_dim % XDNA_BLOCK != 0 || shape.k != 3 * split_dim || valid_k != 3 * split_dim))) {
        return false;
    }
    // the layout of xdna_gemm_pack_b without a split: [streams of B][turns of the stream][tiles along K][tile], every
    // tile a task
    const uint32_t        tile_n       = overlay.tile_n;
    const uint32_t        tile_k       = overlay.tile_k;
    const uint32_t        streams      = xdna_gemm_streams_b(overlay);
    const uint32_t        turns        = shape.padded_n / (tile_n * streams);
    const uint32_t        tiles        = shape.padded_k / tile_k;
    const uint64_t        tile_bytes   = uint64_t(tile_n) * tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const uint64_t        column_bytes = uint64_t(tiles) * tile_bytes;
    const xdna_tile_order order        = xdna_gemm_steps3_impl(overlay) ? XDNA_TILE_ORDER_SETS : XDNA_TILE_ORDER_PAIRS;
    std::atomic<bool>     finite(true);
    xdna_gemm_for_each(
        workers, uint64_t(shape.n) * shape.k >= XDNA_SHARED_VALUES, streams * turns * tiles, [&](uint32_t task) {
            const uint32_t                  column = task / tiles;  // as the index of xdna_gemm_pack_b
            const uint32_t                  tile   = task % tiles;
            const uint32_t                  stream = column / turns;
            const uint32_t                  turn   = column % turns;
            thread_local std::vector<float> tile_arr;
            thread_local std::vector<float> line;
            tile_arr.resize(size_t(tile_n) * tile_k);
            line.resize(std::max(tile_n, tile_k));
            const uint64_t output0 = (uint64_t(turn) * streams + stream) * tile_n;
            const uint64_t input0  = uint64_t(tile) * tile_k;
            const uint32_t rows =
                output0 >= shape.n ? 0 : uint32_t(std::min<uint64_t>(tile_n, uint64_t(shape.n) - output0));
            const uint32_t columns =
                input0 >= valid_k ? 0 : uint32_t(std::min<uint64_t>(tile_k, uint64_t(valid_k) - input0));
            if (rows > 0 && columns > 0) {
                if (split_dim != 0) {
                    // an output a run of halves, in two parts: [high, low, high] of its keys (see xdna_attn_rows)
                    thread_local std::vector<float> parts;
                    parts.resize(size_t(3) * split_dim);
                    float * values = parts.data();
                    float * high   = parts.data() + split_dim;
                    float * low    = parts.data() + 2 * size_t(split_dim);
                    for (uint32_t r = 0; r < rows; r++) {
                        xdna_halves_to_floats(data + (output0 + r) * stride_n, values, split_dim);
                        xdna_attn_split(values, split_dim, high, low);
                        float * to = tile_arr.data() + size_t(r) * tile_k;
                        for (uint32_t c = 0; c < columns; c++) {
                            const uint64_t input = input0 + c;
                            to[c]                = (input / split_dim == 1 ? low : high)[input % split_dim];
                        }
                    }
                } else if (stride_k == 1) {
                    // an output a run of halves: K by keys
                    for (uint32_t r = 0; r < rows; r++) {
                        xdna_halves_to_floats(data + (output0 + r) * stride_n + input0,
                                              tile_arr.data() + size_t(r) * tile_k, columns);
                    }
                } else if (stride_n == 1) {
                    // an input a run of halves: V by keys, every key into a column of the tile
                    for (uint32_t c = 0; c < columns; c++) {
                        xdna_halves_to_floats(data + (input0 + c) * stride_k + output0, line.data(), rows);
                        for (uint32_t r = 0; r < rows; r++) {
                            tile_arr[size_t(r) * tile_k + c] = line[r];
                        }
                    }
                } else {
                    for (uint32_t r = 0; r < rows; r++) {
                        for (uint32_t c = 0; c < columns; c++) {
                            tile_arr[size_t(r) * tile_k + c] =
                                xdna_half_to_float(data[(output0 + r) * stride_n + (input0 + c) * stride_k]);
                        }
                    }
                }
            }
            if (xdna_gemm_pack_tile(tile_arr.data(), rows, columns, tile_k, 0, 0, tile_n, tile_k,
                                    buffer + uint64_t(column) * column_bytes + uint64_t(tile) * tile_bytes, rounding,
                                    order) == nullptr) {
                finite = false;
            }
        });
    return finite;
}

void xdna_attn_mask_kinds(const xdna_overlay & overlay,
                          const uint16_t *     mask,
                          uint64_t             mask_stride,
                          uint32_t             tokens,
                          uint32_t             keys,
                          uint8_t *            kinds,
                          xdna_workers *       workers) {
    const uint64_t width     = overlay.tile_n;
    const uint64_t strips    = (uint64_t(keys) + width - 1) / width;
    const uint16_t minus_inf = 0xfc00;  // minus infinity as a half of IEEE
    xdna_gemm_for_each(workers, uint64_t(tokens) * keys >= XDNA_SHARED_VALUES, tokens, [&](uint32_t token) {
        const uint16_t * row = mask + uint64_t(token) * mask_stride;
        for (uint64_t s = 0; s < strips; s++) {
            const uint64_t first        = s * width;
            const uint64_t count        = std::min<uint64_t>(width, uint64_t(keys) - first);
            bool           masked       = true;
            bool           is_open_flag = true;
            for (uint64_t j = 0; j < count; j++) {
                const uint16_t half = row[first + j];
                masked              = masked && half == minus_inf;
                is_open_flag        = is_open_flag && (half & 0x7fffu) == 0;
            }
            kinds[uint64_t(token) * strips + s] = masked       ? XDNA_ATTN_MASKED :
                                                  is_open_flag ? XDNA_ATTN_OPEN :
                                                                 XDNA_ATTN_MIXED;
        }
    });
}

bool xdna_gemm_pack_attn_p(const xdna_overlay &      overlay,
                           const xdna_gemm_shape &   shape,
                           const xdna_attn_scores &  scores,
                           const xdna_swiglu_piece * pieces,
                           uint32_t                  in_pieces,
                           float *                   sums,
                           xdna_rounding             rounding,
                           xdna_workers *            workers) {
    // without a mask every key is open, and the kinds are not read
    if (overlay.rows_c != 1 || overlay.output != XDNA_GEMM_OUTPUT_BF16 || scores.s == nullptr || scores.heads == 0 ||
        (scores.mask != nullptr) != (scores.kinds != nullptr)) {
        return false;
    }
    if (scores.sinks != nullptr) {
        for (uint32_t h = 0; h < scores.heads; h++) {
            if (std::isnan(scores.sinks[h]) || scores.sinks[h] == INFINITY) {
                return false;
            }
        }
    }
    const uint16_t *      cur_s      = static_cast<const uint16_t *>(scores.s);
    const uint64_t        width      = overlay.tile_n;
    const uint32_t        tile_m     = overlay.tile_m;
    const uint32_t        tile_k     = overlay.tile_k;
    const uint64_t        keys       = shape.n;
    const uint64_t        strips     = (keys + width - 1) / width;
    const uint64_t        tile_bytes = uint64_t(tile_m) * tile_k / XDNA_BLOCK * XDNA_BLOCK_BYTES;
    const xdna_tile_order order      = xdna_gemm_steps3_impl(overlay) ? XDNA_TILE_ORDER_ROWS : XDNA_TILE_ORDER_PAIRS;
    const bool            shared     = uint64_t(shape.m) * shape.n >= XDNA_SHARED_VALUES;
    if (scores.kinds != nullptr && scores.kinds_stride != strips) {
        return false;
    }
    // what the mask holds in the strip of a row, and the mask of its keys (none when they are all 0)
    auto kind_fn = [&](uint64_t in_row, uint64_t in_strip) {
        return scores.kinds == nullptr ? XDNA_ATTN_OPEN :
                                         scores.kinds[(in_row / scores.heads) * scores.kinds_stride + in_strip];
    };
    auto mask_of_fn = [&](uint64_t in_row, uint64_t in_key) -> const uint16_t * {
        return scores.mask + (in_row / scores.heads) * scores.mask_stride + in_key;
    };

    // the pieces as A: whole tiles of K for these rows, laid out as xdna_gemm_pack_a lays A out
    std::vector<uint64_t> band_bytes(in_pieces);
    uint32_t              bands = 0;
    for (uint32_t p = 0; p < in_pieces; p++) {
        xdna_gemm_shape shape_a;
        std::string     ignored;
        if (pieces[p].buffer == nullptr || pieces[p].count == 0 || pieces[p].count % tile_k != 0 ||
            pieces[p].first % tile_k != 0 ||
            !xdna_gemm_shape_fn(overlay, shape.m, pieces[p].count, 1, shape_a, ignored) ||
            shape_a.padded_k != pieces[p].count) {
            return false;
        }
        band_bytes[p] = uint64_t(shape_a.padded_k / tile_k) * tile_bytes;
        bands         = shape_a.padded_m / tile_m;
    }

    // Every band of rows is a task: the largest score of each of its rows, from all its strips (every strip of a band is
    // a stretch of the buffer of its own), and then its tiles of P, piece after piece in the order of the keys, with
    // that part of S still in the cache, and the sums of its rows in that order. The bands past the rows are zeros.
    std::atomic<bool> finite(true);
    xdna_gemm_for_each(workers, shared, bands, [&](uint32_t band) {
        thread_local std::vector<float> tile;
        thread_local std::vector<float> max_arr;
        thread_local std::vector<float> sum_arr;
        tile.resize(size_t(tile_m) * tile_k);
        max_arr.assign(tile_m, -INFINITY);
        sum_arr.assign(tile_m, 0.0f);
        const uint64_t row0 = uint64_t(band) * tile_m;
        const uint32_t rows = row0 >= shape.m ? 0 : uint32_t(std::min<uint64_t>(tile_m, uint64_t(shape.m) - row0));
        for (uint64_t s = 0; s < strips && rows > 0; s++) {
            const uint32_t count = uint32_t(std::min<uint64_t>(width, keys - s * width));
            for (uint32_t r = 0; r < rows; r++) {
                const uint64_t row  = row0 + r;
                const uint8_t  kind = kind_fn(row, s);
                if (kind == XDNA_ATTN_MASKED) {
                    continue;
                }
                const float max =
                    xdna_scores_max(cur_s + (s * shape.padded_m + row) * width,
                                    kind == XDNA_ATTN_MIXED ? mask_of_fn(row, s * width) : nullptr, count);
                max_arr[r] = max > max_arr[r] ? max : max_arr[r];
            }
        }
        for (uint32_t p = 0; p < in_pieces; p++) {
            for (uint32_t t = 0; t < pieces[p].count / tile_k; t++) {
                const uint64_t key0    = pieces[p].first + uint64_t(t) * tile_k;
                const uint32_t columns = key0 >= keys ? 0 : uint32_t(std::min<uint64_t>(tile_k, keys - key0));
                for (uint32_t r = 0; r < rows && columns > 0; r++) {
                    const uint64_t row = row0 + r;
                    const float    max = max_arr[r];
                    float *        to  = tile.data() + size_t(r) * tile_k;
                    if (max == -INFINITY) {
                        std::memset(to, 0, size_t(columns) * sizeof(float));
                        continue;
                    }
                    for (uint32_t j = 0; j < columns;) {
                        // a run inside one strip
                        const uint64_t key   = key0 + j;
                        const uint64_t strip = key / width;
                        const uint32_t run   = uint32_t(std::min<uint64_t>(width - key % width, columns - j));
                        const uint8_t  kind  = kind_fn(row, strip);
                        if (kind == XDNA_ATTN_MASKED) {
                            std::memset(to + j, 0, size_t(run) * sizeof(float));
                        } else {
                            sum_arr[r] += xdna_scores_exp(cur_s + (strip * shape.padded_m + row) * width + key % width,
                                                          kind == XDNA_ATTN_MIXED ? mask_of_fn(row, key) : nullptr, max,
                                                          to + j, run);
                        }
                        j += run;
                    }
                }
                if (xdna_gemm_pack_tile(tile.data(), columns > 0 ? rows : 0, columns, tile_k, 0, 0, tile_m, tile_k,
                                        pieces[p].buffer + band * band_bytes[p] + uint64_t(t) * tile_bytes, rounding,
                                        order) == nullptr) {
                    finite = false;
                }
            }
        }
        for (uint32_t r = 0; r < rows; r++) {
            float sum = sum_arr[r];
            if (scores.sinks != nullptr && max_arr[r] > -INFINITY) {
                sum += std::exp(scores.sinks[(row0 + r) % scores.heads] - max_arr[r]);
            }
            sums[row0 + r] = sum;
        }
    });
    return finite;
}
