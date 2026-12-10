#include "xdna-runner.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>

namespace {

const uint64_t XDNA_HEAP_BYTES         = 64ull << 20;  // the device memory of a process comes in pieces of 64 MiB
const uint64_t XDNA_COMMAND_BYTES      = 4096;
const uint32_t XDNA_OPS_PER_CYCLE      = 2048;         // hint for the driver: what the overlays of mlir-aie declare
const uint32_t XDNA_BUFFER_SLOTS       = 5;            // buffers the kernel of an mlir-aie overlay takes
const uint32_t XDNA_OPCODE_TRANSACTION = 3;            // of its register map: run an instruction stream
const uint32_t XDNA_TIMEOUT_MS         = 10000;

double xdna_runner_now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool xdna_runner_read_file(const std::string & path, std::vector<uint8_t> & bytes) {
    std::ifstream file(path, std::ios::binary);
    if (!file) {
        return false;
    }
    bytes.assign(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
    return !bytes.empty();
}

}  // namespace

xdna_runner::~xdna_runner() {
    close_dev();
}

bool xdna_runner::open_dev(const std::string & device_path,
                           const std::string & overlay_path,
                           const std::string & manifest_path,
                           std::string &       error,
                           const std::string & gemv_overlay_path,
                           const std::string & gemv_manifest_path,
                           const std::string & moe_overlay_path,
                           const std::string & moe_manifest_path) {
    close_dev();
    std::vector<uint8_t> pdi_arr;
    if (!xdna_runner_read_file(overlay_path, pdi_arr)) {
        error = "cannot read the overlay " + overlay_path;
        return false;
    }
    if (!overlay.load(manifest_path, error)) {
        return false;
    }
    std::vector<uint8_t> pdi_gemv_arr;
    std::vector<uint8_t> pdi_moe_arr;
    gemv_ready        = false;
    chain_ready       = false;
    moe_ready         = false;
    moe_unit_mask     = 0;
    const bool second = !gemv_overlay_path.empty();
    if (second) {
        if (!xdna_runner_read_file(gemv_overlay_path, pdi_gemv_arr)) {
            error = "cannot read the overlay " + gemv_overlay_path;
            return false;
        }
        // the overlay for generating tokens or the chained one, as its manifest says (a chained one of version 5 is
        // refused by load, which says so); both overlays share the context, which has to be as wide as the array either
        // was built for
        if (xdna_gemv_manifest_version(gemv_manifest_path) >= 5) {
            if (!chain_overlay.load(gemv_manifest_path, error)) {
                return false;
            }
            if (chain_overlay.columns != overlay.columns) {
                error = "the two overlays are for arrays of different widths";
                return false;
            }
            chain_ready = true;
        } else {
            if (!gemv_overlay.load(gemv_manifest_path, error)) {
                return false;
            }
            if (gemv_overlay.columns != overlay.columns) {
                error = "the two overlays are for arrays of different widths";
                return false;
            }
            gemv_ready = true;
        }
    }
    const bool third = !moe_overlay_path.empty();
    if (third) {
        if (!xdna_runner_read_file(moe_overlay_path, pdi_moe_arr)) {
            error = "cannot read the overlay " + moe_overlay_path;
            return false;
        }
        if (!moe_overlay.load(moe_manifest_path, error)) {
            return false;
        }
        if (moe_overlay.columns != overlay.columns) {
            error = "the mixture-of-experts overlay is for an array of a different width";
            return false;
        }
        moe_ready = true;
    }
    if (!device.open_dev(device_path, error)) {
        return false;
    }
    dev_open = true;
    xdna_info info;
    if (!device.query_info(info, error)) {
        close_dev();
        return false;
    }
    // The context has to be as wide as the array the overlay was built for: a narrower one hangs the NPU.
    if (overlay.columns != info.columns) {
        error = "the overlay is for an array of " + std::to_string(overlay.columns) + " columns and the NPU has " +
                std::to_string(info.columns);
        close_dev();
        return false;
    }

    // the device memory of the process, the overlay in it, the context and its configuration
    if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV_HEAP, XDNA_HEAP_BYTES, heap, error) ||
        !device.create_buffer(XDNA_BUFFER_TYPE_DEV, pdi_arr.size(), pdi, error)) {
        close_dev();
        return false;
    }
    std::memcpy(pdi.map, pdi_arr.data(), pdi_arr.size());
    if (!device.sync_buffer(pdi, 0, pdi.size, error)) {
        close_dev();
        return false;
    }
    if (second) {
        if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV, pdi_gemv_arr.size(), pdi_gemv, error)) {
            close_dev();
            return false;
        }
        std::memcpy(pdi_gemv.map, pdi_gemv_arr.data(), pdi_gemv_arr.size());
        if (!device.sync_buffer(pdi_gemv, 0, pdi_gemv.size, error)) {
            close_dev();
            return false;
        }
    }
    if (third) {
        if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV, pdi_moe_arr.size(), pdi_moe, error)) {
            close_dev();
            return false;
        }
        std::memcpy(pdi_moe.map, pdi_moe_arr.data(), pdi_moe_arr.size());
        if (!device.sync_buffer(pdi_moe, 0, pdi_moe.size, error)) {
            close_dev();
            return false;
        }
    }
    if (!device.create_context(overlay.columns * info.core.row_count, XDNA_OPS_PER_CYCLE, context, error) ||
        !device.configure_context(context, pdi, 0, error) ||
        !device.create_buffer(XDNA_BUFFER_TYPE_COMMAND, XDNA_COMMAND_BYTES, command, error)) {
        close_dev();
        return false;
    }
    if (second) {
        const uint32_t gemv_columns = chain_ready ? chain_overlay.columns : gemv_overlay.columns;
        if (!device.create_context(gemv_columns * info.core.row_count, XDNA_OPS_PER_CYCLE, gemv_context, error) ||
            !device.configure_context(gemv_context, pdi_gemv, 0, error) ||
            !device.create_buffer(XDNA_BUFFER_TYPE_COMMAND, XDNA_COMMAND_BYTES, gemv_command, error)) {
            close_dev();
            return false;
        }
    }
    if (third) {
        moe_unit_mask = 0x1;
        if (!device.create_context(moe_overlay.columns * info.core.row_count, XDNA_OPS_PER_CYCLE, moe_context, error) ||
            !device.configure_context(moe_context, pdi_moe, 0, error) ||
            !device.create_buffer(XDNA_BUFFER_TYPE_COMMAND, XDNA_COMMAND_BYTES, moe_command, error)) {
            close_dev();
            return false;
        }
    }
    for (xdna_buffer & async : command_async) {
        if (!device.create_buffer(XDNA_BUFFER_TYPE_COMMAND, XDNA_COMMAND_BYTES, async, error)) {
            close_dev();
            return false;
        }
    }
    return true;
}

void xdna_runner::close_dev() {
    if (!dev_open) {
        return;
    }
    // in the order the driver needs: the contexts, the buffers, the pieces of the heap and the heap
    device.destroy_context(moe_context);
    device.destroy_context(gemv_context);
    device.destroy_context(context);
    device.destroy_buffer(moe_command);
    device.destroy_buffer(gemv_command);
    for (uint32_t i = 0; i < XDNA_RUNNER_SLOTS_C; i++) {
        device.destroy_buffer(buffer_c[i]);
        device.destroy_buffer(command_async[i]);
        kept_c[i] = false;
    }
    for (uint32_t i = 0; i < XDNA_RUNNER_SLOTS_A; i++) {
        device.destroy_buffer(buffer_a_arr[i]);
        packed_a[i]   = xdna_packed_a();
        prepared_a[i] = xdna_packed_a();
    }
    device.destroy_buffer(buffer_y);
    device.destroy_buffer(buffer_x);
    device.destroy_buffer(command);
    for (auto & plan : gemm_plans) {
        device.destroy_buffer(plan.second.buffer);
    }
    gemm_plans.clear();
    for (auto & plan : gdn_plans) {
        device.destroy_buffer(plan.second.buffer);
    }
    gdn_plans.clear();
    device.destroy_buffer(gdn_a);
    device.destroy_buffer(gdn_b);
    device.destroy_buffer(gdn_c);
    for (auto & plan : gemv_plans) {
        device.destroy_buffer(plan.second.first);
    }
    gemv_plans.clear();
    device.destroy_buffer(buffer_io);
    device.destroy_buffer(buffer_io_chain);
    for (auto & plan : chain_plans) {
        device.destroy_buffer(plan.second.first);
    }
    chain_plans.clear();
    device.destroy_buffer(moe_io[0]);
    device.destroy_buffer(moe_io[1]);
    for (auto & plan : moe_dense_plans) {
        device.destroy_buffer(plan.second.first);
    }
    moe_dense_plans.clear();
    device.destroy_buffer(moe_insts);
    device.destroy_buffer(pdi_moe);
    device.destroy_buffer(pdi_gemv);
    device.destroy_buffer(pdi);
    device.destroy_buffer(heap);
    device.close_dev();
    dev_open      = false;
    broken        = false;
    last_units    = 0;
    switches      = 0;
    gemv_ready    = false;
    chain_ready   = false;
    moe_ready     = false;
    moe_unit_mask = 0;
    moe_kept      = false;
}

bool xdna_runner::submit_and_wait(const std::vector<uint32_t> & handles,
                                  xdna_wait_result &            waited,
                                  std::string &                 error) {
    bool submitted  = false;
    auto command_fn = [&]() {
        uint64_t seq = 0;
        note_unit(command);
        submitted = device.submit(context, command, handles, seq, error);
        if (submitted) {
            waited = device.wait(context, seq, XDNA_TIMEOUT_MS, error);
        }
    };
    // while the NPU works, the other threads of OpenMP sleep instead of spinning (see xdna_workers::while_parked)
    if (park) {
        workers.while_parked(command_fn);
    } else {
        command_fn();
    }
    return submitted;
}

bool xdna_runner::submit_gemv_and_wait(const std::vector<uint32_t> & handles,
                                       xdna_wait_result &            waited,
                                       std::string &                 error) {
    bool submitted  = false;
    auto command_fn = [&]() {
        uint64_t seq = 0;
        if (last_units != 0 && last_units != 0x2u) {
            switches++;
        }
        last_units = 0x2u;
        submitted  = device.submit(gemv_context, gemv_command, handles, seq, error);
        if (submitted) {
            waited = device.wait(gemv_context, seq, XDNA_TIMEOUT_MS, error);
        }
    };
    if (park) {
        workers.while_parked(command_fn);
    } else {
        command_fn();
    }
    return submitted;
}

void xdna_runner::note_unit(const xdna_buffer & in_command) {
    // word 1 of a command is the mask of the compute units it runs on, one per overlay
    const uint32_t mask = static_cast<const uint32_t *>(in_command.map)[1];
    if (last_units != 0 && mask != last_units) {
        switches++;
    }
    last_units = mask;
}

bool xdna_runner::ensure(xdna_buffer & buffer, xdna_buffer_type type, uint64_t bytes, std::string & error) {
    if (buffer.map != nullptr && buffer.size >= bytes) {
        return true;
    }
    device.destroy_buffer(buffer);
    if (!device.create_buffer(type, bytes, buffer, error)) {
        return false;
    }
    // The driver puts every page of a new buffer in when it is mapped, and the kernel zeroes them through the cache
    // of the processor, where the zeros stay as modified data. The NPU writes C to memory behind the cache, so the
    // flush that comes before reading C would write those zeros back over its results: measured with 512 x 1024 x
    // 16128, where 38 % of C came back as zeros. They leave the cache now, before the NPU writes anything.
    return !flush_new || device.sync_buffer(buffer, 0, buffer.size, error);
}

bool xdna_runner::flush_shared(const xdna_buffer & buffer, uint64_t bytes, bool after_host_write, std::string & error) {
    if (bytes == 0 || buffer.map == nullptr) {
        return true;
    }
    const uint64_t flushed = after_host_write ? std::min<uint64_t>(buffer.size, (bytes + 4095) / 4096 * 4096 + 4096) :
                                                std::min<uint64_t>(buffer.size, bytes);
    if (!user_flush) {
        return device.sync_buffer(buffer, 0, flushed, error);
    }
    const uint32_t threads = workers.get_threads();
    if (threads > 1 && flushed >= (512ull << 10)) {
        const uint64_t  pages = (flushed + 4095) / 4096;
        const uint32_t  tasks = uint32_t(std::min<uint64_t>(threads, pages));
        const uint8_t * base  = static_cast<const uint8_t *>(buffer.map);
        workers.for_each(tasks, [&](uint32_t task) {
            const uint64_t start_page = pages * task / tasks;
            const uint64_t end_page   = pages * (task + 1) / tasks;
            const uint64_t offset     = start_page * 4096;
            const uint64_t end        = std::min<uint64_t>(flushed, end_page * 4096);
            if (end > offset) {
                xdna_flush_cache(base + offset, 1, end - offset, end - offset);
            }
        });
        return true;
    }
    xdna_flush_cache(buffer.map, 1, flushed, flushed);
    return true;
}

bool xdna_runner::create_shared(uint64_t bytes, xdna_buffer & buffer, std::string & error) {
    if (!dev_open) {
        error = "the NPU is not open";
        return false;
    }
    buffer = xdna_buffer();
    return ensure(buffer, XDNA_BUFFER_TYPE_SHARE, bytes, error);
}

void xdna_runner::free_shared(xdna_buffer & buffer) {
    device.destroy_buffer(buffer);
}

bool xdna_runner::load_weights(const float *  weights,
                               uint32_t       outputs,
                               uint32_t       inputs,
                               xdna_rounding  rounding,
                               xdna_weights & loaded,
                               std::string &  error,
                               bool           reuse_buffer) {
    if (!dev_open) {
        error = "the NPU is not open";
        return false;
    }
    // the buffer of B does not depend on M: any M gives the padded K and N
    xdna_gemm_shape shape;
    if (!xdna_gemm_shape_fn(overlay, 1, inputs, outputs, shape, error)) {
        return false;
    }
    const uint64_t bytes = uint64_t(shape.padded_k) * shape.padded_n / XDNA_BFP16_VALUES * XDNA_BFP16_BYTES;
    if (reuse_buffer) {
        loaded.outputs = 0;
        if (!ensure(loaded.buffer, XDNA_BUFFER_TYPE_SHARE, bytes, error)) {
            return false;
        }
    } else if (!device.create_buffer(XDNA_BUFFER_TYPE_SHARE, bytes, loaded.buffer, error)) {
        return false;
    }
    if (!xdna_gemm_pack_b(overlay, shape, weights, static_cast<uint8_t *>(loaded.buffer.map), rounding, &workers)) {
        error = "the weights have a value that is not finite";
        if (!reuse_buffer) {
            device.destroy_buffer(loaded.buffer);
        }
        return false;
    }
    if (!flush_shared(loaded.buffer, bytes, true, error)) {
        if (!reuse_buffer) {
            device.destroy_buffer(loaded.buffer);
        }
        return false;
    }
    loaded.outputs        = outputs;
    loaded.inputs         = inputs;
    loaded.padded_outputs = shape.padded_n;
    loaded.padded_inputs  = shape.padded_k;
    loaded.format         = XDNA_PROMPT_FORMAT_BFP16;
    return true;
}

bool xdna_runner::load_weights_rows(const xdna_gemm_row_reader & read_row,
                                    uint32_t                     outputs,
                                    uint32_t                     inputs,
                                    xdna_rounding                rounding,
                                    xdna_weights &               loaded,
                                    std::string &                error,
                                    bool                         reuse_buffer) {
    if (!dev_open) {
        error = "the NPU is not open";
        return false;
    }
    xdna_gemm_shape shape;
    if (!xdna_gemm_shape_fn(overlay, 1, inputs, outputs, shape, error)) {
        return false;
    }
    const uint64_t bytes = uint64_t(shape.padded_k) * shape.padded_n / XDNA_BFP16_VALUES * XDNA_BFP16_BYTES;
    if (reuse_buffer) {
        loaded.outputs = 0;
        if (!ensure(loaded.buffer, XDNA_BUFFER_TYPE_SHARE, bytes, error)) {
            return false;
        }
    } else if (!device.create_buffer(XDNA_BUFFER_TYPE_SHARE, bytes, loaded.buffer, error)) {
        return false;
    }
    if (!xdna_gemm_pack_b_rows(overlay, shape, read_row, static_cast<uint8_t *>(loaded.buffer.map), rounding,
                               &workers)) {
        error = "the weights have a value that is not finite";
        if (!reuse_buffer) {
            device.destroy_buffer(loaded.buffer);
        }
        return false;
    }
    if (!flush_shared(loaded.buffer, bytes, true, error)) {
        if (!reuse_buffer) {
            device.destroy_buffer(loaded.buffer);
        }
        return false;
    }
    loaded.outputs        = outputs;
    loaded.inputs         = inputs;
    loaded.padded_outputs = shape.padded_n;
    loaded.padded_inputs  = shape.padded_k;
    loaded.format         = XDNA_PROMPT_FORMAT_BFP16;
    return true;
}

bool xdna_runner::load_weights_compressed(xdna_prompt_format               format,
                                          const xdna_gemm_row_ptr_reader & row_ptr,
                                          uint32_t                         outputs,
                                          uint32_t                         inputs,
                                          xdna_weights &                   loaded,
                                          std::string &                    error,
                                          bool                             reuse_buffer) {
    if (!dev_open) {
        error = "the NPU is not open";
        return false;
    }
    if (format == XDNA_PROMPT_FORMAT_BFP16 || overlay.comp_b != 1) {
        error = "this overlay does not decode compressed prompt weights";
        return false;
    }
    xdna_gemm_shape shape;
    if (!xdna_gemm_shape_fn(overlay, 1, inputs, outputs, shape, error, format)) {
        return false;
    }
    const uint64_t bytes = xdna_gemm_bytes_b(overlay, shape, format);
    if (reuse_buffer) {
        loaded.outputs = 0;
        if (!ensure(loaded.buffer, XDNA_BUFFER_TYPE_SHARE, bytes, error)) {
            return false;
        }
    } else if (!device.create_buffer(XDNA_BUFFER_TYPE_SHARE, bytes, loaded.buffer, error)) {
        return false;
    }
    const bool packed =
        format == XDNA_PROMPT_FORMAT_Q6_K ?
            xdna_gemm_pack_bq6_k(overlay, shape, row_ptr, static_cast<uint8_t *>(loaded.buffer.map), &workers) :
            xdna_gemm_pack_bq8_0(overlay, shape, row_ptr, static_cast<uint8_t *>(loaded.buffer.map), &workers);
    if (!packed) {
        error = "cannot pack compressed prompt weights for these dimensions";
        if (!reuse_buffer) {
            device.destroy_buffer(loaded.buffer);
        }
        return false;
    }
    if (!flush_shared(loaded.buffer, bytes, true, error)) {
        if (!reuse_buffer) {
            device.destroy_buffer(loaded.buffer);
        }
        return false;
    }
    loaded.outputs        = outputs;
    loaded.inputs         = inputs;
    loaded.padded_outputs = shape.padded_n;
    loaded.padded_inputs  = shape.padded_k;
    loaded.format         = format;
    return true;
}

const uint8_t * xdna_runner::raw_c(uint64_t & bytes) const {
    bytes = buffer_c[0].map != nullptr ? bytes_c : 0;
    return static_cast<const uint8_t *>(buffer_c[0].map);
}

void xdna_runner::free_weights(xdna_weights & loaded) {
    device.destroy_buffer(loaded.buffer);
    loaded = xdna_weights();
}

bool xdna_runner::multiply(const float *        a,
                           uint32_t             m,
                           const xdna_weights & weights,
                           xdna_rounding        rounding,
                           float *              c,
                           xdna_gemm_times &    times,
                           std::string &        error) {
    xdna_gemm_target whole;
    whole.data   = c;
    whole.stride = weights.outputs;
    whole.first  = 0;
    whole.count  = weights.outputs;
    return multiply(a, m, weights, rounding, &whole, 1, times, error);
}

bool xdna_runner::multiply(const float *            a,
                           uint32_t                 m,
                           const xdna_weights &     weights,
                           xdna_rounding            rounding,
                           const xdna_gemm_target * targets,
                           uint32_t                 in_targets,
                           xdna_gemm_times &        times,
                           std::string &            error) {
    times = xdna_gemm_times();
    return pack_rows(a, m, weights.inputs, weights.inputs, rounding, times, error) &&
           multiply_packed(weights, targets, in_targets, false, times, error);
}

bool xdna_runner::pack_rows(const float *         a,
                            uint32_t              m,
                            uint32_t              k,
                            size_t                stride,
                            xdna_rounding         rounding,
                            xdna_gemm_times &     times,
                            std::string &         error,
                            uint32_t              slot_a,
                            const xdna_row_norm * norm) {
    if (!dev_open) {
        error = "the NPU is not open";
        return false;
    }
    if (slot_a >= XDNA_RUNNER_SLOTS_A) {
        error = "invalid A buffer slot";
        return false;
    }
    xdna_buffer &   buffer_a = buffer_a_arr[slot_a];
    xdna_packed_a & packed   = packed_a[slot_a];
    // the layout of A depends on M and K only
    xdna_gemm_shape shape;
    if (!xdna_gemm_shape_fn(overlay, m, k, 1, shape, error)) {
        return false;
    }
    const uint64_t bytes = uint64_t(shape.padded_m) * shape.padded_k / XDNA_BFP16_VALUES * XDNA_BFP16_BYTES;
    if (!ensure(buffer_a, XDNA_BUFFER_TYPE_SHARE, bytes, error)) {
        return false;
    }
    const double start = xdna_runner_now_ms();
    packed.m           = 0;  // nothing usable in A until it is complete
    if (!xdna_gemm_pack_a(overlay, shape, a, static_cast<uint8_t *>(buffer_a.map), rounding, &workers, stride, norm)) {
        error = "A has a value that is not finite";
        return false;
    }
    // the NPU is not cache coherent: what the host wrote has to leave the cache before the NPU reads it
    if (!flush_shared(buffer_a, bytes, true, error)) {
        return false;
    }
    times.pack_ms += xdna_runner_now_ms() - start;
    packed.m        = m;
    packed.k        = k;
    packed.padded_m = shape.padded_m;
    packed.padded_k = shape.padded_k;
    packed.bytes    = bytes;
    return true;
}

bool xdna_runner::prepare(const xdna_weights &    weights,
                          uint32_t                slot_a,
                          uint32_t                slot_c,
                          xdna_buffer &           in_command,
                          xdna_gemm_shape &       shape,
                          uint64_t &              in_bytes_c,
                          std::vector<uint32_t> & handles,
                          xdna_gemm_times &       times,
                          std::string &           error) {
    if (slot_a >= XDNA_RUNNER_SLOTS_A || slot_c >= XDNA_RUNNER_SLOTS_C) {
        error = "invalid A or C buffer slot";
        return false;
    }
    xdna_buffer &         buffer_a     = buffer_a_arr[slot_a];
    const xdna_packed_a & packed       = packed_a[slot_a];
    xdna_buffer &         cur_buffer_c = buffer_c[slot_c];
    kept_c[slot_c]                     = false;
    if (!dev_open) {
        error = "the NPU is not open";
        return false;
    }
    if (broken) {
        error = "a command did not end before: nothing else is sent to the NPU";
        return false;
    }
    if (weights.buffer.map == nullptr) {
        error = "the weights are not loaded";
        return false;
    }
    if (packed.m == 0 || weights.inputs != packed.k) {
        error = "the rows in A were not converted for these weights";
        return false;
    }

    if (!xdna_gemm_shape_fn(overlay, packed.m, weights.inputs, weights.outputs, shape, error, weights.format)) {
        return false;
    }
    if (shape.padded_k != weights.padded_inputs || shape.padded_n != weights.padded_outputs ||
        shape.padded_m != packed.padded_m || shape.padded_k != packed.padded_k) {
        error = "the weights were loaded for another overlay";
        return false;
    }

    // the instruction stream of this size, written the first time it is needed (a model repeats a few sizes)
    const double start = xdna_runner_now_ms();
    const auto   key   = std::make_tuple(shape.padded_m, shape.padded_k, shape.padded_n, uint8_t(weights.format));
    auto         found = gemm_plans.find(key);
    if (found == gemm_plans.end()) {
        xdna_gemm_plan plan;
        if (!xdna_gemm_plan_fn(overlay, shape.padded_m, shape.padded_k, shape.padded_n, plan, error, weights.format)) {
            return false;
        }
        if (plan.bytes_a > packed.bytes) {
            error = "the plan reads more of A than was converted";
            return false;
        }
        xdna_gemm_cached cached;
        const uint64_t   bytes = plan.instructions_arr.size() * sizeof(uint32_t);
        if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV, bytes, cached.buffer, error)) {
            return false;
        }
        std::memcpy(cached.buffer.map, plan.instructions_arr.data(), bytes);
        if (!device.sync_buffer(cached.buffer, 0, bytes, error)) {
            device.destroy_buffer(cached.buffer);
            return false;
        }
        cached.words   = uint32_t(plan.instructions_arr.size());
        cached.bytes_c = plan.bytes_c;
        found          = gemm_plans.emplace(key, cached).first;
    }
    const xdna_gemm_cached & plan = found->second;
    if (!ensure(cur_buffer_c, XDNA_BUFFER_TYPE_SHARE, plan.bytes_c, error)) {
        return false;
    }
    times.plan_ms += xdna_runner_now_ms() - start;
    in_bytes_c = plan.bytes_c;
    bytes_c    = plan.bytes_c;
    if (fill_c) {
        std::memset(cur_buffer_c.map, 0xff, plan.bytes_c);
        if (flush_fill_c && !device.sync_buffer(cur_buffer_c, 0, plan.bytes_c, error)) {
            return false;
        }
    }

    // the command: its header, the mask of compute units and the register map of the kernel of an mlir-aie overlay:
    // opcode (64 bits), address of the instructions (64 bits), their number of words (32 bits) and the address of
    // every buffer (64 bits each)
    uint32_t *     words = static_cast<uint32_t *>(in_command.map);
    const uint32_t count = 1 + 5 + 2 * XDNA_BUFFER_SLOTS;
    std::memset(words, 0, XDNA_COMMAND_BYTES);
    words[0]                       = xdna_command_header(XDNA_COMMAND_START_CU, count);
    words[1]                       = 0x1;
    words[2]                       = XDNA_OPCODE_TRANSACTION;
    words[4]                       = uint32_t(plan.buffer.dev_addr & 0xffffffffu);
    words[5]                       = uint32_t(plan.buffer.dev_addr >> 32);
    words[6]                       = plan.words;
    const xdna_buffer * buffers[3] = { &buffer_a, &weights.buffer, &cur_buffer_c };
    for (uint32_t i = 0; i < 3; i++) {
        words[7 + 2 * i] = uint32_t(buffers[i]->dev_addr & 0xffffffffu);
        words[8 + 2 * i] = uint32_t(buffers[i]->dev_addr >> 32);
    }
    handles = { plan.buffer.handle, buffer_a.handle, weights.buffer.handle, cur_buffer_c.handle };
    return true;
}

bool xdna_runner::completed(const xdna_buffer & in_command, xdna_wait_result waited, std::string & error) {
    const uint32_t state = xdna_command_state(static_cast<const uint32_t *>(in_command.map)[0]);
    if (waited != XDNA_WAIT_RESULT_DONE || state != XDNA_STATE_COMPLETED) {
        broken = true;
        error  = std::string("the command did not complete (") +
                (waited == XDNA_WAIT_RESULT_TIMEOUT ? "no answer" :
                 waited == XDNA_WAIT_RESULT_FAILED  ? "the wait failed: " + error :
                                                      xdna_state_name(state)) +
                ")";
        return false;
    }
    return true;
}

bool xdna_runner::read_c(uint32_t                 slot_c,
                         const xdna_gemm_shape &  shape,
                         uint64_t                 in_bytes_c,
                         const xdna_gemm_target * targets,
                         uint32_t                 in_targets,
                         bool                     add,
                         bool                     unpack,
                         xdna_gemm_times &        times,
                         std::string &            error) {
    xdna_buffer & cur_buffer_c = buffer_c[slot_c];
    const double  start        = xdna_runner_now_ms();
    // what the NPU wrote may not be what the cache of the host holds
    if (!flush_shared(cur_buffer_c, in_bytes_c, false, error)) {
        return false;
    }
    times.flush_ms += xdna_runner_now_ms() - start;
    if (!unpack) {
        shape_c[slot_c] = shape;
        kept_c[slot_c]  = true;
        times.unpack_ms += xdna_runner_now_ms() - start;
        return true;
    }
    xdna_gemm_unpack_c(overlay, shape, cur_buffer_c.map, targets, in_targets, &workers, add);
    times.unpack_ms += xdna_runner_now_ms() - start;
    return true;
}

bool xdna_runner::multiply_packed(const xdna_weights &     weights,
                                  const xdna_gemm_target * targets,
                                  uint32_t                 in_targets,
                                  bool                     add,
                                  xdna_gemm_times &        times,
                                  std::string &            error,
                                  uint32_t                 slot_c,
                                  bool                     unpack,
                                  uint32_t                 slot_a) {
    xdna_gemm_shape       shape;
    uint64_t              bytes_now = 0;
    std::vector<uint32_t> handles;
    if (!prepare(weights, slot_a, slot_c, command, shape, bytes_now, handles, times, error)) {
        return false;
    }
    const double     start  = xdna_runner_now_ms();
    xdna_wait_result waited = XDNA_WAIT_RESULT_FAILED;
    if (!submit_and_wait(handles, waited, error)) {
        return false;
    }
    times.npu_ms += xdna_runner_now_ms() - start;
    return completed(command, waited, error) &&
           read_c(slot_c, shape, bytes_now, targets, in_targets, add, unpack, times, error);
}

bool xdna_runner::submit_packed(const xdna_weights & weights,
                                uint32_t             slot_a,
                                uint32_t             slot_c,
                                xdna_pending &       pending,
                                xdna_gemm_times &    times,
                                std::string &        error) {
    pending = xdna_pending();
    xdna_gemm_shape       shape;
    uint64_t              bytes_now = 0;
    std::vector<uint32_t> handles;
    if (slot_c >= XDNA_RUNNER_SLOTS_C) {
        error = "invalid C buffer slot";
        return false;
    }
    if (!prepare(weights, slot_a, slot_c, command_async[slot_c], shape, bytes_now, handles, times, error)) {
        return false;
    }
    uint64_t seq = 0;
    note_unit(command_async[slot_c]);
    if (!device.submit(context, command_async[slot_c], handles, seq, error)) {
        return false;
    }
    pending.valid   = true;
    pending.seq     = seq;
    pending.slot_c  = slot_c;
    pending.bytes_c = bytes_now;
    pending.shape   = shape;
    return true;
}

bool xdna_runner::finish_packed(xdna_pending &           pending,
                                const xdna_gemm_target * targets,
                                uint32_t                 in_targets,
                                bool                     add,
                                xdna_gemm_times &        times,
                                std::string &            error,
                                bool                     unpack) {
    if (!pending.valid) {
        error = "no multiplication was sent";
        return false;
    }
    pending.valid            = false;
    const double     start   = xdna_runner_now_ms();
    xdna_wait_result waited  = XDNA_WAIT_RESULT_FAILED;
    auto             wait_fn = [&]() {
        waited = device.wait(context, pending.seq, XDNA_TIMEOUT_MS, error);
    };
    // while the NPU works, the other threads of OpenMP sleep instead of spinning (see xdna_workers::while_parked)
    if (park) {
        workers.while_parked(wait_fn);
    } else {
        wait_fn();
    }
    times.npu_ms += xdna_runner_now_ms() - start;
    return completed(command_async[pending.slot_c], waited, error) &&
           read_c(pending.slot_c, pending.shape, pending.bytes_c, targets, in_targets, add, unpack, times, error);
}

bool xdna_runner::unpack_swiglu(uint32_t                 in_gate,
                                uint32_t                 in_up,
                                const xdna_gemm_target & target,
                                xdna_gemm_times &        times,
                                std::string &            error,
                                uint64_t                 row_first,
                                uint64_t                 row_length) {
    if (in_gate >= XDNA_RUNNER_SLOTS_C || in_up >= XDNA_RUNNER_SLOTS_C || in_gate == in_up || !kept_c[in_gate] ||
        !kept_c[in_up]) {
        error = "the buffers of C of the gate and the up do not hold two kept results";
        return false;
    }
    const xdna_gemm_shape & gate = shape_c[in_gate];
    const xdna_gemm_shape & up   = shape_c[in_up];
    if (gate.m != up.m || gate.k != up.k || gate.n != up.n || gate.padded_m != up.padded_m ||
        gate.padded_k != up.padded_k || gate.padded_n != up.padded_n) {
        error = "the gate and the up of a SwiGLU have different shapes";
        return false;
    }
    const double start = xdna_runner_now_ms();
    if (!xdna_gemm_unpack_swiglu(overlay, gate, buffer_c[in_gate].map, buffer_c[in_up].map, target, &workers, row_first,
                                 row_length)) {
        error = "the overlay gives C in a format that SwiGLU does not read";
        return false;
    }
    kept_c[in_gate] = kept_c[in_up] = false;
    times.unpack_ms += xdna_runner_now_ms() - start;
    return true;
}

bool xdna_runner::prepare_rows_a(uint32_t slot_a, uint32_t m, uint32_t k, std::string & error) {
    if (!dev_open) {
        error = "the NPU is not open";
        return false;
    }
    if (slot_a >= XDNA_RUNNER_SLOTS_A) {
        error = "invalid A buffer slot";
        return false;
    }
    xdna_gemm_shape shape;
    if (!xdna_gemm_shape_fn(overlay, m, k, 1, shape, error)) {
        return false;
    }
    const uint64_t bytes = uint64_t(shape.padded_m) * shape.padded_k / XDNA_BFP16_VALUES * XDNA_BFP16_BYTES;
    packed_a[slot_a]     = xdna_packed_a();  // nothing usable in A until it is complete
    if (!ensure(buffer_a_arr[slot_a], XDNA_BUFFER_TYPE_SHARE, bytes, error)) {
        return false;
    }
    prepared_a[slot_a].m        = m;
    prepared_a[slot_a].k        = k;
    prepared_a[slot_a].padded_m = shape.padded_m;
    prepared_a[slot_a].padded_k = shape.padded_k;
    prepared_a[slot_a].bytes    = bytes;
    return true;
}

bool xdna_runner::ready_rows_a(uint32_t slot_a, xdna_gemm_times & times, std::string & error) {
    if (slot_a >= XDNA_RUNNER_SLOTS_A || prepared_a[slot_a].m == 0) {
        error = "the buffer of A was not made ready for rows converted ahead";
        return false;
    }
    // the NPU is not cache coherent: what the host wrote has to leave the cache before the NPU reads it
    const double start = xdna_runner_now_ms();
    if (!flush_shared(buffer_a_arr[slot_a], prepared_a[slot_a].bytes, true, error)) {
        return false;
    }
    times.flush_ms += xdna_runner_now_ms() - start;
    packed_a[slot_a]   = prepared_a[slot_a];
    prepared_a[slot_a] = xdna_packed_a();
    return true;
}

uint8_t * xdna_runner::prepared_buffer_a(uint32_t slot_a, uint32_t & padded_m) {
    if (slot_a >= XDNA_RUNNER_SLOTS_A || prepared_a[slot_a].m == 0) {
        padded_m = 0;
        return nullptr;
    }
    padded_m = prepared_a[slot_a].padded_m;
    return static_cast<uint8_t *>(buffer_a_arr[slot_a].map);
}

bool xdna_runner::mark_flushed_rows_a(uint32_t slot_a, xdna_gemm_times & times, std::string & error) {
    if (slot_a >= XDNA_RUNNER_SLOTS_A || prepared_a[slot_a].m == 0) {
        error = "the buffer of A was not made ready for rows converted ahead";
        return false;
    }
    if (!user_flush) {
        return ready_rows_a(slot_a, times, error);
    }
    const double   start   = xdna_runner_now_ms();
    const uint64_t bytes   = prepared_a[slot_a].bytes;
    const uint64_t flushed = std::min<uint64_t>(buffer_a_arr[slot_a].size, (bytes + 4095) / 4096 * 4096 + 4096);
    if (flushed > bytes) {
        xdna_flush_cache(static_cast<const uint8_t *>(buffer_a_arr[slot_a].map) + bytes, 1, flushed - bytes,
                         flushed - bytes);
    }
    times.flush_ms += xdna_runner_now_ms() - start;
    packed_a[slot_a]   = prepared_a[slot_a];
    prepared_a[slot_a] = xdna_packed_a();
    return true;
}

bool xdna_runner::pack_gated_norm_rows(uint32_t          slot_a,
                                       uint32_t          m,
                                       uint32_t          k,
                                       uint64_t          first,
                                       const float *     o,
                                       uint64_t          stride_o,
                                       const float *     z,
                                       uint64_t          stride_z,
                                       const float *     w,
                                       uint32_t          head,
                                       float             eps,
                                       xdna_rounding     rounding,
                                       xdna_gemm_times & times,
                                       std::string &     error,
                                       bool              sigmoid) {
    if (!prepare_rows_a(slot_a, m, k, error)) {
        return false;
    }
    xdna_gemm_shape shape;
    if (!xdna_gemm_shape_fn(overlay, m, k, 1, shape, error)) {
        return false;
    }
    const double start = xdna_runner_now_ms();
    if (!xdna_gemm_pack_gated_norm(overlay, shape, o, stride_o, z, stride_z, w, head, eps, first,
                                   static_cast<uint8_t *>(buffer_a_arr[slot_a].map), rounding, &workers, sigmoid)) {
        error = "the gated norm does not go into those rows, or has a value that is not finite";
        return false;
    }
    times.pack_ms += xdna_runner_now_ms() - start;
    return ready_rows_a(slot_a, times, error);
}

bool xdna_runner::swiglu_rows_fit(uint32_t         m,
                                  uint64_t         row_first,
                                  uint64_t         outputs,
                                  const uint64_t * firsts,
                                  const uint32_t * counts,
                                  uint32_t         in_pieces) const {
    xdna_swiglu_piece pieces[XDNA_RUNNER_SLOTS_A];
    if (in_pieces == 0 || in_pieces > XDNA_RUNNER_SLOTS_A) {
        return false;
    }
    for (uint32_t i = 0; i < in_pieces; i++) {
        pieces[i].first = firsts[i];
        pieces[i].count = counts[i];
    }
    return xdna_gemm_swiglu_fits(overlay, m, row_first, outputs, pieces, in_pieces);
}

bool xdna_runner::unpack_swiglu_rows(uint32_t          in_gate,
                                     uint32_t          in_up,
                                     const uint32_t *  slots_a,
                                     const uint64_t *  firsts,
                                     uint32_t          in_pieces,
                                     xdna_rounding     rounding,
                                     xdna_gemm_times & times,
                                     std::string &     error,
                                     uint64_t          row_first,
                                     uint64_t          row_length) {
    if (in_gate >= XDNA_RUNNER_SLOTS_C || in_up >= XDNA_RUNNER_SLOTS_C || in_gate == in_up || !kept_c[in_gate] ||
        !kept_c[in_up]) {
        error = "the buffers of C of the gate and the up do not hold two kept results";
        return false;
    }
    const xdna_gemm_shape & gate = shape_c[in_gate];
    const xdna_gemm_shape & up   = shape_c[in_up];
    if (gate.m != up.m || gate.k != up.k || gate.n != up.n || gate.padded_m != up.padded_m ||
        gate.padded_k != up.padded_k || gate.padded_n != up.padded_n) {
        error = "the gate and the up of a SwiGLU have different shapes";
        return false;
    }
    if (in_pieces == 0 || in_pieces > XDNA_RUNNER_SLOTS_A) {
        error = "invalid SwiGLU piece count";
        return false;
    }
    xdna_swiglu_piece pieces[XDNA_RUNNER_SLOTS_A];
    for (uint32_t i = 0; i < in_pieces; i++) {
        const uint32_t slot = slots_a[i];
        if (slot >= XDNA_RUNNER_SLOTS_A || prepared_a[slot].m != gate.m) {
            error = "a buffer of A was not made ready for the rows of the SwiGLU";
            return false;
        }
        pieces[i].first  = firsts[i];
        pieces[i].count  = prepared_a[slot].k;
        pieces[i].buffer = static_cast<uint8_t *>(buffer_a_arr[slot].map);
    }
    const double start = xdna_runner_now_ms();
    if (!xdna_gemm_pack_swiglu(overlay, gate, buffer_c[in_gate].map, buffer_c[in_up].map, row_first, row_length, pieces,
                               in_pieces, rounding, &workers)) {
        error = "the SwiGLU does not go into those rows, or has a value that is not finite";
        return false;
    }
    kept_c[in_gate] = kept_c[in_up] = false;
    times.unpack_ms += xdna_runner_now_ms() - start;
    return true;
}

bool xdna_runner::pack_attn_q(uint32_t               slot_a,
                              const xdna_attn_rows & in_rows,
                              uint32_t               dim,
                              xdna_rounding          rounding,
                              xdna_gemm_times &      times,
                              std::string &          error) {
    const uint64_t rows = uint64_t(in_rows.tokens) * in_rows.heads;
    if (rows == 0 || rows > 0xffffffffu) {
        error = "the rows of the queries of a group do not fit in a multiplication";
        return false;
    }
    if (!prepare_rows_a(slot_a, uint32_t(rows), dim, error)) {
        return false;
    }
    xdna_gemm_shape shape;
    if (!xdna_gemm_shape_fn(overlay, uint32_t(rows), dim, 1, shape, error)) {
        return false;
    }
    const double start = xdna_runner_now_ms();
    if (!xdna_gemm_pack_attn_q(overlay, shape, in_rows, static_cast<uint8_t *>(buffer_a_arr[slot_a].map), rounding,
                               &workers)) {
        error = "the queries have a value that is not finite";
        return false;
    }
    times.pack_ms += xdna_runner_now_ms() - start;
    return ready_rows_a(slot_a, times, error);
}

bool xdna_runner::load_attn_b(const uint16_t *  data,
                              uint64_t          stride_n,
                              uint64_t          stride_k,
                              uint32_t          outputs,
                              uint32_t          inputs,
                              uint32_t          valid_inputs,
                              xdna_rounding     rounding,
                              xdna_weights &    weights,
                              xdna_gemm_times & times,
                              std::string &     error,
                              uint32_t          split_dim) {
    if (!dev_open) {
        error = "the NPU is not open";
        return false;
    }
    xdna_gemm_shape shape;
    if (!xdna_gemm_shape_fn(overlay, 1, inputs, outputs, shape, error)) {
        return false;
    }
    const uint64_t bytes = uint64_t(shape.padded_k) * shape.padded_n / XDNA_BFP16_VALUES * XDNA_BFP16_BYTES;
    weights.outputs      = 0;  // nothing usable until it is complete
    if (!ensure(weights.buffer, XDNA_BUFFER_TYPE_SHARE, bytes, error)) {
        return false;
    }
    const double start = xdna_runner_now_ms();
    if (!xdna_gemm_pack_b_halves(overlay, shape, data, stride_n, stride_k, valid_inputs,
                                 static_cast<uint8_t *>(weights.buffer.map), rounding, &workers, split_dim)) {
        error = "the keys or the values have a value that is not finite, or the overlay splits B";
        return false;
    }
    times.pack_ms += xdna_runner_now_ms() - start;
    // the NPU is not cache coherent: what the host wrote has to leave the cache before the NPU reads it
    const double flush_start = xdna_runner_now_ms();
    if (!flush_shared(weights.buffer, bytes, true, error)) {
        return false;
    }
    times.flush_ms += xdna_runner_now_ms() - flush_start;
    weights.outputs        = outputs;
    weights.inputs         = inputs;
    weights.padded_outputs = shape.padded_n;
    weights.padded_inputs  = shape.padded_k;
    return true;
}

bool xdna_runner::pack_attn_p(uint32_t                 slot_s,
                              const xdna_attn_scores & in_scores,
                              const uint32_t *         slots_a,
                              const uint64_t *         firsts,
                              uint32_t                 in_pieces,
                              float *                  sums,
                              xdna_rounding            rounding,
                              xdna_gemm_times &        times,
                              std::string &            error) {
    if (slot_s >= XDNA_RUNNER_SLOTS_C || !kept_c[slot_s]) {
        error = "the buffer of C of the scores does not hold a kept result";
        return false;
    }
    if (in_pieces == 0 || in_pieces > XDNA_RUNNER_SLOTS_A) {
        error = "invalid attention P piece count";
        return false;
    }
    const xdna_gemm_shape & shape = shape_c[slot_s];
    xdna_swiglu_piece       pieces[XDNA_RUNNER_SLOTS_A];
    for (uint32_t i = 0; i < in_pieces; i++) {
        const uint32_t slot = slots_a[i];
        if (slot >= XDNA_RUNNER_SLOTS_A || prepared_a[slot].m != shape.m) {
            error = "a buffer of A was not made ready for the rows of P";
            return false;
        }
        pieces[i].first  = firsts[i];
        pieces[i].count  = prepared_a[slot].k;
        pieces[i].buffer = static_cast<uint8_t *>(buffer_a_arr[slot].map);
    }
    xdna_attn_scores scores = in_scores;
    scores.s                = buffer_c[slot_s].map;
    const double start      = xdna_runner_now_ms();
    if (!xdna_gemm_pack_attn_p(overlay, shape, scores, pieces, in_pieces, sums, rounding, &workers)) {
        error = "P does not go into those rows, or has a value that is not finite";
        return false;
    }
    kept_c[slot_s] = false;
    times.unpack_ms += xdna_runner_now_ms() - start;
    for (uint32_t i = 0; i < in_pieces; i++) {
        if (!ready_rows_a(slots_a[i], times, error)) {
            return false;
        }
    }
    return true;
}

bool xdna_runner::load_gemv_weights(const float *       weights,
                                    uint32_t            outputs,
                                    uint32_t            inputs,
                                    xdna_gemv_weights & loaded,
                                    std::string &       error) {
    xdna_gemv_member member;
    member.format  = XDNA_GEMV_FORMAT_BFP16;
    member.outputs = outputs;
    member.rows_fn = [&](uint32_t first, uint32_t count, void * to) {
        std::memcpy(to, weights + size_t(first) * inputs, size_t(count) * inputs * sizeof(float));
        return true;
    };
    return load_gemv_matrix({ member }, inputs, loaded, error);
}

bool xdna_runner::load_gemv_matrix(const std::vector<xdna_gemv_member> & members,
                                   uint32_t                              inputs,
                                   xdna_gemv_weights &                   loaded,
                                   std::string &                         error) {
    if (!dev_open || !gemv_ready) {
        error = "the overlay for generating tokens is not open";
        return false;
    }
    // the segments: consecutive members of one format, and where each starts among the members
    xdna_gemv_part        parts_arr[XDNA_GEMV_SEGMENTS_MAX];
    std::vector<uint32_t> starts;
    uint32_t              parts = 0;
    for (uint32_t i = 0; i < members.size(); i++) {
        if (members[i].outputs == 0) {
            continue;
        }
        if (parts == 0 || parts_arr[parts - 1].format != members[i].format) {
            if (parts == XDNA_GEMV_SEGMENTS_MAX) {
                error = "the matrices of weights make more segments than the overlay for generating tokens takes";
                return false;
            }
            parts_arr[parts] = { members[i].format, 0 };
            starts.push_back(i);
            parts++;
        }
        parts_arr[parts - 1].outputs += members[i].outputs;
    }
    starts.push_back(uint32_t(members.size()));
    // the buffer of W does not depend on the rows
    xdna_gemv_shape shape;
    if (!xdna_gemv_shape_fn(gemv_overlay, 1, inputs, parts_arr, parts, shape, error)) {
        return false;
    }
    if (!device.create_buffer(XDNA_BUFFER_TYPE_SHARE, shape.bytes_w, loaded.buffer, error)) {
        return false;
    }
    // segment by segment and stream by stream: the rows of one stream, from the members they belong to, and then its
    // part of the buffer
    std::vector<uint8_t> rows;
    for (uint32_t index = 0; index < parts; index++) {
        const xdna_gemv_segment & segment    = shape.segments[index];
        const uint32_t            per_stream = xdna_gemv_outputs_per_stream(gemv_overlay, shape, index);
        const uint64_t            row_bytes  = xdna_gemv_row_bytes(shape, segment.format);
        for (uint32_t stream = 0; stream < gemv_overlay.n_streams(); stream++) {
            const uint64_t first = uint64_t(stream) * per_stream;
            const uint32_t given =
                first >= segment.outputs ? 0 : uint32_t(std::min<uint64_t>(per_stream, segment.outputs - first));
            rows.resize(std::max<uint64_t>(given, 1) * row_bytes);
            // the rows first to first + given of the segment, member by member
            uint32_t done   = 0;
            uint64_t offset = 0;  // the first output of the member, in the segment
            for (uint32_t m = starts[index]; m < starts[index + 1] && done < given; m++) {
                const uint64_t end = offset + members[m].outputs;
                const uint64_t at  = first + done;
                if (members[m].outputs > 0 && at < end) {
                    const uint32_t count = uint32_t(std::min<uint64_t>(end - at, given - done));
                    if (!members[m].rows_fn(uint32_t(at - offset), count, rows.data() + uint64_t(done) * row_bytes)) {
                        error = "the rows of the weights could not be read";
                        device.destroy_buffer(loaded.buffer);
                        return false;
                    }
                    done += count;
                }
                offset = end;
            }
            if (!xdna_gemv_pack_stream(gemv_overlay, shape, index, stream, rows.data(), given,
                                       static_cast<uint8_t *>(loaded.buffer.map), &workers)) {
                error = "the weights have a value that is not finite";
                device.destroy_buffer(loaded.buffer);
                return false;
            }
        }
    }
    if (!device.sync_buffer(loaded.buffer, 0, loaded.buffer.size, error)) {
        device.destroy_buffer(loaded.buffer);
        return false;
    }
    loaded.outputs    = shape.n;
    loaded.inputs     = inputs;
    loaded.n_segments = parts;
    for (uint32_t i = 0; i < parts; i++) {
        loaded.parts_arr[i] = parts_arr[i];
    }
    return true;
}

void xdna_runner::free_gemv_weights(xdna_gemv_weights & loaded) {
    device.destroy_buffer(loaded.buffer);
    loaded = xdna_gemv_weights();
}

bool xdna_runner::multiply_rows(const float *             x,
                                uint32_t                  rows,
                                size_t                    stride,
                                const xdna_gemv_weights & weights,
                                const xdna_gemm_target *  targets,
                                uint32_t                  in_targets,
                                xdna_gemm_times &         times,
                                std::string &             error) {
    if (!dev_open || !gemv_ready) {
        error = "the overlay for generating tokens is not open";
        return false;
    }
    if (broken) {
        error = "a command did not end before: nothing else is sent to the NPU";
        return false;
    }
    if (weights.buffer.map == nullptr) {
        error = "the weights are not loaded";
        return false;
    }
    xdna_gemv_shape shape;
    if (!xdna_gemv_shape_fn(gemv_overlay, rows, weights.inputs, weights.parts_arr, weights.n_segments, shape, error)) {
        return false;
    }

    // the instruction stream of this size, written the first time it is needed
    double                start = xdna_runner_now_ms();
    std::vector<uint32_t> key   = { rows, weights.inputs, weights.n_segments };
    for (uint32_t i = 0; i < weights.n_segments; i++) {
        key.push_back(uint32_t(weights.parts_arr[i].format));
        key.push_back(weights.parts_arr[i].outputs);
    }
    auto plan = gemv_plans.find(key);
    if (plan == gemv_plans.end()) {
        std::vector<uint32_t> instructions;
        if (!xdna_gemv_plan(gemv_overlay, shape, instructions, error)) {
            return false;
        }
        xdna_buffer    buffer;
        const uint64_t bytes = instructions.size() * sizeof(uint32_t);
        if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV, bytes, buffer, error)) {
            return false;
        }
        std::memcpy(buffer.map, instructions.data(), bytes);
        if (!device.sync_buffer(buffer, 0, bytes, error)) {
            device.destroy_buffer(buffer);
            return false;
        }
        plan = gemv_plans.emplace(key, std::make_pair(buffer, uint32_t(instructions.size()))).first;
    }
    const xdna_buffer & instructions_gemv = plan->second.first;
    const uint32_t      words_gemv        = plan->second.second;
    if (!ensure(buffer_x, XDNA_BUFFER_TYPE_SHARE, shape.bytes_x, error) ||
        !ensure(buffer_y, XDNA_BUFFER_TYPE_SHARE, shape.bytes_y, error)) {
        return false;
    }
    times.plan_ms = xdna_runner_now_ms() - start;

    start = xdna_runner_now_ms();
    if (!xdna_gemv_pack_x(gemv_overlay, shape, x, stride, static_cast<uint8_t *>(buffer_x.map))) {
        error = "X has a value that is not finite";
        return false;
    }
    if (!device.sync_buffer(buffer_x, 0, shape.bytes_x, error)) {
        return false;
    }
    times.pack_ms = xdna_runner_now_ms() - start;

    // the same command as for prompts, on gemv_context (compute unit 0), with the buffers X, W and Y
    uint32_t *     words = static_cast<uint32_t *>(gemv_command.map);
    const uint32_t count = 1 + 5 + 2 * XDNA_BUFFER_SLOTS;
    std::memset(words, 0, XDNA_COMMAND_BYTES);
    words[0]                       = xdna_command_header(XDNA_COMMAND_START_CU, count);
    words[1]                       = 0x1;
    words[2]                       = XDNA_OPCODE_TRANSACTION;
    words[4]                       = uint32_t(instructions_gemv.dev_addr & 0xffffffffu);
    words[5]                       = uint32_t(instructions_gemv.dev_addr >> 32);
    words[6]                       = words_gemv;
    const xdna_buffer * buffers[3] = { &buffer_x, &weights.buffer, &buffer_y };
    for (uint32_t i = 0; i < 3; i++) {
        words[7 + 2 * i] = uint32_t(buffers[i]->dev_addr & 0xffffffffu);
        words[8 + 2 * i] = uint32_t(buffers[i]->dev_addr >> 32);
    }
    const std::vector<uint32_t> handles = { instructions_gemv.handle, buffer_x.handle, weights.buffer.handle,
                                            buffer_y.handle };

    start                   = xdna_runner_now_ms();
    xdna_wait_result waited = XDNA_WAIT_RESULT_FAILED;
    if (!submit_gemv_and_wait(handles, waited, error)) {
        return false;
    }
    times.npu_ms = xdna_runner_now_ms() - start;
    if (!completed(gemv_command, waited, error)) {
        return false;
    }

    start = xdna_runner_now_ms();
    if (!device.sync_buffer(buffer_y, 0, shape.bytes_y, error)) {
        return false;
    }
    times.flush_ms = xdna_runner_now_ms() - start;
    xdna_gemv_unpack_y(gemv_overlay, shape, static_cast<const float *>(buffer_y.map), targets, in_targets, &workers);
    times.unpack_ms = xdna_runner_now_ms() - start;
    return true;
}

bool xdna_runner::load_chain_matrix(const std::vector<xdna_gemv_member> & members,
                                    uint32_t                              inputs,
                                    bool                                  apart,
                                    xdna_chain_weights &                  loaded,
                                    std::string &                         error) {
    if (!dev_open || !chain_ready) {
        error = "the chained overlay for generating tokens is not open";
        return false;
    }
    // the segments: every member apart, or consecutive members of one format together, and where each starts among
    // the members
    xdna_gemv_part        parts_arr[XDNA_GEMV_SEGMENTS_MAX];
    std::vector<uint32_t> starts;
    uint32_t              parts = 0;
    for (uint32_t i = 0; i < members.size(); i++) {
        if (members[i].outputs == 0) {
            continue;
        }
        if (parts == 0 || apart || parts_arr[parts - 1].format != members[i].format) {
            if (parts == XDNA_GEMV_SEGMENTS_MAX) {
                error = "the matrices of weights make more segments than the chained overlay takes";
                return false;
            }
            parts_arr[parts] = { members[i].format, 0 };
            starts.push_back(i);
            parts++;
        }
        parts_arr[parts - 1].outputs += members[i].outputs;
    }
    starts.push_back(uint32_t(members.size()));
    xdna_chain_matrix matrix;
    if (!xdna_chain_matrix_shape(chain_overlay, inputs, parts_arr, parts, matrix, error)) {
        return false;
    }
    if (!device.create_buffer(XDNA_BUFFER_TYPE_SHARE, matrix.bytes_w, loaded.buffer, error)) {
        return false;
    }
    // segment by segment and stream by stream: the rows of one stream, from the members they belong to, and then its
    // part of the buffer
    std::vector<uint8_t> rows;
    for (uint32_t index = 0; index < parts; index++) {
        const xdna_chain_segment & segment    = matrix.segments[index];
        const uint32_t             per_stream = segment.padded / chain_overlay.n_streams();
        const uint64_t             row_bytes =
            segment.format == XDNA_GEMV_FORMAT_BFP16 ? uint64_t(inputs) * sizeof(float) :
                        segment.format == XDNA_GEMV_FORMAT_Q8_0  ? uint64_t(inputs) / 32 * 34 :
                        segment.format == XDNA_GEMV_FORMAT_Q5_1  ? uint64_t(inputs) / 32 * 24 :
                                                                  uint64_t(inputs) / 256 * xdna_gemv_block_bytes(segment.format);
        for (uint32_t stream = 0; stream < chain_overlay.n_streams(); stream++) {
            const uint64_t first = uint64_t(stream) * per_stream;
            const uint32_t given =
                first >= segment.outputs ? 0 : uint32_t(std::min<uint64_t>(per_stream, segment.outputs - first));
            rows.resize(std::max<uint64_t>(given, 1) * row_bytes);
            // the rows first to first + given of the segment, member by member
            uint32_t done   = 0;
            uint64_t offset = 0;  // the first output of the member, in the segment
            for (uint32_t m = starts[index]; m < starts[index + 1] && done < given; m++) {
                const uint64_t end = offset + members[m].outputs;
                const uint64_t at  = first + done;
                if (members[m].outputs > 0 && at < end) {
                    const uint32_t count = uint32_t(std::min<uint64_t>(end - at, given - done));
                    if (!members[m].rows_fn(uint32_t(at - offset), count, rows.data() + uint64_t(done) * row_bytes)) {
                        error = "the rows of the weights could not be read";
                        device.destroy_buffer(loaded.buffer);
                        return false;
                    }
                    done += count;
                }
                offset = end;
            }
            if (!xdna_chain_pack_stream(chain_overlay, matrix, index, stream, rows.data(), given,
                                        static_cast<uint8_t *>(loaded.buffer.map), &workers)) {
                error = "the weights have a value that is not finite";
                device.destroy_buffer(loaded.buffer);
                return false;
            }
        }
    }
    if (!device.sync_buffer(loaded.buffer, 0, loaded.buffer.size, error)) {
        device.destroy_buffer(loaded.buffer);
        return false;
    }
    loaded.matrix = matrix;
    return true;
}

bool xdna_runner::load_chain_linear(const float *        conv,
                                    const float *        norm,
                                    xdna_chain_weights & loaded,
                                    std::string &        error) {
    if (!dev_open || !chain_ready) {
        error = "the chained overlay for generating tokens is not open";
        return false;
    }
    xdna_chain_matrix matrix;
    xdna_chain_linear_matrix(chain_overlay, matrix);
    if (!device.create_buffer(XDNA_BUFFER_TYPE_SHARE, matrix.bytes_w, loaded.buffer, error)) {
        return false;
    }
    if (!xdna_chain_pack_linear(chain_overlay, conv, norm, static_cast<uint8_t *>(loaded.buffer.map))) {
        error = "the weights of the layer of linear attention have a value that is not finite";
        device.destroy_buffer(loaded.buffer);
        return false;
    }
    if (!device.sync_buffer(loaded.buffer, 0, loaded.buffer.size, error)) {
        device.destroy_buffer(loaded.buffer);
        return false;
    }
    loaded.matrix = matrix;
    return true;
}

void xdna_runner::free_chain_weights(xdna_chain_weights & loaded) {
    device.destroy_buffer(loaded.buffer);
    loaded = xdna_chain_weights();
}

bool xdna_runner::chain_multiply_rows(const float *              x,
                                      uint32_t                   rows,
                                      size_t                     stride,
                                      const xdna_chain_weights & in_weights,
                                      const xdna_gemm_target *   targets,
                                      uint32_t                   in_targets,
                                      xdna_gemm_times &          times,
                                      std::string &              error) {
    if (!dev_open || !chain_ready) {
        error = "the chained overlay for generating tokens is not open";
        return false;
    }
    const xdna_chain_matrix & matrix = in_weights.matrix;
    const uint32_t            each   = chain_overlay.n_segments;
    const uint32_t            count  = (matrix.n_segments + each - 1) / each;
    if (rows == 0 || rows > XDNA_GEMV_ROWS_MAX || count == 0 || count > XDNA_CHAIN_PHASES_MAX) {
        error = "the chained overlay multiplies 1 to " + std::to_string(XDNA_GEMV_ROWS_MAX) + " rows";
        return false;
    }
    // a phase for every segments of the overlay, all with the same X from the host
    xdna_chain_phase phases[XDNA_CHAIN_PHASES_MAX];
    xdna_chain_io    io[XDNA_CHAIN_PHASES_MAX];
    for (uint32_t q = 0; q < count; q++) {
        phases[q].prologue      = rows == 1 ? XDNA_CHAIN_PROLOGUE_FLOATS : XDNA_CHAIN_PROLOGUE_BFP16;
        phases[q].rows          = rows;
        phases[q].same_x_as     = q == 0 ? -1 : 0;
        phases[q].matrix        = 0;
        phases[q].first_segment = q * each;
        phases[q].n_segments    = std::min(each, matrix.n_segments - q * each);
        io[q].x                 = q == 0 ? x : nullptr;
        io[q].stride            = stride;
        io[q].targets           = targets;
        io[q].n_targets         = in_targets;
    }
    const xdna_chain_weights * weights[1] = { &in_weights };
    return run_chain(phases, io, count, weights, 1, times, error);
}

bool xdna_runner::prepare_gdn_b(uint32_t          tokens,
                                uint32_t          key_heads,
                                uint32_t          value_heads,
                                uint8_t *&        b,
                                uint64_t &        part_bytes_b,
                                uint32_t &        in_parts,
                                xdna_gemm_times & times,
                                std::string &     error) {
    b            = nullptr;
    part_bytes_b = 0;
    in_parts     = 0;
    if (!dev_open) {
        error = "the NPU is not open";
        return false;
    }
    xdna_gdn_io io;
    io.tokens       = tokens;
    io.key_heads    = key_heads;
    io.value_heads  = value_heads;
    uint32_t rounds = 0;
    uint32_t groups = 0;
    if (!xdna_gdn_shape(io, rounds, groups)) {
        error = "the recurrence takes 1 to 4 value heads per head of keys, and these in pairs";
        return false;
    }
    uint32_t parts = std::max<uint32_t>(1, std::min<uint32_t>(gdn_parts, XDNA_RUNNER_SLOTS_C));
    while (rounds % parts != 0) {
        parts--;
    }
    const uint32_t rounds_part = rounds / parts;
    const double   start       = xdna_runner_now_ms();
    const auto     key         = std::make_pair(rounds_part, groups);
    auto           found       = gdn_plans.find(key);
    if (found == gdn_plans.end()) {
        xdna_gemm_plan plan;
        if (!xdna_gdn_plan(overlay, rounds_part, groups, plan, error)) {
            return false;
        }
        xdna_gdn_cached cached;
        const uint64_t  bytes = plan.instructions_arr.size() * sizeof(uint32_t);
        if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV, bytes, cached.buffer, error)) {
            return false;
        }
        std::memcpy(cached.buffer.map, plan.instructions_arr.data(), bytes);
        if (!device.sync_buffer(cached.buffer, 0, bytes, error)) {
            device.destroy_buffer(cached.buffer);
            return false;
        }
        cached.words   = uint32_t(plan.instructions_arr.size());
        cached.bytes_a = plan.bytes_a;
        cached.bytes_b = plan.bytes_b;
        cached.bytes_c = plan.bytes_c;
        found          = gdn_plans.emplace(key, cached).first;
    }
    const xdna_gdn_cached & plan = found->second;
    if (!ensure(gdn_b, XDNA_BUFFER_TYPE_SHARE, parts * plan.bytes_b, error)) {
        return false;
    }
    times.plan_ms += xdna_runner_now_ms() - start;
    b            = static_cast<uint8_t *>(gdn_b.map);
    part_bytes_b = plan.bytes_b;
    in_parts     = parts;
    return true;
}

// see xdna-runner.h
bool xdna_runner::run_gdn(const xdna_gdn_io & io, xdna_gemm_times & times, std::string & err_out) {
    if (!dev_open) {
        err_out = "the NPU is not open";
        return false;
    }
    if (broken) {
        err_out = "a command did not end before: nothing else is sent to the NPU";
        return false;
    }
    uint32_t rounds = 0;
    uint32_t groups = 0;
    if (!xdna_gdn_shape(io, rounds, groups)) {
        err_out = "the recurrence takes twice as many value heads as heads of keys, and these in pairs";
        return false;
    }
    // as many parts as divide the rounds, up to the commands the runner keeps in flight
    uint32_t parts = std::max<uint32_t>(1, std::min<uint32_t>(gdn_parts, XDNA_RUNNER_SLOTS_C));
    while (rounds % parts != 0) {
        parts--;
    }
    const uint32_t rounds_part = rounds / parts;
    // the instruction stream of the rounds of a part and these groups, written the first time
    const double   start       = xdna_runner_now_ms();
    const auto     key         = std::make_pair(rounds_part, groups);
    auto           found       = gdn_plans.find(key);
    if (found == gdn_plans.end()) {
        xdna_gemm_plan plan;
        if (!xdna_gdn_plan(overlay, rounds_part, groups, plan, err_out)) {
            return false;
        }
        xdna_gdn_cached cached;
        const uint64_t  bytes = plan.instructions_arr.size() * sizeof(uint32_t);
        if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV, bytes, cached.buffer, err_out)) {
            return false;
        }
        std::memcpy(cached.buffer.map, plan.instructions_arr.data(), bytes);
        if (!device.sync_buffer(cached.buffer, 0, bytes, err_out)) {
            device.destroy_buffer(cached.buffer);
            return false;
        }
        cached.words   = uint32_t(plan.instructions_arr.size());
        cached.bytes_a = plan.bytes_a;
        cached.bytes_b = plan.bytes_b;
        cached.bytes_c = plan.bytes_c;
        found          = gdn_plans.emplace(key, cached).first;
    }
    const xdna_gdn_cached & plan = found->second;
    if (!ensure(gdn_a, XDNA_BUFFER_TYPE_SHARE, parts * plan.bytes_a, err_out) ||
        !ensure(gdn_b, XDNA_BUFFER_TYPE_SHARE, parts * plan.bytes_b, err_out) ||
        !ensure(gdn_c, XDNA_BUFFER_TYPE_SHARE, parts * plan.bytes_c, err_out)) {
        return false;
    }
    times.plan_ms += xdna_runner_now_ms() - start;

    // every part: its bands and chunks (every task of the threads takes what it wrote out of the cache of the
    // processor), and its command, as the one of a multiplication (see prepare) with its parts of the buffers A, B and
    // C of the recurrence, sent without waiting
    const xdna_gdn_flush flush = [](const void * first, uint64_t in_bytes) {
        xdna_flush_cache(first, 1, in_bytes, in_bytes);
    };
    const std::vector<uint32_t> handles = { plan.buffer.handle, gdn_a.handle, gdn_b.handle, gdn_c.handle };
    uint64_t                    seq[XDNA_RUNNER_SLOTS_C] = {};
    uint32_t                    sent                     = 0;
    bool                        ok                       = true;
    for (uint32_t part = 0; part < parts; part++) {
        const double pack_start = xdna_runner_now_ms();
        xdna_gdn_pack(io, part * rounds_part, rounds_part, static_cast<uint8_t *>(gdn_a.map) + part * plan.bytes_a,
                      static_cast<uint8_t *>(gdn_b.map) + part * plan.bytes_b, &workers, flush);
        times.pack_ms += xdna_runner_now_ms() - pack_start;
        uint32_t *     words = static_cast<uint32_t *>(command_async[part].map);
        const uint32_t count = 1 + 5 + 2 * XDNA_BUFFER_SLOTS;
        std::memset(words, 0, XDNA_COMMAND_BYTES);
        words[0]                    = xdna_command_header(XDNA_COMMAND_START_CU, count);
        words[1]                    = 0x1;
        words[2]                    = XDNA_OPCODE_TRANSACTION;
        words[4]                    = uint32_t(plan.buffer.dev_addr & 0xffffffffu);
        words[5]                    = uint32_t(plan.buffer.dev_addr >> 32);
        words[6]                    = plan.words;
        const uint64_t addresses[3] = { gdn_a.dev_addr + part * plan.bytes_a, gdn_b.dev_addr + part * plan.bytes_b,
                                        gdn_c.dev_addr + part * plan.bytes_c };
        for (uint32_t i = 0; i < 3; i++) {
            words[7 + 2 * i] = uint32_t(addresses[i] & 0xffffffffu);
            words[8 + 2 * i] = uint32_t(addresses[i] >> 32);
        }
        note_unit(command_async[part]);
        if (!device.submit(context, command_async[part], handles, seq[part], err_out)) {
            ok = false;
            break;
        }
        sent++;
    }

    // every command sent is waited for, in order and also after an error, before its buffers are used again; what the
    // NPU wrote may not be what the cache of the host holds, so every task flushes its piece before reading it
    for (uint32_t part = 0; part < sent; part++) {
        const double     npu_start = xdna_runner_now_ms();
        xdna_wait_result waited    = XDNA_WAIT_RESULT_FAILED;
        std::string      error;
        auto             wait_fn = [&]() {
            waited = device.wait(context, seq[part], XDNA_TIMEOUT_MS, error);
        };
        // while the NPU works, the other threads of OpenMP sleep instead of spinning (see xdna_workers::while_parked)
        if (park) {
            workers.while_parked(wait_fn);
        } else {
            wait_fn();
        }
        times.npu_ms += xdna_runner_now_ms() - npu_start;
        if (!completed(command_async[part], waited, error)) {
            if (ok) {
                err_out = error;
            }
            ok = false;
        }
        if (!ok) {
            continue;
        }
        const double read_start = xdna_runner_now_ms();
        if (!xdna_gdn_unpack(io, part * rounds_part, rounds_part,
                             static_cast<const uint8_t *>(gdn_c.map) + part * plan.bytes_c, &workers, flush)) {
            if (ok) {
                err_out = "the gated norm has a value that is not finite";
            }
            ok = false;
        }
        times.unpack_ms += xdna_runner_now_ms() - read_start;
    }
    return ok;
}

bool xdna_runner::run_chain(const xdna_chain_phase *           phases,
                            const xdna_chain_io *              io_arr,
                            uint32_t                           in_phases,
                            const xdna_chain_weights * const * weights,
                            uint32_t                           in_matrices,
                            xdna_gemm_times &                  times,
                            std::string &                      error,
                            const xdna_buffer * const *        states,
                            uint32_t                           in_states) {
    if (!dev_open || !chain_ready) {
        error = "the chained overlay for generating tokens is not open";
        return false;
    }
    if (broken) {
        error = "a command did not end before: nothing else is sent to the NPU";
        return false;
    }
    if (in_matrices + in_states == 0 || in_matrices > XDNA_CHAIN_MATRICES_MAX ||
        1 + in_matrices + in_states > XDNA_BUFFER_SLOTS) {
        error = "a command of the chained overlay runs 1 to 4 matrices and buffers of states";
        return false;
    }
    for (uint32_t i = 0; i < in_states; i++) {
        if (states == nullptr || states[i] == nullptr || states[i]->map == nullptr) {
            error = "a buffer of states is not there";
            return false;
        }
    }
    xdna_chain_matrix matrices[XDNA_CHAIN_MATRICES_MAX];
    for (uint32_t m = 0; m < in_matrices; m++) {
        if (weights[m] == nullptr || weights[m]->buffer.map == nullptr) {
            error = "the weights are not loaded";
            return false;
        }
        matrices[m] = weights[m]->matrix;
    }
    double             start = xdna_runner_now_ms();
    xdna_chain_command chain;
    if (!xdna_chain_command_shape(chain_overlay, phases, in_phases, matrices, in_matrices, chain, error, in_states)) {
        return false;
    }
    // the instruction stream of this command, written the first time it is needed
    const std::vector<uint32_t> key  = xdna_chain_key(chain);
    auto                        plan = chain_plans.find(key);
    if (plan == chain_plans.end()) {
        std::vector<uint32_t> instructions_arr;
        if (!xdna_chain_plan(chain_overlay, chain, instructions_arr, error, early, fills_first)) {
            return false;
        }
        xdna_buffer    buffer;
        const uint64_t bytes = instructions_arr.size() * sizeof(uint32_t);
        if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV, bytes, buffer, error)) {
            return false;
        }
        std::memcpy(buffer.map, instructions_arr.data(), bytes);
        if (!device.sync_buffer(buffer, 0, bytes, error)) {
            device.destroy_buffer(buffer);
            return false;
        }
        plan = chain_plans.emplace(key, std::make_pair(buffer, uint32_t(instructions_arr.size()))).first;
    }
    const xdna_buffer & instructions = plan->second.first;
    const uint32_t      words        = plan->second.second;
    xdna_buffer &       io_buffer    = in_phases > 1 ? buffer_io_chain : buffer_io;
    if (!ensure(io_buffer, XDNA_BUFFER_TYPE_SHARE, chain.bytes_io, error)) {
        return false;
    }
    times.plan_ms += xdna_runner_now_ms() - start;

    // what the host gives: the parameters, and the X, residuals and weights of norms of the phases
    start        = xdna_runner_now_ms();
    uint8_t * io = static_cast<uint8_t *>(io_buffer.map);
    xdna_chain_write_parameters(chain_overlay, chain, io);
    for (uint32_t p = 0; p < in_phases; p++) {
        const xdna_chain_phase & phase = phases[p];
        if (phase.recurrence.linear != 0) {
            if (io_arr[p].linear == nullptr ||
                !xdna_chain_write_linear(chain_overlay, chain, p, *io_arr[p].linear, io)) {
                error = "the inputs of a phase of linear attention are not given, or have a value that is not finite";
                return false;
            }
            continue;
        }
        if (phase.recurrence.heads != 0) {
            if (io_arr[p].recurrence == nullptr ||
                !xdna_chain_write_recurrence(chain_overlay, chain, p, *io_arr[p].recurrence, io)) {
                error = "the inputs of a phase of the recurrence are not given, or have a value that is not finite";
                return false;
            }
            continue;
        }
        if (phase.from_phase < 0 && phase.same_x_as < 0) {
            if (io_arr[p].x == nullptr) {
                error = "a phase takes its X from the host, and it is not given";
                return false;
            }
            if (!xdna_chain_write_x(chain_overlay, chain, p, io_arr[p].x, io_arr[p].stride, io)) {
                error = "X has a value that is not finite";
                return false;
            }
        }
        if (phase.epilogue == XDNA_CHAIN_EPILOGUE_RESIDUAL) {
            if (io_arr[p].residual == nullptr) {
                error = "a phase adds a residual, and it is not given";
                return false;
            }
            xdna_chain_write_residual(chain_overlay, chain, p, io_arr[p].residual, io);
        }
        if (phase.prologue == XDNA_CHAIN_PROLOGUE_NORM) {
            if (io_arr[p].norm == nullptr) {
                error = "a phase has a norm, and its weights are not given";
                return false;
            }
            xdna_chain_write_norm(chain_overlay, chain, p, io_arr[p].norm, io);
        }
    }
    // Flush written host input plus one trailing page so hardware store-prefetch dirty lines cannot overwrite later NPU outputs.
    const uint64_t flushed = std::min<uint64_t>(io_buffer.size, (chain.bytes_in + 4095) / 4096 * 4096 + 4096);
    if (user_flush) {
        xdna_flush_cache(io, 1, flushed, flushed);
    } else if (!device.sync_buffer(io_buffer, 0, flushed, error)) {
        return false;
    }
    times.pack_ms += xdna_runner_now_ms() - start;

    // the command, on gemv_context (compute unit 0), with the buffer of the host and those of the matrices
    uint32_t *     command_words = static_cast<uint32_t *>(gemv_command.map);
    const uint32_t count         = 1 + 5 + 2 * XDNA_BUFFER_SLOTS;
    std::memset(command_words, 0, XDNA_COMMAND_BYTES);
    command_words[0]                         = xdna_command_header(XDNA_COMMAND_START_CU, count);
    command_words[1]                         = 0x1;
    command_words[2]                         = XDNA_OPCODE_TRANSACTION;
    command_words[4]                         = uint32_t(instructions.dev_addr & 0xffffffffu);
    command_words[5]                         = uint32_t(instructions.dev_addr >> 32);
    command_words[6]                         = words;
    std::vector<uint32_t>            handles = { instructions.handle, io_buffer.handle };
    std::vector<const xdna_buffer *> buffers = { &io_buffer };
    for (uint32_t m = 0; m < in_matrices; m++) {
        buffers.push_back(&weights[m]->buffer);
        if (std::find(handles.begin(), handles.end(), weights[m]->buffer.handle) == handles.end()) {
            handles.push_back(weights[m]->buffer.handle);
        }
    }
    for (uint32_t i = 0; i < in_states; i++) {
        buffers.push_back(states[i]);
        if (std::find(handles.begin(), handles.end(), states[i]->handle) == handles.end()) {
            handles.push_back(states[i]->handle);
        }
    }
    for (uint32_t i = 0; i < buffers.size(); i++) {
        command_words[7 + 2 * i] = uint32_t(buffers[i]->dev_addr & 0xffffffffu);
        command_words[8 + 2 * i] = uint32_t(buffers[i]->dev_addr >> 32);
    }
    start                   = xdna_runner_now_ms();
    xdna_wait_result waited = XDNA_WAIT_RESULT_FAILED;
    if (!submit_gemv_and_wait(handles, waited, error)) {
        return false;
    }
    times.npu_ms += xdna_runner_now_ms() - start;
    if (!completed(gemv_command, waited, error)) {
        return false;
    }

    // What it gives back: the Y of the phases that have targets, out of the cache of the processor first. Only the lines
    // that will be read leave it (xdna_chain_reads: with version 7 and one row, the outputs in their order; the logits of
    // Qwen3.5 4B are 1 MB). The others may stay in the cache as they were, as nothing reads them, and nothing wrote them:
    // what the host writes leaves the cache before every command.
    start = xdna_runner_now_ms();
    if (user_flush) {
        for (uint32_t p = 0; p < in_phases; p++) {
            if (io_arr[p].n_targets == 0 && io_arr[p].outputs == nullptr) {
                continue;
            }
            xdna_chain_read reads_arr[XDNA_CHAIN_SEGMENTS_MAX];
            const uint32_t  reads = xdna_chain_reads(chain, p, reads_arr);
            for (uint32_t r = 0; r < reads; r++) {
                xdna_flush_cache(io + reads_arr[r].offset, reads_arr[r].records, reads_arr[r].stride,
                                 reads_arr[r].bytes);
            }
        }
    } else {
        uint64_t first = chain.bytes_io;
        uint64_t end   = 0;
        for (uint32_t p = 0; p < in_phases; p++) {
            if (io_arr[p].n_targets > 0 || io_arr[p].outputs != nullptr) {
                first = std::min(first, chain.places[p].offset_y[0]);
                end   = std::max(end, chain.places[p].offset_y[0] + chain.places[p].bytes_y);
            }
        }
        if (end > first && !device.sync_buffer(io_buffer, first, end - first, error)) {
            return false;
        }
    }
    times.flush_ms += xdna_runner_now_ms() - start;
    for (uint32_t p = 0; p < in_phases; p++) {
        if (phases[p].recurrence.heads != 0) {
            if (io_arr[p].outputs != nullptr) {
                xdna_chain_read_recurrence(chain, p, io, io_arr[p].outputs, io_arr[p].scale);
            }
            continue;
        }
        if (io_arr[p].n_targets > 0) {
            xdna_chain_read_y(chain_overlay, chain, p, io, io_arr[p].targets, io_arr[p].n_targets);
        }
    }
    times.unpack_ms += xdna_runner_now_ms() - start;
    return true;
}

bool xdna_runner::load_moe_matrix(uint32_t                        experts,
                                  uint32_t                        inputs,
                                  const xdna_moe_segment_source * sources,
                                  uint32_t                        in_sources,
                                  bool                            swiglu,
                                  xdna_moe_weights &              loaded,
                                  std::string &                   error) {
    if (!dev_open || !moe_ready) {
        error = "the mixture-of-experts overlay is not open";
        return false;
    }
    if (in_sources == 0 || in_sources > XDNA_MOE_SEGMENTS_MAX || sources == nullptr) {
        error = "the mixture-of-experts matrix has 1 or 2 segments";
        return false;
    }
    xdna_gemv_part parts[XDNA_MOE_SEGMENTS_MAX];
    for (uint32_t s = 0; s < in_sources; s++) {
        parts[s] = { sources[s].format, sources[s].outputs };
    }
    xdna_moe_matrix matrix;
    if (!xdna_moe_matrix_shape(moe_overlay, experts, inputs, parts, in_sources, swiglu, matrix, error)) {
        return false;
    }
    loaded = xdna_moe_weights();
    if (!device.create_buffer(XDNA_BUFFER_TYPE_SHARE, matrix.bytes_w, loaded.buffer, error)) {
        return false;
    }
    uint8_t *         buffer = static_cast<uint8_t *>(loaded.buffer.map);
    std::atomic<bool> ok(true);
    workers.for_each(experts, [&](uint32_t expert) {
        std::vector<uint8_t> scratch;
        for (uint32_t s = 0; s < in_sources; s++) {
            if (!ok.load(std::memory_order_relaxed)) {
                return;
            }
            if (sources[s].needs_scratch) {
                const uint64_t scratch_bytes = uint64_t(sources[s].outputs) * sources[s].row_bytes;
                if (scratch.size() < scratch_bytes) {
                    scratch.resize(scratch_bytes);
                }
            }
            const void * rows = sources[s].expert_rows_fn(expert, sources[s].needs_scratch ? scratch.data() : nullptr);
            if (rows == nullptr ||
                !xdna_moe_pack_expert_segment(moe_overlay, matrix, expert, s, rows, sources[s].row_bytes, buffer)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
        }
    });
    if (!ok) {
        error = "the expert weights have a value that is not finite";
        device.destroy_buffer(loaded.buffer);
        return false;
    }
    if (!device.sync_buffer(loaded.buffer, 0, loaded.buffer.size, error)) {
        device.destroy_buffer(loaded.buffer);
        return false;
    }
    loaded.matrix = matrix;
    return true;
}

void xdna_runner::free_moe_weights(xdna_moe_weights & loaded) {
    device.destroy_buffer(loaded.buffer);
    loaded = xdna_moe_weights();
}

bool xdna_runner::submit_moe_command(const xdna_moe_command & in_command,
                                     xdna_buffer &            io_buffer,
                                     const xdna_moe_weights & weights,
                                     xdna_gemm_times &        times,
                                     std::string &            error) {
    constexpr uint64_t  moe_insts_max_bytes = 8ull << 20;
    double              start               = xdna_runner_now_ms();
    const xdna_buffer * inst_buf            = nullptr;
    uint32_t            inst_words          = 0;
    if (in_command.n_chunks == 1 && in_command.chunks[0].expert == 0) {
        const std::vector<uint32_t> key = {
            in_command.matrix.experts,
            in_command.matrix.k,
            in_command.matrix.outputs,
            in_command.matrix.n_segments,
            uint32_t(in_command.matrix.swiglu),
            uint32_t(in_command.matrix.segments[0].format),
            in_command.matrix.segments[0].outputs,
            uint32_t(in_command.matrix.segments[1].format),
            in_command.matrix.segments[1].outputs,
            in_command.chunks[0].rows,
        };
        auto plan = moe_dense_plans.find(key);
        if (plan == moe_dense_plans.end()) {
            std::vector<uint32_t> instructions;
            if (!xdna_moe_plan(moe_overlay, in_command, instructions, error)) {
                return false;
            }
            xdna_buffer    buffer;
            const uint64_t bytes = instructions.size() * sizeof(uint32_t);
            if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV, bytes, buffer, error)) {
                return false;
            }
            std::memcpy(buffer.map, instructions.data(), bytes);
            if (!device.sync_buffer(buffer, 0, bytes, error)) {
                device.destroy_buffer(buffer);
                return false;
            }
            plan = moe_dense_plans.emplace(key, std::make_pair(buffer, uint32_t(instructions.size()))).first;
        }
        inst_buf   = &plan->second.first;
        inst_words = plan->second.second;
    } else {
        if (!xdna_moe_plan(moe_overlay, in_command, moe_inst_scratch, error)) {
            return false;
        }
        const uint64_t inst_bytes = moe_inst_scratch.size() * sizeof(uint32_t);
        if (moe_insts.map == nullptr || moe_insts.size < inst_bytes) {
            device.destroy_buffer(moe_insts);
            if (!device.create_buffer(XDNA_BUFFER_TYPE_DEV, std::max<uint64_t>(moe_insts_max_bytes, inst_bytes),
                                      moe_insts, error)) {
                return false;
            }
        }
        std::memcpy(moe_insts.map, moe_inst_scratch.data(), inst_bytes);
        if (user_flush) {
            if (!flush_shared(moe_insts, inst_bytes, true, error)) {
                return false;
            }
        } else if (!device.sync_buffer(moe_insts, 0, inst_bytes, error)) {
            return false;
        }
        inst_buf   = &moe_insts;
        inst_words = uint32_t(moe_inst_scratch.size());
    }
    times.plan_ms += xdna_runner_now_ms() - start;

    start                     = xdna_runner_now_ms();
    uint8_t *      io         = static_cast<uint8_t *>(io_buffer.map);
    const uint64_t flushed_in = std::min<uint64_t>(io_buffer.size, (in_command.bytes_in + 4095) / 4096 * 4096 + 4096);
    if (user_flush) {
        if (!flush_shared(io_buffer, in_command.bytes_in, true, error)) {
            return false;
        }
        (void) io;
    } else if (!device.sync_buffer(io_buffer, 0, flushed_in, error)) {
        return false;
    }
    times.pack_ms += xdna_runner_now_ms() - start;

    uint32_t *     command_words = static_cast<uint32_t *>(moe_command.map);
    const uint32_t count         = 1 + 5 + 2 * XDNA_BUFFER_SLOTS;
    std::memset(command_words, 0, XDNA_COMMAND_BYTES);
    command_words[0]                    = xdna_command_header(XDNA_COMMAND_START_CU, count);
    command_words[1]                    = moe_unit_mask;
    command_words[2]                    = XDNA_OPCODE_TRANSACTION;
    command_words[4]                    = uint32_t(inst_buf->dev_addr & 0xffffffffu);
    command_words[5]                    = uint32_t(inst_buf->dev_addr >> 32);
    command_words[6]                    = inst_words;
    command_words[7]                    = uint32_t(io_buffer.dev_addr & 0xffffffffu);
    command_words[8]                    = uint32_t(io_buffer.dev_addr >> 32);
    command_words[9]                    = uint32_t(weights.buffer.dev_addr & 0xffffffffu);
    command_words[10]                   = uint32_t(weights.buffer.dev_addr >> 32);
    const std::vector<uint32_t> handles = { inst_buf->handle, io_buffer.handle, weights.buffer.handle };

    start                   = xdna_runner_now_ms();
    xdna_wait_result waited = XDNA_WAIT_RESULT_FAILED;
    bool             sent   = false;
    auto             run_fn = [&]() {
        uint64_t seq = 0;
        if (last_units != 0 && last_units != 0x100u) {
            switches++;
        }
        last_units = 0x100u;
        sent       = device.submit(moe_context, moe_command, handles, seq, error);
        if (sent) {
            waited = device.wait(moe_context, seq, XDNA_TIMEOUT_MS, error);
        }
    };
    if (park) {
        workers.while_parked(run_fn);
    } else {
        run_fn();
    }
    if (!sent) {
        return false;
    }
    times.npu_ms += xdna_runner_now_ms() - start;
    return completed(moe_command, waited, error);
}

bool xdna_runner::flush_moe_y(const xdna_moe_command & in_command,
                              xdna_buffer &            io_buffer,
                              xdna_gemm_times &        times,
                              std::string &            error) {
    const double start = xdna_runner_now_ms();
    if (in_command.bytes_y > 0) {
        if (user_flush) {
            uint8_t *      base    = static_cast<uint8_t *>(io_buffer.map) + in_command.offset_y;
            const uint32_t streams = moe_overlay.n_streams();
            if (in_command.bytes_y >= (256u << 10)) {
                workers.for_each(streams, [&](uint32_t stream) {
                    xdna_flush_cache(base + uint64_t(stream) * in_command.stream_bytes_y, 1, in_command.stream_bytes_y,
                                     in_command.stream_bytes_y);
                });
            } else {
                xdna_flush_cache(base, 1, in_command.bytes_y, in_command.bytes_y);
            }
        } else if (!device.sync_buffer(io_buffer, in_command.offset_y, in_command.bytes_y, error)) {
            return false;
        }
    }
    const double elapsed = xdna_runner_now_ms() - start;
    times.flush_ms += elapsed;
    times.unpack_ms += elapsed;
    return true;
}

bool xdna_runner::run_moe(const xdna_moe_weights & weights,
                          const xdna_moe_chunk *   chunks,
                          uint32_t                 in_chunks,
                          const float *            shared_rows,
                          size_t                   shared_row_stride,
                          uint32_t                 shared_row_count,
                          const uint32_t *         row_indices,
                          const float * const *    row_ptrs,
                          const xdna_moe_row_out * rows_out,
                          xdna_gemm_times &        times,
                          std::string &            error,
                          xdna_moe_command *       kept_command,
                          const xdna_row_norm *    shared_norm,
                          const xdna_gemm_target * targets,
                          uint32_t                 in_targets,
                          const float *            init_src,
                          float *                  init_dst,
                          uint32_t                 init_rows,
                          uint64_t                 init_stride) {
    if (!dev_open || !moe_ready) {
        error = "the mixture-of-experts overlay is not open";
        return false;
    }
    if (broken) {
        error = "a command did not end before: nothing else is sent to the NPU";
        return false;
    }
    if (weights.buffer.map == nullptr) {
        error = "the expert weights are not loaded";
        return false;
    }
    moe_kept               = false;
    double           start = xdna_runner_now_ms();
    xdna_moe_command cmd;
    if (!xdna_moe_command_shape(moe_overlay, weights.matrix, chunks, in_chunks, cmd, error)) {
        return false;
    }
    xdna_buffer & io_buf = moe_io[0];
    if (!ensure(io_buf, XDNA_BUFFER_TYPE_SHARE, cmd.bytes_io, error)) {
        return false;
    }
    times.plan_ms += xdna_runner_now_ms() - start;

    start        = xdna_runner_now_ms();
    uint8_t * io = static_cast<uint8_t *>(io_buf.map);
    xdna_moe_write_parameters(moe_overlay, cmd, io);
    std::atomic<bool> finite(true);
    if (shared_rows != nullptr && row_indices != nullptr && shared_row_count > 0) {
        const uint64_t row_bytes = xdna_moe_row_encoded_bytes(cmd.matrix);
        moe_encoded_scratch.resize(uint64_t(shared_row_count) * row_bytes);
        auto encode_row_fn = [&](uint32_t row) {
            const float * norm_weights = shared_norm != nullptr ? shared_norm->weights : nullptr;
            const float   norm_scale   = shared_norm != nullptr ? shared_norm->scales[row] : 1.0f;
            if (!xdna_moe_encode_row_bfp16(cmd.matrix, shared_rows + size_t(row) * shared_row_stride,
                                           moe_encoded_scratch.data() + uint64_t(row) * row_bytes, norm_weights,
                                           norm_scale)) {
                finite.store(false, std::memory_order_relaxed);
            }
        };
        if (shared_row_count >= 8) {
            workers.for_each(shared_row_count, encode_row_fn);
        } else {
            for (uint32_t r = 0; r < shared_row_count; r++) {
                encode_row_fn(r);
            }
        }
        if (!finite) {
            error = "an input row of the experts has a value that is not finite";
            return false;
        }
        auto pack_chunk_fn = [&](uint32_t chunk) {
            const uint8_t * chunk_rows[24];
            const uint32_t  first = cmd.places[chunk].first_row_y;
            const uint32_t  rows  = cmd.chunks[chunk].rows;
            for (uint32_t m = 0; m < rows; m++) {
                chunk_rows[m] = moe_encoded_scratch.data() + uint64_t(row_indices[first + m]) * row_bytes;
            }
            xdna_moe_write_chunk_encoded_x(moe_overlay, cmd, chunk, chunk_rows, io);
        };
        if (in_chunks >= 8) {
            workers.for_each(in_chunks, pack_chunk_fn);
        } else {
            for (uint32_t c = 0; c < in_chunks; c++) {
                pack_chunk_fn(c);
            }
        }
    } else if (row_ptrs != nullptr) {
        auto pack_chunk_fn = [&](uint32_t chunk) {
            if (!xdna_moe_write_chunk_x(moe_overlay, cmd, chunk, row_ptrs + cmd.places[chunk].first_row_y, io)) {
                finite.store(false, std::memory_order_relaxed);
            }
        };
        if (in_chunks >= 8) {
            workers.for_each(in_chunks, pack_chunk_fn);
        } else {
            for (uint32_t c = 0; c < in_chunks; c++) {
                pack_chunk_fn(c);
            }
        }
        if (!finite) {
            error = "an input row of the experts has a value that is not finite";
            return false;
        }
    } else {
        error = "no input rows given to run_moe";
        return false;
    }
    times.pack_ms += xdna_runner_now_ms() - start;

    if (!submit_moe_command(cmd, io_buf, weights, times, error)) {
        return false;
    }
    if (rows_out == nullptr && targets == nullptr) {
        if (kept_command != nullptr) {
            *kept_command = cmd;
            moe_kept      = true;
        }
        return true;
    }
    if (!flush_moe_y(cmd, io_buf, times, error)) {
        return false;
    }
    start = xdna_runner_now_ms();
    if (targets != nullptr) {
        xdna_moe_read_y_targets(moe_overlay, cmd, io, targets, in_targets, &workers);
    } else {
        xdna_moe_read_y(moe_overlay, cmd, io, rows_out, &workers, init_src, init_dst, init_rows, init_stride);
    }
    times.unpack_ms += xdna_runner_now_ms() - start;
    return true;
}

bool xdna_runner::run_moe_from_kept(const xdna_moe_command & prev_command,
                                    const xdna_moe_weights & weights,
                                    const float *            row_scales,
                                    const xdna_moe_row_out * rows_out,
                                    xdna_gemm_times &        times,
                                    std::string &            error,
                                    const xdna_gemm_target * targets,
                                    uint32_t                 in_targets,
                                    const float *            init_src,
                                    float *                  init_dst,
                                    uint32_t                 init_rows,
                                    uint64_t                 init_stride) {
    if (!dev_open || !moe_ready || !moe_kept) {
        error = "there is no kept mixture-of-experts result to continue from";
        return false;
    }
    if (broken) {
        error = "a command did not end before: nothing else is sent to the NPU";
        return false;
    }
    if (weights.buffer.map == nullptr || (rows_out == nullptr && targets == nullptr)) {
        error = "missing expert weights or outputs in run_moe_from_kept";
        return false;
    }
    moe_kept = false;
    if (!flush_moe_y(prev_command, moe_io[0], times, error)) {
        return false;
    }

    double           start = xdna_runner_now_ms();
    xdna_moe_command cmd;
    if (!xdna_moe_command_shape(moe_overlay, weights.matrix, prev_command.chunks.data(), prev_command.n_chunks, cmd,
                                error)) {
        return false;
    }
    xdna_buffer & io_buf = moe_io[1];
    if (!ensure(io_buf, XDNA_BUFFER_TYPE_SHARE, cmd.bytes_io, error)) {
        return false;
    }
    times.plan_ms += xdna_runner_now_ms() - start;

    start        = xdna_runner_now_ms();
    uint8_t * io = static_cast<uint8_t *>(io_buf.map);
    xdna_moe_write_parameters(moe_overlay, cmd, io);
    if (!xdna_moe_transcode_y_to_x(moe_overlay, prev_command, static_cast<const uint8_t *>(moe_io[0].map), cmd, io,
                                   row_scales, &workers)) {
        error = "the intermediate activations of the experts are not finite";
        return false;
    }
    times.pack_ms += xdna_runner_now_ms() - start;

    if (!submit_moe_command(cmd, io_buf, weights, times, error)) {
        return false;
    }
    if (!flush_moe_y(cmd, io_buf, times, error)) {
        return false;
    }
    start = xdna_runner_now_ms();
    if (targets != nullptr) {
        xdna_moe_read_y_targets(moe_overlay, cmd, io, targets, in_targets, &workers);
    } else {
        xdna_moe_read_y(moe_overlay, cmd, io, rows_out, &workers, init_src, init_dst, init_rows, init_stride);
    }
    times.unpack_ms += xdna_runner_now_ms() - start;
    return true;
}
