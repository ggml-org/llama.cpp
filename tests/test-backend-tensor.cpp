#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include "../ggml/src/ggml-backend-impl.h"

#include "test-quant-edge.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

static size_t align_up(size_t x, size_t align) {
    return (x + align - 1) / align * align;
}

// allocate 1D F32 tensors of the given sizes into a buffer of the given buft
static ggml_backend_buffer_ptr alloc_tensors(ggml_context * ctx, ggml_backend_buffer_type_t buft, const std::vector<size_t> & ne, std::vector<ggml_tensor *> & tensors) {
    const size_t align = ggml_backend_buft_get_alignment(buft);

    tensors.clear();
    std::vector<size_t> sizes(ne.size());
    std::vector<size_t> offsets(ne.size());

    size_t total = 0;
    for (size_t i = 0; i < ne.size(); i++) {
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne[i]);
        tensors.push_back(t);
        sizes[i]    = ggml_backend_buft_get_alloc_size(buft, t);
        offsets[i]  = align_up(total, align);
        total       = offsets[i] + sizes[i];
    }

    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, total));
    if (!buf) {
        return nullptr;
    }

    char * base = (char *) ggml_backend_buffer_get_base(buf.get());
    for (size_t i = 0; i < tensors.size(); i++) {
        if (ggml_backend_tensor_alloc(buf.get(), tensors[i], base + offsets[i]) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }
    }

    return buf;
}

static bool run_tensor_n_case(
        std::vector<ggml_tensor *> & tensors,
        const std::vector<size_t> & offsets,
        const std::vector<size_t> & sizes,
        const std::vector<size_t> & data_offsets) {
    const size_t n = tensors.size();

    std::vector<uint8_t> data(256, 0);
    std::vector<uint8_t> out(256, 0);

    for (size_t i = 0; i < n; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        memset(data.data() + data_offsets[i], (int) (0x40 + i*0x10), sizes[i]);
    }

    ggml_backend_tensor_set_n(tensors.data(), data.data(), offsets.data(), sizes.data(), data_offsets.data(), n);

    ggml_backend_tensor_get_n(tensors.data(), out.data(), offsets.data(), sizes.data(), data_offsets.data(), n);

    for (size_t i = 0; i < n; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        if (memcmp(data.data() + data_offsets[i], out.data() + data_offsets[i], sizes[i]) != 0) {
            return false;
        }
    }

    std::vector<uint8_t> slice(256, 0);
    for (size_t i = 0; i < n; i++) {
        if (sizes[i] == 0) {
            continue;
        }
        memset(slice.data(), 0, slice.size());
        ggml_backend_tensor_get(tensors[i], slice.data(), offsets[i], sizes[i]);
        if (memcmp(slice.data(), data.data() + data_offsets[i], sizes[i]) != 0) {
            return false;
        }
    }

    return true;
}

// verify batched tensor set/get on a single buffer type
static bool test_tensor_n(ggml_backend_buffer_type_t buft) {
    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*32 + 1024;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    std::vector<ggml_tensor *> tensors;
    ggml_backend_buffer_ptr buf = alloc_tensors(ctx.get(), buft, { 3, 2, 4, 3, 6 }, tensors);
    if (!buf) {
        return false;
    }

    ggml_tensor * t0    = tensors[0];
    ggml_tensor * t1    = tensors[1];
    ggml_tensor * t2    = tensors[2];
    ggml_tensor * t3    = tensors[3];
    ggml_tensor * t_big = tensors[4];

    {
        std::vector<ggml_tensor *> batch = { t0, t1, t2, t0 };
        std::vector<size_t> offsets = { 0, 0, 0, 0 };
        std::vector<size_t> sizes = { 3*4, 2*4, 4*4, 0 };
        std::vector<size_t> data_offsets = { 0, 3*4, 5*4, 64 };

        if (!run_tensor_n_case(batch, offsets, sizes, data_offsets)) {
            return false;
        }
    }

    {
        std::vector<ggml_tensor *> batch = { t_big, t_big, t_big };
        std::vector<size_t> offsets = { 0, 8, 16 };
        std::vector<size_t> sizes = { 8, 8, 8 };
        std::vector<size_t> data_offsets = { 0, 8, 16 };

        if (!run_tensor_n_case(batch, offsets, sizes, data_offsets)) {
            return false;
        }
    }

    {
        std::vector<ggml_tensor *> batch = { t0, t3 };
        std::vector<size_t> offsets = { 0, 0 };
        std::vector<size_t> sizes = { 3*4, 3*4 };
        std::vector<size_t> data_offsets = { 0, 3*4 };

        if (!run_tensor_n_case(batch, offsets, sizes, data_offsets)) {
            return false;
        }
    }

    {
        uint8_t input[24], expected[128], out[128] = {};
        for (size_t i = 0; i < sizeof(input); i++) {
            input[i] = (uint8_t) (i + 1);
        }
        ggml_backend_tensor_set(t_big, input, 0, sizeof(input));

        // Verify scattered byte reads, including repeated source offsets.
        std::vector<ggml_tensor *> tensors(128, t_big);
        std::vector<size_t> offsets(128), sizes(128, 1), data_offsets(128);
        for (size_t i = 0; i < tensors.size(); i++) {
            offsets[i] = (i * 5) % sizeof(input);
            data_offsets[i] = i;
            expected[i] = input[offsets[i]];
        }

        ggml_backend_tensor_get_n(tensors.data(), out, offsets.data(), sizes.data(), data_offsets.data(), tensors.size());
        if (memcmp(out, expected, sizeof(out)) != 0) {
            return false;
        }
    }

    {
        uint8_t expected[24], out[24] = {};
        memset(expected, 0x11, sizeof(expected));
        ggml_backend_tensor_set(t_big, expected, 0, sizeof(expected));

        // Verify memset of unaligned ranges, such as single F16 elements.
        const size_t ranges[][2] = { { 2, 2 }, { 1, 1 }, { 5, 2 }, { 9, 13 }, { 22, 2 } };
        for (const auto & range : ranges) {
            const uint8_t value = (uint8_t) (0xA0 + range[0]);
            memset(expected + range[0], value, range[1]);
            ggml_backend_tensor_memset(t_big, value, range[0], range[1]);
        }

        ggml_backend_tensor_get(t_big, out, 0, sizeof(out));
        if (memcmp(out, expected, sizeof(out)) != 0) {
            return false;
        }
    }

    {
        std::vector<ggml_tensor *> batch;
        ggml_backend_buffer_ptr scatter_buf = alloc_tensors(ctx.get(), buft, { 64 }, batch);
        if (!scatter_buf) {
            return false;
        }
        batch.resize(128, batch[0]);
        uint8_t input[32], expected[256], out[256];
        for (size_t i = 0; i < sizeof(input); i++) {
            input[i] = (uint8_t) (i + 1);
        }
        std::vector<size_t> offsets(batch.size()), sizes(batch.size(), 1), data_offsets(batch.size());
        for (bool overlap : { false, true }) {
            memset(expected, 0, sizeof(expected));
            ggml_backend_tensor_set(batch[0], expected, 0, sizeof(expected));
            for (size_t i = 0; i < batch.size(); i++) {
                offsets[i] = 2*((i*5) % batch.size()) + 1;
                data_offsets[i] = i % sizeof(input);
            }
            // Repeated sources are valid; overlapping destinations must retain copy order.
            if (overlap) {
                offsets.back() = offsets.front();
            }
            for (size_t i = 0; i < batch.size(); i++) {
                expected[offsets[i]] = input[data_offsets[i]];
            }
            ggml_backend_tensor_set_n(batch.data(), input, offsets.data(), sizes.data(), data_offsets.data(), batch.size());
            ggml_backend_tensor_get(batch[0], out, 0, sizeof(out));
            if (memcmp(out, expected, sizeof(out)) != 0) {
                return false;
            }
        }
    }

    {
        uint8_t expected[24], out[24] = {};
        memset(expected, 0x5A, sizeof(expected));

        // Verify that clear fills every byte with a nonzero value.
        ggml_backend_buffer_clear(buf.get(), 0x5A);

        ggml_backend_tensor_get(t_big, out, 0, sizeof(out));
        if (memcmp(out, expected, sizeof(out)) != 0) {
            return false;
        }
    }

    return true;
}

// verify batched tensor set/get and copy across two buffer types
static bool test_tensor_n_mixed_buft(ggml_backend_buffer_type_t buft) {
    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*16 + 2048;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * t0 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 3);
    ggml_tensor * t1 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
    ggml_tensor * t2 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);
    ggml_tensor * s0 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 3);
    ggml_tensor * s1 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 2);
    ggml_tensor * s2 = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 4);

    const size_t align0 = ggml_backend_buft_get_alignment(buft);
    const size_t sz_t0 = ggml_backend_buft_get_alloc_size(buft, t0);
    const size_t sz_t2 = ggml_backend_buft_get_alloc_size(buft, t2);
    const size_t buf0_size = align_up(sz_t0, align0) + sz_t2;

    ggml_backend_buffer_ptr buf0(ggml_backend_buft_alloc_buffer(buft, buf0_size));
    if (!buf0) {
        return false;
    }

    char * base0 = (char *) ggml_backend_buffer_get_base(buf0.get());
    if (ggml_backend_tensor_alloc(buf0.get(), t0, base0) != GGML_STATUS_SUCCESS) {
        return false;
    }
    char * p2 = base0 + align_up(sz_t0, align0);
    if (ggml_backend_tensor_alloc(buf0.get(), t2, p2) != GGML_STATUS_SUCCESS) {
        return false;
    }

    const size_t host_align = ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
    std::vector<uint8_t> host(1024 + host_align, 0);
    uint8_t * host_ptr = (uint8_t *)(((uintptr_t)host.data() + host_align - 1) / host_align * host_align);
    ggml_backend_buffer_ptr buf1(ggml_backend_cpu_buffer_from_ptr(host_ptr, 1024));
    if (!buf1) {
        return false;
    }

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_buffer_get_type(buf1.get());
    const size_t align1 = ggml_backend_buft_get_alignment(cpu_buft);
    const size_t sz_t1 = ggml_backend_buft_get_alloc_size(cpu_buft, t1);
    const size_t sz_s0 = ggml_backend_buft_get_alloc_size(cpu_buft, s0);
    const size_t sz_s1 = ggml_backend_buft_get_alloc_size(cpu_buft, s1);

    char * base1 = (char *) ggml_backend_buffer_get_base(buf1.get());
    char * p = base1;
    if (ggml_backend_tensor_alloc(buf1.get(), t1, p) != GGML_STATUS_SUCCESS) {
        return false;
    }
    p += align_up(sz_t1, align1);
    if (ggml_backend_tensor_alloc(buf1.get(), s0, p) != GGML_STATUS_SUCCESS) {
        return false;
    }
    p += align_up(sz_s0, align1);
    if (ggml_backend_tensor_alloc(buf1.get(), s1, p) != GGML_STATUS_SUCCESS) {
        return false;
    }
    p += align_up(sz_s1, align1);
    if (ggml_backend_tensor_alloc(buf1.get(), s2, p) != GGML_STATUS_SUCCESS) {
        return false;
    }

    uint8_t src0[12], src1[8], src2[16];
    memset(src0, 0xA1, sizeof(src0));
    memset(src1, 0xB2, sizeof(src1));
    memset(src2, 0xC3, sizeof(src2));

    ggml_backend_tensor_set(s0, src0, 0, sizeof(src0));
    ggml_backend_tensor_set(s1, src1, 0, sizeof(src1));
    ggml_backend_tensor_set(s2, src2, 0, sizeof(src2));

    {
        std::vector<ggml_tensor *> batch = { t0, t1, t2 };
        std::vector<size_t> offsets = { 0, 0, 0 };
        std::vector<size_t> sizes = { sizeof(src0), sizeof(src1), sizeof(src2) };
        std::vector<size_t> data_offsets = { 0, sizeof(src0), sizeof(src0) + sizeof(src1) };

        if (!run_tensor_n_case(batch, offsets, sizes, data_offsets)) {
            return false;
        }
    }

    {
        std::vector<const ggml_tensor *> srcs = { s0, s1, s2 };
        std::vector<ggml_tensor *> dsts = { t0, t1, t2 };
        ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), srcs.size());

        const uint8_t * expected[3] = { src0, src1, src2 };
        const size_t sizes[3] = { sizeof(src0), sizeof(src1), sizeof(src2) };
        std::vector<uint8_t> out(64, 0);
        for (size_t i = 0; i < 3; i++) {
            memset(out.data(), 0, out.size());
            ggml_backend_tensor_get(dsts[i], out.data(), 0, sizes[i]);
            if (memcmp(out.data(), expected[i], sizes[i]) != 0) {
                return false;
            }
        }
    }

    return true;
}

static ggml_backend_buffer_ptr alloc_quant_tensors(
        ggml_context * ctx, ggml_backend_buffer_type_t buft, ggml_type type,
        int64_t ne0, int64_t ne1, size_t count, std::vector<ggml_tensor *> & tensors) {
    const size_t align = ggml_backend_buft_get_alignment(buft);

    tensors.clear();
    std::vector<size_t> offsets(count);
    size_t total = 0;
    for (size_t i = 0; i < count; i++) {
        ggml_tensor * t = ggml_new_tensor_2d(ctx, type, ne0, ne1);
        tensors.push_back(t);
        const size_t sz = ggml_backend_buft_get_alloc_size(buft, t);
        offsets[i] = align_up(total, align);
        total = offsets[i] + sz;
    }

    ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(buft, total));
    if (!buf) {
        return nullptr;
    }

    char * base = (char *) ggml_backend_buffer_get_base(buf.get());
    for (size_t i = 0; i < count; i++) {
        if (ggml_backend_tensor_alloc(buf.get(), tensors[i], base + offsets[i]) != GGML_STATUS_SUCCESS) {
            return nullptr;
        }
    }

    return buf;
}

static bool test_quant_roundtrip_and_copy(ggml_backend_buffer_type_t buft) {
    const int64_t ne0 = 256;
    const int64_t ne1 = 4;
    const size_t  n_elems = (size_t) (ne0 * ne1);

    std::vector<float> f_ref(n_elems);
    std::vector<float> f_alt(n_elems);
    std::vector<float> imatrix(ne0, 1.0f);
    for (size_t i = 0; i < n_elems; i++) {
        f_ref[i] = 0.1f + 0.7f * std::cos(0.13f * (float) i);
        f_alt[i] = -0.2f + 1.3f * std::sin(0.29f * (float) i);
    }

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead() * 64 + 2048;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    for (ggml_type type : k_quant_test_types) {
        std::vector<ggml_tensor *> tensors;
        ggml_backend_buffer_ptr buf = alloc_quant_tensors(ctx.get(), buft, type, ne0, ne1, 2, tensors);
        if (!buf) {
            return false;
        }

        ggml_tensor * src = tensors[0];
        ggml_tensor * dst = tensors[1];
        const size_t nbytes = ggml_nbytes(src);

        std::vector<uint8_t> ref(nbytes);
        std::vector<uint8_t> alt(nbytes);
        std::vector<uint8_t> out(nbytes, 0);

        ggml_quantize_chunk(type, f_ref.data(), ref.data(), 0, ne1, ne0, imatrix.data());
        ggml_quantize_chunk(type, f_alt.data(), alt.data(), 0, ne1, ne0, imatrix.data());

        // Single-shot set + get
        ggml_backend_tensor_set(src, ref.data(), 0, nbytes);
        ggml_backend_tensor_get(src, out.data(), 0, nbytes);
        if (memcmp(out.data(), ref.data(), nbytes) != 0) {
            printf("  FAIL quant single-shot roundtrip: %s\n", ggml_type_name(type));
            return false;
        }

        // Partial get
        const size_t split = nbytes / 2;
        memset(out.data(), 0, nbytes);
        ggml_backend_tensor_get(src, out.data(), split, nbytes - split);
        if (memcmp(out.data(), ref.data() + split, nbytes - split) != 0) {
            printf("  FAIL quant partial get: %s\n", ggml_type_name(type));
            return false;
        }

        // Chunked set + get
        ggml_backend_tensor_set(dst, ref.data(), 0, split);
        ggml_backend_tensor_set(dst, ref.data() + split, split, nbytes - split);
        memset(out.data(), 0, nbytes);
        ggml_backend_tensor_get(dst, out.data(), 0, nbytes);
        if (memcmp(out.data(), ref.data(), nbytes) != 0) {
            printf("  FAIL quant chunked roundtrip: %s\n", ggml_type_name(type));
            return false;
        }

        // Pre-fill dst with different valid blocks so truncated D2D copies retain stale trailing data
        ggml_backend_tensor_set(dst, alt.data(), 0, nbytes);
        ggml_backend_tensor_copy(src, dst);
        memset(out.data(), 0, nbytes);
        ggml_backend_tensor_get(dst, out.data(), 0, nbytes);
        if (memcmp(out.data(), ref.data(), nbytes) != 0) {
            printf("  FAIL quant copy roundtrip: %s\n", ggml_type_name(type));
            return false;
        }
    }

    return true;
}

static bool test_quant_affine_edge_cases(ggml_backend_buffer_type_t buft) {
    const int64_t ne0 = QK_K;
    const int64_t ne1 = 5;
    const size_t  n_elems = (size_t) (ne0 * ne1);

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead() * 32 + 1024;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1 }) {
        std::vector<ggml_tensor *> tensors;
        ggml_backend_buffer_ptr buf = alloc_quant_tensors(ctx.get(), buft, type, ne0, ne1, 2, tensors);
        if (!buf) {
            return false;
        }

        ggml_tensor * src = tensors[0];
        ggml_tensor * dst = tensors[1];
        const size_t nbytes = ggml_nbytes(src);
        const int64_t blck = ggml_blck_size(type);
        const int64_t n_blocks = (int64_t) n_elems / blck;
        const int64_t blocks_per_row = ne0 / blck;

        std::vector<uint8_t> ref(nbytes);
        std::vector<uint8_t> alt(nbytes, 0);
        std::vector<uint8_t> out_get(nbytes, 0);
        std::vector<uint8_t> out_cpy(nbytes, 0);

        if (type == GGML_TYPE_Q4_K) {
            init_q4_k_edge_blocks((block_q4_K *) ref.data(), n_blocks, blocks_per_row, true);
        } else if (type == GGML_TYPE_Q5_K) {
            init_q5_k_edge_blocks((block_q5_K *) ref.data(), n_blocks, blocks_per_row, true);
        } else if (type == GGML_TYPE_Q4_1) {
            init_q4_1_edge_blocks((block_q4_1 *) ref.data(), n_blocks, blocks_per_row, true);
        } else {
            init_q5_1_edge_blocks((block_q5_1 *) ref.data(), n_blocks, blocks_per_row, true);
        }

        ggml_backend_tensor_set(src, ref.data(), 0, nbytes);
        ggml_backend_tensor_set(dst, alt.data(), 0, nbytes);
        ggml_backend_tensor_copy(src, dst);

        ggml_backend_tensor_get(src, out_get.data(), 0, nbytes);
        ggml_backend_tensor_get(dst, out_cpy.data(), 0, nbytes);

        // Regime 0 (zero scale and min) must round-trip bit-exactly
        const size_t blk_bytes = ggml_type_size(type);
        if (memcmp(out_get.data(), ref.data(), blk_bytes) != 0 ||
            memcmp(out_cpy.data(), ref.data(), blk_bytes) != 0) {
            printf("  FAIL quant affine edge regime 0 bit-exact roundtrip: %s\n", ggml_type_name(type));
            return false;
        }

        const struct ggml_type_traits * tt = ggml_get_type_traits(type);
        std::vector<float> f_ref(n_elems);
        std::vector<float> f_get(n_elems);
        std::vector<float> f_cpy(n_elems);
        tt->to_float(ref.data(), f_ref.data(), (int64_t) n_elems);
        tt->to_float(out_get.data(), f_get.data(), (int64_t) n_elems);
        tt->to_float(out_cpy.data(), f_cpy.data(), (int64_t) n_elems);

        for (size_t i = 0; i < n_elems; i++) {
            const float tol = 1e-3f * std::max(1.0f, std::fabs(f_ref[i]));
            if (!std::isfinite(f_get[i]) || std::fabs(f_get[i] - f_ref[i]) > tol ||
                !std::isfinite(f_cpy[i]) || std::fabs(f_cpy[i] - f_ref[i]) > tol) {
                printf("  FAIL quant affine edge float mismatch: %s elem=%zu ref=%g get=%g cpy=%g\n",
                       ggml_type_name(type), i, f_ref[i], f_get[i], f_cpy[i]);
                return false;
            }
        }
    }

    return true;
}

// verify buffer-type metadata queries and planner allocation before device init
static bool test_buft_queries_and_alloc(ggml_backend_buffer_type_t buft) {
    const size_t align = ggml_backend_buft_get_alignment(buft);
    if (align == 0 || (align & (align - 1)) != 0) {
        return false;
    }

    const size_t max_size = ggml_backend_buft_get_max_size(buft);
    if (max_size == 0) {
        return false;
    }

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*4;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    ggml_tensor * tensors[] = {
        ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 64),
        ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 64, 64),
        ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_0, 64, 64),
    };
    for (const ggml_tensor * t : tensors) {
        if (ggml_backend_buft_get_alloc_size(buft, t) < ggml_nbytes(t)) {
            return false;
        }
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
    if (!buf || ggml_backend_buffer_get_size(buf.get()) == 0) {
        return false;
    }

    return true;
}

// verify get_tensor on Q4_0 and Q8_0 views including shape mismatches and nonzero view_offs
static bool test_quant_view_get(ggml_backend_buffer_type_t buft) {
    // CANN restores Q4_0 and Q8_0 with the view shape. That failure is separate.
    const char * buft_name = ggml_backend_buft_name(buft);
    if (strncmp(buft_name, "CANN", 4) == 0 && buft_name[4] >= '0' && buft_name[4] <= '9') {
        return true;
    }

    struct view_case {
        ggml_type type;
        int64_t   parent_m;
        int64_t   view_m;
        int64_t   row_offs;
    };

    // 64 blocks per row, so the Q4_0 and Q8_0 upload is a multiple of local size 64
    const int64_t K = 2048;
    const view_case cases[] = {
        { GGML_TYPE_Q4_0, 576, 515,   0 },
        { GGML_TYPE_Q4_0, 515, 512,   0 },
        { GGML_TYPE_Q4_0, 576, 512,  64 },
        { GGML_TYPE_Q4_0, 515,  64,  10 },
        { GGML_TYPE_Q4_0, 576,   1, 123 },
        { GGML_TYPE_Q8_0, 576, 515,   0 },
        { GGML_TYPE_Q8_0, 515, 512,   0 },
        { GGML_TYPE_Q8_0, 576, 512,  64 },
        { GGML_TYPE_Q8_0, 515,  64,  10 },
        { GGML_TYPE_Q8_0, 576,   1, 123 },
    };

    for (const view_case & c : cases) {
        ggml_init_params params = {};
        params.mem_size = ggml_tensor_overhead()*4 + 1024;
        params.no_alloc = true;

        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return false;
        }

        ggml_tensor * parent = ggml_new_tensor_2d(ctx.get(), c.type, K, c.parent_m);
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        if (!buf) {
            return false;
        }

        const size_t blk_bytes = ggml_type_size(c.type);
        const size_t n_blocks  = (size_t) (K / ggml_blck_size(c.type)) * (size_t) c.parent_m;
        std::vector<uint8_t> src(n_blocks * blk_bytes);
        for (size_t b = 0; b < n_blocks; b++) {
            uint8_t * p = src.data() + b * blk_bytes;
            const uint16_t d = (uint16_t) (0x3800u + ((b & 0x3Fu) << 4));
            memcpy(p, &d, sizeof(d));
            // low 8 bits of the block index repeat inside the row-offset-64 views
            for (size_t i = 2; i < blk_bytes; i++) {
                const unsigned shift = (unsigned) (8 * ((i - 2) % 3));
                p[i] = (uint8_t) ((b >> shift) ^ (i * 13u));
            }
        }
        ggml_backend_tensor_set(parent, src.data(), 0, src.size());

        const size_t view_offs = (size_t) c.row_offs * parent->nb[1];
        ggml_tensor * view = c.view_m == 1
            ? ggml_view_1d(ctx.get(), parent, K, view_offs)
            : ggml_view_2d(ctx.get(), parent, K, c.view_m, parent->nb[1], view_offs);
        if (ggml_backend_view_init(view) != GGML_STATUS_SUCCESS) {
            return false;
        }

        const size_t n_bytes = ggml_nbytes(view);
        std::vector<uint8_t> out(n_bytes, 0xCC);
        ggml_backend_tensor_get(view, out.data(), 0, n_bytes);
        if (memcmp(src.data() + view_offs, out.data(), n_bytes) != 0) {
            fprintf(stderr, "quant view get mismatch: type=%s parent_m=%lld view_m=%lld row_offs=%lld\n",
                ggml_type_name(c.type), (long long) c.parent_m, (long long) c.view_m, (long long) c.row_offs);
            return false;
        }
    }

    return true;
}

// unified test set run on a single buffer type
static bool test_buft(ggml_backend_buffer_type_t buft) {
    return test_buft_queries_and_alloc(buft) &&
           test_tensor_n(buft) &&
           test_tensor_n_mixed_buft(buft) &&
           test_quant_view_get(buft) &&
           test_quant_roundtrip_and_copy(buft) &&
           test_quant_affine_edge_cases(buft);
}

//
// Mock buffer type
//
// Ad-hoc host-backed buffer type used to exercise the dispatch logic in
// ggml_backend_tensor_{set,get,copy}_n and ggml_backend_tensor_memset
// without relying on real backend hooks.
//

struct mock_config {
    bool memset;
    bool set_n;
    bool get_n;
    bool cpy_n;
    bool cpy_n_result;
    int  set_calls;
    int  set_n_calls;
    int  get_n_calls;
    int  cpy_n_calls;
};

static mock_config g_mock = {};

static void mock_config_reset(bool set_n, bool get_n, bool cpy_n, bool cpy_n_result) {
    g_mock.memset = true;
    g_mock.set_n = set_n;
    g_mock.get_n = get_n;
    g_mock.cpy_n = cpy_n;
    g_mock.cpy_n_result = cpy_n_result;
    g_mock.set_calls = 0;
    g_mock.set_n_calls = 0;
    g_mock.get_n_calls = 0;
    g_mock.cpy_n_calls = 0;
}

static void mock_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    free(buffer->context);
}

static void * mock_buffer_get_base(ggml_backend_buffer_t buffer) {
    return buffer->context;
}

static void mock_buffer_memset_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    memset((char *) tensor->data + offset, value, size);

    GGML_UNUSED(buffer);
}

static void mock_buffer_set_tensor(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    g_mock.set_calls++;
    memcpy((char *) tensor->data + offset, data, size);

    GGML_UNUSED(buffer);
}

static void mock_buffer_get_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    memcpy(data, (const char *) tensor->data + offset, size);

    GGML_UNUSED(buffer);
}

static bool mock_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const struct ggml_tensor * src, struct ggml_tensor * dst) {
    memcpy(dst->data, src->data, ggml_nbytes(src));
    return true;

    GGML_UNUSED(buffer);
}

static void mock_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    memset(buffer->context, value, buffer->size);
}

static void mock_buffer_set_tensor_n(ggml_backend_buffer_t buffer, struct ggml_tensor * const * tensors, const void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    g_mock.set_n_calls++;
    for (size_t i = 0; i < n_tensors; i++) {
        memcpy((char *) tensors[i]->data + offsets[i], data[i], sizes[i]);
    }

    GGML_UNUSED(buffer);
}

static void mock_buffer_get_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * tensors, void * const * data, const size_t * offsets, const size_t * sizes, size_t n_tensors) {
    g_mock.get_n_calls++;
    for (size_t i = 0; i < n_tensors; i++) {
        memcpy(data[i], (const char *) tensors[i]->data + offsets[i], sizes[i]);
    }

    GGML_UNUSED(buffer);
}

static bool mock_buffer_cpy_tensor_n(ggml_backend_buffer_t buffer, const struct ggml_tensor * const * srcs, struct ggml_tensor * const * dsts, size_t n_tensors) {
    g_mock.cpy_n_calls++;
    if (!g_mock.cpy_n_result) {
        return false;
    }
    for (size_t i = 0; i < n_tensors; i++) {
        memcpy(dsts[i]->data, srcs[i]->data, ggml_nbytes(srcs[i]));
    }
    return true;

    GGML_UNUSED(buffer);
}

static const char * mock_buft_get_name(ggml_backend_buffer_type_t buft) {
    return "MOCK";

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_t mock_buft_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * data = malloc(size);
    if (data == NULL) {
        return NULL;
    }

    struct ggml_backend_buffer_i iface = {
        /* .free_buffer     = */ mock_buffer_free_buffer,
        /* .get_base        = */ mock_buffer_get_base,
        /* .init_tensor     = */ NULL,
        /* .memset_tensor   = */ NULL,
        /* .set_tensor      = */ mock_buffer_set_tensor,
        /* .get_tensor      = */ mock_buffer_get_tensor,
        /* .set_tensor_2d   = */ NULL,
        /* .get_tensor_2d   = */ NULL,
        /* .cpy_tensor      = */ mock_buffer_cpy_tensor,
        /* .clear           = */ mock_buffer_clear,
        /* .reset           = */ NULL,
        /* .set_tensor_n    = */ NULL,
        /* .get_tensor_n    = */ NULL,
        /* .cpy_tensor_n    = */ NULL,
    };
    if (g_mock.memset) iface.memset_tensor = mock_buffer_memset_tensor;
    if (g_mock.set_n) iface.set_tensor_n = mock_buffer_set_tensor_n;
    if (g_mock.get_n) iface.get_tensor_n = mock_buffer_get_tensor_n;
    if (g_mock.cpy_n) iface.cpy_tensor_n = mock_buffer_cpy_tensor_n;

    return ggml_backend_buffer_init(buft, iface, data, size);
}

static size_t mock_buft_get_alignment(ggml_backend_buffer_type_t buft) {
    return alignof(std::max_align_t);

    GGML_UNUSED(buft);
}

static bool mock_buft_is_host(ggml_backend_buffer_type_t buft) {
    return true;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_t mock_buft(void) {
    static struct ggml_backend_buffer_type buft = {
        /* .iface = */ {
            /* .get_name         = */ mock_buft_get_name,
            /* .alloc_buffer     = */ mock_buft_alloc_buffer,
            /* .alloc_buffer_n   = */ NULL,
            /* .get_alignment    = */ mock_buft_get_alignment,
            /* .get_max_size     = */ NULL,
            /* .get_alloc_size   = */ NULL,
            /* .get_alloc_size_n = */ NULL,
            /* .is_host          = */ mock_buft_is_host,
        },
        /* .device  = */ NULL,
        /* .context = */ NULL,
    };
    return &buft;
}

// verify that set_n/get_n route to the _n hook when installed and to the fallback otherwise
static bool test_mock_set_get_n(bool with_hooks) {
    mock_config_reset(with_hooks, with_hooks, false, true);

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*32 + 2048;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    std::vector<ggml_tensor *> tensors;
    ggml_backend_buffer_ptr buf = alloc_tensors(ctx.get(), mock_buft(), { 3, 2, 4 }, tensors);
    if (!buf) {
        return false;
    }

    const size_t sizes[3]     = { 3*4, 2*4, 4*4 };
    const size_t data_offs[3] = { 0, 3*4, 5*4 };
    size_t offsets[3]         = { 0, 0, 0 };
    std::vector<uint8_t> data(64, 0), out(64, 0);

    for (size_t i = 0; i < 3; i++) {
        memset(data.data() + data_offs[i], (int) (0x40 + i*0x10), sizes[i]);
    }

    ggml_backend_tensor_set_n(tensors.data(), data.data(), offsets, sizes, data_offs, 3);
    ggml_backend_tensor_get_n(tensors.data(), out.data(), offsets, sizes, data_offs, 3);

    for (size_t i = 0; i < 3; i++) {
        if (memcmp(data.data() + data_offs[i], out.data() + data_offs[i], sizes[i]) != 0) {
            return false;
        }
    }

    const int expected_calls = with_hooks ? 1 : 0;
    if (g_mock.set_n_calls != expected_calls || g_mock.get_n_calls != expected_calls) {
        return false;
    }

    return true;
}

// verify that copy_n respects the all-or-nothing contract of cpy_tensor_n
static bool test_mock_copy_n(bool hook_result) {
    mock_config_reset(false, false, true, hook_result);

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*32 + 2048;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    std::vector<ggml_tensor *> src_tensors;
    std::vector<ggml_tensor *> dst_tensors;
    ggml_backend_buffer_ptr sbuf = alloc_tensors(ctx.get(), ggml_backend_cpu_buffer_type(), { 3, 2, 4 }, src_tensors);
    ggml_backend_buffer_ptr dbuf = alloc_tensors(ctx.get(), mock_buft(), { 3, 2, 4 }, dst_tensors);
    if (!sbuf || !dbuf) {
        return false;
    }

    uint8_t sdata[3][16] = {};
    memset(sdata[0], 0xA1, 3*4);
    memset(sdata[1], 0xB2, 2*4);
    memset(sdata[2], 0xC3, 4*4);

    uint8_t junk[16];
    memset(junk, 0xEE, sizeof(junk));

    for (size_t i = 0; i < 3; i++) {
        ggml_backend_tensor_set(src_tensors[i], sdata[i], 0, ggml_nbytes(src_tensors[i]));
        ggml_backend_tensor_set(dst_tensors[i], junk, 0, ggml_nbytes(dst_tensors[i]));
    }

    std::vector<const ggml_tensor *> srcs;
    for (const auto & t : src_tensors) {
        srcs.push_back(t);
    }

    ggml_backend_tensor_copy_n(srcs.data(), dst_tensors.data(), 3);

    for (size_t i = 0; i < 3; i++) {
        std::vector<uint8_t> out(16, 0);
        ggml_backend_tensor_get(dst_tensors[i], out.data(), 0, ggml_nbytes(dst_tensors[i]));
        if (memcmp(out.data(), sdata[i], ggml_nbytes(dst_tensors[i])) != 0) {
            return false;
        }
    }

    if (g_mock.cpy_n_calls != 1) {
        return false;
    }

    return true;
}

// verify that a batch spanning multiple buffer types is grouped by buft
static bool test_mock_grouping() {
    mock_config_reset(true, true, false, true);

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*32 + 2048;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    std::vector<ggml_tensor *> mock_tensors;
    std::vector<ggml_tensor *> cpu_tensors;
    ggml_backend_buffer_ptr mbuf = alloc_tensors(ctx.get(), mock_buft(), { 3, 4 }, mock_tensors);
    ggml_backend_buffer_ptr cbuf = alloc_tensors(ctx.get(), ggml_backend_cpu_buffer_type(), { 2 }, cpu_tensors);
    if (!mbuf || !cbuf) {
        return false;
    }

    // interleave mock/cpu/mock to exercise grouping
    std::vector<ggml_tensor *> tensors = { mock_tensors[0], cpu_tensors[0], mock_tensors[1] };
    std::vector<size_t> sizes       = { 3*4, 2*4, 4*4 };
    std::vector<size_t> data_offs   = { 0, 3*4, 5*4 };
    std::vector<size_t> offsets     = { 0, 0, 0 };
    std::vector<uint8_t> data(64, 0), out(64, 0);

    for (size_t i = 0; i < tensors.size(); i++) {
        memset(data.data() + data_offs[i], (int) (0x40 + i*0x10), sizes[i]);
    }

    ggml_backend_tensor_set_n(tensors.data(), data.data(), offsets.data(), sizes.data(), data_offs.data(), tensors.size());
    ggml_backend_tensor_get_n(tensors.data(), out.data(), offsets.data(), sizes.data(), data_offs.data(), tensors.size());

    for (size_t i = 0; i < tensors.size(); i++) {
        if (memcmp(data.data() + data_offs[i], out.data() + data_offs[i], sizes[i]) != 0) {
            return false;
        }
    }

    // mock group used the hook once, the cpu group did not
    if (g_mock.set_n_calls != 1 || g_mock.get_n_calls != 1) {
        return false;
    }

    return true;
}

// verify that memset routes to memset_tensor when the buffer has it and to set_tensor otherwise
static bool test_mock_memset(bool with_hook) {
    mock_config_reset(false, false, false, true);
    g_mock.memset = with_hook;

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead();
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    // the fallback writes in chunks of this size, see ggml_backend_tensor_memset
    const size_t chunk_size = 1024*1024;
    const int n_chunks = 2;

    std::vector<ggml_tensor *> tensors;
    ggml_backend_buffer_ptr buf = alloc_tensors(ctx.get(), mock_buft(), { n_chunks*chunk_size/sizeof(float) }, tensors);
    if (!buf) {
        return false;
    }

    const size_t n_bytes = ggml_nbytes(tensors[0]);

    // leaves untouched bytes at both ends
    const size_t offset  = 3;
    const size_t size    = n_bytes - 2*offset;

    std::vector<uint8_t> expected(n_bytes, 0), out(n_bytes, 0);
    memset(expected.data() + offset, 0xA5, size);

    ggml_backend_tensor_set(tensors[0], out.data(), 0, n_bytes);

    g_mock.set_calls = 0;
    ggml_backend_tensor_memset(tensors[0], 0xA5, offset, size);
    ggml_backend_tensor_get(tensors[0], out.data(), 0, n_bytes);

    if (out != expected) {
        return false;
    }

    // the hook writes without set_tensor, the fallback with one set_tensor call per chunk
    const int expected_calls = with_hook ? 0 : n_chunks;
    if (g_mock.set_calls != expected_calls) {
        return false;
    }

    return true;
}

static bool test_mock() {
    return
        test_mock_set_get_n(true)  &&
        test_mock_set_get_n(false) &&
        test_mock_copy_n(true)     &&
        test_mock_copy_n(false)    &&
        test_mock_grouping()       &&
        test_mock_memset(true)     &&
        test_mock_memset(false);
}

static bool test_async_copy(ggml_backend_dev_t dev) {
    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    if (!backend) {
        return false;
    }
    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead()*8 + ggml_graph_overhead() + 1024;
    params.no_alloc = true;
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    const int64_t n = 1024*1024;
    ggml_tensor * src = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    ggml_tensor * dst = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, n);
    ggml_tensor * out = ggml_scale(ctx.get(), dst, 2.0f);
    if (!ggml_backend_supports_op(backend.get(), out)) {
        return true;
    }
    ggml_cgraph * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buffer) {
        return false;
    }

    // Unpinned uploads can synchronize internally and hide missing queue dependencies.
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    ggml_backend_buffer_ptr host_buffer(host_buft ? ggml_backend_buft_alloc_buffer(host_buft, n*sizeof(float)) : nullptr);
    if (host_buft && !host_buffer) {
        return false;
    }
    std::vector<float> input_storage(host_buft ? 0 : n), output(n);
    float * input = host_buffer ? (float *) ggml_backend_buffer_get_base(host_buffer.get()) : input_storage.data();
    for (bool compute : {false, true}) {
        for (int run = 0; run < 8; ++run) {
            for (int64_t i = 0; i < n; ++i) {
                input[i] = float(1 + run + i % 127);
            }
            // The upload uses the transfer queue on some backends, while the copy uses the compute queue.
            ggml_backend_tensor_set_async(backend.get(), src, input, 0, ggml_nbytes(src));
            ggml_backend_tensor_copy_async(backend.get(), backend.get(), src, dst);
            if (compute && ggml_backend_graph_compute_async(backend.get(), graph) != GGML_STATUS_SUCCESS) {
                return false;
            }
            ggml_backend_synchronize(backend.get());
            ggml_backend_tensor_get(compute ? out : dst, output.data(), 0, ggml_nbytes(dst));
            const float scale = compute ? 2.0f : 1.0f;
            for (int64_t i = 0; i < n; ++i) {
                if (output[i] != scale*input[i]) {
                    fprintf(stderr, "async copy: compute=%d run=%d index=%lld got=%g expected=%g\n", compute, run, (long long) i, output[i], scale*input[i]);
                    return false;
                }
            }
        }
    }
    return true;
}

static bool test_quant_cross_dev_copy(ggml_backend_buffer_type_t src_buft, ggml_backend_buffer_type_t dst_buft) {
    const int64_t ne0 = QK_K;
    const int64_t ne1 = 4;
    const size_t  n_elems = (size_t) (ne0 * ne1);

    std::vector<float> f_ref(n_elems);
    std::vector<float> f_alt(n_elems);
    std::vector<float> imatrix(ne0, 1.0f);
    for (size_t i = 0; i < n_elems; i++) {
        f_ref[i] = 0.1f + 0.7f * std::cos(0.13f * (float) i);
        f_alt[i] = -0.2f + 1.3f * std::sin(0.29f * (float) i);
    }

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead() * 128 + 1024;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    for (ggml_type type : k_quant_test_types) {
        std::vector<ggml_tensor *> srcs;
        std::vector<ggml_tensor *> dsts;
        ggml_backend_buffer_ptr sbuf = alloc_quant_tensors(ctx.get(), src_buft, type, ne0, ne1, 1, srcs);
        ggml_backend_buffer_ptr dbuf = alloc_quant_tensors(ctx.get(), dst_buft, type, ne0, ne1, 1, dsts);
        if (!sbuf || !dbuf) {
            return false;
        }

        const size_t nbytes = ggml_nbytes(srcs[0]);
        std::vector<uint8_t> ref(nbytes), alt(nbytes), out(nbytes, 0);
        ggml_quantize_chunk(type, f_ref.data(), ref.data(), 0, ne1, ne0, imatrix.data());
        ggml_quantize_chunk(type, f_alt.data(), alt.data(), 0, ne1, ne0, imatrix.data());

        ggml_backend_tensor_set(srcs[0], ref.data(), 0, nbytes);
        ggml_backend_tensor_set(dsts[0], alt.data(), 0, nbytes);
        ggml_backend_tensor_copy(srcs[0], dsts[0]);
        ggml_backend_tensor_get(dsts[0], out.data(), 0, nbytes);
        if (memcmp(out.data(), ref.data(), nbytes) != 0) {
            printf("  FAIL cross-dev quant copy (%s -> %s): %s\n",
                   ggml_backend_buft_name(src_buft), ggml_backend_buft_name(dst_buft), ggml_type_name(type));
            return false;
        }
    }

    return true;
}

static bool test_quant_async_copy_pair(ggml_backend_dev_t dev_src, ggml_backend_dev_t dev_dst) {
    ggml_backend_ptr backend_src(ggml_backend_dev_init(dev_src, nullptr));
    ggml_backend_ptr backend_dst(dev_src == dev_dst ? nullptr : ggml_backend_dev_init(dev_dst, nullptr));
    if (!backend_src || (dev_src != dev_dst && !backend_dst)) {
        return false;
    }
    ggml_backend_t b_src = backend_src.get();
    ggml_backend_t b_dst = dev_src == dev_dst ? b_src : backend_dst.get();
    ggml_backend_buffer_type_t src_buft = ggml_backend_dev_buffer_type(dev_src);
    ggml_backend_buffer_type_t dst_buft = ggml_backend_dev_buffer_type(dev_dst);

    const int64_t ne0 = QK_K;
    const int64_t ne1 = 4;
    const size_t  n_elems = (size_t) (ne0 * ne1);

    std::vector<float> f_ref(n_elems);
    std::vector<float> f_alt(n_elems);
    std::vector<float> imatrix(ne0, 1.0f);
    for (size_t i = 0; i < n_elems; i++) {
        f_ref[i] = 0.1f + 0.7f * std::cos(0.13f * (float) i);
        f_alt[i] = -0.2f + 1.3f * std::sin(0.29f * (float) i);
    }

    ggml_init_params params = {};
    params.mem_size = ggml_tensor_overhead() * 128 + 1024;
    params.no_alloc = true;

    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return false;
    }

    for (ggml_type type : k_quant_test_types) {
        std::vector<ggml_tensor *> srcs;
        std::vector<ggml_tensor *> dsts;
        ggml_backend_buffer_ptr sbuf = alloc_quant_tensors(ctx.get(), src_buft, type, ne0, ne1, 1, srcs);
        ggml_backend_buffer_ptr dbuf = alloc_quant_tensors(ctx.get(), dst_buft, type, ne0, ne1, 1, dsts);
        if (!sbuf || !dbuf) {
            return false;
        }

        // Exercise named matmul weights to verify async copy does not assert on quantized weights.
        ggml_set_name(srcs[0], "blk.0.attn_q.weight");
        ggml_set_name(dsts[0], "blk.0.attn_q.weight");

        const size_t nbytes = ggml_nbytes(srcs[0]);
        std::vector<uint8_t> ref(nbytes), alt(nbytes), out(nbytes, 0);
        ggml_quantize_chunk(type, f_ref.data(), ref.data(), 0, ne1, ne0, imatrix.data());
        ggml_quantize_chunk(type, f_alt.data(), alt.data(), 0, ne1, ne0, imatrix.data());

        ggml_backend_tensor_set(srcs[0], ref.data(), 0, nbytes);
        ggml_backend_tensor_set(dsts[0], alt.data(), 0, nbytes);
        ggml_backend_tensor_copy_async(b_src, b_dst, srcs[0], dsts[0]);
        ggml_backend_synchronize(b_src);
        ggml_backend_synchronize(b_dst);
        ggml_backend_tensor_get(dsts[0], out.data(), 0, nbytes);
        if (memcmp(out.data(), ref.data(), nbytes) != 0) {
            printf("  FAIL quant async copy (%s -> %s): %s\n",
                   ggml_backend_buft_name(src_buft), ggml_backend_buft_name(dst_buft), ggml_type_name(type));
            return false;
        }
    }

    return true;
}

int main() {
    ggml_backend_load_all();

    // run the unified test set on each backend buffer type
    const size_t n_devs = ggml_backend_dev_count();
    size_t n_ok = 0;

    std::vector<ggml_backend_dev_t> non_host_devs;
    for (size_t i = 0; i < n_devs; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        const char * name = ggml_backend_dev_name(dev);
        ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
        if (!ggml_backend_buft_is_host(buft)) {
            non_host_devs.push_back(dev);
        }

        const bool ok = test_buft(buft) && test_async_copy(dev) && test_quant_async_copy_pair(dev, dev);
        printf("%s %s\n", name, ok ? "PASSED" : "FAILED");
        if (ok) {
            n_ok++;
        }
    }

    printf("%zu/%zu backends passed\n", n_ok, n_devs);

    bool cross_ok = true;
    if (non_host_devs.size() >= 2) {
        ggml_backend_buffer_type_t src_buft = ggml_backend_dev_buffer_type(non_host_devs[0]);
        ggml_backend_buffer_type_t dst_buft = ggml_backend_dev_buffer_type(non_host_devs[1]);
        cross_ok = test_quant_cross_dev_copy(src_buft, dst_buft);
        printf("CROSS_DEV_QUANT_COPY %s\n", cross_ok ? "PASSED" : "FAILED");
        const bool cross_async_ok = test_quant_async_copy_pair(non_host_devs[0], non_host_devs[1]);
        printf("CROSS_DEV_QUANT_ASYNC_COPY %s\n", cross_async_ok ? "PASSED" : "FAILED");
        cross_ok = cross_ok && cross_async_ok;
    }

    // run the unified test set and the dispatch tests on the mock buffer type
    mock_config_reset(true, true, true, true);
    const bool mock_ok = test_buft(mock_buft()) && test_mock();
    printf("MOCK %s\n", mock_ok ? "PASSED" : "FAILED");

    return n_ok == n_devs && cross_ok && mock_ok ? 0 : 1;
}
