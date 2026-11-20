#include "head-scan.hpp"

#include <cstdlib>

// GGML_OP_HEAD_SCAN2: y[r] = sum over 32-value chunks j (group g = j/4 of 128 values) of
//     step_g * dx_j * sum_k code_k * xq_k  +  min_g * sum_k x_k
// with xq = round(x / dx), dx = amax/127 per chunk: the arithmetic of ggml_compute_forward_head_scan2 (CPU).
//
// Layout of a row (ggml_head_scan2_quantize_rows): n/4 bytes of 2-bit codes (value i in byte i/4, bits 2*(i%4)),
// then n/128 half2 (min, step). One sub-group per row, rows strided over the sub-groups. Lane l owns the chunks
// j = l + WARP_SIZE*t of the column: their int8 activations (8 x 4 bytes per chunk), scale and float sum stay in
// registers for all the rows the sub-group scans, so a row costs 8 bytes of codes per chunk from memory (the 16
// lanes of a load read 128 contiguous bytes) plus its 80 bytes of (min, step). A 32-bit code word holds 16 codes;
// (word >> 2s) & 0x03030303 puts codes 4m + s (m = byte) in the four bytes, which dp4a multiplies with the
// activations packed in the same order.
//
// Bytes per row for n = 2560: 640 (codes) + 80 (min, step) = 720; a 248,320-row head is 178.8 MB.

static constexpr int HS_SG_PER_WG = 8;

template <int NT>
static void head_scan2_kernel(const uint8_t * __restrict__ a, const float * __restrict__ x, float * __restrict__ y,
                              const int n, const int64_t n_rows, const size_t row_size, const sycl::nd_item<1> & it) {
    auto sg = it.get_sub_group();
    const int     lane  = (int) sg.get_local_linear_id();
    const int     nch   = n/32;
    const int64_t sg_id = (int64_t) it.get_group(0)*HS_SG_PER_WG + (int64_t) sg.get_group_linear_id();
    const int64_t n_sg  = (int64_t) it.get_group_range(0)*HS_SG_PER_WG;

    int   xp[NT][8];
    float dx[NT];
    float sx[NT];

#pragma unroll
    for (int t = 0; t < NT; ++t) {
        const int j = lane + WARP_SIZE*t;
        dx[t] = 0.0f;
        sx[t] = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            xp[t][k] = 0;
        }
        if (j >= nch) {
            continue;
        }
        const float * xc = x + 32*j;
        float amax = 0.0f;
        float s    = 0.0f;
        for (int k = 0; k < 32; ++k) {
            const float v = xc[k];
            amax = sycl::fmax(amax, sycl::fabs(v));
            s   += v;
        }
        const float d = amax/127.0f;
        dx[t] = d;
        sx[t] = s;
        if (d > 0.0f) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int sft = 0; sft < 4; ++sft) {
                    int packed = 0;
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int q = (int) sycl::round(xc[16*h + 4*m + sft]/d);
                        packed |= (q & 0xff) << (8*m);
                    }
                    xp[t][4*h + sft] = packed;
                }
            }
        }
    }

    for (int64_t r = sg_id; r < n_rows; r += n_sg) {
        const uint8_t     * row = a + r*row_size;
        const uint32_t    * cw  = (const uint32_t *) row;
        const sycl::half2 * prm = (const sycl::half2 *) (row + n/4);

        uint32_t w[NT][2];
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int j = lane + WARP_SIZE*t;
            w[t][0] = j < nch ? cw[2*j + 0] : 0u;
            w[t][1] = j < nch ? cw[2*j + 1] : 0u;
        }

        float acc = 0.0f;
#pragma unroll
        for (int t = 0; t < NT; ++t) {
            const int j = lane + WARP_SIZE*t;
            if (j >= nch) {
                continue;
            }
            const sycl::half2 p  = prm[j >> 2];
            const float       mn = static_cast<float>(p.x());
            const float       st = static_cast<float>(p.y());
            int isum = 0;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
#pragma unroll
                for (int sft = 0; sft < 4; ++sft) {
                    isum = dpct::dp4a((int) ((w[t][h] >> (2*sft)) & 0x03030303u), xp[t][4*h + sft], isum);
                }
            }
            acc += st*(dx[t]*(float) isum) + mn*sx[t];
        }

        acc = warp_reduce_sum<WARP_SIZE>(acc);
        if (lane == 0) {
            y[r] = acc;
        }
    }
}

template <int NT>
static void head_scan2_launch(const uint8_t * a, const float * x, float * y, int n, int64_t n_rows, size_t row_size,
                              int64_t n_wg, dpct::queue_ptr stream) {
    const sycl::range<1> block(HS_SG_PER_WG*WARP_SIZE);
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>(n_wg)*block, block),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            head_scan2_kernel<NT>(a, x, y, n, n_rows, row_size, it);
        });
}

bool ggml_sycl_supports_head_scan2(const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    const int64_t n = ggml_get_op_params_i32(op, 0);
    return a && b && a->type == GGML_TYPE_I8 && b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           ggml_is_contiguous(a) && ggml_is_contiguous(b) && n > 0 && n % 128 == 0 &&
           (n/32 + WARP_SIZE - 1)/WARP_SIZE <= 8;
}

void ggml_sycl_op_head_scan2(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * a = dst->src[0];
    const ggml_tensor * b = dst->src[1];

    const int     n        = ggml_get_op_params_i32(dst, 0);
    const int64_t n_rows   = a->ne[1];
    const int64_t n_cols   = b->ne[1];
    const size_t  row_size = a->nb[1];
    const int     nt       = (n/32 + WARP_SIZE - 1)/WARP_SIZE;

    GGML_ASSERT(ggml_sycl_supports_head_scan2(dst));

    dpct::queue_ptr stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    // GGML_SYCL_HEAD_SCAN_RPS: rows per sub-group (default 16): more rows amortize the activation setup, fewer give
    // more sub-groups in flight
    static const int64_t rps = [] {
        const char * e = getenv("GGML_SYCL_HEAD_SCAN_RPS");
        const int v = e ? atoi(e) : 0;
        return (int64_t) (v > 0 ? v : 16);
    }();
    const int64_t n_sg = (n_rows + rps - 1)/rps;
    const int64_t n_wg = std::max<int64_t>(1, (n_sg + HS_SG_PER_WG - 1)/HS_SG_PER_WG);

    const uint8_t * a_d = (const uint8_t *) a->data;

    for (int64_t c = 0; c < n_cols; ++c) {
        const float * x = (const float *) ((const char *) b->data + c*b->nb[1]);
        float       * y = (float *) ((char *) dst->data + c*dst->nb[1]);
        switch (nt) {
            case 1: head_scan2_launch<1>(a_d, x, y, n, n_rows, row_size, n_wg, stream); break;
            case 2: head_scan2_launch<2>(a_d, x, y, n, n_rows, row_size, n_wg, stream); break;
            case 3: head_scan2_launch<3>(a_d, x, y, n, n_rows, row_size, n_wg, stream); break;
            case 4: head_scan2_launch<4>(a_d, x, y, n, n_rows, row_size, n_wg, stream); break;
            case 5: head_scan2_launch<5>(a_d, x, y, n, n_rows, row_size, n_wg, stream); break;
            case 6: head_scan2_launch<6>(a_d, x, y, n, n_rows, row_size, n_wg, stream); break;
            case 7: head_scan2_launch<7>(a_d, x, y, n, n_rows, row_size, n_wg, stream); break;
            case 8: head_scan2_launch<8>(a_d, x, y, n, n_rows, row_size, n_wg, stream); break;
            default: GGML_ABORT("head_scan2: n = %d too large", n);
        }
    }
}
