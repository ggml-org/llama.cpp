#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "mmvq.hpp"

#include "ggml.h"
#include "common.hpp"
#include "element_wise.hpp"
#include "quants.hpp"
#include "vecdotq.hpp"

#ifdef GGML_SYCL_MMVQ_HAS_XMX
#    include "esimd.hpp"
#endif // GGML_SYCL_MMVQ_HAS_XMX

// vec_dot_q_sycl_t adapters for the IQ vec_dots that take their codebook tables as extra
// arguments: bind the constant tables here (as vec_dot_iq2_s_q8_1 / vec_dot_iq1_m_q8_1 already do
// internally) so they can be used as template arguments of mul_mat_vec_q_moe.
static __dpct_inline__ float vec_dot_iq2_xxs_q8_1_moe(const void * __restrict__ vbq,
                                                      const block_q8_1 * __restrict__ bq8_1,
                                                      const int & iqs) {
    return vec_dot_iq2_xxs_q8_1(vbq, bq8_1, iqs, iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs);
}

static __dpct_inline__ float vec_dot_iq2_xs_q8_1_moe(const void * __restrict__ vbq,
                                                     const block_q8_1 * __restrict__ bq8_1,
                                                     const int & iqs) {
    return vec_dot_iq2_xs_q8_1(vbq, bq8_1, iqs, iq2xs_grid);
}

static __dpct_inline__ float vec_dot_iq3_xxs_q8_1_moe(const void * __restrict__ vbq,
                                                      const block_q8_1 * __restrict__ bq8_1,
                                                      const int & iqs) {
    return vec_dot_iq3_xxs_q8_1(vbq, bq8_1, iqs, iq3xxs_grid);
}

static __dpct_inline__ float vec_dot_iq3_s_q8_1_moe(const void * __restrict__ vbq,
                                                    const block_q8_1 * __restrict__ bq8_1,
                                                    const int & iqs) {
    return vec_dot_iq3_s_q8_1(vbq, bq8_1, iqs, iq3s_grid);
}

static __dpct_inline__ float vec_dot_iq1_s_q8_1_moe(const void * __restrict__ vbq,
                                                    const block_q8_1 * __restrict__ bq8_1,
                                                    const int & iqs) {
    return vec_dot_iq1_s_q8_1(vbq, bq8_1, iqs, iq1s_grid_gpu);
}

// Minimum weight-row count at which the Q4_K multi-column MMVQ kernel handles two output rows per
// subgroup (rows_per_sg == 2) instead of one, when ncols_dst == 2.
//
// Pairing rows lets a subgroup load each activation block once and apply it to two rows, at the cost
// of halving the number of subgroups in the launch. With only two destination columns there is too
// little work per row to hide that loss of parallelism, so pairing only pays off once there are
// enough rows to keep the device occupied. This is a measured performance crossover, not a
// correctness or hardware limit - both variants compute the same result for any nrows.
//
// Derived on Intel Arc Pro B70 with `test-backend-ops perf -o MUL_MAT` (Q4_K, ncols_dst == 2),
// sweeping nrows over 5120..6912 at ncols 17408 and 19968: one row per subgroup was up to 9% faster
// below the crossover, two rows per subgroup 8-15% faster above it, and the crossover fell inside
// (6144, 6272] for both ncols with no measurable ncols dependence. A later 32-row granularity sweep
// narrowed it to (6144, 6176], so 6272 is a conservative gate rather than the exact crossover.
// ncols_dst >= 3 amortizes the activation loads over more columns and is faster with two rows at
// every row count, so it does not consult this threshold.
static constexpr int Q4_K_MMVQ_ROW_PAIR_MIN_NROWS = 6272;

// Running-sum budget per work-item for the Q4_K multi-column kernels (GGML_SYCL_MMVQ_MAX_ACC, default 6; 0 = off).
// Measured on an Arc A770 (m=4096, k=14336, us/run): 3 cols x 2 rows 156, 4 x 2 607, 5 x 1 243, 8 x 1 2060: past
// ~6 sums the kernel spills. Within the budget a launch uses one row per sub-group, larger ones are split by columns.
static int ggml_sycl_mmvq_max_acc() {
    static const int v = [] {
        const char * e = getenv("GGML_SYCL_MMVQ_MAX_ACC");
        return e ? atoi(e) : 6;
    }();
    return v;
}

template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_reorder(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                                  const int ncols, const int nrows, const sycl::nd_item<3> & nd_item) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const auto sg           = nd_item.get_sub_group();
    const int  sg_range     = sg.get_group_linear_range();
    const int  workgroup_id = nd_item.get_group_linear_id();
    const int  sg_id        = sg.get_group_linear_id();
    const int  row          = workgroup_id * sg_range + sg_id;

    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum = 0.0f;
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int ibx = row * blocks_per_row + i;  // x block index

        const auto         bx_offset      = block_type::get_block_offset(ibx, nblocks);
        const auto         d_offset       = block_type::get_d_offset(nrows, ncols, ibx);
        // Y block index that aligns with ibx
        const int iby = i * block_type::block_to_q8_1_ratio();
        const int8_t* q8_1_quant_ptr = (const int8_t*)vy + iby * QK8_1;
        const sycl::half2* q8_1_ds_ptr = (const sycl::half2*)((const char*)vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            // x block quant index when casting the quants to int
            const int iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);

            partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
        }
    }

    auto sum = sycl::reduce_over_group(nd_item.get_sub_group(), partial_sum, std::plus<>());

    if (sg.leader()) {
        dst[row] = sum;
    }
}

// With has_fusion, `vgate` is a second weight matrix sharing vx's shape, stride and reorder
// layout: one pass computes both row dot products and the epilogue writes glu(gate, up).
template <typename reorder_vec_dot_q_sycl, int ncols_dst, bool has_fusion = false, int rows_per_sg = 1,
          bool shared_weights = reorder_vec_dot_shared_weights<reorder_vec_dot_q_sycl::gtype>::value>
static void mul_mat_vec_q_reorder_ncols(const void * __restrict__ vx, const void * __restrict__ vgate,
                                        const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                                        const int nrows, const int stride_col_y_bytes, const int stride_col_dst,
                                        const ggml_glu_op glu_op, const sycl::nd_item<3> & nd_item) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const auto sg           = nd_item.get_sub_group();
    const int  sg_range     = sg.get_group_linear_range();
    const int  workgroup_id = nd_item.get_group_linear_id();
    const int  sg_id        = sg.get_group_linear_id();
    const int  row0         = (workgroup_id * sg_range + sg_id) * rows_per_sg;

    // row is sub-group uniform, so this retires whole sub-groups and the collectives below
    // stay convergent
    if (row0 >= nrows) {
        return;
    }

    static_assert(rows_per_sg == 1 ||
                  reorder_vec_dot_shared_activations<reorder_vec_dot_q_sycl::gtype>::value);

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum[ncols_dst][rows_per_sg] = {};
    // sized 1 rather than 0 when unused: zero-length arrays are not standard C++, and the
    // array is dead and eliminated in that case
    [[maybe_unused]] float partial_gate[has_fusion ? ncols_dst : 1][has_fusion ? rows_per_sg : 1] = {};
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int  iby       = i * block_type::block_to_q8_1_ratio();

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);

            if constexpr (rows_per_sg > 1) {
                typename reorder_vec_dot_q_sycl::weights wx[rows_per_sg];
                [[maybe_unused]] typename reorder_vec_dot_q_sycl::weights wg[rows_per_sg];
#pragma unroll
                for (int r = 0; r < rows_per_sg; ++r) {
                    const int row = sycl::min(row0 + r, nrows - 1);
                    const int ibx = row * blocks_per_row + i;
                    const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                    const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                    wx[r] = reorder_vec_dot_q_sycl::load(vx, bx_offset, d_offset, iqs);
                    if constexpr (has_fusion) {
                        wg[r] = reorder_vec_dot_q_sycl::load(vgate, bx_offset, d_offset, iqs);
                    }
                }
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                    const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                    const sycl::half2 * q8_1_ds_ptr =
                        (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));
                    const auto a = reorder_vec_dot_q_sycl::load_activations(q8_1_quant_ptr, q8_1_ds_ptr, iqs);
#pragma unroll
                    for (int r = 0; r < rows_per_sg; ++r) {
                        partial_sum[j][r] += reorder_vec_dot_q_sycl::apply(wx[r], a);
                        if constexpr (has_fusion) {
                            partial_gate[j][r] += reorder_vec_dot_q_sycl::apply(wg[r], a);
                        }
                    }
                }
            } else if constexpr (shared_weights) {
                const int ibx = row0 * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
                const auto wx = reorder_vec_dot_q_sycl::load(vx, bx_offset, d_offset, iqs);
                if constexpr (has_fusion) {
                    const auto wg = reorder_vec_dot_q_sycl::load(vgate, bx_offset, d_offset, iqs);

#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                        const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                        const sycl::half2 * q8_1_ds_ptr =
                            (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                        // up and gate share the activation, so load it once and apply it twice
                        const auto a = reorder_vec_dot_q_sycl::load_activations(q8_1_quant_ptr, q8_1_ds_ptr, iqs);

                        partial_sum[j][0] += reorder_vec_dot_q_sycl::apply(wx, a);
                        partial_gate[j][0] += reorder_vec_dot_q_sycl::apply(wg, a);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
                        const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                        const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                        const sycl::half2 * q8_1_ds_ptr =
                            (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                        partial_sum[j][0] += reorder_vec_dot_q_sycl::dot(wx, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    }
                }
            } else {
                const int ibx = row0 * blocks_per_row + i;
                const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
                const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    const char        * vy_j           = (const char *) vy + j * stride_col_y_bytes;
                    const int8_t      * q8_1_quant_ptr = (const int8_t *) vy_j + iby * QK8_1;
                    const sycl::half2 * q8_1_ds_ptr =
                        (const sycl::half2 *) (vy_j + ncols + iby * sizeof(sycl::half2));

                    partial_sum[j][0] +=
                        reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);

                    if constexpr (has_fusion) {
                        partial_gate[j][0] +=
                            reorder_vec_dot_q_sycl()(vgate, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
                    }
                }
            }
        }
    }

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int r = 0; r < rows_per_sg; ++r) {
            float sum = sycl::reduce_over_group(nd_item.get_sub_group(), partial_sum[j][r], std::plus<>());

            if constexpr (has_fusion) {
                const float gate = sycl::reduce_over_group(nd_item.get_sub_group(), partial_gate[j][r], std::plus<>());

                // uniform across the launch; the launcher only instantiates SWIGLU and GEGLU
                sum *= glu_op == GGML_GLU_OP_SWIGLU ? op_silu(gate) : op_gelu(gate);
            }

            if (sg.leader() && row0 + r < nrows) {
                dst[j * stride_col_dst + row0 + r] = sum;
            }
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void mul_mat_vec_q(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                          const int ncols, const int nrows, const sycl::nd_item<3> & item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int     blocks_per_row  = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;  // Ensuring blocks_per_warp > 0

    assert(blocks_per_warp > 0);

    // partial sum for each thread
    float tmp = 0.0f;

    const block_q_t *  x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int ibx = row * blocks_per_row + i;  // x block index

        const int iby = i * (qk / QK8_1);          // y block index that aligns with ibx

        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) %
                                          (qi / vdr));  // x block quant index when casting the quants to int

            tmp += vec_dot_q_sycl(&x[ibx], &y[iby], iqs);
        }
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr,
          vec_dot_q_sycl_t vec_dot_q_sycl, int ncols_dst>
static void mul_mat_vec_q_ncols(
        const void * __restrict__ vx,
        const void * __restrict__ vy,
        float * __restrict__ dst,
        const int ncols,
        const int nrows,
        const int stride_col_y,
        const int stride_col_dst,
        const sycl::nd_item<3> & item_ct1) {

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1)
                  + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;

    // partial sums: one per output column
    float tmp[ncols_dst] = {0.0f};

    const block_q_t  * x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr);
         i < blocks_per_row;
         i += blocks_per_warp) {

        const int ibx = row * blocks_per_row + i;
        const int iby = i * (qk / QK8_1);

        // read weight block once, dot against all columns
        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));

#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                tmp[j] += vec_dot_q_sycl(&x[ibx], &y[j * stride_col_y + iby], iqs);
            }
        }
    }

    // reduce within subgroup
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmp[j] += dpct::permute_sub_group_by_xor(
                item_ct1.get_sub_group(), tmp[j], mask);
        }
    }

    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            dst[j * stride_col_dst + row] = tmp[j];
        }
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl, int assert_qk>
static void launch_mul_mat_vec_q(const void * vx, const void * vy, float * dst,
                                 const int ncols, const int nrows, const int ncols_dst,
                                 const int stride_col_y, const int stride_col_dst,
                                 dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % assert_qk == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);

    const auto launch = [&](auto ncols_tag) {
        constexpr int N = decltype(ncols_tag)::value;
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 if constexpr (N == 1) {
                                     mul_mat_vec_q<qk, qi, block_q_t, vdr, vec_dot_q_sycl>(
                                         vx, vy, dst, ncols, nrows, item_ct1);
                                 } else {
                                     mul_mat_vec_q_ncols<qk, qi, block_q_t, vdr, vec_dot_q_sycl, N>(
                                         vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, item_ct1);
                                 }
                             });
        });
    };

    switch (ncols_dst) {
        case 1: launch(std::integral_constant<int, 1>{}); break;
        case 2: launch(std::integral_constant<int, 2>{}); break;
        case 3: launch(std::integral_constant<int, 3>{}); break;
        case 4: launch(std::integral_constant<int, 4>{}); break;
        case 5: launch(std::integral_constant<int, 5>{}); break;
        case 6: launch(std::integral_constant<int, 6>{}); break;
        case 7: launch(std::integral_constant<int, 7>{}); break;
        case 8: launch(std::integral_constant<int, 8>{}); break;
        default: GGML_ABORT("unsupported ncols_dst=%d", ncols_dst);
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_xxs_q8_1(const void *__restrict__ vx,
                                       const void *__restrict__ vy,
                                       float *__restrict__ dst, const int ncols,
                                       const int nrows,
                                       const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);

// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_xxs_q8_1(&x[ibx], &y[iby], iqs, iq2xxs_grid, ksigns_iq2xs, kmask_iq2xs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_xs_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_xs_q8_1(&x[ibx], &y[iby], iqs, iq2xs_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq2_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq2_s_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq3_xxs_q8_1(const void *__restrict__ vx,
                                       const void *__restrict__ vy,
                                       float *__restrict__ dst, const int ncols,
                                       const int nrows,
                                       const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq3_xxs_q8_1(&x[ibx], &y[iby], iqs, iq3xxs_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static __dpct_inline__ float vec_dot_iq3_s_q8_1_adapter(
        const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & iqs) {
    return vec_dot_iq3_s_q8_1(vbq, bq8_1, iqs, iq3s_grid);
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq3_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq3_s_q8_1(&x[ibx], &y[iby], iqs, iq3s_grid);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq1_s_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq1_s_q8_1(&x[ibx], &y[iby], iqs, iq1s_grid_gpu);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq1_m_q8_1(const void *__restrict__ vx,
                                     const void *__restrict__ vy,
                                     float *__restrict__ dst, const int ncols,
                                     const int nrows,
                                     const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq1_m_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq4_nl_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq4_nl_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}


template <int qk, int qi, typename block_q_t, int vdr>
static void mul_mat_vec_q_iq4_xs_q8_1(const void *__restrict__ vx,
                                      const void *__restrict__ vy,
                                      float *__restrict__ dst, const int ncols,
                                      const int nrows,
                                      const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) +
                    item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    const int blocks_per_row = ncols / qk;
    const int blocks_per_warp = vdr * WARP_SIZE / qi;
    assert(blocks_per_warp>0);
// partial sum for each thread
    float tmp = 0.0f;

    const block_q_t  * x = (const block_q_t  *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row;
         i += blocks_per_warp) {
        const int ibx = row*blocks_per_row + i; // x block index

        const int iby = i * (qk/QK8_1); // y block index that aligns with ibx

        const int iqs =
            vdr *
            (item_ct1.get_local_id(2) %
             (qi / vdr)); // x block quant index when casting the quants to int

        tmp += vec_dot_iq4_xs_q8_1(&x[ibx], &y[iby], iqs);
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

static void reorder_mul_mat_vec_q4_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_0 == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_0 == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_0>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q4_0_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q4_0_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_0 reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q4_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1, QK4_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1, QK4_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q4_1_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK4_0, QI4_1, block_q4_1,
                                      VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1, QK4_1>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_1_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_1 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK4_0, QI4_1, block_q4_1,
                                      VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1, QK4_1>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_mxfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                        dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1, QK_MXFP4>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for MXFP4 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1, QK_MXFP4>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_nvfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                        dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1, QK_NVFP4>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for NVFP4 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1, QK_NVFP4>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q5_0_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK5_0, QI5_0, block_q5_0,
                                      VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1, QK5_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK5_0, QI5_0, block_q5_0,
                                      VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1, QK5_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q5_1_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK5_1, QI5_1, block_q5_1,
                                      VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1, QK5_1>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_1_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_1 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK5_1, QI5_1, block_q5_1,
                                      VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1, QK5_1>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}

// GGML_SYCL_Q8_0_SPLITROW=1: one work-group per row (few rows, long rows), whole blocks per work-item
template <int WG>
static void reorder_mul_mat_vec_q8_0_q8_1_splitrow(const void * vx, const void * vy, float * dst, const int ncols,
                                                   const int nrows, dpct::queue_ptr stream) {
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) nrows * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            const int          row            = it.get_group(0);
            const int          tid            = it.get_local_id(0);
            const int          blocks_per_row = ncols / QK8_0;
            const int8_t *     xq             = (const int8_t *) vx + (size_t) row * ncols;
            const sycl::half * xd = (const sycl::half *) ((const char *) vx + (size_t) ncols * nrows) +
                                    (size_t) row * blocks_per_row;
            const int8_t *      yq = (const int8_t *) vy;
            const sycl::half2 * yd = (const sycl::half2 *) ((const char *) vy + ncols);
            float               acc = 0.0f;
            for (int b = tid; b < blocks_per_row; b += WG) {
                const sycl::int4 * xp = (const sycl::int4 *) (xq + (size_t) b * QK8_0);
                const sycl::int4 * yp = (const sycl::int4 *) (yq + (size_t) b * QK8_0);
                const sycl::int4   x0 = xp[0], x1 = xp[1];
                const sycl::int4   y0 = yp[0], y1 = yp[1];
                int                sumi = 0;
                sumi = dpct::dp4a(x0.x(), y0.x(), sumi);
                sumi = dpct::dp4a(x0.y(), y0.y(), sumi);
                sumi = dpct::dp4a(x0.z(), y0.z(), sumi);
                sumi = dpct::dp4a(x0.w(), y0.w(), sumi);
                sumi = dpct::dp4a(x1.x(), y1.x(), sumi);
                sumi = dpct::dp4a(x1.y(), y1.y(), sumi);
                sumi = dpct::dp4a(x1.z(), y1.z(), sumi);
                sumi = dpct::dp4a(x1.w(), y1.w(), sumi);
                acc += static_cast<float>(xd[b]) * static_cast<float>(yd[b][0]) * sumi;
            }
            const float sum = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (tid == 0) {
                dst[row] = sum;
            }
        });
}

static bool ggml_sycl_q8_0_splitrow_ok(const void * vx, const void * vy, const int ncols, const int nrows) {
    static const bool on = [] { const char * e = getenv("GGML_SYCL_Q8_0_SPLITROW"); return e && atoi(e) != 0; }();
    return on && nrows < 2048 && ncols >= 2048 && ncols % QK8_0 == 0 && ((uintptr_t) vx % 16) == 0 &&
           ((uintptr_t) vy % 16) == 0;
}

static void reorder_mul_mat_vec_q8_0_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    if (g_ggml_sycl_mmvq_wide) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q_reorder<reorder_vec_dot_q8_0_wide>(vx, vy, dst, ncols, nrows, nd_item);
                             });
        });
        return;
    }

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK8_0 == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q8_0_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q8_0_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q8_0 reorder multi-col MMVQ", ncols_dst);
    }
}

// MXFP4 reorder GEMV. Only MoE expert slices are reordered (opt_for_reorder_id); these dense entry
// points serve per-expert ggml_sycl_mul_mat calls from multi-token MUL_MAT_ID after that reorder.
static void reorder_mul_mat_vec_mxfp4_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                                const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_MXFP4 == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(vx, vy, dst, ncols, nrows,
                                                                                            nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_MXFP4 == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_mxfp4_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_mxfp4_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for MXFP4 reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q8_0_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK8_0, QI8_0, block_q8_0,
                                      VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1, QK8_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q8_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK8_0, QI8_0, block_q8_0,
                                      VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1, QK8_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q1_0_q8_1_sycl(const void * vx, const void * vy,
                                       float * dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK1_0, QI1_0, block_q1_0,
                              VDR_Q1_0_Q8_1_MMVQ, vec_dot_q1_0_q8_1, QK1_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q1_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q1_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK1_0, QI1_0, block_q1_0,
                              VDR_Q1_0_Q8_1_MMVQ, vec_dot_q1_0_q8_1, QK1_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q2_0_q8_1_sycl(const void * vx, const void * vy,
                                       float * dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK2_0, QI2_0, block_q2_0,
                              VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1, QK2_0>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q2_0 multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK2_0, QI2_0, block_q2_0,
                              VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1, QK2_0>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void mul_mat_vec_q2_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI2_K, block_q2_K,
                                      VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q2_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q2_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI2_K, block_q2_K,
                                      VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q2_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q2_K>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q2_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q2_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q2_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q3_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI3_K, block_q3_K,
                                      VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void reorder_mul_mat_vec_q3_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q3_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q3_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q3_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q3_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q3_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI3_K, block_q3_K,
                                      VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}



static void mul_mat_vec_q4_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI4_K, block_q4_K,
                                      VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q4_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q4_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI4_K, block_q4_K,
                                      VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


// Q4_K GEMV v2 (GGML_SYCL_Q4K_V2=1; fa27-speed). The v1 kernels give each lane 8 bytes of codes per step and load
// the activations again per column with 4-byte loads, so on the A770 they are load-issue bound: 2 columns or the
// fused gate/up cost about twice one column. Here each lane takes 64 contiguous weights of its row per step (32 bytes
// of codes = one Q4_K sub-block pair) and the 64 matching activation bytes: a step is 2 + 4 wide loads and 16 dp4a
// per column, and 16 lanes cover 1024 weights. One sub-group per row; with glu, the gate row shares the activations.
static int ggml_sycl_q4k_v2() {
    static const int v = [] { const char * e = getenv("GGML_SYCL_Q4K_V2"); return e ? atoi(e) : 0; }();
    return v;
}

struct q4k_v2_unit {
    int   q[8];      // 32 bytes of codes: low nibbles = sub-block 2g, high nibbles = sub-block 2g+1
    float sc_lo, m_lo, sc_hi, m_hi;
    float d, dmin;
};

__dpct_inline__ static q4k_v2_unit q4k_v2_load(const uint8_t * __restrict__ base, const size_t scales_off,
                                               const size_t dm_off, const int ib, const int g) {
    q4k_v2_unit u;
    const sycl::vec<int, 4> * qp = (const sycl::vec<int, 4> *) (base + (size_t) ib * (QK_K / 2) + 32 * g);
    const sycl::vec<int, 4>   q0 = qp[0];
    const sycl::vec<int, 4>   q1 = qp[1];
    u.q[0] = q0[0]; u.q[1] = q0[1]; u.q[2] = q0[2]; u.q[3] = q0[3];
    u.q[4] = q1[0]; u.q[5] = q1[1]; u.q[6] = q1[2]; u.q[7] = q1[3];

    const uint32_t * sp = (const uint32_t *) (base + scales_off + (size_t) ib * K_SCALE_SIZE);
    const uint32_t   s0 = sp[0], s1 = sp[1], s2 = sp[2];
    auto byte = [&](int i) -> uint32_t {
        const uint32_t w = i < 4 ? s0 : (i < 8 ? s1 : s2);
        return (w >> (8 * (i & 3))) & 0xFF;
    };
    // get_scale_min_k4 for sub-blocks j = 2g and 2g + 1
    auto scale_min = [&](int j, float & sc, float & m) {
        if (j < 4) {
            sc = (float) (byte(j) & 63);
            m  = (float) (byte(j + 4) & 63);
        } else {
            sc = (float) ((byte(j + 4) & 0xF) | ((byte(j - 4) >> 6) << 4));
            m  = (float) ((byte(j + 4) >> 4) | ((byte(j) >> 6) << 4));
        }
    };
    scale_min(2 * g, u.sc_lo, u.m_lo);
    scale_min(2 * g + 1, u.sc_hi, u.m_hi);

    const sycl::half2 dm = *(const sycl::half2 *) (base + dm_off + (size_t) ib * sizeof(sycl::half2));
    u.d    = (float) dm[0];
    u.dmin = (float) dm[1];
    return u;
}

// one unit against one column's activations: a[0..7] = q8 block 2g (low), a[8..15] = q8 block 2g+1 (high)
__dpct_inline__ static float q4k_v2_dot(const q4k_v2_unit & u, const int * a, const int s_lo, const int s_hi,
                                        const float d8_lo, const float d8_hi) {
    int dlo = 0, dhi = 0;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        dlo = ggml_sycl_dp4a(u.q[t] & 0x0F0F0F0F, a[t], dlo);
        dhi = ggml_sycl_dp4a((u.q[t] >> 4) & 0x0F0F0F0F, a[8 + t], dhi);
    }
    return u.d * (d8_lo * u.sc_lo * (float) dlo + d8_hi * u.sc_hi * (float) dhi) -
           u.dmin * (d8_lo * u.m_lo * (float) s_lo + d8_hi * u.m_hi * (float) s_hi);
}

// as q4k_v2_dot, with the activation block sums given as floats (d8 * sum of the block)
__dpct_inline__ static float q4k_v2_dot_presum(const q4k_v2_unit & u, const int * a, const float fs_lo, const float fs_hi,
                                               const float d8_lo, const float d8_hi) {
    int dlo = 0, dhi = 0;
#pragma unroll
    for (int t = 0; t < 8; ++t) {
        dlo = ggml_sycl_dp4a(u.q[t] & 0x0F0F0F0F, a[t], dlo);
        dhi = ggml_sycl_dp4a((u.q[t] >> 4) & 0x0F0F0F0F, a[8 + t], dhi);
    }
    return u.d * (d8_lo * u.sc_lo * (float) dlo + d8_hi * u.sc_hi * (float) dhi) -
           u.dmin * (u.m_lo * fs_lo + u.m_hi * fs_hi);
}

template <int ncols_dst, bool glu, bool presum>
static void mul_mat_vec_q4_k_v2(const void * __restrict__ vx, const void * __restrict__ vgate,
                                const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                                const int nrows, const int stride_col_y_bytes, const int stride_col_dst,
                                const ggml_glu_op glu_op, const sycl::nd_item<3> & nd_item) {
    const auto sg   = nd_item.get_sub_group();
    const int  lane = sg.get_local_linear_id();
    const int  row  = nd_item.get_group_linear_id() * sg.get_group_linear_range() + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }
    const int    blocks_per_row = ncols / QK_K;
    const size_t nblocks        = (size_t) nrows * blocks_per_row;
    const size_t scales_off     = nblocks * (QK_K / 2);
    const size_t dm_off         = scales_off + nblocks * K_SCALE_SIZE;
    const int    g              = lane % 4;

    float acc[ncols_dst];
    [[maybe_unused]] float accg[glu ? ncols_dst : 1];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        acc[c] = 0.0f;
        if constexpr (glu) {
            accg[c] = 0.0f;
        }
    }

    for (int b = lane / 4; b < blocks_per_row; b += WARP_SIZE / 4) {
        const int ib = row * blocks_per_row + b;
        const q4k_v2_unit wu = q4k_v2_load((const uint8_t *) vx, scales_off, dm_off, ib, g);
        [[maybe_unused]] q4k_v2_unit wg;
        if constexpr (glu) {
            wg = q4k_v2_load((const uint8_t *) vgate, scales_off, dm_off, ib, g);
        }
        const int k0 = b * QK_K + 64 * g;
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const char *              yc = (const char *) vy + (size_t) c * stride_col_y_bytes;
            const sycl::vec<int, 4> * ap = (const sycl::vec<int, 4> *) (yc + k0);
            int a[16];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const sycl::vec<int, 4> t = ap[v];
                a[4 * v + 0] = t[0]; a[4 * v + 1] = t[1]; a[4 * v + 2] = t[2]; a[4 * v + 3] = t[3];
            }
            const sycl::half2 * ds = (const sycl::half2 *) (yc + ncols) + k0 / QK8_1;
            const float d8_lo = (float) ds[0][0];
            const float d8_hi = (float) ds[1][0];
            if constexpr (presum) {
                // the q8_1 header holds the block's float sum next to d
                const float fs_lo = (float) ds[0][1];
                const float fs_hi = (float) ds[1][1];
                acc[c] += q4k_v2_dot_presum(wu, a, fs_lo, fs_hi, d8_lo, d8_hi);
                if constexpr (glu) {
                    accg[c] += q4k_v2_dot_presum(wg, a, fs_lo, fs_hi, d8_lo, d8_hi);
                }
            } else {
                int s_lo = 0, s_hi = 0;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    s_lo = ggml_sycl_dp4a(0x01010101, a[t], s_lo);
                    s_hi = ggml_sycl_dp4a(0x01010101, a[8 + t], s_hi);
                }
                acc[c] += q4k_v2_dot(wu, a, s_lo, s_hi, d8_lo, d8_hi);
                if constexpr (glu) {
                    accg[c] += q4k_v2_dot(wg, a, s_lo, s_hi, d8_lo, d8_hi);
                }
            }
        }
    }

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        float sum = sycl::reduce_over_group(sg, acc[c], std::plus<>());
        if constexpr (glu) {
            const float gate = sycl::reduce_over_group(sg, accg[c], std::plus<>());
            sum *= glu_op == GGML_GLU_OP_SWIGLU ? op_silu(gate) : op_gelu(gate);
        }
        if (sg.leader()) {
            dst[(size_t) c * stride_col_dst + row] = sum;
        }
    }
}

template <int ncols_dst, bool glu>
static void launch_mul_mat_vec_q4_k_v2(const void * vx, const void * vgate, const void * vy, float * dst,
                                       const int ncols, const int nrows, const int stride_col_y_bytes,
                                       const int stride_col_dst, const ggml_glu_op glu_op, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, 1, num_subgroups * WARP_SIZE);
    // GGML_SYCL_Q4K_V2_PRESUM=N: from N columns on (1 = always); 0 / unset = off
    static const int presum_min = [] { const char * e = getenv("GGML_SYCL_Q4K_V2_PRESUM"); return e ? atoi(e) : 0; }();
    if (presum_min > 0 && ncols_dst >= presum_min) {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                             [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 mul_mat_vec_q4_k_v2<ncols_dst, glu, true>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes,
                                                                           stride_col_dst, glu_op, nd_item);
                             });
        });
        return;
    }
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q4_k_v2<ncols_dst, glu, false>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes,
                                                                        stride_col_dst, glu_op, nd_item);
                         });
    });
}

template <int ncols_dst, bool glu>
static void mul_mat_vec_q4_k_v2_part(const void * __restrict__ vx, const void * __restrict__ vgate,
                                const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                                const int nrows, const int stride_col_y_bytes, const int stride_col_dst,
                                const ggml_glu_op glu_op, const sycl::nd_item<3> & nd_item, const int part) {
    const auto sg   = nd_item.get_sub_group();
    const int  lane = sg.get_local_linear_id();
    const int  sgi  = nd_item.get_group_linear_id() * sg.get_group_linear_range() + sg.get_group_linear_id();
    const int  row  = sgi / 2;
    if ((sgi & 1) != part || row >= nrows) {
        return;
    }
    const int    blocks_per_row = ncols / QK_K;
    const size_t nblocks        = (size_t) nrows * blocks_per_row;
    const size_t scales_off     = nblocks * (QK_K / 2);
    const size_t dm_off         = scales_off + nblocks * K_SCALE_SIZE;
    const int    g              = lane % 4;

    float acc[ncols_dst];
    [[maybe_unused]] float accg[glu ? ncols_dst : 1];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        acc[c] = 0.0f;
        if constexpr (glu) {
            accg[c] = 0.0f;
        }
    }

    for (int b = lane / 4; b < blocks_per_row; b += WARP_SIZE / 4) {
        const int ib = row * blocks_per_row + b;
        const q4k_v2_unit wu = q4k_v2_load((const uint8_t *) vx, scales_off, dm_off, ib, g);
        [[maybe_unused]] q4k_v2_unit wg;
        if constexpr (glu) {
            wg = q4k_v2_load((const uint8_t *) vgate, scales_off, dm_off, ib, g);
        }
        const int k0 = b * QK_K + 64 * g;
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const char *              yc = (const char *) vy + (size_t) c * stride_col_y_bytes;
            const sycl::vec<int, 4> * ap = (const sycl::vec<int, 4> *) (yc + k0);
            int a[16];
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const sycl::vec<int, 4> t = ap[v];
                a[4 * v + 0] = t[0]; a[4 * v + 1] = t[1]; a[4 * v + 2] = t[2]; a[4 * v + 3] = t[3];
            }
            const sycl::half2 * ds = (const sycl::half2 *) (yc + ncols) + k0 / QK8_1;
            const float d8_lo = (float) ds[0][0];
            const float d8_hi = (float) ds[1][0];
            int s_lo = 0, s_hi = 0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                s_lo = ggml_sycl_dp4a(0x01010101, a[t], s_lo);
                s_hi = ggml_sycl_dp4a(0x01010101, a[8 + t], s_hi);
            }
            acc[c] += q4k_v2_dot(wu, a, s_lo, s_hi, d8_lo, d8_hi);
            if constexpr (glu) {
                accg[c] += q4k_v2_dot(wg, a, s_lo, s_hi, d8_lo, d8_hi);
            }
        }
    }

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        float sum = sycl::reduce_over_group(sg, acc[c], std::plus<>());
        if constexpr (glu) {
            const float gate = sycl::reduce_over_group(sg, accg[c], std::plus<>());
            sum *= glu_op == GGML_GLU_OP_SWIGLU ? op_silu(gate) : op_gelu(gate);
        }
        if (sg.leader()) {
            dst[(size_t) c * stride_col_dst + row] = sum;
        }
    }
}

// fa27-up14: 5..8 columns as two sub-groups per row (GGML_SYCL_Q4K_V2_SPLIT=1): part 0 = columns 0..NA-1, part 1 = the rest
static int ggml_sycl_q4k_v2_split() {
    static const int v = [] { const char * e = getenv("GGML_SYCL_Q4K_V2_SPLIT"); return e ? atoi(e) : 0; }();
    return v;
}

template <int NA, int NB, bool glu>
static void launch_mul_mat_vec_q4_k_v2_split(const void * vx, const void * vgate, const void * vy, float * dst,
                                             const int ncols, const int nrows, const int stride_col_y_bytes,
                                             const int stride_col_dst, const ggml_glu_op glu_op, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(2 * nrows, (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, 1, num_subgroups * WARP_SIZE);
    const void *         vy_b  = (const char *) vy + (size_t) NA * stride_col_y_bytes;
    float *              dst_b = dst + (size_t) NA * stride_col_dst;
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q4_k_v2_part<NA, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes,
                                                               stride_col_dst, glu_op, nd_item, 0);
                             mul_mat_vec_q4_k_v2_part<NB, glu>(vx, vgate, vy_b, dst_b, ncols, nrows, stride_col_y_bytes,
                                                               stride_col_dst, glu_op, nd_item, 1);
                         });
    });
}

// false: not handled (more than 8 columns)
template <bool glu>
static bool dispatch_mul_mat_vec_q4_k_v2(const void * vx, const void * vgate, const void * vy, float * dst,
                                         const int ncols, const int nrows, const int ncols_dst,
                                         const int stride_col_y_bytes, const int stride_col_dst,
                                         const ggml_glu_op glu_op, dpct::queue_ptr stream) {
    if (ncols_dst >= 5 && ggml_sycl_q4k_v2_split()) {
        switch (ncols_dst) {
            case 5: launch_mul_mat_vec_q4_k_v2_split<3, 2, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
            case 6: launch_mul_mat_vec_q4_k_v2_split<3, 3, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
            case 7: launch_mul_mat_vec_q4_k_v2_split<4, 3, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
            case 8: launch_mul_mat_vec_q4_k_v2_split<4, 4, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
            default: break;
        }
    }
    switch (ncols_dst) {
        case 1: launch_mul_mat_vec_q4_k_v2<1, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 2: launch_mul_mat_vec_q4_k_v2<2, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 3: launch_mul_mat_vec_q4_k_v2<3, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 4: launch_mul_mat_vec_q4_k_v2<4, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 5: launch_mul_mat_vec_q4_k_v2<5, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 6: launch_mul_mat_vec_q4_k_v2<6, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 7: launch_mul_mat_vec_q4_k_v2<7, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        case 8: launch_mul_mat_vec_q4_k_v2<8, glu>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream); return true;
        default: return false;
    }
}


// Q4_K wide kernel v3 (fa27-up15; GGML_SYCL_Q4K_V3=N: from N columns on, 0 / unset = off). v2 gives a row to a
// sub-group, so every lane loads its own activation bytes for every column (per-lane gathers) and sums them again.
// Here the 16 lanes of a sub-group are 16 rows that walk the same weight columns: a column's 64 activation bytes, its
// scale and its block sums are one uniform load / computation per sub-group, and a lane's work per column is 16 dp4a
// and a few float ops. No sub-group reduction. Matrices with few rows would give too few sub-groups, so a work-group
// can hold P sub-groups for the same 16 rows, each on 1/P of the weight columns, summed through local memory.
static int ggml_sycl_q4k_v3() {
    static const int v = [] { const char * e = getenv("GGML_SYCL_Q4K_V3"); return e ? atoi(e) : 0; }();
    return v;
}

// columns per kernel pass (1..16); wider batches are cut into balanced passes
static int ggml_sycl_q4k_v3_w() {
    static const int v = [] {
        const char * e = getenv("GGML_SYCL_Q4K_V3_W");
        const int    w = e ? atoi(e) : 16;
        return w < 1 ? 1 : (w > 16 ? 16 : w);
    }();
    return v;
}

static int ggml_sycl_q6k_v3();

int ggml_sycl_mmvq_max_cols(enum ggml_type type) {
    if ((type == GGML_TYPE_Q4_K && ggml_sycl_q4k_v3() > 0) || (type == GGML_TYPE_Q6_K && ggml_sycl_q6k_v3() > 0)) {
        static const int maxn = [] { const char * e = getenv("GGML_SYCL_Q4K_V3_MAXN"); return e ? atoi(e) : 64; }();
        return maxn > MMVQ_MAX_BATCH_SIZE ? maxn : MMVQ_MAX_BATCH_SIZE;
    }
    return MMVQ_MAX_BATCH_SIZE;
}

template <int ncols_dst, bool split>
static void mul_mat_vec_q4_k_v3(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                                float * __restrict__ dst2, const int ncols, const int nrows,
                                const int stride_col_y_bytes, const int stride_col_dst, const int nparts, float * lm,
                                const sycl::nd_item<3> & nd_item) {
    const auto sg   = nd_item.get_sub_group();
    const int  lane = sg.get_local_linear_id();
    const int  part = sg.get_group_linear_id();
    const int  row  = nd_item.get_group_linear_id() * WARP_SIZE + lane;
    const bool live = row < nrows;
    const int  r    = live ? row : nrows - 1;

    const int    blocks_per_row = ncols / QK_K;
    const size_t nblocks        = (size_t) nrows * blocks_per_row;
    const size_t scales_off     = nblocks * (QK_K / 2);
    const size_t dm_off         = scales_off + nblocks * K_SCALE_SIZE;
    const int    b_begin        = (int) ((int64_t) part * blocks_per_row / nparts);
    const int    b_end          = (int) ((int64_t) (part + 1) * blocks_per_row / nparts);
    const uint8_t * base        = (const uint8_t *) vx;

    float acc[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        acc[c] = 0.0f;
    }

    for (int b = b_begin; b < b_end; ++b) {
        const size_t     ib = (size_t) r * blocks_per_row + b;
        const uint32_t * sp = (const uint32_t *) (base + scales_off + ib * K_SCALE_SIZE);
        const uint32_t   s0 = sp[0], s1 = sp[1], s2 = sp[2];
        const sycl::half2 dm  = *(const sycl::half2 *) (base + dm_off + ib * sizeof(sycl::half2));
        const float      d    = (float) dm[0];
        const float      dmin = (float) dm[1];
        auto byte = [&](int i) -> uint32_t {
            const uint32_t w = i < 4 ? s0 : (i < 8 ? s1 : s2);
            return (w >> (8 * (i & 3))) & 0xFF;
        };
        // get_scale_min_k4
        auto scale_min = [&](int j, float & sc, float & m) {
            if (j < 4) {
                sc = (float) (byte(j) & 63);
                m  = (float) (byte(j + 4) & 63);
            } else {
                sc = (float) ((byte(j + 4) & 0xF) | ((byte(j - 4) >> 6) << 4));
                m  = (float) ((byte(j + 4) >> 4) | ((byte(j) >> 6) << 4));
            }
        };
        const sycl::vec<int, 4> * qp = (const sycl::vec<int, 4> *) (base + ib * (QK_K / 2));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            // 32 bytes of codes: low nibbles = sub-block 2g, high nibbles = sub-block 2g + 1
            const sycl::vec<int, 4> q0 = qp[2 * g];
            const sycl::vec<int, 4> q1 = qp[2 * g + 1];
            int qlo[8], qhi[8];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                qlo[t]     = q0[t] & 0x0F0F0F0F;
                qhi[t]     = (q0[t] >> 4) & 0x0F0F0F0F;
                qlo[4 + t] = q1[t] & 0x0F0F0F0F;
                qhi[4 + t] = (q1[t] >> 4) & 0x0F0F0F0F;
            }
            float sc_lo, m_lo, sc_hi, m_hi;
            scale_min(2 * g, sc_lo, m_lo);
            scale_min(2 * g + 1, sc_hi, m_hi);
            const float wlo = d * sc_lo, whi = d * sc_hi;
            const float mlo = dmin * m_lo, mhi = dmin * m_hi;

            const int k0 = b * QK_K + 64 * g;
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                // uniform over the sub-group: one 64-byte load, the two block scales and the two block sums
                const char *              yc = (const char *) vy + (size_t) c * stride_col_y_bytes;
                const sycl::vec<int, 16>  av = *(const sycl::vec<int, 16> *) (yc + k0);
                const sycl::half2 *       ds = (const sycl::half2 *) (yc + ncols) + k0 / QK8_1;
                const sycl::half2 h_lo = ds[0], h_hi = ds[1];
                const float d8_lo = (float) h_lo[0], fs_lo = (float) h_lo[1];   // fs = d8 * sum of the block's bytes
                const float d8_hi = (float) h_hi[0], fs_hi = (float) h_hi[1];
                int dlo = 0, dhi = 0;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    dlo = ggml_sycl_dp4a(qlo[t], av[t], dlo);
                    dhi = ggml_sycl_dp4a(qhi[t], av[8 + t], dhi);
                }
                acc[c] += (d8_lo * wlo) * (float) dlo + (d8_hi * whi) * (float) dhi - (mlo * fs_lo + mhi * fs_hi);
            }
        }
    }

    if constexpr (split) {
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            lm[(part * WARP_SIZE + lane) * ncols_dst + c] = acc[c];
        }
        sycl::group_barrier(nd_item.get_group());
        if (part == 0 && live) {
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                float sum = 0.0f;
                for (int p = 0; p < nparts; ++p) {
                    sum += lm[(p * WARP_SIZE + lane) * ncols_dst + c];
                }
                dst[(size_t) c * stride_col_dst + row] = sum;
                if (dst2) {
                    dst2[(size_t) c * stride_col_dst + row] = sum;
                }
            }
        }
    } else {
        if (live) {
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                dst[(size_t) c * stride_col_dst + row] = acc[c];
                if (dst2) {
                    dst2[(size_t) c * stride_col_dst + row] = acc[c];
                }
            }
        }
    }
}

template <int ncols_dst>
static void launch_mul_mat_vec_q4_k_v3(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                       const int stride_col_y_bytes, const int stride_col_dst, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    // all-reduce mirror: this pass's columns also go to the card's host slot (columns are contiguous in dst)
    float * dst2 = stride_col_dst == nrows ? ggml_sycl_tp_mirror_take(dst, (size_t) ncols_dst * nrows * sizeof(float)) : nullptr;
    // GGML_SYCL_Q4K_V3_PARTS: sub-groups per 16 rows, each on 1/P of the weight columns (1, 2, 4, 8 or 16; default 8,
    // the best or near it on every 27B shape; 1 = no split, 3-7x slower on matrices with few rows)
    static const int parts_max = [] {
        const char * e = getenv("GGML_SYCL_Q4K_V3_PARTS");
        const int    v = e ? atoi(e) : 8;
        return v < 1 ? 1 : (v > 16 ? 16 : v);
    }();
    const int blocks_per_row = ncols / QK_K;
    const int nsg            = ceil_div(nrows, (int) WARP_SIZE);
    int       nparts         = 1;
    while (nparts * 2 <= parts_max && nparts * 2 <= blocks_per_row) {
        nparts *= 2;
    }
    const sycl::ext::oneapi::experimental::properties props256{ sycl::ext::intel::experimental::grf_size<256> };
    const sycl::range<3> block_nums(1, 1, nsg);
    const sycl::range<3> block_dims(1, 1, nparts * WARP_SIZE);
    if (nparts == 1) {
        stream->submit([&](sycl::handler & cgh) {
            auto k = [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q4_k_v3<ncols_dst, false>(vx, vy, dst, dst2, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                                      1, nullptr, nd_item);
            };
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims), props256, k);
        });
        return;
    }
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>((size_t) nparts * WARP_SIZE * ncols_dst), cgh);
        auto k = [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            mul_mat_vec_q4_k_v3<ncols_dst, true>(vx, vy, dst, dst2, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                                 nparts, &lm[0], nd_item);
        };
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims), props256, k);
    });
}

static void dispatch_mul_mat_vec_q4_k_v3(const void * vx, const void * vy, float * dst, const int ncols,
                                         const int nrows, const int ncols_dst, const int stride_col_y_bytes,
                                         const int stride_col_dst, dpct::queue_ptr stream) {
    const int w   = ggml_sycl_q4k_v3_w();
    const int nch = (ncols_dst + w - 1) / w;
    int       c   = 0;
    for (int i = 0; i < nch; ++i) {
        const int    n  = (ncols_dst - c + (nch - i) - 1) / (nch - i);
        const void * y  = (const char *) vy + (size_t) c * stride_col_y_bytes;
        float *      o  = dst + (size_t) c * stride_col_dst;
#define Q4K_V3_CASE(N) case N: launch_mul_mat_vec_q4_k_v3<N>(vx, y, o, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        switch (n) {
            Q4K_V3_CASE(1)  Q4K_V3_CASE(2)  Q4K_V3_CASE(3)  Q4K_V3_CASE(4)
            Q4K_V3_CASE(5)  Q4K_V3_CASE(6)  Q4K_V3_CASE(7)  Q4K_V3_CASE(8)
            Q4K_V3_CASE(9)  Q4K_V3_CASE(10) Q4K_V3_CASE(11) Q4K_V3_CASE(12)
            Q4K_V3_CASE(13) Q4K_V3_CASE(14) Q4K_V3_CASE(15) Q4K_V3_CASE(16)
            default: GGML_ABORT("q4_K v3: bad column count");
        }
#undef Q4K_V3_CASE
        c += n;
    }
}

static void reorder_mul_mat_vec_q4_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
    const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                            [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(vx, vy, dst, ncols,
                                                                                            nrows, nd_item);
                            });
    });
}

template <int ncols_dst, int rows_per_sg>
static void reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>, ncols_dst,
                                                        /*has_fusion=*/ false, rows_per_sg>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    constexpr int rows_per_sg = ncols_dst >= 3 && ncols_dst <= 4 ? 2 : 1;
    reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<ncols_dst, rows_per_sg>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
}

static void reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ggml_sycl_q4k_v3() > 0 && ncols_dst >= ggml_sycl_q4k_v3()) {
        dispatch_mul_mat_vec_q4_k_v3(vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        return;
    }
    if (ggml_sycl_q4k_v2() && (ncols_dst > 1 || ggml_sycl_q4k_v2() == 2) &&
        dispatch_mul_mat_vec_q4_k_v2<false>(vx, nullptr, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes,
                                            stride_col_dst, GGML_GLU_OP_SWIGLU, stream)) {
        return;
    }
    const int max_acc = ggml_sycl_mmvq_max_acc();
    if (max_acc > 0 && ncols_dst > 1) {
        if (ncols_dst > max_acc) {
            // split by columns: each part reads the weights again, but stays in registers
            const int a = (ncols_dst + 1) / 2;
            reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(vx, vy, dst, ncols, nrows, a, stride_col_y_bytes,
                                                            stride_col_dst, stream);
            reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(vx, (const char *) vy + (size_t) a * stride_col_y_bytes,
                                                            dst + (size_t) a * stride_col_dst, ncols, nrows,
                                                            ncols_dst - a, stride_col_y_bytes, stride_col_dst, stream);
            return;
        }
        if (2 * ncols_dst > max_acc) {
            // two rows per sub-group would exceed the budget: one row
            switch (ncols_dst) {
                case 4: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<4, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                case 5: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<5, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                case 6: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<6, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return;
                default: break;   // 1..3 columns keep their tuned variants (3 x 2 = 6 fits)
            }
        }
    }
    switch (ncols_dst) {
        case 1: {
            static const int v = [] { const char * e = getenv("GGML_SYCL_Q4K_1COL"); return e ? atoi(e) : 0; }();
            if (v == 1) {
                reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<1, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else if (v == 2) {
                reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<1, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q4_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);
            }
            break;
        }
        case 2:
            if (nrows >= Q4_K_MMVQ_ROW_PAIR_MIN_NROWS) {
                reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<2, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            } else {
                reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols_impl<2, 1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
            }
            break;
        case 3: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q4_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q4_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q5_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI5_K, block_q5_K,
                                      VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q5_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q5_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI5_K, block_q5_K,
                                      VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}


static void reorder_mul_mat_vec_q5_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                            [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(vx, vy, dst, ncols,
                                                                                            nrows, nd_item);
                            });
    });
}

template <int ncols_dst, int rows_per_sg, bool shared_weights>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_impl(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>, ncols_dst,
                                                        /*has_fusion=*/ false, rows_per_sg, shared_weights>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ggml_sycl_q5_k_mmvq_reuse(ggml_sycl_get_device())) {
        constexpr int rows_per_sg = ncols_dst >= 3 ? 2 : 1;
        reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_impl<ncols_dst, rows_per_sg, true>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    } else {
        reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols_impl<ncols_dst, 1, false>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream);
    }
}

static void reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q5_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q5_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q5_K reorder multi-col MMVQ", ncols_dst);
    }
}

// Q6_K GEMV v2 (GGML_SYCL_Q6K_V2=1: 2-8 columns; =2: also 1 column; fa27-x). Reordered Q6_K: all ql (128 bytes per
// block), then all qh (64), then all scales (16 x int8), then all d (half). Within a block, half h (128 weights) uses
// ql[64h ..], qh[32h ..], scales[8h ..]; weight 128h + 32s + l (s = 0..3, l = 0..31) is
//   ((s & 1 ? ql[64h + 32 + l] : ql[64h + l]) >> (s >= 2 ? 4 : 0) & 0xF) | ((qh[32h + l] >> 2s) & 3) << 4, minus 32,
// with scale scales[8h + 2s + l / 16]. A lane takes unit g = lane % 4 of a block: h = g / 2, l in [16j, 16j + 16) with
// j = g % 2, for all four s: 64 weights from three 16-byte loads. 16 lanes cover 4 blocks per step.
static int ggml_sycl_q6k_v2() {
    static const int v = [] { const char * e = getenv("GGML_SYCL_Q6K_V2"); return e ? atoi(e) : 0; }();
    return v;
}

template <int ncols_dst>
static void mul_mat_vec_q6_k_v2(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                                const int ncols, const int nrows, const int stride_col_y_bytes,
                                const int stride_col_dst, const sycl::nd_item<3> & nd_item) {
    const auto sg   = nd_item.get_sub_group();
    const int  lane = sg.get_local_linear_id();
    const int  row  = nd_item.get_group_linear_id() * sg.get_group_linear_range() + sg.get_group_linear_id();
    if (row >= nrows) {
        return;
    }
    const int       blocks_per_row = ncols / QK_K;
    const size_t    nblocks        = (size_t) nrows * blocks_per_row;
    const uint8_t * base           = (const uint8_t *) vx;
    const size_t    qh_off         = nblocks * (QK_K / 2);
    const size_t    sc_off         = qh_off + nblocks * (QK_K / 4);
    const size_t    d_off          = sc_off + nblocks * (QK_K / 16);
    const int       g              = lane % 4;
    const int       h              = g / 2;
    const int       j              = g % 2;

    float acc[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        acc[c] = 0.0f;
    }

    for (int b = lane / 4; b < blocks_per_row; b += WARP_SIZE / 4) {
        const size_t ib = (size_t) row * blocks_per_row + b;
        const sycl::vec<int, 4> A = *(const sycl::vec<int, 4> *) (base + ib * (QK_K / 2) + 64 * h + 16 * j);
        const sycl::vec<int, 4> B = *(const sycl::vec<int, 4> *) (base + ib * (QK_K / 2) + 64 * h + 32 + 16 * j);
        const sycl::vec<int, 4> H = *(const sycl::vec<int, 4> *) (base + qh_off + ib * (QK_K / 4) + 32 * h + 16 * j);
        const int8_t *          sc = (const int8_t *) (base + sc_off + ib * (QK_K / 16) + 8 * h + j);
        const float             d  = (float) *(const sycl::half *) (base + d_off + ib * sizeof(sycl::half));
        const float             fs[4] = { d * sc[0], d * sc[2], d * sc[4], d * sc[6] };
        int w[4][4];
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            w[0][t] = (A[t] & 0x0F0F0F0F) | ((H[t] << 4) & 0x30303030);
            w[1][t] = (B[t] & 0x0F0F0F0F) | ((H[t] << 2) & 0x30303030);
            w[2][t] = ((A[t] >> 4) & 0x0F0F0F0F) | (H[t] & 0x30303030);
            w[3][t] = ((B[t] >> 4) & 0x0F0F0F0F) | ((H[t] >> 2) & 0x30303030);
        }
        const int k0 = b * QK_K + 128 * h + 16 * j;
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            const char *        yc = (const char *) vy + (size_t) c * stride_col_y_bytes;
            const sycl::half2 * ds = (const sycl::half2 *) (yc + ncols) + (b * QK_K + 128 * h) / QK8_1;
            float sum = 0.0f;
#pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) {
                const sycl::vec<int, 4> a = *(const sycl::vec<int, 4> *) (yc + k0 + 32 * s2);
                int dot = 0, asum = 0;
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    dot  = ggml_sycl_dp4a(w[s2][t], a[t], dot);
                    asum = ggml_sycl_dp4a(0x01010101, a[t], asum);
                }
                sum += fs[s2] * (float) ds[s2][0] * (float) (dot - 32 * asum);
            }
            acc[c] += sum;
        }
    }

#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        const float sum = sycl::reduce_over_group(sg, acc[c], std::plus<>());
        if (sg.leader()) {
            dst[(size_t) c * stride_col_dst + row] = sum;
        }
    }
}

template <int ncols_dst>
static void launch_mul_mat_vec_q6_k_v2(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                       const int stride_col_y_bytes, const int stride_col_dst,
                                       dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, 1, num_subgroups * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q6_k_v2<ncols_dst>(vx, vy, dst, ncols, nrows, stride_col_y_bytes,
                                                            stride_col_dst, nd_item);
                         });
    });
}


// Q6_K wide kernel v3 (fa27-up15; GGML_SYCL_Q6K_V3=N: from N columns on, 0 / unset = off): the Q4_K v3 structure
// (16 rows per sub-group, activations uniform per sub-group, 256 registers, column parts through local memory) on the
// reordered Q6_K layout described above. The 6-bit codes become signed bytes (code - 32) once per unit, so a column
// needs no activation sums: 16 signed dp4a per 64 weights.
static int ggml_sycl_q6k_v3() {
    static const int v = [] { const char * e = getenv("GGML_SYCL_Q6K_V3"); return e ? atoi(e) : 0; }();
    return v;
}

template <int ncols_dst, bool split>
static void mul_mat_vec_q6_k_v3(const void * __restrict__ vx, const void * __restrict__ vy, float * __restrict__ dst,
                                float * __restrict__ dst2, const int ncols, const int nrows,
                                const int stride_col_y_bytes, const int stride_col_dst, const int nparts, float * lm,
                                const sycl::nd_item<3> & nd_item) {
    const auto sg   = nd_item.get_sub_group();
    const int  lane = sg.get_local_linear_id();
    const int  part = sg.get_group_linear_id();
    const int  row  = nd_item.get_group_linear_id() * WARP_SIZE + lane;
    const bool live = row < nrows;
    const int  r    = live ? row : nrows - 1;

    const int       blocks_per_row = ncols / QK_K;
    const size_t    nblocks        = (size_t) nrows * blocks_per_row;
    const uint8_t * base           = (const uint8_t *) vx;
    const size_t    qh_off         = nblocks * (QK_K / 2);
    const size_t    sc_off         = qh_off + nblocks * (QK_K / 4);
    const size_t    d_off          = sc_off + nblocks * (QK_K / 16);
    const int       b_begin        = (int) ((int64_t) part * blocks_per_row / nparts);
    const int       b_end          = (int) ((int64_t) (part + 1) * blocks_per_row / nparts);

    float acc[ncols_dst];
#pragma unroll
    for (int c = 0; c < ncols_dst; ++c) {
        acc[c] = 0.0f;
    }

    for (int b = b_begin; b < b_end; ++b) {
        const size_t            ib = (size_t) r * blocks_per_row + b;
        const sycl::vec<int, 4> S  = *(const sycl::vec<int, 4> *) (base + sc_off + ib * (QK_K / 16));
        const float             d  = (float) *(const sycl::half *) (base + d_off + ib * sizeof(sycl::half));
        const sycl::vec<int, 4> * qlp = (const sycl::vec<int, 4> *) (base + ib * (QK_K / 2));
        const sycl::vec<int, 4> * qhp = (const sycl::vec<int, 4> *) (base + qh_off + ib * (QK_K / 4));
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const int h = g / 2;
            const int j = g % 2;
            const sycl::vec<int, 4> A = qlp[4 * h + j];
            const sycl::vec<int, 4> B = qlp[4 * h + 2 + j];
            const sycl::vec<int, 4> H = qhp[2 * h + j];
            int   w[4][4];
            float fs[4];
#pragma unroll
            for (int t = 0; t < 4; ++t) {
                const int c0 = (A[t] & 0x0F0F0F0F) | ((H[t] << 4) & 0x30303030);
                const int c1 = (B[t] & 0x0F0F0F0F) | ((H[t] << 2) & 0x30303030);
                const int c2 = ((A[t] >> 4) & 0x0F0F0F0F) | (H[t] & 0x30303030);
                const int c3 = ((B[t] >> 4) & 0x0F0F0F0F) | ((H[t] >> 2) & 0x30303030);
                // code - 32 as a signed byte: flip bit 5, then copy it into bits 6 and 7
                const int x0 = c0 ^ 0x20202020, x1 = c1 ^ 0x20202020, x2 = c2 ^ 0x20202020, x3 = c3 ^ 0x20202020;
                const int m0 = x0 & 0x20202020, m1 = x1 & 0x20202020, m2 = x2 & 0x20202020, m3 = x3 & 0x20202020;
                w[0][t] = x0 | (m0 << 1) | (m0 << 2);
                w[1][t] = x1 | (m1 << 1) | (m1 << 2);
                w[2][t] = x2 | (m2 << 1) | (m2 << 2);
                w[3][t] = x3 | (m3 << 1) | (m3 << 2);
            }
#pragma unroll
            for (int s2 = 0; s2 < 4; ++s2) {
                const int i = 8 * h + 2 * s2 + j;   // scale of weights 128h + 32 s2 + 16j .. + 16
                fs[s2] = d * (float) ((S[i >> 2] << (24 - 8 * (i & 3))) >> 24);
            }
            const int k0 = b * QK_K + 128 * h + 16 * j;
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                const char *        yc = (const char *) vy + (size_t) c * stride_col_y_bytes;
                const sycl::half2 * ds = (const sycl::half2 *) (yc + ncols) + (b * QK_K + 128 * h) / QK8_1;
                float sum = 0.0f;
#pragma unroll
                for (int s2 = 0; s2 < 4; ++s2) {
                    const sycl::vec<int, 4> a = *(const sycl::vec<int, 4> *) (yc + k0 + 32 * s2);   // uniform
                    int dot = 0;
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        dot = ggml_sycl_dp4a(w[s2][t], a[t], dot);
                    }
                    sum += (fs[s2] * (float) ds[s2][0]) * (float) dot;
                }
                acc[c] += sum;
            }
        }
    }

    if constexpr (split) {
#pragma unroll
        for (int c = 0; c < ncols_dst; ++c) {
            lm[(part * WARP_SIZE + lane) * ncols_dst + c] = acc[c];
        }
        sycl::group_barrier(nd_item.get_group());
        if (part == 0 && live) {
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                float sum = 0.0f;
                for (int p = 0; p < nparts; ++p) {
                    sum += lm[(p * WARP_SIZE + lane) * ncols_dst + c];
                }
                dst[(size_t) c * stride_col_dst + row] = sum;
                if (dst2) {
                    dst2[(size_t) c * stride_col_dst + row] = sum;
                }
            }
        }
    } else {
        if (live) {
#pragma unroll
            for (int c = 0; c < ncols_dst; ++c) {
                dst[(size_t) c * stride_col_dst + row] = acc[c];
                if (dst2) {
                    dst2[(size_t) c * stride_col_dst + row] = acc[c];
                }
            }
        }
    }
}

template <int ncols_dst>
static void launch_mul_mat_vec_q6_k_v3(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                       const int stride_col_y_bytes, const int stride_col_dst, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    // all-reduce mirror: this pass's columns also go to the card's host slot (columns are contiguous in dst)
    float * dst2 = stride_col_dst == nrows ? ggml_sycl_tp_mirror_take(dst, (size_t) ncols_dst * nrows * sizeof(float)) : nullptr;
    static const int parts_max = [] {
        const char * e = getenv("GGML_SYCL_Q6K_V3_PARTS");
        const int    v = e ? atoi(e) : 8;
        return v < 1 ? 1 : (v > 16 ? 16 : v);
    }();
    const int blocks_per_row = ncols / QK_K;
    const int nsg            = ceil_div(nrows, (int) WARP_SIZE);
    int       nparts         = 1;
    while (nparts * 2 <= parts_max && nparts * 2 <= blocks_per_row) {
        nparts *= 2;
    }
    const sycl::ext::oneapi::experimental::properties props256{ sycl::ext::intel::experimental::grf_size<256> };
    const sycl::range<3> block_nums(1, 1, nsg);
    const sycl::range<3> block_dims(1, 1, nparts * WARP_SIZE);
    if (nparts == 1) {
        stream->submit([&](sycl::handler & cgh) {
            auto k = [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q6_k_v3<ncols_dst, false>(vx, vy, dst, dst2, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                                      1, nullptr, nd_item);
            };
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims), props256, k);
        });
        return;
    }
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> lm(sycl::range<1>((size_t) nparts * WARP_SIZE * ncols_dst), cgh);
        auto k = [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
            mul_mat_vec_q6_k_v3<ncols_dst, true>(vx, vy, dst, dst2, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                                 nparts, &lm[0], nd_item);
        };
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims), props256, k);
    });
}

static void dispatch_mul_mat_vec_q6_k_v3(const void * vx, const void * vy, float * dst, const int ncols,
                                         const int nrows, const int ncols_dst, const int stride_col_y_bytes,
                                         const int stride_col_dst, dpct::queue_ptr stream) {
    static const int w = [] {
        const char * e = getenv("GGML_SYCL_Q6K_V3_W");
        const int    v = e ? atoi(e) : 16;
        return v < 1 ? 1 : (v > 16 ? 16 : v);
    }();
    const int nch = (ncols_dst + w - 1) / w;
    int       c   = 0;
    for (int i = 0; i < nch; ++i) {
        const int    n = (ncols_dst - c + (nch - i) - 1) / (nch - i);
        const void * y = (const char *) vy + (size_t) c * stride_col_y_bytes;
        float *      o = dst + (size_t) c * stride_col_dst;
#define Q6K_V3_CASE(N) case N: launch_mul_mat_vec_q6_k_v3<N>(vx, y, o, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        switch (n) {
            Q6K_V3_CASE(1)  Q6K_V3_CASE(2)  Q6K_V3_CASE(3)  Q6K_V3_CASE(4)
            Q6K_V3_CASE(5)  Q6K_V3_CASE(6)  Q6K_V3_CASE(7)  Q6K_V3_CASE(8)
            Q6K_V3_CASE(9)  Q6K_V3_CASE(10) Q6K_V3_CASE(11) Q6K_V3_CASE(12)
            Q6K_V3_CASE(13) Q6K_V3_CASE(14) Q6K_V3_CASE(15) Q6K_V3_CASE(16)
            default: GGML_ABORT("q6_K v3: bad column count");
        }
#undef Q6K_V3_CASE
        c += n;
    }
}

// false: not handled (more than 8 columns, or v2 off for this column count)
static bool dispatch_mul_mat_vec_q6_k_v2(const void * vx, const void * vy, float * dst, const int ncols,
                                         const int nrows, const int ncols_dst, const int stride_col_y_bytes,
                                         const int stride_col_dst, dpct::queue_ptr stream) {
    const int v = ggml_sycl_q6k_v2();
    if (v == 0 || (ncols_dst == 1 && v != 2)) {
        return false;
    }
    switch (ncols_dst) {
        case 1: launch_mul_mat_vec_q6_k_v2<1>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return true;
        case 2: launch_mul_mat_vec_q6_k_v2<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return true;
        case 3: launch_mul_mat_vec_q6_k_v2<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return true;
        case 4: launch_mul_mat_vec_q6_k_v2<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return true;
        case 5: launch_mul_mat_vec_q6_k_v2<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return true;
        case 6: launch_mul_mat_vec_q6_k_v2<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return true;
        case 7: launch_mul_mat_vec_q6_k_v2<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return true;
        case 8: launch_mul_mat_vec_q6_k_v2<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); return true;
        default: return false;
    }
}

static void reorder_mul_mat_vec_q6_k_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                               const int nrows, dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    // Round up to a whole number of subgroup-sized workgroups; out-of-range rows are skipped inside the kernel.
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);


    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(vx, vy, dst, ncols, nrows,
                                                                                           nd_item);
                         });
    });
}

template <int ncols_dst>
static void reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

static void reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ggml_sycl_q6k_v3() > 0 && ncols_dst >= ggml_sycl_q6k_v3()) {
        dispatch_mul_mat_vec_q6_k_v3(vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        return;
    }
    if (dispatch_mul_mat_vec_q6_k_v2(vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream)) {
        return;
    }
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_q6_k_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_q6_k_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for Q6_K reorder multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_q6_K_q8_1_sycl(const void *vx, const void *vy,
                                       float *dst, const int ncols,
                                       const int nrows,
                                       dpct::queue_ptr stream) {
    launch_mul_mat_vec_q<QK_K, QI6_K, block_q6_K,
                                      VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, 1, 0, 0, stream);
}


static void mul_mat_vec_q6_K_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    if (ncols_dst < 1 || ncols_dst > 8) {
        GGML_ABORT("unsupported ncols_dst=%d for Q6_K multi-col MMVQ", ncols_dst);
    }
    launch_mul_mat_vec_q<QK_K, QI6_K, block_q6_K,
                                      VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1, QK_K>(
        vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y, stride_col_dst, stream);
}



static void mul_mat_vec_iq2_xxs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_xxs_q8_1<QK_K, QI2_XXS/2, block_iq2_xxs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq2_xs_q8_1_sycl(const void *vx, const void *vy,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler & cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_xs_q8_1<QK_K, QI2_XS/2, block_iq2_xs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq2_s_q8_1_sycl(const void *vx, const void *vy,
                                         float *dst, const int ncols,
                                         const int nrows,
                                         dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq2_s_q8_1<QK_K, QI2_S/2, block_iq2_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq3_xxs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq3_xxs_q8_1<QK_K, QI3_XXS/2, block_iq3_xxs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <ggml_type type>
static void reorder_mul_mat_vec_iq_q8_1_sycl(const void * vx, const void * vy, float * dst, const int ncols,
                                             const int nrows, dpct::queue_ptr stream) {
    static_assert(type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
                  type == GGML_TYPE_IQ4_XS);
    GGML_ASSERT(ncols % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder<reorder_vec_dot_q_sycl<type>>(
                                 vx, vy, dst, ncols, nrows, nd_item);
                         });
    });
}

template <ggml_type type, int ncols_dst>
static void reorder_mul_mat_vec_iq_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    static_assert(type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL ||
                  type == GGML_TYPE_IQ4_XS);
    GGML_ASSERT(ncols % ggml_sycl_reordered::block_q_t<type>::traits::qk == 0);
    constexpr size_t num_subgroups = WARP_SIZE;
    const int block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<type>, ncols_dst>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <ggml_type type>
static void reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows, const int ncols_dst,
        const int stride_col_y_bytes, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: reorder_mul_mat_vec_iq_q8_1_sycl<type>(vx, vy, dst, ncols, nrows, stream); break;
        case 2: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 2>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 3: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 3>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 4: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 4>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 5: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 5>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 6: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 6>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 7: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 7>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        case 8: reorder_mul_mat_vec_iq_q8_1_sycl_ncols<type, 8>(vx, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for reordered IQ multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_iq3_s_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq3_s_q8_1<QK_K, QI3_S/2, block_iq3_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <int ncols_dst>
static void mul_mat_vec_iq3_s_q8_1_sycl_ncols(const void *    vx,
                                              const void *    vy,
                                              float *         dst,
                                              const int       ncols,
                                              const int       nrows,
                                              const int       stride_col_y,
                                              const int       stride_col_dst,
                                              dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_ncols<QK_K, QI3_S / 2, block_iq3_s, 1, vec_dot_iq3_s_q8_1_moe, ncols_dst>(
                                 vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, item_ct1);
                         });
    });
}

static void mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols(const void *    vx,
                                                     const void *    vy,
                                                     float *         dst,
                                                     const int       ncols,
                                                     const int       nrows,
                                                     const int       ncols_dst,
                                                     const int       stride_col_y,
                                                     const int       stride_col_dst,
                                                     dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1:
            mul_mat_vec_iq3_s_q8_1_sycl(vx, vy, dst, ncols, nrows, stream);
            break;
        case 2:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 3:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 4:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 5:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 6:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 7:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        case 8:
            mul_mat_vec_iq3_s_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream);
            break;
        default:
            GGML_ABORT("unsupported ncols_dst=%d for IQ3_S multi-col MMVQ", ncols_dst);
    }
}

static void mul_mat_vec_iq1_s_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq1_s_q8_1<QK_K, QI1_S, block_iq1_s, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq1_m_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {
        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq1_m_q8_1<QK_K, QI1_S, block_iq1_m, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq4_nl_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK4_NL == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq4_nl_q8_1<QK4_NL, QI4_NL, block_iq4_nl, 2>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

static void mul_mat_vec_iq4_xs_q8_1_sycl(const void *vx, const void *vy,
                                          float *dst, const int ncols,
                                          const int nrows,
                                          dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    {

        stream->submit([&](sycl::handler &cgh) {
            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1)
                    [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                        mul_mat_vec_q_iq4_xs_q8_1<QK_K, QI4_XS/4, block_iq4_xs, 1>(
                            vx, vy, dst, ncols, nrows, item_ct1);
                    });
        });
    }
}

template <int ncols_dst>
static void mul_mat_vec_iq4_xs_q8_1_sycl_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1)
                [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                    mul_mat_vec_q_ncols<QK_K, QI4_XS/4, block_iq4_xs,
                                        1,
                                        vec_dot_iq4_xs_q8_1,
                                        ncols_dst>(
                        vx, vy, dst, ncols, nrows,
                        stride_col_y, stride_col_dst, item_ct1);
                });
    });
}

static void mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols(
        const void * vx, const void * vy, float * dst,
        const int ncols, const int nrows,
        const int ncols_dst,
        const int stride_col_y, const int stride_col_dst,
        dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 1: mul_mat_vec_iq4_xs_q8_1_sycl(vx, vy, dst, ncols, nrows, stream); break;
        case 2: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<2>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 3: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<3>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 4: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<4>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 5: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<5>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 6: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<6>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 7: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<7>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        case 8: mul_mat_vec_iq4_xs_q8_1_sycl_ncols<8>(vx, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, stream); break;
        default: GGML_ABORT("unsupported ncols_dst=%d for IQ4_XS multi-col MMVQ", ncols_dst);
    }
}

#ifdef GGML_SYCL_MMVQ_HAS_XMX
// vgate is the gate weight of the fused gate and up kernel, nullptr for a plain mat-vec
template <template <bool> class Traits>
static void ggml_sycl_mul_mat_vec_q_xmx_run(bool            short_rows,
                                            const void *    vx,
                                            const void *    vgate,
                                            const char *    vy,
                                            float *         dst,
                                            int             ne00,
                                            int64_t         nrows,
                                            int64_t         ncols_dst,
                                            int             stride_y_bytes,
                                            int             ldd,
                                            int             glu_op,
                                            dpct::queue_ptr stream) {
    namespace esimd = ggml_sycl_esimd;
    if (vgate) {
        if (short_rows) {
            esimd::xmx_mul_mat_ncols<Traits<true>, true>(vx, vgate, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes,
                                                         ldd, glu_op, stream);
        } else {
            esimd::xmx_mul_mat_ncols<Traits<false>, true>(vx, vgate, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes,
                                                          ldd, glu_op, stream);
        }
    } else if (short_rows) {
        esimd::xmx_mul_mat_ncols<Traits<true>>(vx, nullptr, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes, ldd, 0,
                                               stream);
    } else {
        esimd::xmx_mul_mat_ncols<Traits<false>>(vx, nullptr, vy, dst, ne00, nrows, ncols_dst, stride_y_bytes, ldd, 0,
                                                stream);
    }
}

static bool ggml_sycl_mul_mat_vec_q_xmx_type(ggml_type       type,
                                             bool            short_rows,
                                             const void *    vx,
                                             const void *    vgate,
                                             const char *    vy,
                                             float *         dst,
                                             int             ne00,
                                             int64_t         nrows,
                                             int64_t         ncols_dst,
                                             int             stride_y_bytes,
                                             int             ldd,
                                             int             glu_op,
                                             dpct::queue_ptr stream) {
#    define XMX_RUN(TRAITS)                                                                                       \
        ggml_sycl_mul_mat_vec_q_xmx_run<ggml_sycl_esimd::TRAITS>(short_rows, vx, vgate, vy, dst, ne00, nrows,     \
                                                                 ncols_dst, stride_y_bytes, ldd, glu_op, stream); \
        return true
    switch (type) {
        case GGML_TYPE_Q2_K:
            XMX_RUN(xmx_traits_q2_k);
        case GGML_TYPE_Q3_K:
            XMX_RUN(xmx_traits_q3_k);
        case GGML_TYPE_Q4_K:
            XMX_RUN(xmx_traits_q4_k);
        case GGML_TYPE_Q5_K:
            XMX_RUN(xmx_traits_q5_k);
        case GGML_TYPE_Q6_K:
            XMX_RUN(xmx_traits_q6_k);
        case GGML_TYPE_Q8_0:
            XMX_RUN(xmx_traits_q8_0);
        default:
            return false;
    }
#    undef XMX_RUN
}

// multi-column XMX path for reordered weights, returns false when it does not apply
static bool ggml_sycl_mul_mat_vec_q_xmx(int                 device,
                                        const ggml_tensor * src0,
                                        const ggml_tensor * dst,
                                        const char *        src0_dd_i,
                                        const char *        src1_ddq_i,
                                        float *             dst_dd_i,
                                        int64_t             row_diff,
                                        int64_t             src1_ncols,
                                        int64_t             src1_padded_col_size,
                                        dpct::queue_ptr     stream) {
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    if (!ggml_sycl_xmx_enabled(device) || !ggml_sycl_xmx_supports_type(src0->type) || !extra ||
        !extra->optimized_feature.reorder) {
        return false;
    }
    if (src1_ncols < ggml_sycl_xmx_min_cols(src0->type) || src1_ncols > g_ggml_sycl_xmx_max_cols) {
        return false;
    }

    const int ne00 = src0->ne[0];
    const int ldd  = dst->ne[0];
    if (!ggml_sycl_esimd::xmx_supported(src0_dd_i, ne00)) {
        return false;
    }

    // rows under 64 bytes use the variant without 2D block loads, it is not built for the widest tile
    const bool short_rows = ne00 < 4 * QK_K;
    if (short_rows && src1_ncols > 8) {
        return false;
    }

    const int stride_y_bytes = src1_padded_col_size * sizeof(block_q8_1) / QK8_1;
    // the 2D block loads of the activations need a 64 byte aligned base and a pitch of 16 bytes
    if ((uintptr_t) src1_ddq_i % 64 != 0 || stride_y_bytes % 16 != 0) {
        return false;
    }
    return ggml_sycl_mul_mat_vec_q_xmx_type(src0->type, short_rows, src0_dd_i, nullptr, src1_ddq_i, dst_dd_i, ne00,
                                            row_diff, src1_ncols, stride_y_bytes, ldd, 0, stream);
}
#endif // GGML_SYCL_MMVQ_HAS_XMX

bool ggml_sycl_mul_mat_vec_q_glu_xmx(int              device,
                                     enum ggml_type   src0_type,
                                     enum ggml_glu_op glu_op,
                                     const void *     vx,
                                     const void *     vgate,
                                     const void *     vy,
                                     float *          dst,
                                     int              ncols,
                                     int              nrows,
                                     int              ncols_dst,
                                     int              stride_col_y_bytes,
                                     int              stride_col_dst,
                                     dpct::queue_ptr  stream) {
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    if (!ggml_sycl_xmx_enabled(device) || !ggml_sycl_xmx_supports_type(src0_type)) {
        return false;
    }
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (ncols_dst < ggml_sycl_xmx_min_cols(src0_type) || ncols_dst > g_ggml_sycl_xmx_glu_max_cols) {
        return false;
    }
    if (!ggml_sycl_esimd::xmx_supported(vx, ncols) || !ggml_sycl_esimd::xmx_supported(vgate, ncols) ||
        (uintptr_t) vy % 64 != 0 || stride_col_y_bytes % 16 != 0) {
        return false;
    }
    // rows under 64 bytes use the variant without 2D block loads, it is not built for the wide tiles
    const bool short_rows = ncols < 4 * QK_K;
    if (short_rows && ncols_dst > 8) {
        return false;
    }
    return ggml_sycl_mul_mat_vec_q_xmx_type(src0_type, short_rows, vx, vgate, (const char *) vy, dst, ncols, nrows,
                                            ncols_dst, stride_col_y_bytes, stride_col_dst, (int) glu_op, stream);
#else
    GGML_UNUSED_VARS(device, src0_type, glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes,
                     stride_col_dst, stream);
    return false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
}

void ggml_sycl_op_mul_mat_vec_q(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
                                ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
                                const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low,
                                const int64_t row_high, const int64_t src1_ncols, const int64_t src1_padded_col_size,
                                const dpct::queue_ptr & stream) {
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne00     = src0->ne[0];
    const int64_t row_diff = row_high - row_low;
    // fa27-up16: if dst is the node of an announced all-reduce, the wide kernels also write the card's host slot
    ggml_sycl_tp_mirror_scope tp_mirror_scope(dst, dst_dd_i);

#ifdef GGML_SYCL_MMVQ_HAS_XMX
    if (ggml_sycl_mul_mat_vec_q_xmx(ctx.device, src0, dst, src0_dd_i, src1_ddq_i, dst_dd_i, row_diff, src1_ncols,
                                    src1_padded_col_size, stream)) {
        return;
    }
#endif // GGML_SYCL_MMVQ_HAS_XMX

    int id;
    SYCL_CHECK(CHECK_TRY_ERROR(id = get_current_device_id()));
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;
    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into

    for (int i = 0; i < src1_ncols; i++) {
        const size_t src1_ddq_i_offset = i * src1_padded_col_size * q8_1_ts / q8_1_bs;
        const char * src1_ddq_i_bs     = src1_ddq_i + src1_ddq_i_offset;
        float *      dst_dd_i_bs       = dst_dd_i + i * dst->ne[0];
        switch (src0->type) {
            case GGML_TYPE_Q4_0:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_0_q8_1_sycl\n");
                        reorder_mul_mat_vec_q4_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_0_q8_1_sycl\n");
                    mul_mat_vec_q4_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q4_1:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_1_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_1_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q4_1_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q5_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_1:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_1_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_1_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_q5_1_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q8_0:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else if (src1_ncols == 1 && ggml_sycl_q8_0_splitrow_ok(src0_dd_i, src1_ddq_i_bs, ne00, row_diff)) {
                        static const int srwg = [] { const char * e = getenv("GGML_SYCL_Q8_0_SPLITROW_WG"); return e ? atoi(e) : 128; }();
                        if (srwg == 64) {
                            reorder_mul_mat_vec_q8_0_q8_1_splitrow<64>(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                        } else if (srwg == 256) {
                            reorder_mul_mat_vec_q8_0_q8_1_splitrow<256>(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                        } else {
                            reorder_mul_mat_vec_q8_0_q8_1_splitrow<128>(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                        }
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q8_0_q8_1_sycl\n");
                        reorder_mul_mat_vec_q8_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q8_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q8_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q8_0_q8_1_sycl\n");
                    mul_mat_vec_q8_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q1_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q1_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q1_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q1_0_q8_1_sycl\n");
                    mul_mat_vec_q1_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q2_0:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_0_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q2_0_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_0_q8_1_sycl\n");
                    mul_mat_vec_q2_0_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q2_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q2_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q2_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q2_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q2_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q2_K_q8_1_sycl\n");
                    mul_mat_vec_q2_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q3_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q3_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q3_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q3_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q3_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q3_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q3_K_q8_1_sycl\n");
                    mul_mat_vec_q3_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q4_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= ggml_sycl_mmvq_max_cols(GGML_TYPE_Q4_K)) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q4_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q4_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q4_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q4_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1 || src1_ncols > 8) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q4_K_q8_1_sycl\n");
                    mul_mat_vec_q4_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q5_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q5_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q5_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q5_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q5_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q5_K_q8_1_sycl\n");
                    mul_mat_vec_q5_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_Q6_K:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= ggml_sycl_mmvq_max_cols(GGML_TYPE_Q6_K)) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_q6_k_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_q6_k_q8_1_sycl\n");
                        reorder_mul_mat_vec_q6_k_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q6_K_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_q6_K_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1 || src1_ncols > 8) {
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_q6_k_q8_1_sycl\n");
                    mul_mat_vec_q6_K_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ1_S:
                mul_mat_vec_iq1_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ1_M:
                mul_mat_vec_iq1_m_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ2_XXS:
                mul_mat_vec_iq2_xxs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ2_XS:
                mul_mat_vec_iq2_xs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ2_S:
                mul_mat_vec_iq2_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                break;
            case GGML_TYPE_IQ3_XXS:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ3_XXS multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ3_XXS>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ3_XXS MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ3_XXS>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else {
                    mul_mat_vec_iq3_xxs_q8_1_sycl(
                        src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ3_S:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ3_S multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ3_S>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ3_S MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ3_S>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols ncols=%d\n", (int) src1_ncols);
                    mul_mat_vec_iq3_s_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_iq3_s_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ4_NL:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ4_NL multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ4_NL>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ4_NL MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ4_NL>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else {
                    mul_mat_vec_iq4_nl_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_IQ4_XS:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reordered IQ4_XS multi-col MMVQ ncols=%d\n", (int) src1_ncols);
                        reorder_mul_mat_vec_iq_q8_1_sycl_switch_ncols<GGML_TYPE_IQ4_XS>(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reordered IQ4_XS MMVQ\n");
                        reorder_mul_mat_vec_iq_q8_1_sycl<GGML_TYPE_IQ4_XS>(
                            src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_iq4_xs_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_iq4_xs_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_MXFP4:
                if ((ggml_tensor_extra_gpu *) dst->src[0]->extra &&
                    ((ggml_tensor_extra_gpu *) dst->src[0]->extra)->optimized_feature.reorder) {
                    if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                        const int stride_col_y_bytes = src1_padded_col_size * q8_1_ts / q8_1_bs;
                        const int stride_col_dst     = dst->ne[0];
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                        reorder_mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
                            src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                            src1_ncols, stride_col_y_bytes, stride_col_dst, stream);
                        return;
                    } else {
                        GGML_SYCL_DEBUG("Calling reorder_mul_mat_vec_mxfp4_q8_1_sycl\n");
                        reorder_mul_mat_vec_mxfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                    }
                } else if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_mxfp4_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_mxfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            case GGML_TYPE_NVFP4:
                if (i == 0 && src1_ncols > 1 && src1_ncols <= 8) {
                    const int stride_col_y   = src1_padded_col_size / QK8_1;
                    const int stride_col_dst = dst->ne[0];
                    GGML_SYCL_DEBUG("Calling mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols ncols=%d\n", (int)src1_ncols);
                    mul_mat_vec_nvfp4_q8_1_sycl_switch_ncols(
                        src0_dd_i, src1_ddq_i, dst_dd_i, ne00, row_diff,
                        src1_ncols, stride_col_y, stride_col_dst, stream);
                    return;
                } else if (i == 0 || src1_ncols == 1) {
                    mul_mat_vec_nvfp4_q8_1_sycl(src0_dd_i, src1_ddq_i_bs, dst_dd_i_bs, ne00, row_diff, stream);
                }
                break;
            default:
                GGML_ABORT("fatal error: unsupport src0 data type %s\n", ggml_type_name(src0->type));
        }
    }
    GGML_UNUSED(src1);
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddf_i);
    GGML_UNUSED(ctx);
}


// ---- tiled MoE GEMM for prompt batches (GGML_SYCL_MOE_TILES) ----
// decode one 32-weight sub-block (index ib32 inside block bx) into 8 packed int8 words; returns the sub-block scale

struct moe_dec_iq3_s {
    using block_t = block_iq3_s;
    static constexpr int  qk      = QK_K;
    static constexpr bool has_min = false;
    static __dpct_inline__ float dec(const block_t * __restrict__ b, int ib32, int * __restrict__ w, float & /*m*/) {
        const uint8_t * qs = b->qs + 8 * ib32;
        const int       qh = b->qh[ib32];
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t g1 = iq3s_grid[qs[2 * l + 0] | ((qh << (8 - 2 * l)) & 256)];
            const uint32_t g2 = iq3s_grid[qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256)];
            const uint32_t s0 = dpct::vectorized_binary<sycl::uchar4>(
                ((b->signs[4 * ib32 + l] & 0xf) * 0x01010101) & 0x08040201, 0x08040201, std::equal_to<>());
            const uint32_t s1 = dpct::vectorized_binary<sycl::uchar4>(
                ((b->signs[4 * ib32 + l] >> 4) * 0x01010101) & 0x08040201, 0x08040201, std::equal_to<>());
            w[2 * l + 0] = dpct::vectorized_binary<sycl::uchar4>(g1 ^ s0, s0, std::minus<>());
            w[2 * l + 1] = dpct::vectorized_binary<sycl::uchar4>(g2 ^ s1, s1, std::minus<>());
        }
        return (float) b->d * (1 + 2 * ((b->scales[ib32 / 2] >> 4 * (ib32 % 2)) & 0xf));
    }
};

struct moe_dec_iq4_nl {
    using block_t = block_iq4_nl;
    static constexpr int  qk      = QK4_NL;
    static constexpr bool has_min = false;
    static __dpct_inline__ float dec(const block_t * __restrict__ b, int /*ib32*/, int * __restrict__ w, float & /*m*/) {
        const uint16_t * q4 = (const uint16_t *) b->qs;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t aux = q4[2 * l] | ((uint32_t) q4[2 * l + 1] << 16);
            int v1, v2;
            get_int_from_table_16(aux, (const uint8_t *) kvalues_iq4nl, v1, v2);
            w[l]     = v1;  // elements 4l..4l+3
            w[l + 4] = v2;  // elements 16+4l..
        }
        return (float) b->d;
    }
};

struct moe_dec_q8_0 {
    using block_t = block_q8_0;
    static constexpr int  qk      = QK8_0;
    static constexpr bool has_min = false;
    static __dpct_inline__ float dec(const block_t * __restrict__ b, int /*ib32*/, int * __restrict__ w, float & /*m*/) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = get_int_from_int8(b->qs, k);
        }
        return (float) b->d;
    }
};


// GGML_SYCL_MOE_Q8_ALIGNED=1 (17 Nov 2026): q8_0 decode with 4-byte loads (see patch_q8a.py)
struct moe_dec_q8_0a {
    using block_t = block_q8_0;
    static constexpr int  qk      = QK8_0;
    static constexpr bool has_min = false;
    static __dpct_inline__ float dec(const block_t * __restrict__ b, int /*ib32*/, int * __restrict__ w, float & /*m*/) {
        const uintptr_t a = (uintptr_t) b->qs;
        if ((a & 3) == 0) {
            const int * q = (const int *) b->qs;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                w[k] = q[k];
            }
            return (float) b->d;
        }
        const uint32_t * q = (const uint32_t *) (a - 2);  // the block start: d in the low half of q[0]
        uint32_t         v[9];
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            v[i] = q[i];
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = (int) ((v[k] >> 16) | (v[k + 1] << 16));
        }
        return (float) sycl::bit_cast<sycl::half>((uint16_t) (v[0] & 0xffff));
    }
};

// 4-byte load from a 2-byte aligned address
static __dpct_inline__ int moe_load_int_a2(const uint8_t * p) {
    const uint16_t * p16 = (const uint16_t *) p;
    return (int) (p16[0] | ((uint32_t) p16[1] << 16));
}

struct moe_dec_iq4_xs {
    using block_t = block_iq4_xs;
    static constexpr int  qk      = QK_K;
    static constexpr bool has_min = false;
    static __dpct_inline__ float dec(const block_t * __restrict__ b, int ib32, int * __restrict__ w, float & /*m*/) {
        const uint8_t * qs = b->qs + 16 * ib32;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            int v1, v2;
            get_int_from_table_16((uint32_t) moe_load_int_a2(qs + 4 * l), (const uint8_t *) kvalues_iq4nl, v1, v2);
            w[l]     = v1;
            w[l + 4] = v2;
        }
        const int ls = ((b->scales_l[ib32 / 2] >> 4 * (ib32 % 2)) & 0xf) | (((b->scales_h >> 2 * ib32) & 3) << 4);
        return (float) b->d * (ls - 32);
    }
};

static __dpct_inline__ void moe_scale_min_k4(int j, const uint8_t * q, int & sc, int & mn) {
    if (j < 4) {
        sc = q[j] & 63;
        mn = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        mn = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

struct moe_dec_q4_k {
    using block_t = block_q4_K;
    static constexpr int  qk      = QK_K;
    static constexpr bool has_min = true;
    static __dpct_inline__ float dec(const block_t * __restrict__ b, int ib32, int * __restrict__ w, float & m) {
        const uint8_t * qs = b->qs + 32 * (ib32 / 2);
        const int       sh = 4 * (ib32 % 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = (moe_load_int_a2(qs + 4 * k) >> sh) & 0x0F0F0F0F;
        }
        int sc, mn;
        moe_scale_min_k4(ib32, b->scales, sc, mn);
        const sycl::float2 dm = b->dm.convert<float, sycl::rounding_mode::automatic>();
        m = -dm.y() * mn;
        return dm.x() * sc;
    }
};

struct moe_dec_q5_k {
    using block_t = block_q5_K;
    static constexpr int  qk      = QK_K;
    static constexpr bool has_min = true;
    static __dpct_inline__ float dec(const block_t * __restrict__ b, int ib32, int * __restrict__ w, float & m) {
        const uint8_t * qs = b->qs + 32 * (ib32 / 2);
        const int       sh = 4 * (ib32 % 2);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lo = (moe_load_int_a2(qs + 4 * k) >> sh) & 0x0F0F0F0F;
            const int hi = ((moe_load_int_a2(b->qh + 4 * k) >> ib32) & 0x01010101) << 4;
            w[k] = lo | hi;
        }
        int sc, mn;
        moe_scale_min_k4(ib32, b->scales, sc, mn);
        const sycl::float2 dm = b->dm.convert<float, sycl::rounding_mode::automatic>();
        m = -dm.y() * mn;
        return dm.x() * sc;
    }
};

struct moe_dec_q5_1 {
    using block_t = block_q5_1;
    static constexpr int  qk      = QK5_1;
    static constexpr bool has_min = true;
    static __dpct_inline__ float dec(const block_t * __restrict__ b, int /*ib32*/, int * __restrict__ w, float & m) {
        const uint32_t qh = (uint32_t) moe_load_int_a2(b->qh);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int lo = (moe_load_int_a2(b->qs + 4 * (k % 4)) >> (4 * (k / 4))) & 0x0F0F0F0F;
            const int hb = (int) (qh >> (4 * k));
            const int hi = ((hb & 1) << 4) | ((hb & 2) << 11) | ((hb & 4) << 18) | ((hb & 8) << 25);
            w[k] = lo | hi;
        }
        const sycl::float2 dm = b->dm.convert<float, sycl::rounding_mode::automatic>();
        m = dm.y();
        return dm.x();
    }
};

// tiles[3*t] = expert, tiles[3*t+1] = first sorted row, tiles[3*t+2] = number of rows (1..R)
template <typename DEC, int R>
static void mul_mat_q_moe_tiles(const char * __restrict__ vx, const char * __restrict__ vy,
                                const int32_t * __restrict__ tiles, float * __restrict__ dst, const int ncols,
                                const int nrows, const size_t expert_stride, const size_t row_stride,
                                const size_t y_row_stride, const size_t dst_row_stride,
                                const sycl::nd_item<2> & it) {
    const int t   = it.get_group(0);
    const int col = it.get_global_id(1);
    if (col >= nrows) {
        return;
    }
    const int e  = tiles[3 * t + 0];
    const int r0 = tiles[3 * t + 1];
    const int nr = tiles[3 * t + 2];

    using block_t       = typename DEC::block_t;
    constexpr int sub   = DEC::qk / 32;
    const int     nsb   = ncols / 32;
    const block_t * x   = (const block_t *) (vx + (size_t) e * expert_stride + (size_t) col * row_stride);
    const char *    y0  = vy + (size_t) r0 * y_row_stride;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (int sb = 0; sb < nsb; ++sb) {
        int         w[8];
        float       mw = 0.0f;
        const float dw = DEC::dec(x + sb / sub, sb % sub, w, mw);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < nr) {
                const block_q8_1 * yb = (const block_q8_1 *) (y0 + (size_t) r * y_row_stride) + sb;
                const int *        q8 = (const int *) yb->qs;
                int                s  = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s = dpct::dp4a(w[k], q8[k], s);
                }
                if constexpr (DEC::has_min) {
                    const sycl::float2 ds = yb->ds.convert<float, sycl::rounding_mode::automatic>();
                    acc[r] += dw * ds.x() * (float) s + mw * ds.y();
                } else {
                    acc[r] += dw * (float) yb->ds[0] * (float) s;
                }
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < nr) {
            *(float *) ((char *) dst + (size_t) (r0 + r) * dst_row_stride + (size_t) col * sizeof(float)) = acc[r];
        }
    }
}

template <typename DEC, int R>
static void launch_mul_mat_q_moe_tiles(const void * vx, const void * vy, const int32_t * tiles, int n_tiles,
                                       float * dst, int ncols, int nrows, size_t expert_stride, size_t row_stride,
                                       size_t y_row_stride, size_t dst_row_stride, dpct::queue_ptr stream) {
    constexpr int  WG = 128;
    const int      ng = (nrows + WG - 1) / WG;
    sycl::range<2> gsz((size_t) n_tiles, (size_t) ng * WG);
    sycl::range<2> lsz(1, WG);
    stream->parallel_for(sycl::nd_range<2>(gsz, lsz), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        mul_mat_q_moe_tiles<DEC, R>((const char *) vx, (const char *) vy, tiles, dst, ncols, nrows, expert_stride,
                                    row_stride, y_row_stride, dst_row_stride, it);
    });
}

template <typename DEC>
static bool launch_moe_tiles_r(int R, const void * vx, const void * vy, const int32_t * tiles, int n_tiles, float * dst,
                               int ncols, int nrows, size_t expert_stride, size_t row_stride, size_t y_row_stride,
                               size_t dst_row_stride, dpct::queue_ptr stream) {
    switch (R) {
        case 4:  launch_mul_mat_q_moe_tiles<DEC, 4>(vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream); return true;
        case 8:  launch_mul_mat_q_moe_tiles<DEC, 8>(vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream); return true;
        case 16: launch_mul_mat_q_moe_tiles<DEC, 16>(vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream); return true;
        default: return false;
    }
}

// one-token MoE GEMV: group(0) = expert slot k, S adjacent lanes per output row
template <typename DEC, int S>
static void mul_mat_vec_moe_gemv(const char * __restrict__ vx, const char * __restrict__ vy,
                                 const int32_t * __restrict__ ids, float * __restrict__ dst, const int ncols,
                                 const int nrows, const size_t expert_stride, const size_t row_stride,
                                 const size_t y_row_stride, const size_t dst_row_stride,
                                 const sycl::nd_item<2> & it,
                                 const int n_used_tok = 0, const int ids_tok_stride = 0,
                                 const size_t y_tok_stride = 0, const size_t dst_tok_stride = 0) {
    const int  kg    = it.get_group(0);
    const int  tok   = n_used_tok > 0 ? kg / n_used_tok : 0;
    const int  k     = n_used_tok > 0 ? kg % n_used_tok : kg;
    const int  gid   = it.get_global_id(1);
    const int  row   = gid / S;
    const int  s     = gid % S;
    const bool valid = row < nrows;

    using block_t     = typename DEC::block_t;
    constexpr int sub = DEC::qk / 32;
    const int     nsb = ncols / 32;
    const int     e   = ids[(size_t) tok * ids_tok_stride + k];

    float acc = 0.0f;
    // e == -1: skipped slot (no expert), the dst row is written as 0 like ggml-cpu and upstream's kernels do;
    // the whole work-group takes this branch, so the sub-group reduction below stays uniform
    if (valid && e >= 0) {
        const block_t *    x =(const block_t *) (vx + (size_t) e * expert_stride + (size_t) row * row_stride);
        const block_q8_1 * y = (const block_q8_1 *) (vy + (size_t) tok * y_tok_stride + (size_t) k * y_row_stride);
#pragma unroll 4
        for (int sb = s; sb < nsb; sb += S) {
            int         w[8];
            float       mw = 0.0f;
            const float dw = DEC::dec(x + sb / sub, sb % sub, w, mw);
            const int * q8 = (const int *) y[sb].qs;
            int         si = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                si = dpct::dp4a(w[j], q8[j], si);
            }
            if constexpr (DEC::has_min) {
                const sycl::float2 ds = y[sb].ds.convert<float, sycl::rounding_mode::automatic>();
                acc += dw * ds.x() * (float) si + mw * ds.y();
            } else {
                acc += dw * (float) y[sb].ds[0] * (float) si;
            }
        }
    }
#pragma unroll
    for (int mask = S / 2; mask > 0; mask >>= 1) {
        acc += dpct::permute_sub_group_by_xor(it.get_sub_group(), acc, mask);
    }
    if (valid && s == 0) {
        *(float *) ((char *) dst + (size_t) tok * dst_tok_stride + (size_t) k * dst_row_stride + (size_t) row * sizeof(float)) = acc;
    }
}

template <typename DEC, int S>
static void launch_mul_mat_vec_moe_gemv_tokens(const void * vx, const void * vy, const int32_t * ids, int n_used, int ntok,
                                               float * dst, int ncols, int nrows, size_t expert_stride, size_t row_stride,
                                               size_t y_row_stride, size_t dst_row_stride, int ids_tok_stride,
                                               size_t y_tok_stride, size_t dst_tok_stride, dpct::queue_ptr stream) {
    constexpr int  WG = 128;
    const int      ng = (nrows * S + WG - 1) / WG;
    sycl::range<2> gsz((size_t) n_used * ntok, (size_t) ng * WG);
    sycl::range<2> lsz(1, WG);
    stream->parallel_for(sycl::nd_range<2>(gsz, lsz), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        mul_mat_vec_moe_gemv<DEC, S>((const char *) vx, (const char *) vy, ids, dst, ncols, nrows, expert_stride,
                                     row_stride, y_row_stride, dst_row_stride, it, n_used, ids_tok_stride, y_tok_stride,
                                     dst_tok_stride);
    });
}

template <typename DEC>
static bool launch_moe_gemv_tokens_s(int S, const void * vx, const void * vy, const int32_t * ids, int n_used, int ntok,
                                     float * dst, int ncols, int nrows, size_t expert_stride, size_t row_stride,
                                     size_t y_row_stride, size_t dst_row_stride, int its, size_t yts, size_t dts,
                                     dpct::queue_ptr stream) {
    switch (S) {
        case 1:  launch_mul_mat_vec_moe_gemv_tokens<DEC, 1>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); return true;
        case 2:  launch_mul_mat_vec_moe_gemv_tokens<DEC, 2>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); return true;
        case 4:  launch_mul_mat_vec_moe_gemv_tokens<DEC, 4>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); return true;
        case 8:  launch_mul_mat_vec_moe_gemv_tokens<DEC, 8>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); return true;
        case 16: launch_mul_mat_vec_moe_gemv_tokens<DEC, 16>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); return true;
        default: return false;
    }
}

// GGML_SYCL_MOE_Q8_WIDE=S (17 Nov 2026): q8_0 expert rows read as 8-byte words, 4 blocks (136 bytes) per step.
template <int S>
static void mul_mat_vec_moe_q8w_tokens(const char * __restrict__ vx, const char * __restrict__ vy,
                                       const int32_t * __restrict__ ids, float * __restrict__ dst, const int ncols,
                                       const int nrows, const size_t expert_stride, const size_t row_stride,
                                       const size_t y_row_stride, const size_t dst_row_stride,
                                       const sycl::nd_item<2> & it, const int n_used_tok, const int ids_tok_stride,
                                       const size_t y_tok_stride, const size_t dst_tok_stride) {
    const int  kg    = it.get_group(0);
    const int  tok   = kg / n_used_tok;
    const int  k     = kg % n_used_tok;
    const int  gid   = it.get_global_id(1);
    const int  row   = gid / S;
    const int  s     = gid % S;
    const bool valid = row < nrows;
    const int  ngr   = ncols / 128;
    const int  e     = ids[(size_t) tok * ids_tok_stride + k];

    float acc = 0.0f;
    if (valid && e >= 0) {  // e == -1: skipped slot, the dst row is written as 0
        const uint64_t *   x =(const uint64_t *) (vx + (size_t) e * expert_stride + (size_t) row * row_stride);
        const block_q8_1 * y = (const block_q8_1 *) (vy + (size_t) tok * y_tok_stride + (size_t) k * y_row_stride);
        for (int g = s; g < ngr; g += S) {
            uint32_t w[34];
#pragma unroll
            for (int i = 0; i < 17; ++i) {
                const uint64_t v = x[g * 17 + i];
                w[2 * i]     = (uint32_t) v;
                w[2 * i + 1] = (uint32_t) (v >> 32);
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const int          wb = (b * 34) / 4;  // word holding the block's first byte: 0, 8, 17, 25
                const block_q8_1 & yb = y[g * 4 + b];
                const int *        q8 = (const int *) yb.qs;
                int                si = 0;
                uint16_t           dbits;
                if (b & 1) {
                    dbits = (uint16_t) (w[wb] >> 16);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        si = dpct::dp4a((int) w[wb + 1 + j], q8[j], si);
                    }
                } else {
                    dbits = (uint16_t) (w[wb] & 0xffff);
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        si = dpct::dp4a((int) ((w[wb + j] >> 16) | (w[wb + j + 1] << 16)), q8[j], si);
                    }
                }
                const float d = (float) sycl::bit_cast<sycl::half>(dbits);
                acc += d * (float) yb.ds[0] * (float) si;
            }
        }
    }
#pragma unroll
    for (int mask = S / 2; mask > 0; mask >>= 1) {
        acc += dpct::permute_sub_group_by_xor(it.get_sub_group(), acc, mask);
    }
    if (valid && s == 0) {
        *(float *) ((char *) dst + (size_t) tok * dst_tok_stride + (size_t) k * dst_row_stride + (size_t) row * sizeof(float)) = acc;
    }
}

template <int S>
static void launch_mul_mat_vec_moe_q8w_tokens(const void * vx, const void * vy, const int32_t * ids, int n_used, int ntok,
                                              float * dst, int ncols, int nrows, size_t expert_stride, size_t row_stride,
                                              size_t y_row_stride, size_t dst_row_stride, int ids_tok_stride,
                                              size_t y_tok_stride, size_t dst_tok_stride, dpct::queue_ptr stream) {
    constexpr int  WG = 128;
    const int      ng = (nrows * S + WG - 1) / WG;
    sycl::range<2> gsz((size_t) n_used * ntok, (size_t) ng * WG);
    sycl::range<2> lsz(1, WG);
    stream->parallel_for(sycl::nd_range<2>(gsz, lsz), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        mul_mat_vec_moe_q8w_tokens<S>((const char *) vx, (const char *) vy, ids, dst, ncols, nrows, expert_stride,
                                      row_stride, y_row_stride, dst_row_stride, it, n_used, ids_tok_stride, y_tok_stride,
                                      dst_tok_stride);
    });
}

static bool moe_q8w_tokens(const void * vx, const void * vy, const int32_t * ids, int n_used, int ntok, float * dst,
                           int ncols, int nrows, size_t expert_stride, size_t row_stride, size_t y_row_stride,
                           size_t dst_row_stride, int its, size_t yts, size_t dts, dpct::queue_ptr stream) {
    static const int S = [] { const char * e = getenv("GGML_SYCL_MOE_Q8_WIDE"); const int v = e ? atoi(e) : 0;
                              return (v == 1 || v == 2 || v == 4) ? v : 0; }();
    if (S == 0) return false;
    if (ncols % 128 != 0 || ((uintptr_t) vx) % 8 != 0 || expert_stride % 8 != 0 || row_stride % 8 != 0 ||
        row_stride != (size_t) ncols / QK8_0 * sizeof(block_q8_0)) {
        static int said = 0;
        if (said < 4) { said++; fprintf(stderr, "[sycl] GGML_SYCL_MOE_Q8_WIDE: not used (k=%d rows=%d row_stride=%zu expert_stride=%zu ptr%%8=%d)\n",
                                        ncols, nrows, row_stride, expert_stride, (int) (((uintptr_t) vx) % 8)); }
        return false;
    }
    static bool said = false;
    if (!said) { said = true; fprintf(stderr, "[sycl] GGML_SYCL_MOE_Q8_WIDE: in use (S=%d, first: rows=%d k=%d tokens=%d)\n", S, nrows, ncols, ntok); }
    switch (S) {
        case 1: launch_mul_mat_vec_moe_q8w_tokens<1>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); return true;
        case 2: launch_mul_mat_vec_moe_q8w_tokens<2>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); return true;
        case 4: launch_mul_mat_vec_moe_q8w_tokens<4>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); return true;
        default: return false;
    }
}

// all tokens of a few-token batch in one launch; same S choice as ggml_sycl_mul_mat_vec_moe_gemv (per token)
bool ggml_sycl_mul_mat_vec_moe_gemv_tokens(enum ggml_type type, const void * vx, const void * vy, const int32_t * ids,
                                           int n_used, int ntok, float * dst, int ncols, int nrows, size_t expert_stride,
                                           size_t row_stride, size_t y_row_stride, size_t dst_row_stride,
                                           int ids_tok_stride, size_t y_tok_stride, size_t dst_tok_stride,
                                           dpct::queue_ptr stream) {
    static const int s_env = [] {
        const char * e = getenv("GGML_SYCL_MOE_GEMV_S");
        return e ? atoi(e) : 0;
    }();
    const int nsb = ncols / 32;
    int       S   = s_env;
    if (S <= 0) {
        S = 1;
        while (S < 16 && (int64_t) nrows * n_used * S < 32768 && 2 * S <= nsb) {
            S *= 2;
        }
    }
    // 17 Nov 2026: GGML_SYCL_MOE_TOK_S / _S_Q8 / _S_Q51 = lanes per row for this tokens path only (1,2,4,8,16);
    // the rule above counts one token, so the K = 640 down projection gets S = 1 (one lane walks a whole row)
    if (s_env <= 0) {
        auto envs = [](const char * n) { const char * e = getenv(n); const int v = e ? atoi(e) : 0; return (v == 1 || v == 2 || v == 4 || v == 8 || v == 16) ? v : 0; };
        static const int ts = envs("GGML_SYCL_MOE_TOK_S"), ts8 = envs("GGML_SYCL_MOE_TOK_S_Q8"), ts51 = envs("GGML_SYCL_MOE_TOK_S_Q51");
        const int t = (type == GGML_TYPE_Q8_0 && ts8) ? ts8 : (type == GGML_TYPE_Q5_1 && ts51) ? ts51 : ts;
        if (t) {
            static int said = 0;
            if (said < 4) { said++; fprintf(stderr, "[sycl] GGML_SYCL_MOE_TOK_S: in use (%s rows=%d k=%d tokens=%d: S %d -> %d)\n", ggml_type_name(type), nrows, ncols, ntok, S, t); }
            S = t;
        }
    }
#define MOE_TOK_ARGS S, vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, ids_tok_stride, y_tok_stride, dst_tok_stride, stream
    switch (type) {
        case GGML_TYPE_IQ3_S:  return launch_moe_gemv_tokens_s<moe_dec_iq3_s>(MOE_TOK_ARGS);
        case GGML_TYPE_IQ4_NL: return launch_moe_gemv_tokens_s<moe_dec_iq4_nl>(MOE_TOK_ARGS);
        case GGML_TYPE_Q8_0: {
            static const bool q8 = [] { const char * e = getenv("GGML_SYCL_MOE_GEMV_Q8"); return e && atoi(e) != 0; }();
            if (!q8) return false;
            if (moe_q8w_tokens(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride,
                               dst_row_stride, ids_tok_stride, y_tok_stride, dst_tok_stride, stream)) {
                return true;
            }
            return launch_moe_gemv_tokens_s<moe_dec_q8_0>(MOE_TOK_ARGS);
        }
        case GGML_TYPE_IQ4_XS: return launch_moe_gemv_tokens_s<moe_dec_iq4_xs>(MOE_TOK_ARGS);
        case GGML_TYPE_Q4_K:   return launch_moe_gemv_tokens_s<moe_dec_q4_k>(MOE_TOK_ARGS);
        case GGML_TYPE_Q5_K:   return launch_moe_gemv_tokens_s<moe_dec_q5_k>(MOE_TOK_ARGS);
        case GGML_TYPE_Q5_1:   return launch_moe_gemv_tokens_s<moe_dec_q5_1>(MOE_TOK_ARGS);
        default: return false;
    }
#undef MOE_TOK_ARGS
}

template <typename DEC, int S>
static void launch_mul_mat_vec_moe_gemv(const void * vx, const void * vy, const int32_t * ids, int n_used,
                                        float * dst, int ncols, int nrows, size_t expert_stride, size_t row_stride,
                                        size_t y_row_stride, size_t dst_row_stride, dpct::queue_ptr stream) {
    constexpr int  WG = 128;
    const int      ng = (nrows * S + WG - 1) / WG;
    sycl::range<2> gsz((size_t) n_used, (size_t) ng * WG);
    sycl::range<2> lsz(1, WG);
    stream->parallel_for(sycl::nd_range<2>(gsz, lsz), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        mul_mat_vec_moe_gemv<DEC, S>((const char *) vx, (const char *) vy, ids, dst, ncols, nrows, expert_stride,
                                     row_stride, y_row_stride, dst_row_stride, it);
    });
}

template <typename DEC>
static bool launch_moe_gemv_s(int S, const void * vx, const void * vy, const int32_t * ids, int n_used, float * dst,
                              int ncols, int nrows, size_t expert_stride, size_t row_stride, size_t y_row_stride,
                              size_t dst_row_stride, dpct::queue_ptr stream) {
    switch (S) {
        case 1:  launch_mul_mat_vec_moe_gemv<DEC, 1>(vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream); return true;
        case 2:  launch_mul_mat_vec_moe_gemv<DEC, 2>(vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream); return true;
        case 4:  launch_mul_mat_vec_moe_gemv<DEC, 4>(vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream); return true;
        case 8:  launch_mul_mat_vec_moe_gemv<DEC, 8>(vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream); return true;
        case 16: launch_mul_mat_vec_moe_gemv<DEC, 16>(vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream); return true;
        default: return false;
    }
}

bool ggml_sycl_mul_mat_vec_moe_gemv(enum ggml_type type, const void * vx, const void * vy, const int32_t * ids,
                                    int n_used, float * dst, int ncols, int nrows, size_t expert_stride,
                                    size_t row_stride, size_t y_row_stride, size_t dst_row_stride,
                                    dpct::queue_ptr stream) {
    static const int s_env = [] {
        const char * e = getenv("GGML_SYCL_MOE_GEMV_S");
        return e ? atoi(e) : 0;
    }();
    const int nsb = ncols / 32;
    int       S   = s_env;
    if (S <= 0) {
        S = 1;
        while (S < 16 && (int64_t) nrows * n_used * S < 32768 && 2 * S <= nsb) {
            S *= 2;
        }
    }
    switch (type) {
        case GGML_TYPE_IQ3_S:  return launch_moe_gemv_s<moe_dec_iq3_s>(S, vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_IQ4_NL: return launch_moe_gemv_s<moe_dec_iq4_nl>(S, vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_Q8_0: {  // A770: the stock fused GEMV is faster for Q8_0 (59 vs 64-79 us); B70: GGML_SYCL_MOE_GEMV_Q8=1 to compare
            static const bool q8 = [] { const char * e = getenv("GGML_SYCL_MOE_GEMV_Q8"); return e && atoi(e) != 0; }();
            if (!q8) return false;
            return launch_moe_gemv_s<moe_dec_q8_0>(S, vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        }
        case GGML_TYPE_IQ4_XS: return launch_moe_gemv_s<moe_dec_iq4_xs>(S, vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_Q4_K:   return launch_moe_gemv_s<moe_dec_q4_k>(S, vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_Q5_K:   return launch_moe_gemv_s<moe_dec_q5_k>(S, vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_Q5_1:   return launch_moe_gemv_s<moe_dec_q5_1>(S, vx, vy, ids, n_used, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        default: return false;
    }
}

// Tiled MoE kernel for reordered Q4_K experts (per-expert SoA: all qs, then all scales, then all d/dmin; see
// reorder_qw_q4_k_moe). Same tiles and arithmetic as mul_mat_q_moe_tiles<moe_dec_q4_k, R>. Without it a reordered
// expert matrix has no batch kernel and every expert goes through its own small matmul (B70: 5.6 ms per call).
template <int R>
static void mul_mat_q4k_reorder_moe_tiles(const char * __restrict__ vx, const char * __restrict__ vy,
                                          const int32_t * __restrict__ tiles, float * __restrict__ dst, const int ncols,
                                          const int nrows, const size_t expert_stride, const size_t y_row_stride,
                                          const size_t dst_row_stride, const sycl::nd_item<2> & it) {
    const int t   = it.get_group(0);
    const int col = it.get_global_id(1);
    if (col >= nrows) {
        return;
    }
    const int e  = tiles[3 * t + 0];
    const int r0 = tiles[3 * t + 1];
    const int nr = tiles[3 * t + 2];

    const int     nsb  = ncols / 32;
    const int     bpr  = ncols / QK_K;                  // blocks per weight row
    const size_t  nb   = (size_t) nrows * bpr;          // blocks per expert
    const uint8_t * base = (const uint8_t *) vx + (size_t) e * expert_stride;
    const uint8_t * qs0  = base + (size_t) col * bpr * (QK_K / 2);
    const uint8_t * sc0  = base + nb * (QK_K / 2) + (size_t) col * bpr * K_SCALE_SIZE;
    const sycl::half2 * dm0 = (const sycl::half2 *) (base + nb * (QK_K / 2) + nb * K_SCALE_SIZE) + (size_t) col * bpr;
    const char *    y0   = vy + (size_t) r0 * y_row_stride;

    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r] = 0.0f;
    }
    for (int sb = 0; sb < nsb; ++sb) {
        const int       ib   = sb / 8;
        const int       ib32 = sb % 8;
        const uint8_t * qs   = qs0 + (size_t) ib * (QK_K / 2) + 32 * (ib32 / 2);
        const int       sh   = 4 * (ib32 % 2);
        int             w[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = (moe_load_int_a2(qs + 4 * k) >> sh) & 0x0F0F0F0F;
        }
        int sc, mn;
        moe_scale_min_k4(ib32, sc0 + (size_t) ib * K_SCALE_SIZE, sc, mn);
        const sycl::float2 dm = dm0[ib].convert<float, sycl::rounding_mode::automatic>();
        const float        mw = -dm.y() * mn;
        const float        dw = dm.x() * sc;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (r < nr) {
                const block_q8_1 * yb = (const block_q8_1 *) (y0 + (size_t) r * y_row_stride) + sb;
                const int *        q8 = (const int *) yb->qs;
                int                s  = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    s = dpct::dp4a(w[k], q8[k], s);
                }
                const sycl::float2 ds = yb->ds.convert<float, sycl::rounding_mode::automatic>();
                acc[r] += dw * ds.x() * (float) s + mw * ds.y();
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (r < nr) {
            *(float *) ((char *) dst + (size_t) (r0 + r) * dst_row_stride + (size_t) col * sizeof(float)) = acc[r];
        }
    }
}

template <int R>
static void launch_mul_mat_q4k_reorder_moe_tiles(const void * vx, const void * vy, const int32_t * tiles, int n_tiles,
                                                 float * dst, int ncols, int nrows, size_t expert_stride,
                                                 size_t y_row_stride, size_t dst_row_stride, dpct::queue_ptr stream) {
    constexpr int  WG = 128;
    const int      ng = (nrows + WG - 1) / WG;
    sycl::range<2> gsz((size_t) n_tiles, (size_t) ng * WG);
    sycl::range<2> lsz(1, WG);
    stream->parallel_for(sycl::nd_range<2>(gsz, lsz), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        mul_mat_q4k_reorder_moe_tiles<R>((const char *) vx, (const char *) vy, tiles, dst, ncols, nrows, expert_stride,
                                         y_row_stride, dst_row_stride, it);
    });
}

bool ggml_sycl_mul_mat_q4k_reorder_moe_tiles(int R, const void * vx, const void * vy, const int32_t * tiles, int n_tiles,
                                             float * dst, int ncols, int nrows, size_t expert_stride,
                                             size_t y_row_stride, size_t dst_row_stride, dpct::queue_ptr stream) {
    if (ncols % QK_K != 0) {
        return false;
    }
    switch (R) {
        case 4:  launch_mul_mat_q4k_reorder_moe_tiles<4>(vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, y_row_stride, dst_row_stride, stream); return true;
        case 8:  launch_mul_mat_q4k_reorder_moe_tiles<8>(vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, y_row_stride, dst_row_stride, stream); return true;
        case 16: launch_mul_mat_q4k_reorder_moe_tiles<16>(vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, y_row_stride, dst_row_stride, stream); return true;
        default: return false;
    }
}

bool ggml_sycl_moe_tiles_supported(enum ggml_type type) {
    return type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ4_XS ||
           type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q5_1;
}

bool ggml_sycl_mul_mat_q_moe_tiles(enum ggml_type type, int R, const void * vx, const void * vy, const int32_t * tiles,
                                   int n_tiles, float * dst, int ncols, int nrows, size_t expert_stride,
                                   size_t row_stride, size_t y_row_stride, size_t dst_row_stride,
                                   dpct::queue_ptr stream) {
    switch (type) {
        case GGML_TYPE_IQ3_S:  return launch_moe_tiles_r<moe_dec_iq3_s>(R, vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_IQ4_NL: return launch_moe_tiles_r<moe_dec_iq4_nl>(R, vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_Q8_0: {
            static const bool q8a = [] { const char * e = getenv("GGML_SYCL_MOE_Q8_ALIGNED"); return e && atoi(e) != 0; }();
            if (q8a && ((uintptr_t) vx) % 4 == 0 && row_stride % 4 == 0 && expert_stride % 4 == 0 && (ncols / QK8_0) % 2 == 0 &&
                row_stride == (size_t) ncols / QK8_0 * sizeof(block_q8_0)) {
                static bool said = false;
                if (!said) { said = true; fprintf(stderr, "[sycl] GGML_SYCL_MOE_Q8_ALIGNED: in use (tiles, first: rows=%d k=%d R=%d)\n", nrows, ncols, R); }
                return launch_moe_tiles_r<moe_dec_q8_0a>(R, vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
            }
            return launch_moe_tiles_r<moe_dec_q8_0>(R, vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        }
        case GGML_TYPE_IQ4_XS: return launch_moe_tiles_r<moe_dec_iq4_xs>(R, vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_Q4_K:   return launch_moe_tiles_r<moe_dec_q4_k>(R, vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_Q5_K:   return launch_moe_tiles_r<moe_dec_q5_k>(R, vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        case GGML_TYPE_Q5_1:   return launch_moe_tiles_r<moe_dec_q5_1>(R, vx, vy, tiles, n_tiles, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, stream);
        default: return false;
    }
}

// src1_row_stride: 0 for shared src1 (gate/up proj), else per-expert stride (down proj).
template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void mul_mat_vec_q_moe(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    const sycl::nd_item<3> & item_ct1) {

    const int expert_idx = item_ct1.get_group(1);
    const int i02        = ids_dev[expert_idx];

    const char * vy = (const char *) vy_base + (size_t) expert_idx * src1_row_stride;
    float *      dst = (float *) ((char *) dst_base + (size_t) expert_idx * dst_row_stride);

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (row >= nrows) {
        return;
    }

    if (i02 == -1) { // skipped slot
        if (item_ct1.get_local_id(2) == 0) {
            dst[row] = 0.0f;
        }
        return;
    }

    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;

    const int     blocks_per_row  = ncols / qk;
    constexpr int blocks_per_warp = (vdr * WARP_SIZE + qi - 1) / qi;

    float tmp = 0.0f;

    const block_q_t *  x = (const block_q_t *) vx;
    const block_q8_1 * y = (const block_q8_1 *) vy;

    for (int i = item_ct1.get_local_id(2) / (qi / vdr); i < blocks_per_row; i += blocks_per_warp) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (qk / QK8_1);

        for (size_t elem = 0; elem < qi / vdr; elem += WARP_SIZE) {
            const int iqs = elem + vdr * (item_ct1.get_local_id(2) % (qi / vdr));
            tmp += vec_dot_q_sycl(&x[ibx], &y[iby], iqs);
        }
    }

#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[row] = tmp;
    }
}

template <int qk, int qi, typename block_q_t, int vdr, vec_dot_q_sycl_t vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    dpct::queue_ptr stream) {
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe<qk, qi, block_q_t, vdr, vec_dot_q_sycl>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    expert_weight_stride, dst_row_stride, src1_row_stride, item);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(enum ggml_type src0_type) {
    switch (src0_type) {
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_MXFP4:
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id(
    enum ggml_type     src0_type,
    const void *       vx_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             src1_row_stride,
    dpct::queue_ptr    stream) {
    if (!ggml_sycl_mul_mat_vec_q_id_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q4_0:
            launch_mul_mat_vec_q_moe<QK4_0, QI4_0, block_q4_0, VDR_Q4_0_Q8_1_MMVQ, vec_dot_q4_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q4_1:
            launch_mul_mat_vec_q_moe<QK4_1, QI4_1, block_q4_1, VDR_Q4_1_Q8_1_MMVQ, vec_dot_q4_1_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q5_0:
            launch_mul_mat_vec_q_moe<QK5_0, QI5_0, block_q5_0, VDR_Q5_0_Q8_1_MMVQ, vec_dot_q5_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q5_1:
            launch_mul_mat_vec_q_moe<QK5_1, QI5_1, block_q5_1, VDR_Q5_1_Q8_1_MMVQ, vec_dot_q5_1_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe<QK8_0, QI8_0, block_q8_0, VDR_Q8_0_Q8_1_MMVQ, vec_dot_q8_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q2_0:
            launch_mul_mat_vec_q_moe<QK2_0, QI2_0, block_q2_0, VDR_Q2_0_Q8_1_MMVQ, vec_dot_q2_0_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q2_K:
            launch_mul_mat_vec_q_moe<QK_K, QI2_K, block_q2_K, VDR_Q2_K_Q8_1_MMVQ, vec_dot_q2_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_moe<QK_K, QI3_K, block_q3_K, VDR_Q3_K_Q8_1_MMVQ, vec_dot_q3_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe<QK_K, QI4_K, block_q4_K, VDR_Q4_K_Q8_1_MMVQ, vec_dot_q4_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe<QK_K, QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe<QK_K, QI6_K, block_q6_K, VDR_Q6_K_Q8_1_MMVQ, vec_dot_q6_K_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_moe<QK_MXFP4, QI_MXFP4, block_mxfp4, VDR_MXFP4_Q8_1_MMVQ, vec_dot_mxfp4_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_NVFP4:
            launch_mul_mat_vec_q_moe<QK_NVFP4, QI_NVFP4, block_nvfp4, VDR_NVFP4_Q8_1_MMVQ, vec_dot_nvfp4_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XXS:
            launch_mul_mat_vec_q_moe<QK_K, QI2_XXS/2, block_iq2_xxs, VDR_IQ2_XXS_Q8_1_MMVQ, vec_dot_iq2_xxs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_IQ2_XS:
            launch_mul_mat_vec_q_moe<QK_K, QI2_XS/2, block_iq2_xs, VDR_IQ2_XS_Q8_1_MMVQ, vec_dot_iq2_xs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_IQ2_S:
            launch_mul_mat_vec_q_moe<QK_K, QI2_S/2, block_iq2_s, VDR_IQ2_S_Q8_1_MMVQ, vec_dot_iq2_s_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_IQ3_XXS:
            launch_mul_mat_vec_q_moe<QK_K, QI3_XXS/2, block_iq3_xxs, VDR_IQ3_XXS_Q8_1_MMVQ, vec_dot_iq3_xxs_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_IQ3_S:
            launch_mul_mat_vec_q_moe<QK_K, QI3_S/2, block_iq3_s, VDR_IQ3_S_Q8_1_MMVQ, vec_dot_iq3_s_q8_1_adapter>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_IQ1_S:
            launch_mul_mat_vec_q_moe<QK_K, QI1_S, block_iq1_s, VDR_IQ1_S_Q8_1_MMVQ, vec_dot_iq1_s_q8_1_moe>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_IQ1_M:
            launch_mul_mat_vec_q_moe<QK_K, QI1_S, block_iq1_m, VDR_IQ1_M_Q8_1_MMVQ, vec_dot_iq1_m_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_IQ4_NL:
            launch_mul_mat_vec_q_moe<QK4_NL, QI4_NL, block_iq4_nl, VDR_IQ4_NL_Q8_1_MMVQ, vec_dot_iq4_nl_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_IQ4_XS:
            launch_mul_mat_vec_q_moe<QK_K, QI4_XS/4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        default:
            return false;
    }
}

// Reorder (SoA) MoE expert GEMV: MoE expert/row/lane indexing (from mul_mat_vec_q_moe) with the
// dense-reorder per-block reads (from mul_mat_vec_q_reorder). Each expert slice in vx_base is a
// self-contained SoA, so nblocks = nrows*(ncols/qk) per expert and the constant expert stride holds.
template <typename reorder_vec_dot_q_sycl>
static void mul_mat_vec_q_moe_reorder(
    const void * __restrict__ vx_base, const void * __restrict__ vy_base,
    float * __restrict__ dst_base, const int32_t * __restrict__ ids_dev,
    const int ncols, const int nrows,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    const sycl::nd_item<3> & item_ct1,
    const int ids_tok_stride = 0, const size_t y_tok_stride = 0, const size_t dst_tok_stride = 0) {
    using block_type   = ggml_sycl_reordered::block_q_t<reorder_vec_dot_q_sycl::gtype>;
    using block_traits = typename block_type::traits;

    const int tok        = item_ct1.get_group(0);
    const int expert_idx = item_ct1.get_group(1);
    const int i02        = ids_dev[(size_t) tok * ids_tok_stride + expert_idx];

    const char * vy  = (const char *) vy_base + (size_t) tok * y_tok_stride + (size_t) expert_idx * src1_row_stride;
    float *      dst = (float *) ((char *) dst_base + (size_t) tok * dst_tok_stride + (size_t) expert_idx * dst_row_stride);

    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }

    const auto sg = item_ct1.get_sub_group();

    if (i02 == -1) { // skipped slot
        if (sg.leader()) {
            dst[row] = 0.0f;
        }
        return;
    }

    const char * vx = (const char *) vx_base + (size_t) i02 * expert_weight_stride;

    constexpr int vdr_mmvq = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0 ?
                            VDR_Q8_0_Q8_1_MMVQ : block_traits::vdr_mmvq;
    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    static_assert(blocks_per_subgroup > 0);
    static_assert(block_elements_per_subgroup > 0);

    float partial_sum = 0.0f;
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int ibx = row * blocks_per_row + i;

        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);

        const int           iby            = i * block_type::block_to_q8_1_ratio();
        const int8_t *      q8_1_quant_ptr = (const int8_t *) vy + iby * QK8_1;
        const sycl::half2 * q8_1_ds_ptr    = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));

#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int iqs = elem + vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
            if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
                partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs, vdr_mmvq);
            } else {
                partial_sum += reorder_vec_dot_q_sycl()(vx, bx_offset, d_offset, q8_1_quant_ptr, q8_1_ds_ptr, iqs);
            }
        }
    }

    float sum = partial_sum;
    if constexpr (reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q8_0) {
        // Keep the accumulation order of the non-reordered MoE kernel.
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            sum += dpct::permute_sub_group_by_xor(sg, sum, mask);
        }
    } else {
        sum = sycl::reduce_over_group(sg, partial_sum, std::plus<>());
    }
    if (sg.leader()) {
        dst[row] = sum;
    }
}

template <typename reorder_vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe_reorder(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used,
    const size_t expert_weight_stride, const size_t dst_row_stride,
    const size_t src1_row_stride,
    dpct::queue_ptr stream) {
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    expert_weight_stride, dst_row_stride, src1_row_stride, item);
            });
    });
}

template <typename reorder_vec_dot_q_sycl>
static void launch_mul_mat_vec_q_moe_reorder_tokens(
    const void * vx_base, const void * vy, const int32_t * ids_dev,
    float * dst_base, const int ncols, const int nrows, const int n_experts_used, const int ntok,
    const size_t expert_weight_stride, const size_t dst_row_stride, const size_t src1_row_stride,
    const int ids_tok_stride, const size_t y_tok_stride, const size_t dst_tok_stride,
    dpct::queue_ptr stream) {
    // 17 Nov 2026: GGML_SYCL_MOE_TOK_WGY=N (1,2,4,8,16): N rows (sub-groups) per work-group instead of GGML_SYCL_MMV_Y
    static const int wgy = [] { const char * e = getenv("GGML_SYCL_MOE_TOK_WGY"); const int v = e ? atoi(e) : 0;
                                return (v == 2 || v == 4 || v == 8 || v == 16) ? v : GGML_SYCL_MMV_Y; }();
    if (wgy != GGML_SYCL_MMV_Y) {
        static bool said = false;
        if (!said) { said = true; fprintf(stderr, "[sycl] GGML_SYCL_MOE_TOK_WGY: in use (%d rows per work-group, rows=%d tokens=%d)\n", wgy, nrows, ntok); }
    }
    const int            block_num_y = (nrows + wgy - 1) / wgy;
    const sycl::range<3> block_nums((unsigned) ntok, (unsigned) n_experts_used, (unsigned) block_num_y);
    const sycl::range<3> block_dims(1, (unsigned) wgy, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl>(
                    vx_base, vy, dst_base, ids_dev, ncols, nrows,
                    expert_weight_stride, dst_row_stride, src1_row_stride, item,
                    ids_tok_stride, y_tok_stride, dst_tok_stride);
            });
    });
}

bool ggml_sycl_mul_mat_vec_q_id_reorder_tokens(
    enum ggml_type src0_type, const void * vx_base, const void * vy, const int32_t * ids_dev, float * dst_base,
    int ncols, int nrows, int n_experts_used, int ntok, size_t expert_weight_stride, size_t dst_row_stride,
    size_t src1_row_stride, int ids_tok_stride, size_t y_tok_stride, size_t dst_tok_stride, dpct::queue_ptr stream) {
    switch (src0_type) {
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe_reorder_tokens<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(vx_base, vy, ids_dev, dst_base, ncols, nrows,
                n_experts_used, ntok, expert_weight_stride, dst_row_stride, src1_row_stride, ids_tok_stride, y_tok_stride, dst_tok_stride, stream);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe_reorder_tokens<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(vx_base, vy, ids_dev, dst_base, ncols, nrows,
                n_experts_used, ntok, expert_weight_stride, dst_row_stride, src1_row_stride, ids_tok_stride, y_tok_stride, dst_tok_stride, stream);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe_reorder_tokens<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(vx_base, vy, ids_dev, dst_base, ncols, nrows,
                n_experts_used, ntok, expert_weight_stride, dst_row_stride, src1_row_stride, ids_tok_stride, y_tok_stride, dst_tok_stride, stream);
            return true;
        default:
            return false;
    }
}

bool ggml_sycl_mul_mat_vec_q_id_reorder(
    enum ggml_type     src0_type,
    const void *       vx_base,
    const void *       vy,
    const int32_t *    ids_dev,
    float *            dst_base,
    int                ncols,
    int                nrows,
    int                n_experts_used,
    size_t             expert_weight_stride,
    size_t             dst_row_stride,
    size_t             src1_row_stride,
    dpct::queue_ptr    stream) {
    if (!ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0_type)) {
        return false;
    }
    switch (src0_type) {
        case GGML_TYPE_Q8_0:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q8_0>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q3_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q3_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q4_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q5_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q5_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_Q6_K:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_Q6_K>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        case GGML_TYPE_MXFP4:
            launch_mul_mat_vec_q_moe_reorder<reorder_vec_dot_q_sycl<GGML_TYPE_MXFP4>>(
                vx_base, vy, ids_dev, dst_base, ncols, nrows, n_experts_used,
                expert_weight_stride, dst_row_stride, src1_row_stride, stream);
            return true;
        default:
            return false;
    }
}

template <typename reorder_vec_dot_q_sycl, int ncols_dst, int rows_per_sg>
static void launch_mul_mat_vec_q_reorder_glu_impl(const void * vx, const void * vgate, const void * vy, float * dst,
                                             const int ncols, const int nrows, const int stride_col_y_bytes,
                                             const int stride_col_dst, const ggml_glu_op glu_op,
                                             dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);

    constexpr size_t num_subgroups = WARP_SIZE;

    const int            block_num_y = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups * rows_per_sg);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);

    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl, ncols_dst, /*has_fusion=*/ true,
                                                        rows_per_sg>(
                                 vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op,
                                 nd_item);
                         });
    });
}

template <typename reorder_vec_dot_q_sycl, int ncols_dst>
static void launch_mul_mat_vec_q_reorder_glu(const void * vx, const void * vgate, const void * vy, float * dst,
                                             const int ncols, const int nrows, const int stride_col_y_bytes,
                                             const int stride_col_dst, const ggml_glu_op glu_op,
                                             dpct::queue_ptr stream) {
    // q4_K pairs rows for 3..4 columns, q5_K for 3..5
    constexpr int row_pair_max = reorder_vec_dot_q_sycl::gtype == GGML_TYPE_Q5_K ? 5 : 4;
    constexpr int rows_per_sg =
        reorder_vec_dot_shared_activations<reorder_vec_dot_q_sycl::gtype>::value && ncols_dst >= 3 &&
                ncols_dst <= row_pair_max
            ? 2
            : 1;
    launch_mul_mat_vec_q_reorder_glu_impl<reorder_vec_dot_q_sycl, ncols_dst, rows_per_sg>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream);
}

// ---------------------------------------------------------------------------
// Fused dense-FFN GEMV + GLU over the standard (non-reorder) weight layout.
//
// Unlike the reorder variant below, the two weights may carry different block
// types (e.g. an unsloth UD mix with an iq4_xs gate and a q5_K up), as long as
// both quantize in QK_K-sized super-blocks so that one q8_1 activation
// quantization serves both dots. Per-operand accumulation order matches
// mul_mat_vec_q exactly, so results are bit-identical to running the three
// nodes separately.
// ---------------------------------------------------------------------------
template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int ncols_dst>
static void mul_mat_vec_q_glu(const void * __restrict__ vxg, const void * __restrict__ vxu,
                              const void * __restrict__ vy, float * __restrict__ dst, const int ncols,
                              const int nrows, const int stride_col_y, const int stride_col_dst,
                              const ggml_glu_op glu_op, const sycl::nd_item<3> & item_ct1) {
    static_assert(QK_K % QK8_1 == 0);
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }
    const int     blocks_per_row  = ncols / QK_K;
    constexpr int blocks_per_warp_g = (vdr_g * WARP_SIZE + qi_g - 1) / qi_g;
    constexpr int blocks_per_warp_u = (vdr_u * WARP_SIZE + qi_u - 1) / qi_u;
    // one partial sum per output column, per operand
    float tmpg[ncols_dst] = {0.0f};
    float tmpu[ncols_dst] = {0.0f};
    const block_g_t  * xg = (const block_g_t *) vxg;
    const block_u_t  * xu = (const block_u_t *) vxu;
    const block_q8_1 * y  = (const block_q8_1 *) vy;
    for (int i = item_ct1.get_local_id(2) / (qi_g / vdr_g); i < blocks_per_row; i += blocks_per_warp_g) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (QK_K / QK8_1);
        for (size_t elem = 0; elem < qi_g / vdr_g; elem += WARP_SIZE) {
            const int iqs = elem + vdr_g * (item_ct1.get_local_id(2) % (qi_g / vdr_g));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                tmpg[j] += vec_dot_g(&xg[ibx], &y[j * stride_col_y + iby], iqs);
            }
        }
    }
    for (int i = item_ct1.get_local_id(2) / (qi_u / vdr_u); i < blocks_per_row; i += blocks_per_warp_u) {
        const int ibx = row * blocks_per_row + i;
        const int iby = i * (QK_K / QK8_1);
        for (size_t elem = 0; elem < qi_u / vdr_u; elem += WARP_SIZE) {
            const int iqs = elem + vdr_u * (item_ct1.get_local_id(2) % (qi_u / vdr_u));
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                tmpu[j] += vec_dot_u(&xu[ibx], &y[j * stride_col_y + iby], iqs);
            }
        }
    }
    // sum up partial sums and write back the activated product
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
            tmpg[j] += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpg[j], mask);
            tmpu[j] += dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmpu[j], mask);
        }
    }
    if (item_ct1.get_local_id(2) == 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            // uniform across the launch; the dispatcher only accepts SWIGLU and GEGLU
            const float gate = glu_op == GGML_GLU_OP_SWIGLU ? op_silu(tmpg[j]) : op_gelu(tmpg[j]);
            dst[j * stride_col_dst + row] = gate * tmpu[j];
        }
    }
}

template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u, int ncols_dst>
static void launch_mul_mat_vec_q_glu(const void * vxg, const void * vxu, const void * vy, float * dst,
                                     const int ncols, const int nrows, const int stride_col_y,
                                     const int stride_col_dst, const ggml_glu_op glu_op,
                                     dpct::queue_ptr stream) {
    GGML_ASSERT(ncols % QK_K == 0);
    const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                               qi_u, block_u_t, vdr_u, vec_dot_u, ncols_dst>(
                                 vxg, vxu, vy, dst, ncols, nrows, stride_col_y, stride_col_dst,
                                 glu_op, nd_item);
                         });
    });
}

// Dispatch the plain-layout fused GLU GEMV over the activation batch: ncols_dst
// selects the kernel's per-column template parameter. Returns false when the
// batch exceeds the instantiated range; the caller falls back to unfused nodes.
template <int qi_g, typename block_g_t, int vdr_g, vec_dot_q_sycl_t vec_dot_g,
          int qi_u, typename block_u_t, int vdr_u, vec_dot_q_sycl_t vec_dot_u>
static bool dispatch_mul_mat_vec_q_glu_plain(const void * vgate, const void * vup, const void * vy,
                                             float * dst, const int ncols, const int nrows,
                                             const int stride_col_y, const int stride_col_dst,
                                             const ggml_glu_op glu_op, dpct::queue_ptr stream,
                                             const int ncols_dst) {
    switch (ncols_dst) {
        case 1:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 1>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 2:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 2>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 3:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 3>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 4:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 4>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 5:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 5>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 6:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 6>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 7:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 7>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        case 8:
            launch_mul_mat_vec_q_glu<qi_g, block_g_t, vdr_g, vec_dot_g,
                                     qi_u, block_u_t, vdr_u, vec_dot_u, 8>(
                vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream);
            return true;
        default:
            return false;
    }
}

// Fused dense-FFN GEMV + GLU for weight pairs the reorder kernel does not cover.
// vgate/vup must be in the standard block layout; vy must be quantized with plain
// quantize_q8_1 (padded rows). stride_col_y is in block_q8_1 units.
// Returns false if the type pair or batch is unhandled; caller should fall back.
bool ggml_sycl_mul_mat_vec_q_glu_plain(enum ggml_type gate_type, enum ggml_type up_type,
                                       enum ggml_glu_op glu_op, const void * vgate, const void * vup,
                                       const void * vy, float * dst, int ncols, int nrows, int ncols_dst,
                                       int stride_col_y, int stride_col_dst, dpct::queue_ptr stream) {
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }
    if (ncols % QK_K != 0) {
        return false;
    }
    if (gate_type == GGML_TYPE_Q5_K && up_type == GGML_TYPE_Q5_K) {
        return dispatch_mul_mat_vec_q_glu_plain<QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1,
                                                QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    if (gate_type == GGML_TYPE_IQ4_XS && up_type == GGML_TYPE_IQ4_XS) {
        return dispatch_mul_mat_vec_q_glu_plain<QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1,
                                                QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    if (gate_type == GGML_TYPE_IQ4_XS && up_type == GGML_TYPE_Q5_K) {
        return dispatch_mul_mat_vec_q_glu_plain<QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1,
                                                QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    if (gate_type == GGML_TYPE_Q5_K && up_type == GGML_TYPE_IQ4_XS) {
        return dispatch_mul_mat_vec_q_glu_plain<QI5_K, block_q5_K, VDR_Q5_K_Q8_1_MMVQ, vec_dot_q5_K_q8_1,
                                                QI4_XS / 4, block_iq4_xs, VDR_IQ4_XS_Q8_1_MMVQ, vec_dot_iq4_xs_q8_1>(
            vgate, vup, vy, dst, ncols, nrows, stride_col_y, stride_col_dst, glu_op, stream, ncols_dst);
    }
    return false;
}

template <ggml_type type, int... Ns>
static bool mul_mat_vec_q_glu_reorder_ncols(enum ggml_glu_op glu_op, const void * vx, const void * vgate,
                                            const void * vy, float * dst, int ncols, int nrows, int ncols_dst,
                                            int stride_col_y_bytes, int stride_col_dst, dpct::queue_ptr stream) {
    using vec_dot = reorder_vec_dot_q_sycl<type>;

    auto launch = [&](auto I) -> bool {
        constexpr int n = decltype(I)::value;
        if (ncols_dst != n) {
            return false;
        }
        if constexpr (type == GGML_TYPE_Q4_K && n == 2) {
            if (nrows >= Q4_K_MMVQ_ROW_PAIR_MIN_NROWS) {
                launch_mul_mat_vec_q_reorder_glu_impl<vec_dot, 2, 2>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst, glu_op, stream);
                return true;
            }
        }
        launch_mul_mat_vec_q_reorder_glu<vec_dot, n>(vx, vgate, vy, dst, ncols, nrows, stride_col_y_bytes,
                                                     stride_col_dst, glu_op, stream);
        return true;
    };

    // unary fold over launch
    return (launch(std::integral_constant<int, Ns>{}) || ...);
}

bool ggml_sycl_mul_mat_vec_q_glu_reorder(enum ggml_type src0_type, enum ggml_glu_op glu_op, const void * vx,
                                         const void * vgate, const void * vy, float * dst, int ncols, int nrows,
                                         int ncols_dst, int stride_col_y_bytes, int stride_col_dst,
                                         dpct::queue_ptr stream) {
    if (glu_op != GGML_GLU_OP_SWIGLU && glu_op != GGML_GLU_OP_GEGLU) {
        return false;
    }

    if (src0_type == GGML_TYPE_Q4_K && ggml_sycl_q4k_v2() &&
        dispatch_mul_mat_vec_q4_k_v2<true>(vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes,
                                           stride_col_dst, glu_op, stream)) {
        return true;
    }

    switch (src0_type) {
        case GGML_TYPE_Q4_K:
            return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_Q4_K, 1, 2, 3, 4, 5, 6, 7, 8>(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        case GGML_TYPE_Q5_K:
            // fusion declines q5_K past 5 columns
            return mul_mat_vec_q_glu_reorder_ncols<GGML_TYPE_Q5_K, 1, 2, 3, 4, 5>(
                glu_op, vx, vgate, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        default:
            return false;
    }
}

// 17 Nov 2026: 9..16 activation columns of a reordered Q8_0 / Q4_K matrix in one launch (GGML_SYCL_MMVQ_WIDE)
template <ggml_type T, int N>
static void reorder_mmvq_wide_launch(const void * vx, const void * vy, float * dst, const int ncols, const int nrows,
                                     const int stride_col_y_bytes, const int stride_col_dst, dpct::queue_ptr stream) {
    constexpr size_t     num_subgroups = WARP_SIZE;
    const int            block_num_y   = ceil_div(nrows, GGML_SYCL_MMV_Y * (int) num_subgroups);
    const sycl::range<3> block_nums(1, 1, block_num_y);
    const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, num_subgroups * WARP_SIZE);
    stream->submit([&](sycl::handler & cgh) {
        cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> nd_item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                             mul_mat_vec_q_reorder_ncols<reorder_vec_dot_q_sycl<T>, N>(
                                 vx, /*vgate=*/ nullptr, vy, dst, ncols, nrows, stride_col_y_bytes, stride_col_dst,
                                 /*glu_op=*/ GGML_GLU_OP_SWIGLU, nd_item);
                         });
    });
}

template <ggml_type T>
static bool reorder_mmvq_wide_switch(const void * vx, const void * vy, float * dst, int ncols, int nrows, int ncols_dst,
                                     int scy, int scd, dpct::queue_ptr stream) {
    switch (ncols_dst) {
        case 9:  reorder_mmvq_wide_launch<T, 9>(vx, vy, dst, ncols, nrows, scy, scd, stream); return true;
        case 10: reorder_mmvq_wide_launch<T, 10>(vx, vy, dst, ncols, nrows, scy, scd, stream); return true;
        case 11: reorder_mmvq_wide_launch<T, 11>(vx, vy, dst, ncols, nrows, scy, scd, stream); return true;
        case 12: reorder_mmvq_wide_launch<T, 12>(vx, vy, dst, ncols, nrows, scy, scd, stream); return true;
        case 13: reorder_mmvq_wide_launch<T, 13>(vx, vy, dst, ncols, nrows, scy, scd, stream); return true;
        case 14: reorder_mmvq_wide_launch<T, 14>(vx, vy, dst, ncols, nrows, scy, scd, stream); return true;
        case 15: reorder_mmvq_wide_launch<T, 15>(vx, vy, dst, ncols, nrows, scy, scd, stream); return true;
        case 16: reorder_mmvq_wide_launch<T, 16>(vx, vy, dst, ncols, nrows, scy, scd, stream); return true;
        default: return false;
    }
}

bool ggml_sycl_mmvq_reorder_wide(enum ggml_type type, const void * vx, const void * vy, float * dst, int ncols,
                                 int nrows, int ncols_dst, int stride_col_y_bytes, int stride_col_dst,
                                 dpct::queue_ptr stream) {
    switch (type) {
        case GGML_TYPE_Q8_0:
            if (ncols % QK8_0 != 0) return false;
            return reorder_mmvq_wide_switch<GGML_TYPE_Q8_0>(vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        case GGML_TYPE_Q4_K:
            if (ncols % QK_K != 0) return false;
            return reorder_mmvq_wide_switch<GGML_TYPE_Q4_K>(vx, vy, dst, ncols, nrows, ncols_dst, stride_col_y_bytes, stride_col_dst, stream);
        default:
            return false;
    }
}

// ---- 17 Nov 2026: expert dedup over the tokens of a few-token MUL_MAT_ID batch (GGML_SYCL_MMID_DEDUP) ----
// kk[t] = slot of expert e in token t's ids (-1 if absent or t < tok). Returns false if (tok, k) is not e's first use.
template <int MAXT>
static __dpct_inline__ bool moe_dedup_slots(const int32_t * __restrict__ ids, const int its, const int n_used,
                                            const int ntok, const int tok, const int e, int (&kk)[MAXT]) {
    for (int t2 = 0; t2 < tok; ++t2) {
        for (int k2 = 0; k2 < n_used; ++k2) {
            if (ids[t2 * its + k2] == e) {
                return false;
            }
        }
    }
#pragma unroll
    for (int t2 = 0; t2 < MAXT; ++t2) {
        kk[t2] = -1;
        if (t2 >= tok && t2 < ntok) {
            for (int k2 = 0; k2 < n_used; ++k2) {
                if (ids[t2 * its + k2] == e) {
                    kk[t2] = k2;
                    break;
                }
            }
        }
    }
    return true;
}

// v2: (kt[j], kk[j]) = token and slot of the j-th of the C occurrences of e handled by this group (-1 = none); false if
// (tok, k) is not a chunk leader (its occurrence index is not a multiple of C)
template <int C>
static __dpct_inline__ bool moe_dedup_chunk(const int32_t * __restrict__ ids, const int its, const int n_used,
                                            const int ntok, const int tok, const int e, int (&kt)[C], int (&kk)[C]) {
    int occ = 0;
    for (int t2 = 0; t2 < tok; ++t2) {
        for (int k2 = 0; k2 < n_used; ++k2) {
            if (ids[t2 * its + k2] == e) {
                occ++;
                break;
            }
        }
    }
    if (occ % C != 0) {
        return false;
    }
#pragma unroll
    for (int j = 0; j < C; ++j) {
        kt[j] = -1;
        kk[j] = -1;
    }
    int n = 0;
    for (int t2 = tok; t2 < ntok && n < C; ++t2) {
        for (int k2 = 0; k2 < n_used; ++k2) {
            if (ids[t2 * its + k2] == e) {
#pragma unroll
                for (int j = 0; j < C; ++j) {
                    if (j == n) {
                        kt[j] = t2;
                        kk[j] = k2;
                    }
                }
                n++;
                break;
            }
        }
    }
    return true;
}

// v3: same result as moe_dedup_chunk, the scan spread over the lanes of the sub-group
template <int C, typename SG>
static __dpct_inline__ bool moe_dedup_chunk_sg(const SG & sg, const int32_t * __restrict__ ids, const int its,
                                               const int n_used, const int ntok, const int tok, const int e,
                                               int (&kt)[C], int (&kk)[C]) {
    const int lane = sg.get_local_linear_id();
    const int L    = sg.get_local_linear_range();
    int       cnt  = 0;
    for (int idx = lane; idx < tok * n_used; idx += L) {
        const int t2 = idx / n_used;
        const int k2 = idx - t2 * n_used;
        cnt += ids[t2 * its + k2] == e ? 1 : 0;
    }
    const int occ = sycl::reduce_over_group(sg, cnt, sycl::plus<int>());
    if (occ % C != 0) {
        return false;
    }
#pragma unroll
    for (int j = 0; j < C; ++j) {
        kt[j] = -1;
        kk[j] = -1;
    }
    int n = 0;
    for (int t2 = tok; t2 < ntok && n < C; ++t2) {
        const bool m    = lane < n_used && ids[t2 * its + lane] == e;
        const int  slot = sycl::reduce_over_group(sg, m ? lane : (1 << 30), sycl::minimum<int>());
        if (slot < (1 << 30)) {
#pragma unroll
            for (int j = 0; j < C; ++j) {
                if (j == n) {
                    kt[j] = t2;
                    kk[j] = slot;
                }
            }
            n++;
        }
    }
    return true;
}

template <int MAXT>
static void mul_mat_vec_q4k_moe_reorder_dedup(const void * __restrict__ vx_base, const void * __restrict__ vy_base,
                                              float * __restrict__ dst_base, const int32_t * __restrict__ ids,
                                              const int ncols, const int nrows, const int n_used, const int ntok,
                                              const size_t expert_weight_stride, const size_t dst_row_stride,
                                              const size_t src1_row_stride, const int its, const size_t y_tok_stride,
                                              const size_t dst_tok_stride, const sycl::nd_item<3> & item_ct1) {
    using RVD          = reorder_vec_dot_q_sycl<GGML_TYPE_Q4_K>;
    using block_type   = ggml_sycl_reordered::block_q_t<GGML_TYPE_Q4_K>;
    using block_traits = typename block_type::traits;

    const int tok = item_ct1.get_group(0);
    const int k   = item_ct1.get_group(1);
    const int e   = ids[tok * its + k];
    if (e < 0) {  // skipped slot (id -1): no expert, its own dst row is 0; e is uniform over the work-group
        const int row0 = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
        if (row0 < nrows && item_ct1.get_sub_group().leader()) {
            ((float *) ((char *) dst_base + (size_t) tok * dst_tok_stride + (size_t) k * dst_row_stride))[row0] = 0.0f;
        }
        return;
    }
    int       kt[MAXT], kk[MAXT];
    if (!moe_dedup_chunk_sg<MAXT>(item_ct1.get_sub_group(), ids, its, n_used, ntok, tok, e, kt, kk)) {
        return;
    }
    const int row = item_ct1.get_group(2) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);
    if (row >= nrows) {
        return;
    }
    const char * vx = (const char *) vx_base + (size_t) e * expert_weight_stride;
    const auto   sg = item_ct1.get_sub_group();

    const int     blocks_per_row              = ncols / block_traits::qk;
    constexpr int blocks_per_subgroup         = ceil_div(block_traits::vdr_mmvq * WARP_SIZE, block_traits::qi);
    constexpr int block_elements_per_subgroup = block_traits::qi / block_traits::vdr_mmvq;
    const int     nblocks                     = nrows * (ncols / block_traits::qk);

    float partial[MAXT];
#pragma unroll
    for (int t2 = 0; t2 < MAXT; ++t2) {
        partial[t2] = 0.0f;
    }
    for (int i = sg.get_local_linear_id() / block_elements_per_subgroup; i < blocks_per_row; i += blocks_per_subgroup) {
        const int  ibx       = row * blocks_per_row + i;
        const auto bx_offset = block_type::get_block_offset(ibx, nblocks);
        const auto d_offset  = block_type::get_d_offset(nrows, ncols, ibx);
        const int  iby       = i * block_type::block_to_q8_1_ratio();
#pragma unroll
        for (int elem = 0; elem < block_elements_per_subgroup; elem += WARP_SIZE) {
            const int  iqs = elem + block_traits::vdr_mmvq * (sg.get_local_linear_id() % block_elements_per_subgroup);
            const auto w   = RVD::load(vx, bx_offset, d_offset, iqs);
#pragma unroll
            for (int t2 = 0; t2 < MAXT; ++t2) {
                if (kk[t2] >= 0) {
                    const char *        vy = (const char *) vy_base + (size_t) kt[t2] * y_tok_stride + (size_t) kk[t2] * src1_row_stride;
                    const int8_t *      q8 = (const int8_t *) vy + iby * QK8_1;
                    const sycl::half2 * ds = (const sycl::half2 *) ((const char *) vy + ncols + iby * sizeof(sycl::half2));
                    partial[t2] += RVD::dot(w, q8, ds, iqs);
                }
            }
        }
    }
#pragma unroll
    for (int t2 = 0; t2 < MAXT; ++t2) {
        if (kk[t2] >= 0) {
            const float sum = sycl::reduce_over_group(sg, partial[t2], std::plus<>());
            if (sg.leader()) {
                float * dst = (float *) ((char *) dst_base + (size_t) kt[t2] * dst_tok_stride + (size_t) kk[t2] * dst_row_stride);
                dst[row] = sum;
            }
        }
    }
}

template <typename DEC, int S, int MAXT>
static void mul_mat_vec_moe_gemv_dedup(const char * __restrict__ vx, const char * __restrict__ vy,
                                       const int32_t * __restrict__ ids, float * __restrict__ dst, const int ncols,
                                       const int nrows, const size_t expert_stride, const size_t row_stride,
                                       const size_t y_row_stride, const size_t dst_row_stride, const int n_used,
                                       const int ntok, const int its, const size_t y_tok_stride,
                                       const size_t dst_tok_stride, const sycl::nd_item<2> & it) {
    const int kg  = it.get_group(0);
    const int tok = kg / n_used;
    const int k   = kg % n_used;
    const int e   = ids[tok * its + k];
    if (e < 0) {  // skipped slot (id -1): no expert, its own dst row is 0; e is uniform over the work-group
        const int gid0 = it.get_global_id(1);
        if (gid0 / S < nrows && gid0 % S == 0) {
            ((float *) ((char *) dst + (size_t) tok * dst_tok_stride + (size_t) k * dst_row_stride))[gid0 / S] = 0.0f;
        }
        return;
    }
    int       kt[MAXT], kk[MAXT];
    if (!moe_dedup_chunk_sg<MAXT>(it.get_sub_group(), ids, its, n_used, ntok, tok, e, kt, kk)) {
        return;
    }
    const int  gid   = it.get_global_id(1);
    const int  row   = gid / S;
    const int  s     = gid % S;
    const bool valid = row < nrows;

    using block_t     = typename DEC::block_t;
    constexpr int sub = DEC::qk / 32;
    const int     nsb = ncols / 32;

    float acc[MAXT];
#pragma unroll
    for (int t2 = 0; t2 < MAXT; ++t2) {
        acc[t2] = 0.0f;
    }
    if (valid) {
        const block_t * x = (const block_t *) (vx + (size_t) e * expert_stride + (size_t) row * row_stride);
#pragma unroll 2
        for (int sb = s; sb < nsb; sb += S) {
            int         w[8];
            float       mw = 0.0f;
            const float dw = DEC::dec(x + sb / sub, sb % sub, w, mw);
#pragma unroll
            for (int t2 = 0; t2 < MAXT; ++t2) {
                if (kk[t2] >= 0) {
                    const block_q8_1 * y  = (const block_q8_1 *) (vy + (size_t) kt[t2] * y_tok_stride + (size_t) kk[t2] * y_row_stride);
                    const int *        q8 = (const int *) y[sb].qs;
                    int                si = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        si = dpct::dp4a(w[j], q8[j], si);
                    }
                    if constexpr (DEC::has_min) {
                        const sycl::float2 ds = y[sb].ds.convert<float, sycl::rounding_mode::automatic>();
                        acc[t2] += dw * ds.x() * (float) si + mw * ds.y();
                    } else {
                        acc[t2] += dw * (float) y[sb].ds[0] * (float) si;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int t2 = 0; t2 < MAXT; ++t2) {
        if (kk[t2] >= 0) {
            float a = acc[t2];
#pragma unroll
            for (int mask = S / 2; mask > 0; mask >>= 1) {
                a += dpct::permute_sub_group_by_xor(it.get_sub_group(), a, mask);
            }
            if (valid && s == 0) {
                *(float *) ((char *) dst + (size_t) kt[t2] * dst_tok_stride + (size_t) kk[t2] * dst_row_stride + (size_t) row * sizeof(float)) = a;
            }
        }
    }
}

static int moe_dedup_c() {
    static const int c = [] {
        const char * e = getenv("GGML_SYCL_MMID_DEDUP");
        const int    v = e ? atoi(e) : 4;
        return (v == 2 || v == 8) ? v : 4;
    }();
    return c;
}

template <typename DEC, int S, int C>
static void launch_moe_gemv_dedup_c(const void * vx, const void * vy, const int32_t * ids, int n_used, int ntok, float * dst,
                                    int ncols, int nrows, size_t expert_stride, size_t row_stride, size_t y_row_stride,
                                    size_t dst_row_stride, int its, size_t yts, size_t dts, dpct::queue_ptr stream) {
    constexpr int  WG = 128;
    const int      ng = (nrows * S + WG - 1) / WG;
    sycl::range<2> gsz((size_t) n_used * ntok, (size_t) ng * WG);
    sycl::range<2> lsz(1, WG);
    stream->parallel_for(sycl::nd_range<2>(gsz, lsz), [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
        mul_mat_vec_moe_gemv_dedup<DEC, S, C>((const char *) vx, (const char *) vy, ids, dst, ncols, nrows, expert_stride,
                                              row_stride, y_row_stride, dst_row_stride, n_used, ntok, its, yts, dts, it);
    });
}

template <typename DEC, int S>
static void launch_moe_gemv_dedup(const void * vx, const void * vy, const int32_t * ids, int n_used, int ntok, float * dst,
                                  int ncols, int nrows, size_t expert_stride, size_t row_stride, size_t y_row_stride,
                                  size_t dst_row_stride, int its, size_t yts, size_t dts, dpct::queue_ptr stream) {
    switch (moe_dedup_c()) {
        case 2:  launch_moe_gemv_dedup_c<DEC, S, 2>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); break;
        case 8:  launch_moe_gemv_dedup_c<DEC, S, 8>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); break;
        default: launch_moe_gemv_dedup_c<DEC, S, 4>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, its, yts, dts, stream); break;
    }
}

template <typename DEC>
static bool launch_moe_gemv_dedup_s(int S, const void * vx, const void * vy, const int32_t * ids, int n_used, int ntok,
                                    float * dst, int ncols, int nrows, size_t es, size_t rs, size_t yrs, size_t drs,
                                    int its, size_t yts, size_t dts, dpct::queue_ptr stream) {
    switch (S) {
        case 1:  launch_moe_gemv_dedup<DEC, 1>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, es, rs, yrs, drs, its, yts, dts, stream); return true;
        case 2:  launch_moe_gemv_dedup<DEC, 2>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, es, rs, yrs, drs, its, yts, dts, stream); return true;
        case 4:  launch_moe_gemv_dedup<DEC, 4>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, es, rs, yrs, drs, its, yts, dts, stream); return true;
        case 8:  launch_moe_gemv_dedup<DEC, 8>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, es, rs, yrs, drs, its, yts, dts, stream); return true;
        case 16: launch_moe_gemv_dedup<DEC, 16>(vx, vy, ids, n_used, ntok, dst, ncols, nrows, es, rs, yrs, drs, its, yts, dts, stream); return true;
        default: return false;
    }
}

bool ggml_sycl_mul_mat_vec_moe_dedup(enum ggml_type type, bool reordered, const void * vx, const void * vy,
                                     const int32_t * ids, int n_used, int ntok, float * dst, int ncols, int nrows,
                                     size_t expert_stride, size_t row_stride, size_t y_row_stride, size_t dst_row_stride,
                                     int ids_tok_stride, size_t y_tok_stride, size_t dst_tok_stride, dpct::queue_ptr stream) {
    if (ntok < 2 || ntok > 16 || n_used > 16) {   // v3 scan: one lane per slot (sub-group size 16 in the GEMV kernel)
        return false;
    }
    if (reordered) {
        if (type != GGML_TYPE_Q4_K || ncols % QK_K != 0) {
            return false;
        }
        const int            block_num_y = (nrows + GGML_SYCL_MMV_Y - 1) / GGML_SYCL_MMV_Y;
        const sycl::range<3> block_nums((unsigned) ntok, (unsigned) n_used, (unsigned) block_num_y);
        const sycl::range<3> block_dims(1, GGML_SYCL_MMV_Y, WARP_SIZE);
#define Q4K_DD(C)                                                                                                         \
        stream->submit([&](sycl::handler & cgh) {                                                                        \
            cgh.parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),                                     \
                             [=](sycl::nd_item<3> item) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {                       \
                                 mul_mat_vec_q4k_moe_reorder_dedup<C>(vx, vy, dst, ids, ncols, nrows, n_used, ntok,       \
                                                                      expert_stride, dst_row_stride, y_row_stride,        \
                                                                      ids_tok_stride, y_tok_stride, dst_tok_stride, item); \
                             });                                                                                          \
        });
        switch (moe_dedup_c()) {
            case 2:  Q4K_DD(2); break;
            case 8:  Q4K_DD(8); break;
            default: Q4K_DD(4); break;
        }
#undef Q4K_DD
        return true;
    }
    static const int s_env = [] {
        const char * e = getenv("GGML_SYCL_MOE_GEMV_S");
        return e ? atoi(e) : 0;
    }();
    const int nsb = ncols / 32;
    int       S   = s_env;
    if (S <= 0) {
        S = 1;
        while (S < 16 && (int64_t) nrows * n_used * S < 32768 && 2 * S <= nsb) {
            S *= 2;
        }
    }
#define MOE_DD_ARGS S, vx, vy, ids, n_used, ntok, dst, ncols, nrows, expert_stride, row_stride, y_row_stride, dst_row_stride, ids_tok_stride, y_tok_stride, dst_tok_stride, stream
    switch (type) {
        case GGML_TYPE_Q8_0: {
            static const bool q8 = [] { const char * e = getenv("GGML_SYCL_MOE_GEMV_Q8"); return e && atoi(e) != 0; }();
            if (!q8) return false;
            return launch_moe_gemv_dedup_s<moe_dec_q8_0>(MOE_DD_ARGS);
        }
        case GGML_TYPE_Q4_K: return launch_moe_gemv_dedup_s<moe_dec_q4_k>(MOE_DD_ARGS);
        case GGML_TYPE_Q5_K: return launch_moe_gemv_dedup_s<moe_dec_q5_k>(MOE_DD_ARGS);
        case GGML_TYPE_Q5_1: return launch_moe_gemv_dedup_s<moe_dec_q5_1>(MOE_DD_ARGS);
        default: return false;
    }
#undef MOE_DD_ARGS
}
