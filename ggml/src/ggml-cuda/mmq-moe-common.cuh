#pragma once

#include "common-fastdiv.cuh"
#include "common-reduce.cuh"
#include "cp-async.cuh"
#include "mmid.cuh"
#include "quantize-types.cuh"

// Device code shared by the MMQ kernels for MUL_MAT_ID in which a persistent block runs several tiles.

#if defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
// Finds the tiles u, u + step, ... Tile u has the row tile u % nti of the non-empty tile_spec entry u / nti, empty entries are skipped.
// The lanes of a warp read tile_spec together, so all of them need to call each function.
struct ggml_cuda_mm_id_tile_iter {
    const ggml_cuda_mm_id_tile_spec * tile_spec;
    int   ntj;                          // tile_spec entries
    uint3 nti;                          // row tiles per entry
    int   u;
    int   m    = -1;                    // non-empty entry of spec
    int   jt   = -1;                    // tile_spec entry of spec
    bool  done = false;                 // no more tiles, spec is not valid
    int4  spec = make_int4(0, 0, 0, 0); // expert, col_low, col_high, row tile
    int3  ahead;                        // entry jt + 1 + lane: expert, col_low, col_high

    __device__ __forceinline__ ggml_cuda_mm_id_tile_iter(
            const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec, const int ntj, const uint3 nti, const int u) :
            tile_spec(tile_spec), ntj(ntj), nti(nti), u(u) {
        look_ahead();
        find();
    }

    __device__ __forceinline__ void next(const int step) {
        u += step;
        find();
    }

private:
    __device__ __forceinline__ void look_ahead() {
        const int i = jt + 1 + (int) threadIdx.x;
        ahead = make_int3(0, 0, 0);
        if (i < ntj) {
            // Without the padding: the compiler reuses the register of an unused value, and the next write to it waits for this load and for the
            // weight loads of the caller on the same scoreboard. This made mul_mat_q_moe up to 9% slower on Blackwell, depending on the compiler.
            const int2 lo = *(const int2 *) (tile_spec + i);
            ahead = make_int3(lo.x, lo.y, tile_spec[i].col_high);
        }
    }

    __device__ __forceinline__ void find() {
        const uint2 dm = fast_div_modulo(u, nti);
        int delta = dm.x - m; // non-empty entries to advance
        if (delta > 0) {
            while (true) {
                const bool                    nonempty = ahead.y < ahead.z;
                const ggml_cuda_thread_mask_t mask     = ggml_cuda_ballot(nonempty);
                const int                     n        = ggml_cuda_popc(mask);
                if (n >= delta) {
                    const ggml_cuda_thread_mask_t below = ((ggml_cuda_thread_mask_t) 1 << threadIdx.x) - 1;
                    const int k = __ffs(ggml_cuda_ballot(nonempty && ggml_cuda_popc(mask & below) == delta - 1)) - 1;
                    spec.x = ggml_cuda_shfl(ahead.x, k, WARP_SIZE);
                    spec.y = ggml_cuda_shfl(ahead.y, k, WARP_SIZE);
                    spec.z = ggml_cuda_shfl(ahead.z, k, WARP_SIZE);
                    jt += k + 1;
                    break;
                }
                if (jt + WARP_SIZE >= ntj - 1) {
                    done = true; // the look-ahead reached the end of tile_spec
                    return;
                }
                delta -= n;
                jt    += WARP_SIZE;
                look_ahead();
            }
            m = dm.x;
            look_ahead();
        }
        spec.w = dm.y;
    }
};
#endif // defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)

// Starts to load J src1 columns of 256 values, 2 x J blocks, with all nthreads threads of a block.
// dst: shared memory, y: first block of the first column, y_stride: bytes between the blocks of a column
template <int J, int nthreads>
static __device__ __forceinline__ void ggml_cuda_mmq_moe_load_y_async(const unsigned int dst, const char * __restrict__ y, const int64_t y_stride) {
    constexpr int CHUNKS_HALF = J*(int) sizeof(block_q8_1_mmq)/16; // 16 bytes each
    constexpr int CHUNKS      = 2*CHUNKS_HALF;
    constexpr int ITERS       = (CHUNKS + nthreads - 1)/nthreads;
    const int tid = threadIdx.y*WARP_SIZE + threadIdx.x;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int c = tid + it*nthreads;
        if (CHUNKS % nthreads == 0 || c < CHUNKS) {
            const int h = c >= CHUNKS_HALF;
            cp_async_cg_16<0>(dst + 16*c, y + h*y_stride + 16*(c - h*CHUNKS_HALF));
        }
    }
}
