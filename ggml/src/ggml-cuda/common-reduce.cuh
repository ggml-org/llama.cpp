#pragma once

#include "common.cuh"

#include <type_traits>

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl(T value, int src_lane, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_sync(mask, value, src_lane, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_up(T value, unsigned delta, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_up_sync(mask, value, delta, width);
}

template <typename T>
static __device__ __forceinline__ T ggml_cuda_shfl_xor(T value, int lane_mask, int width = ggml_cuda_get_physical_warp_size(), ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __shfl_xor_sync(mask, value, lane_mask, width);
}

static __device__ __forceinline__ ggml_cuda_thread_mask_t ggml_cuda_ballot(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __ballot_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_popc(ggml_cuda_thread_mask_t x) {
    static_assert(sizeof(ggml_cuda_thread_mask_t) == 4 || sizeof(ggml_cuda_thread_mask_t) == 8, "unsupported thread mask type");
    if constexpr (sizeof(ggml_cuda_thread_mask_t) == 4) {
        return __popc(x);
    } else {
        return __popcll(x);
    }
}
template<typename T> static __device__ __forceinline__ int ggml_cuda_popc(T x) = delete; // Makes implicit type casts result in an error.

static __device__ __forceinline__ int ggml_cuda_all(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __all_sync(mask, predicate);
}

static __device__ __forceinline__ int ggml_cuda_any(int predicate, ggml_cuda_thread_mask_t mask = GGML_CUDA_FULL_THREAD_MASK) {
    return __any_sync(mask, predicate);
}

#if defined(GGML_USE_HIP)
template<typename T>
static __device__ __forceinline__ T ggml_hip_sum_xor16(T x) {
#if defined(GGML_HIP_PERMLANE_SWAP_AVAILABLE)
    return ggml_hip_permlane_swap_sum<16>(x);
#elif defined(GGML_HIP_PERMLANEX16_AVAILABLE)
    return x + ggml_hip_permlanex16<ggml_hip_permlane::XOR16>(x);
#else
    return x + ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP16>(x);
#endif
}

template<typename T>
static __device__ __forceinline__ T ggml_hip_sum_xor32(T x) {
#if defined(GGML_HIP_PERMLANE_SWAP_AVAILABLE)
    return ggml_hip_permlane_swap_sum<32>(x);
#elif defined(GCN) || defined(CDNA)
    return x + ggml_hip_swap_wave_halves(x);
#elif defined(GGML_HIP_PERMLANE64_AVAILABLE)
    return x + ggml_hip_permlane64(x);
#else
    return x + ggml_cuda_shfl_xor(x, 32);
#endif
}
#endif // defined(GGML_USE_HIP)

enum class warp_reduce_result {
    ALL_LANE,
    FIRST_LANE,
    LAST_LANE,
};

// Reduce width lanes spaced by stride, independently for each lane group.
// For example, width = 4 and stride = 2 reduces lanes {0, 2, 4, 6} and {1, 3, 5, 7} separately.
// FIRST_LANE and LAST_LANE only guarantee the result in the first or last lane of each group.
template<typename T, int width, warp_reduce_result result = warp_reduce_result::ALL_LANE, int stride = 1>
static __device__ __forceinline__ T warp_reduce_sum_impl(T x) {
    static_assert(width > 0 && (width & (width - 1)) == 0, "width must be a power of two");
    static_assert(stride > 0 && (stride & (stride - 1)) == 0, "stride must be a power of two");
    static_assert(width*stride <= 64, "reduction group exceeds maximum warp size");
#if defined(GGML_USE_HIP)
    if constexpr (width*stride <= ggml_cuda_get_physical_warp_size()) {
        if constexpr (stride == 1) {
            if constexpr (width >= 2) {
                x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_1032>(x);
            }
            if constexpr (width >= 4) {
                x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x);
            }
            if constexpr (width >= 8) {
                x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_HALF_MIRROR>(x);
            }
            if constexpr (width >= 16) {
                x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x);
            }

#if defined(GGML_HIP_ROW_BCAST_AVAILABLE)
            if constexpr (width == 32) {
                if constexpr (result == warp_reduce_result::LAST_LANE) {
                    // The final sum is in lanes 31 and 63.
                    return x + ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(x);
                }
                return ggml_hip_sum_xor16(x);
            }
            if constexpr (width == 64) {
                x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15>(x);
                x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31>(x);
                if constexpr (result == warp_reduce_result::LAST_LANE) {
                    return x;
                } else if constexpr (result == warp_reduce_result::FIRST_LANE) {
                    return ggml_hip_dpp_update<GGML_HIP_DPP_WAVE_ROR_1>(x);
                } else {
                    return ggml_hip_readlane<63>(x);
                }
            }
#else
            // XOR32 first can shorten the lifetime of the lane ID VGPR across the XOR16 swizzle.
            if constexpr (width == 64) {
                x = ggml_hip_sum_xor32(x);
            }
            if constexpr (width >= 32) {
                x = ggml_hip_sum_xor16(x);
            }
#endif // defined(GGML_HIP_ROW_BCAST_AVAILABLE)
        } else {
            // The XOR offsets are powers of two from stride to width*stride/2.
            constexpr auto has_offset = [](int offset) { return stride <= offset && offset < width*stride; };

            if constexpr (has_offset(2)) {
                x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_2301>(x);
            }
            if constexpr (has_offset(8)) {
                x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_8>(x);
            }
            if constexpr (has_offset(4)) {
#if defined(RDNA)
                x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_XMASK_4>(x);
#else
                if constexpr (has_offset(8)) {
                    // row_ror:4 is equivalent to XOR4 after the XOR8 reduction.
                    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_ROR_4>(x);
                } else if constexpr (result == warp_reduce_result::FIRST_LANE) {
                    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHL_4>(x);
                } else if constexpr (result == warp_reduce_result::LAST_LANE) {
                    x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_4>(x);
                } else {
                    x += ggml_hip_swizzle<GGML_HIP_SWIZZLE_SWAP4>(x);
                }
#endif // defined(RDNA)
            }

            // XOR32 first can shorten the lifetime of the lane ID VGPR across the XOR16 swizzle.
            if constexpr (has_offset(32)) {
                x = ggml_hip_sum_xor32(x);
            }
            if constexpr (has_offset(16)) {
                x = ggml_hip_sum_xor16(x);
            }
        }
        return x;
    } else
#endif // defined(GGML_USE_HIP)
    {
#pragma unroll
        for (int offset = width*stride/2; offset >= stride; offset >>= 1) {
            x += ggml_cuda_shfl_xor(x, offset, width*stride);
        }
        return x;
    }
}

template<int width = WARP_SIZE, warp_reduce_result result = warp_reduce_result::ALL_LANE, int stride = 1>
static __device__ __forceinline__ int warp_reduce_sum(int x) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    if constexpr (width == ggml_cuda_get_physical_warp_size() && stride == 1) {
        return __reduce_add_sync(GGML_CUDA_FULL_THREAD_MASK, x);
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_AMPERE
    return warp_reduce_sum_impl<int, width, result, stride>(x);
}

template<int width = WARP_SIZE, warp_reduce_result result = warp_reduce_result::ALL_LANE, int stride = 1>
static __device__ __forceinline__ float warp_reduce_sum(float x) {
    return warp_reduce_sum_impl<float, width, result, stride>(x);
}

template<int width = WARP_SIZE, warp_reduce_result result = warp_reduce_result::ALL_LANE, int stride = 1>
static __device__ __forceinline__ float2 warp_reduce_sum(float2 a) {
    a.x = warp_reduce_sum_impl<float, width, result, stride>(a.x);
    a.y = warp_reduce_sum_impl<float, width, result, stride>(a.y);
    return a;
}

template<int width = WARP_SIZE, warp_reduce_result result = warp_reduce_result::ALL_LANE, int stride = 1>
static __device__ __forceinline__ half2 warp_reduce_sum(half2 a) {
    static_assert(width > 0 && (width & (width - 1)) == 0, "width must be a power of two");
    static_assert(stride > 0 && (stride & (stride - 1)) == 0, "stride must be a power of two");
    static_assert(width*stride <= 64, "reduction group exceeds maximum warp size");
#ifdef FP16_AVAILABLE
#pragma unroll
    for (int offset = width*stride/2; offset >= stride; offset >>= 1) {
        a = __hadd2(a, ggml_cuda_shfl_xor(a, offset, width*stride));
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_all(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_all(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) && x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ int warp_reduce_any(int x) {
    if (width == ggml_cuda_get_physical_warp_size()) {
        return ggml_cuda_any(x);
    } else {
#pragma unroll
        for (int offset = width/2; offset > 0; offset >>= 1) {
            x = ggml_cuda_shfl_xor(x, offset, width) || x;
        }
        return x;
    }
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float warp_reduce_max(float x) {
#pragma unroll
    for (int offset = width/2; offset > 0; offset >>= 1) {
        x = fmaxf(x, ggml_cuda_shfl_xor(x, offset, width));
    }
    return x;
}

template<typename T, int width = WARP_SIZE>
static __device__ __forceinline__ T warp_prefix_inclusive_sum(T x) {
    static_assert(width <= ggml_cuda_get_physical_warp_size(), "width must not exceed the physical warp size");
#if defined(GGML_USE_HIP)
    if constexpr (std::is_same_v<T, float> && (width == 32 || width == 64)) {
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_1, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_2, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_4, 0xf, false>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_SHR_8, 0xf, false>(x);

#if !defined(GGML_HIP_PERMLANEX16_AVAILABLE)
        x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_15, 0xa, false>(x);
        if constexpr (width == 64) {
            x += ggml_hip_dpp_update<GGML_HIP_DPP_ROW_BCAST_31, 0xc, false>(x);
        }
#else
        // Propagate the previous 16-lane row sum to rows 1 and 3.
        const float sum_16 = ggml_hip_permlanex16<ggml_hip_permlane::BCAST_15>(x);
        x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_ID, 0xa, false>(sum_16);

        if constexpr (width == 64) {
            // Propagate the lower 32-lane sum to rows 2 and 3.
            const float sum_32 = ggml_hip_readlane<31>(x);
            x += ggml_hip_dpp_update<GGML_HIP_DPP_QUAD_PERM_ID, 0xc, false>(sum_32);
        }
#endif // !defined(GGML_HIP_PERMLANEX16_AVAILABLE)
        return x;
    }
#endif // defined(GGML_USE_HIP)
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const T t = ggml_cuda_shfl_up(x, offset, width);
        if (lane_id >= offset) {
            x += t;
        }
    }
    return x;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ float2 warp_prefix_inclusive_sum(float2 a) {
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const float t_x = ggml_cuda_shfl_up(a.x, offset, width);
        const float t_y = ggml_cuda_shfl_up(a.y, offset, width);
        if (lane_id >= offset) {
            a.x += t_x;
            a.y += t_y;
        }
    }
    return a;
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_prefix_inclusive_sum(half2 a) {
#ifdef FP16_AVAILABLE
    const int lane_id = threadIdx.x % width;
#pragma unroll
    for (int offset = 1; offset < width; offset <<= 1) {
        const half2 t = ggml_cuda_shfl_up(a, offset, width);
        if (lane_id >= offset) {
            a = __hadd2(a, t);
        }
    }
    return a;

#else
    NO_DEVICE_CODE;
    return a;
#endif // FP16_AVAILABLE
}

enum class block_reduce_method {
    MAX,
    SUM,
};

template<block_reduce_method method_t, typename T>
struct block_reduce_policy;

template <typename T, typename... Ts>
inline constexpr bool is_any = (std::is_same_v<T, Ts> || ...);

template<typename...>
inline constexpr bool ggml_cuda_dependent_false_v = false;

template <typename T> struct block_reduce_policy<block_reduce_method::SUM, T> {
    static __device__ T reduce(T val) {
        if constexpr(is_any<T, float, float2, half2, int>) {
            return warp_reduce_sum(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return 0.0f;
        } else if constexpr (std::is_same_v<T, float2>) {
            return make_float2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(0.0f, 0.0f);
        } else if constexpr (std::is_same_v<T, int>) {
            return 0;
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce sum");
        }
    }
};

template <typename T> struct block_reduce_policy<block_reduce_method::MAX, T> {
    static __device__ T reduce(T val) {
        if constexpr (is_any<T, float, half2>) {
            return warp_reduce_max(val);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }

    static __device__ T sentinel() {
        if constexpr (std::is_same_v<T, float>) {
            return -INFINITY;
        } else if constexpr (std::is_same_v<T, half2>) {
            return make_half2(-INFINITY, -INFINITY);
        } else {
            static_assert(ggml_cuda_dependent_false_v<T>, "Unsupported type for block reduce max");
        }
    }
};

template <block_reduce_method reduce_method_t, const unsigned int block_size_template = 0, typename T>
static __device__ T block_reduce(T val, [[maybe_unused]] T * shared_vals) {
    // for multi-warp reductions, callers must not reuse shared_vals until all reads from this invocation have completed
    val                           = block_reduce_policy<reduce_method_t, T>::reduce(val);
    const unsigned int block_size = block_size_template == 0 ? blockDim.x : block_size_template;
    if (block_size > WARP_SIZE) {
        assert((block_size <= 1024) && (block_size % WARP_SIZE) == 0);
        const int warp_id = threadIdx.x / WARP_SIZE;
        const int lane_id = threadIdx.x % WARP_SIZE;
        if (lane_id == 0) {
            shared_vals[warp_id] = val;
        }
        __syncthreads();
        val = block_reduce_policy<reduce_method_t, T>::sentinel();
        if (lane_id < (static_cast<int>(block_size) / WARP_SIZE)) {
            val = shared_vals[lane_id];
        }
        return block_reduce_policy<reduce_method_t, T>::reduce(val);
    }

    return val;
}

static __device__ __forceinline__ half ggml_cuda_hmax(const half a, const half b) {
#ifdef FP16_AVAILABLE

#if !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX
    return __float2half(fmaxf(__half2float(a), __half2float(b)));
#else
    return __hmax(a, b);
#endif // !defined(GGML_USE_HIP) && CUDART_VERSION < CUDART_HMAX

#else
   NO_DEVICE_CODE;
   GGML_UNUSED(b);
   return a;
#endif // FP16_AVAILABLE
}

static __device__ __forceinline__ half2 ggml_cuda_hmax2(const half2 a, const half2 b) {
#if defined(GGML_USE_HIP)
    return half2(__hmax(a.x, b.x), __hmax(a.y, b.y));
#elif CUDART_VERSION >= CUDART_HMAX
    return __hmax2(a, b);
#else
    half2 ret;
    reinterpret_cast<half&>(ret.x) = __float2half(fmaxf( __low2float(a),  __low2float(b)));
    reinterpret_cast<half&>(ret.y) = __float2half(fmaxf(__high2float(a), __high2float(b)));
    return ret;
#endif
}

template<int width = WARP_SIZE>
static __device__ __forceinline__ half2 warp_reduce_max(half2 x) {
#pragma unroll
   for (int offset = width/2; offset > 0; offset >>= 1) {
       x = ggml_cuda_hmax2(x, ggml_cuda_shfl_xor(x, offset, width));
   }
   return x;
}

#if (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || \
    (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
static __device__ __forceinline__ uint32_t __hgt2_mask(const half2 a, const half2 b) {
    const uint32_t mask_low  = 0x0000FFFF * (float( __low2half(a)) > float( __low2half(b)));
    const uint32_t mask_high = 0xFFFF0000 * (float(__high2half(a)) > float(__high2half(b)));
    return mask_low | mask_high;
}
#endif // (defined(CUDART_VERSION) && CUDART_VERSION < CUDART_HMASK) || defined(GGML_USE_HIP) || (defined(MUSART_VERSION) && MUSART_VERSION < MUSART_HMASK)
