#include "server-mongrelkv.h"

#include "base64.hpp"
#include "vendor/hash/hash.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <new>
#include <set>
#include <thread>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#include <immintrin.h>
#define MONGRELKV_HAVE_X86_INTRINSICS 1
#else
#define MONGRELKV_HAVE_X86_INTRINSICS 0
#endif

#if !defined(MONGRELKV_DISABLE_HW_SIMD) && \
    defined(__aarch64__) && defined(__ARM_FEATURE_CRC32) && \
    (defined(__LITTLE_ENDIAN__) || \
     (defined(__BYTE_ORDER__) && defined(__ORDER_LITTLE_ENDIAN__) && \
      __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__))
#include <arm_acle.h>
#define MONGRELKV_HAVE_ARM64_CRC32 1
#else
#define MONGRELKV_HAVE_ARM64_CRC32 0
#endif

#if (defined(__aarch64__) || defined(_M_ARM64)) && (defined(__GNUC__) || defined(__clang__)) && defined(__ARM_NEON)
#include <arm_neon.h>
#if defined(__linux__)
#include <sys/auxv.h>
#if defined(__has_include)
#if __has_include(<asm/hwcap.h>)
#include <asm/hwcap.h>
#endif
#endif
#ifndef HWCAP_SHA2
#define HWCAP_SHA2 (1UL << 6)
#endif
#endif
#define MONGRELKV_HAVE_ARM64_INTRINSICS 1
#else
#define MONGRELKV_HAVE_ARM64_INTRINSICS 0
#endif

namespace {

constexpr uint8_t  MONGRELKV_MAGIC[4]         = {'M', 'K', 'K', 'V'};
constexpr uint8_t  MONGRELKV_CHSP_MAGIC[4]    = {'C', 'H', 'S', 'P'};
constexpr uint8_t  MONGRELKV_MHSP_MAGIC[4]    = {'M', 'H', 'S', 'P'};
constexpr uint16_t MONGRELKV_VERSION_V1       = 1u;
constexpr uint16_t MONGRELKV_VERSION_V2       = 2u;
constexpr uint8_t  MONGRELKV_QUANT_MIXED_V2   = 0xFFu;

constexpr uint16_t MONGRELKV_HYBRID_FLAG_THINKING   = 0x0001u;
constexpr uint16_t MONGRELKV_HYBRID_FLAG_QUANT_MASK = 0x000Eu;
constexpr uint16_t MONGRELKV_HYBRID_FLAG_INT8_G32   = 0x0002u;
constexpr uint16_t MONGRELKV_HYBRID_FLAG_BF16       = 0x0004u;
constexpr size_t   MONGRELKV_HYBRID_REC_GROUP       = 32u;
constexpr int64_t  MONGRELKV_ROPE_MAX_DELTA_POS     = 9007199254740991LL; // 2^53 - 1 (exact FP64 integer bound)
constexpr size_t   MONGRELKV_PARALLEL_MIN_WORK      = 65536u;
constexpr size_t   MONGRELKV_PARALLEL_CHUNK_ELEMS   = 131072u;
constexpr size_t   MONGRELKV_ROPE_SCRATCH_ELEMS     = 16384u;

inline bool host_is_little_endian() {
    const uint16_t v = 1u;
    uint8_t b = 0;
    std::memcpy(&b, &v, 1u);
    return b == 1u;
}

static std::atomic<size_t> g_worker_threads_override{0u};
static std::atomic<size_t> g_read_fail_after_bytes_override{0u};

size_t mongrelkv_available_cpus() noexcept {
#if defined(__linux__)
#if defined(CPU_COUNT)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) == 0) {
        const int n = CPU_COUNT(&set);
        return n > 0 ? static_cast<size_t>(n) : 1u;
    }
#if defined(CPU_ALLOC) && defined(CPU_ALLOC_SIZE) && defined(CPU_ZERO_S) && defined(CPU_COUNT_S) && defined(CPU_FREE)
    if (errno == EINVAL) {
        for (size_t ncpus = 2048u; ncpus <= 65536u; ncpus *= 2u) {
            cpu_set_t * dyn = CPU_ALLOC(ncpus);
            if (!dyn) {
                break;
            }
            const size_t sz = CPU_ALLOC_SIZE(ncpus);
            CPU_ZERO_S(sz, dyn);
            const int rc = sched_getaffinity(0, sz, dyn);
            if (rc == 0) {
                const int n = CPU_COUNT_S(sz, dyn);
                CPU_FREE(dyn);
                return n > 0 ? static_cast<size_t>(n) : 1u;
            }
            const int saved = errno;
            CPU_FREE(dyn);
            if (saved != EINVAL) {
                break;
            }
        }
    }
#endif
#endif
    return 1u;
#else
    const unsigned hw = std::thread::hardware_concurrency();
    return hw > 0u ? static_cast<size_t>(hw) : 1u;
#endif
}

size_t mongrelkv_worker_threads(size_t n_tasks, size_t total_work, size_t min_work = MONGRELKV_PARALLEL_MIN_WORK) {
    const size_t ov = g_worker_threads_override.load(std::memory_order_relaxed);
    if (ov == 1u || n_tasks <= 1u || total_work < min_work * 2u) {
        return 1u;
    }
    const size_t hw = std::min<size_t>(mongrelkv_available_cpus(), 32u);
    const size_t cap = (ov > 0u) ? std::min<size_t>(ov, 32u) : hw;
    const size_t by_work = std::max<size_t>(1u, total_work / min_work);
    return std::min({cap, n_tasks, by_work});
}

// Exception-safe parallel work queue: joins every spawned thread on scope exit, catches all worker exceptions, and falls back inline if thread creation fails.
template <typename Fn>
bool parallel_for_tasks(size_t n_tasks, size_t n_threads, Fn && fn, std::string & err) {
    if (n_tasks == 0u) {
        return true;
    }
    if (n_threads <= 1u || n_tasks == 1u) {
        for (size_t i = 0; i < n_tasks; ++i) {
            if (!fn(i, err)) {
                return false;
            }
        }
        return true;
    }

    std::atomic<size_t> next_task(0u);
    std::atomic<bool>   failed(false);
    std::mutex          err_mu;
    bool                has_err = false;
    std::string         first_err;
    const char *        first_err_cstr = nullptr;
    std::exception_ptr  first_exc;

    auto worker = [&]() noexcept {
        try {
            while (!failed.load(std::memory_order_acquire)) {
                const size_t idx = next_task.fetch_add(1u, std::memory_order_relaxed);
                if (idx >= n_tasks) {
                    break;
                }
                std::string local_err;
                if (!fn(idx, local_err)) {
                    {
                        std::lock_guard<std::mutex> lk(err_mu);
                        if (!has_err) {
                            has_err = true;
                            if (!local_err.empty()) {
                                first_err = std::move(local_err);
                            } else {
                                first_err_cstr = "MongrelKV parallel worker failed";
                            }
                        }
                    }
                    failed.store(true, std::memory_order_release);
                    break;
                }
            }
        } catch (...) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (!has_err) {
                has_err   = true;
                first_exc = std::current_exception();
            }
            failed.store(true, std::memory_order_release);
        }
    };

    struct join_all_guard {
        std::vector<std::thread> & threads;
        ~join_all_guard() noexcept {
            for (auto & t : threads) {
                if (t.joinable()) {
                    t.join();
                }
            }
        }
    };

    std::vector<std::thread> threads;
    {
        join_all_guard guard{threads};
        threads.reserve(n_threads - 1u);
        for (size_t t = 1u; t < n_threads; ++t) {
            try {
                threads.emplace_back(worker);
            } catch (...) {
                // Fall back to already-spawned threads plus the calling thread draining the remaining tasks inline.
                break;
            }
        }
        worker();
    }

    if (failed.load(std::memory_order_acquire)) {
        if (first_exc) {
            try {
                std::rethrow_exception(first_exc);
            } catch (const std::exception & e) {
                err = e.what();
            } catch (...) {
                err = "unknown exception in MongrelKV parallel worker";
            }
        } else if (!first_err.empty()) {
            err = std::move(first_err);
        } else {
            err = first_err_cstr ? first_err_cstr : "MongrelKV parallel worker failed";
        }
        return false;
    }
    return true;
}

// ---------------------------------------------------------------------------
// Hardware-accelerated incremental SHA-256 (x86_64 SHA-NI / ARM64 SHA2 / scalar) + AVX2/F16C kernels
// ---------------------------------------------------------------------------

static constexpr uint32_t k_sha256_round_k[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u,
    0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u,
    0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
    0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u,
    0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u,
    0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
    0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u,
    0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
    0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static inline uint32_t sha256_rotr(uint32_t x, unsigned n) noexcept {
    return (x >> n) | (x << (32u - n));
}

static void sha256_process_blocks_scalar(uint32_t state[8], const uint8_t * data, size_t n_blocks) noexcept {
    uint32_t w[64];
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * blk = data + b * 64u;
        for (size_t i = 0; i < 16u; ++i) {
            w[i] = (static_cast<uint32_t>(blk[i * 4u + 0u]) << 24) |
                   (static_cast<uint32_t>(blk[i * 4u + 1u]) << 16) |
                   (static_cast<uint32_t>(blk[i * 4u + 2u]) <<  8) |
                   (static_cast<uint32_t>(blk[i * 4u + 3u]));
        }
        for (size_t i = 16u; i < 64u; ++i) {
            const uint32_t s0 = sha256_rotr(w[i - 15u], 7u) ^ sha256_rotr(w[i - 15u], 18u) ^ (w[i - 15u] >> 3);
            const uint32_t s1 = sha256_rotr(w[i -  2u], 17u) ^ sha256_rotr(w[i -  2u], 19u) ^ (w[i -  2u] >> 10);
            w[i] = w[i - 16u] + s0 + w[i - 7u] + s1;
        }
        uint32_t a = state[0], b0 = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f  = state[5], g = state[6], h = state[7];
        for (size_t i = 0; i < 64u; ++i) {
            const uint32_t S1   = sha256_rotr(e, 6u) ^ sha256_rotr(e, 11u) ^ sha256_rotr(e, 25u);
            const uint32_t ch   = (e & f) ^ ((~e) & g);
            const uint32_t tmp1 = h + S1 + ch + k_sha256_round_k[i] + w[i];
            const uint32_t S0   = sha256_rotr(a, 2u) ^ sha256_rotr(a, 13u) ^ sha256_rotr(a, 22u);
            const uint32_t maj  = (a & b0) ^ (a & c) ^ (b0 & c);
            const uint32_t tmp2 = S0 + maj;

            h = g; g = f; f = e; e = d + tmp1;
            d = c; c = b0; b0 = a; a = tmp1 + tmp2;
        }
        state[0] += a; state[1] += b0; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f;  state[6] += g; state[7] += h;
    }
}

#if MONGRELKV_HAVE_X86_INTRINSICS
static bool detect_x86_sha_ni() {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0 || eax < 7u) {
        return false;
    }
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    if ((ecx & (1u << 9)) == 0u || (ecx & (1u << 19)) == 0u) {
        return false;
    }
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    return (ebx & (1u << 29)) != 0u;
}

static bool detect_x86_avx2_f16c() {
    unsigned int eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid(0, &eax, &ebx, &ecx, &edx) == 0 || eax < 7u) {
        return false;
    }
    if (__get_cpuid(1, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    constexpr unsigned int need_ecx = (1u << 27) | (1u << 28) | (1u << 29); // OSXSAVE | AVX | F16C
    if ((ecx & need_ecx) != need_ecx) {
        return false;
    }
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    if ((xcr0_lo & 0x6u) != 0x6u) {
        return false;
    }
    if (__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx) == 0) {
        return false;
    }
    return (ebx & (1u << 5)) != 0u;
}

static bool has_x86_sha_ni() {
    static const bool supported = detect_x86_sha_ni();
    return supported;
}

static bool has_x86_avx2_f16c() {
    static const bool supported = detect_x86_avx2_f16c();
    return supported;
}

__attribute__((target("sha,sse4.1")))
static void sha256_process_blocks_x86_shani(uint32_t state[8], const uint8_t * data, size_t n_blocks) noexcept {
    const __m128i bswap = _mm_set_epi8(12, 13, 14, 15, 8, 9, 10, 11, 4, 5, 6, 7, 0, 1, 2, 3);
    __m128i state0 = _mm_set_epi32(
            static_cast<int>(state[0]), static_cast<int>(state[1]),
            static_cast<int>(state[4]), static_cast<int>(state[5]));
    __m128i state1 = _mm_set_epi32(
            static_cast<int>(state[2]), static_cast<int>(state[3]),
            static_cast<int>(state[6]), static_cast<int>(state[7]));

#define MKKV_SHANI_4ROUNDS(W, R) \
    do { \
        const __m128i kv_ = _mm_loadu_si128(reinterpret_cast<const __m128i *>(k_sha256_round_k + (R))); \
        __m128i msg_ = _mm_add_epi32((W), kv_); \
        state1 = _mm_sha256rnds2_epu32(state1, state0, msg_); \
        msg_   = _mm_shuffle_epi32(msg_, 0x0E); \
        state0 = _mm_sha256rnds2_epu32(state0, state1, msg_); \
    } while (0)

#define MKKV_SHANI_STEP(M0, M1, M2, M3) \
    do { \
        (M0) = _mm_sha256msg1_epu32((M0), (M1)); \
        (M0) = _mm_add_epi32((M0), _mm_alignr_epi8((M3), (M2), 4)); \
        (M0) = _mm_sha256msg2_epu32((M0), (M3)); \
    } while (0)

    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * blk = data + b * 64u;
        const __m128i abef_save = state0;
        const __m128i cdgh_save = state1;

        __m128i m0 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk +  0)), bswap);
        __m128i m1 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk + 16)), bswap);
        __m128i m2 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk + 32)), bswap);
        __m128i m3 = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i *>(blk + 48)), bswap);

        MKKV_SHANI_4ROUNDS(m0,  0);
        MKKV_SHANI_4ROUNDS(m1,  4);
        MKKV_SHANI_4ROUNDS(m2,  8);
        MKKV_SHANI_4ROUNDS(m3, 12);

        for (int r = 16; r < 64; r += 16) {
            MKKV_SHANI_STEP(m0, m1, m2, m3); MKKV_SHANI_4ROUNDS(m0, r +  0);
            MKKV_SHANI_STEP(m1, m2, m3, m0); MKKV_SHANI_4ROUNDS(m1, r +  4);
            MKKV_SHANI_STEP(m2, m3, m0, m1); MKKV_SHANI_4ROUNDS(m2, r +  8);
            MKKV_SHANI_STEP(m3, m0, m1, m2); MKKV_SHANI_4ROUNDS(m3, r + 12);
        }

        state0 = _mm_add_epi32(state0, abef_save);
        state1 = _mm_add_epi32(state1, cdgh_save);
    }

#undef MKKV_SHANI_STEP
#undef MKKV_SHANI_4ROUNDS

    uint32_t s0[4], s1[4];
    _mm_storeu_si128(reinterpret_cast<__m128i *>(s0), state0);
    _mm_storeu_si128(reinterpret_cast<__m128i *>(s1), state1);
    state[0] = s0[3]; state[1] = s0[2]; state[2] = s1[3]; state[3] = s1[2];
    state[4] = s0[1]; state[5] = s0[0]; state[6] = s1[1]; state[7] = s1[0];
}

__attribute__((target("avx2,f16c")))
static bool convert_f32_to_f16_avx2_f16c(const float * src, uint8_t * dst, size_t n) {
    const __m128i exp_mask = _mm_set1_epi16(static_cast<short>(0x7C00u));
    size_t i = 0;
    for (; i + 8u <= n; i += 8u) {
        const __m256 vf  = _mm256_loadu_ps(src + i);
        const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        const __m128i bad = _mm_cmpeq_epi16(_mm_and_si128(vh, exp_mask), exp_mask);
        if (_mm_movemask_epi8(bad) != 0) {
            return false;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i * 2u), vh);
    }
    for (; i < n; ++i) {
        if (!std::isfinite(src[i])) {
            return false;
        }
        const uint16_t h = mongrelkv_f32_to_f16_bits(src[i]);
        if ((h & 0x7C00u) == 0x7C00u) {
            return false;
        }
        std::memcpy(dst + i * 2u, &h, 2u);
    }
    return true;
}

__attribute__((target("avx2,f16c")))
static bool dequant_mkkv_int4_to_f16_avx2_f16c(
        const uint8_t * data,
        const uint8_t * scales_f16,
        size_t n_groups,
        uint8_t * dst) {
    const __m128i mask_lo  = _mm_set1_epi8(0x0F);
    const __m128i eight    = _mm_set1_epi8(8);
    const __m128i exp_mask = _mm_set1_epi16(static_cast<short>(0x7C00u));

    for (size_t g = 0; g < n_groups; ++g) {
        const uint16_t sb = static_cast<uint16_t>(
                static_cast<uint16_t>(scales_f16[g * 2u]) |
                (static_cast<uint16_t>(scales_f16[g * 2u + 1u]) << 8));
        if ((sb & 0x7C00u) == 0x7C00u) {
            return false;
        }
        const float sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sb))));
        const __m256 vsc = _mm256_set1_ps(sc);

        const __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + g * 16u));
        const __m128i lo_u   = _mm_and_si128(packed, mask_lo);
        const __m128i hi_u   = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
        // Sign-extend 4-bit two's complement [0..15] -> [-8..7] via (u ^ 8) - 8.
        const __m128i lo_s   = _mm_sub_epi8(_mm_xor_si128(lo_u, eight), eight);
        const __m128i hi_s   = _mm_sub_epi8(_mm_xor_si128(hi_u, eight), eight);
        const __m128i q0_15  = _mm_unpacklo_epi8(lo_s, hi_s);
        const __m128i q16_31 = _mm_unpackhi_epi8(lo_s, hi_s);

        const __m128i h0 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_15)), vsc), _MM_FROUND_TO_NEAREST_INT);
        const __m128i h1 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_15, 8))), vsc), _MM_FROUND_TO_NEAREST_INT);
        const __m128i h2 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16_31)), vsc), _MM_FROUND_TO_NEAREST_INT);
        const __m128i h3 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16_31, 8))), vsc), _MM_FROUND_TO_NEAREST_INT);

        const __m128i b0 = _mm_cmpeq_epi16(_mm_and_si128(h0, exp_mask), exp_mask);
        const __m128i b1 = _mm_cmpeq_epi16(_mm_and_si128(h1, exp_mask), exp_mask);
        const __m128i b2 = _mm_cmpeq_epi16(_mm_and_si128(h2, exp_mask), exp_mask);
        const __m128i b3 = _mm_cmpeq_epi16(_mm_and_si128(h3, exp_mask), exp_mask);
        if (_mm_movemask_epi8(_mm_or_si128(_mm_or_si128(b0, b1), _mm_or_si128(b2, b3))) != 0) {
            return false;
        }

        uint8_t * out = dst + g * 64u;
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out +  0), h0);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 16), h1);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 32), h2);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 48), h3);
    }
    return true;
}

__attribute__((target("avx2,f16c")))
static bool dequant_mkkv_int8_to_f16_avx2_f16c(
        const uint8_t * data,
        const uint8_t * scales_f16,
        size_t n_groups,
        uint8_t * dst) {
    const __m256i v_min_i8 = _mm256_set1_epi8(static_cast<char>(-128));
    const __m128i exp_mask = _mm_set1_epi16(static_cast<short>(0x7C00u));

    for (size_t g = 0; g < n_groups; ++g) {
        const uint16_t sb = static_cast<uint16_t>(
                static_cast<uint16_t>(scales_f16[g * 2u]) |
                (static_cast<uint16_t>(scales_f16[g * 2u + 1u]) << 8));
        if ((sb & 0x7C00u) == 0x7C00u || (sb & 0x8000u) != 0u) {
            return false;
        }
        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(data + g * 32u));
        if (_mm256_movemask_epi8(_mm256_cmpeq_epi8(q, v_min_i8)) != 0) {
            return false;
        }
        uint8_t * out = dst + g * 64u;
        if (sb == 0u) {
            if (!_mm256_testz_si256(q, q)) {
                return false;
            }
            std::memset(out, 0, 64u);
            continue;
        }
        const float sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sb))));
        const __m256 vsc = _mm256_set1_ps(sc);

        const __m128i q0_15  = _mm256_castsi256_si128(q);
        const __m128i q16_31 = _mm256_extracti128_si256(q, 1);

        const __m128i h0 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_15)), vsc), _MM_FROUND_TO_NEAREST_INT);
        const __m128i h1 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_15, 8))), vsc), _MM_FROUND_TO_NEAREST_INT);
        const __m128i h2 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16_31)), vsc), _MM_FROUND_TO_NEAREST_INT);
        const __m128i h3 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16_31, 8))), vsc), _MM_FROUND_TO_NEAREST_INT);

        const __m128i b0 = _mm_cmpeq_epi16(_mm_and_si128(h0, exp_mask), exp_mask);
        const __m128i b1 = _mm_cmpeq_epi16(_mm_and_si128(h1, exp_mask), exp_mask);
        const __m128i b2 = _mm_cmpeq_epi16(_mm_and_si128(h2, exp_mask), exp_mask);
        const __m128i b3 = _mm_cmpeq_epi16(_mm_and_si128(h3, exp_mask), exp_mask);
        if (_mm_movemask_epi8(_mm_or_si128(_mm_or_si128(b0, b1), _mm_or_si128(b2, b3))) != 0) {
            return false;
        }

        _mm_storeu_si128(reinterpret_cast<__m128i *>(out +  0), h0);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 16), h1);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 32), h2);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 48), h3);
    }
    return true;
}

__attribute__((target("avx2,f16c")))
static bool dequant_mkkv_bf16_to_f16_avx2_f16c(const uint8_t * data, size_t n_elems, uint8_t * dst) {
    const __m128i bf16_exp = _mm_set1_epi16(static_cast<short>(0x7F80u));
    const __m128i f16_exp  = _mm_set1_epi16(static_cast<short>(0x7C00u));
    size_t i = 0;
    for (; i + 8u <= n_elems; i += 8u) {
        const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i *>(data + i * 2u));
        if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(vb, bf16_exp), bf16_exp)) != 0) {
            return false;
        }
        const __m256 vf  = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(vb), 16));
        const __m128i vh = _mm256_cvtps_ph(vf, _MM_FROUND_TO_NEAREST_INT);
        if (_mm_movemask_epi8(_mm_cmpeq_epi16(_mm_and_si128(vh, f16_exp), f16_exp)) != 0) {
            return false;
        }
        _mm_storeu_si128(reinterpret_cast<__m128i *>(dst + i * 2u), vh);
    }
    for (; i < n_elems; ++i) {
        const uint16_t bits = static_cast<uint16_t>(
                static_cast<uint16_t>(data[i * 2u]) |
                (static_cast<uint16_t>(data[i * 2u + 1u]) << 8));
        if ((bits & 0x7F80u) == 0x7F80u) {
            return false;
        }
        const uint16_t h = mongrelkv_f32_to_f16_bits(mongrelkv_bf16_to_f32(bits));
        if ((h & 0x7C00u) == 0x7C00u) {
            return false;
        }
        std::memcpy(dst + i * 2u, &h, 2u);
    }
    return true;
}

__attribute__((target("avx2,f16c")))
static bool dequant_q8_0_to_f16_avx2_f16c(const uint8_t * data, size_t n_blocks, uint8_t * dst) {
    const __m128i exp_mask = _mm_set1_epi16(static_cast<short>(0x7C00u));
    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * blk = data + b * 34u;
        const uint16_t sb = static_cast<uint16_t>(
                static_cast<uint16_t>(blk[0]) | (static_cast<uint16_t>(blk[1]) << 8));
        if ((sb & 0x7C00u) == 0x7C00u) {
            return false;
        }
        const float sc = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(static_cast<int>(sb))));
        const __m256 vsc = _mm256_set1_ps(sc);

        const __m256i q = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(blk + 2u));
        const __m128i q0_15  = _mm256_castsi256_si128(q);
        const __m128i q16_31 = _mm256_extracti128_si256(q, 1);

        const __m128i h0 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q0_15)), vsc), _MM_FROUND_TO_NEAREST_INT);
        const __m128i h1 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q0_15, 8))), vsc), _MM_FROUND_TO_NEAREST_INT);
        const __m128i h2 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q16_31)), vsc), _MM_FROUND_TO_NEAREST_INT);
        const __m128i h3 = _mm256_cvtps_ph(_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(q16_31, 8))), vsc), _MM_FROUND_TO_NEAREST_INT);

        const __m128i b0 = _mm_cmpeq_epi16(_mm_and_si128(h0, exp_mask), exp_mask);
        const __m128i b1 = _mm_cmpeq_epi16(_mm_and_si128(h1, exp_mask), exp_mask);
        const __m128i b2 = _mm_cmpeq_epi16(_mm_and_si128(h2, exp_mask), exp_mask);
        const __m128i b3 = _mm_cmpeq_epi16(_mm_and_si128(h3, exp_mask), exp_mask);
        if (_mm_movemask_epi8(_mm_or_si128(_mm_or_si128(b0, b1), _mm_or_si128(b2, b3))) != 0) {
            return false;
        }

        uint8_t * out = dst + b * 64u;
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out +  0), h0);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 16), h1);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 32), h2);
        _mm_storeu_si128(reinterpret_cast<__m128i *>(out + 48), h3);
    }
    return true;
}

__attribute__((target("avx2,f16c")))
static bool encode_hybrid_kv_q8_0_fused_avx2(
        const float * src,
        size_t n_blocks,
        uint8_t sim_bits,
        uint8_t * dst,
        const char * what,
        std::string & err) {
    const __m256  sign_mask = _mm256_set1_ps(-0.0f);
    const __m256i exp_mask  = _mm256_set1_epi32(0x7F800000);
    const __m256  v_127     = _mm256_set1_ps(127.0f);
    const __m256  v_n127    = _mm256_set1_ps(-127.0f);
    const float   qmax_f    = sim_bits == 4u ? 7.0f : 127.0f;
    const __m256  v_qmax    = _mm256_set1_ps(qmax_f);
    const __m256  v_nqmax   = _mm256_set1_ps(-qmax_f);

    for (size_t b = 0; b < n_blocks; ++b) {
        const float * grp = src + b * 32u;
        uint8_t * out_blk = dst + b * 34u;

        __m256 x0 = _mm256_loadu_ps(grp +  0u);
        __m256 x1 = _mm256_loadu_ps(grp +  8u);
        __m256 x2 = _mm256_loadu_ps(grp + 16u);
        __m256 x3 = _mm256_loadu_ps(grp + 24u);

        {
            const __m256i b0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(x0), exp_mask), exp_mask);
            const __m256i b1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(x1), exp_mask), exp_mask);
            const __m256i b2 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(x2), exp_mask), exp_mask);
            const __m256i b3 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(x3), exp_mask), exp_mask);
            const __m256i u  = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
            if (_mm256_testz_si256(u, u) == 0) {
                err = std::string(what) + " contains non-finite FP32 value";
                return false;
            }
        }

        __m256 am01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1));
        __m256 am23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3));
        __m256 am8  = _mm256_max_ps(am01, am23);
        __m128 m4   = _mm_max_ps(_mm256_castps256_ps128(am8), _mm256_extractf128_ps(am8, 1));
        __m128 m2   = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
        float amax  = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));

        if (amax == 0.0f) {
            std::memset(out_blk, 0, 34u);
            continue;
        }

        if (sim_bits != 0u) {
            const float  scale = std::max(amax, 1e-8f) / qmax_f;
            const __m256 vsc   = _mm256_set1_ps(scale);

            const __m256 s0 = _mm256_max_ps(v_nqmax, _mm256_min_ps(v_qmax, _mm256_div_ps(x0, vsc)));
            const __m256 s1 = _mm256_max_ps(v_nqmax, _mm256_min_ps(v_qmax, _mm256_div_ps(x1, vsc)));
            const __m256 s2 = _mm256_max_ps(v_nqmax, _mm256_min_ps(v_qmax, _mm256_div_ps(x2, vsc)));
            const __m256 s3 = _mm256_max_ps(v_nqmax, _mm256_min_ps(v_qmax, _mm256_div_ps(x3, vsc)));

            const __m256i q0 = _mm256_cvttps_epi32(_mm256_round_ps(s0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m256i q1 = _mm256_cvttps_epi32(_mm256_round_ps(s1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m256i q2 = _mm256_cvttps_epi32(_mm256_round_ps(s2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m256i q3 = _mm256_cvttps_epi32(_mm256_round_ps(s3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

            x0 = _mm256_mul_ps(_mm256_cvtepi32_ps(q0), vsc);
            x1 = _mm256_mul_ps(_mm256_cvtepi32_ps(q1), vsc);
            x2 = _mm256_mul_ps(_mm256_cvtepi32_ps(q2), vsc);
            x3 = _mm256_mul_ps(_mm256_cvtepi32_ps(q3), vsc);

            {
                const __m256i b0 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(x0), exp_mask), exp_mask);
                const __m256i b1 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(x1), exp_mask), exp_mask);
                const __m256i b2 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(x2), exp_mask), exp_mask);
                const __m256i b3 = _mm256_cmpeq_epi32(_mm256_and_si256(_mm256_castps_si256(x3), exp_mask), exp_mask);
                const __m256i u  = _mm256_or_si256(_mm256_or_si256(b0, b1), _mm256_or_si256(b2, b3));
                if (_mm256_testz_si256(u, u) == 0) {
                    err = std::string(what) + " contains non-finite FP32 value";
                    return false;
                }
            }

            am01 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x0), _mm256_andnot_ps(sign_mask, x1));
            am23 = _mm256_max_ps(_mm256_andnot_ps(sign_mask, x2), _mm256_andnot_ps(sign_mask, x3));
            am8  = _mm256_max_ps(am01, am23);
            m4   = _mm_max_ps(_mm256_castps256_ps128(am8), _mm256_extractf128_ps(am8, 1));
            m2   = _mm_max_ps(m4, _mm_movehl_ps(m4, m4));
            amax = _mm_cvtss_f32(_mm_max_ss(m2, _mm_shuffle_ps(m2, m2, 1)));
            if (amax == 0.0f) {
                std::memset(out_blk, 0, 34u);
                continue;
            }
        }

        uint16_t sb = mongrelkv_f32_to_f16_bits(amax / 127.0f);
        if ((sb & 0x7C00u) == 0x7C00u) {
            err = std::string(what) + " Q8_0 FP16 scale overflowed";
            return false;
        }
        if ((sb & 0x7FFFu) == 0u) {
            sb = 0x0001u;
        }
        const float sc = mongrelkv_f16_to_f32(sb);
        if (sc > 0.0f) {
            const __m256 vsc = _mm256_set1_ps(sc);
            const __m256 s0 = _mm256_max_ps(v_n127, _mm256_min_ps(v_127, _mm256_div_ps(x0, vsc)));
            const __m256 s1 = _mm256_max_ps(v_n127, _mm256_min_ps(v_127, _mm256_div_ps(x1, vsc)));
            const __m256 s2 = _mm256_max_ps(v_n127, _mm256_min_ps(v_127, _mm256_div_ps(x2, vsc)));
            const __m256 s3 = _mm256_max_ps(v_n127, _mm256_min_ps(v_127, _mm256_div_ps(x3, vsc)));

            const __m256i q0 = _mm256_cvttps_epi32(_mm256_round_ps(s0, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m256i q1 = _mm256_cvttps_epi32(_mm256_round_ps(s1, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m256i q2 = _mm256_cvttps_epi32(_mm256_round_ps(s2, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const __m256i q3 = _mm256_cvttps_epi32(_mm256_round_ps(s3, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));

            const __m128i p01 = _mm_packs_epi32(_mm256_castsi256_si128(q0), _mm256_extracti128_si256(q0, 1));
            const __m128i p23 = _mm_packs_epi32(_mm256_castsi256_si128(q1), _mm256_extracti128_si256(q1, 1));
            const __m128i p45 = _mm_packs_epi32(_mm256_castsi256_si128(q2), _mm256_extracti128_si256(q2, 1));
            const __m128i p67 = _mm_packs_epi32(_mm256_castsi256_si128(q3), _mm256_extracti128_si256(q3, 1));
            const __m128i b0  = _mm_packs_epi16(p01, p23);
            const __m128i b1  = _mm_packs_epi16(p45, p67);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out_blk +  2u), b0);
            _mm_storeu_si128(reinterpret_cast<__m128i *>(out_blk + 18u), b1);
            const __m128i nz = _mm_or_si128(b0, b1);
            if (_mm_testz_si128(nz, nz) != 0) {
                sb = 0u;
            }
        } else {
            std::memset(out_blk + 2u, 0, 32u);
            sb = 0u;
        }
        out_blk[0] = static_cast<uint8_t>(sb & 0xFFu);
        out_blk[1] = static_cast<uint8_t>((sb >> 8) & 0xFFu);
    }
    return true;
}
#endif // MONGRELKV_HAVE_X86_INTRINSICS

#if MONGRELKV_HAVE_ARM64_INTRINSICS
static bool detect_arm64_sha2() {
#if defined(__linux__)
    return (getauxval(AT_HWCAP) & HWCAP_SHA2) != 0u;
#elif defined(__APPLE__)
    return true;
#elif defined(__ARM_FEATURE_SHA2)
    return true;
#else
    return false;
#endif
}

static bool has_arm64_sha2() {
    static const bool supported = detect_arm64_sha2();
    return supported;
}

__attribute__((target("+crypto")))
static void sha256_process_blocks_arm64_sha2(uint32_t state[8], const uint8_t * data, size_t n_blocks) noexcept {
    uint32x4_t abcd = vld1q_u32(state + 0);
    uint32x4_t efgh = vld1q_u32(state + 4);

#define MKKV_ARM_SHA2_4ROUNDS(W, R) \
    do { \
        const uint32x4_t wk_ = vaddq_u32((W), vld1q_u32(k_sha256_round_k + (R))); \
        const uint32x4_t t_  = abcd; \
        abcd = vsha256hq_u32(abcd, efgh, wk_); \
        efgh = vsha256h2q_u32(efgh, t_, wk_); \
    } while (0)

#define MKKV_ARM_SHA2_STEP(W0, W1, W2, W3) \
    do { \
        (W0) = vsha256su0q_u32((W0), (W1)); \
        (W0) = vsha256su1q_u32((W0), (W2), (W3)); \
    } while (0)

    for (size_t b = 0; b < n_blocks; ++b) {
        const uint8_t * blk = data + b * 64u;
        const uint32x4_t abcd_save = abcd;
        const uint32x4_t efgh_save = efgh;

        uint32x4_t w0 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk +  0)));
        uint32x4_t w1 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 16)));
        uint32x4_t w2 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 32)));
        uint32x4_t w3 = vreinterpretq_u32_u8(vrev32q_u8(vld1q_u8(blk + 48)));

        MKKV_ARM_SHA2_4ROUNDS(w0,  0);
        MKKV_ARM_SHA2_4ROUNDS(w1,  4);
        MKKV_ARM_SHA2_4ROUNDS(w2,  8);
        MKKV_ARM_SHA2_4ROUNDS(w3, 12);

        for (int r = 16; r < 64; r += 16) {
            MKKV_ARM_SHA2_STEP(w0, w1, w2, w3); MKKV_ARM_SHA2_4ROUNDS(w0, r +  0);
            MKKV_ARM_SHA2_STEP(w1, w2, w3, w0); MKKV_ARM_SHA2_4ROUNDS(w1, r +  4);
            MKKV_ARM_SHA2_STEP(w2, w3, w0, w1); MKKV_ARM_SHA2_4ROUNDS(w2, r +  8);
            MKKV_ARM_SHA2_STEP(w3, w0, w1, w2); MKKV_ARM_SHA2_4ROUNDS(w3, r + 12);
        }

        abcd = vaddq_u32(abcd, abcd_save);
        efgh = vaddq_u32(efgh, efgh_save);
    }

#undef MKKV_ARM_SHA2_STEP
#undef MKKV_ARM_SHA2_4ROUNDS

    vst1q_u32(state + 0, abcd);
    vst1q_u32(state + 4, efgh);
}
#endif // MONGRELKV_HAVE_ARM64_INTRINSICS

// Portable IEEE-754 round-ties-to-even independent of ambient FPU rounding mode.
// Caller must clamp x to a small finite range before calling.
inline long round_ties_to_even_f32(float x) {
    const float f    = std::floor(x);
    const float diff = x - f;
    if (diff < 0.5f) {
        return static_cast<long>(f);
    }
    if (diff > 0.5f) {
        return static_cast<long>(f) + 1L;
    }
    const long lf = static_cast<long>(f);
    return (lf % 2L) == 0L ? lf : (lf + 1L);
}

inline uint16_t read_u16_le(const uint8_t * p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t read_u32_le(const uint8_t * p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

inline int32_t read_i32_le(const uint8_t * p) {
    const uint32_t u = read_u32_le(p);
    int32_t v = 0;
    std::memcpy(&v, &u, sizeof(v));
    return v;
}

inline float read_f32_le(const uint8_t * p) {
    const uint32_t u = read_u32_le(p);
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline void put_u16_le(uint8_t * dst, uint16_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
}

inline void put_u32_le(uint8_t * dst, uint32_t v) {
    dst[0] = static_cast<uint8_t>(v & 0xFFu);
    dst[1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    dst[2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    dst[3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

inline void write_u16_le(std::vector<uint8_t> & out, uint16_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

inline void write_u32_le(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

inline void write_i32_le(std::vector<uint8_t> & out, int32_t v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    write_u32_le(out, u);
}

inline void write_f32_le(std::vector<uint8_t> & out, float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    write_u32_le(out, u);
}

inline bool add_overflow(size_t a, size_t b, size_t & out) {
    if (b > std::numeric_limits<size_t>::max() - a) {
        return true;
    }
    out = a + b;
    return false;
}

inline bool mul_overflow(size_t a, size_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<size_t>::max() / a) {
        return true;
    }
    out = a * b;
    return false;
}

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_byte_len(const std::initializer_list<uint64_t> & factors, size_t ceiling, size_t & out) {
    uint64_t total = 1u;
    for (uint64_t f : factors) {
        if (!checked_mul_u64(total, f, total)) {
            return false;
        }
    }
    if (total > static_cast<uint64_t>(ceiling) || total > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    out = static_cast<size_t>(total);
    return true;
}

const uint16_t k_scope_full_0_23[] = {
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23
};
const uint16_t k_scope_top_17_23[]     = { 17, 18, 19, 20, 21, 22, 23 };
const uint16_t k_scope_donor_22_23[]   = { 22, 23 };
const uint16_t k_scope_donor_23_only[] = { 23 };
const uint16_t k_scope_fa_5_11_17_23[] = { 5, 11, 17, 23 };
const uint16_t k_scope_fa_plus_22[]    = { 5, 11, 17, 22, 23 };
const uint16_t k_scope_fa_plus_top17[] = { 5, 11, 17, 18, 19, 20, 21, 22, 23 };
const uint16_t k_scope_top_11_23[]     = { 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23 };

bool scope_layers(uint8_t scope_id, const uint16_t *& out_ids, size_t & out_n) {
    switch (scope_id) {
        case MONGRELKV_SCOPE_FULL_0_23:
            out_ids = k_scope_full_0_23;
            out_n   = sizeof(k_scope_full_0_23) / sizeof(k_scope_full_0_23[0]);
            return true;
        case MONGRELKV_SCOPE_TOP_17_23:
            out_ids = k_scope_top_17_23;
            out_n   = sizeof(k_scope_top_17_23) / sizeof(k_scope_top_17_23[0]);
            return true;
        case MONGRELKV_SCOPE_DONOR_22_23:
            out_ids = k_scope_donor_22_23;
            out_n   = sizeof(k_scope_donor_22_23) / sizeof(k_scope_donor_22_23[0]);
            return true;
        case MONGRELKV_SCOPE_DONOR_23_ONLY:
            out_ids = k_scope_donor_23_only;
            out_n   = sizeof(k_scope_donor_23_only) / sizeof(k_scope_donor_23_only[0]);
            return true;
        case MONGRELKV_SCOPE_FA_5_11_17_23:
            out_ids = k_scope_fa_5_11_17_23;
            out_n   = sizeof(k_scope_fa_5_11_17_23) / sizeof(k_scope_fa_5_11_17_23[0]);
            return true;
        case MONGRELKV_SCOPE_FA_PLUS_22:
            out_ids = k_scope_fa_plus_22;
            out_n   = sizeof(k_scope_fa_plus_22) / sizeof(k_scope_fa_plus_22[0]);
            return true;
        case MONGRELKV_SCOPE_FA_PLUS_TOP17:
            out_ids = k_scope_fa_plus_top17;
            out_n   = sizeof(k_scope_fa_plus_top17) / sizeof(k_scope_fa_plus_top17[0]);
            return true;
        case MONGRELKV_SCOPE_TOP_11_23:
            out_ids = k_scope_top_11_23;
            out_n   = sizeof(k_scope_top_11_23) / sizeof(k_scope_top_11_23[0]);
            return true;
        default:
            return false;
    }
}

uint8_t quant_group_size(mongrelkv_quant q) {
    return q == MONGRELKV_QUANT_BF16 ? 0u : 32u;
}

bool quant_from_v1(uint8_t v, mongrelkv_quant & out) {
    switch (v) {
        case 0: out = MONGRELKV_QUANT_BF16;     return true;
        case 1: out = MONGRELKV_QUANT_INT8_G32; return true;
        case 2: out = MONGRELKV_QUANT_INT4_G32; return true;
        default: return false;
    }
}

bool quant_from_v2(uint8_t v, mongrelkv_quant & out) {
    switch (v) {
        case 1: out = MONGRELKV_QUANT_BF16;     return true;
        case 2: out = MONGRELKV_QUANT_INT8_G32; return true;
        case 3: out = MONGRELKV_QUANT_INT4_G32; return true;
        default: return false;
    }
}

bool expected_layer_lengths(
        mongrelkv_quant q,
        uint32_t n_tokens,
        uint16_t n_kv_heads,
        uint16_t head_dim,
        size_t & out_data_len,
        size_t & out_scales_len) {
    if (n_tokens == 0 || n_kv_heads == 0 || head_dim == 0 || head_dim > MONGRELKV_MAX_HEAD_DIM) {
        return false;
    }
    size_t th = 0;
    size_t elems = 0;
    if (mul_overflow(n_tokens, n_kv_heads, th) || mul_overflow(th, head_dim, elems)) {
        return false;
    }
    switch (q) {
        case MONGRELKV_QUANT_BF16:
            if (mul_overflow(elems, 2u, out_data_len)) {
                return false;
            }
            out_scales_len = 0;
            return true;
        case MONGRELKV_QUANT_INT8_G32:
            if ((head_dim % 32u) != 0) {
                return false;
            }
            out_data_len = elems;
            return !mul_overflow(elems / 32u, 2u, out_scales_len);
        case MONGRELKV_QUANT_INT4_G32:
            if ((head_dim % 32u) != 0 || (elems % 2u) != 0) {
                return false;
            }
            out_data_len = elems / 2u;
            return !mul_overflow(elems / 32u, 2u, out_scales_len);
        default:
            return false;
    }
}

bool is_safe_id_char(unsigned char c) {
    return (c >= 'a' && c <= 'z') ||
           (c >= 'A' && c <= 'Z') ||
           (c >= '0' && c <= '9') ||
           c == '_' || c == '-' || c == '.' || c == ':';
}

bool validate_bounded_id(const std::string & s, size_t max_len) {
    if (s.empty() || s.size() > max_len) {
        return false;
    }
    if (s == "." || s == ".." || s.find("..") != std::string::npos) {
        return false;
    }
    for (unsigned char c : s) {
        if (!is_safe_id_char(c)) {
            return false;
        }
    }
    return true;
}

bool dequant_mkkv_range_to_f32(
        const uint8_t * data,
        const uint8_t * scales_f16,
        mongrelkv_quant q,
        size_t elem_off,
        size_t n_elems,
        uint16_t layer_id,
        float * out,
        std::string & err) {
    if (q == MONGRELKV_QUANT_BF16) {
        const uint8_t * src = data + elem_off * 2u;
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(src + i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite BF16 value";
                return false;
            }
            out[i] = mongrelkv_bf16_to_f32(bits);
        }
        return true;
    }
    if (q == MONGRELKV_QUANT_INT8_G32) {
        if ((elem_off % 32u) != 0u || (n_elems % 32u) != 0u) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " unaligned int8_g32 chunk";
            return false;
        }
        const size_t g0       = elem_off / 32u;
        const size_t n_groups = n_elems / 32u;
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t sb = read_u16_le(scales_f16 + (g0 + g) * 2u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite FP16 scale";
                return false;
            }
            if ((sb & 0x8000u) != 0u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains negative FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const auto * src = reinterpret_cast<const int8_t *>(data + (g0 + g) * 32u);
            float * dst = out + g * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t qi = src[j];
                if (qi == std::numeric_limits<int8_t>::min()) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-canonical int8 code -128";
                    return false;
                }
                if (sb == 0u && qi != 0) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " has zero FP16 scale with non-zero int8 code";
                    return false;
                }
                const float v = static_cast<float>(qi) * sc;
                if (!std::isfinite(v)) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " non-finite int8_g32 output";
                    return false;
                }
                dst[j] = v;
            }
        }
        return true;
    }
    if (q == MONGRELKV_QUANT_INT4_G32) {
        if ((elem_off % 32u) != 0u || (n_elems % 32u) != 0u) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " unaligned int4_g32 chunk";
            return false;
        }
        const size_t g0       = elem_off / 32u;
        const size_t n_groups = n_elems / 32u;
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t sb = read_u16_le(scales_f16 + (g0 + g) * 2u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const uint8_t * src = data + (g0 + g) * 16u;
            float * dst = out + g * 32u;
            for (size_t j = 0; j < 16u; ++j) {
                const uint8_t packed = src[j];
                const int lo_u = static_cast<int>(packed & 0x0Fu);
                const int hi_u = static_cast<int>((packed >> 4) & 0x0Fu);
                const int lo = lo_u >= 8 ? lo_u - 16 : lo_u;
                const int hi = hi_u >= 8 ? hi_u - 16 : hi_u;
                const float v0 = static_cast<float>(lo) * sc;
                const float v1 = static_cast<float>(hi) * sc;
                if (!std::isfinite(v0) || !std::isfinite(v1)) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " non-finite int4_g32 output";
                    return false;
                }
                dst[j * 2u]      = v0;
                dst[j * 2u + 1u] = v1;
            }
        }
        return true;
    }
    err = "MongrelKV unknown quantization kind";
    return false;
}

bool dequant_tensor_to_f32(
        const uint8_t * data,
        const uint8_t * scales_f16,
        mongrelkv_quant q,
        size_t total_elems,
        uint16_t layer_id,
        std::vector<float> & out,
        std::string & err) {
    out.resize(total_elems);
    return dequant_mkkv_range_to_f32(data, scales_f16, q, 0u, total_elems, layer_id, out.data(), err);
}

bool validate_mkkv_range(
        const uint8_t * data,
        const uint8_t * scales_f16,
        mongrelkv_quant q,
        size_t elem_off,
        size_t n_elems,
        uint16_t layer_id,
        std::string & err) {
    if (q == MONGRELKV_QUANT_BF16) {
        const uint8_t * src = data + elem_off * 2u;
        size_t i = 0;
        if (host_is_little_endian()) {
            constexpr uint64_t mask64 = 0x7F807F807F807F80ULL;
            constexpr uint64_t lsb64  = 0x0080008000800080ULL;
            constexpr uint64_t hi64   = 0x8000800080008000ULL;
            for (; i + 16u <= n_elems; i += 16u) {
                uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                std::memcpy(&w0, src + i * 2u +  0u, 8u);
                std::memcpy(&w1, src + i * 2u +  8u, 8u);
                std::memcpy(&w2, src + i * 2u + 16u, 8u);
                std::memcpy(&w3, src + i * 2u + 24u, 8u);
                const uint64_t bad =
                        (((w0 & mask64) + lsb64) | ((w1 & mask64) + lsb64) |
                         ((w2 & mask64) + lsb64) | ((w3 & mask64) + lsb64)) & hi64;
                if (bad != 0ULL) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite BF16 value";
                    return false;
                }
            }
        }
        for (; i < n_elems; ++i) {
            if ((read_u16_le(src + i * 2u) & 0x7F80u) == 0x7F80u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite BF16 value";
                return false;
            }
        }
        return true;
    }
    if ((elem_off % 32u) != 0u || (n_elems % 32u) != 0u) {
        err = "MongrelKV layer " + std::to_string(layer_id) + " unaligned group-32 range";
        return false;
    }
    const size_t g0       = elem_off / 32u;
    const size_t n_groups = n_elems / 32u;
    if (q == MONGRELKV_QUANT_INT8_G32) {
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t sb = read_u16_le(scales_f16 + (g0 + g) * 2u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite FP16 scale";
                return false;
            }
            if ((sb & 0x8000u) != 0u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains negative FP16 scale";
                return false;
            }
            const auto * grp = reinterpret_cast<const int8_t *>(data + (g0 + g) * 32u);
            for (size_t j = 0; j < 32u; ++j) {
                if (grp[j] == std::numeric_limits<int8_t>::min()) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-canonical int8 code -128";
                    return false;
                }
                if (sb == 0u && grp[j] != 0) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " has zero FP16 scale with non-zero int8 code";
                    return false;
                }
            }
        }
        return true;
    }
    if (q == MONGRELKV_QUANT_INT4_G32) {
        for (size_t g = 0; g < n_groups; ++g) {
            if ((read_u16_le(scales_f16 + (g0 + g) * 2u) & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite FP16 scale";
                return false;
            }
        }
        return true;
    }
    err = "MongrelKV unknown quantization kind";
    return false;
}

bool convert_f32_range_to_native(
        const float * src,
        size_t n_elems,
        ggml_type dst_type,
        uint8_t * dst,
        const char * what,
        std::string & err) {
    if (dst_type == GGML_TYPE_F16) {
#if MONGRELKV_HAVE_X86_INTRINSICS
        if (host_is_little_endian() && has_x86_avx2_f16c()) {
            if (convert_f32_to_f16_avx2_f16c(src, dst, n_elems)) {
                return true;
            }
            err = std::string(what) + " contains non-finite or FP16-overflowing value";
            return false;
        }
#endif
        for (size_t i = 0; i < n_elems; ++i) {
            if (!std::isfinite(src[i])) {
                err = std::string(what) + " contains non-finite FP32 value";
                return false;
            }
            const uint16_t h = mongrelkv_f32_to_f16_bits(src[i]);
            if ((h & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " overflowed FP16 range";
                return false;
            }
            std::memcpy(dst + i * 2u, &h, 2u);
        }
        return true;
    }
    if (dst_type == GGML_TYPE_BF16) {
        for (size_t i = 0; i < n_elems; ++i) {
            if (!std::isfinite(src[i])) {
                err = std::string(what) + " contains non-finite FP32 value";
                return false;
            }
            const uint16_t b = mongrelkv_f32_to_bf16_bits(src[i]);
            if ((b & 0x7F80u) == 0x7F80u) {
                err = std::string(what) + " overflowed BF16 range";
                return false;
            }
            std::memcpy(dst + i * 2u, &b, 2u);
        }
        return true;
    }
    err = std::string(what) + " unsupported direct native target type";
    return false;
}

bool dequant_mkkv_range_to_native_scalar(
        const uint8_t * data,
        const uint8_t * scales_f16,
        mongrelkv_quant q,
        size_t elem_off,
        size_t n_elems,
        uint16_t layer_id,
        ggml_type dst_type,
        uint8_t * dst,
        std::string & err) {
    if (dst_type != GGML_TYPE_F16 && dst_type != GGML_TYPE_BF16) {
        err = "MongrelKV unsupported native staging target type";
        return false;
    }
    const bool to_f16 = (dst_type == GGML_TYPE_F16);

    if (q == MONGRELKV_QUANT_BF16) {
        const uint8_t * src = data + elem_off * 2u;
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(src + i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite BF16 value";
                return false;
            }
            uint16_t out_bits = bits;
            if (to_f16) {
                out_bits = mongrelkv_f32_to_f16_bits(mongrelkv_bf16_to_f32(bits));
                if ((out_bits & 0x7C00u) == 0x7C00u) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " BF16 value overflowed FP16 range";
                    return false;
                }
            }
            std::memcpy(dst + i * 2u, &out_bits, 2u);
        }
        return true;
    }
    if ((elem_off % 32u) != 0u || (n_elems % 32u) != 0u) {
        err = "MongrelKV layer " + std::to_string(layer_id) + " unaligned group-32 chunk";
        return false;
    }
    const size_t g0       = elem_off / 32u;
    const size_t n_groups = n_elems / 32u;

    if (q == MONGRELKV_QUANT_INT8_G32) {
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t sb = read_u16_le(scales_f16 + (g0 + g) * 2u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite FP16 scale";
                return false;
            }
            if ((sb & 0x8000u) != 0u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains negative FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const auto * src = reinterpret_cast<const int8_t *>(data + (g0 + g) * 32u);
            uint8_t * dst_g  = dst + g * 64u;
            for (size_t j = 0; j < 32u; ++j) {
                const int8_t qi = src[j];
                if (qi == std::numeric_limits<int8_t>::min()) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-canonical int8 code -128";
                    return false;
                }
                if (sb == 0u && qi != 0) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " has zero FP16 scale with non-zero int8 code";
                    return false;
                }
                const float v = static_cast<float>(qi) * sc;
                if (!std::isfinite(v)) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " non-finite int8_g32 output";
                    return false;
                }
                uint16_t out_bits = 0;
                if (to_f16) {
                    out_bits = mongrelkv_f32_to_f16_bits(v);
                    if ((out_bits & 0x7C00u) == 0x7C00u) {
                        err = "MongrelKV layer " + std::to_string(layer_id) + " int8_g32 value overflowed FP16 range";
                        return false;
                    }
                } else {
                    out_bits = mongrelkv_f32_to_bf16_bits(v);
                    if ((out_bits & 0x7F80u) == 0x7F80u) {
                        err = "MongrelKV layer " + std::to_string(layer_id) + " int8_g32 value overflowed BF16 range";
                        return false;
                    }
                }
                std::memcpy(dst_g + j * 2u, &out_bits, 2u);
            }
        }
        return true;
    }

    if (q == MONGRELKV_QUANT_INT4_G32) {
        for (size_t g = 0; g < n_groups; ++g) {
            const uint16_t sb = read_u16_le(scales_f16 + (g0 + g) * 2u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV layer " + std::to_string(layer_id) + " contains non-finite FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const uint8_t * src = data + (g0 + g) * 16u;
            uint8_t * dst_g     = dst + g * 64u;
            for (size_t j = 0; j < 16u; ++j) {
                const uint8_t packed = src[j];
                const int lo_u = static_cast<int>(packed & 0x0Fu);
                const int hi_u = static_cast<int>((packed >> 4) & 0x0Fu);
                const int lo = lo_u >= 8 ? lo_u - 16 : lo_u;
                const int hi = hi_u >= 8 ? hi_u - 16 : hi_u;
                const float v0 = static_cast<float>(lo) * sc;
                const float v1 = static_cast<float>(hi) * sc;
                if (!std::isfinite(v0) || !std::isfinite(v1)) {
                    err = "MongrelKV layer " + std::to_string(layer_id) + " non-finite int4_g32 output";
                    return false;
                }
                uint16_t b0 = 0, b1 = 0;
                if (to_f16) {
                    b0 = mongrelkv_f32_to_f16_bits(v0);
                    b1 = mongrelkv_f32_to_f16_bits(v1);
                    if ((b0 & 0x7C00u) == 0x7C00u || (b1 & 0x7C00u) == 0x7C00u) {
                        err = "MongrelKV layer " + std::to_string(layer_id) + " int4_g32 value overflowed FP16 range";
                        return false;
                    }
                } else {
                    b0 = mongrelkv_f32_to_bf16_bits(v0);
                    b1 = mongrelkv_f32_to_bf16_bits(v1);
                    if ((b0 & 0x7F80u) == 0x7F80u || (b1 & 0x7F80u) == 0x7F80u) {
                        err = "MongrelKV layer " + std::to_string(layer_id) + " int4_g32 value overflowed BF16 range";
                        return false;
                    }
                }
                std::memcpy(dst_g + (j * 2u)      * 2u, &b0, 2u);
                std::memcpy(dst_g + (j * 2u + 1u) * 2u, &b1, 2u);
            }
        }
        return true;
    }

    err = "MongrelKV unknown quantization kind";
    return false;
}

bool dequant_mkkv_range_to_native(
        const uint8_t * data,
        const uint8_t * scales_f16,
        mongrelkv_quant q,
        size_t elem_off,
        size_t n_elems,
        uint16_t layer_id,
        ggml_type dst_type,
        uint8_t * dst,
        std::string & err) {
#if MONGRELKV_HAVE_X86_INTRINSICS
    if (dst_type == GGML_TYPE_F16 && host_is_little_endian() && has_x86_avx2_f16c()) {
        bool ok = false;
        if (q == MONGRELKV_QUANT_BF16) {
            ok = dequant_mkkv_bf16_to_f16_avx2_f16c(data + elem_off * 2u, n_elems, dst);
        } else if (q == MONGRELKV_QUANT_INT8_G32 && (elem_off % 32u) == 0u && (n_elems % 32u) == 0u) {
            ok = dequant_mkkv_int8_to_f16_avx2_f16c(data + elem_off, scales_f16 + (elem_off / 32u) * 2u, n_elems / 32u, dst);
        } else if (q == MONGRELKV_QUANT_INT4_G32 && (elem_off % 32u) == 0u && (n_elems % 32u) == 0u) {
            ok = dequant_mkkv_int4_to_f16_avx2_f16c(data + elem_off / 2u, scales_f16 + (elem_off / 32u) * 2u, n_elems / 32u, dst);
        }
        if (ok) {
            return true;
        }
        // Re-run scalar path on failure to produce a precise diagnostic message.
    }
#endif
    return dequant_mkkv_range_to_native_scalar(data, scales_f16, q, elem_off, n_elems, layer_id, dst_type, dst, err);
}

struct rope_rebase_table {
    bool                 active_any = false;
    uint32_t             head_dim   = 0;
    uint32_t             rope_dim   = 0;
    uint32_t             pairs      = 0;
    int32_t              rope_type  = LLAMA_ROPE_TYPE_NEOX;
    std::vector<double>  cos_t;
    std::vector<double>  sin_t;
    std::vector<uint8_t> active;
};

bool prepare_rope_rebase_table(
        uint32_t head_dim,
        const mongrelkv_rope_rebase_params & p,
        rope_rebase_table & out,
        std::string & err) {
    out = {};
    if (!p.enabled) {
        return true;
    }
    if (head_dim == 0 || (head_dim % 2u) != 0 || head_dim > MONGRELKV_MAX_HEAD_DIM) {
        err = "invalid head_dim for RoPE rebase";
        return false;
    }
    if (p.delta_pos < -MONGRELKV_ROPE_MAX_DELTA_POS || p.delta_pos > MONGRELKV_ROPE_MAX_DELTA_POS) {
        err = "delta_pos exceeds exact FP64 integer range (+/- 2^53 - 1)";
        return false;
    }
    if (p.rope_type != LLAMA_ROPE_TYPE_NEOX && p.rope_type != LLAMA_ROPE_TYPE_NORM) {
        err = "unsupported rope_type for RoPE rebase (only NEOX and NORM are supported)";
        return false;
    }
    if ((p.rope_dim % 2u) != 0 || p.rope_dim > head_dim) {
        err = "invalid rope_dim for RoPE rebase";
        return false;
    }
    if (!std::isfinite(p.rope_base) || p.rope_base <= 1.0) {
        err = "invalid rope_base for RoPE rebase";
        return false;
    }
    if (!std::isfinite(p.freq_scale) || p.freq_scale <= 0.0) {
        err = "invalid freq_scale for RoPE rebase";
        return false;
    }

    const uint32_t pairs = p.rope_dim / 2u;
    if (p.rope_dim > 0u) {
        if (p.freq_factors != nullptr) {
            if (p.n_freq_factors < pairs) {
                err = "freq_factors shorter than rope_dim/2";
                return false;
            }
            for (uint32_t j = 0; j < pairs; ++j) {
                const float f = p.freq_factors[j];
                if (!std::isfinite(f) || f <= 0.0f) {
                    err = "non-finite or non-positive RoPE freq_factor";
                    return false;
                }
            }
        }
    } else if (p.freq_factors != nullptr && p.n_freq_factors > 0u) {
        err = "freq_factors must be empty when rope_dim == 0";
        return false;
    }

    const double dp_scaled = static_cast<double>(p.delta_pos) * p.freq_scale;
    if (!std::isfinite(dp_scaled)) {
        err = "delta_pos * freq_scale overflowed to non-finite";
        return false;
    }

    out.head_dim  = head_dim;
    out.rope_dim  = p.rope_dim;
    out.pairs     = pairs;
    out.rope_type = p.rope_type;
    if (p.delta_pos == 0 || p.rope_dim == 0) {
        out.active_any = false;
        return true;
    }

    out.cos_t.assign(pairs, 1.0);
    out.sin_t.assign(pairs, 0.0);
    out.active.assign(pairs, 0u);

    const double denom = static_cast<double>(p.rope_dim);
    for (uint32_t j = 0; j < pairs; ++j) {
        double factor = 1.0;
        if (p.freq_factors != nullptr) {
            const float f = p.freq_factors[j];
            if (f >= 1e20f) {
                continue;
            }
            factor = static_cast<double>(f);
        }
        const double exponent = -(2.0 * static_cast<double>(j)) / denom;
        const double theta = (dp_scaled * std::pow(p.rope_base, exponent)) / factor;
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        if (!std::isfinite(theta) || !std::isfinite(c) || !std::isfinite(s)) {
            err = "non-finite angle in RoPE rebase";
            return false;
        }
        out.cos_t[j]  = c;
        out.sin_t[j]  = s;
        out.active[j] = 1u;
        out.active_any = true;
    }
    return true;
}

bool apply_rope_table_chunk_f32(
        float * keys,
        size_t n_vecs,
        const rope_rebase_table & tbl,
        std::string & err) {
    if (!tbl.active_any || n_vecs == 0u) {
        return true;
    }
    const uint32_t hd    = tbl.head_dim;
    const uint32_t pairs = tbl.pairs;
    const double flt_max = static_cast<double>(std::numeric_limits<float>::max());

    if (tbl.rope_type == LLAMA_ROPE_TYPE_NEOX) {
        for (size_t v = 0; v < n_vecs; ++v) {
            float * k = keys + v * static_cast<size_t>(hd);
            for (uint32_t j = 0; j < pairs; ++j) {
                if (!tbl.active[j]) {
                    continue;
                }
                const double x0 = static_cast<double>(k[j]);
                const double x1 = static_cast<double>(k[j + pairs]);
                const double y0 = x0 * tbl.cos_t[j] - x1 * tbl.sin_t[j];
                const double y1 = x0 * tbl.sin_t[j] + x1 * tbl.cos_t[j];
                if (!std::isfinite(y0) || std::fabs(y0) > flt_max ||
                    !std::isfinite(y1) || std::fabs(y1) > flt_max) {
                    err = "RoPE rebase rotated output overflowed FP32 range";
                    return false;
                }
                k[j]         = static_cast<float>(y0);
                k[j + pairs] = static_cast<float>(y1);
            }
        }
    } else {
        for (size_t v = 0; v < n_vecs; ++v) {
            float * k = keys + v * static_cast<size_t>(hd);
            for (uint32_t j = 0; j < pairs; ++j) {
                if (!tbl.active[j]) {
                    continue;
                }
                const uint32_t i0 = j * 2u;
                const double x0 = static_cast<double>(k[i0]);
                const double x1 = static_cast<double>(k[i0 + 1u]);
                const double y0 = x0 * tbl.cos_t[j] - x1 * tbl.sin_t[j];
                const double y1 = x0 * tbl.sin_t[j] + x1 * tbl.cos_t[j];
                if (!std::isfinite(y0) || std::fabs(y0) > flt_max ||
                    !std::isfinite(y1) || std::fabs(y1) > flt_max) {
                    err = "RoPE rebase rotated output overflowed FP32 range";
                    return false;
                }
                k[i0]      = static_cast<float>(y0);
                k[i0 + 1u] = static_cast<float>(y1);
            }
        }
    }
    return true;
}

bool dequant_mkkv_tok_range_with_rope_to_native(
        const mongrelkv_layer_view & lv,
        uint16_t n_kv_heads,
        uint32_t tok_begin,
        uint32_t tok_end,
        const rope_rebase_table & rope_tbl,
        ggml_type dst_type,
        uint8_t * dst_chunk,
        std::string & err) {
    const size_t elems_per_tok = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(lv.head_dim);
    const uint32_t n_tok = tok_end - tok_begin;
    if (!rope_tbl.active_any) {
        return dequant_mkkv_range_to_native(
                lv.k_data, lv.k_scales_f16, lv.quant,
                static_cast<size_t>(tok_begin) * elems_per_tok,
                static_cast<size_t>(n_tok) * elems_per_tok,
                lv.layer_id, dst_type, dst_chunk, err);
    }

    const uint32_t sub_toks = std::max<uint32_t>(
            1u, static_cast<uint32_t>(std::min<size_t>(n_tok, std::max<size_t>(1u, MONGRELKV_ROPE_SCRATCH_ELEMS / elems_per_tok))));
    std::vector<float> scratch(static_cast<size_t>(sub_toks) * elems_per_tok);

    for (uint32_t t = tok_begin; t < tok_end; ) {
        const uint32_t cur_toks  = std::min<uint32_t>(sub_toks, tok_end - t);
        const size_t   cur_elems = static_cast<size_t>(cur_toks) * elems_per_tok;
        if (!dequant_mkkv_range_to_f32(
                lv.k_data, lv.k_scales_f16, lv.quant,
                static_cast<size_t>(t) * elems_per_tok,
                cur_elems, lv.layer_id, scratch.data(), err)) {
            return false;
        }
        if (!apply_rope_table_chunk_f32(
                scratch.data(), static_cast<size_t>(cur_toks) * static_cast<size_t>(n_kv_heads), rope_tbl, err)) {
            return false;
        }
        if (!convert_f32_range_to_native(
                scratch.data(), cur_elems, dst_type,
                dst_chunk + static_cast<size_t>(t - tok_begin) * elems_per_tok * 2u,
                "MongrelKV RoPE-rebased K", err)) {
            return false;
        }
        t += cur_toks;
    }
    return true;
}

bool encode_tensor_range_from_f32(
        const float * src,
        size_t n_elems,
        mongrelkv_quant q,
        uint8_t * dst_data,
        uint8_t * dst_scales,
        std::string & err) {
    if (q == MONGRELKV_QUANT_BF16) {
        for (size_t i = 0; i < n_elems; ++i) {
            const float v = src[i];
            if (!std::isfinite(v)) {
                err = "MongrelKV encode input contains non-finite float";
                return false;
            }
            const uint16_t bits = mongrelkv_f32_to_bf16_bits(v);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "MongrelKV bf16 encode overflowed to Inf/NaN";
                return false;
            }
            put_u16_le(dst_data + i * 2u, bits);
        }
        return true;
    }

    if ((n_elems % 32u) != 0u) {
        err = "MongrelKV group-32 encode requires element count divisible by 32";
        return false;
    }

    const size_t n_groups = n_elems / 32u;

    if (q == MONGRELKV_QUANT_INT8_G32) {
        for (size_t g = 0; g < n_groups; ++g) {
            const float * grp = src + g * 32u;
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = grp[j];
                if (!std::isfinite(v)) {
                    err = "MongrelKV encode input contains non-finite float";
                    return false;
                }
                amax = std::max(amax, std::fabs(v));
            }
            const float sc_raw = amax > 0.0f ? (amax / 127.0f) : 1.0f;
            uint16_t sb = mongrelkv_f32_to_f16_bits(sc_raw);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV int8_g32 scale overflowed FP16";
                return false;
            }
            if (amax > 0.0f && (sb & 0x7FFFu) == 0u) {
                sb = 0x0001u;
            }
            put_u16_le(dst_scales + g * 2u, sb);
            const float sc = mongrelkv_f16_to_f32(sb);
            const float s_eff = sc > 0.0f ? sc : 1.0f;
            uint8_t * out_grp = dst_data + g * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const float scaled = std::clamp(grp[j] / s_eff, -127.0f, 127.0f);
                const long qv = std::clamp<long>(round_ties_to_even_f32(scaled), -127L, 127L);
                out_grp[j] = static_cast<uint8_t>(static_cast<int8_t>(qv));
            }
        }
        return true;
    }

    if (q == MONGRELKV_QUANT_INT4_G32) {
        for (size_t g = 0; g < n_groups; ++g) {
            const float * grp = src + g * 32u;
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = grp[j];
                if (!std::isfinite(v)) {
                    err = "MongrelKV encode input contains non-finite float";
                    return false;
                }
                amax = std::max(amax, std::fabs(v));
            }
            const float sc_raw = amax > 0.0f ? (amax / 7.0f) : 1.0f;
            uint16_t sb = mongrelkv_f32_to_f16_bits(sc_raw);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "MongrelKV int4_g32 scale overflowed FP16";
                return false;
            }
            if (amax > 0.0f && (sb & 0x7FFFu) == 0u) {
                sb = 0x0001u;
            }
            put_u16_le(dst_scales + g * 2u, sb);
            const float sc = mongrelkv_f16_to_f32(sb);
            const float s_eff = sc > 0.0f ? sc : 1.0f;
            uint8_t * out_grp = dst_data + g * 16u;
            for (size_t j = 0; j < 16u; ++j) {
                const float s0 = std::clamp(grp[j * 2u]      / s_eff, -8.0f, 7.0f);
                const float s1 = std::clamp(grp[j * 2u + 1u] / s_eff, -8.0f, 7.0f);
                const long q0 = std::clamp<long>(round_ties_to_even_f32(s0), -8L, 7L);
                const long q1 = std::clamp<long>(round_ties_to_even_f32(s1), -8L, 7L);
                const uint8_t lo = static_cast<uint8_t>(static_cast<int>(q0)) & 0x0Fu;
                const uint8_t hi = static_cast<uint8_t>(static_cast<int>(q1)) & 0x0Fu;
                out_grp[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
        return true;
    }

    err = "MongrelKV unsupported encode quantization kind";
    return false;
}

// --------------------------------------------------------------------------- Hybrid (CHSP / MHSP) shared codec helpers
// ---------------------------------------------------------------------------

bool hybrid_rec_encoded_bytes(size_t n_elems, mongrelkv_hybrid_rec_quant q, size_t & out_bytes) {
    const size_t max_blob = mongrelkv_max_blob_bytes();
    switch (q) {
        case MONGRELKV_REC_FP32:
            return checked_byte_len({static_cast<uint64_t>(n_elems), 4u}, max_blob, out_bytes);
        case MONGRELKV_REC_BF16:
            return checked_byte_len({static_cast<uint64_t>(n_elems), 2u}, max_blob, out_bytes);
        case MONGRELKV_REC_INT8_G32: {
            const uint64_t n = static_cast<uint64_t>(n_elems);
            const uint64_t n_groups = (n + MONGRELKV_HYBRID_REC_GROUP - 1u) / MONGRELKV_HYBRID_REC_GROUP;
            uint64_t sb = 0;
            if (!checked_mul_u64(n_groups, 2u, sb)) {
                return false;
            }
            if (n > std::numeric_limits<uint64_t>::max() - sb) {
                return false;
            }
            const uint64_t total = sb + n;
            if (total > static_cast<uint64_t>(max_blob)) {
                return false;
            }
            out_bytes = static_cast<size_t>(total);
            return true;
        }
        default:
            return false;
    }
}

bool hybrid_kv_head_bytes(mongrelkv_hybrid_kv_type kv_type, uint32_t head_dim, size_t & out_bytes) {
    const size_t max_blob = mongrelkv_max_blob_bytes();
    if (head_dim == 0 || head_dim > MONGRELKV_MAX_HEAD_DIM) {
        return false;
    }
    if (kv_type == MONGRELKV_HYBRID_KV_F16) {
        return checked_byte_len({static_cast<uint64_t>(head_dim), 2u}, max_blob, out_bytes);
    }
    if (kv_type == MONGRELKV_HYBRID_KV_Q8_0) {
        if ((head_dim % 32u) != 0) {
            return false;
        }
        return checked_byte_len({static_cast<uint64_t>(head_dim / 32u), 34u}, max_blob, out_bytes);
    }
    return false;
}

bool hybrid_kv_tensor_bytes(
        mongrelkv_hybrid_kv_type kv_type,
        uint32_t n_pos,
        uint32_t n_kv_heads,
        uint32_t head_dim,
        size_t & out_bytes) {
    size_t hb = 0;
    if (!hybrid_kv_head_bytes(kv_type, head_dim, hb)) {
        return false;
    }
    return checked_byte_len(
            {static_cast<uint64_t>(n_pos), static_cast<uint64_t>(n_kv_heads), static_cast<uint64_t>(hb)},
            mongrelkv_max_blob_bytes(), out_bytes);
}

bool validate_f32_wire_slice(const uint8_t * data, size_t n_elems, const char * what, std::string & err) {
    for (size_t i = 0; i < n_elems; ++i) {
        const float v = read_f32_le(data + i * 4u);
        if (!std::isfinite(v)) {
            err = std::string(what) + " contains non-finite FP32 value";
            return false;
        }
    }
    return true;
}

bool decode_f32_wire_slice(const uint8_t * data, size_t n_elems, std::vector<float> & out, const char * what, std::string & err) {
    out.resize(n_elems);
    for (size_t i = 0; i < n_elems; ++i) {
        const float v = read_f32_le(data + i * 4u);
        if (!std::isfinite(v)) {
            err = std::string(what) + " contains non-finite FP32 value";
            return false;
        }
        out[i] = v;
    }
    return true;
}

struct f32_span {
    const float * data = nullptr;
    size_t        size = 0u;
};

struct encode_out_target {
    uint8_t * (*allocate)(void * ctx, size_t total_bytes, size_t max_blob, std::string & err);
    void      (*commit)(void * ctx, size_t total_bytes) noexcept;
    void      (*abort)(void * ctx) noexcept;
    void *    ctx = nullptr;
};

struct encode_out_guard {
    encode_out_target target;
    bool              committed = false;
    ~encode_out_guard() noexcept {
        if (!committed && target.abort) {
            target.abort(target.ctx);
        }
    }
};

static uint8_t * vec_encode_target_allocate(void * ctx, size_t total_bytes, size_t /*max_blob*/, std::string & err) {
    auto * vec = static_cast<std::vector<uint8_t> *>(ctx);
    try {
        vec->resize(total_bytes);
    } catch (const std::bad_alloc &) {
        vec->clear();
        err = "out of memory allocating encoded MongrelKV blob";
        return nullptr;
    }
    return total_bytes > 0u ? vec->data() : nullptr;
}

static void vec_encode_target_commit(void * /*ctx*/, size_t /*total_bytes*/) noexcept {}

static void vec_encode_target_abort(void * ctx) noexcept {
    static_cast<std::vector<uint8_t> *>(ctx)->clear();
}

static encode_out_target make_vec_encode_target(std::vector<uint8_t> & out_blob) noexcept {
    return encode_out_target{
        &vec_encode_target_allocate,
        &vec_encode_target_commit,
        &vec_encode_target_abort,
        &out_blob
    };
}

bool encode_f32_wire_slice_to_buf(const float * p, size_t n, uint8_t * dst, const char * what, std::string & err) {
    if (n == 0u) {
        return true;
    }
    if (!p || !dst) {
        err = std::string(what) + " null FP32 pointer";
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!std::isfinite(p[i])) {
            err = std::string(what) + " contains non-finite FP32 value";
            return false;
        }
    }
    if (host_is_little_endian()) {
        std::memcpy(dst, p, n * sizeof(float));
    } else {
        for (size_t i = 0; i < n; ++i) {
            uint32_t u = 0;
            std::memcpy(&u, &p[i], sizeof(u));
            dst[i * 4u + 0u] = static_cast<uint8_t>(u & 0xFFu);
            dst[i * 4u + 1u] = static_cast<uint8_t>((u >> 8) & 0xFFu);
            dst[i * 4u + 2u] = static_cast<uint8_t>((u >> 16) & 0xFFu);
            dst[i * 4u + 3u] = static_cast<uint8_t>((u >> 24) & 0xFFu);
        }
    }
    return true;
}

bool encode_hybrid_kv_q8_0_fused_scalar(
        const float * src,
        size_t n_blocks,
        uint8_t sim_bits,
        uint8_t * dst,
        const char * what,
        std::string & err) {
    if (sim_bits == 0u) {
        for (size_t b = 0; b < n_blocks; ++b) {
            const float * grp = src + b * 32u;
            uint8_t * out_blk = dst + b * 34u;
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = grp[j];
                if (!std::isfinite(v)) {
                    err = std::string(what) + " contains non-finite FP32 value";
                    return false;
                }
                amax = std::max(amax, std::fabs(v));
            }
            if (amax == 0.0f) {
                std::memset(out_blk, 0, 34u);
                continue;
            }
            uint16_t sb = mongrelkv_f32_to_f16_bits(amax / 127.0f);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " Q8_0 FP16 scale overflowed";
                return false;
            }
            if ((sb & 0x7FFFu) == 0u) {
                sb = 0x0001u;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            bool any_nz = false;
            for (size_t j = 0; j < 32u; ++j) {
                const float scaled = sc > 0.0f ? std::clamp(grp[j] / sc, -127.0f, 127.0f) : 0.0f;
                const long qv = std::clamp<long>(round_ties_to_even_f32(scaled), -127L, 127L);
                out_blk[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(qv));
                if (qv != 0) {
                    any_nz = true;
                }
            }
            if (!any_nz) {
                sb = 0u;
            }
            out_blk[0] = static_cast<uint8_t>(sb & 0xFFu);
            out_blk[1] = static_cast<uint8_t>((sb >> 8) & 0xFFu);
        }
        return true;
    }

    const long  qmax   = (1L << (sim_bits - 1u)) - 1L;
    const float qmax_f = static_cast<float>(qmax);
    for (size_t b = 0; b < n_blocks; ++b) {
        const float * grp = src + b * 32u;
        uint8_t * out_blk = dst + b * 34u;
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) {
            const float v = grp[j];
            if (!std::isfinite(v)) {
                err = std::string(what) + " contains non-finite FP32 value";
                return false;
            }
            amax = std::max(amax, std::fabs(v));
        }
        if (amax == 0.0f) {
            std::memset(out_blk, 0, 34u);
            continue;
        }
        const float scale = std::max(amax, 1e-8f) / qmax_f;
        float rec[32];
        float amax2 = 0.0f;
        for (size_t j = 0; j < 32u; ++j) {
            const float scaled = std::clamp(grp[j] / scale, -qmax_f, qmax_f);
            const long  q      = std::clamp<long>(round_ties_to_even_f32(scaled), -qmax, qmax);
            const float r      = static_cast<float>(q) * scale;
            if (!std::isfinite(r)) {
                err = std::string(what) + " contains non-finite FP32 value";
                return false;
            }
            rec[j] = r;
            amax2  = std::max(amax2, std::fabs(r));
        }
        if (amax2 == 0.0f) {
            std::memset(out_blk, 0, 34u);
            continue;
        }
        uint16_t sb = mongrelkv_f32_to_f16_bits(amax2 / 127.0f);
        if ((sb & 0x7C00u) == 0x7C00u) {
            err = std::string(what) + " Q8_0 FP16 scale overflowed";
            return false;
        }
        if ((sb & 0x7FFFu) == 0u) {
            sb = 0x0001u;
        }
        const float sc = mongrelkv_f16_to_f32(sb);
        bool any_nz = false;
        for (size_t j = 0; j < 32u; ++j) {
            const float scaled = sc > 0.0f ? std::clamp(rec[j] / sc, -127.0f, 127.0f) : 0.0f;
            const long  qv     = std::clamp<long>(round_ties_to_even_f32(scaled), -127L, 127L);
            out_blk[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(qv));
            if (qv != 0) {
                any_nz = true;
            }
        }
        if (!any_nz) {
            sb = 0u;
        }
        out_blk[0] = static_cast<uint8_t>(sb & 0xFFu);
        out_blk[1] = static_cast<uint8_t>((sb >> 8) & 0xFFu);
    }
    return true;
}

bool encode_recurrent_state_to_buf(
        const float * src,
        size_t n_elems,
        mongrelkv_hybrid_rec_quant quant,
        uint8_t * dst,
        std::string & err) {
    if (!src && n_elems > 0) {
        err = "null pointer in recurrent state encode";
        return false;
    }
    if (quant == MONGRELKV_REC_FP32) {
        for (size_t i = 0; i < n_elems; ++i) {
            if (!std::isfinite(src[i])) {
                err = "recurrent state encode input contains non-finite float";
                return false;
            }
        }
        if (n_elems > 0u) {
            if (host_is_little_endian()) {
                std::memcpy(dst, src, n_elems * sizeof(float));
            } else {
                for (size_t i = 0; i < n_elems; ++i) {
                    uint32_t u = 0;
                    std::memcpy(&u, &src[i], sizeof(u));
                    dst[i * 4u + 0u] = static_cast<uint8_t>(u & 0xFFu);
                    dst[i * 4u + 1u] = static_cast<uint8_t>((u >> 8) & 0xFFu);
                    dst[i * 4u + 2u] = static_cast<uint8_t>((u >> 16) & 0xFFu);
                    dst[i * 4u + 3u] = static_cast<uint8_t>((u >> 24) & 0xFFu);
                }
            }
        }
        return true;
    }
    if (quant == MONGRELKV_REC_BF16) {
        for (size_t i = 0; i < n_elems; ++i) {
            if (!std::isfinite(src[i])) {
                err = "recurrent state encode input contains non-finite float";
                return false;
            }
            const uint16_t bits = mongrelkv_f32_to_bf16_bits(src[i]);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "recurrent state BF16 encode overflowed to Inf/NaN";
                return false;
            }
            dst[i * 2u + 0u] = static_cast<uint8_t>(bits & 0xFFu);
            dst[i * 2u + 1u] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
        }
        return true;
    }
    if (quant == MONGRELKV_REC_INT8_G32) {
        size_t cursor = 0;
        size_t out_off = 0;
        while (cursor < n_elems) {
            const size_t glen = std::min(MONGRELKV_HYBRID_REC_GROUP, n_elems - cursor);
            const float * grp = src + cursor;
            uint8_t * out_blk = dst + out_off;
            float amax = 0.0f;
            for (size_t j = 0; j < glen; ++j) {
                const float v = grp[j];
                if (!std::isfinite(v)) {
                    err = "recurrent state encode input contains non-finite float";
                    return false;
                }
                amax = std::max(amax, std::fabs(v));
            }
            uint16_t sb = 0u;
            if (amax > 0.0f) {
                sb = mongrelkv_f32_to_f16_bits(amax / 127.0f);
                if ((sb & 0x7C00u) == 0x7C00u) {
                    err = "recurrent state int8_g32 FP16 scale overflowed";
                    return false;
                }
                if ((sb & 0x7FFFu) == 0u) {
                    sb = 0x0001u;
                }
                const float sc = mongrelkv_f16_to_f32(sb);
                bool any_nz = false;
                for (size_t j = 0; j < glen; ++j) {
                    const float scaled = sc > 0.0f ? std::clamp(grp[j] / sc, -127.0f, 127.0f) : 0.0f;
                    const long qv = std::clamp<long>(round_ties_to_even_f32(scaled), -127L, 127L);
                    out_blk[2u + j] = static_cast<uint8_t>(static_cast<int8_t>(qv));
                    if (qv != 0) {
                        any_nz = true;
                    }
                }
                if (!any_nz) {
                    sb = 0u;
                }
            } else {
                std::memset(out_blk + 2u, 0, glen);
            }
            out_blk[0] = static_cast<uint8_t>(sb & 0xFFu);
            out_blk[1] = static_cast<uint8_t>((sb >> 8) & 0xFFu);
            cursor += glen;
            out_off += 2u + glen;
        }
        return true;
    }
    err = "unsupported recurrent quantization kind";
    return false;
}

bool validate_recurrent_state_wire(
        const uint8_t * data,
        size_t len,
        size_t n_elems,
        mongrelkv_hybrid_rec_quant quant,
        std::string & err) {
    size_t exp_bytes = 0;
    if (!hybrid_rec_encoded_bytes(n_elems, quant, exp_bytes) || exp_bytes != len) {
        err = "recurrent state byte length mismatch";
        return false;
    }
    if (quant == MONGRELKV_REC_FP32) {
        return validate_f32_wire_slice(data, n_elems, "recurrent FP32 state", err);
    }
    if (quant == MONGRELKV_REC_BF16) {
        for (size_t i = 0; i < n_elems; ++i) {
            if ((read_u16_le(data + i * 2u) & 0x7F80u) == 0x7F80u) {
                err = "recurrent state contains non-finite BF16 value";
                return false;
            }
        }
        return true;
    }
    if (quant == MONGRELKV_REC_INT8_G32) {
        size_t bpos = 0;
        size_t epos = 0;
        while (epos < n_elems) {
            const size_t glen = std::min(MONGRELKV_HYBRID_REC_GROUP, n_elems - epos);
            const uint16_t sb = read_u16_le(data + bpos);
            bpos += 2u;
            if ((sb & 0x8000u) != 0u) {
                err = "recurrent int8_g32 contains negative FP16 scale";
                return false;
            }
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "recurrent int8_g32 contains non-finite FP16 scale";
                return false;
            }
            for (size_t j = 0; j < glen; ++j) {
                const int8_t q = static_cast<int8_t>(data[bpos + j]);
                if (q == -128) {
                    err = "recurrent int8_g32 contains non-canonical -128 code";
                    return false;
                }
                if (sb == 0u && q != 0) {
                    err = "recurrent int8_g32 has zero scale with non-zero code";
                    return false;
                }
            }
            bpos += glen;
            epos += glen;
        }
        return true;
    }
    err = "unsupported recurrent quantization kind";
    return false;
}

bool validate_hybrid_kv_wire_range(
        const uint8_t * data,
        size_t elem_off,
        size_t n_elems,
        mongrelkv_hybrid_kv_type kv_type,
        const char * what,
        std::string & err) {
    if (kv_type == MONGRELKV_HYBRID_KV_F16) {
        const uint8_t * src = data + elem_off * 2u;
        size_t i = 0;
        if (host_is_little_endian()) {
            constexpr uint64_t mask64 = 0x7C007C007C007C00ULL;
            constexpr uint64_t lsb64  = 0x0400040004000400ULL;
            constexpr uint64_t hi64   = 0x8000800080008000ULL;
            for (; i + 16u <= n_elems; i += 16u) {
                uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                std::memcpy(&w0, src + i * 2u +  0u, 8u);
                std::memcpy(&w1, src + i * 2u +  8u, 8u);
                std::memcpy(&w2, src + i * 2u + 16u, 8u);
                std::memcpy(&w3, src + i * 2u + 24u, 8u);
                const uint64_t bad =
                        (((w0 & mask64) + lsb64) | ((w1 & mask64) + lsb64) |
                         ((w2 & mask64) + lsb64) | ((w3 & mask64) + lsb64)) & hi64;
                if (bad != 0ULL) {
                    err = std::string(what) + " contains non-finite FP16 KV value";
                    return false;
                }
            }
        }
        for (; i < n_elems; ++i) {
            if ((read_u16_le(src + i * 2u) & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite FP16 KV value";
                return false;
            }
        }
        return true;
    }
    if (kv_type == MONGRELKV_HYBRID_KV_Q8_0) {
        if ((elem_off % 32u) != 0u || (n_elems % 32u) != 0u) {
            err = std::string(what) + " unaligned Q8_0 range";
            return false;
        }
        const size_t b0 = elem_off / 32u;
        const size_t nb = n_elems / 32u;
        // Finite FP16 scale (|d| <= 65504) times int8 [-128, 127] is always finite in FP32.
        for (size_t b = 0; b < nb; ++b) {
            const uint16_t sb = read_u16_le(data + (b0 + b) * 34u);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite Q8_0 FP16 scale";
                return false;
            }
        }
        return true;
    }
    err = std::string(what) + " unsupported hybrid KV type";
    return false;
}

bool decode_hybrid_kv_range_to_f32(
        const uint8_t * data,
        size_t elem_off,
        size_t n_elems,
        mongrelkv_hybrid_kv_type kv_type,
        float * out,
        const char * what,
        std::string & err) {
    if (kv_type == MONGRELKV_HYBRID_KV_F16) {
        const uint8_t * src = data + elem_off * 2u;
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(src + i * 2u);
            if ((bits & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite FP16 KV value";
                return false;
            }
            out[i] = mongrelkv_f16_to_f32(bits);
        }
        return true;
    }
    if (kv_type == MONGRELKV_HYBRID_KV_Q8_0) {
        if ((elem_off % 32u) != 0u || (n_elems % 32u) != 0u) {
            err = std::string(what) + " unaligned Q8_0 range";
            return false;
        }
        const size_t b0 = elem_off / 32u;
        const size_t nb = n_elems / 32u;
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t * blk = data + (b0 + b) * 34u;
            const uint16_t sb = read_u16_le(blk);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite Q8_0 FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const auto * q = reinterpret_cast<const int8_t *>(blk + 2u);
            float * dst = out + b * 32u;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = static_cast<float>(q[j]) * sc;
                if (!std::isfinite(v)) {
                    err = std::string(what) + " contains non-finite Q8_0 decoded value";
                    return false;
                }
                dst[j] = v;
            }
        }
        return true;
    }
    err = std::string(what) + " unsupported hybrid KV type";
    return false;
}

bool convert_hybrid_kv_range_to_native(
        const uint8_t * src,
        size_t elem_off,
        size_t n_elems,
        mongrelkv_hybrid_kv_type src_type,
        ggml_type dst_type,
        uint8_t * dst_chunk,
        const char * what,
        std::string & err) {
    if (src_type == MONGRELKV_HYBRID_KV_F16 && dst_type == GGML_TYPE_F16) {
        if (!validate_hybrid_kv_wire_range(src, elem_off, n_elems, src_type, what, err)) {
            return false;
        }
        if (host_is_little_endian()) {
            std::memcpy(dst_chunk, src + elem_off * 2u, n_elems * 2u);
        } else {
            const uint8_t * sp = src + elem_off * 2u;
            for (size_t i = 0; i < n_elems; ++i) {
                const uint16_t bits = read_u16_le(sp + i * 2u);
                std::memcpy(dst_chunk + i * 2u, &bits, 2u);
            }
        }
        return true;
    }
    if (src_type == MONGRELKV_HYBRID_KV_Q8_0 && dst_type == GGML_TYPE_Q8_0) {
        if (!validate_hybrid_kv_wire_range(src, elem_off, n_elems, src_type, what, err)) {
            return false;
        }
        const size_t b0 = elem_off / 32u;
        const size_t nb = n_elems / 32u;
        if (host_is_little_endian()) {
            std::memcpy(dst_chunk, src + b0 * 34u, nb * 34u);
        } else {
            for (size_t b = 0; b < nb; ++b) {
                const uint8_t * sb_src = src + (b0 + b) * 34u;
                uint8_t * sb_dst       = dst_chunk + b * 34u;
                const uint16_t d = read_u16_le(sb_src);
                std::memcpy(sb_dst, &d, 2u);
                std::memcpy(sb_dst + 2u, sb_src + 2u, 32u);
            }
        }
        return true;
    }
    if (src_type == MONGRELKV_HYBRID_KV_Q8_0 && (dst_type == GGML_TYPE_F16 || dst_type == GGML_TYPE_BF16)) {
        if ((elem_off % 32u) != 0u || (n_elems % 32u) != 0u) {
            err = std::string(what) + " unaligned Q8_0 range";
            return false;
        }
        const size_t b0 = elem_off / 32u;
        const size_t nb = n_elems / 32u;
#if MONGRELKV_HAVE_X86_INTRINSICS
        if (dst_type == GGML_TYPE_F16 && host_is_little_endian() && has_x86_avx2_f16c()) {
            if (dequant_q8_0_to_f16_avx2_f16c(src + b0 * 34u, nb, dst_chunk)) {
                return true;
            }
        }
#endif
        const bool to_f16 = (dst_type == GGML_TYPE_F16);
        for (size_t b = 0; b < nb; ++b) {
            const uint8_t * blk = src + (b0 + b) * 34u;
            const uint16_t sb = read_u16_le(blk);
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite Q8_0 FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            const auto * q = reinterpret_cast<const int8_t *>(blk + 2u);
            uint8_t * dst_b = dst_chunk + b * 64u;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = static_cast<float>(q[j]) * sc;
                if (!std::isfinite(v)) {
                    err = std::string(what) + " contains non-finite Q8_0 decoded value";
                    return false;
                }
                uint16_t out_bits = 0;
                if (to_f16) {
                    out_bits = mongrelkv_f32_to_f16_bits(v);
                    if ((out_bits & 0x7C00u) == 0x7C00u) {
                        err = std::string(what) + " Q8_0 decoded value overflowed FP16 range";
                        return false;
                    }
                } else {
                    out_bits = mongrelkv_f32_to_bf16_bits(v);
                    if ((out_bits & 0x7F80u) == 0x7F80u) {
                        err = std::string(what) + " Q8_0 decoded value overflowed BF16 range";
                        return false;
                    }
                }
                std::memcpy(dst_b + j * 2u, &out_bits, 2u);
            }
        }
        return true;
    }
    if (src_type == MONGRELKV_HYBRID_KV_F16 && dst_type == GGML_TYPE_BF16) {
        const uint8_t * sp = src + elem_off * 2u;
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(sp + i * 2u);
            if ((bits & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " contains non-finite FP16 KV value";
                return false;
            }
            const uint16_t b = mongrelkv_f32_to_bf16_bits(mongrelkv_f16_to_f32(bits));
            std::memcpy(dst_chunk + i * 2u, &b, 2u);
        }
        return true;
    }
    if (src_type == MONGRELKV_HYBRID_KV_F16 && dst_type == GGML_TYPE_Q8_0) {
        if ((elem_off % 32u) != 0u || (n_elems % 32u) != 0u) {
            err = std::string(what) + " F16->Q8_0 requires 32-element alignment";
            return false;
        }
        const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
        if (!traits || !traits->from_float_ref) {
            err = std::string(what) + " GGML Q8_0 quantizer unavailable";
            return false;
        }
        const uint8_t * sp = src + elem_off * 2u;
        const size_t nb = n_elems / 32u;
        float tmp[32];
        uint16_t aligned_blk[17]; // 34 bytes, 2-byte aligned for block_q8_0
        for (size_t b = 0; b < nb; ++b) {
            for (size_t j = 0; j < 32u; ++j) {
                const uint16_t bits = read_u16_le(sp + (b * 32u + j) * 2u);
                if ((bits & 0x7C00u) == 0x7C00u) {
                    err = std::string(what) + " contains non-finite FP16 KV value";
                    return false;
                }
                tmp[j] = mongrelkv_f16_to_f32(bits);
            }
            traits->from_float_ref(tmp, aligned_blk, 32);
            if ((aligned_blk[0] & 0x7C00u) == 0x7C00u) {
                err = std::string(what) + " F16->Q8_0 scale overflowed FP16 range";
                return false;
            }
            std::memcpy(dst_chunk + b * 34u, aligned_blk, 34u);
        }
        return true;
    }
    err = std::string(what) + " unsupported hybrid KV native conversion";
    return false;
}

bool validate_hybrid_kv_wire(
        const uint8_t * data,
        size_t n_elems,
        mongrelkv_hybrid_kv_type kv_type,
        const char * what,
        std::string & err) {
    return validate_hybrid_kv_wire_range(data, 0u, n_elems, kv_type, what, err);
}

bool decode_hybrid_kv_to_f32(
        const uint8_t * data,
        size_t n_elems,
        mongrelkv_hybrid_kv_type kv_type,
        std::vector<float> & out,
        const char * what,
        std::string & err) {
    out.resize(n_elems);
    return decode_hybrid_kv_range_to_f32(data, 0u, n_elems, kv_type, out.data(), what, err);
}

bool parse_hybrid_envelope(
        const uint8_t * data,
        size_t len,
        const uint8_t expected_magic[4],
        mongrelkv_hybrid_envelope & out,
        std::string & err) {
    out = {};
    if (!data || len < MONGRELKV_HYBRID_ENVELOPE_BYTES) {
        err = "hybrid-state page truncated before 152-byte envelope";
        return false;
    }
    if (len > mongrelkv_max_blob_bytes()) {
        err = "hybrid-state page exceeds maximum blob size limit";
        return false;
    }
    if (std::memcmp(data, expected_magic, 4) != 0) {
        err = "hybrid-state page magic mismatch";
        return false;
    }
    std::memcpy(out.magic, data, 4);
    out.version       = read_u16_le(data + 4);
    out.flags         = read_u16_le(data + 6);
    out.header_bytes  = read_u32_le(data + 8);
    out.payload_bytes = read_u32_le(data + 12);
    out.n_pos         = read_u32_le(data + 16);
    out.tmax          = read_u32_le(data + 20);
    std::memcpy(out.model_fingerprint.data(),     data + 24,  32);
    std::memcpy(out.tokenizer_fingerprint.data(), data + 56,  32);
    std::memcpy(out.adapter_fingerprint.data(),   data + 88,  32);
    std::memcpy(out.prefix_token_sha256.data(),   data + 120, 32);

    if ((out.flags & MONGRELKV_HYBRID_FLAG_THINKING) != 0u) {
        err = "hybrid-state page enable_thinking flag bit must be 0";
        return false;
    }
    if (out.version == MONGRELKV_VERSION_V1) {
        if (out.flags != 0u) {
            err = "hybrid-state v1 page reserved flag bits must be 0";
            return false;
        }
        out.rec_quant = MONGRELKV_REC_FP32;
    } else if (out.version == MONGRELKV_VERSION_V2) {
        if ((out.flags & ~(MONGRELKV_HYBRID_FLAG_THINKING | MONGRELKV_HYBRID_FLAG_QUANT_MASK)) != 0u) {
            err = "hybrid-state v2 page reserved flag bits must be 0";
            return false;
        }
        const uint16_t qf = out.flags & MONGRELKV_HYBRID_FLAG_QUANT_MASK;
        if (qf == MONGRELKV_HYBRID_FLAG_INT8_G32) {
            out.rec_quant = MONGRELKV_REC_INT8_G32;
        } else if (qf == MONGRELKV_HYBRID_FLAG_BF16) {
            out.rec_quant = MONGRELKV_REC_BF16;
        } else {
            err = "hybrid-state v2 page requires a valid recurrent quantization flag";
            return false;
        }
    } else {
        err = "unsupported hybrid-state page version " + std::to_string(out.version);
        return false;
    }

    if (out.header_bytes < MONGRELKV_HYBRID_ENVELOPE_BYTES) {
        err = "hybrid-state header_bytes smaller than 152-byte envelope";
        return false;
    }
    if (out.n_pos == 0u || out.tmax == 0u || out.n_pos > out.tmax) {
        err = "hybrid-state invalid n_pos / tmax range";
        return false;
    }
    size_t declared_total = 0;
    if (add_overflow(out.header_bytes, out.payload_bytes, declared_total) || declared_total != len) {
        err = "hybrid-state declared size mismatch";
        return false;
    }
    return true;
}

void write_hybrid_envelope(std::vector<uint8_t> & out, const mongrelkv_hybrid_envelope & env) {
    out.insert(out.end(), env.magic, env.magic + 4);
    write_u16_le(out, env.version);
    write_u16_le(out, env.flags);
    write_u32_le(out, env.header_bytes);
    write_u32_le(out, env.payload_bytes);
    write_u32_le(out, env.n_pos);
    write_u32_le(out, env.tmax);
    out.insert(out.end(), env.model_fingerprint.begin(),     env.model_fingerprint.end());
    out.insert(out.end(), env.tokenizer_fingerprint.begin(), env.tokenizer_fingerprint.end());
    out.insert(out.end(), env.adapter_fingerprint.begin(),   env.adapter_fingerprint.end());
    out.insert(out.end(), env.prefix_token_sha256.begin(),   env.prefix_token_sha256.end());
}

bool hybrid_rec_wire_version_flags(mongrelkv_hybrid_rec_quant q, uint16_t & ver, uint16_t & flags) {
    switch (q) {
        case MONGRELKV_REC_FP32:
            ver   = MONGRELKV_VERSION_V1;
            flags = 0u;
            return true;
        case MONGRELKV_REC_INT8_G32:
            ver   = MONGRELKV_VERSION_V2;
            flags = MONGRELKV_HYBRID_FLAG_INT8_G32;
            return true;
        case MONGRELKV_REC_BF16:
            ver   = MONGRELKV_VERSION_V2;
            flags = MONGRELKV_HYBRID_FLAG_BF16;
            return true;
        default:
            return false;
    }
}

bool validate_chsp_metadata(
        const std::string & pc,
        const std::string & lp,
        uint32_t n_mamba,
        uint32_t n_attn,
        std::string & err) {
    for (unsigned char c : pc) {
        if (c < 0x20u || c > 0x7Eu) {
            err = "CHSP position_contract contains non-printable ASCII or NUL byte";
            return false;
        }
    }
    if (!lp.empty()) {
        uint32_t cnt_m = 0, cnt_a = 0;
        for (char c : lp) {
            if (c == 'M') {
                ++cnt_m;
            } else if (c == 'A' || c == '*') {
                ++cnt_a;
            } else if (c == 'E' || c == '-') {
                // MoE / MLP layer marker
            } else {
                err = "CHSP layer_pattern contains invalid layer marker";
                return false;
            }
        }
        if (cnt_m != n_mamba || cnt_a != n_attn) {
            err = "CHSP layer_pattern counts do not match header n_mamba/n_attn";
            return false;
        }
    }
    return true;
}

bool chsp_header_geometry(
        const mongrelkv_chsp_header & h,
        uint32_t n_pos,
        size_t & out_conv_el,
        size_t & out_ssm_el,
        size_t & out_attn_bytes,
        size_t & out_attn_f32_pair_bytes,
        std::string & err) {
    if (h.last_hidden_valid != 1u) {
        err = "CHSP last_hidden_valid must be 1";
        return false;
    }
    if (h.hidden == 0u || h.head_dim == 0u || h.n_kv_heads == 0u || h.ssm_conv_kernel == 0u) {
        err = "CHSP invalid zero geometry dimension";
        return false;
    }
    if (h.n_mamba > 65536u || h.n_attn > 65536u) {
        err = "CHSP layer count exceeds limit";
        return false;
    }
    if (h.rope_dim != 0u && ((h.rope_dim % 2u) != 0u || h.rope_dim > h.head_dim)) {
        err = "CHSP invalid rope_dim";
        return false;
    }
    if (h.n_mamba > 0u) {
        uint64_t exp_inner = 0;
        if (h.ssm_n_heads == 0u || h.ssm_head_dim == 0u || h.ssm_state_size == 0u ||
            !checked_mul_u64(h.ssm_n_heads, h.ssm_head_dim, exp_inner) ||
            exp_inner != static_cast<uint64_t>(h.ssm_inner_size)) {
            err = "CHSP ssm_inner_size does not match ssm_n_heads * ssm_head_dim";
            return false;
        }
    }
    if (h.kv_type != MONGRELKV_HYBRID_KV_F16 && h.kv_type != MONGRELKV_HYBRID_KV_Q8_0) {
        err = "CHSP unsupported kv_type (only F16 and Q8_0 are allowed)";
        return false;
    }
    const size_t max_blob    = mongrelkv_max_blob_bytes();
    const size_t max_decoded = mongrelkv_max_decoded_bytes();
    if (!hybrid_kv_tensor_bytes(h.kv_type, n_pos, h.n_kv_heads, h.head_dim, out_attn_bytes)) {
        err = "CHSP attention KV tensor size invalid or overflow";
        return false;
    }
    if (!checked_byte_len({2u, n_pos, h.n_kv_heads, h.head_dim, 4u}, max_decoded, out_attn_f32_pair_bytes)) {
        err = "CHSP expanded attention KV size exceeds decoded ceiling";
        return false;
    }
    uint64_t groups = 0, conv_dim = 0;
    if (!checked_mul_u64(h.ssm_n_groups, h.ssm_state_size, groups) ||
        !checked_mul_u64(groups, 2u, groups) ||
        groups > std::numeric_limits<uint64_t>::max() - h.ssm_inner_size) {
        err = "CHSP conv_dim overflow";
        return false;
    }
    conv_dim = static_cast<uint64_t>(h.ssm_inner_size) + groups;
    if (!checked_byte_len({static_cast<uint64_t>(h.ssm_conv_kernel - 1u), conv_dim}, max_blob, out_conv_el)) {
        err = "CHSP conv element count overflow";
        return false;
    }
    if (!checked_byte_len({h.ssm_n_heads, h.ssm_head_dim, h.ssm_state_size}, max_blob, out_ssm_el)) {
        err = "CHSP ssm element count overflow";
        return false;
    }
    return true;
}

bool mhsp_header_geometry(
        const mongrelkv_mhsp_header & h,
        uint32_t n_pos,
        size_t & out_kv_bytes,
        size_t & out_kv_f32_pair_bytes,
        size_t & out_ring_el,
        size_t & out_conv_el,
        size_t & out_state_el,
        size_t & out_ple_el,
        size_t & out_nextn_el,
        std::string & err) {
    if (h.enable_thinking != 0u) {
        err = "MHSP enable_thinking must be 0";
        return false;
    }
    if (h.reserved != 0u) {
        err = "MHSP header reserved byte must be 0";
        return false;
    }
    if (h.has_mtp > 1u) {
        err = "MHSP has_mtp must be 0 or 1";
        return false;
    }
    if (static_cast<uint64_t>(h.n_qsa) + static_cast<uint64_t>(h.n_gdn) != static_cast<uint64_t>(h.n_layers)) {
        err = "MHSP header n_qsa + n_gdn must equal n_layers";
        return false;
    }
    if (h.n_layers > (h.has_mtp != 0u ? 65535u : 65536u)) {
        err = "MHSP header n_layers exceeds u16 layer table capacity";
        return false;
    }
    if (h.n_layers > 0u && h.ple_index >= h.n_layers) {
        err = "MHSP header ple_index out of range";
        return false;
    }
    if (h.ple_ngram > 64u) {
        err = "MHSP header ple_ngram exceeds 64";
        return false;
    }
    if (h.hidden == 0u || h.head_dim == 0u || h.n_kv_heads == 0u || h.vocab == 0u ||
        h.gdn_dconv == 0u || h.ple_conv_k == 0u) {
        err = "MHSP invalid zero geometry dimension";
        return false;
    }
    if (h.kv_type != MONGRELKV_HYBRID_KV_F16 && h.kv_type != MONGRELKV_HYBRID_KV_Q8_0) {
        err = "MHSP unsupported kv_type (only F16 and Q8_0 are allowed)";
        return false;
    }
    const size_t max_blob    = mongrelkv_max_blob_bytes();
    const size_t max_decoded = mongrelkv_max_decoded_bytes();
    if (!hybrid_kv_tensor_bytes(h.kv_type, n_pos, h.n_kv_heads, h.head_dim, out_kv_bytes)) {
        err = "MHSP QSA KV tensor size invalid or overflow";
        return false;
    }
    if (!checked_byte_len({2u, n_pos, h.n_kv_heads, h.head_dim, 4u}, max_decoded, out_kv_f32_pair_bytes)) {
        err = "MHSP expanded QSA KV size exceeds decoded ceiling";
        return false;
    }
    if (!checked_byte_len({MONGRELKV_MHSP_INDEXER_RING_ENTRIES, h.idx_hd}, max_blob, out_ring_el)) {
        err = "MHSP indexer ring size overflow";
        return false;
    }
    uint64_t keys_c = 0, vals_c = 0;
    if (!checked_mul_u64(h.gdn_nk, h.gdn_dk, keys_c) ||
        !checked_mul_u64(keys_c, 2u, keys_c) ||
        !checked_mul_u64(h.gdn_nv, h.gdn_dv, vals_c) ||
        vals_c > std::numeric_limits<uint64_t>::max() - keys_c) {
        err = "MHSP gdn_c overflow";
        return false;
    }
    const uint64_t gdn_c = keys_c + vals_c;
    if (!checked_byte_len({static_cast<uint64_t>(h.gdn_dconv - 1u), gdn_c}, max_blob, out_conv_el)) {
        err = "MHSP GDN conv element count overflow";
        return false;
    }
    if (!checked_byte_len({h.gdn_nv, h.gdn_dk, h.gdn_dv}, max_blob, out_state_el)) {
        err = "MHSP GDN state element count overflow";
        return false;
    }
    if (!checked_byte_len({static_cast<uint64_t>(h.ple_conv_k - 1u), h.ple_ngram, h.hc, h.hidden}, max_blob, out_ple_el)) {
        err = "MHSP PLE conv element count overflow";
        return false;
    }
    if (!checked_byte_len({h.hc, h.hidden}, max_blob, out_nextn_el)) {
        err = "MHSP last_h_nextn element count overflow";
        return false;
    }
    return true;
}

bool validate_chsp_for_model(
        const struct llama_model * model,
        llama_memory_t mem,
        const mongrelkv_chsp_parsed & parsed,
        std::vector<uint16_t> & out_attn_layers,
        std::vector<uint16_t> & out_recr_layers,
        std::string & err) {
    out_attn_layers.clear();
    out_recr_layers.clear();
    if (!model) {
        err = "model not loaded";
        return false;
    }
    if (mem && (!llama_memory_supports_hybrid_state(mem) || llama_memory_has_idx_cache(mem))) {
        err = "loaded memory backend does not accept CHSP (Cascade 3) hybrid state";
        return false;
    }
    if (llama_model_has_ple(model)) {
        err = "CHSP pages are incompatible with PLE-enabled models";
        return false;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    if (n_layer <= 0) {
        err = "invalid model layer count";
        return false;
    }
    mongrelkv_get_model_layers(model, out_attn_layers, out_recr_layers);
    if (out_attn_layers.empty() || out_recr_layers.empty()) {
        err = "loaded model is not a hybrid attention+recurrent model for CHSP";
        return false;
    }
    const auto & h = parsed.header;
    if (h.n_attn != out_attn_layers.size() || h.n_mamba != out_recr_layers.size()) {
        err = "CHSP layer counts (mamba=" + std::to_string(h.n_mamba) + ", attn=" + std::to_string(h.n_attn) +
              ") mismatch loaded model (recr=" + std::to_string(out_recr_layers.size()) +
              ", attn=" + std::to_string(out_attn_layers.size()) + ")";
        return false;
    }
    if (!h.layer_pattern.empty()) {
        if (h.layer_pattern.size() != static_cast<size_t>(n_layer)) {
            err = "CHSP layer_pattern length does not match loaded model n_layer";
            return false;
        }
        for (int32_t il = 0; il < n_layer; ++il) {
            const char c = h.layer_pattern[static_cast<size_t>(il)];
            const bool is_r = llama_model_is_recurrent_layer(model, il);
            const bool is_a = llama_model_has_kv_layer(model, il);
            if (c == 'M' && !is_r) {
                err = "CHSP layer_pattern expects Mamba layer at " + std::to_string(il);
                return false;
            }
            if ((c == '*' || c == 'A') && !is_a) {
                err = "CHSP layer_pattern expects attention layer at " + std::to_string(il);
                return false;
            }
            if ((c == 'E' || c == '-') && (is_r || is_a)) {
                err = "CHSP layer_pattern expects non-memory layer at " + std::to_string(il);
                return false;
            }
        }
    }
    if (static_cast<uint32_t>(llama_model_n_embd(model)) != h.hidden) {
        err = "CHSP hidden size mismatches loaded model";
        return false;
    }
    const uint32_t model_r = llama_model_n_embd_r(model);
    const uint32_t model_s = llama_model_n_embd_s(model);
    if (parsed.mamba_layers[0].conv_elems != model_r || parsed.mamba_layers[0].ssm_elems != model_s) {
        err = "CHSP Mamba recurrent state dimensions mismatch loaded model";
        return false;
    }
    if (llama_model_ssm_d_conv(model) != h.ssm_conv_kernel ||
        llama_model_ssm_d_inner(model) != h.ssm_inner_size ||
        llama_model_ssm_d_state(model) != h.ssm_state_size ||
        llama_model_ssm_dt_rank(model) != h.ssm_n_heads ||
        llama_model_ssm_n_group(model) != h.ssm_n_groups) {
        err = "CHSP SSM hyperparameters mismatch loaded model";
        return false;
    }
    for (uint16_t il : out_attn_layers) {
        if (llama_model_is_swa_layer(model, il)) {
            err = "CHSP attention layer " + std::to_string(il) + " cannot be SWA";
            return false;
        }
        if (llama_model_n_head_kv_layer(model, il) != h.n_kv_heads ||
            llama_model_n_embd_head_k_layer(model, il) != h.head_dim) {
            err = "CHSP attention KV geometry mismatches loaded model at layer " + std::to_string(il);
            return false;
        }
        if (llama_model_n_rot_layer(model, il) != h.rope_dim) {
            err = "CHSP rope_dim mismatches loaded model at layer " + std::to_string(il);
            return false;
        }
    }
    return true;
}

bool validate_mhsp_for_model(
        const struct llama_model * model,
        llama_memory_t mem,
        const mongrelkv_mhsp_parsed & parsed,
        int32_t & out_ple_layer,
        std::string & err) {
    out_ple_layer = -1;
    if (!model) {
        err = "model not loaded";
        return false;
    }
    if (mem && !llama_memory_supports_hybrid_state(mem)) {
        err = "loaded memory backend does not accept MHSP (Qwen4) hybrid state";
        return false;
    }
    const auto & h = parsed.header;
    if (h.has_mtp != 0u) {
        err = "MHSP pages with has_mtp != 0 are rejected fail-closed";
        return false;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    if (n_layer <= 0 || h.n_layers != static_cast<uint32_t>(n_layer)) {
        err = "MHSP n_layers mismatches loaded model";
        return false;
    }
    if (static_cast<uint32_t>(llama_model_n_embd(model)) != h.hidden) {
        err = "MHSP hidden size mismatches loaded model";
        return false;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (vocab && static_cast<uint32_t>(llama_vocab_n_tokens(vocab)) != h.vocab) {
        err = "MHSP vocab size mismatches loaded model";
        return false;
    }

    std::vector<uint16_t> model_attn, model_recr;
    mongrelkv_get_model_layers(model, model_attn, model_recr);
    if (model_attn.empty() || model_recr.empty()) {
        err = "loaded model is not a hybrid QSA+GDN model for MHSP";
        return false;
    }
    if (h.n_qsa != model_attn.size() || h.n_gdn != model_recr.size()) {
        err = "MHSP n_qsa/n_gdn counts mismatch loaded model";
        return false;
    }

    const uint32_t model_r      = llama_model_n_embd_r(model);
    const uint32_t model_s      = llama_model_n_embd_s(model);
    const uint32_t model_idx_hd = llama_model_indexer_head_size(model);
    const uint32_t model_kpool  = llama_model_indexer_kpool(model);
    const bool     has_idx      = mem ? llama_memory_has_idx_cache(mem) : (model_idx_hd > 0u);
    const bool     has_ple      = llama_model_has_ple(model);

    if (llama_model_ssm_d_conv(model) != h.gdn_dconv ||
        llama_model_ssm_d_state(model) != h.gdn_dk ||
        llama_model_ssm_dt_rank(model) != h.gdn_nv ||
        llama_model_ssm_n_group(model) != h.gdn_nk) {
        err = "MHSP GDN hyperparameters mismatch loaded model";
        return false;
    }
    if (h.gdn_nk == 0u || h.gdn_nv == 0u || (h.gdn_nv % h.gdn_nk) != 0u) {
        err = "MHSP GDN head counts invalid for V-head permutation";
        return false;
    }
    if (static_cast<uint64_t>(h.gdn_nv) * static_cast<uint64_t>(h.gdn_dv) != static_cast<uint64_t>(llama_model_ssm_d_inner(model))) {
        err = "MHSP gdn_nv * gdn_dv mismatches loaded model ssm_d_inner";
        return false;
    }
    if (has_idx && (model_idx_hd != h.idx_hd || model_kpool != h.idx_kpool)) {
        err = "MHSP QSA indexer geometry mismatches loaded model";
        return false;
    }
    if (has_ple) {
        if (llama_model_hc_mult(model) != h.hc ||
            llama_model_ple_ngram_size(model) != h.ple_ngram ||
            llama_model_ple_conv_kernel(model) != h.ple_conv_k ||
            llama_model_ple_conv_state_size(model) != parsed.ple_conv_elems) {
            err = "MHSP PLE geometry mismatches loaded model";
            return false;
        }
        for (int32_t il = 0; il < n_layer; ++il) {
            if (llama_model_is_ple_layer(model, il)) {
                if (out_ple_layer >= 0) {
                    err = "loaded model declares multiple PLE layers";
                    return false;
                }
                out_ple_layer = il;
            }
        }
        if (out_ple_layer < 0 || !llama_model_is_recurrent_layer(model, out_ple_layer) ||
            static_cast<uint32_t>(out_ple_layer) != h.ple_index) {
            err = "MHSP ple_index mismatches loaded model PLE layer";
            return false;
        }
    }

    uint32_t seen_qsa = 0, seen_gdn = 0;
    for (const auto & lv : parsed.layers) {
        const int32_t il = static_cast<int32_t>(lv.row.layer_id);
        if (lv.row.layer_type == MONGRELKV_MHSP_LAYER_QSA) {
            if (!llama_model_has_kv_layer(model, il) || llama_model_is_swa_layer(model, il)) {
                err = "MHSP QSA layer " + std::to_string(il) + " is not a full attention layer in loaded model";
                return false;
            }
            if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_KV) == 0u) {
                err = "MHSP QSA layer " + std::to_string(il) + " missing KV payload";
                return false;
            }
            if (has_idx) {
                if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) == 0u) {
                    err = "MHSP QSA layer " + std::to_string(il) + " missing required indexer payload";
                    return false;
                }
                if (lv.row.pool_stride != model_kpool) {
                    err = "MHSP QSA layer " + std::to_string(il) + " pool_stride mismatches model indexer_kpool";
                    return false;
                }
            }
            if (llama_model_n_head_kv_layer(model, il) != h.n_kv_heads ||
                llama_model_n_embd_head_k_layer(model, il) != h.head_dim) {
                err = "MHSP QSA layer " + std::to_string(il) + " KV geometry mismatches loaded model";
                return false;
            }
            ++seen_qsa;
        } else if (lv.row.layer_type == MONGRELKV_MHSP_LAYER_GDN) {
            if (!llama_model_is_recurrent_layer(model, il)) {
                err = "MHSP GDN layer " + std::to_string(il) + " is not a recurrent layer in loaded model";
                return false;
            }
            if ((lv.row.presence & (MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN)) !=
                (MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN)) {
                err = "MHSP GDN layer " + std::to_string(il) + " missing conv or state payload";
                return false;
            }
            if (lv.gdn_conv_elems != model_r || lv.gdn_state_elems != model_s) {
                err = "MHSP GDN layer " + std::to_string(il) + " recurrent state dims mismatch loaded model";
                return false;
            }
            ++seen_gdn;
        } else {
            err = "MHSP unsupported layer_type in model validation";
            return false;
        }
    }
    if (seen_qsa != model_attn.size() || seen_gdn != model_recr.size()) {
        err = "MHSP layer coverage incomplete for loaded model";
        return false;
    }
    return true;
}

} // namespace

const char * mongrelkv_format_name(mongrelkv_page_format fmt) {
    switch (fmt) {
        case MONGRELKV_FORMAT_MKKV: return "mkkv";
        case MONGRELKV_FORMAT_CHSP: return "chsp";
        case MONGRELKV_FORMAT_MHSP: return "mhsp";
        default:                    return "unknown";
    }
}

bool mongrelkv_detect_format(const uint8_t * data, size_t len, mongrelkv_page_format & out) {
    if (!data || len < 4u) {
        return false;
    }
    if (std::memcmp(data, MONGRELKV_MAGIC, 4) == 0) {
        out = MONGRELKV_FORMAT_MKKV;
        return true;
    }
    if (std::memcmp(data, MONGRELKV_CHSP_MAGIC, 4) == 0) {
        out = MONGRELKV_FORMAT_CHSP;
        return true;
    }
    if (std::memcmp(data, MONGRELKV_MHSP_MAGIC, 4) == 0) {
        out = MONGRELKV_FORMAT_MHSP;
        return true;
    }
    return false;
}

bool mongrelkv_is_global_layer(uint16_t layer_id) {
    return layer_id == 5 || layer_id == 11 || layer_id == 17 ||
           layer_id == 23 || layer_id == 29 || layer_id == 35 || layer_id == 41;
}

bool mongrelkv_is_global_layer(const struct llama_model * model, int32_t layer_id) {
    if (!model || layer_id < 0 || layer_id >= llama_model_n_layer(model)) {
        return false;
    }
    return llama_model_has_kv_layer(model, layer_id) && !llama_model_is_swa_layer(model, layer_id);
}

void mongrelkv_get_model_layers(
        const struct llama_model * model,
        std::vector<uint16_t> & out_attn_layers,
        std::vector<uint16_t> & out_recr_layers) {
    out_attn_layers.clear();
    out_recr_layers.clear();
    if (!model) {
        return;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    for (int32_t il = 0; il < n_layer; ++il) {
        if (llama_model_has_kv_layer(model, il)) {
            out_attn_layers.push_back(static_cast<uint16_t>(il));
        }
        if (llama_model_is_recurrent_layer(model, il)) {
            out_recr_layers.push_back(static_cast<uint16_t>(il));
        }
    }
}

std::string mongrelkv_model_format_name(const struct llama_model * model, llama_memory_t mem) {
    if (!model) {
        return "";
    }
    std::vector<uint16_t> attn_layers, recr_layers;
    mongrelkv_get_model_layers(model, attn_layers, recr_layers);
    if (recr_layers.empty()) {
        return "mkkv";
    }
    const bool is_qwen4_like =
            llama_model_has_ple(model) ||
            llama_model_indexer_head_size(model) > 0u ||
            (mem && llama_memory_has_idx_cache(mem));
    return is_qwen4_like ? "mhsp" : "chsp";
}

bool mongrelkv_scope_has_local(uint8_t scope_id) {
    if (scope_id == MONGRELKV_SCOPE_GENERIC_GLOBAL || scope_id == MONGRELKV_SCOPE_GENERIC_MLA) {
        return false;
    }
    const uint16_t * ids = nullptr;
    size_t n = 0;
    if (!scope_layers(scope_id, ids, n)) {
        return true;
    }
    for (size_t i = 0; i < n; ++i) {
        if (!mongrelkv_is_global_layer(ids[i])) {
            return true;
        }
    }
    return false;
}

bool mongrelkv_validate_handle(const std::string & handle) {
    return validate_bounded_id(handle, MONGRELKV_MAX_HANDLE_LEN);
}

bool mongrelkv_validate_tenant(const std::string & tenant) {
    return validate_bounded_id(tenant, MONGRELKV_MAX_TENANT_LEN);
}

float mongrelkv_bf16_to_f32(uint16_t bits) {
    const uint32_t u = static_cast<uint32_t>(bits) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t mongrelkv_f32_to_bf16_bits(float val) {
    uint32_t u = 0;
    std::memcpy(&u, &val, sizeof(u));
    if ((u & 0x7F800000u) == 0x7F800000u) {
        if ((u & 0x007FFFFFu) != 0) {
            return static_cast<uint16_t>((u >> 16) | 0x0040u);
        }
        return static_cast<uint16_t>(u >> 16);
    }
    const uint32_t rounding_bias = 0x00007FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

float mongrelkv_f16_to_f32(uint16_t bits) {
    const uint32_t sign = static_cast<uint32_t>(bits & 0x8000u) << 16;
    uint32_t exp  = (bits >> 10) & 0x1Fu;
    uint32_t mant = bits & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0) {
        if (mant == 0) {
            u = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x03FFu;
            u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

uint16_t mongrelkv_f32_to_f16_bits(float val) {
    uint32_t u = 0;
    std::memcpy(&u, &val, sizeof(u));
    const uint16_t sign = static_cast<uint16_t>((u >> 16) & 0x8000u);
    int32_t  exp  = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;

    if (((u >> 23) & 0xFFu) == 0xFFu) {
        if (mant != 0) {
            return static_cast<uint16_t>(sign | 0x7E00u);
        }
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant |= 0x00800000u;
        const uint32_t shift     = static_cast<uint32_t>(14 - exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t sticky    = mant & (round_bit - 1u);
        uint32_t half_m = mant >> shift;
        if ((mant & round_bit) && (sticky || (half_m & 1u))) {
            ++half_m;
        }
        return static_cast<uint16_t>(sign | static_cast<uint16_t>(half_m));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t round_bit = 0x00001000u;
    const uint32_t sticky    = mant & 0x00000FFFu;
    uint32_t half_m = mant >> 13;
    if ((mant & round_bit) && (sticky || (half_m & 1u))) {
        ++half_m;
        if (half_m == 0x0400u) {
            half_m = 0;
            ++exp;
            if (exp >= 31) {
                return static_cast<uint16_t>(sign | 0x7C00u);
            }
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint16_t>(exp) << 10) | static_cast<uint16_t>(half_m));
}

bool mongrelkv_quantize_group32_inplace(
        float * data,
        size_t total_elems,
        uint32_t head_dim,
        int bits,
        std::string & err) {
    if (!data && total_elems > 0) {
        err = "null pointer in mongrelkv_quantize_group32_inplace";
        return false;
    }
    if ((bits != 4 && bits != 8) || head_dim == 0 || (head_dim % 32u) != 0 || (total_elems % 32u) != 0) {
        err = "unaligned KV or unsupported precision for group32 quantization";
        return false;
    }
    const long qmax = (1L << (bits - 1)) - 1L;
    const size_t n_groups = total_elems / 32u;
    for (size_t g = 0; g < n_groups; ++g) {
        float * grp = data + g * 32u;
        float amax = 0.0f;
        for (size_t j = 0; j < 32u; ++j) {
            if (!std::isfinite(grp[j])) {
                err = "non-finite value in group32 quantization";
                return false;
            }
            amax = std::max(amax, std::fabs(grp[j]));
        }
        const float scale = std::max(amax, 1e-8f) / static_cast<float>(qmax);
        const float qmax_f = static_cast<float>(qmax);
        for (size_t j = 0; j < 32u; ++j) {
            const float scaled = std::clamp(grp[j] / scale, -qmax_f, qmax_f);
            const long q = std::clamp<long>(round_ties_to_even_f32(scaled), -qmax, qmax);
            grp[j] = static_cast<float>(q) * scale;
        }
    }
    return true;
}

bool mongrelkv_encode_hybrid_kv_fused(
        const float * src,
        size_t n_elems,
        uint32_t head_dim,
        mongrelkv_hybrid_kv_type kv_type,
        uint8_t sim_bits,
        uint8_t * dst,
        const char * what,
        std::string & err,
        bool force_scalar) {
    if (!what) {
        what = "hybrid KV";
    }
    if ((!src || !dst) && n_elems > 0u) {
        err = std::string(what) + " null buffer pointer";
        return false;
    }
    if (sim_bits != 0u) {
        if ((sim_bits != 4u && sim_bits != 8u) ||
            head_dim == 0u || (head_dim % 32u) != 0u || (n_elems % 32u) != 0u) {
            err = "unaligned KV or unsupported precision for group32 quantization";
            return false;
        }
    }
    if (kv_type == MONGRELKV_HYBRID_KV_F16) {
        if (sim_bits == 0u) {
            for (size_t i = 0; i < n_elems; ++i) {
                if (!std::isfinite(src[i])) {
                    err = std::string(what) + " contains non-finite FP32 value";
                    return false;
                }
                const uint16_t bits = mongrelkv_f32_to_f16_bits(src[i]);
                if ((bits & 0x7C00u) == 0x7C00u) {
                    err = std::string(what) + " FP16 KV overflowed to Inf/NaN";
                    return false;
                }
                dst[i * 2u + 0u] = static_cast<uint8_t>(bits & 0xFFu);
                dst[i * 2u + 1u] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
            }
            return true;
        }
        const long  qmax     = (1L << (sim_bits - 1u)) - 1L;
        const float qmax_f   = static_cast<float>(qmax);
        const size_t n_groups = n_elems / 32u;
        for (size_t g = 0; g < n_groups; ++g) {
            const float * grp = src + g * 32u;
            uint8_t * out_grp = dst + g * 64u;
            float amax = 0.0f;
            for (size_t j = 0; j < 32u; ++j) {
                const float v = grp[j];
                if (!std::isfinite(v)) {
                    err = std::string(what) + " contains non-finite FP32 value";
                    return false;
                }
                amax = std::max(amax, std::fabs(v));
            }
            if (amax == 0.0f) {
                std::memset(out_grp, 0, 64u);
                continue;
            }
            const float scale = std::max(amax, 1e-8f) / qmax_f;
            for (size_t j = 0; j < 32u; ++j) {
                const float scaled = std::clamp(grp[j] / scale, -qmax_f, qmax_f);
                const long  q      = std::clamp<long>(round_ties_to_even_f32(scaled), -qmax, qmax);
                const float r      = static_cast<float>(q) * scale;
                if (!std::isfinite(r)) {
                    err = std::string(what) + " contains non-finite FP32 value";
                    return false;
                }
                const uint16_t bits = mongrelkv_f32_to_f16_bits(r);
                if ((bits & 0x7C00u) == 0x7C00u) {
                    err = std::string(what) + " FP16 KV overflowed to Inf/NaN";
                    return false;
                }
                out_grp[j * 2u + 0u] = static_cast<uint8_t>(bits & 0xFFu);
                out_grp[j * 2u + 1u] = static_cast<uint8_t>((bits >> 8) & 0xFFu);
            }
        }
        return true;
    }
    if (kv_type == MONGRELKV_HYBRID_KV_Q8_0) {
        if ((n_elems % 32u) != 0u) {
            err = std::string(what) + " Q8_0 element count must be divisible by 32";
            return false;
        }
        const size_t n_blocks = n_elems / 32u;
        if (n_blocks == 0u) {
            return true;
        }
#if MONGRELKV_HAVE_X86_INTRINSICS
        if (!force_scalar && has_x86_avx2_f16c()) {
            return encode_hybrid_kv_q8_0_fused_avx2(src, n_blocks, sim_bits, dst, what, err);
        }
#else
        (void) force_scalar;
#endif
        return encode_hybrid_kv_q8_0_fused_scalar(src, n_blocks, sim_bits, dst, what, err);
    }
    err = std::string(what) + " unsupported hybrid KV type";
    return false;
}

bool mongrelkv_encode_recurrent_state(
        const float * src,
        size_t n_elems,
        mongrelkv_hybrid_rec_quant quant,
        std::vector<uint8_t> & out,
        std::string & err) {
    if (!src && n_elems > 0) {
        err = "null pointer in recurrent state encode";
        return false;
    }
    for (size_t i = 0; i < n_elems; ++i) {
        if (!std::isfinite(src[i])) {
            err = "recurrent state encode input contains non-finite float";
            return false;
        }
    }
    if (quant == MONGRELKV_REC_FP32) {
        for (size_t i = 0; i < n_elems; ++i) {
            write_f32_le(out, src[i]);
        }
        return true;
    }
    if (quant == MONGRELKV_REC_BF16) {
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = mongrelkv_f32_to_bf16_bits(src[i]);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "recurrent state BF16 encode overflowed to Inf/NaN";
                return false;
            }
            write_u16_le(out, bits);
        }
        return true;
    }
    if (quant == MONGRELKV_REC_INT8_G32) {
        size_t cursor = 0;
        while (cursor < n_elems) {
            const size_t glen = std::min(MONGRELKV_HYBRID_REC_GROUP, n_elems - cursor);
            const float * grp = src + cursor;
            float amax = 0.0f;
            for (size_t j = 0; j < glen; ++j) {
                amax = std::max(amax, std::fabs(grp[j]));
            }
            uint16_t sb = 0u;
            int8_t codes[MONGRELKV_HYBRID_REC_GROUP] = {};
            if (amax > 0.0f) {
                sb = mongrelkv_f32_to_f16_bits(amax / 127.0f);
                if ((sb & 0x7C00u) == 0x7C00u) {
                    err = "recurrent state int8_g32 FP16 scale overflowed";
                    return false;
                }
                if ((sb & 0x7FFFu) == 0u) {
                    sb = 0x0001u; // clamp to min positive FP16 subnormal (2^-24)
                }
                const float sc = mongrelkv_f16_to_f32(sb);
                bool any_nz = false;
                for (size_t j = 0; j < glen; ++j) {
                    const float scaled = sc > 0.0f ? std::clamp(grp[j] / sc, -127.0f, 127.0f) : 0.0f;
                    const long qv = std::clamp<long>(round_ties_to_even_f32(scaled), -127L, 127L);
                    codes[j] = static_cast<int8_t>(qv);
                    if (qv != 0) {
                        any_nz = true;
                    }
                }
                if (!any_nz) {
                    sb = 0u;
                }
            }
            write_u16_le(out, sb);
            for (size_t j = 0; j < glen; ++j) {
                out.push_back(static_cast<uint8_t>(codes[j]));
            }
            cursor += glen;
        }
        return true;
    }
    err = "unsupported recurrent quantization kind";
    return false;
}

bool mongrelkv_decode_recurrent_state(
        const uint8_t * data,
        size_t len,
        size_t n_elems,
        mongrelkv_hybrid_rec_quant quant,
        std::vector<float> & out,
        std::string & err) {
    size_t exp_bytes = 0;
    if (!hybrid_rec_encoded_bytes(n_elems, quant, exp_bytes) || exp_bytes != len) {
        err = "recurrent state byte length mismatch";
        return false;
    }
    out.resize(n_elems);
    if (quant == MONGRELKV_REC_FP32) {
        return decode_f32_wire_slice(data, n_elems, out, "recurrent FP32 state", err);
    }
    if (quant == MONGRELKV_REC_BF16) {
        for (size_t i = 0; i < n_elems; ++i) {
            const uint16_t bits = read_u16_le(data + i * 2u);
            if ((bits & 0x7F80u) == 0x7F80u) {
                err = "recurrent state contains non-finite BF16 value";
                return false;
            }
            out[i] = mongrelkv_bf16_to_f32(bits);
        }
        return true;
    }
    if (quant == MONGRELKV_REC_INT8_G32) {
        size_t bpos = 0;
        size_t epos = 0;
        while (epos < n_elems) {
            const size_t glen = std::min(MONGRELKV_HYBRID_REC_GROUP, n_elems - epos);
            const uint16_t sb = read_u16_le(data + bpos);
            bpos += 2u;
            if ((sb & 0x8000u) != 0u) {
                err = "recurrent int8_g32 contains negative FP16 scale";
                return false;
            }
            if ((sb & 0x7C00u) == 0x7C00u) {
                err = "recurrent int8_g32 contains non-finite FP16 scale";
                return false;
            }
            const float sc = mongrelkv_f16_to_f32(sb);
            if (!std::isfinite(sc)) {
                err = "recurrent int8_g32 scale non-finite";
                return false;
            }
            for (size_t j = 0; j < glen; ++j) {
                const int8_t q = static_cast<int8_t>(data[bpos + j]);
                if (q == -128) {
                    err = "recurrent int8_g32 contains non-canonical -128 code";
                    return false;
                }
                if (sb == 0u && q != 0) {
                    err = "recurrent int8_g32 has zero scale with non-zero code";
                    return false;
                }
                const float v = static_cast<float>(q) * sc;
                if (!std::isfinite(v)) {
                    err = "recurrent int8_g32 decoded non-finite float";
                    return false;
                }
                out[epos + j] = v;
            }
            bpos += glen;
            epos += glen;
        }
        return true;
    }
    err = "unsupported recurrent quantization kind";
    return false;
}

bool mongrelkv_gdn_permute_v_heads(
        const float * src,
        float * dst,
        uint32_t gdn_nk,
        uint32_t gdn_nv,
        uint32_t gdn_dk,
        uint32_t gdn_dv,
        bool hf_to_gguf,
        std::string & err) {
    if (!src || !dst || gdn_nk == 0u || gdn_nv == 0u || gdn_dk == 0u || gdn_dv == 0u || (gdn_nv % gdn_nk) != 0u) {
        err = "invalid GDN head geometry for V-head permutation";
        return false;
    }
    const uint32_t ratio = gdn_nv / gdn_nk;
    const size_t head_elems = static_cast<size_t>(gdn_dv) * static_cast<size_t>(gdn_dk);
    if (ratio == 1u) {
        if (src != dst) {
            std::memcpy(dst, src, static_cast<size_t>(gdn_nv) * head_elems * sizeof(float));
        }
        return true;
    }
    if (src == dst) {
        // In-place cycle permutation needs only one head of scratch (head_elems floats).
        auto inv_idx = [&](uint32_t dst_i) -> uint32_t {
            if (hf_to_gguf) {
                const uint32_t v  = dst_i / gdn_nk;
                const uint32_t qh = dst_i % gdn_nk;
                return qh * ratio + v;
            }
            const uint32_t qh = dst_i / ratio;
            const uint32_t v  = dst_i % ratio;
            return v * gdn_nk + qh;
        };
        std::vector<uint8_t> visited(gdn_nv, 0u);
        std::vector<float>   tmp(head_elems);
        for (uint32_t start = 0; start < gdn_nv; ++start) {
            if (visited[start]) {
                continue;
            }
            const uint32_t prev0 = inv_idx(start);
            if (prev0 == start) {
                visited[start] = 1u;
                continue;
            }
            std::memcpy(tmp.data(), dst + static_cast<size_t>(start) * head_elems, head_elems * sizeof(float));
            uint32_t cur = start;
            while (true) {
                visited[cur] = 1u;
                const uint32_t src_i = inv_idx(cur);
                if (src_i == start) {
                    std::memcpy(dst + static_cast<size_t>(cur) * head_elems, tmp.data(), head_elems * sizeof(float));
                    break;
                }
                std::memcpy(dst + static_cast<size_t>(cur) * head_elems, dst + static_cast<size_t>(src_i) * head_elems, head_elems * sizeof(float));
                cur = src_i;
            }
        }
        return true;
    }
    for (uint32_t qh = 0; qh < gdn_nk; ++qh) {
        for (uint32_t v = 0; v < ratio; ++v) {
            const size_t hf_idx   = static_cast<size_t>(qh) * ratio + v;
            const size_t gguf_idx = static_cast<size_t>(v) * gdn_nk + qh;
            const size_t src_idx  = hf_to_gguf ? hf_idx : gguf_idx;
            const size_t dst_idx  = hf_to_gguf ? gguf_idx : hf_idx;
            std::memcpy(dst + dst_idx * head_elems, src + src_idx * head_elems, head_elems * sizeof(float));
        }
    }
    return true;
}

bool mongrelkv_gdn_permute_conv_v_channels(
        const float * src,
        float * dst,
        uint32_t gdn_dconv,
        uint32_t gdn_nk,
        uint32_t gdn_nv,
        uint32_t gdn_dk,
        uint32_t gdn_dv,
        bool hf_to_gguf,
        std::string & err) {
    if (!src || !dst || gdn_dconv == 0u || gdn_nk == 0u || gdn_nv == 0u ||
        gdn_dk == 0u || gdn_dv == 0u || (gdn_nv % gdn_nk) != 0u) {
        err = "invalid GDN conv geometry for V-channel permutation";
        return false;
    }
    const size_t n_taps = static_cast<size_t>(gdn_dconv - 1u);
    if (n_taps == 0u) {
        return true;
    }
    uint64_t qk_u64 = 0, v_u64 = 0;
    if (!checked_mul_u64(gdn_nk, gdn_dk, qk_u64) ||
        !checked_mul_u64(qk_u64, 2u, qk_u64) ||
        !checked_mul_u64(gdn_nv, gdn_dv, v_u64) ||
        v_u64 > std::numeric_limits<uint64_t>::max() - qk_u64) {
        err = "GDN conv channel dimension overflow";
        return false;
    }
    const size_t qk_dim   = static_cast<size_t>(qk_u64);
    const size_t v_dim    = static_cast<size_t>(v_u64);
    const size_t conv_dim = qk_dim + v_dim;
    const uint32_t ratio  = gdn_nv / gdn_nk;

    if (ratio == 1u) {
        if (src != dst) {
            std::memcpy(dst, src, n_taps * conv_dim * sizeof(float));
        }
        return true;
    }

    std::vector<float> v_scratch;
    if (src == dst) {
        v_scratch.resize(v_dim);
    }
    for (size_t tap = 0; tap < n_taps; ++tap) {
        const float * s_row = src + tap * conv_dim;
        float *       d_row = dst + tap * conv_dim;
        if (s_row != d_row) {
            std::memcpy(d_row, s_row, qk_dim * sizeof(float));
        }
        const float * s_v = s_row + qk_dim;
        if (src == dst) {
            std::memcpy(v_scratch.data(), s_v, v_dim * sizeof(float));
            s_v = v_scratch.data();
        }
        float * d_v = d_row + qk_dim;
        for (uint32_t qh = 0; qh < gdn_nk; ++qh) {
            for (uint32_t v = 0; v < ratio; ++v) {
                const size_t hf_idx   = static_cast<size_t>(qh) * ratio + v;
                const size_t gguf_idx = static_cast<size_t>(v) * gdn_nk + qh;
                const size_t src_idx  = hf_to_gguf ? hf_idx : gguf_idx;
                const size_t dst_idx  = hf_to_gguf ? gguf_idx : hf_idx;
                std::memcpy(d_v + dst_idx * gdn_dv, s_v + src_idx * gdn_dv, static_cast<size_t>(gdn_dv) * sizeof(float));
            }
        }
    }
    return true;
}

static std::string mongrelkv_format_blob_cap_hint(size_t required_bytes) {
    if (required_bytes > MONGRELKV_HARD_MAX_BLOB_BYTES) {
        return " (exceeds hard maximum " + std::to_string(MONGRELKV_HARD_MAX_BLOB_BYTES) + " bytes)";
    }
    return " (set LLAMA_MONGRELKV_MAX_BLOB_BYTES or MONGRELKV_MAX_BLOB_BYTES to at least " + std::to_string(required_bytes) + ")";
}

static std::string mongrelkv_format_decoded_cap_hint(size_t required_bytes) {
    if (required_bytes > MONGRELKV_HARD_MAX_DECODED_BYTES) {
        return " (exceeds hard maximum " + std::to_string(MONGRELKV_HARD_MAX_DECODED_BYTES) + " bytes)";
    }
    return " (set LLAMA_MONGRELKV_MAX_DECODED_BYTES or MONGRELKV_MAX_DECODED_BYTES to at least " + std::to_string(required_bytes) + ")";
}

bool mongrelkv_parse(
        const uint8_t * data,
        size_t len,
        mongrelkv_parsed & out,
        std::string & err) {
    out = {};
    const size_t max_blob    = mongrelkv_max_blob_bytes();
    const size_t max_decoded = mongrelkv_max_decoded_bytes();
    if (!data) {
        err = "MongrelKV buffer is null";
        return false;
    }
    if (len > max_blob) {
        err = "MongrelKV blob size " + std::to_string(len) + " exceeds maximum blob size limit " + std::to_string(max_blob) + mongrelkv_format_blob_cap_hint(len);
        return false;
    }
    if (len < MONGRELKV_HEADER_BYTES) {
        err = "MongrelKV blob truncated before 20-byte header";
        return false;
    }
    if (std::memcmp(data, MONGRELKV_MAGIC, 4) != 0) {
        err = "MongrelKV magic mismatch (expected 'MKKV')";
        return false;
    }

    const uint16_t version    = read_u16_le(data + 4);
    const uint8_t  scope_id   = data[6];
    const uint8_t  quant_byte = data[7];
    const uint16_t group_size = read_u16_le(data + 8);
    const uint16_t n_kv_heads = read_u16_le(data + 10);
    const uint32_t n_tokens   = read_u32_le(data + 12);
    const uint16_t n_layers   = read_u16_le(data + 16);
    const uint16_t flags      = read_u16_le(data + 18);

    if (flags != 0) {
        err = "MongrelKV unsupported non-zero flags";
        return false;
    }
    if (n_tokens == 0) {
        err = "MongrelKV n_tokens must be >= 1";
        return false;
    }
    if (n_kv_heads == 0) {
        err = "MongrelKV n_kv_heads must be >= 1";
        return false;
    }

    const bool is_mla            = (scope_id == MONGRELKV_SCOPE_GENERIC_MLA);
    const bool is_generic_global = (scope_id == MONGRELKV_SCOPE_GENERIC_GLOBAL || is_mla);
    const uint16_t * exp_ids = nullptr;
    size_t exp_n_layers = 0;
    if (is_generic_global) {
        if (n_layers == 0u || static_cast<size_t>(n_layers) > MONGRELKV_MAX_LAYERS) {
            err = "MongrelKV generic_global/mla n_layers (" + std::to_string(n_layers) + ") must be in [1, " +
                  std::to_string(MONGRELKV_MAX_LAYERS) + "]";
            return false;
        }
        exp_n_layers = static_cast<size_t>(n_layers);
    } else {
        if (!scope_layers(scope_id, exp_ids, exp_n_layers)) {
            err = "MongrelKV unknown scope_id " + std::to_string(scope_id);
            return false;
        }
        if (static_cast<size_t>(n_layers) != exp_n_layers || exp_n_layers > MONGRELKV_MAX_LAYERS) {
            err = "MongrelKV n_layers (" + std::to_string(n_layers) + ") does not match scope " + std::to_string(scope_id);
            return false;
        }
    }

    bool is_v2 = false;
    mongrelkv_quant page_quant = MONGRELKV_QUANT_BF16;
    if (version == MONGRELKV_VERSION_V1) {
        if (!quant_from_v1(quant_byte, page_quant)) {
            err = "MongrelKV v1 unknown quant_id " + std::to_string(quant_byte);
            return false;
        }
        if (group_size != quant_group_size(page_quant)) {
            err = "MongrelKV v1 group_size mismatch";
            return false;
        }
    } else if (version == MONGRELKV_VERSION_V2) {
        is_v2 = true;
        if (quant_byte != MONGRELKV_QUANT_MIXED_V2) {
            err = "MongrelKV v2 header quant_id must be 0xFF";
            return false;
        }
        if (group_size != 0) {
            err = "MongrelKV v2 header group_size must be 0";
            return false;
        }
    } else {
        err = "MongrelKV unsupported version " + std::to_string(version);
        return false;
    }

    out.layers.resize(exp_n_layers);
    size_t pos = MONGRELKV_HEADER_BYTES;
    const size_t desc_sz = is_v2 ? MONGRELKV_V2_DESC_BYTES : MONGRELKV_V1_DESC_BYTES;
    size_t expanded_fp32_bytes = 0;
    bool decoded_exceeded = false;
    bool decoded_overflow = false;
    auto format_decoded_budget_err = [&](bool full_page) -> std::string {
        if (decoded_overflow || !full_page) {
            return "MongrelKV expanded FP32 KV size exceeds decoded memory budget " + std::to_string(max_decoded) + " bytes";
        }
        return "MongrelKV expanded FP32 KV size " + std::to_string(expanded_fp32_bytes) + " exceeds decoded memory budget " + std::to_string(max_decoded) + " bytes" + mongrelkv_format_decoded_cap_hint(expanded_fp32_bytes);
    };
    uint16_t prev_layer_id = 0;

    for (size_t i = 0; i < exp_n_layers; ++i) {
        size_t desc_end = 0;
        if (add_overflow(pos, desc_sz, desc_end) || desc_end > len) {
            if (decoded_exceeded) {
                out = {};
                err = format_decoded_budget_err(false);
                return false;
            }
            err = "MongrelKV truncated layer descriptor at index " + std::to_string(i);
            return false;
        }
        const uint8_t * d = data + pos;
        const uint16_t layer_id = read_u16_le(d);
        const uint16_t head_dim = read_u16_le(d + 2);
        if (is_generic_global) {
            if (i > 0u && layer_id <= prev_layer_id) {
                err = "MongrelKV generic_global layer IDs must be strictly ascending without duplicates";
                return false;
            }
            prev_layer_id = layer_id;
        } else if (layer_id != exp_ids[i]) {
            err = "MongrelKV layer[" + std::to_string(i) + "] id mismatch";
            return false;
        }
        const bool exp_global = is_generic_global ? true : mongrelkv_is_global_layer(layer_id);
        if (head_dim == 0 || (head_dim % 2u) != 0 || head_dim > MONGRELKV_MAX_HEAD_DIM) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " invalid head_dim";
            return false;
        }

        mongrelkv_quant lq = page_quant;
        uint8_t lgs = 0;
        size_t k_len = 0, v_len = 0, ks_len = 0, vs_len = 0;

        if (!is_v2) {
            if (d[4] > 1u || (d[4] == 1u) != exp_global) {
                err = "MongrelKV v1 layer " + std::to_string(layer_id) + " invalid is_global flag";
                return false;
            }
            if (d[5] != 0u) {
                err = "MongrelKV v1 layer " + std::to_string(layer_id) + " non-zero reserved byte";
                return false;
            }
            lgs    = quant_group_size(lq);
            k_len  = read_u32_le(d + 6);
            v_len  = read_u32_le(d + 10);
            ks_len = read_u32_le(d + 14);
            vs_len = read_u32_le(d + 18);
        } else {
            if (!quant_from_v2(d[4], lq)) {
                err = "MongrelKV v2 layer " + std::to_string(layer_id) + " invalid layer_quant_id";
                return false;
            }
            lgs = d[5];
            if (lgs != quant_group_size(lq)) {
                err = "MongrelKV v2 layer " + std::to_string(layer_id) + " layer_group_size mismatch";
                return false;
            }
            if (d[6] != 0u || d[7] != 0u) {
                err = "MongrelKV v2 layer " + std::to_string(layer_id) + " non-zero reserved bytes";
                return false;
            }
            k_len  = read_u32_le(d + 8);
            v_len  = read_u32_le(d + 12);
            ks_len = read_u32_le(d + 16);
            vs_len = read_u32_le(d + 20);
        }

        size_t exp_data_len = 0, exp_scales_len = 0;
        if (!expected_layer_lengths(lq, n_tokens, n_kv_heads, head_dim, exp_data_len, exp_scales_len)) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " dimension overflow";
            return false;
        }
        const size_t exp_v_data_len   = is_mla ? 0u : exp_data_len;
        const size_t exp_v_scales_len = is_mla ? 0u : exp_scales_len;
        if (k_len != exp_data_len || v_len != exp_v_data_len || ks_len != exp_scales_len || vs_len != exp_v_scales_len) {
            err = "MongrelKV layer " + std::to_string(layer_id) + " byte length mismatch";
            return false;
        }

        // Decompression-bomb guard: total expanded FP32 KV (or K-only MLA) bytes must fit in configured decoded ceiling.
        size_t layer_fp32_bytes = 0;
        const uint64_t planes = is_mla ? 1u : 2u;
        if (!checked_byte_len({n_tokens, n_kv_heads, head_dim, planes * sizeof(float)},
                              std::numeric_limits<size_t>::max(), layer_fp32_bytes) ||
            add_overflow(expanded_fp32_bytes, layer_fp32_bytes, expanded_fp32_bytes)) {
            decoded_overflow = true;
            decoded_exceeded = true;
        } else if (expanded_fp32_bytes > max_decoded) {
            decoded_exceeded = true;
        }

        pos = desc_end;
        size_t p_end = 0;

        if (add_overflow(pos, k_len, p_end) || p_end > len) {
            if (decoded_exceeded) {
                out = {};
                err = format_decoded_budget_err(false);
                return false;
            }
            err = "MongrelKV layer " + std::to_string(layer_id) + " truncated k_data";
            return false;
        }
        const uint8_t * k_ptr = data + pos;
        pos = p_end;

        if (add_overflow(pos, v_len, p_end) || p_end > len) {
            if (decoded_exceeded) {
                out = {};
                err = format_decoded_budget_err(false);
                return false;
            }
            err = "MongrelKV layer " + std::to_string(layer_id) + " truncated v_data";
            return false;
        }
        const uint8_t * v_ptr = v_len > 0u ? (data + pos) : nullptr;
        pos = p_end;

        if (add_overflow(pos, ks_len, p_end) || p_end > len) {
            if (decoded_exceeded) {
                out = {};
                err = format_decoded_budget_err(false);
                return false;
            }
            err = "MongrelKV layer " + std::to_string(layer_id) + " truncated k_scales";
            return false;
        }
        const uint8_t * ks_ptr = ks_len > 0u ? (data + pos) : nullptr;
        pos = p_end;

        if (add_overflow(pos, vs_len, p_end) || p_end > len) {
            if (decoded_exceeded) {
                out = {};
                err = format_decoded_budget_err(false);
                return false;
            }
            err = "MongrelKV layer " + std::to_string(layer_id) + " truncated v_scales";
            return false;
        }
        const uint8_t * vs_ptr = vs_len > 0u ? (data + pos) : nullptr;
        pos = p_end;

        auto & lv = out.layers[i];
        lv.layer_id     = layer_id;
        lv.head_dim     = head_dim;
        lv.is_global    = exp_global;
        lv.quant        = lq;
        lv.group_size   = lgs;
        lv.k_data       = k_ptr;
        lv.k_len        = k_len;
        lv.v_data       = v_ptr;
        lv.v_len        = v_len;
        lv.k_scales_f16 = ks_ptr;
        lv.k_scales_len = ks_len;
        lv.v_scales_f16 = vs_ptr;
        lv.v_scales_len = vs_len;
    }

    if (decoded_exceeded) {
        out = {};
        err = format_decoded_budget_err(true);
        return false;
    }

    if (pos != len) {
        err = "MongrelKV blob has " + std::to_string(len - pos) + " trailing byte(s)";
        return false;
    }

    out.version     = version;
    out.is_mixed_v2 = is_v2;
    out.scope_id    = scope_id;
    out.page_quant  = page_quant;
    out.group_size  = group_size;
    out.n_kv_heads  = n_kv_heads;
    out.n_tokens    = n_tokens;
    out.n_layers    = n_layers;
    return true;
}

bool mongrelkv_dequant_layer(
        const mongrelkv_layer_view & lv,
        uint32_t n_tokens,
        uint16_t n_kv_heads,
        std::vector<float> & k_out,
        std::vector<float> & v_out,
        std::string & err) {
    size_t th = 0, elems = 0;
    if (mul_overflow(n_tokens, n_kv_heads, th) || mul_overflow(th, lv.head_dim, elems)) {
        err = "MongrelKV element count overflow";
        return false;
    }
    if (!dequant_tensor_to_f32(lv.k_data, lv.k_scales_f16, lv.quant, elems, lv.layer_id, k_out, err)) {
        return false;
    }
    if (lv.v_len == 0u) {
        if (lv.v_data != nullptr || lv.v_scales_len != 0u || lv.v_scales_f16 != nullptr) {
            err = "MongrelKV K-only MLA layer has inconsistent non-empty V buffers";
            return false;
        }
        v_out.clear();
        return true;
    }
    if (!dequant_tensor_to_f32(lv.v_data, lv.v_scales_f16, lv.quant, elems, lv.layer_id, v_out, err)) {
        return false;
    }
    return true;
}

bool mongrelkv_validate_numeric(
        const mongrelkv_parsed & parsed,
        std::string & err) {
    struct val_task {
        size_t layer_idx;
        bool   is_v;
        size_t elem_off;
        size_t n_elems;
    };
    const bool has_v = (parsed.scope_id != MONGRELKV_SCOPE_GENERIC_MLA);
    std::vector<val_task> tasks;
    size_t total_work = 0;

    for (size_t li = 0; li < parsed.layers.size(); ++li) {
        const auto & lv = parsed.layers[li];
        size_t th = 0, elems = 0;
        if (mul_overflow(parsed.n_tokens, parsed.n_kv_heads, th) || mul_overflow(th, lv.head_dim, elems)) {
            err = "MongrelKV element count overflow";
            return false;
        }
        const size_t elems_per_tok = static_cast<size_t>(parsed.n_kv_heads) * static_cast<size_t>(lv.head_dim);
        const size_t chunk_toks = std::max<size_t>(1u, MONGRELKV_PARALLEL_CHUNK_ELEMS / std::max<size_t>(1u, elems_per_tok));
        for (size_t t0 = 0; t0 < parsed.n_tokens; t0 += chunk_toks) {
            const size_t t1 = std::min<size_t>(parsed.n_tokens, t0 + chunk_toks);
            const size_t off = t0 * elems_per_tok;
            const size_t cnt = (t1 - t0) * elems_per_tok;
            tasks.push_back({li, false, off, cnt});
            if (has_v) {
                tasks.push_back({li, true,  off, cnt});
            }
        }
        // INT4 validation only scans FP16 scales (1/32 of elements); BF16/INT8 touch every element.
        const size_t plane_work = (lv.quant == MONGRELKV_QUANT_INT4_G32) ? (elems / 32u) : elems;
        total_work += plane_work * (has_v ? 2u : 1u);
    }

    const size_t n_threads = mongrelkv_worker_threads(tasks.size(), total_work);
    return parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & local_err) -> bool {
        const auto & tk = tasks[ti];
        const auto & lv = parsed.layers[tk.layer_idx];
        const uint8_t * data   = tk.is_v ? lv.v_data       : lv.k_data;
        const uint8_t * scales = tk.is_v ? lv.v_scales_f16 : lv.k_scales_f16;
        return validate_mkkv_range(data, scales, lv.quant, tk.elem_off, tk.n_elems, lv.layer_id, local_err);
    }, err);
}

// --------------------------------------------------------------------------- CHSP v1 / v2 (Cascade 3) parse / validate / encode
// ---------------------------------------------------------------------------

bool mongrelkv_chsp_parse(
        const uint8_t * data,
        size_t len,
        mongrelkv_chsp_parsed & out,
        std::string & err) {
    out = {};
    if (!parse_hybrid_envelope(data, len, MONGRELKV_CHSP_MAGIC, out.envelope, err)) {
        return false;
    }
    const size_t fh_len = static_cast<size_t>(out.envelope.header_bytes) - MONGRELKV_HYBRID_ENVELOPE_BYTES;
    if (fh_len < MONGRELKV_CHSP_FIXED_HEADER_BYTES) {
        err = "CHSP family header truncated";
        return false;
    }
    const uint8_t * fh = data + MONGRELKV_HYBRID_ENVELOPE_BYTES;
    auto & h = out.header;
    h.hidden          = read_u32_le(fh + 0);
    h.n_mamba         = read_u32_le(fh + 4);
    h.n_attn          = read_u32_le(fh + 8);
    h.n_heads         = read_u32_le(fh + 12);
    h.n_kv_heads      = read_u32_le(fh + 16);
    h.head_dim        = read_u32_le(fh + 20);
    h.rope_dim        = read_u32_le(fh + 24);
    h.ssm_conv_kernel = read_u32_le(fh + 28);
    h.ssm_inner_size  = read_u32_le(fh + 32);
    h.ssm_n_groups    = read_u32_le(fh + 36);
    h.ssm_state_size  = read_u32_le(fh + 40);
    h.ssm_n_heads     = read_u32_le(fh + 44);
    h.ssm_head_dim    = read_u32_le(fh + 48);
    const uint8_t kv_u8 = fh[52];
    if (kv_u8 != MONGRELKV_HYBRID_KV_F16 && kv_u8 != MONGRELKV_HYBRID_KV_Q8_0) {
        err = "CHSP unsupported kv_type " + std::to_string(kv_u8);
        return false;
    }
    h.kv_type           = static_cast<mongrelkv_hybrid_kv_type>(kv_u8);
    h.last_hidden_valid = fh[53];
    const uint16_t pc_len = read_u16_le(fh + 54);
    const uint16_t lp_len = read_u16_le(fh + 56);
    if (MONGRELKV_CHSP_FIXED_HEADER_BYTES + pc_len + lp_len != fh_len) {
        err = "CHSP family header length mismatch";
        return false;
    }
    h.position_contract.assign(reinterpret_cast<const char *>(fh + 58), pc_len);
    h.layer_pattern.assign(reinterpret_cast<const char *>(fh + 58 + pc_len), lp_len);
    if (!validate_chsp_metadata(h.position_contract, h.layer_pattern, h.n_mamba, h.n_attn, err)) {
        return false;
    }

    size_t conv_el = 0, ssm_el = 0, attn_bytes = 0, attn_f32_pair = 0;
    if (!chsp_header_geometry(h, out.envelope.n_pos, conv_el, ssm_el, attn_bytes, attn_f32_pair, err)) {
        return false;
    }

    const size_t max_blob    = mongrelkv_max_blob_bytes();
    const size_t max_decoded = mongrelkv_max_decoded_bytes();
    size_t conv_bytes = 0, ssm_bytes = 0, mamba_layer_b = 0;
    size_t total_mamba = 0, total_attn = 0, last_hidden_b = 0, exp_payload = 0;
    if (!checked_byte_len({conv_el, 4u}, max_blob, conv_bytes) ||
        !hybrid_rec_encoded_bytes(ssm_el, out.envelope.rec_quant, ssm_bytes) ||
        add_overflow(conv_bytes, ssm_bytes, mamba_layer_b) ||
        !checked_byte_len({h.n_mamba, mamba_layer_b}, max_blob, total_mamba) ||
        !checked_byte_len({h.n_attn, 2u, attn_bytes}, max_blob, total_attn) ||
        !checked_byte_len({h.hidden, 4u}, max_blob, last_hidden_b) ||
        add_overflow(total_mamba, total_attn, exp_payload) ||
        add_overflow(exp_payload, last_hidden_b, exp_payload)) {
        err = "CHSP payload byte size overflow";
        return false;
    }
    if (exp_payload != static_cast<size_t>(out.envelope.payload_bytes)) {
        err = "CHSP payload size mismatch";
        return false;
    }

    // Decompression-bomb guard: expanded FP32 working size must fit in configured decoded ceiling.
    size_t exp_mamba_layer = 0, exp_total_mamba = 0, exp_total_attn = 0, exp_total = 0;
    if (!checked_byte_len({conv_el + ssm_el, 4u}, max_decoded, exp_mamba_layer) ||
        !checked_byte_len({h.n_mamba, exp_mamba_layer}, max_decoded, exp_total_mamba) ||
        !checked_byte_len({h.n_attn, attn_f32_pair}, max_decoded, exp_total_attn) ||
        add_overflow(out.envelope.header_bytes, exp_total_mamba, exp_total) ||
        add_overflow(exp_total, exp_total_attn, exp_total) ||
        add_overflow(exp_total, last_hidden_b, exp_total) ||
        exp_total > max_decoded) {
        err = "CHSP expanded FP32 size exceeds decoded memory budget";
        return false;
    }
    out.expanded_bytes = exp_total;

    const uint8_t * payload = data + out.envelope.header_bytes;
    size_t pos = 0;
    out.mamba_layers.resize(h.n_mamba);
    for (uint32_t i = 0; i < h.n_mamba; ++i) {
        auto & ml = out.mamba_layers[i];
        ml.conv_bytes = payload + pos;
        ml.conv_len   = conv_bytes;
        ml.conv_elems = conv_el;
        pos += conv_bytes;
        ml.ssm_bytes  = payload + pos;
        ml.ssm_len    = ssm_bytes;
        ml.ssm_elems  = ssm_el;
        pos += ssm_bytes;
    }
    out.attn_layers.resize(h.n_attn);
    for (uint32_t i = 0; i < h.n_attn; ++i) {
        auto & al = out.attn_layers[i];
        al.k_bytes = payload + pos;
        pos += attn_bytes;
        al.v_bytes = payload + pos;
        pos += attn_bytes;
        al.kv_len  = attn_bytes;
    }
    out.last_hidden_bytes = payload + pos;
    out.last_hidden_elems = h.hidden;
    pos += last_hidden_b;
    if (pos != static_cast<size_t>(out.envelope.payload_bytes)) {
        err = "CHSP trailing payload bytes";
        return false;
    }
    return true;
}

bool mongrelkv_chsp_validate_numeric(const mongrelkv_chsp_parsed & parsed, std::string & err) {
    enum task_kind { TK_MAMBA, TK_ATTN_K, TK_ATTN_V, TK_LAST_HIDDEN };
    struct val_task {
        task_kind kind;
        size_t    idx;
        size_t    elem_off;
        size_t    n_elems;
    };
    std::vector<val_task> tasks;
    size_t total_work = parsed.last_hidden_elems;

    for (size_t i = 0; i < parsed.mamba_layers.size(); ++i) {
        tasks.push_back({TK_MAMBA, i, 0u, 0u});
        total_work += parsed.mamba_layers[i].conv_elems + parsed.mamba_layers[i].ssm_elems;
    }

    const size_t elems_per_tok =
            static_cast<size_t>(parsed.header.n_kv_heads) * static_cast<size_t>(parsed.header.head_dim);
    const size_t chunk_toks = std::max<size_t>(1u, MONGRELKV_PARALLEL_CHUNK_ELEMS / std::max<size_t>(1u, elems_per_tok));
    for (size_t i = 0; i < parsed.attn_layers.size(); ++i) {
        for (size_t t0 = 0; t0 < parsed.envelope.n_pos; t0 += chunk_toks) {
            const size_t t1  = std::min<size_t>(parsed.envelope.n_pos, t0 + chunk_toks);
            const size_t off = t0 * elems_per_tok;
            const size_t cnt = (t1 - t0) * elems_per_tok;
            tasks.push_back({TK_ATTN_K, i, off, cnt});
            tasks.push_back({TK_ATTN_V, i, off, cnt});
        }
        const size_t kv_el = static_cast<size_t>(parsed.envelope.n_pos) * elems_per_tok;
        total_work += (parsed.header.kv_type == MONGRELKV_HYBRID_KV_Q8_0) ? (kv_el / 16u) : (kv_el * 2u);
    }
    tasks.push_back({TK_LAST_HIDDEN, 0u, 0u, 0u});

    const size_t n_threads = mongrelkv_worker_threads(tasks.size(), total_work);
    return parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & local_err) -> bool {
        const auto & tk = tasks[ti];
        switch (tk.kind) {
            case TK_MAMBA: {
                const auto & ml = parsed.mamba_layers[tk.idx];
                return validate_f32_wire_slice(ml.conv_bytes, ml.conv_elems, "CHSP conv_state", local_err) &&
                       validate_recurrent_state_wire(ml.ssm_bytes, ml.ssm_len, ml.ssm_elems, parsed.envelope.rec_quant, local_err);
            }
            case TK_ATTN_K:
                return validate_hybrid_kv_wire_range(
                        parsed.attn_layers[tk.idx].k_bytes, tk.elem_off, tk.n_elems,
                        parsed.header.kv_type, "CHSP attn K", local_err);
            case TK_ATTN_V:
                return validate_hybrid_kv_wire_range(
                        parsed.attn_layers[tk.idx].v_bytes, tk.elem_off, tk.n_elems,
                        parsed.header.kv_type, "CHSP attn V", local_err);
            case TK_LAST_HIDDEN:
                return validate_f32_wire_slice(parsed.last_hidden_bytes, parsed.last_hidden_elems, "CHSP last_hidden", local_err);
        }
        return false;
    }, err);
}

namespace {

struct chsp_encode_views {
    const mongrelkv_hybrid_envelope * envelope        = nullptr;
    const mongrelkv_chsp_header *     header          = nullptr;
    mongrelkv_hybrid_rec_quant        rec_quant       = MONGRELKV_REC_FP32;
    std::vector<f32_span>             mamba_conv;
    std::vector<f32_span>             mamba_ssm;
    std::vector<f32_span>             attn_k;
    std::vector<f32_span>             attn_v;
    f32_span                          last_hidden;
    const std::vector<uint8_t> *      attn_k_sim_bits = nullptr;
    const std::vector<uint8_t> *      attn_v_sim_bits = nullptr;
};

static bool chsp_encode_views_impl(
        const chsp_encode_views & inp,
        encode_out_target out_target,
        std::string & err) {
    encode_out_guard guard{out_target, false};
    if (!inp.envelope || !inp.header) {
        err = "CHSP encode null envelope or header";
        return false;
    }
    const auto & env_in = *inp.envelope;
    const auto & h      = *inp.header;
    uint16_t ver = 0, flags = 0;
    if (!hybrid_rec_wire_version_flags(inp.rec_quant, ver, flags)) {
        err = "CHSP invalid recurrent quantization kind";
        return false;
    }
    if (env_in.n_pos == 0u || env_in.tmax == 0u || env_in.n_pos > env_in.tmax) {
        err = "CHSP invalid n_pos / tmax";
        return false;
    }
    if (h.position_contract.size() > std::numeric_limits<uint16_t>::max() ||
        h.layer_pattern.size() > std::numeric_limits<uint16_t>::max()) {
        err = "CHSP metadata string exceeds u16 length";
        return false;
    }
    if (!validate_chsp_metadata(h.position_contract, h.layer_pattern, h.n_mamba, h.n_attn, err)) {
        return false;
    }
    size_t conv_el = 0, ssm_el = 0, attn_bytes = 0, attn_f32_pair = 0;
    if (!chsp_header_geometry(h, env_in.n_pos, conv_el, ssm_el, attn_bytes, attn_f32_pair, err)) {
        return false;
    }
    if (inp.mamba_conv.size()  != h.n_mamba ||
        inp.mamba_ssm.size()   != h.n_mamba ||
        inp.attn_k.size()      != h.n_attn  ||
        inp.attn_v.size()      != h.n_attn  ||
        inp.last_hidden.size   != h.hidden) {
        err = "CHSP encode input vector counts mismatch header";
        return false;
    }
    const bool has_k_sim = inp.attn_k_sim_bits != nullptr && !inp.attn_k_sim_bits->empty();
    const bool has_v_sim = inp.attn_v_sim_bits != nullptr && !inp.attn_v_sim_bits->empty();
    if ((has_k_sim && inp.attn_k_sim_bits->size() != h.n_attn) ||
        (has_v_sim && inp.attn_v_sim_bits->size() != h.n_attn)) {
        err = "CHSP encode sim_bits vector counts mismatch n_attn";
        return false;
    }
    for (uint32_t i = 0; i < h.n_attn; ++i) {
        const uint8_t kb = has_k_sim ? (*inp.attn_k_sim_bits)[i] : 0u;
        const uint8_t vb = has_v_sim ? (*inp.attn_v_sim_bits)[i] : 0u;
        if ((kb != 0u && kb != 4u && kb != 8u) || (vb != 0u && vb != 4u && vb != 8u)) {
            err = "CHSP encode unsupported group32 sim_bits";
            return false;
        }
        if ((kb != 0u || vb != 0u) && (h.head_dim == 0u || (h.head_dim % 32u) != 0u)) {
            err = "CHSP encode unaligned head_dim for group32 simulation";
            return false;
        }
    }

    // Enforce configured expanded FP32 ceiling upfront before encoding payload.
    const size_t max_blob    = mongrelkv_max_blob_bytes();
    const size_t max_decoded = mongrelkv_max_decoded_bytes();
    const size_t fh_len = MONGRELKV_CHSP_FIXED_HEADER_BYTES +
                          h.position_contract.size() +
                          h.layer_pattern.size();
    size_t hdr_bytes_est = 0, last_hidden_b = 0;
    size_t exp_mamba_layer = 0, exp_total_mamba = 0, exp_total_attn = 0, exp_total = 0;
    if (add_overflow(MONGRELKV_HYBRID_ENVELOPE_BYTES, fh_len, hdr_bytes_est) ||
        !checked_byte_len({h.hidden, 4u}, max_decoded, last_hidden_b) ||
        !checked_byte_len({conv_el + ssm_el, 4u}, max_decoded, exp_mamba_layer) ||
        !checked_byte_len({h.n_mamba, exp_mamba_layer}, max_decoded, exp_total_mamba) ||
        !checked_byte_len({h.n_attn, attn_f32_pair}, max_decoded, exp_total_attn) ||
        add_overflow(hdr_bytes_est, exp_total_mamba, exp_total) ||
        add_overflow(exp_total, exp_total_attn, exp_total) ||
        add_overflow(exp_total, last_hidden_b, exp_total) ||
        exp_total > max_decoded) {
        err = "CHSP expanded FP32 size exceeds decoded memory budget";
        return false;
    }

    std::vector<uint8_t> fh;
    write_u32_le(fh, h.hidden);
    write_u32_le(fh, h.n_mamba);
    write_u32_le(fh, h.n_attn);
    write_u32_le(fh, h.n_heads);
    write_u32_le(fh, h.n_kv_heads);
    write_u32_le(fh, h.head_dim);
    write_u32_le(fh, h.rope_dim);
    write_u32_le(fh, h.ssm_conv_kernel);
    write_u32_le(fh, h.ssm_inner_size);
    write_u32_le(fh, h.ssm_n_groups);
    write_u32_le(fh, h.ssm_state_size);
    write_u32_le(fh, h.ssm_n_heads);
    write_u32_le(fh, h.ssm_head_dim);
    fh.push_back(static_cast<uint8_t>(h.kv_type));
    fh.push_back(h.last_hidden_valid);
    write_u16_le(fh, static_cast<uint16_t>(h.position_contract.size()));
    write_u16_le(fh, static_cast<uint16_t>(h.layer_pattern.size()));
    fh.insert(fh.end(), h.position_contract.begin(), h.position_contract.end());
    fh.insert(fh.end(), h.layer_pattern.begin(), h.layer_pattern.end());

    size_t conv_wire_bytes = 0, ssm_wire_bytes = 0, last_hidden_wire_bytes = 0;
    if (!checked_byte_len({conv_el, 4u}, max_blob, conv_wire_bytes) ||
        !hybrid_rec_encoded_bytes(ssm_el, inp.rec_quant, ssm_wire_bytes) ||
        !checked_byte_len({h.hidden, 4u}, max_blob, last_hidden_wire_bytes)) {
        err = "CHSP encode wire size overflow";
        return false;
    }

    size_t header_bytes = 0;
    if (add_overflow(MONGRELKV_HYBRID_ENVELOPE_BYTES, fh.size(), header_bytes) ||
        header_bytes > std::numeric_limits<uint32_t>::max()) {
        err = "CHSP encoded header size overflow";
        return false;
    }

    struct chsp_enc_task {
        enum kind_t { MAMBA_CONV, MAMBA_SSM, ATTN_K, ATTN_V } kind;
        uint32_t idx;
        size_t   elem_off;
        size_t   elem_cnt;
        size_t   out_off;
    };
    std::vector<chsp_enc_task> tasks;
    tasks.reserve(static_cast<size_t>(h.n_mamba) * 2u + static_cast<size_t>(h.n_attn) * 2u);

    size_t pay_off = 0;
    auto push_task_and_adv = [&](chsp_enc_task::kind_t kind, uint32_t idx, size_t elem_off, size_t elem_cnt, size_t bytes) -> bool {
        size_t out_off = 0;
        if (add_overflow(header_bytes, pay_off, out_off) || add_overflow(pay_off, bytes, pay_off)) {
            err = "CHSP encoded payload size overflow";
            return false;
        }
        tasks.push_back({kind, idx, elem_off, elem_cnt, out_off});
        return true;
    };

    for (uint32_t i = 0; i < h.n_mamba; ++i) {
        if (inp.mamba_conv[i].size != conv_el || inp.mamba_ssm[i].size != ssm_el) {
            err = "CHSP encode mamba layer element count mismatch";
            return false;
        }
        if (!push_task_and_adv(chsp_enc_task::MAMBA_CONV, i, 0u, conv_el, conv_wire_bytes) ||
            !push_task_and_adv(chsp_enc_task::MAMBA_SSM,  i, 0u, ssm_el,  ssm_wire_bytes)) {
            return false;
        }
    }
    const size_t attn_elems =
            static_cast<size_t>(env_in.n_pos) *
            static_cast<size_t>(h.n_kv_heads) *
            static_cast<size_t>(h.head_dim);
    for (uint32_t i = 0; i < h.n_attn; ++i) {
        if (inp.attn_k[i].size != attn_elems || inp.attn_v[i].size != attn_elems) {
            err = "CHSP encode attention KV element count mismatch";
            return false;
        }
        for (int kv_idx = 0; kv_idx < 2; ++kv_idx) {
            const auto kind = kv_idx == 0 ? chsp_enc_task::ATTN_K : chsp_enc_task::ATTN_V;
            size_t off = 0;
            size_t bytes_accum = 0;
            while (off < attn_elems) {
                const size_t cnt = std::min(MONGRELKV_PARALLEL_CHUNK_ELEMS, attn_elems - off);
                if (h.kv_type == MONGRELKV_HYBRID_KV_Q8_0 && (cnt % 32u) != 0u) {
                    err = "CHSP encode attention KV unaligned for Q8_0";
                    return false;
                }
                const size_t chunk_bytes = (h.kv_type == MONGRELKV_HYBRID_KV_Q8_0) ? ((cnt / 32u) * 34u) : (cnt * 2u);
                if (!push_task_and_adv(kind, i, off, cnt, chunk_bytes)) {
                    return false;
                }
                off         += cnt;
                bytes_accum += chunk_bytes;
            }
            if (bytes_accum != attn_bytes) {
                err = "CHSP encode attention KV byte size mismatch";
                return false;
            }
        }
    }

    size_t last_hidden_off = 0;
    if (add_overflow(header_bytes, pay_off, last_hidden_off) ||
        add_overflow(pay_off, last_hidden_wire_bytes, pay_off)) {
        err = "CHSP encoded payload size overflow";
        return false;
    }

    size_t total = 0;
    if (add_overflow(header_bytes, pay_off, total) ||
        pay_off > std::numeric_limits<uint32_t>::max() ||
        total > max_blob) {
        err = "CHSP encoded page exceeds maximum blob size limit";
        return false;
    }

    uint8_t * base = out_target.allocate(out_target.ctx, total, max_blob, err);
    if (!base) {
        return false;
    }
    std::memcpy(base + MONGRELKV_HYBRID_ENVELOPE_BYTES, fh.data(), fh.size());

    const size_t total_work =
            static_cast<size_t>(h.n_attn) * 2u * attn_elems +
            static_cast<size_t>(h.n_mamba) * ssm_el;
    const size_t n_threads = mongrelkv_worker_threads(tasks.size(), total_work);
    const bool enc_ok = parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & lerr) -> bool {
        const auto & t = tasks[ti];
        uint8_t * dst  = base + t.out_off;
        switch (t.kind) {
            case chsp_enc_task::MAMBA_CONV:
                return encode_f32_wire_slice_to_buf(
                        inp.mamba_conv[t.idx].data, inp.mamba_conv[t.idx].size, dst, "CHSP conv_state", lerr);
            case chsp_enc_task::MAMBA_SSM:
                return encode_recurrent_state_to_buf(inp.mamba_ssm[t.idx].data, ssm_el, inp.rec_quant, dst, lerr);
            case chsp_enc_task::ATTN_K: {
                const uint8_t sb = has_k_sim ? (*inp.attn_k_sim_bits)[t.idx] : 0u;
                return mongrelkv_encode_hybrid_kv_fused(
                        inp.attn_k[t.idx].data + t.elem_off, t.elem_cnt, h.head_dim, h.kv_type, sb, dst, "CHSP attn K", lerr);
            }
            case chsp_enc_task::ATTN_V: {
                const uint8_t sb = has_v_sim ? (*inp.attn_v_sim_bits)[t.idx] : 0u;
                return mongrelkv_encode_hybrid_kv_fused(
                        inp.attn_v[t.idx].data + t.elem_off, t.elem_cnt, h.head_dim, h.kv_type, sb, dst, "CHSP attn V", lerr);
            }
        }
        return false;
    }, err);
    if (!enc_ok) {
        return false;
    }

    if (!encode_f32_wire_slice_to_buf(inp.last_hidden.data, inp.last_hidden.size, base + last_hidden_off, "CHSP last_hidden", err)) {
        return false;
    }

    mongrelkv_hybrid_envelope env = env_in;
    std::memcpy(env.magic, MONGRELKV_CHSP_MAGIC, 4);
    env.version       = ver;
    env.flags         = flags;
    env.header_bytes  = static_cast<uint32_t>(header_bytes);
    env.payload_bytes = static_cast<uint32_t>(pay_off);
    env.rec_quant     = inp.rec_quant;

    std::vector<uint8_t> env_bytes;
    env_bytes.reserve(MONGRELKV_HYBRID_ENVELOPE_BYTES);
    write_hybrid_envelope(env_bytes, env);
    std::memcpy(base, env_bytes.data(), env_bytes.size());

    out_target.commit(out_target.ctx, total);
    guard.committed = true;
    return true;
}

static chsp_encode_views make_chsp_encode_views(const mongrelkv_chsp_encode_input & inp) {
    chsp_encode_views v;
    v.envelope        = &inp.envelope;
    v.header          = &inp.header;
    v.rec_quant       = inp.rec_quant;
    v.attn_k_sim_bits = &inp.attn_k_sim_bits;
    v.attn_v_sim_bits = &inp.attn_v_sim_bits;
    v.mamba_conv.reserve(inp.mamba_conv_f32.size());
    for (const auto & s : inp.mamba_conv_f32) { v.mamba_conv.push_back({s.data(), s.size()}); }
    v.mamba_ssm.reserve(inp.mamba_ssm_f32.size());
    for (const auto & s : inp.mamba_ssm_f32)  { v.mamba_ssm.push_back({s.data(), s.size()}); }
    v.attn_k.reserve(inp.attn_k_f32.size());
    for (const auto & s : inp.attn_k_f32)     { v.attn_k.push_back({s.data(), s.size()}); }
    v.attn_v.reserve(inp.attn_v_f32.size());
    for (const auto & s : inp.attn_v_f32)     { v.attn_v.push_back({s.data(), s.size()}); }
    v.last_hidden = {inp.last_hidden_f32.data(), inp.last_hidden_f32.size()};
    return v;
}

} // namespace

bool mongrelkv_chsp_encode(
        const mongrelkv_chsp_encode_input & inp,
        std::vector<uint8_t> & out_blob,
        std::string & err) {
    encode_out_target target = make_vec_encode_target(out_blob);
    encode_out_guard  guard{target, false};
    const chsp_encode_views v = make_chsp_encode_views(inp);
    const bool ok = chsp_encode_views_impl(v, target, err);
    guard.committed = ok;
    return ok;
}

// --------------------------------------------------------------------------- MHSP v1 / v2 (Qwen4) parse / validate / encode
// ---------------------------------------------------------------------------

bool mongrelkv_mhsp_parse(
        const uint8_t * data,
        size_t len,
        mongrelkv_mhsp_parsed & out,
        std::string & err) {
    out = {};
    if (!parse_hybrid_envelope(data, len, MONGRELKV_MHSP_MAGIC, out.envelope, err)) {
        return false;
    }
    const size_t fh_len = static_cast<size_t>(out.envelope.header_bytes) - MONGRELKV_HYBRID_ENVELOPE_BYTES;
    if (fh_len != MONGRELKV_MHSP_FIXED_HEADER_BYTES) {
        err = "MHSP family header must be exactly 76 bytes";
        return false;
    }
    const uint8_t * fh = data + MONGRELKV_HYBRID_ENVELOPE_BYTES;
    auto & h = out.header;
    h.hidden          = read_u32_le(fh + 0);
    h.n_layers        = read_u32_le(fh + 4);
    h.n_qsa           = read_u32_le(fh + 8);
    h.n_gdn           = read_u32_le(fh + 12);
    h.n_kv_heads      = read_u32_le(fh + 16);
    h.head_dim        = read_u32_le(fh + 20);
    h.idx_hd          = read_u32_le(fh + 24);
    h.idx_kpool       = read_u32_le(fh + 28);
    h.ple_index       = read_u32_le(fh + 32);
    h.hc              = read_u32_le(fh + 36);
    h.gdn_nk          = read_u32_le(fh + 40);
    h.gdn_nv          = read_u32_le(fh + 44);
    h.gdn_dk          = read_u32_le(fh + 48);
    h.gdn_dv          = read_u32_le(fh + 52);
    h.gdn_dconv       = read_u32_le(fh + 56);
    h.ple_conv_k      = read_u32_le(fh + 60);
    h.ple_ngram       = read_u32_le(fh + 64);
    h.vocab           = read_u32_le(fh + 68);
    const uint8_t kv_u8 = fh[72];
    if (kv_u8 != MONGRELKV_HYBRID_KV_F16 && kv_u8 != MONGRELKV_HYBRID_KV_Q8_0) {
        err = "MHSP unsupported kv_type " + std::to_string(kv_u8);
        return false;
    }
    h.kv_type         = static_cast<mongrelkv_hybrid_kv_type>(kv_u8);
    h.has_mtp         = fh[73];
    h.enable_thinking = fh[74];
    h.reserved        = fh[75];

    size_t kv_bytes = 0, kv_f32_pair = 0, ring_el = 0, conv_el = 0, state_el = 0, ple_el = 0, nextn_el = 0;
    if (!mhsp_header_geometry(h, out.envelope.n_pos, kv_bytes, kv_f32_pair, ring_el, conv_el, state_el, ple_el, nextn_el, err)) {
        return false;
    }

    const uint64_t exp_rows_u64 = static_cast<uint64_t>(h.n_layers) + static_cast<uint64_t>(h.has_mtp);
    const size_t payload_len = static_cast<size_t>(out.envelope.payload_bytes);
    if (exp_rows_u64 > payload_len / MONGRELKV_MHSP_LAYER_ROW_BYTES) {
        err = "MHSP layer row table exceeds payload size";
        return false;
    }
    const size_t exp_rows = static_cast<size_t>(exp_rows_u64);
    const uint8_t * payload = data + out.envelope.header_bytes;
    size_t pos = 0;

    out.layers.resize(exp_rows);
    uint32_t qsa_rows = 0, gdn_rows = 0, mtp_rows = 0;
    std::set<uint16_t> seen_ids;
    for (size_t i = 0; i < exp_rows; ++i) {
        auto & r = out.layers[i].row;
        r.layer_id    = read_u16_le(payload + pos + 0);
        r.layer_type  = payload[pos + 2];
        r.presence    = payload[pos + 3];
        r.pool_stride = read_u32_le(payload + pos + 4);
        r.n_pool      = read_u32_le(payload + pos + 8);
        r.reserved    = read_u32_le(payload + pos + 12);
        pos += MONGRELKV_MHSP_LAYER_ROW_BYTES;

        if (r.reserved != 0u) {
            err = "MHSP layer row reserved field must be 0";
            return false;
        }
        if ((r.presence & ~0x0Fu) != 0u) {
            err = "MHSP layer row unknown presence bits";
            return false;
        }
        if (r.pool_stride == 0u || r.n_pool != out.envelope.n_pos / r.pool_stride) {
            err = "MHSP layer row invalid pool_stride or n_pool";
            return false;
        }
        if ((r.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) != 0u) {
            if (r.pool_stride > 64u || r.pool_stride != h.idx_kpool) {
                err = "MHSP indexer layer pool_stride must be in 1..64 and equal header.idx_kpool";
                return false;
            }
        }
        if (r.layer_type == MONGRELKV_MHSP_LAYER_QSA || r.layer_type == MONGRELKV_MHSP_LAYER_GDN) {
            if (r.layer_type == MONGRELKV_MHSP_LAYER_QSA) {
                ++qsa_rows;
                if ((r.presence & ~(MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER)) != 0u) {
                    err = "MHSP QSA layer has disallowed presence bits";
                    return false;
                }
            } else {
                ++gdn_rows;
                if ((r.presence & ~(MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN)) != 0u) {
                    err = "MHSP GDN layer has disallowed presence bits";
                    return false;
                }
            }
            if (static_cast<uint32_t>(r.layer_id) >= h.n_layers) {
                err = "MHSP layer_id out of range";
                return false;
            }
            if (!seen_ids.insert(r.layer_id).second) {
                err = "MHSP duplicate layer_id in table";
                return false;
            }
        } else if (r.layer_type == MONGRELKV_MHSP_LAYER_MTP) {
            ++mtp_rows;
            if ((r.presence & ~MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
                err = "MHSP MTP layer has disallowed presence bits";
                return false;
            }
            if (static_cast<uint32_t>(r.layer_id) != h.n_layers) {
                err = "MHSP MTP layer_id must equal n_layers";
                return false;
            }
        } else {
            err = "MHSP unknown layer_type " + std::to_string(r.layer_type);
            return false;
        }
    }
    if (qsa_rows != h.n_qsa || gdn_rows != h.n_gdn || mtp_rows != static_cast<uint32_t>(h.has_mtp)) {
        err = "MHSP layer row counts mismatch header";
        return false;
    }

    const size_t max_blob    = mongrelkv_max_blob_bytes();
    const size_t max_decoded = mongrelkv_max_decoded_bytes();
    size_t conv_bytes = 0, state_wire_bytes = 0, state_f32_bytes = 0, ring_bytes = 0;
    size_t ple_bytes = 0, tok_bytes = 0, nextn_bytes = 0;
    if (!checked_byte_len({conv_el, 4u}, max_blob, conv_bytes) ||
        !hybrid_rec_encoded_bytes(state_el, out.envelope.rec_quant, state_wire_bytes) ||
        !checked_byte_len({state_el, 4u}, max_decoded, state_f32_bytes) ||
        !checked_byte_len({ring_el, 4u}, max_blob, ring_bytes) ||
        !checked_byte_len({ple_el, 4u}, max_blob, ple_bytes) ||
        !checked_byte_len({out.envelope.n_pos, 4u}, max_blob, tok_bytes) ||
        !checked_byte_len({nextn_el, 4u}, max_blob, nextn_bytes)) {
        err = "MHSP payload section size overflow";
        return false;
    }

    // Section 1: KV tensors
    size_t n_kv_rows = 0, n_gdn_state_rows = 0;
    for (auto & lv : out.layers) {
        if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
            size_t end_k = 0, end_v = 0;
            if (add_overflow(pos, kv_bytes, end_k) || add_overflow(end_k, kv_bytes, end_v) || end_v > payload_len) {
                err = "MHSP truncated KV section";
                return false;
            }
            lv.k_bytes = payload + pos;
            lv.v_bytes = payload + end_k;
            lv.kv_len  = kv_bytes;
            pos = end_v;
            ++n_kv_rows;
        }
    }
    // Section 2: Indexer (ring + pooled)
    for (auto & lv : out.layers) {
        if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) != 0u) {
            size_t pooled_el = 0, pooled_bytes = 0, end_r = 0, end_p = 0;
            if (!checked_byte_len({lv.row.n_pool, h.idx_hd}, max_blob, pooled_el) ||
                !checked_byte_len({pooled_el, 4u}, max_blob, pooled_bytes) ||
                add_overflow(pos, ring_bytes, end_r) ||
                add_overflow(end_r, pooled_bytes, end_p) ||
                end_p > payload_len) {
                err = "MHSP truncated indexer section";
                return false;
            }
            lv.idx_ring_bytes   = payload + pos;
            lv.idx_ring_elems   = ring_el;
            lv.idx_pooled_bytes = payload + end_r;
            lv.idx_pooled_elems = pooled_el;
            pos = end_p;
        }
    }
    // Section 3: GDN (conv + recurrent state)
    for (auto & lv : out.layers) {
        if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_CONV) != 0u) {
            size_t end_c = 0;
            if (add_overflow(pos, conv_bytes, end_c) || end_c > payload_len) {
                err = "MHSP truncated GDN conv section";
                return false;
            }
            lv.gdn_conv_bytes = payload + pos;
            lv.gdn_conv_elems = conv_el;
            pos = end_c;
        }
        if ((lv.row.presence & MONGRELKV_MHSP_PRESENCE_GDN) != 0u) {
            size_t end_s = 0;
            if (add_overflow(pos, state_wire_bytes, end_s) || end_s > payload_len) {
                err = "MHSP truncated GDN state section";
                return false;
            }
            lv.gdn_state_bytes = payload + pos;
            lv.gdn_state_len   = state_wire_bytes;
            lv.gdn_state_elems = state_el;
            pos = end_s;
            ++n_gdn_state_rows;
        }
    }
    // Section 4: ple_conv, tok_hist, last_h_nextn
    size_t end_ple = 0, end_tok = 0, end_nextn = 0;
    if (add_overflow(pos, ple_bytes, end_ple) ||
        add_overflow(end_ple, tok_bytes, end_tok) ||
        add_overflow(end_tok, nextn_bytes, end_nextn) ||
        end_nextn != payload_len) {
        err = "MHSP truncated or trailing tail sections";
        return false;
    }
    out.ple_conv_bytes     = payload + pos;
    out.ple_conv_elems     = ple_el;
    out.tok_hist_bytes     = payload + end_ple;
    out.tok_hist_len       = out.envelope.n_pos;
    out.last_h_nextn_bytes = payload + end_tok;
    out.last_h_nextn_elems = nextn_el;

    // Validate tok_hist range and normative prefix_token_sha256 == SHA256(le32(tok_hist))
    for (uint32_t i = 0; i < out.envelope.n_pos; ++i) {
        const int32_t tok = read_i32_le(out.tok_hist_bytes + static_cast<size_t>(i) * 4u);
        if (tok < 0 || static_cast<uint64_t>(tok) >= static_cast<uint64_t>(h.vocab)) {
            err = "MHSP tok_hist token out of vocabulary range";
            return false;
        }
    }
    const auto tok_sha = mongrelkv_sha256(out.tok_hist_bytes, tok_bytes);
    if (tok_sha != out.envelope.prefix_token_sha256) {
        err = "MHSP prefix_token_sha256 does not match SHA256(tok_hist)";
        return false;
    }

    // Decompression-bomb guard: expanded FP32 size must fit in configured decoded ceiling
    size_t exp_total = len;
    if (n_gdn_state_rows > 0u && state_f32_bytes > state_wire_bytes) {
        size_t extra = 0;
        if (mul_overflow(state_f32_bytes - state_wire_bytes, n_gdn_state_rows, extra) ||
            add_overflow(exp_total, extra, exp_total)) {
            err = "MHSP expanded GDN size overflow";
            return false;
        }
    }
    if (n_kv_rows > 0u && kv_f32_pair > 2u * kv_bytes) {
        size_t extra = 0;
        if (mul_overflow(kv_f32_pair - 2u * kv_bytes, n_kv_rows, extra) ||
            add_overflow(exp_total, extra, exp_total)) {
            err = "MHSP expanded KV size overflow";
            return false;
        }
    }
    if (exp_total > max_decoded) {
        err = "MHSP expanded FP32 size exceeds decoded memory budget";
        return false;
    }
    out.expanded_bytes = exp_total;
    return true;
}

bool mongrelkv_mhsp_validate_numeric(const mongrelkv_mhsp_parsed & parsed, std::string & err) {
    enum task_kind { TK_KV_K, TK_KV_V, TK_IDX, TK_GDN, TK_TAIL };
    struct val_task {
        task_kind kind;
        size_t    idx;
        size_t    elem_off;
        size_t    n_elems;
    };
    std::vector<val_task> tasks;
    size_t total_work = parsed.ple_conv_elems + parsed.last_h_nextn_elems;

    const size_t elems_per_tok =
            static_cast<size_t>(parsed.header.n_kv_heads) * static_cast<size_t>(parsed.header.head_dim);
    const size_t chunk_toks = std::max<size_t>(1u, MONGRELKV_PARALLEL_CHUNK_ELEMS / std::max<size_t>(1u, elems_per_tok));

    for (size_t i = 0; i < parsed.layers.size(); ++i) {
        const auto & lv = parsed.layers[i];
        if (lv.k_bytes) {
            for (size_t t0 = 0; t0 < parsed.envelope.n_pos; t0 += chunk_toks) {
                const size_t t1  = std::min<size_t>(parsed.envelope.n_pos, t0 + chunk_toks);
                const size_t off = t0 * elems_per_tok;
                const size_t cnt = (t1 - t0) * elems_per_tok;
                tasks.push_back({TK_KV_K, i, off, cnt});
                tasks.push_back({TK_KV_V, i, off, cnt});
            }
            const size_t kv_el = static_cast<size_t>(parsed.envelope.n_pos) * elems_per_tok;
            total_work += (parsed.header.kv_type == MONGRELKV_HYBRID_KV_Q8_0) ? (kv_el / 16u) : (kv_el * 2u);
        }
        if (lv.idx_ring_bytes) {
            tasks.push_back({TK_IDX, i, 0u, 0u});
            total_work += lv.idx_ring_elems + lv.idx_pooled_elems;
        }
        if (lv.gdn_conv_bytes || lv.gdn_state_bytes) {
            tasks.push_back({TK_GDN, i, 0u, 0u});
            total_work += lv.gdn_conv_elems + lv.gdn_state_elems;
        }
    }
    tasks.push_back({TK_TAIL, 0u, 0u, 0u});

    const size_t n_threads = mongrelkv_worker_threads(tasks.size(), total_work);
    return parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & local_err) -> bool {
        const auto & tk = tasks[ti];
        switch (tk.kind) {
            case TK_KV_K:
                return validate_hybrid_kv_wire_range(
                        parsed.layers[tk.idx].k_bytes, tk.elem_off, tk.n_elems,
                        parsed.header.kv_type, "MHSP QSA K", local_err);
            case TK_KV_V:
                return validate_hybrid_kv_wire_range(
                        parsed.layers[tk.idx].v_bytes, tk.elem_off, tk.n_elems,
                        parsed.header.kv_type, "MHSP QSA V", local_err);
            case TK_IDX: {
                const auto & lv = parsed.layers[tk.idx];
                return validate_f32_wire_slice(lv.idx_ring_bytes, lv.idx_ring_elems, "MHSP indexer ring", local_err) &&
                       validate_f32_wire_slice(lv.idx_pooled_bytes, lv.idx_pooled_elems, "MHSP indexer pooled", local_err);
            }
            case TK_GDN: {
                const auto & lv = parsed.layers[tk.idx];
                if (lv.gdn_conv_bytes &&
                    !validate_f32_wire_slice(lv.gdn_conv_bytes, lv.gdn_conv_elems, "MHSP GDN conv", local_err)) {
                    return false;
                }
                if (lv.gdn_state_bytes &&
                    !validate_recurrent_state_wire(
                            lv.gdn_state_bytes, lv.gdn_state_len, lv.gdn_state_elems,
                            parsed.envelope.rec_quant, local_err)) {
                    return false;
                }
                return true;
            }
            case TK_TAIL:
                return validate_f32_wire_slice(parsed.ple_conv_bytes, parsed.ple_conv_elems, "MHSP ple_conv", local_err) &&
                       validate_f32_wire_slice(parsed.last_h_nextn_bytes, parsed.last_h_nextn_elems, "MHSP last_h_nextn", local_err);
        }
        return false;
    }, err);
}

namespace {

struct mhsp_layer_encode_view {
    mongrelkv_mhsp_layer_row row;
    f32_span                 k;
    f32_span                 v;
    f32_span                 idx_ring;
    f32_span                 idx_pooled;
    f32_span                 gdn_conv;
    f32_span                 gdn_state;
    uint8_t                  k_sim_bits = 0u;
    uint8_t                  v_sim_bits = 0u;
};

struct mhsp_encode_views {
    const mongrelkv_hybrid_envelope * envelope  = nullptr;
    const mongrelkv_mhsp_header *     header    = nullptr;
    mongrelkv_hybrid_rec_quant        rec_quant = MONGRELKV_REC_INT8_G32;
    std::vector<mhsp_layer_encode_view> layers;
    f32_span                          ple_conv;
    const int32_t *                   tok_hist   = nullptr;
    size_t                            n_tok_hist = 0u;
    f32_span                          last_h_nextn;
};

static bool mhsp_encode_views_impl(
        const mhsp_encode_views & inp,
        encode_out_target out_target,
        std::string & err) {
    encode_out_guard guard{out_target, false};
    if (!inp.envelope || !inp.header) {
        err = "MHSP encode null envelope or header";
        return false;
    }
    const auto & env_in = *inp.envelope;
    const auto & h      = *inp.header;
    uint16_t ver = 0, flags = 0;
    if (!hybrid_rec_wire_version_flags(inp.rec_quant, ver, flags)) {
        err = "MHSP invalid recurrent quantization kind";
        return false;
    }
    if (env_in.n_pos == 0u || env_in.tmax == 0u || env_in.n_pos > env_in.tmax) {
        err = "MHSP invalid n_pos / tmax";
        return false;
    }
    size_t kv_bytes = 0, kv_f32_pair = 0, ring_el = 0, conv_el = 0, state_el = 0, ple_el = 0, nextn_el = 0;
    if (!mhsp_header_geometry(h, env_in.n_pos, kv_bytes, kv_f32_pair, ring_el, conv_el, state_el, ple_el, nextn_el, err)) {
        return false;
    }
    if (inp.layers.size() != static_cast<size_t>(h.n_layers) + static_cast<size_t>(h.has_mtp) ||
        inp.ple_conv.size != ple_el ||
        inp.n_tok_hist != env_in.n_pos ||
        (!inp.tok_hist && inp.n_tok_hist > 0u) ||
        inp.last_h_nextn.size != nextn_el) {
        err = "MHSP encode input sizes mismatch header";
        return false;
    }

    // Validate layer rows identically to mongrelkv_mhsp_parse so encode never emits invalid wire tables.
    uint32_t qsa_rows = 0, gdn_rows = 0, mtp_rows = 0;
    size_t n_kv_rows = 0, n_gdn_state_rows = 0;
    std::set<uint16_t> seen_ids;
    for (const auto & l : inp.layers) {
        const auto & r = l.row;
        if (r.reserved != 0u) {
            err = "MHSP encode layer row reserved field must be 0";
            return false;
        }
        if ((r.presence & ~0x0Fu) != 0u) {
            err = "MHSP encode layer row unknown presence bits";
            return false;
        }
        if (r.pool_stride == 0u || r.n_pool != env_in.n_pos / r.pool_stride) {
            err = "MHSP encode layer row invalid pool_stride or n_pool";
            return false;
        }
        if ((r.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) != 0u) {
            if (r.pool_stride > 64u || r.pool_stride != h.idx_kpool) {
                err = "MHSP encode indexer layer pool_stride must be in 1..64 and equal header.idx_kpool";
                return false;
            }
        }
        if (r.layer_type == MONGRELKV_MHSP_LAYER_QSA || r.layer_type == MONGRELKV_MHSP_LAYER_GDN) {
            if (r.layer_type == MONGRELKV_MHSP_LAYER_QSA) {
                ++qsa_rows;
                if ((r.presence & ~(MONGRELKV_MHSP_PRESENCE_KV | MONGRELKV_MHSP_PRESENCE_INDEXER)) != 0u) {
                    err = "MHSP encode QSA layer has disallowed presence bits";
                    return false;
                }
            } else {
                ++gdn_rows;
                if ((r.presence & ~(MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN)) != 0u) {
                    err = "MHSP encode GDN layer has disallowed presence bits";
                    return false;
                }
            }
            if (static_cast<uint32_t>(r.layer_id) >= h.n_layers) {
                err = "MHSP encode layer_id out of range";
                return false;
            }
            if (!seen_ids.insert(r.layer_id).second) {
                err = "MHSP encode duplicate layer_id in table";
                return false;
            }
        } else if (r.layer_type == MONGRELKV_MHSP_LAYER_MTP) {
            ++mtp_rows;
            if ((r.presence & ~MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
                err = "MHSP encode MTP layer has disallowed presence bits";
                return false;
            }
            if (static_cast<uint32_t>(r.layer_id) != h.n_layers) {
                err = "MHSP encode MTP layer_id must equal n_layers";
                return false;
            }
        } else {
            err = "MHSP encode unknown layer_type " + std::to_string(r.layer_type);
            return false;
        }
        if ((r.presence & MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
            ++n_kv_rows;
        }
        if ((r.presence & MONGRELKV_MHSP_PRESENCE_GDN) != 0u) {
            ++n_gdn_state_rows;
        }
        if (l.k_sim_bits != 0u || l.v_sim_bits != 0u) {
            if ((r.presence & MONGRELKV_MHSP_PRESENCE_KV) == 0u) {
                err = "MHSP encode sim_bits set on non-KV layer";
                return false;
            }
            if ((l.k_sim_bits != 0u && l.k_sim_bits != 4u && l.k_sim_bits != 8u) ||
                (l.v_sim_bits != 0u && l.v_sim_bits != 4u && l.v_sim_bits != 8u)) {
                err = "MHSP encode unsupported group32 sim_bits";
                return false;
            }
            if (h.head_dim == 0u || (h.head_dim % 32u) != 0u) {
                err = "MHSP encode unaligned head_dim for group32 simulation";
                return false;
            }
        }
    }
    if (qsa_rows != h.n_qsa || gdn_rows != h.n_gdn || mtp_rows != static_cast<uint32_t>(h.has_mtp)) {
        err = "MHSP encode layer row counts mismatch header";
        return false;
    }

    const size_t max_blob    = mongrelkv_max_blob_bytes();
    const size_t max_decoded = mongrelkv_max_decoded_bytes();
    size_t state_wire_bytes = 0, state_f32_bytes = 0;
    if (!hybrid_rec_encoded_bytes(state_el, inp.rec_quant, state_wire_bytes) ||
        !checked_byte_len({state_el, 4u}, max_decoded, state_f32_bytes)) {
        err = "MHSP encode GDN state size overflow";
        return false;
    }

    std::vector<uint8_t> fh;
    fh.reserve(MONGRELKV_MHSP_FIXED_HEADER_BYTES);
    write_u32_le(fh, h.hidden);
    write_u32_le(fh, h.n_layers);
    write_u32_le(fh, h.n_qsa);
    write_u32_le(fh, h.n_gdn);
    write_u32_le(fh, h.n_kv_heads);
    write_u32_le(fh, h.head_dim);
    write_u32_le(fh, h.idx_hd);
    write_u32_le(fh, h.idx_kpool);
    write_u32_le(fh, h.ple_index);
    write_u32_le(fh, h.hc);
    write_u32_le(fh, h.gdn_nk);
    write_u32_le(fh, h.gdn_nv);
    write_u32_le(fh, h.gdn_dk);
    write_u32_le(fh, h.gdn_dv);
    write_u32_le(fh, h.gdn_dconv);
    write_u32_le(fh, h.ple_conv_k);
    write_u32_le(fh, h.ple_ngram);
    write_u32_le(fh, h.vocab);
    fh.push_back(static_cast<uint8_t>(h.kv_type));
    fh.push_back(h.has_mtp);
    fh.push_back(h.enable_thinking);
    fh.push_back(h.reserved);

    const size_t kv_elems =
            static_cast<size_t>(env_in.n_pos) *
            static_cast<size_t>(h.n_kv_heads) *
            static_cast<size_t>(h.head_dim);

    struct mhsp_enc_task {
        enum kind_t { KV_K, KV_V, IDX_RING, IDX_POOL, GDN_CONV, GDN_STATE } kind;
        size_t layer_idx;
        size_t elem_off;
        size_t elem_cnt;
        size_t out_off;
    };
    std::vector<mhsp_enc_task> tasks;
    tasks.reserve(inp.layers.size() * 2u);

    const size_t header_bytes = MONGRELKV_HYBRID_ENVELOPE_BYTES + fh.size();
    size_t pay_off = inp.layers.size() * 16u;
    auto adv_pay = [&](size_t bytes) -> bool {
        if (add_overflow(pay_off, bytes, pay_off)) {
            err = "MHSP encoded payload size overflow";
            return false;
        }
        return true;
    };
    auto push_task_and_adv = [&](mhsp_enc_task::kind_t kind, size_t li, size_t elem_off, size_t elem_cnt, size_t bytes) -> bool {
        size_t out_off = 0;
        if (add_overflow(header_bytes, pay_off, out_off) || !adv_pay(bytes)) {
            err = "MHSP encoded payload size overflow";
            return false;
        }
        tasks.push_back({kind, li, elem_off, elem_cnt, out_off});
        return true;
    };

    for (size_t li = 0; li < inp.layers.size(); ++li) {
        const auto & l = inp.layers[li];
        if ((l.row.presence & MONGRELKV_MHSP_PRESENCE_KV) != 0u) {
            if (l.k.size != kv_elems || l.v.size != kv_elems) {
                err = "MHSP encode KV element count mismatch";
                return false;
            }
            for (int kv_idx = 0; kv_idx < 2; ++kv_idx) {
                const auto kind = kv_idx == 0 ? mhsp_enc_task::KV_K : mhsp_enc_task::KV_V;
                size_t off = 0;
                size_t bytes_accum = 0;
                while (off < kv_elems) {
                    const size_t cnt = std::min(MONGRELKV_PARALLEL_CHUNK_ELEMS, kv_elems - off);
                    if (h.kv_type == MONGRELKV_HYBRID_KV_Q8_0 && (cnt % 32u) != 0u) {
                        err = "MHSP encode KV unaligned for Q8_0";
                        return false;
                    }
                    const size_t chunk_bytes = (h.kv_type == MONGRELKV_HYBRID_KV_Q8_0) ? ((cnt / 32u) * 34u) : (cnt * 2u);
                    if (!push_task_and_adv(kind, li, off, cnt, chunk_bytes)) {
                        return false;
                    }
                    off         += cnt;
                    bytes_accum += chunk_bytes;
                }
                if (bytes_accum != kv_bytes) {
                    err = "MHSP encode KV byte size mismatch";
                    return false;
                }
            }
        }
    }
    for (size_t li = 0; li < inp.layers.size(); ++li) {
        const auto & l = inp.layers[li];
        if ((l.row.presence & MONGRELKV_MHSP_PRESENCE_INDEXER) != 0u) {
            const size_t pooled_el = static_cast<size_t>(l.row.n_pool) * static_cast<size_t>(h.idx_hd);
            if (l.idx_ring.size != ring_el || l.idx_pooled.size != pooled_el) {
                err = "MHSP encode indexer element count mismatch";
                return false;
            }
            size_t rb = 0, pb = 0;
            if (!checked_byte_len({ring_el, 4u}, max_blob, rb) ||
                !checked_byte_len({pooled_el, 4u}, max_blob, pb)) {
                err = "MHSP encode indexer size overflow";
                return false;
            }
            if (!push_task_and_adv(mhsp_enc_task::IDX_RING, li, 0u, ring_el, rb) ||
                !push_task_and_adv(mhsp_enc_task::IDX_POOL, li, 0u, pooled_el, pb)) {
                return false;
            }
        }
    }
    for (size_t li = 0; li < inp.layers.size(); ++li) {
        const auto & l = inp.layers[li];
        if ((l.row.presence & MONGRELKV_MHSP_PRESENCE_CONV) != 0u) {
            if (l.gdn_conv.size != conv_el) {
                err = "MHSP encode GDN conv element count mismatch";
                return false;
            }
            size_t cb = 0;
            if (!checked_byte_len({conv_el, 4u}, max_blob, cb)) {
                err = "MHSP encode GDN conv size overflow";
                return false;
            }
            if (!push_task_and_adv(mhsp_enc_task::GDN_CONV, li, 0u, conv_el, cb)) {
                return false;
            }
        }
        if ((l.row.presence & MONGRELKV_MHSP_PRESENCE_GDN) != 0u) {
            if (l.gdn_state.size != state_el) {
                err = "MHSP encode GDN state element count mismatch";
                return false;
            }
            if (!push_task_and_adv(mhsp_enc_task::GDN_STATE, li, 0u, state_el, state_wire_bytes)) {
                return false;
            }
        }
    }

    size_t ple_bytes = 0, tok_bytes = 0, nextn_bytes = 0;
    if (!checked_byte_len({ple_el, 4u}, max_blob, ple_bytes) ||
        !checked_byte_len({inp.n_tok_hist, 4u}, max_blob, tok_bytes) ||
        !checked_byte_len({nextn_el, 4u}, max_blob, nextn_bytes)) {
        err = "MHSP encode tail size overflow";
        return false;
    }
    size_t ple_off = 0, tok_off = 0, nextn_off = 0;
    if (add_overflow(header_bytes, pay_off, ple_off) || !adv_pay(ple_bytes) ||
        add_overflow(header_bytes, pay_off, tok_off) || !adv_pay(tok_bytes) ||
        add_overflow(header_bytes, pay_off, nextn_off) || !adv_pay(nextn_bytes)) {
        err = "MHSP encoded payload size overflow";
        return false;
    }

    size_t total = 0;
    if (add_overflow(header_bytes, pay_off, total) ||
        pay_off > std::numeric_limits<uint32_t>::max() ||
        total > max_blob) {
        err = "MHSP encoded page exceeds maximum blob size limit";
        return false;
    }
    size_t exp_total = total;
    if (n_gdn_state_rows > 0u && state_f32_bytes > state_wire_bytes) {
        size_t extra = 0;
        if (mul_overflow(state_f32_bytes - state_wire_bytes, n_gdn_state_rows, extra) ||
            add_overflow(exp_total, extra, exp_total)) {
            err = "MHSP expanded GDN size overflow";
            return false;
        }
    }
    if (n_kv_rows > 0u && kv_f32_pair > 2u * kv_bytes) {
        size_t extra = 0;
        if (mul_overflow(kv_f32_pair - 2u * kv_bytes, n_kv_rows, extra) ||
            add_overflow(exp_total, extra, exp_total)) {
            err = "MHSP expanded KV size overflow";
            return false;
        }
    }
    if (exp_total > max_decoded) {
        err = "MHSP expanded FP32 size exceeds decoded memory budget";
        return false;
    }

    uint8_t * base = out_target.allocate(out_target.ctx, total, max_blob, err);
    if (!base) {
        return false;
    }
    std::memcpy(base + MONGRELKV_HYBRID_ENVELOPE_BYTES, fh.data(), fh.size());

    uint8_t * row_p = base + header_bytes;
    for (const auto & l : inp.layers) {
        row_p[0]  = static_cast<uint8_t>(l.row.layer_id & 0xFFu);
        row_p[1]  = static_cast<uint8_t>((l.row.layer_id >> 8) & 0xFFu);
        row_p[2]  = l.row.layer_type;
        row_p[3]  = l.row.presence;
        row_p[4]  = static_cast<uint8_t>(l.row.pool_stride & 0xFFu);
        row_p[5]  = static_cast<uint8_t>((l.row.pool_stride >> 8) & 0xFFu);
        row_p[6]  = static_cast<uint8_t>((l.row.pool_stride >> 16) & 0xFFu);
        row_p[7]  = static_cast<uint8_t>((l.row.pool_stride >> 24) & 0xFFu);
        row_p[8]  = static_cast<uint8_t>(l.row.n_pool & 0xFFu);
        row_p[9]  = static_cast<uint8_t>((l.row.n_pool >> 8) & 0xFFu);
        row_p[10] = static_cast<uint8_t>((l.row.n_pool >> 16) & 0xFFu);
        row_p[11] = static_cast<uint8_t>((l.row.n_pool >> 24) & 0xFFu);
        row_p[12] = static_cast<uint8_t>(l.row.reserved & 0xFFu);
        row_p[13] = static_cast<uint8_t>((l.row.reserved >> 8) & 0xFFu);
        row_p[14] = static_cast<uint8_t>((l.row.reserved >> 16) & 0xFFu);
        row_p[15] = static_cast<uint8_t>((l.row.reserved >> 24) & 0xFFu);
        row_p += 16u;
    }

    const size_t total_work = n_kv_rows * 2u * kv_elems + n_gdn_state_rows * state_el;
    const size_t n_threads  = mongrelkv_worker_threads(tasks.size(), total_work);
    const bool enc_ok = parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & lerr) -> bool {
        const auto & t = tasks[ti];
        const auto & l = inp.layers[t.layer_idx];
        uint8_t * dst  = base + t.out_off;
        switch (t.kind) {
            case mhsp_enc_task::KV_K:
                return mongrelkv_encode_hybrid_kv_fused(
                        l.k.data + t.elem_off, t.elem_cnt, h.head_dim, h.kv_type, l.k_sim_bits, dst, "MHSP QSA K", lerr);
            case mhsp_enc_task::KV_V:
                return mongrelkv_encode_hybrid_kv_fused(
                        l.v.data + t.elem_off, t.elem_cnt, h.head_dim, h.kv_type, l.v_sim_bits, dst, "MHSP QSA V", lerr);
            case mhsp_enc_task::IDX_RING:
                return encode_f32_wire_slice_to_buf(l.idx_ring.data, l.idx_ring.size, dst, "MHSP indexer ring", lerr);
            case mhsp_enc_task::IDX_POOL:
                return encode_f32_wire_slice_to_buf(l.idx_pooled.data, l.idx_pooled.size, dst, "MHSP indexer pooled", lerr);
            case mhsp_enc_task::GDN_CONV:
                return encode_f32_wire_slice_to_buf(l.gdn_conv.data, l.gdn_conv.size, dst, "MHSP GDN conv", lerr);
            case mhsp_enc_task::GDN_STATE:
                return encode_recurrent_state_to_buf(l.gdn_state.data, state_el, inp.rec_quant, dst, lerr);
        }
        return false;
    }, err);
    if (!enc_ok) {
        return false;
    }

    if (!encode_f32_wire_slice_to_buf(inp.ple_conv.data, inp.ple_conv.size, base + ple_off, "MHSP ple_conv", err)) {
        return false;
    }
    uint8_t * tok_dst = base + tok_off;
    for (size_t i = 0; i < inp.n_tok_hist; ++i) {
        const int32_t tok = inp.tok_hist[i];
        if (tok < 0 || static_cast<uint64_t>(tok) >= static_cast<uint64_t>(h.vocab)) {
            err = "MHSP encode tok_hist token out of vocab range";
            return false;
        }
        const uint32_t u = static_cast<uint32_t>(tok);
        tok_dst[i * 4u + 0u] = static_cast<uint8_t>(u & 0xFFu);
        tok_dst[i * 4u + 1u] = static_cast<uint8_t>((u >> 8) & 0xFFu);
        tok_dst[i * 4u + 2u] = static_cast<uint8_t>((u >> 16) & 0xFFu);
        tok_dst[i * 4u + 3u] = static_cast<uint8_t>((u >> 24) & 0xFFu);
    }
    const auto tok_sha = mongrelkv_sha256(base + tok_off, tok_bytes);
    if (!encode_f32_wire_slice_to_buf(inp.last_h_nextn.data, inp.last_h_nextn.size, base + nextn_off, "MHSP last_h_nextn", err)) {
        return false;
    }

    mongrelkv_hybrid_envelope env = env_in;
    std::memcpy(env.magic, MONGRELKV_MHSP_MAGIC, 4);
    env.version             = ver;
    env.flags               = flags;
    env.header_bytes        = static_cast<uint32_t>(header_bytes);
    env.payload_bytes       = static_cast<uint32_t>(pay_off);
    env.prefix_token_sha256 = tok_sha;
    env.rec_quant           = inp.rec_quant;

    std::vector<uint8_t> env_bytes;
    env_bytes.reserve(MONGRELKV_HYBRID_ENVELOPE_BYTES);
    write_hybrid_envelope(env_bytes, env);
    std::memcpy(base, env_bytes.data(), env_bytes.size());

    out_target.commit(out_target.ctx, total);
    guard.committed = true;
    return true;
}

static mhsp_encode_views make_mhsp_encode_views(const mongrelkv_mhsp_encode_input & inp) {
    mhsp_encode_views v;
    v.envelope     = &inp.envelope;
    v.header       = &inp.header;
    v.rec_quant    = inp.rec_quant;
    v.ple_conv     = {inp.ple_conv_f32.data(), inp.ple_conv_f32.size()};
    v.tok_hist     = inp.tok_hist.data();
    v.n_tok_hist   = inp.tok_hist.size();
    v.last_h_nextn = {inp.last_h_nextn_f32.data(), inp.last_h_nextn_f32.size()};
    v.layers.reserve(inp.layers.size());
    for (const auto & l : inp.layers) {
        mhsp_layer_encode_view lv;
        lv.row        = l.row;
        lv.k          = {l.k_f32.data(),          l.k_f32.size()};
        lv.v          = {l.v_f32.data(),          l.v_f32.size()};
        lv.idx_ring   = {l.idx_ring_f32.data(),   l.idx_ring_f32.size()};
        lv.idx_pooled = {l.idx_pooled_f32.data(), l.idx_pooled_f32.size()};
        lv.gdn_conv   = {l.gdn_conv_f32.data(),   l.gdn_conv_f32.size()};
        lv.gdn_state  = {l.gdn_state_f32.data(),  l.gdn_state_f32.size()};
        lv.k_sim_bits = l.k_sim_bits;
        lv.v_sim_bits = l.v_sim_bits;
        v.layers.push_back(lv);
    }
    return v;
}

} // namespace

bool mongrelkv_mhsp_encode(
        const mongrelkv_mhsp_encode_input & inp,
        std::vector<uint8_t> & out_blob,
        std::string & err) {
    encode_out_target target = make_vec_encode_target(out_blob);
    encode_out_guard  guard{target, false};
    const mhsp_encode_views v = make_mhsp_encode_views(inp);
    const bool ok = mhsp_encode_views_impl(v, target, err);
    guard.committed = ok;
    return ok;
}

bool mongrelkv_rebase_rope_f32(
        float * keys,
        size_t n_vecs,
        uint32_t head_dim,
        uint32_t rope_dim,
        double rope_base,
        const float * freq_factors,
        uint32_t n_freq_factors,
        int64_t delta_pos,
        std::string & err,
        int32_t rope_type,
        double freq_scale) {
    if ((!keys && n_vecs > 0) || head_dim == 0 || (head_dim % 2u) != 0 || head_dim > MONGRELKV_MAX_HEAD_DIM) {
        err = "invalid head_dim for RoPE rebase";
        return false;
    }
    if (delta_pos < -MONGRELKV_ROPE_MAX_DELTA_POS || delta_pos > MONGRELKV_ROPE_MAX_DELTA_POS) {
        err = "delta_pos exceeds exact FP64 integer range (+/- 2^53 - 1)";
        return false;
    }
    size_t total_elems = 0;
    if (mul_overflow(n_vecs, static_cast<size_t>(head_dim), total_elems)) {
        err = "RoPE rebase element count overflow";
        return false;
    }
    if (rope_type != LLAMA_ROPE_TYPE_NEOX && rope_type != LLAMA_ROPE_TYPE_NORM) {
        err = "unsupported rope_type for RoPE rebase (only NEOX and NORM are supported)";
        return false;
    }
    if ((rope_dim % 2u) != 0 || rope_dim > head_dim) {
        err = "invalid rope_dim for RoPE rebase";
        return false;
    }
    if (!std::isfinite(rope_base) || rope_base <= 1.0) {
        err = "invalid rope_base for RoPE rebase";
        return false;
    }
    if (!std::isfinite(freq_scale) || freq_scale <= 0.0) {
        err = "invalid freq_scale for RoPE rebase";
        return false;
    }

    const uint32_t pairs = rope_dim / 2u;
    if (rope_dim > 0u) {
        if (freq_factors != nullptr) {
            if (n_freq_factors < pairs) {
                err = "freq_factors shorter than rope_dim/2";
                return false;
            }
            for (uint32_t j = 0; j < pairs; ++j) {
                const float f = freq_factors[j];
                if (!std::isfinite(f) || f <= 0.0f) {
                    err = "non-finite or non-positive RoPE freq_factor";
                    return false;
                }
            }
        }
    } else if (freq_factors != nullptr && n_freq_factors > 0u) {
        err = "freq_factors must be empty when rope_dim == 0";
        return false;
    }

    const double dp_scaled = static_cast<double>(delta_pos) * freq_scale;
    if (!std::isfinite(dp_scaled)) {
        err = "delta_pos * freq_scale overflowed to non-finite";
        return false;
    }

    // Validate finiteness across all input elements BEFORE any NoPE early return or mutation.
    for (size_t i = 0; i < total_elems; ++i) {
        if (!std::isfinite(keys[i])) {
            err = "non-finite input value in RoPE rebase keys";
            return false;
        }
    }

    if (delta_pos == 0 || rope_dim == 0 || n_vecs == 0) {
        return true;
    }

    std::vector<double> cos_t(pairs, 1.0);
    std::vector<double> sin_t(pairs, 0.0);
    std::vector<uint8_t> active(pairs, 0);

    const double denom = static_cast<double>(rope_dim);

    for (uint32_t j = 0; j < pairs; ++j) {
        double factor = 1.0;
        if (freq_factors != nullptr) {
            const float f = freq_factors[j];
            if (f >= 1e20f) {
                continue;
            }
            factor = static_cast<double>(f);
        }
        const double exponent = -(2.0 * static_cast<double>(j)) / denom;
        const double theta = (dp_scaled * std::pow(rope_base, exponent)) / factor;
        const double c = std::cos(theta);
        const double s = std::sin(theta);
        if (!std::isfinite(theta) || !std::isfinite(c) || !std::isfinite(s)) {
            err = "non-finite angle in RoPE rebase";
            return false;
        }
        cos_t[j]  = c;
        sin_t[j]  = s;
        active[j] = 1;
    }

    const double flt_max = static_cast<double>(std::numeric_limits<float>::max());

    // Phase 1: verify every rotated FP64 output fits in [-FLT_MAX, FLT_MAX] before mutating keys.
    for (size_t v = 0; v < n_vecs; ++v) {
        const float * k = keys + v * static_cast<size_t>(head_dim);
        for (uint32_t j = 0; j < pairs; ++j) {
            if (!active[j]) {
                continue;
            }
            const uint32_t i0 = (rope_type == LLAMA_ROPE_TYPE_NEOX) ? j : (j * 2u);
            const uint32_t i1 = (rope_type == LLAMA_ROPE_TYPE_NEOX) ? (j + pairs) : (i0 + 1u);
            const double x0 = static_cast<double>(k[i0]);
            const double x1 = static_cast<double>(k[i1]);
            const double y0 = x0 * cos_t[j] - x1 * sin_t[j];
            const double y1 = x0 * sin_t[j] + x1 * cos_t[j];
            if (!std::isfinite(y0) || std::fabs(y0) > flt_max ||
                !std::isfinite(y1) || std::fabs(y1) > flt_max) {
                err = "RoPE rebase rotated output overflowed FP32 range";
                return false;
            }
        }
    }

    // Phase 2: commit rotations atomically in-place.
    if (rope_type == LLAMA_ROPE_TYPE_NEOX) {
        for (size_t v = 0; v < n_vecs; ++v) {
            float * k = keys + v * static_cast<size_t>(head_dim);
            for (uint32_t j = 0; j < pairs; ++j) {
                if (!active[j]) {
                    continue;
                }
                const double x0 = static_cast<double>(k[j]);
                const double x1 = static_cast<double>(k[j + pairs]);
                const double c  = cos_t[j];
                const double s  = sin_t[j];
                k[j]         = static_cast<float>(x0 * c - x1 * s);
                k[j + pairs] = static_cast<float>(x0 * s + x1 * c);
            }
        }
    } else {
        for (size_t v = 0; v < n_vecs; ++v) {
            float * k = keys + v * static_cast<size_t>(head_dim);
            for (uint32_t j = 0; j < pairs; ++j) {
                if (!active[j]) {
                    continue;
                }
                const uint32_t i0 = j * 2u;
                const double x0 = static_cast<double>(k[i0]);
                const double x1 = static_cast<double>(k[i0 + 1u]);
                const double c  = cos_t[j];
                const double s  = sin_t[j];
                k[i0]      = static_cast<float>(x0 * c - x1 * s);
                k[i0 + 1u] = static_cast<float>(x0 * s + x1 * c);
            }
        }
    }
    return true;
}

size_t mongrelkv_parse_cache_bytes_env(const char * env, size_t default_bytes) {
    if (!env || env[0] == '\0') {
        return default_bytes;
    }
    uint64_t val = 0;
    for (const char * p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return default_bytes;
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
            return default_bytes;
        }
        val = val * 10ULL + d;
    }
    if (val == 0) {
        return default_bytes;
    }
    if (val > static_cast<uint64_t>(MONGRELKV_MAX_CACHE_BYTES)) {
        return MONGRELKV_MAX_CACHE_BYTES;
    }
    return static_cast<size_t>(val);
}

size_t mongrelkv_parse_optional_cache_bytes_env(const char * env, size_t default_bytes) {
    if (!env || env[0] == '\0') {
        return default_bytes;
    }
    uint64_t val = 0;
    for (const char * p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return default_bytes;
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
            return default_bytes;
        }
        val = val * 10ULL + d;
    }
    if (val > static_cast<uint64_t>(MONGRELKV_MAX_CACHE_BYTES)) {
        return MONGRELKV_MAX_CACHE_BYTES;
    }
    return static_cast<size_t>(val);
}

size_t mongrelkv_parse_optional_cache_entries_env(
        const char * env,
        size_t default_entries,
        size_t max_entries) {
    if (!env || env[0] == '\0') {
        return default_entries;
    }
    uint64_t val = 0;
    for (const char * p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return default_entries;
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
            return default_entries;
        }
        val = val * 10ULL + d;
    }
    if (val > static_cast<uint64_t>(max_entries)) {
        return max_entries;
    }
    return static_cast<size_t>(val);
}

namespace {

bool ascii_ieq(const char * s, const char * lit) noexcept {
    while (*s != '\0' && *lit != '\0') {
        unsigned char c = static_cast<unsigned char>(*s);
        if (c >= 'A' && c <= 'Z') {
            c = static_cast<unsigned char>(c - 'A' + 'a');
        }
        if (c != static_cast<unsigned char>(*lit)) {
            return false;
        }
        ++s;
        ++lit;
    }
    return *s == '\0' && *lit == '\0';
}

} // namespace

bool mongrelkv_parse_bool_env(const char * env, bool default_value) {
    if (!env || env[0] == '\0') {
        return default_value;
    }
    if (ascii_ieq(env, "1") || ascii_ieq(env, "true") || ascii_ieq(env, "yes") || ascii_ieq(env, "on")) {
        return true;
    }
    if (ascii_ieq(env, "0") || ascii_ieq(env, "false") || ascii_ieq(env, "no") || ascii_ieq(env, "off")) {
        return false;
    }
    return default_value;
}

namespace {

std::atomic<size_t> g_mkkv_max_blob_override{0u};
std::atomic<size_t> g_mkkv_max_decoded_override{0u};
std::atomic<int>    g_mkkv_allow_mla_int4_override{-1};

size_t parse_bounded_limit_env(const char * env, size_t default_bytes, size_t hard_max_bytes) noexcept {
    if (!env || env[0] == '\0') {
        return default_bytes;
    }
    uint64_t val = 0;
    for (const char * p = env; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return default_bytes;
        }
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ULL) {
            return default_bytes;
        }
        val = val * 10ULL + d;
    }
    if (val == 0u) {
        return default_bytes;
    }
    if (val > static_cast<uint64_t>(hard_max_bytes)) {
        return hard_max_bytes;
    }
    return static_cast<size_t>(val);
}

} // namespace

void mongrelkv_set_limits_override(size_t max_blob_bytes, size_t max_decoded_bytes) {
    const size_t clamped_blob =
            max_blob_bytes == 0u ? 0u : std::min(max_blob_bytes, MONGRELKV_HARD_MAX_BLOB_BYTES);
    const size_t clamped_dec =
            max_decoded_bytes == 0u ? 0u : std::min(max_decoded_bytes, MONGRELKV_HARD_MAX_DECODED_BYTES);
    g_mkkv_max_blob_override.store(clamped_blob, std::memory_order_release);
    g_mkkv_max_decoded_override.store(clamped_dec, std::memory_order_release);
    mongrelkv_release_io_blob_pool();
    mongrelkv_release_capture_workspace_pool();
}

void mongrelkv_set_allow_mla_int4_override(int mode) {
    const int norm = (mode < 0) ? -1 : (mode == 0 ? 0 : 1);
    g_mkkv_allow_mla_int4_override.store(norm, std::memory_order_relaxed);
}

void mongrelkv_set_worker_threads_override(size_t max_threads) {
    g_worker_threads_override.store(max_threads, std::memory_order_relaxed);
}

void mongrelkv_set_read_fail_after_bytes_override(size_t byte_limit) {
    g_read_fail_after_bytes_override.store(byte_limit, std::memory_order_relaxed);
}

size_t mongrelkv_parse_limit_env_with_fallback(
        const char * primary_env,
        const char * fallback_env,
        size_t default_bytes,
        size_t hard_max_bytes) noexcept {
    const size_t clamped_default = std::min(default_bytes, hard_max_bytes);
    if (primary_env && primary_env[0] != '\0') {
        return parse_bounded_limit_env(primary_env, clamped_default, hard_max_bytes);
    }
    return parse_bounded_limit_env(fallback_env, clamped_default, hard_max_bytes);
}

size_t mongrelkv_max_blob_bytes() {
    const size_t ov = g_mkkv_max_blob_override.load(std::memory_order_acquire);
    if (ov > 0u) {
        return ov;
    }
    const bool long_ctx = mongrelkv_parse_bool_env(std::getenv("LLAMA_MONGRELKV_LONG_CONTEXT"), false);
    const size_t base = long_ctx ? MONGRELKV_LONG_CONTEXT_MAX_BLOB_BYTES : MONGRELKV_MAX_BLOB_BYTES;
    // Consume each std::getenv() pointer before invoking std::getenv() again (ISO C lifetime rule).
    const char * primary = std::getenv("LLAMA_MONGRELKV_MAX_BLOB_BYTES");
    if (primary && primary[0] != '\0') {
        return mongrelkv_parse_limit_env_with_fallback(
                primary, nullptr, base, MONGRELKV_HARD_MAX_BLOB_BYTES);
    }
    return mongrelkv_parse_limit_env_with_fallback(
            nullptr, std::getenv("MONGRELKV_MAX_BLOB_BYTES"), base, MONGRELKV_HARD_MAX_BLOB_BYTES);
}

size_t mongrelkv_max_decoded_bytes() {
    const size_t ov = g_mkkv_max_decoded_override.load(std::memory_order_acquire);
    if (ov > 0u) {
        return ov;
    }
    const bool long_ctx = mongrelkv_parse_bool_env(std::getenv("LLAMA_MONGRELKV_LONG_CONTEXT"), false);
    const size_t base = long_ctx ? MONGRELKV_LONG_CONTEXT_MAX_DECODED_BYTES : MONGRELKV_MAX_DECODED_BYTES;
    // Consume each std::getenv() pointer before invoking std::getenv() again (ISO C lifetime rule).
    const char * primary = std::getenv("LLAMA_MONGRELKV_MAX_DECODED_BYTES");
    if (primary && primary[0] != '\0') {
        return mongrelkv_parse_limit_env_with_fallback(
                primary, nullptr, base, MONGRELKV_HARD_MAX_DECODED_BYTES);
    }
    return mongrelkv_parse_limit_env_with_fallback(
            nullptr, std::getenv("MONGRELKV_MAX_DECODED_BYTES"), base, MONGRELKV_HARD_MAX_DECODED_BYTES);
}

size_t mongrelkv_max_base64_len() {
    const size_t max_blob = mongrelkv_max_blob_bytes();
    const uint64_t groups = (static_cast<uint64_t>(max_blob) + 2ULL) / 3ULL;
    const uint64_t b64    = groups * 4ULL;
    if (b64 > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return std::numeric_limits<size_t>::max();
    }
    return static_cast<size_t>(b64);
}

size_t mongrelkv_http_payload_max_bytes() {
    constexpr size_t HARD_HTTP_CAP =
            sizeof(size_t) >= 8 ? static_cast<size_t>(4224ULL * 1024ULL * 1024ULL)
                                : static_cast<size_t>(512ULL * 1024ULL * 1024ULL);
    constexpr size_t MIN_HTTP_HEADROOM = 16u * 1024u * 1024u;
    const size_t max_blob = mongrelkv_max_blob_bytes();
    const size_t max_b64  = mongrelkv_max_base64_len();
    size_t b64_plus = max_b64;
    if (b64_plus <= HARD_HTTP_CAP - MIN_HTTP_HEADROOM) {
        b64_plus += MIN_HTTP_HEADROOM;
    } else {
        b64_plus = HARD_HTTP_CAP;
    }
    size_t raw_plus = max_blob;
    const size_t raw_headroom = 128u * 1024u * 1024u;
    if (raw_plus <= HARD_HTTP_CAP - raw_headroom) {
        raw_plus += raw_headroom;
    } else {
        raw_plus = HARD_HTTP_CAP;
    }
    const size_t def_cap = std::min(HARD_HTTP_CAP, std::max(b64_plus, raw_plus));
    return parse_bounded_limit_env(
            std::getenv("LLAMA_MONGRELKV_HTTP_MAX_PAYLOAD_BYTES"),
            def_cap,
            HARD_HTTP_CAP);
}

size_t mongrelkv_estimate_base64_decoded_upper_bound(const char * b64, size_t len) noexcept {
    if (!b64 || len == 0u) {
        return 0u;
    }
    const size_t full_groups = (len / 4u) + ((len % 4u) != 0u ? 1u : 0u);
    if (full_groups > std::numeric_limits<size_t>::max() / 3u) {
        return std::numeric_limits<size_t>::max();
    }
    size_t ub = full_groups * 3u;
    if ((len % 4u) == 0u && b64[len - 1u] == '=') {
        --ub;
        if (len >= 2u && b64[len - 2u] == '=') {
            --ub;
        }
    }
    return ub;
}

bool mongrelkv_validate_canonical_base64(
        const char * b64,
        size_t len,
        size_t max_blob_bytes,
        size_t & out_decoded_bytes,
        std::string & err) {
    out_decoded_bytes = 0u;
    if (!b64 || len == 0u) {
        err = "base64 payload is empty";
        return false;
    }
    if (max_blob_bytes == 0u) {
        err = "base64 payload exceeds maximum blob size limit";
        return false;
    }
    // Reject non-canonical trailing '=' chains in O(1) (RFC 4648 allows at most 2 trailing '=' chars).
    size_t n_eq = 0u;
    while (n_eq < len && b64[len - 1u - n_eq] == '=') {
        ++n_eq;
        if (n_eq > 2u) {
            err = "invalid base64 padding (more than 2 trailing '=' characters)";
            return false;
        }
    }
    if (n_eq > 0u && (len % 4u) != 0u) {
        err = "invalid base64 padded length (must be a multiple of 4)";
        return false;
    }
    const size_t data_chars = len - n_eq;
    if (data_chars < 2u || (data_chars % 4u) == 1u) {
        err = "invalid base64 payload length";
        return false;
    }
    const size_t full_quads = data_chars / 4u;
    const size_t rem        = data_chars % 4u; // 0, 2, or 3
    const size_t rem_bytes  = (rem == 0u) ? 0u : (rem - 1u);
    if (full_quads > (std::numeric_limits<size_t>::max() - rem_bytes) / 3u) {
        err = "base64 decoded size overflow";
        return false;
    }
    const size_t decoded_bytes = full_quads * 3u + rem_bytes;
    if (decoded_bytes == 0u || decoded_bytes > max_blob_bytes) {
        err = "base64 payload exceeds maximum blob size limit";
        return false;
    }
    out_decoded_bytes = decoded_bytes;
    return true;
}

bool mongrelkv_allow_mla_int4() {
    const int ov = g_mkkv_allow_mla_int4_override.load(std::memory_order_relaxed);
    if (ov >= 0) {
        return ov != 0;
    }
    return mongrelkv_parse_bool_env(std::getenv("LLAMA_MONGRELKV_ALLOW_MLA_INT4"), false);
}

bool mongrelkv_resolve_mkkv_extract_quants(
        bool is_mla,
        bool is_bolt_fa4,
        size_t n_layers,
        const std::string & quant_preset,
        std::vector<mongrelkv_quant> & out_quants,
        std::string & err) {
    out_quants.clear();
    if (n_layers == 0u || n_layers > MONGRELKV_MAX_LAYERS) {
        err = "MKKV extraction layer count out of range";
        return false;
    }
    out_quants.assign(n_layers, is_mla ? MONGRELKV_QUANT_INT8_G32 : MONGRELKV_QUANT_INT4_G32);
    if (is_mla) {
        if (quant_preset.empty() || quant_preset == "int8" || quant_preset == "int8_g32") {
            std::fill(out_quants.begin(), out_quants.end(), MONGRELKV_QUANT_INT8_G32);
            return true;
        }
        if (quant_preset == "bf16") {
            std::fill(out_quants.begin(), out_quants.end(), MONGRELKV_QUANT_BF16);
            return true;
        }
        if (quant_preset == "int4" || quant_preset == "int4_g32" ||
            quant_preset == "lastq8_restq4" || quant_preset == "l23q8_restq4") {
            if (!mongrelkv_allow_mla_int4()) {
                out_quants.clear();
                err = "MLA production policy rejects 4-bit/mixed-4-bit extraction preset '" + quant_preset +
                      "' (use default 'int8' or explicit 'bf16', or set LLAMA_MONGRELKV_ALLOW_MLA_INT4=1 for legacy ablation)";
                return false;
            }
            if (quant_preset == "int4" || quant_preset == "int4_g32") {
                std::fill(out_quants.begin(), out_quants.end(), MONGRELKV_QUANT_INT4_G32);
            } else {
                for (size_t i = 0; i < n_layers; ++i) {
                    out_quants[i] = (i + 1u == n_layers) ? MONGRELKV_QUANT_INT8_G32 : MONGRELKV_QUANT_INT4_G32;
                }
            }
            return true;
        }
        out_quants.clear();
        err = "unknown MLA MKKV quant preset: " + quant_preset;
        return false;
    }

    for (size_t i = 0; i < n_layers; ++i) {
        if (quant_preset == "bf16") {
            out_quants[i] = MONGRELKV_QUANT_BF16;
        } else if (quant_preset == "int8" || quant_preset == "int8_g32") {
            out_quants[i] = MONGRELKV_QUANT_INT8_G32;
        } else if (quant_preset == "int4" || quant_preset == "int4_g32") {
            out_quants[i] = MONGRELKV_QUANT_INT4_G32;
        } else if (quant_preset.empty() || quant_preset == "lastq8_restq4" ||
                   (is_bolt_fa4 && quant_preset == "l23q8_restq4")) {
            out_quants[i] = (i + 1u == n_layers) ? MONGRELKV_QUANT_INT8_G32 : MONGRELKV_QUANT_INT4_G32;
        } else {
            out_quants.clear();
            err = "unknown MKKV quant preset: " + quant_preset;
            return false;
        }
    }
    return true;
}

bool mongrelkv_compute_rope_delta_pos(
        int32_t pos_offset,
        int32_t captured_token_origin,
        int64_t & out_delta_pos,
        std::string & err) {
    out_delta_pos = 0;
    if (pos_offset < 0) {
        err = "mongrel_kv_pos_offset must be >= 0";
        return false;
    }
    if (captured_token_origin < 0) {
        err = "captured_token_origin must be >= 0";
        return false;
    }
    const int64_t delta = static_cast<int64_t>(pos_offset) - static_cast<int64_t>(captured_token_origin);
    if (delta < 0) {
        err = "mongrel_kv_pos_offset (" + std::to_string(pos_offset) +
              ") must be >= captured_token_origin (" + std::to_string(captured_token_origin) + ")";
        return false;
    }
    if (delta > MONGRELKV_ROPE_MAX_DELTA_POS) {
        err = "RoPE delta_pos exceeds exact FP64 bound";
        return false;
    }
    out_delta_pos = delta;
    return true;
}

bool mongrelkv_inline_budget::try_acquire_resizable(
        size_t bytes,
        std::shared_ptr<lease_handle> & out_lease) {
    out_lease.reset();
    if (bytes == 0u) {
        return true;
    }
    if (bytes > max_bytes_) {
        return false;
    }
    // Allocate handle before CAS so a bad_alloc never leaks cur_bytes_.
    auto handle = std::make_shared<lease_handle>(cur_bytes_, 0u);
    size_t cur = cur_bytes_->load(std::memory_order_relaxed);
    while (true) {
        if (cur > max_bytes_ - bytes) {
            return false;
        }
        if (cur_bytes_->compare_exchange_weak(cur, cur + bytes, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            break;
        }
    }
    handle->bytes.store(bytes, std::memory_order_release);
    out_lease = std::move(handle);
    return true;
}

bool mongrelkv_inline_budget::try_acquire(size_t bytes, std::shared_ptr<void> & out_lease) {
    out_lease.reset();
    std::shared_ptr<lease_handle> handle;
    if (!try_acquire_resizable(bytes, handle)) {
        return false;
    }
    out_lease = std::move(handle);
    return true;
}

size_t mongrelkv_decoded_bytes(const mongrelkv_parsed & parsed) {
    const size_t planes = (parsed.scope_id == MONGRELKV_SCOPE_GENERIC_MLA) ? 1u : 2u;
    size_t total = 0;
    for (const auto & lv : parsed.layers) {
        size_t th = 0, elems = 0, layer_bytes = 0;
        if (mul_overflow(parsed.n_tokens, parsed.n_kv_heads, th) ||
            mul_overflow(th, lv.head_dim, elems) ||
            mul_overflow(elems, planes * sizeof(float), layer_bytes) ||
            total > std::numeric_limits<size_t>::max() - layer_bytes) {
            return std::numeric_limits<size_t>::max();
        }
        total += layer_bytes;
    }
    return total;
}

namespace {

static bool encode_v2_impl(
        uint8_t scope_id,
        uint16_t n_kv_heads,
        uint32_t n_tokens,
        const std::vector<mongrelkv_layer_encode_input> & layers,
        encode_out_target out_target,
        std::string & err) {
    encode_out_guard guard{out_target, false};

    const size_t max_blob        = mongrelkv_max_blob_bytes();
    const size_t max_decoded     = mongrelkv_max_decoded_bytes();
    const bool is_mla            = (scope_id == MONGRELKV_SCOPE_GENERIC_MLA);
    const bool is_generic_global = (scope_id == MONGRELKV_SCOPE_GENERIC_GLOBAL || is_mla);
    const size_t planes          = is_mla ? 1u : 2u;
    const uint16_t * exp_ids = nullptr;
    size_t exp_n_layers = 0;
    if (is_generic_global) {
        if (layers.empty() || layers.size() > MONGRELKV_MAX_LAYERS) {
            err = "MongrelKV v2 generic_global/mla layer count must be in [1, " +
                  std::to_string(MONGRELKV_MAX_LAYERS) + "]";
            return false;
        }
        exp_n_layers = layers.size();
    } else {
        if (!scope_layers(scope_id, exp_ids, exp_n_layers)) {
            err = "unknown scope_id for MongrelKV v2 encode";
            return false;
        }
        if (layers.size() != exp_n_layers) {
            err = "invalid geometry or layer count for MongrelKV v2 encode";
            return false;
        }
    }
    if (n_kv_heads == 0 || n_tokens == 0) {
        err = "invalid geometry or layer count for MongrelKV v2 encode";
        return false;
    }

    struct v2_layer_layout {
        size_t elems        = 0;
        size_t k_data_len   = 0;
        size_t v_data_len   = 0;
        size_t k_scales_len = 0;
        size_t v_scales_len = 0;
        size_t desc_off     = 0;
        size_t k_data_off   = 0;
        size_t v_data_off   = 0;
        size_t k_scales_off = 0;
        size_t v_scales_off = 0;
    };

    size_t total_wire_bytes = MONGRELKV_HEADER_BYTES;
    size_t total_decoded_bytes = 0;
    bool decoded_overflow = false;
    size_t total_work = 0;
    std::vector<v2_layer_layout> layouts(exp_n_layers);
    for (size_t i = 0; i < exp_n_layers; ++i) {
        const auto & inp = layers[i];
        if (!inp.k_f32 || (is_mla ? (inp.v_f32 != nullptr) : (inp.v_f32 == nullptr))) {
            err = "MongrelKV v2 encode invalid K/V pointer";
            return false;
        }
        if (is_generic_global) {
            if (i > 0u && inp.layer_id <= layers[i - 1u].layer_id) {
                err = "MongrelKV v2 generic_global layer IDs must be strictly ascending without duplicates";
                return false;
            }
        } else if (inp.layer_id != exp_ids[i]) {
            err = "MongrelKV v2 encode layer mismatch or null pointer";
            return false;
        }
        size_t exp_data_len = 0, exp_scales_len = 0;
        if (!expected_layer_lengths(inp.quant, n_tokens, n_kv_heads, inp.head_dim, exp_data_len, exp_scales_len)) {
            err = "MongrelKV v2 encode invalid per-head geometry for quantization format";
            return false;
        }
        if (exp_data_len > std::numeric_limits<uint32_t>::max() ||
            exp_scales_len > std::numeric_limits<uint32_t>::max()) {
            err = "MongrelKV v2 layer exceeds 4 GiB descriptor limit";
            return false;
        }
        size_t th = 0, elems = 0;
        if (mul_overflow(n_tokens, n_kv_heads, th) || mul_overflow(th, inp.head_dim, elems)) {
            err = "MongrelKV v2 encode element overflow";
            return false;
        }
        const size_t k_data_len   = exp_data_len;
        const size_t v_data_len   = is_mla ? 0u : exp_data_len;
        const size_t k_scales_len = exp_scales_len;
        const size_t v_scales_len = is_mla ? 0u : exp_scales_len;

        size_t kv_data_bytes = 0, kv_scale_bytes = 0, layer_wire_bytes = 0;
        const size_t desc_off = total_wire_bytes;
        if (mul_overflow(exp_data_len, planes, kv_data_bytes) ||
            mul_overflow(exp_scales_len, planes, kv_scale_bytes) ||
            add_overflow(MONGRELKV_V2_DESC_BYTES, kv_data_bytes, layer_wire_bytes) ||
            add_overflow(layer_wire_bytes, kv_scale_bytes, layer_wire_bytes) ||
            add_overflow(total_wire_bytes, layer_wire_bytes, total_wire_bytes)) {
            err = "MongrelKV v2 encoded blob size overflow";
            return false;
        }
        size_t layer_fp32_bytes = 0;
        if (!checked_byte_len({n_tokens, n_kv_heads, inp.head_dim, static_cast<uint64_t>(planes) * sizeof(float)},
                              std::numeric_limits<size_t>::max(), layer_fp32_bytes) ||
            add_overflow(total_decoded_bytes, layer_fp32_bytes, total_decoded_bytes)) {
            decoded_overflow = true;
        }

        auto & ly        = layouts[i];
        ly.elems         = elems;
        ly.k_data_len    = k_data_len;
        ly.v_data_len    = v_data_len;
        ly.k_scales_len  = k_scales_len;
        ly.v_scales_len  = v_scales_len;
        ly.desc_off      = desc_off;
        ly.k_data_off    = desc_off + MONGRELKV_V2_DESC_BYTES;
        ly.v_data_off    = ly.k_data_off + k_data_len;
        ly.k_scales_off  = ly.v_data_off + v_data_len;
        ly.v_scales_off  = ly.k_scales_off + k_scales_len;

        size_t layer_work = 0;
        if (mul_overflow(elems, planes, layer_work) || add_overflow(total_work, layer_work, total_work)) {
            total_work = std::numeric_limits<size_t>::max();
        }
    }

    if (total_wire_bytes > max_blob) {
        err = "MongrelKV v2 encoded blob size " + std::to_string(total_wire_bytes) + " exceeds maximum blob size limit " + std::to_string(max_blob) + mongrelkv_format_blob_cap_hint(total_wire_bytes);
        return false;
    }
    if (decoded_overflow) {
        err = "MongrelKV v2 expanded FP32 KV size exceeds decoded memory budget " + std::to_string(max_decoded) + " bytes";
        return false;
    }
    if (total_decoded_bytes > max_decoded) {
        err = "MongrelKV v2 expanded FP32 KV size " + std::to_string(total_decoded_bytes) + " exceeds decoded memory budget " + std::to_string(max_decoded) + " bytes" + mongrelkv_format_decoded_cap_hint(total_decoded_bytes);
        return false;
    }

    uint8_t * base = out_target.allocate(out_target.ctx, total_wire_bytes, max_blob, err);
    if (!base) {
        return false;
    }

    // Canonical 20-byte MKKV v2 header.
    std::memcpy(base, MONGRELKV_MAGIC, 4u);
    put_u16_le(base + 4u, MONGRELKV_VERSION_V2);
    base[6u] = scope_id;
    base[7u] = MONGRELKV_QUANT_MIXED_V2;
    put_u16_le(base + 8u, 0u);
    put_u16_le(base + 10u, n_kv_heads);
    put_u32_le(base + 12u, n_tokens);
    put_u16_le(base + 16u, static_cast<uint16_t>(exp_n_layers));
    put_u16_le(base + 18u, 0u);

    // Deterministic per-layer 24-byte descriptors + parallel chunk work list.
    static_assert((MONGRELKV_PARALLEL_CHUNK_ELEMS % 32u) == 0u,
                  "MONGRELKV_PARALLEL_CHUNK_ELEMS must be group-32 aligned");

    struct v2_enc_task {
        size_t layer_idx;
        bool   is_v;
        size_t elem_off;
        size_t n_elems;
    };
    std::vector<v2_enc_task> tasks;
    for (size_t i = 0; i < exp_n_layers; ++i) {
        const auto & inp = layers[i];
        const auto & ly  = layouts[i];
        uint8_t * d = base + ly.desc_off;
        put_u16_le(d + 0u, inp.layer_id);
        put_u16_le(d + 2u, inp.head_dim);
        d[4u] = static_cast<uint8_t>(inp.quant);
        d[5u] = quant_group_size(inp.quant);
        d[6u] = 0u;
        d[7u] = 0u;
        put_u32_le(d + 8u,  static_cast<uint32_t>(ly.k_data_len));
        put_u32_le(d + 12u, static_cast<uint32_t>(ly.v_data_len));
        put_u32_le(d + 16u, static_cast<uint32_t>(ly.k_scales_len));
        put_u32_le(d + 20u, static_cast<uint32_t>(ly.v_scales_len));

        for (size_t off = 0u; off < ly.elems; off += MONGRELKV_PARALLEL_CHUNK_ELEMS) {
            const size_t cnt = std::min(MONGRELKV_PARALLEL_CHUNK_ELEMS, ly.elems - off);
            tasks.push_back({i, false, off, cnt});
            if (!is_mla) {
                tasks.push_back({i, true, off, cnt});
            }
        }
    }

    const size_t n_threads = mongrelkv_worker_threads(tasks.size(), total_work);
    const bool enc_ok = parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & lerr) -> bool {
        const auto & t   = tasks[ti];
        const auto & inp = layers[t.layer_idx];
        const auto & ly  = layouts[t.layer_idx];
        const float * src_plane = t.is_v ? inp.v_f32 : inp.k_f32;
        uint8_t * data_base     = base + (t.is_v ? ly.v_data_off   : ly.k_data_off);
        uint8_t * scales_base   = base + (t.is_v ? ly.v_scales_off : ly.k_scales_off);

        uint8_t * dst_data   = nullptr;
        uint8_t * dst_scales = nullptr;
        switch (inp.quant) {
            case MONGRELKV_QUANT_BF16:
                dst_data   = data_base + t.elem_off * 2u;
                dst_scales = nullptr;
                break;
            case MONGRELKV_QUANT_INT8_G32:
                dst_data   = data_base + t.elem_off;
                dst_scales = scales_base + (t.elem_off / 32u) * 2u;
                break;
            case MONGRELKV_QUANT_INT4_G32:
                dst_data   = data_base + (t.elem_off / 2u);
                dst_scales = scales_base + (t.elem_off / 32u) * 2u;
                break;
            default:
                lerr = "MongrelKV unsupported encode quantization kind";
                return false;
        }
        return encode_tensor_range_from_f32(
                src_plane + t.elem_off, t.n_elems, inp.quant, dst_data, dst_scales, lerr);
    }, err);
    if (!enc_ok) {
        return false;
    }

    out_target.commit(out_target.ctx, total_wire_bytes);
    guard.committed = true;
    return true;
}

} // namespace

bool mongrelkv_encode_v2(
        uint8_t scope_id,
        uint16_t n_kv_heads,
        uint32_t n_tokens,
        const std::vector<mongrelkv_layer_encode_input> & layers,
        std::vector<uint8_t> & out_blob,
        std::string & err) {
    return encode_v2_impl(scope_id, n_kv_heads, n_tokens, layers, make_vec_encode_target(out_blob), err);
}

bool mongrelkv_model_is_compatible(const struct llama_model * model) {
    if (!model) {
        return false;
    }
    const int32_t n_layer = llama_model_n_layer(model);
    if (n_layer <= 0) {
        return false;
    }

    std::vector<uint16_t> attn_layers, recr_layers;
    mongrelkv_get_model_layers(model, attn_layers, recr_layers);
    if (attn_layers.empty()) {
        return false;
    }

    // Hybrid models (Cascade 3 CHSP / Qwen4 MHSP): dynamic metadata compatibility check.
    if (!recr_layers.empty()) {
        if (llama_model_n_embd_r(model) == 0u ||
            llama_model_n_embd_s(model) == 0u ||
            llama_model_ssm_d_conv(model) < 2u) {
            return false;
        }
        uint32_t common_n_kv = 0;
        uint32_t common_hd   = 0;
        for (uint16_t il : attn_layers) {
            if (llama_model_is_swa_layer(model, il)) {
                return false;
            }
            const uint32_t n_kv = llama_model_n_head_kv_layer(model, il);
            const uint32_t hd   = llama_model_n_embd_head_k_layer(model, il);
            if (n_kv == 0u || hd == 0u || hd > MONGRELKV_MAX_HEAD_DIM || (hd % 32u) != 0u) {
                return false;
            }
            if (common_n_kv == 0u) {
                common_n_kv = n_kv;
                common_hd   = hd;
            } else if (common_n_kv != n_kv || common_hd != hd) {
                return false;
            }
        }
        if (llama_model_has_ple(model)) {
            if (llama_model_ple_conv_state_size(model) == 0u ||
                llama_model_hc_mult(model) == 0u ||
                llama_model_ple_conv_kernel(model) < 2u ||
                llama_model_ple_ngram_size(model) == 0u) {
                return false;
            }
            int ple_count = 0;
            for (int32_t il = 0; il < n_layer; ++il) {
                if (llama_model_is_ple_layer(model, il)) {
                    if (!llama_model_is_recurrent_layer(model, il)) {
                        return false;
                    }
                    ++ple_count;
                }
            }
            if (ple_count != 1) {
                return false;
            }
        }
        return true;
    }

    // Pure-attention models (Bolt MKKV v1/v2): preserve exact Bolt scope compatibility.
    uint32_t n_model_global = 0;
    uint32_t n_model_swa    = 0;
    for (uint16_t il : attn_layers) {
        if (llama_model_is_swa_layer(model, il)) {
            ++n_model_swa;
        } else {
            ++n_model_global;
        }
    }
    if (n_model_global == 0 && n_model_swa == 0) {
        return false;
    }
    for (uint8_t scope_id = 0; scope_id <= MONGRELKV_SCOPE_TOP_11_23; ++scope_id) {
        const uint16_t * ids = nullptr;
        size_t n_ids = 0;
        if (!scope_layers(scope_id, ids, n_ids) || n_ids == 0) {
            continue;
        }
        bool ok = true;
        uint32_t n_scope_global = 0;
        uint32_t n_scope_swa    = 0;
        uint32_t scope_n_kv     = 0;
        for (size_t i = 0; i < n_ids; ++i) {
            const int32_t il = static_cast<int32_t>(ids[i]);
            if (il >= n_layer || !llama_model_has_kv_layer(model, il)) {
                ok = false;
                break;
            }
            const bool model_is_global = !llama_model_is_swa_layer(model, il);
            if (model_is_global != mongrelkv_is_global_layer(ids[i])) {
                ok = false;
                break;
            }
            const uint32_t n_kv = llama_model_n_head_kv_layer(model, il);
            const uint32_t hd   = llama_model_n_embd_head_k_layer(model, il);
            if (n_kv == 0 || hd == 0 || hd > MONGRELKV_MAX_HEAD_DIM || (hd % 32u) != 0) {
                ok = false;
                break;
            }
            if (scope_n_kv == 0) {
                scope_n_kv = n_kv;
            } else if (scope_n_kv != n_kv) {
                ok = false;
                break;
            }
            if (model_is_global) {
                ++n_scope_global;
            } else {
                ++n_scope_swa;
            }
        }
        if (!ok) {
            continue;
        }
        if ((n_scope_global == 0 || n_scope_global == n_model_global) &&
            (n_scope_swa    == 0 || n_scope_swa    == n_model_swa)) {
            return true;
        }
    }

    // Generic global-only MKKV (scope_id = 8): accept any pure-attention model whose global KV-owning layers fit in MONGRELKV_MAX_LAYERS and share uniform n_kv_heads with head_dim % 32 == 0.
    // Check geometry across global layers only (SWA layers may differ).
    if (n_model_global > 0u && n_model_global <= MONGRELKV_MAX_LAYERS) {
        bool     generic_ok      = true;
        uint32_t common_n_kv     = 0u;
        uint32_t common_head_dim = 0u;
        for (uint16_t il : attn_layers) {
            if (llama_model_is_swa_layer(model, il)) {
                continue;
            }
            const uint32_t n_kv = llama_model_n_head_kv_layer(model, il);
            const uint32_t hd   = llama_model_n_embd_head_k_layer(model, il);
            if (n_kv == 0u || n_kv > std::numeric_limits<uint16_t>::max() ||
                hd == 0u || hd > MONGRELKV_MAX_HEAD_DIM || (hd % 32u) != 0u) {
                generic_ok = false;
                break;
            }
            if (common_n_kv == 0u) {
                common_n_kv     = n_kv;
                common_head_dim = hd;
            } else if (common_n_kv != n_kv || common_head_dim != hd) {
                generic_ok = false;
                break;
            }
        }
        if (generic_ok && common_n_kv > 0u) {
            return true;
        }
    }
    return false;
}

static bool validate_mkkv_for_model(
        const struct llama_model * model,
        llama_memory_t mem,
        const mongrelkv_parsed & parsed,
        mongrelkv_page_summary & out_summary,
        std::string & err) {
    out_summary = {};
    if (mem && llama_memory_supports_hybrid_state(mem)) {
        err = "MKKV attention-only pages cannot be used with hybrid recurrent models (use CHSP or MHSP)";
        return false;
    }
    uint32_t n_model_global = 0;
    uint32_t n_model_swa    = 0;
    const int32_t n_layer   = llama_model_n_layer(model);
    for (int32_t il = 0; il < n_layer; ++il) {
        if (llama_model_is_recurrent_layer(model, il)) {
            err = "MKKV attention-only pages cannot be used with hybrid recurrent models";
            return false;
        }
        if (!llama_model_has_kv_layer(model, il)) {
            continue;
        }
        if (llama_model_is_swa_layer(model, il)) {
            ++n_model_swa;
        } else {
            ++n_model_global;
        }
    }
    uint32_t n_page_global = 0;
    uint32_t n_page_swa    = 0;
    for (const auto & lv : parsed.layers) {
        const int32_t il = static_cast<int32_t>(lv.layer_id);
        if (!llama_model_has_kv_layer(model, il)) {
            err = "MongrelKV layer " + std::to_string(il) + " does not own KV cache in loaded model";
            return false;
        }
        const bool model_is_global = !llama_model_is_swa_layer(model, il);
        if (model_is_global != lv.is_global) {
            err = "MongrelKV layer " + std::to_string(il) + " global/SWA kind mismatches loaded model";
            return false;
        }
        if (parsed.n_kv_heads != llama_model_n_head_kv_layer(model, il) ||
            lv.head_dim != llama_model_n_embd_head_k_layer(model, il)) {
            err = "MongrelKV layer " + std::to_string(il) + " head geometry mismatches loaded model";
            return false;
        }
        if (model_is_global) {
            ++n_page_global;
        } else {
            ++n_page_swa;
        }
    }
    if ((n_page_global != 0 && n_page_global != n_model_global) ||
        (n_page_swa    != 0 && n_page_swa    != n_model_swa)) {
        err = "MongrelKV page must cover all layers of each targeted global/SWA KV sub-cache";
        return false;
    }
    if (n_page_global == 0) {
        err = "MongrelKV SWA-only pages are unsupported; global KV layers are required";
        return false;
    }
    const bool model_is_mla = llama_model_is_mla(model);
    const bool page_is_mla  = (parsed.scope_id == MONGRELKV_SCOPE_GENERIC_MLA);
    if (model_is_mla != page_is_mla) {
        err = "MongrelKV MLA/GQA page scope mismatches loaded model KV layout";
        return false;
    }
    if (mem && !parsed.layers.empty()) {
        ggml_type tk = GGML_TYPE_F32;
        ggml_type tv = GGML_TYPE_F32;
        bool v_trans = false;
        if (llama_memory_get_kv_layer_types(mem, parsed.layers[0].layer_id, &tk, &tv, &v_trans)) {
            const bool mem_is_mla = (tv == GGML_TYPE_COUNT);
            if (mem_is_mla != page_is_mla) {
                err = "MongrelKV MLA/GQA page scope mismatches loaded memory KV layout";
                return false;
            }
        }
    }
    if (page_is_mla && !mongrelkv_allow_mla_int4()) {
        for (const auto & lv : parsed.layers) {
            if (lv.quant == MONGRELKV_QUANT_INT4_G32) {
                err = "MongrelKV MLA layer " + std::to_string(lv.layer_id) +
                      " uses int4_g32 which is rejected by MLA production policy "
                      "(use int8 or bf16, or set LLAMA_MONGRELKV_ALLOW_MLA_INT4=1 for legacy replay)";
                return false;
            }
        }
    }
    const size_t dec_bytes = mongrelkv_decoded_bytes(parsed);
    const size_t max_dec_bytes = mongrelkv_max_decoded_bytes();
    if (dec_bytes > max_dec_bytes) {
        err = "MongrelKV decoded F32 working size " + std::to_string(dec_bytes) + " exceeds maximum decoded memory budget " + std::to_string(max_dec_bytes) + mongrelkv_format_decoded_cap_hint(dec_bytes);
        return false;
    }
    out_summary.format        = MONGRELKV_FORMAT_MKKV;
    out_summary.scope_id      = parsed.scope_id;
    out_summary.n_kv_heads    = parsed.n_kv_heads;
    out_summary.n_tokens      = parsed.n_tokens;
    out_summary.n_layers      = parsed.n_layers;
    out_summary.has_local     = mongrelkv_scope_has_local(parsed.scope_id);
    out_summary.has_recurrent = false;
    out_summary.decoded_bytes = dec_bytes;
    return true;
}

static bool validate_parsed_bundle_for_model(
        const struct llama_model * model,
        llama_memory_t mem,
        const mongrelkv_parsed_bundle & bundle,
        mongrelkv_page_summary & out_summary,
        std::string & err) {
    out_summary = {};
    if (!model) {
        err = "model not loaded";
        return false;
    }
    if (!bundle.valid) {
        err = "invalid parsed MongrelKV bundle";
        return false;
    }
    if (bundle.format == MONGRELKV_FORMAT_MKKV) {
        return validate_mkkv_for_model(model, mem, bundle.mkkv, out_summary, err);
    }
    if (bundle.format == MONGRELKV_FORMAT_CHSP) {
        std::vector<uint16_t> attn_l, recr_l;
        if (!validate_chsp_for_model(model, mem, bundle.chsp, attn_l, recr_l, err)) {
            return false;
        }
        out_summary.format        = MONGRELKV_FORMAT_CHSP;
        out_summary.scope_id      = 0;
        out_summary.n_kv_heads    = static_cast<uint16_t>(bundle.chsp.header.n_kv_heads);
        out_summary.n_tokens      = bundle.chsp.envelope.n_pos;
        out_summary.n_layers      = static_cast<uint16_t>(bundle.chsp.header.n_mamba + bundle.chsp.header.n_attn);
        out_summary.has_local     = false;
        out_summary.has_recurrent = true;
        out_summary.decoded_bytes = bundle.chsp.expanded_bytes;
        return true;
    }
    int32_t ple_layer = -1;
    if (!validate_mhsp_for_model(model, mem, bundle.mhsp, ple_layer, err)) {
        return false;
    }
    out_summary.format        = MONGRELKV_FORMAT_MHSP;
    out_summary.scope_id      = 0;
    out_summary.n_kv_heads    = static_cast<uint16_t>(bundle.mhsp.header.n_kv_heads);
    out_summary.n_tokens      = bundle.mhsp.envelope.n_pos;
    out_summary.n_layers      = static_cast<uint16_t>(bundle.mhsp.header.n_layers);
    out_summary.has_local     = false;
    out_summary.has_recurrent = true;
    out_summary.decoded_bytes = bundle.mhsp.expanded_bytes;
    return true;
}

static bool parse_blob_into_bundle(
        const uint8_t * data,
        size_t len,
        mongrelkv_parsed_bundle & out_bundle,
        mongrelkv_page_summary & out_summary,
        std::string & err) {
    out_bundle = {};
    out_summary = {};
    mongrelkv_page_format fmt = MONGRELKV_FORMAT_MKKV;
    if (!mongrelkv_detect_format(data, len, fmt)) {
        err = "unrecognized MongrelKV magic (expected 'MKKV', 'CHSP', or 'MHSP')";
        return false;
    }
    out_bundle.format = fmt;
    out_summary.format = fmt;
    if (fmt == MONGRELKV_FORMAT_MKKV) {
        if (!mongrelkv_parse(data, len, out_bundle.mkkv, err)) {
            return false;
        }
        const size_t dec_bytes = mongrelkv_decoded_bytes(out_bundle.mkkv);
        const size_t max_dec_bytes = mongrelkv_max_decoded_bytes();
        if (dec_bytes > max_dec_bytes) {
            err = "MongrelKV decoded F32 working size " + std::to_string(dec_bytes) + " exceeds maximum decoded memory budget " + std::to_string(max_dec_bytes) + mongrelkv_format_decoded_cap_hint(dec_bytes);
            return false;
        }
        out_summary.scope_id      = out_bundle.mkkv.scope_id;
        out_summary.n_kv_heads    = out_bundle.mkkv.n_kv_heads;
        out_summary.n_tokens      = out_bundle.mkkv.n_tokens;
        out_summary.n_layers      = out_bundle.mkkv.n_layers;
        out_summary.has_local     = mongrelkv_scope_has_local(out_bundle.mkkv.scope_id);
        out_summary.has_recurrent = false;
        out_summary.decoded_bytes = dec_bytes;
    } else if (fmt == MONGRELKV_FORMAT_CHSP) {
        if (!mongrelkv_chsp_parse(data, len, out_bundle.chsp, err)) {
            return false;
        }
        out_summary.scope_id      = 0;
        out_summary.n_kv_heads    = static_cast<uint16_t>(out_bundle.chsp.header.n_kv_heads);
        out_summary.n_tokens      = out_bundle.chsp.envelope.n_pos;
        out_summary.n_layers      = static_cast<uint16_t>(out_bundle.chsp.header.n_mamba + out_bundle.chsp.header.n_attn);
        out_summary.has_local     = false;
        out_summary.has_recurrent = true;
        out_summary.decoded_bytes = out_bundle.chsp.expanded_bytes;
    } else {
        if (!mongrelkv_mhsp_parse(data, len, out_bundle.mhsp, err)) {
            return false;
        }
        out_summary.scope_id      = 0;
        out_summary.n_kv_heads    = static_cast<uint16_t>(out_bundle.mhsp.header.n_kv_heads);
        out_summary.n_tokens      = out_bundle.mhsp.envelope.n_pos;
        out_summary.n_layers      = static_cast<uint16_t>(out_bundle.mhsp.header.n_layers);
        out_summary.has_local     = false;
        out_summary.has_recurrent = true;
        out_summary.decoded_bytes = out_bundle.mhsp.expanded_bytes;
    }
    out_bundle.valid = true;
    return true;
}

bool mongrelkv_inspect_metadata(
        const uint8_t * data,
        size_t len,
        mongrelkv_page_summary & out_summary,
        std::string & err) {
    mongrelkv_parsed_bundle bundle;
    return parse_blob_into_bundle(data, len, bundle, out_summary, err);
}

bool mongrelkv_validate_blob_for_model(
        const struct llama_model * model,
        llama_memory_t mem,
        const uint8_t * blob,
        size_t blob_len,
        mongrelkv_page_summary & out_summary,
        std::string & err) {
    out_summary = {};
    if (!model) {
        err = "model not loaded";
        return false;
    }
    mongrelkv_parsed_bundle bundle;
    mongrelkv_page_summary meta_summary;
    if (!parse_blob_into_bundle(blob, blob_len, bundle, meta_summary, err)) {
        return false;
    }
    return validate_parsed_bundle_for_model(model, mem, bundle, out_summary, err);
}

namespace {

using sha256_block_fn_t = void (*)(uint32_t[8], const uint8_t *, size_t) noexcept;

sha256_block_fn_t select_sha256_block_fn() noexcept {
#if MONGRELKV_HAVE_X86_INTRINSICS
    if (has_x86_sha_ni()) {
        return sha256_process_blocks_x86_shani;
    }
#elif MONGRELKV_HAVE_ARM64_INTRINSICS
    if (has_arm64_sha2()) {
        return sha256_process_blocks_arm64_sha2;
    }
#endif
    return sha256_process_blocks_scalar;
}

struct sha256_stream {
    uint32_t          h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
    };
    uint8_t           rem[64]    = {};
    size_t            rem_len    = 0u;
    uint64_t          total_len  = 0u;
    bool              overflowed = false;
    sha256_block_fn_t process_fn = select_sha256_block_fn();

    void update(const uint8_t * p, size_t n) noexcept {
        if (!p || n == 0u || overflowed) {
            return;
        }
        constexpr uint64_t k_max_bytes = std::numeric_limits<uint64_t>::max() >> 3;
        if (static_cast<uint64_t>(n) > k_max_bytes - total_len) {
            overflowed = true;
            return;
        }
        total_len += static_cast<uint64_t>(n);

        if (rem_len > 0u) {
            const size_t take = std::min(64u - rem_len, n);
            std::memcpy(rem + rem_len, p, take);
            rem_len += take;
            p       += take;
            n       -= take;
            if (rem_len == 64u) {
                process_fn(h, rem, 1u);
                rem_len = 0u;
            }
        }
        const size_t n_blocks = n / 64u;
        if (n_blocks > 0u) {
            process_fn(h, p, n_blocks);
            p += n_blocks * 64u;
            n -= n_blocks * 64u;
        }
        if (n > 0u) {
            std::memcpy(rem, p, n);
            rem_len = n;
        }
    }

    std::array<uint8_t, 32> finish() noexcept {
        uint8_t tail[128] = {};
        if (rem_len > 0u) {
            std::memcpy(tail, rem, rem_len);
        }
        tail[rem_len] = 0x80u;
        const size_t tail_blocks = (rem_len < 56u) ? 1u : 2u;
        const uint64_t bit_len = total_len << 3;
        uint8_t * len_dst = tail + tail_blocks * 64u - 8u;
        for (int i = 0; i < 8; ++i) {
            len_dst[i] = static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
        }
        process_fn(h, tail, tail_blocks);

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i) * 4u + 0u] = static_cast<uint8_t>((h[i] >> 24) & 0xFFu);
            out[static_cast<size_t>(i) * 4u + 1u] = static_cast<uint8_t>((h[i] >> 16) & 0xFFu);
            out[static_cast<size_t>(i) * 4u + 2u] = static_cast<uint8_t>((h[i] >>  8) & 0xFFu);
            out[static_cast<size_t>(i) * 4u + 3u] = static_cast<uint8_t>((h[i]      ) & 0xFFu);
        }
        return out;
    }
};

std::string sha256_digest_to_hex(const std::array<uint8_t, 32> & digest) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 32u; ++i) {
        out[i * 2u + 0u] = hex[digest[i] >> 4];
        out[i * 2u + 1u] = hex[digest[i] & 0x0Fu];
    }
    return out;
}

} // namespace

std::array<uint8_t, 32> mongrelkv_sha256(const void * data, size_t len) {
    if (!data || len == 0u) {
        sha256_stream s;
        return s.finish();
    }
    if (len <= (std::numeric_limits<uint64_t>::max() >> 3)) {
        sha256_stream s;
        s.update(static_cast<const uint8_t *>(data), len);
        return s.finish();
    }
    return hash_sha256(data, len);
}

std::string mongrelkv_sha256_hex(const void * data, size_t len) {
    return sha256_digest_to_hex(mongrelkv_sha256(data, len));
}

namespace {

#if !MONGRELKV_HAVE_ARM64_CRC32
struct crc32_slicing8_tables {
    uint32_t t[8][256];
};

constexpr crc32_slicing8_tables make_crc32_slicing8_tables() {
    crc32_slicing8_tables tbl{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
        }
        tbl.t[0][i] = c;
    }
    for (size_t k = 1u; k < 8u; ++k) {
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint32_t prev = tbl.t[k - 1u][i];
            tbl.t[k][i] = (prev >> 8) ^ tbl.t[0][prev & 0xFFu];
        }
    }
    return tbl;
}

static constexpr crc32_slicing8_tables k_crc32_tables = make_crc32_slicing8_tables();
#endif

uint32_t crc32_update_slicing8(uint32_t c, const uint8_t * p, size_t len) noexcept {
    if (!p || len == 0u) {
        return c;
    }
#if MONGRELKV_HAVE_ARM64_CRC32
    while (len > 0u && (reinterpret_cast<uintptr_t>(p) & 7u) != 0u) {
        c = __crc32b(c, *p);
        ++p;
        --len;
    }
    while (len >= 8u) {
        uint64_t w = 0u;
        std::memcpy(&w, p, sizeof(w));
        c = __crc32d(c, w);
        p   += 8u;
        len -= 8u;
    }
    if (len >= 4u) {
        uint32_t w = 0u;
        std::memcpy(&w, p, sizeof(w));
        c = __crc32w(c, w);
        p   += 4u;
        len -= 4u;
    }
    if (len >= 2u) {
        uint16_t w = 0u;
        std::memcpy(&w, p, sizeof(w));
        c = __crc32h(c, w);
        p   += 2u;
        len -= 2u;
    }
    if (len > 0u) {
        c = __crc32b(c, *p);
    }
    return c;
#else
    const bool le = host_is_little_endian();

    while (len >= 8u) {
        uint32_t lo = 0u;
        uint32_t hi = 0u;
        if (le) {
            std::memcpy(&lo, p, sizeof(lo));
            std::memcpy(&hi, p + 4u, sizeof(hi));
        } else {
            lo = read_u32_le(p);
            hi = read_u32_le(p + 4u);
        }
        lo ^= c;
        c = k_crc32_tables.t[7][lo & 0xFFu] ^
            k_crc32_tables.t[6][(lo >> 8) & 0xFFu] ^
            k_crc32_tables.t[5][(lo >> 16) & 0xFFu] ^
            k_crc32_tables.t[4][(lo >> 24) & 0xFFu] ^
            k_crc32_tables.t[3][hi & 0xFFu] ^
            k_crc32_tables.t[2][(hi >> 8) & 0xFFu] ^
            k_crc32_tables.t[1][(hi >> 16) & 0xFFu] ^
            k_crc32_tables.t[0][(hi >> 24) & 0xFFu];
        p   += 8u;
        len -= 8u;
    }
    while (len > 0u) {
        c = k_crc32_tables.t[0][(c ^ static_cast<uint32_t>(*p)) & 0xFFu] ^ (c >> 8);
        ++p;
        --len;
    }
    return c;
#endif
}

void compute_blob_digests(
        const uint8_t * data,
        size_t len,
        std::string & out_sha256_hex,
        uint32_t & out_crc32) {
    if (data && len >= 1u * 1024u * 1024u && mongrelkv_worker_threads(2u, len, 512u * 1024u) >= 2u) {
        uint32_t crc_res = 0u;
        std::thread crc_th;
        bool spawned = false;
        try {
            crc_th = std::thread([&]() noexcept {
                crc_res = mongrelkv_crc32(data, len);
            });
            spawned = true;
        } catch (...) {
            spawned = false;
        }
        struct join_guard {
            std::thread & t;
            ~join_guard() noexcept {
                if (t.joinable()) {
                    t.join();
                }
            }
        } jg{crc_th};
        if (spawned) {
            out_sha256_hex = mongrelkv_sha256_hex(data, len);
            crc_th.join();
            out_crc32 = crc_res;
            return;
        }
    }
    out_sha256_hex = mongrelkv_sha256_hex(data, len);
    out_crc32      = mongrelkv_crc32(data, len);
}

} // namespace

uint32_t mongrelkv_crc32(const void * data, size_t len) {
    if (!data || len == 0u) {
        return 0u;
    }
    return crc32_update_slicing8(0xFFFFFFFFu, static_cast<const uint8_t *>(data), len) ^ 0xFFFFFFFFu;
}

std::string mongrelkv_crc32_hex(uint32_t crc) {
    static constexpr char hex[] = "0123456789abcdef";
    std::string out;
    out.resize(8u);
    for (int i = 7; i >= 0; --i) {
        out[static_cast<size_t>(i)] = hex[crc & 0x0Fu];
        crc >>= 4;
    }
    return out;
}

static int hex_nibble(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
    if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
    return -1;
}

bool mongrelkv_parse_crc32(const std::string & raw, uint32_t & out_crc) {
    out_crc = 0u;
    size_t start = 0u;
    if (raw.size() == 10u && raw[0] == '0' && (raw[1] == 'x' || raw[1] == 'X')) {
        start = 2u;
    } else if (raw.size() != 8u) {
        return false;
    }
    uint32_t v = 0u;
    for (size_t i = start; i < raw.size(); ++i) {
        const int nib = hex_nibble(raw[i]);
        if (nib < 0) {
            return false;
        }
        v = (v << 4) | static_cast<uint32_t>(nib);
    }
    out_crc = v;
    return true;
}

bool mongrelkv_parse_sha256(const std::string & raw, std::string & out_lower_hex) {
    out_lower_hex.clear();
    if (raw.size() != 64u) {
        return false;
    }
    std::string out;
    out.resize(64u);
    for (size_t i = 0; i < 64u; ++i) {
        const int nib = hex_nibble(raw[i]);
        if (nib < 0) {
            return false;
        }
        out[i] = (nib < 10) ? static_cast<char>('0' + nib) : static_cast<char>('a' + (nib - 10));
    }
    out_lower_hex = std::move(out);
    return true;
}

bool mongrelkv_ct_equal(const std::string & a, const std::string & b) {
    if (a.size() != b.size()) {
        return false;
    }
    unsigned char diff = 0u;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i]) ^ static_cast<unsigned char>(b[i]);
    }
    return diff == 0u;
}

bool mongrelkv_verify_blob_digests(
        const std::string & actual_sha256,
        uint32_t            actual_crc32,
        const std::string & expected_sha256,
        bool                has_expected_crc32,
        uint32_t            expected_crc32,
        std::string &       err) {
    if (!expected_sha256.empty()) {
        std::string norm_exp;
        if (!mongrelkv_parse_sha256(expected_sha256, norm_exp)) {
            err = "expected_sha256 must be a 64-character hex SHA-256 digest";
            return false;
        }
        if (!mongrelkv_ct_equal(actual_sha256, norm_exp)) {
            err = "MongrelKV page SHA-256 mismatch against expected_sha256 pin";
            return false;
        }
    }
    if (has_expected_crc32) {
        const std::string got_hex  = mongrelkv_crc32_hex(actual_crc32);
        const std::string want_hex = mongrelkv_crc32_hex(expected_crc32);
        if (!mongrelkv_ct_equal(got_hex, want_hex)) {
            err = "MongrelKV page CRC32 mismatch against expected_crc32 pin";
            return false;
        }
    }
    return true;
}

std::string mongrelkv_make_isolation_salt(
        const std::string & tenant_id,
        const std::string & caller_salt) {
    return std::to_string(tenant_id.size()) + ":" + tenant_id + "|" +
           std::to_string(caller_salt.size()) + ":" + caller_salt;
}

std::string mongrelkv_model_geometry_fingerprint(
        const struct llama_model * model,
        llama_memory_t mem) {
    std::vector<uint8_t> buf;
    buf.reserve(512u);
    auto push_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
        }
    };
    if (!model) {
        push_u64(0u);
        return mongrelkv_sha256_hex(buf.data(), buf.size());
    }
    const int32_t n_layer = llama_model_n_layer(model);
    push_u64(static_cast<uint64_t>(n_layer));
    push_u64(static_cast<uint64_t>(llama_model_n_embd(model)));
    push_u64(static_cast<uint64_t>(llama_model_n_head(model)));
    push_u64(static_cast<uint64_t>(llama_model_n_embd_r(model)));
    push_u64(static_cast<uint64_t>(llama_model_n_embd_s(model)));
    push_u64(static_cast<uint64_t>(llama_model_has_ple(model) ? 1u : 0u));
    push_u64(static_cast<uint64_t>(llama_model_is_mla(model) ? 1u : 0u));
    push_u64(static_cast<uint64_t>(mongrelkv_allow_mla_int4() ? 1u : 0u));
    push_u64(static_cast<uint64_t>(mem && llama_memory_supports_hybrid_state(mem) ? 1u : 0u));
    push_u64(static_cast<uint64_t>(mem && llama_memory_has_idx_cache(mem) ? 1u : 0u));
    for (int32_t il = 0; il < n_layer; ++il) {
        const uint64_t flags =
                (llama_model_has_kv_layer(model, il) ? 1u : 0u) |
                (llama_model_is_swa_layer(model, il) ? 2u : 0u) |
                (llama_model_is_recurrent_layer(model, il) ? 4u : 0u) |
                (llama_model_is_ple_layer(model, il) ? 8u : 0u);
        push_u64(flags);
        if (flags & 1u) {
            push_u64(llama_model_n_head_kv_layer(model, il));
            push_u64(llama_model_n_embd_head_k_layer(model, il));
            push_u64(llama_model_n_rot_layer(model, il));
        }
    }
    return mongrelkv_sha256_hex(buf.data(), buf.size());
}

std::string mongrelkv_context_geometry_fingerprint(
        const struct llama_model * model,
        struct llama_context * ctx,
        int64_t rope_delta_pos) {
    std::vector<uint8_t> buf;
    buf.reserve(1024u);
    auto push_u64 = [&](uint64_t v) {
        for (int i = 0; i < 8; ++i) {
            buf.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
        }
    };
    auto push_f32 = [&](float f) {
        uint32_t u = 0;
        std::memcpy(&u, &f, sizeof(u));
        push_u64(u);
    };
    llama_memory_t mem = ctx ? llama_get_memory(ctx) : nullptr;
    push_u64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(ctx)));
    push_u64(static_cast<uint64_t>(reinterpret_cast<uintptr_t>(mem)));
    push_u64(ctx ? static_cast<uint64_t>(llama_n_ctx(ctx)) : 0u);
    const std::string mfp = mongrelkv_model_geometry_fingerprint(model, mem);
    buf.insert(buf.end(), mfp.begin(), mfp.end());

    if (model && mem) {
        const int32_t n_layer = llama_model_n_layer(model);
        std::vector<float> factors;
        for (int32_t il = 0; il < n_layer; ++il) {
            if (!llama_model_has_kv_layer(model, il)) {
                continue;
            }
            ggml_type tk = GGML_TYPE_COUNT;
            ggml_type tv = GGML_TYPE_COUNT;
            bool vt = false;
            const bool has_t = llama_memory_get_kv_layer_types(mem, static_cast<uint32_t>(il), &tk, &tv, &vt);
            push_u64(has_t ? 1u : 0u);
            push_u64(static_cast<uint64_t>(tk));
            push_u64(static_cast<uint64_t>(tv));
            push_u64(vt ? 1u : 0u);
            if (rope_delta_pos > 0 && !llama_model_is_swa_layer(model, il)) {
                const uint32_t hd = llama_model_n_embd_head_k_layer(model, il);
                factors.assign(hd / 2u, 1.0f);
                float fb = 0.0f, fs = 0.0f, ef = 0.0f;
                uint32_t nr = 0u, nf = 0u;
                int32_t no = 0, rt = 0;
                bool kn = false;
                if (llama_context_get_rope_params_layer(
                        ctx, il, &fb, &fs, &nr, &no, &rt, &ef, &kn,
                        factors.data(), static_cast<uint32_t>(factors.size()), &nf)) {
                    push_f32(fb);
                    push_f32(fs);
                    push_u64(nr);
                    push_u64(static_cast<uint64_t>(no));
                    push_u64(static_cast<uint64_t>(rt));
                    push_f32(ef);
                    push_u64(kn ? 1u : 0u);
                    push_u64(nf);
                    for (uint32_t k = 0; k < nf; ++k) {
                        push_f32(factors[k]);
                    }
                }
            }
        }
    }
    return mongrelkv_sha256_hex(buf.data(), buf.size());
}

// ---------------------------------------------------------------------------
// TOCTOU-safe digest-keyed verification cache
// ---------------------------------------------------------------------------

mongrelkv_digest_cache::mongrelkv_digest_cache(size_t max_entries)
    : max_entries_(max_entries) {}

bool mongrelkv_digest_cache::lookup(
        const std::string & sha256,
        uint32_t            crc32,
        size_t              blob_len,
        const std::string & model_geom_fp,
        mongrelkv_page_summary & out_summary) {
    if (max_entries_ == 0u) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mutex_);
    cache_key key{sha256, crc32, blob_len, model_geom_fp, generation_};
    auto it = index_.find(key);
    if (it == index_.end()) {
        return false;
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    out_summary = it->second->summary;
    return true;
}

void mongrelkv_digest_cache::insert(
        const std::string & sha256,
        uint32_t            crc32,
        size_t              blob_len,
        const std::string & model_geom_fp,
        const mongrelkv_page_summary & summary) {
    if (max_entries_ == 0u) {
        return;
    }
    std::lock_guard<std::mutex> lk(mutex_);
    cache_key key{sha256, crc32, blob_len, model_geom_fp, generation_};
    auto it = index_.find(key);
    if (it != index_.end()) {
        it->second->summary = summary;
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
    }
    while (lru_.size() >= max_entries_) {
        index_.erase(lru_.back().key);
        lru_.pop_back();
    }
    lru_.push_front(lru_entry{key, summary});
    index_.emplace(std::move(key), lru_.begin());
}

void mongrelkv_digest_cache::invalidate() {
    std::lock_guard<std::mutex> lk(mutex_);
    ++generation_;
    index_.clear();
    lru_.clear();
}

size_t mongrelkv_digest_cache::entry_count() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return index_.size();
}

uint64_t mongrelkv_digest_cache::generation() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return generation_;
}

// ---------------------------------------------------------------------------
// Bounded, tenant-isolated hydrated device/native snapshot cache
// ---------------------------------------------------------------------------

mongrelkv_hydrated_cache::mongrelkv_hydrated_cache(size_t max_bytes, size_t max_entries)
    : max_bytes_(max_bytes), max_entries_(max_entries) {}

std::shared_ptr<const mongrelkv_hydrated_cache_entry> mongrelkv_hydrated_cache::lookup(
        const mongrelkv_hydrated_cache_key & key) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (max_bytes_ == 0u || max_entries_ == 0u) {
        ++misses_;
        return nullptr;
    }
    if (key.invalidation_gen != generation_) {
        ++misses_;
        return nullptr;
    }
    auto it = index_.find(key);
    if (it == index_.end()) {
        ++misses_;
        return nullptr;
    }
    ++hits_;
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->entry;
}

bool mongrelkv_hydrated_cache::contains(const mongrelkv_hydrated_cache_key & key) const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (max_bytes_ == 0u || max_entries_ == 0u) {
        return false;
    }
    if (key.invalidation_gen != generation_) {
        return false;
    }
    return index_.find(key) != index_.end();
}

std::shared_ptr<const mongrelkv_hydrated_cache_entry> mongrelkv_hydrated_cache::lookup_hit_only(
        const mongrelkv_hydrated_cache_key & key) {
    std::lock_guard<std::mutex> lk(mutex_);
    if (max_bytes_ == 0u || max_entries_ == 0u) {
        return nullptr;
    }
    if (key.invalidation_gen != generation_) {
        return nullptr;
    }
    auto it = index_.find(key);
    if (it == index_.end()) {
        return nullptr;
    }
    ++hits_;
    lru_.splice(lru_.begin(), lru_, it->second);
    return it->second->entry;
}

bool mongrelkv_hydrated_cache::can_admit(size_t min_bytes, uint64_t expected_gen) const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (max_bytes_ == 0u || max_entries_ == 0u || min_bytes > max_bytes_) {
        return false;
    }
    if (expected_gen != 0u && expected_gen != generation_) {
        return false;
    }
    return true;
}

bool mongrelkv_hydrated_cache::can_admit(
        const mongrelkv_hydrated_cache_key & key,
        size_t min_bytes) const {
    std::lock_guard<std::mutex> lk(mutex_);
    if (max_bytes_ == 0u || max_entries_ == 0u || min_bytes > max_bytes_) {
        return false;
    }
    if (key.invalidation_gen != generation_) {
        return false;
    }
    if (index_.find(key) != index_.end()) {
        return false;
    }
    return true;
}

bool mongrelkv_hydrated_cache::insert(
        const mongrelkv_hydrated_cache_key & key,
        std::shared_ptr<const mongrelkv_hydrated_cache_entry> entry) {
    if (max_bytes_ == 0u || max_entries_ == 0u || !entry || !entry->snapshot) {
        return false;
    }
    const size_t nb = entry->nbytes;
    if (nb > max_bytes_) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mutex_);
    if (key.invalidation_gen != generation_) {
        return false;
    }
    auto it = index_.find(key);
    if (it != index_.end()) {
        cur_bytes_ -= it->second->entry->nbytes;
        lru_.erase(it->second);
        index_.erase(it);
    }
    while (!lru_.empty() && (lru_.size() >= max_entries_ || cur_bytes_ > max_bytes_ - nb)) {
        cur_bytes_ -= lru_.back().entry->nbytes;
        index_.erase(lru_.back().key);
        lru_.pop_back();
        ++evictions_;
    }
    if (lru_.size() >= max_entries_ || cur_bytes_ > max_bytes_ - nb) {
        return false;
    }
    lru_.push_front(lru_item{key, std::move(entry)});
    try {
        index_.emplace(key, lru_.begin());
    } catch (...) {
        lru_.pop_front();
        throw;
    }
    cur_bytes_ += nb;
    return true;
}

void mongrelkv_hydrated_cache::invalidate() {
    std::lock_guard<std::mutex> lk(mutex_);
    ++generation_;
    index_.clear();
    lru_.clear();
    cur_bytes_ = 0u;
}

void mongrelkv_hydrated_cache::invalidate_tenant(const std::string & tenant_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    ++generation_;
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (it->entry && it->entry->tenant_id == tenant_id) {
            cur_bytes_ -= it->entry->nbytes;
            index_.erase(it->key);
            it = lru_.erase(it);
        } else {
            ++it;
        }
    }
}

void mongrelkv_hydrated_cache::invalidate_digest(const std::string & sha256, uint32_t crc32) {
    std::lock_guard<std::mutex> lk(mutex_);
    ++generation_;
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (it->entry && it->entry->sha256 == sha256 && it->entry->crc32 == crc32) {
            cur_bytes_ -= it->entry->nbytes;
            index_.erase(it->key);
            it = lru_.erase(it);
        } else {
            ++it;
        }
    }
}

size_t mongrelkv_hydrated_cache::total_bytes() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return cur_bytes_;
}

size_t mongrelkv_hydrated_cache::entry_count() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return index_.size();
}

uint64_t mongrelkv_hydrated_cache::generation() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return generation_;
}

mongrelkv_hydrated_cache::cache_stats mongrelkv_hydrated_cache::stats() const {
    std::lock_guard<std::mutex> lk(mutex_);
    cache_stats st;
    st.entries     = index_.size();
    st.bytes       = cur_bytes_;
    st.max_bytes   = max_bytes_;
    st.max_entries = max_entries_;
    st.hits        = hits_;
    st.misses      = misses_;
    st.evictions   = evictions_;
    return st;
}

void mongrelkv_hydrated_cache::record_disabled_miss() {
    std::lock_guard<std::mutex> lk(mutex_);
    ++misses_;
}

// ---------------------------------------------------------------------------
// Confined file reader + single-pass verification + opt-in immutable path cache
// ---------------------------------------------------------------------------

static bool resolve_confined_canonical_path(
        const std::string & base_dir,
        const std::string & req_path,
        std::filesystem::path & out_target,
        std::string & out_canonical,
        std::string & err) {
    namespace fs = std::filesystem;
    if (base_dir.empty() || req_path.empty() || req_path.find('\0') != std::string::npos) {
        err = "invalid empty or NUL MongrelKV page path";
        return false;
    }
    std::error_code ec;
    const fs::path base_canon = fs::canonical(fs::path(base_dir), ec);
    if (ec || !fs::is_directory(base_canon, ec)) {
        err = "MongrelKV confined base directory does not exist";
        return false;
    }

    fs::path p(req_path);
    for (const auto & part : p) {
        if (part == "..") {
            err = "MongrelKV page path traversal ('..') is forbidden";
            return false;
        }
    }
    fs::path candidate = p.is_absolute() ? p : (base_canon / p);

    // Reject symlinks anywhere along the relative subpath under base_canon.
    fs::path walk = p.is_absolute() ? fs::path() : base_canon;
    if (p.is_absolute()) {
        const fs::path rel = candidate.lexically_relative(base_canon);
        if (rel.empty() || *rel.begin() == "..") {
            err = "MongrelKV page path escapes confined base directory";
            return false;
        }
        walk = base_canon;
        for (const auto & part : rel) {
            walk /= part;
            if (fs::is_symlink(walk, ec)) {
                err = "MongrelKV page path symlink is forbidden";
                return false;
            }
        }
    } else {
        for (const auto & part : p) {
            walk /= part;
            if (fs::is_symlink(walk, ec)) {
                err = "MongrelKV page path symlink is forbidden";
                return false;
            }
        }
    }

    const fs::path target_canon = fs::canonical(candidate, ec);
    if (ec) {
        err = "MongrelKV page file not found";
        return false;
    }
    const std::string base_str   = base_canon.string();
    const std::string target_str = target_canon.string();
    const char sep = static_cast<char>(fs::path::preferred_separator);
    const std::string prefix = (!base_str.empty() && base_str.back() == sep) ? base_str : (base_str + sep);
    if (target_str.size() <= prefix.size() || target_str.compare(0u, prefix.size(), prefix) != 0) {
        err = "MongrelKV page path escapes confined base directory";
        return false;
    }

    out_target    = target_canon;
    out_canonical = target_str;
    return true;
}

#if !defined(_WIN32)
static mongrelkv_file_identity make_file_identity_from_stat(const struct stat & st) {
    mongrelkv_file_identity id;
    id.valid = true;
    id.dev   = static_cast<uint64_t>(st.st_dev);
    id.ino   = static_cast<uint64_t>(st.st_ino);
    id.size  = static_cast<uint64_t>(st.st_size);
#if defined(__APPLE__)
    id.mtime_sec  = static_cast<int64_t>(st.st_mtimespec.tv_sec);
    id.mtime_nsec = static_cast<int64_t>(st.st_mtimespec.tv_nsec);
    id.ctime_sec  = static_cast<int64_t>(st.st_ctimespec.tv_sec);
    id.ctime_nsec = static_cast<int64_t>(st.st_ctimespec.tv_nsec);
#else
    id.mtime_sec  = static_cast<int64_t>(st.st_mtim.tv_sec);
    id.mtime_nsec = static_cast<int64_t>(st.st_mtim.tv_nsec);
    id.ctime_sec  = static_cast<int64_t>(st.st_ctim.tv_sec);
    id.ctime_nsec = static_cast<int64_t>(st.st_ctim.tv_nsec);
#endif
    return id;
}
#endif

bool mongrelkv_stat_confined_file(
        const std::string & base_dir,
        const std::string & path,
        std::string & out_canonical_path,
        mongrelkv_file_identity & out_id,
        std::string & err) {
    out_canonical_path.clear();
    out_id = {};

    std::filesystem::path target;
    if (!resolve_confined_canonical_path(base_dir, path, target, out_canonical_path, err)) {
        return false;
    }

#if !defined(_WIN32)
    int flags = O_RDONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(out_canonical_path.c_str(), flags);
    if (fd < 0) {
        err = "failed to open confined MongrelKV page file";
        return false;
    }
    struct fd_guard {
        int fd;
        ~fd_guard() noexcept {
            if (fd >= 0) {
                ::close(fd);
            }
        }
    } guard{fd};

    struct stat st = {};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        err = "MongrelKV page path must reference a regular file";
        return false;
    }
    const size_t max_blob = mongrelkv_max_blob_bytes();
    if (st.st_size <= 0 || static_cast<uint64_t>(st.st_size) > static_cast<uint64_t>(max_blob)) {
        err = "MongrelKV page file is empty or exceeds maximum blob size limit";
        return false;
    }
    out_id = make_file_identity_from_stat(st);
    return true;
#else
    err = "stat-verified file identity is unsupported on Windows";
    return false;
#endif
}

namespace {

struct io_blob_pool_entry {
    std::unique_ptr<uint8_t[]> ptr;
    size_t                     cap = 0u;
};

struct io_blob_pool_state {
    static constexpr size_t k_min_entry_bytes = 1u * 1024u * 1024u;
    static constexpr size_t k_max_entries     = 2u;

    std::mutex                                    mu;
    std::array<io_blob_pool_entry, k_max_entries> entries{};
    size_t                                        count       = 0u;
    size_t                                        total_bytes = 0u;

    static size_t budget_bytes() noexcept {
        const size_t max_blob = mongrelkv_max_blob_bytes();
        const size_t hard_cap = (sizeof(size_t) >= 8)
                ? static_cast<size_t>(1024ULL * 1024ULL * 1024ULL)
                : static_cast<size_t>(256u * 1024u * 1024u);
        return std::min(max_blob, hard_cap);
    }

    bool try_acquire(
            size_t needed,
            bool exact_only,
            size_t max_cap_limit,
            std::unique_ptr<uint8_t[]> & out_ptr,
            size_t & out_cap) noexcept {
        if (needed < k_min_entry_bytes) {
            return false;
        }
        size_t max_acceptable = needed;
        if (!exact_only) {
            const size_t slack = std::min<size_t>(needed / 8u, 16u * 1024u * 1024u);
            max_acceptable = (needed <= std::numeric_limits<size_t>::max() - slack)
                    ? (needed + slack)
                    : std::numeric_limits<size_t>::max();
            if (max_cap_limit > 0u && max_acceptable > max_cap_limit) {
                max_acceptable = max_cap_limit;
            }
        }
        if (max_acceptable < needed) {
            return false;
        }
        std::lock_guard<std::mutex> lk(mu);
        size_t best_idx = count;
        for (size_t i = 0u; i < count; ++i) {
            const size_t c = entries[i].cap;
            if (c >= needed && c <= max_acceptable) {
                if (best_idx == count || c < entries[best_idx].cap) {
                    best_idx = i;
                }
            }
        }
        if (best_idx == count) {
            return false;
        }
        out_ptr = std::move(entries[best_idx].ptr);
        out_cap = entries[best_idx].cap;
        total_bytes -= out_cap;
        for (size_t i = best_idx + 1u; i < count; ++i) {
            entries[i - 1u] = std::move(entries[i]);
        }
        entries[count - 1u] = {};
        --count;
        return true;
    }

    void recycle(std::unique_ptr<uint8_t[]> && ptr, size_t cap) noexcept {
        if (!ptr || cap < k_min_entry_bytes) {
            return;
        }
        std::array<std::unique_ptr<uint8_t[]>, k_max_entries> to_drop{};
        size_t n_drop = 0u;
        {
            std::lock_guard<std::mutex> lk(mu);
            const size_t budget = budget_bytes();
            if (cap <= budget) {
                while (count > 0u && (count >= k_max_entries || total_bytes > budget - cap)) {
                    total_bytes -= entries[0].cap;
                    to_drop[n_drop++] = std::move(entries[0].ptr);
                    for (size_t i = 1u; i < count; ++i) {
                        entries[i - 1u] = std::move(entries[i]);
                    }
                    entries[count - 1u] = {};
                    --count;
                }
                if (count < k_max_entries && total_bytes <= budget - cap) {
                    entries[count] = io_blob_pool_entry{std::move(ptr), cap};
                    ++count;
                    total_bytes += cap;
                }
            }
        }
        // Evicted buffers (`to_drop`) and any unaccepted `ptr` are destroyed outside `mu`.
    }

    void clear() noexcept {
        std::array<io_blob_pool_entry, k_max_entries> dropped{};
        {
            std::lock_guard<std::mutex> lk(mu);
            dropped.swap(entries);
            count       = 0u;
            total_bytes = 0u;
        }
        // `dropped` is destroyed outside `mu`.
    }
};

struct io_blob_pool_registry {
    std::mutex                          mu;
    std::shared_ptr<io_blob_pool_state> current;

    std::shared_ptr<io_blob_pool_state> acquire() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (!current) {
            try {
                current = std::make_shared<io_blob_pool_state>();
            } catch (...) {
                return nullptr;
            }
        }
        return current;
    }

    void retire() noexcept {
        std::shared_ptr<io_blob_pool_state> old_pool;
        {
            std::lock_guard<std::mutex> lk(mu);
            old_pool = std::move(current);
        }
        if (old_pool) {
            old_pool->clear();
            // `old_pool` is destroyed here outside `mu`; any outstanding weak_ptrs immediately expire and cannot repopulate the pool.
        }
    }
};

static io_blob_pool_registry & get_io_blob_pool_registry() noexcept {
    static io_blob_pool_registry reg;
    return reg;
}

struct computed_blob_digests {
    bool        valid    = false;
    size_t      byte_len = 0u;
    std::string sha256;
    uint32_t    crc32    = 0u;
};

// Pipelined incremental SHA-256 + slicing-by-8 CRC32 overlapping bounded chunk reads directly over the immutable destination buffer address. Always joins workers on scope exit BEFORE caller's fail_discard_guard can release backing memory.
struct read_digest_pipeline {
    static constexpr size_t k_pipe_chunk_bytes = 4u * 1024u * 1024u;

    bool                    active         = false;
    const uint8_t *         base           = nullptr;
    std::mutex              mu;
    std::condition_variable cv;
    size_t                  ready          = 0u;
    bool                    done           = false;
    bool                    aborted        = false;
    bool                    has_sha_thread = false;
    bool                    has_crc_thread = false;
    std::thread             sha_th;
    std::thread             crc_th;

    sha256_stream           inline_sha;
    uint32_t                inline_crc     = 0xFFFFFFFFu;

    std::array<uint8_t, 32> worker_sha_raw{};
    size_t                  worker_sha_hashed     = 0u;
    bool                    worker_sha_overflowed = false;
    uint32_t                worker_crc_val        = 0u;
    size_t                  worker_crc_hashed     = 0u;

    ~read_digest_pipeline() noexcept {
        if (has_sha_thread || has_crc_thread) {
            {
                std::lock_guard<std::mutex> lk(mu);
                aborted = true;
                done    = true;
            }
            cv.notify_all();
        }
        if (sha_th.joinable()) {
            sha_th.join();
        }
        if (crc_th.joinable()) {
            crc_th.join();
        }
    }

    void start(const uint8_t * buf_ptr, size_t expected_sz) noexcept {
        active = true;
        base   = buf_ptr;
        const size_t n_threads = mongrelkv_worker_threads(3u, expected_sz, 512u * 1024u);
        if (n_threads >= 2u && expected_sz >= 1u * 1024u * 1024u) {
            try {
                sha_th = std::thread([this]() noexcept {
                    sha256_stream ss;
                    size_t hashed = 0u;
                    while (true) {
                        size_t avail   = 0u;
                        bool   is_done = false;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [this, hashed]() { return aborted || ready > hashed || done; });
                            if (aborted) {
                                return;
                            }
                            avail   = ready;
                            is_done = done;
                        }
                        if (avail > hashed) {
                            ss.update(base + hashed, avail - hashed);
                            hashed = avail;
                        } else if (is_done) {
                            break;
                        }
                    }
                    worker_sha_hashed     = hashed;
                    worker_sha_overflowed = ss.overflowed;
                    if (!ss.overflowed) {
                        worker_sha_raw = ss.finish();
                    }
                });
                has_sha_thread = true;
            } catch (...) {
                has_sha_thread = false;
            }
        }
        if (has_sha_thread && n_threads >= 3u && expected_sz >= 2u * 1024u * 1024u) {
            try {
                crc_th = std::thread([this]() noexcept {
                    uint32_t cs = 0xFFFFFFFFu;
                    size_t hashed = 0u;
                    while (true) {
                        size_t avail   = 0u;
                        bool   is_done = false;
                        {
                            std::unique_lock<std::mutex> lk(mu);
                            cv.wait(lk, [this, hashed]() { return aborted || ready > hashed || done; });
                            if (aborted) {
                                return;
                            }
                            avail   = ready;
                            is_done = done;
                        }
                        if (avail > hashed) {
                            cs = crc32_update_slicing8(cs, base + hashed, avail - hashed);
                            hashed = avail;
                        } else if (is_done) {
                            break;
                        }
                    }
                    worker_crc_hashed = hashed;
                    worker_crc_val    = cs ^ 0xFFFFFFFFu;
                });
                has_crc_thread = true;
            } catch (...) {
                has_crc_thread = false;
            }
        }
    }

    void on_chunk(size_t prev_total, size_t new_total) noexcept {
        if (!active) {
            return;
        }
        const size_t got = new_total - prev_total;
        if (has_sha_thread || has_crc_thread) {
            {
                std::lock_guard<std::mutex> lk(mu);
                ready = new_total;
            }
            if (has_sha_thread && has_crc_thread) {
                cv.notify_all();
            } else {
                cv.notify_one();
            }
        }
        if (!has_sha_thread) {
            inline_sha.update(base + prev_total, got);
        }
        if (!has_crc_thread) {
            inline_crc = crc32_update_slicing8(inline_crc, base + prev_total, got);
        }
    }

    void signal_eof() noexcept {
        if (!active) {
            return;
        }
        if (has_sha_thread || has_crc_thread) {
            {
                std::lock_guard<std::mutex> lk(mu);
                done = true;
            }
            cv.notify_all();
        }
    }

    bool finish_and_extract(size_t total_bytes, computed_blob_digests & out) {
        out = {};
        if (!active) {
            return false;
        }
        signal_eof();
        if (sha_th.joinable()) {
            sha_th.join();
        }
        if (crc_th.joinable()) {
            crc_th.join();
        }
        const bool sha_overflowed = has_sha_thread ? worker_sha_overflowed : inline_sha.overflowed;
        if (sha_overflowed) {
            return false;
        }
        if (has_sha_thread && worker_sha_hashed != total_bytes) {
            return false;
        }
        if (has_crc_thread && worker_crc_hashed != total_bytes) {
            return false;
        }
        const std::array<uint8_t, 32> sha_raw = has_sha_thread ? worker_sha_raw : inline_sha.finish();
        const uint32_t crc_val = has_crc_thread ? worker_crc_val : (inline_crc ^ 0xFFFFFFFFu);
        out.sha256   = sha256_digest_to_hex(sha_raw);
        out.crc32    = crc_val;
        out.byte_len = total_bytes;
        out.valid    = true;
        return true;
    }
};

template <typename AllocFn, typename DataFn, typename CommitFn, typename ClearFn, typename DiscardFn>
bool read_confined_file_direct(
        const std::string & base_dir,
        const std::string & path,
        std::string & out_canonical_path,
        std::string & err,
        mongrelkv_file_identity * out_identity,
        computed_blob_digests * out_digests,
        AllocFn && buf_alloc,
        DataFn && buf_data,
        CommitFn && buf_commit,
        ClearFn && buf_clear,
        DiscardFn && buf_discard) {
    buf_clear();
    out_canonical_path.clear();
    if (out_identity) {
        *out_identity = {};
    }
    if (out_digests) {
        *out_digests = {};
    }

    std::filesystem::path target;
    if (!resolve_confined_canonical_path(base_dir, path, target, out_canonical_path, err)) {
        return false;
    }

    constexpr size_t k_max_read_chunk = 128u * 1024u * 1024u; // <= INT_MAX & Linux 0x7ffff000 read(2) cap
    const size_t chunk_cap = out_digests ? read_digest_pipeline::k_pipe_chunk_bytes : k_max_read_chunk;

    // Declared BEFORE `pipe` so `pipe` ALWAYS joins worker threads before `buf_discard()` can run.
    struct fail_discard_guard {
        DiscardFn & discard_fn;
        bool        armed = true;
        ~fail_discard_guard() noexcept {
            if (armed) {
                discard_fn();
            }
        }
    } discard_guard{buf_discard};

#if !defined(_WIN32)
    int flags = O_RDONLY | O_NOFOLLOW;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    const int fd = ::open(out_canonical_path.c_str(), flags);
    if (fd < 0) {
        err = "failed to open confined MongrelKV page file";
        return false;
    }
    struct fd_guard {
        int fd;
        ~fd_guard() noexcept {
            if (fd >= 0) {
                ::close(fd);
            }
        }
    } guard{fd};

    struct stat st_pre = {};
    if (::fstat(fd, &st_pre) != 0 || !S_ISREG(st_pre.st_mode)) {
        err = "MongrelKV page path must reference a regular file";
        return false;
    }
    const size_t max_blob = mongrelkv_max_blob_bytes();
    if (st_pre.st_size <= 0 || static_cast<uint64_t>(st_pre.st_size) > static_cast<uint64_t>(max_blob)) {
        err = "MongrelKV page file is empty or exceeds maximum blob size limit";
        return false;
    }
    const mongrelkv_file_identity id_pre = make_file_identity_from_stat(st_pre);
    const size_t expected_sz = static_cast<size_t>(st_pre.st_size);

    if (!buf_alloc(expected_sz, max_blob)) {
        err = "out of memory allocating confined MongrelKV page buffer";
        return false;
    }

    read_digest_pipeline pipe;
    if (out_digests) {
        pipe.start(buf_data(), expected_sz);
    }

    const size_t fail_after_bytes = g_read_fail_after_bytes_override.load(std::memory_order_relaxed);
    size_t total = 0u;
    while (total < expected_sz) {
        const size_t req = std::min(expected_sz - total, chunk_cap);
        const ssize_t n = ::read(fd, buf_data() + total, req);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = "I/O error reading confined MongrelKV page file";
            return false;
        }
        if (n == 0) {
            err = "short read on confined MongrelKV page file";
            return false;
        }
        const size_t prev_total = total;
        total += static_cast<size_t>(n);
        if (out_digests) {
            pipe.on_chunk(prev_total, total);
        }
        if (fail_after_bytes > 0u && total >= fail_after_bytes) {
            err = "injected I/O error reading confined MongrelKV page file";
            return false;
        }
    }

    if (out_digests) {
        pipe.signal_eof();
    }

    // Fail closed if the file grew concurrently beyond st_pre.st_size.
    while (true) {
        uint8_t extra_byte = 0u;
        const ssize_t n = ::read(fd, &extra_byte, 1u);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = "I/O error reading confined MongrelKV page file";
            return false;
        }
        if (n > 0) {
            err = "MongrelKV page file grew during read";
            return false;
        }
        break;
    }

    if (out_digests) {
        if (!pipe.finish_and_extract(total, *out_digests)) {
            err = "failed to compute confined MongrelKV page digests";
            return false;
        }
    }

    buf_commit(total);
    if (out_identity) {
        struct stat st_post = {};
        if (::fstat(fd, &st_post) == 0 && S_ISREG(st_post.st_mode)) {
            const mongrelkv_file_identity id_post = make_file_identity_from_stat(st_post);
            if (id_pre == id_post && static_cast<uint64_t>(total) == id_post.size) {
                *out_identity = id_post;
            }
        }
    }
    discard_guard.armed = false;
    return true;
#else
    std::error_code ec;
    if (!std::filesystem::is_regular_file(target, ec) || std::filesystem::is_symlink(target, ec)) {
        err = "MongrelKV page path must reference a regular non-symlink file";
        return false;
    }
    const size_t max_blob = mongrelkv_max_blob_bytes();
    const auto fsz = std::filesystem::file_size(target, ec);
    if (ec || fsz == 0u || static_cast<uint64_t>(fsz) > static_cast<uint64_t>(max_blob)) {
        err = "MongrelKV page file is empty or exceeds maximum blob size limit";
        return false;
    }
    std::FILE * fp = ::_wfopen(target.c_str(), L"rb");
    if (!fp) {
        err = "failed to open confined MongrelKV page file";
        return false;
    }
    struct file_guard {
        std::FILE * fp;
        ~file_guard() noexcept {
            if (fp) {
                std::fclose(fp);
            }
        }
    } guard{fp};
    // Bypass stdio intermediate buffering so fread writes directly into the destination buffer.
    (void) std::setvbuf(fp, nullptr, _IONBF, 0u);

    const size_t expected_sz = static_cast<size_t>(fsz);
    if (!buf_alloc(expected_sz, max_blob)) {
        err = "out of memory allocating confined MongrelKV page buffer";
        return false;
    }

    read_digest_pipeline pipe;
    if (out_digests) {
        pipe.start(buf_data(), expected_sz);
    }

    const size_t fail_after_bytes = g_read_fail_after_bytes_override.load(std::memory_order_relaxed);
    size_t total = 0u;
    while (total < expected_sz) {
        const size_t req = std::min(expected_sz - total, chunk_cap);
        const size_t got = std::fread(buf_data() + total, 1u, req, fp);
        if (std::ferror(fp)) {
            err = "I/O error reading confined MongrelKV page file";
            return false;
        }
        if (got == 0u) {
            err = "short read on confined MongrelKV page file";
            return false;
        }
        const size_t prev_total = total;
        total += got;
        if (out_digests) {
            pipe.on_chunk(prev_total, total);
        }
        if (fail_after_bytes > 0u && total >= fail_after_bytes) {
            err = "injected I/O error reading confined MongrelKV page file";
            return false;
        }
    }

    if (out_digests) {
        pipe.signal_eof();
    }

    uint8_t extra_byte = 0u;
    const size_t extra_got = std::fread(&extra_byte, 1u, 1u, fp);
    if (std::ferror(fp)) {
        err = "I/O error reading confined MongrelKV page file";
        return false;
    }
    if (extra_got > 0u) {
        err = "MongrelKV page file grew during read";
        return false;
    }
    if (!std::feof(fp)) {
        err = "unexpected read state probing EOF on confined MongrelKV page file";
        return false;
    }

    if (out_digests) {
        if (!pipe.finish_and_extract(total, *out_digests)) {
            err = "failed to compute confined MongrelKV page digests";
            return false;
        }
    }

    buf_commit(total);
    discard_guard.armed = false;
    return true;
#endif
}

} // namespace

struct mongrelkv_byte_buf_io_access {
    static bool allocate_for_io(
            mongrelkv_byte_buf & buf,
            size_t n,
            bool exact_only,
            size_t max_cap_limit) noexcept {
        buf.clear();
        if (n == 0u) {
            return true;
        }
        if (n >= io_blob_pool_state::k_min_entry_bytes) {
            auto pool = get_io_blob_pool_registry().acquire();
            std::unique_ptr<uint8_t[]> ptr;
            size_t cap = 0u;
            if (pool && pool->try_acquire(n, exact_only, max_cap_limit, ptr, cap)) {
                buf.raw_           = std::move(ptr);
                buf.raw_size_      = 0u;
                buf.raw_cap_       = cap;
                buf.pool_eligible_ = true;
                buf.was_reused_    = true;
                buf.pool_ref_      = pool;
                return true;
            }
            std::unique_ptr<uint8_t[]> fresh(new (std::nothrow) uint8_t[n]);
            if (!fresh) {
                return false;
            }
            buf.raw_           = std::move(fresh);
            buf.raw_size_      = 0u;
            buf.raw_cap_       = n;
            buf.was_reused_    = false;
            buf.pool_eligible_ = (pool != nullptr);
            if (pool) {
                buf.pool_ref_ = pool;
            }
            return true;
        }
        std::unique_ptr<uint8_t[]> fresh(new (std::nothrow) uint8_t[n]);
        if (!fresh) {
            return false;
        }
        buf.raw_           = std::move(fresh);
        buf.raw_size_      = 0u;
        buf.raw_cap_       = n;
        buf.pool_eligible_ = false;
        buf.was_reused_    = false;
        buf.pool_ref_.reset();
        return true;
    }

    static bool copy_into_uninit_raw(mongrelkv_byte_buf & buf, const uint8_t * src, size_t n) noexcept {
        buf.clear();
        if (n == 0u) {
            return true;
        }
        if (!src) {
            return false;
        }
        std::unique_ptr<uint8_t[]> fresh(new (std::nothrow) uint8_t[n]);
        if (!fresh) {
            return false;
        }
        std::memcpy(fresh.get(), src, n);
        buf.raw_           = std::move(fresh);
        buf.raw_size_      = n;
        buf.raw_cap_       = n;
        buf.pool_eligible_ = false;
        buf.was_reused_    = false;
        buf.pool_ref_.reset();
        return true;
    }

    static void adopt_owned_raw(
            mongrelkv_byte_buf & buf,
            std::unique_ptr<uint8_t[]> && raw,
            size_t n) noexcept {
        buf.clear();
        if (raw && n > 0u) {
            buf.raw_           = std::move(raw);
            buf.raw_size_      = n;
            buf.raw_cap_       = n;
            buf.pool_eligible_ = false;
            buf.was_reused_    = false;
            buf.pool_ref_.reset();
        }
    }

    static uint8_t * mutable_data(mongrelkv_byte_buf & buf) noexcept {
        if (buf.raw_) {
            return buf.raw_.get();
        }
        if (buf.vec_ && !buf.vec_->empty()) {
            return buf.vec_->data();
        }
        if (buf.str_ && !buf.str_->empty()) {
            return reinterpret_cast<uint8_t *>(&(*buf.str_)[0]);
        }
        return nullptr;
    }

    static void commit_io(mongrelkv_byte_buf & buf, size_t n) noexcept {
        if (buf.raw_) {
            const size_t eff = std::min(n, buf.raw_cap_);
            if (buf.was_reused_ && eff < buf.raw_cap_) {
                std::memset(buf.raw_.get() + eff, 0, buf.raw_cap_ - eff);
            }
            buf.raw_size_   = eff;
            buf.was_reused_ = false;
        } else if (buf.vec_ && n < buf.vec_->size()) {
            buf.vec_->resize(n);
        } else if (buf.str_ && n < buf.str_->size()) {
            buf.str_->resize(n);
        }
    }

    static void discard(mongrelkv_byte_buf & buf) noexcept {
        buf.raw_.reset();
        buf.raw_size_      = 0u;
        buf.raw_cap_       = 0u;
        buf.pool_eligible_ = false;
        buf.was_reused_    = false;
        buf.pool_ref_.reset();
        buf.vec_.reset();
        buf.str_.reset();
    }
};

bool mongrelkv_decode_base64_to_buf(
        std::string & b64_inout,
        size_t max_blob_bytes,
        mongrelkv_byte_buf & out_buf,
        std::string & err) {
    out_buf.clear();
    size_t expected_decoded = 0u;
    if (!mongrelkv_validate_canonical_base64(
            b64_inout.data(), b64_inout.size(), max_blob_bytes, expected_decoded, err)) {
        return false;
    }
    std::unique_ptr<uint8_t[]> raw(new (std::nothrow) uint8_t[expected_decoded]);
    if (!raw) {
        err = "out of memory allocating decoded base64 blob";
        return false;
    }
    uint8_t * end_ptr = nullptr;
    try {
        end_ptr = base64::decode(
                b64_inout.data(),
                b64_inout.data() + b64_inout.size(),
                raw.get(),
                base64::alphabet::auto_,
                base64::decoding_behavior::moderate);
    } catch (const std::exception &) {
        err = "invalid base64 payload";
        return false;
    }
    const size_t written = static_cast<size_t>(end_ptr - raw.get());
    if (written != expected_decoded) {
        err = "invalid base64 payload (decoded size mismatch)";
        return false;
    }
    // Release encoded base64 string capacity immediately so only exact decoded bytes are retained.
    std::string().swap(b64_inout);
    mongrelkv_byte_buf_io_access::adopt_owned_raw(out_buf, std::move(raw), written);
    return true;
}

mongrelkv_byte_buf::~mongrelkv_byte_buf() {
    release_raw_to_pool();
}

mongrelkv_byte_buf::mongrelkv_byte_buf(mongrelkv_byte_buf && other) noexcept
    : raw_(std::move(other.raw_)),
      raw_size_(other.raw_size_),
      raw_cap_(other.raw_cap_),
      pool_eligible_(other.pool_eligible_),
      was_reused_(other.was_reused_),
      pool_ref_(std::move(other.pool_ref_)),
      vec_(std::move(other.vec_)),
      str_(std::move(other.str_)) {
    other.raw_size_      = 0u;
    other.raw_cap_       = 0u;
    other.pool_eligible_ = false;
    other.was_reused_    = false;
    other.pool_ref_.reset();
    other.vec_.reset();
    other.str_.reset();
}

mongrelkv_byte_buf & mongrelkv_byte_buf::operator=(mongrelkv_byte_buf && other) noexcept {
    if (this == &other) {
        return *this;
    }
    release_raw_to_pool();
    raw_           = std::move(other.raw_);
    raw_size_      = other.raw_size_;
    raw_cap_       = other.raw_cap_;
    pool_eligible_ = other.pool_eligible_;
    was_reused_    = other.was_reused_;
    pool_ref_      = std::move(other.pool_ref_);
    vec_           = std::move(other.vec_);
    str_           = std::move(other.str_);
    other.raw_size_      = 0u;
    other.raw_cap_       = 0u;
    other.pool_eligible_ = false;
    other.was_reused_    = false;
    other.pool_ref_.reset();
    other.vec_.reset();
    other.str_.reset();
    return *this;
}

mongrelkv_byte_buf::mongrelkv_byte_buf(const mongrelkv_byte_buf & other) {
    const size_t n = other.size();
    if (n > 0u) {
        raw_.reset(new uint8_t[n]);
        std::memcpy(raw_.get(), other.data(), n);
        raw_size_ = n;
        raw_cap_  = n;
    }
}

mongrelkv_byte_buf & mongrelkv_byte_buf::operator=(const mongrelkv_byte_buf & other) {
    if (this == &other) {
        return *this;
    }
    const size_t n = other.size();
    std::unique_ptr<uint8_t[]> next;
    if (n > 0u) {
        next.reset(new uint8_t[n]);
        std::memcpy(next.get(), other.data(), n);
    }
    release_raw_to_pool();
    raw_           = std::move(next);
    raw_size_      = n;
    raw_cap_       = n;
    pool_eligible_ = false;
    was_reused_    = false;
    pool_ref_.reset();
    vec_.reset();
    str_.reset();
    return *this;
}

mongrelkv_byte_buf::mongrelkv_byte_buf(std::vector<uint8_t> && vec) noexcept {
    if (!vec.empty()) {
        vec_.emplace(std::move(vec));
    }
}

mongrelkv_byte_buf & mongrelkv_byte_buf::operator=(std::vector<uint8_t> && vec) noexcept {
    release_raw_to_pool();
    raw_.reset();
    raw_size_      = 0u;
    raw_cap_       = 0u;
    pool_eligible_ = false;
    was_reused_    = false;
    pool_ref_.reset();
    str_.reset();
    if (!vec.empty()) {
        if (vec_.has_value()) {
            *vec_ = std::move(vec);
        } else {
            vec_.emplace(std::move(vec));
        }
    } else {
        vec_.reset();
    }
    return *this;
}

mongrelkv_byte_buf::mongrelkv_byte_buf(std::string && str) noexcept {
    if (!str.empty()) {
        str_.emplace(std::move(str));
    }
}

mongrelkv_byte_buf & mongrelkv_byte_buf::operator=(std::string && str) noexcept {
    release_raw_to_pool();
    raw_.reset();
    raw_size_      = 0u;
    raw_cap_       = 0u;
    pool_eligible_ = false;
    was_reused_    = false;
    pool_ref_.reset();
    vec_.reset();
    if (!str.empty()) {
        if (str_.has_value()) {
            *str_ = std::move(str);
        } else {
            str_.emplace(std::move(str));
        }
    } else {
        str_.reset();
    }
    return *this;
}

void mongrelkv_byte_buf::release_raw_to_pool() noexcept {
    if (raw_ && pool_eligible_) {
        if (auto sp = std::static_pointer_cast<io_blob_pool_state>(pool_ref_.lock())) {
            sp->recycle(std::move(raw_), raw_cap_);
        }
    }
}

void mongrelkv_byte_buf::clear() noexcept {
    release_raw_to_pool();
    raw_.reset();
    raw_size_      = 0u;
    raw_cap_       = 0u;
    pool_eligible_ = false;
    was_reused_    = false;
    pool_ref_.reset();
    vec_.reset();
    str_.reset();
}

void mongrelkv_release_io_blob_pool() noexcept {
    get_io_blob_pool_registry().retire();
}

namespace {

static uint8_t * byte_buf_encode_target_allocate(void * ctx, size_t total_bytes, size_t max_blob, std::string & err) {
    auto * buf = static_cast<mongrelkv_byte_buf *>(ctx);
    if (!mongrelkv_byte_buf_io_access::allocate_for_io(*buf, total_bytes, /*exact_only=*/false, max_blob)) {
        err = "out of memory allocating encoded MongrelKV blob";
        return nullptr;
    }
    return total_bytes > 0u ? mongrelkv_byte_buf_io_access::mutable_data(*buf) : nullptr;
}

static void byte_buf_encode_target_commit(void * ctx, size_t total_bytes) noexcept {
    mongrelkv_byte_buf_io_access::commit_io(*static_cast<mongrelkv_byte_buf *>(ctx), total_bytes);
}

static void byte_buf_encode_target_abort(void * ctx) noexcept {
    static_cast<mongrelkv_byte_buf *>(ctx)->clear();
}

static encode_out_target make_byte_buf_encode_target(mongrelkv_byte_buf & out_blob) noexcept {
    return encode_out_target{
        &byte_buf_encode_target_allocate,
        &byte_buf_encode_target_commit,
        &byte_buf_encode_target_abort,
        &out_blob
    };
}

static std::atomic<int64_t> g_capture_workspace_pool_bytes_override{-1};

struct capture_f32_pool_entry {
    std::unique_ptr<float[]> ptr;
    size_t                   cap_elems = 0u;
};

struct capture_f32_pool_state {
    static constexpr size_t k_min_entry_bytes = 1u * 1024u * 1024u;
    static constexpr size_t k_max_entries     = 2u;

    std::mutex                                        mu;
    std::array<capture_f32_pool_entry, k_max_entries> entries{};
    size_t                                            count       = 0u;
    size_t                                            total_bytes = 0u;
    bool                                              retired     = false;

    static size_t budget_bytes() noexcept {
        // Conservative default cap (4 GiB on 64-bit, 256 MiB on 32-bit) keeps idle retention bounded by active decoded limits while covering 2.26 GiB Qwen3 8K workspaces; explicit env/override can raise up to MONGRELKV_HARD_MAX_DECODED_BYTES (8 GiB on 64-bit / 256 MiB on 32-bit).
        const size_t default_cap = (sizeof(size_t) >= 8)
                ? static_cast<size_t>(4096ULL * 1024ULL * 1024ULL)
                : static_cast<size_t>(256u * 1024u * 1024u);
        const size_t hard_cap = MONGRELKV_HARD_MAX_DECODED_BYTES;
        const int64_t ov = g_capture_workspace_pool_bytes_override.load(std::memory_order_acquire);
        if (ov >= 0) {
            const uint64_t uov = static_cast<uint64_t>(ov);
            return uov >= static_cast<uint64_t>(hard_cap) ? hard_cap : static_cast<size_t>(uov);
        }
        const size_t def_budget = std::min(mongrelkv_max_decoded_bytes(), default_cap);
        return mongrelkv_parse_capture_workspace_bytes_env(
                std::getenv("LLAMA_MONGRELKV_CAPTURE_WORKSPACE_BYTES"), def_budget, hard_cap);
    }

    bool try_acquire(
            size_t needed_elems,
            size_t budget,
            std::unique_ptr<float[]> & out_ptr,
            size_t & out_cap_elems) noexcept {
        if (needed_elems == 0u || needed_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
            return false;
        }
        const size_t needed_bytes = needed_elems * sizeof(float);
        if (needed_bytes < k_min_entry_bytes || budget == 0u || needed_bytes > budget) {
            return false;
        }
        const size_t slack_elems = std::min<size_t>(
                needed_elems / 4u, (64u * 1024u * 1024u) / sizeof(float));
        const size_t budget_elems = budget / sizeof(float);
        size_t max_accept_elems = (needed_elems <= std::numeric_limits<size_t>::max() - slack_elems)
                ? (needed_elems + slack_elems)
                : std::numeric_limits<size_t>::max();
        if (max_accept_elems > budget_elems) {
            max_accept_elems = budget_elems;
        }
        if (max_accept_elems < needed_elems) {
            return false;
        }

        std::lock_guard<std::mutex> lk(mu);
        if (retired) {
            return false;
        }
        size_t best_idx = count;
        for (size_t i = 0u; i < count; ++i) {
            const size_t c = entries[i].cap_elems;
            if (c >= needed_elems && c <= max_accept_elems) {
                if (best_idx == count || c < entries[best_idx].cap_elems) {
                    best_idx = i;
                }
            }
        }
        if (best_idx == count) {
            return false;
        }
        out_ptr       = std::move(entries[best_idx].ptr);
        out_cap_elems = entries[best_idx].cap_elems;
        total_bytes  -= out_cap_elems * sizeof(float);
        for (size_t i = best_idx + 1u; i < count; ++i) {
            entries[i - 1u] = std::move(entries[i]);
        }
        entries[count - 1u] = {};
        --count;
        return true;
    }

    void recycle(std::unique_ptr<float[]> && ptr, size_t cap_elems) noexcept {
        if (!ptr || cap_elems == 0u || cap_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
            return;
        }
        const size_t cap_bytes = cap_elems * sizeof(float);
        if (cap_bytes < k_min_entry_bytes) {
            return;
        }
        std::array<std::unique_ptr<float[]>, k_max_entries> to_drop{};
        size_t n_drop = 0u;
        {
            std::lock_guard<std::mutex> lk(mu);
            if (!retired) {
                const size_t budget = budget_bytes();
                if (cap_bytes <= budget) {
                    while (count > 0u && (count >= k_max_entries || total_bytes > budget - cap_bytes)) {
                        total_bytes -= entries[0].cap_elems * sizeof(float);
                        to_drop[n_drop++] = std::move(entries[0].ptr);
                        for (size_t i = 1u; i < count; ++i) {
                            entries[i - 1u] = std::move(entries[i]);
                        }
                        entries[count - 1u] = {};
                        --count;
                    }
                    if (count < k_max_entries && total_bytes <= budget - cap_bytes) {
                        entries[count] = capture_f32_pool_entry{std::move(ptr), cap_elems};
                        ++count;
                        total_bytes += cap_bytes;
                    }
                }
            }
        }
        // Evicted buffers (`to_drop`) and any unaccepted/post-retirement `ptr` are destroyed outside `mu`.
    }

    void retire() noexcept {
        std::array<capture_f32_pool_entry, k_max_entries> dropped{};
        {
            std::lock_guard<std::mutex> lk(mu);
            retired = true;
            dropped.swap(entries);
            count       = 0u;
            total_bytes = 0u;
        }
        // `dropped` is destroyed outside `mu`.
    }
};

struct capture_f32_pool_registry {
    std::mutex                             mu;
    std::shared_ptr<capture_f32_pool_state> current;
    std::atomic<uint64_t>                  acquisitions{0u};
    std::atomic<uint64_t>                  reuses{0u};
    std::atomic<uint64_t>                  fresh_allocs{0u};

    std::shared_ptr<capture_f32_pool_state> acquire() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (!current) {
            try {
                current = std::make_shared<capture_f32_pool_state>();
            } catch (...) {
                return nullptr;
            }
        }
        return current;
    }

    std::shared_ptr<capture_f32_pool_state> peek() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        return current;
    }

    void retire() noexcept {
        std::shared_ptr<capture_f32_pool_state> old_pool;
        {
            std::lock_guard<std::mutex> lk(mu);
            old_pool = std::move(current);
        }
        if (old_pool) {
            old_pool->retire();
        }
    }
};

static capture_f32_pool_registry & get_capture_f32_pool_registry() noexcept {
    static capture_f32_pool_registry reg;
    return reg;
}

// Move-only uninitialized FP32 workspace slab with bounded thread-safe pooling.
// Eliminates upfront zero-fill of multi-hundred-MiB/multi-GiB staging vectors during extraction.
class capture_f32_buf {
public:
    capture_f32_buf() = default;
    ~capture_f32_buf() noexcept { clear(); }

    capture_f32_buf(const capture_f32_buf &) = delete;
    capture_f32_buf & operator=(const capture_f32_buf &) = delete;

    capture_f32_buf(capture_f32_buf && other) noexcept
        : ptr_(std::move(other.ptr_)),
          size_elems_(other.size_elems_),
          cap_elems_(other.cap_elems_),
          pool_eligible_(other.pool_eligible_),
          pool_ref_(std::move(other.pool_ref_)) {
        other.size_elems_    = 0u;
        other.cap_elems_     = 0u;
        other.pool_eligible_ = false;
    }

    capture_f32_buf & operator=(capture_f32_buf && other) noexcept {
        if (this != &other) {
            clear();
            ptr_                 = std::move(other.ptr_);
            size_elems_          = other.size_elems_;
            cap_elems_           = other.cap_elems_;
            pool_eligible_       = other.pool_eligible_;
            pool_ref_            = std::move(other.pool_ref_);
            other.size_elems_    = 0u;
            other.cap_elems_     = 0u;
            other.pool_eligible_ = false;
        }
        return *this;
    }

    bool allocate(size_t n_elems) noexcept {
        clear();
        if (n_elems == 0u) {
            return true;
        }
        if (n_elems > std::numeric_limits<size_t>::max() / sizeof(float)) {
            return false;
        }
        const size_t n_bytes = n_elems * sizeof(float);
        auto & reg = get_capture_f32_pool_registry();
        reg.acquisitions.fetch_add(1u, std::memory_order_relaxed);

        const size_t budget = capture_f32_pool_state::budget_bytes();
        if (n_bytes >= capture_f32_pool_state::k_min_entry_bytes && budget > 0u && n_bytes <= budget) {
            auto pool = reg.acquire();
            std::unique_ptr<float[]> recycled;
            size_t cap = 0u;
            if (pool && pool->try_acquire(n_elems, budget, recycled, cap)) {
                ptr_           = std::move(recycled);
                size_elems_    = n_elems;
                cap_elems_     = cap;
                pool_eligible_ = true;
                pool_ref_      = pool;
                reg.reuses.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
            std::unique_ptr<float[]> fresh(new (std::nothrow) float[n_elems]);
            if (!fresh) {
                return false;
            }
            ptr_           = std::move(fresh);
            size_elems_    = n_elems;
            cap_elems_     = n_elems;
            pool_eligible_ = (pool != nullptr);
            if (pool) {
                pool_ref_ = pool;
            }
            reg.fresh_allocs.fetch_add(1u, std::memory_order_relaxed);
            return true;
        }

        std::unique_ptr<float[]> fresh(new (std::nothrow) float[n_elems]);
        if (!fresh) {
            return false;
        }
        ptr_           = std::move(fresh);
        size_elems_    = n_elems;
        cap_elems_     = n_elems;
        pool_eligible_ = false;
        pool_ref_.reset();
        reg.fresh_allocs.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    void clear() noexcept {
        if (ptr_ && pool_eligible_) {
            if (auto pool = pool_ref_.lock()) {
                pool->recycle(std::move(ptr_), cap_elems_);
            }
        }
        ptr_.reset();
        size_elems_    = 0u;
        cap_elems_     = 0u;
        pool_eligible_ = false;
        pool_ref_.reset();
    }

    float * data() noexcept { return ptr_.get(); }
    const float * data() const noexcept { return ptr_.get(); }
    size_t size() const noexcept { return size_elems_; }

private:
    std::unique_ptr<float[]>               ptr_;
    size_t                                 size_elems_    = 0u;
    size_t                                 cap_elems_     = 0u;
    bool                                   pool_eligible_ = false;
    std::weak_ptr<capture_f32_pool_state>  pool_ref_;
};

} // namespace

size_t mongrelkv_parse_capture_workspace_bytes_env(const char * raw, size_t default_bytes, size_t hard_cap) noexcept {
    if (!raw || *raw == '\0') {
        return default_bytes;
    }
    size_t val = 0u;
    bool saturated = false;
    for (const unsigned char * p = reinterpret_cast<const unsigned char *>(raw); *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') {
            return default_bytes;
        }
        if (!saturated) {
            const size_t d = static_cast<size_t>(*p - '0');
            if (val > (hard_cap - d) / 10u) {
                val       = hard_cap;
                saturated = true;
            } else {
                val = val * 10u + d;
            }
        }
    }
    return val;
}

size_t mongrelkv_capture_workspace_pool_budget_bytes() noexcept {
    return capture_f32_pool_state::budget_bytes();
}

void mongrelkv_release_capture_workspace_pool() noexcept {
    get_capture_f32_pool_registry().retire();
}

void mongrelkv_set_capture_workspace_pool_bytes_override(int64_t max_bytes) noexcept {
    g_capture_workspace_pool_bytes_override.store(max_bytes < 0 ? -1 : max_bytes, std::memory_order_release);
    mongrelkv_release_capture_workspace_pool();
}

mongrelkv_capture_workspace_stats mongrelkv_get_capture_workspace_stats() noexcept {
    mongrelkv_capture_workspace_stats st;
    auto & reg = get_capture_f32_pool_registry();
    st.acquisitions = reg.acquisitions.load(std::memory_order_relaxed);
    st.reuses       = reg.reuses.load(std::memory_order_relaxed);
    st.fresh_allocs = reg.fresh_allocs.load(std::memory_order_relaxed);
    if (auto pool = reg.peek()) {
        std::lock_guard<std::mutex> lk(pool->mu);
        if (!pool->retired) {
            st.pooled_entries = pool->count;
            st.pooled_bytes   = pool->total_bytes;
        }
    }
    return st;
}

bool mongrelkv_chsp_encode(
        const mongrelkv_chsp_encode_input & inp,
        mongrelkv_byte_buf & out_blob,
        std::string & err) {
    encode_out_target target = make_byte_buf_encode_target(out_blob);
    encode_out_guard  guard{target, false};
    const chsp_encode_views v = make_chsp_encode_views(inp);
    const bool ok = chsp_encode_views_impl(v, target, err);
    guard.committed = ok;
    return ok;
}

bool mongrelkv_mhsp_encode(
        const mongrelkv_mhsp_encode_input & inp,
        mongrelkv_byte_buf & out_blob,
        std::string & err) {
    encode_out_target target = make_byte_buf_encode_target(out_blob);
    encode_out_guard  guard{target, false};
    const mhsp_encode_views v = make_mhsp_encode_views(inp);
    const bool ok = mhsp_encode_views_impl(v, target, err);
    guard.committed = ok;
    return ok;
}

bool mongrelkv_encode_v2(
        uint8_t scope_id,
        uint16_t n_kv_heads,
        uint32_t n_tokens,
        const std::vector<mongrelkv_layer_encode_input> & layers,
        mongrelkv_byte_buf & out_blob,
        std::string & err) {
    return encode_v2_impl(scope_id, n_kv_heads, n_tokens, layers, make_byte_buf_encode_target(out_blob), err);
}

namespace {

bool read_confined_file_byte_buf_ex(
        const std::string & base_dir,
        const std::string & path,
        bool exact_capacity,
        mongrelkv_byte_buf & out_blob,
        std::string & out_canonical_path,
        std::string & err,
        mongrelkv_file_identity * out_identity,
        computed_blob_digests * out_digests = nullptr) {
    return read_confined_file_direct(
            base_dir,
            path,
            out_canonical_path,
            err,
            out_identity,
            out_digests,
            [&](size_t expected_sz, size_t max_blob) -> bool {
                return mongrelkv_byte_buf_io_access::allocate_for_io(
                        out_blob, expected_sz, exact_capacity, max_blob);
            },
            [&]() -> uint8_t * { return mongrelkv_byte_buf_io_access::mutable_data(out_blob); },
            [&](size_t total) { mongrelkv_byte_buf_io_access::commit_io(out_blob, total); },
            [&]() { out_blob.clear(); },
            [&]() { mongrelkv_byte_buf_io_access::discard(out_blob); });
}

} // namespace

bool mongrelkv_read_confined_file(
        const std::string & base_dir,
        const std::string & path,
        mongrelkv_byte_buf & out_blob,
        std::string & out_canonical_path,
        std::string & err,
        mongrelkv_file_identity * out_identity) {
    return read_confined_file_byte_buf_ex(
            base_dir, path, /*exact_capacity=*/false, out_blob, out_canonical_path, err, out_identity, nullptr);
}

bool mongrelkv_read_confined_file(
        const std::string & base_dir,
        const std::string & path,
        std::vector<uint8_t> & out_blob,
        std::string & out_canonical_path,
        std::string & err,
        mongrelkv_file_identity * out_identity) {
    return read_confined_file_direct(
            base_dir,
            path,
            out_canonical_path,
            err,
            out_identity,
            nullptr,
            [&](size_t expected_sz, size_t /*max_blob*/) -> bool {
                try {
                    out_blob.resize(expected_sz);
                    return true;
                } catch (const std::bad_alloc &) {
                    out_blob.clear();
                    return false;
                }
            },
            [&]() -> uint8_t * { return out_blob.data(); },
            [&](size_t total) { out_blob.resize(total); },
            [&]() { out_blob.clear(); },
            [&]() { out_blob.clear(); });
}

mongrelkv_path_meta_cache::mongrelkv_path_meta_cache(size_t max_entries)
    : max_entries_(max_entries) {}

bool mongrelkv_path_meta_cache::lookup(
        const std::string & tenant_id,
        const std::string & canonical_path,
        const std::string & model_geom_fp,
        const mongrelkv_file_identity * current_file_id,
        bool allow_skip_stat,
        mongrelkv_path_meta_entry & out_entry) {
    out_entry = {};
    if (max_entries_ == 0u) {
        return false;
    }
    if (!allow_skip_stat && (!current_file_id || !current_file_id->valid)) {
        return false;
    }
    std::lock_guard<std::mutex> lk(mutex_);
    meta_key key{tenant_id, canonical_path, model_geom_fp};
    auto it = index_.find(key);
    if (it == index_.end()) {
        return false;
    }
    if (!allow_skip_stat) {
        if (it->second->entry.file_id != *current_file_id) {
            // Fail-closed eviction of stale metadata on any stat identity mismatch.
            lru_.erase(it->second);
            index_.erase(it);
            return false;
        }
    }
    lru_.splice(lru_.begin(), lru_, it->second);
    out_entry = it->second->entry;
    return true;
}

void mongrelkv_path_meta_cache::insert(
        const std::string & tenant_id,
        const std::string & canonical_path,
        const std::string & model_geom_fp,
        const mongrelkv_path_meta_entry & entry,
        uint64_t expected_gen) {
    if (max_entries_ == 0u || entry.sha256.empty() || canonical_path.empty()) {
        return;
    }
    std::lock_guard<std::mutex> lk(mutex_);
    if (expected_gen != 0u && expected_gen != generation_) {
        return;
    }
    meta_key key{tenant_id, canonical_path, model_geom_fp};
    auto it = index_.find(key);
    if (it != index_.end()) {
        it->second->entry = entry;
        lru_.splice(lru_.begin(), lru_, it->second);
        return;
    }
    while (lru_.size() >= max_entries_) {
        index_.erase(lru_.back().key);
        lru_.pop_back();
    }
    lru_.push_front(lru_entry{key, entry});
    index_.emplace(std::move(key), lru_.begin());
}

void mongrelkv_path_meta_cache::invalidate() {
    std::lock_guard<std::mutex> lk(mutex_);
    ++generation_;
    index_.clear();
    lru_.clear();
}

void mongrelkv_path_meta_cache::invalidate_tenant(const std::string & tenant_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    ++generation_;
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (it->key.tenant_id == tenant_id) {
            index_.erase(it->key);
            it = lru_.erase(it);
        } else {
            ++it;
        }
    }
}

void mongrelkv_path_meta_cache::invalidate_path(const std::string & tenant_id, const std::string & canonical_path) {
    std::lock_guard<std::mutex> lk(mutex_);
    ++generation_;
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (it->key.tenant_id == tenant_id && it->key.canonical_path == canonical_path) {
            index_.erase(it->key);
            it = lru_.erase(it);
        } else {
            ++it;
        }
    }
}

size_t mongrelkv_path_meta_cache::entry_count() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return index_.size();
}

uint64_t mongrelkv_path_meta_cache::generation() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return generation_;
}

namespace {

bool prepare_verified_page_impl(
        const struct llama_model * model,
        llama_memory_t mem,
        const std::string & tenant_id,
        mongrelkv_byte_buf && blob,
        std::shared_ptr<void> inline_lease,
        const std::string & expected_sha256,
        bool has_expected_crc32,
        uint32_t expected_crc32,
        mongrelkv_digest_cache * digest_cache,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        std::string & err,
        mongrelkv_prepare_stats * out_stats,
        const std::string & requested_handle,
        const computed_blob_digests * precomputed) {
    out_page.reset();
    if (out_stats) {
        *out_stats = {};
    }
    if (!mongrelkv_validate_tenant(tenant_id)) {
        err = "invalid tenant_id";
        return false;
    }
    if (!requested_handle.empty() && !mongrelkv_validate_handle(requested_handle)) {
        err = "invalid page_handle";
        return false;
    }
    if (blob.empty() || blob.size() > mongrelkv_max_blob_bytes()) {
        err = "MongrelKV blob empty or exceeds maximum blob size limit";
        return false;
    }

    auto page = std::make_shared<mongrelkv_stored_page>();
    page->tenant_id    = tenant_id;
    page->blob         = std::move(blob);
    page->inline_lease = std::move(inline_lease);

    if (precomputed && precomputed->valid && precomputed->byte_len == page->blob.size() &&
        precomputed->sha256.size() == 64u) {
        page->sha256 = precomputed->sha256;
        page->crc32  = precomputed->crc32;
    } else {
        compute_blob_digests(page->blob.data(), page->blob.size(), page->sha256, page->crc32);
    }
    page->crc32_hex = mongrelkv_crc32_hex(page->crc32);

    if (!mongrelkv_verify_blob_digests(
            page->sha256, page->crc32, expected_sha256, has_expected_crc32, expected_crc32, err)) {
        return false;
    }

    const std::string model_fp = model ? mongrelkv_model_geometry_fingerprint(model, mem) : std::string("nomodel");

    auto assign_handle = [&](mongrelkv_page_format fmt) {
        if (!requested_handle.empty()) {
            page->handle = requested_handle;
        } else {
            const std::string prefix = (fmt == MONGRELKV_FORMAT_CHSP) ? "chsp_" :
                                       (fmt == MONGRELKV_FORMAT_MHSP) ? "mhsp_" : "mkkv_";
            page->handle = prefix + page->sha256.substr(0, 32);
        }
    };

    mongrelkv_page_summary summary;
    if (digest_cache && digest_cache->lookup(page->sha256, page->crc32, page->blob.size(), model_fp, summary)) {
        page->format           = summary.format;
        page->scope_id         = summary.scope_id;
        page->n_kv_heads       = summary.n_kv_heads;
        page->n_tokens         = summary.n_tokens;
        page->n_layers         = summary.n_layers;
        page->has_local        = summary.has_local;
        page->has_recurrent    = summary.has_recurrent;
        page->decoded_bytes    = summary.decoded_bytes;
        page->numeric_verified = true;
        page->model_verified   = (model != nullptr);
        assign_handle(summary.format);
        if (out_stats) {
            out_stats->digest_cache_hit = true;
        }
        out_page = std::move(page);
        return true;
    }

    // Single-pass parse directly over page->blob's final immutable buffer address.
    if (!parse_blob_into_bundle(page->blob.data(), page->blob.size(), page->parsed, summary, err)) {
        return false;
    }
    if (out_stats) {
        out_stats->parse_count += 1u;
    }

    if (model != nullptr) {
        if (!validate_parsed_bundle_for_model(model, mem, page->parsed, summary, err)) {
            return false;
        }
        page->model_verified = true;
    }

    bool num_ok = false;
    if (page->parsed.format == MONGRELKV_FORMAT_MKKV) {
        num_ok = mongrelkv_validate_numeric(page->parsed.mkkv, err);
    } else if (page->parsed.format == MONGRELKV_FORMAT_CHSP) {
        num_ok = mongrelkv_chsp_validate_numeric(page->parsed.chsp, err);
    } else {
        num_ok = mongrelkv_mhsp_validate_numeric(page->parsed.mhsp, err);
    }
    if (out_stats) {
        out_stats->numeric_scan_count += 1u;
    }
    if (!num_ok) {
        return false;
    }

    page->format           = summary.format;
    page->scope_id         = summary.scope_id;
    page->n_kv_heads       = summary.n_kv_heads;
    page->n_tokens         = summary.n_tokens;
    page->n_layers         = summary.n_layers;
    page->has_local        = summary.has_local;
    page->has_recurrent    = summary.has_recurrent;
    page->decoded_bytes    = summary.decoded_bytes;
    page->numeric_verified = true;
    assign_handle(summary.format);

    if (digest_cache) {
        digest_cache->insert(page->sha256, page->crc32, page->blob.size(), model_fp, summary);
    }
    out_page = std::move(page);
    return true;
}

} // namespace

bool mongrelkv_prepare_verified_page(
        const struct llama_model * model,
        llama_memory_t mem,
        const std::string & tenant_id,
        mongrelkv_byte_buf && blob,
        std::shared_ptr<void> inline_lease,
        const std::string & expected_sha256,
        bool has_expected_crc32,
        uint32_t expected_crc32,
        mongrelkv_digest_cache * digest_cache,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        std::string & err,
        mongrelkv_prepare_stats * out_stats,
        const std::string & requested_handle) {
    return prepare_verified_page_impl(
            model,
            mem,
            tenant_id,
            std::move(blob),
            std::move(inline_lease),
            expected_sha256,
            has_expected_crc32,
            expected_crc32,
            digest_cache,
            out_page,
            err,
            out_stats,
            requested_handle,
            nullptr);
}

bool mongrelkv_prepare_verified_page_from_view(
        const struct llama_model * model,
        llama_memory_t mem,
        const std::string & tenant_id,
        const uint8_t * data,
        size_t len,
        const std::string & expected_sha256,
        bool has_expected_crc32,
        uint32_t expected_crc32,
        mongrelkv_digest_cache * digest_cache,
        const mongrelkv_page_store * store_for_precheck,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        int & out_http_status,
        std::string & err,
        mongrelkv_prepare_stats * out_stats,
        const std::string & requested_handle) {
    out_page.reset();
    out_http_status = 400;
    if (out_stats) {
        *out_stats = {};
    }
    if (!mongrelkv_validate_tenant(tenant_id)) {
        err = "invalid tenant_id";
        return false;
    }
    if (!requested_handle.empty() && !mongrelkv_validate_handle(requested_handle)) {
        err = "invalid page_handle";
        return false;
    }
    if (!data || len == 0u || len > mongrelkv_max_blob_bytes()) {
        err = "MongrelKV blob empty or exceeds maximum blob size limit";
        return false;
    }

    std::string sha256;
    uint32_t crc32 = 0u;
    compute_blob_digests(data, len, sha256, crc32);

    if (!mongrelkv_verify_blob_digests(
            sha256, crc32, expected_sha256, has_expected_crc32, expected_crc32, err)) {
        return false;
    }

    const std::string model_fp = model ? mongrelkv_model_geometry_fingerprint(model, mem) : std::string("nomodel");

    mongrelkv_page_summary summary;
    bool digest_hit = false;
    if (digest_cache && digest_cache->lookup(sha256, crc32, len, model_fp, summary)) {
        digest_hit = true;
        if (out_stats) {
            out_stats->digest_cache_hit = true;
        }
    } else {
        // Validate directly over the caller's byte view before allocating any persistent copy.
        mongrelkv_parsed_bundle tmp_parsed;
        if (!parse_blob_into_bundle(data, len, tmp_parsed, summary, err)) {
            return false;
        }
        if (out_stats) {
            out_stats->parse_count += 1u;
        }
        if (model != nullptr) {
            if (!validate_parsed_bundle_for_model(model, mem, tmp_parsed, summary, err)) {
                return false;
            }
        }
        bool num_ok = false;
        if (tmp_parsed.format == MONGRELKV_FORMAT_MKKV) {
            num_ok = mongrelkv_validate_numeric(tmp_parsed.mkkv, err);
        } else if (tmp_parsed.format == MONGRELKV_FORMAT_CHSP) {
            num_ok = mongrelkv_chsp_validate_numeric(tmp_parsed.chsp, err);
        } else {
            num_ok = mongrelkv_mhsp_validate_numeric(tmp_parsed.mhsp, err);
        }
        if (out_stats) {
            out_stats->numeric_scan_count += 1u;
        }
        if (!num_ok) {
            return false;
        }
        if (digest_cache) {
            digest_cache->insert(sha256, crc32, len, model_fp, summary);
        }
    }

    std::string handle = requested_handle;
    if (handle.empty()) {
        const std::string prefix = (summary.format == MONGRELKV_FORMAT_CHSP) ? "chsp_" :
                                   (summary.format == MONGRELKV_FORMAT_MHSP) ? "mhsp_" : "mkkv_";
        handle = prefix + sha256.substr(0, 32);
    }

    // Pre-check store admission (idempotent 200 hit, 409 conflict, or 507 full store) BEFORE copying bytes.
    if (store_for_precheck != nullptr) {
        std::shared_ptr<const mongrelkv_stored_page> existing;
        const int pre_rc = store_for_precheck->check_put_admission(
                tenant_id, handle, sha256, crc32, len, existing, err);
        if (pre_rc == 200 && existing) {
            out_page        = std::move(existing);
            out_http_status = 200;
            return true;
        }
        if (pre_rc == 409 || pre_rc == 507) {
            out_http_status = pre_rc;
            return false;
        }
    }

    auto page = std::make_shared<mongrelkv_stored_page>();
    if (!mongrelkv_byte_buf_io_access::copy_into_uninit_raw(page->blob, data, len)) {
        err             = "out of memory copying verified MongrelKV blob";
        out_http_status = 507;
        return false;
    }

    if (!digest_hit) {
        // Rebind parsed slice pointers to page->blob's final owned storage (zero dangling pointers to caller's view).
        mongrelkv_page_summary rebind_summary;
        if (!parse_blob_into_bundle(page->blob.data(), page->blob.size(), page->parsed, rebind_summary, err)) {
            return false;
        }
    }

    page->tenant_id        = tenant_id;
    page->handle           = std::move(handle);
    page->sha256           = std::move(sha256);
    page->crc32            = crc32;
    page->crc32_hex        = mongrelkv_crc32_hex(crc32);
    page->format           = summary.format;
    page->scope_id         = summary.scope_id;
    page->n_kv_heads       = summary.n_kv_heads;
    page->n_tokens         = summary.n_tokens;
    page->n_layers         = summary.n_layers;
    page->has_local        = summary.has_local;
    page->has_recurrent    = summary.has_recurrent;
    page->decoded_bytes    = summary.decoded_bytes;
    page->numeric_verified = true;
    page->model_verified   = (model != nullptr);
    out_page               = std::move(page);
    out_http_status        = 200;
    return true;
}

mongrelkv_immutable_path_cache::mongrelkv_immutable_path_cache(bool enabled, size_t max_bytes, size_t max_entries)
    : max_bytes_(max_bytes), max_entries_(max_entries), enabled_(enabled) {}

bool mongrelkv_immutable_path_cache::is_enabled() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return enabled_;
}

void mongrelkv_immutable_path_cache::set_enabled(bool enabled) {
    bool changed = false;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        if (enabled_ != enabled) {
            enabled_ = enabled;
            ++generation_;
            index_.clear();
            lru_.clear();
            cur_bytes_ = 0u;
            changed = true;
        }
    }
    if (changed) {
        mongrelkv_release_io_blob_pool();
    }
}

bool mongrelkv_immutable_path_cache::load_page(
        const struct llama_model * model,
        llama_memory_t mem,
        const std::string & tenant_id,
        const std::string & base_dir,
        const std::string & page_path,
        const std::string & expected_sha256,
        bool has_expected_crc32,
        uint32_t expected_crc32,
        mongrelkv_digest_cache * digest_cache,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        std::string & err,
        mongrelkv_prepare_stats * out_stats,
        std::string * out_canonical_path,
        mongrelkv_file_identity * out_file_id) {
    out_page.reset();
    if (out_stats) {
        *out_stats = {};
    }
    if (out_canonical_path) {
        out_canonical_path->clear();
    }
    if (out_file_id) {
        *out_file_id = {};
    }
    if (!mongrelkv_validate_tenant(tenant_id)) {
        err = "invalid tenant_id";
        return false;
    }

    std::filesystem::path target;
    std::string canonical_path;
    if (!resolve_confined_canonical_path(base_dir, page_path, target, canonical_path, err)) {
        return false;
    }

    const std::string model_fp = model ? mongrelkv_model_geometry_fingerprint(model, mem) : std::string("nomodel");

    uint64_t snapshot_gen = 0u;
    bool use_cache = false;
    {
        std::lock_guard<std::mutex> lk(mutex_);
        use_cache    = enabled_ && max_bytes_ > 0u && max_entries_ > 0u;
        snapshot_gen = generation_;
        if (use_cache) {
            path_key key{tenant_id, canonical_path, model_fp, snapshot_gen};
            auto it = index_.find(key);
            if (it != index_.end()) {
                auto cached = it->second->page;
                const mongrelkv_file_identity cached_fid = it->second->file_id;
                // Enforce request-level digest pins fail-closed on every cache hit.
                if (!mongrelkv_verify_blob_digests(
                        cached->sha256, cached->crc32, expected_sha256, has_expected_crc32, expected_crc32, err)) {
                    return false;
                }
                lru_.splice(lru_.begin(), lru_, it->second);
                out_page = std::move(cached);
                if (out_stats) {
                    out_stats->immutable_path_cache_hit = true;
                }
                if (out_canonical_path) {
                    *out_canonical_path = canonical_path;
                }
                if (out_file_id) {
                    *out_file_id = cached_fid;
                }
                return true;
            }
        }
    }

    mongrelkv_byte_buf blob;
    std::string read_canon;
    mongrelkv_file_identity read_fid;
    computed_blob_digests read_digests;
    if (!read_confined_file_byte_buf_ex(
            base_dir, page_path, /*exact_capacity=*/use_cache, blob, read_canon, err, &read_fid, &read_digests)) {
        return false;
    }

    std::shared_ptr<const mongrelkv_stored_page> prepared;
    if (!prepare_verified_page_impl(
            model, mem, tenant_id, std::move(blob), nullptr,
            expected_sha256, has_expected_crc32, expected_crc32,
            digest_cache, prepared, err, out_stats, "", &read_digests)) {
        return false;
    }

    if (use_cache && prepared && prepared->blob.capacity() <= max_bytes_) {
        std::lock_guard<std::mutex> lk(mutex_);
        if (enabled_ && generation_ == snapshot_gen) {
            const size_t cap = prepared->blob.capacity();
            path_key key{tenant_id, read_canon, model_fp, generation_};
            auto it = index_.find(key);
            if (it != index_.end()) {
                cur_bytes_ -= it->second->page->blob.capacity();
                lru_.erase(it->second);
                index_.erase(it);
            }
            while (!lru_.empty() && (lru_.size() >= max_entries_ || cur_bytes_ > max_bytes_ - cap)) {
                cur_bytes_ -= lru_.back().page->blob.capacity();
                index_.erase(lru_.back().key);
                lru_.pop_back();
            }
            if (lru_.size() < max_entries_ && cur_bytes_ <= max_bytes_ - cap) {
                lru_.push_front(lru_item{key, prepared, read_fid});
                try {
                    index_.emplace(std::move(key), lru_.begin());
                } catch (...) {
                    lru_.pop_front();
                    throw;
                }
                cur_bytes_ += cap;
            }
        }
    }

    if (out_canonical_path) {
        *out_canonical_path = std::move(read_canon);
    }
    if (out_file_id) {
        *out_file_id = read_fid;
    }
    out_page = std::move(prepared);
    return true;
}

void mongrelkv_immutable_path_cache::invalidate() {
    {
        std::lock_guard<std::mutex> lk(mutex_);
        ++generation_;
        index_.clear();
        lru_.clear();
        cur_bytes_ = 0u;
    }
    mongrelkv_release_io_blob_pool();
}

void mongrelkv_immutable_path_cache::invalidate_tenant(const std::string & tenant_id) {
    std::lock_guard<std::mutex> lk(mutex_);
    ++generation_;
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (it->key.tenant_id == tenant_id) {
            cur_bytes_ -= it->page->blob.capacity();
            index_.erase(it->key);
            it = lru_.erase(it);
        } else {
            ++it;
        }
    }
}

void mongrelkv_immutable_path_cache::invalidate_path(const std::string & tenant_id, const std::string & canonical_path) {
    std::lock_guard<std::mutex> lk(mutex_);
    ++generation_;
    for (auto it = lru_.begin(); it != lru_.end(); ) {
        if (it->key.tenant_id == tenant_id && it->key.canonical_path == canonical_path) {
            cur_bytes_ -= it->page->blob.capacity();
            index_.erase(it->key);
            it = lru_.erase(it);
        } else {
            ++it;
        }
    }
}

size_t mongrelkv_immutable_path_cache::total_bytes() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return cur_bytes_;
}

size_t mongrelkv_immutable_path_cache::entry_count() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return index_.size();
}

uint64_t mongrelkv_immutable_path_cache::generation() const {
    std::lock_guard<std::mutex> lk(mutex_);
    return generation_;
}

bool mongrelkv_load_page_from_path_ex(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_memory_t mem,
        const std::string & tenant_id,
        const std::string & base_dir,
        const std::string & page_path,
        const mongrelkv_inject_options & opts,
        bool strict_disk_reverify,
        mongrelkv_path_meta_cache * path_meta_cache,
        mongrelkv_immutable_path_cache * immutable_path_cache,
        mongrelkv_digest_cache * digest_cache,
        mongrelkv_hydrated_cache * hydrated_cache,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        std::string & err,
        mongrelkv_path_load_stats * out_stats,
        const std::string * context_geom_fp_override) {
    out_page.reset();
    if (out_stats) {
        *out_stats = {};
    }
    if (!mongrelkv_validate_tenant(tenant_id)) {
        err = "invalid tenant_id";
        return false;
    }

    int64_t delta_pos = 0;
    if (!mongrelkv_compute_rope_delta_pos(opts.pos_offset, opts.captured_token_origin, delta_pos, err)) {
        return false;
    }

    llama_memory_t eff_mem = mem ? mem : (ctx ? llama_get_memory(ctx) : nullptr);
    const std::string model_fp = model ? mongrelkv_model_geometry_fingerprint(model, eff_mem) : std::string("nomodel");

    const bool imm_enabled = !strict_disk_reverify &&
                             immutable_path_cache != nullptr &&
                             immutable_path_cache->is_enabled();
    const bool can_try_hydrated_fast = !strict_disk_reverify &&
                                       path_meta_cache != nullptr &&
                                       hydrated_cache != nullptr &&
                                       hydrated_cache->is_enabled();

    if (can_try_hydrated_fast) {
        std::string canon_path;
        mongrelkv_file_identity cur_id;
        bool have_meta_probe = false;
        if (imm_enabled) {
            std::filesystem::path target;
            if (!resolve_confined_canonical_path(base_dir, page_path, target, canon_path, err)) {
                return false;
            }
            have_meta_probe = true;
        } else {
#if !defined(_WIN32)
            if (!mongrelkv_stat_confined_file(base_dir, page_path, canon_path, cur_id, err)) {
                return false;
            }
            have_meta_probe = true;
#else
            have_meta_probe = false;
#endif
        }

        if (have_meta_probe) {
            mongrelkv_path_meta_entry meta_entry;
            if (path_meta_cache->lookup(
                    tenant_id,
                    canon_path,
                    model_fp,
                    imm_enabled ? nullptr : &cur_id,
                    imm_enabled,
                    meta_entry)) {
                if (out_stats) {
                    out_stats->path_meta_hit = true;
                }
                if (!mongrelkv_verify_blob_digests(
                        meta_entry.sha256,
                        meta_entry.crc32,
                        opts.expected_sha256,
                        opts.has_expected_crc32,
                        opts.expected_crc32,
                        err)) {
                    return false;
                }
                if ((opts.pos_offset != 0 || opts.captured_token_origin != 0) &&
                    (meta_entry.summary.has_local || meta_entry.summary.has_recurrent)) {
                    err = "non-zero mongrel_kv_pos_offset or captured_token_origin is unsupported for local-SWA or hybrid recurrent pages";
                    return false;
                }

                const std::string eff_tenant = tenant_id.empty() ? std::string("default") : tenant_id;
                mongrelkv_hydrated_cache_key hyd_key;
                hyd_key.isolation_salt        = mongrelkv_make_isolation_salt(eff_tenant, opts.isolation_salt);
                hyd_key.sha256                = meta_entry.sha256;
                hyd_key.crc32                 = meta_entry.crc32;
                hyd_key.pos_offset            = opts.pos_offset;
                hyd_key.captured_token_origin = opts.captured_token_origin;
                hyd_key.context_geometry_fp   = context_geom_fp_override
                        ? *context_geom_fp_override
                        : mongrelkv_context_geometry_fingerprint(model, ctx, delta_pos);
                hyd_key.invalidation_gen      = hydrated_cache->generation();

                if (hydrated_cache->contains(hyd_key)) {
                    auto page = std::make_shared<mongrelkv_stored_page>();
                    page->tenant_id        = tenant_id;
                    const std::string prefix =
                            (meta_entry.summary.format == MONGRELKV_FORMAT_CHSP) ? "chsp_" :
                            (meta_entry.summary.format == MONGRELKV_FORMAT_MHSP) ? "mhsp_" : "mkkv_";
                    page->handle           = prefix + meta_entry.sha256.substr(0, 32);
                    page->sha256           = meta_entry.sha256;
                    page->crc32            = meta_entry.crc32;
                    page->crc32_hex        = meta_entry.crc32_hex;
                    page->format           = meta_entry.summary.format;
                    page->scope_id         = meta_entry.summary.scope_id;
                    page->n_kv_heads       = meta_entry.summary.n_kv_heads;
                    page->n_tokens         = meta_entry.summary.n_tokens;
                    page->n_layers         = meta_entry.summary.n_layers;
                    page->has_local        = meta_entry.summary.has_local;
                    page->has_recurrent    = meta_entry.summary.has_recurrent;
                    page->decoded_bytes    = meta_entry.summary.decoded_bytes;
                    page->numeric_verified = true;
                    page->model_verified   = (model != nullptr);
                    page->metadata_only    = true;
                    if (out_stats) {
                        out_stats->hydrated_fast_path_hit = true;
                    }
                    out_page = std::move(page);
                    return true;
                }
            }
        }
    }

    // Fallback: full confined read (or opt-in immutable path cache when !strict_disk_reverify).
    const uint64_t meta_gen = path_meta_cache ? path_meta_cache->generation() : 0u;
    std::string loaded_canon;
    mongrelkv_file_identity loaded_fid;
    mongrelkv_prepare_stats prep_stats;
    std::shared_ptr<const mongrelkv_stored_page> loaded_page;

    if (!strict_disk_reverify && immutable_path_cache != nullptr) {
        if (!immutable_path_cache->load_page(
                model,
                eff_mem,
                tenant_id,
                base_dir,
                page_path,
                opts.expected_sha256,
                opts.has_expected_crc32,
                opts.expected_crc32,
                digest_cache,
                loaded_page,
                err,
                &prep_stats,
                &loaded_canon,
                &loaded_fid)) {
            return false;
        }
    } else {
        mongrelkv_byte_buf blob;
        computed_blob_digests read_digests;
        if (!read_confined_file_byte_buf_ex(
                base_dir, page_path, /*exact_capacity=*/false, blob, loaded_canon, err, &loaded_fid, &read_digests)) {
            return false;
        }
        if (!prepare_verified_page_impl(
                model,
                eff_mem,
                tenant_id,
                std::move(blob),
                nullptr,
                opts.expected_sha256,
                opts.has_expected_crc32,
                opts.expected_crc32,
                digest_cache,
                loaded_page,
                err,
                &prep_stats,
                "",
                &read_digests)) {
            return false;
        }
    }

    if (out_stats) {
        out_stats->immutable_path_cache_hit = prep_stats.immutable_path_cache_hit;
        out_stats->digest_cache_hit         = prep_stats.digest_cache_hit;
        out_stats->parse_count              = prep_stats.parse_count;
        out_stats->numeric_scan_count       = prep_stats.numeric_scan_count;
        out_stats->file_read_count          = prep_stats.immutable_path_cache_hit ? 0u : 1u;
    }

    if (path_meta_cache != nullptr && !strict_disk_reverify && loaded_page && !loaded_canon.empty() &&
        (loaded_fid.valid || imm_enabled)) {
        mongrelkv_path_meta_entry entry;
        entry.file_id               = loaded_fid;
        entry.sha256                = loaded_page->sha256;
        entry.crc32                 = loaded_page->crc32;
        entry.crc32_hex             = loaded_page->crc32_hex;
        entry.summary.format        = loaded_page->format;
        entry.summary.scope_id      = loaded_page->scope_id;
        entry.summary.n_kv_heads    = loaded_page->n_kv_heads;
        entry.summary.n_tokens      = loaded_page->n_tokens;
        entry.summary.n_layers      = loaded_page->n_layers;
        entry.summary.has_local     = loaded_page->has_local;
        entry.summary.has_recurrent = loaded_page->has_recurrent;
        entry.summary.decoded_bytes = loaded_page->decoded_bytes;
        path_meta_cache->insert(tenant_id, loaded_canon, model_fp, entry, meta_gen);
    }

    out_page = std::move(loaded_page);
    return true;
}

bool mongrelkv_stage_mkkv_layer_native(
        const mongrelkv_layer_view & lv,
        uint32_t n_tokens,
        uint16_t n_kv_heads,
        ggml_type dst_type_k,
        ggml_type dst_type_v,
        const mongrelkv_rope_rebase_params * rope_k,
        std::vector<uint8_t> & k_out,
        std::vector<uint8_t> & v_out,
        std::string & err) {
    k_out.clear();
    v_out.clear();
    if (n_tokens == 0u || n_kv_heads == 0u || lv.head_dim == 0u) {
        err = "invalid geometry for mongrelkv_stage_mkkv_layer_native";
        return false;
    }
    const bool is_mla = (lv.v_len == 0u && lv.v_data == nullptr && lv.v_scales_len == 0u && dst_type_v == GGML_TYPE_COUNT);
    if ((dst_type_k != GGML_TYPE_F16 && dst_type_k != GGML_TYPE_BF16) ||
        (!is_mla && dst_type_v != GGML_TYPE_F16 && dst_type_v != GGML_TYPE_BF16)) {
        err = "mongrelkv_stage_mkkv_layer_native only supports F16 and BF16 target types (or GGML_TYPE_COUNT for K-only MLA V)";
        return false;
    }
    size_t exp_data = 0, exp_scales = 0;
    if (!expected_layer_lengths(lv.quant, n_tokens, n_kv_heads, lv.head_dim, exp_data, exp_scales)) {
        err = "MongrelKV native stage invalid layer geometry or quant";
        return false;
    }
    if (!lv.k_data || lv.k_len != exp_data || (!is_mla && (!lv.v_data || lv.v_len != exp_data))) {
        err = "MongrelKV native stage K/V wire buffer null or length mismatch";
        return false;
    }
    if (exp_scales > 0u &&
        (!lv.k_scales_f16 || lv.k_scales_len != exp_scales ||
         (!is_mla && (!lv.v_scales_f16 || lv.v_scales_len != exp_scales)))) {
        err = "MongrelKV native stage K/V scale buffer null or length mismatch";
        return false;
    }
    size_t th = 0, elems = 0, byte_len = 0;
    if (mul_overflow(n_tokens, n_kv_heads, th) ||
        mul_overflow(th, lv.head_dim, elems) ||
        mul_overflow(elems, 2u, byte_len)) {
        err = "MongrelKV native stage size overflow";
        return false;
    }

    rope_rebase_table rope_tbl;
    if (rope_k && rope_k->enabled) {
        if (!prepare_rope_rebase_table(lv.head_dim, *rope_k, rope_tbl, err)) {
            return false;
        }
    }

    k_out.resize(byte_len);
    if (!is_mla) {
        v_out.resize(byte_len);
    }

    const size_t elems_per_tok = static_cast<size_t>(n_kv_heads) * static_cast<size_t>(lv.head_dim);
    const uint32_t chunk_toks = std::max<uint32_t>(
            1u, static_cast<uint32_t>(std::min<size_t>(n_tokens, std::max<size_t>(1u, MONGRELKV_PARALLEL_CHUNK_ELEMS / elems_per_tok))));

    struct chunk_task {
        bool     is_v;
        uint32_t t0;
        uint32_t t1;
    };
    std::vector<chunk_task> tasks;
    for (uint32_t t0 = 0; t0 < n_tokens; t0 += chunk_toks) {
        const uint32_t t1 = std::min<uint32_t>(n_tokens, t0 + chunk_toks);
        tasks.push_back({false, t0, t1});
        if (!is_mla) {
            tasks.push_back({true,  t0, t1});
        }
    }

    const size_t n_threads = mongrelkv_worker_threads(tasks.size(), elems * (is_mla ? 1u : 2u));
    const bool ok = parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & local_err) -> bool {
        const auto & tk = tasks[ti];
        const size_t dst_off = static_cast<size_t>(tk.t0) * elems_per_tok * 2u;
        if (!tk.is_v) {
            return dequant_mkkv_tok_range_with_rope_to_native(
                    lv, n_kv_heads, tk.t0, tk.t1, rope_tbl, dst_type_k, k_out.data() + dst_off, local_err);
        }
        return dequant_mkkv_range_to_native(
                lv.v_data, lv.v_scales_f16, lv.quant,
                static_cast<size_t>(tk.t0) * elems_per_tok,
                static_cast<size_t>(tk.t1 - tk.t0) * elems_per_tok,
                lv.layer_id, dst_type_v, v_out.data() + dst_off, local_err);
    }, err);
    if (!ok) {
        k_out.clear();
        v_out.clear();
    }
    return ok;
}

bool mongrelkv_stage_hybrid_kv_native(
        const uint8_t * src,
        size_t n_elems,
        mongrelkv_hybrid_kv_type src_type,
        ggml_type dst_type,
        uint8_t * dst,
        size_t dst_bytes,
        const char * what,
        std::string & err) {
    if (!src || !dst || n_elems == 0u) {
        err = std::string(what ? what : "hybrid KV") + " invalid null buffer or zero elements";
        return false;
    }
    size_t exp_dst_bytes = 0;
    if (dst_type == GGML_TYPE_F16 || dst_type == GGML_TYPE_BF16) {
        if (mul_overflow(n_elems, 2u, exp_dst_bytes)) {
            err = std::string(what ? what : "hybrid KV") + " output byte size overflow";
            return false;
        }
    } else if (dst_type == GGML_TYPE_Q8_0) {
        if ((n_elems % 32u) != 0u || mul_overflow(n_elems / 32u, 34u, exp_dst_bytes)) {
            err = std::string(what ? what : "hybrid KV") + " Q8_0 alignment or size overflow";
            return false;
        }
    } else {
        err = std::string(what ? what : "hybrid KV") + " unsupported native destination type";
        return false;
    }
    if (dst_bytes != exp_dst_bytes) {
        err = std::string(what ? what : "hybrid KV") + " destination byte size mismatch";
        return false;
    }
    if (src_type == MONGRELKV_HYBRID_KV_Q8_0 && (n_elems % 32u) != 0u) {
        err = std::string(what ? what : "hybrid KV") + " Q8_0 source element count must be divisible by 32";
        return false;
    }

    const size_t chunk_elems = (MONGRELKV_PARALLEL_CHUNK_ELEMS / 32u) * 32u;
    std::vector<std::pair<size_t, size_t>> ranges;
    for (size_t off = 0; off < n_elems; off += chunk_elems) {
        ranges.emplace_back(off, std::min<size_t>(chunk_elems, n_elems - off));
    }

    const size_t n_threads = mongrelkv_worker_threads(ranges.size(), n_elems);
    const char * label = what ? what : "hybrid KV";
    return parallel_for_tasks(ranges.size(), n_threads, [&](size_t ri, std::string & local_err) -> bool {
        const size_t off = ranges[ri].first;
        const size_t cnt = ranges[ri].second;
        const size_t dst_off = (dst_type == GGML_TYPE_Q8_0) ? ((off / 32u) * 34u) : (off * 2u);
        return convert_hybrid_kv_range_to_native(src, off, cnt, src_type, dst_type, dst + dst_off, label, local_err);
    }, err);
}

namespace {

size_t saturating_add_size(size_t a, size_t b) noexcept {
    return (a > std::numeric_limits<size_t>::max() - b) ? std::numeric_limits<size_t>::max() : (a + b);
}

bool checked_ggml_row_bytes(ggml_type type, size_t n_elems, size_t & out_bytes) noexcept {
    out_bytes = 0u;
    if (type >= GGML_TYPE_COUNT) {
        return false;
    }
    const int64_t blck = ggml_blck_size(type);
    const size_t  tsz  = ggml_type_size(type);
    if (blck <= 0 || tsz == 0u || (n_elems % static_cast<size_t>(blck)) != 0u) {
        return false;
    }
    const size_t n_blocks = n_elems / static_cast<size_t>(blck);
    if (mul_overflow(n_blocks, tsz, out_bytes)) {
        out_bytes = std::numeric_limits<size_t>::max();
    }
    return true;
}

size_t min_roundtrip_tensor_bytes(size_t n_elems) noexcept {
    if (n_elems == 0u) {
        return 0u;
    }
    bool   any_valid = false;
    size_t best      = std::numeric_limits<size_t>::max();
    for (int t = 0; t < static_cast<int>(GGML_TYPE_COUNT); ++t) {
        const auto gt = static_cast<ggml_type>(t);
        if (ggml_needs_scale(gt)) {
            continue;
        }
        bool supported = (gt == GGML_TYPE_F32 || gt == GGML_TYPE_F16 || gt == GGML_TYPE_BF16);
        if (!supported) {
            const auto * tr = ggml_get_type_traits(gt);
            supported = (tr != nullptr && tr->from_float_ref != nullptr && tr->to_float != nullptr);
        }
        if (!supported) {
            continue;
        }
        size_t bytes = 0u;
        if (checked_ggml_row_bytes(gt, n_elems, bytes)) {
            if (!any_valid || bytes < best) {
                best      = bytes;
                any_valid = true;
            }
        }
    }
    return any_valid ? best : 0u;
}

} // namespace

size_t mongrelkv_estimate_min_hydrated_snapshot_bytes(
        llama_memory_t mem,
        uint32_t n_tokens,
        const struct llama_kv_layer_view * kv_views,
        size_t n_kv_views,
        const struct llama_idx_layer_view * idx_views,
        size_t n_idx_views,
        const struct llama_recurrent_layer_view * recr_views,
        size_t n_recr_views) noexcept {
    if (!mem || n_tokens == 0u) {
        return 0u;
    }
    size_t total = 0u;
    ggml_type idx_type_k = GGML_TYPE_COUNT;

    if (kv_views && n_kv_views > 0u) {
        for (size_t i = 0u; i < n_kv_views; ++i) {
            const auto & lv = kv_views[i];
            bool dup = false;
            for (size_t j = 0u; j < i; ++j) {
                if (kv_views[j].layer_idx == lv.layer_idx) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            ggml_type tk = GGML_TYPE_COUNT;
            ggml_type tv = GGML_TYPE_COUNT;
            bool v_trans = false;
            if (!llama_memory_get_kv_layer_types(mem, lv.layer_idx, &tk, &tv, &v_trans)) {
                continue;
            }
            if (idx_type_k == GGML_TYPE_COUNT && tk < GGML_TYPE_COUNT) {
                idx_type_k = tk;
            }
            size_t th = 0u, elems = 0u;
            if (mul_overflow(static_cast<size_t>(n_tokens), static_cast<size_t>(lv.n_kv_heads), th) ||
                mul_overflow(th, static_cast<size_t>(lv.head_dim), elems)) {
                return std::numeric_limits<size_t>::max();
            }
            size_t kb = 0u;
            if (checked_ggml_row_bytes(tk, elems, kb)) {
                total = saturating_add_size(total, kb);
            }
            if (tv != GGML_TYPE_COUNT) {
                size_t vb = 0u;
                if (checked_ggml_row_bytes(tv, elems, vb)) {
                    total = saturating_add_size(total, vb);
                }
            }
        }
    }

    if (idx_views && n_idx_views > 0u && idx_type_k < GGML_TYPE_COUNT && llama_memory_has_idx_cache(mem)) {
        for (size_t i = 0u; i < n_idx_views; ++i) {
            const auto & iv = idx_views[i];
            bool dup = false;
            for (size_t j = 0u; j < i; ++j) {
                if (idx_views[j].layer_idx == iv.layer_idx) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            size_t idx_elems = 0u;
            if (mul_overflow(static_cast<size_t>(n_tokens), static_cast<size_t>(iv.idx_dim), idx_elems)) {
                return std::numeric_limits<size_t>::max();
            }
            size_t ib = 0u;
            if (checked_ggml_row_bytes(idx_type_k, idx_elems, ib)) {
                total = saturating_add_size(total, ib);
            }
        }
    }

    // Recurrent tensors in llama_memory_recurrent only allow !ggml_needs_scale roundtrip-capable types; min_roundtrip_tensor_bytes() computes the exact mathematical minimum across all valid GGML dtypes.
    if (recr_views && n_recr_views > 0u && llama_memory_supports_hybrid_state(mem)) {
        for (size_t i = 0u; i < n_recr_views; ++i) {
            const auto & rv = recr_views[i];
            bool dup = false;
            for (size_t j = 0u; j < i; ++j) {
                if (recr_views[j].layer_idx == rv.layer_idx) {
                    dup = true;
                    break;
                }
            }
            if (dup) {
                continue;
            }
            total = saturating_add_size(total, min_roundtrip_tensor_bytes(static_cast<size_t>(rv.r_elems)));
            total = saturating_add_size(total, min_roundtrip_tensor_bytes(static_cast<size_t>(rv.s_elems)));
            total = saturating_add_size(total, min_roundtrip_tensor_bytes(static_cast<size_t>(rv.p_elems)));
        }
    }

    return total;
}

bool mongrelkv_try_cache_hydrated_snapshot(
        llama_memory_t mem,
        llama_seq_id seq_id,
        int32_t pos_offset,
        uint32_t n_tokens,
        uint32_t n_layers,
        size_t min_snapshot_bytes,
        const std::string & tenant_id,
        const std::string & sha256,
        uint32_t crc32,
        const mongrelkv_hydrated_cache_key & hyd_key,
        mongrelkv_hydrated_cache * hydrated_cache,
        bool * out_skipped_before_capture) {
    if (out_skipped_before_capture) {
        *out_skipped_before_capture = false;
    }
    if (!mem || !hydrated_cache || !hydrated_cache->is_enabled()) {
        if (out_skipped_before_capture) {
            *out_skipped_before_capture = true;
        }
        return false;
    }
    // Pre-check byte cap, entry cap, generation validity, and existing residency BEFORE allocating snapshot buffers and copying hundreds of MiB out of live KV/hybrid memory.
    if (!hydrated_cache->can_admit(hyd_key, min_snapshot_bytes)) {
        if (out_skipped_before_capture) {
            *out_skipped_before_capture = true;
        }
        return false;
    }
    llama_memory_hydrated_snapshot * raw_snap =
            llama_memory_seq_capture_hydrated_snapshot(mem, seq_id, pos_offset, n_tokens);
    if (!raw_snap) {
        return false;
    }
    std::shared_ptr<llama_memory_hydrated_snapshot> snap_ptr(
            raw_snap,
            [](llama_memory_hydrated_snapshot * p) { llama_memory_hydrated_snapshot_free(p); });
    const size_t nb = llama_memory_hydrated_snapshot_nbytes(snap_ptr.get());
    if (nb > hydrated_cache->max_bytes()) {
        return false;
    }
    auto entry = std::make_shared<mongrelkv_hydrated_cache_entry>();
    entry->tenant_id = tenant_id;
    entry->sha256    = sha256;
    entry->crc32     = crc32;
    entry->n_tokens  = n_tokens;
    entry->n_layers  = n_layers;
    entry->nbytes    = nb;
    entry->snapshot  = std::move(snap_ptr);
    return hydrated_cache->insert(hyd_key, std::move(entry));
}

static bool mongrelkv_inject_impl(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        const uint8_t * blob,
        size_t blob_len,
        const mongrelkv_parsed_bundle * pre_parsed,
        const std::string * pre_sha256,
        const uint32_t * pre_crc32,
        const mongrelkv_page_format * pre_format,
        const mongrelkv_inject_options & opts,
        mongrelkv_hydrated_cache * hydrated_cache,
        mongrelkv_inject_stats * out_stats,
        std::string & err,
        bool * out_kv_full,
        bool * out_need_blob_reload) {
    if (out_kv_full) {
        *out_kv_full = false;
    }
    if (out_need_blob_reload) {
        *out_need_blob_reload = false;
    }
    if (out_stats) {
        *out_stats = {};
    }
    const bool metadata_only = (blob == nullptr || blob_len == 0u);
    if (!model || !ctx) {
        err = "invalid arguments to mongrelkv_inject_into_context";
        return false;
    }
    if (metadata_only && (!pre_sha256 || pre_sha256->empty() || !pre_crc32 || !pre_format)) {
        err = "invalid arguments to mongrelkv_inject_into_context";
        return false;
    }

    int64_t delta_pos = 0;
    if (!mongrelkv_compute_rope_delta_pos(opts.pos_offset, opts.captured_token_origin, delta_pos, err)) {
        return false;
    }

    llama_memory_t mem = llama_get_memory(ctx);
    if (!llama_memory_supports_sparse_kv(mem)) {
        err = "model memory backend does not support sparse KV injection";
        return false;
    }

    const bool use_hyd_cache = hydrated_cache != nullptr && hydrated_cache->is_enabled();
    const bool need_digests =
            metadata_only ||
            !opts.expected_sha256.empty() ||
            opts.has_expected_crc32 ||
            use_hyd_cache;
    std::string actual_sha256;
    uint32_t    actual_crc32 = 0u;
    if (need_digests) {
        actual_sha256 = (pre_sha256 && !pre_sha256->empty()) ? *pre_sha256 : mongrelkv_sha256_hex(blob, blob_len);
        actual_crc32  = pre_crc32 ? *pre_crc32 : mongrelkv_crc32(blob, blob_len);
        if (!mongrelkv_verify_blob_digests(
                actual_sha256, actual_crc32,
                opts.expected_sha256, opts.has_expected_crc32, opts.expected_crc32, err)) {
            return false;
        }
    }

    mongrelkv_page_format fmt = MONGRELKV_FORMAT_MKKV;
    if (pre_parsed && pre_parsed->valid) {
        fmt = pre_parsed->format;
    } else if (pre_format) {
        fmt = *pre_format;
    } else if (!mongrelkv_detect_format(blob, blob_len, fmt)) {
        err = "unrecognized MongrelKV magic (expected 'MKKV', 'CHSP', or 'MHSP')";
        return false;
    }

    if (fmt != MONGRELKV_FORMAT_MKKV && (opts.pos_offset != 0 || opts.captured_token_origin != 0)) {
        err = "non-zero mongrel_kv_pos_offset or captured_token_origin is unsupported for hybrid recurrent state pages (CHSP/MHSP)";
        return false;
    }

    auto populate_hydrated_stats = [&]() {
        if (!out_stats || !hydrated_cache) {
            return;
        }
        const auto st = hydrated_cache->stats();
        out_stats->hydrated_cache_entries   = st.entries;
        out_stats->hydrated_cache_bytes     = st.bytes;
        out_stats->hydrated_cache_hits      = st.hits;
        out_stats->hydrated_cache_misses    = st.misses;
        out_stats->hydrated_cache_evictions = st.evictions;
    };

    // Check bounded, tenant-isolated device/native hydrated cache before parsing/dequanting/H2D.
    mongrelkv_hydrated_cache_key hyd_key;
    const std::string eff_tenant = opts.tenant_id.empty() ? std::string("default") : opts.tenant_id;
    if (use_hyd_cache) {
        hyd_key.isolation_salt        = mongrelkv_make_isolation_salt(eff_tenant, opts.isolation_salt);
        hyd_key.sha256                = actual_sha256;
        hyd_key.crc32                 = actual_crc32;
        hyd_key.pos_offset            = opts.pos_offset;
        hyd_key.captured_token_origin = opts.captured_token_origin;
        hyd_key.context_geometry_fp   = mongrelkv_context_geometry_fingerprint(model, ctx, delta_pos);
        hyd_key.invalidation_gen      = hydrated_cache->generation();

        auto cached = metadata_only ? hydrated_cache->lookup_hit_only(hyd_key)
                                    : hydrated_cache->lookup(hyd_key);
        if (cached) {
            const auto t_inj0 = std::chrono::steady_clock::now();
            if (llama_context_memory_update(ctx, false) < 0) {
                err = "failed to flush pending memory updates before hydrated snapshot restore";
                return false;
            }
            llama_synchronize(ctx);
            const int32_t rc = llama_memory_seq_restore_hydrated_snapshot(mem, seq_id, cached->snapshot.get());
            if (rc != 0) {
                if (rc == -2) {
                    if (out_kv_full) {
                        *out_kv_full = true;
                    }
                    err = "KV cache temporarily full during hydrated snapshot restore";
                } else {
                    err = "failed to restore hydrated MongrelKV snapshot into llama memory";
                }
                return false;
            }
            const auto t_inj1 = std::chrono::steady_clock::now();
            if (out_stats) {
                out_stats->n_tokens           = cached->n_tokens;
                out_stats->n_layers           = cached->n_layers;
                out_stats->dequant_ms         = 0.0;
                out_stats->inject_ms          = std::chrono::duration<double, std::milli>(t_inj1 - t_inj0).count();
                out_stats->hydrated_cache_hit = true;
                populate_hydrated_stats();
            }
            return true;
        }
        if (metadata_only) {
            if (out_need_blob_reload) {
                *out_need_blob_reload = true;
            }
            err = "hydrated MongrelKV snapshot evicted or invalidated before injection";
            return false;
        }
    } else if (metadata_only) {
        if (out_need_blob_reload) {
            *out_need_blob_reload = true;
        }
        err = "hydrated MongrelKV cache is disabled for metadata-only page";
        return false;
    } else if (hydrated_cache != nullptr) {
        hydrated_cache->record_disabled_miss();
    }

    auto try_cache_hydrated = [&](uint32_t n_tokens, uint32_t n_layers, size_t min_snapshot_bytes) {
        if (!use_hyd_cache) {
            return;
        }
        bool skipped_before_capture = false;
        (void) mongrelkv_try_cache_hydrated_snapshot(
                mem,
                seq_id,
                opts.pos_offset,
                n_tokens,
                n_layers,
                min_snapshot_bytes,
                eff_tenant,
                actual_sha256,
                actual_crc32,
                hyd_key,
                hydrated_cache,
                &skipped_before_capture);
        if (out_stats && skipped_before_capture) {
            out_stats->hydrated_capture_skipped = true;
        }
    };

    const bool le_host = host_is_little_endian();

    // -----------------------------------------------------------------------
    // 1. Bolt / pure-attention MKKV v1/v2 path (direct-to-native parallel staging)
    // -----------------------------------------------------------------------
    if (fmt == MONGRELKV_FORMAT_MKKV) {
        if (llama_memory_supports_hybrid_state(mem)) {
            err = "MKKV attention-only pages cannot be injected into hybrid recurrent models";
            return false;
        }
        mongrelkv_parsed local_parsed;
        const mongrelkv_parsed * parsed_ptr = nullptr;
        if (pre_parsed && pre_parsed->valid && pre_parsed->format == MONGRELKV_FORMAT_MKKV) {
            parsed_ptr = &pre_parsed->mkkv;
        } else {
            if (!mongrelkv_parse(blob, blob_len, local_parsed, err)) {
                return false;
            }
            parsed_ptr = &local_parsed;
        }
        const auto & parsed = *parsed_ptr;

        if ((opts.pos_offset != 0 || opts.captured_token_origin != 0) && mongrelkv_scope_has_local(parsed.scope_id)) {
            err = "non-zero mongrel_kv_pos_offset or captured_token_origin is unsupported for scopes containing local SWA layers";
            return false;
        }
        const size_t decoded_bytes = mongrelkv_decoded_bytes(parsed);
        const size_t max_decoded_bytes = mongrelkv_max_decoded_bytes();
        if (decoded_bytes > max_decoded_bytes) {
            err = "MongrelKV decoded F32 working size " + std::to_string(decoded_bytes) + " exceeds maximum decoded memory budget " + std::to_string(max_decoded_bytes) + mongrelkv_format_decoded_cap_hint(decoded_bytes);
            return false;
        }

        const bool page_is_mla  = (parsed.scope_id == MONGRELKV_SCOPE_GENERIC_MLA);
        const bool model_is_mla = llama_model_is_mla(model);
        if (model_is_mla != page_is_mla) {
            err = "MongrelKV MLA/GQA page scope mismatches loaded model KV layout";
            return false;
        }
        if (page_is_mla && !mongrelkv_allow_mla_int4()) {
            for (const auto & lv : parsed.layers) {
                if (lv.quant == MONGRELKV_QUANT_INT4_G32) {
                    err = "MongrelKV MLA layer " + std::to_string(lv.layer_id) +
                          " uses int4_g32 which is rejected by MLA production policy "
                          "(use int8 or bf16, or set LLAMA_MONGRELKV_ALLOW_MLA_INT4=1 for legacy replay)";
                    return false;
                }
            }
        }

        enum mkkv_plane_mode { MKKV_F32, MKKV_NATIVE, MKKV_ZEROCOPY_BF16 };
        struct mkkv_layer_plan {
            mkkv_plane_mode   k_mode = MKKV_F32;
            mkkv_plane_mode   v_mode = MKKV_F32;
            ggml_type         type_k = GGML_TYPE_F32;
            ggml_type         type_v = GGML_TYPE_F32;
            size_t            elems_per_tok = 0;
            size_t            total_elems   = 0;
            rope_rebase_table rope_tbl;
        };

        std::vector<mkkv_layer_plan> plans(parsed.n_layers);
        std::vector<float> rope_factors;

        uint32_t n_model_global = 0u;
        uint32_t n_model_swa    = 0u;
        const int32_t n_model_layer = llama_model_n_layer(model);
        for (int32_t il = 0; il < n_model_layer; ++il) {
            if (llama_model_is_recurrent_layer(model, il)) {
                err = "MKKV attention-only pages cannot be injected into hybrid recurrent models";
                return false;
            }
            if (!llama_model_has_kv_layer(model, il)) {
                continue;
            }
            if (llama_model_is_swa_layer(model, il)) {
                ++n_model_swa;
            } else {
                ++n_model_global;
            }
        }

        uint32_t n_page_global = 0u;
        uint32_t n_page_swa    = 0u;
        for (size_t i = 0; i < parsed.n_layers; ++i) {
            const auto & lv = parsed.layers[i];
            const int32_t il = static_cast<int32_t>(lv.layer_id);

            if (!llama_model_has_kv_layer(model, il)) {
                err = "MongrelKV layer " + std::to_string(il) + " does not own KV cache in loaded model";
                return false;
            }
            const bool model_is_global = !llama_model_is_swa_layer(model, il);
            if (model_is_global != lv.is_global) {
                err = "MongrelKV layer " + std::to_string(il) + " global/SWA type mismatches loaded model";
                return false;
            }
            const uint32_t model_n_kv = llama_model_n_head_kv_layer(model, il);
            const uint32_t model_hd   = llama_model_n_embd_head_k_layer(model, il);
            if (parsed.n_kv_heads != model_n_kv || lv.head_dim != model_hd) {
                err = "MongrelKV layer " + std::to_string(il) + " geometry mismatches loaded model";
                return false;
            }
            if (model_is_global) {
                ++n_page_global;
            } else {
                ++n_page_swa;
            }

            auto & pl = plans[i];
            pl.elems_per_tok = static_cast<size_t>(parsed.n_kv_heads) * static_cast<size_t>(lv.head_dim);
            if (mul_overflow(static_cast<size_t>(parsed.n_tokens), pl.elems_per_tok, pl.total_elems)) {
                err = "MongrelKV layer element count overflow";
                return false;
            }

            if (delta_pos > 0) {
                float    freq_base  = 0.0f;
                float    freq_scale = 0.0f;
                uint32_t n_rot      = 0;
                int32_t  n_offs     = 0;
                int32_t  rope_type  = 0;
                float    ext_factor = 0.0f;
                bool     has_k_norm_after_rope = false;
                uint32_t n_factors  = 0;
                rope_factors.assign(lv.head_dim / 2u, 1.0f);
                if (!llama_context_get_rope_params_layer(
                        ctx, il,
                        &freq_base, &freq_scale, &n_rot, &n_offs, &rope_type, &ext_factor,
                        &has_k_norm_after_rope,
                        rope_factors.data(), static_cast<uint32_t>(rope_factors.size()), &n_factors)) {
                    err = "failed to query effective runtime RoPE parameters for layer " + std::to_string(il);
                    return false;
                }
                if (has_k_norm_after_rope) {
                    err = "non-zero RoPE delta_pos is unsupported when post-RoPE K-norm is active on layer " + std::to_string(il);
                    return false;
                }
                if (n_offs != 0) {
                    err = "non-zero RoPE delta_pos is unsupported for non-zero RoPE channel offset";
                    return false;
                }
                if (std::fabs(ext_factor) > 1e-6f) {
                    err = "non-zero RoPE delta_pos is unsupported when YaRN ext_factor is active";
                    return false;
                }
                if (n_rot == 0 && rope_type == LLAMA_ROPE_TYPE_NONE) {
                    // Pure-NoPE layer: position-invariant.
                } else {
                    if (rope_type != LLAMA_ROPE_TYPE_NEOX && rope_type != LLAMA_ROPE_TYPE_NORM) {
                        err = "non-zero RoPE delta_pos is unsupported for this RoPE layout type";
                        return false;
                    }
                    if (n_rot == 0 || n_rot > lv.head_dim || (n_rot % 2u) != 0) {
                        err = "invalid effective n_rot for RoPE rebase on layer " + std::to_string(il);
                        return false;
                    }
                    mongrelkv_rope_rebase_params rp;
                    rp.enabled        = true;
                    rp.rope_dim       = n_rot;
                    rp.rope_base      = static_cast<double>(freq_base);
                    rp.freq_scale     = static_cast<double>(freq_scale);
                    rp.rope_type      = rope_type;
                    rp.delta_pos      = delta_pos;
                    rp.freq_factors   = n_factors > 0 ? rope_factors.data() : nullptr;
                    rp.n_freq_factors = n_factors;
                    if (!prepare_rope_rebase_table(lv.head_dim, rp, pl.rope_tbl, err)) {
                        return false;
                    }
                }
            }

            ggml_type tk = GGML_TYPE_F32;
            ggml_type tv = GGML_TYPE_F32;
            bool v_trans = true;
            if (llama_memory_get_kv_layer_types(mem, lv.layer_id, &tk, &tv, &v_trans)) {
                const bool mem_is_mla = (tv == GGML_TYPE_COUNT);
                if (mem_is_mla != page_is_mla) {
                    err = "MongrelKV layer " + std::to_string(il) + " MLA/GQA page scope mismatches loaded model";
                    return false;
                }
                if (le_host) {
                    pl.type_k = tk;
                    pl.type_v = tv;
                    if (tk == GGML_TYPE_F16 || tk == GGML_TYPE_BF16) {
                        pl.k_mode = (tk == GGML_TYPE_BF16 && lv.quant == MONGRELKV_QUANT_BF16 && !pl.rope_tbl.active_any)
                                ? MKKV_ZEROCOPY_BF16 : MKKV_NATIVE;
                    }
                    if (!page_is_mla && !v_trans && (tv == GGML_TYPE_F16 || tv == GGML_TYPE_BF16)) {
                        pl.v_mode = (tv == GGML_TYPE_BF16 && lv.quant == MONGRELKV_QUANT_BF16)
                                ? MKKV_ZEROCOPY_BF16 : MKKV_NATIVE;
                    }
                }
            } else if (page_is_mla) {
                err = "MongrelKV MLA layer " + std::to_string(il) + " could not verify target KV types";
                return false;
            }
        }

        if (n_page_global == 0u) {
            err = "MongrelKV SWA-only pages are unsupported; global KV layers are required";
            return false;
        }
        if (n_page_global != n_model_global ||
            (n_page_swa != 0u && n_page_swa != n_model_swa)) {
            err = "MongrelKV page global/SWA layer count (" + std::to_string(n_page_global) + "/" +
                  std::to_string(n_page_swa) + ") does not cover loaded model (" +
                  std::to_string(n_model_global) + "/" + std::to_string(n_model_swa) +
                  "); 100% global-layer coverage is required";
            return false;
        }

        const auto t_dq0 = std::chrono::steady_clock::now();

        // Uninitialized RAII buffers let worker threads fault physical pages in parallel instead of single-threaded zero-fill.
        std::vector<std::unique_ptr<uint8_t[]>> k_raw_bufs(parsed.n_layers);
        std::vector<std::unique_ptr<uint8_t[]>> v_raw_bufs(parsed.n_layers);
        std::vector<std::unique_ptr<float[]>>   k_f32_bufs(parsed.n_layers);
        std::vector<std::unique_ptr<float[]>>   v_f32_bufs(parsed.n_layers);
        std::vector<llama_kv_layer_view>        views(parsed.n_layers);

        struct mkkv_chunk_task {
            size_t   layer_i;
            bool     is_v;
            uint32_t t0;
            uint32_t t1;
        };
        std::vector<mkkv_chunk_task> tasks;
        size_t total_work = 0;

        for (size_t i = 0; i < parsed.n_layers; ++i) {
            const auto & lv = parsed.layers[i];
            const auto & pl = plans[i];

            views[i] = {};
            views[i].layer_idx  = lv.layer_id;
            views[i].n_kv_heads = parsed.n_kv_heads;
            views[i].head_dim   = lv.head_dim;

            if (pl.k_mode == MKKV_ZEROCOPY_BF16) {
                views[i].k_raw      = lv.k_data;
                views[i].k_raw_type = GGML_TYPE_BF16;
            } else if (pl.k_mode == MKKV_NATIVE) {
                size_t nb = 0;
                if (mul_overflow(pl.total_elems, 2u, nb)) {
                    err = "MongrelKV native K buffer size overflow";
                    return false;
                }
                k_raw_bufs[i].reset(new (std::nothrow) uint8_t[nb]);
                if (!k_raw_bufs[i]) {
                    err = "out of memory allocating MongrelKV native K staging buffer";
                    return false;
                }
                views[i].k_raw      = k_raw_bufs[i].get();
                views[i].k_raw_type = pl.type_k;
            } else {
                k_f32_bufs[i].reset(new (std::nothrow) float[pl.total_elems]);
                if (!k_f32_bufs[i]) {
                    err = "out of memory allocating MongrelKV FP32 K buffer";
                    return false;
                }
                views[i].k_f32 = k_f32_bufs[i].get();
            }

            if (!page_is_mla) {
                if (pl.v_mode == MKKV_ZEROCOPY_BF16) {
                    views[i].v_raw      = lv.v_data;
                    views[i].v_raw_type = GGML_TYPE_BF16;
                } else if (pl.v_mode == MKKV_NATIVE) {
                    size_t nb = 0;
                    if (mul_overflow(pl.total_elems, 2u, nb)) {
                        err = "MongrelKV native V buffer size overflow";
                        return false;
                    }
                    v_raw_bufs[i].reset(new (std::nothrow) uint8_t[nb]);
                    if (!v_raw_bufs[i]) {
                        err = "out of memory allocating MongrelKV native V staging buffer";
                        return false;
                    }
                    views[i].v_raw      = v_raw_bufs[i].get();
                    views[i].v_raw_type = pl.type_v;
                } else {
                    v_f32_bufs[i].reset(new (std::nothrow) float[pl.total_elems]);
                    if (!v_f32_bufs[i]) {
                        err = "out of memory allocating MongrelKV FP32 V buffer";
                        return false;
                    }
                    views[i].v_f32 = v_f32_bufs[i].get();
                }
            }

            const uint32_t chunk_toks = std::max<uint32_t>(
                    1u, static_cast<uint32_t>(std::min<size_t>(
                            parsed.n_tokens, std::max<size_t>(1u, MONGRELKV_PARALLEL_CHUNK_ELEMS / pl.elems_per_tok))));
            const bool need_k_task = !(pl.k_mode == MKKV_ZEROCOPY_BF16 && opts.prevalidated_numeric);
            const bool need_v_task = !page_is_mla && !(pl.v_mode == MKKV_ZEROCOPY_BF16 && opts.prevalidated_numeric);
            for (uint32_t t0 = 0; t0 < parsed.n_tokens; t0 += chunk_toks) {
                const uint32_t t1 = std::min<uint32_t>(parsed.n_tokens, t0 + chunk_toks);
                if (need_k_task) {
                    tasks.push_back({i, false, t0, t1});
                }
                if (need_v_task) {
                    tasks.push_back({i, true,  t0, t1});
                }
            }
            if (need_k_task) {
                total_work += pl.total_elems;
            }
            if (need_v_task) {
                total_work += pl.total_elems;
            }
        }

        const size_t n_threads = mongrelkv_worker_threads(tasks.size(), total_work);
        if (!parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & local_err) -> bool {
            const auto & tk = tasks[ti];
            const auto & lv = parsed.layers[tk.layer_i];
            const auto & pl = plans[tk.layer_i];
            const size_t elem_off = static_cast<size_t>(tk.t0) * pl.elems_per_tok;
            const size_t n_elems  = static_cast<size_t>(tk.t1 - tk.t0) * pl.elems_per_tok;

            if (!tk.is_v) {
                if (pl.k_mode == MKKV_ZEROCOPY_BF16) {
                    return validate_mkkv_range(lv.k_data, lv.k_scales_f16, lv.quant, elem_off, n_elems, lv.layer_id, local_err);
                }
                if (pl.k_mode == MKKV_NATIVE) {
                    return dequant_mkkv_tok_range_with_rope_to_native(
                            lv, parsed.n_kv_heads, tk.t0, tk.t1, pl.rope_tbl, pl.type_k,
                            k_raw_bufs[tk.layer_i].get() + elem_off * 2u, local_err);
                }
                float * dst = k_f32_bufs[tk.layer_i].get() + elem_off;
                if (!dequant_mkkv_range_to_f32(lv.k_data, lv.k_scales_f16, lv.quant, elem_off, n_elems, lv.layer_id, dst, local_err)) {
                    return false;
                }
                return apply_rope_table_chunk_f32(
                        dst, static_cast<size_t>(tk.t1 - tk.t0) * static_cast<size_t>(parsed.n_kv_heads), pl.rope_tbl, local_err);
            }

            if (pl.v_mode == MKKV_ZEROCOPY_BF16) {
                return validate_mkkv_range(lv.v_data, lv.v_scales_f16, lv.quant, elem_off, n_elems, lv.layer_id, local_err);
            }
            if (pl.v_mode == MKKV_NATIVE) {
                return dequant_mkkv_range_to_native(
                        lv.v_data, lv.v_scales_f16, lv.quant, elem_off, n_elems, lv.layer_id, pl.type_v,
                        v_raw_bufs[tk.layer_i].get() + elem_off * 2u, local_err);
            }
            return dequant_mkkv_range_to_f32(
                    lv.v_data, lv.v_scales_f16, lv.quant, elem_off, n_elems, lv.layer_id,
                    v_f32_bufs[tk.layer_i].get() + elem_off, local_err);
        }, err)) {
            return false;
        }

        const auto t_dq1 = std::chrono::steady_clock::now();

        const auto t_inj0 = std::chrono::steady_clock::now();
        if (llama_context_memory_update(ctx, false) < 0) {
            err = "failed to flush pending memory updates before sparse KV injection";
            return false;
        }
        llama_synchronize(ctx);
        const int32_t inj_rc = llama_memory_seq_inject_sparse_kv(
                mem, seq_id, opts.pos_offset, parsed.n_tokens,
                views.data(), static_cast<uint32_t>(views.size()));
        if (inj_rc != 0) {
            if (inj_rc == -2) {
                if (out_kv_full) {
                    *out_kv_full = true;
                }
                err = "KV cache temporarily full during sparse KV injection";
            } else {
                err = "failed to inject sparse KV state into llama memory";
            }
            return false;
        }

        const size_t min_snap_bytes = use_hyd_cache
                ? mongrelkv_estimate_min_hydrated_snapshot_bytes(
                        mem, parsed.n_tokens, views.data(), views.size())
                : 0u;
        try_cache_hydrated(parsed.n_tokens, parsed.n_layers, min_snap_bytes);

        const auto t_inj1 = std::chrono::steady_clock::now();
        if (out_stats) {
            out_stats->n_tokens   = parsed.n_tokens;
            out_stats->n_layers   = parsed.n_layers;
            out_stats->dequant_ms = std::chrono::duration<double, std::milli>(t_dq1 - t_dq0).count();
            out_stats->inject_ms  = std::chrono::duration<double, std::milli>(t_inj1 - t_inj0).count();
            populate_hydrated_stats();
        }
        return true;
    }

    // Hybrid pages (CHSP / MHSP) strictly require pos_offset == 0, captured_token_origin == 0, and hybrid memory backend.
    if (!llama_memory_supports_hybrid_state(mem)) {
        err = "loaded memory backend does not support hybrid recurrent state injection";
        return false;
    }

    enum hybrid_plane_mode { HYBRID_F32, HYBRID_ZEROCOPY, HYBRID_NATIVE_CONV };
    auto pick_hybrid_mode = [&](ggml_type dst_type, mongrelkv_hybrid_kv_type wire_type, bool allow_raw, size_t elems_per_tok) -> hybrid_plane_mode {
        if (!le_host || !allow_raw) {
            return HYBRID_F32;
        }
        const ggml_type wire_ggml = (wire_type == MONGRELKV_HYBRID_KV_F16) ? GGML_TYPE_F16 : GGML_TYPE_Q8_0;
        if (dst_type == wire_ggml) {
            return HYBRID_ZEROCOPY;
        }
        if (dst_type == GGML_TYPE_F16 || dst_type == GGML_TYPE_BF16) {
            return HYBRID_NATIVE_CONV;
        }
        if (dst_type == GGML_TYPE_Q8_0 && (elems_per_tok % 32u) == 0u) {
            return HYBRID_NATIVE_CONV;
        }
        return HYBRID_F32;
    };

    // -----------------------------------------------------------------------
    // 2. Cascade 3 (nemotron_h_moe) CHSP v1/v2 path
    // -----------------------------------------------------------------------
    if (fmt == MONGRELKV_FORMAT_CHSP) {
        mongrelkv_chsp_parsed local_parsed;
        const mongrelkv_chsp_parsed * parsed_ptr = nullptr;
        if (pre_parsed && pre_parsed->valid && pre_parsed->format == MONGRELKV_FORMAT_CHSP) {
            parsed_ptr = &pre_parsed->chsp;
        } else {
            if (!mongrelkv_chsp_parse(blob, blob_len, local_parsed, err)) {
                return false;
            }
            parsed_ptr = &local_parsed;
        }
        const auto & parsed = *parsed_ptr;
        std::vector<uint16_t> attn_l, recr_l;
        if (!validate_chsp_for_model(model, mem, parsed, attn_l, recr_l, err)) {
            return false;
        }

        const auto t_dq0 = std::chrono::steady_clock::now();
        const size_t elems_per_tok =
                static_cast<size_t>(parsed.header.n_kv_heads) * static_cast<size_t>(parsed.header.head_dim);
        const size_t attn_elems = static_cast<size_t>(parsed.envelope.n_pos) * elems_per_tok;

        struct chsp_attn_plan {
            hybrid_plane_mode k_mode = HYBRID_F32;
            hybrid_plane_mode v_mode = HYBRID_F32;
            ggml_type         type_k = GGML_TYPE_F32;
            ggml_type         type_v = GGML_TYPE_F32;
        };
        std::vector<chsp_attn_plan>             attn_plans(attn_l.size());
        std::vector<std::unique_ptr<uint8_t[]>> k_raw_bufs(attn_l.size());
        std::vector<std::unique_ptr<uint8_t[]>> v_raw_bufs(attn_l.size());
        std::vector<std::unique_ptr<float[]>>   k_f32_bufs(attn_l.size());
        std::vector<std::unique_ptr<float[]>>   v_f32_bufs(attn_l.size());
        std::vector<llama_kv_layer_view>        kv_views(attn_l.size());

        std::vector<std::vector<float>>         r_bufs(recr_l.size());
        std::vector<std::vector<float>>         s_bufs(recr_l.size());
        std::vector<llama_recurrent_layer_view> recr_views(recr_l.size());

        enum chsp_task_kind { CHSP_TK_K, CHSP_TK_V, CHSP_TK_MAMBA, CHSP_TK_LAST_HIDDEN };
        struct chsp_task {
            chsp_task_kind kind;
            size_t         idx;
            size_t         elem_off;
            size_t         n_elems;
        };
        std::vector<chsp_task> tasks;
        size_t total_work = opts.prevalidated_numeric ? 0u : parsed.last_hidden_elems;

        const size_t chunk_toks = std::max<size_t>(1u, MONGRELKV_PARALLEL_CHUNK_ELEMS / std::max<size_t>(1u, elems_per_tok));
        for (size_t i = 0; i < attn_l.size(); ++i) {
            ggml_type tk = GGML_TYPE_F32, tv = GGML_TYPE_F32;
            bool v_trans = true;
            const bool has_t = llama_memory_get_kv_layer_types(mem, attn_l[i], &tk, &tv, &v_trans);
            auto & ap = attn_plans[i];
            ap.type_k = tk;
            ap.type_v = tv;
            ap.k_mode = pick_hybrid_mode(tk, parsed.header.kv_type, has_t, elems_per_tok);
            ap.v_mode = pick_hybrid_mode(tv, parsed.header.kv_type, has_t && !v_trans, elems_per_tok);

            kv_views[i] = {};
            kv_views[i].layer_idx  = attn_l[i];
            kv_views[i].n_kv_heads = parsed.header.n_kv_heads;
            kv_views[i].head_dim   = parsed.header.head_dim;

            if (ap.k_mode == HYBRID_ZEROCOPY) {
                kv_views[i].k_raw      = parsed.attn_layers[i].k_bytes;
                kv_views[i].k_raw_type = tk;
            } else if (ap.k_mode == HYBRID_NATIVE_CONV) {
                size_t nb = 0;
                if (mul_overflow(static_cast<size_t>(parsed.envelope.n_pos),
                                 ggml_row_size(tk, static_cast<int64_t>(elems_per_tok)), nb)) {
                    err = "CHSP native K buffer size overflow";
                    return false;
                }
                k_raw_bufs[i].reset(new (std::nothrow) uint8_t[nb]);
                if (!k_raw_bufs[i]) {
                    err = "out of memory allocating CHSP native K staging buffer";
                    return false;
                }
                kv_views[i].k_raw      = k_raw_bufs[i].get();
                kv_views[i].k_raw_type = tk;
            } else {
                k_f32_bufs[i].reset(new (std::nothrow) float[attn_elems]);
                if (!k_f32_bufs[i]) {
                    err = "out of memory allocating CHSP FP32 K buffer";
                    return false;
                }
                kv_views[i].k_f32 = k_f32_bufs[i].get();
            }

            if (ap.v_mode == HYBRID_ZEROCOPY) {
                kv_views[i].v_raw      = parsed.attn_layers[i].v_bytes;
                kv_views[i].v_raw_type = tv;
            } else if (ap.v_mode == HYBRID_NATIVE_CONV) {
                size_t nb = 0;
                if (mul_overflow(static_cast<size_t>(parsed.envelope.n_pos),
                                 ggml_row_size(tv, static_cast<int64_t>(elems_per_tok)), nb)) {
                    err = "CHSP native V buffer size overflow";
                    return false;
                }
                v_raw_bufs[i].reset(new (std::nothrow) uint8_t[nb]);
                if (!v_raw_bufs[i]) {
                    err = "out of memory allocating CHSP native V staging buffer";
                    return false;
                }
                kv_views[i].v_raw      = v_raw_bufs[i].get();
                kv_views[i].v_raw_type = tv;
            } else {
                v_f32_bufs[i].reset(new (std::nothrow) float[attn_elems]);
                if (!v_f32_bufs[i]) {
                    err = "out of memory allocating CHSP FP32 V buffer";
                    return false;
                }
                kv_views[i].v_f32 = v_f32_bufs[i].get();
            }

            const bool need_k = !(ap.k_mode == HYBRID_ZEROCOPY && opts.prevalidated_numeric);
            const bool need_v = !(ap.v_mode == HYBRID_ZEROCOPY && opts.prevalidated_numeric);
            for (size_t t0 = 0; t0 < parsed.envelope.n_pos; t0 += chunk_toks) {
                const size_t t1  = std::min<size_t>(parsed.envelope.n_pos, t0 + chunk_toks);
                const size_t off = t0 * elems_per_tok;
                const size_t cnt = (t1 - t0) * elems_per_tok;
                if (need_k) {
                    tasks.push_back({CHSP_TK_K, i, off, cnt});
                }
                if (need_v) {
                    tasks.push_back({CHSP_TK_V, i, off, cnt});
                }
            }
            if (need_k) total_work += attn_elems;
            if (need_v) total_work += attn_elems;
        }

        for (size_t i = 0; i < recr_l.size(); ++i) {
            tasks.push_back({CHSP_TK_MAMBA, i, 0u, 0u});
            total_work += parsed.mamba_layers[i].conv_elems + parsed.mamba_layers[i].ssm_elems;
        }
        if (!opts.prevalidated_numeric) {
            tasks.push_back({CHSP_TK_LAST_HIDDEN, 0u, 0u, 0u});
        }

        const size_t n_threads = mongrelkv_worker_threads(tasks.size(), total_work);
        if (!parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & local_err) -> bool {
            const auto & tk = tasks[ti];
            switch (tk.kind) {
                case CHSP_TK_K: {
                    const auto & ap = attn_plans[tk.idx];
                    const uint8_t * src = parsed.attn_layers[tk.idx].k_bytes;
                    if (ap.k_mode == HYBRID_ZEROCOPY) {
                        return validate_hybrid_kv_wire_range(src, tk.elem_off, tk.n_elems, parsed.header.kv_type, "CHSP attn K", local_err);
                    }
                    if (ap.k_mode == HYBRID_NATIVE_CONV) {
                        const size_t dst_off = (ap.type_k == GGML_TYPE_Q8_0) ? ((tk.elem_off / 32u) * 34u) : (tk.elem_off * 2u);
                        return convert_hybrid_kv_range_to_native(
                                src, tk.elem_off, tk.n_elems, parsed.header.kv_type, ap.type_k,
                                k_raw_bufs[tk.idx].get() + dst_off, "CHSP attn K", local_err);
                    }
                    return decode_hybrid_kv_range_to_f32(
                            src, tk.elem_off, tk.n_elems, parsed.header.kv_type,
                            k_f32_bufs[tk.idx].get() + tk.elem_off, "CHSP attn K", local_err);
                }
                case CHSP_TK_V: {
                    const auto & ap = attn_plans[tk.idx];
                    const uint8_t * src = parsed.attn_layers[tk.idx].v_bytes;
                    if (ap.v_mode == HYBRID_ZEROCOPY) {
                        return validate_hybrid_kv_wire_range(src, tk.elem_off, tk.n_elems, parsed.header.kv_type, "CHSP attn V", local_err);
                    }
                    if (ap.v_mode == HYBRID_NATIVE_CONV) {
                        const size_t dst_off = (ap.type_v == GGML_TYPE_Q8_0) ? ((tk.elem_off / 32u) * 34u) : (tk.elem_off * 2u);
                        return convert_hybrid_kv_range_to_native(
                                src, tk.elem_off, tk.n_elems, parsed.header.kv_type, ap.type_v,
                                v_raw_bufs[tk.idx].get() + dst_off, "CHSP attn V", local_err);
                    }
                    return decode_hybrid_kv_range_to_f32(
                            src, tk.elem_off, tk.n_elems, parsed.header.kv_type,
                            v_f32_bufs[tk.idx].get() + tk.elem_off, "CHSP attn V", local_err);
                }
                case CHSP_TK_MAMBA: {
                    const auto & ml = parsed.mamba_layers[tk.idx];
                    return decode_f32_wire_slice(ml.conv_bytes, ml.conv_elems, r_bufs[tk.idx], "CHSP conv_state", local_err) &&
                           mongrelkv_decode_recurrent_state(
                                   ml.ssm_bytes, ml.ssm_len, ml.ssm_elems, parsed.envelope.rec_quant, s_bufs[tk.idx], local_err);
                }
                case CHSP_TK_LAST_HIDDEN:
                    return validate_f32_wire_slice(parsed.last_hidden_bytes, parsed.last_hidden_elems, "CHSP last_hidden", local_err);
            }
            return false;
        }, err)) {
            return false;
        }

        for (size_t i = 0; i < recr_l.size(); ++i) {
            const auto & ml = parsed.mamba_layers[i];
            recr_views[i].layer_idx = recr_l[i];
            recr_views[i].r_elems   = static_cast<uint32_t>(ml.conv_elems);
            recr_views[i].s_elems   = static_cast<uint32_t>(ml.ssm_elems);
            recr_views[i].p_elems   = 0u;
            recr_views[i].r_f32     = r_bufs[i].data();
            recr_views[i].s_f32     = s_bufs[i].data();
            recr_views[i].p_f32     = nullptr;
        }
        const auto t_dq1 = std::chrono::steady_clock::now();

        llama_hybrid_state_view state = {};
        state.kv_layers     = kv_views.data();
        state.n_kv_layers   = static_cast<uint32_t>(kv_views.size());
        state.recr_layers   = recr_views.data();
        state.n_recr_layers = static_cast<uint32_t>(recr_views.size());
        state.idx_layers    = nullptr;
        state.n_idx_layers  = 0u;
        state.tok_hist      = nullptr;
        state.n_tok_hist    = 0u;

        const auto t_inj0 = std::chrono::steady_clock::now();
        if (llama_context_memory_update(ctx, false) < 0) {
            err = "failed to flush pending memory updates before CHSP injection";
            return false;
        }
        llama_synchronize(ctx);
        const int32_t rc = llama_memory_seq_inject_hybrid_state(
                mem, seq_id, 0, parsed.envelope.n_pos, &state);
        if (rc != 0) {
            if (rc == -2) {
                if (out_kv_full) {
                    *out_kv_full = true;
                }
                err = "hybrid memory cache temporarily full during CHSP injection";
            } else {
                err = "failed to inject CHSP hybrid state into llama memory";
            }
            return false;
        }
        const size_t min_snap_bytes = use_hyd_cache
                ? mongrelkv_estimate_min_hydrated_snapshot_bytes(
                        mem, parsed.envelope.n_pos,
                        kv_views.data(), kv_views.size(),
                        nullptr, 0u,
                        recr_views.data(), recr_views.size())
                : 0u;
        try_cache_hydrated(parsed.envelope.n_pos, static_cast<uint32_t>(attn_l.size() + recr_l.size()), min_snap_bytes);

        const auto t_inj1 = std::chrono::steady_clock::now();
        if (out_stats) {
            out_stats->n_tokens   = parsed.envelope.n_pos;
            out_stats->n_layers   = static_cast<uint32_t>(attn_l.size() + recr_l.size());
            out_stats->dequant_ms = std::chrono::duration<double, std::milli>(t_dq1 - t_dq0).count();
            out_stats->inject_ms  = std::chrono::duration<double, std::milli>(t_inj1 - t_inj0).count();
            populate_hydrated_stats();
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // 3. Qwen4 (qwen4exp) MHSP v1/v2 path (zero-copy/direct KV + parallel GDN decode & permute)
    // -----------------------------------------------------------------------
    mongrelkv_mhsp_parsed local_parsed;
    const mongrelkv_mhsp_parsed * parsed_ptr = nullptr;
    if (pre_parsed && pre_parsed->valid && pre_parsed->format == MONGRELKV_FORMAT_MHSP) {
        parsed_ptr = &pre_parsed->mhsp;
    } else {
        if (!mongrelkv_mhsp_parse(blob, blob_len, local_parsed, err)) {
            return false;
        }
        parsed_ptr = &local_parsed;
    }
    const auto & parsed = *parsed_ptr;
    int32_t ple_layer = -1;
    if (!validate_mhsp_for_model(model, mem, parsed, ple_layer, err)) {
        return false;
    }

    const auto t_dq0 = std::chrono::steady_clock::now();
    const bool has_idx = llama_memory_has_idx_cache(mem);
    const bool has_ple = llama_model_has_ple(model);
    const auto & h = parsed.header;
    const size_t elems_per_tok = static_cast<size_t>(h.n_kv_heads) * static_cast<size_t>(h.head_dim);
    const size_t kv_elems = static_cast<size_t>(parsed.envelope.n_pos) * elems_per_tok;

    std::vector<float> ple_buf;
    std::vector<llama_token> tok_hist_buf;
    if (has_ple) {
        if (!decode_f32_wire_slice(parsed.ple_conv_bytes, parsed.ple_conv_elems, ple_buf, "MHSP ple_conv", err)) {
            return false;
        }
        tok_hist_buf.resize(parsed.envelope.n_pos);
        for (uint32_t i = 0; i < parsed.envelope.n_pos; ++i) {
            tok_hist_buf[i] = static_cast<llama_token>(read_i32_le(parsed.tok_hist_bytes + static_cast<size_t>(i) * 4u));
        }
    } else if (!opts.prevalidated_numeric) {
        if (!validate_f32_wire_slice(parsed.ple_conv_bytes, parsed.ple_conv_elems, "MHSP ple_conv", err)) {
            return false;
        }
    }
    if (!opts.prevalidated_numeric &&
        !validate_f32_wire_slice(parsed.last_h_nextn_bytes, parsed.last_h_nextn_elems, "MHSP last_h_nextn", err)) {
        return false;
    }

    struct mhsp_qsa_plan {
        size_t            layer_vec_idx = 0;
        hybrid_plane_mode k_mode        = HYBRID_F32;
        hybrid_plane_mode v_mode        = HYBRID_F32;
        ggml_type         type_k        = GGML_TYPE_F32;
        ggml_type         type_v        = GGML_TYPE_F32;
    };
    std::vector<mhsp_qsa_plan> qsa_plans;
    std::vector<size_t>        gdn_layer_indices;
    qsa_plans.reserve(h.n_qsa);
    gdn_layer_indices.reserve(h.n_gdn);

    for (size_t li = 0; li < parsed.layers.size(); ++li) {
        const auto & lv = parsed.layers[li];
        if (lv.row.layer_type == MONGRELKV_MHSP_LAYER_QSA) {
            mhsp_qsa_plan qp;
            qp.layer_vec_idx = li;
            ggml_type tk = GGML_TYPE_F32, tv = GGML_TYPE_F32;
            bool v_trans = true;
            const bool has_t = llama_memory_get_kv_layer_types(mem, lv.row.layer_id, &tk, &tv, &v_trans);
            qp.type_k = tk;
            qp.type_v = tv;
            qp.k_mode = pick_hybrid_mode(tk, h.kv_type, has_t, elems_per_tok);
            qp.v_mode = pick_hybrid_mode(tv, h.kv_type, has_t && !v_trans, elems_per_tok);
            qsa_plans.push_back(qp);
        } else if (lv.row.layer_type == MONGRELKV_MHSP_LAYER_GDN) {
            gdn_layer_indices.push_back(li);
        }
    }

    const size_t n_qsa = qsa_plans.size();
    const size_t n_gdn = gdn_layer_indices.size();

    std::vector<std::unique_ptr<uint8_t[]>> k_raw_bufs(n_qsa);
    std::vector<std::unique_ptr<uint8_t[]>> v_raw_bufs(n_qsa);
    std::vector<std::unique_ptr<float[]>>   k_f32_bufs(n_qsa);
    std::vector<std::unique_ptr<float[]>>   v_f32_bufs(n_qsa);
    std::vector<llama_kv_layer_view>        kv_views(n_qsa);

    std::vector<std::vector<float>>         idx_ring_bufs(has_idx ? n_qsa : 0u);
    std::vector<std::vector<float>>         idx_pooled_bufs(has_idx ? n_qsa : 0u);
    std::vector<llama_idx_layer_view>       idx_views(has_idx ? n_qsa : 0u);

    std::vector<std::vector<float>>         r_bufs(n_gdn);
    std::vector<std::vector<float>>         s_bufs(n_gdn);
    std::vector<llama_recurrent_layer_view> recr_views(n_gdn);

    enum mhsp_task_kind { MHSP_TK_K, MHSP_TK_V, MHSP_TK_IDX, MHSP_TK_GDN };
    struct mhsp_task {
        mhsp_task_kind kind;
        size_t         slot_idx;
        size_t         elem_off;
        size_t         n_elems;
    };
    std::vector<mhsp_task> tasks;
    size_t total_work = 0;

    const size_t chunk_toks = std::max<size_t>(1u, MONGRELKV_PARALLEL_CHUNK_ELEMS / std::max<size_t>(1u, elems_per_tok));
    for (size_t qi = 0; qi < n_qsa; ++qi) {
        const auto & qp = qsa_plans[qi];
        const auto & lv = parsed.layers[qp.layer_vec_idx];

        kv_views[qi] = {};
        kv_views[qi].layer_idx  = lv.row.layer_id;
        kv_views[qi].n_kv_heads = h.n_kv_heads;
        kv_views[qi].head_dim   = h.head_dim;

        if (qp.k_mode == HYBRID_ZEROCOPY) {
            kv_views[qi].k_raw      = lv.k_bytes;
            kv_views[qi].k_raw_type = qp.type_k;
        } else if (qp.k_mode == HYBRID_NATIVE_CONV) {
            size_t nb = 0;
            if (mul_overflow(static_cast<size_t>(parsed.envelope.n_pos),
                             ggml_row_size(qp.type_k, static_cast<int64_t>(elems_per_tok)), nb)) {
                err = "MHSP native K buffer size overflow";
                return false;
            }
            k_raw_bufs[qi].reset(new (std::nothrow) uint8_t[nb]);
            if (!k_raw_bufs[qi]) {
                err = "out of memory allocating MHSP native K staging buffer";
                return false;
            }
            kv_views[qi].k_raw      = k_raw_bufs[qi].get();
            kv_views[qi].k_raw_type = qp.type_k;
        } else {
            k_f32_bufs[qi].reset(new (std::nothrow) float[kv_elems]);
            if (!k_f32_bufs[qi]) {
                err = "out of memory allocating MHSP FP32 K buffer";
                return false;
            }
            kv_views[qi].k_f32 = k_f32_bufs[qi].get();
        }

        if (qp.v_mode == HYBRID_ZEROCOPY) {
            kv_views[qi].v_raw      = lv.v_bytes;
            kv_views[qi].v_raw_type = qp.type_v;
        } else if (qp.v_mode == HYBRID_NATIVE_CONV) {
            size_t nb = 0;
            if (mul_overflow(static_cast<size_t>(parsed.envelope.n_pos),
                             ggml_row_size(qp.type_v, static_cast<int64_t>(elems_per_tok)), nb)) {
                err = "MHSP native V buffer size overflow";
                return false;
            }
            v_raw_bufs[qi].reset(new (std::nothrow) uint8_t[nb]);
            if (!v_raw_bufs[qi]) {
                err = "out of memory allocating MHSP native V staging buffer";
                return false;
            }
            kv_views[qi].v_raw      = v_raw_bufs[qi].get();
            kv_views[qi].v_raw_type = qp.type_v;
        } else {
            v_f32_bufs[qi].reset(new (std::nothrow) float[kv_elems]);
            if (!v_f32_bufs[qi]) {
                err = "out of memory allocating MHSP FP32 V buffer";
                return false;
            }
            kv_views[qi].v_f32 = v_f32_bufs[qi].get();
        }

        const bool need_k = !(qp.k_mode == HYBRID_ZEROCOPY && opts.prevalidated_numeric);
        const bool need_v = !(qp.v_mode == HYBRID_ZEROCOPY && opts.prevalidated_numeric);
        for (size_t t0 = 0; t0 < parsed.envelope.n_pos; t0 += chunk_toks) {
            const size_t t1  = std::min<size_t>(parsed.envelope.n_pos, t0 + chunk_toks);
            const size_t off = t0 * elems_per_tok;
            const size_t cnt = (t1 - t0) * elems_per_tok;
            if (need_k) {
                tasks.push_back({MHSP_TK_K, qi, off, cnt});
            }
            if (need_v) {
                tasks.push_back({MHSP_TK_V, qi, off, cnt});
            }
        }
        if (need_k) total_work += kv_elems;
        if (need_v) total_work += kv_elems;

        if (has_idx) {
            tasks.push_back({MHSP_TK_IDX, qi, 0u, 0u});
            total_work += lv.idx_ring_elems + lv.idx_pooled_elems;
        }
    }

    for (size_t gi = 0; gi < n_gdn; ++gi) {
        const auto & lv = parsed.layers[gdn_layer_indices[gi]];
        tasks.push_back({MHSP_TK_GDN, gi, 0u, 0u});
        total_work += lv.gdn_conv_elems + lv.gdn_state_elems;
    }

    const size_t n_threads = mongrelkv_worker_threads(tasks.size(), total_work);
    if (!parallel_for_tasks(tasks.size(), n_threads, [&](size_t ti, std::string & local_err) -> bool {
        const auto & tk = tasks[ti];
        switch (tk.kind) {
            case MHSP_TK_K: {
                const auto & qp = qsa_plans[tk.slot_idx];
                const uint8_t * src = parsed.layers[qp.layer_vec_idx].k_bytes;
                if (qp.k_mode == HYBRID_ZEROCOPY) {
                    return validate_hybrid_kv_wire_range(src, tk.elem_off, tk.n_elems, h.kv_type, "MHSP QSA K", local_err);
                }
                if (qp.k_mode == HYBRID_NATIVE_CONV) {
                    const size_t dst_off = (qp.type_k == GGML_TYPE_Q8_0) ? ((tk.elem_off / 32u) * 34u) : (tk.elem_off * 2u);
                    return convert_hybrid_kv_range_to_native(
                            src, tk.elem_off, tk.n_elems, h.kv_type, qp.type_k,
                            k_raw_bufs[tk.slot_idx].get() + dst_off, "MHSP QSA K", local_err);
                }
                return decode_hybrid_kv_range_to_f32(
                        src, tk.elem_off, tk.n_elems, h.kv_type,
                        k_f32_bufs[tk.slot_idx].get() + tk.elem_off, "MHSP QSA K", local_err);
            }
            case MHSP_TK_V: {
                const auto & qp = qsa_plans[tk.slot_idx];
                const uint8_t * src = parsed.layers[qp.layer_vec_idx].v_bytes;
                if (qp.v_mode == HYBRID_ZEROCOPY) {
                    return validate_hybrid_kv_wire_range(src, tk.elem_off, tk.n_elems, h.kv_type, "MHSP QSA V", local_err);
                }
                if (qp.v_mode == HYBRID_NATIVE_CONV) {
                    const size_t dst_off = (qp.type_v == GGML_TYPE_Q8_0) ? ((tk.elem_off / 32u) * 34u) : (tk.elem_off * 2u);
                    return convert_hybrid_kv_range_to_native(
                            src, tk.elem_off, tk.n_elems, h.kv_type, qp.type_v,
                            v_raw_bufs[tk.slot_idx].get() + dst_off, "MHSP QSA V", local_err);
                }
                return decode_hybrid_kv_range_to_f32(
                        src, tk.elem_off, tk.n_elems, h.kv_type,
                        v_f32_bufs[tk.slot_idx].get() + tk.elem_off, "MHSP QSA V", local_err);
            }
            case MHSP_TK_IDX: {
                const auto & lv = parsed.layers[qsa_plans[tk.slot_idx].layer_vec_idx];
                return decode_f32_wire_slice(lv.idx_ring_bytes, lv.idx_ring_elems, idx_ring_bufs[tk.slot_idx], "MHSP indexer ring", local_err) &&
                       decode_f32_wire_slice(lv.idx_pooled_bytes, lv.idx_pooled_elems, idx_pooled_bufs[tk.slot_idx], "MHSP indexer pooled", local_err);
            }
            case MHSP_TK_GDN: {
                const auto & lv = parsed.layers[gdn_layer_indices[tk.slot_idx]];
                if (h.gdn_nv == h.gdn_nk) {
                    // Identity V-head permutation: decode directly into final buffers.
                    return decode_f32_wire_slice(lv.gdn_conv_bytes, lv.gdn_conv_elems, r_bufs[tk.slot_idx], "MHSP GDN conv", local_err) &&
                           mongrelkv_decode_recurrent_state(
                                   lv.gdn_state_bytes, lv.gdn_state_len, lv.gdn_state_elems,
                                   parsed.envelope.rec_quant, s_bufs[tk.slot_idx], local_err);
                }
                std::vector<float> r_hf_tmp;
                std::vector<float> s_hf_tmp;
                if (!decode_f32_wire_slice(lv.gdn_conv_bytes, lv.gdn_conv_elems, r_hf_tmp, "MHSP GDN conv", local_err) ||
                    !mongrelkv_decode_recurrent_state(
                            lv.gdn_state_bytes, lv.gdn_state_len, lv.gdn_state_elems,
                            parsed.envelope.rec_quant, s_hf_tmp, local_err)) {
                    return false;
                }
                // Permute HF-grouped V-heads -> GGUF-tiled V-heads expected by ggml_ssm_conv & ggml_gated_delta_net_ext.
                r_bufs[tk.slot_idx].resize(r_hf_tmp.size());
                s_bufs[tk.slot_idx].resize(s_hf_tmp.size());
                return mongrelkv_gdn_permute_conv_v_channels(
                               r_hf_tmp.data(), r_bufs[tk.slot_idx].data(),
                               h.gdn_dconv, h.gdn_nk, h.gdn_nv, h.gdn_dk, h.gdn_dv, /*hf_to_gguf=*/true, local_err) &&
                       mongrelkv_gdn_permute_v_heads(
                               s_hf_tmp.data(), s_bufs[tk.slot_idx].data(),
                               h.gdn_nk, h.gdn_nv, h.gdn_dk, h.gdn_dv, /*hf_to_gguf=*/true, local_err);
            }
        }
        return false;
    }, err)) {
        return false;
    }

    if (has_idx) {
        for (size_t qi = 0; qi < n_qsa; ++qi) {
            const auto & lv = parsed.layers[qsa_plans[qi].layer_vec_idx];
            llama_idx_layer_view iv = {};
            iv.layer_idx  = lv.row.layer_id;
            iv.idx_dim    = h.idx_hd;
            iv.kpool      = lv.row.pool_stride;
            iv.n_pool     = lv.row.n_pool;
            iv.k_raw_f32  = nullptr;
            iv.ring_f32   = idx_ring_bufs[qi].data();
            iv.pooled_f32 = lv.row.n_pool > 0u ? idx_pooled_bufs[qi].data() : nullptr;
            idx_views[qi] = iv;
        }
    }

    for (size_t gi = 0; gi < n_gdn; ++gi) {
        const auto & lv = parsed.layers[gdn_layer_indices[gi]];
        const bool is_ple = has_ple && (static_cast<int32_t>(lv.row.layer_id) == ple_layer);
        llama_recurrent_layer_view rv = {};
        rv.layer_idx = lv.row.layer_id;
        rv.r_elems   = static_cast<uint32_t>(r_bufs[gi].size());
        rv.s_elems   = static_cast<uint32_t>(s_bufs[gi].size());
        rv.p_elems   = is_ple ? static_cast<uint32_t>(ple_buf.size()) : 0u;
        rv.r_f32     = r_bufs[gi].data();
        rv.s_f32     = s_bufs[gi].data();
        rv.p_f32     = is_ple ? ple_buf.data() : nullptr;
        recr_views[gi] = rv;
    }
    const auto t_dq1 = std::chrono::steady_clock::now();

    llama_hybrid_state_view state = {};
    state.kv_layers     = kv_views.data();
    state.n_kv_layers   = static_cast<uint32_t>(kv_views.size());
    state.recr_layers   = recr_views.data();
    state.n_recr_layers = static_cast<uint32_t>(recr_views.size());
    state.idx_layers    = has_idx ? idx_views.data() : nullptr;
    state.n_idx_layers  = has_idx ? static_cast<uint32_t>(idx_views.size()) : 0u;
    state.tok_hist      = has_ple ? tok_hist_buf.data() : nullptr;
    state.n_tok_hist    = has_ple ? static_cast<uint32_t>(tok_hist_buf.size()) : 0u;

    const auto t_inj0 = std::chrono::steady_clock::now();
    if (llama_context_memory_update(ctx, false) < 0) {
        err = "failed to flush pending memory updates before MHSP injection";
        return false;
    }
    llama_synchronize(ctx);
    const int32_t rc = llama_memory_seq_inject_hybrid_state(
            mem, seq_id, 0, parsed.envelope.n_pos, &state);
    if (rc != 0) {
        if (rc == -2) {
            if (out_kv_full) {
                *out_kv_full = true;
            }
            err = "hybrid memory cache temporarily full during MHSP injection";
        } else {
            err = "failed to inject MHSP hybrid state into llama memory";
        }
        return false;
    }
    const size_t min_snap_bytes = use_hyd_cache
            ? mongrelkv_estimate_min_hydrated_snapshot_bytes(
                    mem, parsed.envelope.n_pos,
                    kv_views.data(), kv_views.size(),
                    has_idx ? idx_views.data() : nullptr, has_idx ? idx_views.size() : 0u,
                    recr_views.data(), recr_views.size())
            : 0u;
    try_cache_hydrated(parsed.envelope.n_pos, static_cast<uint32_t>(kv_views.size() + recr_views.size()), min_snap_bytes);

    const auto t_inj1 = std::chrono::steady_clock::now();
    if (out_stats) {
        out_stats->n_tokens   = parsed.envelope.n_pos;
        out_stats->n_layers   = static_cast<uint32_t>(kv_views.size() + recr_views.size());
        out_stats->dequant_ms = std::chrono::duration<double, std::milli>(t_dq1 - t_dq0).count();
        out_stats->inject_ms  = std::chrono::duration<double, std::milli>(t_inj1 - t_inj0).count();
        populate_hydrated_stats();
    }
    return true;
}

bool mongrelkv_inject_into_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        const uint8_t * blob,
        size_t blob_len,
        int32_t pos_offset,
        mongrelkv_inject_stats * out_stats,
        std::string & err,
        bool * out_kv_full) {
    mongrelkv_inject_options opts;
    opts.pos_offset = pos_offset;
    return mongrelkv_inject_impl(
            model, ctx, seq_id, blob, blob_len, nullptr, nullptr, nullptr, nullptr,
            opts, nullptr, out_stats, err, out_kv_full, nullptr);
}

bool mongrelkv_inject_into_context_ex(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        const uint8_t * blob,
        size_t blob_len,
        const mongrelkv_inject_options & opts,
        mongrelkv_hydrated_cache * hydrated_cache,
        mongrelkv_inject_stats * out_stats,
        std::string & err,
        bool * out_kv_full) {
    return mongrelkv_inject_impl(
            model, ctx, seq_id, blob, blob_len, nullptr, nullptr, nullptr, nullptr,
            opts, hydrated_cache, out_stats, err, out_kv_full, nullptr);
}

bool mongrelkv_inject_page_into_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        const mongrelkv_stored_page & page,
        const mongrelkv_inject_options & opts,
        mongrelkv_hydrated_cache * hydrated_cache,
        mongrelkv_inject_stats * out_stats,
        std::string & err,
        bool * out_kv_full,
        bool * out_need_blob_reload) {
    mongrelkv_inject_options eff_opts = opts;
    if (eff_opts.tenant_id.empty()) {
        eff_opts.tenant_id = page.tenant_id;
    }
    eff_opts.prevalidated_numeric = eff_opts.prevalidated_numeric || page.numeric_verified;
    const uint32_t * crc_ptr = page.crc32_hex.empty() ? nullptr : &page.crc32;
    const uint8_t * blob_ptr = page.blob.empty() ? nullptr : page.blob.data();
    const size_t    blob_len = page.blob.size();
    const mongrelkv_page_format * fmt_ptr = page.metadata_only ? &page.format : nullptr;
    return mongrelkv_inject_impl(
            model, ctx, seq_id, blob_ptr, blob_len,
            page.parsed.valid ? &page.parsed : nullptr,
            page.sha256.empty() ? nullptr : &page.sha256,
            crc_ptr,
            fmt_ptr,
            eff_opts, hydrated_cache, out_stats, err, out_kv_full, out_need_blob_reload);
}

namespace {

static bool mongrelkv_extract_from_memory_impl(
        const struct llama_model * model,
        llama_memory_t mem,
        uint32_t n_ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        encode_out_target out_target,
        mongrelkv_page_summary * out_summary,
        std::string & err,
        uint32_t vocab_size_override = 0u) {
    encode_out_guard out_guard{out_target, false};
    if (out_summary) {
        *out_summary = {};
    }
    if (!model || !mem || n_tokens == 0u) {
        err = "invalid arguments to mongrelkv_extract_from_context";
        return false;
    }
    if (!llama_memory_supports_sparse_kv(mem)) {
        err = "model memory backend does not support sparse KV extraction";
        return false;
    }

    // -----------------------------------------------------------------------
    // 1. Pure-attention MKKV v2 extraction (Bolt fa_5_11_17_23 or generic_global)
    // -----------------------------------------------------------------------
    if (!llama_memory_supports_hybrid_state(mem)) {
        const int32_t n_layer = llama_model_n_layer(model);
        std::vector<uint16_t> global_lids;
        for (int32_t il = 0; il < n_layer; ++il) {
            if (llama_model_has_kv_layer(model, il) && !llama_model_is_swa_layer(model, il)) {
                global_lids.push_back(static_cast<uint16_t>(il));
            }
        }
        if (global_lids.empty() || global_lids.size() > MONGRELKV_MAX_LAYERS) {
            err = "model global KV layer count (" + std::to_string(global_lids.size()) +
                  ") unsupported for MKKV extraction (expected 1.." +
                  std::to_string(MONGRELKV_MAX_LAYERS) + ")";
            return false;
        }

        const bool is_bolt_fa4 = (global_lids.size() == 4u &&
                                  global_lids[0] == 5u &&
                                  global_lids[1] == 11u &&
                                  global_lids[2] == 17u &&
                                  global_lids[3] == 23u);
        uint8_t scope_id = is_bolt_fa4 ? MONGRELKV_SCOPE_FA_5_11_17_23 : MONGRELKV_SCOPE_GENERIC_GLOBAL;

        bool is_mla = false;
        if (!is_bolt_fa4) {
            ggml_type tk = GGML_TYPE_F32;
            ggml_type tv = GGML_TYPE_F32;
            bool v_trans = false;
            const bool mem_is_mla = llama_memory_get_kv_layer_types(mem, global_lids[0], &tk, &tv, &v_trans) &&
                                    (tv == GGML_TYPE_COUNT);
            const bool mod_is_mla = llama_model_is_mla(model);
            if (mod_is_mla || mem_is_mla) {
                if (!mod_is_mla || !mem_is_mla) {
                    err = "MLA layout mismatch between loaded model and KV memory backend";
                    return false;
                }
                is_mla   = true;
                scope_id = MONGRELKV_SCOPE_GENERIC_MLA;
            }
        }

        const uint32_t n_kv_heads_u32 = llama_model_n_head_kv_layer(model, global_lids[0]);
        const uint32_t head_dim_u32   = llama_model_n_embd_head_k_layer(model, global_lids[0]);
        if (n_kv_heads_u32 == 0u || n_kv_heads_u32 > std::numeric_limits<uint16_t>::max() ||
            head_dim_u32 == 0u   || head_dim_u32 > MONGRELKV_MAX_HEAD_DIM) {
            err = "model global layer geometry incompatible with MKKV extraction";
            return false;
        }
        for (uint16_t lid : global_lids) {
            const int32_t il = static_cast<int32_t>(lid);
            if (llama_model_n_head_kv_layer(model, il) != n_kv_heads_u32 ||
                llama_model_n_embd_head_k_layer(model, il) != head_dim_u32) {
                err = "model global KV layer " + std::to_string(il) +
                      " geometry differs across global layers (MKKV requires uniform global n_kv_heads/head_dim)";
                return false;
            }
        }
        const uint16_t n_kv_heads = static_cast<uint16_t>(n_kv_heads_u32);
        const uint16_t head_dim   = static_cast<uint16_t>(head_dim_u32);
        const size_t   n_extract  = global_lids.size();
        const size_t   planes     = is_mla ? 1u : 2u;
        size_t th = 0, elems = 0, n_plane_layers = 0, total_slab_elems = 0;
        if (mul_overflow(n_tokens, n_kv_heads, th) ||
            mul_overflow(th, head_dim, elems) ||
            mul_overflow(n_extract, planes, n_plane_layers) ||
            mul_overflow(n_plane_layers, elems, total_slab_elems)) {
            err = "MKKV extraction element count overflow";
            return false;
        }
        const size_t max_decoded = mongrelkv_max_decoded_bytes();
        size_t total_decoded_bytes = 0;
        if (!checked_byte_len({n_extract, n_tokens, n_kv_heads, head_dim, planes * sizeof(float)},
                              std::numeric_limits<size_t>::max(), total_decoded_bytes)) {
            err = "MKKV extraction expanded FP32 KV size exceeds decoded memory budget " + std::to_string(max_decoded) + " bytes";
            return false;
        }
        if (total_decoded_bytes > max_decoded) {
            err = "MKKV extraction expanded FP32 KV size " + std::to_string(total_decoded_bytes) + " exceeds decoded memory budget " + std::to_string(max_decoded) + " bytes" + mongrelkv_format_decoded_cap_hint(total_decoded_bytes);
            return false;
        }

        std::vector<mongrelkv_quant> layer_quants;
        if (!mongrelkv_resolve_mkkv_extract_quants(is_mla, is_bolt_fa4, n_extract, quant_preset, layer_quants, err)) {
            return false;
        }

        // Single contiguous uninitialized FP32 workspace slab (zero upfront zero-fill, pooled across captures).
        capture_f32_buf workspace;
        if (!workspace.allocate(total_slab_elems)) {
            err = "out of memory allocating MKKV capture workspace";
            return false;
        }
        float * slab = workspace.data();

        std::vector<llama_kv_layer_mut_view> mviews(n_extract);
        for (size_t i = 0; i < n_extract; ++i) {
            float * kp = slab + (i * planes) * elems;
            float * vp = is_mla ? nullptr : (kp + elems);
            mviews[i] = {global_lids[i], n_kv_heads, head_dim, kp, vp};
        }
        if (llama_memory_seq_extract_sparse_kv(
                mem, seq_id, 0, n_tokens, mviews.data(), static_cast<uint32_t>(n_extract)) != 0) {
            err = "llama_memory_seq_extract_sparse_kv failed";
            return false;
        }
        std::vector<mongrelkv_layer_encode_input> enc(n_extract);
        for (size_t i = 0; i < n_extract; ++i) {
            enc[i] = {global_lids[i], head_dim, layer_quants[i], mviews[i].k_f32, mviews[i].v_f32};
        }
        if (!encode_v2_impl(scope_id, n_kv_heads, n_tokens, enc, out_target, err)) {
            return false;
        }
        out_guard.committed = true;
        if (out_summary) {
            out_summary->format        = MONGRELKV_FORMAT_MKKV;
            out_summary->scope_id      = scope_id;
            out_summary->n_kv_heads    = n_kv_heads;
            out_summary->n_tokens      = n_tokens;
            out_summary->n_layers      = static_cast<uint16_t>(n_extract);
            out_summary->has_local     = false;
            out_summary->has_recurrent = false;
            out_summary->decoded_bytes = total_decoded_bytes;
        }
        return true;
    }

    if (!prefix_tokens.empty() && prefix_tokens.size() != n_tokens) {
        err = "prefix_tokens length must equal n_tokens when provided for hybrid extraction";
        return false;
    }

    std::vector<uint16_t> attn_l, recr_l;
    mongrelkv_get_model_layers(model, attn_l, recr_l);
    if (attn_l.empty() || recr_l.empty()) {
        err = "hybrid model missing attention or recurrent layers";
        return false;
    }

    const std::string fmt_name = mongrelkv_model_format_name(model, mem);
    const uint32_t n_kv_heads  = llama_model_n_head_kv_layer(model, attn_l[0]);
    const uint32_t head_dim    = llama_model_n_embd_head_k_layer(model, attn_l[0]);
    size_t kv_th = 0, kv_elems = 0;
    if (n_kv_heads == 0u || head_dim == 0u || head_dim > MONGRELKV_MAX_HEAD_DIM ||
        mul_overflow(n_tokens, n_kv_heads, kv_th) || mul_overflow(kv_th, head_dim, kv_elems)) {
        err = "hybrid extraction KV geometry invalid or overflow";
        return false;
    }
    const uint32_t r_elems     = llama_model_n_embd_r(model);
    const uint32_t s_elems     = llama_model_n_embd_s(model);
    const uint32_t tmax        = std::max(n_tokens, n_ctx);
    const size_t   max_decoded = mongrelkv_max_decoded_bytes();

    // -----------------------------------------------------------------------
    // 2. Cascade 3 (nemotron_h_moe) CHSP v1/v2 extraction
    // -----------------------------------------------------------------------
    if (fmt_name == "chsp") {
        bool apply_k8v4_l5k4v8 = false;
        mongrelkv_hybrid_kv_type   kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
        mongrelkv_hybrid_rec_quant rec_quant = MONGRELKV_REC_FP32;
        if (quant_preset.empty() || quant_preset == "chsp_k8v4_l5k4v8") {
            apply_k8v4_l5k4v8 = true;
            kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
            rec_quant = MONGRELKV_REC_FP32;
        } else if (quant_preset == "chsp_k8v4_l5k4v8_rec8") {
            apply_k8v4_l5k4v8 = true;
            kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
            rec_quant = MONGRELKV_REC_INT8_G32;
        } else if (quant_preset == "chsp_v1" || quant_preset == "f16") {
            kv_type   = MONGRELKV_HYBRID_KV_F16;
            rec_quant = MONGRELKV_REC_FP32;
        } else if (quant_preset == "chsp_v2_int8") {
            kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
            rec_quant = MONGRELKV_REC_INT8_G32;
        } else if (quant_preset == "chsp_v2_bf16") {
            kv_type   = MONGRELKV_HYBRID_KV_F16;
            rec_quant = MONGRELKV_REC_BF16;
        } else {
            err = "unknown Cascade 3 CHSP quant preset: " + quant_preset;
            return false;
        }

        mongrelkv_hybrid_envelope env;
        env.n_pos = n_tokens;
        env.tmax  = tmax;
        if (!prefix_tokens.empty()) {
            std::vector<uint8_t> tok_le;
            tok_le.reserve(prefix_tokens.size() * 4u);
            for (llama_token t : prefix_tokens) {
                write_i32_le(tok_le, static_cast<int32_t>(t));
            }
            env.prefix_token_sha256 = mongrelkv_sha256(tok_le.data(), tok_le.size());
        }

        const uint32_t ssm_inner  = llama_model_ssm_d_inner(model);
        const uint32_t ssm_n_head = llama_model_ssm_dt_rank(model);
        mongrelkv_chsp_header hdr;
        hdr.hidden            = static_cast<uint32_t>(llama_model_n_embd(model));
        hdr.n_mamba           = static_cast<uint32_t>(recr_l.size());
        hdr.n_attn            = static_cast<uint32_t>(attn_l.size());
        hdr.n_heads           = static_cast<uint32_t>(llama_model_n_head(model));
        hdr.n_kv_heads        = n_kv_heads;
        hdr.head_dim          = head_dim;
        hdr.rope_dim          = llama_model_n_rot_layer(model, attn_l[0]);
        hdr.ssm_conv_kernel   = llama_model_ssm_d_conv(model);
        hdr.ssm_inner_size    = ssm_inner;
        hdr.ssm_n_groups      = llama_model_ssm_n_group(model);
        hdr.ssm_state_size    = llama_model_ssm_d_state(model);
        hdr.ssm_n_heads       = ssm_n_head;
        hdr.ssm_head_dim      = ssm_n_head > 0u ? (ssm_inner / ssm_n_head) : 0u;
        hdr.kv_type           = kv_type;
        hdr.last_hidden_valid = 1u;
        hdr.position_contract = hdr.rope_dim == 0u ? "pure_nope" : "rope";
        const int32_t n_layer = llama_model_n_layer(model);
        hdr.layer_pattern.reserve(static_cast<size_t>(n_layer));
        for (int32_t il = 0; il < n_layer; ++il) {
            if (llama_model_is_recurrent_layer(model, il)) {
                hdr.layer_pattern.push_back('M');
            } else if (llama_model_has_kv_layer(model, il)) {
                hdr.layer_pattern.push_back('A');
            } else {
                hdr.layer_pattern.push_back('E');
            }
        }

        // Compute contiguous uninitialized workspace slab size and enforce decoded budget before allocating.
        size_t recr_pair = 0, recr_slab = 0, attn_pair = 0, attn_slab = 0, slab_elems = 0;
        size_t slab_bytes = 0, last_hidden_bytes = 0, total_f32_bytes = 0;
        if (add_overflow(static_cast<size_t>(r_elems), static_cast<size_t>(s_elems), recr_pair) ||
            mul_overflow(recr_l.size(), recr_pair, recr_slab) ||
            mul_overflow(kv_elems, static_cast<size_t>(2u), attn_pair) ||
            mul_overflow(attn_l.size(), attn_pair, attn_slab) ||
            add_overflow(recr_slab, attn_slab, slab_elems) ||
            !checked_byte_len({slab_elems, sizeof(float)}, max_decoded, slab_bytes) ||
            !checked_byte_len({hdr.hidden, sizeof(float)}, max_decoded, last_hidden_bytes) ||
            add_overflow(slab_bytes, last_hidden_bytes, total_f32_bytes) ||
            total_f32_bytes > max_decoded) {
            err = "CHSP extraction expanded FP32 size exceeds decoded memory budget";
            return false;
        }

        capture_f32_buf workspace;
        if (!workspace.allocate(slab_elems)) {
            err = "out of memory allocating CHSP capture workspace";
            return false;
        }
        float * cursor = workspace.data();

        std::vector<float> last_hidden_f32(hdr.hidden, 0.0f);
        std::vector<uint8_t> attn_k_sim_bits;
        std::vector<uint8_t> attn_v_sim_bits;

        chsp_encode_views views;
        views.envelope        = &env;
        views.header          = &hdr;
        views.rec_quant       = rec_quant;
        views.last_hidden     = {last_hidden_f32.data(), last_hidden_f32.size()};
        views.attn_k_sim_bits = &attn_k_sim_bits;
        views.attn_v_sim_bits = &attn_v_sim_bits;
        views.mamba_conv.reserve(recr_l.size());
        views.mamba_ssm.reserve(recr_l.size());
        views.attn_k.reserve(attn_l.size());
        views.attn_v.reserve(attn_l.size());

        std::vector<llama_recurrent_layer_mut_view> recr_views(recr_l.size());
        for (size_t i = 0; i < recr_l.size(); ++i) {
            float * rp = cursor;
            cursor += r_elems;
            float * sp = cursor;
            cursor += s_elems;
            views.mamba_conv.push_back({rp, r_elems});
            views.mamba_ssm.push_back({sp, s_elems});
            recr_views[i] = {recr_l[i], r_elems, s_elems, 0u, rp, sp, nullptr};
        }
        std::vector<llama_kv_layer_mut_view> kv_views(attn_l.size());
        for (size_t i = 0; i < attn_l.size(); ++i) {
            float * kp = cursor;
            cursor += kv_elems;
            float * vp = cursor;
            cursor += kv_elems;
            views.attn_k.push_back({kp, kv_elems});
            views.attn_v.push_back({vp, kv_elems});
            kv_views[i] = {attn_l[i], n_kv_heads, head_dim, kp, vp};
        }

        llama_hybrid_state_mut_view mstate = {};
        mstate.kv_layers     = kv_views.data();
        mstate.n_kv_layers   = static_cast<uint32_t>(kv_views.size());
        mstate.recr_layers   = recr_views.data();
        mstate.n_recr_layers = static_cast<uint32_t>(recr_views.size());

        if (llama_memory_seq_extract_hybrid_state(mem, seq_id, 0, n_tokens, &mstate) != 0) {
            err = "llama_memory_seq_extract_hybrid_state failed for CHSP";
            return false;
        }
        if (apply_k8v4_l5k4v8) {
            attn_k_sim_bits.resize(attn_l.size());
            attn_v_sim_bits.resize(attn_l.size());
            for (size_t i = 0; i < attn_l.size(); ++i) {
                attn_k_sim_bits[i] = (attn_l[i] == 5u) ? 4u : 8u;
                attn_v_sim_bits[i] = (attn_l[i] == 5u) ? 8u : 4u;
            }
        }
        if (!chsp_encode_views_impl(views, out_target, err)) {
            return false;
        }
        out_guard.committed = true;
        if (out_summary) {
            out_summary->format        = MONGRELKV_FORMAT_CHSP;
            out_summary->n_kv_heads    = static_cast<uint16_t>(n_kv_heads);
            out_summary->n_tokens      = n_tokens;
            out_summary->n_layers      = static_cast<uint16_t>(attn_l.size() + recr_l.size());
            out_summary->has_local     = false;
            out_summary->has_recurrent = true;
        }
        return true;
    }

    // -----------------------------------------------------------------------
    // 3. Qwen4 (qwen4exp) MHSP v1/v2 extraction
    // -----------------------------------------------------------------------
    bool apply_k4v8_l35q8 = false;
    mongrelkv_hybrid_kv_type   kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
    mongrelkv_hybrid_rec_quant rec_quant = MONGRELKV_REC_INT8_G32;
    if (quant_preset.empty() || quant_preset == "mhsp_v2_k4v8_l35q8_rec8") {
        apply_k4v8_l35q8 = true;
        kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
        rec_quant = MONGRELKV_REC_INT8_G32;
    } else if (quant_preset == "mhsp_v1" || quant_preset == "f16") {
        kv_type   = MONGRELKV_HYBRID_KV_F16;
        rec_quant = MONGRELKV_REC_FP32;
    } else if (quant_preset == "mhsp_v2_int8") {
        kv_type   = MONGRELKV_HYBRID_KV_Q8_0;
        rec_quant = MONGRELKV_REC_INT8_G32;
    } else if (quant_preset == "mhsp_v2_bf16") {
        kv_type   = MONGRELKV_HYBRID_KV_F16;
        rec_quant = MONGRELKV_REC_BF16;
    } else {
        err = "unknown Qwen4 MHSP quant preset: " + quant_preset;
        return false;
    }

    const bool     has_idx   = llama_memory_has_idx_cache(mem);
    const bool     has_ple   = llama_model_has_ple(model);
    if (!has_ple && prefix_tokens.size() != n_tokens) {
        err = "MHSP extraction requires prefix_tokens (len == n_tokens) when model has no PLE token history";
        return false;
    }

    const uint32_t idx_hd    = llama_model_indexer_head_size(model);
    const uint32_t idx_kpool = std::max<uint32_t>(1u, llama_model_indexer_kpool(model));
    const uint32_t n_pool    = n_tokens / idx_kpool;
    const uint32_t gdn_nk    = llama_model_ssm_n_group(model);
    const uint32_t gdn_nv    = llama_model_ssm_dt_rank(model);
    const uint32_t gdn_dk    = llama_model_ssm_d_state(model);
    const uint32_t gdn_inner = llama_model_ssm_d_inner(model);
    const uint32_t gdn_dv    = gdn_nv > 0u ? (gdn_inner / gdn_nv) : 0u;
    const uint32_t gdn_dconv = llama_model_ssm_d_conv(model);
    const uint32_t hc        = std::max<uint32_t>(1u, llama_model_hc_mult(model));
    const uint32_t ple_k     = std::max<uint32_t>(2u, llama_model_ple_conv_kernel(model));
    const uint32_t ple_ngram = std::max<uint32_t>(1u, llama_model_ple_ngram_size(model));
    const uint32_t hidden    = static_cast<uint32_t>(llama_model_n_embd(model));
    const uint32_t n_layer   = static_cast<uint32_t>(llama_model_n_layer(model));
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const uint32_t model_vocab_sz = vocab ? static_cast<uint32_t>(llama_vocab_n_tokens(vocab)) : 0u;
    const uint32_t vocab_sz = (model_vocab_sz > 0u) ? model_vocab_sz : vocab_size_override;
    if (vocab_sz == 0u) {
        err = "MHSP extraction requires non-empty model vocabulary";
        return false;
    }

    int32_t ple_layer = -1;
    if (has_ple) {
        for (uint32_t il = 0; il < n_layer; ++il) {
            if (llama_model_is_ple_layer(model, static_cast<int32_t>(il))) {
                ple_layer = static_cast<int32_t>(il);
                break;
            }
        }
        if (ple_layer < 0) {
            err = "model has PLE enabled but no PLE layer index was reported";
            return false;
        }
    }

    size_t ring_el = 0, pool_el = 0, ple_elems = 0, nextn_elems = 0;
    if (has_idx) {
        if (idx_hd == 0u) {
            err = "MHSP extraction requires non-zero indexer_head_size";
            return false;
        }
        if (mul_overflow(static_cast<size_t>(MONGRELKV_MHSP_INDEXER_RING_ENTRIES), static_cast<size_t>(idx_hd), ring_el) ||
            mul_overflow(static_cast<size_t>(n_pool), static_cast<size_t>(idx_hd), pool_el)) {
            err = "MHSP extraction indexer element count overflow";
            return false;
        }
    }
    if (mul_overflow(static_cast<size_t>(hc), static_cast<size_t>(hidden), nextn_elems)) {
        err = "MHSP extraction nextn element count overflow";
        return false;
    }
    if (has_ple) {
        ple_elems = static_cast<size_t>(llama_model_ple_conv_state_size(model));
        if (ple_elems == 0u) {
            err = "MHSP extraction requires non-zero PLE conv state size";
            return false;
        }
    } else {
        size_t p_taps = 0;
        if (mul_overflow(static_cast<size_t>(ple_k - 1u), static_cast<size_t>(ple_ngram), p_taps) ||
            mul_overflow(p_taps, nextn_elems, ple_elems)) {
            err = "MHSP extraction PLE element count overflow";
            return false;
        }
    }

    mongrelkv_hybrid_envelope env;
    env.n_pos = n_tokens;
    env.tmax  = tmax;

    mongrelkv_mhsp_header hdr;
    hdr.hidden          = hidden;
    hdr.n_layers        = n_layer;
    hdr.n_qsa           = static_cast<uint32_t>(attn_l.size());
    hdr.n_gdn           = static_cast<uint32_t>(recr_l.size());
    hdr.n_kv_heads      = n_kv_heads;
    hdr.head_dim        = head_dim;
    hdr.idx_hd          = idx_hd;
    hdr.idx_kpool       = idx_kpool;
    hdr.ple_index       = ple_layer >= 0 ? static_cast<uint32_t>(ple_layer) : 0u;
    hdr.hc              = hc;
    hdr.gdn_nk          = gdn_nk;
    hdr.gdn_nv          = gdn_nv;
    hdr.gdn_dk          = gdn_dk;
    hdr.gdn_dv          = gdn_dv;
    hdr.gdn_dconv       = gdn_dconv;
    hdr.ple_conv_k      = ple_k;
    hdr.ple_ngram       = ple_ngram;
    hdr.vocab           = vocab_sz;
    hdr.kv_type         = kv_type;
    hdr.has_mtp         = 0u;
    hdr.enable_thinking = 0u;
    hdr.reserved        = 0u;

    mhsp_encode_views views;
    views.envelope  = &env;
    views.header    = &hdr;
    views.rec_quant = rec_quant;
    views.layers.resize(n_layer);

    size_t slab_elems = 0;
    auto add_slab = [&](size_t n) -> bool {
        if (add_overflow(slab_elems, n, slab_elems)) {
            err = "MHSP extraction capture workspace element count overflow";
            return false;
        }
        return true;
    };

    for (uint32_t il = 0; il < n_layer; ++il) {
        auto & le = views.layers[il];
        le.row.layer_id = static_cast<uint16_t>(il);
        le.row.reserved = 0u;
        if (llama_model_has_kv_layer(model, static_cast<int32_t>(il))) {
            le.row.layer_type  = MONGRELKV_MHSP_LAYER_QSA;
            le.row.presence    = MONGRELKV_MHSP_PRESENCE_KV | (has_idx ? MONGRELKV_MHSP_PRESENCE_INDEXER : 0u);
            le.row.pool_stride = has_idx ? idx_kpool : 1u;
            le.row.n_pool      = n_tokens / le.row.pool_stride;
            if (!add_slab(kv_elems) || !add_slab(kv_elems)) {
                return false;
            }
            if (has_idx && (!add_slab(ring_el) || !add_slab(pool_el))) {
                return false;
            }
        } else if (llama_model_is_recurrent_layer(model, static_cast<int32_t>(il))) {
            le.row.layer_type  = MONGRELKV_MHSP_LAYER_GDN;
            le.row.presence    = MONGRELKV_MHSP_PRESENCE_CONV | MONGRELKV_MHSP_PRESENCE_GDN;
            le.row.pool_stride = 1u;
            le.row.n_pool      = n_tokens;
            if (!add_slab(r_elems) || !add_slab(s_elems)) {
                return false;
            }
        } else {
            err = "MHSP extraction encountered layer " + std::to_string(il) + " that is neither QSA nor GDN";
            return false;
        }
    }
    if (has_ple && !add_slab(ple_elems)) {
        return false;
    }

    size_t slab_bytes = 0, extra_ple_bytes = 0, nextn_bytes = 0, total_f32_bytes = 0;
    if (!checked_byte_len({slab_elems, sizeof(float)}, max_decoded, slab_bytes) ||
        (!has_ple && !checked_byte_len({ple_elems, sizeof(float)}, max_decoded, extra_ple_bytes)) ||
        !checked_byte_len({nextn_elems, sizeof(float)}, max_decoded, nextn_bytes) ||
        add_overflow(slab_bytes, extra_ple_bytes, total_f32_bytes) ||
        add_overflow(total_f32_bytes, nextn_bytes, total_f32_bytes) ||
        total_f32_bytes > max_decoded) {
        err = "MHSP extraction expanded FP32 size exceeds decoded memory budget";
        return false;
    }

    capture_f32_buf workspace;
    if (!workspace.allocate(slab_elems)) {
        err = "out of memory allocating MHSP capture workspace";
        return false;
    }
    float * cursor = workspace.data();

    std::vector<float> ple_zero_f32;
    float * ple_ptr = nullptr;
    if (has_ple) {
        ple_ptr = cursor;
        cursor += ple_elems;
        views.ple_conv = {ple_ptr, ple_elems};
    } else {
        ple_zero_f32.assign(ple_elems, 0.0f);
        views.ple_conv = {ple_zero_f32.data(), ple_zero_f32.size()};
    }
    std::vector<float> last_h_nextn_f32(nextn_elems, 0.0f);
    views.last_h_nextn = {last_h_nextn_f32.data(), last_h_nextn_f32.size()};

    std::vector<llama_kv_layer_mut_view> kv_views;
    std::vector<llama_idx_layer_mut_view> idx_views;
    std::vector<llama_recurrent_layer_mut_view> recr_views;
    kv_views.reserve(attn_l.size());
    idx_views.reserve(has_idx ? attn_l.size() : 0u);
    recr_views.reserve(recr_l.size());

    struct gdn_mut_ptrs {
        float * conv  = nullptr;
        float * state = nullptr;
    };
    std::vector<gdn_mut_ptrs> gdn_perm_ptrs;
    gdn_perm_ptrs.reserve(recr_l.size());

    for (uint32_t il = 0; il < n_layer; ++il) {
        auto & le = views.layers[il];
        if (le.row.layer_type == MONGRELKV_MHSP_LAYER_QSA) {
            float * kp = cursor;
            cursor += kv_elems;
            float * vp = cursor;
            cursor += kv_elems;
            le.k = {kp, kv_elems};
            le.v = {vp, kv_elems};
            if (apply_k4v8_l35q8) {
                le.k_sim_bits = (il == 35u) ? 8u : 4u;
                le.v_sim_bits = 8u;
            }
            kv_views.push_back({il, n_kv_heads, head_dim, kp, vp});
            if (has_idx) {
                float * rp = cursor;
                cursor += ring_el;
                // Note: llama_kv_cache::seq_extract_sparse_idx unconditionally zeroes the full 64-entry ring buffer.
                float * pp = pool_el > 0u ? cursor : nullptr;
                cursor += pool_el;
                le.idx_ring   = {rp, ring_el};
                le.idx_pooled = {pp, pool_el};
                idx_views.push_back({il, idx_hd, idx_kpool, n_pool, nullptr, rp, pp});
            }
        } else {
            float * cp = cursor;
            cursor += r_elems;
            float * sp = cursor;
            cursor += s_elems;
            le.gdn_conv  = {cp, r_elems};
            le.gdn_state = {sp, s_elems};
            gdn_perm_ptrs.push_back({cp, sp});
            const bool is_ple = has_ple && (static_cast<int32_t>(il) == ple_layer);
            recr_views.push_back({
                il, r_elems, s_elems,
                is_ple ? static_cast<uint32_t>(ple_elems) : 0u,
                cp, sp,
                is_ple ? ple_ptr : nullptr
            });
        }
    }

    std::vector<llama_token> ext_toks;
    if (has_ple) {
        ext_toks.resize(n_tokens, 0);
    }
    llama_hybrid_state_mut_view mstate = {};
    mstate.kv_layers     = kv_views.data();
    mstate.n_kv_layers   = static_cast<uint32_t>(kv_views.size());
    mstate.recr_layers   = recr_views.data();
    mstate.n_recr_layers = static_cast<uint32_t>(recr_views.size());
    mstate.idx_layers    = has_idx ? idx_views.data() : nullptr;
    mstate.n_idx_layers  = has_idx ? static_cast<uint32_t>(idx_views.size()) : 0u;
    mstate.tok_hist      = has_ple ? ext_toks.data() : nullptr;
    mstate.n_tok_hist    = has_ple ? n_tokens : 0u;

    if (llama_memory_seq_extract_hybrid_state(mem, seq_id, 0, n_tokens, &mstate) != 0) {
        err = "llama_memory_seq_extract_hybrid_state failed for MHSP";
        return false;
    }

    // Permute GGUF-tiled GDN states in-place to canonical HF order in parallel;
    // QSA group-32 K4/V8 simulation is fused directly into mhsp_encode_views_impl() Q8_0 wire encoding.
    const size_t n_perm_threads = mongrelkv_worker_threads(gdn_perm_ptrs.size(), recr_l.size() * s_elems);
    if (!parallel_for_tasks(gdn_perm_ptrs.size(), n_perm_threads, [&](size_t ti, std::string & lerr) -> bool {
        auto & gp = gdn_perm_ptrs[ti];
        return mongrelkv_gdn_permute_conv_v_channels(
                       gp.conv, gp.conv,
                       gdn_dconv, gdn_nk, gdn_nv, gdn_dk, gdn_dv, /*hf_to_gguf=*/false, lerr) &&
               mongrelkv_gdn_permute_v_heads(
                       gp.state, gp.state,
                       gdn_nk, gdn_nv, gdn_dk, gdn_dv, /*hf_to_gguf=*/false, lerr);
    }, err)) {
        return false;
    }

    static_assert(std::is_same<llama_token, int32_t>::value, "llama_token must be int32_t");
    if (prefix_tokens.size() == n_tokens) {
        views.tok_hist   = prefix_tokens.data();
        views.n_tok_hist = n_tokens;
    } else {
        views.tok_hist   = ext_toks.data();
        views.n_tok_hist = n_tokens;
    }

    if (!mhsp_encode_views_impl(views, out_target, err)) {
        return false;
    }
    out_guard.committed = true;
    if (out_summary) {
        out_summary->format        = MONGRELKV_FORMAT_MHSP;
        out_summary->n_kv_heads    = static_cast<uint16_t>(n_kv_heads);
        out_summary->n_tokens      = n_tokens;
        out_summary->n_layers      = static_cast<uint16_t>(n_layer);
        out_summary->has_local     = false;
        out_summary->has_recurrent = true;
    }
    return true;
}

static bool mongrelkv_extract_from_context_impl(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        encode_out_target out_target,
        mongrelkv_page_summary * out_summary,
        std::string & err) {
    encode_out_guard out_guard{out_target, false};
    if (out_summary) {
        *out_summary = {};
    }
    if (!model || !ctx || n_tokens == 0u) {
        err = "invalid arguments to mongrelkv_extract_from_context";
        return false;
    }
    llama_memory_t mem = llama_get_memory(ctx);
    if (!llama_memory_supports_sparse_kv(mem)) {
        err = "model memory backend does not support sparse KV extraction";
        return false;
    }
    if (llama_context_memory_update(ctx, false) < 0) {
        err = "failed to flush pending memory updates before extraction";
        return false;
    }
    llama_synchronize(ctx);

    const bool ok = mongrelkv_extract_from_memory_impl(
            model, mem, llama_n_ctx(ctx), seq_id, n_tokens, quant_preset, prefix_tokens, out_target, out_summary, err);
    if (ok) {
        out_guard.committed = true;
    }
    return ok;
}

} // namespace

bool mongrelkv_extract_from_memory(
        const struct llama_model * model,
        llama_memory_t mem,
        uint32_t n_ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        std::vector<uint8_t> & out_blob,
        mongrelkv_page_summary * out_summary,
        std::string & err,
        uint32_t vocab_size_override) {
    return mongrelkv_extract_from_memory_impl(
            model, mem, n_ctx, seq_id, n_tokens, quant_preset, prefix_tokens,
            make_vec_encode_target(out_blob), out_summary, err, vocab_size_override);
}

bool mongrelkv_extract_from_memory(
        const struct llama_model * model,
        llama_memory_t mem,
        uint32_t n_ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        mongrelkv_byte_buf & out_blob,
        mongrelkv_page_summary * out_summary,
        std::string & err,
        uint32_t vocab_size_override) {
    return mongrelkv_extract_from_memory_impl(
            model, mem, n_ctx, seq_id, n_tokens, quant_preset, prefix_tokens,
            make_byte_buf_encode_target(out_blob), out_summary, err, vocab_size_override);
}

bool mongrelkv_extract_from_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        std::vector<uint8_t> & out_blob,
        mongrelkv_page_summary * out_summary,
        std::string & err) {
    return mongrelkv_extract_from_context_impl(
            model, ctx, seq_id, n_tokens, quant_preset, prefix_tokens,
            make_vec_encode_target(out_blob), out_summary, err);
}

bool mongrelkv_extract_from_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        mongrelkv_byte_buf & out_blob,
        mongrelkv_page_summary * out_summary,
        std::string & err) {
    return mongrelkv_extract_from_context_impl(
            model, ctx, seq_id, n_tokens, quant_preset, prefix_tokens,
            make_byte_buf_encode_target(out_blob), out_summary, err);
}

mongrelkv_page_store::mongrelkv_page_store(size_t max_bytes, size_t max_entries)
    : max_bytes_(max_bytes), max_entries_(max_entries) {}

int mongrelkv_page_store::put(
        const std::string & tenant_id,
        const std::string & requested_handle,
        std::vector<uint8_t> && blob,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        std::string & err) {
    out_page.reset();
    if (!mongrelkv_validate_tenant(tenant_id)) {
        err = "invalid tenant_id";
        return 400;
    }
    if (!requested_handle.empty() && !mongrelkv_validate_handle(requested_handle)) {
        err = "invalid page_handle";
        return 400;
    }
    if (blob.empty() || blob.size() > mongrelkv_max_blob_bytes()) {
        err = "MongrelKV blob empty or exceeds maximum blob size limit";
        return 400;
    }

    auto page = std::make_shared<mongrelkv_stored_page>();
    page->tenant_id = tenant_id;
    page->blob      = std::move(blob);

    mongrelkv_page_summary summary;
    if (!parse_blob_into_bundle(page->blob.data(), page->blob.size(), page->parsed, summary, err)) {
        return 400;
    }

    const size_t charge_bytes = page->blob.retained_bytes();

    // Fast-reject 507 on a full store BEFORE expensive full-blob numeric scan + SHA-256 whenever the request cannot match an existing entry (preserving idempotent 200 & 409).
    {
        std::lock_guard<std::mutex> lock(mutex_);
        const bool store_full =
                entries_.size() >= max_entries_ ||
                charge_bytes > max_bytes_ ||
                cur_bytes_ > max_bytes_ - charge_bytes;
        if (store_full) {
            bool could_match_existing = false;
            if (!requested_handle.empty()) {
                could_match_existing = entries_.find(std::make_pair(tenant_id, requested_handle)) != entries_.end();
            } else {
                for (const auto & kv : entries_) {
                    if (kv.first.first == tenant_id && kv.second->blob.size() == page->blob.size()) {
                        could_match_existing = true;
                        break;
                    }
                }
            }
            if (!could_match_existing) {
                err = "MongrelKV page cache capacity exceeded";
                return 507;
            }
        }
    }

    bool num_ok = false;
    if (summary.format == MONGRELKV_FORMAT_MKKV) {
        num_ok = mongrelkv_validate_numeric(page->parsed.mkkv, err);
    } else if (summary.format == MONGRELKV_FORMAT_CHSP) {
        num_ok = mongrelkv_chsp_validate_numeric(page->parsed.chsp, err);
    } else {
        num_ok = mongrelkv_mhsp_validate_numeric(page->parsed.mhsp, err);
    }
    if (!num_ok) {
        return 400;
    }

    compute_blob_digests(page->blob.data(), page->blob.size(), page->sha256, page->crc32);
    page->crc32_hex        = mongrelkv_crc32_hex(page->crc32);
    page->format           = summary.format;
    page->scope_id         = summary.scope_id;
    page->n_kv_heads       = summary.n_kv_heads;
    page->n_tokens         = summary.n_tokens;
    page->n_layers         = summary.n_layers;
    page->has_local        = summary.has_local;
    page->has_recurrent    = summary.has_recurrent;
    page->decoded_bytes    = summary.decoded_bytes;
    page->numeric_verified = true;

    std::string handle = requested_handle;
    if (handle.empty()) {
        const std::string prefix = (summary.format == MONGRELKV_FORMAT_CHSP) ? "chsp_" :
                                   (summary.format == MONGRELKV_FORMAT_MHSP) ? "mhsp_" : "mkkv_";
        handle = prefix + page->sha256.substr(0, 32);
    }
    page->handle = handle;

    const auto key = std::make_pair(tenant_id, handle);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        if (mongrelkv_ct_equal(it->second->sha256, page->sha256) && it->second->crc32 == page->crc32) {
            out_page = it->second;
            return 200;
        }
        err = "page_handle already exists for tenant with different content SHA-256";
        return 409;
    }

    if (entries_.size() >= max_entries_ || charge_bytes > max_bytes_ || cur_bytes_ > max_bytes_ - charge_bytes) {
        err = "MongrelKV page cache capacity exceeded";
        return 507;
    }

    ++generation_;
    page->store_generation = generation_;
    cur_bytes_ += charge_bytes;
    entries_.emplace(key, page);
    out_page = page;
    return 200;
}

int mongrelkv_page_store::check_put_admission(
        const std::string & tenant_id,
        const std::string & handle,
        const std::string & sha256,
        uint32_t crc32,
        size_t blob_bytes,
        std::shared_ptr<const mongrelkv_stored_page> & out_existing,
        std::string & err) const {
    out_existing.reset();
    const auto key = std::make_pair(tenant_id, handle);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        if (mongrelkv_ct_equal(it->second->sha256, sha256) &&
            it->second->crc32 == crc32 &&
            it->second->blob.size() == blob_bytes) {
            out_existing = it->second;
            return 200;
        }
        err = "page_handle already exists for tenant with different content SHA-256";
        return 409;
    }
    if (entries_.size() >= max_entries_ || blob_bytes > max_bytes_ || cur_bytes_ > max_bytes_ - blob_bytes) {
        err = "MongrelKV page cache capacity exceeded";
        return 507;
    }
    return 0;
}

int mongrelkv_page_store::put_verified(
        const std::string & tenant_id,
        const std::string & requested_handle,
        const std::shared_ptr<const mongrelkv_stored_page> & verified_page,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        std::string & err) {
    out_page.reset();
    if (!mongrelkv_validate_tenant(tenant_id)) {
        err = "invalid tenant_id";
        return 400;
    }
    if (!requested_handle.empty() && !mongrelkv_validate_handle(requested_handle)) {
        err = "invalid page_handle";
        return 400;
    }
    if (!verified_page || !verified_page->numeric_verified ||
        verified_page->sha256.size() != 64u || verified_page->blob.empty() ||
        verified_page->blob.size() > mongrelkv_max_blob_bytes()) {
        err = "invalid unverified MongrelKV page";
        return 400;
    }

    std::string handle = requested_handle;
    if (handle.empty()) {
        const std::string prefix = (verified_page->format == MONGRELKV_FORMAT_CHSP) ? "chsp_" :
                                   (verified_page->format == MONGRELKV_FORMAT_MHSP) ? "mhsp_" : "mkkv_";
        handle = prefix + verified_page->sha256.substr(0, 32);
    }

    const auto key = std::make_pair(tenant_id, handle);
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(key);
    if (it != entries_.end()) {
        if (mongrelkv_ct_equal(it->second->sha256, verified_page->sha256) && it->second->crc32 == verified_page->crc32) {
            out_page = it->second;
            return 200;
        }
        err = "page_handle already exists for tenant with different content SHA-256";
        return 409;
    }

    const size_t sz = verified_page->blob.retained_bytes();
    if (entries_.size() >= max_entries_ || sz > max_bytes_ || cur_bytes_ > max_bytes_ - sz) {
        err = "MongrelKV page cache capacity exceeded";
        return 507;
    }

    ++generation_;
    std::shared_ptr<const mongrelkv_stored_page> stored_ptr;
    if (verified_page->tenant_id == tenant_id && verified_page->handle == handle) {
        stored_ptr = verified_page;
    } else {
        auto copy = std::make_shared<mongrelkv_stored_page>();
        copy->tenant_id        = tenant_id;
        copy->handle           = handle;
        copy->sha256           = verified_page->sha256;
        copy->crc32            = verified_page->crc32;
        copy->crc32_hex        = verified_page->crc32_hex;
        copy->blob             = verified_page->blob;
        copy->format           = verified_page->format;
        copy->scope_id         = verified_page->scope_id;
        copy->n_kv_heads       = verified_page->n_kv_heads;
        copy->n_tokens         = verified_page->n_tokens;
        copy->n_layers         = verified_page->n_layers;
        copy->has_local        = verified_page->has_local;
        copy->has_recurrent    = verified_page->has_recurrent;
        copy->decoded_bytes    = verified_page->decoded_bytes;
        copy->numeric_verified = true;
        copy->model_verified   = verified_page->model_verified;
        copy->store_generation = generation_;
        if (verified_page->parsed.valid) {
            mongrelkv_page_summary tmp_sum;
            std::string tmp_err;
            (void) parse_blob_into_bundle(copy->blob.data(), copy->blob.size(), copy->parsed, tmp_sum, tmp_err);
        }
        stored_ptr = std::move(copy);
    }

    cur_bytes_ += stored_ptr->blob.retained_bytes();
    entries_.emplace(key, stored_ptr);
    out_page = stored_ptr;
    return 200;
}

std::shared_ptr<const mongrelkv_stored_page> mongrelkv_page_store::get(
        const std::string & tenant_id,
        const std::string & handle) const {
    if (!mongrelkv_validate_tenant(tenant_id) || !mongrelkv_validate_handle(handle)) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(std::make_pair(tenant_id, handle));
    return it == entries_.end() ? nullptr : it->second;
}

bool mongrelkv_page_store::erase(
        const std::string & tenant_id,
        const std::string & handle) {
    if (!mongrelkv_validate_tenant(tenant_id) || !mongrelkv_validate_handle(handle)) {
        return false;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    auto it = entries_.find(std::make_pair(tenant_id, handle));
    if (it == entries_.end()) {
        return false;
    }
    cur_bytes_ -= it->second->blob.retained_bytes();
    entries_.erase(it);
    ++generation_;
    return true;
}

size_t mongrelkv_page_store::total_bytes() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return cur_bytes_;
}

size_t mongrelkv_page_store::entry_count() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return entries_.size();
}

uint64_t mongrelkv_page_store::generation() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return generation_;
}
