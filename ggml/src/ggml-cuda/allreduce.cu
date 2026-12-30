#include "common-context.cuh"
#include "common-math.cuh"
#include "allreduce.cuh"

#if !defined(GGML_USE_MUSA)

#include "convert.cuh"
#include "ggml-impl.h"

#include <algorithm>
#include <cfloat>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// AllReduce for tensor-parallel inference across two GPUs (CUDA or
// ROCm/HIP).
//
// Provides an in-place sum reduction over matching tensors on two GPUs
// in the same process.  Used by the tensor-split path alongside NCCL;
// targets setups without NVLink/xGMI, where data is exchanged between the
// GPUs by staging it through pinned host memory over PCIe.
//
// Two reduction strategies are selected per call by tensor size:
//
//   * Chunked kernel path (small reductions): a single CUDA kernel both
//     stages data through pinned host memory and performs the local sum.
//     Cross-GPU synchronization happens *inside the kernel* (busy-wait on
//     a host-memory flag), which keeps launch overhead low for the
//     latency-sensitive token-generation case.
//
//   * Copy-engine path (large reductions): the transfer is split into
//     D2H + H2D cudaMemcpyAsync chunks driven by the GPU's copy engine,
//     followed by a small device-side add kernel.  Cross-GPU
//     synchronization happens *outside the kernel*, via CUDA events
//     between streams.  This keeps the compute engine free while large
//     transfers are in flight, which matters for prefill-sized tensors.
//     Reductions larger than the per-call inner cap are processed by an
//     outer chunker that issues sequential inner calls.
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Cross-GPU signal mechanism
//
// One int per (slot, rank) pair in pinned host memory.  Each AR call writes a
// strictly increasing token (= the AR call number) into its own arrival int.
// The peer spins until its read of the other's arrival int equals the token
// it expects for this call -- a mismatch means the peer hasn't arrived yet.
// Tokens never repeat over realistic call rates (32-bit int wraps in tens of
// days at thousands of ARs/sec), so arrival ints don't need to be reset
// between calls; we initialize once at pipeline init and let the values
// accumulate.
//
// There is exactly one writer (the owning GPU) and one reader (the peer), so
// we don't need atomics.  A volatile store paired with __threadfence_system()
// provides the release ordering that makes the D2H writes visible system-wide
// before the arrival token is observed.
//
// atomicAdd_system() requires hostNativeAtomicSupported, which is unavailable
// on PCIe-attached consumer GPUs without NVLink, so the volatile path is the
// portable choice.
// ---------------------------------------------------------------------------

static __device__ __forceinline__ void ggml_cuda_ar_signal_set(int * p, int token) {
    *(volatile int *)p = token;
}
static __device__ __forceinline__ int ggml_cuda_ar_signal_get(const int * p) {
    return *(const volatile int *)p;
}
static __device__ __forceinline__ void ggml_cuda_ar_spin_sleep() {
#ifdef GGML_USE_HIP
    // Equals ~100ns at 2500 MHz (sleeps for n * [1,64] clock cycles)
    __builtin_amdgcn_s_sleep(4);
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __nanosleep(100);
#else
    NO_DEVICE_CODE;
#endif // GGML_USE_HIP
}

// Byte spacing between adjacent arrival ints.  64 bytes (one cache line)
// ensures each GPU/block's arrival slot lives on its own line, preventing
// false-sharing stalls on the polling GPU.
static constexpr size_t GGML_CUDA_AR_ARRIVAL_STRIDE = 64;

// Maximum number of blocks the chunked kernel launches with.  Each block
// stripes a disjoint slice of the data and synchronizes through its own
// arrival-token slot so multiple SMs can pump PCIe stores in parallel.  The
// arrival rings hold one slot per block up to this count.
static constexpr int GGML_CUDA_AR_MAX_BLOCKS = 64;

// ---------------------------------------------------------------------------
// Chunked kernel AllReduce -- 2 GPUs, supports float, half, and bfloat16.
//
// Both GPUs run this kernel simultaneously on independent streams.  sendbuf
// and recvbuf live in T_dst (the caller's tensor type); host_mine / host_other
// carry data in T_wire (the on-wire type, possibly narrower than T_dst -- e.g.
// T_dst=F32 with T_wire=BF16 halves the bytes pushed across PCIe).  When
// T_dst == T_wire the casts below are no-ops.
//
// Each GPU runs three phases:
//
//   Phase 1 (all threads): cast sendbuf (T_dst) -> T_wire and store as
//                          single-instruction-width vectors into host_mine.
//                          __threadfence_system() commits these writes to host
//                          memory.
//   Phase 2 (thread 0):    write token to arrival_mine; spin until
//                          arrival_other == token.
//   Phase 3 (all threads): read T_wire vectors from host_other, cast
//                          each element to T_dst, and sum with the local
//                          sendbuf value (also rounded through T_wire so that
//                          both GPUs truncate identically -- this guarantees
//                          bit-equivalent results across the two devices).
//
// Multi-block: blocks stripe vectors across (gridDim.x * blockDim.x) global
// threads to keep multiple SMs issuing PCIe stores in parallel.  Each block
// has its own arrival-token slot (offset by blockIdx.x * ARRIVAL_STRIDE);
// thread 0 of each block signals/spins on that slot independently of other
// blocks.  Tail elements (the leftover < ELEMS_PER_VEC at the end) are
// handled only by block 0 to avoid cross-block writes to the same slots.
// ---------------------------------------------------------------------------
template <typename T_dst, typename T_wire>
static __global__ void ggml_cuda_ar_kernel(
        const T_dst  *              sendbuf,
        T_dst        *              recvbuf,
        T_wire       * __restrict__ host_mine,
        const T_wire * __restrict__ host_other,
        int                         count,
        int *                       arrival_mine,
        int *                       arrival_other,
        int                         token) {

    // Vector unit for the wire type, sized to the arch's widest single-instruction
    // copy (16 B on Volta+).  Each phase-1 iter writes one vector to host memory;
    // each phase-3 iter reads one and produces ELEMS_PER_VEC sums.
    constexpr int ELEMS_PER_VEC = ggml_cuda_get_max_cpy_bytes() / sizeof(T_wire);
    constexpr int ARRIVAL_INTS  = (int)(GGML_CUDA_AR_ARRIVAL_STRIDE / sizeof(int));

    const int tid       = threadIdx.x;
    const int nt        = blockDim.x;
    const int bid       = blockIdx.x;
    const int gtid      = bid * nt + tid;
    const int gnt       = gridDim.x * nt;
    const int count_vec = count / ELEMS_PER_VEC;
    const int tail      = count_vec * ELEMS_PER_VEC;

    // Phase 1: cast sendbuf (T_dst) -> host_mine (T_wire) and store as vectors.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                wire[k] = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
            }
            ggml_cuda_memcpy_1<sizeof(wire)>(&host_mine[off], wire);
        }
        if (bid == 0 && tid < count - tail) {
            host_mine[tail + tid] = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
        }
    }

    // Commit this block's host writes before signalling.
    __threadfence_system();
    __syncthreads();

    // Phase 2: thread 0 of each block signals on its own arrival slot, then
    // spins for the matching slot from peer.  Per-block tokens mean blocks
    // proceed independently -- no inter-block barrier needed.
    if (tid == 0) {
        int       * my_slot    = arrival_mine  + bid * ARRIVAL_INTS;
        const int * other_slot = arrival_other + bid * ARRIVAL_INTS;

        ggml_cuda_ar_signal_set(my_slot, token);
        __threadfence_system(); // make our signal visible system-wide

        while (ggml_cuda_ar_signal_get(other_slot) != token) {
            ggml_cuda_ar_spin_sleep();
        }
    }

    __syncthreads();

    // Acquire peer's host_other writes (this block's stripe of them).
    __threadfence_system();

    // Phase 3: read peer's T_wire vector, cast both sides through T_wire for
    // bit-equivalence, sum in T_dst precision, and write back to recvbuf.
    {
        for (int i = gtid; i < count_vec; i += gnt) {
            const int off = i * ELEMS_PER_VEC;
            T_wire wire[ELEMS_PER_VEC];
            ggml_cuda_memcpy_1<sizeof(wire)>(wire, &host_other[off]);
            #pragma unroll
            for (int k = 0; k < ELEMS_PER_VEC; ++k) {
                const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[off + k]);
                recvbuf[off + k] = ggml_cuda_cast<T_dst>(
                    ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(wire[k]));
            }
        }
        if (bid == 0 && tid < count - tail) {
            const T_wire d_low = ggml_cuda_cast<T_wire>(sendbuf[tail + tid]);
            recvbuf[tail + tid] = ggml_cuda_cast<T_dst>(
                ggml_cuda_cast<float>(d_low) +
                ggml_cuda_cast<float>(host_other[tail + tid]));
        }
    }
}

// Combined load-convert-add kernel.  The peer's contribution arrives as T_src
// (which may be a lower-precision type than T_dst when the BF16 round-trip is
// active).  For bit-equivalence between the two GPUs, dst is first rounded
// through T_src's precision via ggml_cuda_cast -- peer already truncated its
// own value the same way before sending -- so both sides perform identical
// arithmetic.  When T_dst == T_src the round-trip cast is a no-op.
template <typename T_dst, typename T_src>
static __global__ void ggml_cuda_ar_add_kernel(
        T_dst       * __restrict__ dst,
        const T_src * __restrict__ src,
        int count) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int nt  = gridDim.x * blockDim.x;
    for (int i = tid; i < count; i += nt) {
        const T_src d_low = ggml_cuda_cast<T_src>(dst[i]);
        dst[i] = ggml_cuda_cast<T_dst>(
            ggml_cuda_cast<float>(d_low) + ggml_cuda_cast<float>(src[i]));
    }
}

// ---------------------------------------------------------------------------
// Pipeline structure
// ---------------------------------------------------------------------------

// Number of slots in the event / arrival ring.  Two slots are enough without
// a host wait.  A GPU writes slot N%2 in call N (AR or chunk) only after its
// call N-1 is done on the same stream.  Call N-1 needs the peer's call N-1
// signal (chunked kernel), or the peer's data after its compute stream
// (copy-engine path, via events).  Either way the peer's call N-2, the last
// reader of slot N%2, is done by then.
static constexpr int GGML_CUDA_AR_POOL_SIZE = 2;

// Maximum chunk size (bytes per GPU) handled by one chunked kernel launch.
// Larger tensors are reduced by issuing multiple chunked launches.
static constexpr size_t GGML_CUDA_AR_MAX_BYTES = 1024 * 1024; // 1 MB

// Copy-engine path: largest tensor accepted on this path; sets host_large /
// dev_tmp allocation size.
static constexpr size_t GGML_CUDA_AR_COPY_MAX_BYTES = 32 * 1024 * 1024; // 32 MB

// Per-call CE chunk-size heuristic: chunk_bytes = clamp(nbytes / 4, MIN, MAX).
// The /4 keeps ~4 chunks in flight at any moment (good D2H/H2D overlap with
// the peer); the clamps cover the cases where nbytes/4 is too small (per-
// memcpy fixed cost dominates) or too large (chunk-level pipelining stalls).
// Env var GGML_CUDA_AR_COPY_CHUNK_BYTES can override with a fixed value.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN = 512 * 1024;       // 512 KB
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX = 2 * 1024 * 1024;  // 2 MB
// Absolute floor that an env-var override is allowed to set; this caps the
// per-slot copy-event array.  256 KB -> up to 128 chunks per 32 MB tensor.
static constexpr size_t GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN = 256 * 1024;
static constexpr int GGML_CUDA_AR_COPY_MAX_CHUNKS =
    static_cast<int>((GGML_CUDA_AR_COPY_MAX_BYTES + GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN - 1) /
                    GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);

enum ggml_cuda_ar_method {
    GGML_CUDA_AR_METHOD_KERNEL_HOST, // chunked kernel, pinned host mailbox
    GGML_CUDA_AR_METHOD_KERNEL_P2P,  // chunked kernel, P2P mailbox
    GGML_CUDA_AR_METHOD_COPY_HOST,   // copy engine through pinned host memory
    GGML_CUDA_AR_METHOD_COPY_P2P,    // peer pull kernel
    GGML_CUDA_AR_METHOD_EXT,         // ext_fn (NCCL/RCCL)
    GGML_CUDA_AR_METHOD_COUNT,
};

static const char * const ggml_cuda_ar_method_names[GGML_CUDA_AR_METHOD_COUNT] = {
    "kernel-host", "kernel-p2p", "copy-host", "copy-p2p", "nccl",
};

static bool ggml_cuda_ar_method_is_copy(ggml_cuda_ar_method m) {
    return m == GGML_CUDA_AR_METHOD_COPY_HOST || m == GGML_CUDA_AR_METHOD_COPY_P2P;
}

static bool ggml_cuda_ar_method_is_p2p(ggml_cuda_ar_method m) {
    return m == GGML_CUDA_AR_METHOD_KERNEL_P2P || m == GGML_CUDA_AR_METHOD_COPY_P2P;
}

// finer steps for the small sizes of token generation, where the best grid changes fast with the size
static constexpr int    GGML_CUDA_AR_N_CLASSES = 9;
static constexpr size_t GGML_CUDA_AR_CLASS_BYTES[GGML_CUDA_AR_N_CLASSES] = {
    4*1024, 8*1024, 16*1024, 32*1024, 64*1024, 256*1024, 1024*1024, 4*1024*1024, 16*1024*1024,
};
// classes with a tuned chunked kernel grid, larger tensors run as chunks of GGML_CUDA_AR_MAX_BYTES
static constexpr int    GGML_CUDA_AR_N_GRID_CLASSES = 7;
static_assert(GGML_CUDA_AR_CLASS_BYTES[GGML_CUDA_AR_N_GRID_CLASSES - 1] == GGML_CUDA_AR_MAX_BYTES,
              "the last grid class must be the largest chunk");

struct ggml_cuda_ar_grid {
    int blocks;
    int threads;
};

struct ggml_cuda_ar_tuning {
    ggml_cuda_ar_grid   grid[2][GGML_CUDA_AR_N_GRID_CLASSES];  // [0: host mailbox, 1: P2P mailbox]
    ggml_cuda_ar_method best         [GGML_CUDA_AR_N_CLASSES];
    ggml_cuda_ar_method best_internal[GGML_CUDA_AR_N_CLASSES];  // used for the tensors ext_fn declines
    ggml_cuda_ar_method best_kernel  [GGML_CUDA_AR_N_CLASSES];  // used with GGML_CUDA_AR_COPY_THRESHOLD
    ggml_cuda_ar_method best_copy  [GGML_CUDA_AR_N_CLASSES];  // used with GGML_CUDA_AR_COPY_THRESHOLD
};

static int ggml_cuda_ar_size_class(size_t nbytes) {
    // the boundary between two classes is their geometric mean
    int c = 0;
    while (c < GGML_CUDA_AR_N_CLASSES - 1 &&
           (double) nbytes * nbytes > (double) GGML_CUDA_AR_CLASS_BYTES[c] * GGML_CUDA_AR_CLASS_BYTES[c + 1]) {
        c++;
    }
    return c;
}

struct ggml_cuda_ar_event_slot {
    cudaEvent_t app = nullptr;  // upstream computation complete
    cudaEvent_t cpy[GGML_CUDA_AR_COPY_MAX_CHUNKS] = {};  // copy-engine D2H chunks complete
    cudaEvent_t h2d = nullptr;  // copy-engine H2Ds complete (handoff AR stream -> compute stream)
};

// Mapped pinned host allocation: cudaHostAlloc + cudaHostGetDevicePointer
// in one place, with the host handle preserved for cudaFreeHost.  Used where
// the CPU never touches the buffer -- only the device reads/writes via the
// mapped device pointer.  Required on systems where cudaDevAttrCanUseHost-
// PointerForRegisteredMem is 0 and the host pointer can't be used as a
// device pointer.
struct ggml_cuda_ar_host_mapping {
    uint8_t * host = nullptr;   // cudaFreeHost handle; also the H-side ptr for cudaMemcpyAsync
    uint8_t * dev  = nullptr;   // device-side pointer for kernels / cudaMemset

    cudaError_t alloc(size_t bytes) {
        cudaError_t rc = cudaHostAlloc(reinterpret_cast<void **>(&host), bytes,
                                       cudaHostAllocPortable | cudaHostAllocMapped);
        if (rc != cudaSuccess) {
            host = nullptr;
            return rc;
        }
        rc = cudaHostGetDevicePointer(reinterpret_cast<void **>(&dev), host, 0);
        if (rc != cudaSuccess) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
        return rc;
    }

    void free() {
        if (host) {
            CUDA_CHECK(cudaFreeHost(host));
            host = nullptr;
            dev  = nullptr;
        }
    }
};

struct ggml_cuda_ar_pipeline {
    int      n_devices;
    int      devices[GGML_CUDA_MAX_DEVICES];
    size_t   buf_bytes;    // bytes per device in host_buf[]
    size_t   copy_bytes;   // bytes per device in host_large[] / dev_tmp[]
    bool     copy_threshold_set; // GGML_CUDA_AR_COPY_THRESHOLD is set, it then picks chunked kernel or copy engine
    size_t   copy_threshold;     // wire bytes from which the copy engine is used, 0 = never
    size_t   copy_chunk_bytes;
    size_t   bf16_threshold; // tensors >= this size (bytes) are reduced via FP32->BF16 round-trip; 0 disables
    int      kernel_blocks;  // chunked kernel: fixed block count, 0 = autotuned
    int      kernel_threads; // chunked kernel: fixed threads per block, 0 = autotuned
    ggml_cuda_ar_tuning tuning;
    uint64_t call_count;

    ggml_cuda_ar_ext_fn ext_fn;
    void *              ext_ctx;

    // Per-device resources.
    ggml_cuda_ar_host_mapping host_buf[GGML_CUDA_MAX_DEVICES];   // pinned staging (chunked kernel)
    ggml_cuda_ar_host_mapping host_large[GGML_CUDA_MAX_DEVICES]; // pinned staging (copy-engine)
    char *                    dev_tmp[GGML_CUDA_MAX_DEVICES];    // device scratch for copy-engine path
    cudaStream_t             streams[GGML_CUDA_MAX_DEVICES];   // non-blocking
    ggml_cuda_ar_event_slot  ev_pool[GGML_CUDA_MAX_DEVICES][GGML_CUDA_AR_POOL_SIZE];

    // Copy-engine: per-device "I finished reading my peer's host_large"
    // event.  Indexed by RECORDER device.  Recorded same-device on streams[i]
    // after stage 2's last H2D from host_large[peer].  Waited cross-device
    // by peer's stage-1 stream before the next AR overwrites host_large[peer].
    cudaEvent_t              host_large_read_done[GGML_CUDA_MAX_DEVICES];
    bool                     host_large_read_done_valid;

    // Copy-engine: per-device "my add_kernel is done with dev_tmp" event.
    // Recorded on the compute stream after each add_kernel; the AR stream
    // waits on it before the next copy_impl's H2D overwrites dev_tmp.  Lets us
    // single-buffer dev_tmp despite add_kernel running on a separate stream.
    cudaEvent_t              dev_tmp_kernel_done[GGML_CUDA_MAX_DEVICES];
    bool                     dev_tmp_kernel_done_valid;

    // Arrival ring: ARRIVAL_STRIDE bytes between adjacent ints.  Mapped pinned
    // memory; CPU never reads/writes -- only the kernel and cudaMemset.
    // Use ggml_cuda_ar_arrival_ptr() to index.
    ggml_cuda_ar_host_mapping arrival;

    // P2P mailbox: VRAM per device (uncached on HIP), written by the peer, read by the owner.
    // When p2p is set, the methods with P2P use these and peer access instead of host_buf / arrival / host_large.
    bool      p2p;
    uint8_t * p2p_buf[GGML_CUDA_MAX_DEVICES];      // POOL_SIZE * buf_bytes
    uint8_t * p2p_arrival[GGML_CUDA_MAX_DEVICES];  // POOL_SIZE * MAX_BLOCKS * ARRIVAL_STRIDE
};

// Base pointer for the (slot, rank) per-block token block.  The kernel adds
// blockIdx.x * (ARRIVAL_STRIDE/sizeof(int)) internally to land on its own slot.
static int * ggml_cuda_ar_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = ((size_t)slot * p->n_devices + rank) *
                          GGML_CUDA_AR_MAX_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->arrival.dev + offset);
}

// Grid of the chunked kernel for a chunk of wire_bytes.  Both GPUs compute the same value.
static ggml_cuda_ar_grid ggml_cuda_ar_kernel_grid(const ggml_cuda_ar_pipeline * p, bool p2p, size_t wire_bytes) {
    const int c = std::min(ggml_cuda_ar_size_class(wire_bytes), GGML_CUDA_AR_N_GRID_CLASSES - 1);
    ggml_cuda_ar_grid g = p->tuning.grid[p2p ? 1 : 0][c];
    if (p->kernel_threads > 0) {
        g.threads = p->kernel_threads;
    }
    if (p->kernel_blocks > 0) {
        g.blocks = p->kernel_blocks;
    }
    return g;
}

// P2P mode: base pointer for the per-block tokens that device `rank` waits on.
static int * ggml_cuda_ar_p2p_arrival_ptr(const ggml_cuda_ar_pipeline * p, int slot, int rank) {
    const size_t offset = (size_t) slot * GGML_CUDA_AR_MAX_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    return reinterpret_cast<int *>(p->p2p_arrival[rank] + offset);
}

static uint64_t ggml_cuda_ar_env_u64(const char * name, uint64_t default_value) {
    const char * value = getenv(name);
    if (value == nullptr || value[0] == '\0') {
        return default_value;
    }

    char * end = nullptr;
    const unsigned long long parsed = strtoull(value, &end, 10);
    return end != value ? (uint64_t) parsed : default_value;
}

struct ggml_cuda_ar_slot_info {
    int slot;
    int token;
};

static ggml_cuda_ar_slot_info ggml_cuda_ar_acquire_slot(ggml_cuda_ar_pipeline * p) {
    const int slot = static_cast<int>(p->call_count % GGML_CUDA_AR_POOL_SIZE);
    p->call_count++;

    return { slot, (int) p->call_count };
}

// Per-AR copy-engine chunk size: env-var override if set, else heuristic
// (clamp(nbytes/4, HEURISTIC_MIN, HEURISTIC_MAX)).
static size_t ggml_cuda_ar_chunk_bytes(const ggml_cuda_ar_pipeline * p, size_t nbytes) {
    if (p->copy_chunk_bytes > 0) {
        return p->copy_chunk_bytes;
    }
    return std::min(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MAX,
                    std::max(GGML_CUDA_AR_COPY_CHUNK_BYTES_HEURISTIC_MIN, nbytes / 4));
}

static void ggml_cuda_ar_wait_for_compute(
        ggml_cuda_ar_pipeline * p, ggml_backend_cuda_context * cuda_ctx, int rank, int slot) {
    ggml_cuda_ar_event_slot & ev = p->ev_pool[rank][slot];
    CUDA_CHECK(cudaEventRecord(ev.app, cuda_ctx->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(p->streams[rank], ev.app));
}

// ---------------------------------------------------------------------------
// Init / free
// ---------------------------------------------------------------------------

static void ggml_cuda_ar_p2p_free(ggml_cuda_ar_pipeline * p) {
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->p2p_buf[i] || p->p2p_arrival[i]) {
            ggml_cuda_set_device(p->devices[i]);
        }
        if (p->p2p_buf[i]) {
            CUDA_CHECK(cudaFree(p->p2p_buf[i]));
            p->p2p_buf[i] = nullptr;
        }
        if (p->p2p_arrival[i]) {
            CUDA_CHECK(cudaFree(p->p2p_arrival[i]));
            p->p2p_arrival[i] = nullptr;
        }
    }
    p->p2p = false;
}

static cudaError_t ggml_cuda_ar_p2p_malloc(uint8_t ** ptr, size_t size) {
#if defined(GGML_USE_HIP)
    // the owner reads the peer's stores from its own VRAM, its L2 must not hold stale lines
    return hipExtMallocWithFlags(reinterpret_cast<void **>(ptr), size, hipDeviceMallocUncached);
#else
    return cudaMalloc(reinterpret_cast<void **>(ptr), size);
#endif // defined(GGML_USE_HIP)
}

// Sets up the P2P mailbox. Returns false if it cannot be used, only the pinned host methods are used then.
static bool ggml_cuda_ar_p2p_init(ggml_cuda_ar_pipeline * p, bool peer_access) {
    GGML_ASSERT(p->n_devices == 2);

    if (!peer_access) {
        GGML_LOG_INFO("%s: peer access is not enabled (set GGML_CUDA_P2P), using the host mailbox\n", __func__);
        return false;
    }

    const int phys0 = ggml_cuda_info().devices[p->devices[0]].physical_device;
    const int phys1 = ggml_cuda_info().devices[p->devices[1]].physical_device;
    if (phys0 == phys1) {
        GGML_LOG_DEBUG("%s: both devices are on the same GPU, using the host mailbox\n", __func__);
        return false;
    }
    int access01 = 0;
    int access10 = 0;
    CUDA_CHECK(cudaDeviceCanAccessPeer(&access01, phys0, phys1));
    CUDA_CHECK(cudaDeviceCanAccessPeer(&access10, phys1, phys0));
    if (!access01 || !access10) {
        GGML_LOG_INFO("%s: no peer access between GPU %d and GPU %d, using the host mailbox\n", __func__, phys0, phys1);
        return false;
    }

    const size_t buf_total     = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    const size_t arrival_bytes = (size_t) GGML_CUDA_AR_POOL_SIZE * GGML_CUDA_AR_MAX_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (ggml_cuda_ar_p2p_malloc(&p->p2p_buf[i], buf_total) != cudaSuccess ||
            ggml_cuda_ar_p2p_malloc(&p->p2p_arrival[i], arrival_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            GGML_LOG_WARN("%s: mailbox allocation failed on device %d, using the host mailbox\n", __func__, p->devices[i]);
            ggml_cuda_ar_p2p_free(p);
            return false;
        }
    }

    // the zero fill must be complete before a peer can store into the mailbox
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        CUDA_CHECK(cudaMemset(p->p2p_buf[i], 0, buf_total));
        CUDA_CHECK(cudaMemset(p->p2p_arrival[i], 0, arrival_bytes));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    return true;
}

static void ggml_cuda_ar_autotune(ggml_cuda_ar_pipeline * p, ggml_backend_t * backends);

ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
        ggml_backend_t * backends, const int * devices, size_t n_devices, bool peer_access,
        ggml_cuda_ar_ext_fn ext_fn, void * ext_ctx) {

    if (n_devices != 2) {
        GGML_LOG_DEBUG("%s: internal AllReduce only supports n_devices=2 (got %zu); "
                       "falling back\n", __func__, n_devices);
        return nullptr;
    }

    // The chunked kernel uses __nanosleep (NVIDIA, sm70+) or
    // __builtin_amdgcn_s_sleep (AMD).
    for (size_t i = 0; i < n_devices; ++i) {
        const int cc = ggml_cuda_info().devices[devices[i]].cc;
        if (cc < GGML_CUDA_CC_VOLTA) {
            GGML_LOG_DEBUG("%s: internal AllReduce requires compute capability >= %d "
                           "(device %d has cc=%d); falling back\n",
                           __func__, GGML_CUDA_CC_VOLTA, devices[i], cc);
            return nullptr;
        }
    }

    auto * p = new ggml_cuda_ar_pipeline{};
    p->n_devices        = n_devices;
    p->copy_bytes       = GGML_CUDA_AR_COPY_MAX_BYTES;
    // 0 = use the per-call heuristic (default).  Non-zero env value forces a
    // fixed chunk size for diagnostics, with a floor at COPY_CHUNK_BYTES_MIN.
    p->copy_chunk_bytes = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_CHUNK_BYTES", 0);
    if (p->copy_chunk_bytes > 0 && p->copy_chunk_bytes < GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN) {
        GGML_LOG_WARN("%s: GGML_CUDA_AR_COPY_CHUNK_BYTES=%zu below minimum %zu; clamping\n",
                      __func__, p->copy_chunk_bytes, GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN);
        p->copy_chunk_bytes = GGML_CUDA_AR_COPY_CHUNK_BYTES_MIN;
    }
    // Default 1: BF16 round-trip is always on for F32 inputs (any non-zero
    // ne).  Set GGML_CUDA_AR_BF16_THRESHOLD=0 to disable, or to a larger
    // byte threshold to opt out for small tensors.
    p->bf16_threshold   = ggml_cuda_ar_env_u64("GGML_CUDA_AR_BF16_THRESHOLD", 1);
    // Diagnostics: fixed chunked-kernel grid.  0 = autotuned.
    p->kernel_blocks    = (int) std::min<uint64_t>(ggml_cuda_ar_env_u64("GGML_CUDA_AR_BLOCKS", 0), GGML_CUDA_AR_MAX_BLOCKS);
    p->kernel_threads   = (int) std::min<uint64_t>(ggml_cuda_ar_env_u64("GGML_CUDA_AR_THREADS", 0), 1024) / 64 * 64;
    p->ext_fn           = ext_fn;
    p->ext_ctx          = ext_ctx;
    for (size_t i = 0; i < n_devices; ++i) {
        p->devices[i] = devices[i];
    }

    // Per-device streams and event pools.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);

        cudaStream_t stream = nullptr;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaStreamCreateWithFlags failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        p->streams[i] = stream;

        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            bool ok =
                cudaEventCreateWithFlags(&p->ev_pool[i][s].app, cudaEventDisableTiming) == cudaSuccess &&
                cudaEventCreateWithFlags(&p->ev_pool[i][s].h2d, cudaEventDisableTiming) == cudaSuccess;
            for (int c = 0; ok && c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                ok = cudaEventCreateWithFlags(&p->ev_pool[i][s].cpy[c], cudaEventDisableTiming) == cudaSuccess;
            }
            if (!ok) {
                GGML_LOG_ERROR("%s: cudaEventCreate failed for device %d slot %d\n",
                               __func__, p->devices[i], s);
                ggml_cuda_ar_pipeline_free(p);
                return nullptr;
            }
        }

        if (cudaEventCreateWithFlags(&p->host_large_read_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for host_large_read_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaEventCreateWithFlags(&p->dev_tmp_kernel_done[i], cudaEventDisableTiming) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaEventCreate for dev_tmp_kernel_done failed for device %d\n",
                           __func__, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Arrival ring: cache-line padded so each GPU's int is on its own line.
    const size_t arrival_bytes =
        (size_t)GGML_CUDA_AR_POOL_SIZE * n_devices *
        GGML_CUDA_AR_MAX_BLOCKS * GGML_CUDA_AR_ARRIVAL_STRIDE;
    if (p->arrival.alloc(arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: alloc for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }
    ggml_cuda_set_device(p->devices[0]);
    if (cudaMemset(p->arrival.dev, 0, arrival_bytes) != cudaSuccess) {
        GGML_LOG_ERROR("%s: cudaMemset for arrival ring failed (%zu bytes)\n",
                       __func__, arrival_bytes);
        ggml_cuda_ar_pipeline_free(p);
        return nullptr;
    }

    // Per-device pinned staging buffers -- POOL_SIZE-deep ring so the chunked-
    // kernel can write the next slot's data while the peer is still reading
    // the previous slot's. Indexed by (slot * buf_bytes) at the call site.
    p->buf_bytes = GGML_CUDA_AR_MAX_BYTES;
    const size_t host_buf_total = (size_t) GGML_CUDA_AR_POOL_SIZE * p->buf_bytes;
    for (size_t i = 0; i < n_devices; ++i) {
        if (p->host_buf[i].alloc(host_buf_total) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for staging failed (%zu bytes)\n",
                           __func__, host_buf_total);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // Copy-engine path: pinned host staging + device scratch, sized for the
    // largest tensor we accept on this path (GGML_CUDA_AR_COPY_MAX_BYTES).
    // dev_tmp is single-buffered; cross-AR safety is enforced by an explicit
    // cross-stream wait in copy_impl on the prior AR's add_kernel-done event.
    for (size_t i = 0; i < n_devices; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        if (p->host_large[i].alloc(p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: alloc for large staging failed (%zu bytes)\n",
                           __func__, p->copy_bytes);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
        if (cudaMalloc(reinterpret_cast<void **>(&p->dev_tmp[i]), p->copy_bytes) != cudaSuccess) {
            GGML_LOG_ERROR("%s: cudaMalloc for copy scratch failed (%zu bytes) on device %d\n",
                           __func__, p->copy_bytes, p->devices[i]);
            ggml_cuda_ar_pipeline_free(p);
            return nullptr;
        }
    }

    // The host mailbox and host_large above stay allocated, the autotuning compares them with the P2P methods.
    p->p2p = ggml_cuda_ar_p2p_init(p, peer_access);

    GGML_LOG_INFO("%s: initialized AllReduce pipeline: %zu GPUs, "
                  "%zu KB chunked kernel staging (%s) + %zu MB copy-engine staging per GPU\n",
                  __func__, n_devices, p->buf_bytes >> 10, p->p2p ? "pinned host and P2P mailbox" : "pinned host",
                  p->copy_bytes >> 20);

    ggml_cuda_ar_autotune(p, backends);

    // read after the autotuning, which must not be limited by it
    p->copy_threshold_set = getenv("GGML_CUDA_AR_COPY_THRESHOLD") != nullptr;
    p->copy_threshold     = ggml_cuda_ar_env_u64("GGML_CUDA_AR_COPY_THRESHOLD", 0);

    return p;
}

void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * p) {
    if (!p) {
        return;
    }

    // Drain all in-flight kernels before tearing down resources.
    for (int i = 0; i < p->n_devices; ++i) {
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));
        }
    }

    ggml_cuda_ar_p2p_free(p);

    for (int i = 0; i < p->n_devices; ++i) {
        p->host_buf[i].free();
        p->host_large[i].free();
        if (p->dev_tmp[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaFree(p->dev_tmp[i]));
        }
        ggml_cuda_set_device(p->devices[i]);
        for (int s = 0; s < GGML_CUDA_AR_POOL_SIZE; ++s) {
            if (p->ev_pool[i][s].app) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].app)); }
            for (int c = 0; c < GGML_CUDA_AR_COPY_MAX_CHUNKS; ++c) {
                if (p->ev_pool[i][s].cpy[c]) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].cpy[c])); }
            }
            if (p->ev_pool[i][s].h2d) { CUDA_CHECK(cudaEventDestroy(p->ev_pool[i][s].h2d)); }
        }
        if (p->host_large_read_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->host_large_read_done[i]));
        }
        if (p->dev_tmp_kernel_done[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventDestroy(p->dev_tmp_kernel_done[i]));
        }
        if (p->streams[i]) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamDestroy(p->streams[i]));
        }
    }
    p->arrival.free();
    delete p;
}

// ---------------------------------------------------------------------------
// Dispatch
// ---------------------------------------------------------------------------

// Asymmetric copy_impl: data sent over PCIe in T_src precision (one element of
// nbytes per ne element); accumulated locally into a T_dst buffer.  When
// T_src == T_dst this is the original homogeneous reduction.  When they differ
// (e.g. BF16 wire / F32 accumulator) the add kernel rounds dst through T_src
// for bit-equivalence between GPUs and we skip the otherwise-needed
// post-conversion entirely.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const size_t chunk_bytes = ggml_cuda_ar_chunk_bytes(p, nbytes);
    GGML_ASSERT(chunk_bytes > 0);

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;
    const size_t copy_chunks = (nbytes + chunk_bytes - 1) / chunk_bytes;
    GGML_ASSERT(copy_chunks <= GGML_CUDA_AR_COPY_MAX_CHUNKS);

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: both GPUs copy their local contribution to pinned host memory.
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);

        // Wait for peer's H2D from our host_large[i] (recorded in the
        // previous AR's stage 2) to complete before we overwrite host_large[i].
        // host_large_read_done[peer] = peer finished reading host_large[i].
        // No-op on the first AR -- no prior record exists.
        if (p->host_large_read_done_valid) {
            const int peer = 1 - i;
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->host_large_read_done[peer]));
        }

        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaMemcpyAsync(
                p->host_large[i].host + offset, reinterpret_cast<char *>(src_buf[i]) + offset, this_bytes,
                cudaMemcpyDeviceToHost, p->streams[i]));
            CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[c], p->streams[i]));
        }
    }

    // Stage 2: each GPU waits for each peer D2H chunk, pulls that chunk back to
    // local device scratch (dev_tmp), then performs one device-local add over
    // the assembled peer tensor.  The H2Ds run on the AR stream (copy engine)
    // and the add_kernel runs on the caller's compute stream, so the AR stream
    // stays pure-copy and avoids an in-stream copy->compute engine switch every
    // AR.  dev_tmp is single-buffered: the AR stream waits cross-stream on the
    // prior AR's add_kernel-done event before overwriting it.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        // Wait for the previous AR's add_kernel (on the compute stream) to
        // finish reading dev_tmp before our H2D overwrites it.  No-op on the
        // first copy_impl call.
        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }

        for (size_t c = 0; c < copy_chunks; ++c) {
            const size_t offset = c * chunk_bytes;
            const size_t this_bytes = (nbytes - offset) < chunk_bytes ?
                (nbytes - offset) : chunk_bytes;

            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[c]));
            CUDA_CHECK(cudaMemcpyAsync(
                p->dev_tmp[i] + offset, p->host_large[peer].host + offset, this_bytes,
                cudaMemcpyHostToDevice, p->streams[i]));
        }

        // Mark our reads of host_large[peer] complete so peer's next AR can
        // safely overwrite it.
        CUDA_CHECK(cudaEventRecord(p->host_large_read_done[i], p->streams[i]));

        // Hand off from AR stream (copy engine) to compute stream: compute
        // stream waits for all H2Ds to finish, then runs the add_kernel.
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        // Record dev_tmp-released on the compute stream so the next copy_impl
        // can wait for the kernel to finish before overwriting dev_tmp.
        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
    }
    p->host_large_read_done_valid = true;
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Copies nbytes from the peer's VRAM with 16 byte loads.  On 2x MI100 this is much faster than
// cudaMemcpyPeerAsync, which runs on SDMA there and reached only ~2.3 GB/s for peer copies.
static __global__ void ggml_cuda_ar_peer_pull_kernel(
        char * __restrict__ dst, const char * __restrict__ src, size_t nbytes) {
    const size_t n16    = nbytes / 16;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t k = (size_t) blockIdx.x * blockDim.x + threadIdx.x; k < n16; k += stride) {
        reinterpret_cast<int4 *>(dst)[k] = reinterpret_cast<const int4 *>(src)[k];
    }
    if (blockIdx.x == 0 && n16*16 + threadIdx.x < nbytes) {
        dst[n16*16 + threadIdx.x] = src[n16*16 + threadIdx.x];
    }
}

// Copy-engine path with the P2P mailbox: each GPU pulls the peer's src into dev_tmp
// with ggml_cuda_ar_peer_pull_kernel instead of D2H + H2D through host_large, so the
// data crosses the link once.  Same events and dev_tmp handling as copy_impl.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_peer_copy_impl(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        size_t                  nbytes) {
    GGML_ASSERT(p->n_devices == 2);
    GGML_ASSERT(nbytes <= p->copy_bytes);
    GGML_ASSERT(ne <= std::numeric_limits<int>::max());

    const int slot = ggml_cuda_ar_acquire_slot(p).slot;

    ggml_backend_cuda_context * cuda_ctx[2] = {};

    // Stage 1: src is ready for the peer once the compute stream is done (cpy[0]).
    for (int i = 0; i < 2; ++i) {
        ggml_cuda_set_device(p->devices[i]);
        cuda_ctx[i] = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
        GGML_ASSERT(cuda_ctx[i]->device == p->devices[i]);

        ggml_cuda_ar_wait_for_compute(p, cuda_ctx[i], i, slot);
        if (!compute[i]) {
            CUDA_CHECK(cudaMemsetAsync(src_buf[i], 0, nbytes, p->streams[i]));
        }
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].cpy[0], p->streams[i]));
    }

    // Stage 2: pull the peer's src into dev_tmp on the AR stream.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        if (p->dev_tmp_kernel_done_valid) {
            CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->dev_tmp_kernel_done[i]));
        }
        CUDA_CHECK(cudaStreamWaitEvent(p->streams[i], p->ev_pool[peer][slot].cpy[0]));
        const int pull_block_size = 256;
        const int pull_blocks     = (int) std::min<size_t>(1024, std::max<size_t>(1, nbytes / (16*pull_block_size)));
        ggml_cuda_ar_peer_pull_kernel<<<pull_blocks, pull_block_size, 0, p->streams[i]>>>(
            p->dev_tmp[i], reinterpret_cast<const char *>(src_buf[peer]), nbytes);
        CUDA_CHECK(cudaGetLastError());
        CUDA_CHECK(cudaEventRecord(p->ev_pool[i][slot].h2d, p->streams[i]));
    }

    // Stage 3: add on the compute stream.  The add overwrites src (in place, or the BF16
    // temp goes back to the pool), so it also waits until the peer has pulled src.
    for (int i = 0; i < 2; ++i) {
        const int peer = 1 - i;
        ggml_cuda_set_device(p->devices[i]);

        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[i][slot].h2d));
        CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx[i]->stream(), p->ev_pool[peer][slot].h2d));

        const int block_size = 256;
        int n_blocks = (int) ((ne + block_size - 1) / block_size);
        if (n_blocks > 1024) {
            n_blocks = 1024;
        }
        ggml_cuda_ar_add_kernel<T_dst, T_src><<<n_blocks, block_size, 0, cuda_ctx[i]->stream()>>>(
            dst_buf[i],
            reinterpret_cast<const T_src *>(p->dev_tmp[i]),
            (int) ne);
        CUDA_CHECK(cudaGetLastError());

        CUDA_CHECK(cudaEventRecord(p->dev_tmp_kernel_done[i], cuda_ctx[i]->stream()));
    }
    p->dev_tmp_kernel_done_valid = true;

    return true;
}

// Outer-level chunker: copy_impl handles up to copy_bytes per call (limited by
// the host_large / dev_tmp allocation size).  When the full AR exceeds that,
// slice the tensor into copy_bytes-sized pieces and call copy_impl repeatedly.
// Each slice goes through its own stage 1 -> stage 2 cycle and acquires its own
// slot, so cross-AR fences and pool wraparound work the same way as for any
// other sequence of small ARs.
template <typename T_src, typename T_dst>
static bool ggml_cuda_ar_allreduce_copy_outer(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        T_src * const           src_buf[GGML_CUDA_MAX_DEVICES],
        T_dst * const           dst_buf[GGML_CUDA_MAX_DEVICES],
        const bool              compute[GGML_CUDA_MAX_DEVICES],
        int64_t                 ne,
        bool                    p2p) {
    const int64_t outer_max_elems = (int64_t) (p->copy_bytes / sizeof(T_src));
    GGML_ASSERT(outer_max_elems > 0);

    bool ok = true;
    for (int64_t outer_start = 0; outer_start < ne && ok; outer_start += outer_max_elems) {
        const int64_t outer_ne     = std::min(outer_max_elems, ne - outer_start);
        const size_t  outer_nbytes = (size_t) outer_ne * sizeof(T_src);

        T_src * src[GGML_CUDA_MAX_DEVICES] = {};
        T_dst * dst[GGML_CUDA_MAX_DEVICES] = {};
        for (int i = 0; i < p->n_devices; ++i) {
            src[i] = src_buf[i] + outer_start;
            dst[i] = dst_buf[i] + outer_start;
        }
        if (p2p) {
            ok = ggml_cuda_ar_allreduce_peer_copy_impl<T_src, T_dst>(
                p, backends, src, dst, compute, outer_ne, outer_nbytes);
        } else {
            ok = ggml_cuda_ar_allreduce_copy_impl<T_src, T_dst>(
                p, backends, src, dst, compute, outer_ne, outer_nbytes);
        }
    }
    return ok;
}

bool ggml_cuda_ar_allreduce(
        ggml_cuda_ar_pipeline * p,
        ggml_backend_t        * backends,
        ggml_tensor           ** tensors) {
    GGML_ASSERT(p != nullptr);

    const int n = p->n_devices;
    GGML_ASSERT(n == 2);

    const ggml_type input_type = tensors[0]->type;
    GGML_ASSERT(input_type == GGML_TYPE_F32 || input_type == GGML_TYPE_F16 || input_type == GGML_TYPE_BF16);

    const int64_t ne = ggml_nelements(tensors[0]);
    GGML_ASSERT(ne > 0);

    const size_t   input_nbytes = ggml_nbytes(tensors[0]);

    // BF16 round-trip: F32 inputs >= bf16_threshold are converted to BF16 for
    // the reduction (chunked or copy-engine), halving on-wire bytes. Matches
    // NCCL's behaviour. The pre-conversion zeroes inactive shards so the
    // inner paths see them as already-prepared compute tensors.
    const bool use_bf16 =
        input_type == GGML_TYPE_F32 &&
        p->bf16_threshold > 0 &&
        input_nbytes >= p->bf16_threshold;

    const ggml_type kernel_type = use_bf16 ? GGML_TYPE_BF16 : input_type;
    const size_t    type_size   = ggml_type_size(kernel_type);
    GGML_ASSERT(p->buf_bytes >= type_size);
    const size_t    nbytes      = (size_t) ne * type_size;

    const int c = ggml_cuda_ar_size_class(nbytes);
    ggml_cuda_ar_method method = p->tuning.best[c];
    if (p->copy_threshold_set) {
        const bool copy = p->copy_threshold > 0 && nbytes >= p->copy_threshold;
        method = copy ? p->tuning.best_copy[c] : p->tuning.best_kernel[c];
    }
    if (method == GGML_CUDA_AR_METHOD_EXT) {
        if (p->ext_fn(p->ext_ctx, tensors)) {
            return true;
        }
        method = p->tuning.best_internal[c];
    }
    const bool p2p = ggml_cuda_ar_method_is_p2p(method);
    GGML_ASSERT(!p2p || p->p2p);

    bool compute_flag[GGML_CUDA_MAX_DEVICES] = {};
    for (int i = 0; i < n; ++i) {
        compute_flag[i] = (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // No upper bound: copy_outer slices reductions larger than copy_bytes into copy_bytes-sized pieces.
    const bool use_copy_engine = ggml_cuda_ar_method_is_copy(method);

    // BF16 inactive-shard zeroing: when use_bf16 is on, the combined kernel
    // (chunked kernel path) and the combined add kernel (copy_engine path)
    // both accumulate into the F32 tensor data directly, so an inactive
    // shard's accumulator must start at zero.
    if (use_bf16) {
        for (int i = 0; i < n; ++i) {
            if (!compute_flag[i]) {
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                ggml_cuda_set_device(p->devices[i]);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, (size_t) ne * sizeof(float), cuda_ctx->stream()));
            }
        }
    }

    // Pre-convert F32 -> BF16 into bf16_tmp ONLY for the copy_engine + use_bf16
    // path; the chunked kernel path's combined kernel does the conversion
    // inline as it writes to host_buf.
    ggml_cuda_pool_alloc<nv_bfloat16> bf16_tmp[GGML_CUDA_MAX_DEVICES];
    void * copy_src_ptr[GGML_CUDA_MAX_DEVICES] = {};

    if (use_copy_engine && use_bf16) {
        to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
        for (int i = 0; i < n; ++i) {
            auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
            GGML_ASSERT(cuda_ctx->device == p->devices[i]);
            bf16_tmp[i].pool = &cuda_ctx->pool();
            bf16_tmp[i].alloc(ne);
            ggml_cuda_set_device(p->devices[i]);
            if (compute_flag[i]) {
                to_bf16(tensors[i]->data, bf16_tmp[i].get(), ne, cuda_ctx->stream());
                CUDA_CHECK(cudaGetLastError());
            } else {
                CUDA_CHECK(cudaMemsetAsync(bf16_tmp[i].get(), 0, nbytes, cuda_ctx->stream()));
            }
            copy_src_ptr[i] = bf16_tmp[i].get();
        }
    }

    bool ok = true;
    if (use_copy_engine) {
        // After up-front BF16 conversion, the tmp buffers already hold the
        // (possibly zeroed-for-inactive) data, so the inner path can treat
        // every shard as compute.
        bool inner_compute[GGML_CUDA_MAX_DEVICES];
        for (int i = 0; i < n; ++i) {
            inner_compute[i] = use_bf16 ? true : compute_flag[i];
        }

        // Dispatch into copy_impl with explicit src/dst types.  When use_bf16
        // is on, the wire type is BF16 (src = bf16_tmp) and the accumulator
        // is F32 (dst = tensors[i]->data); the combined add kernel rounds dst
        // through BF16 for bit-equivalence and writes F32 directly, so no
        // post-conversion is needed.  Otherwise src == dst (same native type).
        if (use_bf16) {
            GGML_ASSERT(kernel_type == GGML_TYPE_BF16);
            nv_bfloat16 * src[GGML_CUDA_MAX_DEVICES] = {};
            float       * dst[GGML_CUDA_MAX_DEVICES] = {};
            for (int i = 0; i < n; ++i) {
                src[i] = static_cast<nv_bfloat16 *>(copy_src_ptr[i]);
                dst[i] = static_cast<float *>(tensors[i]->data);
            }
            ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, float>(
                p, backends, src, dst, inner_compute, ne, p2p);
        } else {
            switch (kernel_type) {
                case GGML_TYPE_F32: {
                    float * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<float *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<float, float>(
                        p, backends, buf, buf, inner_compute, ne, p2p);
                    break;
                }
                case GGML_TYPE_BF16: {
                    nv_bfloat16 * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<nv_bfloat16 *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<nv_bfloat16, nv_bfloat16>(
                        p, backends, buf, buf, inner_compute, ne, p2p);
                    break;
                }
                case GGML_TYPE_F16: {
                    half * buf[GGML_CUDA_MAX_DEVICES] = {};
                    for (int i = 0; i < n; ++i) {
                        buf[i] = static_cast<half *>(tensors[i]->data);
                    }
                    ok = ggml_cuda_ar_allreduce_copy_outer<half, half>(
                        p, backends, buf, buf, inner_compute, ne, p2p);
                    break;
                }
                default:
                    GGML_ASSERT(false);
            }
        }
    } else {
        // host_buf carries T_wire-typed data; max_chunk_elems is the count that
        // fits in one host_buf at the wire size.
        const size_t max_chunk_elems = p->buf_bytes / type_size;
        const size_t input_type_size = ggml_type_size(input_type);

        // Chunked kernel path runs entirely on the caller's compute stream:
        // since AR is a barrier here, same-stream ordering subsumes any
        // cross-stream event handshake that the copy-engine path needs, and
        // skips the cross-stream scheduling overhead that was hurting the
        // small-tensor (tg) latency on the AR-stream variant.
        for (int64_t chunk_start = 0; chunk_start < ne; chunk_start += (int64_t) max_chunk_elems) {
            const size_t remaining_elems = (size_t) (ne - chunk_start);
            const size_t chunk_elems = remaining_elems < max_chunk_elems ? remaining_elems : max_chunk_elems;
            const size_t chunk_dst_bytes  = chunk_elems * input_type_size;

            const auto [slot, token] = ggml_cuda_ar_acquire_slot(p);
            const ggml_cuda_ar_grid grid = ggml_cuda_ar_kernel_grid(p, p2p, chunk_elems * type_size);

            for (int i = 0; i < n; ++i) {
                const int peer = 1 - i;  // valid for n == 2 only
                ggml_cuda_set_device(p->devices[i]);
                auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backends[i]->context);
                GGML_ASSERT(cuda_ctx->device == p->devices[i]);
                cudaStream_t stream = cuda_ctx->stream();

                char * data = static_cast<char *>(tensors[i]->data) + chunk_start * (int64_t) input_type_size;

                // Match NCCL/meta-backend semantics: inactive shards contribute
                // zeros.  On the BF16 path the F32 tensor data was already
                // zeroed up-front (above), so per-chunk zeroing isn't needed.
                if (!compute_flag[i] && !use_bf16) {
                    CUDA_CHECK(cudaMemsetAsync(data, 0, chunk_dst_bytes, stream));
                }

                // host mailbox: write our own buffer, read the peer's.
                // P2P mailbox: write into the peer's VRAM, read our own.
                uint8_t       * mbox_send    = p->host_buf[i].dev    + (size_t) slot * p->buf_bytes;
                const uint8_t * mbox_recv    = p->host_buf[peer].dev + (size_t) slot * p->buf_bytes;
                int           * arrival_send = ggml_cuda_ar_arrival_ptr(p, slot, i);
                int           * arrival_wait = ggml_cuda_ar_arrival_ptr(p, slot, peer);
                if (p2p) {
                    mbox_send    = p->p2p_buf[peer] + (size_t) slot * p->buf_bytes;
                    mbox_recv    = p->p2p_buf[i]    + (size_t) slot * p->buf_bytes;
                    arrival_send = ggml_cuda_ar_p2p_arrival_ptr(p, slot, peer);
                    arrival_wait = ggml_cuda_ar_p2p_arrival_ptr(p, slot, i);
                }

#define LAUNCH_AR_KERNEL(T_dst, T_wire) \
                ggml_cuda_ar_kernel<T_dst, T_wire><<<dim3(grid.blocks), dim3(grid.threads), 0, stream>>>( \
                    reinterpret_cast<const T_dst *>(data), \
                    reinterpret_cast<T_dst *>(data), \
                    reinterpret_cast<T_wire *>(mbox_send), \
                    reinterpret_cast<const T_wire *>(mbox_recv), \
                    static_cast<int>(chunk_elems), \
                    arrival_send, \
                    arrival_wait, \
                    token)

                if (use_bf16) {
                    GGML_ASSERT(input_type == GGML_TYPE_F32);
                    LAUNCH_AR_KERNEL(float, nv_bfloat16);
                } else {
                    switch (input_type) {
                        case GGML_TYPE_F32:  LAUNCH_AR_KERNEL(float,       float);       break;
                        case GGML_TYPE_F16:  LAUNCH_AR_KERNEL(half,        half);        break;
                        case GGML_TYPE_BF16: LAUNCH_AR_KERNEL(nv_bfloat16, nv_bfloat16); break;
                        default: GGML_ASSERT(false);
                    }
                }

#undef LAUNCH_AR_KERNEL
                CUDA_CHECK(cudaGetLastError());
            }
        }
    }

    return ok;
}

static __global__ void ggml_cuda_ar_gate_kernel(const int * flag, int value) {
    for (int i = 0; i < (1 << 20) && ggml_cuda_ar_signal_get(flag) != value; ++i) {
        ggml_cuda_ar_spin_sleep();
    }
}

struct ggml_cuda_ar_tuner {
    ggml_cuda_ar_pipeline *   p          = nullptr;
    ggml_backend_t *          backends   = nullptr;
    void *                    buf[2]     = {};
    ggml_tensor               tensors[2] = {};
    ggml_cuda_ar_host_mapping gate;
    int                       gate_value = 0;
    cudaEvent_t               ev_start[2] = {};
    cudaEvent_t               ev_end[2]   = {};
    bool                      had_stream[2] = {};
    bool                      had_pool[2]   = {};

    ggml_backend_cuda_context * cuda_ctx(int i) const {
        return static_cast<ggml_backend_cuda_context *>(backends[i]->context);
    }

    bool init(size_t buf_bytes) {
        for (int i = 0; i < 2; ++i) {
            const ggml_backend_cuda_context * ctx = cuda_ctx(i);
            had_stream[i] = ctx->streams[ctx->device][ctx->curr_stream_no] != nullptr;
            had_pool[i]   = ctx->pools  [ctx->device][ctx->curr_stream_no] != nullptr;
        }
        if (gate.alloc(sizeof(int)) != cudaSuccess) {
            return false;
        }
        *(volatile int *) gate.host = gate_value;
        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            if (cudaMalloc(&buf[i], buf_bytes) != cudaSuccess ||
                cudaMemset(buf[i], 0, buf_bytes) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_start[i], cudaEventDefault) != cudaSuccess ||
                cudaEventCreateWithFlags(&ev_end[i], cudaEventDefault) != cudaSuccess) {
                return false;
            }
            CUDA_CHECK(cudaDeviceSynchronize());
        }
        return true;
    }

    ~ggml_cuda_ar_tuner() {
        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaStreamSynchronize(p->streams[i]));

            // drop the backend stream and pool if only the autotuning created them, so that the backend
            // creates them on first use as without the autotuning and does not keep the tuning buffers
            ggml_backend_cuda_context * ctx = cuda_ctx(i);
            cudaStream_t & stream = ctx->streams[ctx->device][ctx->curr_stream_no];
            if (stream != nullptr) {
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            if (!had_pool[i]) {
                ctx->pools[ctx->device][ctx->curr_stream_no].reset();
            }
            if (!had_stream[i] && stream != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(stream));
                stream = nullptr;
            }

            if (buf[i]) {
                CUDA_CHECK(cudaFree(buf[i]));
            }
            if (ev_start[i]) {
                CUDA_CHECK(cudaEventDestroy(ev_start[i]));
            }
            if (ev_end[i]) {
                CUDA_CHECK(cudaEventDestroy(ev_end[i]));
            }
        }
        gate.free();

        // all work is done, the next AllReduce must not wait for events of a destroyed stream
        p->host_large_read_done_valid = false;
        p->dev_tmp_kernel_done_valid  = false;
    }

    // F32 tensors that reduce to wire_bytes on the wire
    void set_size(size_t wire_bytes) {
        const int64_t ne = wire_ne(p, wire_bytes);
        for (int i = 0; i < 2; ++i) {
            ggml_tensor & t = tensors[i];
            t = {};
            t.type  = GGML_TYPE_F32;
            t.flags = GGML_TENSOR_FLAG_COMPUTE;
            t.data  = buf[i];
            t.ne[0] = ne;
            t.ne[1] = t.ne[2] = t.ne[3] = 1;
            t.nb[0] = sizeof(float);
            t.nb[1] = t.nb[2] = t.nb[3] = ne * sizeof(float);
        }
    }

    static int64_t wire_ne(const ggml_cuda_ar_pipeline * p, size_t wire_bytes) {
        const bool bf16 = p->bf16_threshold > 0 && 2*wire_bytes >= p->bf16_threshold;
        return (int64_t) (wire_bytes / (bf16 ? sizeof(nv_bfloat16) : sizeof(float)));
    }

    // time per AllReduce in us with the current p->tuning, FLT_MAX on failure
    float measure(int n_iter, bool warmup) {
        ggml_tensor * t[2] = { &tensors[0], &tensors[1] };

        // not timed: grows the memory pools and lets NCCL connect before the streams are gated
        if (warmup && !ggml_cuda_ar_allreduce(p, backends, t)) {
            return FLT_MAX;
        }
        cudaStream_t streams[2];
        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            streams[i] = cuda_ctx(i)->stream();
            CUDA_CHECK(cudaStreamSynchronize(streams[i]));
        }

        gate_value++;
        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            ggml_cuda_ar_gate_kernel<<<1, 1, 0, streams[i]>>>(reinterpret_cast<const int *>(gate.dev), gate_value);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaEventRecord(ev_start[i], streams[i]));
        }
        const int64_t t_start = ggml_time_us();
        bool ok = true;
        for (int it = 0; it < n_iter && ok; ++it) {
            ok = ggml_cuda_ar_allreduce(p, backends, t);
        }
        const int64_t t_host = ggml_time_us() - t_start;
        for (int i = 0; i < 2; ++i) {
            ggml_cuda_set_device(p->devices[i]);
            CUDA_CHECK(cudaEventRecord(ev_end[i], streams[i]));
        }
        *(volatile int *) gate.host = gate_value;

        float t_gpu_ms = 0.0f;
        for (int i = 0; i < 2; ++i) {
            float ms = 0.0f;
            CUDA_CHECK(cudaEventSynchronize(ev_end[i]));
            CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start[i], ev_end[i]));
            t_gpu_ms = std::max(t_gpu_ms, ms);
        }
        if (!ok) {
            return FLT_MAX;
        }
        // a slow host is the limit when it cannot queue the work as fast as the GPUs run it
        return std::max(1000.0f*t_gpu_ms, (float) t_host) / n_iter;
    }

    // coordinate descent, starts at the grid of the next smaller class; sets the best grid and returns its time
    float tune_grid(int mailbox, int c, int n_iter) {
        static constexpr int blocks [] = { 1, 2, 4, 8, 16, 32, 64 };
        static constexpr int threads[] = { 64, 128, 256, 512, 1024 };
        constexpr int nb = sizeof(blocks)  / sizeof(blocks[0]);
        constexpr int nt = sizeof(threads) / sizeof(threads[0]);
        static_assert(blocks[nb - 1] == GGML_CUDA_AR_MAX_BLOCKS, "blocks must cover GGML_CUDA_AR_MAX_BLOCKS");

        ggml_cuda_ar_grid & grid = p->tuning.grid[mailbox][c];
        float t[nb][nt];
        for (auto & row : t) {
            std::fill(std::begin(row), std::end(row), -1.0f);
        }
        bool warmup = true;
        auto eval = [&](int bi, int ti) {
            if (t[bi][ti] < 0.0f) {
                grid = { blocks[bi], threads[ti] };
                t[bi][ti] = measure(n_iter, warmup);
                warmup = false;
            }
            return t[bi][ti];
        };

        int bb = 3; // 8 blocks
        int tb = 2; // 256 threads
        if (c > 0) {
            const ggml_cuda_ar_grid prev = p->tuning.grid[mailbox][c - 1];
            const int * b = std::find(blocks,  blocks  + nb, prev.blocks);
            const int * h = std::find(threads, threads + nt, prev.threads);
            bb = b != blocks  + nb ? (int) (b - blocks)  : bb;
            tb = h != threads + nt ? (int) (h - threads) : tb;
        }
        eval(bb, tb);

        // The time over threads can have more than one minimum, so all threads are tried.
        // Blocks are hill climbed, also along the diagonals that keep blocks x threads.
        static constexpr int moves[][2] = { { -1, 0 }, { 1, 0 }, { 1, -1 }, { -1, 1 } };
        for (bool moved = true; moved; ) {
            moved = false;
            for (int ti = 0; ti < nt && p->kernel_threads == 0; ++ti) {
                if (eval(bb, ti) < eval(bb, tb)) {
                    tb    = ti;
                    moved = true;
                }
            }
            for (const auto & move : moves) {
                if (p->kernel_blocks > 0 || (move[1] != 0 && p->kernel_threads > 0)) {
                    continue; // fixed by the env
                }
                for (;;) {
                    const int bi = bb + move[0];
                    const int ti = tb + move[1];
                    if (bi < 0 || bi >= nb || ti < 0 || ti >= nt || eval(bi, ti) >= eval(bb, tb)) {
                        break;
                    }
                    bb    = bi;
                    tb    = ti;
                    moved = true;
                }
            }
        }
        grid = { blocks[bb], threads[tb] };
        return t[bb][tb];
    }
};

// everything the result of the autotuning depends on
struct ggml_cuda_ar_tuning_key {
    int    devices[2];
    bool   p2p;
    bool   ext;
    size_t bf16_threshold;
    int    kernel_blocks;
    int    kernel_threads;

    bool operator==(const ggml_cuda_ar_tuning_key & o) const {
        return devices[0] == o.devices[0] && devices[1] == o.devices[1] && p2p == o.p2p && ext == o.ext &&
               bf16_threshold == o.bf16_threshold && kernel_blocks == o.kernel_blocks && kernel_threads == o.kernel_threads;
    }
};

static void ggml_cuda_ar_autotune(ggml_cuda_ar_pipeline * p, ggml_backend_t * backends) {
    // defaults in case the autotuning cannot run
    for (auto & grids : p->tuning.grid) {
        std::fill(std::begin(grids), std::end(grids), ggml_cuda_ar_grid{ 8, 256 });
    }
    for (int c = 0; c < GGML_CUDA_AR_N_CLASSES; ++c) {
        p->tuning.best_kernel[c] = p->p2p ? GGML_CUDA_AR_METHOD_KERNEL_P2P : GGML_CUDA_AR_METHOD_KERNEL_HOST;
        p->tuning.best_copy[c]   = p->p2p ? GGML_CUDA_AR_METHOD_COPY_P2P   : GGML_CUDA_AR_METHOD_COPY_HOST;
        p->tuning.best[c] = GGML_CUDA_AR_CLASS_BYTES[c] > GGML_CUDA_AR_MAX_BYTES ? p->tuning.best_copy[c] : p->tuning.best_kernel[c];
        p->tuning.best_internal[c] = p->tuning.best[c];
    }

    // contexts for the same GPUs are often created more than once per process
    static std::mutex mutex;
    static std::vector<std::pair<ggml_cuda_ar_tuning_key, ggml_cuda_ar_tuning>> cache;
    std::lock_guard<std::mutex> lock(mutex);

    const ggml_cuda_ar_tuning_key key = {
        { p->devices[0], p->devices[1] }, p->p2p, p->ext_fn != nullptr, p->bf16_threshold, p->kernel_blocks, p->kernel_threads,
    };
    for (const auto & entry : cache) {
        if (entry.first == key) {
            p->tuning = entry.second;
            return;
        }
    }

    ggml_cuda_ar_tuner tu;
    tu.p        = p;
    tu.backends = backends;
    if (!tu.init(ggml_cuda_ar_tuner::wire_ne(p, GGML_CUDA_AR_CLASS_BYTES[GGML_CUDA_AR_N_CLASSES - 1]) * sizeof(float))) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: cannot allocate the autotuning buffers, using default settings\n", __func__);
        return;
    }

    const int64_t t_start = ggml_time_us();
    std::string summary;
    for (int c = 0; c < GGML_CUDA_AR_N_CLASSES; ++c) {
        const int64_t t_class = ggml_time_us();
        const int     n_meas  = tu.gate_value;
        const size_t bytes  = GGML_CUDA_AR_CLASS_BYTES[c];
        const int    n_iter = bytes < GGML_CUDA_AR_MAX_BYTES ? 16 : 4;
        tu.set_size(bytes);

        float t[GGML_CUDA_AR_METHOD_COUNT];
        std::fill(std::begin(t), std::end(t), FLT_MAX);
        for (int m = 0; m < GGML_CUDA_AR_METHOD_COUNT; ++m) {
            const ggml_cuda_ar_method method = (ggml_cuda_ar_method) m;
            if ((ggml_cuda_ar_method_is_p2p(method) && !p->p2p) || (method == GGML_CUDA_AR_METHOD_EXT && !p->ext_fn)) {
                continue;
            }
            p->tuning.best[c] = method;
            const bool kernel = method == GGML_CUDA_AR_METHOD_KERNEL_HOST || method == GGML_CUDA_AR_METHOD_KERNEL_P2P;
            if (kernel && c < GGML_CUDA_AR_N_GRID_CLASSES) {
                t[m] = tu.tune_grid(ggml_cuda_ar_method_is_p2p(method) ? 1 : 0, c, n_iter);
            } else {
                t[m] = tu.measure(n_iter, true);
            }
        }

        auto fastest = [&](std::initializer_list<ggml_cuda_ar_method> methods) {
            ggml_cuda_ar_method best = *methods.begin();
            for (ggml_cuda_ar_method m : methods) {
                if (t[m] < t[best]) {
                    best = m;
                }
            }
            return best;
        };
        p->tuning.best_kernel[c] = fastest({ GGML_CUDA_AR_METHOD_KERNEL_HOST, GGML_CUDA_AR_METHOD_KERNEL_P2P });
        p->tuning.best_copy[c]   = fastest({ GGML_CUDA_AR_METHOD_COPY_HOST,   GGML_CUDA_AR_METHOD_COPY_P2P });
        p->tuning.best_internal[c] = fastest({ p->tuning.best_kernel[c], p->tuning.best_copy[c] });
        p->tuning.best[c]          = fastest({ p->tuning.best_internal[c], GGML_CUDA_AR_METHOD_EXT });

        const int gc = std::min(c, GGML_CUDA_AR_N_GRID_CLASSES - 1);
        GGML_LOG_DEBUG("%s: %8zu bytes (%d measurements, %.0f ms): kernel-host %.1f us (%dx%d), kernel-p2p %.1f us (%dx%d), copy-host %.1f us, copy-p2p %.1f us, nccl %.1f us\n",
                       __func__, bytes, tu.gate_value - n_meas, (ggml_time_us() - t_class) / 1000.0,
                       t[0] == FLT_MAX ? -1.0f : t[0], p->tuning.grid[0][gc].blocks, p->tuning.grid[0][gc].threads,
                       t[1] == FLT_MAX ? -1.0f : t[1], p->tuning.grid[1][gc].blocks, p->tuning.grid[1][gc].threads,
                       t[2] == FLT_MAX ? -1.0f : t[2], t[3] == FLT_MAX ? -1.0f : t[3], t[4] == FLT_MAX ? -1.0f : t[4]);

        const ggml_cuda_ar_method best = p->tuning.best[c];
        char buf[64];
        if (best == GGML_CUDA_AR_METHOD_KERNEL_HOST || best == GGML_CUDA_AR_METHOD_KERNEL_P2P) {
            const ggml_cuda_ar_grid g = p->tuning.grid[ggml_cuda_ar_method_is_p2p(best) ? 1 : 0][gc];
            snprintf(buf, sizeof(buf), " %zu%s %s %dx%d,", bytes >= 1024*1024 ? bytes >> 20 : bytes >> 10, bytes >= 1024*1024 ? "M" : "K",
                     ggml_cuda_ar_method_names[best], g.blocks, g.threads);
        } else {
            snprintf(buf, sizeof(buf), " %zu%s %s,", bytes >= 1024*1024 ? bytes >> 20 : bytes >> 10, bytes >= 1024*1024 ? "M" : "K",
                     ggml_cuda_ar_method_names[best]);
        }
        summary += buf;
    }
    summary.pop_back();

    GGML_LOG_INFO("%s: autotuned in %.0f ms:%s\n", __func__, (ggml_time_us() - t_start) / 1000.0, summary.c_str());
    cache.emplace_back(key, p->tuning);
}

#else // defined(GGML_USE_MUSA)

// MUSA lacks the host-mapped pinned-memory APIs (cudaHostAllocPortable
// / cudaHostAllocMapped / cudaHostGetDevicePointer) and a device-side
// sleep intrinsic that this implementation relies on, so the internal
// AllReduce is unavailable there. The dispatcher in ggml-cuda.cu treats
// a nullptr pipeline as "init failed" and silently falls back to the meta
// backend's generic AllReduce.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(ggml_backend_t *, const int *, size_t, bool, ggml_cuda_ar_ext_fn, void *) {
    return nullptr;
}
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline *) {
}
bool ggml_cuda_ar_allreduce(ggml_cuda_ar_pipeline *, ggml_backend_t *, ggml_tensor **) {
    return false;
}

#endif // !defined(GGML_USE_MUSA)
