// 4 KiB-aligned NVMe backing store for offloaded sparse KV blocks.
//
// Uses a temporary filesystem file (DELETE_ON_CLOSE / unlinked on exit) with
// unbuffered async I/O: Windows 11 IoRing (single-syscall batch submit with
// pre-registered file handle & buffer) with automatic IOCP fallback, and
// O_DIRECT / F_NOCACHE pread/pwrite on POSIX.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

class llama_kv_ssd_store {
public:
    struct read_req {
        uint64_t block_id    = 0;       // starting block index in the file
        void *   dst_aligned = nullptr; // 4 KiB-aligned destination (e.g. L2 RAM cache slot)
        uint32_t n_blocks    = 1;       // contiguous blocks to read
    };

    llama_kv_ssd_store() = default;
    ~llama_kv_ssd_store();

    llama_kv_ssd_store(const llama_kv_ssd_store &) = delete;
    llama_kv_ssd_store & operator=(const llama_kv_ssd_store &) = delete;

    // Open a new temporary backing file in `dir` (empty -> OS temp dir; /var/tmp on POSIX).
    // `block_bytes` must be a non-zero multiple of 4,096.
    bool open(const std::string & dir, uint64_t block_bytes, uint64_t max_blocks, std::string * err = nullptr);
    void close();

    bool is_open() const;
    bool using_ioring() const;
    bool ioring_registered() const;

    uint64_t            block_bytes() const { return block_bytes_; }
    uint64_t            max_blocks()  const { return max_blocks_; }
    const std::string & path()        const { return path_; }

    // Pre-register a contiguous 4 KiB-aligned read buffer with Win11 IoRing so subsequent
    // read SQEs use IoRingBufferRefFromIndexAndOffset without per-SQE kernel page pinning.
    // Pass (nullptr, 0) to unregister before freeing the buffer. No-op on non-IoRing backends.
    bool register_read_buffer(void * base_aligned, size_t bytes);

    // Write `n_blocks` contiguous blocks starting at `first_block`.
    // `src_aligned` must be 4 KiB-aligned and hold `n_blocks * block_bytes()` bytes.
    bool write_blocks(uint64_t first_block, const void * src_aligned, uint64_t n_blocks);

    // Read a batch of blocks directly into 4 KiB-aligned destination buffers.
    bool read_blocks_batch(const read_req * reqs, size_t count);

    // Non-blocking submit / wait pair for overlapping I/O across shards.
    bool submit_read_batch(const read_req * reqs, size_t count);
    bool wait_read_batch();

private:
    struct impl;
    impl *      impl_        = nullptr;
    uint64_t    block_bytes_ = 0;
    uint64_t    max_blocks_  = 0;
    std::string path_;
};
