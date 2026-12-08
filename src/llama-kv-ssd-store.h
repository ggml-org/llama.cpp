// 4 KiB-aligned temporary NVMe backing store for sparse KV blocks (Win11 IoRing / IOCP / POSIX O_DIRECT / macOS F_NOCACHE).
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

    // pre-register a 4 KiB-aligned read buffer with Win11 IoRing; pass (nullptr, 0) to unregister
    bool register_read_buffer(void * base_aligned, size_t bytes);

    // src_aligned must be 4 KiB-aligned with n_blocks * block_bytes() bytes
    bool write_blocks(uint64_t first_block, const void * src_aligned, uint64_t n_blocks);

    bool read_blocks_batch(const read_req * reqs, size_t count);

    bool submit_read_batch(const read_req * reqs, size_t count);
    bool wait_read_batch();

private:
    struct impl;
    impl *      impl_        = nullptr;
    uint64_t    block_bytes_ = 0;
    uint64_t    max_blocks_  = 0;
    std::string path_;
};
