#pragma once

#include "qwen35-protocol.h"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace q35_hex {

struct cdsp_domain_desc {
    int         domain_id   = 3;
    int         instance_id = 0;
    std::string name        = "cdsp";
};

struct rpcmem_arena {
    struct domain_map_entry {
        uint32_t ref_count = 0;
        uint64_t handle    = 0;
    };

    uint8_t *                                 base     = nullptr;
    int                                       fd       = -1;
    size_t                                    size     = 0;
    bool                                      pinned   = false;
    bool                                      extended = false;
    std::mutex                                map_mu;
    std::unordered_map<int, domain_map_entry> mapped_domains;

    rpcmem_arena() = default;
    ~rpcmem_arena();

    rpcmem_arena(const rpcmem_arena &)            = delete;
    rpcmem_arena & operator=(const rpcmem_arena &) = delete;

    bool alloc(size_t req_size, bool pin_va, bool align_2mb, std::string & err);
    bool map_to_domain(int dom_id, uint64_t handle, std::string & err);
    void unmap_from_domain(int dom_id, uint64_t handle);
    void release_all(const uint64_t * handles, uint32_t n_handles);
    void release(uint64_t handle);
};

class htp_driver_session {
public:
    htp_driver_session() = default;
    ~htp_driver_session();

    htp_driver_session(const htp_driver_session &)            = delete;
    htp_driver_session & operator=(const htp_driver_session &) = delete;

    static bool     probe_arch(int & out_arch, std::string & err);
    static uint32_t select_n_npu(std::vector<cdsp_domain_desc> & out_domains, std::string & err);

    bool open(const cdsp_domain_desc & dom, uint32_t n_npu, uint32_t rank, std::string & err);
    bool start(const q35_session_cfg & cfg, std::string & err);
    void stop();
    void close();

    int      domain_id()        const { return domain_id_; }
    uint64_t handle()           const { return handle_; }
    uint32_t prof_mode()        const { return prof_mode_; }
    uint32_t max_trace_events() const { return max_trace_events_; }
    uint32_t step_flags()       const { return step_flags_; }

    bool enqueue(
        const q35_step_req & req_in,
        std::string &        err);

    bool wait_response(
        const q35_step_req & req_in,
        const uint8_t *      io_base,
        q35_step_rsp &       rsp,
        std::string &        err);

private:
    void dump_profile(const q35_step_req & req, const q35_step_rsp & rsp, const uint8_t * io_base);

    int           domain_id_        = 3; // CDSP_DOMAIN_ID
    int           arch_             = 0;
    uint32_t      n_npu_            = 1;
    uint32_t      rank_             = 0;
    std::string   dom_name_;
    uint64_t      handle_           = 0;
    void *        queue_            = nullptr;
    uint64_t      queue_id_         = 0;
    uint64_t      seq_no_           = 0;
    uint32_t      prof_mode_        = 0;
    uint32_t      max_trace_events_ = Q35_DEFAULT_TRACE_EVENTS;
    int           oppoll_           = 0;
    uint32_t      power_mode_       = HTP_POWER_MODE_BURST;
    uint32_t      step_flags_       = 0;
    q35_io_layout io_layout_        = {};
    bool          started_          = false;
};

class htp_driver_group {
public:
    htp_driver_group() = default;
    ~htp_driver_group();

    htp_driver_group(const htp_driver_group &)            = delete;
    htp_driver_group & operator=(const htp_driver_group &) = delete;

    bool open(std::string & err);
    bool start(const q35_session_cfg * cfgs, std::string & err);
    void stop();
    void close();

    uint32_t                   n_npu() const { return n_npu_; }
    htp_driver_session &       rank(uint32_t r) { return sessions_[r]; }
    const htp_driver_session & rank(uint32_t r) const { return sessions_[r]; }

    bool submit_and_wait_all(
        const q35_step_req & req,
        const uint8_t *      io_base,
        q35_step_rsp *       rsps,
        std::string &        err);

private:
    uint32_t           n_npu_ = 0;
    htp_driver_session sessions_[Q35_MAX_NPU];
};

} // namespace q35_hex
