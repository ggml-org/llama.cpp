#include "transport.h"
#include "log.h"

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#     define NOMINMAX
#  endif
#  include <windows.h>
#  include <winsock2.h>
#else
#  include <arpa/inet.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <netdb.h>
#  include <unistd.h>
#endif
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>

#ifdef GGML_RPC_RDMA
#  include <infiniband/verbs.h>
#  include <array>
#  include <cerrno>
#  include <chrono>
#  include <cstdio>
#  include <time.h>
#  ifndef _WIN32
#    include <net/if.h>
#    include <poll.h>
#  endif
#  ifdef GGML_RPC_RDMA_APPLE
#    include "transport-apple.h"
#  else
#    include <rdma/rdma_cma.h>
#    include <cerrno>
#  endif
#endif // GGML_RPC_RDMA

#ifdef _WIN32
typedef SOCKET sockfd_t;
using ssize_t = __int64;
#else
typedef int sockfd_t;
#endif

#ifdef GGML_RPC_RDMA
static constexpr size_t RDMA_GID_SIZE = 16;            // RoCE GID / IB GID is always 16 bytes
using rdma_gid_t = std::array<uint8_t, RDMA_GID_SIZE>;
#endif // GGML_RPC_RDMA

#if defined(GGML_RPC_RDMA) && !defined(GGML_RPC_RDMA_APPLE)
static constexpr size_t RDMA_CHUNK    = 256 * 1024;   // 256 KiB per send/recv (fits default 8 MiB memlock)
static constexpr int    RDMA_RX_DEPTH = 24;            // pre-posted recv ring: 24 × 256 KiB = 6 MiB
// keep polling the CQ for this long after the last activity, then sleep until the next completion
static constexpr auto   RDMA_SPIN_TIME = std::chrono::milliseconds(100);

static constexpr uint32_t RDMA_CM_MAGIC      = 0x4d435752; // tags caps as rdma_cm, not a manual QPN/GID setup
static constexpr int      RDMA_CM_TIMEOUT_MS = 10000;
static constexpr uint32_t RDMA_CM_MAX_INLINE = 64;         // irdma rejects 128 and above

struct rdma_conn {
    struct ibv_context * ctx = nullptr;
    struct ibv_pd * pd  = nullptr;
    struct ibv_cq * scq = nullptr;   // send completions
    struct ibv_cq * rcq = nullptr;   // recv completions
    struct ibv_qp * qp  = nullptr;
    struct ibv_comp_channel * ch = nullptr; // CQ events, so an idle connection can sleep instead of spinning

    std::chrono::steady_clock::time_point last_active; // last completion or posted send

    void          * tx_buf = nullptr;
    struct ibv_mr * tx_mr  = nullptr;

    void          * rx_buf = nullptr; // RDMA_RX_DEPTH × RDMA_CHUNK contiguous
    struct ibv_mr * rx_mr  = nullptr;
    int             rx_head = 0;

    // received slot that is only partly consumed, so recv sizes need not match send sizes
    int             rx_cur  = -1;
    size_t          rx_off  = 0;
    size_t          rx_len  = 0;

    uint32_t        max_inline = 0;

    // set when the QP comes from rdma_cm; the cm id then owns ctx, pd and qp
    struct rdma_event_channel * cm_ch        = nullptr;
    struct rdma_cm_id         * cm_id        = nullptr;
    struct rdma_cm_id         * cm_listen_id = nullptr;

    uint8_t * rx_slot(int i) const {
        return static_cast<uint8_t *>(rx_buf) + static_cast<size_t>(i) * RDMA_CHUNK;
    }

    bool post_rx(int i) {
        struct ibv_sge sge = {};
        sge.addr   = (uintptr_t)rx_slot(i);
        sge.length = RDMA_CHUNK;
        sge.lkey   = rx_mr->lkey;
        struct ibv_recv_wr wr = {}, * bad = nullptr;
        wr.wr_id   = (uint64_t)i;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        return ibv_post_recv(qp, &wr, &bad) == 0;
    }

    // separate send and recv CQs on one completion channel; irdma rejects a QP that shares a CQ
    bool create_cqs() {
        // without a completion channel rdma_poll() spins all the time, as before
        ch  = ibv_create_comp_channel(ctx);
        scq = ibv_create_cq(ctx, 16, nullptr, ch, 0);
        rcq = ibv_create_cq(ctx, RDMA_RX_DEPTH + 4, nullptr, ch, 0);
        return scq && rcq;
    }

    ibv_qp_init_attr qp_init_attr(uint32_t inline_size) const {
        ibv_qp_init_attr qia = {};
        qia.send_cq = scq;
        qia.recv_cq = rcq;
        qia.qp_type = IBV_QPT_RC;
        qia.cap.max_send_wr     = 4;
        qia.cap.max_recv_wr     = RDMA_RX_DEPTH + 4;
        qia.cap.max_send_sge    = 1;
        qia.cap.max_recv_sge    = 1;
        qia.cap.max_inline_data = inline_size;
        return qia;
    }

    bool alloc_bufs() {
        tx_buf = aligned_alloc(4096, RDMA_CHUNK);
        rx_buf = aligned_alloc(4096, static_cast<size_t>(RDMA_RX_DEPTH) * RDMA_CHUNK);
        if (!tx_buf || !rx_buf) return false;
        tx_mr = ibv_reg_mr(pd, tx_buf, RDMA_CHUNK, IBV_ACCESS_LOCAL_WRITE);
        rx_mr = ibv_reg_mr(pd, rx_buf, static_cast<size_t>(RDMA_RX_DEPTH) * RDMA_CHUNK,
                           IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
        return tx_mr && rx_mr;
    }

    bool post_rx_all() {
        for (int i = 0; i < RDMA_RX_DEPTH; i++) {
            if (!post_rx(i)) return false;
        }
        return true;
    }

    ~rdma_conn() {
        if (tx_mr) ibv_dereg_mr(tx_mr);
        if (rx_mr) ibv_dereg_mr(rx_mr);
        free(tx_buf);
        free(rx_buf);
        if (cm_id && cm_id->qp) {
            rdma_disconnect(cm_id);
            rdma_destroy_qp(cm_id);
        } else if (qp) {
            ibv_destroy_qp(qp);
        }
        if (scq) ibv_destroy_cq(scq);
        if (rcq) ibv_destroy_cq(rcq);
        if (ch)  ibv_destroy_comp_channel(ch);
        if (cm_ch) {
            // ctx and pd belong to the cm id
            if (cm_id)        rdma_destroy_id(cm_id);
            if (cm_listen_id) rdma_destroy_id(cm_listen_id);
            rdma_destroy_event_channel(cm_ch);
            return;
        }
        if (pd)  ibv_dealloc_pd(pd);
        if (ctx) ibv_close_device(ctx);
    }
};

// Local RDMA parameters captured during the probe phase and later consumed
// by rdma_activate() after the remote side's caps arrive via HELLO.
struct rdma_local_info {
    uint32_t qpn     = 0;
    uint32_t psn     = 0;
    uint8_t  gid[RDMA_GID_SIZE] = {};
    uint8_t  ib_port = 0;
    int      gid_idx = 0;
    enum ibv_mtu path_mtu = IBV_MTU_1024;
};

struct rdma_caps {
    uint32_t qpn;
    uint32_t psn;
    uint8_t  gid[RDMA_GID_SIZE];
};

static_assert(sizeof(rdma_caps) == RPC_CONN_CAPS_SIZE, "rdma_caps must match conn_caps size");

// Native IB and iWARP have no IP-mapped GIDs, so the RoCE probe cannot match them
// (and iWARP cannot reach RTS with a manual transition anyway). For those, the
// listening peer advertises the port of an rdma_cm listener instead of a
// QPN/GID, and rdma_cm resolves the path. The connecting side advertises
// port 0: it dials, it does not listen.
struct rdma_cm_caps {
    uint32_t magic;
    uint16_t port;
    uint8_t  pad[18];
};

static_assert(sizeof(rdma_cm_caps) == RPC_CONN_CAPS_SIZE, "rdma_cm_caps must match conn_caps size");

#endif // GGML_RPC_RDMA && !GGML_RPC_RDMA_APPLE

struct socket_t::impl {
    impl(sockfd_t fd, bool listen_side = false) : use_rdma(false), listen_side(listen_side), fd(fd) {}
    ~impl();
    bool send_data(const void * data, size_t size);
    bool recv_data(void * data, size_t size);
    bool flush();
    void get_caps(uint8_t * local_caps);
    void update_caps(const uint8_t * remote_caps);

#ifdef GGML_RPC_RDMA
    std::optional<rdma_gid_t> rdma_build_target_gid();

#  ifdef GGML_RPC_RDMA_APPLE
    std::unique_ptr<apple_rdma> rdma;
#  else
    bool rdma_probe();
    bool rdma_send(const void * data, size_t size);
    bool rdma_recv(void * data, size_t size);
    bool tcp_peer_closed();
    bool rdma_activate(uint32_t remote_qpn, uint32_t remote_psn, const uint8_t * remote_gid);
    bool rdma_poll(struct ibv_cq * cq, struct ibv_wc * wc);
    bool rdma_wait_event();

    bool rdma_cm_probe();
    bool rdma_cm_activate(uint16_t remote_port);
    bool rdma_cm_setup_qp(struct rdma_cm_id * id);

    enum rdma_mode { RDMA_MODE_NONE, RDMA_MODE_ROCE, RDMA_MODE_CM };

    std::unique_ptr<rdma_conn> rdma;
    rdma_local_info            rdma_local = {};
    rdma_mode                  mode         = RDMA_MODE_NONE;
    uint16_t                   rdma_cm_port = 0;
#  endif
#endif // GGML_RPC_RDMA
    bool     use_rdma;
    bool     listen_side;
    sockfd_t fd;
};

socket_t::impl::~impl() {
#ifdef GGML_RPC_RDMA
    rdma.reset();
#endif // GGML_RPC_RDMA
    LOG_DBG("[%s] closing socket %d\n", __func__, this->fd);
#ifdef _WIN32
    if (fd != INVALID_SOCKET) closesocket(this->fd);
#else
    if (fd >= 0) close(this->fd);
#endif
}

#ifdef GGML_RPC_RDMA

// Build a RoCE GID-shaped 16-byte target from a TCP socket's local address.
// Used to match the socket's local IP against the kernel's GID table so that
// a single memcmp handles IPv4, IPv4-mapped IPv6, and native IPv6 uniformly:
//   AF_INET                -> ::ffff:a.b.c.d  (bytes 10-11 = 0xff, last 4 = IPv4)
//   AF_INET6 (IPv4-mapped) -> ::ffff:a.b.c.d  (already in GID shape)
//   AF_INET6 (native v6)   -> the 16-byte IPv6 address as-is
// Returns std::nullopt on unsupported family or getsockname failure.
std::optional<rdma_gid_t> socket_t::impl::rdma_build_target_gid() {
    sockaddr_storage addr = {};
    socklen_t addr_len = sizeof(addr);
    if (getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &addr_len) != 0) {
        return std::nullopt;
    }
    rdma_gid_t target = {};
    if (addr.ss_family == AF_INET) {
        const auto * a = reinterpret_cast<const sockaddr_in *>(&addr);
        target[10] = 0xff;
        target[11] = 0xff;
        memcpy(&target[12], &a->sin_addr, 4);
        return target;
    }
    if (addr.ss_family == AF_INET6) {
        const auto * a = reinterpret_cast<const sockaddr_in6 *>(&addr);
        memcpy(target.data(), &a->sin6_addr, RDMA_GID_SIZE);
        return target;
    }
    return std::nullopt;
}

#ifndef GGML_RPC_RDMA_APPLE

bool socket_t::impl::tcp_peer_closed() {
    if (fd < 0) return false;
#ifndef _WIN32
    struct pollfd pfd = { fd, POLLIN | POLLRDHUP, 0 };
    int r = poll(&pfd, 1, 0);
    return r > 0 && (pfd.revents & (POLLHUP | POLLERR | POLLRDHUP));
#else
    return false;
#endif
}

// Netdev the TCP peer is reached through, looked up in the kernel ARP table.
// Returns 0 when unknown (IPv6, routed peer, no entry).
static unsigned rdma_peer_ifindex(sockfd_t fd) {
    sockaddr_storage addr = {};
    socklen_t addr_len = sizeof(addr);
    if (getpeername(fd, reinterpret_cast<sockaddr *>(&addr), &addr_len) != 0) {
        return 0;
    }
    in_addr ip = {};
    if (addr.ss_family == AF_INET) {
        ip = reinterpret_cast<const sockaddr_in *>(&addr)->sin_addr;
    } else if (addr.ss_family == AF_INET6 && IN6_IS_ADDR_V4MAPPED(&reinterpret_cast<const sockaddr_in6 *>(&addr)->sin6_addr)) {
        memcpy(&ip, &reinterpret_cast<const sockaddr_in6 *>(&addr)->sin6_addr.s6_addr[12], 4);
    } else {
        return 0;
    }
    char want[INET_ADDRSTRLEN];
    if (!inet_ntop(AF_INET, &ip, want, sizeof(want))) {
        return 0;
    }

    FILE * f = fopen("/proc/net/arp", "r");
    if (!f) {
        return 0;
    }
    // columns: IP address, HW type, Flags, HW address, Mask, Device
    char line[256];
    char ip_str[64];
    char dev[IF_NAMESIZE + 1];
    unsigned ifindex = 0;
    while (fgets(line, sizeof(line), f)) {
        if (sscanf(line, "%63s %*s %*s %*s %*s %16s", ip_str, dev) == 2 && strcmp(ip_str, want) == 0) {
            ifindex = if_nametoindex(dev);
            break;
        }
    }
    fclose(f);
    return ifindex;
}

bool socket_t::impl::rdma_probe() {
    const char * dev_env  = std::getenv("GGML_RDMA_DEV");
    const char * gid_env  = std::getenv("GGML_RDMA_GID");
    const char * port_env = std::getenv("GGML_RDMA_PORT");

    auto target_gid = rdma_build_target_gid();
    if (!target_gid) {
        return false;
    }

    // the same local IP can be on several ports (e.g. a /32 on each link of a hub),
    // so only accept GIDs bound to the netdev that actually reaches the peer
    const unsigned peer_ifindex = rdma_peer_ifindex(fd);

    uint8_t ib_port = 0;
    int num_devs = 0;
    ibv_device ** devs = ibv_get_device_list(&num_devs);
    if (!devs || num_devs == 0) return false;

    ibv_context * ibctx = nullptr;
    const char * matched_dev = nullptr;
    int gid_idx = gid_env ? atoi(gid_env) : -1;
    int gid_version = IBV_GID_TYPE_IB;  // 0 = unknown/IB

    for (int d = 0; d < num_devs && !ibctx; d++) {
        const char * dn = ibv_get_device_name(devs[d]);
        if (dev_env && strcmp(dev_env, dn) != 0) continue;

        ibv_context * ctx = ibv_open_device(devs[d]);
        if (!ctx) continue;

        ibv_device_attr da;
        if (ibv_query_device(ctx, &da) != 0) { ibv_close_device(ctx); continue; }

        // multi-port NICs expose every port under one device, the TCP address may be on any of them
        for (uint8_t p = 1; p <= da.phys_port_cnt && !ibctx; p++) {
            if (port_env && atoi(port_env) != p) continue;

            ibv_port_attr pa;
            if (ibv_query_port(ctx, p, &pa) != 0 || pa.state != IBV_PORT_ACTIVE) continue;

            int found_gid = gid_idx;
            int found_version = IBV_GID_TYPE_IB;
            if (found_gid < 0) {
                // Find a GID on this port whose bytes equal the local TCP address
                // (IPv4 or IPv6). Prefer RoCE v2 (UDP/IP, L3-routable) over v1
                // (raw Ethernet, same-L2 only) so silent hangs on L3-routed paths
                // are avoided. ibv_query_gid_ex returns gid+type in one call.
                int v2_idx = -1;
                int v1_idx = -1;
                for (int i = 0; i < pa.gid_tbl_len; i++) {
                    ibv_gid_entry entry = {};
                    if (ibv_query_gid_ex(ctx, p, i, &entry, 0) != 0) continue;
                    if (memcmp(entry.gid.raw, target_gid->data(), RDMA_GID_SIZE) != 0) continue;
                    if (peer_ifindex && entry.ndev_ifindex && entry.ndev_ifindex != peer_ifindex) continue;
                    if (entry.gid_type == IBV_GID_TYPE_ROCE_V2 && v2_idx < 0) {
                        v2_idx = i;
                    } else if (entry.gid_type == IBV_GID_TYPE_ROCE_V1 && v1_idx < 0) {
                        v1_idx = i;
                    }
                }
                if (v2_idx >= 0) {
                    found_gid = v2_idx;
                    found_version = IBV_GID_TYPE_ROCE_V2;
                } else if (v1_idx >= 0) {
                    found_gid = v1_idx;
                    found_version = IBV_GID_TYPE_ROCE_V1;
                }
            } else {
                // Explicit GID index from GGML_RDMA_GID — fetch its type for logging.
                ibv_gid_entry entry = {};
                if (ibv_query_gid_ex(ctx, p, found_gid, &entry, 0) == 0) {
                    found_version = entry.gid_type;
                }
            }
            if (found_gid >= 0) {
                ibctx = ctx;
                ib_port = p;
                gid_idx = found_gid;
                gid_version = found_version;
                matched_dev = dn;
                rdma_local.path_mtu = pa.active_mtu;
            }
        }
        if (!ibctx) ibv_close_device(ctx);
    }
    ibv_free_device_list(devs);
    if (!ibctx) return false;

    rdma_local.ib_port = ib_port;
    rdma_local.gid_idx = gid_idx;

    rdma = std::make_unique<rdma_conn>();
    rdma->ctx = ibctx;

    rdma->pd = ibv_alloc_pd(ibctx);
    if (!rdma->pd) return false;

    if (!rdma->create_cqs()) return false;

    ibv_qp_init_attr qia = rdma->qp_init_attr(256);
    rdma->qp = ibv_create_qp(rdma->pd, &qia);
    if (!rdma->qp) return false;
    rdma->max_inline = qia.cap.max_inline_data;

    if (!rdma->alloc_bufs()) return false;

    ibv_gid local_gid;
    if (ibv_query_gid(ibctx, ib_port, gid_idx, &local_gid) != 0) return false;

    rdma_local.qpn = rdma->qp->qp_num;
    rdma_local.psn = rdma->qp->qp_num & 0xffffff;
    memcpy(&rdma_local.gid, &local_gid, RDMA_GID_SIZE);

    const char * ver_str = "";
    if (gid_version == IBV_GID_TYPE_ROCE_V2) {
        ver_str = " RoCEv2";
    } else if (gid_version == IBV_GID_TYPE_ROCE_V1) {
        ver_str = " RoCEv1";
    }
    LOG_INFO("RDMA probed: dev=%s port=%u gid=%d%s qpn=%u inline=%u\n",
                  matched_dev, ib_port, gid_idx, ver_str, rdma_local.qpn, rdma->max_inline);
    return true;
}

// Phase 2: Given remote QPN/PSN/GID, transition QP: RESET->INIT->pre-post->RTR->RTS.
// On success, the connection is live and ready for rdma_send/rdma_recv.
bool socket_t::impl::rdma_activate(uint32_t remote_qpn, uint32_t remote_psn, const uint8_t * remote_gid) {
    // RESET -> INIT
    {
        struct ibv_qp_attr a = {};
        a.qp_state        = IBV_QPS_INIT;
        a.port_num        = rdma_local.ib_port;
        a.pkey_index      = 0;
        a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        if (ibv_modify_qp(rdma->qp, &a,
                IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            return false;
        }
    }

    if (!rdma->post_rx_all()) return false;

    // INIT -> RTR
    {
        struct ibv_qp_attr a = {};
        a.qp_state           = IBV_QPS_RTR;
        a.path_mtu           = rdma_local.path_mtu;
        a.dest_qp_num        = remote_qpn;
        a.rq_psn             = remote_psn;
        a.max_dest_rd_atomic = 1;
        a.min_rnr_timer      = 1;
        a.ah_attr.is_global  = 1;
        memcpy(&a.ah_attr.grh.dgid, remote_gid, RDMA_GID_SIZE);
        a.ah_attr.grh.hop_limit  = 1;
        a.ah_attr.grh.sgid_index = rdma_local.gid_idx;
        a.ah_attr.dlid       = 0;
        a.ah_attr.port_num   = rdma_local.ib_port;
        if (ibv_modify_qp(rdma->qp, &a,
                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            return false;
        }
    }

    // RTR -> RTS
    {
        struct ibv_qp_attr a = {};
        a.qp_state     = IBV_QPS_RTS;
        a.timeout      = 14;
        a.retry_cnt    = 7;
        a.rnr_retry    = 7;
        a.sq_psn       = rdma_local.psn;
        a.max_rd_atomic = 1;
        if (ibv_modify_qp(rdma->qp, &a,
                IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            return false;
        }
    }

    rdma->last_active = std::chrono::steady_clock::now();

    LOG_INFO("RDMA activated: qpn=%u->%u mtu=%d rx_depth=%d\n",
                  rdma_local.qpn, remote_qpn, 128 << rdma_local.path_mtu, RDMA_RX_DEPTH);
    return true;
}

// Sleep until the completion channel has an event or the TCP peer closes.
bool socket_t::impl::rdma_wait_event() {
    rdma_conn * c = rdma.get();
    // POLLHUP and POLLERR are always reported, the TCP socket carries no data after the RDMA upgrade
    struct pollfd pfds[2] = {
        { c->ch->fd, POLLIN,    0 },
        { fd,        POLLRDHUP, 0 },
    };
    if (poll(pfds, 2, -1) < 0) {
        return errno == EINTR;
    }
    if (pfds[1].revents & (POLLHUP | POLLERR | POLLRDHUP)) {
        return false;
    }
    if (pfds[0].revents & POLLIN) {
        struct ibv_cq * ev_cq  = nullptr;
        void          * ev_ctx = nullptr;
        if (ibv_get_cq_event(c->ch, &ev_cq, &ev_ctx) != 0) {
            return false;
        }
        ibv_ack_cq_events(ev_cq, 1);
    }
    return true;
}

bool socket_t::impl::rdma_poll(struct ibv_cq * cq, struct ibv_wc * wc) {
    rdma_conn * c = rdma.get();
    bool armed = false;
    for (uint64_t s = 1; ; s++) {
        int n = ibv_poll_cq(cq, 1, wc);
        if (n > 0) {
            c->last_active = std::chrono::steady_clock::now();
            if (wc->status == IBV_WC_WR_FLUSH_ERR) {
                // the peer went away and the QP flushed the pre-posted recv ring
                LOG_DBG("[%s] work request flushed\n", __func__);
            } else if (wc->status != IBV_WC_SUCCESS) {
                LOG_ERROR("RDMA CQ wc error: status=%d (%s) vendor_err=0x%x\n",
                    wc->status, ibv_wc_status_str(wc->status), wc->vendor_err);
            }
            return wc->status == IBV_WC_SUCCESS;
        }
        if (n < 0) return false;
        if (armed) {
            // armed and still empty: sleep until the next completion
            if (!rdma_wait_event()) {
                return false;
            }
            armed = false;
            continue;
        }
        // spin while the connection is busy, arm the CQ once it has been idle for RDMA_SPIN_TIME
        // a completion that arrives before arming raises no event, so poll once more after arming
        if (c->ch && (s & 0x3FF) == 0 && std::chrono::steady_clock::now() - c->last_active > RDMA_SPIN_TIME) {
            if (ibv_req_notify_cq(cq, 0) != 0) {
                return false;
            }
            armed = true;
            continue;
        }
        if ((s & 0xFFFFF) == 0) {
            if (tcp_peer_closed()) {
                return false;
            }
        }
    }
}

bool socket_t::impl::rdma_send(const void * data, size_t size) {
    rdma_conn * c = rdma.get();
    const uint8_t * src = (const uint8_t *)data;
    size_t rem = size;
    while (rem > 0) {
        size_t chunk = std::min(rem, RDMA_CHUNK);

        struct ibv_sge sge = {};
        struct ibv_send_wr wr = {}, * bad = nullptr;
        wr.opcode  = IBV_WR_SEND;
        wr.sg_list = &sge;
        wr.num_sge = 1;

        if (chunk <= c->max_inline) {
            sge.addr   = (uintptr_t)src;
            sge.length = chunk;
            wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
        } else {
            memcpy(c->tx_buf, src, chunk);
            sge.addr   = (uintptr_t)c->tx_buf;
            sge.length = chunk;
            sge.lkey   = c->tx_mr->lkey;
            wr.send_flags = IBV_SEND_SIGNALED;
        }

        if (ibv_post_send(c->qp, &wr, &bad) != 0) return false;
        c->last_active = std::chrono::steady_clock::now();
        struct ibv_wc wc;
        if (!rdma_poll(c->scq, &wc)) return false;

        src += chunk;
        rem -= chunk;
    }
    return true;
}

bool socket_t::impl::rdma_recv(void * data, size_t size) {
    rdma_conn * c = rdma.get();
    uint8_t * dst = (uint8_t *)data;
    size_t rem = size;
    while (rem > 0) {
        if (c->rx_cur < 0) {
            struct ibv_wc wc;
            if (!rdma_poll(c->rcq, &wc)) return false;

            c->rx_cur = (int)wc.wr_id;
            c->rx_off = 0;
            c->rx_len = wc.byte_len;
        }

        size_t got = std::min(rem, c->rx_len - c->rx_off);
        memcpy(dst, c->rx_slot(c->rx_cur) + c->rx_off, got);
        c->rx_off += got;

        // repost the slot only once it is fully consumed
        if (c->rx_off == c->rx_len) {
            if (!c->post_rx(c->rx_cur)) return false;
            c->rx_cur = -1;
        }

        dst += got;
        rem -= got;
    }
    return true;
}

// Copy of the socket's local or peer address with the port replaced. rdma_cm
// resolves the device from the address, so this keeps RDMA on the same
// interface the TCP connection already uses.
static bool rdma_cm_addr(sockfd_t fd, bool peer, uint16_t port, sockaddr_storage & out) {
    socklen_t len = sizeof(out);
    memset(&out, 0, sizeof(out));
    int r = peer ? getpeername(fd, reinterpret_cast<sockaddr *>(&out), &len)
                 : getsockname(fd, reinterpret_cast<sockaddr *>(&out), &len);
    if (r != 0) {
        return false;
    }
    if (out.ss_family == AF_INET) {
        reinterpret_cast<sockaddr_in *>(&out)->sin_port = htons(port);
        return true;
    }
    if (out.ss_family == AF_INET6) {
        reinterpret_cast<sockaddr_in6 *>(&out)->sin6_port = htons(port);
        return true;
    }
    return false;
}

static bool rdma_cm_wait(struct rdma_event_channel * ch, enum rdma_cm_event_type want,
                         struct rdma_cm_id ** out_id) {
    struct pollfd pfd = { ch->fd, POLLIN, 0 };
    if (poll(&pfd, 1, RDMA_CM_TIMEOUT_MS) <= 0) {
        LOG_ERROR("RDMA CM: timed out waiting for %s\n", rdma_event_str(want));
        return false;
    }
    struct rdma_cm_event * ev = nullptr;
    if (rdma_get_cm_event(ch, &ev) != 0) {
        return false;
    }
    bool ok = ev->event == want;
    if (!ok) {
        LOG_ERROR("RDMA CM: got %s, expected %s\n", rdma_event_str(ev->event), rdma_event_str(want));
    } else if (out_id) {
        *out_id = ev->id;
    }
    rdma_ack_cm_event(ev);
    return ok;
}

// The listening side binds an rdma_cm listener to an ephemeral port and
// advertises it. The connecting side only checks that its local address has an
// RDMA device, so it never makes the peer wait for a connection it cannot make.
// Binding a loopback address succeeds without a device, so check id->verbs too.
bool socket_t::impl::rdma_cm_probe() {
    rdma.reset();

    sockaddr_storage local = {};
    if (!rdma_cm_addr(fd, false, 0, local)) {
        return false;
    }

    if (!listen_side) {
        struct rdma_event_channel * ch = rdma_create_event_channel();
        if (!ch) {
            return false;
        }
        struct rdma_cm_id * id = nullptr;
        bool ok = rdma_create_id(ch, &id, nullptr, RDMA_PS_TCP) == 0 &&
                  rdma_bind_addr(id, reinterpret_cast<sockaddr *>(&local)) == 0 &&
                  id->verbs != nullptr;
        if (id) {
            rdma_destroy_id(id);
        }
        rdma_destroy_event_channel(ch);
        if (!ok) {
            return false;
        }
        rdma_cm_port = 0;
        LOG_DBG("[%s] rdma_cm device available for this address\n", __func__);
        return true;
    }

    rdma = std::make_unique<rdma_conn>();
    rdma->cm_ch = rdma_create_event_channel();
    if (!rdma->cm_ch) {
        return false;
    }
    if (rdma_create_id(rdma->cm_ch, &rdma->cm_listen_id, nullptr, RDMA_PS_TCP) != 0) {
        return false;
    }
    if (rdma_bind_addr(rdma->cm_listen_id, reinterpret_cast<sockaddr *>(&local)) != 0 ||
        rdma->cm_listen_id->verbs == nullptr) {
        return false;
    }
    if (rdma_listen(rdma->cm_listen_id, 1) != 0) {
        return false;
    }
    rdma_cm_port = ntohs(rdma_get_src_port(rdma->cm_listen_id));
    LOG_INFO("RDMA CM probed: listening on port %u\n", rdma_cm_port);
    return true;
}

bool socket_t::impl::rdma_cm_setup_qp(struct rdma_cm_id * id) {
    rdma->cm_id = id;
    rdma->ctx   = id->verbs;
    rdma->pd    = id->pd;

    if (!rdma->create_cqs()) {
        return false;
    }

    ibv_qp_init_attr qia = rdma->qp_init_attr(RDMA_CM_MAX_INLINE);
    if (rdma_create_qp(id, id->pd, &qia) != 0) {
        LOG_ERROR("RDMA CM: rdma_create_qp failed: %s\n", strerror(errno));
        return false;
    }
    rdma->qp = id->qp;
    rdma->max_inline = qia.cap.max_inline_data;

    return rdma->alloc_bufs() && rdma->post_rx_all();
}

bool socket_t::impl::rdma_cm_activate(uint16_t remote_port) {
    if (listen_side) {
        if (!rdma || !rdma->cm_listen_id) {
            return false;
        }
        struct rdma_cm_id * id = nullptr;
        if (!rdma_cm_wait(rdma->cm_ch, RDMA_CM_EVENT_CONNECT_REQUEST, &id)) {
            return false;
        }
        if (!rdma_cm_setup_qp(id)) {
            return false;
        }
        if (rdma_accept(id, nullptr) != 0) {
            LOG_ERROR("RDMA CM: rdma_accept failed: %s\n", strerror(errno));
            return false;
        }
    } else {
        if (remote_port == 0) {
            return false;
        }
        sockaddr_storage src = {};
        sockaddr_storage dst = {};
        if (!rdma_cm_addr(fd, false, 0, src) || !rdma_cm_addr(fd, true, remote_port, dst)) {
            return false;
        }

        rdma = std::make_unique<rdma_conn>();
        rdma->cm_ch = rdma_create_event_channel();
        if (!rdma->cm_ch) {
            return false;
        }
        if (rdma_create_id(rdma->cm_ch, &rdma->cm_id, nullptr, RDMA_PS_TCP) != 0) {
            return false;
        }
        struct rdma_cm_id * id = rdma->cm_id;
        if (rdma_resolve_addr(id, reinterpret_cast<sockaddr *>(&src),
                              reinterpret_cast<sockaddr *>(&dst), RDMA_CM_TIMEOUT_MS) != 0) {
            return false;
        }
        if (!rdma_cm_wait(rdma->cm_ch, RDMA_CM_EVENT_ADDR_RESOLVED, nullptr)) {
            return false;
        }
        if (rdma_resolve_route(id, RDMA_CM_TIMEOUT_MS) != 0) {
            return false;
        }
        if (!rdma_cm_wait(rdma->cm_ch, RDMA_CM_EVENT_ROUTE_RESOLVED, nullptr)) {
            return false;
        }
        if (!rdma_cm_setup_qp(id)) {
            return false;
        }
        if (rdma_connect(id, nullptr) != 0) {
            LOG_ERROR("RDMA CM: rdma_connect failed: %s\n", strerror(errno));
            return false;
        }
    }
    if (!rdma_cm_wait(rdma->cm_ch, RDMA_CM_EVENT_ESTABLISHED, nullptr)) {
        return false;
    }
    // The IB CM sets min_rnr_timer to 0, which means a 655 ms wait after every RNR NAK.
    // Use the same 0.01 ms as the manual verbs path. iWARP has no RNR timer, so skip it there.
    if (rdma->ctx->device->transport_type == IBV_TRANSPORT_IB) {
        struct ibv_qp_attr a = {};
        a.qp_state      = IBV_QPS_RTS;
        a.min_rnr_timer = 1;
        if (ibv_modify_qp(rdma->qp, &a, IBV_QP_STATE | IBV_QP_MIN_RNR_TIMER) != 0) {
            LOG_WARN("RDMA CM: failed to set min_rnr_timer: %s\n", strerror(errno));
        }
    }
    rdma->last_active = std::chrono::steady_clock::now();

    LOG_INFO("RDMA CM activated: qpn=%u inline=%u rx_depth=%d\n",
             rdma->qp->qp_num, rdma->max_inline, RDMA_RX_DEPTH);
    return true;
}

#endif // !GGML_RPC_RDMA_APPLE (Linux RC transport)

#endif // GGML_RPC_RDMA

bool socket_t::impl::send_data(const void * data, size_t size) {
    LOG_DBG3("[%s] transport: %s, size: %s\n", __func__, use_rdma ? "RDMA" : "TCP", rpc_log_format_size(size).c_str());
#ifdef GGML_RPC_RDMA_APPLE
    if (use_rdma) {
        return rdma->send(data, size);
    }
#elif defined(GGML_RPC_RDMA)
    if (use_rdma) {
        return rdma_send(data, size);
    }
#endif
    size_t bytes_sent = 0;
    while (bytes_sent < size) {
        size_t size_to_send = std::min(size - bytes_sent, MAX_CHUNK_SIZE);
        ssize_t n = send(fd, (const char *)data + bytes_sent, size_to_send, 0);
        if (n < 0) {
            LOG_ERROR("send failed (bytes_sent=%zu, size_to_send=%zu)\n",
                           bytes_sent, size_to_send);
            return false;
        }
        bytes_sent += (size_t)n;
    }
    return true;
}

bool socket_t::impl::recv_data(void * data, size_t size) {
    LOG_DBG3("[%s] transport: %s, size: %s\n", __func__, use_rdma ? "RDMA" : "TCP", rpc_log_format_size(size).c_str());
#ifdef GGML_RPC_RDMA_APPLE
    if (use_rdma) {
        return rdma->recv(data, size);
    }
#elif defined(GGML_RPC_RDMA)
    if (use_rdma) {
        return rdma_recv(data, size);
    }
#endif
    size_t bytes_recv = 0;
    while (bytes_recv < size) {
        size_t size_to_recv = std::min(size - bytes_recv, MAX_CHUNK_SIZE);
        ssize_t n = recv(fd, (char *)data + bytes_recv, size_to_recv, 0);
        if (n < 0) {
            LOG_ERROR("recv failed (bytes_recv=%zu, size_to_recv=%zu)\n",
                           bytes_recv, size_to_recv);
            return false;
        }
        if (n == 0) {
            LOG_WARN("recv returned 0 (peer closed?)\n");
            return false;
        }
        bytes_recv += (size_t)n;
    }
    return true;
}

void socket_t::impl::get_caps(uint8_t * local_caps) {
    memset(local_caps, 0, RPC_CONN_CAPS_SIZE);
#ifdef GGML_RPC_RDMA
    if (std::getenv("GGML_RPC_NO_RDMA")) {
        return;
    }
#  ifdef GGML_RPC_RDMA_APPLE
    auto target_gid = rdma_build_target_gid();
    if (target_gid) {
        rdma = apple_rdma::probe(fd, target_gid->data(), local_caps);
    }
    if (!rdma) {
        LOG_DBG2("[%s] RDMA probe failed, continuing with TCP\n", __func__);
    }
#  else
    rdma_local = {};
    mode = RDMA_MODE_NONE;
    if (rdma_probe()) {
        mode = RDMA_MODE_ROCE;
        rdma_caps rc = {};
        rc.qpn = rdma_local.qpn;
        rc.psn = rdma_local.psn;
        memcpy(rc.gid, rdma_local.gid, RDMA_GID_SIZE);
        memcpy(local_caps, &rc, sizeof(rc));
    } else if (rdma_cm_probe()) {
        mode = RDMA_MODE_CM;
        rdma_cm_caps cc = {};
        cc.magic = RDMA_CM_MAGIC;
        cc.port  = rdma_cm_port;
        memcpy(local_caps, &cc, sizeof(cc));
    } else {
        rdma.reset();
        LOG_DBG2("[%s] RDMA probe failed, continuing with TCP\n", __func__);
    }
#  endif
#endif // GGML_RPC_RDMA
}

void socket_t::impl::update_caps(const uint8_t * remote_caps) {
#ifdef GGML_RPC_RDMA
    // a peer that has no RDMA advertises all-zero caps and takes no further part
    // in the negotiation, so drop to TCP without reporting a failure
    bool remote_rdma = false;
    for (size_t i = 0; i < RPC_CONN_CAPS_SIZE; i++) {
        remote_rdma |= remote_caps[i] != 0;
    }
#  ifdef GGML_RPC_RDMA_APPLE
    bool local_rdma = rdma != nullptr;
#  else
    bool local_rdma = mode != RDMA_MODE_NONE;
#  endif
    if (!local_rdma || !remote_rdma) {
        if (local_rdma && !remote_rdma) {
            LOG_WARN("[%s] peer does not support RDMA, continuing with TCP\n", __func__);
        }
        rdma.reset();
        return;
    }
#  ifdef GGML_RPC_RDMA_APPLE
    bool activated = rdma->activate(remote_caps);
#  else
    rdma_cm_caps cc = {};
    memcpy(&cc, remote_caps, sizeof(cc));
    bool remote_cm = cc.magic == RDMA_CM_MAGIC;
    if (remote_cm != (mode == RDMA_MODE_CM)) {
        LOG_INFO("RDMA: peer uses a different setup path, staying on TCP\n");
        rdma.reset();
        return;
    }
    bool activated;
    if (remote_cm) {
        activated = rdma_cm_activate(cc.port);
    } else {
        rdma_caps rc = {};
        memcpy(&rc, remote_caps, sizeof(rc));
        activated = rdma_activate(rc.qpn, rc.psn, rc.gid);
    }
#  endif
    if (activated) {
        use_rdma = true;
    } else {
        LOG_WARN("RDMA activate failed, staying on TCP\n");
        rdma.reset();
    }
#else
    (void)remote_caps;
#endif // GGML_RPC_RDMA
}

bool socket_t::impl::flush() {
#ifdef GGML_RPC_RDMA_APPLE
    if (use_rdma) {
        return rdma->flush();
    }
#endif
    return true;
}

/////////////////////////////////////////////////////////////////////////////

socket_t::socket_t(std::unique_ptr<impl> p) : pimpl(std::move(p)) {}

socket_t::~socket_t() = default;

bool socket_t::send_data(const void * data, size_t size) {
    return pimpl->send_data(data, size);
}

bool socket_t::recv_data(void * data, size_t size) {
    return pimpl->recv_data(data, size);
}

bool socket_t::flush() {
    return pimpl->flush();
}

void socket_t::get_caps(uint8_t * local_caps) {
    return pimpl->get_caps(local_caps);
}

void socket_t::update_caps(const uint8_t * remote_caps) {
    return pimpl->update_caps(remote_caps);
}

const char * socket_t::transport_name() const {
    return pimpl->use_rdma ? "RDMA" : "TCP";
}

static bool is_valid_fd(sockfd_t sockfd) {
#ifdef _WIN32
    return sockfd != INVALID_SOCKET;
#else
    return sockfd >= 0;
#endif
}

static bool set_no_delay(sockfd_t sockfd) {
    int flag = 1;
    // set TCP_NODELAY to disable Nagle's algorithm
    int ret = setsockopt(sockfd, IPPROTO_TCP, TCP_NODELAY, (char *)&flag, sizeof(int));
    return ret == 0;
}

static bool set_reuse_addr(sockfd_t sockfd) {
    int flag = 1;
    int ret = setsockopt(sockfd, SOL_SOCKET, SO_REUSEADDR, (char *)&flag, sizeof(int));
    return ret == 0;
}

socket_ptr socket_t::accept() {
    auto client_socket_fd = ::accept(pimpl->fd, NULL, NULL);
    if (!is_valid_fd(client_socket_fd)) {
        return nullptr;
    }
    if (!set_no_delay(client_socket_fd)) {
        LOG_ERROR("Failed to set TCP_NODELAY\n");
        return nullptr;
    }
    LOG_DBG("[%s] accepted client connection\n", __func__);
    return socket_ptr(new socket_t(std::make_unique<impl>(client_socket_fd, true)));
}

socket_ptr socket_t::create_server(const char * host, int port) {
    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);
    if (!is_valid_fd(sockfd)) {
        return nullptr;
    }
    if (!set_reuse_addr(sockfd)) {
        LOG_ERROR("Failed to set SO_REUSEADDR\n");
        return nullptr;
    }
    if (inet_addr(host) == INADDR_NONE) {
        LOG_ERROR("Invalid host address: %s\n", host);
        return nullptr;
    }
    struct sockaddr_in serv_addr;
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_addr.s_addr = inet_addr(host);
    serv_addr.sin_port = htons(port);

    if (bind(sockfd, (struct sockaddr *) &serv_addr, sizeof(serv_addr)) < 0) {
        return nullptr;
    }
    if (listen(sockfd, 1) < 0) {
        return nullptr;
    }
    LOG_DBG("[%s] listening on %s:%d\n", __func__, host, port);
    return socket_ptr(new socket_t(std::make_unique<impl>(sockfd)));
}

socket_ptr socket_t::connect(const char * host, int port) {
    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);
    if (!is_valid_fd(sockfd)) {
        return nullptr;
    }
    if (!set_no_delay(sockfd)) {
        LOG_ERROR("Failed to set TCP_NODELAY\n");
        return nullptr;
    }
    struct sockaddr_in addr;
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    struct hostent * server = gethostbyname(host);
    if (server == NULL) {
        LOG_ERROR("Cannot resolve host '%s'\n", host);
        return nullptr;
    }
    memcpy(&addr.sin_addr.s_addr, server->h_addr, server->h_length);
    if (::connect(sockfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        return nullptr;
    }
    LOG_DBG("[%s] connected to %s:%d\n", __func__, host, port);
    return socket_ptr(new socket_t(std::make_unique<impl>(sockfd)));
}

#ifdef _WIN32
static std::mutex g_rpc_transport_mu;
static bool g_rpc_transport_wsa_started = false;
#endif

bool rpc_transport_init() {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(g_rpc_transport_mu);
    if (g_rpc_transport_wsa_started) {
        return true;
    }
    WSADATA wsaData;
    int res = WSAStartup(MAKEWORD(2, 2), &wsaData);
    if (res != 0) {
        return false;
    }
    g_rpc_transport_wsa_started = true;
    return true;
#else
    return true;
#endif
}

void rpc_transport_shutdown() {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(g_rpc_transport_mu);
    if (!g_rpc_transport_wsa_started) {
        return;
    }
    WSACleanup();
    g_rpc_transport_wsa_started = false;
#endif
}
