#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef uint64_t remote_handle64;

typedef struct {
    void * pv;
    size_t nLen;
} remote_buf;

typedef union {
    remote_buf buf;
    uint32_t   h;
} remote_arg;

typedef struct {
    int  id;
    char uri[128];
} domain;

#define CDSP_DOMAIN_ID   3
#define CDSP_DOMAIN_NAME "cdsp"

enum fastrpc_map_flags {
    FASTRPC_MAP_STATIC              = 0,
    FASTRPC_MAP_RESERVED            = 1,
    FASTRPC_MAP_FD                  = 2,
    FASTRPC_MAP_FD_DELAYED          = 3,
    FASTRPC_MAP_FD_NOMAP            = 16,
    FASTRPC_MAP_FD_EXTENDED         = 17,
    FASTRPC_MAP_FD_DELAYED_EXTENDED = 18,
};

#define DSPRPC_GET_DSP_INFO             1
#define DSPRPC_CONTROL_LATENCY          1
#define DSPRPC_CONTROL_UNSIGNED_MODULE  8
#define FASTRPC_RESERVE_NEW_SESSION     14
#define FASTRPC_GET_EFFECTIVE_DOMAIN_ID 15
#define FASTRPC_GET_URI                 16
#define FASTRPC_MANAGE_DSP_LIBRARY_PATH 17

#define ARCH_VER 1

struct remote_dsp_capability {
    uint32_t domain;
    uint32_t attribute_ID;
    uint32_t capability;
};

struct remote_rpc_control_latency {
    uint32_t enable;
    uint32_t latency;
};

struct remote_rpc_control_unsigned_module {
    int domain;
    int enable;
};

struct remote_rpc_reserve_new_session {
    char *   domain_name;
    uint32_t domain_name_len;
    char *   session_name;
    uint32_t session_name_len;
    uint32_t session_id;
    uint32_t effective_domain_id;
};

struct remote_rpc_effective_domain_id {
    char *   domain_name;
    uint32_t domain_name_len;
    uint32_t session_id;
    uint32_t effective_domain_id;
};

struct remote_rpc_get_uri {
    char *   domain_name;
    uint32_t domain_name_len;
    char *   module_uri;
    uint32_t module_uri_len;
    uint32_t session_id;
    char *   uri;
    uint32_t uri_len;
};

enum fastrpc_dsp_lib_path_type {
    FASTRPC_SET_PATH = 0,
};

struct fastrpc_manage_dsp_lib_path {
    int    effec_domain_id;
    int    type;
    char * path;
    size_t pathlen;
};

#define FASTRPC_GET_DOMAINS 1
#define FASTRPC_NSP         3
#define DOMAINS_LIST_FLAGS_SET_TYPE(flags, type) ((flags) | (1u << (type)))

struct fastrpc_domain {
    int  type;
    int  id;
    char name[64];
    int  status;
    int  instance_id;
};

typedef struct {
    uint32_t id;
    struct {
        struct fastrpc_domain * domains;
        int                     max_domains;
        int                     num_domains;
        uint32_t                flags;
    } sys;
} system_req_payload;

int fastrpc_mmap(int domain, int fd, void * addr, int offset, size_t length, enum fastrpc_map_flags flags);
int fastrpc_munmap(int domain, int fd, void * addr, size_t length);

int remote_handle64_open(const char * name, remote_handle64 * ph);
int remote_handle64_invoke(remote_handle64 h, uint32_t dwScalars, remote_arg * pra);
int remote_handle64_close(remote_handle64 h);
int remote_handle_control(uint32_t req, void * data, uint32_t datalen);
int remote_handle64_control(remote_handle64 h, uint32_t req, void * data, uint32_t datalen);
int remote_session_control(uint32_t req, void * data, uint32_t datalen);

#ifdef __cplusplus
}
#endif
