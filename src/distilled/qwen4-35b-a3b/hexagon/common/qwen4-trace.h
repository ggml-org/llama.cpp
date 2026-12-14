#ifndef QWEN4_TRACE_H
#define QWEN4_TRACE_H

#include "qwen4-35b-config.h"

#include <stdint.h>

#ifndef DISTILLED_TRACE
#define DISTILLED_TRACE 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define Q4_PROF_NONE            0u
#define Q4_PROF_BASIC           1u
#define Q4_PROF_PMU             2u
#define Q4_PROF_TRACE           3u

#define Q4_PMU_NCNT             8u
#define Q4_HMX_TRACE_TID        8u
#define Q4_TRACE_MAX_THREADS    10u
#define Q4_MAX_STAGES_PER_STEP  3072u
#define Q4_DEFAULT_TRACE_EVENTS 4096u

enum htp_trace_event_id {
    HTP_TRACE_EVT_DMA            = 0,
    HTP_TRACE_EVT_L2FLUSH        = 1,
    HTP_TRACE_EVT_INIT           = 2,
    HTP_TRACE_EVT_BUFF           = 3,
    HTP_TRACE_EVT_FENCE          = 4,
    HTP_TRACE_EVT_HVX_COMP       = 20,
    HTP_TRACE_EVT_HVX_A_QUANT    = 21,
    HTP_TRACE_EVT_HVX_A_PREP     = 22,
    HTP_TRACE_EVT_HVX_W_DEQUANT  = 23,
    HTP_TRACE_EVT_HVX_W_PREP     = 24,
    HTP_TRACE_EVT_HVX_O_PROC     = 25,
    HTP_TRACE_EVT_HVX_FA_QK      = 26,
    HTP_TRACE_EVT_HVX_FA_SFM     = 27,
    HTP_TRACE_EVT_HVX_FA_Q_PREP  = 28,
    HTP_TRACE_EVT_HVX_FA_K_PREP  = 29,
    HTP_TRACE_EVT_HVX_FA_V_PREP  = 30,
    HTP_TRACE_EVT_HVX_GDN_PREP   = 31,
    HTP_TRACE_EVT_HVX_GDN_SOLVE  = 32,
    HTP_TRACE_EVT_HVX_GDN_V_PREP = 33,
    HTP_TRACE_EVT_HVX_GDN_D_PREP = 34,
    HTP_TRACE_EVT_HVX_GDN_OUT    = 35,
    HTP_TRACE_EVT_HVX_GDN_STATE  = 36,
    HTP_TRACE_EVT_HVX_GDN_REM    = 37,
    HTP_TRACE_EVT_HMX_COMP       = 40,
};

struct htp_trace_desc {
    uint32_t cycles;
    uint16_t id;
    uint16_t info;
};

enum q4_stage_id {
    Q4_STAGE_NONE         = 0,
    Q4_STAGE_TOK_EMBD     = 1,
    Q4_STAGE_KQ_MASK      = 2,
    Q4_STAGE_PLE          = 3,
    Q4_STAGE_HC_MIX       = 4,
    Q4_STAGE_GDN          = 5,
    Q4_STAGE_ATTN         = 6,
    Q4_STAGE_MOE_ROUTER   = 7,
    Q4_STAGE_MOE_SHARED   = 8,
    Q4_STAGE_MOE_WAIT     = 9,
    Q4_STAGE_MOE_EXPERTS  = 10,
    Q4_STAGE_MOE_COMBINE  = 11,
    Q4_STAGE_LM_HEAD      = 12,
    Q4_STAGE_MEM_OP       = 13,
    Q4_STAGE_MTP_DRAFT    = 14,
    Q4_STAGE_MTP_ACCEPT   = 15,
};

typedef struct {
    uint16_t stage_id;
    int16_t  layer;
    uint32_t usecs;
    uint64_t cycles_start;
    uint64_t cycles_stop;
    uint32_t pmu[Q4_PMU_NCNT];
    uint32_t aux0;
    uint32_t aux1;
} q4_stage_prof;

static inline const char * q4_stage_name(uint16_t id) {
    switch (id) {
        case Q4_STAGE_TOK_EMBD:    return "TOK_EMBD";
        case Q4_STAGE_KQ_MASK:     return "KQ_MASK";
        case Q4_STAGE_PLE:         return "PLE";
        case Q4_STAGE_HC_MIX:      return "HC_MIX";
        case Q4_STAGE_GDN:         return "GDN";
        case Q4_STAGE_ATTN:        return "ATTN";
        case Q4_STAGE_MOE_ROUTER:  return "MOE_ROUTER";
        case Q4_STAGE_MOE_SHARED:  return "MOE_SHARED";
        case Q4_STAGE_MOE_WAIT:    return "MOE_WAIT";
        case Q4_STAGE_MOE_EXPERTS: return "MOE_EXPERTS";
        case Q4_STAGE_MOE_COMBINE: return "MOE_COMBINE";
        case Q4_STAGE_LM_HEAD:     return "LM_HEAD";
        case Q4_STAGE_MEM_OP:      return "MEM_OP";
        case Q4_STAGE_MTP_DRAFT:   return "MTP_DRAFT";
        case Q4_STAGE_MTP_ACCEPT:  return "MTP_ACCEPT";
        default:                   return "UNKNOWN";
    }
}

static inline const char * q4_trace_evt_name(uint16_t id) {
    switch (id) {
        case HTP_TRACE_EVT_DMA:            return "DMA";
        case HTP_TRACE_EVT_L2FLUSH:        return "L2FLUSH";
        case HTP_TRACE_EVT_INIT:           return "INIT";
        case HTP_TRACE_EVT_BUFF:           return "BUFF";
        case HTP_TRACE_EVT_FENCE:          return "FENCE";
        case HTP_TRACE_EVT_HVX_COMP:       return "HVX_COMP";
        case HTP_TRACE_EVT_HVX_A_QUANT:    return "HVX_A_QUANT";
        case HTP_TRACE_EVT_HVX_A_PREP:     return "HVX_A_PREP";
        case HTP_TRACE_EVT_HVX_W_DEQUANT:  return "HVX_W_DEQUANT";
        case HTP_TRACE_EVT_HVX_W_PREP:     return "HVX_W_PREP";
        case HTP_TRACE_EVT_HVX_O_PROC:     return "HVX_O_PROC";
        case HTP_TRACE_EVT_HVX_FA_QK:      return "HVX_FA_QK";
        case HTP_TRACE_EVT_HVX_FA_SFM:     return "HVX_FA_SFM";
        case HTP_TRACE_EVT_HVX_FA_Q_PREP:  return "HVX_FA_Q_PREP";
        case HTP_TRACE_EVT_HVX_FA_K_PREP:  return "HVX_FA_K_PREP";
        case HTP_TRACE_EVT_HVX_FA_V_PREP:  return "HVX_FA_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_PREP:   return "HVX_GDN_PREP";
        case HTP_TRACE_EVT_HVX_GDN_SOLVE:  return "HVX_GDN_SOLVE";
        case HTP_TRACE_EVT_HVX_GDN_V_PREP: return "HVX_GDN_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_D_PREP: return "HVX_GDN_D_PREP";
        case HTP_TRACE_EVT_HVX_GDN_OUT:    return "HVX_GDN_OUT";
        case HTP_TRACE_EVT_HVX_GDN_STATE:  return "HVX_GDN_STATE";
        case HTP_TRACE_EVT_HVX_GDN_REM:    return "HVX_GDN_REM";
        case HTP_TRACE_EVT_HMX_COMP:       return "HMX_COMP";
        default:                           return "UNKNOWN";
    }
}

#if defined(__hexagon__)
static inline uint64_t q4_hex_cycles(void) {
    uint64_t c = 0;
    asm volatile(" %0 = c15:14" : "=r"(c));
    return c;
}

static inline void q4_hex_read_pmu(uint32_t out[Q4_PMU_NCNT]) {
    asm volatile("%0 = upmucnt0" : "=r"(out[0]));
    asm volatile("%0 = upmucnt1" : "=r"(out[1]));
    asm volatile("%0 = upmucnt2" : "=r"(out[2]));
    asm volatile("%0 = upmucnt3" : "=r"(out[3]));
    asm volatile("%0 = upmucnt4" : "=r"(out[4]));
    asm volatile("%0 = upmucnt5" : "=r"(out[5]));
    asm volatile("%0 = upmucnt6" : "=r"(out[6]));
    asm volatile("%0 = upmucnt7" : "=r"(out[7]));
}
#endif

#ifdef __cplusplus
}
#endif

#endif
