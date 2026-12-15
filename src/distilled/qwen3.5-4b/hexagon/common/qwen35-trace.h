#ifndef QWEN35_TRACE_H
#define QWEN35_TRACE_H

#include "qwen35-4b-config.h"

#include <stdint.h>

#ifndef DISTILLED_TRACE
#define DISTILLED_TRACE 0
#endif

#ifdef __cplusplus
extern "C" {
#endif

#define Q35_PROF_NONE            0u
#define Q35_PROF_BASIC           1u
#define Q35_PROF_PMU             2u
#define Q35_PROF_TRACE           3u

#define Q35_PMU_NCNT             8u
#define Q35_HMX_TRACE_TID        8u
#define Q35_TRACE_MAX_THREADS    10u
#define Q35_MAX_STAGES_PER_STEP  3072u
#define Q35_DEFAULT_TRACE_EVENTS 4096u

enum q35_stage_id {
    Q35_STAGE_NONE            = 0,
    Q35_STAGE_TOK_EMBD        = 1,
    Q35_STAGE_GDN_PROJ        = 2,
    Q35_STAGE_GDN_CONV_REC    = 3,
    Q35_STAGE_GDN_OUT         = 4,
    Q35_STAGE_ATTN_PROJ_ROPE  = 5,
    Q35_STAGE_ATTN_FA_GATE    = 6,
    Q35_STAGE_ATTN_OUT        = 7,
    Q35_STAGE_FFN_GATE_UP     = 8,
    Q35_STAGE_FFN_DOWN        = 9,
    Q35_STAGE_LM_HEAD         = 10,
    Q35_STAGE_MEM_OP          = 11,
    Q35_STAGE_KQ_MASK         = 12,
};

typedef struct {
    uint16_t stage_id;
    int16_t  layer;
    uint32_t usecs;
    uint64_t cycles_start;
    uint64_t cycles_stop;
    uint32_t pmu[Q35_PMU_NCNT];
    uint32_t aux0;
    uint32_t aux1;
} q35_stage_prof;

static inline const char * q35_stage_name(uint16_t id) {
    switch (id) {
        case Q35_STAGE_TOK_EMBD:       return "TOK_EMBD";
        case Q35_STAGE_GDN_PROJ:       return "GDN_PROJ";
        case Q35_STAGE_GDN_CONV_REC:   return "GDN_CONV_REC";
        case Q35_STAGE_GDN_OUT:        return "GDN_OUT";
        case Q35_STAGE_ATTN_PROJ_ROPE: return "ATTN_PROJ_ROPE";
        case Q35_STAGE_ATTN_FA_GATE:   return "ATTN_FA_GATE";
        case Q35_STAGE_ATTN_OUT:       return "ATTN_OUT";
        case Q35_STAGE_FFN_GATE_UP:    return "FFN_GATE_UP";
        case Q35_STAGE_FFN_DOWN:       return "FFN_DOWN";
        case Q35_STAGE_LM_HEAD:        return "LM_HEAD";
        case Q35_STAGE_MEM_OP:         return "MEM_OP";
        case Q35_STAGE_KQ_MASK:        return "KQ_MASK";
        default:                       return "UNKNOWN";
    }
}

static inline const char * q35_trace_evt_name(uint16_t id) {
    switch (id) {
        case HTP_TRACE_EVT_DMA:           return "DMA";
        case HTP_TRACE_EVT_L2FLUSH:       return "L2FLUSH";
        case HTP_TRACE_EVT_INIT:          return "INIT";
        case HTP_TRACE_EVT_BUFF:          return "BUFF";
        case HTP_TRACE_EVT_FENCE:         return "FENCE";
        case HTP_TRACE_EVT_HVX_COMP:      return "HVX_COMP";
        case HTP_TRACE_EVT_HVX_A_QUANT:   return "HVX_A_QUANT";
        case HTP_TRACE_EVT_HVX_A_PREP:    return "HVX_A_PREP";
        case HTP_TRACE_EVT_HVX_W_DEQUANT: return "HVX_W_DEQUANT";
        case HTP_TRACE_EVT_HVX_W_PREP:    return "HVX_W_PREP";
        case HTP_TRACE_EVT_HVX_O_PROC:    return "HVX_O_PROC";
        case HTP_TRACE_EVT_HVX_FA_QK:     return "HVX_FA_QK";
        case HTP_TRACE_EVT_HVX_FA_SFM:    return "HVX_FA_SFM";
        case HTP_TRACE_EVT_HVX_FA_Q_PREP: return "HVX_FA_Q_PREP";
        case HTP_TRACE_EVT_HVX_FA_K_PREP: return "HVX_FA_K_PREP";
        case HTP_TRACE_EVT_HVX_FA_V_PREP: return "HVX_FA_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_PREP:  return "HVX_GDN_PREP";
        case HTP_TRACE_EVT_HVX_GDN_SOLVE: return "HVX_GDN_SOLVE";
        case HTP_TRACE_EVT_HVX_GDN_V_PREP:return "HVX_GDN_V_PREP";
        case HTP_TRACE_EVT_HVX_GDN_D_PREP:return "HVX_GDN_D_PREP";
        case HTP_TRACE_EVT_HVX_GDN_OUT:   return "HVX_GDN_OUT";
        case HTP_TRACE_EVT_HVX_GDN_STATE: return "HVX_GDN_STATE";
        case HTP_TRACE_EVT_HVX_GDN_REM:   return "HVX_GDN_REM";
        case HTP_TRACE_EVT_HMX_COMP:      return "HMX_COMP";
        default:                          return "UNKNOWN";
    }
}

#if defined(__hexagon__)
static inline uint64_t q35_hex_cycles(void) {
    uint64_t c = 0;
    asm volatile(" %0 = c15:14" : "=r"(c));
    return c;
}

static inline void q35_hex_read_pmu(uint32_t out[Q35_PMU_NCNT]) {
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
