#pragma once
// lab-only step profiler: LPROF=1 timers, 2 timers + explicit syncs, 3 per-node CUDA events (no CUDA graphs)
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
GGML_API int  ggml_lprof_mode(void);
GGML_API bool ggml_lprof_on(void);              // mode != 0 and inside a pure generation step
GGML_API void ggml_lprof_gen(bool on);
GGML_API void ggml_lprof_phase(const char * p); // label of the graph being computed
GGML_API const char * ggml_lprof_get_phase(void);
GGML_API void ggml_lprof_add(const char * phase, const char * name, double us);
GGML_API void ggml_lprof_report(void);
// The lattice of the drafter arrived; ggml_lprof_since() adds the time from here.
GGML_API void ggml_lprof_mark(void);
GGML_API void ggml_lprof_since(const char * name);
// DRAFTOPT bits, default all:
//   1 fused DFlash2 convolution, 2 fused selector lattice, 4 vectorised SWA mask
//   8 look up and upload only the two distinct embeddings of a draft block
//   16 queue the last split before waiting for its host inputs
//   32 queue the feature injection right behind the target pass
//   64 attention kernel for small drafter blocks, 128 copy only the used part of the lattice
//   256 multiply only a part of the output matrix and complete the rows that can reach the top k
//   512 own kernel for the BF16 projections
//   1024 fused small operations of the drafter layers and of the injection
GGML_API int  ggml_draftopt(void);
GGML_API void ggml_draftopt_set(int bits); // for A/B runs in one process, before the contexts are created
GGML_API int  ggml_loopopt(void);
// LOOPOPT bits, default all:
//   1 no sampler clone, 2 fast top-k, 4 cached inject graph
//   8 one cached graph per batch shape, 16 long contexts grow by 512 cells
//   32 capture the CUDA graph of a small batch at its first use
//   64 no task yield around the short draft call, history lookup while the drafter runs
//   128 mask of a draft tree expanded on the device
//   256 no trial placement of a single ubatch in the KV cache
//   512 token embeddings of a draft tree uploaded as stored and expanded on the device
#ifdef __cplusplus
}
struct ggml_lprof_scope {
    const char * ph; const char * n; int64_t t;
    ggml_lprof_scope(const char * ph_, const char * n_) : ph(ph_), n(n_), t(ggml_lprof_on() ? ggml_time_us() : 0) {}
    void end() { if (t) { ggml_lprof_add(ph, n, (double) (ggml_time_us() - t)); t = 0; } }
    ~ggml_lprof_scope() { end(); }
};
#endif
