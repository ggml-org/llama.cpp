#include "ggml-lprof.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <vector>
static std::atomic<bool> g_gen{getenv("LPROF_GEN") != nullptr}; // llama-bench has no server to set it
static std::mutex g_mtx;
static std::map<std::string, std::vector<float>> g_data;
static const char * g_phase = "tgt";
struct at_exit_report { ~at_exit_report() { ggml_lprof_report(); } };
static at_exit_report g_report;

int  ggml_lprof_mode(void) { static const int m = [] { const char * e = getenv("LPROF"); return e ? atoi(e) : 0; }(); return m; }
bool ggml_lprof_on(void)   { return ggml_lprof_mode() != 0 && g_gen.load(std::memory_order_relaxed); }
void ggml_lprof_gen(bool on) { g_gen = on; }
void ggml_lprof_phase(const char * p) { g_phase = p; }
const char * ggml_lprof_get_phase(void) { return g_phase; }
void ggml_lprof_add(const char * phase, const char * name, double us) {
    std::lock_guard<std::mutex> l(g_mtx);
    g_data[std::string(phase) + "." + name].push_back((float) us);
}
static int64_t g_mark = 0;
void ggml_lprof_mark(void) { if (ggml_lprof_on()) g_mark = ggml_time_us(); }
void ggml_lprof_since(const char * name) { if (g_mark && ggml_lprof_on()) ggml_lprof_add("gap", name, (double) (ggml_time_us() - g_mark)); }
int ggml_loopopt(void) { static const int m = [] { const char * e = getenv("LOOPOPT"); return e ? atoi(e) : -1; }(); return m; }
static int & draftopt() { static int m = [] { const char * e = getenv("DRAFTOPT"); return e ? atoi(e) : -1; }(); return m; }
int  ggml_draftopt(void) { return draftopt(); }
void ggml_draftopt_set(int m) { draftopt() = m; }
void ggml_lprof_report(void) {
    std::lock_guard<std::mutex> l(g_mtx);
    if (g_data.empty()) return;
    const double steps = std::max<size_t>(1, g_data["srv.step"].size());
    fprintf(stderr, "LPROF mode %d, %.0f steps\nLPROF %-52s %9s %10s %9s %9s %9s\n", ggml_lprof_mode(), steps, "name", "n/step", "us/step", "us mean", "us p50", "us p95");
    for (auto & [k, v] : g_data) {
        if (v.empty()) continue;
        double s = 0; for (float x : v) s += x;
        std::sort(v.begin(), v.end());
        fprintf(stderr, "LPROF %-52s %9.2f %10.1f %9.1f %9.1f %9.1f\n", k.c_str(), v.size()/steps, s/steps, s/v.size(), v[v.size()/2], v[v.size()*95/100]);
    }
    g_data.clear();
}
