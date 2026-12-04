#pragma once

#include "download.h"
#include "hf-cache.h"

#include <functional>

struct common_params_model;

namespace hf_plan {

// provider-owned execution context: carries the HF metadata the neutral plan omits
struct hf_plan_context {
    hf_cache::hf_files files;
};

struct hf_plan_result {
    common_model_plan plan;
    hf_plan_context context;
};

hf_plan_result get_plan(
                       const common_params_model & model,
                       const common_download_opts & opts);

common_download_task make_task(
                              const hf_plan_context & context,
                              const common_model_file & file,
                              const common_download_opts & opts,
                              std::function<void()> on_done = nullptr);

std::string finalize(
                   const hf_plan_context & context,
                   const common_model_file & file,
                   const std::function<bool()> & keep_waiting = {});

} // namespace hf_plan
