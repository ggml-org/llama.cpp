#pragma once

#include "download.h"
#include "hf-cache.h"

#include <functional>

struct common_params_model;

namespace hf_plan {

common_download_hf_plan get_plan(
    const common_params_model & model,
    const common_download_opts & opts);

common_download_task make_task(
    const hf_cache::hf_file & file,
    const common_download_opts & opts,
    std::function<void()> on_done = nullptr);

std::string finalize(
    const hf_cache::hf_file & file,
    const std::function<bool()> & keep_waiting = {});

} // namespace hf_plan
