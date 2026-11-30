#pragma once

#include "download.h"

struct common_params_model;

namespace hf_plan {

common_download_hf_plan get_plan(
    const common_params_model & model,
    const common_download_opts & opts);

} // namespace hf_plan
