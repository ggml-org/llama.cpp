#pragma once

#include "ggml-backend.h"

struct tuner_opts;

// Returns false only when the required Metal proc bridges are unavailable.
bool tuner_mma_rows_run(ggml_backend_t backend, ggml_backend_dev_t dev, const tuner_opts & opts);
