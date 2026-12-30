#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#include <cstring>

// query a feature reported by the backend registry, e.g. "NATIVE_FP8"
inline bool dev_has_feature(ggml_backend_dev_t dev, const char * feature_name) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    auto get_features = (ggml_backend_get_features_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_features");
    if (!get_features) {
        return false;
    }

    const ggml_backend_feature * features = get_features(reg);
    if (!features) {
        return false;
    }

    for (const ggml_backend_feature * f = features; f->name; ++f) {
        if (strcmp(f->name, feature_name) == 0 && strcmp(f->value, "1") == 0) {
            return true;
        }
    }
    return false;
}

inline bool backend_has_feature(ggml_backend_t backend, const char * feature_name) {
    return dev_has_feature(ggml_backend_get_device(backend), feature_name);
}
