#include "fit.h"
#include "ggml-backend-impl.h"

#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

struct mock_dev_ctx {
    const char * name;
    enum ggml_backend_dev_type type;
};

static const char * mock_dev_get_name(ggml_backend_dev_t dev) {
    return static_cast<const mock_dev_ctx *>(dev->context)->name;
}

static enum ggml_backend_dev_type mock_dev_get_type(ggml_backend_dev_t dev) {
    return static_cast<const mock_dev_ctx *>(dev->context)->type;
}

static ggml_backend_device make_mock_dev(mock_dev_ctx & ctx) {
    ggml_backend_device dev = {};
    dev.iface.get_name = mock_dev_get_name;
    dev.iface.get_type = mock_dev_get_type;
    dev.context        = &ctx;
    return dev;
}

int main() {
    constexpr size_t MiB = 1024 * 1024;

    mock_dev_ctx cpu_ctx  = { "CPU",     GGML_BACKEND_DEVICE_TYPE_CPU  };
    mock_dev_ctx igpu_ctx = { "Vulkan0", GGML_BACKEND_DEVICE_TYPE_IGPU };
    mock_dev_ctx dgpu_ctx = { "Vulkan1", GGML_BACKEND_DEVICE_TYPE_GPU  };
    mock_dev_ctx gpu2_ctx = { "CUDA1",   GGML_BACKEND_DEVICE_TYPE_GPU  };

    ggml_backend_device cpu_dev  = make_mock_dev(cpu_ctx);
    ggml_backend_device igpu_dev = make_mock_dev(igpu_ctx);
    ggml_backend_device dgpu_dev = make_mock_dev(dgpu_ctx);
    ggml_backend_device gpu2_dev = make_mock_dev(gpu2_ctx);

    // Case 1: skipped iGPU at global index 0, model uses only dGPU (devs = [dGPU]).
    // mmproj margin on dGPU must land on margins[0], not margins[1].
    {
        const std::vector<ggml_backend_dev_t> devs = { &dgpu_dev };
        const size_t base[4] = { 1024 * MiB, 1024 * MiB, 1024 * MiB, 1024 * MiB };
        const common_fit_dev_margins extra = {
            { &dgpu_dev, 1130 * MiB },
            { &igpu_dev,  100 * MiB },
        };
        const auto m = common_fit_resolve_margins(devs, base, &extra);
        assert(m.size() == 1);
        assert(m[0] == (int64_t) (1024 * MiB + 1130 * MiB));
    }

    // Case 2: CPU backend registered before GPU, mmproj on GPU + small CPU compute buffer.
    // Only the GPU margin is added to devs[0]; CPU margin is not added to the GPU target.
    {
        const std::vector<ggml_backend_dev_t> devs = { &dgpu_dev };
        const size_t base[4] = { 512 * MiB, 512 * MiB, 512 * MiB, 512 * MiB };
        const common_fit_dev_margins extra = {
            { &cpu_dev,   25 * MiB },
            { &dgpu_dev, 1105 * MiB },
        };
        const auto m = common_fit_resolve_margins(devs, base, &extra);
        assert(m.size() == 1);
        assert(m[0] == (int64_t) (512 * MiB + 1105 * MiB));
    }

    // Case 3: mmproj on CPU (--no-mmproj-offload), including nullptr host device.
    // GPU target must remain untouched.
    {
        const std::vector<ggml_backend_dev_t> devs = { &dgpu_dev };
        const size_t base[4] = { 512 * MiB, 512 * MiB, 512 * MiB, 512 * MiB };
        const common_fit_dev_margins extra = {
            { &cpu_dev, 248 * MiB },
            { nullptr,  857 * MiB },
        };
        const auto m = common_fit_resolve_margins(devs, base, &extra);
        assert(m.size() == 1);
        assert(m[0] == (int64_t) (512 * MiB));
    }

    // Case 4: CPU-only model (devs empty).
    // CPU and nullptr margins apply to margins[0]; GPU margins are ignored.
    {
        const std::vector<ggml_backend_dev_t> devs = {};
        const size_t base[4] = { 512 * MiB, 512 * MiB, 512 * MiB, 512 * MiB };
        const common_fit_dev_margins extra = {
            { &cpu_dev,  300 * MiB },
            { nullptr,   100 * MiB },
            { &dgpu_dev, 999 * MiB },
        };
        const auto m = common_fit_resolve_margins(devs, base, &extra);
        assert(m.size() == 1);
        assert(m[0] == (int64_t) (512 * MiB + 400 * MiB));
    }

    // Case 5: multi-GPU subset (--device) with non-contiguous devices.
    {
        const std::vector<ggml_backend_dev_t> devs = { &dgpu_dev, &gpu2_dev };
        const size_t base[4] = { 1024 * MiB, 2048 * MiB, 0, 0 };
        const common_fit_dev_margins extra = {
            { &igpu_dev, 500 * MiB },
            { &gpu2_dev, 600 * MiB },
        };
        const auto m = common_fit_resolve_margins(devs, base, &extra);
        assert(m.size() == 2);
        assert(m[0] == (int64_t) (1024 * MiB));
        assert(m[1] == (int64_t) (2048 * MiB + 600 * MiB));
    }

    // Case 6: nullptr extra_dev_margins leaves base margins untouched.
    {
        const std::vector<ggml_backend_dev_t> devs = { &dgpu_dev };
        const size_t base[4] = { 1024 * MiB, 0, 0, 0 };
        const auto m = common_fit_resolve_margins(devs, base, nullptr);
        assert(m.size() == 1);
        assert(m[0] == (int64_t) (1024 * MiB));
    }

    printf("test-fit-margins: all 6 cases PASSED\n");
    return 0;
}
