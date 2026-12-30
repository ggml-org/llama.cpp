#include "ggml-backend-impl.h"

int main() {
    const ggml_backend_reg_i iface = {
        [](ggml_backend_reg_t) { return "test"; },
        [](ggml_backend_reg_t) { return size_t(0); },
        nullptr,
        nullptr,
        nullptr,
    };
    int calls = 0;
    ggml_backend_reg first  = { GGML_BACKEND_API_VERSION, iface, &calls };
    ggml_backend_reg second = { GGML_BACKEND_API_VERSION, iface, &calls };
    ggml_backend_reg legacy = { GGML_BACKEND_API_VERSION, iface, nullptr };
    first.iface.free = second.iface.free = [](ggml_backend_reg_t reg) {
        ++*static_cast<int *>(reg->context);
    };

    ggml_backend_register(&first);
    ggml_backend_register(&second);
    ggml_backend_register(&legacy);

    ggml_backend_unload(&first);
    ggml_backend_unload(&first);
    GGML_ASSERT(calls == 1);

    ggml_backend_reg_free_all();
    ggml_backend_reg_free_all();
    GGML_ASSERT(calls == 2);
    return 0;
}
