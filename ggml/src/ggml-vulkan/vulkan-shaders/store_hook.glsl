// The store hook that lets a shader be the anchor of a generated epilogue (ggml-vulkan-codegen).
// The shader passes each result to store_result(idx, value), where idx is the flat index in dst.
// Without EPILOGUE, that stores the value with the shader's STORE_DEFAULT. With EPILOGUE, it calls
// the generated epilogue. The epilogue's tensors use the bindings after the shader's own, and their
// element offsets are in epilogue_offs, at the end of the push constants.

#define STORE_HOOK_INCLUDED

#ifdef EPILOGUE
#ifndef EPILOGUE_OFFS
#define EPILOGUE_OFFS(i) p.epilogue_offs[i]
#endif
#include "epilogue.glsl"
#endif

// Returns the stored value. With an epilogue, that is the epilogue's result.
float store_result(const uint idx, const float value) {
#ifdef EPILOGUE
    return epilogue(idx, value);
#else
    STORE_DEFAULT(idx, value);
    return value;
#endif
}
