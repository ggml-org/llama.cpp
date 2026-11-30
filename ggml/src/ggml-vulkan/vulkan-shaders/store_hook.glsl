// The store hook that lets a shader be the anchor of a generated epilogue (ggml-vulkan-codegen).
//
// The shader passes each result element to store_result(idx, value), where idx is the element's
// flat index in dst. Normally store_result just stores the value, with STORE_DEFAULT(idx, value),
// which the shader defines before including this file. When EPILOGUE is defined, store_result
// calls the generated epilogue instead, which applies the fused ops and writes their outputs.
//
// The epilogue reads and writes its tensors through bindings that follow the shader's own. The
// shader also declares `uint epilogue_offs[EPILOGUE_NUM_SLOTS]` at the end of its push constants:
// an element offset into each of those tensors, which the generated code reads as EPILOGUE_OFFS(i).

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
