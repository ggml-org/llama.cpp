#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_control_flow_attributes : require

#include "types.glsl"

layout (push_constant) uniform parameter
{
    uint ne00; uint ne02; uint ne03;
    uint nb01; uint nb02; uint nb03;
    uint a_offset; uint d_offset;
    float eps;
    uint num_partials;
#ifdef EPILOGUE
    // element offsets into the tensors a generated epilogue reads and writes (see store_hook.glsl)
    uint epilogue_offs[EPILOGUE_NUM_SLOTS];
#endif
} p;

layout (binding = 0) readonly buffer A {A_TYPE data_a[];};
layout (binding = 1) writeonly buffer D {D_TYPE data_d[];};

#define STORE_DEFAULT(idx, v) data_d[p.d_offset + (idx)] = FLOAT_TO_D(v)
#include "store_hook.glsl"
