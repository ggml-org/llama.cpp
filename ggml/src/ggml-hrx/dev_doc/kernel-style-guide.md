# Loom kernel style guide

## Table of contents

- [Kernel files](#kernel-files) covers how the build converts Loom files to `.loomb` files and how the ops refer to the kernels.
- [Kernel routing](#kernel-routing) covers where to select an implementation and how to keep its Loom launch geometry and device code in agreement.

## Kernel routing

Kernel routing is the choice of which Loom kernel will execute an operation for a given graph, workload and device. That choice can affect how GPU threads share the work, which input representation the kernel reads and how many dispatches the operation requires.

Tuning uses performance measurements to choose parameters for a device and workload. Those parameters often influence routing and can also control how the selected kernel runs.

### Options

For `GGML_OP_MUL_MAT` with one input vector, either C++ or Loom can choose between the paired-row and standard schedules. Both sketches use the same compute motifs.

#### C++ chooses the schedule

C++ checks whether the paired-row schedule is eligible and sets the kernel in the HRX descriptor.

```cpp
const bool paired = can_use_mul_mat_vec_pair(dst, input_format, token_capacity, publish_format);
desc.kernel = paired ? &ggml_hrx_kernel_mul_mat_vec_pair : &ggml_hrx_kernel_mul_mat_vec_dot;
ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
```

Each entry sets up its launch and calls its compute motif directly.

```mlir
kernel.def @ggml_mul_mat_vec_pair(...) {
  ... // Each 64-thread workgroup handles up to two rows of src0.
} launch(...) {
  func.call @ggml_matmul_vector_f32_decode_pair(...)
  kernel.return
}

kernel.def @ggml_mul_mat_vec_dot(...) {
  ... // Launch geometry for the standard schedule.
} launch(...) {
  func.call @ggml_matmul_vector_f32_activation_dot(...)
  kernel.return
}
```

#### Loom chooses the schedule

C++ supplies one kernel and passes the information that Loom needs to choose the schedule.

```cpp
desc.kernel = &ggml_hrx_kernel_mul_mat_vec;
desc.config = { ... }; // src0->ne[0], bound input format, token capacity and output mode.
ggml_hrx_kernel * kernel = ggml_hrx_get_kernel(ctx->device, desc);
```

Loom checks eligibility in `@use_pair`. The entry uses that choice twice, first to set the launch geometry and then to call the matching compute motif.

```mlir
func.def pure inline @use_pair() -> (i1) {
  ... // Read the configuration and check paired-row eligibility.
}

kernel.def @ggml_mul_mat_vec(...) {
  %paired = func.call pure @use_pair() : () -> (i1)
  %groups, %threads = func.call pure @launch_for_schedule(%paired, ...)
      : (...) -> (index, index)
  %one = index.constant 1 : index
  kernel.launch.config workgroups(%groups, %one, %one)
                       workgroup_size(%threads, %one, %one) : index
} launch(...) {
  %paired = func.call pure @use_pair() : () -> (i1)
  scf.if %paired {
    func.call @ggml_matmul_vector_f32_decode_pair(...)
  } else {
    func.call @ggml_matmul_vector_f32_activation_dot(...)
  }
  kernel.return
}
```

When the configuration is known during specialization, Loom can remove the unused path. Both options can produce the same device code.

### Decision

**Prefer C++ routing and dispatch a Loom entry that calls the selected implementation directly.** Name the entry for the operation and the specialization C++ selects. Keep launch geometry, device indexing, synchronization and target-specific compute motifs in Loom. Entries can share those motifs. When a GPU needs a different route, select it in C++. When the route needs a GPU-specific instruction sequence, specialize its motif in Loom.

#### Rationale

C++ may need to know the route ahead of time. For example, a split-K implementation that writes one partial output per partition requires the planner to allocate those partials and arrange their reduction.

Calling the selected motif directly can also reduce JIT compilation time. In a `gfx1151` experiment, the median compile time was 157.6 ms with a broad Loom selector and 24.5 ms when the same entry called the selected motif directly. [Routing RFC and compiler measurements](https://github.com/ROCm/ggml-staging-automation/issues/189).

## Kernel files

`kernels/kernels.cmake` lists each Loom file with a `kernel.def` as a kernel source. Its `LIBS` are the other Loom files that the kernel source needs, such as the files in `matmul/lib` and `motifs`. The CMake configuration fails if a Loom file is not listed, if a listed file does not exist or if a kernel source has no `kernel.def`.

The build runs `loom-link` on each kernel source and its `LIBS`. The result is one `.loomb` file for each kernel source. A `.loomb` file is a Loom bytecode module that keeps `config.decl` and `target.decl`. It is not a code object. The runtime finishes it for each device: it adds the target records of the device, binds the config values, selects the templates and compiles the kernel. A file with more than one kernel is converted one time.

`loomb.cmake` finds the kernels in each kernel source and writes `kernels.generated.h` in the build directory. This header has the bytes of each `.loomb` file as `ggml_hrx_loomb_<file name>` and the function name of each kernel as `ggml_hrx_symbol_<kernel name>`.

The kernel name is the file name and the function name, without the `ggml_` prefix. The file name is not repeated if the function name already starts with it. For example, `ggml_mul_mat_tiled` in `mul_mat.loom` has the name `mul_mat_tiled`, and `ggml_cpy_f32_stream` in `cpy_f32.loom` has the name `cpy_f32_stream`. The build fails if two kernels have the same name or two kernel sources have the same file name.

`kernels.h` is written by hand. It has one `ggml_hrx_loomb` for each kernel, with the path of the Loom file in a comment above it. The ops set `desc.kernel` to one of them. To add a kernel, add the Loom file to `kernels/kernels.cmake` and add its entry to `kernels.h`.
