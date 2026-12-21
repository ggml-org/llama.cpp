# Loom kernel style guide

## Table of contents

- [Adding a kernel](#adding-a-kernel) covers how to find an existing kernel to extend.
- [Kernel routing](#kernel-routing) covers where to select an implementation and how to keep its Loom launch geometry and device code in agreement.
- [Adding a quantization format](#adding-a-quantization-format) explains how a format-specific Loom kernel reuses scales and packed weights across packets.

## Adding a kernel

Before adding a Loom kernel, try extending or improving an existing kernel for the new workload first. Existing kernels can be found in the [generated kernel inventory](kernel-inventory.md) or [registry](../kernels.h).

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

## Adding a quantization format

**How do we keep support for many GGML quantization formats manageable while preserving the load reuse that makes each format fast?**

### Simple example

Consider a paired-row `GGML_OP_MUL_MAT` kernel with a Q1_0 weight matrix (`src0`) and one F32 activation vector (`src1`). The pseudocode follows lane 0 (one GPU thread) through the first block of `src0[row]`. Which loads can it reuse across its four weight packets?

One GGML `block_q1_0` stores 128 weights in 18 bytes. The FP16 scale `d` applies to the whole block. Each bit of `qs` selects `+d` or `−d` for one weight.

```text
Block byte     0–1    2      3      4       5       6       ...   17
Field           d    qs[0]  qs[1]  qs[2]   qs[3]   qs[4]    ...  qs[15]
Weight signs         0–7    8–15   16–23   24–31   32–39    ...  120–127
```

```python
def ggml_dequant_f32_vector4(weight_row, k):  # Q1_0 case of the generic decoder
    block = weight_row.blocks[k // 128]
    i = k % 128
    d = load(block.d)
    signs = load(block.qs[i // 8])
    return decode_four_signs(signs, i % 8, d)

partial = 0.0
for k in (0, 32, 64, 96):
    w = ggml_dequant_f32_vector4(src0[row], k)
    partial += dot(w, src1[k:k + 4])
```

```text
Packet                 0          1          2          3
Weights in the row     0–3        32–35      64–67      96–99
Sign byte              qs[0]      qs[4]      qs[8]      qs[12]
Scale                  d          d          d          d
```

**Generic one-packet decoder (four scale loads)**

```mlir
// Scale reads from the four inlined calls. Each view addresses bytes 0–1 of block 0.
%d0 = vector.load %d_view0[%c0] : view<1xf16> -> vector<1xf16>  // k = 0
%d1 = vector.load %d_view1[%c0] : view<1xf16> -> vector<1xf16>  // k = 32
%d2 = vector.load %d_view2[%c0] : view<1xf16> -> vector<1xf16>  // k = 64
%d3 = vector.load %d_view3[%c0] : view<1xf16> -> vector<1xf16>  // k = 96
```

**Explicit reuse (one scale load)**

```mlir
%d = vector.load %d_view0[%c0] : view<1xf16> -> vector<1xf16>
// Each call reads its own sign byte and uses the same %d.
%w0 = func.call @ggml_q1_0_preloaded_f32_vector4(%weight, %row_base, %k0, %d) : (buffer, offset, index, vector<1xf16>) -> (vector<4xf32>)
%w1 = func.call @ggml_q1_0_preloaded_f32_vector4(%weight, %row_base, %k1, %d) : (buffer, offset, index, vector<1xf16>) -> (vector<4xf32>)
%w2 = func.call @ggml_q1_0_preloaded_f32_vector4(%weight, %row_base, %k2, %d) : (buffer, offset, index, vector<1xf16>) -> (vector<4xf32>)
%w3 = func.call @ggml_q1_0_preloaded_f32_vector4(%weight, %row_base, %k3, %d) : (buffer, offset, index, vector<1xf16>) -> (vector<4xf32>)
```

**The generic decoder misses cross-packet load reuse.** It returns four weights and carries no loaded scale into the next call. In a Q1_0 experiment on a Radeon 8065S (`gfx1151`), the generated code retained all four scale loads. Explicit reuse reduced that count to one. Both versions still issued four sign-byte loads and matched the CPU reference bit for bit with the same inputs and launch geometry.

| Q1_0 matrix | Median dispatch, scale loaded per packet | Median dispatch, scale loaded once |
|---|---:|---:|
| 4096 × 4096 | 19.87 µs | 17.99 µs |
| 8192 × 8192 | 109.46 µs | 93.11 µs |

A separate model benchmark on an RX 7900 XTX measured 3.40% higher Bonsai 8B decode throughput with the Q1_0 change (95% interval +3.03% to +3.78%).

### Options

To walk through the options lets consider a more complex example. Take a `GGML_OP_MUL_MAT` for one F32 input vector (`src1`) and a quantized weight matrix (`src0`). Each workgroup computes two adjacent output rows. The pseudocode follows one lane through the shared loop. The design choice is how `decode_four_packets` obtains the weights.

```python
partial = {row0: 0, row1: 0}
for block in blocks_assigned_to_lane:
    a = load_four_activation_packets(src1, block, lane)
    for row in (row0, row1):
        w = decode_four_packets(src0, row, block, lane)
        partial[row] += dot(a, w)  # Both rows use the same four activation packets.
reduce_lanes_and_store(dst, partial)
```

We measured the paired-row matvec on a Radeon 8065S (`gfx1151`). For 8192 × 8192 weights, the first three rows give the median host-observed time per dispatch over 12 paired rounds. The compiler follow-up measured the percentage change from a dedicated kernel timed in the same run. All variants matched the GGML CPU reference bit for bit.

| Option | Q2_K | Q5_K |
|---|---:|---:|
| One kernel per format | 147.83 µs | 250.94 µs |
| Select the format at compile time | 146.48 µs | 253.65 µs |
| Prepare shared values, then decode | 147.24 µs | 250.29 µs |
| Let the compiler merge packet loads | +1.14% host time | +0.22% GPU time |

#### Give each weight format its own kernel

With two seperate kernels for **Q5_K** and **Q2_K** kernels the loom code would look like the follow. Each schedule is capable of optimal load-reuse and can re-use shared motifs for common compute operations.

**Q5_K.** Four packets share one block header and one word of high bits. Follow `%low01` into the first two decodes and `%low23` into the last two. Each pair takes different nibbles from the same loaded bytes.

```mlir
kernel.def @whole_q5k() { ... } launch(%input: buffer, %weight: buffer, %output: buffer) {
  ... // A 64-lane workgroup handles rows 0 and 1 of this pair.
  %sum0, %sum1 = scf.for %base = [%zero to %blocks step %four](...) {
    %block = index.add %base, %cohort : index
    %a0, %a1, %a2, %a3 = func.call @rfc_activation(%input, %k, %block, %lane)
    ... // Address row0's block_q5_K and this lane's packet position.
    %header = vector.load %header_view[%zero] : view<4xi32> -> vector<4xi32>
    ... // Unpack %dm and %scales from the 16-byte header.
    %high  = vector.load %qh_bytes[%high_index] : view<32xi8> -> vector<4xi8>
    %low01 = vector.load %qs_words[%index01] : view<32xi32> -> vector<1xi32>
    %low23 = vector.load %qs_words[%index23] : view<32xi32> -> vector<1xi32>

    %w0 = func.call @ggml_q5k_pair_preloaded_f32_vector4(%g0, %dm, %scales, %high, %low01)
    %w1 = func.call @ggml_q5k_pair_preloaded_f32_vector4(%g1, %dm, %scales, %high, %low01)
    %w2 = func.call @ggml_q5k_pair_preloaded_f32_vector4(%g2, %dm, %scales, %high, %low23)
    %w3 = func.call @ggml_q5k_pair_preloaded_f32_vector4(%g3, %dm, %scales, %high, %low23)
    %dot0 = func.call @rfc_dot(%a0, %a1, %a2, %a3, %w0, %w1, %w2, %w3)
    ... // Decode row1, dot it with the same activations and accumulate both rows.
  }
  func.call @rfc_publish(%output, %row0, %row1, %lane, %sum0, %sum1)
  kernel.return
}
```

**Q2_K.** One code word supplies all four packets in the lane’s half of the block. Each byte supplies four two-bit codes. Slots 0, 1, 2 and 3 select bits 0–1, 2–3, 4–5 and 6–7 respectively from every byte of `%codes`.

```mlir
kernel.def @whole_q2k() { ... } launch(%input: buffer, %weight: buffer, %output: buffer) {
  ... // Same workgroup, rows and activation layout as Q5_K.
  %sum0, %sum1 = scf.for %base = [%zero to %blocks step %four](...) {
    %block = index.add %base, %cohort : index
    %a0, %a1, %a2, %a3 = func.call @rfc_activation(%input, %k, %block, %lane)
    ... // Address row0's block_q2_K and select the half this lane consumes.
    %dm     = vector.load %dm_view[%zero] : view<2xf16> -> vector<2xf16>
    %scales = vector.load %scale_view[%scale_index] : view<4xi32> -> vector<2xi32>
    %codes  = vector.load %code_view[%code_index] : view<16xi32> -> vector<1xi32>

    %w0 = func.call @rfc_q2_consume_half(%zero,  %packet, %dm, %scales, %codes)
    %w1 = func.call @rfc_q2_consume_half(%one,   %packet, %dm, %scales, %codes)
    %w2 = func.call @rfc_q2_consume_half(%two,   %packet, %dm, %scales, %codes)
    %w3 = func.call @rfc_q2_consume_half(%three, %packet, %dm, %scales, %codes)
    %dot0 = func.call @rfc_dot(%a0, %a1, %a2, %a3, %w0, %w1, %w2, %w3)
    ... // Decode row1, dot it with the same activations and accumulate both rows.
  }
  func.call @rfc_publish(%output, %row0, %row1, %lane, %sum0, %sum1)
  kernel.return
}
```

We compared dedicated kernels that reuse loads across four packets with the generic one-packet loader. Gains are median increases in matvec throughput over 12 paired rounds on the Radeon 8065S.

| Weight matrix | Q5_K gain | Q2_K gain |
|---|---:|---:|
| 4096 × 4096 | +6.62% | +7.58% |
| 8192 × 8192 | +3.28% | +0.84% |

#### Switch on the weight format inside the kernel

For standard GGML blocks, C++ maps `src0->type` to an HRX format ID and binds it in the kernel configuration before compilation. During specialization, `config.get` returns that constant. Loom resolves the `scf.switch` and removes the unused arms before emitting GPU instructions. For a Q2_K launch the GPU executes the Q2_K loads directly on every block-loop iteration.

Consider a paired-row entry that accepts Q2_K and Q4_K. One switch covers all four weight packets for a lane. Each arm can reuse its own packed words, then hand the four decoded vectors to the common dot product.

```mlir
%format = config.get @ggml.matmul.vector.weight_format : index
... // In the block loop, %a0 through %a3 hold this lane's activation packets.
%w0, %w1, %w2, %w3 = scf.switch %format -> (...) {
  case 12 { // GGML_TYPE_Q2_K
    // The Q2_K body above reads one code word for all four packets.
    %v0, %v1, %v2, %v3 = func.call @rfc_q2_weights(%src0, %row, %blocks, %block, %g0, %packet)
    scf.yield %v0, %v1, %v2, %v3
  }
  default { // GGML_TYPE_Q4_K (HRX format 4)
    ... // Read the block header for the group scales and minima.
    %q01 = vector.load %qs[%word01] : view<32xi32> -> vector<1xi32>  // Packets 0 and 1.
    %q23 = vector.load %qs[%word23] : view<32xi32> -> vector<1xi32>  // Packets 2 and 3.
    ... // Decode the low nibbles for the first packet in each pair and the high nibbles for the second.
    scf.yield %v0, %v1, %v2, %v3
  }
}
%dot = func.call @rfc_dot(%a0, %a1, %a2, %a3, %w0, %w1, %w2, %w3)
```

The paired-row experiment made the same compile-time choice with an `scf.if` between the full Q2_K and Q5_K decoders. It recovered dedicated-kernel performance for both formats. Each specialization matched its dedicated kernel’s GPU instructions byte for byte.


Things look a little uglier when adding  formats however. For one example from a kernel in the wild  IQ4_XS and IQ4_NL in the tiled `GGML_OP_MUL_MAT` kernel, `@ggml_mul_mat_tiled_input_f32_publish_f32`. Needs complex multi level switches to recover optimal load-reuse schedule.

```text
Format   Weights per block   Fields in memory, in order
Q5_K           256           dm | scales | high bits | low bits
IQ4_XS         256           d (2 B) | high scale bits (2 B) | low scale bits (4 B) | codes (128 B)
IQ4_NL          32           d (2 B) | codes (16 B)
```

```mlir
scf.switch %weight_format {
  case 5 { // GGML_TYPE_Q5_K
    scf.for %block = [%begin to %end step %one] {
      %dm, %scales, %qh = func.call @ggml_q5k_load_decode_state(%src0, %row_base, %block, %p)
      scf.for %g = [%zero to %eight step %one] {
        // The decoder reads this group's low bits using the block fields already loaded.
        %w = func.call @ggml_q5k_preloaded_f32_vector4(%src0, %row_base, %block, %g, %p, %dm, %scales, %qh)
        ... // Stage %w and use it in this group's tile multiply.
      }
    }
    scf.yield
  }
  default { // The IQ4 formats in this example.
    %table = func.call @ggml_iq4nl_table_i8() : () -> (vector<16xi8>)
    scf.switch %weight_format {
      case 23 { // GGML_TYPE_IQ4_XS
        scf.for %block = [%begin to %end step %one] {
          // One 8-byte header contains d and the scale bits for all eight groups.
          %header, %scales_l = func.call @ggml_iq4xs_load_decode_state(%src0, %row_base, %block)
          scf.for %g = [%zero to %eight step %one] {
            %w = func.call @ggml_iq4xs_preloaded_f32_vector4(
                %table, %src0, %row_base, %block, %g, %p, %header, %scales_l)
            ... // Stage %w and multiply before reusing the tile.
          }
        }
        scf.yield
      }
      default { // GGML_TYPE_IQ4_NL
        scf.for %block32 = [%begin32 to %end32 step %one] {
          // Each 32-weight block has its own d. This call reads d and four packed codes.
          %w = func.call @ggml_iq4nl_f32_vector4(%table, %src0, %row_base, %block32, %p)
          ... // Same F16 tile and multiply.
        }
        scf.yield
      }
    }
    scf.yield
  }
}
```

Loom can still fold both switches for each compiled format. The maintenance cost shows up when adding a format. Its reuse schedule now determines where to set up shared values, which block loop to enter and how to decode a packet before the paths meet at the tile multiply.

#### Prepare shared values, then decode packets

Each format supplies two helpers. For one row and block, a lane calls `prepare` once to load the state for four packets. It passes that same state to `consume` once per packet. Each call returns four F32 weights for the dot product.

```mlir
%a0, %a1, %a2, %a3 = func.call @rfc_activation(%input, %k, %block, %lane)
%state = template.apply<@rfc.prepare>(%format, %weight, %row0, %blocks, %block, %group0, %packet)
    : (index, buffer, index, index, index, index, index) -> (vector<7xi32>)
%w0 = template.apply<@rfc.consume>(%format, %state, %group0, %zero,  %packet)
    : (index, vector<7xi32>, index, index, index) -> (vector<4xf32>)
%w1 = template.apply<@rfc.consume>(%format, %state, %group0, %one,   %packet)
%w2 = template.apply<@rfc.consume>(%format, %state, %group0, %two,   %packet)
%w3 = template.apply<@rfc.consume>(%format, %state, %group0, %three, %packet)
%dot0 = func.call @rfc_dot(%a0, %a1, %a2, %a3, %w0, %w1, %w2, %w3)
```

Every `prepare` returns the same type, `vector<7xi32>`, and every `consume` accepts it as its state argument. The shared loop passes those seven words through. Their meaning comes from the format. For example, `%state[3]` holds packed weight codes for Q2_K and packed scales for Q5_K. Each format’s `consume` must unpack the layout its `prepare` produced.

This works, this schedule matched the dedicated Q2_K kernel’s GPU instructions byte for byte, but it has several downsides.

- The `vector<7xi32>` created by prepare looses all context, one has to look at the individual specialized preparation functions for each quantized type to understand their meaning in one specific circumstance.

- The schedule is fixed at one prepare, and one consume. That may be optimal for some weight formats but some may prefer to load scales etc at a higher level.

#### Give the compiler enough information to merge loads

Return to Q1_0. Its original packet interface used `k` to locate both the signs and the scale. An experimental version takes two coordinates. Each call uses its own `k` for the signs and the common `k0` for the scale.

```mlir
// Q1_0 case of the generic decoder. The scale load stays inside each call.
%d = func.call @ggml_q1_0_load_decode_state(%src0, %row_base, %scale_k)
%w = func.call @ggml_q1_0_preloaded_f32_vector4(%src0, %row_base, %k, %d)

// Caller in the paired-row loop. The last argument always denotes the same block.
%w0 = func.call @common_ggml_dequant_f32_vector4(..., %k0, %k0)
%w1 = func.call @common_ggml_dequant_f32_vector4(..., %k1, %k0)
%w2 = func.call @common_ggml_dequant_f32_vector4(..., %k2, %k0)
%w3 = func.call @common_ggml_dequant_f32_vector4(..., %k3, %k0)
```

After inlining, all four scale addresses are computed from exactly the same expression. At 8192 × 8192 on `gfx1151` the revised Q1_0 and Q2_K decoders produced the same native instructions as explicit preload.

### Decision

**Give each quantization format its own Loom kernel for the operation.** For `GGML_OP_MUL_MAT`, C++ selects the entry from `src0->type`. Put the format’s loads, decodes and any synchronization that enables their reuse in the same schedule. Share motifs for compute so that the kernel becomes a simple entry point differing in how de quantization is applied before calling into shared templates.

#### Rationale

A dedicated entry costs a dispatch choice and a weight loop per format. In tiled matmul, a developer adding IQ4_XS can place its table before the block loop and its header before the group loop without extending a shared state or a nested switch. The developer tuning Q5_K can trace each low word directly to the two packets that consume it. Explicit load placement keeps that reuse visible through changes to the decoder and compiler.
