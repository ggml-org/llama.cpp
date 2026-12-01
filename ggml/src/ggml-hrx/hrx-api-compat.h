// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// The thin layer over HRX's owned-group runtime (hrx-system 5fbb30ba84,
// "[HRX] Replace global accelerator lifecycle with owned groups").
//
// ONLY the calls whose meaning is unchanged are aliased here; anything whose
// semantics moved (device ownership, queue ownership, the event sink, the
// device-address query) is ported at its call site and says why there. The
// aliases spell out what the old implicit behaviour was, so a reader of a call
// site sees the policy instead of a default:
//
//   old                                              new
//   hrx_stream_synchronize(s)                        hrx_stream_synchronize(s, HRX_WAIT_FLAG_NONE)
//       flush the pending batch, then wait with blocking notifications. The
//       wait policy is a new parameter; NONE is "blocking notifications
//       without active observation", which is what the old call always did.
//   hrx_stream_copy_buffer(s, src, so, dst, do, n)   hrx_stream_copy_buffer_linear(s, src, so, dst, do, n)
//       a linear byte range; `size` was dropped in favour of
//       hrx_transfer_region_t*, and `_linear` is that same copy with the
//       length passed explicitly.
//   hrx_stream_fill_buffer(s, b, off, n, pat, pat_n) hrx_stream_fill_buffer_linear(...)
//       same story: `size` -> region, `_linear` keeps `size`.
//   hrx_stream_execution_barrier(s)                  hrx_stream_barrier(s, nullptr)
//       a full local read/write dependency recorded into the pending batch.
//       NULL is documented as exactly that ("NULL requests a full local
//       read/write dependency"), recorded without submitting, as before.
//
// The macros are function-like and expand to the *new* names only, so they
// cannot recurse: `hrx_stream_copy_buffer_linear` is a different token than
// `hrx_stream_copy_buffer`. Every argument is evaluated exactly once.

#pragma once

#include "hrx_runtime.h"

// old: hrx_stream_synchronize(stream)
#define hrx_stream_synchronize(stream) hrx_stream_synchronize((stream), HRX_WAIT_FLAG_NONE)

// old: hrx_stream_copy_buffer(stream, src, src_offset, dst, dst_offset, size)
#define hrx_stream_copy_buffer(stream, src, src_offset, dst, dst_offset, size)                                   \
    hrx_stream_copy_buffer_linear((stream), (src), (src_offset), (dst), (dst_offset), (size))

// old: hrx_stream_fill_buffer(stream, buffer, offset, size, pattern, pattern_size)
#define hrx_stream_fill_buffer(stream, buffer, offset, size, pattern, pattern_size)                              \
    hrx_stream_fill_buffer_linear((stream), (buffer), (offset), (size), (pattern), (pattern_size))

// old: hrx_stream_execution_barrier(stream)
#define hrx_stream_execution_barrier(stream) hrx_stream_barrier((stream), nullptr)

// old: hrx_stream_update_buffer(stream, host, host_size, dst, dst_offset)
#define hrx_stream_update_buffer(stream, host, host_size, dst, dst_offset)                                       \
    hrx_stream_update_buffer_linear((stream), (host), (host_size), (dst), (dst_offset))

// old: hrx_stream_wait(stream)
#define hrx_stream_wait(stream) hrx_stream_wait((stream), HRX_WAIT_FLAG_NONE)

// NOT aliased, because the mapping is not exact and the call site has to say what it means:
//   hrx_gpu_initialize/_shutdown/_device_count/_device_get   -> hrx_runtime_create, hrx_runtime_query_available_devices,
//       hrx_device_group_create, hrx_device_group_get_device (ggml-hrx.cpp, create_registry_context)
//   hrx_runtime_set_device_event_sink                        -> hrx_runtime_options_t.event_sink at hrx_runtime_create
//   hrx_stream_create(device, ...)                           -> hrx_stream_create(queue, ...)
//   hrx_synchronous_h2d/_d2h(device, ...)                    -> *_linear(queue, ...)
//   hrx_graph_instantiate(graph, flags, out)                 -> hrx_graph_instantiate(graph, queue, flags, out)
//   hrx_buffer_get_device_ptr(buffer, &ptr)                  -> hrx_buffer_query_address(buffer, scope, type, &addr)
//   hrx_buffer_params_t's trailing flags member              -> dropped (three members now)
