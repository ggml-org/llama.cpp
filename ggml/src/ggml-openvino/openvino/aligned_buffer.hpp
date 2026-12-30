// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Local mirror of OpenVINO's ov::AlignedBuffer, ov::IBufferDescriptor, ov::create_base_descriptor and ov::weight_sharing::Extension::hint_evict, for the early weight release of GGML_OPENVINO_RELEASE_WEIGHTS.
//
// The bodies are provided by the linked libopenvino.so; only the declarations are needed here, which avoids building with OpenVINO's developer headers (same approach as the internal ops in op/). The backend derives from ov::AlignedBuffer, so the data members and the order of the virtual functions must stay in sync with
//   openvino/src/core/dev_api/openvino/runtime/aligned_buffer.hpp
//   openvino/src/core/dev_api/openvino/runtime/shared_buffer.hpp
// The declarations match OpenVINO 2026.5.0 and 2026.5.1. With other versions GGML_OPENVINO_HAS_EVICT_HINT stays undefined, nothing is declared, and the weights are released after compilation. In 2027.0, ov::AlignedBuffer derives from ov::util::IMutableBuffer (openvinotoolkit/openvino#40120): mirror that layout when the backend moves to 2027.0.

#pragma once

#include "openvino/core/version.hpp"

// Linux and Windows: the release of host weights uses madvise or VirtualFree
#if (defined(__linux__) || defined(_WIN32)) && OPENVINO_VERSION_MAJOR == 2026 && OPENVINO_VERSION_MINOR == 5
#    define GGML_OPENVINO_HAS_EVICT_HINT 1
#endif

#ifdef GGML_OPENVINO_HAS_EVICT_HINT

#    include "openvino/core/core_visibility.hpp"

#    include <cstddef>
#    include <future>
#    include <memory>

namespace ov {

class AlignedBuffer;

class OPENVINO_API IBufferDescriptor {
public:
    virtual size_t get_id() const = 0;
    virtual size_t get_offset() const = 0;
    virtual std::shared_ptr<ov::AlignedBuffer> get_source_buffer() const = 0;
    virtual ~IBufferDescriptor();
};

class OPENVINO_API AlignedBuffer {
public:
    AlignedBuffer(size_t byte_size, size_t alignment = 64);
    AlignedBuffer();
    virtual ~AlignedBuffer();

    AlignedBuffer(AlignedBuffer && other);
    AlignedBuffer & operator=(AlignedBuffer && other);

    size_t size() const { return m_byte_size; }

    void * get_ptr() {
        hint_prefetch();
        return m_aligned_buffer;
    }

    const void * get_ptr() const {
        hint_prefetch();
        return m_aligned_buffer;
    }

    virtual std::shared_ptr<IBufferDescriptor> get_descriptor() const;

    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer & operator=(const AlignedBuffer &) = delete;

    virtual void hint_evict() noexcept;
    virtual void hint_prefetch() const;
    virtual std::shared_future<void> hint_prefetch_async() const noexcept;

protected:
    virtual void hint_evict(size_t offset, size_t size) noexcept;
    virtual std::shared_future<void> hint_prefetch_async(size_t offset, size_t size) const noexcept;

    char * m_aligned_buffer;
    size_t m_byte_size;
};

OPENVINO_API std::shared_ptr<IBufferDescriptor>
create_base_descriptor(size_t id, size_t offset, const std::shared_ptr<ov::AlignedBuffer> & source_buffer);

namespace op::v0 {
class Constant;
}  // namespace op::v0

// openvino/src/core/dev_api/openvino/core/weight_sharing_util.hpp
namespace weight_sharing {
class OPENVINO_API Extension {
public:
    static void hint_evict(ov::op::v0::Constant & constant) noexcept;
};
}  // namespace weight_sharing

}  // namespace ov
#endif  // GGML_OPENVINO_HAS_EVICT_HINT
