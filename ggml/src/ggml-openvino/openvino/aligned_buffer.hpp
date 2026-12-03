// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//
// Local mirror of OpenVINO's ov::AlignedBuffer, ov::IBufferDescriptor and ov::create_base_descriptor, for the early
// weight release of GGML_OPENVINO_RELEASE_WEIGHTS. Two layouts: OpenVINO 2026.5, and 2027.0 where ov::AlignedBuffer
// derives from ov::util::IMutableBuffer (#40120).
//
// The bodies are provided by the linked libopenvino.so; only the declarations are needed here, which avoids building
// with OpenVINO's developer headers (same approach as the internal ops in op/). The backend derives from
// ov::AlignedBuffer, so the data members and the order of the virtual functions must stay in sync with
//   openvino/src/core/dev_api/openvino/runtime/aligned_buffer.hpp
//   openvino/src/core/dev_api/openvino/runtime/shared_buffer.hpp
//   openvino/src/common/util/include/openvino/util/memory.hpp (2027.0)
// Include it only with the OpenVINO versions it was checked against (see ggml-openvino.cpp). 2027.0 nightlies built
// before #40120 (2026-11-30) still have the 2026.5 layout and do not load a backend built with this one.

#pragma once

#include <cstddef>
#include <future>
#include <memory>
#include <optional>

#include "openvino/core/core_visibility.hpp"
#include "openvino/core/version.hpp"

#if OPENVINO_VERSION_MAJOR >= 2027
namespace ov::util {

struct MemoryProperties {
    size_t offset = 0;
};

class IMemoryHints {
  public:
    virtual ~IMemoryHints() = default;
    virtual void hint_evict() noexcept = 0;
    virtual std::shared_future<void> hint_prefetch() noexcept = 0;
};

class IBuffer : public IMemoryHints {
  public:
    virtual ~IBuffer() = default;
    virtual const std::byte * data() const noexcept = 0;
    virtual size_t size() const noexcept = 0;
    virtual const MemoryProperties & get_properties() const noexcept = 0;
    virtual std::optional<uint64_t> get_id() const noexcept { return std::nullopt; }
};

class IMutableBuffer : public IBuffer {
  public:
    using IBuffer::data;
    virtual std::byte * data() noexcept = 0;
};

}  // namespace ov::util
#endif

namespace ov {

class AlignedBuffer;

class OPENVINO_API IBufferDescriptor {
  public:
    virtual size_t get_id() const = 0;
    virtual size_t get_offset() const = 0;
    virtual std::shared_ptr<ov::AlignedBuffer> get_source_buffer() const = 0;
    virtual ~IBufferDescriptor();
};

#if OPENVINO_VERSION_MAJOR >= 2027
class OPENVINO_API AlignedBuffer : public util::IMutableBuffer {
  public:
    AlignedBuffer(size_t byte_size, size_t alignment = 64);
    AlignedBuffer();
    ~AlignedBuffer() override;

    AlignedBuffer(AlignedBuffer && other);
    AlignedBuffer & operator=(AlignedBuffer && other);

    const std::byte * data() const noexcept override final { return m_aligned_buffer; }
    std::byte * data() noexcept override final { return m_aligned_buffer; }
    size_t size() const noexcept override final { return m_byte_size; }
    const util::MemoryProperties & get_properties() const noexcept override;

    void * get_ptr() { return m_aligned_buffer; }
    const void * get_ptr() const { return m_aligned_buffer; }

    virtual std::shared_ptr<IBufferDescriptor> get_descriptor() const;

    AlignedBuffer(const AlignedBuffer &) = delete;
    AlignedBuffer & operator=(const AlignedBuffer &) = delete;

    void hint_evict() noexcept override;
    std::shared_future<void> hint_prefetch() noexcept override;

  protected:
    virtual void hint_evict(size_t offset, size_t size) noexcept;
    virtual std::shared_future<void> hint_prefetch_async(size_t offset, size_t size) const noexcept;

    std::byte * m_aligned_buffer;
    size_t m_byte_size;
};
#else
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
#endif

OPENVINO_API std::shared_ptr<IBufferDescriptor> create_base_descriptor(
    size_t id, size_t offset, const std::shared_ptr<ov::AlignedBuffer> & source_buffer);

}  // namespace ov
