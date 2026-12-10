#pragma once

// Direct Linux amdxdna DRM accel ioctl interface (/dev/accel/accel*) without XRT.

#include <cstdint>
#include <string>
#include <vector>

// one kind of tile of the array (core, memory or shim)
struct xdna_tile_info {
    uint16_t row_count    = 0;
    uint16_t row_start    = 0;
    uint16_t dma_channels = 0;
    uint16_t locks        = 0;
    uint16_t event_regs   = 0;
};

// what the driver reports about the NPU
struct xdna_info {
    std::string    driver_name;
    int            driver_major       = 0;
    int            driver_minor       = 0;
    int            driver_patch       = 0;
    uint32_t       aie_major          = 0;
    uint32_t       aie_minor          = 0;
    uint32_t       firmware_major     = 0;
    uint32_t       firmware_minor     = 0;
    uint32_t       firmware_patch     = 0;
    uint32_t       firmware_build     = 0;
    uint16_t       columns            = 0;
    uint16_t       rows               = 0;
    uint32_t       column_status_size = 0;
    xdna_tile_info core;
    xdna_tile_info mem;
    xdna_tile_info shim;
    uint32_t       npu_clock_mhz   = 0;  // now; both clocks drop when the NPU is idle
    uint32_t       h_clock_mhz     = 0;
    uint32_t       power_mode      = 0;  // enum amdxdna_power_mode_type
    uint64_t       h_clock_max_mhz = 0;
    uint64_t       tops_max        = 0;
    uint64_t       tops_now        = 0;
    uint64_t       contexts_max    = 0;
    uint64_t       contexts_now    = 0;
};

struct xdna_sensor {
    std::string label;
    std::string units;
    uint32_t    value         = 0;
    int         unit_exponent = 0;  // value is in units; times 10^unit_exponent it is in the base unit (mW and -3: W)
    bool        is_power      = false;
};

// buffer types of the driver (enum amdxdna_bo_type)
enum xdna_buffer_type : uint32_t {
    XDNA_BUFFER_TYPE_SHARE = 1,  // host memory for data; the NPU reads and writes it at the address of its mapping
    XDNA_BUFFER_TYPE_DEV_HEAP =
        2,  // the device memory of the process, in multiples of 64 MiB; needed before a context is created
    XDNA_BUFFER_TYPE_DEV     = 3,  // a piece of the heap, for instruction buffers and overlays
    XDNA_BUFFER_TYPE_COMMAND = 4,  // one command
};

struct xdna_buffer {
    uint32_t         handle     = 0;
    xdna_buffer_type type       = XDNA_BUFFER_TYPE_SHARE;
    uint64_t         size       = 0;
    void *           map        = nullptr;  // where the host reads and writes it
    uint64_t         dev_addr   = 0;        // the address the NPU uses for it
    void *           unmap_base = nullptr;  // what to unmap with the buffer (nothing for dev: it lives inside the heap)
    uint64_t         unmap_size = 0;
};

// a hardware context of the NPU
struct xdna_context {
    uint32_t handle = 0;
    uint32_t sync_handle =
        0;  // DRM synchronisation object where the driver signals the end of the commands of the context
};

// what the driver reports about a hardware context, of any process
struct xdna_context_status {
    uint32_t handle          = 0;
    int64_t  pid             = 0;
    uint32_t start_column    = 0;
    uint32_t columns         = 0;
    uint64_t submitted       = 0;  // commands submitted
    uint64_t cur_completed   = 0;  // commands that ended
    uint64_t errors          = 0;
    uint32_t pasid           = 0;
    // health report of the firmware; all zeros with a firmware that does not have it (protocol under 6.18)
    uint32_t txn_op_index    = 0;  // index of the last operation of the control code that ran
    uint32_t program_counter = 0;
    uint32_t fatal_type      = 0;
    uint32_t exception_type  = 0;
    uint32_t exception_pc    = 0;
    uint32_t app_module      = 0;
};

// the last asynchronous error that the firmware reported; all zeros if there was none
struct xdna_async_error {
    uint64_t code       = 0;
    uint64_t time_us    = 0;
    uint64_t extra_code = 0;
};

// how a wait for a command ended
enum xdna_wait_result {
    XDNA_WAIT_RESULT_DONE,     // the command ended; its header has its state
    XDNA_WAIT_RESULT_TIMEOUT,  // it did not end in the time given; it is still in the driver
    XDNA_WAIT_RESULT_FAILED,   // the wait itself failed
};

// opcodes and states of a command (enum ert_cmd_opcode and enum ert_cmd_state of the driver)
constexpr uint32_t XDNA_COMMAND_START_CU  = 0;
constexpr uint32_t XDNA_COMMAND_CHAIN     = 19;
constexpr uint32_t XDNA_COMMAND_START_NPU = 20;

constexpr uint32_t XDNA_STATE_NEW       = 1;
constexpr uint32_t XDNA_STATE_COMPLETED = 4;
constexpr uint32_t XDNA_STATE_ERROR     = 5;
constexpr uint32_t XDNA_STATE_ABORT     = 6;
constexpr uint32_t XDNA_STATE_TIMEOUT   = 8;

// header of a command with words 32-bit words after it (the compute-unit mask and the payload), in state "new"
uint32_t xdna_command_header(uint32_t opcode, uint32_t words);

// state of a command, from its header
uint32_t xdna_command_state(uint32_t header);

// Flush CPU cache lines covering records ranges of bytes separated by stride bytes using clflushopt + sfence/mfence (NPU DMA is not cache-coherent).
void xdna_flush_cache(const void * first, uint64_t records, uint64_t stride, uint64_t bytes);

const char * xdna_state_name(uint32_t state);

class xdna_device {
  public:
    xdna_device() = default;
    ~xdna_device();
    xdna_device(const xdna_device &)             = delete;
    xdna_device & operator=(const xdna_device &) = delete;

    // opens the device node (/dev/accel/accel0) and checks that its driver is amdxdna
    bool open_dev(const std::string & path, std::string & error);
    void close_dev();

    bool is_open() const { return fd >= 0; }

    // informational queries: they create nothing in the NPU
    bool query_info(xdna_info & info, std::string & error);
    bool query_sensors(std::vector<xdna_sensor> & sensors, std::string & error);
    bool query_contexts(std::vector<xdna_context_status> & contexts, std::string & error);
    bool query_last_error(xdna_async_error & async_error, std::string & error);

    // buffers. size is rounded up to whole pages. A dev_heap buffer has to exist before the dev ones and before a
    // context; it is mapped at an address aligned to 64 MiB
    bool create_buffer(xdna_buffer_type type, uint64_t size, xdna_buffer & buffer, std::string & error);
    // flushes the CPU cache of a range of a buffer (the NPU is not cache coherent): after the host writes what the NPU
    // will read, and before the host reads what the NPU wrote. The driver has a second direction, "from device", but it
    // only takes it for the debug buffer of a context (measured: EINVAL for any other buffer)
    bool sync_buffer(const xdna_buffer & buffer, uint64_t offset, uint64_t size, std::string & error);
    void destroy_buffer(xdna_buffer & buffer);

    // hardware context over tiles core tiles (4 per column). It passes no quality-of-service hints, so the driver
    // runs it at its highest clock level
    bool create_context(uint32_t tiles, uint32_t ops_per_cycle, xdna_context & context, std::string & error);
    // gives the context its overlay (a PDI in a dev buffer) as its only compute unit. Once per context
    bool configure_context(const xdna_context & context,
                           const xdna_buffer &  overlay,
                           uint8_t              function,
                           std::string &        error);
    // gives the context several overlays, each as a compute unit of its own (at most 32): compute unit i runs
    // overlays[i], and every command picks one with its mask of compute units. Once per context
    bool configure_context_units(const xdna_context &                     context,
                                 const std::vector<const xdna_buffer *> & overlays,
                                 uint8_t                                  function,
                                 std::string &                            error);
    void destroy_context(xdna_context & context);

    // submits the command of a k_command buffer; arg_handles are the buffers it uses, which the driver pins. seq is the
    // number of the command in its context: the first one is 0
    bool             submit(const xdna_context &          context,
                            const xdna_buffer &           command,
                            const std::vector<uint32_t> & arg_handles,
                            uint64_t &                    seq,
                            std::string &                 error);
    // waits for a submitted command; timeout_ms = 0 waits without limit. The state of the command is in its header.
    // For the first 2 ms it asks without sleeping, as a thread that sleeps wakes up late.
    // Waiting for the command number 0 waits for every command submitted to the context until then (see wait)
    xdna_wait_result wait(const xdna_context & context, uint64_t seq, uint32_t timeout_ms, std::string & error);

  private:
    bool do_ioctl(unsigned long request, void * arg, const char * what, std::string & error);
    bool get_info(uint32_t param, void * buffer, uint32_t size, const char * what, std::string & error);

    int fd = -1;
};
