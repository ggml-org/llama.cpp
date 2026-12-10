#include "xdna-device.h"

#include <cpuid.h>
#include <fcntl.h>
#include <immintrin.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <cerrno>
#include <cstddef>
#include <cstring>
#include <ctime>

// the interface of the amdxdna driver (uapi/amdxdna_accel.h, from Linux); it brings drm.h of the system
#include <amdxdna_accel.h>

namespace {

constexpr uintptr_t XDNA_CACHE_LINE = 64;

// whether the processor has clflushopt (CPUID leaf 7, EBX bit 23), which flushes lines without ordering them against
// each other, as the driver uses it when it can
bool xdna_device_has_flush_opt() {
    unsigned a = 0;
    unsigned b = 0;
    unsigned c = 0;
    unsigned d = 0;
    return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b & bit_CLFLUSHOPT) != 0;
}

__attribute__((target("clflushopt"))) void xdna_device_flush_opt(const uint8_t * first,
                                                                 uint64_t        records,
                                                                 uint64_t        stride,
                                                                 uint64_t        bytes) {
    for (uint64_t r = 0; r < records; r++) {
        const uintptr_t end = reinterpret_cast<uintptr_t>(first + r * stride) + bytes;
        for (uintptr_t line = reinterpret_cast<uintptr_t>(first + r * stride) & ~(XDNA_CACHE_LINE - 1); line < end;
             line += XDNA_CACHE_LINE) {
            _mm_clflushopt(reinterpret_cast<void *>(line));
        }
    }
}

void xdna_device_flush_plain(const uint8_t * first, uint64_t records, uint64_t stride, uint64_t bytes) {
    for (uint64_t r = 0; r < records; r++) {
        const uintptr_t end = reinterpret_cast<uintptr_t>(first + r * stride) + bytes;
        for (uintptr_t line = reinterpret_cast<uintptr_t>(first + r * stride) & ~(XDNA_CACHE_LINE - 1); line < end;
             line += XDNA_CACHE_LINE) {
            _mm_clflush(reinterpret_cast<void *>(line));
        }
    }
}

// the device memory of a process grows in units of this size (AIE2_DEVM_SIZE of the driver), and the firmware gets
// the address of every unit: the heap is mapped at a multiple of it
constexpr uint64_t XDNA_HEAP_UNIT = 64ull << 20;

constexpr const char * XDNA_DRIVER_NAME = "amdxdna_accel_driver";

std::string xdna_device_errno(const std::string & what) {
    return what + ": " + std::strerror(errno);
}

std::string xdna_device_text(const unsigned char * text, size_t size) {
    size_t length = 0;
    while (length < size && text[length] != 0) {
        length++;
    }
    return std::string(reinterpret_cast<const char *>(text), length);
}

xdna_tile_info xdna_device_tile(const amdxdna_drm_query_aie_tile_metadata & in_tile) {
    xdna_tile_info tile;
    tile.row_count    = in_tile.row_count;
    tile.row_start    = in_tile.row_start;
    tile.dma_channels = in_tile.dma_channel_count;
    tile.locks        = in_tile.lock_count;
    tile.event_regs   = in_tile.event_reg_count;
    return tile;
}

// DRM_AMDXDNA_HWCTX_CONFIG_CU with one compute unit: struct amdxdna_hwctx_param_config_cu ends in a flexible array,
// which C++ does not have, so its layout is spelled out here
struct xdna_config_one_cu {
    uint16_t          num_cus;
    uint16_t          pad[3];
    amdxdna_cu_config cu;
};

static_assert(offsetof(xdna_config_one_cu, cu) == sizeof(amdxdna_hwctx_param_config_cu),
              "layout of the CU configuration");

// glibc takes the request of ioctl as unsigned long and musl (POSIX) as int, which overflows on _IOWR constants
int xdna_device_ioctl(int fd, unsigned long request, void * arg) {
#if defined(__GLIBC__)
    return ::ioctl(fd, request, arg);
#else
    return ::ioctl(fd, static_cast<int>(request), arg);
#endif
}

}  // namespace

uint32_t xdna_command_header(uint32_t opcode, uint32_t words) {
    // state: bits 0-3, extra compute-unit masks: bits 10-11 (none), words: bits 12-22, opcode: bits 23-27
    return (XDNA_STATE_NEW & 0xfu) | ((words & 0x7ffu) << 12) | ((opcode & 0x1fu) << 23);
}

uint32_t xdna_command_state(uint32_t header) {
    return header & 0xfu;
}

void xdna_flush_cache(const void * first, uint64_t records, uint64_t stride, uint64_t bytes) {
    static const bool flush_opt = xdna_device_has_flush_opt();
    if (first == nullptr || records == 0 || bytes == 0) {
        return;
    }
    // clflushopt is ordered only by full barriers, before and after, as in drm_clflush_virt_range
    _mm_mfence();
    if (flush_opt) {
        xdna_device_flush_opt(static_cast<const uint8_t *>(first), records, stride, bytes);
    } else {
        xdna_device_flush_plain(static_cast<const uint8_t *>(first), records, stride, bytes);
    }
    _mm_mfence();
}

const char * xdna_state_name(uint32_t state) {
    switch (state) {
        case 0:
            return "invalid";
        case 1:
            return "new";
        case 2:
            return "queued";
        case 3:
            return "running";
        case 4:
            return "completed";
        case 5:
            return "error";
        case 6:
            return "abort";
        case 7:
            return "submitted";
        case 8:
            return "timeout";
        case 9:
            return "no response";
        default:
            return "unknown";
    }
}

xdna_device::~xdna_device() {
    close_dev();
}

bool xdna_device::do_ioctl(unsigned long request, void * arg, const char * what, std::string & error) {
    if (fd < 0) {
        error = std::string(what) + ": the device is not open";
        return false;
    }
    int ret;
    int again = 0;
    do {
        ret = xdna_device_ioctl(fd, request, arg);
    } while (ret == -1 && (errno == EINTR || (errno == EAGAIN && ++again < 64)));
    if (ret == -1) {
        error = xdna_device_errno(what);
        return false;
    }
    return true;
}

bool xdna_device::get_info(uint32_t param, void * buffer, uint32_t size, const char * what, std::string & error) {
    amdxdna_drm_get_info args;
    std::memset(&args, 0, sizeof(args));
    args.param       = param;
    args.buffer_size = size;
    args.buffer      = (uint64_t) (uintptr_t) buffer;
    return do_ioctl(DRM_IOCTL_AMDXDNA_GET_INFO, &args, what, error);
}

bool xdna_device::open_dev(const std::string & path, std::string & error) {
    close_dev();
    fd = ::open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) {
        error = xdna_device_errno("cannot open " + path);
        return false;
    }
    char        name[64] = { 0 };
    drm_version version;
    std::memset(&version, 0, sizeof(version));
    version.name     = name;
    version.name_len = sizeof(name) - 1;
    if (!do_ioctl(DRM_IOCTL_VERSION, &version, "DRM_IOCTL_VERSION", error)) {
        close_dev();
        return false;
    }
    if (std::strcmp(name, XDNA_DRIVER_NAME) != 0) {
        error = path + " is not an AMD XDNA NPU (its driver is \"" + name + "\")";
        close_dev();
        return false;
    }
    return true;
}

void xdna_device::close_dev() {
    if (fd >= 0) {
        ::close(fd);
        fd = -1;
    }
}

bool xdna_device::query_info(xdna_info & info, std::string & error) {
    info = xdna_info();

    char        name[64] = { 0 };
    drm_version version;
    std::memset(&version, 0, sizeof(version));
    version.name     = name;
    version.name_len = sizeof(name) - 1;
    if (!do_ioctl(DRM_IOCTL_VERSION, &version, "DRM_IOCTL_VERSION", error)) {
        return false;
    }
    info.driver_name  = name;
    info.driver_major = version.version_major;
    info.driver_minor = version.version_minor;
    info.driver_patch = version.version_patchlevel;

    amdxdna_drm_query_firmware_version firmware;
    std::memset(&firmware, 0, sizeof(firmware));
    if (!get_info(DRM_AMDXDNA_QUERY_FIRMWARE_VERSION, &firmware, sizeof(firmware), "firmware version", error)) {
        return false;
    }
    info.firmware_major = firmware.major;
    info.firmware_minor = firmware.minor;
    info.firmware_patch = firmware.patch;
    info.firmware_build = firmware.build;

    amdxdna_drm_query_aie_metadata metadata;
    std::memset(&metadata, 0, sizeof(metadata));
    if (!get_info(DRM_AMDXDNA_QUERY_AIE_METADATA, &metadata, sizeof(metadata), "AIE metadata", error)) {
        return false;
    }
    info.aie_major          = metadata.version.major;
    info.aie_minor          = metadata.version.minor;
    info.columns            = metadata.cols;
    info.rows               = metadata.rows;
    info.column_status_size = metadata.col_size;
    info.core               = xdna_device_tile(metadata.core);
    info.mem                = xdna_device_tile(metadata.mem);
    info.shim               = xdna_device_tile(metadata.shim);

    amdxdna_drm_query_clock_metadata clocks;
    std::memset(&clocks, 0, sizeof(clocks));
    if (!get_info(DRM_AMDXDNA_QUERY_CLOCK_METADATA, &clocks, sizeof(clocks), "clocks", error)) {
        return false;
    }
    info.npu_clock_mhz = clocks.mp_npu_clock.freq_mhz;
    info.h_clock_mhz   = clocks.h_clock.freq_mhz;

    amdxdna_drm_get_power_mode power;
    std::memset(&power, 0, sizeof(power));
    if (!get_info(DRM_AMDXDNA_GET_POWER_MODE, &power, sizeof(power), "power mode", error)) {
        return false;
    }
    info.power_mode = power.power_mode;

    amdxdna_drm_get_resource_info resources;
    std::memset(&resources, 0, sizeof(resources));
    if (!get_info(DRM_AMDXDNA_QUERY_RESOURCE_INFO, &resources, sizeof(resources), "resources", error)) {
        return false;
    }
    info.h_clock_max_mhz = resources.npu_clk_max;
    info.tops_max        = resources.npu_tops_max;
    info.tops_now        = resources.npu_tops_curr;
    info.contexts_max    = resources.npu_task_max;
    info.contexts_now    = resources.npu_task_curr;
    return true;
}

bool xdna_device::query_sensors(std::vector<xdna_sensor> & in_sensors, std::string & error) {
    in_sensors.clear();
    // the total power and the use of every column
    std::vector<amdxdna_drm_query_sensor> sensors(64);
    std::memset(sensors.data(), 0, sensors.size() * sizeof(sensors[0]));
    amdxdna_drm_get_info args;
    std::memset(&args, 0, sizeof(args));
    args.param       = DRM_AMDXDNA_QUERY_SENSORS;
    args.buffer_size = (uint32_t) (sensors.size() * sizeof(sensors[0]));
    args.buffer      = (uint64_t) (uintptr_t) sensors.data();
    if (!do_ioctl(DRM_IOCTL_AMDXDNA_GET_INFO, &args, "sensors", error)) {
        return false;
    }
    // the driver returns the size it wrote
    const size_t count = args.buffer_size / sizeof(sensors[0]);
    for (size_t i = 0; i < count && i < sensors.size(); i++) {
        xdna_sensor sensor;
        sensor.label         = xdna_device_text(sensors[i].label, sizeof(sensors[i].label));
        sensor.units         = xdna_device_text(sensors[i].units, sizeof(sensors[i].units));
        sensor.value         = sensors[i].input;
        sensor.unit_exponent = sensors[i].unitm;
        sensor.is_power      = sensors[i].type == AMDXDNA_SENSOR_TYPE_POWER;
        in_sensors.push_back(sensor);
    }
    return true;
}

bool xdna_device::query_contexts(std::vector<xdna_context_status> & contexts, std::string & error) {
    contexts.clear();
    std::vector<amdxdna_drm_hwctx_entry> entries(64);
    std::memset(entries.data(), 0, entries.size() * sizeof(entries[0]));
    amdxdna_drm_get_array args;
    std::memset(&args, 0, sizeof(args));
    args.param        = DRM_AMDXDNA_HW_CONTEXT_ALL;
    args.element_size = sizeof(entries[0]);
    args.num_element  = (uint32_t) entries.size();
    args.buffer       = (uint64_t) (uintptr_t) entries.data();
    if (!do_ioctl(DRM_IOCTL_AMDXDNA_GET_ARRAY, &args, "contexts", error)) {
        return false;
    }
    // the driver returns how many entries it wrote and their size, which is smaller with an older driver
    const size_t    element = args.element_size;
    const uint8_t * bytes   = reinterpret_cast<const uint8_t *>(entries.data());
    if (element == 0 || element > sizeof(entries[0])) {
        error = "contexts: unexpected entry size";
        return false;
    }
    for (size_t i = 0; i < args.num_element && i < entries.size(); i++) {
        amdxdna_drm_hwctx_entry entry;
        std::memset(&entry, 0, sizeof(entry));
        std::memcpy(&entry, bytes + i * element, element);
        xdna_context_status status;
        status.handle          = entry.context_id;
        status.pid             = entry.pid;
        status.start_column    = entry.start_col;
        status.columns         = entry.num_col;
        status.submitted       = entry.command_submissions;
        status.cur_completed   = entry.command_completions;
        status.errors          = entry.errors;
        status.pasid           = entry.pasid;
        status.txn_op_index    = entry.txn_op_idx;
        status.program_counter = entry.ctx_pc;
        status.fatal_type      = entry.fatal_error_type;
        status.exception_type  = entry.fatal_error_exception_type;
        status.exception_pc    = entry.fatal_error_exception_pc;
        status.app_module      = entry.fatal_error_app_module;
        contexts.push_back(status);
    }
    return true;
}

bool xdna_device::query_last_error(xdna_async_error & async_error, std::string & error) {
    async_error = xdna_async_error();
    amdxdna_async_error last;
    std::memset(&last, 0, sizeof(last));
    amdxdna_drm_get_array args;
    std::memset(&args, 0, sizeof(args));
    args.param        = DRM_AMDXDNA_HW_LAST_ASYNC_ERR;
    args.element_size = sizeof(last);
    args.num_element  = 1;
    args.buffer       = (uint64_t) (uintptr_t) &last;
    if (!do_ioctl(DRM_IOCTL_AMDXDNA_GET_ARRAY, &args, "last asynchronous error", error)) {
        return false;
    }
    async_error.code       = last.err_code;
    async_error.time_us    = last.ts_us;
    async_error.extra_code = last.ex_err_code;
    return true;
}

bool xdna_device::create_buffer(xdna_buffer_type type, uint64_t in_size, xdna_buffer & buffer, std::string & error) {
    buffer                  = xdna_buffer();
    const long     sys_page = ::sysconf(_SC_PAGESIZE);
    const uint64_t page     = sys_page > 0 ? uint64_t(sys_page) : 4096u;
    if (in_size == 0) {
        error = "a buffer cannot be empty";
        return false;
    }
    if (in_size > UINT64_MAX - page - XDNA_HEAP_UNIT) {
        error = "the requested buffer size overflows";
        return false;
    }
    const uint64_t size = (in_size + page - 1) / page * page;
    if (type == XDNA_BUFFER_TYPE_DEV_HEAP && size % XDNA_HEAP_UNIT != 0) {
        error = "the size of the heap has to be a multiple of 64 MiB";
        return false;
    }

    amdxdna_drm_create_bo create;
    std::memset(&create, 0, sizeof(create));
    create.size = size;
    create.type = (uint32_t) type;
    if (!do_ioctl(DRM_IOCTL_AMDXDNA_CREATE_BO, &create, "create buffer", error)) {
        return false;
    }
    buffer.handle = create.handle;
    buffer.type   = type;
    buffer.size   = size;

    amdxdna_drm_get_bo_info info;
    std::memset(&info, 0, sizeof(info));
    info.handle = buffer.handle;
    if (!do_ioctl(DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info, "buffer info", error)) {
        destroy_buffer(buffer);
        return false;
    }

    if (type == XDNA_BUFFER_TYPE_DEV) {
        // a piece of the heap: it is already mapped, inside the mapping of the heap
        if (info.vaddr == 0) {
            error = "the heap is not mapped: create it before the device buffers";
            destroy_buffer(buffer);
            return false;
        }
        buffer.map      = (void *) (uintptr_t) info.vaddr;
        buffer.dev_addr = info.xdna_addr;
        return true;
    }

    void * target = nullptr;
    int    flags  = MAP_SHARED;
    if (type == XDNA_BUFFER_TYPE_DEV_HEAP) {
        // reserve address space and take the multiple of 64 MiB inside it
        const uint64_t reserve = size + XDNA_HEAP_UNIT;
        void *         base = ::mmap(nullptr, reserve, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        if (base == MAP_FAILED) {
            error = xdna_device_errno("cannot reserve address space for the heap");
            destroy_buffer(buffer);
            return false;
        }
        buffer.unmap_base = base;
        buffer.unmap_size = reserve;
        target            = (void *) (((uintptr_t) base + XDNA_HEAP_UNIT - 1) & ~((uintptr_t) XDNA_HEAP_UNIT - 1));
        flags |= MAP_FIXED;
    }
    void * map = ::mmap(target, size, PROT_READ | PROT_WRITE, flags, fd, (off_t) info.map_offset);
    if (map == MAP_FAILED) {
        error = xdna_device_errno("cannot map the buffer");
        destroy_buffer(buffer);
        return false;
    }
    buffer.map = map;
    if (buffer.unmap_base == nullptr) {
        buffer.unmap_base = map;
        buffer.unmap_size = size;
    }

    // the driver sets the address the NPU uses when the buffer is first mapped
    std::memset(&info, 0, sizeof(info));
    info.handle = buffer.handle;
    if (!do_ioctl(DRM_IOCTL_AMDXDNA_GET_BO_INFO, &info, "buffer info", error)) {
        destroy_buffer(buffer);
        return false;
    }
    buffer.dev_addr = info.xdna_addr;
    return true;
}

bool xdna_device::sync_buffer(const xdna_buffer & buffer, uint64_t offset, uint64_t size, std::string & error) {
    amdxdna_drm_sync_bo sync;
    std::memset(&sync, 0, sizeof(sync));
    sync.handle    = buffer.handle;
    sync.direction = SYNC_DIRECT_TO_DEVICE;
    sync.offset    = offset;
    sync.size      = size;
    return do_ioctl(DRM_IOCTL_AMDXDNA_SYNC_BO, &sync, "sync buffer", error);
}

void xdna_device::destroy_buffer(xdna_buffer & buffer) {
    if (buffer.unmap_base != nullptr) {
        ::munmap(buffer.unmap_base, buffer.unmap_size);
    }
    if (buffer.handle != 0 && fd >= 0) {
        drm_gem_close do_close;
        std::memset(&do_close, 0, sizeof(do_close));
        do_close.handle = buffer.handle;
        xdna_device_ioctl(fd, DRM_IOCTL_GEM_CLOSE, &do_close);
    }
    buffer = xdna_buffer();
}

bool xdna_device::create_context(uint32_t tiles, uint32_t ops_per_cycle, xdna_context & context, std::string & error) {
    context = xdna_context();
    // all zeros: no hints. The driver gives the highest clock level to a context without them
    amdxdna_qos_info qos;
    std::memset(&qos, 0, sizeof(qos));
    amdxdna_drm_create_hwctx create;
    std::memset(&create, 0, sizeof(create));
    create.qos_p     = (uint64_t) (uintptr_t) &qos;
    create.max_opc   = ops_per_cycle;
    create.num_tiles = tiles;
    if (!do_ioctl(DRM_IOCTL_AMDXDNA_CREATE_HWCTX, &create, "create context", error)) {
        return false;
    }
    context.handle      = create.handle;
    context.sync_handle = create.syncobj_handle;
    return true;
}

bool xdna_device::configure_context(const xdna_context & context,
                                    const xdna_buffer &  overlay,
                                    uint8_t              function,
                                    std::string &        error) {
    if (overlay.type != XDNA_BUFFER_TYPE_DEV) {
        error = "the overlay has to be in a device buffer";
        return false;
    }
    xdna_config_one_cu param;
    std::memset(&param, 0, sizeof(param));
    param.num_cus    = 1;
    param.cu.cu_bo   = overlay.handle;
    param.cu.cu_func = function;

    amdxdna_drm_config_hwctx config;
    std::memset(&config, 0, sizeof(config));
    config.handle         = context.handle;
    config.param_type     = DRM_AMDXDNA_HWCTX_CONFIG_CU;
    config.param_val      = (uint64_t) (uintptr_t) &param;
    config.param_val_size = sizeof(param);
    return do_ioctl(DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &config, "configure context", error);
}

bool xdna_device::configure_context_units(const xdna_context &                     context,
                                          const std::vector<const xdna_buffer *> & overlays,
                                          uint8_t                                  function,
                                          std::string &                            error) {
    // the driver takes at most MAX_NUM_CUS (32, aie2_msg_priv.h) compute units
    if (overlays.empty() || overlays.size() > 32) {
        error = "a context takes from 1 to 32 compute units";
        return false;
    }
    for (const xdna_buffer * overlay : overlays) {
        if (overlay == nullptr || overlay->type != XDNA_BUFFER_TYPE_DEV) {
            error = "every overlay has to be in a device buffer";
            return false;
        }
    }
    // struct amdxdna_hwctx_param_config_cu and then one struct amdxdna_cu_config per compute unit
    std::vector<uint8_t> param(sizeof(amdxdna_hwctx_param_config_cu) + overlays.size() * sizeof(amdxdna_cu_config), 0);
    amdxdna_hwctx_param_config_cu header;
    std::memset(&header, 0, sizeof(header));
    header.num_cus = (uint16_t) overlays.size();
    std::memcpy(param.data(), &header, sizeof(header));
    for (size_t i = 0; i < overlays.size(); i++) {
        amdxdna_cu_config unit;
        std::memset(&unit, 0, sizeof(unit));
        unit.cu_bo   = overlays[i]->handle;
        unit.cu_func = function;
        std::memcpy(param.data() + sizeof(header) + i * sizeof(unit), &unit, sizeof(unit));
    }

    amdxdna_drm_config_hwctx config;
    std::memset(&config, 0, sizeof(config));
    config.handle         = context.handle;
    config.param_type     = DRM_AMDXDNA_HWCTX_CONFIG_CU;
    config.param_val      = (uint64_t) (uintptr_t) param.data();
    config.param_val_size = (uint32_t) param.size();
    return do_ioctl(DRM_IOCTL_AMDXDNA_CONFIG_HWCTX, &config, "configure context", error);
}

void xdna_device::destroy_context(xdna_context & context) {
    if (fd >= 0 && context.handle != 0) {
        amdxdna_drm_destroy_hwctx destroy;
        std::memset(&destroy, 0, sizeof(destroy));
        destroy.handle = context.handle;
        xdna_device_ioctl(fd, DRM_IOCTL_AMDXDNA_DESTROY_HWCTX, &destroy);
    }
    // the driver leaves the synchronisation object of the context to the process
    if (fd >= 0 && context.sync_handle != 0) {
        drm_syncobj_destroy destroy;
        std::memset(&destroy, 0, sizeof(destroy));
        destroy.handle = context.sync_handle;
        xdna_device_ioctl(fd, DRM_IOCTL_SYNCOBJ_DESTROY, &destroy);
    }
    context = xdna_context();
}

bool xdna_device::submit(const xdna_context &          context,
                         const xdna_buffer &           command,
                         const std::vector<uint32_t> & arg_handles,
                         uint64_t &                    seq,
                         std::string &                 error) {
    seq = 0;
    amdxdna_drm_exec_cmd exec;
    std::memset(&exec, 0, sizeof(exec));
    exec.hwctx       = context.handle;
    exec.type        = AMDXDNA_CMD_SUBMIT_EXEC_BUF;
    exec.cmd_handles = command.handle;
    exec.args        = (uint64_t) (uintptr_t) arg_handles.data();
    exec.cmd_count   = 1;
    exec.arg_count   = (uint32_t) arg_handles.size();
    if (!do_ioctl(DRM_IOCTL_AMDXDNA_EXEC_CMD, &exec, "submit command", error)) {
        return false;
    }
    seq = exec.seq;
    return true;
}

xdna_wait_result xdna_device::wait(const xdna_context & context,
                                   uint64_t             seq,
                                   uint32_t             timeout_ms,
                                   std::string &        error) {
    // The driver signals the end of the command number N of a context at the point N of the timeline of the
    // synchronisation object of the context, and that is where to wait: its own ioctl, DRM_IOCTL_AMDXDNA_WAIT_CMD, is
    // not implemented for this generation of NPU (measured: EOPNOTSUPP).
    // The point 0 of a timeline means its last point, so waiting for the command number 0 waits for every command
    // submitted until then.
    if (fd < 0 || context.sync_handle == 0) {
        error = "wait for command: there is no context";
        return XDNA_WAIT_RESULT_FAILED;
    }
    // the limit is an absolute time of the monotonic clock
    int64_t deadline = INT64_MAX;
    if (timeout_ms != 0) {
        timespec now;
        ::clock_gettime(CLOCK_MONOTONIC, &now);
        deadline = (int64_t) now.tv_sec * 1000000000ll + (int64_t) now.tv_nsec + (int64_t) timeout_ms * 1000000ll;
    }
    uint32_t                  handle = context.sync_handle;
    uint64_t                  point  = seq;
    drm_syncobj_timeline_wait cur_wait;
    std::memset(&cur_wait, 0, sizeof(cur_wait));
    cur_wait.handles       = (uint64_t) (uintptr_t) &handle;
    cur_wait.points        = (uint64_t) (uintptr_t) &point;
    cur_wait.count_handles = 1;
    int           ret;
    // Poll without sleeping for the first 2 ms to avoid scheduler wakeup latency on sub-millisecond NPU commands.
    const int64_t spin_ns = 2000000;
    timespec      start;
    ::clock_gettime(CLOCK_MONOTONIC, &start);
    for (;;) {
        cur_wait.timeout_nsec = 0;
        ret                   = xdna_device_ioctl(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &cur_wait);
        if (ret == 0) {
            return XDNA_WAIT_RESULT_DONE;
        }
        if (errno != ETIME && errno != EINTR && errno != EAGAIN) {
            break;
        }
        timespec now;
        ::clock_gettime(CLOCK_MONOTONIC, &now);
        const int64_t spent = ((int64_t) now.tv_sec - start.tv_sec) * 1000000000ll + (now.tv_nsec - start.tv_nsec);
        if (spent >= spin_ns) {
            break;
        }
    }
    // then it sleeps until the end, or until the limit
    cur_wait.timeout_nsec = deadline;
    do {
        ret = xdna_device_ioctl(fd, DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT, &cur_wait);
    } while (ret == -1 && (errno == EINTR || errno == EAGAIN));
    if (ret == 0) {
        return XDNA_WAIT_RESULT_DONE;
    }
    if (errno == ETIME) {
        error = "wait for command: it did not end in " + std::to_string(timeout_ms) + " ms";
        return XDNA_WAIT_RESULT_TIMEOUT;
    }
    error = xdna_device_errno("wait for command");
    return XDNA_WAIT_RESULT_FAILED;
}
