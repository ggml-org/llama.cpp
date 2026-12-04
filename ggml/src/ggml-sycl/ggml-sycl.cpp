#include <map>
#include <mutex>
#include <set>
//
// MIT license
// Copyright (C) 2024 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#include <algorithm>
#include <unordered_set>
#include <array>
#include <assert.h>
#include <atomic>
#include <thread>
#include <cctype>
#include <cinttypes>
#include <deque>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <float.h>
#include <limits>
#include <optional>
#include <stdint.h>
#include <stdio.h>
#include <vector>
#include <cmath>
#include <cstring>
#include <thread>
#include <chrono>
#include <iostream>
#include <fstream>
#include <stdio.h>
#include <stdlib.h>
#include <regex>

#include <sycl/sycl.hpp>
#include <sycl/backend.hpp>
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <variant>
#include <level_zero/zes_api.h>
#endif
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
#    include <sycl/ext/oneapi/experimental/async_alloc/async_alloc.hpp>
#endif
#if SYCL_EXT_ONEAPI_VIRTUAL_MEM
#    include <sycl/ext/oneapi/virtual_mem/physical_mem.hpp>
#    include <sycl/ext/oneapi/virtual_mem/virtual_mem.hpp>
#    define GGML_SYCL_SUPPORT_VMM
#endif
// beginning in oneDNN 3.12.3, "Enabled matmul and inner product primitives compatibility with SYCL Graph native recording mode on Intel GPUs."
#if GGML_SYCL_DNNL
#    include "dnnl_version.h"
#    if (DNNL_VERSION_MAJOR > 3 || (DNNL_VERSION_MAJOR == 3 && (DNNL_VERSION_MINOR > 12 || (DNNL_VERSION_MINOR == 12 && DNNL_VERSION_PATCH >= 3))))
#        define GGML_SYCL_GRAPH_DNNL_SUPPORTED
#    endif
#endif
#include <sycl/half_type.hpp>

#include "ggml.h"
#include "ggml-sycl.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-sycl/add-id.hpp"
#include "ggml-sycl/backend.hpp"
#include "ggml-sycl/common.hpp"
#include "ggml-sycl/element_wise.hpp"
#include "ggml-sycl/fwht.hpp"
#include "ggml-sycl/fused-gemm.hpp"
#include "ggml-sycl/gemm.hpp"
#include "ggml-sycl/getrows.hpp"
#include "ggml-sycl/mem.hpp"
#include "ggml-sycl/norm.hpp"
#include "ggml-sycl/presets.hpp"
#include "ggml-sycl/quantize.hpp"
#include "ggml-sycl/repeat_back.hpp"
#include "ggml-sycl/set_rows.hpp"
#include "ggml-sycl/set.hpp"
#include "ggml-sycl/dsv4-hc.hpp"
#include "ggml-sycl/lightning-indexer.hpp"
#include "ggml-sycl/conv2d.hpp"
#include "ggml-sycl/conv2d-dw.hpp"
#include "ggml-sycl/conv2d-transpose.hpp"
#include "ggml-sycl/ssm_conv.hpp"
#include "ggml-sycl/sycl_hw.hpp"
#include "ggml-sycl/ssm_scan.hpp"
#include "ggml-sycl/fill.hpp"
#include "ggml-sycl/cumsum.hpp"
#include "ggml-sycl/diag.hpp"
#include "ggml-sycl/opt-step.hpp"
#include "ggml-sycl/solve_tri.hpp"
#include "ggml-sycl/gated_delta_net.hpp"
#include "ggml-sycl/pool.hpp"
#include "ggml-sycl/cross_entropy_loss.hpp"
#include "ggml-sycl/head-scan.hpp"

#define MEM_SIZE_2M	0x00200000
#define MEM_SIZE_1G	0x40000000

static bool g_sycl_loaded = false;
int g_ggml_sycl_debug = 0;
int g_ggml_sycl_dev_debug = 0;
int g_ggml_sycl_fa_tile_debug = 0;
int g_ggml_sycl_enable_optimize = 1;
int g_ggml_sycl_enable_graph = 0;
std::atomic<uint64_t> g_ggml_sycl_graph_epoch{0};
// arc/boundary (GGML_META_EPOCH_HOLD, set by the tensor-split backend through "ggml_backend_graph_epoch_hold"): while
// held, the segments of one prompt graph share one epoch, so the per-graph caches keyed by it survive the segments
static std::atomic<int> g_ggml_sycl_graph_epoch_hold{0};
static void ggml_backend_sycl_graph_epoch_hold(int hold) {
    g_ggml_sycl_graph_epoch_hold.store(hold, std::memory_order_release);
}
int g_ggml_sycl_enable_dnn = 1;
int g_ggml_sycl_fa_onednn = 1;
int g_ggml_sycl_dnn_deterministic = 0;
int g_ggml_sycl_fa_onednn_max_kv = 0;
int g_ggml_sycl_enable_mkl_fa = 1;
int g_ggml_sycl_fa_dpas = 1;
int g_ggml_sycl_fa_check = 0;
int g_ggml_sycl_fa_q10_dispatch = 0;
int g_ggml_sycl_memtrace = 0;
int g_ggml_sycl_memtrace_step = 64;
int g_ggml_sycl_enable_vmm = 1;
int g_ggml_sycl_enable_fusion = 1;
int g_ggml_sycl_fuse_conv_window = 0;  // upstream default 1; 0 here until it is compared with the release
int g_ggml_sycl_enable_esimd = 1;
int g_ggml_sycl_mmid_esimd = 0;  // upstream default 1; 0 here: mode 1 is not bit-identical to the joint_matrix kernel
int g_ggml_sycl_gdn_upstream = 0;
int g_ggml_sycl_rms_norm_f4 = 0;
int g_ggml_sycl_fuse_add_rms_mul = 0;
int g_ggml_sycl_fa_tile_gqa_partial = 0;
int g_ggml_sycl_fa_vec_d256 = 0;
int g_ggml_sycl_q6_k_deq_f32 = 0;
int g_ggml_sycl_dnnl_bcast_upstream = 0;
int g_ggml_sycl_mmvq_wide = 1;
int g_ggml_sycl_enable_xmx_esimd = 1;
int g_ggml_sycl_xmx_max_cols = GGML_SYCL_XMX_MAX_COLS_DEFAULT;
int g_ggml_sycl_xmx_glu_max_cols = GGML_SYCL_XMX_GLU_MAX_COLS;
int g_ggml_sycl_prioritize_dmmv = 0;
int g_ggml_sycl_xmx_gather_types = GGML_SYCL_XMX_GATHER_TYPES_DEFAULT;
int g_ggml_sycl_xmx_gather_shapes = GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT;
int g_ggml_sycl_mmid_sched = GGML_SYCL_MMID_SCHED_DEVICE;
int g_ggml_sycl_dynamic_precision = GGML_SYCL_DYNAMIC_PRECISION_DEFAULT;
int g_ggml_sycl_dynamic_required_precision = GGML_SYCL_DYNAMIC_PRECISION_F32;
static const char * ggml_sycl_dynamic_precision_names[] = { "F16", "BF16", "TF32", "F32" };

// value of a GGML_SYCL_DYNAMIC_PRECISION-style variable; def if unset or invalid
static int ggml_sycl_get_env_precision(const char * name, int def) {
    const char * env = getenv(name);
    if (!env) {
        return def;
    }
    std::string mode(env);
    for (char & c : mode) {
        c = (char) std::toupper((unsigned char) c);
    }
    for (int i = GGML_SYCL_DYNAMIC_PRECISION_F16; i <= GGML_SYCL_DYNAMIC_PRECISION_F32; i++) {
        if (mode == ggml_sycl_dynamic_precision_names[i]) {
            return i;
        }
    }
    GGML_LOG_WARN("%s: unknown %s=%s, using %s\n", __func__, name, env, ggml_sycl_dynamic_precision_names[def]);
    return def;
}
int g_ggml_sycl_use_async_mem_op = 0;
int g_ggml_sycl_use_async_mem_op_requested = 1;
int g_ggml_sycl_use_level_zero_api = 0;
int g_ggml_sycl_enable_flash_attention = 1;
int g_ggml_sycl_dev2dev_memcpy = DEV2DEV_MEMCPY_SYCL;
int g_ggml_sycl_usm_system = 0;
int g_ggml_sycl_bmg_vram_check = 1;
int g_ggml_sycl_enable_host_pinned_mem = 1;
int g_ggml_sycl_host_pinned_mem_2g = 0;
int g_ggml_sycl_upload_staging_slots = 4;
int g_ggml_sycl_get_mem_api = MEMORY_API_TYPE_LEVEL_ZERO;
int g_ggml_sycl_enable_sparse_fa = 0;
int g_ggml_sycl_debug_sparse_fa = 0;
int g_ggml_sycl_sparse_fa_margin = 256;
int g_ggml_sycl_graph_eviction_timeout = 10;

#if GGML_SYCL_DNNL
// ask oneDNN which matmul it picks for a small f16 problem
static bool ggml_sycl_dnnl_detect_optimized_gemm(int device) {
    using dt = dnnl::memory::data_type;

    try {
        const dnnl::memory::dims dims    = { 1, 64, 64 };
        const dnnl::memory::dims strides = { 64 * 64, 64, 1 };

        dnnl::primitive_attr attr;
        attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);

        const auto & q   = dpct::dev_mgr::instance().get_device(device).default_queue();
        const auto   eng = dnnl::sycl_interop::make_engine(q.get_device(), q.get_context());
        const auto   pd  = dnnl::matmul::primitive_desc(eng,
                                                        dnnl::memory::desc(dims, dt::f16, strides),
                                                        dnnl::memory::desc(dims, dt::f16, strides),
                                                        dnnl::memory::desc(dims, dt::f32, strides), attr);

        const std::string impl = pd.impl_info_str();
        if (impl.find("ref") == std::string::npos) {
            return true;
        }

        GGML_LOG_WARN("%s: oneDNN has no optimized matmul for device %d (picks %s), using SYCL kernels\n",
                      __func__, device, impl.c_str());
    } catch (const std::exception & e) {
        GGML_LOG_WARN("%s: oneDNN matmul probe failed on device %d (%s), using SYCL kernels\n",
                      __func__, device, e.what());
    }

    return false;
}
#endif

static ggml_sycl_device_info ggml_sycl_init() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_sycl_init\n");
    ggml_sycl_device_info info = {};

    // Do not hard crash when there exists no SYCL devices.
    // We want to allow the user to use non-SYCL tools when SYCL is compiled (such as llama-quantize)
    try {
        info.device_count = dpct::dev_mgr::instance().device_count();
    } catch (sycl::exception const &exc) {
        GGML_LOG_INFO("%s: no SYCL device available: %s\n", __func__, exc.what());
        info.device_count = 0;
    }
    if (info.device_count == 0) {
        GGML_LOG_ERROR("%s: failed to initialize: %s\n", GGML_SYCL_NAME, __func__);
        return info;
    }

    GGML_ASSERT(info.device_count <= GGML_SYCL_MAX_DEVICES);

    int64_t total_vram = 0;
/* This is a bit misleading;  reserved for later */
// #if defined(GGML_SYCL_SUPPORT_XMX) && !defined(GGML_SYCL_FORCE_MMQ)
//     GGML_LOG_INFO("%s: GGML_SYCL_SUPPORT_XMX: yes\n", __func__);
// #else
//     GGML_LOG_INFO("%s: GGML_SYCL_SUPPORT_XMX: no\n", __func__);
// #endif
    for (int i = 0; i < info.device_count; ++i) {
        dpct::device_info prop;
        auto & device = dpct::dev_mgr::instance().get_device(i);

        SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
            prop, device)));

#if !defined(GGML_SYCL_SUPPORT_VMM)
        info.devices[i].vmm = 0;
#else
        info.devices[i].vmm = device.has(sycl::aspect::ext_oneapi_virtual_mem);
        if (info.devices[i].vmm) {
            // NB: SYCL's get_mem_granularity always returns the _minimum_ granularity,
            // but the L0 API requires a larger page size for allocs above 2 MiB and
            // rejects non-multiples with UR_RESULT_ERROR_INVALID_VALUE [sic].
            // Here we clamp it to 2 MiB for simplicity, but other devices may require
            // calling zeVirtualMemQueryPageSize or yet unexposed public API.
            const size_t physical_page = 2ull << 20; // 2 MiB
            info.devices[i].vmm_granularity = std::max<size_t>(
                sycl::ext::oneapi::experimental::get_mem_granularity(
                    device, sycl::context(device)),
                physical_page);
        }
#endif

        info.default_tensor_split[i] = total_vram;
        total_vram += prop.get_global_mem_size();

        info.devices[i].cc =
            100 * prop.get_major_version() + 10 * prop.get_minor_version();
        info.devices[i].nsm = prop.get_max_compute_units() / 16; //16: Number of Xe Cores
        info.devices[i].opt_feature.reorder = device.ext_oneapi_architecture_is(syclex::arch_category::intel_gpu);
#if GGML_SYCL_DNNL
        info.devices[i].opt_feature.onednn_optimized_gemm = ggml_sycl_dnnl_detect_optimized_gemm(i);
#endif
        info.devices[i].smpbo = prop.get_local_mem_size();
        info.devices[i].warp_size = WARP_SIZE;
        info.devices[i].usm_system_support = device.has(sycl::aspect::usm_system_allocations);

#ifdef GGML_SYCL_GRAPH
        info.devices[i].graph_support        = device.has(sycl::aspect::ext_oneapi_limited_graph);
        info.devices[i].graph_update_support = device.has(sycl::aspect::ext_oneapi_graph);
#endif

        info.max_work_group_sizes[i] = prop.get_max_work_group_size();
        info.devices[i].max_wg_per_cu = info.max_work_group_sizes[i] / prop.get_max_compute_units();
        info.devices[i].hw_info = get_device_hw_info(&device);

        // Only check GPU devices; CPU devices use OpenCL and would otherwise
        // disable Level Zero for the GPUs on systems without ONEAPI_DEVICE_SELECTOR set.
        if (device.is_gpu() && device.default_queue().get_backend() != sycl::backend::ext_oneapi_level_zero) {
            GGML_LOG_WARN("SYCL GPU device %d does not use Level Zero backend, disabling Level Zero memory API\n", i);
            info.ext_oneapi_level_zero = false;
        }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        if (info.ext_oneapi_level_zero && device.is_gpu() && device.default_queue().get_backend() == sycl::backend::ext_oneapi_level_zero) {
            ze_device_handle_t ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(device.default_queue().get_device());
            ze_device_properties_t props = {};
            props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
            ze_result_t r = zeDeviceGetProperties(ze_dev, &props);
            if (r == ZE_RESULT_SUCCESS) {
                info.devices[i].l0_device_type_valid = true;
                info.devices[i].l0_discrete_gpu = !(props.flags & ZE_DEVICE_PROPERTY_FLAG_INTEGRATED);
            }
        }
#endif
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    //update g_ggml_sycl_use_level_zero_api according to the device support
    g_ggml_sycl_use_level_zero_api =
        info.ext_oneapi_level_zero && g_ggml_sycl_use_level_zero_api;
#endif

    return info;
}

ggml_sycl_device_info & ggml_sycl_info() {
    static ggml_sycl_device_info info = ggml_sycl_init();
    return info;
}

static void print_device_detail(int id, sycl::device &device, std::string device_type) {

    dpct::device_info prop;
    SYCL_CHECK(CHECK_TRY_ERROR(
        dpct::get_device_info(prop, device)));

    std::string version;
    version += std::to_string(prop.get_major_version());
    version += ".";
    version += std::to_string(prop.get_minor_version());

    device_type = std::regex_replace(device_type, std::regex("ext_oneapi_"), "");
    std::string name = std::string(prop.get_name());
    name = std::regex_replace(name, std::regex("\\(R\\)"), "");
    name = std::regex_replace(name, std::regex("\\(TM\\)"), "");

    auto global_mem_size = prop.get_global_mem_size()/1000000;
    GGML_LOG_INFO("|%2d|%19s|%39s|%7s|%7d|%8d|%5d|%6luM|%21s|\n", id, device_type.c_str(),
            name.c_str(), version.c_str(), prop.get_max_compute_units(),
            prop.get_max_work_group_size(), prop.get_max_sub_group_size(),
            global_mem_size, device.get_info<sycl::info::device::driver_version>().c_str());
}

static void print_device_opt_feature(int device_count) {
    GGML_LOG_INFO("SYCL Optimization Feature:\n");
    GGML_LOG_INFO(
        "|ID|        Device Type|Reorder|\n");
    GGML_LOG_INFO(
        "|--|-------------------|-------|\n");
    std::map<std::string, size_t> DeviceNums;
    for (int id = 0; id < device_count; ++id) {
      sycl::device device = dpct::dev_mgr::instance().get_device(id);
      std::string backend_type = get_device_backend_and_type(device);
      int type_id = DeviceNums[backend_type]++;
      std::stringstream device_type;
      device_type << "[" << backend_type << ":" << std::to_string(type_id)
                  << "]";
      std::string device_type_s = device_type.str();
      device_type_s = std::regex_replace(device_type_s, std::regex("ext_oneapi_"), "");
      GGML_LOG_INFO("|%2d|%19s|%7s|\n", id, device_type_s.c_str(),
        ggml_sycl_info().devices[id].opt_feature.reorder ? "Y": "N");
    }

}
void ggml_backend_sycl_print_sycl_devices() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_print_sycl_devices\n");
    int device_count = dpct::dev_mgr::instance().device_count();
    std::map<std::string, size_t> DeviceNums;
    GGML_LOG_INFO("Found %d SYCL devices:\n", device_count);

    GGML_LOG_INFO(
        "|  |                   |                                       |      "
        " |Max    |        |Max  |Global |                     |\n");
    GGML_LOG_INFO(
        "|  |                   |                                       |      "
        " |compute|Max work|sub  |mem    |                     |\n");
    GGML_LOG_INFO(
        "|ID|        Device Type|                                   "
        "Name|Version|units  |group   |group|size   |       Driver version|\n");
    GGML_LOG_INFO(
        "|--|-------------------|---------------------------------------|------"
        "-|-------|--------|-----|-------|---------------------|\n");

    for (int id = 0; id < device_count; ++id) {
      sycl::device device = dpct::dev_mgr::instance().get_device(id);
      std::string backend_type = get_device_backend_and_type(device);
      int type_id = DeviceNums[backend_type]++;
      std::stringstream device_type;
      device_type << "[" << backend_type << ":" << std::to_string(type_id)
                  << "]";
      print_device_detail(id, device, device_type.str());
    }

    print_device_opt_feature(device_count);
}

static const char* dev2dev_int2str(int dev2dev) {
    if (dev2dev == DEV2DEV_MEMCPY_SYCL) {
        return "SYCL API";
    } else if (dev2dev == DEV2DEV_MEMCPY_L0) {
        return "Level Zero API";
    } else if (dev2dev == DEV2DEV_MEMCPY_FORWARD) {
        return "Host Forward";
    } else {
        return "Unknown";
    }
}

/*
* There are several entry APIs to be called as first function in SYCL backend in different cases.
* It's the first internal function to be called by them in SYCL backend.
* This function is used to do initialize work for the SYCL backend and set the global variables.
*/
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static ze_result_t init_zes() {
    ze_result_t res = zesInit(0);
    if (res != ZE_RESULT_SUCCESS) {
        GGML_SYCL_DEBUG("Warning: [%s] zesInit failed with code %d. Sysman free-memory query be unavailable.\n",
                            __func__, (int) res);
    }
    return res;
}

static ze_result_t get_zes_init_res() {
    static ze_result_t zes_init_res = init_zes();
    GGML_SYCL_DEBUG("[SYCL] call %s: zesInit result: %d\n", __func__, (int) zes_init_res);
    return zes_init_res;
}
#endif

static void initialize_sycl_begining() {
#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    //must be called in initialization stage, before any other Level Zero API calls
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    get_zes_init_res();
#endif
}

static void ggml_check_sycl() try {
    GGML_SYCL_DEBUG("[SYCL] ggml_check_sycl()\n");
    static bool initialized = false;

    if (!initialized) {
        initialize_sycl_begining();

        g_ggml_sycl_debug = ggml_sycl_get_env("GGML_SYCL_DEBUG", 0);
        g_ggml_sycl_dev_debug = ggml_sycl_get_env("GGML_SYCL_DEV_DEBUG", 0);
        g_ggml_sycl_fa_tile_debug = ggml_sycl_get_env("GGML_SYCL_FA_TILE_DEBUG", 0);
        g_ggml_sycl_enable_optimize = ggml_sycl_get_env("GGML_SYCL_ENABLE_OPT", 1);
        g_ggml_sycl_enable_graph = ggml_sycl_get_env("GGML_SYCL_ENABLE_GRAPH", 0);
        g_ggml_sycl_enable_dnn = ggml_sycl_get_env("GGML_SYCL_ENABLE_DNN", 1);
        g_ggml_sycl_fa_onednn = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN", 1);
        g_ggml_sycl_dnn_deterministic = ggml_sycl_get_env("GGML_SYCL_DNN_DETERMINISTIC", 0);
        g_ggml_sycl_fa_onednn_max_kv = ggml_sycl_get_env("GGML_SYCL_FA_ONEDNN_MAX_KV", 0);
        g_ggml_sycl_enable_mkl_fa = ggml_sycl_get_env("GGML_SYCL_ENABLE_MKL_FA", 1);
        g_ggml_sycl_fa_dpas = ggml_sycl_get_env("GGML_SYCL_FA_DPAS", 1);
        g_ggml_sycl_fa_check = ggml_sycl_get_env("GGML_SYCL_FA_CHECK", 0);
        g_ggml_sycl_fa_q10_dispatch = ggml_sycl_get_env("GGML_SYCL_FA_Q10_DISPATCH", 0);
        g_ggml_sycl_memtrace =ggml_sycl_get_env("GGML_SYCL_MEMTRACE", 0);
        g_ggml_sycl_memtrace_step = ggml_sycl_get_env("GGML_SYCL_MEMTRACE_STEP", 64);
        g_ggml_sycl_enable_vmm = ggml_sycl_get_env("GGML_SYCL_ENABLE_VMM", 1);
        g_ggml_sycl_enable_fusion = ggml_sycl_get_env("GGML_SYCL_ENABLE_FUSION", 1);
        g_ggml_sycl_fuse_conv_window = ggml_sycl_get_env("GGML_SYCL_FUSE_CONV_WINDOW", 0);
        g_ggml_sycl_enable_esimd = ggml_sycl_get_env("GGML_SYCL_ENABLE_ESIMD", 1);
        g_ggml_sycl_mmid_esimd = ggml_sycl_get_env("GGML_SYCL_MMID_ESIMD", 0);
        // upstream merge 2026-12-03: upstream paths that are not bit-identical to the release (1a229b679) are opt-in
        g_ggml_sycl_gdn_upstream = ggml_sycl_get_env("GGML_SYCL_GDN_UPSTREAM", 0);
        g_ggml_sycl_rms_norm_f4 = ggml_sycl_get_env("GGML_SYCL_RMS_NORM_F4", 0);
        g_ggml_sycl_fuse_add_rms_mul = ggml_sycl_get_env("GGML_SYCL_FUSE_ADD_RMS_MUL", 0);
        g_ggml_sycl_fa_tile_gqa_partial = ggml_sycl_get_env("GGML_SYCL_FA_TILE_GQA_PARTIAL", 0);
        g_ggml_sycl_fa_vec_d256 = ggml_sycl_get_env("GGML_SYCL_FA_VEC_D256", 0);
        g_ggml_sycl_q6_k_deq_f32 = ggml_sycl_get_env("GGML_SYCL_Q6_K_DEQ_F32", 0);
        g_ggml_sycl_dnnl_bcast_upstream = ggml_sycl_get_env("GGML_SYCL_DNNL_BCAST_UPSTREAM", 0);
        g_ggml_sycl_mmvq_wide = ggml_sycl_get_env("GGML_SYCL_MMVQ_WIDE", 1);
        g_ggml_sycl_enable_xmx_esimd = ggml_sycl_get_env("GGML_SYCL_ENABLE_XMX_ESIMD", 1);
        g_ggml_sycl_xmx_max_cols = std::max(0, ggml_sycl_get_env("GGML_SYCL_XMX_MAX_COLS", GGML_SYCL_XMX_MAX_COLS_DEFAULT));
        g_ggml_sycl_xmx_glu_max_cols =
            std::clamp(ggml_sycl_get_env("GGML_SYCL_XMX_GLU_MAX_COLS", GGML_SYCL_XMX_GLU_MAX_COLS), 0, GGML_SYCL_XMX_GLU_MAX_COLS);
        g_ggml_sycl_prioritize_dmmv = ggml_sycl_get_env("GGML_SYCL_PRIORITIZE_DMMV", 0);
        g_ggml_sycl_graph_eviction_timeout = ggml_sycl_get_env("GGML_SYCL_GRAPH_EVICTION_TIMEOUT", 10);
        g_ggml_sycl_xmx_gather_types = ggml_sycl_get_env("GGML_SYCL_XMX_GATHER_TYPES", GGML_SYCL_XMX_GATHER_TYPES_DEFAULT);
        g_ggml_sycl_mmid_sched = ggml_sycl_get_env("GGML_SYCL_MMID_SCHED", GGML_SYCL_MMID_SCHED_DEVICE) & 3;
        g_ggml_sycl_xmx_gather_shapes = ggml_sycl_get_env("GGML_SYCL_XMX_GATHER_SHAPES", GGML_SYCL_XMX_GATHER_SHAPES_DEFAULT);
        g_ggml_sycl_dynamic_precision =
            ggml_sycl_get_env_precision("GGML_SYCL_DYNAMIC_PRECISION", GGML_SYCL_DYNAMIC_PRECISION_DEFAULT);
        g_ggml_sycl_dynamic_required_precision =
            ggml_sycl_get_env_precision("GGML_SYCL_DYNAMIC_REQUIRED_PRECISION", GGML_SYCL_DYNAMIC_PRECISION_F32);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        g_ggml_sycl_use_level_zero_api = ggml_sycl_get_env("GGML_SYCL_USE_LEVEL_ZERO_API", 1);
#else
        g_ggml_sycl_use_level_zero_api = 0;
#endif
        g_ggml_sycl_dev2dev_memcpy = ggml_sycl_get_env("GGML_SYCL_DEV2DEV_MEMCPY", DEV2DEV_MEMCPY_SYCL);
        g_ggml_sycl_get_mem_api = ggml_sycl_get_env("GGML_SYCL_GET_MEM_API", MEMORY_API_TYPE_LEVEL_ZERO);
        if (g_ggml_sycl_use_level_zero_api == 0) {
            g_ggml_sycl_dev2dev_memcpy = DEV2DEV_MEMCPY_SYCL;
            g_ggml_sycl_get_mem_api = MEMORY_API_TYPE_SYCL;
        }

#ifdef SYCL_FLASH_ATTN
        g_ggml_sycl_enable_flash_attention = ggml_sycl_get_env("GGML_SYCL_ENABLE_FLASH_ATTN", 1);
#else
        g_ggml_sycl_enable_flash_attention = 0;
#endif

        g_ggml_sycl_usm_system = ggml_sycl_get_env("GGML_SYCL_USM_SYSTEM", 0);
        g_ggml_sycl_bmg_vram_check = ggml_sycl_get_env("GGML_SYCL_BMG_VRAM_CHECK", 1);
        g_ggml_sycl_enable_host_pinned_mem =
            ggml_sycl_get_env("GGML_SYCL_ENABLE_HOST_PINNED_MEM", 1);

        g_ggml_sycl_host_pinned_mem_2g =
            ggml_sycl_get_env("GGML_SYCL_HOST_PINNED_MEM_2G", 0) & g_ggml_sycl_enable_host_pinned_mem;
        g_ggml_sycl_upload_staging_slots = std::max(0, ggml_sycl_get_env("GGML_SYCL_UPLOAD_STAGING_SLOTS", 4));

        g_ggml_sycl_enable_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA", 0);
        g_ggml_sycl_debug_sparse_fa = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_DEBUG", 0);
        g_ggml_sycl_sparse_fa_margin = ggml_sycl_get_env("GGML_SYCL_SPARSE_FA_MARGIN", 256);

        GGML_SYCL_DEBUG("[SYCL] call ggml_check_sycl\n");

        GGML_LOG_INFO("Build with Macros:\n");
#if defined(GGML_SYCL_DNNL)
        GGML_LOG_INFO("  GGML_SYCL_DNNL: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_DNNL: no\n");
#endif

#if defined(GGML_SYCL_F16)
        GGML_LOG_INFO("  GGML_SYCL_F16: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_F16: no\n");
#endif

#if defined(GGML_SYCL_FORCE_MMQ)
        GGML_LOG_INFO("  GGML_SYCL_FORCE_MMQ: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_FORCE_MMQ: no\n");
#endif

#if defined(GGML_SYCL_SUPPORT_XMX)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_XMX: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_XMX: no\n");
#endif

#if defined(GGML_SYCL_GRAPH)
        GGML_LOG_INFO("  GGML_SYCL_GRAPH: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_GRAPH: no\n");
#endif

#if defined(GGML_SYCL_SUPPORT_LEVEL_ZERO_API)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_LEVEL_ZERO_API: no\n");
#endif
#if defined(GGML_SYCL_SUPPORT_VMM)
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_VMM: yes\n");
#else
        GGML_LOG_INFO("  GGML_SYCL_SUPPORT_VMM: no\n");
#endif

        //Print the running environment variables for SYCL backend
        GGML_LOG_INFO("Running with Environment Variables:\n");
        GGML_LOG_INFO("  GGML_SYCL_DEBUG: %d\n", g_ggml_sycl_debug);
        GGML_LOG_INFO("  GGML_SYCL_DEV_DEBUG: %d\n", g_ggml_sycl_dev_debug);
        GGML_LOG_INFO("  GGML_SYCL_FA_TILE_DEBUG: %d\n", g_ggml_sycl_fa_tile_debug);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_LOG_INFO("  GGML_SYCL_DEV2DEV_MEMCPY: %d (%s)\n", g_ggml_sycl_dev2dev_memcpy, dev2dev_int2str(g_ggml_sycl_dev2dev_memcpy));
        GGML_LOG_INFO("  GGML_SYCL_GET_MEM_API: %d (%s)\n", g_ggml_sycl_get_mem_api, mem_api_int2str(g_ggml_sycl_get_mem_api));
#else
        GGML_LOG_INFO("  GGML_SYCL_DEV2DEV_MEMCPY: %d (%s), enable to SYCL API since missing GGML_SYCL_SUPPORT_LEVEL_ZERO_API\n",
                      g_ggml_sycl_dev2dev_memcpy, dev2dev_int2str(g_ggml_sycl_dev2dev_memcpy));
        GGML_LOG_INFO("  GGML_SYCL_GET_MEM_API: %d (%s), enable to SYCL API since missing GGML_SYCL_SUPPORT_LEVEL_ZERO_API\n",
                      g_ggml_sycl_get_mem_api, mem_api_int2str(g_ggml_sycl_get_mem_api));
#endif

#if defined(GGML_SYCL_DNNL)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_DNN: %d\n", g_ggml_sycl_enable_dnn);
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN: %d\n", g_ggml_sycl_fa_onednn);
        if (g_ggml_sycl_dnn_deterministic) { GGML_LOG_INFO("  GGML_SYCL_DNN_DETERMINISTIC: 1 (oneDNN matmul primitive_attr set_deterministic(true))\n"); }
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_DNN: DNN disabled by compile flag\n");
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN: %d\n", g_ggml_sycl_fa_onednn);
#endif
        GGML_LOG_INFO("  GGML_SYCL_FA_ONEDNN_MAX_KV: %d\n", g_ggml_sycl_fa_onednn_max_kv);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_MKL_FA: %d\n", g_ggml_sycl_enable_mkl_fa);
        GGML_LOG_INFO("  GGML_SYCL_FA_DPAS: %d\n", g_ggml_sycl_fa_dpas);
        GGML_LOG_INFO("  GGML_SYCL_FA_CHECK: %d\n", g_ggml_sycl_fa_check);
        GGML_LOG_INFO("  GGML_SYCL_FA_Q10_DISPATCH: %d\n", g_ggml_sycl_fa_q10_dispatch);
        GGML_LOG_INFO("  GGML_SYCL_MEMTRACE: %d\n", g_ggml_sycl_memtrace);
        GGML_LOG_INFO("  GGML_SYCL_MEMTRACE_STEP: %d\n", g_ggml_sycl_memtrace_step);
#ifdef SYCL_FLASH_ATTN
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FLASH_ATTN: %d\n", g_ggml_sycl_enable_flash_attention);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FLASH_ATTN: %d disabled by compile flag\n",
            g_ggml_sycl_enable_flash_attention);
#endif

#ifdef GGML_SYCL_GRAPH
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_GRAPH: %d\n", g_ggml_sycl_enable_graph);
        GGML_LOG_INFO("  GGML_SYCL_GRAPH_EVICTION_TIMEOUT: %d\n", g_ggml_sycl_graph_eviction_timeout);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_GRAPH: graph disabled by compile flag\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_OPT: %d\n", g_ggml_sycl_enable_optimize);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GATHER_TYPES: %d\n", g_ggml_sycl_xmx_gather_types);
        GGML_LOG_INFO("  GGML_SYCL_MMID_SCHED: %d\n", g_ggml_sycl_mmid_sched);
        GGML_LOG_INFO("  GGML_SYCL_MMID_ESIMD: %d\n", g_ggml_sycl_mmid_esimd);
        GGML_LOG_INFO("  GGML_SYCL_GDN_UPSTREAM: %d\n", g_ggml_sycl_gdn_upstream);
        GGML_LOG_INFO("  GGML_SYCL_RMS_NORM_F4: %d\n", g_ggml_sycl_rms_norm_f4);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_ADD_RMS_MUL: %d\n", g_ggml_sycl_fuse_add_rms_mul);
        GGML_LOG_INFO("  GGML_SYCL_FA_TILE_GQA_PARTIAL: %d\n", g_ggml_sycl_fa_tile_gqa_partial);
        GGML_LOG_INFO("  GGML_SYCL_FA_VEC_D256: %d\n", g_ggml_sycl_fa_vec_d256);
        GGML_LOG_INFO("  GGML_SYCL_Q6_K_DEQ_F32: %d\n", g_ggml_sycl_q6_k_deq_f32);
        GGML_LOG_INFO("  GGML_SYCL_DNNL_BCAST_UPSTREAM: %d\n", g_ggml_sycl_dnnl_bcast_upstream);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GATHER_SHAPES: %d\n", g_ggml_sycl_xmx_gather_shapes);
        GGML_LOG_INFO("  GGML_SYCL_DYNAMIC_PRECISION: %s\n",
                      ggml_sycl_dynamic_precision_names[g_ggml_sycl_dynamic_precision]);
        GGML_LOG_INFO("  GGML_SYCL_DYNAMIC_REQUIRED_PRECISION: %s\n",
                      ggml_sycl_dynamic_precision_names[g_ggml_sycl_dynamic_required_precision]);

#if defined(GGML_SYCL_SUPPORT_VMM)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_VMM: %d\n", g_ggml_sycl_enable_vmm);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_VMM: virtual memory extension is not available\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_FUSION: %d\n", g_ggml_sycl_enable_fusion);
        GGML_LOG_INFO("  GGML_SYCL_FUSE_CONV_WINDOW: %d\n", g_ggml_sycl_fuse_conv_window);
        GGML_LOG_INFO("  GGML_SYCL_UPLOAD_STAGING_SLOTS: %d\n", g_ggml_sycl_upload_staging_slots);

#if defined(__INTEL_LLVM_COMPILER)
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_ESIMD: %d\n", g_ggml_sycl_enable_esimd);
#else
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_ESIMD: %d disabled by compile flag\n", g_ggml_sycl_enable_esimd);
#endif

        GGML_LOG_INFO("  GGML_SYCL_MMVQ_WIDE: %d\n", g_ggml_sycl_mmvq_wide);

        GGML_LOG_INFO("  GGML_SYCL_ENABLE_XMX_ESIMD: %d\n", g_ggml_sycl_enable_xmx_esimd);
        GGML_LOG_INFO("  GGML_SYCL_XMX_MAX_COLS: %d\n", g_ggml_sycl_xmx_max_cols);
        GGML_LOG_INFO("  GGML_SYCL_XMX_GLU_MAX_COLS: %d\n", g_ggml_sycl_xmx_glu_max_cols);

        GGML_LOG_INFO("  GGML_SYCL_PRIORITIZE_DMMV: %d\n", g_ggml_sycl_prioritize_dmmv);

        g_ggml_sycl_use_async_mem_op_requested = ggml_sycl_get_env("GGML_SYCL_USE_ASYNC_MEM_OP", 1);
        GGML_LOG_INFO("  GGML_SYCL_USE_ASYNC_MEM_OP: %d\n", g_ggml_sycl_use_async_mem_op_requested);

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
        GGML_LOG_INFO("  GGML_SYCL_USE_LEVEL_ZERO_API: %d\n", g_ggml_sycl_use_level_zero_api);
#else
        GGML_LOG_INFO("  GGML_SYCL_USE_LEVEL_ZERO_API: Disable Level Zero API usage by compile flag\n");
#endif

        GGML_LOG_INFO("  GGML_SYCL_USM_SYSTEM: %d\n", g_ggml_sycl_usm_system);
        GGML_LOG_INFO("  GGML_SYCL_BMG_VRAM_CHECK: %d\n", g_ggml_sycl_bmg_vram_check);
        GGML_LOG_INFO("  GGML_SYCL_ENABLE_HOST_PINNED_MEM: %d\n", g_ggml_sycl_enable_host_pinned_mem);
        GGML_LOG_INFO("  GGML_SYCL_HOST_PINNED_MEM_2G: %d\n", g_ggml_sycl_host_pinned_mem_2g);

        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA: %d\n", g_ggml_sycl_enable_sparse_fa);
        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_DEBUG: %d\n", g_ggml_sycl_debug_sparse_fa);
        GGML_LOG_INFO("  GGML_SYCL_SPARSE_FA_MARGIN: %d\n", g_ggml_sycl_sparse_fa_margin);

/* NOT REMOVE, keep it for next optimize for XMX.
#if defined(GGML_SYCL_SUPPORT_XMX) && !defined(GGML_SYCL_FORCE_MMQ)
        fprintf(stderr, "%s: GGML_SYCL_SUPPORT_XMX: yes\n", __func__);
#else
        fprintf(stderr, "%s: GGML_SYCL_SUPPORT_XMX: no\n", __func__);
#endif
*/
#ifdef GGML_SYCL_GRAPH
        if (g_ggml_sycl_enable_graph) {
            for (unsigned int i = 0; i < dpct::dev_mgr::instance().device_count(); ++i) {
                if (!dpct::dev_mgr::instance().get_device(i).has(sycl::aspect::ext_oneapi_limited_graph)) {
                    GGML_LOG_WARN("SYCL device %u does not support SYCL graphs\n", i);
                }
            }
        }

        // Async USM allocation/free is also useful outside the graph path: it avoids the host waits in the reorder
        // staging path while preserving queue ordering semantics. Graph support still depends on the extension being
        // available, but it no longer needs to control the non-graph fast path.
#if SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
        g_ggml_sycl_use_async_mem_op = g_ggml_sycl_use_async_mem_op_requested || g_ggml_sycl_enable_graph;
        if (g_ggml_sycl_use_async_mem_op) {
            for (unsigned int i = 0; i < dpct::dev_mgr::instance().device_count(); ++i) {
                if (!dpct::dev_mgr::instance().get_device(i).has(sycl::aspect::ext_oneapi_async_memory_alloc)) {
                    g_ggml_sycl_use_async_mem_op = 0;
                    break;
                }
            }
        }
#endif
#endif
        if (CHECK_TRY_ERROR(g_all_sycl_device_count =
                            dpct::dev_mgr::instance().device_count()) != 0) {
            initialized = true;
            g_sycl_loaded = false;
            return;
        }
        GGML_ASSERT(g_all_sycl_device_count <= GGML_SYCL_MAX_DEVICES);

        initialized = true;
        g_sycl_loaded = true;
        ggml_backend_sycl_print_sycl_devices();
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

/*
device_index: device index from 0 to n (continue numbers).
    It is used for device select/set in SYCL backend internal data structure.
*/
inline void check_allow_gpu_index(const int device_index) {
  if (device_index >= ggml_sycl_info().device_count) {
    char error_buf[256];
    snprintf(
        error_buf,
        sizeof(error_buf),
        "%s error: device_index:%d is out of range: [0-%d]",
        __func__,
        device_index,
        ggml_sycl_info().device_count - 1);
    GGML_LOG_ERROR("%s\n", error_buf);
    assert(false);
  }
}

GGML_API void ggml_backend_sycl_get_gpu_list(int *id_list, int max_len) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_gpu_list\n");
    for(int i=0;i<max_len;i++) id_list[i] = -1;

    for (int i=0;i< ggml_sycl_info().device_count;i++){
        if (i>=max_len) break;
        id_list[i] = i;
    }
    return;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline void free_aligned_mem_host(void * memblock) {
#ifdef _WIN32
    _aligned_free(memblock);
#else
    free(memblock);
#endif
}

// sycl buffer

struct ggml_backend_sycl_buffer_context {
    // pinned staging for uploads; the host fills one slot while the previous one transfers
    static constexpr size_t staging_slot_size = 8*1024*1024;

    struct host_staging {
        void * data = nullptr;
        std::vector<sycl::event> events;
        std::vector<bool> submitted;
        int next = 0;

        // arc/draft-chain (GGML_SYCL_STAGING_PACK=<max bytes>, off by default): small uploads go through a ring of
        // pinned segments of their own, many uploads per segment, see ggml_backend_sycl_buffer_set_tensor
        static constexpr size_t small_seg_size = 1024*1024;
        static constexpr int    small_n_seg    = 8;
        void * small = nullptr;
        std::vector<sycl::event> small_ev;
        std::vector<bool> small_sub;
        int    small_seg  = 0;
        size_t small_used = 0;
    };

    int device;
    void * dev_ptr = nullptr;
    queue_ptr stream;
    std::string name;
    optimize_feature opt_feature;
    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
    host_staging staging;
    // pinned block for get_tensor, one slot per download worker
    char * download_staging = nullptr;
    bool is_usm_system;

    ggml_backend_sycl_buffer_context(int device, void * dev_ptr, queue_ptr stream, bool is_usm_system) :
        device(device), dev_ptr(dev_ptr), stream(stream), is_usm_system(is_usm_system) {
            check_allow_gpu_index(device);
            name = (GGML_SYCL_NAME + std::to_string(device));
            opt_feature = ggml_sycl_info().devices[device].opt_feature;
        }

    // waits for every queued upload, then releases the pinned block
    void drop_host_staging() {
        for (size_t i = 0; i < staging.submitted.size(); ++i) {
            if (staging.submitted[i]) {
                staging.events[i].wait_and_throw();
                staging.submitted[i] = false;
            }
        }
        if (staging.data != nullptr) {
            sycl::free(staging.data, *stream);
            staging.data = nullptr;
        }
        for (size_t i = 0; i < staging.small_sub.size(); ++i) {
            if (staging.small_sub[i]) {
                staging.small_ev[i].wait_and_throw();
                staging.small_sub[i] = false;
            }
        }
        if (staging.small != nullptr) {
            sycl::free(staging.small, *stream);
            staging.small = nullptr;
        }
    }

    ~ggml_backend_sycl_buffer_context() {
        drop_host_staging();
        if (download_staging != nullptr) {
            sycl::free(download_staging, *stream);
            download_staging = nullptr;
        }
        if (dev_ptr != nullptr) {
            ggml_sycl_set_device(device);
            if (is_usm_system)
                free_aligned_mem_host(dev_ptr);
            else
                SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(dev_ptr, *stream)));
        }

        //release extra used by tensors
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            release_extra_gpu(extra);
        }

    }
};

static const char * ggml_backend_sycl_buffer_type_get_name(ggml_backend_buffer_type_t buft);

// ---------------------------------------------------------------------------------------------------------------------
// GGML_SYCL_WORKER=1 (16 Nov 2026, 3 x B70): one worker thread and FIFO job queue per SYCL device, so that
// graph_compute_async really is asynchronous. Without it the calling thread sits inside one device's graph (MUL_MAT_ID
// reads the expert ids back, CONCAT and others wait on the queue), and llama.cpp's pipeline parallelism (several
// devices each working on a different ubatch of a prompt) cannot overlap anything. Jobs: a graph (a private copy of the
// split graph, because llama rebuilds the next ubatch's graph in the same memory), host -> device writes (data
// snapshotted), device -> host reads, and device -> device copies (read queued on the source device's worker, write on
// the destination's). Everything else that touches a device's memory from another thread waits for that device's queue
// first, so the order per device is the order of the calls.
#include <thread>
#include <condition_variable>
#include <deque>
#include <functional>
#include <unordered_map>
#include <memory>
// gen-overlap r4: host-thread waits by cause (time + count), read by the server through the registry proc address
// "ggml_backend_get_host_waits"; worker threads are not counted
enum sycl_hw_cause { SYCL_HW_OWN = 0, SYCL_HW_EVENT_SEQ, SYCL_HW_EVENT_Q, SYCL_HW_QUEUE, SYCL_HW_DRAIN, SYCL_HW_FREE, SYCL_HW_N };
static std::atomic<uint64_t> g_sycl_hw_us[SYCL_HW_N];
static std::atomic<uint64_t> g_sycl_hw_n [SYCL_HW_N];
static thread_local bool     g_sycl_is_worker = false;
struct sycl_hw_scope {
    int     c;
    int64_t t0;
    explicit sycl_hw_scope(int cause) : c(g_sycl_is_worker ? -1 : cause),
        t0(c >= 0 ? std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count() : 0) {}
    ~sycl_hw_scope() {
        if (c >= 0) {
            const int64_t t1 = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
            g_sycl_hw_us[c] += (uint64_t) (t1 - t0);
            g_sycl_hw_n[c]++;
        }
    }
};
static void ggml_backend_sycl_get_host_waits(uint64_t * us, uint64_t * n, int count) {
    for (int i = 0; i < count && i < SYCL_HW_N; ++i) {
        us[i] = g_sycl_hw_us[i].load();
        n[i]  = g_sycl_hw_n[i].load();
    }
}

struct sycl_worker {
    std::mutex                        mx;
    std::condition_variable           cv, cv_done;
    std::deque<std::function<void()>> q;
    uint64_t                          n_enq = 0, n_done = 0;
    std::thread                       th;
    std::thread::id                   tid;
    sycl_worker() {
        th  = std::thread([this] { loop(); });
        tid = th.get_id();
    }
    void loop() {
        g_sycl_is_worker = true;
        for (;;) {
            std::function<void()> f;
            {
                std::unique_lock<std::mutex> lk(mx);
                cv.wait(lk, [&] { return !q.empty(); });
                f = std::move(q.front());
                q.pop_front();
            }
            f();
            {
                std::lock_guard<std::mutex> lk(mx);
                n_done++;
            }
            cv_done.notify_all();
        }
    }
    uint64_t enqueue(std::function<void()> f) {
        std::lock_guard<std::mutex> lk(mx);
        q.push_back(std::move(f));
        cv.notify_one();
        return ++n_enq;
    }
    uint64_t seq() {
        std::lock_guard<std::mutex> lk(mx);
        return n_enq;
    }
    void wait_seq(uint64_t s) {
        std::unique_lock<std::mutex> lk(mx);
        cv_done.wait(lk, [&] { return n_done >= s; });
    }
    bool on_thread() const { return std::this_thread::get_id() == tid; }
};
#define GGML_SYCL_WORKER_MAX_DEV 16
static sycl_worker * g_sycl_workers[GGML_SYCL_WORKER_MAX_DEV] = {};
static std::mutex    g_sycl_workers_mx;
static bool sycl_worker_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_SYCL_WORKER"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
// GGML_SYCL_WORKER + "direct" (gen-overlap r2, 20 Nov 2026): a host thread that set ggml_backend_set_direct(true)
// through the registry proc address runs its SYCL work itself, as without workers (graphs on the calling thread,
// buffer copies synchronous on the device's default queue). llama.cpp sets it only around the calls of a context that
// was marked direct (the MTP draft context under LLAMA_SRV_STAGGER), so the drafter's small graphs on card 3 do not
// queue behind the other conversations' verify jobs in card 3's FIFO; they still run after the kernels already
// submitted to the in-order queue. Off unless a caller sets it.
static thread_local bool g_sycl_direct = false;
static void ggml_backend_sycl_set_direct(bool direct) {
    g_sycl_direct = direct;
}
static sycl_worker * sycl_worker_get(int device, bool create) {
    if (!sycl_worker_enabled() || device < 0 || device >= GGML_SYCL_WORKER_MAX_DEV || g_sycl_direct) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_sycl_workers_mx);
    if (g_sycl_workers[device] == nullptr && create) {
        g_sycl_workers[device] = new sycl_worker();
        fprintf(stderr, "[sycl] GGML_SYCL_WORKER: worker thread started for device %d\n", device);
    }
    return g_sycl_workers[device];
}
// for code that touches a device's memory directly: let that device's queued jobs finish first
static void sycl_own_count_drain(int device, const char * why);  // GGML_SYCL_SYNC_OWN=2 diagnostics, below
// gen-overlap r2: whole-queue waits from host threads (drains of a device's worker), counted for the server's
// host-timing line (proc "ggml_backend_get_whole_wait_count"); each one couples the lanes in flight
static std::atomic<uint64_t> g_sycl_n_whole_waits{ 0 };
static uint64_t ggml_backend_sycl_get_whole_wait_count() {
    return g_sycl_n_whole_waits.load();
}
static void sycl_worker_drain(int device, const char * why = "direct device access") {
    sycl_worker * w = sycl_worker_get(device, false);
    if (w != nullptr && !w->on_thread()) {
        sycl_own_count_drain(device, why);
        if (w->seq() > 0) {
            g_sycl_n_whole_waits++;
        }
        sycl_hw_scope hw(SYCL_HW_DRAIN);
        w->wait_seq(w->seq());
    }
}
// before device memory is freed: the jobs must be done AND the kernels they submitted must have finished (a drained
// job has only submitted its work; zeMemFree / sycl::free are not stream-ordered). 17 Nov 2026: without the queue wait,
// a compute buffer re-allocated on a graph-shape change was freed under running kernels (GPU page fault, hang).
static void sycl_worker_drain_for_free(int device, size_t bytes) {
    if (g_sycl_direct && sycl_worker_enabled() && device >= 0 && device < GGML_SYCL_WORKER_MAX_DEV) {
        // gen-overlap r2: a direct thread frees memory its own kernels may still use: wait for the device's queues
        // (the jobs queued on the worker do not use this context's buffers)
        dpct::get_device(device).queues_wait_and_throw();
        return;
    }
    sycl_worker * w = sycl_worker_get(device, false);
    if (w != nullptr && !w->on_thread()) {
        sycl_own_count_drain(device, "free");
        g_sycl_n_whole_waits++;
        sycl_hw_scope hw(SYCL_HW_FREE);
        w->wait_seq(w->seq());
        const auto t0 = std::chrono::steady_clock::now();
        dpct::get_device(device).queues_wait_and_throw();
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        static std::atomic<int> n_told{ 0 };
        if (ms > 0.2 && n_told.fetch_add(1) < 30) {
            fprintf(stderr, "[sycl] free on device %d waited %.2f ms for running kernels (%zu MiB)\n", device, ms, bytes >> 20);
        }
    }
}
// events of the scheduler (pipeline parallelism) = a position in the device's job queue
static std::mutex                                                       g_sycl_event_mx;
static std::unordered_map<const void *, std::pair<int, uint64_t>>      g_sycl_event_seq;
static bool sycl_event_worker_wait(const void * event) {
    int device; uint64_t seq;
    {
        std::lock_guard<std::mutex> lk(g_sycl_event_mx);
        auto it = g_sycl_event_seq.find(event);
        if (it == g_sycl_event_seq.end()) {
            return false;
        }
        device = it->second.first;
        seq    = it->second.second;
    }
    sycl_worker * w = sycl_worker_get(device, false);
    if (w != nullptr && !w->on_thread()) {
        sycl_hw_scope hw(SYCL_HW_EVENT_SEQ);
        w->wait_seq(seq);
    }
    return true;
}

// GGML_SYCL_SYNC_OWN=1 (with GGML_SYCL_WORKER=1; 20 Nov 2026, 3 x B70, gen-overlap): synchronize() of a backend waits
// only for the jobs THIS backend instance queued (and the kernels they submitted), not for everything queued on the
// device's worker. The workers are per device and shared by every llama_context, so without this a context that
// reads its logits waits for the other contexts' work queued behind its own on all three cards, and two independent
// token streams cannot stay staggered over the cards (stream A on card 3 while stream B is on card 1).
// Per backend instance: the last own job sequence number on each worker, and a barrier event submitted at the end of
// each own graph job (the default queue is in-order, so the barrier completes when the graph's kernels and everything
// queued on the device before them have completed; later jobs of other contexts are not included). Set / get / copy
// jobs end with .wait() themselves. Unset: synchronize drains the whole worker and waits the whole queue (as before).
// GGML_SYCL_SYNC_OWN=2 also prints the first 40 whole-worker drains from host threads (each one couples the streams).
static int sycl_sync_own_level() {
    static const int v = [] {
        const char * e = getenv("GGML_SYCL_SYNC_OWN");
        const int    l = e ? atoi(e) : 0;
        if (l > 0 && !sycl_worker_enabled()) {
            fprintf(stderr, "[sycl] GGML_SYCL_SYNC_OWN ignored: needs GGML_SYCL_WORKER=1\n");
            return 0;
        }
        if (l > 0) {
            fprintf(stderr, "[sycl] GGML_SYCL_SYNC_OWN=%d: synchronize waits for the backend's own jobs only\n", l);
        }
        return l;
    }();
    return v;
}
// r2 (gen-overlap, 20 Nov 2026): the own state is kept per backend instance AND per sync tag. The tag is a
// thread-local integer set through the registry proc address "ggml_backend_set_sync_tag" (llama.cpp sets it to the
// active lane of a context, LLAMA_SRV_STAGGER: one lane per slot). Jobs are recorded under the tag current at enqueue
// time, synchronize() waits for the current tag's jobs only, so several decodes of ONE context on different sequences
// can be in flight and each is collected on its own. Tag 0 (default) = the r1 behaviour.
static thread_local int g_sycl_sync_tag = 0;
static void ggml_backend_sycl_set_sync_tag(int tag) {
    g_sycl_sync_tag = tag;
}
struct sycl_own_tag {
    uint64_t    seq[GGML_SYCL_WORKER_MAX_DEV] = {};  // last own job per device worker (0 = none)
    sycl::event ev;                                 // barrier behind the last finished own graph job
    bool        has_ev = false;
};
struct sycl_own_state {
    std::mutex                    mx;
    std::map<int, sycl_own_tag>   tags;
};
static std::mutex                                                          g_sycl_own_mx;
static std::unordered_map<const void *, std::shared_ptr<sycl_own_state>>   g_sycl_own;
static std::shared_ptr<sycl_own_state> sycl_own_get(const void * backend_ctx, bool create) {
    if (sycl_sync_own_level() <= 0) {
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(g_sycl_own_mx);
    auto it = g_sycl_own.find(backend_ctx);
    if (it != g_sycl_own.end()) {
        return it->second;
    }
    if (!create) {
        return nullptr;
    }
    auto st = std::make_shared<sycl_own_state>();
    g_sycl_own[backend_ctx] = st;
    return st;
}
static void sycl_own_erase(const void * backend_ctx) {
    std::lock_guard<std::mutex> lk(g_sycl_own_mx);
    g_sycl_own.erase(backend_ctx);
}
// after an enqueue on device `device`'s worker on behalf of backend instance `backend_ctx` (current sync tag)
static void sycl_own_note(const void * backend_ctx, int device, uint64_t seq) {
    if (sycl_sync_own_level() <= 0 || device < 0 || device >= GGML_SYCL_WORKER_MAX_DEV) {
        return;
    }
    auto st = sycl_own_get(backend_ctx, true);
    std::lock_guard<std::mutex> lk(st->mx);
    auto & t = st->tags[g_sycl_sync_tag];
    if (seq > t.seq[device]) {
        t.seq[device] = seq;
    }
}
// end of an own graph job (worker thread): its completion marker under the tag it was queued with
static void sycl_own_graph_done(const std::shared_ptr<sycl_own_state> & st, int tag, const sycl::event & ev) {
    std::lock_guard<std::mutex> lk(st->mx);
    auto & t = st->tags[tag];
    t.ev     = ev;
    t.has_ev = true;
}
// synchronize for SYNC_OWN (current tag); false = no own jobs recorded, the caller does the whole-device wait
static bool sycl_own_synchronize(const void * backend_ctx) {
    auto st = sycl_own_get(backend_ctx, false);
    if (!st) {
        return false;
    }
    sycl_hw_scope hw(SYCL_HW_OWN);
    uint64_t seq[GGML_SYCL_WORKER_MAX_DEV];
    {
        std::lock_guard<std::mutex> lk(st->mx);
        auto it = st->tags.find(g_sycl_sync_tag);
        if (it == st->tags.end()) {
            return false;
        }
        std::copy(std::begin(it->second.seq), std::end(it->second.seq), seq);
    }
    bool any = false;
    for (int d = 0; d < GGML_SYCL_WORKER_MAX_DEV; d++) {
        if (seq[d] == 0) {
            continue;
        }
        any = true;
        sycl_worker * w = sycl_worker_get(d, false);
        if (w != nullptr && !w->on_thread()) {
            w->wait_seq(seq[d]);
        }
    }
    if (!any) {
        return false;
    }
    sycl::event ev;
    bool        has_ev = false;
    {
        std::lock_guard<std::mutex> lk(st->mx);
        auto & t = st->tags[g_sycl_sync_tag];
        ev     = t.ev;
        has_ev = t.has_ev;
    }
    if (has_ev) {
        ev.wait();
    }
    return true;
}
static void sycl_own_count_drain(int device, const char * why) {
    if (sycl_sync_own_level() < 2) {
        return;
    }
    static std::atomic<int> n{ 0 };
    const int k = n.fetch_add(1);
    if (k < 40) {
        fprintf(stderr, "[sycl] SYNC_OWN: whole-worker drain #%d on device %d (%s)\n", k + 1, device, why);
    }
}
// ---------------------------------------------------------------------------------------------------------------------

static bool ggml_backend_buffer_is_sycl(ggml_backend_buffer_t buffer) {
    return buffer->buft->iface.get_name == ggml_backend_sycl_buffer_type_get_name;
}

static void
ggml_backend_sycl_buffer_free_buffer(ggml_backend_buffer_t buffer) try {
    sycl_worker_drain_for_free(((ggml_backend_sycl_buffer_context *) buffer->context)->device, buffer->size);  // GGML_SYCL_WORKER: jobs and their kernels hold pointers into the buffer
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_set_device(ctx->device);

    delete ctx;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void * ggml_backend_sycl_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

static enum ggml_status
ggml_backend_sycl_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                     ggml_tensor *tensor) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor, "\n").c_str());
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    // a compute buffer copy of a host weight (e.g. -ncmoe experts offloaded for prompt processing) is
    // refilled in the normal layout before every run, so reordering it is wasted work
    if (g_ggml_sycl_enable_optimize && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // set reorder extra buffer based on supported type
        switch (tensor->type) {
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q8_0:
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_MXFP4:{
                ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
                tensor->extra                 = extra;
                ctx->tensor_extras.push_back(extra);
                break;
            }
            default:
                break;
        }
    }

    if (g_ggml_sycl_fa_check && tensor->op == GGML_OP_FLASH_ATTN_EXT) {
        ggml_sycl_fa_check_note_alloc(tensor);  // GGML_SYCL_FA_CHECK: the scratch the graph allocator reserved for this node
    }

    if (ggml_is_quantized(tensor->type)) {
        // initialize padding to 0 to avoid possible NaN values
        size_t original_size = ggml_nbytes(tensor);
        size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size && tensor->view_src == nullptr) {
            SYCL_CHECK(CHECK_TRY_ERROR(ctx->stream->memset(
                (char *)tensor->data + original_size, 0,
                padded_size - original_size).wait()));
        }
    }
    return GGML_STATUS_SUCCESS;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// allocates the pinned upload staging on first use; returns false if staging is disabled or the allocation failed
static bool ggml_sycl_buffer_init_staging(ggml_backend_sycl_buffer_context * ctx) {
    const int n_slots = g_ggml_sycl_upload_staging_slots;
    if (n_slots > 0 && ctx->staging.data == nullptr) {
        ctx->staging.data = sycl::malloc_host(n_slots * ctx->staging_slot_size, *ctx->stream);
        if (ctx->staging.data != nullptr) {
            ctx->staging.events.resize(n_slots);
            ctx->staging.submitted.assign(n_slots, false);
        }
    }
    return ctx->staging.data != nullptr;
}

// arc/draft-chain: GGML_SYCL_STAGING_PACK=<max bytes> (unset or 0 = off, at most 262144)
static size_t ggml_sycl_staging_pack_max() {
    static const size_t v = [] {
        const char *    e = getenv("GGML_SYCL_STAGING_PACK");
        const long long x = e ? atoll(e) : 0;
        if (x > 0) {
            fprintf(stderr, "[sycl] GGML_SYCL_STAGING_PACK: uploads of up to %lld bytes share pinned staging segments\n",
                    x > 262144 ? 262144LL : x);
        }
        return (size_t) (x < 0 ? 0 : (x > 262144 ? 262144 : x));
    }();
    return v;
}

static bool ggml_sycl_buffer_init_staging_small(ggml_backend_sycl_buffer_context * ctx) {
    auto & st = ctx->staging;
    if (st.small == nullptr) {
        st.small = sycl::malloc_host(st.small_seg_size * st.small_n_seg, *ctx->stream);
        if (st.small != nullptr) {
            st.small_ev.resize(st.small_n_seg);
            st.small_sub.assign(st.small_n_seg, false);
            st.small_seg  = 0;
            st.small_used = 0;
        }
    }
    return st.small != nullptr;
}

static bool ggml_sycl_fast_copy() {
    static const bool on = [] {
        const char * e = getenv("GGML_SYCL_FAST_COPY");
        const bool   v = e && atoi(e) != 0;
        if (v) {
            fprintf(stderr, "[sycl] GGML_SYCL_FAST_COPY: pinned staging for host->GPU copies, push for GPU->GPU copies\n");
        }
        return v;
    }();
    return on;
}

// host -> device copy through two persistent pinned staging buffers per device (or directly if src is USM host memory)
static void ggml_sycl_fast_h2d(int device, sycl::queue & q, void * dst, const void * src, size_t size) {
    if (sycl::get_pointer_type(src, q.get_context()) == sycl::usm::alloc::host) {
        q.memcpy(dst, src, size).wait();
        return;
    }
    constexpr size_t CHUNK = 32u << 20;
    struct staging {
        std::mutex  mtx;
        uint8_t *   buf[2] = { nullptr, nullptr };
    };
    static staging st[GGML_SYCL_MAX_DEVICES];
    staging & S = st[device];
    std::lock_guard<std::mutex> lock(S.mtx);
    if (!S.buf[0]) {
        for (int b = 0; b < 2; ++b) {
            S.buf[b] = sycl::malloc_host<uint8_t>(CHUNK, q.get_context());
            GGML_ASSERT(S.buf[b]);
        }
    }
    sycl::event ev[2];
    bool        busy[2] = { false, false };
    int         b = 0;
    for (size_t off = 0; off < size; off += CHUNK, b ^= 1) {
        const size_t n = std::min(CHUNK, size - off);
        if (busy[b]) {
            ev[b].wait();
        }
        memcpy(S.buf[b], (const uint8_t *) src + off, n);
        ev[b]   = q.memcpy((uint8_t *) dst + off, S.buf[b], n);
        busy[b] = true;
    }
    for (int k = 0; k < 2; ++k) {
        if (busy[k]) {
            ev[k].wait();
        }
    }
}

// QSA indexer key memo: a host write into a cached indexer key buffer drops that memo (defined further down)
static void ggml_sycl_qsa_memo_host_write(const void * p, size_t n);

// arc/mask-tail-mem (LLAMA_KQ_MASK_TAIL=2): per card, the last mask whose prefix was written by the one-row-to-all
// upload (base, pitch, rows, prefix bytes, whether that row is all visible = all zero bytes). FLASH_ATTN_EXT reads it
// (ggml_sycl_mask_tail_prefix) to take the same GGML_SYCL_FA_TAIL_SKIP decision that a LLAMA_KQ_MASK_TAIL=1 mask (a PAD
// node) takes; any other host write, memset or copy into that memory drops the record first.
struct ggml_sycl_mt_rec { const char * base = nullptr; size_t pitch = 0, rows = 0, pre = 0; bool zero = false; };
static ggml_sycl_mt_rec g_mt_rec[GGML_SYCL_MAX_DEVICES];
static std::mutex       g_mt_rec_mutex;
static std::atomic<int> g_mt_rec_n{0};
static void ggml_sycl_mt_rec_write(const void * p, size_t n) {
    if (g_mt_rec_n.load(std::memory_order_relaxed) == 0 || p == nullptr || n == 0) {
        return;
    }
    const char * a = (const char *) p;
    std::lock_guard<std::mutex> lock(g_mt_rec_mutex);
    for (auto & r : g_mt_rec) {
        if (r.base != nullptr && a < r.base + r.rows * r.pitch && r.base < a + n) {
            r.base = nullptr;
            g_mt_rec_n.fetch_sub(1, std::memory_order_relaxed);
        }
    }
}
bool ggml_sycl_mask_tail_prefix(int device, const ggml_tensor * mask, int64_t * col0) {
    if (g_mt_rec_n.load(std::memory_order_relaxed) == 0 || mask == nullptr || device < 0 || device >= GGML_SYCL_MAX_DEVICES) {
        return false;
    }
    std::lock_guard<std::mutex> lock(g_mt_rec_mutex);
    const ggml_sycl_mt_rec & r = g_mt_rec[device];
    if (r.base == nullptr || !r.zero || (const char *) mask->data != r.base || mask->type != GGML_TYPE_F16 ||
        (size_t) mask->nb[1] != r.pitch || (size_t) mask->ne[1] != r.rows || (size_t) mask->ne[0] * 2 != r.pitch ||
        mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    *col0 = (int64_t) (r.pre / 2);
    return true;
}

static void ggml_backend_sycl_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                                ggml_tensor *tensor,
                                                const void *data, size_t offset,
                                                size_t size) try {
    ggml_sycl_mt_rec_write((const char *) tensor->data + offset, size);
    {   // GGML_SYCL_WORKER: a write from another thread is queued behind the device's jobs (data snapshotted)
        sycl_worker * w = sycl_worker_get(((ggml_backend_sycl_buffer_context *) buffer->context)->device, false);
        if (w != nullptr && !w->on_thread()) {
            if (size <= ((size_t) 1024 << 20)) {
                auto        snap = std::make_shared<std::vector<char>>((const char *) data, (const char *) data + size);
                ggml_tensor ts   = *tensor;
                w->enqueue([buffer, ts, snap, offset, size]() mutable {
                    ggml_backend_sycl_buffer_set_tensor(buffer, &ts, snap->data(), offset, size);
                });
                return;
            }
            w->wait_seq(w->seq());
        }
    }
    ggml_sycl_qsa_memo_host_write((const char *) tensor->data + offset, size);
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;
    ggml_sycl_set_device(ctx->device);

    // arc/draft-chain (GGML_SYCL_STAGING_PACK): a small upload takes the next bytes of a pinned segment instead of a
    // whole staging slot. The slots below are reused after four uploads, and the reuse waits for the copy that left the
    // slot, which may sit behind work still queued on the card; a segment is reused only after ~1 MiB x 8 of uploads.
    if (const size_t pack_max = ggml_sycl_staging_pack_max();
            size > 0 && size <= pack_max && g_ggml_sycl_upload_staging_slots > 0 && ggml_sycl_buffer_init_staging_small(ctx)) {
        auto &       st   = ctx->staging;
        const size_t need = GGML_PAD(size, 64);
        if (st.small_used + need > st.small_seg_size) {
            st.small_seg  = (st.small_seg + 1) % st.small_n_seg;
            st.small_used = 0;
            if (st.small_sub[st.small_seg]) {
                st.small_ev[st.small_seg].wait_and_throw(); // the last copy out of this segment, a ring ago
            }
        }
        void * stage = (char *) st.small + (size_t) st.small_seg * st.small_seg_size + st.small_used;
        memcpy(stage, data, size);
        st.small_ev[st.small_seg]  = ctx->stream->memcpy((char *) tensor->data + offset, stage, size);
        st.small_sub[st.small_seg] = true;
        st.small_used += need;
        return;
    }

    // copy through pinned memory so the device never reads mmap()ed pages directly
    // chunks pipeline on the in-order compute queue, so no drain per tensor is needed
    if (ggml_sycl_buffer_init_staging(ctx)) {
        queue_ptr    stream    = ctx->stream;
        char *       dst       = (char *) tensor->data + offset;
        const char * src       = (const char *) data;
        size_t       remaining = size;
        while (remaining > 0) {
            const size_t chunk = std::min(remaining, ctx->staging_slot_size);
            const int    slot  = ctx->staging.next;
            ctx->staging.next = (ctx->staging.next + 1) % (int) ctx->staging.submitted.size();
            if (ctx->staging.submitted[slot]) {
                ctx->staging.events[slot].wait_and_throw();
            }
            void * stage = (char *) ctx->staging.data + slot * ctx->staging_slot_size;
            memcpy(stage, src, chunk);
            ctx->staging.events[slot] = stream->memcpy(dst, stage, chunk);
            ctx->staging.submitted[slot] = true;
            src       += chunk;
            dst       += chunk;
            remaining -= chunk;
        }
        return;
    }

    auto stream = &(dpct::dev_mgr::instance().get_device(ctx->device).default_queue());
    SYCL_CHECK(CHECK_TRY_ERROR(dpct::dev_mgr::instance().get_device(ctx->device).queues_wait_and_throw()));
    if (ggml_sycl_fast_copy()) {
        ggml_sycl_fast_h2d(ctx->device, *stream, (char *) tensor->data + offset, data, size);
        return;
    }
#ifndef _WIN32
    // Note: Use host buffer to save the data from mmap(), then copy to device. It's workaround for mmap() issue on PVC GPU.
    // This function will be called during load model from disk. Use memory buffer replace dynamic won't save more time and brings potential memory leak risk here.
    char * host_buf = (char *) malloc(size);
    memcpy(host_buf, data, size);
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).memcpy((char *) tensor->data + offset, host_buf, size).wait()));
    free(host_buf);
#else
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).memcpy((char *) tensor->data + offset, data, size).wait()));
#endif
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Copy n_copies rows in one call. -sm tensor uploads split weights this way; the generic fallback does one set_tensor per row.
static void ggml_backend_sycl_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, ggml_tensor * tensor,
                                                   const void * data, size_t offset, size_t size,
                                                   size_t n_copies, size_t stride_tensor,
                                                   size_t stride_data) try {
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;
    // GGML_SYCL_WORKER: the staged path below writes on this thread, so the device's queued jobs go first. (The per-row
    // fallback re-enters set_tensor, which queues the write itself.) Added while porting: upstream's set_tensor_2d is new.
    sycl_worker_drain(ctx->device);
    const char * src = (const char *) data;
    ggml_sycl_set_device(ctx->device);
    ggml_sycl_mt_rec_write((const char *) tensor->data + offset, n_copies > 0 ? (n_copies - 1) * stride_tensor + size : 0);

    // arc/mask-tail-mem (LLAMA_KQ_MASK_TAIL=2, off otherwise): the mask tail upload writes strided rows (the tail of
    // every mask row) and one row to every row (stride_data 0, the uniform prefix). Strided rows: packed into a staging
    // slot, one 2-D copy per slot. One row to all: staged once into row 0, then doubled on the device (row 0 -> 1,
    // rows 0-1 -> 2-3, ...), all on the in-order queue. Byte copies only.
    static const bool mt2d = [] { const char * e = getenv("LLAMA_KQ_MASK_TAIL"); return e && atoi(e) == 2; }();
    // (only the mask tail's two shapes: dst and src rows with the same pitch, or one source row; the split-weight uploads
    // at load have a source pitch of the full tensor and keep their path)
    if (mt2d && n_copies > 1 && size > 0 && stride_tensor > size && (stride_data == stride_tensor || stride_data == 0) &&
            size <= ctx->staging_slot_size && ggml_sycl_buffer_init_staging(ctx)) {
        queue_ptr stream = ctx->stream;
        char *    dst    = (char *) tensor->data + offset;
        ggml_sycl_qsa_memo_host_write(dst, (n_copies - 1) * stride_tensor + size);
        const size_t rows_per_slot = stride_data == 0 ? 1 : ctx->staging_slot_size / size;
        const size_t n_stage       = stride_data == 0 ? 1 : n_copies;
        for (size_t i0 = 0; i0 < n_stage; i0 += rows_per_slot) {
            const size_t n    = std::min(rows_per_slot, n_stage - i0);
            const int    slot = ctx->staging.next;
            ctx->staging.next = (ctx->staging.next + 1) % (int) ctx->staging.submitted.size();
            if (ctx->staging.submitted[slot]) {
                ctx->staging.events[slot].wait_and_throw();
            }
            char * stage = (char *) ctx->staging.data + slot * ctx->staging_slot_size;
            for (size_t i = 0; i < n; ++i) {
                memcpy(stage + i * size, src + (i0 + i) * stride_data, size);
            }
            ctx->staging.events[slot]    = n == 1 ? stream->memcpy(dst + i0 * stride_tensor, stage, size)
                                                  : stream->ext_oneapi_memcpy2d(dst + i0 * stride_tensor, stride_tensor, stage, size, size, n);
            ctx->staging.submitted[slot] = true;
        }
        if (stride_data == 0 && size % 16 == 0 && stride_tensor % 16 == 0 && ((uintptr_t) dst) % 16 == 0) {
            // row 0 -> rows 1 .. n_copies-1 in one kernel, 16-byte words (the 2-D device copy ran at ~0.1 GB/s here)
            const size_t   nv = size / 16, pv = stride_tensor / 16;
            sycl::uint4 *  d  = (sycl::uint4 *) dst;
            stream->parallel_for(sycl::range<2>(n_copies - 1, nv), [=](sycl::id<2> id) {
                d[(id[0] + 1) * pv + id[1]] = d[id[1]];
            });
        } else if (stride_data == 0) {
            for (size_t done = 1; done < n_copies;) {
                const size_t k = std::min(done, n_copies - done);
                stream->ext_oneapi_memcpy2d(dst + done * stride_tensor, stride_tensor, dst, stride_tensor, size, k);
                done += k;
            }
        }
        if (stride_data == 0 && ctx->device >= 0 && ctx->device < GGML_SYCL_MAX_DEVICES) {
            bool zero = true;
            for (size_t i = 0; i < size && zero; ++i) {
                zero = src[i] == 0;
            }
            std::lock_guard<std::mutex> lock(g_mt_rec_mutex);
            ggml_sycl_mt_rec & r = g_mt_rec[ctx->device];
            if (r.base == nullptr) {
                g_mt_rec_n.fetch_add(1, std::memory_order_relaxed);
            }
            r = { dst, stride_tensor, n_copies, size, zero };
        }
        static std::atomic<int> n_dbg{0};
        if (n_dbg.fetch_add(1) < 6) {
            fprintf(stderr, "[SYCL] LLAMA_KQ_MASK_TAIL=2: device %d 2-D write %zu rows x %zu bytes, pitch %zu, %s\n", ctx->device,
                    n_copies, size, stride_tensor, stride_data == 0 ? "one row to all (device broadcast)" : "strided rows (staged)");
        }
        return;
    }

    if (stride_tensor != size || size > ctx->staging_slot_size || !ggml_sycl_buffer_init_staging(ctx)) {
        // dst rows not contiguous, row larger than a staging slot, or no staging: same as the generic fallback
        for (size_t i = 0; i < n_copies; ++i) {
            ggml_backend_sycl_buffer_set_tensor(buffer, tensor, src + i * stride_data, offset + i * stride_tensor, size);
        }
        return;
    }

    // dst rows are contiguous: pack as many rows as fit into a staging slot and copy each slot with one memcpy
    // a slot is only waited on when it is reused, so packing the next slot overlaps with the previous copies
    queue_ptr    stream        = ctx->stream;
    char *       dst           = (char *) tensor->data + offset;
    const size_t rows_per_slot = ctx->staging_slot_size / size;
    for (size_t i0 = 0; i0 < n_copies; i0 += rows_per_slot) {
        const size_t n    = std::min(rows_per_slot, n_copies - i0);
        const int    slot = ctx->staging.next;
        ctx->staging.next = (ctx->staging.next + 1) % (int) ctx->staging.submitted.size();
        if (ctx->staging.submitted[slot]) {
            ctx->staging.events[slot].wait_and_throw();
        }
        char * stage = (char *) ctx->staging.data + slot * ctx->staging_slot_size;
        for (size_t i = 0; i < n; ++i) {
            memcpy(stage + i * size, src + (i0 + i) * stride_data, size);
        }
        ctx->staging.events[slot]    = stream->memcpy(dst + i0 * size, stage, n * size);
        ctx->staging.submitted[slot] = true;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

// Reads go through a pinned block, as a copy into pageable memory is slow, and the caller often hands over fresh
// memory, where the first write to each 4 KiB page takes a page fault. Each worker owns one slot and loops over the
// chunks: queue the device copy, touch the destination pages while it is in flight, wait, copy out. So the faults
// overlap the transfer and run on several threads. Returns false when the pinned block is not available.
static bool ggml_sycl_buffer_download_staged(ggml_backend_sycl_buffer_context * ctx, char * dst, const char * src,
                                             size_t size) {
    constexpr size_t min_size = 64*1024;
    constexpr size_t chunk    = 1*1024*1024;
    constexpr size_t n_max    = 4;
    constexpr size_t page     = 4096;
    if (size < min_size) {
        return false;
    }
    sycl::queue & q = *ctx->stream;
    if (ctx->download_staging == nullptr) {
        ctx->download_staging = (char *) sycl::malloc_host(n_max * chunk, q);
        if (ctx->download_staging == nullptr) {
            return false;
        }
    }
    const size_t n_chnk = (size + chunk - 1) / chunk;
    const size_t n_work = std::min(n_max, n_chnk);

    std::atomic<size_t> next{ 0 };
    auto work = [&](size_t w) {
        char * stage = ctx->download_staging + w * chunk;
        for (size_t i = next++; i < n_chnk; i = next++) {
            const size_t off = i * chunk;
            const size_t n   = std::min(chunk, size - off);
            sycl::event  ev  = q.memcpy(stage, src + off, n);
            for (size_t j = 0; j < n; j += page) {
                ((volatile char *) dst)[off + j] = 0;
            }
            ev.wait_and_throw();
            memcpy(dst + off, stage, n);
        }
    };
    std::vector<std::thread> workers;
    for (size_t w = 1; w < n_work; ++w) {
        workers.emplace_back(work, w);
    }
    work(0);
    for (auto & t : workers) {
        t.join();
    }
    return true;
}

static void ggml_backend_sycl_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                                const ggml_tensor *tensor,
                                                void *data, size_t offset,
                                                size_t size) try {
    sycl_worker_drain(((ggml_backend_sycl_buffer_context *) buffer->context)->device);  // GGML_SYCL_WORKER
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_buffer_context * ctx = ( ggml_backend_sycl_buffer_context *)buffer->context;

    ggml_sycl_set_device(ctx->device);
    auto stream = dpct::dev_mgr::instance().get_device(ctx->device).default_queue();

    if (!ggml_sycl_buffer_download_staged(ctx, (char *) data, (const char *) tensor->data + offset, size)) {
        SYCL_CHECK(CHECK_TRY_ERROR(
            stream.memcpy(data, (const char *)tensor->data + offset, size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
static bool ggml_sycl_is_l0_discrete_gpu(int device) {
    return ggml_sycl_info().devices[device].l0_discrete_gpu;
}
#endif

static void memcpy_host_forward(sycl::queue &q_dst, sycl::queue &q_src, void *ptr_dst,
                         const void *ptr_src, size_t size) {
    char *host_buf = (char *)malloc(size);
    if (host_buf == nullptr) {
        GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory for host staging\n", __func__, size);
        GGML_ABORT("fatal error");
    }
    q_src.memcpy(host_buf, (const char *)ptr_src, size).wait();
    q_dst.memcpy((char *)ptr_dst, host_buf, size).wait();
    free(host_buf);
}

static void dev2dev_memcpy(int device_dst, sycl::queue &q_dst, int device_src, sycl::queue &q_src, void *ptr_dst,
                    const void *ptr_src, size_t size) {

    // GGML_SYCL_CONTEXT_PER_DEVICE: a USM device pointer is valid only in its own device's context, so a
    // GPU -> GPU copy (L0 direct, SYCL peer or push) cannot be issued; always stage through host memory.
    if (device_src != device_dst && dpct::per_device_context_enabled()) {
        memcpy_host_forward(q_dst, q_src, ptr_dst, ptr_src, size);
        return;
    }

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    if (g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_L0) {
        // Use Level Zero direct copy for dGPU-to-dGPU transfers.
        const bool l0_copy_supported =
            ggml_sycl_is_l0_discrete_gpu(device_dst) && ggml_sycl_is_l0_discrete_gpu(device_src);
        if (g_ggml_sycl_use_level_zero_api && l0_copy_supported) {
            auto ze_ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q_dst.get_context());
            auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q_dst.get_device());
            ze_command_queue_desc_t cq_desc = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr, 0, 0,
                                            0, ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS, ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
            ze_command_list_handle_t cl;
            ze_result_t r = zeCommandListCreateImmediate(ze_ctx, ze_dev, &cq_desc, &cl);
            if (r == ZE_RESULT_SUCCESS) {
                GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by L0\n");
                r = zeCommandListAppendMemoryCopy(cl, ptr_dst, ptr_src, size, nullptr, 0, nullptr);
                zeCommandListDestroy(cl);
                if (r == ZE_RESULT_SUCCESS) {
                    return;
                }
            }
        }
    }
#endif

    if (g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_SYCL && ggml_sycl_fast_copy() && device_src != device_dst &&
        q_src.get_device().ext_oneapi_can_access_peer(q_dst.get_device(), sycl::ext::oneapi::peer_access::access_supported)) {
        // push: the sender writes into the receiver's memory (~20 GB/s here; a pull by the receiver runs at ~0.1 GB/s)
        static bool enabled[GGML_SYCL_MAX_DEVICES][GGML_SYCL_MAX_DEVICES] = {};
        if (!enabled[device_src][device_dst]) {
            q_src.get_device().ext_oneapi_enable_peer_access(q_dst.get_device());
            enabled[device_src][device_dst] = true;
        }
        SYCL_CHECK(CHECK_TRY_ERROR(q_src.memcpy(ptr_dst, ptr_src, size).wait()));
        return;
    }
    if (g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_SYCL) {
        if (q_dst.get_device().ext_oneapi_can_access_peer(q_src.get_device(),
                                                          sycl::ext::oneapi::peer_access::access_supported)) {
            GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by SYCL\n");
            q_dst.get_device().ext_oneapi_enable_peer_access(q_src.get_device());
            SYCL_CHECK(CHECK_TRY_ERROR(q_dst.memcpy(ptr_dst, ptr_src, size).wait()));
            return;
        }
    }

    // Host-staged copy
    if(g_ggml_sycl_dev2dev_memcpy == DEV2DEV_MEMCPY_FORWARD) {
        GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by host forward for setting GGML_SYCL_DEV2DEV_MEMCPY=2\n");
    } else {
        GGML_SYCL_DEBUG("[SYCL] dev2dev memcpy by host forward for SYCL/L0 fallback\n");
    }
    memcpy_host_forward(q_dst, q_src, ptr_dst, ptr_src, size);
}

static bool
ggml_backend_sycl_buffer_cpy_tensor(ggml_backend_buffer_t buffer,
                                    const ggml_tensor *src,
                                    ggml_tensor *dst) try {
    sycl_worker_drain(((ggml_backend_sycl_buffer_context *) buffer->context)->device);  // GGML_SYCL_WORKER
    if (src->buffer != nullptr && ggml_backend_buffer_is_sycl(src->buffer)) {
        sycl_worker_drain(((ggml_backend_sycl_buffer_context *) src->buffer->context)->device);
    }
    bool is_cpy_supported = ggml_backend_buffer_is_sycl(src->buffer);
    ggml_sycl_qsa_memo_host_write(dst->data, ggml_nbytes(dst));
    ggml_sycl_mt_rec_write(dst->data, ggml_nbytes(dst));
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": dst", dst).c_str());
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(" src", src).c_str());
    GGML_SYCL_DEBUG(" is_cpy_supported=%d\n", is_cpy_supported);
    if (is_cpy_supported) {
        ggml_backend_sycl_buffer_context * src_ctx = (ggml_backend_sycl_buffer_context *)src->buffer->context;
        ggml_backend_sycl_buffer_context * dst_ctx = (ggml_backend_sycl_buffer_context *)dst->buffer->context;

        ggml_sycl_set_device(src_ctx->device);
        /*
        DPCT1009:198: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        SYCL_CHECK(CHECK_TRY_ERROR(
            dpct::dev_mgr::instance().get_device(src_ctx->device).queues_wait_and_throw()));
        ggml_sycl_set_device(dst_ctx->device);
        /*
        DPCT1009:199: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        SYCL_CHECK(CHECK_TRY_ERROR(
            dpct::dev_mgr::instance().get_device(dst_ctx->device).queues_wait_and_throw()));
        /*
        DPCT1009:200: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */

        queue_ptr stream_dst = dst_ctx->stream;
        queue_ptr stream_src = src_ctx->stream;
        size_t size = ggml_nbytes(src);

        //todo. it's dirty solutino to walkaroud known issue:device2device cross GPUs.
        dev2dev_memcpy(dst_ctx->device, *stream_dst, src_ctx->device, *stream_src, dst->data, src->data, size);

//todo, it's known issue：error in device2device cross GPUs. reused when the issue is fixed. DON"T remove
#if 0
        SYCL_CHECK(CHECK_TRY_ERROR((*stream).memcpy(
            (char *)dst->data, (const char *)src->data, size).wait()));

        /*
        DPCT1009:201: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        SYCL_CHECK(CHECK_TRY_ERROR(
            dpct::dev_mgr::instance().get_device(dst_ctx->device).queues_wait_and_throw()));
#endif
        return true;
    }
    return false;
    GGML_UNUSED(buffer);
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_buffer_clear(ggml_backend_buffer_t buffer,
                                           uint8_t value) try {
    sycl_worker_drain(((ggml_backend_sycl_buffer_context *) buffer->context)->device);  // GGML_SYCL_WORKER
    GGML_SYCL_DEBUG("[SYCL] call %s: size=%zu\n", __func__, buffer->size);
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;

    ggml_sycl_set_device(ctx->device);
    queue_ptr stream = ctx->stream;
    SYCL_CHECK(
        CHECK_TRY_ERROR(dpct::get_current_device().queues_wait_and_throw()));

    ggml_sycl_qsa_memo_host_write(ctx->dev_ptr, buffer->size);
    constexpr size_t MAX_CHUNK = 2ULL << 30;  // 2 GiB
    for (size_t off = 0; off < buffer->size; off += MAX_CHUNK) {
        size_t chunk = std::min(buffer->size - off, MAX_CHUNK);
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memset(static_cast<char*>(ctx->dev_ptr) + off, value, chunk)
                .wait()
        ));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value,
                                                   size_t offset, size_t size) {
    sycl_worker_drain(((ggml_backend_sycl_buffer_context *) buffer->context)->device);  // GGML_SYCL_WORKER
    ggml_sycl_mt_rec_write((const char *) tensor->data + offset, size);
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu value=%u\n", size, offset, value);
    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;
    SYCL_CHECK(ggml_sycl_set_device(ctx->device));
    auto stream = &(dpct::dev_mgr::instance().get_device(ctx->device).default_queue());
    if (size == 0) {
        return;  // Nothing to do
    }
    if (tensor->data == nullptr) {
        GGML_ABORT("Error: Tensor data pointer is null.\n");
    }
    ggml_sycl_qsa_memo_host_write((const char *) tensor->data + offset, size);
    void * target_ptr = static_cast<char *>(tensor->data) + offset;
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).memset(target_ptr, value, size)));
    SYCL_CHECK(CHECK_TRY_ERROR((*stream).wait()));
}

static void ggml_backend_sycl_buffer_reset(ggml_backend_buffer_t buffer) {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    if (buffer == nullptr) {
        return;
    }

    ggml_backend_sycl_buffer_context * ctx = (ggml_backend_sycl_buffer_context *) buffer->context;

    if (ctx != nullptr) {
        for (ggml_tensor_extra_gpu * extra : ctx->tensor_extras) {
            release_extra_gpu(extra);
        }
        ctx->tensor_extras.clear();  // reset the tensor_extras vector
    }
}

static const ggml_backend_buffer_i ggml_backend_sycl_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_sycl_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_sycl_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_sycl_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_sycl_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_sycl_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_sycl_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_sycl_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ ggml_backend_sycl_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_sycl_buffer_clear,
    /* .reset           = */ ggml_backend_sycl_buffer_reset,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// sycl buffer type
struct ggml_backend_sycl_buffer_type_context {
    int device;
    std::string name;

    // each buffer type has its own stream
    queue_ptr stream = nullptr;
};

static const char * ggml_backend_sycl_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_sycl_buffer_type_context * ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool check_usm_system(int device, size_t size) {
    bool use_usm_system = g_ggml_sycl_usm_system && size >= ((size_t)4 * MEM_SIZE_1G);

    if (use_usm_system && !ggml_sycl_info().devices[device].usm_system_support) {
        GGML_LOG_INFO("Device does not support USM system allocations\n");
        use_usm_system = false;
    }

    return use_usm_system;
}

inline void * aligned_malloc_host(size_t alignment, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, alignment);
#else
    return aligned_alloc(alignment, size);
#endif
}

static ggml_backend_buffer_t
ggml_backend_sycl_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft,
                                           size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s: size=%zu\n", __func__, size);
    ggml_check_sycl();

    ggml_backend_sycl_buffer_type_context * buft_ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    ggml_sycl_set_device(buft_ctx->device);
    const queue_ptr stream = buft_ctx->stream;
    size = std::max(size, (size_t)1); // syclMalloc returns null for size 0
    /*
    Alignment below ensures best performance. While in theory it could lead to
    wasting memory, this is acceptable because in practice only few buffers are
    allocated and even less exceed the minimum size accepted here for USM system
    allocations.
     */
    size_t alignment = MEM_SIZE_2M;
    size_t aligned_size = ((size + alignment - 1) / alignment) * alignment;
    bool use_usm_system = check_usm_system(buft_ctx->device, aligned_size);

    void * dev_ptr;
    if (use_usm_system) {
        GGML_SYCL_DEBUG("[SYCL] allocating %zu Bytes with USM system\n", size);
        dev_ptr = (void *)aligned_malloc_host(alignment, aligned_size);
        if (!dev_ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
            return nullptr;
        }
    } else {
        SYCL_CHECK(CHECK_TRY_ERROR(dev_ptr = (void *)ggml_sycl_malloc_device(size, *stream, GGML_SYCL_MEM_BUFFER)));
        if (!dev_ptr) {
          GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on device\n", __func__, size);
          return nullptr;
        }
    }
    ggml_backend_sycl_buffer_context * ctx = new  ggml_backend_sycl_buffer_context(buft_ctx->device, dev_ptr, buft_ctx->stream, use_usm_system);
    return ggml_backend_buffer_init(buft, ggml_backend_sycl_buffer_interface, ctx, size);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static size_t ggml_backend_sycl_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return SYCL_BUFFER_ALIGNMENT;
    GGML_UNUSED(buft);
}

static bool is_bmg_g31_arch(int device) {
    return ggml_sycl_info().devices[device].hw_info.arch == gpu_arch::intel_gpu_bmg_g31;
}

static size_t ggml_backend_sycl_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    ggml_backend_sycl_buffer_type_context * ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    int device = ctx->device;
    // use the buft device, the current device may differ on multi-GPU systems
    size_t max_alloc_size = dpct::get_device(device).get_max_mem_alloc_size();
    if (g_ggml_sycl_host_pinned_mem_2g) {
        return std::min(max_alloc_size, (size_t) 2LL*1024*1024*1024);
    } else {
        if(is_bmg_g31_arch(device)) {
            //Todo, it's workaround for BMG-G31, which has a known issue with large allocations.
            //The max alloc size is reduced to 60% of the reported max alloc size.
            //remove it after https://github.com/intel/compute-runtime/issues/998 is fixed.
            max_alloc_size = max_alloc_size*0.6;
        }
        return max_alloc_size;

    }
    GGML_UNUSED(buft);
}

static size_t ggml_backend_sycl_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    // Reserve the additional scratch so it's visible to the graph allocator
    size_t size = tensor->op == GGML_OP_FLASH_ATTN_EXT
        ? ggml_sycl_flash_attn_ext_get_alloc_size(tensor)
        : ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;

    GGML_UNUSED(buft);
}

static const ggml_backend_buffer_type_i ggml_backend_sycl_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_sycl_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_sycl_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_sycl_buffer_type_get_alignment,
    /* .get_max_size        = */ ggml_backend_sycl_buffer_type_get_max_size,
    /* .get_alloc_size      = */ ggml_backend_sycl_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_sycl_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);


    auto dev_count = ggml_backend_sycl_get_device_count();

    if (device>=dev_count or device<0) {
        GGML_LOG_ERROR("ggml_backend_sycl_buffer_type error: device_index:%d is out of range [0, %d], miss to call ggml_backend_sycl_set_single_device()\n",
            device, dev_count-1);
        GGML_ASSERT(device<dev_count);
    }
    static struct ggml_backend_buffer_type ggml_backend_sycl_buffer_types[GGML_SYCL_MAX_DEVICES];

    static bool ggml_backend_sycl_buffer_type_initialized = false;

    if (!ggml_backend_sycl_buffer_type_initialized) {
        for (int i = 0; i < dev_count; i++) {
            auto & device_i = dpct::dev_mgr::instance().get_device(i);
            queue_ptr stream = &(device_i.default_queue());
            ggml_backend_sycl_buffer_types[i] = {
                /* .iface    = */ ggml_backend_sycl_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), i),
                /* .context  = */ new ggml_backend_sycl_buffer_type_context{i, GGML_SYCL_NAME + std::to_string(i), stream},
            };
        }
        ggml_backend_sycl_buffer_type_initialized = true;
    }
    return &ggml_backend_sycl_buffer_types[device];
}

static ggml_backend_buffer_type_t ggml_backend_sycl_buffer_type(ggml_backend_sycl_context * ctx) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_buffer_type\n");

    int device = ctx->device;
    if (device>=ggml_sycl_info().device_count or device<0) {
        GGML_LOG_ERROR("ggml_backend_sycl_buffer_type error: device_index:%d is out of range [0, %d], miss to call ggml_backend_sycl_set_single_device()\n",
            device, ggml_sycl_info().device_count-1);
        GGML_ASSERT(device<ggml_sycl_info().device_count);
    }
    static struct ggml_backend_buffer_type ggml_backend_sycl_buffer_types[GGML_SYCL_MAX_DEVICES];

    static bool ggml_backend_sycl_buffer_type_initialized = false;

    if (!ggml_backend_sycl_buffer_type_initialized) {
        for (int i = 0; i < ggml_sycl_info().device_count; i++) {
            ggml_backend_sycl_buffer_types[i] = {
                /* .iface    = */ ggml_backend_sycl_buffer_type_interface,
                /* .device   = */ nullptr,
                /* .context  = */ new ggml_backend_sycl_buffer_type_context{i, GGML_SYCL_NAME + std::to_string(i), ctx->stream(i, 0)},
            };
        }
        ggml_backend_sycl_buffer_type_initialized = true;
    }
    return &ggml_backend_sycl_buffer_types[device];
}

// sycl split buffer

static int64_t get_row_rounding(ggml_type type, const std::array<float, GGML_SYCL_MAX_DEVICES> & tensor_split) {
    int64_t min_compute_capability = INT_MAX;
    int64_t max_compute_capability = INT_MIN;
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        if (tensor_split[i] < (i + 1 < ggml_sycl_info().device_count ? tensor_split[i + 1] : 1.0f)) {
            if (min_compute_capability > ggml_sycl_info().devices[i].cc) {
                min_compute_capability = ggml_sycl_info().devices[i].cc;
            }
            if (max_compute_capability < ggml_sycl_info().devices[i].cc) {
                max_compute_capability = ggml_sycl_info().devices[i].cc;
            }
        }
    }

    switch(type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return 64;
        case GGML_TYPE_F16:
        case GGML_TYPE_F32:
            return 1;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_IQ3_S:
            return max_compute_capability >= VER_GEN9 ? 128 : 64;
        case GGML_TYPE_Q6_K:
            return 64;
        default:
            GGML_ABORT("fatal error");
    }
}

static void get_row_split(int64_t * row_low, int64_t * row_high, const ggml_tensor * tensor, const std::array<float, GGML_SYCL_MAX_DEVICES> & tensor_split, int id) {
    const int64_t nrows = ggml_nrows(tensor);
    const int64_t rounding = get_row_rounding(tensor->type, tensor_split);

    *row_low = id == 0 ? 0 : nrows*tensor_split[id];
    *row_low -= *row_low % rounding;
    if (id == ggml_sycl_info().device_count - 1) {
        *row_high = nrows;
    } else {
        *row_high = nrows*tensor_split[id + 1];
        *row_high -= *row_high % rounding;
    }
}

static size_t ggml_nbytes_split(const struct ggml_tensor * tensor, int nrows_split) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return nrows_split*ggml_row_size(tensor->type, tensor->ne[0]);
}

struct ggml_backend_sycl_split_buffer_type_context {
    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split;
};

struct ggml_backend_sycl_split_buffer_context {
    ~ggml_backend_sycl_split_buffer_context() try {
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            release_extra_gpu(extra, streams);
        }
    }
    catch (sycl::exception const &exc) {
      std::cerr << exc.what() << "Exception caught at file:" << __FILE__
                << ", line:" << __LINE__ << std::endl;
      std::exit(1);
    }

    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
    std::vector<queue_ptr> streams;
};

static void ggml_backend_sycl_split_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    delete ctx;
}

static void * ggml_backend_sycl_split_buffer_get_base(ggml_backend_buffer_t buffer) {
    // the pointers are stored in the tensor extras, this is just a dummy address and never dereferenced
    return (void *)0x1000;

    GGML_UNUSED(buffer);
}

static enum ggml_status
ggml_backend_sycl_split_buffer_init_tensor(ggml_backend_buffer_t buffer,
                                           ggml_tensor *tensor) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor, "\n").c_str());
    GGML_ASSERT(tensor->view_src == nullptr); // views of split tensors are not supported

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];

    ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};

    ctx->tensor_extras.push_back(extra);
    // consumers index the queues by device id, so size the vector once with one queue per device
    if (ctx->streams.empty()) {
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            ctx->streams.push_back(&(dpct::get_device(i).default_queue()));
        }
    }

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        char * buf;
        SYCL_CHECK(CHECK_TRY_ERROR(buf = (char *)ggml_sycl_malloc_device(size, *stream, GGML_SYCL_MEM_BUFFER)));
        if (!buf) {
            char err_buf[1024];
            snprintf(err_buf, 1023, "%s: can't allocate %zu Bytes of memory on device\n", __func__, size);
            throw std::runtime_error(err_buf);
        }
        // set padding to 0 to avoid possible NaN values
        if (size > original_size) {
            /*
            DPCT1009:209: SYCL uses exceptions to report errors and does not use
            the error codes. The original code was commented out and a warning
            string was inserted. You need to rewrite this code.
            */
            SYCL_CHECK(CHECK_TRY_ERROR(
                (*stream)
                    .memset(buf + original_size, 0, size - original_size)
                    .wait()));
        }

        extra->data_device[i] = buf;

        for (int64_t is = 0; is < GGML_SYCL_MAX_STREAMS; ++is) {
            /*
            DPCT1009:210: SYCL uses exceptions to report errors and does not use
            the error codes. The original code was commented out and a warning
            string was inserted. You need to rewrite this code.
            */
            SYCL_CHECK(
                CHECK_TRY_ERROR(extra->events[i][is] = new sycl::event()));
        }
    }
    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void
ggml_backend_sycl_split_buffer_set_tensor(ggml_backend_buffer_t buffer,
                                          ggml_tensor *tensor, const void *data,
                                          size_t offset, size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        const char * buf_host = (const char *)data + offset_split;
        /*
        DPCT1009:211: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memcpy(extra->data_device[i], buf_host, original_size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void
ggml_backend_sycl_split_buffer_get_tensor(ggml_backend_buffer_t buffer,
                                          const ggml_tensor *tensor, void *data,
                                          size_t offset, size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));

    ggml_backend_sycl_split_buffer_context * ctx = (ggml_backend_sycl_split_buffer_context *)buffer->context;
    ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        char * buf_host = (char *)data + offset_split;
        /*
        DPCT1009:212: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        ggml_sycl_set_device(i);
        const queue_ptr stream = ctx->streams[i];
        SYCL_CHECK(CHECK_TRY_ERROR(
            (*stream)
                .memcpy(buf_host, extra->data_device[i], original_size)
                .wait()));
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static struct ggml_backend_buffer_i ggml_backend_sycl_split_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_sycl_split_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_sycl_split_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_sycl_split_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_sycl_split_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_sycl_split_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_sycl_split_buffer_clear,
    /* .reset           = */ NULL,
    /* .set_tensor_n    = */ NULL,
    /* .get_tensor_n    = */ NULL,
    /* .cpy_tensor_n    = */ NULL,
};

// sycl split buffer type

static const char * ggml_backend_sycl_split_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    return GGML_SYCL_NAME "_Split";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buffer_is_sycl_split(ggml_backend_buffer_t buffer) {
   return buffer->buft->iface.get_name == ggml_backend_sycl_split_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_sycl_split_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // since we don't know the exact split after rounding, we cannot allocate the device buffers at this point
    // instead, we allocate them for each tensor separately in init_tensor
    // however, the size still represents the maximum cumulative size of all the device buffers after the tensors are allocated,
    // as returned by get_alloc_size. this limit is enforced during tensor allocation by ggml-alloc, so it must be correct.
    ggml_backend_sycl_split_buffer_context * ctx = new ggml_backend_sycl_split_buffer_context();

    return ggml_backend_buffer_init(buft, ggml_backend_sycl_split_buffer_interface, ctx, size);
}

static size_t ggml_backend_sycl_split_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return SYCL_BUFFER_ALIGNMENT;
    GGML_UNUSED(buft);
}

static size_t ggml_backend_sycl_split_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_sycl_split_buffer_type_context * ctx = (ggml_backend_sycl_split_buffer_type_context *)buft->context;

    size_t total_size = 0;

    const int64_t ne0 = tensor->ne[0];

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, ctx->tensor_split, i);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        total_size += ggml_nbytes_split(tensor, nrows_split);

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            total_size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return total_size;
}

static bool ggml_backend_sycl_split_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static ggml_backend_buffer_type_i ggml_backend_sycl_split_buffer_type_interface = {
    /* .get_name            = */ ggml_backend_sycl_split_buffer_type_get_name,
    /* .alloc_buffer        = */ ggml_backend_sycl_split_buffer_type_alloc_buffer,
    /* .alloc_buffer_n      = */ NULL,
    /* .get_alignment       = */ ggml_backend_sycl_split_buffer_type_get_alignment,
    /* .get_max_size        = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size      = */ ggml_backend_sycl_split_buffer_type_get_alloc_size,
    /* .get_alloc_size_n    = */ NULL,
    /* .is_host             = */ ggml_backend_sycl_split_buffer_type_is_host,
};

ggml_backend_buffer_type_t ggml_backend_sycl_split_buffer_type(int main_device, const float * tensor_split) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_split_buffer_type\n");

    GGML_UNUSED(main_device);

    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    ggml_check_sycl();
    // FIXME: this is not thread safe
    static std::map<std::array<float, GGML_SYCL_MAX_DEVICES>, struct ggml_backend_buffer_type> buft_map;

    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split_arr = {};

    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + GGML_SYCL_MAX_DEVICES, [](float x) { return x == 0.0f; });
    if (all_zero) {
        tensor_split_arr = ggml_sycl_info().default_tensor_split;
    } else {
        float split_sum = 0.0f;
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            tensor_split_arr[i] = split_sum;
            split_sum += tensor_split[i];
        }
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            tensor_split_arr[i] /= split_sum;
        }
    }

    auto it = buft_map.find(tensor_split_arr);
    if (it != buft_map.end()) {
        return &it->second;
    }

    struct ggml_backend_buffer_type buft {
        /* .iface   = */ ggml_backend_sycl_split_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), 0),
        /* .context = */ new ggml_backend_sycl_split_buffer_type_context{tensor_split_arr},
    };

    auto result = buft_map.emplace(tensor_split_arr, buft);
    return &result.first->second;
}

// host buffer type

struct ggml_backend_sycl_device_context {
    int device;
    std::string name;
    std::string description;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_sycl_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_SYCL_NAME "_Host";

    GGML_UNUSED(buft);
}

static int ggml_backend_sycl_host_buffer_type_device(ggml_backend_buffer_type_t buft) {
    return static_cast<const ggml_backend_sycl_device_context *>(buft->device->context)->device;
}

//host pinned memory
static void * ggml_backend_sycl_host_malloc(int device, size_t size) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_host_malloc of size %.2f MiB on device %d\n", size / 1024.0 / 1024.0, device);
    void * ptr = nullptr;
    try {
        ggml_check_sycl();
        // USM host memory is page-locked and device-accessible by construction
        auto & q = dpct::dev_mgr::instance().get_device(device).default_queue();
        ptr = sycl::malloc_host(size, q, sycl::property_list{});
    } catch (...) {
        ptr = nullptr;
    }
    if (ptr == nullptr) {
        GGML_LOG_WARN("%s: failed to allocate %.2f MiB of pinned memory\n", __func__,
                size / 1024.0 / 1024.0);
    }

    return ptr;
}

static void ggml_backend_sycl_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    if (buffer->context == nullptr) {
        return;
    }
    if (g_ggml_sycl_enable_host_pinned_mem) {
        const int device = ggml_backend_sycl_host_buffer_type_device(buffer->buft);
        auto & q = dpct::dev_mgr::instance().get_device(device).default_queue();
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(buffer->context, q)));
    } else {
        free_aligned_mem_host((void *) buffer->context);
    }
}

static ggml_backend_buffer_t ggml_backend_sycl_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    void * ptr = g_ggml_sycl_enable_host_pinned_mem ?
                     ggml_backend_sycl_host_malloc(ggml_backend_sycl_host_buffer_type_device(buft), size) :
                     aligned_malloc_host(TENSOR_ALIGNMENT, size);
    if (ptr == nullptr) {
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    // FIXME: this is a hack to avoid having to implement a new buffer type
    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_sycl_host_buffer_free_buffer;

    return buffer;
}

static size_t ggml_backend_sycl_host_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {

    if (g_ggml_sycl_enable_host_pinned_mem) {
        const int device = ggml_backend_sycl_host_buffer_type_device(buft);
        size_t max_alloc_size = dpct::dev_mgr::instance().get_device(device).get_max_mem_alloc_size();
        if (g_ggml_sycl_host_pinned_mem_2g) {
            return std::min(max_alloc_size, (size_t) 2LL*1024*1024*1024);
        } else {
            return max_alloc_size;
        }
    } else {
        return SIZE_MAX;
    }
}

static ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type_for_device(int device) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_host_buffer_type_for_device on device %d\n", device);

    // the vector is never resized after this, so the returned pointers stay valid
    static std::vector<ggml_backend_buffer_type> buffer_types_host = [] {
        std::vector<ggml_backend_buffer_type> bufts(ggml_backend_sycl_get_device_count());
        for (size_t i = 0; i < bufts.size(); i++) {
            bufts[i] = {
                /* .iface    = */ {
                    /* .get_name            = */ ggml_backend_sycl_host_buffer_type_name,
                    /* .alloc_buffer        = */ ggml_backend_sycl_host_buffer_type_alloc_buffer,
                    /* .alloc_buffer_n      = */ NULL,
                    /* .get_alignment       = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
                    /* .get_max_size        = */ ggml_backend_sycl_host_buffer_type_get_max_size,
                    /* .get_alloc_size      = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
                    /* .get_alloc_size_n    = */ NULL,
                    /* .is_host             = */ ggml_backend_cpu_buffer_type()->iface.is_host,
                },
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), i),
                /* .context  = */ nullptr,
            };
        }
        return bufts;
    }();

    GGML_ASSERT(device >= 0 && device < (int) buffer_types_host.size());

    return &buffer_types_host[device];
}

// TODO: this function is unused and is a temporary hack to avoid breaking changes
ggml_backend_buffer_type_t ggml_backend_sycl_host_buffer_type() {
    return ggml_backend_sycl_host_buffer_type_for_device(0);
}

// buffer pool for sycl (legacy)
static std::atomic<uint64_t> ggml_sycl_pool_free_events{0};
// arc/pool-margin: f16 bytes each card holds dequantized ahead (GGML_SYCL_TP_P2P_OVL_PRE), for the GGML_SYCL_POOL_STATS line
static std::atomic<int64_t> g_sycl_tp_predq_bytes[GGML_SYCL_MAX_DEVICES];
static thread_local const ggml_tensor * g_sycl_cur_node = nullptr;   // node in ggml_sycl_compute_forward (pool trace)

static void ggml_sycl_pool_trace(const char * pool, int device, size_t request, size_t grow, size_t total) {
    static const long long min_mib = [] { const char * e = getenv("GGML_SYCL_POOL_TRACE"); return e ? atoll(e) : -1LL; }();
    if (min_mib < 0 || (long long) (grow >> 20) < min_mib) {
        return;
    }
    const ggml_tensor * n = g_sycl_cur_node;
    fprintf(stderr, "[sycl] POOL_TRACE %s[%d] +%zu MiB (total %zu MiB) for %zu B in %s %s [%lld,%lld,%lld] src0 %s [%lld,%lld,%lld] src1 [%lld,%lld,%lld]\n",
            pool, device, grow >> 20, total >> 20, request, n ? n->name : "-", n ? ggml_op_desc(n) : "-",
            n ? (long long) n->ne[0] : 0LL, n ? (long long) n->ne[1] : 0LL, n ? (long long) n->ne[2] : 0LL,
            n && n->src[0] ? ggml_type_name(n->src[0]->type) : "-", n && n->src[0] ? (long long) n->src[0]->ne[0] : 0LL,
            n && n->src[0] ? (long long) n->src[0]->ne[1] : 0LL, n && n->src[0] ? (long long) n->src[0]->ne[2] : 0LL,
            n && n->src[1] ? (long long) n->src[1]->ne[0] : 0LL, n && n->src[1] ? (long long) n->src[1]->ne[1] : 0LL,
            n && n->src[1] ? (long long) n->src[1]->ne[2] : 0LL);
}

struct ggml_sycl_pool_leg : public ggml_sycl_pool {
    static const int MAX_SYCL_BUFFERS = 256;

    int device;
    queue_ptr qptr;
    struct ggml_sycl_buffer {
        void * ptr = nullptr;
        size_t size = 0;
    };

    ggml_sycl_buffer buffer_pool[MAX_SYCL_BUFFERS] = {};
    size_t pool_size = 0;

    explicit ggml_sycl_pool_leg(queue_ptr qptr_, int device_) : device(device_), qptr(qptr_) {}

    ~ggml_sycl_pool_leg() {
#ifdef DEBUG_SYCL_POOL
        int    n_cached    = 0;
        size_t bytes_cached = 0;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            if (buffer_pool[i].ptr != nullptr) {
                ++n_cached;
                bytes_cached += buffer_pool[i].size;
            }
        }
        GGML_LOG_INFO("%s: %d buffers, cached = %.2f MiB\n", __func__,
                      n_cached, bytes_cached / 1024.0 / 1024.0);
        const auto slots = format_slots_in_alloc_order();
        if (!slots.empty()) {
            GGML_LOG_INFO("%s: slots MiB: %s\n", __func__, slots.c_str());
        }
#endif

        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(b.ptr, *qptr)));
                pool_size -= b.size;
            }
        }
        GGML_ASSERT(pool_size == 0);
    }

#ifdef DEBUG_SYCL_POOL
    std::string format_slots_in_alloc_order() const {
        std::string line;
        char buf[32];
        bool first = true;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            if (buffer_pool[i].ptr == nullptr) {
                continue;
            }
            if (!first) {
                line += '/';
            }
            first = false;
            snprintf(buf, sizeof(buf), "%.2f", buffer_pool[i].size / 1024.0 / 1024.0);
            line += buf;
        }
        return line;
    }
#endif

    void * alloc(size_t size, size_t * actual_size) override {
#ifdef DEBUG_sycl_MALLOC
        int nnz = 0;
        size_t max_size = 0;
#endif
        size_t best_diff = 1ull << 36;
        int ibest = -1;
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer& b = buffer_pool[i];
            if (b.ptr != nullptr) {
#ifdef DEBUG_sycl_MALLOC
                ++nnz;
                if (b.size > max_size) max_size = b.size;
#endif
                if (b.size >= size) {
                    size_t diff = b.size - size;
                    if (diff < best_diff) {
                        best_diff = diff;
                        ibest = i;
                        if (!best_diff) {
                            void * ptr = b.ptr;
                            *actual_size = b.size;
                            b.ptr = nullptr;
                            b.size = 0;
                            return ptr;
                        }
                    }
                }
            }
        }
        if (ibest >= 0) {
            ggml_sycl_buffer& b = buffer_pool[ibest];
            void * ptr = b.ptr;
            *actual_size = b.size;
            b.ptr = nullptr;
            b.size = 0;
            return ptr;
        }
        {
            // fa27-up19: GGML_SYCL_POOL_TRIM=<MiB> (0 = off). No free buffer fits this request, so every free buffer is
            // smaller than it. A scratch size that grows with the context depth (prompt attention) otherwise leaves a
            // staircase of outgrown buffers behind: 20 buffers of 41..75 MiB = 1 GB per card after 220K tokens (14 Nov
            // pool fill). Free the outgrown ones of at least <MiB> before allocating the new one. Kernels submitted
            // earlier may still read a buffer that went back to the pool, so the queue is drained first.
            static const size_t trim_min = [] { const char * e = getenv("GGML_SYCL_POOL_TRIM"); return e ? (size_t) atoll(e) * 1048576 : (size_t) 0; }();
            if (trim_min > 0) {
                bool drained = false;
                for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
                    ggml_sycl_buffer & b = buffer_pool[i];
                    if (b.ptr != nullptr && b.size >= trim_min) {
                        if (!drained) {
                            SYCL_CHECK(CHECK_TRY_ERROR(qptr->wait()));
                            drained = true;
                        }
                        ggml_sycl_pool_free_events.fetch_add(1);
                        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(b.ptr, *qptr)));
                        pool_size -= b.size;
                        b.ptr  = nullptr;
                        b.size = 0;
                    }
                }
            }
        }
        void * ptr;
        size_t look_ahead_size = (size_t) (1.05 * size);

        SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *)ggml_sycl_malloc_device(look_ahead_size, *qptr, GGML_SYCL_MEM_POOL_LEG)));
        if (!ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on device/GPU\n", __func__, look_ahead_size);
            return nullptr;
        }

        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
        {
            // fa27-up19: GGML_SYCL_POOL_STATS=1 prints every new device allocation of the scratch pool with the free
            // buffers it could not use (which op sizes make the pool grow)
            static const bool pool_stats = [] { const char * e = getenv("GGML_SYCL_POOL_STATS"); return e && atoi(e) != 0; }();
            if (pool_stats) {
                std::string held;
                char        buf[32];
                int         nfree = 0;
                for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
                    if (buffer_pool[i].ptr != nullptr) {
                        snprintf(buf, sizeof(buf), "%s%.0f", nfree ? "/" : "", buffer_pool[i].size / 1048576.0);
                        held += buf;
                        ++nfree;
                    }
                }
                fprintf(stderr, "[sycl-pool] dev %d: new %.1f MiB, pool now %.0f MiB; %d free buffers too small: %s; dequantized ahead %.1f MiB\n", device,
                        look_ahead_size / 1048576.0, pool_size / 1048576.0, nfree, held.c_str(),
                        (device >= 0 && device < GGML_SYCL_MAX_DEVICES ? g_sycl_tp_predq_bytes[device].load() : 0) / 1048576.0);
            }
        }
        ggml_sycl_pool_trace("pool_leg", device, size, look_ahead_size, pool_size);

#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_DEBUG("%s[%d]: %d buffers, max_size = %u MB, pool_size = %u MB, requested %u MB\n", __func__, id, nnz,
                (uint32_t)(max_size/1024/1024), (uint32_t)(g_sycl_pool_size[id]/1024/1024), (uint32_t)(size/1024/1024));
#endif

        // GGML_SYCL_DEBUG("ggml_sycl_pool_malloc_leg look_ahead_size=%zu, return %p\n", look_ahead_size, ptr);
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        for (int i = 0; i < MAX_SYCL_BUFFERS; ++i) {
            ggml_sycl_buffer& b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr = ptr;
                b.size = size;
                return;
            }
        }
        GGML_LOG_WARN("WARNING: sycl buffer pool full, increase MAX_sycl_BUFFERS\n");
        ggml_sycl_pool_free_events.fetch_add(1);   // cached command graphs may hold this pointer (GGML_SYCL_GRAPH_CACHE)
        SYCL_CHECK(CHECK_TRY_ERROR(ggml_sycl_free_device(ptr, *qptr)));
        pool_size -= size;
    }
};

// pool with virtual memory management
#if defined(GGML_SYCL_SUPPORT_VMM)
struct ggml_sycl_pool_vmm : public ggml_sycl_pool {
    static const size_t SYCL_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int           device;
    sycl::context ctx;
    sycl::device  dev;

    uintptr_t pool_addr = 0;
    size_t    pool_used = 0;
    size_t    pool_size = 0;
    size_t    granularity;

    // physical_mem owns the commits (unlike cuMemMap)
    struct mapping {
        sycl::ext::oneapi::experimental::physical_mem phys;
        void * map_ptr;
    };
    std::vector<mapping> mappings;

    explicit ggml_sycl_pool_vmm(queue_ptr qptr_, int device_) :
        device(device_),
        ctx(qptr_->get_context()),
        dev(qptr_->get_device()),
        granularity(ggml_sycl_info().devices[device_].vmm_granularity) {
    }

    ~ggml_sycl_pool_vmm() {
        if (pool_addr == 0) {
            return;
        }

        // Per spec, unmap must (a) match the exact (ptr, size) of an earlier
        // physical_mem::map() call and (b) precede destruction of the
        // physical_mem objects (their dtors won't unmap).
        for (auto & m : mappings) {
            SYCL_CHECK(CHECK_TRY_ERROR(sycl::ext::oneapi::experimental::unmap(
                m.map_ptr, m.phys.size(), ctx)));
        }
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::ext::oneapi::experimental::free_virtual_mem(
            pool_addr, SYCL_POOL_VMM_MAX_SIZE, ctx)));
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        size = GGML_PAD(size, SYCL_BUFFER_ALIGNMENT);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = GGML_PAD(size - avail, granularity);

            GGML_ASSERT(pool_size + reserve_size <= SYCL_POOL_VMM_MAX_SIZE);

            ggml_sycl_pool_trace("pool_vmm", device, size, reserve_size, pool_size + reserve_size);
            if (ggml_sycl_memtrace_enabled()) {
                GGML_LOG_INFO(GGML_SYCL_MEMTRACE_TAG " pool_vmm[%d] committing %5zu MiB (pool %5zu -> %5zu MiB)\n",
                              device, reserve_size / (1024 * 1024), pool_size / (1024 * 1024),
                              (pool_size + reserve_size) / (1024 * 1024));
                if (const ggml_tensor * n = g_sycl_cur_node) {
                    GGML_LOG_INFO(GGML_SYCL_MEMTRACE_TAG " pool_vmm[%d] request %zu B in node %s %s [%lld,%lld,%lld] src0 %s [%lld,%lld,%lld] src1 [%lld,%lld,%lld]\n",
                                  device, size, n->name, ggml_op_desc(n), (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2],
                                  n->src[0] ? ggml_type_name(n->src[0]->type) : "-", n->src[0] ? (long long) n->src[0]->ne[0] : 0LL,
                                  n->src[0] ? (long long) n->src[0]->ne[1] : 0LL, n->src[0] ? (long long) n->src[0]->ne[2] : 0LL,
                                  n->src[1] ? (long long) n->src[1]->ne[0] : 0LL, n->src[1] ? (long long) n->src[1]->ne[1] : 0LL,
                                  n->src[1] ? (long long) n->src[1]->ne[2] : 0LL);
                }
                ggml_sycl_memtrace_report("before pool_vmm commit");
            }

            // allocate more physical memory
            std::optional<sycl::ext::oneapi::experimental::physical_mem> phys;
            SYCL_CHECK(CHECK_TRY_ERROR(phys.emplace(dev, ctx, reserve_size)));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                SYCL_CHECK(CHECK_TRY_ERROR(
                    pool_addr = sycl::ext::oneapi::experimental::reserve_virtual_mem(
                        SYCL_POOL_VMM_MAX_SIZE, ctx)));
            }

            // map at the end of the pool
            void * map_ptr = nullptr;
            SYCL_CHECK(CHECK_TRY_ERROR(
                map_ptr = phys->map(pool_addr + pool_size, reserve_size,
                                    sycl::ext::oneapi::experimental::address_access_mode::read_write)));

            // stash these so we could unmap this exact range in dtor
            mappings.push_back({
                std::move(*phys),
                map_ptr,
            });

            // add to the pool
            pool_size += reserve_size;
            ggml_sycl_memtrace_add(GGML_SYCL_MEM_POOL_VMM, map_ptr, reserve_size);

#ifdef DEBUG_SYCL_MALLOC
            GGML_LOG_INFO("sycl pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
                          device, (unsigned long long) (pool_size/1024/1024),
                          (unsigned long long) (reserve_size/1024/1024));
#endif
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = reinterpret_cast<void *>(pool_addr + pool_used);
        *actual_size = size;
        pool_used += size;

#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_INFO("sycl pool[%d]: allocated %llu bytes at %p\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_SYCL_MALLOC
        GGML_LOG_INFO("sycl pool[%d]: freed %llu bytes at %p\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == reinterpret_cast<void *>(pool_addr + pool_used));
    }
};
#endif // defined(GGML_SYCL_SUPPORT_VMM)

struct ggml_sycl_pool_host : public ggml_sycl_pool {
    queue_ptr qptr;
    int       device;

    struct ggml_sycl_buffer {
        void * ptr  = nullptr;
        size_t size = 0;
    };

    // Set arbitrarly to 64
    static constexpr int          MAX_POOL_SIZE{ 64 };
    std::vector<ggml_sycl_buffer> buffer_pool = std::vector<ggml_sycl_buffer>(MAX_POOL_SIZE);
    size_t                        pool_size   = 0;
    int                           counter     = 0;

    explicit ggml_sycl_pool_host(queue_ptr qptr_, int device_) : qptr(qptr_), device(device_) {}

    ~ggml_sycl_pool_host() {
        for (int i = 0; i < MAX_POOL_SIZE; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr != nullptr) {
                SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(b.ptr, *qptr)));
                b.ptr = nullptr;
                pool_size -= b.size;
                b.size = 0;
            }
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        if (counter == MAX_POOL_SIZE) {
            // the pool wrapped around, no slot is reserved for this allocation
            void * ptr = nullptr;
            SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *) sycl::malloc_host(size, *qptr)));
            if (!ptr) {
                GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
                return nullptr;
            }
            pool_size    += size;
            *actual_size = size;
            counter      = 0;
            return ptr;
        }
        ggml_sycl_buffer & b = buffer_pool[counter];
        ++counter;

        if (b.ptr != nullptr) {
            if (b.size >= size) {
                // hand out the cached buffer, free() puts it back into the pool
                void * ptr = b.ptr;
                *actual_size = b.size;
                b.ptr = nullptr;
                b.size = 0;
                return ptr;
            }
            // the cached buffer is too small, replace it
            SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(b.ptr, *qptr)));
            pool_size -= b.size;
            b.ptr = nullptr;
            b.size = 0;
        }

        void * ptr;
        SYCL_CHECK(CHECK_TRY_ERROR(ptr = (void *) sycl::malloc_host(size, *qptr)));
        if (!ptr) {
            GGML_LOG_ERROR("%s: can't allocate %zu Bytes of memory on host\n", __func__, size);
            return nullptr;
        }
        pool_size    += size;
        *actual_size = size;
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        // if the pool is not completed add the pointer to it in place of the first nullptr found.
        // Otherwise free the buffer, all slots are cached.
        for (int i = 0; i < MAX_POOL_SIZE; ++i) {
            ggml_sycl_buffer & b = buffer_pool[i];
            if (b.ptr == nullptr) {
                b.ptr  = ptr;
                b.size = size;
                return;
            }
        }
        SYCL_CHECK(CHECK_TRY_ERROR(sycl::free(ptr, *qptr)));
        pool_size -= size;
    }
};

std::unique_ptr<ggml_sycl_pool> ggml_backend_sycl_context::new_pool_for_host(queue_ptr qptr, int device) {
    // return pool for the host to speed up memory management
    return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_host(qptr, device));
}

std::unique_ptr<ggml_sycl_pool> ggml_backend_sycl_context::new_pool_for_device(queue_ptr qptr, int device) {
#if defined(GGML_SYCL_SUPPORT_VMM)
    if (g_ggml_sycl_enable_vmm && ggml_sycl_info().devices[device].vmm) {
        return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_vmm(qptr, device));
    }
#endif // defined(GGML_SYCL_SUPPORT_VMM)
    return std::unique_ptr<ggml_sycl_pool>(new ggml_sycl_pool_leg(qptr, device));
}

/// kernels
typedef void (*ggml_sycl_op_mul_mat_t)(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr &stream);



static void mul_mat_p021_f16_f32(
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst,
    const int ncols_x, const int nrows_x, const int nchannels_x, const int nchannels_y,
    const sycl::nd_item<3> &item_ct1) {

    const sycl::half *x = (const sycl::half *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                      item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);
    const int channel_x = channel / (nchannels_y / nchannels_x);

    const int nrows_y = ncols_x;
    const int nrows_dst = nrows_x;
    const int row_dst = row_x;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x;
         col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);

        if (col_x >= ncols_x) {
            break;
        }

        // x is transposed and permuted
        const int ix = row_x*nchannels_x*ncols_x + channel_x*ncols_x + col_x;
        const float xi =
            sycl::vec<sycl::half, 1>(x[ix])
                .convert<float, sycl::rounding_mode::automatic>()[0];

        const int row_y = col_x;


        // y is not transposed but permuted
        const int iy = channel*nrows_y + row_y;

        tmp += xi * y[iy];
    }

    // dst is not transposed and not permuted
    const int idst = channel*nrows_dst + row_dst;

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}

static void mul_mat_vec_nc_f16_f32( // nc == non-contiguous
    const void * __restrict__ vx, const float * __restrict__ y, float * __restrict__ dst, const int ncols_x, const int nrows_x,
    const int row_stride_x, const int channel_stride_x,const int channel_stride_y, const int channel_x_divisor,
    const sycl::nd_item<3> &item_ct1) {

    const sycl::half *x = (const sycl::half *)vx;

    const int row_x = item_ct1.get_local_range(1) * item_ct1.get_group(1) +
                      item_ct1.get_local_id(1);
    const int channel = item_ct1.get_local_range(0) * item_ct1.get_group(0) +
                        item_ct1.get_local_id(0);
    const int channel_x = channel / channel_x_divisor;

    const int nrows_dst = nrows_x;
    const int row_dst   = row_x;

    const int idst = channel*nrows_dst + row_dst;

    float tmp = 0.0f;

    for (int col_x0 = 0; col_x0 < ncols_x;
         col_x0 += item_ct1.get_local_range(2)) {
        const int col_x = col_x0 + item_ct1.get_local_id(2);

        if (col_x >= ncols_x) {
            break;
        }

        const int row_y = col_x;

        const int ix = channel_x*channel_stride_x + row_x*row_stride_x + col_x;
        const int iy = channel * channel_stride_y + row_y;

        const float xi =
            sycl::vec<sycl::half, 1>(x[ix])
                .convert<float, sycl::rounding_mode::automatic>()[0];

        tmp += xi * y[iy];
    }

    // sum up partial sums and write back result
#pragma unroll
    for (int mask = WARP_SIZE / 2; mask > 0; mask >>= 1) {
        tmp +=
            dpct::permute_sub_group_by_xor(item_ct1.get_sub_group(), tmp, mask);
    }

    if (item_ct1.get_local_id(2) == 0) {
        dst[idst] = tmp;
    }
}

static void k_sum_rows_f32(const float * x, float * dst, const int ncols,
                           const sycl::nd_item<3> &item_ct1) {
    const int row = item_ct1.get_group(1);
    const int col = item_ct1.get_local_id(2);

    float sum = 0.0f;
    for (int i = col; i < ncols; i += item_ct1.get_local_range(2)) {
        sum += x[row * ncols + i];
    }

    sum = warp_reduce_sum(sum, item_ct1);

    if (col == 0) {
        dst[row] = sum;
    }
}


template<typename T>
static inline void ggml_sycl_swap(T & a, T & b) {
    T tmp = a;
    a = b;
    b = tmp;
}

template <ggml_sort_order order>
__dpct_inline__ static void
k_argsort_f32_i32(const float *x, int *dst, const int ncols, int ncols_pad,
                  const int tasks_per_thread, const sycl::nd_item<3> &item_ct1,
                  uint8_t *dpct_local) {
    // bitonic sort
    int col_index =  item_ct1.get_local_id(2);
    int row = item_ct1.get_group(1);

    for (int i = 0; i < tasks_per_thread; i++) {
        int col = col_index * tasks_per_thread + i;
        if (col >= ncols_pad) {
            return;
        }
    }

    const float * x_row = x + row * ncols;
    auto dst_row = (int *)dpct_local;

    // initialize indices
    for (int i=0;i<tasks_per_thread;i++){
        int col = col_index*tasks_per_thread+i;
        dst_row[col] = col;
    }

    item_ct1.barrier(sycl::access::fence_space::local_space);

    for (int k = 2; k <= ncols_pad; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            for (int i = 0; i < tasks_per_thread; i++) {
                int col = col_index * tasks_per_thread + i;
                int ixj = col ^ j;
                if (ixj > col) {
                    if ((col & k) == 0) {
                        if (dst_row[col] >= ncols ||
                            (dst_row[ixj] < ncols &&
                             (order == GGML_SORT_ORDER_ASC
                                  ? x_row[dst_row[col]] > x_row[dst_row[ixj]]
                                  : x_row[dst_row[col]] <
                                        x_row[dst_row[ixj]]))) {
                            ggml_sycl_swap(dst_row[col], dst_row[ixj]);
                        }
                    } else {
                        if (dst_row[ixj] >= ncols ||
                            (dst_row[col] < ncols &&
                             (order == GGML_SORT_ORDER_ASC
                                  ? x_row[dst_row[col]] < x_row[dst_row[ixj]]
                                  : x_row[dst_row[col]] >
                                        x_row[dst_row[ixj]]))) {
                            ggml_sycl_swap(dst_row[col], dst_row[ixj]);
                        }
                    }
                }
                item_ct1.barrier(sycl::access::fence_space::local_space);
            }
        }
    }

    // copy the result to dst without the padding
    for (int i = 0; i < tasks_per_thread; i++) {
        int col = col_index * tasks_per_thread + i;
        if (col < ncols) {
            dst[row * ncols + col] = dst_row[col];
        }
    }
}

static void scale_f32(const float * x, float * dst, const float scale, const float bias, const int k,
                      const sycl::nd_item<3> &item_ct1) {
    const int i = item_ct1.get_local_range(2) * item_ct1.get_group(2) +
                  item_ct1.get_local_id(2);

    if (i >= k) {
        return;
    }

    dst[i] = scale * x[i] + bias;
}


static void ggml_mul_mat_p021_f16_f32_sycl(const void *vx, const float *y,
                                           float *dst, const int ncols_x,
                                           const int nrows_x,
                                           const int nchannels_x,
                                           const int nchannels_y,
                                           queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_p021_f16_f32(vx, y, dst, ncols_x, nrows_x, nchannels_x,
                                     nchannels_y, item_ct1);
            });
    }
}

static void ggml_mul_mat_vec_nc_f16_f32_sycl(
    const void *vx, const float *y, float *dst, const int ncols_x,
    const int nrows_x, const int row_stride_x, const int nchannels_x,
    const int nchannels_y, const int channel_stride_x, const int channel_stride_y, queue_ptr stream) {

    const sycl::range<3> block_nums(nchannels_y, nrows_x, 1);
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    {
        dpct::has_capability_or_fail(stream->get_device(),
                                     {sycl::aspect::fp16});

        stream->parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                mul_mat_vec_nc_f16_f32(vx, y, dst, ncols_x, nrows_x,
                                       row_stride_x, channel_stride_x, channel_stride_y,
                                       nchannels_y / nchannels_x, item_ct1);
            });
    }
}



static void scale_f32_sycl(const float *x, float *dst, const float scale, const float bias,
                           const int k, queue_ptr stream) {
    const int num_blocks = (k + SYCL_SCALE_BLOCK_SIZE - 1) / SYCL_SCALE_BLOCK_SIZE;
    stream->parallel_for(
        sycl::nd_range<3>(sycl::range<3>(1, 1, num_blocks) *
                              sycl::range<3>(1, 1, SYCL_SCALE_BLOCK_SIZE),
                          sycl::range<3>(1, 1, SYCL_SCALE_BLOCK_SIZE)),
        [=](sycl::nd_item<3> item_ct1) {
            scale_f32(x, dst, scale, bias, k, item_ct1);
        });
}


static void sum_rows_f32_sycl(const float *x, float *dst, const int ncols,
                              const int nrows, queue_ptr stream) {
    const sycl::range<3> block_dims(1, 1, WARP_SIZE);
    const sycl::range<3> block_nums(1, nrows, 1);
    stream->parallel_for(sycl::nd_range<3>(block_nums * block_dims, block_dims),
                         [=](sycl::nd_item<3> item_ct1)
                             [[sycl::reqd_sub_group_size(WARP_SIZE)]] {
                                 k_sum_rows_f32(x, dst, ncols, item_ct1);
                             });
}

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static void init_argsort_indices_padded(
        int * idx,
        const int nrows,
        const int ncols_pad,
        const sycl::nd_item<1> & item_ct1) {
    const size_t gid = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols_pad;

    if (gid >= total) {
        return;
    }

    idx[gid] = (int) (gid % (size_t) ncols_pad);
}

template <ggml_sort_order order>
static void argsort_f32_i32_global_pass(const float *            x,
                                        int *                    idx,
                                        const int                ncols,
                                        const int                nrows,
                                        const int                ncols_pad,
                                        const int                j,
                                        const int                k,
                                        const sycl::nd_item<1> & item_ct1) {
    const size_t gid   = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols_pad;

    if (gid >= total) {
        return;
    }

    const int row = (int) (gid / (size_t) ncols_pad);
    const int col = (int) (gid % (size_t) ncols_pad);
    const int ixj = col ^ j;

    if (ixj <= col || ixj >= ncols_pad) {
        return;
    }

    const size_t base  = (size_t) row * (size_t) ncols_pad;
    const size_t pos_a = base + (size_t) col;
    const size_t pos_b = base + (size_t) ixj;

    const int a = idx[pos_a];
    const int b = idx[pos_b];

    bool do_swap = false;

    if ((col & k) == 0) {
        if (a >= ncols ||
            (b < ncols &&
             (order == GGML_SORT_ORDER_ASC ?
                  x[(size_t) row * (size_t) ncols + (size_t) a] > x[(size_t) row * (size_t) ncols + (size_t) b] :
                  x[(size_t) row * (size_t) ncols + (size_t) a] < x[(size_t) row * (size_t) ncols + (size_t) b]))) {
            do_swap = true;
        }
    } else {
        if (b >= ncols ||
            (a < ncols &&
             (order == GGML_SORT_ORDER_ASC ?
                  x[(size_t) row * (size_t) ncols + (size_t) a] < x[(size_t) row * (size_t) ncols + (size_t) b] :
                  x[(size_t) row * (size_t) ncols + (size_t) a] > x[(size_t) row * (size_t) ncols + (size_t) b]))) {
            do_swap = true;
        }
    }

    if (do_swap) {
        idx[pos_a] = b;
        idx[pos_b] = a;
    }
}

static void copy_argsort_indices_unpadded(const int *              idx_padded,
                                          int *                    dst,
                                          const int                nrows,
                                          const int                ncols,
                                          const int                ncols_pad,
                                          const sycl::nd_item<1> & item_ct1) {
    const size_t gid   = item_ct1.get_local_range(0) * item_ct1.get_group(0) + item_ct1.get_local_id(0);
    const size_t total = (size_t) nrows * (size_t) ncols;

    if (gid >= total) {
        return;
    }

    const int row = (int) (gid / (size_t) ncols);
    const int col = (int) (gid % (size_t) ncols);

    dst[(size_t) row * (size_t) ncols + (size_t) col] = idx_padded[(size_t) row * (size_t) ncols_pad + (size_t) col];
}

static void argsort_f32_i32_sycl(const float *x, int *dst, const int ncols,
                                 const int nrows, ggml_sort_order order,
                                 queue_ptr stream, int device, ggml_sycl_pool & pool) {
    // bitonic sort requires ncols to be power of 2
    const int ncols_pad = next_power_of_2(ncols);
    const size_t shared_mem = (size_t) ncols_pad * sizeof(int);
    const size_t smpbo = ggml_sycl_info().devices[device].smpbo;

    if (shared_mem > smpbo) {
        ggml_sycl_pool_alloc<int> idx_padded_alloc(pool, (size_t) nrows * (size_t) ncols_pad);
        int *                     idx_padded = idx_padded_alloc.get();

        constexpr size_t block_size     = 256;
        const size_t     total_padded   = (size_t) nrows * (size_t) ncols_pad;
        const size_t     nblocks_padded = (total_padded + block_size - 1) / block_size;

        stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
            [=](sycl::nd_item<1> item_ct1) { init_argsort_indices_padded(idx_padded, nrows, ncols_pad, item_ct1); });

        for (int k = 2; k <= ncols_pad; k *= 2) {
            for (int j = k / 2; j > 0; j /= 2) {
                if (order == GGML_SORT_ORDER_ASC) {
                    stream->parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
                        [=](sycl::nd_item<1> item_ct1) {
                            argsort_f32_i32_global_pass<GGML_SORT_ORDER_ASC>(x, idx_padded, ncols, nrows, ncols_pad, j,
                                                                             k, item_ct1);
                        });
                } else if (order == GGML_SORT_ORDER_DESC) {
                    stream->parallel_for(
                        sycl::nd_range<1>(sycl::range<1>(nblocks_padded * block_size), sycl::range<1>(block_size)),
                        [=](sycl::nd_item<1> item_ct1) {
                            argsort_f32_i32_global_pass<GGML_SORT_ORDER_DESC>(x, idx_padded, ncols, nrows, ncols_pad, j,
                                                                              k, item_ct1);
                        });
                } else {
                    GGML_ABORT("invalid sort order");
                }
            }
        }

        const size_t total   = (size_t) nrows * (size_t) ncols;
        const size_t nblocks = (total + block_size - 1) / block_size;
        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>(nblocks * block_size), sycl::range<1>(block_size)),
                             [=](sycl::nd_item<1> item_ct1) {
                                 copy_argsort_indices_unpadded(idx_padded, dst, nrows, ncols, ncols_pad, item_ct1);
                             });

        return;
    }

    int nth = 1;
    int max_block_size = ggml_sycl_info().max_work_group_sizes[device];
    while (nth < ncols_pad && nth < max_block_size)
        nth *= 2;
    if (nth > max_block_size)
        nth = max_block_size;

    const int tasks_per_thread = ncols_pad / nth;

    const sycl::range<3> block_dims(1, 1, nth);
    const sycl::range<3> block_nums(1, nrows, 1);

    if (order == GGML_SORT_ORDER_ASC) {
        stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(shared_mem), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) {
                    k_argsort_f32_i32<GGML_SORT_ORDER_ASC>(
                        x, dst, ncols, ncols_pad, tasks_per_thread, item_ct1,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else if (order == GGML_SORT_ORDER_DESC) {
        stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<uint8_t, 1> dpct_local_acc_ct1(
                sycl::range<1>(shared_mem), cgh);

            cgh.parallel_for(
                sycl::nd_range<3>(block_nums * block_dims, block_dims),
                [=](sycl::nd_item<3> item_ct1) {
                    k_argsort_f32_i32<GGML_SORT_ORDER_DESC>(
                        x, dst, ncols, ncols_pad, tasks_per_thread, item_ct1,
                        dpct_local_acc_ct1
                            .get_multi_ptr<sycl::access::decorated::no>()
                            .get());
                });
        });
    } else {
        GGML_ABORT("fatal error");
    }
}

// Scan and block merge, shared by every launch shape below so a partitioned row uses the
// same insertion order as an unpartitioned one.
//
// src_map  != nullptr: report src_map[col] instead of col, so a merge pass can carry the
//                      original column index through.
// out_vals != nullptr: also emit the k winning values, for a later merge pass.
// swap01:              emit in the output order the single-pass path uses.
static void top_k_scan_merge_f32(
    const float *   src_vals,
    const int32_t * src_map,
    const int       begin,
    const int       end,
    const int       k,
    const int       block_size,
    float *         shared_vals,
    int *           shared_idx,
    float *         out_vals,
    int32_t *       out_idx,
    const bool      swap01,
    const sycl::nd_item<1> & item_ct1
) {
    const int tid = item_ct1.get_local_id(0);

    // The running top-k lives in SLM (shared local memory) rather than a private array:
    // an array indexed by a runtime position cannot be register-allocated, so a private
    // one lands in scratch, i.e. device memory, and insertion is this kernel's dominant
    // cost.
    //
    // Lane-strided (lv[i * block_size]) rather than lane-blocked (lv[i]) so a given i is
    // contiguous across lanes; a k-strided layout would put every lane of a shift step in
    // the same SLM bank.
    float * lv = shared_vals + tid;
    int * li = shared_idx + tid;

    for (int i = 0; i < k; i++) {
        lv[i * block_size] = -FLT_MAX;
        li[i * block_size] = -1;
    }

    // The k-th best, cached in a register. The reject test is taken for the large
    // majority of elements scanned, and in that case touches no memory.
    float kth = -FLT_MAX;

    for (int col = begin + tid; col < end; col += block_size) {
        float val = src_vals[col];

        if (val > kth) {
            int pos = k - 1;
            while (pos > 0 && val > lv[(pos - 1) * block_size]) {
                pos--;
            }

            for (int i = k - 1; i > pos; i--) {
                lv[i * block_size] = lv[(i - 1) * block_size];
                li[i * block_size] = li[(i - 1) * block_size];
            }
            lv[pos * block_size] = val;
            li[pos * block_size] = src_map ? src_map[col] : col;

            kth = lv[(k - 1) * block_size];
        }
    }

    item_ct1.barrier(sycl::access::fence_space::local_space);

    if (tid != 0) {
        return;
    }

    // Same treatment for the merge accumulator, past the per-lane region.
    float * fv = shared_vals + (size_t) k * block_size;
    int * fi = shared_idx + (size_t) k * block_size;

    for (int i = 0; i < k; i++) {
        fv[i] = -FLT_MAX;
        fi[i] = -1;
    }

    float fkth = -FLT_MAX;

    // Candidates are visited in the same (t, i) order as before, so tie-breaking is
    // unchanged.
    for (int t = 0; t < block_size; t++) {
        for (int i = 0; i < k; i++) {
            float val = shared_vals[i * block_size + t];

            if (val <= fkth) {
                // Lane t's list is sorted descending, so once one of its entries loses
                // to the k-th best, every later entry loses too. fkth only rises, so
                // that stays true for the rest of the merge. This turns the merge from
                // block_size*k steps into roughly block_size plus the candidates
                // accepted.
                break;
            }

            int idx = shared_idx[i * block_size + t];

            int pos = k - 1;
            while (pos > 0 && val > fv[pos - 1]) {
                pos--;
            }

            for (int j = k - 1; j > pos; j--) {
                fv[j] = fv[j - 1];
                fi[j] = fi[j - 1];
            }
            fv[pos] = val;
            fi[pos] = idx;

            fkth = fv[k - 1];
        }
    }

    if (out_vals) {
        for (int i = 0; i < k; i++) {
            out_vals[i] = fv[i];
        }
    }

    for (int i = 0; i < k; i++) {
        out_idx[i] = fi[i];
    }

    if (swap01 && k > 1) {
        int32_t temp = out_idx[0];
        out_idx[0] = out_idx[1];
        out_idx[1] = temp;
    }
}

static void top_k_f32_sycl(
    ggml_backend_sycl_context & ctx,
    const float * src,
    int32_t * dst_indices,
    const int64_t ncols,
    const int64_t nrows,
    const int k,
    dpct::queue_ptr main_stream
) {
    // A row is scanned by exactly one work-group, so a vocabulary-sized row leaves the
    // rest of the device idle. What the scan is short of is memory requests in flight,
    // not bandwidth or per-request latency, so lanes in flight is the lever: split the
    // row across independent work-groups, have each emit its partition's top-k, and
    // merge those nsplit*k candidates in a second launch.
    //
    // split_block trades parallelism against SLM residency. Its cost is
    // (split_block + 1) * k * 8 bytes of SLM per group, so at the k <= 32 ceiling 128
    // lanes need about 33 KB, which leaves a single resident group per Xe-core. Revisit
    // if the supported k ever grows.
    constexpr int split_block = 128;
    constexpr int max_splits  = 128;
    constexpr int min_cols    = 8192;

    int nsplit = 1;
    if (ncols >= min_cols) {
        // A partition is then always >= split_block = 128 columns, hence always more than
        // the k <= 32 ceiling, so no pass is ever padded with -FLT_MAX sentinels.
        const int64_t want = ncols / split_block;
        nsplit = (int) (want > max_splits ? max_splits : want);
    }

    if (nsplit > 1) {
        const int nchunk = (int) ((ncols + nsplit - 1) / nsplit);
        const size_t ncand = (size_t) nrows * nsplit * k;

        ggml_sycl_pool_alloc<float>   part_vals(ctx.pool(), ncand);
        ggml_sycl_pool_alloc<int32_t> part_idx(ctx.pool(), ncand);

        float *   pv = part_vals.get();
        int32_t * pi = part_idx.get();

        const sycl::range<1> block_dims(split_block);

        main_stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((split_block + 1) * k), cgh);
            sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((split_block + 1) * k), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nrows * nsplit) * block_dims, block_dims),
                [=](sycl::nd_item<1> item_ct1) {
                    const int grp = item_ct1.get_group(0);
                    const int row = grp / nsplit;
                    const int part = grp % nsplit;

                    const int begin = part * nchunk;
                    int end = begin + nchunk;
                    if (end > (int) ncols) {
                        end = (int) ncols;
                    }

                    top_k_scan_merge_f32(
                        src + (int64_t) row * ncols, nullptr, begin, end, k, split_block,
                        shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                        shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                        pv + (size_t) grp * k, pi + (size_t) grp * k, false, item_ct1);
                });
        });

        main_stream->submit([&](sycl::handler &cgh) {
            sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((split_block + 1) * k), cgh);
            sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((split_block + 1) * k), cgh);

            cgh.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(nrows) * block_dims, block_dims),
                [=](sycl::nd_item<1> item_ct1) {
                    const int row = item_ct1.get_group(0);
                    const size_t off = (size_t) row * nsplit * k;

                    top_k_scan_merge_f32(
                        pv + off, pi + off, 0, nsplit * k, k, split_block,
                        shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                        shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                        nullptr, dst_indices + (int64_t) row * k, true, item_ct1);
                });
        });

        return;
    }

    // Short rows: one work-item per column and k work-group argmax rounds.
    // Ties take the lower column.
    const int wg = std::max(WARP_SIZE, next_power_of_2((int) ncols));
    if (wg <= ggml_sycl_info().max_work_group_sizes[ctx.device]) {
        main_stream->parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nrows * wg), sycl::range<1>(wg)),
            [=](sycl::nd_item<1> item_ct1) {
                const int64_t row = item_ct1.get_group(0);
                const int     tid = item_ct1.get_local_id(0);
                const auto    grp = item_ct1.get_group();

                // NaN is never preferred, and every round still has a winner since k <= ncols
                const float x     = tid < ncols ? src[row * ncols + tid] : -INFINITY;
                const float val   = sycl::isnan(x) ? -INFINITY : x;
                bool        taken = tid >= ncols;
                for (int i = 0; i < k; i++) {
                    const float cand   = taken ? -INFINITY : val;
                    const float best   = sycl::reduce_over_group(grp, cand, sycl::maximum<float>());
                    const int   winner = sycl::reduce_over_group(grp, !taken && cand == best ? tid : INT_MAX,
                                                                 sycl::minimum<int>());
                    if (tid == winner) {
                        dst_indices[row * k + i] = tid;
                        taken = true;
                    }
                }
            });
        return;
    }

    const int block_size = 128;

    const sycl::range<1> block_dims(block_size);
    const sycl::range<1> grid_dims(nrows);

    main_stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float, 1> shared_vals(sycl::range<1>((block_size + 1) * k), cgh);
        sycl::local_accessor<int, 1> shared_idx(sycl::range<1>((block_size + 1) * k), cgh);

        cgh.parallel_for(
            sycl::nd_range<1>(grid_dims * block_dims, block_dims),
            [=](sycl::nd_item<1> item_ct1) {
                const int row = item_ct1.get_group(0);

                if (row >= nrows) return;

                top_k_scan_merge_f32(
                    src + (int64_t) row * ncols, nullptr, 0, (int) ncols, k, block_size,
                    shared_vals.get_multi_ptr<sycl::access::decorated::no>().get(),
                    shared_idx.get_multi_ptr<sycl::access::decorated::no>().get(),
                    nullptr, dst_indices + (int64_t) row * k, true, item_ct1);
            });
    });
}

static void argmax_f32_i32_sycl(const float *x, int *dst, const int ncols,
                               const int nrows, queue_ptr stream) {
    const sycl::range<3> block_dims(1, 1, SYCL_ARGMAX_BLOCK_SIZE);
    const sycl::range<3> block_nums(1, nrows, 1);
    const size_t shared_mem = 256 * sizeof(float);

    stream->submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float, 1> shared_data(
            sycl::range<1>(shared_mem/sizeof(float)), cgh);
        sycl::local_accessor<int, 1> shared_indices(
            sycl::range<1>(shared_mem/sizeof(float)), cgh);

        cgh.parallel_for(
            sycl::nd_range<3>(block_nums * block_dims, block_dims),
            [=](sycl::nd_item<3> item_ct1) {
                const int tid = item_ct1.get_local_id(2);
                const int row = item_ct1.get_global_id(1);

                float max_val = -INFINITY;
                int max_idx = -1;

                for (int col = tid; col < ncols; col += 256) {
                    float val = x[row * ncols + col];
                    if (val > max_val) {
                        max_val = val;
                        max_idx = col;
                    }
                }

                shared_data[tid] = max_val;
                shared_indices[tid] = max_idx;
                item_ct1.barrier(sycl::access::fence_space::local_space);

                for (int stride = 256/2; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        float val1 = shared_data[tid];
                        float val2 = shared_data[tid + stride];
                        if (val2 > val1) {
                            shared_data[tid] = val2;
                            shared_indices[tid] = shared_indices[tid + stride];
                        }
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                }


                if (tid == 0) {
                    dst[row] = shared_indices[0];
                }
            });
    });
}

// GGML_OP_ARGMAX_STRICT (see ggml_argmax_strict): one work-group per row. Every work-item reduces its columns
// (tid, tid + WG, ...) to a state (largest non-NaN value, lowest index holding it, count of that value saturated at 2,
// NaN seen); the work-group then merges the states in a fixed tree in local memory. The merge is commutative and
// associative (larger value wins; equal values add their counts and keep the smaller index; NaN flags are or-ed), so
// the result is the same for any visiting order, any work-group size and any scheduling of the work-items
#define SYCL_ARGMAX_STRICT_BLOCK_SIZE 256

static void argmax_strict_f32_i32_sycl(const float * x, int32_t * dst, const int64_t ncols, const int64_t nrows,
                                       const int64_t row_stride, queue_ptr stream) {
    constexpr int WG = SYCL_ARGMAX_STRICT_BLOCK_SIZE;

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float,   1> s_val(sycl::range<1>(WG), cgh);
        sycl::local_accessor<int32_t, 1> s_idx(sycl::range<1>(WG), cgh);
        sycl::local_accessor<int32_t, 1> s_cnt(sycl::range<1>(WG), cgh); // count (0..2) | 4 if a NaN was seen

        cgh.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(nrows * WG), sycl::range<1>(WG)),
            [=](sycl::nd_item<1> item_ct1) {
                const int     tid = item_ct1.get_local_id(0);
                const int64_t row = item_ct1.get_group(0);
                const float * xr  = x + row * row_stride;

                float   best = -INFINITY;
                int32_t idx  = INT32_MAX;
                int32_t cnt  = 0;
                int32_t nan  = 0;
                for (int64_t col = tid; col < ncols; col += WG) {
                    const float v = xr[col];
                    if (sycl::isnan(v)) {
                        nan = 4;
                    } else if (v > best) {
                        best = v;
                        idx  = (int32_t) col;
                        cnt  = 1;
                    } else if (v == best) {
                        // columns of one work-item ascend, so idx only changes from INT32_MAX (a row of -inf)
                        cnt = cnt < 2 ? cnt + 1 : 2;
                        idx = idx < (int32_t) col ? idx : (int32_t) col;
                    }
                }
                s_val[tid] = best;
                s_idx[tid] = idx;
                s_cnt[tid] = cnt | nan;
                item_ct1.barrier(sycl::access::fence_space::local_space);

                for (int stride = WG/2; stride > 0; stride >>= 1) {
                    if (tid < stride) {
                        const float   v1 = s_val[tid];
                        const float   v2 = s_val[tid + stride];
                        const int32_t i1 = s_idx[tid];
                        const int32_t i2 = s_idx[tid + stride];
                        const int32_t c1 = s_cnt[tid];
                        const int32_t c2 = s_cnt[tid + stride];
                        const int32_t nf = (c1 | c2) & 4;
                        if (v2 > v1) {
                            s_val[tid] = v2;
                            s_idx[tid] = i2;
                            s_cnt[tid] = (c2 & 3) | nf;
                        } else if (v2 == v1) {
                            const int32_t c = (c1 & 3) + (c2 & 3);
                            s_idx[tid] = i1 < i2 ? i1 : i2;
                            s_cnt[tid] = (c < 2 ? c : 2) | nf;
                        } else {
                            s_cnt[tid] = (c1 & 3) | nf;
                        }
                    }
                    item_ct1.barrier(sycl::access::fence_space::local_space);
                }

                if (tid == 0) {
                    const float   v  = s_val[0];
                    const int32_t i  = s_idx[0];
                    const int32_t c  = s_cnt[0];
                    const bool    ok = (c & 4) == 0 && (c & 3) == 1 && sycl::isfinite(v);
                    dst[row] = ok ? i : -1 - i;
                }
            });
    });
}

static dpct::err0 ggml_sycl_cpy_tensor_2d(void *dst,
                                          const struct ggml_tensor *src,
                                          int64_t i3, int64_t i2,
                                          int64_t i1_low, int64_t i1_high,
                                          queue_ptr stream) try {

    dpct::memcpy_direction kind;
    char * src_ptr;
    if (ggml_backend_buffer_is_host(src->buffer)) {
        kind = dpct::host_to_device;
        //GGML_SYCL_DEBUG("%s: Host buffer type src tensor\n", __func__);
        src_ptr = (char *) src->data;
        // GGML_SYCL_DEBUG("ggml_sycl_cpy_tensor_2d  GGML_BACKEND_TYPE_CPU src_ptr %p\n", src_ptr);
    } else if (ggml_backend_buffer_is_sycl(src->buffer)) {
        // If buffer is a SYCL buffer
        //GGML_SYCL_DEBUG("%s: SYCL buffer type src tensor\n", __func__);
        kind    = dpct::device_to_device;
        src_ptr = (char *) src->data;
    } else if (ggml_backend_buffer_is_sycl_split(src->buffer)) {
        /*
        If buffer is a SYCL split buffer
        */
        //GGML_SYCL_DEBUG("%s: Split buffer type src tensor\n", __func__);
        GGML_ASSERT(i1_low == 0 && i1_high == src->ne[1]);
        kind = dpct::device_to_device;
        ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *) src->extra;
        int id;
        SYCL_CHECK(CHECK_TRY_ERROR(
            id = get_current_device_id()));
        // GGML_SYCL_DEBUG("current device index %d\n", id);
        src_ptr = (char *) extra->data_device[id];
    } else {
        // GGML_SYCL_DEBUG("GGML_ABORT("fatal error")\n");
        GGML_ABORT("fatal error");
    }
    char * dst_ptr = (char *) dst;

    GGML_TENSOR_LOCALS_1(int64_t, ne, src, ne);
    GGML_TENSOR_LOCALS(int64_t, nb, src, nb);
    const enum ggml_type type = src->type;
    const int64_t ts = ggml_type_size(type);
    const int64_t bs = ggml_blck_size(type);
    int64_t i1_diff = i1_high - i1_low;

    const char * x = src_ptr + i1_low*nb1 + i2*nb2 + i3*nb3;
    if (nb0 == ts && nb1 == ts*ne0/bs) {
        // GGML_SYCL_DEBUG("stream->memcpy: dst_ptr=%p, x=%p, size=%lu\n", dst_ptr, x, i1_diff * nb1);
        // return CHECK_TRY_ERROR(stream->memcpy(dst_ptr, x, i1_diff * nb1));
        return CHECK_TRY_ERROR(dpct::async_dpct_memcpy(dst_ptr, x, i1_diff * nb1,
                                    kind, *stream));

    } else if (nb0 == ts) {
        return CHECK_TRY_ERROR(
            dpct::async_dpct_memcpy(dst_ptr, ts * ne0 / bs, x, nb1,
                                    ts * ne0 / bs, i1_diff, kind, *stream));
    } else {
        for (int64_t i1 = 0; i1 < i1_diff; i1++) {
            const void * rx = (const void *) ((const char *) x + i1*nb1);
            void * rd = (void *) (dst_ptr + i1*ts*ne0/bs);
            // pretend the row is a matrix with cols=1
            dpct::err0 r = CHECK_TRY_ERROR(dpct::async_dpct_memcpy(
                rd, ts / bs, rx, nb0, ts / bs, ne0, kind, *stream));
            /*
            DPCT1001:85: The statement could not be removed.
            */
            /*
            DPCT1000:86: Error handling if-stmt was detected but could not be
            rewritten.
            */
            if (r != 0) return r;
        }
        return 0;
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

#if GGML_SYCL_DNNL
// F32 GEMMs below this size (row_diff * src1_ncols * ne10) call oneMKL directly instead of oneDNN
static constexpr int64_t SYCL_F32_DNNL_MIN_GEMM_FLOPS = 256 * 256 * 256;
#endif

// arc/combine-overlap (GGML_SYCL_TP_P2P_OVL=<chunks>, off when unset): the matmul that ends a tensor-split segment is
// computed in column chunks and each chunk's partial goes around the P2P ring while the next chunk is computed. See
// the block above ggml_sycl_comm_ovl_prepare.
struct ggml_sycl_tp_ovl_plan {
    int  card   = 0;
    int  chunks = 0;
    bool stream = false;
};
static bool ggml_sycl_tp_ovl_match(const ggml_tensor * dst, const float * dst_dd, int64_t rows, int64_t ncols,
                                   ggml_sycl_tp_ovl_plan * plan);
static void ggml_sycl_tp_ovl_chunk(const ggml_sycl_tp_ovl_plan & plan, int c, int phase);
static int64_t ggml_sycl_tp_ovl_col(int64_t ncols, int c, int chunks);
static const sycl::half * ggml_sycl_tp_predq_take(int device, const void * src0, ggml_type type, size_t ne,
                                                  std::unique_ptr<ggml_sycl_pool_alloc<sycl::half>> & hold);

inline void ggml_sycl_op_mul_mat_sycl(
    ggml_backend_sycl_context & ctx,
    const ggml_tensor *src0, const ggml_tensor *src1, ggml_tensor *dst,
    const char *src0_dd_i, const float *src1_ddf_i, const char *src1_ddq_i,
    float *dst_dd_i, const int64_t row_low, const int64_t row_high,
    const int64_t src1_ncols, const int64_t src1_padded_row_size,
    const queue_ptr &stream) try {

    GGML_ASSERT(src0_dd_i  != nullptr);
    GGML_ASSERT(src1_ddf_i != nullptr);
    GGML_ASSERT(dst_dd_i   != nullptr);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne00 == ne10);

    const int64_t row_diff = row_high - row_low;

    int id;
    SYCL_CHECK(
        CHECK_TRY_ERROR(id = get_current_device_id()));

    const int64_t ne0 = dst->ne[0]; // used by MKL only
    // the main device has a larger memory buffer to hold the results from all GPUs
    // ldc == nrows of the matrix that cuBLAS writes into
    int ldc = id == ctx.device ? ne0 : row_diff; // used by MKL only

    // fa27-up17: GGML_SYCL_GEMM_F16=1 = the f16 GEMM route in an F32 build (GGML_SYCL_F16 would also switch the
    // attention kernels to f16, and that build ran out of VRAM in prompt attention with the cache pool nearly full)
    static const bool gemm_f16_env = [] { const char * e = getenv("GGML_SYCL_GEMM_F16"); return e && atoi(e) != 0; }();
#ifdef GGML_SYCL_F16
    bool use_fp16 = true;  // TODO(Yu) SYCL capability check
#else
    bool use_fp16 = gemm_f16_env;
#endif

    {
        // fa27-up16 diagnostics: range of the activations that enter the dequantize + GEMM route
        static const bool f16_stats = [] { const char * e = getenv("GGML_SYCL_F16_STATS"); return e && atoi(e) != 0; }();
        if (f16_stats && src1->type == GGML_TYPE_F32) {
            static std::atomic<float>  seen_max{ 0.0f };
            static std::atomic<size_t> seen_n{ 0 };
            const float * a  = src1_ddf_i;
            const size_t  ne = (size_t) src1_ncols * ne10;
            float         mx = 0.0f;
            {
                sycl::buffer<float, 1> mb(&mx, sycl::range<1>(1));
                stream->submit([&](sycl::handler & cgh) {
                    auto red = sycl::reduction(mb, cgh, sycl::maximum<float>());
                    cgh.parallel_for(sycl::range<1>(ne), red, [=](sycl::id<1> k, auto & m) { m.combine(sycl::fabs(a[k])); });
                });
            }
            const size_t nn  = seen_n.fetch_add(1) + 1;
            const float  old = seen_max.load();
            if (mx > old * 1.25f || nn % 20000 == 0) {
                if (mx > old) {
                    seen_max.store(mx);
                }
                fprintf(stderr, "[sycl-f16] stats: GEMM %zu (%s, %lld x %lld activations), max |activation| %.4g (largest so far %.4g)\n",
                        nn, dst->name, (long long) ne10, (long long) src1_ncols, (double) mx, (double) std::max(old, mx));
            }
        }
    }

#if GGML_SYCL_DNNL && defined(GGML_SYCL_HAS_BF16)
    // Fast path for bf16 src0
    if (src0->type == GGML_TYPE_BF16 && g_ggml_sycl_enable_dnn &&
        ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device()) && ggml_is_contiguous(src0) &&
        row_diff == src0->ne[1]) {
        using bf16_t = sycl::ext::oneapi::bfloat16;
        ggml_sycl_pool_alloc<bf16_t> src1_as_bf16(ctx.pool(), src1_ncols*ne10);
        if (src1->type != GGML_TYPE_BF16) {
            const to_bf16_sycl_t to_bf16_sycl = ggml_get_to_bf16_sycl(src1->type, dst);
            GGML_ASSERT(to_bf16_sycl != nullptr);
            to_bf16_sycl(src1_ddf_i, src1_as_bf16.get(), src1_ncols*ne10, stream);
        } else {
            stream->memcpy(src1_as_bf16.get(), src1_ddf_i, src1_ncols*ne10*sizeof(bf16_t));
        }
        DnnlGemmWrapper::row_gemm(ctx, row_diff, src1_ncols, ne10,
                                  src0_dd_i, DnnlGemmWrapper::to_dt<bf16_t>(),
                                  src1_as_bf16.get(), DnnlGemmWrapper::to_dt<bf16_t>(),
                                  dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream);
        GGML_UNUSED(dst);
        GGML_UNUSED(src1_ddq_i);
        GGML_UNUSED(src1_padded_row_size);
        return;
    }
#endif

    // dequantize inside the GEMM instead of writing the f16 weights out and reading them back; src1
    // goes in its own type, so there is no separate conversion pass. The A stage
    // decodes the weight bytes in place, so an installed persistent reorder must be
    // visible to it: pass the flag through; types without an SoA A-stage decline
    // inside and this falls through to the reorder-aware conversion route below.
    bool src0_reordered = false;
    if (const auto * src0_extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra)) {
        src0_reordered = src0_extra->optimized_feature.reorder;
    }
    if (ggml_is_quantized(src0->type) && ggml_is_contiguous(src0) && row_diff == src0->ne[1] &&
        ggml_sycl_fused_dequant_gemm(src0->type, src0_reordered, src0_dd_i, src1_ddf_i, src1->type, ggml_sycl_src1_prec(dst), dst_dd_i,
                                     row_diff, src1_ncols, ne10, ldc, ctx.pool(), stream)) {
        return;
    }

    // the f16 route converts src1 to f16 [TAG_GGML_PREC]
    use_fp16 = use_fp16 && (gemm_f16_env || ggml_sycl_src1_f16_ok(dst));
    if ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && use_fp16 && ggml_is_contiguous(src0) &&
        row_diff == src0->ne[1] && ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED) {
        ggml_sycl_pool_alloc<sycl::half> src1_as_f16(ctx.pool());
        if (src1->type != GGML_TYPE_F16) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                                 " : converting src1 to fp16");
            const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src1->type, dst);
            GGML_ASSERT(to_fp16_sycl != nullptr);
            size_t ne = src1_ncols*ne10;
            src1_as_f16.alloc(ne);
            to_fp16_sycl(src1_ddf_i, src1_as_f16.get(), ne, stream);
        }
        const sycl::half *src1_ptr = src1->type == GGML_TYPE_F16
                ? (const sycl::half *)src1_ddf_i
                : src1_as_f16.get();

        ggml_sycl_pool_alloc<sycl::half> src0_as_f16(ctx.pool());
        // arc/combine-overlap: weights dequantized during the previous all-reduce (GGML_SYCL_TP_P2P_OVL)
        std::unique_ptr<ggml_sycl_pool_alloc<sycl::half>> src0_pre;
        const sycl::half * src0_pre_ptr = src0->type != GGML_TYPE_F16
                ? ggml_sycl_tp_predq_take(ctx.device, src0_dd_i, src0->type, (size_t) (row_diff * ne00), src0_pre)
                : nullptr;
        if (src0->type != GGML_TYPE_F16 && src0_pre_ptr == nullptr) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp16_sycl", dst, /*num_src=*/2,
                                                 " : converting src0 to fp16");
            const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src0->type, dst);
            GGML_ASSERT(to_fp16_sycl != nullptr);
            size_t ne = row_diff*ne00;
            src0_as_f16.alloc(ne);
            to_fp16_sycl(src0_dd_i, src0_as_f16.get(), ne, stream);
        }
        const sycl::half *src0_ptr = src0->type == GGML_TYPE_F16
                                         ? (const sycl::half *)src0_dd_i
                                         : (src0_pre_ptr != nullptr ? src0_pre_ptr : src0_as_f16.get());

#if GGML_SYCL_DNNL
        if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
            ggml_sycl_tp_ovl_plan ovl;
            if (ldc == row_diff && ggml_sycl_tp_ovl_match(dst, dst_dd_i, row_diff, src1_ncols, &ovl)) {
                // arc/combine-overlap: same operands, one GEMM per column chunk; after each chunk its partial is
                // handed to the ring (copy-engine lists) while the compute engine goes on with the next chunk
                for (int c = 0; c < ovl.chunks; ++c) {
                    const int64_t c0 = ggml_sycl_tp_ovl_col(src1_ncols, c, ovl.chunks);
                    const int64_t c1 = ggml_sycl_tp_ovl_col(src1_ncols, c + 1, ovl.chunks);
                    DnnlGemmWrapper::row_gemm(ctx, row_diff, c1 - c0, ne10, src0_ptr,
                                              DnnlGemmWrapper::to_dt<sycl::half>(), src1_ptr + c0 * ne10,
                                              DnnlGemmWrapper::to_dt<sycl::half>(), dst_dd_i + c0 * row_diff,
                                              DnnlGemmWrapper::to_dt<float>(), stream);
                    if (ovl.stream) {
                        ggml_sycl_tp_ovl_chunk(ovl, c, 0);       // convert + convert-done, compute list
                        if (c > 0) {
                            ggml_sycl_tp_ovl_chunk(ovl, c - 1, 1);   // ring copies of the chunk before, copy-engine list
                        }
                    }
                }
                if (ovl.stream) {
                    ggml_sycl_tp_ovl_chunk(ovl, ovl.chunks - 1, 1);
                }
            } else {
                DnnlGemmWrapper::row_gemm(ctx,row_diff, src1_ncols , ne10, src0_ptr,
                                     DnnlGemmWrapper::to_dt<sycl::half>(), src1_ptr, DnnlGemmWrapper::to_dt<sycl::half>(),
                                      dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream);
            }
        }
        else
#endif
        {
            const float alpha = 1.0f;
            const float beta  = 0.0f;
            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm(
                *stream, oneapi::mkl::transpose::trans,
                oneapi::mkl::transpose::nontrans, row_diff, src1_ncols, ne10,
                &alpha, src0_ptr, dpct::library_data_t::real_half, ne00,
                src1_ptr, dpct::library_data_t::real_half, ne10, &beta,
                dst_dd_i, dpct::library_data_t::real_float, ldc,
                dpct::library_data_t::real_float)));
        }
    } else {
        ggml_sycl_pool_alloc<float> src0_ddq_as_f32(ctx.pool());
        ggml_sycl_pool_alloc<float> src1_ddq_as_f32(ctx.pool());
        if (src0->type != GGML_TYPE_F32) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp32_sycl", dst, /*num_src=*/2,
                                                 " : converting src0 to fp32");
            const to_fp32_sycl_t to_fp32_sycl = ggml_get_to_fp32_sycl(src0->type, dst);
            GGML_ASSERT(to_fp32_sycl != nullptr);
            src0_ddq_as_f32.alloc(row_diff*ne00);
            to_fp32_sycl(src0_dd_i, src0_ddq_as_f32.get(), row_diff*ne00, stream);
        }
        if (src1->type != GGML_TYPE_F32) {
            scope_op_debug_print scope_dbg_print(__func__, "/to_fp32_sycl", dst, /*num_src=*/2,
                                                 " : converting src1 to fp32");
            const to_fp32_sycl_t to_fp32_sycl = ggml_get_to_fp32_sycl(src1->type, dst);
            GGML_ASSERT(to_fp32_sycl != nullptr);
            src1_ddq_as_f32.alloc(src1_ncols*ne10);
            to_fp32_sycl(src1_ddf_i, src1_ddq_as_f32.get(), src1_ncols*ne10, stream);
        }
        const float * src0_ddf_i = src0->type == GGML_TYPE_F32 ? (const float *) src0_dd_i : src0_ddq_as_f32.get();
        const float * src1_ddf1_i = src1->type == GGML_TYPE_F32 ? (const float *) src1_ddf_i : src1_ddq_as_f32.get();

        {
#if GGML_SYCL_DNNL
            const int64_t gemm_flops = (int64_t)row_diff * src1_ncols * ne10;
            const bool use_mkl_direct = gemm_flops < SYCL_F32_DNNL_MIN_GEMM_FLOPS;
            if (g_ggml_sycl_enable_dnn && !use_mkl_direct && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
                DnnlGemmWrapper::row_gemm(ctx, row_diff, src1_ncols, ne10, src0_ddf_i,
                                          DnnlGemmWrapper::to_dt<float>(), src1_ddf1_i, DnnlGemmWrapper::to_dt<float>(),
                                          dst_dd_i, DnnlGemmWrapper::to_dt<float>(), stream);
            }
            else
#endif
            {
                const float alpha = 1.0f;
                const float beta  = 0.0f;
                SYCL_CHECK(CHECK_TRY_ERROR(oneapi::mkl::blas::column_major::gemm(
                    *stream, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, row_diff,
                    src1_ncols, ne10, dpct::get_value(&alpha, *stream), src0_ddf_i, ne00, src1_ddf1_i, ne10,
                    dpct::get_value(&beta, *stream), dst_dd_i, ldc)));
            }
        }
    }
    GGML_UNUSED(dst);
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_padded_row_size);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

inline void ggml_sycl_op_sum(ggml_backend_sycl_context & ctx, ggml_tensor *dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ne = ggml_nelements(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ne <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ne, 1, main_stream);
}

inline void ggml_sycl_op_sum_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols * nrows <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);
}

inline void ggml_sycl_op_mean(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols * nrows <= INT32_MAX);

    sum_rows_f32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);

    main_stream->parallel_for(
        sycl::range<1>(nrows),
        [=](sycl::id<1> row) {
            dst_dd[row] /= ncols;
        }
    );
}


inline void ggml_sycl_op_argsort(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    int32_t *       dst_dd  = static_cast<int32_t *>(dst->data);


    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);

    enum ggml_sort_order order = (enum ggml_sort_order) dst->op_params[0];

    argsort_f32_i32_sycl(src0_dd, (int *)dst_dd, ncols, nrows, order,
                         main_stream, ctx.device, ctx.pool());
}

static void ggml_sycl_op_top_k(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0);
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    int32_t * dst_dd = static_cast<int32_t *>(dst->data);

    const int k = dst->ne[0];
    const int64_t ncols = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    GGML_ASSERT(k > 0);
    GGML_ASSERT(k <= ncols);

    if (k <= SYCL_TOP_K_SCAN_MERGE_MAX_K) {
        top_k_f32_sycl(ctx, src0_dd, dst_dd, ncols, nrows, k, main_stream);
    } else {
        ggml_sycl_top_k_radix(ctx, src0_dd, dst_dd, ncols, nrows, k, main_stream);
    }
}

inline void ggml_sycl_op_argmax(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    int32_t *       dst_dd  = static_cast<int32_t *>(dst->data);

    const int64_t ncols = dst->src[0]->ne[0];
    const int64_t nrows = ggml_nrows(dst->src[0]);
    // the kernel indexes in 32-bit
    GGML_ASSERT(ncols * nrows <= INT32_MAX);

    argmax_f32_i32_sycl(src0_dd, dst_dd, ncols, nrows, main_stream);
}

inline void ggml_sycl_op_argmax_strict(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_I32);
    GGML_ASSERT(src0->nb[0] == sizeof(float) && src0->nb[1] % sizeof(float) == 0);
    GGML_ASSERT(ggml_is_contiguous(dst));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const int64_t ncols = src0->ne[0];
    const int64_t nrows = src0->ne[1];
    GGML_ASSERT(ncols <= INT32_MAX);
    if (nrows == 0) {
        return;
    }

    argmax_strict_f32_i32_sycl(static_cast<const float *>(src0->data), static_cast<int32_t *>(dst->data),
                               ncols, nrows, (int64_t) (src0->nb[1] / sizeof(float)), main_stream);
}

static void tri_f32_sycl(
    const float * src,
    float * dst,
    const int64_t ne0,
    const int64_t ne1,
    const int64_t ne2,
    const int64_t ne3,
    const ggml_tri_type ttype,
    dpct::queue_ptr main_stream
) {
    const size_t total = (size_t) ne0 * (size_t) ne1 * (size_t) ne2 * (size_t) ne3;

    main_stream->parallel_for(sycl::range<1>(total), [=](sycl::id<1> tid) {
        const int64_t idx = (int64_t) tid[0];

        const int64_t i0 = idx % ne0;
        const int64_t t1 = idx / ne0;
        const int64_t i1 = t1 % ne1;

        bool keep = false;
        switch (ttype) {
            case GGML_TRI_TYPE_LOWER:      keep = (i0 <  i1); break;
            case GGML_TRI_TYPE_LOWER_DIAG: keep = (i0 <= i1); break;
            case GGML_TRI_TYPE_UPPER:      keep = (i0 >  i1); break;
            case GGML_TRI_TYPE_UPPER_DIAG: keep = (i0 >= i1); break;
            default: keep = false; break;
        }

        dst[idx] = keep ? src[idx] : 0.0f;
    });
}

static void ggml_sycl_op_tri(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    GGML_ASSERT(src0);

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(src0));
    GGML_ASSERT(ggml_is_contiguous(dst));
    GGML_ASSERT(ggml_are_same_shape(src0, dst));

    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));

    const float * src0_dd = static_cast<const float *>(src0->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    const ggml_tri_type ttype = (ggml_tri_type) ggml_get_op_params_i32(dst, 0);

    const int64_t ne0 = src0->ne[0];
    const int64_t ne1 = src0->ne[1];
    const int64_t ne2 = src0->ne[2];
    const int64_t ne3 = src0->ne[3];

    tri_f32_sycl(src0_dd, dst_dd, ne0, ne1, ne2, ne3, ttype, main_stream);
}


inline void ggml_sycl_op_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(dst->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_F32);
    dpct::queue_ptr main_stream = ctx.stream();
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const float * src0_dd = static_cast<const float *>(dst->src[0]->data);
    float *       dst_dd  = static_cast<float *>(dst->data);

    float scale;
    float bias;
    memcpy(&scale, (float *) dst->op_params + 0, sizeof(float));
    memcpy(&bias,  (float *) dst->op_params + 1, sizeof(float));

    // the kernel indexes in 32-bit
    GGML_ASSERT(ggml_nelements(dst->src[0]) <= INT32_MAX);

    scale_f32_sycl(src0_dd, dst_dd, scale, bias, ggml_nelements(dst->src[0]), main_stream);
    /*
    DPCT1010:87: SYCL uses exceptions to report errors and does not use the
    error codes. The call was replaced with 0. You need to rewrite this code.
    */
    SYCL_CHECK(0);
}

static void ggml_sycl_set_peer_access(const int n_tokens, [[maybe_unused]] int main_device) {
    static bool peer_access_enabled = false;

    const bool enable_peer_access = n_tokens <= GGML_SYCL_PEER_MAX_BATCH_SIZE;

    if (peer_access_enabled == enable_peer_access) {
        return;
    }

#ifdef NDEBUG
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        SYCL_CHECK(ggml_sycl_set_device(i));
    }

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        SYCL_CHECK(ggml_sycl_set_device(i));

        for (int id_other = 0; id_other < ggml_sycl_info().device_count; ++id_other) {
            if (i == id_other) {
                continue;
            }
            if (i != main_device && id_other != main_device) {
                continue;
            }

            // int can_access_peer;
            // SYCL_CHECK(syclDeviceCanAccessPeer(&can_access_peer, id, id_other));
            // if (can_access_peer) {
            //     if (enable_peer_access) {
            //         SYCL_CHECK(syclDeviceEnablePeerAccess(id_other, 0));
            //     } else {
            //         SYCL_CHECK(syclDeviceDisablePeerAccess(id_other));
            //     }
            // }
        }
    }
#endif // NDEBUG

    peer_access_enabled = enable_peer_access;
}

// GGML_SYCL_Q8_CACHE=<N> (arc/decode-kernels, 28 Nov 2026; off by default / 0 = off): a MUL_MAT whose input (src1) has at
// most N rows (tokens) reuses the q8_1 copy of that input that an earlier MUL_MAT of the same graph made, instead of
// quantizing it again (qkv / z / alpha / beta, q / k / v, gate / up read one normed input each). The q8_1 bytes are a
// pure function of (input bytes, ne10, rows, padded row size, layout), so a reuse is bit-identical as long as the input
// bytes did not change in between. Correctness rules:
//  - the cache lives in the backend context (one per card and model context) and only inside ONE call of
//    graph_compute_impl: emptied when the call starts and when it ends (nothing survives into the next graph, where
//    buffers are reused and the combine rewrites tensors);
//  - an entry is keyed by the input's data address, byte size, ne10, rows, padded row size and q8_1 layout (reordered
//    SoA or plain), and remembers the graph node index of the matmul that made it;
//  - a hit is accepted only if no node of this graph between that node and the current one (executed or fused, views /
//    no-ops / not-computed nodes excepted) has an output range overlapping the input's bytes; otherwise the entry is
//    dropped and the input quantized again;
//  - only matmuls that ARE the node the graph loop is at (or a column slice of it) take part: a matmul run from inside
//    another op's fusion is bypassed; graphs with QSA memos / pools (which write outside node outputs) are bypassed;
//  - only an on-device, contiguous, non-split input (the decode path); entries hold their pool buffer until the end of
//    the graph call (in-order queue: the buffer is reused only by later kernels, as for every pool allocation).
// Counters every 200,000 lookups: "[sycl] GGML_SYCL_Q8_CACHE: ... hits, ... quantized, ... bypassed".
static int ggml_sycl_q8c_max_rows() {
    static const int v = [] { const char * e = getenv("GGML_SYCL_Q8_CACHE"); return e ? std::max(0, atoi(e)) : 0; }();
    return v;
}
struct ggml_sycl_q8c_entry {
    std::unique_ptr<ggml_sycl_pool_alloc<char>> buf;
    const char * src       = nullptr;
    size_t       src_bytes = 0;
    int64_t      ne10 = 0, nrows1 = 0, padded = 0;
    int          fmt  = 0;
    int          node = -1;
};
struct ggml_sycl_q8c {
    const ggml_cgraph * graph = nullptr;
    int                 node  = -1;
    bool                on    = false;
    ggml_sycl_q8c_entry e[4];
    int                 next = 0;
    void reset() {
        for (auto & x : e) {
            x = ggml_sycl_q8c_entry();
        }
        next  = 0;
        graph = nullptr;
        node  = -1;
        on    = false;
    }
};
static std::atomic<uint64_t> g_q8c_hits{0}, g_q8c_miss{0}, g_q8c_bypass{0}, g_q8c_stale{0};
static void ggml_sycl_q8c_count(std::atomic<uint64_t> & c) {
    c.fetch_add(1, std::memory_order_relaxed);
    const uint64_t h = g_q8c_hits.load(std::memory_order_relaxed), m = g_q8c_miss.load(std::memory_order_relaxed),
                   b = g_q8c_bypass.load(std::memory_order_relaxed);
    if ((h + m + b) % 200000 == 0) {
        fprintf(stderr, "[sycl] GGML_SYCL_Q8_CACHE: %llu hits, %llu quantized, %llu bypassed, %llu dropped as stale\n",
                (unsigned long long) h, (unsigned long long) m, (unsigned long long) b,
                (unsigned long long) g_q8c_stale.load(std::memory_order_relaxed));
    }
}
static bool ggml_sycl_q8c_noop(const ggml_tensor * t) {
    return t->op == GGML_OP_NONE || t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE ||
           t->op == GGML_OP_TRANSPOSE || (t->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
}
// returns the cached q8_1 copy (hit), or sets *slot to a fresh entry to quantize into (miss), or neither (bypass)
static char * ggml_sycl_q8c_lookup(ggml_backend_sycl_context & ctx, const ggml_tensor * src1, const ggml_tensor * dst,
                                   int64_t ne10, int64_t nrows1, int64_t padded, int fmt, ggml_sycl_q8c_entry ** slot) {
    *slot = nullptr;
    if (!ctx.q8c || !ctx.q8c->on || ctx.q8c->graph == nullptr) {
        return nullptr;
    }
    ggml_sycl_q8c & c   = *ctx.q8c;
    const int       cur = c.node;
    if (fmt == 0 || nrows1 > ggml_sycl_q8c_max_rows() || cur < 0 || cur >= c.graph->n_nodes) {
        ggml_sycl_q8c_count(g_q8c_bypass);
        return nullptr;
    }
    const ggml_tensor * nd = c.graph->nodes[cur];
    const char *        d0 = (const char *) nd->data;
    const char *        dd = (const char *) dst->data;
    if (nd->op != GGML_OP_MUL_MAT || d0 == nullptr || dd < d0 || dd + ggml_nbytes(dst) > d0 + ggml_nbytes(nd)) {
        ggml_sycl_q8c_count(g_q8c_bypass);
        return nullptr;
    }
    const char * s  = (const char *) src1->data;
    const size_t sb = ggml_nbytes(src1);
    for (auto & x : c.e) {
        if (!x.buf || x.src != s || x.src_bytes != sb || x.ne10 != ne10 || x.nrows1 != nrows1 || x.padded != padded ||
            x.fmt != fmt) {
            continue;
        }
        bool clean = x.node >= 0 && x.node < cur;
        for (int j = x.node + 1; clean && j < cur; ++j) {
            const ggml_tensor * n = c.graph->nodes[j];
            if (ggml_sycl_q8c_noop(n) || n->data == nullptr) {
                continue;
            }
            const char * w0 = (const char *) n->data;
            const char * w1 = w0 + ggml_nbytes(n);
            if (w0 < s + sb && s < w1) {
                clean = false;
            }
        }
        if (clean) {
            ggml_sycl_q8c_count(g_q8c_hits);
            return x.buf->get();
        }
        x = ggml_sycl_q8c_entry();
        g_q8c_stale.fetch_add(1, std::memory_order_relaxed);
    }
    ggml_sycl_q8c_entry & x = c.e[c.next];
    c.next                  = (c.next + 1) % 4;
    x                       = ggml_sycl_q8c_entry();
    x.src = s; x.src_bytes = sb; x.ne10 = ne10; x.nrows1 = nrows1; x.padded = padded; x.fmt = fmt; x.node = cur;
    *slot = &x;
    ggml_sycl_q8c_count(g_q8c_miss);
    return nullptr;
}

template <template <int> typename quantize_f>
static void ggml_sycl_op_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                 const ggml_tensor *src1, ggml_tensor *dst,
                                 ggml_sycl_op_mul_mat_t op) try {

    GGML_TENSOR_LOCALS(int64_t, ne0, src0, ne);

    GGML_TENSOR_LOCALS(int64_t, ne1, src1, ne);
    const int64_t nrows1 = ggml_nrows(src1);

    GGML_ASSERT(ne03 == ne13);

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    const int nb2 = dst->nb[2];
    const int nb3 = dst->nb[3];

    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(dst->buffer));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src1->buffer));

    GGML_ASSERT(ne12 >= ne02 && ne12 % ne02 == 0);

    const int64_t i02_divisor = ne12 / ne02;

    const size_t src0_ts = ggml_type_size(src0->type);
    const size_t src0_bs = ggml_blck_size(src0->type);
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;

    ggml_tensor_extra_gpu * src0_extra = (ggml_tensor_extra_gpu *) src0->extra;

    const bool src0_is_contiguous = ggml_is_contiguous(src0);
    const bool src1_is_contiguous = ggml_is_contiguous(src1);

    int64_t src1_padded_col_size = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const bool split = ggml_backend_buffer_is_sycl_split(src0->buffer);
    GGML_ASSERT(!(split && ne02 > 1));
    GGML_ASSERT(!(split && ne03 > 1));
    GGML_ASSERT(!(split && ne02 < ne12));

    std::array<float, GGML_SYCL_MAX_DEVICES> tensor_split;
    if (split) {
        // TODO: check that src0->buffer->buft is a split buffer type, replace GGML_BACKEND_TYPE_GPU_SPLIT check
        // GGML_ASSERT(src0->buffer != nullptr && src0->buffer->buft == ...);
        ggml_backend_sycl_split_buffer_type_context * buft_ctx = (ggml_backend_sycl_split_buffer_type_context *) src0->buffer->buft->context;
        tensor_split = buft_ctx->tensor_split;
    }

    struct dev_data {
        ggml_sycl_pool_alloc<char> src0_dd_alloc;
        ggml_sycl_pool_alloc<float> src1_ddf_alloc;
        ggml_sycl_pool_alloc<char> src1_ddq_alloc;
        ggml_sycl_pool_alloc<float> dst_dd_alloc;

        char *src0_dd = nullptr;
        float *src1_ddf = nullptr; // float
        char *src1_ddq = nullptr;  // q8_1
        float *dst_dd = nullptr;

        int64_t row_low;
        int64_t row_high;
    };

    dev_data dev[GGML_SYCL_MAX_DEVICES];

    int used_devices = 0;
    queue_ptr main_stream = ctx.stream();

    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        // by default, use all rows
        dev[i].row_low  = 0;
        dev[i].row_high = ne01;

        // for multi GPU, get the row boundaries from tensor split
        // and round to mul_mat_q tile sizes
        if (split) {
            const int64_t rounding = get_row_rounding(src0->type, tensor_split);

            if (i != 0) {
                dev[i].row_low  = ne01*tensor_split[i];
                if (dev[i].row_low < ne01) {
                    dev[i].row_low -= dev[i].row_low % rounding;
                }
            }

            if (i != ggml_sycl_info().device_count - 1) {
                dev[i].row_high  = ne01*tensor_split[i + 1];
                if (dev[i].row_high < ne01) {
                    dev[i].row_high -= dev[i].row_high % rounding;
                }
            }
        }
    }

    constexpr bool quantize_enabled = !std::is_same_v<quantize_f<QK8_1 / WARP_SIZE>,
                                                      no_quantize_q8_1<QK8_1 / WARP_SIZE>>;
    for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
        if ((!split && i != ctx.device) || dev[i].row_low == dev[i].row_high) {
            continue;
        }

        used_devices++;

        const bool src1_on_device = i == ctx.device;
        const bool  dst_on_device = i == ctx.device;

        ggml_sycl_set_device(i);
        queue_ptr stream = ctx.stream(i, 0);

        if (src0_is_contiguous) {
            // a split tensor keeps its rows in the per-device slices of the tensor extra
            dev[i].src0_dd = split ? (char *) src0_extra->data_device[i] : (char *) src0->data;
        } else {
            dev[i].src0_dd = dev[i].src0_dd_alloc.alloc(ctx.pool(i), ggml_nbytes(src0));
        }

        if (src1_on_device && src1_is_contiguous) {
            dev[i].src1_ddf = (float *) src1->data;
        } else {
            dev[i].src1_ddf = dev[i].src1_ddf_alloc.alloc(ctx.pool(i), ggml_nelements(src1));
        }

        if constexpr(quantize_enabled) {
            // GGML_SYCL_Q8_CACHE (off by default): reuse this graph's q8_1 copy of the same unchanged input
            constexpr int q8c_fmt = std::is_same_v<quantize_f<QK8_1 / WARP_SIZE>, quantize_and_reorder_q8_1_soa<QK8_1 / WARP_SIZE>> ? 1 :
                                    std::is_same_v<quantize_f<QK8_1 / WARP_SIZE>, quantize_q8_1<QK8_1 / WARP_SIZE>> ? 2 : 0;
            ggml_sycl_q8c_entry * q8c_slot = nullptr;
            char *                q8c_hit  = nullptr;
            if (ggml_sycl_q8c_max_rows() > 0 && !split && src1_on_device && src1_is_contiguous) {
                q8c_hit = ggml_sycl_q8c_lookup(ctx, src1, dst, ne10, nrows1, src1_padded_col_size, q8c_fmt, &q8c_slot);
            }
            if (q8c_hit != nullptr) {
                dev[i].src1_ddq = q8c_hit;
            } else if (q8c_slot != nullptr) {
                q8c_slot->buf.reset(new ggml_sycl_pool_alloc<char>());
                dev[i].src1_ddq = q8c_slot->buf->alloc(ctx.pool(i), nrows1*src1_padded_col_size*q8_1_ts/q8_1_bs);
            } else {
                dev[i].src1_ddq = dev[i].src1_ddq_alloc.alloc(ctx.pool(i), nrows1*src1_padded_col_size*q8_1_ts/q8_1_bs);
            }

            if (src1_on_device && src1_is_contiguous && q8c_hit == nullptr) {
                scope_op_debug_print scope_dbg_print(__func__, "/quantize_row_q8_1_sycl", dst,
                                                     /*num_src=*/2, " : converting src1 to Q8_1");
                try {
                    quantize_row_q8_1_sycl<quantize_f>(dev[i].src1_ddf, dev[i].src1_ddq, ne10, nrows1, src1_padded_col_size, stream);
                } catch (sycl::exception const &exc) {
                    std::cerr << "Quantize_row_q8_1_sycl error" << exc.what() << "Exception caught at file:" << __FILE__
                              << ", line:" << __LINE__ << std::endl;
                    std::exit(1);
                }
            }
        }

        if (dst_on_device) {
            dev[i].dst_dd = (float *) dst->data;
        } else {
            const size_t size_dst_ddf = split ? (dev[i].row_high - dev[i].row_low)*ne1 : ggml_nelements(dst);
            dev[i].dst_dd = dev[i].dst_dd_alloc.alloc(ctx.pool(i), size_dst_ddf);
        }
    }

    // if multiple devices are used they need to wait for the main device
    // here an event is recorded that signals that the main device has finished calculating the input data
    if (split && used_devices > 1) {
        ggml_sycl_set_device(ctx.device);
        SYCL_CHECK(CHECK_TRY_ERROR(
            *src0_extra->events[ctx.device][0] =
                ctx.stream()->ext_oneapi_submit_barrier()));
    }

    const int64_t src1_col_stride = split && used_devices > 1 ? MUL_MAT_SRC1_COL_STRIDE : ne11;
    for (int64_t src1_col_0 = 0; src1_col_0 < ne11; src1_col_0 += src1_col_stride) {
        const int64_t is = split ? (src1_col_0/src1_col_stride) % GGML_SYCL_MAX_STREAMS : 0;
        const int64_t src1_ncols = src1_col_0 + src1_col_stride > ne11 ? ne11 - src1_col_0 : src1_col_stride;
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            if ((!split && i != ctx.device) || dev[i].row_low == dev[i].row_high) {
                continue;
            }

            const bool src1_on_device = i == ctx.device;
            const bool  dst_on_device = i == ctx.device;
            const int64_t row_diff = dev[i].row_high - dev[i].row_low;

            ggml_sycl_set_device(i);
            queue_ptr stream = ctx.stream(i, is);

            // wait for main GPU data if necessary
            if (split && (i != ctx.device || is != 0)) {
                SYCL_CHECK(CHECK_TRY_ERROR(stream->ext_oneapi_submit_barrier(
                    {*src0_extra->events[ctx.device][0]})));
            }

            for (int64_t i0 = 0; i0 < ne13*ne12; ++i0) {
                const int64_t i03 = i0 / ne12;
                const int64_t i02 = i0 % ne12;

                const size_t src1_ddq_i_offset = (i0*ne11 + src1_col_0) * src1_padded_col_size*q8_1_ts/q8_1_bs;

                // for split tensors the data begins at i0 == i0_offset_low
                char  *  src0_dd_i =  dev[i].src0_dd + (i0/i02_divisor) * (ne01*ne00*src0_ts)/src0_bs;
                float * src1_ddf_i = (float *) ((char *) dev[i].src1_ddf +
                    (i0*ne11 + src1_col_0) * ne10 * ggml_type_size(src1->type));
                char  * src1_ddq_i = dev[i].src1_ddq +  src1_ddq_i_offset;
                float *   dst_dd_i =   dev[i].dst_dd + (i0*ne1  + src1_col_0) * (dst_on_device ? ne0 : row_diff);

                // the main device memory buffer can be on VRAM scratch, with space for all partial results
                // in that case an offset on dst_ddf_i is needed
                if (i == ctx.device) {
                    dst_dd_i += dev[i].row_low; // offset is 0 if no tensor split
                }

                // copy src0, src1 to device if necessary
                if (src1_is_contiguous) {
                    if (i != ctx.device) {
                        if constexpr (quantize_enabled) {
                            char * src1_ddq_i_source = dev[ctx.device].src1_ddq + src1_ddq_i_offset;
                            SYCL_CHECK(
                                CHECK_TRY_ERROR(stream
                                                    ->memcpy(src1_ddq_i, src1_ddq_i_source,
                                                             src1_ncols * src1_padded_col_size * q8_1_ts / q8_1_bs)
                                                    .wait()));
                        } else {
                            // src1 is not split, on the main device it lives at dev[ctx.device].src1_ddf
                            const char * src1_ddf_i_source = (const char *) dev[ctx.device].src1_ddf +
                                (i0 * ne11 + src1_col_0) * ne10 * ggml_type_size(src1->type);

                            SYCL_CHECK(
                                CHECK_TRY_ERROR(dev2dev_memcpy(i, *stream, ctx.device, *main_stream, src1_ddf_i, src1_ddf_i_source,
                                                               src1_ncols * ne10 * ggml_type_size(src1->type))));
                        }
                    }
                } else {
                    if (src1_on_device) {
                        SYCL_CHECK(ggml_sycl_cpy_tensor_2d(src1_ddf_i, src1, i03, i02, src1_col_0,
                                                           src1_col_0 + src1_ncols, stream));
                    } else {
                        GGML_ABORT("src1 is non-contiguous and not on device");
                    }

                    if constexpr (quantize_enabled) {
                        scope_op_debug_print scope_dbg_print(__func__, "/quantize_row_q8_1_sycl", dst,
                                                             /*num_src=*/2, " : converting src1 to Q8_1");
                        try {
                            quantize_row_q8_1_sycl<quantize_q8_1>(src1_ddf_i, src1_ddq_i, ne10, src1_ncols,
                                                                  src1_padded_col_size, stream);
                        } catch (const sycl::exception & exc) {
                            std::cerr << "Quantize_row_q8_1_sycl error" << exc.what()
                                      << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
                            std::exit(1);
                        }
                    }
                }

                if (src1_col_0 == 0 && !src0_is_contiguous && i02 % i02_divisor == 0) {
                    SYCL_CHECK(ggml_sycl_cpy_tensor_2d(src0_dd_i, src0, i03, i02/i02_divisor, dev[i].row_low, dev[i].row_high, stream));
                }
                if (src1->type == GGML_TYPE_F16) {
                    src1_padded_col_size = (i0 * ne11 + src1_col_0) * ne10;
                }
                // do the computation
                SYCL_CHECK(CHECK_TRY_ERROR(op(ctx, src0, src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i,
                    dev[i].row_low, dev[i].row_high, src1_ncols, src1_padded_col_size, stream)));

                // copy dst to host or other device if necessary
                if (!dst_on_device) {
                    void * dst_off_device = dst->data;
                    if (split) {
                        // src0 = weight matrix is saved as a transposed matrix for better memory layout.
                        // dst is NOT transposed.
                        // The outputs of matrix matrix multiplications can therefore NOT simply be concatenated for >1 GPU.
                        // Instead they need to be copied to the correct slice in ne0 = dst row index.
                        // If dst is a vector with ne0 == 1 then you don't have to do this but it still produces correct results.
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0 + dev[i].row_low;

                        SYCL_CHECK(CHECK_TRY_ERROR(dpct::async_dpct_memcpy(
                            dhf_dst_i, ne0 * sizeof(float), dst_dd_i,
                            row_diff * sizeof(float), row_diff * sizeof(float),
                            src1_ncols, dpct::device_to_device, *stream)));
                    } else {
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0;
                        SYCL_CHECK(CHECK_TRY_ERROR(
                            stream->memcpy(dhf_dst_i, dst_dd_i,
                                           src1_ncols * ne0 * sizeof(float)).wait()));
                    }
                }

                // add event for the main device to wait on until other device is done
                if (split && (i != ctx.device || is != 0)) {
                    SYCL_CHECK(CHECK_TRY_ERROR(
                        *src0_extra->events[i][is] =
                            stream->ext_oneapi_submit_barrier()));
                }
            }
        }
    }

    // main device waits for all other devices to be finished
    if (split && ggml_sycl_info().device_count > 1) {
        int64_t is_max = (ne11 + MUL_MAT_SRC1_COL_STRIDE - 1) / MUL_MAT_SRC1_COL_STRIDE;
        is_max = is_max <= GGML_SYCL_MAX_STREAMS ? is_max : GGML_SYCL_MAX_STREAMS;

        ggml_sycl_set_device(ctx.device);
        for (int i = 0; i < ggml_sycl_info().device_count; ++i) {
            if (dev[i].row_low == dev[i].row_high) {
                continue;
            }
            for (int64_t is = 0; is < is_max; ++is) {
                SYCL_CHECK(CHECK_TRY_ERROR(
                    ctx.stream()->ext_oneapi_submit_barrier(
                        {*src0_extra->events[i][is]})));
            }
        }
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_repeat_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_repeat_back(ctx, dst);
}

static void ggml_sycl_get_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_get_rows(ctx, dst);
}

static void ggml_sycl_get_rows_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_get_rows_back(ctx, dst);
}

static void ggml_sycl_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_norm(ctx, dst);
}

static void ggml_sycl_rms_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_rms_norm(ctx, dst);
}

static void ggml_sycl_rms_norm_back(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_rms_norm_back(ctx, dst);
}

static void ggml_sycl_l2_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_l2_norm(ctx, dst);
}

static void ggml_sycl_group_norm(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_group_norm(ctx, dst);
}

static void ggml_sycl_mul_mat_vec_p021(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                       const ggml_tensor *src1,
                                       ggml_tensor *dst) try {
    GGML_ASSERT(ggml_is_permuted(src0) && ggml_is_permuted(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->nb[0] <= src0->nb[1] && src0->nb[2] <= src0->nb[3]); // 0213 permutation
    GGML_ASSERT(src1->nb[0] <= src1->nb[1] && src1->nb[2] <= src1->nb[3]); // 0213 permutation
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t ne12 = src1->ne[2];

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr main_stream = ctx.stream();

    void  * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

    ggml_mul_mat_p021_f16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01, ne02, ne12, main_stream);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_mul_mat_vec_nc(ggml_backend_sycl_context & ctx, const ggml_tensor *src0,
                                     const ggml_tensor *src1,
                                     ggml_tensor *dst) try {
    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_is_permuted(src0));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);
    GGML_ASSERT(src1->ne[1] == 1);
    GGML_ASSERT(src1->ne[3] == 1);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];

    const int64_t nb01 = src0->nb[1];
    const int64_t nb02 = src0->nb[2];

    const int64_t ne12 = src1->ne[2];
    const int64_t nb11 = src1->nb[1];

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr main_stream = ctx.stream();

    void  * src0_ddq = src0->data;
    float * src1_ddf = (float *) src1->data;
    float * dst_ddf  = (float *) dst->data;

    const int64_t row_stride_x = nb01 / sizeof(sycl::half);
    const int64_t channel_stride_x = nb02 / sizeof(sycl::half);
    const int64_t channel_stride_y = nb11 / sizeof(float);

    ggml_mul_mat_vec_nc_f16_f32_sycl(src0_ddq, src1_ddf, dst_ddf, ne00, ne01, row_stride_x, ne02, ne12, channel_stride_x,channel_stride_y, main_stream);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void k_compute_batched_ptrs(const sycl::half * src0_as_f16, const sycl::half * src1_as_f16, void * dst,
                                   const void ** ptrs_src, void ** ptrs_dst, int64_t ne12, int64_t ne13, int64_t ne23,
                                   size_t nb02, size_t nb03, size_t nb12, size_t nb13, size_t nbd2, size_t nbd3,
                                   int64_t r2, int64_t r3, const sycl::nd_item<3> & item_ct1) {
    const int64_t i13 = item_ct1.get_group(2) * item_ct1.get_local_range(2) + item_ct1.get_local_id(2);
    const int64_t i12 = item_ct1.get_group(1) * item_ct1.get_local_range(1) + item_ct1.get_local_id(1);

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    const uint8_t * src0_bytes = reinterpret_cast<const uint8_t *>(src0_as_f16);
    const uint8_t * src1_bytes = reinterpret_cast<const uint8_t *>(src1_as_f16);
    uint8_t *       dst_bytes  = static_cast<uint8_t *>(dst);

    ptrs_src[0 * ne23 + i12 + i13 * ne12] = src0_bytes + i02 * nb02 + i03 * nb03;
    ptrs_src[1 * ne23 + i12 + i13 * ne12] = src1_bytes + i12 * nb12 + i13 * nb13;
    ptrs_dst[0 * ne23 + i12 + i13 * ne12] = dst_bytes + i12 * nbd2 + i13 * nbd3;
}

static void ggml_sycl_mul_mat_batched_sycl(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                           const ggml_tensor * src1, ggml_tensor * dst) try {
    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer));
    GGML_ASSERT(src0->type == GGML_TYPE_F16);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_BINARY_OP_LOCALS

    // TODO: see https://github.com/ggml-org/llama.cpp/pull/13155
    // Batched mul_mat requires a rewrite to support both oneDNN and non-contiguous dst
    GGML_ASSERT(ggml_is_contiguous(dst));

    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    queue_ptr queue = ctx.stream();

    dpct::has_capability_or_fail(queue->get_device(), { sycl::aspect::fp16 });

    const sycl::half * src0_f16 = static_cast<const sycl::half *>(src0->data);
    float *            dst_ddf  = static_cast<float *>(dst->data);

    const sycl::half * src1_f16       = static_cast<const sycl::half *>(src1->data);
#if GGML_SYCL_DNNL
    const size_t       type_size_src0 = ggml_type_size(src0->type);
#endif
    const size_t       type_size_src1 = ggml_type_size(src1->type);

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // SRC1 strides
    int64_t                          s11 = nb11 / type_size_src1;
    int64_t                          s12 = nb12 / type_size_src1;
    int64_t                          s13 = nb13 / type_size_src1;
    ggml_sycl_pool_alloc<sycl::half> src1_f16_alloc(ctx.pool());

    // convert src1 to fp16
    if (src1->type != GGML_TYPE_F16) {
        scope_op_debug_print    scope_dbg_print(__func__, "/to_fp16_nc_sycl", dst, /*num_src=*/2,
                                                " : converting src1 to fp16");

#if GGML_SYCL_DNNL
        // iterate tensor dims and find the slowest moving dim and stride
        int last_dim=0;
        int last_str=0;
        size_t largest_str=0;
        for(int i = 0; i< 4; i++){
            // last stride is always the largest
            if(src1->nb[i] == largest_str){
                if(src1->ne[last_dim] == 1){
                    last_str = i;
                    last_dim = i;
                }
            }
            if(src1->nb[i] > largest_str){
                largest_str = src1->nb[i];
                last_str = i;
                last_dim = i;
            }

        }
        // oneDNN handles strided data and does not need overhead of ggml_get_to_fp16_nc_sycl
        const int64_t ne_src1 = src1->nb[last_str] * src1->ne[last_dim] / type_size_src1;
        src1_f16_alloc.alloc(ne_src1);
        const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src1->type, dst);
        GGML_ASSERT(to_fp16_sycl != nullptr);
        to_fp16_sycl(src1_f16, src1_f16_alloc.get(), ne_src1, queue);
        // same element layout as src1, so s11, s12, s13 still apply (also for oneMKL when oneDNN is disabled at runtime)
        src1_f16 = src1_f16_alloc.get();
# else
        const int64_t ne_src1 = ggml_nelements(src1);
        src1_f16_alloc.alloc(ne_src1);
        const to_fp16_nc_sycl_t to_fp16_nc_sycl = ggml_get_to_fp16_nc_sycl(src1->type);
        GGML_ASSERT(to_fp16_nc_sycl != nullptr);
        to_fp16_nc_sycl(src1_f16, src1_f16_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, queue);

        src1_f16 = src1_f16_alloc.get();
        s11      = ne10;
        s12      = ne11 * s11;
        s13      = ne12 * s12;

        is_src1_cont_2 = true;
#endif
    }

    ggml_sycl_pool_alloc<sycl::half> dst_f16(ctx.pool());

    dpct::library_data_t mkl_compute_type = dpct::library_data_t::real_float;
    dpct::library_data_t mkl_data_type    = dpct::library_data_t::real_float;

    // dst strides
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    const float alpha_f32 = 1.0f;
    const float beta_f32  = 0.0f;

    const void * alpha = &alpha_f32;
    const void * beta  = &beta_f32;

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);
    GGML_ASSERT(ne01 == static_cast<int64_t>(nb1/nb0));
    GGML_ASSERT(ne10 == ne00);

    // broadcast factors
    const int64_t r2 = ne12 / ne02;
    const int64_t r3 = ne13 / ne03;

#if GGML_SYCL_DNNL
    if (g_ggml_sycl_enable_dnn && ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
            int64_t str_a0 = nb00 / type_size_src0;
            int64_t str_a1 = nb01 / type_size_src0;
            int64_t str_a2 = nb02 / type_size_src0;

            int64_t str_b0 = nb10 / type_size_src1;
            int64_t str_b1 = nb11 / type_size_src1;
            int64_t str_b2 = nb12 / type_size_src1;

            // GGML_SYCL_DNNL_BCAST_UPSTREAM=1 (upstream #33214): one oneDNN call for every batch broadcast, with the
            // 4D descriptors of DnnlGemmWrapper::gemm. 0 (default): the release's 3D descriptors and its split into
            // sub-batch calls when neither batch count is 1 or equal.
            auto launch_gemm_for_batches = [&ctx, queue](const sycl::half *src0,
                                                const sycl::half *src1, float *dst,
                                                int64_t a0, int64_t a1, int64_t batcha,
                                                int64_t /*b0*/, int64_t b1, int64_t batchb,
                                                int64_t sa0, int64_t sa1, int64_t sa2,
                                                int64_t sb0, int64_t sb1, int64_t sb2,
                                                int64_t sd2) {
                bool supported_broadcast = g_ggml_sycl_dnnl_bcast_upstream ? true
                        : batchb == batcha ? true
                        : batchb == 1 || batcha == 1        ? true
                                                            : false;
                if (supported_broadcast) {
                    DnnlGemmWrapper::gemm(ctx, a1, b1, a0, src0,
                            DnnlGemmWrapper::to_dt<sycl::half>(), sa0, sa1, sa2, src1,
                            DnnlGemmWrapper::to_dt<sycl::half>(), sb0, sb1, sb2, dst,
                            DnnlGemmWrapper::to_dt<float>(), queue, batcha, batchb);
                } else {
                    // iterate over batches from smaller set of matrices (matrix 0)
                    int64_t batches0 = batcha;
                    int64_t batches1 = batchb;

                    if (batches0 > batches1) {
                        int64_t num_mul_mats = batches1;
                        int64_t sub_batch = batches0 / num_mul_mats;
                        // src0 is batched and bigger, shift and multiply with src1
                        for (int64_t i0 = 0; i0 < num_mul_mats; i0++) {
                            const sycl::half *src0_shifted = src0 + (sa2 * i0 * sub_batch);
                            const sycl::half *src1_shifted = src1 + (sb2 * i0);
                            float *dst_shifted = dst + (sd2 * i0 * sub_batch);
                            DnnlGemmWrapper::gemm(ctx, a1, b1, a0, src0_shifted,
                                    DnnlGemmWrapper::to_dt<sycl::half>(), sa0, sa1, sa2,
                                    src1_shifted, DnnlGemmWrapper::to_dt<sycl::half>(), sb0,
                                    sb1, sb2, dst_shifted, DnnlGemmWrapper::to_dt<float>(),
                                    queue, sub_batch, 1);
                        }
                    } else {
                        int64_t num_mul_mats = batches0;
                        int64_t sub_batch = batches1 / num_mul_mats;
                        // src1 is batched and bigger, shift and multiply with src0
                        for (int64_t i1 = 0; i1 < num_mul_mats; i1++) {
                            const sycl::half *src0_shifted = src0 + (sa2 * i1);
                            const sycl::half *src1_shifted = src1 + (sb2 * i1 * sub_batch);
                            float *dst_shifted = dst + (sd2 * i1 * sub_batch);
                            DnnlGemmWrapper::gemm(ctx, a1, b1, a0, src0_shifted,
                                    DnnlGemmWrapper::to_dt<sycl::half>(), sa0, sa1, sa2,
                                    src1_shifted, DnnlGemmWrapper::to_dt<sycl::half>(), sb0,
                                    sb1, sb2, dst_shifted, DnnlGemmWrapper::to_dt<float>(),
                                    queue, 1, sub_batch);
                        }
                    }
                }
            };

            const bool cont_batches_dim2_a = nb02 * ne02 == nb03;
            const bool cont_batches_dim2_b = nb12 * ne12 == nb13;
            const bool cont_batches_dim3_a = ne02 == 1 && nb02 * ne01 == nb03;
            const bool cont_batches_dim3_b = ne12 == 1 && nb12 * ne11 == nb13;
            if (cont_batches_dim2_a && cont_batches_dim2_b) {
                // A batch is considered contiguous if the dimension 2 is not strided
                int64_t batches0 = ne02 * ne03;
                int64_t batches1 = ne12 * ne13;
                launch_gemm_for_batches(src0_f16, src1_f16, dst_ddf, ne00, ne01, batches0,
                        ne10, ne11, batches1, str_a0, str_a1, str_a2, str_b0, str_b1,
                        str_b2, nb2 / sizeof(float));
            } else if (cont_batches_dim3_a && cont_batches_dim3_b) {
                // This case is similar to the one above with the difference that only the batch in dimension 3 is used and the dimension 2 is of size 1.
                int64_t batches0 = ne02 * ne03;
                int64_t batches1 = ne12 * ne13;
                int64_t str_a3 = nb03 / type_size_src0;
                int64_t str_b3 = nb13 / type_size_src1;
                launch_gemm_for_batches(src0_f16, src1_f16, dst_ddf, ne00, ne01, batches0,
                        ne10, ne11, batches1, str_a0, str_a1, str_a3, str_b0, str_b1,
                        str_b3, nb2 / sizeof(float));
            } else {
                for (int64_t b_a = 0; b_a < ne03; b_a++) {
                    const sycl::half *src0_f16_shifted
                            = src0_f16 + (nb03 * b_a / type_size_src0);
                    const sycl::half *src1_f16_shifted
                            = src1_f16 + (nb13 * b_a / type_size_src1);
                    float *dst_shifted = dst_ddf + (nb3 * b_a / sizeof(float));
                    int64_t batches0 = ne02;
                    int64_t batches1 = ne12;
                    launch_gemm_for_batches(src0_f16_shifted, src1_f16_shifted, dst_shifted,
                            ne00, ne01, batches0, ne10, ne11, batches1, str_a0, str_a1,
                            str_a2, str_b0, str_b1, str_b2, nb2 / sizeof(float));
                }
            }

    }
    else
#endif
    {
        if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
            // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
            const int64_t sma = ne02 == 1 ? nb03/nb00 : nb02/nb00;
            const int64_t smb = ne12 == 1 ? s13       : s12;

            // there is no broadcast and src0, src1 are contiguous across dims 2, 3
            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm_batch(*queue, oneapi::mkl::transpose::trans,
                                                        oneapi::mkl::transpose::nontrans, ne01, ne11, ne10, alpha,
                                                        src0_f16, dpct::library_data_t::real_half, nb01 / nb00, sma,
                                                        src1_f16, dpct::library_data_t::real_half, s11, smb, beta, dst_ddf,
                                                        mkl_data_type, ne0, ne1 * ne0, ne12 * ne13, mkl_compute_type)));
        } else {
            const int ne23 = ne12 * ne13;

            ggml_sycl_pool_alloc<const void *>         ptrs_src(ctx.pool(), 2 * ne23);
            ggml_sycl_pool_alloc<void *>               ptrs_dst(ctx.pool(), 1 * ne23);
            ggml_sycl_pool_alloc<matrix_info_t<float>> matrix_info(ctx.host_pool(), 1);

            sycl::range<3> block_dims(1, ne12, ne13);
            queue->submit([&](sycl::handler & cgh) {
                const void ** ptrs_src_get = ptrs_src.get();
                void **       ptrs_dst_get = ptrs_dst.get();
                size_t        nb12_scaled  = src1->type == GGML_TYPE_F16 ? nb12 : s12 * sizeof(sycl::half);
                size_t        nb13_scaled  = src1->type == GGML_TYPE_F16 ? nb13 : s13 * sizeof(sycl::half);
                cgh.parallel_for(sycl::nd_range<3>(block_dims, block_dims), [=](sycl::nd_item<3> item_ct1) {
                    k_compute_batched_ptrs(src0_f16, src1_f16, dst_ddf, ptrs_src_get, ptrs_dst_get, ne12, ne13, ne23, nb02,
                                           nb03, nb12_scaled, nb13_scaled, nbd2, nbd3, r2, r3, item_ct1);
                });
            });

            SYCL_CHECK(CHECK_TRY_ERROR(dpct::gemm_batch(
                *queue, oneapi::mkl::transpose::trans, oneapi::mkl::transpose::nontrans, ne01, ne11, ne10, alpha,
                (const void **) (ptrs_src.get() + 0 * ne23), dpct::library_data_t::real_half, nb01 / nb00,
                (const void **) (ptrs_src.get() + 1 * ne23), dpct::library_data_t::real_half, s11, beta,
                (void **) (ptrs_dst.get() + 0 * ne23), mkl_data_type, ne0, ne23, mkl_compute_type, matrix_info.get())));
        }
    }
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

enum class mul_mat_algo {
    DMMV         = 0,
    MMVQ         = 1,
    MUL_MAT_SYCL = 2,
};

inline bool ggml_sycl_supports_mmq(enum ggml_type type) {
    // TODO: accuracy issues in MMQ
    GGML_UNUSED(type);
    return false;
}

inline bool ggml_sycl_supports_reorder_mul_mat_sycl(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
            return true;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return !g_ggml_sycl_prioritize_dmmv;
        default:
            return false;
    }
}

inline bool ggml_sycl_supports_reorder_dmmv(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
            return true;
        default:
            return false;
    }
}

inline bool ggml_sycl_supports_reorder_mmvq(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}

static bool ggml_sycl_supports_reorder_esimd(enum ggml_type type) {
#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
#else
    GGML_UNUSED(type);
    return false;
#endif
}

static bool ggml_sycl_supports_dmmv(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            return true;
        default:
            return false;
    }
}

// Helper functions to unify device memory allocation for both async and sync paths
static inline void * sycl_ext_malloc_device(dpct::queue_ptr stream, size_t size) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        // async_malloc throws on out-of-memory; return nullptr like the sync path so callers can fall back.
        void * ptr = nullptr;
        try {
            ptr = syclex::async_malloc(*stream, sycl::usm::alloc::device, size);
        } catch (const sycl::exception & e) {
            GGML_LOG_WARN("%s: async_malloc of %zu bytes failed: %s\n", __func__, size, e.what());
            ggml_sycl_memtrace_fail(GGML_SYCL_MEM_ASYNC, size);
            return nullptr;
        }
        ggml_sycl_memtrace_add(GGML_SYCL_MEM_ASYNC, ptr, size);
        return ptr;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    return ggml_sycl_malloc_device(size, *stream);
}

static inline void sycl_ext_free(dpct::queue_ptr stream, void * ptr) {
    bool use_async = g_ggml_sycl_use_async_mem_op;
#if defined(GGML_SYCL_GRAPH) && SYCL_EXT_ONEAPI_ASYNC_MEMORY_ALLOC
    if (use_async) {
        ggml_sycl_memtrace_del(ptr);
        syclex::async_free(*stream, ptr);
        return;
    }
#else
    // If async allocation extension is not available, use_async should always be false.
    GGML_ASSERT(!use_async);
#endif
    ggml_sycl_free_device(ptr, *stream);
}

// RAII wrapper for temporary reorder buffers with optional host memory fallback.
// When device allocation fails and GGML_SYCL_HOST_MEM_FALLBACK is enabled,
// falls back to host memory so the reorder kernel can still run (over PCIe).
// Device access to host memory requires Linux kernel 6.8+ (Ubuntu 26.04+).
struct sycl_reorder_temp_buffer {
    void *          ptr  = nullptr;
    dpct::queue_ptr stream;

    sycl_reorder_temp_buffer(dpct::queue_ptr stream, size_t size) : stream(stream) {
        ptr = sycl_ext_malloc_device(stream, size);
#ifdef GGML_SYCL_HOST_MEM_FALLBACK
        if (!ptr) {
            ptr = sycl::malloc_host(size, *stream);
            if (ptr) {
                host_fallback = true;
                GGML_LOG_WARN("%s: device alloc of %zu bytes failed, using host memory fallback\n", __func__, size);
            }
        }
#endif
    }

    ~sycl_reorder_temp_buffer() {
        if (!ptr) {
            return;
        }
        if (host_fallback) {
            sycl::free(ptr, *stream);
        } else {
            sycl_ext_free(stream, ptr);
        }
    }

    explicit operator bool() const { return ptr != nullptr; }

    sycl_reorder_temp_buffer(const sycl_reorder_temp_buffer &)            = delete;
    sycl_reorder_temp_buffer & operator=(const sycl_reorder_temp_buffer &) = delete;

private:
    bool host_fallback = false;
};

// Reorder a 2D tensor of quantized blocks in place into [head of every block][tail of every block] without a
// full-size temporary copy. The head is the contiguous `head_bytes` at `head_offset` inside each block. Heads only
// move towards the front, so they are packed in chunks that never overwrite unread blocks. The tail overlaps
// blocks that are not packed yet, so `write_tail(x, ib, tail, nblocks)` first writes every block's remaining fields
// (in their final layout, relative to the start of the tail) into a side buffer that is copied to the end afterwards.
template <typename block_t, typename tail_fn_t>
static bool reorder_qw_planar(const char * name, uint8_t * data_device, size_t size, size_t head_offset,
                              size_t head_bytes, tail_fn_t write_tail, dpct::queue_ptr stream) {
    GGML_ASSERT(size % sizeof(block_t) == 0);
    GGML_ASSERT(head_offset + head_bytes <= sizeof(block_t));

    const int64_t nblocks    = size / sizeof(block_t);
    const size_t  tail_bytes = (sizeof(block_t) - head_bytes) * nblocks;

    sycl_reorder_temp_buffer tail_tmp(stream, tail_bytes);
    if (!tail_tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name, tail_bytes);
        return false;
    }
    uint8_t * tail_buf = static_cast<uint8_t *>(tail_tmp.ptr);

    const size_t  max_chunk_bytes = 32u << 20;
    const int64_t chunk_blocks    = std::max<int64_t>(1, std::min<int64_t>(nblocks, max_chunk_bytes / sizeof(block_t)));
    sycl_reorder_temp_buffer tmp(stream, chunk_blocks * sizeof(block_t));
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", name,
                      (size_t) chunk_blocks * sizeof(block_t));
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    sycl::event event = stream->parallel_for(nblocks, [=](auto i) {
        const int64_t ib = i;
        write_tail(((const block_t *) data_device)[ib], ib, tail_buf, nblocks);
    });
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait_and_throw();
    }

    for (int64_t b0 = 0; b0 < nblocks; b0 += chunk_blocks) {
        const int64_t n_chunk = std::min(chunk_blocks, nblocks - b0);

        SYCL_CHECK(CHECK_TRY_ERROR(event = stream->memcpy(tmp_buf, data_device + b0 * sizeof(block_t),
                                                          n_chunk * sizeof(block_t))));
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait();
        }

        uint8_t * head_ptr = data_device + b0 * head_bytes;
        event = stream->parallel_for(n_chunk, [=](auto i) {
            const int64_t   ib  = i;
            const uint8_t * src = tmp_buf + ib * sizeof(block_t) + head_offset;
            for (size_t j = 0; j < head_bytes; ++j) {
                head_ptr[ib * head_bytes + j] = src[j];
            }
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            event.wait_and_throw();
        }
    }

    SYCL_CHECK(CHECK_TRY_ERROR(event = stream->memcpy(data_device + head_bytes * nblocks, tail_buf, tail_bytes)));
    if (!g_ggml_sycl_use_async_mem_op) {
        event.wait();
    }
    return true;
}

static bool reorder_qw_q4_0(uint8_t * data_device, const int ncols, const int nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT((size_t) ncols * nrows / 2 == size / sizeof(block_q4_0) * (QK4_0 / 2));
    return reorder_qw_planar<block_q4_0>(__func__, data_device, size, offsetof(block_q4_0, qs), QK4_0 / 2,
        [](const block_q4_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q8_0(uint8_t * data_device, const int ncols, const int nrows, size_t size, size_t offset,
                            dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    GGML_ASSERT((size_t) ncols * nrows == size / sizeof(block_q8_0) * QK8_0);
    return reorder_qw_planar<block_q8_0>(__func__, data_device, size, offsetof(block_q8_0, qs), QK8_0,
        [](const block_q8_0 & x, int64_t ib, uint8_t * tail, int64_t) {
            ((sycl::half *) tail)[ib] = x.d;
        }, stream);
}

static bool reorder_qw_q4_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q4_K>(__func__, data_device, size, offsetof(block_q4_K, qs), QK_K / 2,
        [](const block_q4_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

// Reorder each Q8_0 expert slice into a self-contained [qs][d] SoA layout, a few experts at a time.
static bool reorder_qw_q8_0_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q8_0) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_q8_0));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_expert;
            const int          ib   = gb % blocks_per_expert;
            const block_q8_0 * x    = (const block_q8_0 *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * qs_ptr = base;
            auto * d_ptr  = (sycl::half *) (qs_ptr + (size_t) blocks_per_expert * QK8_0);

            for (int j = 0; j < QK8_0; ++j) {
                *((int8_t *) qs_ptr + ib * QK8_0 + j) = x[ib].qs[j];
            }
            d_ptr[ib] = x[ib].d;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each expert slice into a self-contained SoA layout.
// Like the MXFP4 version below, this goes a few experts at a time through a small temporary:
// a whole-tensor temporary (GBs for large MoE models) can exceed the VRAM left on a nearly full card.
static bool reorder_qw_q4_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q4_K) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_q4_K));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    // the queue is in-order: each chunk's copy into tmp_buf waits for the previous chunk's kernel
    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_expert;
            const int          ib   = gb % blocks_per_expert;
            const block_q4_K * x    = (const block_q4_K *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * qs_ptr     = base;
            auto * scales_ptr = qs_ptr + QK_K / 2 * blocks_per_expert;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + K_SCALE_SIZE * blocks_per_expert);

            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x[ib].qs[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x[ib].scales[j];
            }
            dm_ptr[ib] = x[ib].dm;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each Q5_K expert slice into [qs][qh][scales][dm], a few experts at a time (see Q4_K above).
static bool reorder_qw_q5_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q5_K) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_q5_K));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_expert;
            const int          ib   = gb % blocks_per_expert;
            const block_q5_K * x    = (const block_q5_K *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * qs_ptr     = base;
            auto * qh_ptr     = qs_ptr + (QK_K / 2) * blocks_per_expert;
            auto * scales_ptr = qh_ptr + (QK_K / 8) * blocks_per_expert;
            auto * dm_ptr     = (sycl::half2 *) (scales_ptr + K_SCALE_SIZE * blocks_per_expert);

            for (int j = 0; j < QK_K / 2; ++j) {
                qs_ptr[ib * (QK_K / 2) + j] = x[ib].qs[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                qh_ptr[ib * (QK_K / 8) + j] = x[ib].qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales_ptr[ib * K_SCALE_SIZE + j] = x[ib].scales[j];
            }
            dm_ptr[ib] = x[ib].dm;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each Q6_K expert slice into [ql][qh][scales][d], a few experts at a time (see Q4_K above).
static bool reorder_qw_q6_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_q6_K) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_q6_K));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int          gb   = gb_;
            const int          e    = gb / blocks_per_expert;
            const int          ib   = gb % blocks_per_expert;
            const block_q6_K * x    = (const block_q6_K *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *          base = chunk + (size_t) e * expert_bytes;

            auto * ql_ptr     = base;
            auto * qh_ptr     = ql_ptr + (QK_K / 2) * blocks_per_expert;
            auto * scales_ptr = qh_ptr + (QK_K / 4) * blocks_per_expert;
            auto * d_ptr      = (sycl::half *) (scales_ptr + (QK_K / 16) * blocks_per_expert);

            for (int j = 0; j < QK_K / 2; ++j) {
                ql_ptr[ib * (QK_K / 2) + j] = x[ib].ql[j];
            }
            for (int j = 0; j < QK_K / 4; ++j) {
                qh_ptr[ib * (QK_K / 4) + j] = x[ib].qh[j];
            }
            for (int j = 0; j < QK_K / 16; ++j) {
                scales_ptr[ib * (QK_K / 16) + j] = x[ib].scales[j];
            }
            d_ptr[ib] = x[ib].d;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

// Reorder each MXFP4 expert slice into [qs][e]: 16-byte nibble blocks, then one E8M0 byte per block.
// Experts are self-contained, so the tensor is reordered a few experts at a time through a small
// temporary: a whole-tensor temporary (hundreds of MB) can exceed the VRAM left on a nearly full card,
// and on Windows the driver then pages device memory out to host RAM instead of failing.
static bool reorder_qw_mxfp4_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    GGML_ASSERT(expert_bytes % sizeof(block_mxfp4) == 0);
    const int     blocks_per_expert = (int) (expert_bytes / sizeof(block_mxfp4));
    const size_t  max_chunk_bytes   = 32u << 20;
    const int64_t chunk_experts     = std::max<int64_t>(1, std::min<int64_t>(n_expert, (int64_t) (max_chunk_bytes / expert_bytes)));

    sycl_reorder_temp_buffer tmp(stream, (size_t) chunk_experts * expert_bytes);
    if (!tmp) {
        GGML_LOG_WARN("%s: failed to allocate %zu bytes for reorder temp buffer, skipping reorder\n", __func__,
                      (size_t) chunk_experts * expert_bytes);
        return false;
    }
    uint8_t * tmp_buf = static_cast<uint8_t *>(tmp.ptr);

    // the queue is in-order: each chunk's copy into tmp_buf waits for the previous chunk's kernel
    for (int64_t e0 = 0; e0 < n_expert; e0 += chunk_experts) {
        const int64_t n_chunk = std::min(chunk_experts, n_expert - e0);
        uint8_t *     chunk   = data_device + (size_t) e0 * expert_bytes;

        sycl::event copy_event;
        SYCL_CHECK(CHECK_TRY_ERROR(copy_event = stream->memcpy(tmp_buf, chunk, (size_t) n_chunk * expert_bytes)));
        if (!g_ggml_sycl_use_async_mem_op) {
            copy_event.wait();
        }

        const int total_blocks = blocks_per_expert * (int) n_chunk;
        auto reorder_event = stream->parallel_for(total_blocks, [=](auto gb_) {
            const int           gb   = gb_;
            const int           e    = gb / blocks_per_expert;
            const int           ib   = gb % blocks_per_expert;
            const block_mxfp4 * x    = (const block_mxfp4 *) (tmp_buf + (size_t) e * expert_bytes);
            uint8_t *           base = chunk + (size_t) e * expert_bytes;

            uint8_t * qs_ptr = base;
            uint8_t * e_ptr  = qs_ptr + (QK_MXFP4 / 2) * (size_t) blocks_per_expert;

            for (int j = 0; j < QK_MXFP4 / 2; ++j) {
                qs_ptr[(size_t) ib * (QK_MXFP4 / 2) + j] = x[ib].qs[j];
            }
            e_ptr[ib] = x[ib].e;
        });
        if (!g_ggml_sycl_use_async_mem_op) {
            reorder_event.wait_and_throw();
        }
    }
    return true;
}

static bool reorder_qw_q2_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q2_K>(__func__, data_device, size, offsetof(block_q2_K, qs), QK_K / 4,
        [](const block_q2_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * scales = tail;
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + (QK_K / 16) * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q3_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q3_K>(__func__, data_device, size, offsetof(block_q3_K, qs), QK_K / 4,
        [](const block_q3_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * hmask  = tail;
            uint8_t * scales = hmask + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                hmask[ib * (QK_K / 8) + j] = x.hmask[j];
            }
            for (int j = 0; j < 12; ++j) {
                scales[ib * 12 + j] = x.scales[j];
            }
            ((sycl::half *) (scales + 12 * nblocks))[ib] = x.d;
        }, stream);
}

// Reorder each Q3_K expert slice on its own.
static bool reorder_qw_q3_k_moe(uint8_t * data_device, size_t expert_bytes, int64_t n_expert, dpct::queue_ptr stream) {
    for (int64_t e = 0; e < n_expert; ++e) {
        if (!reorder_qw_q3_k(data_device + e * expert_bytes, expert_bytes, 0, stream)) {
            return false;
        }
    }
    return true;
}

static bool reorder_qw_q5_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q5_K>(__func__, data_device, size, offsetof(block_q5_K, qs), QK_K / 2,
        [](const block_q5_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh     = tail;
            uint8_t * scales = qh + (QK_K / 8) * nblocks;
            for (int j = 0; j < QK_K / 8; ++j) {
                qh[ib * (QK_K / 8) + j] = x.qh[j];
            }
            for (int j = 0; j < K_SCALE_SIZE; ++j) {
                scales[ib * K_SCALE_SIZE + j] = x.scales[j];
            }
            ((sycl::half2 *) (scales + K_SCALE_SIZE * nblocks))[ib] = x.dm;
        }, stream);
}

static bool reorder_qw_q6_k(uint8_t * data_device, size_t size, size_t offset, dpct::queue_ptr stream) {
    GGML_ASSERT(offset == 0);
    return reorder_qw_planar<block_q6_K>(__func__, data_device, size, offsetof(block_q6_K, ql), QK_K / 2,
        [](const block_q6_K & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh     = tail;
            uint8_t * scales = qh + (QK_K / 4) * nblocks;
            for (int j = 0; j < QK_K / 4; ++j) {
                qh[ib * (QK_K / 4) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 16; ++j) {
                scales[ib * (QK_K / 16) + j] = x.scales[j];
            }
            ((sycl::half *) (scales + (QK_K / 16) * nblocks))[ib] = x.d;
        }, stream);
}

static bool reorder_qw_iq3_s(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_s>(__func__, data_device, size, offsetof(block_iq3_s, qs), QK_K / 4,
        [](const block_iq3_s & x, int64_t ib, uint8_t * tail, int64_t nblocks) {
            uint8_t * qh       = tail;
            uint8_t * signs    = qh + (QK_K / 32) * nblocks;
            uint8_t * metadata = signs + (QK_K / 8) * nblocks + ib * (sizeof(ggml_half) + IQ3S_N_SCALE);
            for (int j = 0; j < QK_K / 32; ++j) {
                qh[ib * (QK_K / 32) + j] = x.qh[j];
            }
            for (int j = 0; j < QK_K / 8; ++j) {
                signs[ib * (QK_K / 8) + j] = x.signs[j];
            }
            *reinterpret_cast<ggml_half *>(metadata) = x.d;
            for (int j = 0; j < IQ3S_N_SCALE; ++j) {
                metadata[sizeof(ggml_half) + j] = x.scales[j];
            }
        }, stream);
}

static bool reorder_qw_iq3_xxs(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    return reorder_qw_planar<block_iq3_xxs>(__func__, data_device, size, offsetof(block_iq3_xxs, qs), 3 * QK_K / 8,
        [](const block_iq3_xxs & x, int64_t ib, uint8_t * tail, int64_t) {
            reinterpret_cast<ggml_half *>(tail)[ib] = x.d;
        }, stream);
}

// IQ4_NL / IQ4_XS: the qs go to the front, everything before them (d, plus the IQ4_XS scales) is the block's
// record in the tail
template <typename block_t>
static bool reorder_qw_iq4(uint8_t * data_device, size_t size, dpct::queue_ptr stream) {
    constexpr size_t record_size = offsetof(block_t, qs);
    return reorder_qw_planar<block_t>(__func__, data_device, size, record_size, sizeof(block_t) - record_size,
        [](const block_t & x, int64_t ib, uint8_t * tail, int64_t) {
            const uint8_t * record = reinterpret_cast<const uint8_t *>(&x);
            for (size_t j = 0; j < record_size; ++j) {
                tail[ib * record_size + j] = record[j];
            }
        }, stream);
}

static bool reorder_qw(const ggml_tensor * src0, dpct::queue_ptr stream) {
    uint8_t * data_device = (uint8_t *) src0->data;
    size_t ncols = src0->ne[0];
    size_t nrows = src0->ne[1];
    size_t size = ggml_nbytes(src0);

    // MoE expert weights are addressed per expert via nb[2], so each slice must
    // remain self-contained after reorder.
    if (src0->ne[2] > 1) {
        GGML_ASSERT((size_t) size == (size_t) src0->ne[2] * src0->nb[2]);
        switch (src0->type) {
            case GGML_TYPE_Q8_0:
                return reorder_qw_q8_0_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q3_K:
                return reorder_qw_q3_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q4_K:
                return reorder_qw_q4_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q5_K:
                return reorder_qw_q5_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_Q6_K:
                return reorder_qw_q6_k_moe(data_device, src0->nb[2], src0->ne[2], stream);
            case GGML_TYPE_MXFP4:
                return reorder_qw_mxfp4_moe(data_device, src0->nb[2], src0->ne[2], stream);
            default:
                return false;
        }
    }

    switch (src0->type) {
        case GGML_TYPE_Q4_0:
            return reorder_qw_q4_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q8_0:
            return reorder_qw_q8_0(data_device, ncols, nrows, size, 0, stream);
        case GGML_TYPE_Q2_K:
            return reorder_qw_q2_k(data_device, size, 0, stream);
        case GGML_TYPE_Q3_K:
            return reorder_qw_q3_k(data_device, size, 0, stream);
        case GGML_TYPE_Q4_K:
            return reorder_qw_q4_k(data_device, size, 0, stream);
        case GGML_TYPE_Q5_K:
            return reorder_qw_q5_k(data_device, size, 0, stream);
        case GGML_TYPE_Q6_K:
            return reorder_qw_q6_k(data_device, size, 0, stream);
        case GGML_TYPE_IQ3_XXS:
            return reorder_qw_iq3_xxs(data_device, size, stream);
        case GGML_TYPE_IQ3_S:
            return reorder_qw_iq3_s(data_device, size, stream);
        case GGML_TYPE_IQ4_NL:
            return reorder_qw_iq4<block_iq4_nl>(data_device, size, stream);
        case GGML_TYPE_IQ4_XS:
            return reorder_qw_iq4<block_iq4_xs>(data_device, size, stream);
        default:
            return false;
    }
}

static bool should_reorder_tensor(ggml_backend_sycl_context& ctx, const ggml_tensor * dst) {
    return g_ggml_sycl_enable_optimize && //allow optimize, controlled by $GGML_SYCL_ENABLE_OPT
           ctx.opt_feature.reorder &&      //allow this device due to good perf, skip the devices with bad perf.
           dst->op == GGML_OP_MUL_MAT &&   //limit to some supported cases of Q4_0, to do for more cases.
           // ne[1] <= 8 so multi-column decode (spec / MTP verify) also bootstraps the reorder;
           // all reorderable types have a _switch_ncols kernel.
           dst->src[1]->ne[1] <= ggml_sycl_mmvq_max_cols(dst->src[0]->type) && dst->src[1]->ne[2]==1 && dst->src[1]->ne[3]==1;
}

static void opt_for_reorder(ggml_backend_sycl_context * ctx, const ggml_tensor * src0, const ggml_tensor * /* src1 */,
                            ggml_tensor * dst, mul_mat_algo mm_algorithm) {
    if (!should_reorder_tensor(*ctx, dst)) {
        return;
    }

    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.reorder) {
        return;  // Skip permutations and already reordered tensors
    }

    switch (mm_algorithm) {
        case mul_mat_algo::DMMV:
            if (!ggml_sycl_supports_reorder_dmmv(src0->type)) {
                return;
            }
            break;
        case mul_mat_algo::MMVQ:
            if (!ggml_sycl_supports_reorder_mmvq(src0->type)) {
                return;
            }
            break;
        case mul_mat_algo::MUL_MAT_SYCL:
            if (!ggml_sycl_supports_reorder_mul_mat_sycl(src0->type)) {
                return;
            }
            break;
    }

    if (reorder_qw(src0, ctx->stream())) {
        extra->optimized_feature.reorder = true;  // Used to decode/dequan in next steps and avoid re-reordering
    }
}

// Lazily reorder supported MoE expert weights once their fused path is used.
static void opt_for_reorder_id(ggml_backend_sycl_context * ctx, const ggml_tensor * src0) {
    if (!g_ggml_sycl_enable_optimize || !ctx->opt_feature.reorder) {
        return;
    }
    // GGML_SYCL_MMID_NO_REORDER=1: keep the expert weights in their file layout. A reordered expert matrix cannot use
    // the tiled MoE kernel, so 512-token prompt batches fall back to the fused GEMV (B70: 5.6 ms per q4_K call, 46 % of
    // the reading time); unreordered, single tokens go through the MoE GEMV instead of the reorder kernel.
    static const bool no_reorder = [] { const char * e = getenv("GGML_SYCL_MMID_NO_REORDER"); return e && atoi(e) != 0; }();
    if (no_reorder) {
        return;
    }
    // GGML_SYCL_MMID_NO_REORDER_Q8=1 (local, opt-in): keep only the Q8_0 expert tensors in their file layout, so the
    // q8_0 tiled MoE kernel / GGML_SYCL_MOE_Q8_WIDE / GGML_SYCL_MOE_Q8_ALIGNED stay reachable (a reordered Q8_0 expert
    // matrix cannot use them) while every other type keeps the reorder. Default unset: Q8_0 is reordered.
    static const bool no_reorder_q8 = [] { const char * e = getenv("GGML_SYCL_MMID_NO_REORDER_Q8"); return e && atoi(e) != 0; }();
    if (no_reorder_q8 && src0->type == GGML_TYPE_Q8_0) {
        return;
    }
    if (src0->type != GGML_TYPE_Q8_0 && src0->type != GGML_TYPE_Q3_K && src0->type != GGML_TYPE_Q4_K &&
        src0->type != GGML_TYPE_Q5_K && src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_MXFP4) {
        return;
    }
    // The MXFP4 reorder kernels use 8-byte vector loads, so every expert slice must stay aligned.
    if (src0->type == GGML_TYPE_MXFP4 && (src0->nb[2] % 16 != 0 || (uintptr_t) src0->data % 16 != 0)) {
        return;
    }
    // The grouped GEMM loads reordered Q3_K qs and hmask as 16-byte vectors.
    if (src0->type == GGML_TYPE_Q3_K && ((src0->nb[2] / sizeof(block_q3_K)) % 16 != 0 || (uintptr_t) src0->data % 16 != 0)) {
        return;
    }
    ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
    if (!extra || extra->optimized_feature.reorder) {
        return;
    }
    if (reorder_qw(src0, ctx->stream())) {
        extra->optimized_feature.reorder = true;
    }
}


static bool can_use_dequantize_mul_mat_vec(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // The F16/BF16 qk=1 kernel iterates with stride 2*DMMV_X, requiring ne[0] to be
    // a multiple of 2*DMMV_X. Quantized types use block-structured kernels that only
    // need ne[0] % DMMV_X == 0.
    const int64_t dmmv_x_required = (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F16) ?
                                    2*GGML_SYCL_DMMV_X : GGML_SYCL_DMMV_X;
    return ggml_sycl_supports_dmmv(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src0->ne[0] % dmmv_x_required == 0 && src1->ne[1] == 1;
}

// reordered weights of the types in ggml_sycl_xmx_supports_type() take the XMX kernel for wider batches
static bool can_use_xmx_batch(int device, const ggml_tensor * src0, const ggml_tensor * src1) {
#ifdef GGML_SYCL_MMVQ_HAS_XMX
    const auto * extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    return ggml_sycl_xmx_enabled(device) && ggml_sycl_xmx_supports_type(src0->type) && extra &&
           extra->optimized_feature.reorder && src1->ne[1] <= g_ggml_sycl_xmx_max_cols && src1->ne[2] == 1 &&
           src1->ne[3] == 1;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(src0);
    GGML_UNUSED(src1);
    return false;
#endif // GGML_SYCL_MMVQ_HAS_XMX
}

static bool can_use_mul_mat_vec_q(int device, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    return ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           (src1->ne[1] <= ggml_sycl_mmvq_max_cols(src0->type) || can_use_xmx_batch(device, src0, src1));
}

static bool can_use_mul_mat_q(const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    // mmvq and mmq need the __dp4a instruction which is available for gen12+
    // Workaround in https://github.com/ggml-org/llama.cpp/commit/95f84d5ce8b449a9b16009434aca800df504a02e
    if (!ggml_sycl_supports_mmq(src0->type) || src0->type == GGML_TYPE_IQ2_XXS) {
        return false;
    }
#if defined(GGML_SYCL_SUPPORT_XMX) && !defined(GGML_SYCL_FORCE_MMQ)
    if (src1->ne[1] > MMQ_MAX_BATCH_SIZE) {
        return false;
    }
#endif // GGML_SYCL_SUPPORT_XMX && !GGML_SYCL_FORCE_MMQ
    return src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
}

// F32 weights x 1-8 F32 columns: one work-group per output row, all columns at once
template <int WG, int MC = 8>
static void launch_mul_mat_f32_gemv(const float * x, const float * y, float * dst, int ncols_x, int nrows,
                                    int ny, dpct::queue_ptr stream) {
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) nrows * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int     row = it.get_group(0);
            const int     tid = it.get_local_id(0);
            const float * xr  = x + (size_t) row * ncols_x;
            float         acc[MC];
#pragma unroll
            for (int c = 0; c < MC; ++c) {
                acc[c] = 0.0f;
            }
            for (int k = tid; k < ncols_x; k += WG) {
                const float xv = xr[k];
#pragma unroll
                for (int c = 0; c < MC; ++c) {
                    if (c < ny) {
                        acc[c] += xv * y[(size_t) c * ncols_x + k];
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < MC; ++c) {
                if (c < ny) {
                    const float s = sycl::reduce_over_group(it.get_group(), acc[c], sycl::plus<float>());
                    if (tid == 0) {
                        dst[(size_t) c * nrows + row] = s;
                    }
                }
            }
        });
}

// F32 weights x 2-8 F32 columns, few rows: one work-group per (row, column). On the B70 the stock path takes 16-32 us
// for the 1- and 4-row matrices of a 5-token verify batch (16 Nov 2026); GGML_SYCL_F32_GEMV_RC=1: 1-15 rows, =2: also 16-127.
template <int WG>
static void launch_mul_mat_f32_gemv_rc(const float * x, const float * y, float * dst, int ncols_x, int nrows,
                                       int ny, dpct::queue_ptr stream) {
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) nrows * ny * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const int     g   = it.get_group(0);
            const int     row = g % nrows;
            const int     col = g / nrows;
            const int     tid = it.get_local_id(0);
            const float * xr  = x + (size_t) row * ncols_x;
            const float * yc  = y + (size_t) col * ncols_x;
            float         acc = 0.0f;
            for (int k = tid; k < ncols_x; k += WG) {
                acc += xr[k] * yc[k];
            }
            const float s = sycl::reduce_over_group(it.get_group(), acc, sycl::plus<float>());
            if (tid == 0) {
                dst[(size_t) col * nrows + row] = s;
            }
        });
}

// GGML_SYCL_F32_GEMV_SG (18 Nov 2026): one 16-lane sub-group per row, float4 loads, 4 rows per work-group, one column
static void launch_mul_mat_f32_gemv_sg(const float * x, const float * y, float * dst, int ncols_x, int nrows,
                                       dpct::queue_ptr stream) {
    constexpr int RPW = 4;
    const int     ngroups = (nrows + RPW - 1) / RPW;
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) ngroups * RPW * 16), sycl::range<1>(RPW * 16)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto sg   = it.get_sub_group();
            const int  row  = it.get_group(0) * RPW + (int) sg.get_group_linear_id();
            const int  lane = (int) sg.get_local_linear_id();
            if (row >= nrows) {
                return;
            }
            const sycl::float4 * xr = (const sycl::float4 *) (x + (size_t) row * ncols_x);
            const sycl::float4 * yv = (const sycl::float4 *) y;
            const int            n4 = ncols_x / 4;
            float                acc = 0.0f;
            for (int k = lane; k < n4; k += 16) {
                const sycl::float4 a = xr[k];
                const sycl::float4 b = yv[k];
                acc += a.x() * b.x() + a.y() * b.y() + a.z() * b.z() + a.w() * b.w();
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (lane == 0) {
                dst[row] = acc;
            }
        });
}

static bool ggml_sycl_mul_mat_f32_gemv(ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
                                       const ggml_tensor * src1, ggml_tensor * dst) {
    {
        static const int sg_mode = [] { const char * e = getenv("GGML_SYCL_F32_GEMV_SG"); return e ? atoi(e) : 0; }();
        if (sg_mode > 0 && dst->op == GGML_OP_MUL_MAT && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && src1->ne[1] * src1->ne[2] * src1->ne[3] == 1 && src0->ne[2] == 1 &&
            src0->ne[3] == 1 && (src0->ne[1] >= 128 || (sg_mode >= 2 && src0->ne[1] >= 16)) &&
            src0->ne[1] <= INT_MAX && src0->ne[0] <= INT_MAX && src0->ne[0] % 4 == 0 &&
            !ggml_backend_buffer_is_sycl_split(src0->buffer) && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
            ggml_is_contiguous(dst) && ((uintptr_t) src0->data % 16) == 0 && ((uintptr_t) src1->data % 16) == 0) {
            static bool told = false;
            if (!told) {
                told = true;
                fprintf(stderr, "[sycl] GGML_SYCL_F32_GEMV_SG: in use (first: %s, k=%lld rows=%lld)\n", dst->name,
                        (long long) src0->ne[0], (long long) src0->ne[1]);
            }
            launch_mul_mat_f32_gemv_sg((const float *) src0->data, (const float *) src1->data, (float *) dst->data,
                                       (int) src0->ne[0], (int) src0->ne[1], ctx.stream());
            return true;
        }
    }
    static const int rc_mode = [] {
        const char * e = getenv("GGML_SYCL_F32_GEMV_RC");
        return e ? atoi(e) : 0;
    }();
    static const bool enabled = [] {
        const char * e = getenv("GGML_SYCL_F32_GEMV");
        return e == nullptr || atoi(e) != 0;
    }();
    static const bool small_rows = [] {   // 1-15 rows with one 1024-wide work-group per row
        const char * e = getenv("GGML_SYCL_F32_GEMV_SMALL");
        return e != nullptr && atoi(e) != 0;
    }();
    static const int64_t max_cols = [] {   // GGML_SYCL_F32_GEMV_MAXCOLS (17 Nov 2026): up to 16 columns
        const char * e = getenv("GGML_SYCL_F32_GEMV_MAXCOLS");
        return (int64_t) (e ? std::max(1, std::min(16, atoi(e))) : 8);
    }();
    const int64_t ny = src1->ne[1] * src1->ne[2] * src1->ne[3];
    if (!enabled || dst->op != GGML_OP_MUL_MAT || src0->type != GGML_TYPE_F32 || src1->type != GGML_TYPE_F32 ||
        dst->type != GGML_TYPE_F32 || ny > max_cols || src0->ne[2] != 1 || src0->ne[3] != 1 ||
        (src0->ne[1] < 16 && !(small_rows && ny == 1) && !(rc_mode >= 1 && ny >= 2)) ||  /* 1-15 rows: 1 column only (4 columns: 28 vs 19 us) */ src0->ne[1] >= 128 ||  // measured: only 16-127 rows beat the stock path (48x2560: 10 vs 19 us)
        ggml_backend_buffer_is_sycl_split(src0->buffer) || !ggml_is_contiguous(src0) ||
        !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) || src0->ne[1] > INT_MAX || src0->ne[0] > INT_MAX) {
        return false;
    }
    static bool announced = false;
    if (!announced) {
        announced = true;
        fprintf(stderr, "[sycl] GGML_SYCL_F32_GEMV: F32-weight mat-vec in use (first: %s, k=%lld rows=%lld cols=%lld)\n",
                dst->name, (long long) src0->ne[0], (long long) src0->ne[1], (long long) ny);
    }
    const float * x = (const float *) src0->data;
    const float * y = (const float *) src1->data;
    float *       d = (float *) dst->data;
    if (ny > 8) {
        static bool said = false;
        if (!said) { said = true; fprintf(stderr, "[sycl] GGML_SYCL_F32_GEMV_MAXCOLS: in use (first: %s k=%lld rows=%lld cols=%lld)\n", dst->name, (long long) src0->ne[0], (long long) src0->ne[1], (long long) ny); }
    }
    if (ny >= 2 && ((rc_mode >= 1 && src0->ne[1] < 16) || (rc_mode >= 2 && src0->ne[1] < 128))) {
        launch_mul_mat_f32_gemv_rc<256>(x, y, d, (int) src0->ne[0], (int) src0->ne[1], (int) ny, ctx.stream());
    } else if (ny > 8 && src0->ne[1] < 16) {
        launch_mul_mat_f32_gemv<1024, 16>(x, y, d, (int) src0->ne[0], (int) src0->ne[1], (int) ny, ctx.stream());
    } else if (ny > 8 && src0->ne[1] < 128) {
        launch_mul_mat_f32_gemv<256, 16>(x, y, d, (int) src0->ne[0], (int) src0->ne[1], (int) ny, ctx.stream());
    } else if (ny > 8) {
        launch_mul_mat_f32_gemv<128, 16>(x, y, d, (int) src0->ne[0], (int) src0->ne[1], (int) ny, ctx.stream());
    } else if (src0->ne[1] < 16) {
        launch_mul_mat_f32_gemv<1024>(x, y, d, (int) src0->ne[0], (int) src0->ne[1], (int) ny, ctx.stream());
    } else if (src0->ne[1] < 128) {
        launch_mul_mat_f32_gemv<256>(x, y, d, (int) src0->ne[0], (int) src0->ne[1], (int) ny, ctx.stream());
    } else {
        launch_mul_mat_f32_gemv<128>(x, y, d, (int) src0->ne[0], (int) src0->ne[1], (int) ny, ctx.stream());
    }
    return true;
}

static void ggml_sycl_mul_mat(ggml_backend_sycl_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);

    if (ggml_sycl_mul_mat_f32_gemv(ctx, src0, src1, dst)) {
        return;
    }

    // Handle HADAMARAD hint given from further up the pipeline and pass it to the correct
    // kernel.
    //
    // The op check is not redundant: this backend also routes MUL_MAT_ID through here with a
    // stack copy of dst, which carries MUL_MAT_ID's own op_params. ggml_mul_mat_set_hint()
    // asserts GGML_OP_MUL_MAT for the same reason.
    if (dst->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(dst, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
        ggml_sycl_op_fwht(ctx, src1, dst)) {
        return;
    }

    // A verify batch of 9..256 tokens (speculative drafts longer than the MMVQ limit) on a quantized matrix would take
    // the dequantize-to-f16 + GEMM path below, which needs an f16 copy of the whole matrix from the pool: 1-2.5 GB for
    // the output projection, which does not fit next to a full model and aborts. Slice those batches through MMVQ
    // instead, MMVQ_MAX_BATCH_SIZE columns at a time, for matrices whose f16 copy would be large. Full slices of 8 come
    // first: test-backend-ops (forced on, GGML_SYCL_MMVQ_SLICE_MIB=0) passes every MUL_MAT case that way except
    // n = 9 at k = 96 (the 1-column tail goes to DMMV), and fails every n = 9 case when split 7 + 2 or 6 + 3 (not
    // understood yet). Rows must be a multiple of 256, as every model's output projection is.
    {
        static const bool    slice_on  = [] { const char * e = getenv("GGML_SYCL_MMVQ_SLICE"); return !e || atoi(e) != 0; }();
        static const int64_t slice_min = [] { const char * e = getenv("GGML_SYCL_MMVQ_SLICE_MIB"); return (int64_t) (e ? atoll(e) : 256) << 20; }();
        // MERGE (unified/main): the slice width is the 27B line's per-type limit (ggml_sycl_mmvq_max_cols: 8 unless
        // GGML_SYCL_Q4K_V3 / GGML_SYCL_Q6K_V3 are set), the rest of the block is the Flash Next line's. With those
        // switches unset slice_w == MMVQ_MAX_BATCH_SIZE and this is exactly the Flash Next block.
        // GGML_SYCL_MMVQ_SLICE_ALL=N (17 Nov 2026): 9..N columns (2-3 conversations' verify batches) take the slices on
        // every quantized matrix, not only the large ones; GGML_SYCL_MMVQ_SLICE_SPLIT=1: equal slices (10 = 5 + 5)
        static const int64_t slice_all = [] { const char * e = getenv("GGML_SYCL_MMVQ_SLICE_ALL"); return (int64_t) (e ? atoi(e) : 0); }();
        static const bool    slice_even = [] { const char * e = getenv("GGML_SYCL_MMVQ_SLICE_SPLIT"); return e && atoi(e) == 1; }();
        static const int64_t slice_max  = [] { const char * e = getenv("GGML_SYCL_MMVQ_SLICE_MAX"); return (int64_t) (e ? std::max(256, atoi(e)) : 256); }();
        const int64_t ncols = src1->ne[1];
        const int64_t slice_w = ggml_is_quantized(src0->type) ? ggml_sycl_mmvq_max_cols(src0->type) : MMVQ_MAX_BATCH_SIZE;
        const bool small_batch = ncols <= slice_all;
        // GGML_SYCL_MMVQ_SLICE_DEBUG=1 (diagnostic, 18 Nov 2026): the DISTINCT (dst name, cols, src0 type, rows) MUL_MAT calls (at most 400) with 9 or more columns that
        // reach this point, with every term of the slice condition below (which batches take or miss the slices)
        static const bool slice_dbg = [] { const char * e = getenv("GGML_SYCL_MMVQ_SLICE_DEBUG"); return e && atoi(e) != 0; }();
        if (slice_dbg && ncols >= 9 && dst->op == GGML_OP_MUL_MAT) {
            // only DISTINCT shape keys (dst name, cols, src0 type, src0 rows), at most 400 lines: the 23-column warm-up
            // batches used up the first 40 lines, request-time wide batches did not show
            static std::mutex                 dbg_mx;
            static std::set<std::string>      dbg_seen;
            bool                              dbg_new = false;
            {
                std::lock_guard<std::mutex> lk(dbg_mx);
                if (dbg_seen.size() < 400) {
                    dbg_new = dbg_seen.insert(std::string(dst->name) + "|" + std::to_string(ncols) + "|" + ggml_type_name(src0->type) + "|" +
                                              std::to_string(src0->ne[1])).second;
                }
            }
            if (dbg_new) {
                fprintf(stderr, "[sycl] GGML_SYCL_MMVQ_SLICE_DEBUG: %s src0 %s [%lld x %lld] src1 %s cols=%lld dst %s: slice_on=%d split_buf=%d quant=%d "
                        "contig=%d/%d ne23=%lld/%lld slice_all=%lld slice_max=%lld f16_bytes=%lld slice_min=%lld\n",
                        dst->name, ggml_type_name(src0->type), (long long) src0->ne[0], (long long) src0->ne[1], ggml_type_name(src1->type),
                        (long long) ncols, ggml_type_name(dst->type), (int) slice_on, (int) ggml_backend_buffer_is_sycl_split(src0->buffer),
                        (int) ggml_is_quantized(src0->type), (int) ggml_is_contiguous(src1), (int) ggml_is_contiguous(dst),
                        (long long) src1->ne[2], (long long) src1->ne[3], (long long) slice_all, (long long) slice_max,
                        (long long) (src0->ne[0] * src0->ne[1] * (int64_t) sizeof(sycl::half)), (long long) slice_min);
            }
        }
        if (slice_on && dst->op == GGML_OP_MUL_MAT && !ggml_backend_buffer_is_sycl_split(src0->buffer) &&
            ggml_is_quantized(src0->type) && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ncols > slice_w && (ncols <= 256 || (ncols <= slice_max && !small_batch)) && src1->ne[2] == 1 && src1->ne[3] == 1 &&
            ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
            (src0->ne[0] % 256 == 0 || (small_batch && src0->ne[0] % ggml_blck_size(src0->type) == 0 && src0->ne[0] % QK8_1 == 0)) &&
            (small_batch || src0->ne[0] * src0->ne[1] * (int64_t) sizeof(sycl::half) >= slice_min)) {
            static const bool wide = [] { const char * e = getenv("GGML_SYCL_MMVQ_WIDE"); return e && atoi(e) != 0; }();
            ggml_tensor_extra_gpu * wx = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
            if (wide && small_batch && ncols <= 16 && !g_ggml_sycl_prioritize_dmmv && wx && !wx->optimized_feature.reorder &&
                (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_K) && g_ggml_sycl_enable_optimize &&
                ctx.opt_feature.reorder && ggml_sycl_supports_reorder_mmvq(src0->type) && reorder_qw(src0, ctx.stream())) {
                wx->optimized_feature.reorder = true;
            }
            if (wide && small_batch && ncols <= 16 && !g_ggml_sycl_prioritize_dmmv && wx && wx->optimized_feature.reorder &&
                (src0->type == GGML_TYPE_Q8_0 || src0->type == GGML_TYPE_Q4_K) && src0->ne[1] <= INT_MAX) {
                const int64_t ne00   = src0->ne[0];
                const int     padded = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);
                const int     scy    = padded * (int) sizeof(block_q8_1) / QK8_1;
                ggml_sycl_pool_alloc<char> q8(ctx.pool(), (size_t) ncols * scy);
                quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>((const float *) src1->data, q8.get(), (int) ne00,
                                                                      (int) ncols, padded, ctx.stream());
                if (ggml_sycl_mmvq_reorder_wide(src0->type, src0->data, q8.get(), (float *) dst->data, (int) ne00,
                                                (int) src0->ne[1], (int) ncols, scy, (int) dst->ne[0], ctx.stream())) {
                    static bool said = false;
                    if (!said) { said = true; fprintf(stderr, "[sycl] GGML_SYCL_MMVQ_WIDE: in use (first: %s %s k=%lld rows=%lld cols=%lld)\n", dst->name, ggml_type_name(src0->type), (long long) ne00, (long long) src0->ne[1], (long long) ncols); }
                    return;
                }
            }
            const int64_t nslices = (ncols + slice_w - 1) / slice_w;
            const int64_t step    = (small_batch && slice_even) ? (ncols + nslices - 1) / nslices : slice_w;
            if (ncols > 256) {
                static std::atomic<int> said{0};
                if (said.fetch_add(1) < 20) { fprintf(stderr, "[sycl] GGML_SYCL_MMVQ_SLICE_MAX: %s %s rows=%lld cols=%lld on the slice path\n", dst->name, ggml_type_name(src0->type), (long long) src0->ne[1], (long long) ncols); }
            }
            if (small_batch && src0->ne[0] * src0->ne[1] * (int64_t) sizeof(sycl::half) < slice_min) {
                static bool said = false;
                if (!said) { said = true; fprintf(stderr, "[sycl] GGML_SYCL_MMVQ_SLICE_ALL: in use (first: %s %s k=%lld rows=%lld cols=%lld, step %lld)\n", dst->name, ggml_type_name(src0->type), (long long) src0->ne[0], (long long) src0->ne[1], (long long) ncols, (long long) step); }
            }
            for (int64_t c = 0; c < ncols; c += step) {
                const int64_t n = std::min<int64_t>(step, ncols - c);
                ggml_tensor s1 = *src1;
                ggml_tensor d  = *dst;
                s1.ne[1] = n;
                s1.nb[2] = s1.nb[3] = s1.nb[1] * n;
                s1.data  = (char *) src1->data + c * src1->nb[1];
                d.ne[1]  = n;
                d.nb[2]  = d.nb[3] = d.nb[1] * n;
                d.data   = (char *) dst->data + c * dst->nb[1];
                d.src[1] = &s1;
                ggml_sycl_mul_mat(ctx, src0, &s1, &d);
            }
            return;
        }
    }

    const bool split = ggml_backend_buffer_is_sycl_split(src0->buffer);
    int64_t min_compute_capability = INT_MAX;

    if (split) {
        ggml_backend_sycl_split_buffer_type_context * buft_ctx =
            (ggml_backend_sycl_split_buffer_type_context *) src0->buffer->buft->context;
        auto & tensor_split = buft_ctx->tensor_split;
        for (int id = 0; id < ggml_sycl_info().device_count; ++id) {
            // skip devices that are not going to do any work:
            if (tensor_split[id] >= (id + 1 < ggml_sycl_info().device_count ? tensor_split[id + 1] : 1.0f)) {
                continue;
            }

            if (min_compute_capability > ggml_sycl_info().devices[id].cc) {
                min_compute_capability = ggml_sycl_info().devices[id].cc;
            }
        }
    } else {
        min_compute_capability = ggml_sycl_info().devices[ctx.device].cc;
    }

    // check data types and tensor shapes for custom matrix multiplication kernels:
    bool use_dequantize_mul_mat_vec = can_use_dequantize_mul_mat_vec(src0, src1, dst);
    if (src1->ne[1] == 1 && ggml_sycl_xmx_min_cols(src0->type) == 1 && can_use_xmx_batch(ctx.device, src0, src1)) {
        use_dequantize_mul_mat_vec = false;
    }
#ifdef GGML_SYCL_F16
    // dmmv may convert src1 to f16 in this build [TAG_GGML_PREC]
    use_dequantize_mul_mat_vec = use_dequantize_mul_mat_vec && ggml_sycl_src1_f16_ok(dst);
#endif

    bool use_mul_mat_vec_q = can_use_mul_mat_vec_q(ctx.device, src0, src1, dst);

    bool use_mul_mat_q = can_use_mul_mat_q(src0, src1, dst);

    // When reorder is enabled, both ESIMD, MMVQ and DMMV kernels may be used. For
    // best performance use ESIMD when supported, followed by MMVQ, and finally DMMV.
    // But the reordered ESIMD path cannot be used without reordered MMVQ. A later
    // multi-token call (ne[1] in 2..8) will take the MMVQ path and it would read the
    // reordered bytes as if they were still the unreordered layout.

    if (!g_ggml_sycl_prioritize_dmmv && ((should_reorder_tensor(ctx, dst) &&
                                          ggml_sycl_supports_reorder_mmvq(src0->type)))) {
        bool use = g_ggml_sycl_enable_esimd && ggml_sycl_supports_reorder_esimd(src0->type);
        // Arc770 get benefit with Q4_0 by skipping MMVQ path
        if (!(ggml_sycl_info().devices[ctx.device].hw_info.arch ==
                    gpu_arch::intel_gpu_acm_g10 &&
                src0->type == GGML_TYPE_Q4_0)) {
            use = use || !use_mul_mat_vec_q;
        }
        use_dequantize_mul_mat_vec = use_dequantize_mul_mat_vec && use;
    }

    if (!split && src0->type == GGML_TYPE_F16 && ggml_is_permuted(src0) && ggml_is_permuted(src1) && src1->ne[1] == 1) {
        // TODO: Refactor and cleanup of mul mat dispatching.
        if (src0->ne[3] == 1 && src1->ne[3] == 1) {
            // KQ single-batch
            // mmv p021 was specific for these dimensions
            ggml_sycl_mul_mat_vec_p021(ctx, src0, src1, dst);
        } else {
            // The kernel from the if path is faster for that specific case, but does not support all mul mats.
            ggml_sycl_mul_mat_batched_sycl(ctx, src0, src1, dst);
        }
    } else if (!split && src0->type == GGML_TYPE_F16 && !ggml_is_contiguous(src0) && !ggml_is_transposed(src1) && src1->ne[1] == 1 && src1->ne[3] == 1) {
        // KQV single-batch
        ggml_sycl_mul_mat_vec_nc(ctx, src0, src1, dst);
    } else if (!split && src0->type == GGML_TYPE_F16 && !ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2] * src1->ne[3] > 1) {
        // KQ + KQV multi-batch
        ggml_sycl_mul_mat_batched_sycl(ctx, src0, src1, dst);
    } else if (use_dequantize_mul_mat_vec) {
        opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::DMMV);
        ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_dequantize_mul_mat_vec);
    } else if (use_mul_mat_vec_q) {
        opt_for_reorder(&ctx, src0, src1, dst, mul_mat_algo::MMVQ);
        ggml_tensor_extra_gpu * extra = static_cast<ggml_tensor_extra_gpu *>(src0->extra);
        if (extra && extra->optimized_feature.reorder) {
            ggml_sycl_op_mul_mat<quantize_and_reorder_q8_1_soa>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_q);
        } else {
            ggml_sycl_op_mul_mat<quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_vec_q);
        }
    } else if (use_mul_mat_q) {
        ggml_sycl_op_mul_mat<quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_q);
    } else {
        ggml_sycl_op_mul_mat<no_quantize_q8_1>(ctx, src0, src1, dst, ggml_sycl_op_mul_mat_sycl);
    }
}

// {mul_mat(gate), mul_mat(up), GLU} over the standard (non-reorder) weight layout,
// for quant pairs the reorder kernel does not cover (mixed gate/up types, e.g. UD-Q4_K_XL's
// iq4_xs gate + q5_K up). Two launches replace five: one shared q8_1 quantization and one
// dual-GEMV+GLU.
static bool ggml_sycl_mul_mat_glu_mmvq_plain(ggml_backend_sycl_context & ctx, ggml_tensor * glu,
                                             ggml_tensor * gate, ggml_tensor * up, const ggml_tensor * wu,
                                             const ggml_tensor * wg, const ggml_tensor * act) {
    // weights already migrated to the reorder layout would be misread by the plain kernel
    const auto * extra_u = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * extra_g = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    if ((extra_u && extra_u->optimized_feature.reorder) || (extra_g && extra_g->optimized_feature.reorder)) {
        return false;
    }

    // the plain kernel only covers q5_K / iq4_xs pairs: bail before quantizing the activation
    const auto plain_type = [](ggml_type t) { return t == GGML_TYPE_Q5_K || t == GGML_TYPE_IQ4_XS; };
    if (!plain_type(wu->type) || !plain_type(wg->type)) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (plain layout)");

    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream = ctx.stream();
    const int src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
        (size_t) ne11 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char * src1_ddq = src1_q8_alloc.get();

    quantize_row_q8_1_sycl<quantize_q8_1>((const float *) act->data, src1_ddq, (int) ne00, (int) ne11,
                                          src1_padded_cols, stream);

    return ggml_sycl_mul_mat_vec_q_glu_plain(wg->type, wu->type, ggml_get_glu_op(glu), wg->data, wu->data,
                                             src1_ddq, (float *) glu->data, (int) ne00, (int) wu->ne[1],
                                             (int) ne11,
                                             /*stride_col_y=*/src1_padded_cols / QK8_1,
                                             /*stride_col_dst=*/(int) glu->ne[0], stream);
    GGML_UNUSED(gate);
}

// Gate and up weights of one type on the XMX engines: one launch reads the activations once and applies the GLU.
// Both weights must already be in the reorder layout. Returns false if the kernel declined.
static bool ggml_sycl_mul_mat_glu_xmx(ggml_backend_sycl_context & ctx,
                                      ggml_tensor *               glu,
                                      ggml_tensor *               up,
                                      const ggml_tensor *         wu,
                                      const ggml_tensor *         wg,
                                      const ggml_tensor *         act) {
    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);
    const int       stride_y_bytes   = src1_padded_cols * (int) sizeof(block_q8_1) / QK8_1;

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (XMX)");

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(), (size_t) ne11 * stride_y_bytes);
    char *                     src1_ddq = src1_q8_alloc.get();

    quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>((const float *) act->data, src1_ddq, (int) ne00, (int) ne11,
                                                          src1_padded_cols, stream);

    return ggml_sycl_mul_mat_vec_q_glu_xmx(ctx.device, wu->type, ggml_get_glu_op(glu), wu->data, wg->data, src1_ddq,
                                           (float *) glu->data, (int) ne00, (int) wu->ne[1], (int) ne11, stride_y_bytes,
                                           /*stride_col_dst=*/(int) glu->ne[0], stream);
}

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
// {mul_mat(gate), mul_mat(up), GLU} on the reorder layout via the ESIMD DMMV kernel, for
// same-type K-quant or Q8_0 pairs and a single activation column. It reads the F32 activation
// directly, so one launch replaces three and no q8_1 quantization is needed.
static bool ggml_sycl_mul_mat_glu_dmmv_esimd(ggml_backend_sycl_context & ctx, ggml_tensor * glu,
                                             ggml_tensor * gate, ggml_tensor * up, const ggml_tensor * wu,
                                             const ggml_tensor * wg, const ggml_tensor * act) {
    // the kernel reads the activation while writing the output; glu may reuse the dead activation's memory
    const char * act_begin = (const char *) act->data;
    const char * glu_begin = (const char *) glu->data;
    if (act_begin < glu_begin + ggml_nbytes(glu) && glu_begin < act_begin + ggml_nbytes(act)) {
        return false;
    }

    // install the reorder (SoA) layout the kernel needs, as the unfused DMMV path would
    opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::DMMV);
    opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::DMMV);

    const auto * extra_u = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * extra_g = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    if (!extra_u || !extra_g || !extra_u->optimized_feature.reorder || !extra_g->optimized_feature.reorder) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU (ESIMD)");

    return ggml_sycl_dequantize_mul_mat_vec_glu_reorder_esimd(wu->type, ggml_get_glu_op(glu), wu->data, wg->data,
                                                              (const float *) act->data, (float *) glu->data,
                                                              (int) wu->ne[0], (int) wu->ne[1], ctx.stream());
}
#endif

// Fused dense-FFN mat-vec for the {mul_mat(gate), mul_mat(up), GLU} subgraph at node_idx.
// Returns false if it declined, in which case the caller runs the three nodes normally.
static bool ggml_sycl_mul_mat_glu_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    // GGML_SYCL_GLU_FUSE=0: run gate and up as two GEMVs plus the GLU op (A/B against the fused kernel)
    // GGML_SYCL_GLU_FUSE=2: fuse only multi-column launches (the 1-column fused kernel is slower than two GEMVs)
    static const int fuse = [] { const char * e = getenv("GGML_SYCL_GLU_FUSE"); return e ? atoi(e) : 1; }();
    if (fuse == 0) {
        return false;
    }
    if (fuse == 2 && cgraph->nodes[node_idx]->src[1] && cgraph->nodes[node_idx]->src[1]->ne[1] == 1) {
        return false;
    }
    if (!ggml_sycl_can_fuse(cgraph, node_idx, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {})) {
        return false;
    }

    ggml_tensor *       glu  = cgraph->nodes[node_idx + 2];
    ggml_tensor *       gate = glu->src[0];
    ggml_tensor *       up   = glu->src[1];
    const ggml_tensor * wu   = up->src[0];
    const ggml_tensor * wg   = gate->src[0];
    const ggml_tensor * act  = up->src[1];

    // this writes glu->data directly rather than the per-device row slices that
    // ggml_sycl_op_mul_mat() stitches back together, so it cannot serve split weights
    if (ggml_backend_buffer_is_sycl_split(wu->buffer) || ggml_backend_buffer_is_sycl_split(wg->buffer)) {
        return false;
    }

#ifdef GGML_SYCL_DMMV_HAS_ESIMD
    // single-column same-type K-quant or Q8_0 pairs take the ESIMD kernel, as the unfused mul-mats
    // would via DMMV; if the reorder layout could not be installed, fall through to mmvq
    if (g_ggml_sycl_enable_esimd && wu->type == wg->type && act->ne[1] == 1 &&
        ggml_sycl_supports_reorder_esimd(wu->type) &&
        ggml_sycl_mul_mat_glu_dmmv_esimd(ctx, glu, gate, up, wu, wg, act)) {
        return true;
    }
#endif

    // with DMMV prioritised the unfused path would not have gone through mmvq at all
    if (g_ggml_sycl_prioritize_dmmv) {
        return false;
    }

    // gate and up of one type the XMX kernel handles, it needs the reorder layout like the unfused mmvq path
    if (wg->type == wu->type && ggml_sycl_xmx_supports_type(wu->type) && gate->src[1] == act &&
        act->ne[1] >= ggml_sycl_xmx_min_cols(wu->type) && act->ne[1] <= g_ggml_sycl_xmx_glu_max_cols) {
        opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ);
        opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ);
        if (can_use_xmx_batch(ctx.device, wu, act) && can_use_xmx_batch(ctx.device, wg, act) &&
            ggml_sycl_mul_mat_glu_xmx(ctx, glu, up, wu, wg, act)) {
            return true;
        }
    }

    // the kernels below take up to MMVQ_MAX_BATCH_SIZE columns, a wider batch got here for the XMX kernel
    if (act->ne[1] > MMVQ_MAX_BATCH_SIZE) {
        return false;
    }

    // quant pairs the reorder kernel does not serve (mixed gate/up types, q5_K off BMG) take the
    // standard-layout fused path instead; same-type q4_K / q5_K keep the reorder path below
    const bool reorder_pair = wg->type == wu->type &&
        (wu->type == GGML_TYPE_Q4_K || (wu->type == GGML_TYPE_Q5_K && ggml_sycl_q5_k_mmvq_reuse(ctx.device)));
    if (!reorder_pair) {
        const auto is_plain_type = [](ggml_type type) {
            return type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ4_XS;
        };
        if (!is_plain_type(wu->type) || !is_plain_type(wg->type)) {
            return false;
        }
        return ggml_sycl_mul_mat_glu_mmvq_plain(ctx, glu, gate, up, wu, wg, act);
    }

    // past 5 columns the two unfused q5_K GEMVs are faster than the fused kernel
    if (wu->type == GGML_TYPE_Q5_K && act->ne[1] > 5) {
        return false;
    }

    // install the reorder (SoA) layout the fused kernel needs, as the unfused mmvq path would;
    // a no-op once done. after the bail checks so a declined op does not pay for it.
    opt_for_reorder(&ctx, wu, act, up, mul_mat_algo::MMVQ);
    opt_for_reorder(&ctx, wg, act, gate, mul_mat_algo::MMVQ);

    const auto * extra_u = static_cast<const ggml_tensor_extra_gpu *>(wu->extra);
    const auto * extra_g = static_cast<const ggml_tensor_extra_gpu *>(wg->extra);
    if (!extra_u || !extra_g || !extra_u->optimized_feature.reorder || !extra_g->optimized_feature.reorder) {
        return false;
    }

    // log the up mat-mul: glu's own srcs are the two intermediates the fusion never materialises
    scope_op_debug_print scope_dbg_print(__func__, up, /*num_src=*/2, " : fused with gate + GLU");

    const int64_t ne00 = wu->ne[0];
    const int64_t ne11 = act->ne[1];

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne00, MATRIX_ROW_PADDING);

    // one activation, quantized once and fully consumed into src1_ddq before the GEMV on this
    // in-order queue, so glu->data aliasing the dead activation needs no memory-range check
    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
                                             (size_t) ne11 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char *                     src1_ddq = src1_q8_alloc.get();

    quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>((const float *) act->data, src1_ddq, (int) ne00, (int) ne11,
                                                          src1_padded_cols, stream);

    return ggml_sycl_mul_mat_vec_q_glu_reorder(wu->type, ggml_get_glu_op(glu), wu->data, wg->data, src1_ddq,
                                               (float *) glu->data, (int) ne00, (int) wu->ne[1], (int) ne11,
                                               /*stride_col_y_bytes=*/src1_padded_cols * (int) sizeof(block_q8_1) /
                                                   QK8_1,
                                               /*stride_col_dst=*/(int) glu->ne[0], stream);
}

// Batch the run of consecutive L2_NORM siblings starting at node_idx into one launch.
// Returns the number of extra graph nodes consumed, or 0 if the run is shorter than two
// (the caller then runs the norm through the per-tensor kernel).
// GGML_SYCL_HC_MEAN=1: CONT(view_0 of G) -> ADD(view_1 of G) -> ... -> ADD(view_{n-1} of G) -> SCALE as one kernel
// (the Flash Next hyper-connection stream mean). Views are rows of the same tensor with one shared row stride, stream
// c starting c * ne0 floats after stream 0. Every intermediate must have a single use. Returns the nodes to skip.
static int ggml_sycl_stream_mean_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    static const bool on = [] { const char * e = getenv("GGML_SYCL_HC_MEAN"); return e && atoi(e) != 0; }();
    if (!on) {
        return 0;
    }
    ggml_tensor *       cont = cgraph->nodes[node_idx];
    const ggml_tensor * v0   = cont->src[0];
    if (cont->type != GGML_TYPE_F32 || v0 == nullptr || v0->op != GGML_OP_VIEW || v0->view_src == nullptr ||
        v0->type != GGML_TYPE_F32 || v0->nb[0] != sizeof(float) || v0->ne[2] != 1 || v0->ne[3] != 1 ||
        !ggml_is_contiguous(cont) || !ggml_are_same_shape(cont, v0) || !ggml_node_has_n_uses(cgraph, node_idx, 1)) {
        return 0;
    }
    const ggml_tensor * G    = v0->view_src;
    const int64_t       E    = v0->ne[0];
    const int64_t       T    = v0->ne[1];
    const size_t        S    = v0->nb[1];
    const char *        base = (const char *) v0->data;
    if (S % sizeof(float) != 0) {
        return 0;
    }

    int                 nv    = 1;
    const ggml_tensor * acc   = cont;
    ggml_tensor *       scale = nullptr;
    int                 last  = node_idx;
    for (int j = node_idx + 1; j < cgraph->n_nodes; ++j) {
        ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_is_empty(nj) || nj->op == GGML_OP_RESHAPE || nj->op == GGML_OP_TRANSPOSE ||
            nj->op == GGML_OP_VIEW || nj->op == GGML_OP_PERMUTE || nj->op == GGML_OP_NONE ||
            (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;  // not a launch
        }
        if (nj->op == GGML_OP_ADD && nj->src[0] == acc && nj->type == GGML_TYPE_F32 && ggml_is_contiguous(nj) &&
            ggml_are_same_shape(nj, cont)) {
            const ggml_tensor * vj = nj->src[1];
            if (nv >= 8 || vj == nullptr || vj->op != GGML_OP_VIEW || vj->view_src != G || vj->type != GGML_TYPE_F32 ||
                vj->nb[0] != sizeof(float) || vj->nb[1] != S || vj->ne[0] != E || vj->ne[1] != T ||
                (const char *) vj->data != base + (size_t) nv * E * sizeof(float) || !ggml_node_has_n_uses(cgraph, j, 1)) {
                return 0;
            }
            acc = nj;
            nv++;
            continue;
        }
        if (nj->op == GGML_OP_SCALE && nj->src[0] == acc && nv >= 2 && nj->type == GGML_TYPE_F32 &&
            ggml_is_contiguous(nj) && ggml_are_same_shape(nj, cont)) {
            scale = nj;
            last  = j;
        }
        break;
    }
    if (scale == nullptr) {
        return 0;
    }

    static bool announced = false;
    if (!announced) {
        announced = true;
        fprintf(stderr, "[sycl] GGML_SYCL_HC_MEAN: fused stream mean in use (first: %s, %d streams, %lld x %lld)\n",
                scale->name, nv, (long long) E, (long long) T);
    }
    float sc;
    float bias;
    memcpy(&sc, (const float *) scale->op_params + 0, sizeof(float));
    memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));
    const float *  src = (const float *) base;
    float *        dst = (float *) scale->data;
    const int64_t  n   = E * T;
    const int64_t  Sf  = (int64_t) (S / sizeof(float));
    const int      nvc = nv;
    constexpr int  WG  = 256;
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) ((n + WG - 1) / WG) * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) {
            const int64_t idx = it.get_global_id(0);
            if (idx >= n) {
                return;
            }
            const int64_t t = idx / E;
            const int64_t e = idx - t * E;
            const float * p = src + t * Sf + e;
            float         a = p[0];
            for (int c = 1; c < nvc; ++c) {
                a += p[(int64_t) c * E];
            }
            dst[idx] = sc * a + bias;
        });
    return last - node_idx;
}

static int ggml_sycl_l2_norm_batch_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    const ggml_tensor * node = cgraph->nodes[node_idx];
    if (ggml_sycl_info().device_count != 1 || node->type != GGML_TYPE_F32 ||
        node->src[0]->type != GGML_TYPE_F32 || node->src[0]->ne[0] >= 1024) {
        return 0;
    }

    ggml_tensor * batch[GGML_SYCL_L2_BATCH_MAX];
    int           count = 0;
    int           last  = node_idx;
    float         eps0;
    memcpy(&eps0, node->op_params, sizeof(float));

    // Conservative aliasing test: the batched norms run concurrently in one kernel,
    // so none may read what another writes, and none may write where another writes.
    auto overlaps = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * ab = (const char *) a->data;
        const char * bb = (const char *) b->data;
        return ab < bb + ggml_nbytes(b) && bb < ab + ggml_nbytes(a);
    };

    for (int j = node_idx; j < cgraph->n_nodes && count < GGML_SYCL_L2_BATCH_MAX; ++j) {
        ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_is_empty(nj) || nj->op == GGML_OP_RESHAPE || nj->op == GGML_OP_TRANSPOSE ||
            nj->op == GGML_OP_VIEW || nj->op == GGML_OP_PERMUTE || nj->op == GGML_OP_NONE ||
            (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;  // not a launch; cannot break a run of adjacent norms
        }
        if (nj->op != GGML_OP_L2_NORM || nj->type != GGML_TYPE_F32 ||
            nj->src[0]->type != GGML_TYPE_F32 || !ggml_are_same_shape(nj, node) ||
            !ggml_are_same_shape(nj->src[0], node->src[0])) {
            break;  // any other launch ends the run
        }
        bool same_nb = true;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (nj->nb[d] != node->nb[d] || nj->src[0]->nb[d] != node->src[0]->nb[d]) {
                same_nb = false;
                break;
            }
        }
        if (!same_nb) {
            break;  // one nb[] stride set is shared by the whole batch
        }
        float epsj;
        memcpy(&epsj, nj->op_params, sizeof(float));
        if (epsj != eps0) {
            break;  // eps mismatch ends the run
        }
        bool indep = true;
        for (int k = 0; k < count; ++k) {
            if (overlaps(nj->src[0], batch[k]) || overlaps(nj, batch[k])) {
                indep = false;
                break;
            }
        }
        if (!indep) {
            break;  // an overlapping tensor would race inside one launch
        }
        batch[count++] = nj;
        last           = j;
    }
    if (count < 2) {
        return 0;  // a lone norm falls through to the per-tensor kernel
    }
    ggml_sycl_l2_norm_batch(ctx, batch, count);
    return last - node_idx;
}


__dpct_inline__ static void k_copy_src1_to_contiguous(
    const char *__restrict__ src1_original, char *__restrict__ src1_contiguous,
    const mmid_row_mapping *__restrict__ row_mapping,
    int64_t ne11, int64_t ne10, size_t nb11, size_t nb12,
    const sycl::nd_item<3> &item_ct1) {
    const int32_t src1_row = item_ct1.get_group(2);

    const int32_t iid1 = row_mapping[src1_row].i2;
    const int32_t id   = row_mapping[src1_row].i1;

    const int64_t i11 = id % ne11;
    const int64_t i12 = iid1;

    const float * src1_row_original = (const float *)(src1_original + i11*nb11 + i12*nb12);
    float * src1_row_contiguous = (float *)(src1_contiguous + src1_row*nb11);

#pragma unroll
    for (int i = item_ct1.get_local_id(2); i < ne10;
         i += item_ct1.get_local_range(2)) {
        src1_row_contiguous[i] = src1_row_original[i];
    }
}

__dpct_inline__ static void k_copy_dst_from_contiguous(
    char *__restrict__ dst_original, const char *__restrict__ dst_contiguous,
    const mmid_row_mapping *__restrict__ row_mapping, int64_t ne0, size_t nb1,
    size_t nb2, const sycl::nd_item<3> &item_ct1) {
    int32_t i = item_ct1.get_group(2);

    const int32_t i1 = row_mapping[i].i1;
    const int32_t i2 = row_mapping[i].i2;

    const float * dst_row_contiguous = (const float *)(dst_contiguous + i*nb1);
    float * dst_row_original = (float *)(dst_original + i1*nb1 + i2*nb2);

#pragma unroll
    for (int j = item_ct1.get_local_id(2); j < ne0;
         j += item_ct1.get_local_range(2)) {
        dst_row_original[j] = dst_row_contiguous[j];
    }
}

__dpct_inline__ static void k_zero_dst_rows(
    char *__restrict__ dst_original,
    const mmid_row_mapping *__restrict__ row_mapping, int64_t ne0, size_t nb1,
    size_t nb2, const sycl::nd_item<3> &item_ct1) {
    int32_t i = item_ct1.get_group(2);

    const int32_t i1 = row_mapping[i].i1;
    const int32_t i2 = row_mapping[i].i2;

    float * dst_row_original = (float *)(dst_original + i1*nb1 + i2*nb2);

    for (int j = item_ct1.get_local_id(2); j < ne0;
         j += item_ct1.get_local_range(2)) {
        dst_row_original[j] = 0.0f;
    }
}

// layout checks for the fused MMVQ path; the type check is ggml_sycl_mul_mat_vec_q_id_supports_type
static bool ggml_sycl_mul_mat_id_mmvq_eligible(
    const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst) {
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];

    if (ne12 != 1) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
    if (ne10 != src0->ne[0] || ne10 % QK8_1 != 0) return false;
    if (!ggml_is_contiguous(src1)) return false;

    const int64_t n_ids_per_group = ids->ne[0];
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) return false;
    if (ids->ne[1] != 1) return false;
    if (ne11 != 1 && ne11 != n_ids_per_group) return false;

    return true;
}

// returns true when ggml_sycl_mul_mat_id takes the fused MMVQ path
static bool ggml_sycl_mul_mat_id_should_use_mmvq(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    return ggml_sycl_mul_mat_id_mmvq_eligible(src0, dst->src[1], dst->src[2], dst) &&
           ggml_sycl_mul_mat_vec_q_id_supports_type(src0->type);
}

// Fused MoE TG fast path. Returns false to fall back to the per-expert loop below.
static bool ggml_sycl_mul_mat_id_mmvq_fused(
    ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
    const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst)
{
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    // GGML_SYCL_MMID_MULTI=1: also 2-8 tokens (one launch per token, no host sync)
    static const bool multi = [] { const char * e = getenv("GGML_SYCL_MMID_MULTI"); return e && atoi(e) != 0; }();
    if (ne12 == 1) {
        if (!ggml_sycl_mul_mat_id_should_use_mmvq(dst)) return false;
    } else {
        if (!(multi && ne12 <= 8 && ids->ne[1] == ne12 && src1->ne[3] == 1)) return false;
        if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) return false;
        if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t)) return false;
        if (ne10 != src0->ne[0] || ne10 % QK8_1 != 0) return false;
        if (!ggml_is_contiguous(src1)) return false;
        if (ne11 != 1 && ne11 != ids->ne[0]) return false;
        if (!ggml_sycl_mul_mat_vec_q_id_supports_type(src0->type)) return false;
    }

    const int64_t n_ids_per_group = ids->ne[0];
    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);
    const int       n_experts_used   = (int) n_ids_per_group;
    const int       nrows            = (int) src0->ne[1];

    // Lazily reorder supported expert weights into a per-expert SoA layout, then run the reorder
    // GEMV. Placed after the bail checks so a non-dispatchable op does not pay the reorder cost.
    opt_for_reorder_id(&ctx, src0);
    const ggml_tensor_extra_gpu * src0_extra =
        static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    const bool use_reorder = src0_extra && src0_extra->optimized_feature.reorder;

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(),
        (size_t) ne11 * ne12 * src1_padded_cols * sizeof(block_q8_1) / QK8_1);
    char * src1_ddq = src1_q8_alloc.get();
    if (use_reorder) {
        quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>(
            (const float *) src1->data, src1_ddq, (int) ne10, (int) (ne11 * ne12),
            src1_padded_cols, stream);
    } else {
        quantize_row_q8_1_sycl<quantize_q8_1>(
            (const float *) src1->data, src1_ddq, (int) ne10, (int) (ne11 * ne12),
            src1_padded_cols, stream);
    }

    const size_t bytes_per_qrow = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;
    const size_t src1_row_stride = (ne11 == 1) ? 0 : bytes_per_qrow;

    // MERGE (unified/main): the 27B line's GGML_SYCL_MMID_MULTI loop runs first (ne12 > 1 only reaches here with that
    // switch), then the Flash Next line's GGML_SYCL_MOE_GEMV tile kernel, which reads one token's ids (ne12 == 1)
    if (ne12 > 1) {
        // one launch per token: its ids row, its ne11 quantized rows, its dst slice
        for (int64_t t = 0; t < ne12; ++t) {
            const int32_t * ids_t  = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
            char *          src1_t = src1_ddq + (size_t) t * ne11 * bytes_per_qrow;
            float *         dst_t  = (float *) ((char *) dst->data + t * dst->nb[2]);
            const bool ok = use_reorder
                ? ggml_sycl_mul_mat_vec_q_id_reorder(src0->type, src0->data, src1_t, ids_t, dst_t, (int) ne10, nrows,
                      n_experts_used, src0->nb[2], dst->nb[1], src1_row_stride, stream)
                : ggml_sycl_mul_mat_vec_q_id(src0->type, src0->data, src1_t, ids_t, dst_t, (int) ne10, nrows,
                      n_experts_used, src0->nb[2], dst->nb[1], src1_row_stride, stream);
            if (!ok) {
                GGML_ASSERT(t == 0 && "MUL_MAT_ID multi-token: type supported for one token but not the next");
                return false;
            }
        }
        return true;
    }

    static const bool moe_gemv = [] {
        const char * e = getenv("GGML_SYCL_MOE_GEMV");
        return e == nullptr || atoi(e) != 0;
    }();
    if (moe_gemv && !use_reorder && ggml_sycl_moe_tiles_supported(src0->type)) {
        if (ggml_sycl_mul_mat_vec_moe_gemv(src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
                                           n_experts_used, (float *) dst->data, (int) ne10, nrows,
                                           /*expert_stride=*/ src0->nb[2], /*row_stride=*/ src0->nb[1],
                                           src1_row_stride, /*dst_row_stride=*/ dst->nb[1], stream)) {
            return true;
        }
    }

    if (use_reorder) {
        return ggml_sycl_mul_mat_vec_q_id_reorder(
            src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
            (float *) dst->data, (int) ne10, nrows, n_experts_used,
            /*expert_weight_stride=*/ src0->nb[2],
            /*dst_row_stride=*/ dst->nb[1],
            src1_row_stride, stream);
    }
    return ggml_sycl_mul_mat_vec_q_id(
        src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
        (float *) dst->data, (int) ne10, nrows, n_experts_used,
        /*expert_weight_stride=*/ src0->nb[2],
        /*dst_row_stride=*/ dst->nb[1],
        src1_row_stride, stream);
}

// MUL_MAT_ID for a few tokens (speculative verify batches) without the host round trip: the stock multi-token path
// copies the expert ids to the host and waits for the queue (one sync per MUL_MAT_ID, ~96 per verify pass on Flash
// Next), sorts the rows on the host and gathers/scatters them. Here each token runs the same single-token expert GEMV
// with the ids read on the device: ne12 launches, no sync. GGML_SYCL_MMID_FUSED_TOKENS=N enables it for 2..N tokens.
static bool ggml_sycl_mul_mat_id_mmvq_fused_tokens(
    ggml_backend_sycl_context & ctx, const ggml_tensor * src0,
    const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst)
{
    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    if (src1->ne[3] != 1 || ids->ne[1] != ne12 || ids->ne[2] != 1) return false;
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) return false;
    if (ne10 != src0->ne[0] || ne10 % QK8_1 != 0) return false;
    if (!ggml_is_contiguous(src1) || !ggml_is_contiguous(dst) || ids->nb[0] != sizeof(int32_t)) return false;
    const int64_t n_ids_per_group = ids->ne[0];
    if (ne11 != 1 && ne11 != n_ids_per_group) return false;
    if (dst->ne[0] != src0->ne[1] || dst->ne[1] != n_ids_per_group || dst->ne[2] != ne12) return false;
    if (!ggml_sycl_moe_tiles_supported(src0->type)) return false;

    opt_for_reorder_id(&ctx, src0);
    const ggml_tensor_extra_gpu * src0_extra = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
    const bool use_reorder = src0_extra && src0_extra->optimized_feature.reorder;

    const queue_ptr stream           = ctx.stream();
    const int       src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);
    const int       n_experts_used   = (int) n_ids_per_group;
    const int       nrows            = (int) src0->ne[1];
    const size_t    bytes_per_qrow   = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;

    ggml_sycl_pool_alloc<char> src1_q8_alloc(ctx.pool(), (size_t) ne11 * ne12 * bytes_per_qrow);
    char * src1_ddq = src1_q8_alloc.get();
    if (use_reorder) {
        quantize_row_q8_1_sycl<quantize_and_reorder_q8_1_soa>((const float *) src1->data, src1_ddq, (int) ne10,
                                                              (int) (ne11 * ne12), src1_padded_cols, stream);
    } else {
        quantize_row_q8_1_sycl<quantize_q8_1>((const float *) src1->data, src1_ddq, (int) ne10, (int) (ne11 * ne12),
                                              src1_padded_cols, stream);
    }
    const size_t src1_row_stride = (ne11 == 1) ? 0 : bytes_per_qrow;
    // GGML_SYCL_MMID_STAT=N (17 Nov 2026, debug): distinct experts per few-token batch, every N-th call (syncs)
    static const int mmid_stat = [] { const char * e = getenv("GGML_SYCL_MMID_STAT"); return e ? atoi(e) : 0; }();
    if (mmid_stat > 0) {
        static std::mutex mx; static long long calls = 0, samples = 0; static long long by[65][3] = {};
        std::lock_guard<std::mutex> lk(mx);
        if (calls++ % mmid_stat == 0) {
            std::vector<int32_t> h(ids->ne[0] * ne12);
            for (int64_t t = 0; t < ne12; t++) {
                stream->memcpy(h.data() + t * ids->ne[0], (const char *) ids->data + t * ids->nb[1], ids->ne[0] * sizeof(int32_t));
            }
            stream->wait();
            std::vector<int32_t> u(h.begin(), h.begin() + n_experts_used * ne12);
            std::sort(u.begin(), u.end());
            const long long nu = std::unique(u.begin(), u.end()) - u.begin();
            auto & e = by[std::min<int64_t>(ne12, 64)]; e[0] += nu; e[1] += (long long) n_experts_used * ne12; e[2]++;
            if (++samples % 500 == 0) {
                for (int kt = 2; kt <= 64; kt++) { if (by[kt][2] == 0) continue;
                    fprintf(stderr, "[sycl] MMID_STAT tokens %lld: distinct experts %.1f of %.1f per call (%.0f%%), %lld samples\n", (long long) kt,
                            (double) by[kt][0] / by[kt][2], (double) by[kt][1] / by[kt][2], 100.0 * by[kt][0] / by[kt][1], by[kt][2]);
                }
            }
        }
    }
    // GGML_SYCL_MMID_TOKENS_ONE=1 (17 Nov 2026): one launch for all ne12 tokens (same kernel body per row)
    static const bool tokens_one = [] { const char * e = getenv("GGML_SYCL_MMID_TOKENS_ONE"); return e && atoi(e) != 0; }();
    if (tokens_one && ids->nb[1] % sizeof(int32_t) == 0) {
        static bool said = false;
        if (!said) { said = true; fprintf(stderr, "[sycl] GGML_SYCL_MMID_TOKENS_ONE: in use (first: %s %s tokens=%lld reorder %d)\n", dst->name, ggml_type_name(src0->type), (long long) ne12, (int) use_reorder); }
        const int    its = (int) (ids->nb[1] / sizeof(int32_t));
        const size_t yts = (size_t) ne11 * bytes_per_qrow;
        static const bool dedup = [] { const char * e = getenv("GGML_SYCL_MMID_DEDUP"); return e && atoi(e) != 0; }();
        if (dedup && ggml_sycl_mul_mat_vec_moe_dedup(src0->type, use_reorder, src0->data, src1_ddq, (const int32_t *) ids->data,
                                                     n_experts_used, (int) ne12, (float *) dst->data, (int) ne10, nrows,
                                                     src0->nb[2], src0->nb[1], src1_row_stride, dst->nb[1], its, yts,
                                                     dst->nb[2], stream)) {
            static bool said = false;
            if (!said) { said = true; fprintf(stderr, "[sycl] GGML_SYCL_MMID_DEDUP: in use (first: %s %s tokens=%lld reorder %d)\n", dst->name, ggml_type_name(src0->type), (long long) ne12, (int) use_reorder); }
            return true;
        }
        if (use_reorder) {
            if (ggml_sycl_mul_mat_vec_q_id_reorder_tokens(src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
                                                          (float *) dst->data, (int) ne10, nrows, n_experts_used, (int) ne12,
                                                          src0->nb[2], dst->nb[1], src1_row_stride, its, yts, dst->nb[2], stream)) {
                return true;
            }
        } else if (ggml_sycl_mul_mat_vec_moe_gemv_tokens(src0->type, src0->data, src1_ddq, (const int32_t *) ids->data,
                                                         n_experts_used, (int) ne12, (float *) dst->data, (int) ne10, nrows,
                                                         src0->nb[2], src0->nb[1], src1_row_stride, dst->nb[1], its, yts,
                                                         dst->nb[2], stream)) {
            return true;
        }
    }
    for (int64_t t = 0; t < ne12; t++) {
        const int32_t * ids_t = (const int32_t *) ((const char *) ids->data + t * ids->nb[1]);
        const char *    y_t   = src1_ddq + (size_t) t * ne11 * bytes_per_qrow;
        float *         dst_t = (float *) ((char *) dst->data + t * dst->nb[2]);
        if (use_reorder) {
            if (!ggml_sycl_mul_mat_vec_q_id_reorder(src0->type, src0->data, y_t, ids_t, dst_t, (int) ne10, nrows, n_experts_used,
                                                    /*expert_weight_stride=*/ src0->nb[2], /*dst_row_stride=*/ dst->nb[1],
                                                    src1_row_stride, stream)) {
                GGML_ASSERT(t == 0);
                return false;
            }
            continue;
        }
        if (!ggml_sycl_mul_mat_vec_moe_gemv(src0->type, src0->data, y_t, ids_t, n_experts_used, dst_t, (int) ne10, nrows,
                                            /*expert_stride=*/ src0->nb[2], /*row_stride=*/ src0->nb[1],
                                            src1_row_stride, /*dst_row_stride=*/ dst->nb[1], stream)) {
            if (!ggml_sycl_mul_mat_vec_q_id(src0->type, src0->data, y_t, ids_t, dst_t, (int) ne10, nrows, n_experts_used,
                                            /*expert_weight_stride=*/ src0->nb[2], /*dst_row_stride=*/ dst->nb[1],
                                            src1_row_stride, stream)) {
                GGML_ASSERT(t == 0);  // the kernels either take a type or do not
                return false;
            }
        }
    }
    return true;
}

// counting sort of the routed rows by expert id (row_id_i, as chosen by the router):
// builds a projection of a memory layout where each expert's slice is contiguous
static void mmid_counting_sort_rows(
        const ggml_tensor * ids, const char * ids_host,
        int64_t n_ids, int64_t n_as, int64_t n_routed_rows,
        std::vector<int64_t> & expert_counts,
        std::vector<int64_t> & expert_row_offsets,
        std::vector<mmid_row_mapping> & routed_row_src,
        std::vector<mmid_row_mapping> & skipped_row_dst) {

    // frequencies: how many routed rows each expert "owns"
    expert_counts.assign(n_as, 0);
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host + iid1*ids->nb[1] + id*ids->nb[0]);
            GGML_ASSERT(row_id_i == -1 || (row_id_i >= 0 && row_id_i < n_as));
            if (row_id_i == -1) {
                continue;
            }
            expert_counts[row_id_i]++;
        }
    }

    // where each expert's slice starts (row indices) and the previous ends
    expert_row_offsets.assign(n_as + 1, 0);
    for (int64_t i02 = 0; i02 < n_as; i02++) {
        expert_row_offsets[i02 + 1] = expert_row_offsets[i02] + expert_counts[i02];
    }

    std::vector<int64_t> expert_row_next = expert_row_offsets;
    routed_row_src.resize(n_routed_rows);
    skipped_row_dst.clear();
    for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
        for (int64_t id = 0; id < n_ids; id++) {
            const int32_t row_id_i = *(const int32_t *) (ids_host + iid1*ids->nb[1] + id*ids->nb[0]);
            GGML_ASSERT(row_id_i == -1 || (row_id_i >= 0 && row_id_i < n_as));

            // a skipped slot has no expert, its dst row is zeroed instead
            if (row_id_i == -1) {
                skipped_row_dst.push_back({(int32_t) id, (int32_t) iid1});
                continue;
            }

            // find and validate the next free row for a given expert (row_id_i)
            const int64_t routed_row = expert_row_next[row_id_i]++;
            GGML_ASSERT(routed_row >= expert_row_offsets[row_id_i]);
            GGML_ASSERT(routed_row < expert_row_offsets[row_id_i + 1]);
            routed_row_src[routed_row] = {(int32_t) id, (int32_t) iid1};
        }
    }
    routed_row_src.resize(expert_row_offsets[n_as]);
}

// ---------------------------------------------------------------------------------------------------------------------------
// GGML_SYCL_HANG_SEC=S (debug, 18 Nov 2026, timer-thread reporter). A wait on a SYCL queue that never ends printed nothing
// with the earlier watcher, which reported when a wait RETURNED. Now:
//  - sycl_hang_note_node() keeps the last 8 nodes submitted per device (op, names, dst / src0 shapes, the FLASH_ATTN_EXT
//    kernel path and n_kv) in a small ring;
//  - sycl_hang_wait_guard marks a blocking host wait (queue.wait, event wait, memcpy read-back, cross-device copy job) in a
//    registry with its kind and start time; the guard is inert when the variable is unset (one static compare);
//  - ONE detached watchdog thread (started on first use) wakes every second and, for every wait older than S seconds, prints
//    a "[hang]" block (device, kind, seconds, the last 8 nodes of that device); the first time at the threshold, then every
//    30 s while the wait lasts. It only reads these records: it never calls into SYCL.
// With the variable set every node group is also waited for (see sycl_prof_guard), so the ring names the node that hangs.
// ---------------------------------------------------------------------------------------------------------------------------
#include <chrono>
#include <string>
static inline double sycl_hang_sec() {
    static const double s = getenv("GGML_SYCL_HANG_SEC") ? atof(getenv("GGML_SYCL_HANG_SEC")) : 0.0;
    return s;
}
static inline uint64_t sycl_hang_now() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
struct sycl_hang_node { uint64_t seq = 0; uint64_t t = 0; char desc[400] = {}; };
struct sycl_hang_wait { uint64_t id; int device; const char * kind; uint64_t t0; uint64_t next_tell; uint64_t tid; };
struct sycl_hang_state {
    std::mutex                  mx;
    sycl_hang_node              ring[16][8];  // the last 8 nodes submitted on each device
    uint64_t                    ring_n[16] = {};
    std::vector<sycl_hang_wait> waits;
    uint64_t                    next_id = 1;
    uint64_t                    waits_done = 0;  // waits that ended (the heartbeat shows whether work still moves)
};
static sycl_hang_state & sycl_hang_st() {
    static sycl_hang_state * s = new sycl_hang_state();  // never destroyed: the watchdog thread may run at exit
    return *s;
}
static void sycl_hang_watchdog_start() {
    static std::once_flag once;
    std::call_once(once, [] {
        std::thread([] {
            sycl_hang_state & st = sycl_hang_st();
            // GGML_SYCL_HANG_BEAT=S (default 60, 0 = off): a line every S seconds with the open waits and the counters, so a
            // loop of short waits that never ends (counters racing, no log progress) is told from one wait that never ends
            static const double beat_sec = getenv("GGML_SYCL_HANG_BEAT") ? atof(getenv("GGML_SYCL_HANG_BEAT")) : 60.0;
            uint64_t last_beat = sycl_hang_now();
            uint64_t beat_done = 0;
            uint64_t beat_nodes = 0;
            for (;;) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1000));
                std::string out;
                {
                    std::lock_guard<std::mutex> lk(st.mx);
                    // the time is read under the lock and subtracted signed
                    const uint64_t now = sycl_hang_now();
                    if (beat_sec > 0 && (double) ((int64_t) now - (int64_t) last_beat) / 1e9 >= beat_sec) {
                        double oldest = 0.0;
                        const char * oldest_kind = "-";
                        for (auto & w : st.waits) {
                            const double waited = std::max(0.0, (double) ((int64_t) now - (int64_t) w.t0) / 1e9);
                            if (waited >= oldest) { oldest = waited; oldest_kind = w.kind; }
                        }
                        uint64_t nodes = 0;
                        char per_dev[160] = {};
                        int  pn = 0;
                        for (int d = 0; d < 16; d++) {
                            nodes += st.ring_n[d];
                            if (st.ring_n[d] > 0 && pn < (int) sizeof(per_dev) - 32) {
                                pn += snprintf(per_dev + pn, sizeof(per_dev) - pn, " d%d=%llu", d, (unsigned long long) st.ring_n[d]);
                            }
                        }
                        char line[640];
                        snprintf(line, sizeof(line), "[hang] alive: %zu waits open, oldest %.1f s (%s); waits ended %llu (+%llu since the last beat), nodes %llu (+%llu):%s\n",
                                 st.waits.size(), oldest, oldest_kind, (unsigned long long) st.waits_done, (unsigned long long) (st.waits_done - beat_done),
                                 (unsigned long long) nodes, (unsigned long long) (nodes - beat_nodes), per_dev);
                        out += line;
                        last_beat  = now;
                        beat_done  = st.waits_done;
                        beat_nodes = nodes;
                    }
                    for (auto & w : st.waits) {
                        const double waited = std::max(0.0, (double) ((int64_t) now - (int64_t) w.t0) / 1e9);
                        if (waited <= sycl_hang_sec() || now < w.next_tell) {
                            continue;
                        }
                        w.next_tell = now + 30ull * 1000000000ull;
                        const int d = w.device & 15;
                        char head[256];
                        snprintf(head, sizeof(head), "[hang] device %d: waiting %.1f s in %s (thread %llu, GGML_SYCL_HANG_SEC=%.1f)\n", w.device,
                                 waited, w.kind, (unsigned long long) w.tid, sycl_hang_sec());
                        out += head;
                        const uint64_t n = st.ring_n[d];
                        out += "[hang]   last nodes submitted on this device (oldest first, the newest is the last):\n";
                        for (uint64_t i = n > 8 ? n - 8 : 0; i < n; i++) {
                            const sycl_hang_node & h = st.ring[d][i % 8];
                            char line[480];
                            snprintf(line, sizeof(line), "[hang]     #%llu (%.1f s ago) %s\n", (unsigned long long) i,
                                     std::max(0.0, (double) ((int64_t) now - (int64_t) h.t) / 1e9), h.desc);
                            out += line;
                        }
                        if (n == 0) {
                            out += "[hang]     (no node recorded on this device)\n";
                        }
                    }
                }
                if (!out.empty()) {
                    fprintf(stderr, "%s", out.c_str());
                    fflush(stderr);
                }
            }
        }).detach();
        fprintf(stderr, "[sycl] GGML_SYCL_HANG_SEC=%.1f: every node group is waited for; a timer thread reports waits longer than that\n", sycl_hang_sec());
        fflush(stderr);
        // GGML_SYCL_HANG_SELFTEST=1: one fake wait of HANG_SEC + 3 s at start-up, to show the reporter prints without a GPU hang
        if (getenv("GGML_SYCL_HANG_SELFTEST") && atoi(getenv("GGML_SYCL_HANG_SELFTEST")) != 0) {
            std::thread([] {
                sycl_hang_state & st = sycl_hang_st();
                uint64_t id = 0;
                {
                    std::lock_guard<std::mutex> lk(st.mx);
                    id = st.next_id++;
                    st.waits.push_back({ id, 0, "self-test (GGML_SYCL_HANG_SELFTEST, no real wait)", sycl_hang_now(), 0, 0 });
                }
                std::this_thread::sleep_for(std::chrono::milliseconds((long long) ((sycl_hang_sec() + 3.0) * 1000.0)));
                std::lock_guard<std::mutex> lk(st.mx);
                for (size_t i = 0; i < st.waits.size(); i++) {
                    if (st.waits[i].id == id) {
                        st.waits.erase(st.waits.begin() + i);
                        break;
                    }
                }
                fprintf(stderr, "[hang] self-test wait ended\n");
                fflush(stderr);
            }).detach();
        }
    });
}
static void sycl_hang_note_node(int device, const ggml_tensor * node, int idx) {
    sycl_hang_watchdog_start();
    char desc[400];
    int  n = snprintf(desc, sizeof(desc), "idx=%d %s %s %s [%lld,%lld,%lld,%lld]", idx, ggml_op_desc(node), node->name, ggml_type_name(node->type),
                      (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2], (long long) node->ne[3]);
    const ggml_tensor * s0 = node->src[0];
    if (s0 && n > 0 && n < (int) sizeof(desc)) {
        n += snprintf(desc + n, sizeof(desc) - n, " src0=%s %s [%lld,%lld,%lld,%lld]", s0->name, ggml_type_name(s0->type), (long long) s0->ne[0],
                      (long long) s0->ne[1], (long long) s0->ne[2], (long long) s0->ne[3]);
    }
    if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1] && node->src[2] && n > 0 && n < (int) sizeof(desc)) {
        const ggml_tensor * k = node->src[1];
        const ggml_tensor * m = node->src[3];
        n += snprintf(desc + n, sizeof(desc) - n, " FA path=%s n_kv=%lld n_q=%lld K=%s [%lld,%lld,%lld,%lld] K.view_offs=%zu mask=%s", ggml_sycl_flash_attn_ext_path_name(device, node),
                      (long long) k->ne[1], (long long) s0->ne[1], ggml_type_name(k->type), (long long) k->ne[0], (long long) k->ne[1],
                      (long long) k->ne[2], (long long) k->ne[3], (size_t) k->view_offs,
                      m ? (std::to_string(m->ne[0]) + "x" + std::to_string(m->ne[1]) + "x" + std::to_string(m->ne[3])).c_str() : "none");
    }
    sycl_hang_state & st = sycl_hang_st();
    std::lock_guard<std::mutex> lk(st.mx);
    const int d = device & 15;
    sycl_hang_node & h = st.ring[d][st.ring_n[d] % 8];
    h.seq = st.ring_n[d]++;
    h.t   = sycl_hang_now();
    snprintf(h.desc, sizeof(h.desc), "%s", desc);
}
// RAII mark of one blocking host wait; `kind` must be a string literal
struct sycl_hang_wait_guard {
    uint64_t id = 0;
    sycl_hang_wait_guard(int device, const char * kind) {
        if (sycl_hang_sec() > 0) {
            sycl_hang_watchdog_start();
            sycl_hang_state & st = sycl_hang_st();
            std::lock_guard<std::mutex> lk(st.mx);
            id = st.next_id++;
            st.waits.push_back({ id, device, kind, sycl_hang_now(), 0, (uint64_t) std::hash<std::thread::id>()(std::this_thread::get_id()) });
        }
    }
    ~sycl_hang_wait_guard() {
        if (id == 0) {
            return;
        }
        sycl_hang_state & st = sycl_hang_st();
        std::lock_guard<std::mutex> lk(st.mx);
        for (size_t i = 0; i < st.waits.size(); i++) {
            if (st.waits[i].id == id) {
                if (st.waits[i].next_tell != 0) {  // it was reported: say that it ended
                    fprintf(stderr, "[hang] device %d: the wait in %s ended after %.1f s\n", st.waits[i].device, st.waits[i].kind,
                            std::max(0.0, (double) ((int64_t) sycl_hang_now() - (int64_t) st.waits[i].t0) / 1e9));
                    fflush(stderr);
                }
                st.waits.erase(st.waits.begin() + i);
                st.waits_done++;
                break;
            }
        }
    }
    sycl_hang_wait_guard(const sycl_hang_wait_guard &) = delete;
    sycl_hang_wait_guard & operator=(const sycl_hang_wait_guard &) = delete;
};

// true when the device MoE schedule may handle this MUL_MAT_ID: enabled, prefill, and an
// f32/i32 layout it accepts; ggml_sycl_grouped_dequant_gemm_device decides type and width
static bool ggml_sycl_mul_mat_id_device_sched_eligible(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    return (g_ggml_sycl_mmid_sched & GGML_SYCL_MMID_SCHED_DEVICE) && src1->ne[2] != 1 && ggml_is_contiguous(src0) &&
           ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t) &&
           src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
           src1->nb[1] == sizeof(float)*src1->ne[0] && dst->nb[1] == sizeof(float)*dst->ne[0];
}

static void ggml_sycl_mul_mat_id(ggml_backend_sycl_context & ctx,
                                 ggml_tensor *dst) try {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/3);
    const ggml_tensor *src0 = dst->src[0];
    const ggml_tensor *src1 = dst->src[1];
    GGML_ASSERT(!ggml_backend_buffer_is_sycl_split(src0->buffer) && "mul_mat_id does not support split buffers");

    const ggml_tensor *ids = dst->src[2];
    GGML_TENSOR_BINARY_OP_LOCALS

    const queue_ptr stream = ctx.stream();

    const int64_t n_as = ne02;
    const int64_t n_ids = ids->ne[0];

    if (ne12 <= 8) {
        if (ggml_sycl_mul_mat_id_mmvq_fused(ctx, src0, src1, ids, dst)) {
            return;
        }
    }
    // MERGE (unified/main): was `} else {` in the Flash Next line, whose GGML_SYCL_MMID_FUSED_TOKENS covers 2..N tokens;
    // after the 27B line's `ne12 <= 8` above the else-branch would have excluded 2..8 tokens (the MTP verify batches)
    if (ne12 != 1) {
        static const int64_t fused_tokens = [] { const char * e = getenv("GGML_SYCL_MMID_FUSED_TOKENS"); return (int64_t) (e ? atoi(e) : 0); }();
        if (ne12 <= fused_tokens) {
            const bool ok = ggml_sycl_mul_mat_id_mmvq_fused_tokens(ctx, src0, src1, ids, dst);
            static int said = 0;
            if (said < 6) {
                said++;
                fprintf(stderr, "[sycl] MMID_FUSED_TOKENS: %s %s src0=%s[%lld,%lld,%lld] src1=[%lld,%lld,%lld,%lld] ids=%s[%lld,%lld,%lld] dst=[%lld,%lld,%lld] contig %d%d%d\n",
                        ok ? "used" : "NOT used", dst->name, ggml_type_name(src0->type), (long long) ne00, (long long) ne01, (long long) ne02,
                        (long long) ne10, (long long) ne11, (long long) ne12, (long long) ne13, ggml_type_name(ids->type), (long long) ids->ne[0],
                        (long long) ids->ne[1], (long long) ids->ne[2], (long long) ne0, (long long) ne1, (long long) ne2,
                        (int) ggml_is_contiguous(src1), (int) ggml_is_contiguous(dst), (int) ggml_is_contiguous(ids));
            }
            if (ok) {
                return;
            }
        }
    }
    GGML_ASSERT(!ggml_sycl_mul_mat_id_should_use_mmvq(dst));

    // The per-expert loop below reads the experts in whatever layout they have: reorder MXFP4 here as well, so prompt processing does not depend on a single-token decode having run first.
    if (src0->type == GGML_TYPE_MXFP4) {
        opt_for_reorder_id(&ctx, src0);
    }

    if (ggml_sycl_mul_mat_id_device_sched_eligible(dst)) {
        if (g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 &&
            ggml_sycl_xmx_gather_type_enabled(src0->type)) {
            opt_for_reorder_id(&ctx, src0);
        }
        const bool reordered = src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder;
        const ggml_sycl_grouped_gemm_rows src1_rows = { (char *) src1->data, nullptr, ne11, nb11, nb12 };
        const ggml_sycl_grouped_gemm_rows dst_rows = { (char *) dst->data, nullptr, ne1, nb1, nb2 };
        if (ggml_sycl_grouped_dequant_gemm_device(src0->type, reordered, src0->data, nb02, src1_rows,
                ggml_sycl_src1_prec(dst), dst_rows, (const int32_t *) ids->data, ids->nb[1], n_as, n_ids,
                ids->ne[1], ne01, ne10, ctx.pool(), stream)) {
            // the device schedule drops skipped slots (id == -1), so their dst rows are zeroed here
            const char * ids_data = (const char *) ids->data;
            const size_t ids_nb1  = ids->nb[1];
            char *       dst_data = (char *) dst->data;
            const int    nth      = (int) std::min<int64_t>(ne0, 256);
            stream->parallel_for(
                sycl::nd_range<2>(sycl::range<2>(ids->ne[1], n_ids * nth), sycl::range<2>(1, nth)),
                [=](sycl::nd_item<2> item) {
                    const int64_t iid1 = item.get_group(0);
                    const int64_t id   = item.get_group(1);
                    if (*(const int32_t *) (ids_data + iid1*ids_nb1 + id*sizeof(int32_t)) != -1) {
                        return;
                    }
                    float * row = (float *) (dst_data + id*nb1 + iid1*nb2);
                    for (int64_t j = item.get_local_id(1); j < ne0; j += nth) {
                        row[j] = 0.0f;
                    }
                });
            return;
        }
    }

    std::vector<char> ids_host(ggml_nbytes(ids));
    const char * ids_dev = (const char *) ids->data;

    {
        sycl_hang_wait_guard hw(ctx.device, "mul_mat_id ids read-back (queue::memcpy to host + queue.wait)");
        SYCL_CHECK(CHECK_TRY_ERROR(
            stream->memcpy(ids_host.data(), ids_dev, ggml_nbytes(ids))));

        // also ensures ctx.mmid_row_mapping_host and ctx.mmid_tile_schedule_host are drained before we
        // refill them: the grouped GEMM enqueues an async copy out of the tile schedule, so removing
        // this wait would let the next node overwrite a buffer the device is still reading
        SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
    }

    ggml_tensor src0_row = *src0;
    ggml_tensor src1_row = *src1;
    ggml_tensor dst_row = *dst;

    char *src0_original = (char *)src0->data;
    char *src1_original = (char *)src1->data;
    char *dst_original = (char *)dst->data;

    src0_row.ne[2] = 1;
    src0_row.ne[3] = 1;
    src0_row.nb[3] = nb02;

    src1_row.ne[1] = 1;
    src1_row.ne[2] = 1;
    src1_row.ne[3] = 1;
    src1_row.nb[2] = nb11;
    src1_row.nb[3] = nb11;

    dst_row.ne[1] = 1;
    dst_row.ne[2] = 1;
    dst_row.ne[3] = 1;
    dst_row.nb[2] = nb1;
    dst_row.nb[3] = nb1;
    if (ne12 == 1) {
        for (int64_t iid1 = 0; iid1 < ids->ne[1]; iid1++) {
            for (int64_t id = 0; id < n_ids; id++) {
                const int32_t i02 = *(const int32_t *) (ids_host.data() + iid1*ids->nb[1] + id*ids->nb[0]);
                GGML_ASSERT(i02 == -1 || (i02 >= 0 && i02 < n_as));

                const int64_t i11 = id % ne11;
                const int64_t i12 = iid1;

                const int64_t i1 = id;
                const int64_t i2 = i12;

            if (i02 == -1) { // skipped slot
                SYCL_CHECK(CHECK_TRY_ERROR(
                        stream->memset(dst_original + i1*nb1 + i2*nb2, 0, ne0*sizeof(float))));
                continue;
            }

            src0_row.data = src0_original + i02*nb02;
            src1_row.data = src1_original + i11*nb11 + i12*nb12;
            dst_row.data = dst_original + i1*nb1 + i2*nb2;

            ggml_sycl_mul_mat(ctx, &src0_row, &src1_row, &dst_row);
            }
        }
    } else {
        const int64_t n_routed_rows = ids->ne[1] * n_ids;
        ggml_sycl_pool_alloc<char> src1_contiguous(ctx.pool(), sizeof(float)*n_routed_rows*ne10);
        ggml_sycl_pool_alloc<char>  dst_contiguous(ctx.pool(), sizeof(float)*n_routed_rows*ne0);

        src1_row.data = src1_contiguous.get();
        dst_row.data  =  dst_contiguous.get();

        // how many "owned" routed rows to pass to each expert
        std::vector<int64_t> expert_row_counts;
        // where each expert's slice starts and the previous ends (row indices, right-exclusive)
        std::vector<int64_t> expert_row_offsets;
        // the sources (slot/token pairs) of contiguous rows to guide k_copy_src1_to_contiguous
        std::vector<mmid_row_mapping> & routed_row_src = ctx.mmid_row_mapping_host;
        // the slot/token pairs of the skipped slots, whose dst rows are zeroed
        std::vector<mmid_row_mapping> skipped_row_dst;

        mmid_counting_sort_rows(ids, ids_host.data(), n_ids, n_as, n_routed_rows,
                                expert_row_counts, expert_row_offsets, routed_row_src, skipped_row_dst);

        const int64_t n_valid_rows = (int64_t) routed_row_src.size();

        ggml_sycl_pool_alloc<mmid_row_mapping> dev_row_mapping(ctx.pool(), n_routed_rows);
        SYCL_CHECK(CHECK_TRY_ERROR(
                stream->memcpy(dev_row_mapping.get(), routed_row_src.data(), n_valid_rows*sizeof(mmid_row_mapping))));

        const unsigned int max_work_group_size = ggml_sycl_info().max_work_group_sizes[ctx.device];
        assert(max_work_group_size % (WARP_SIZE * WARP_SIZE) == 0);

        if (!skipped_row_dst.empty()) {
            ggml_sycl_pool_alloc<mmid_row_mapping> dev_skipped(ctx.pool(), skipped_row_dst.size());
            SYCL_CHECK(CHECK_TRY_ERROR(
                    stream->memcpy(dev_skipped.get(), skipped_row_dst.data(), skipped_row_dst.size()*sizeof(mmid_row_mapping))));

            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne0, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, skipped_row_dst.size());
            stream->submit([&](sycl::handler &cgh) {
                mmid_row_mapping *__restrict dev_skipped_get = dev_skipped.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_zero_dst_rows(dst_original, dev_skipped_get, ne0, nb1, nb2, item_ct1);
                    });
            });
            SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        }

        if (n_valid_rows > 0) {
            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne10, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, n_valid_rows);
            stream->submit([&](sycl::handler &cgh) {
                char *__restrict src1_contiguous_get =
                    src1_contiguous.get();
                mmid_row_mapping *__restrict dev_row_mapping_get =
                    dev_row_mapping.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_copy_src1_to_contiguous(
                            src1_original, src1_contiguous_get,
                            dev_row_mapping_get,
                            ne11, ne10, nb11, nb12,
                            item_ct1);
                    });
            });
        }

        bool grouped = false;
        if (ggml_is_contiguous(src0) && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && nb11 == sizeof(float)*ne10 && nb1 == sizeof(float)*ne0) {
            // the grouped GEMM reads the reorder (SoA) layout faster, and the first decode step installs it
            // anyway: install it here already, so prefill does not depend on whether a decode ran before
            if (g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 &&
                ggml_sycl_xmx_gather_type_enabled(src0->type)) {
                opt_for_reorder_id(&ctx, src0);
            }
            const bool src0_reordered =
                src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder;
            grouped = ggml_sycl_grouped_dequant_gemm(src0->type, src0_reordered, src0_original, nb02,
                                                     (const float *) src1_contiguous.get(), ggml_sycl_src1_prec(dst),
                                                     (float *) dst_contiguous.get(),
                                                     expert_row_offsets.data(), n_as, ne01, ne10, n_routed_rows,
                                                     ctx.mmid_tile_schedule_host, ctx.pool(), stream);
        }

        // one fused launch over all routed rows (already sorted by expert) instead of a host loop of n_as small matmuls
        static const bool fused_batch = [] {
            const char * e = getenv("GGML_SYCL_MMID_FUSED_BATCH");
            return e == nullptr || atoi(e) != 0;
        }();
        // the fused GEMV re-reads an expert's weights for every row: it wins at ~10 rows per expert (512-token batches
        // of a 512-expert, top-10 model) and loses at ~40 (2048 tokens), where the per-expert matmul is better
        static const int64_t fused_max_rows_per_expert = [] {
            const char * e = getenv("GGML_SYCL_MMID_FUSED_MAX_ROWS");
            return (int64_t) (e ? atoi(e) : 16);
        }();
        // owner's fused GEMV only runs if upstream's grouped GEMM did not take the batch
        const ggml_tensor_extra_gpu * src0_extra_fb = static_cast<const ggml_tensor_extra_gpu *>(src0->extra);
        const bool src0_reordered = src0_extra_fb && src0_extra_fb->optimized_feature.reorder;
        bool done_fused = false;
        static const bool moe_tiles = [] {
            const char * e = getenv("GGML_SYCL_MOE_TILES");
            return e == nullptr || atoi(e) != 0;
        }();
        static const int moe_r = [] {
            const char * e = getenv("GGML_SYCL_MOE_R");
            const int    r = e ? atoi(e) : 16;
            return (r == 4 || r == 8) ? r : 16;
        }();
        // tiny batches (e.g. MTP verification, 8 tokens: <0.2 rows per expert) are faster on the fused GEMV
        static const int64_t moe_min_rows_pct = [] {
            const char * e = getenv("GGML_SYCL_MOE_TILES_MIN_PCT");  // routed rows per 100 experts
            return (int64_t) (e ? atoi(e) : 100);
        }();
        // GGML_SYCL_MOE_TILES_REORDER=1: reordered Q4_K experts through their own tiled kernel
        static const bool moe_tiles_reorder = [] { const char * e = getenv("GGML_SYCL_MOE_TILES_REORDER"); return e && atoi(e) != 0; }();
        const bool tiles_layout_ok = !src0_reordered || (moe_tiles_reorder && src0->type == GGML_TYPE_Q4_K);
        if (!grouped && moe_tiles && 100 * n_routed_rows >= moe_min_rows_pct * n_as && tiles_layout_ok && ggml_sycl_moe_tiles_supported(src0->type) && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && ne10 == ne00 && ne00 % ggml_blck_size(src0->type) == 0 &&
            ne0 == ne01 && nb1 == (int64_t) sizeof(float)*ne0) {
            const int    src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);
            const size_t bytes_per_qrow   = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;
            ggml_sycl_pool_alloc<char> src1_q8(ctx.pool(), (size_t) n_routed_rows * bytes_per_qrow);
            quantize_row_q8_1_sycl<quantize_q8_1>((const float *) src1_contiguous.get(), src1_q8.get(),
                                                  (int) ne10, (int) n_routed_rows, src1_padded_cols, stream);
            std::vector<int32_t> tiles;
            tiles.reserve(3 * (n_routed_rows / moe_r + n_as));
            for (int64_t e = 0; e < n_as; e++) {
                for (int64_t r = 0; r < expert_row_counts[e]; r += moe_r) {
                    tiles.push_back((int32_t) e);
                    tiles.push_back((int32_t) (expert_row_offsets[e] + r));
                    tiles.push_back((int32_t) std::min<int64_t>(moe_r, expert_row_counts[e] - r));
                }
            }
            const int n_tiles = (int) (tiles.size() / 3);
            ggml_sycl_pool_alloc<int32_t> tiles_dev(ctx.pool(), tiles.size());
            // tiles is a local: wait for the copy
            SYCL_CHECK(CHECK_TRY_ERROR(
                stream->memcpy(tiles_dev.get(), tiles.data(), tiles.size()*sizeof(int32_t)).wait()));
            if (src0_reordered) {
                done_fused = ggml_sycl_mul_mat_q4k_reorder_moe_tiles(
                    moe_r, src0_original, src1_q8.get(), tiles_dev.get(), n_tiles, (float *) dst_contiguous.get(),
                    (int) ne10, (int) ne01, /*expert_stride=*/ nb02, /*y_row_stride=*/ bytes_per_qrow, /*dst_row_stride=*/ nb1, stream);
            } else {
            done_fused = ggml_sycl_mul_mat_q_moe_tiles(
                src0->type, moe_r, src0_original, src1_q8.get(), tiles_dev.get(), n_tiles,
                (float *) dst_contiguous.get(), (int) ne10, (int) ne01, /*expert_stride=*/ nb02, /*row_stride=*/ nb01,
                /*y_row_stride=*/ bytes_per_qrow, /*dst_row_stride=*/ nb1, stream);
            }
        }
        if (!grouped && !done_fused && fused_batch && !src0_reordered && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
            ne10 == ne00 && ne10 % QK8_1 == 0 && nb1 == (int64_t) sizeof(float)*ne0 && n_routed_rows <= 65535 &&
            n_routed_rows <= fused_max_rows_per_expert * n_as) {
            const int    src1_padded_cols = GGML_PAD((int) ne10, MATRIX_ROW_PADDING);
            const size_t bytes_per_qrow   = (size_t) src1_padded_cols * sizeof(block_q8_1) / QK8_1;
            ggml_sycl_pool_alloc<char> src1_q8(ctx.pool(), (size_t) n_routed_rows * bytes_per_qrow);
            quantize_row_q8_1_sycl<quantize_q8_1>((const float *) src1_contiguous.get(), src1_q8.get(),
                                                  (int) ne10, (int) n_routed_rows, src1_padded_cols, stream);
            // expert id of every sorted row
            std::vector<int32_t> row_expert(n_routed_rows);
            for (int64_t e = 0; e < n_as; e++) {
                for (int64_t r = 0; r < expert_row_counts[e]; r++) {
                    row_expert[expert_row_offsets[e] + r] = (int32_t) e;
                }
            }
            ggml_sycl_pool_alloc<int32_t> row_expert_dev(ctx.pool(), n_routed_rows);
            // wait: row_expert is a local
            SYCL_CHECK(CHECK_TRY_ERROR(
                stream->memcpy(row_expert_dev.get(), row_expert.data(), n_routed_rows*sizeof(int32_t)).wait()));
            done_fused = ggml_sycl_mul_mat_vec_q_id(
                src0->type, src0_original, src1_q8.get(), row_expert_dev.get(),
                (float *) dst_contiguous.get(), (int) ne10, (int) ne01, (int) n_routed_rows,
                /*expert_weight_stride=*/ nb02, /*dst_row_stride=*/ nb1, /*src1_row_stride=*/ bytes_per_qrow, stream);
        }

        for (int64_t i02 = 0; i02 < n_as && !grouped && !done_fused; i02++) {
            const int64_t num_src1_rows = expert_row_counts[i02];

            if (num_src1_rows == 0) {
                continue;
            }

            const int64_t expert_row_offset = expert_row_offsets[i02];

            src0_row.data = src0_original + i02*nb02;

            GGML_ASSERT(nb11 == sizeof(float)*ne10);
            GGML_ASSERT(nb1 == sizeof(float)*ne0);
            src1_row.data = src1_contiguous.get() + expert_row_offset*nb11;
            src1_row.ne[1] = num_src1_rows;

            src1_row.nb[1] = nb11;
            src1_row.nb[2] = num_src1_rows*nb11;
            src1_row.nb[3] = num_src1_rows*nb11;

            dst_row.data = dst_contiguous.get() + expert_row_offset*nb1;
            dst_row.ne[1] = num_src1_rows;
            dst_row.nb[1] = nb1;
            dst_row.nb[2] = num_src1_rows*nb1;
            dst_row.nb[3] = num_src1_rows*nb1;

            ggml_sycl_mul_mat(ctx, &src0_row, &src1_row, &dst_row);
        }

        if (n_valid_rows > 0) {
            sycl::range<3> block_dims(1, 1, std::min((unsigned int)ne0, max_work_group_size));
            sycl::range<3> grid_dims(1, 1, n_valid_rows);
            stream->submit([&](sycl::handler &cgh) {
                const char *__restrict dst_contiguous_get =
                    dst_contiguous.get();
                const mmid_row_mapping *__restrict dev_row_mapping_get =
                    dev_row_mapping.get();

                cgh.parallel_for(
                    sycl::nd_range<3>(grid_dims * block_dims, block_dims),
                    [=](sycl::nd_item<3> item_ct1) {
                        k_copy_dst_from_contiguous(dst_original,
                                                   dst_contiguous_get,
                                                   dev_row_mapping_get,
                                                   ne0, nb1, nb2, item_ct1);
                    });
            });
        }
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_sycl_scale(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_scale(ctx, dst);
}

static void ggml_sycl_pool2d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_pool2d(ctx, dst);
}

static void ggml_sycl_pool1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_pool1d(ctx, dst);
}

static void ggml_sycl_im2col(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_im2col(ctx, dst);
}

static void ggml_sycl_im2col_3d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_im2col_3d(ctx, dst);
}

static void ggml_sycl_col2im_1d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_col2im_1d(ctx, dst);
}

static void ggml_sycl_conv_3d(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/2);
    ggml_sycl_op_conv_3d(ctx, dst);
}

static void ggml_sycl_sum(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_sum(ctx, dst);
}

static void ggml_sycl_sum_rows(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_sum_rows(ctx, dst);
}

static void ggml_sycl_mean(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_mean(ctx, dst);
}

static void ggml_sycl_argsort(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_argsort(ctx, dst);
}

static void ggml_sycl_argmax(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    GGML_ASSERT(ggml_is_contiguous(dst->src[0]));
    ggml_sycl_op_argmax(ctx, dst);
}

static void ggml_sycl_argmax_strict(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    scope_op_debug_print scope_dbg_print(__func__, dst, /*num_src=*/1);
    ggml_sycl_op_argmax_strict(ctx, dst);
}


static void ggml_sycl_set_main_device(const int main_device) try {
    if (get_current_device_id() == main_device) {
        return;
    }
    check_allow_gpu_index(main_device);
    SYCL_CHECK(ggml_sycl_set_device(main_device));

    if (g_ggml_sycl_debug) {
        dpct::device_info prop;
        SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
            prop, dpct::dev_mgr::instance().get_device(main_device))));
        GGML_LOG_INFO("Using device %d (%s) as main device\n",
                main_device, prop.get_name());
    }
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool ggml_sycl_compute_forward(ggml_backend_sycl_context & ctx, struct ggml_tensor * dst) try {
    GGML_SYCL_DEBUG("[SYCL] ggml_sycl_compute_forward: dst=%s, op=%s\n", dst->name, ggml_op_name(dst->op));
    g_sycl_cur_node = dst;
    if (!g_sycl_loaded) return false;

    if (dst->src[0] != nullptr && ggml_backend_buffer_is_sycl_split(dst->src[0]->buffer)) {
        ggml_sycl_set_peer_access(dst->src[1]->ne[1], ctx.device);
    }

    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_sycl_argmax(ctx, dst);
            break;
        case GGML_OP_ARGMAX_STRICT:
            ggml_sycl_argmax_strict(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_sycl_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_sycl_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_3D:
            ggml_sycl_conv_3d(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_sycl_op_conv_transpose_1d(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_sycl_op_conv2d_transpose(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_sycl_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_sycl_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_sycl_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_sycl_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_sycl_op_set(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_sycl_op_set_rows(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_PRE:
            ggml_sycl_op_dsv4_hc_pre(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_COMB:
            ggml_sycl_op_dsv4_hc_comb(ctx, dst);
            break;
        case GGML_OP_DSV4_HC_POST:
            ggml_sycl_op_dsv4_hc_post(ctx, dst);
            break;
        case GGML_OP_LIGHTNING_INDEXER:
            ggml_sycl_op_lightning_indexer(ctx, dst);
            break;
        case GGML_OP_HEAD_SCAN2:
            ggml_sycl_op_head_scan2(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_sycl_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
            ggml_sycl_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_sycl_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_sycl_sub(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_sycl_count_equal(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_sycl_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_sycl_mul(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_sycl_log(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_sycl_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_NEG:
                    ggml_sycl_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_sycl_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_sycl_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_sycl_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_sycl_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_sycl_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_sycl_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_sycl_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_sycl_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_sycl_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_sycl_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_sycl_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_sycl_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_sycl_softplus(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_sycl_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_ABS:
                    ggml_sycl_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_sycl_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_sycl_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_sycl_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_sycl_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_sycl_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_sycl_trunc(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_sycl_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_sycl_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_sycl_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_sycl_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    ggml_sycl_swiglu_clamp(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_sycl_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_sycl_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_sycl_norm(ctx, dst);
            break;
        case GGML_OP_GROUP_NORM:
            ggml_sycl_group_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_sycl_op_concat(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_sycl_op_pad_reflect_1d(ctx,dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_sycl_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_sycl_pad(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_sycl_leaky_relu(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_sycl_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_sycl_rms_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_sycl_l2_norm(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
            if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
                return false;
            }
            /* ggml_sycl_mul_mat_id is dependent on ggml_sycl_mul_mat */
            ggml_sycl_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            if (dst->src[0]->ne[3] != dst->src[1]->ne[3]) {
                return false;
            }
            ggml_sycl_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_sycl_op_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_sycl_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_sycl_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_sycl_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_sycl_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_sycl_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_sycl_clamp(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_sycl_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_sycl_dup(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            GGML_SYCL_DEBUG("%s: Tensor NO-OP\n", __func__);
            break;
        case GGML_OP_TRI:
            ggml_sycl_op_tri(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_sycl_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_sycl_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_sycl_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_sycl_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_sycl_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_sycl_rope_back(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_sycl_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_sycl_im2col_3d(ctx, dst);
            break;
        case GGML_OP_COL2IM_1D:
            ggml_sycl_col2im_1d(ctx, dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_sycl_pool2d(ctx, dst);
            break;
        case GGML_OP_POOL_1D:
            ggml_sycl_pool1d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_sycl_sum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_sycl_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_sycl_mean(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_sycl_argsort(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_sycl_op_top_k(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_sycl_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_sycl_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_sycl_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_sycl_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_sycl_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_sycl_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_sycl_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_sycl_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_sycl_ssm_scan(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_sycl_fill(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_sycl_cumsum(ctx, dst);
            break;
        case GGML_OP_DIAG:
            ggml_sycl_diag(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_sycl_solve_tri(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_sycl_roll(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_sycl_arange(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_sycl_flash_attn_ext(ctx, dst);
            break;
        default:
            return false;
    }

    return true;
} catch (sycl::exception & e) {
    std::cerr << e.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::cerr << "Error OP "<<ggml_op_name(dst->op)<< std::endl;
    std::exit(1);
}

GGML_API void ggml_backend_sycl_get_device_description(int device, char *description,
                                      size_t description_size) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_device_description\n");
    dpct::device_info prop;
    SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
        prop, dpct::dev_mgr::instance().get_device(device))));
    snprintf(description, description_size, "%s", prop.get_name());
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

bool sycl_get_mem_info(int device, size_t * free, size_t * total) {
    GGML_SYCL_DEBUG("[SYCL] [%s] g_ggml_sycl_get_mem_api=%d\n",
        __func__, g_ggml_sycl_get_mem_api);

    MemoryAPIType mem_api_type = MemoryAPIType::MEMORY_API_TYPE_SYCL;

#ifdef GGML_SYCL_SUPPORT_LEVEL_ZERO_API
    mem_api_type = get_zes_init_res() == ZE_RESULT_SUCCESS ?
        (MemoryAPIType) g_ggml_sycl_get_mem_api : MemoryAPIType::MEMORY_API_TYPE_SYCL;
#else
    mem_api_type = MemoryAPIType::MEMORY_API_TYPE_SYCL;
#endif
    bool res = get_memory_size(dpct::dev_mgr::instance().get_device(device),
        *free, *total, mem_api_type);
    GGML_SYCL_DEBUG("[SYCL] [%s] total = %zu free = %zu\n", __func__, *total, *free);
    return res;
}

void ggml_backend_sycl_get_device_memory(int device, size_t * free, size_t * total) try {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_get_device_memory\n");
    if (!sycl_get_mem_info(device, free, total)) {
        GGML_ABORT("[%s] failed to get device memory size", __func__);
    }
    ggml_sycl_memtrace_report_device("device memory query", device, *free, *total);
} catch (const sycl::exception & exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__ << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_sycl_get_name(ggml_backend_t backend) {

    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;

    return sycl_ctx->name.c_str();
}

static void ggml_backend_sycl_free(ggml_backend_t backend) {
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;

    sycl_worker_drain(sycl_ctx->device, "backend free");  // GGML_SYCL_WORKER: no job may outlive the backend
    sycl_own_erase(sycl_ctx);                              // GGML_SYCL_SYNC_OWN
    delete sycl_ctx;
    delete backend;
}

static void ggml_backend_sycl_set_tensor_async(ggml_backend_t backend,
                                               ggml_tensor *tensor,
                                               const void *data, size_t offset,
                                               size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) && "unsupported buffer type");
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    if (sycl_worker * w = sycl_worker_get(sycl_ctx->device, false); w != nullptr && !w->on_thread()) {
        auto   snap = std::make_shared<std::vector<char>>((const char *) data, (const char *) data + size);
        char * dstp = (char *) tensor->data + offset;
        const uint64_t sq = w->enqueue([stream, snap, dstp, size]() {
            ggml_sycl_qsa_memo_host_write(dstp, size);
            (stream)->memcpy(dstp, snap->data(), size).wait();
        });
        sycl_own_note(sycl_ctx, sycl_ctx->device, sq);  // GGML_SYCL_SYNC_OWN
        return;
    }
    ggml_sycl_qsa_memo_host_write((const char *) tensor->data + offset, size);
    SYCL_CHECK(CHECK_TRY_ERROR(
        (stream)->memcpy((char *)tensor->data + offset, data, size)));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_get_tensor_async(ggml_backend_t backend,
                                               const ggml_tensor *tensor,
                                               void *data, size_t offset,
                                               size_t size) try {
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": tensor", tensor).c_str());
    GGML_SYCL_DEBUG(" size=%zu offset=%zu\n", size, offset);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) && "unsupported buffer type");
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    if (sycl_worker * w = sycl_worker_get(sycl_ctx->device, false); w != nullptr && !w->on_thread()) {
        const char * srcp = (const char *) tensor->data + offset;
        const uint64_t sq = w->enqueue([stream, srcp, data, size]() { (stream)->memcpy(data, srcp, size).wait(); });
        sycl_own_note(sycl_ctx, sycl_ctx->device, sq);  // GGML_SYCL_SYNC_OWN
        return;
    }
    SYCL_CHECK(CHECK_TRY_ERROR((stream)->memcpy(
        data, (const char *)tensor->data + offset, size)));
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool ggml_backend_sycl_cpy_tensor_async(ggml_backend_t backend,
                                               const ggml_tensor *src,
                                               ggml_tensor *dst) try {
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    bool is_cpy_supported                = dst->buffer->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device) &&
                            ggml_backend_buffer_is_sycl(src->buffer);
    if (is_cpy_supported && dpct::per_device_context_enabled() &&
        ((ggml_backend_sycl_buffer_context *) src->buffer->context)->device != sycl_ctx->device) {
        is_cpy_supported = false;   // GGML_SYCL_CONTEXT_PER_DEVICE: src lives in another device's context
    }
    GGML_SYCL_DEBUG("[SYCL] call %s", __func__);
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(": dst", dst).c_str());
    GGML_SYCL_DEBUG("%s", debug_get_tensor_str(" src", src).c_str());
    GGML_SYCL_DEBUG(" is_cpy_supported=%d\n", is_cpy_supported);
    if (is_cpy_supported) {
        /*
        DPCT1009:215: SYCL uses exceptions to report errors and does not use the
        error codes. The original code was commented out and a warning string
        was inserted. You need to rewrite this code.
        */
        const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
        SYCL_CHECK(CHECK_TRY_ERROR((stream)->memcpy(
            dst->data, src->data, ggml_nbytes(dst))));
        return true;
    }

    return false;
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static void ggml_backend_sycl_synchronize(ggml_backend_t backend) try {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *)backend->context;
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    sycl_hang_wait_guard hw(sycl_ctx->device, "backend synchronize (worker drain + queue.wait)");
    if (g_sycl_direct && sycl_worker_enabled()) {
        // gen-overlap r2: a direct thread's own work is on the in-order queue: a barrier behind it, not queue.wait()
        // (which would also wait for kernels a worker submits to the same queue while we wait)
        sycl_hw_scope hw(SYCL_HW_QUEUE);
        SYCL_CHECK(CHECK_TRY_ERROR(stream->ext_oneapi_submit_barrier().wait()));
        return;
    }
    if (sycl_sync_own_level() > 0 && sycl_own_synchronize(sycl_ctx)) {
        return;  // GGML_SYCL_SYNC_OWN: this backend's own jobs and kernels are done
    }
    sycl_worker_drain(sycl_ctx->device, "backend synchronize");  // GGML_SYCL_WORKER: the queued jobs first
    {
        sycl_hw_scope hw(SYCL_HW_QUEUE);
        SYCL_CHECK(CHECK_TRY_ERROR((stream)->wait()));
    }

    GGML_UNUSED(backend);
}
catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static bool ggml_sycl_is_view_or_noop(const ggml_tensor * t) {
    return ggml_is_empty(t) || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_TRANSPOSE ||
           t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_NONE;
}

// match gated_delta_net + the strided cpy that scatters its state snapshots into the cache
// (slot i -> rollback group i, slot 0 newest), so the kernel can write them and skip the cpy.
// returns the number of following nodes to skip (0 = no fusion)
// ported from ggml_cuda_try_gdn_cache_fusion - pure graph inspection, backend-agnostic
static int ggml_sycl_try_gdn_cache_fusion(const ggml_cgraph * cgraph, int node_idx,
                                          ggml_sycl_gated_delta_net_fused_cache & fused_state_cpy) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }

    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel skips the snapshot tail, so the gdn output must not be a graph output, and the cpy
    // found below is taken to be its only reader, as it is in every graph that builds this op
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0); // snapshot slot count
    const int64_t       n_written = std::min<int64_t>(n_tokens, K); // newest n_written slots are written

    // snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // the cpy must be the first node the compute loop below runs, so nothing can read the cache first.
    // skip exactly what that loop skips: views, no-ops, and nodes the graph does not compute.
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_sycl_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view, with the per-seq stride D that the kernel assumes.
    // ggml_cpy pins src to the same element count, so src needs no shape check of its own.
    const std::array<int64_t, GGML_MAX_DIMS> expected_ne = { D, n_seqs, n_written, 1 };
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->data == nullptr ||
        !std::equal(expected_ne.begin(), expected_ne.end(), dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    // replay: the kernel reads the pending inputs (src[6..8]) while it writes the cache, so they must not share memory
    const auto overlaps = [](const ggml_tensor * x, const ggml_tensor * y) {
        const char * x0 = (const char *) x->data;
        const char * y0 = (const char *) y->data;
        return x0 < y0 + ggml_nbytes(y) && y0 < x0 + ggml_nbytes(x);
    };
    for (int s = 6; s <= 8; ++s) {
        if (gdn->src[s] != nullptr && overlaps(gdn->src[s], dst)) {
            return 0;
        }
    }

    fused_state_cpy.data        = (float *) dst->data; // rollback group 0 (newest)
    fused_state_cpy.slot_stride = K > 1 ? (int64_t) (dst->nb[2] / sizeof(float)) : 0;

    // replay (not KDA): the next 4 real nodes may store the k, v, g, beta inputs into the pending rows
    if (gdn->src[6] != nullptr && gdn->src[3]->ne[0] == 1) {
        float * in_dst[4];
        int64_t in_nb2[4];
        int64_t in_nb3[4];
        int     skip_in = skip;
        int     n_in    = 0;
        for (int j = node_idx + skip + 1; n_in < 4 && j < cgraph->n_nodes; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_sycl_is_view_or_noop(n) || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                continue;
            }
            const ggml_tensor * in = gdn->src[1 + n_in];
            const ggml_tensor * s0 = n->src[0];
            const ggml_tensor * d  = n->src[1];
            // the cpy reads the whole input, directly or through a view of the same data
            const bool whole_in = s0 == in || (s0 != nullptr && s0->data == in->data && ggml_are_same_shape(s0, in) &&
                                               ggml_are_same_stride(s0, in));
            if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT) || !whole_in ||
                d->type != GGML_TYPE_F32 || d->data == nullptr || !ggml_are_same_shape(d, in) ||
                d->nb[0] != sizeof(float) || d->nb[1] != d->ne[0]*sizeof(float) ||
                d->nb[2] != d->ne[0]*d->ne[1]*sizeof(float) ||
                overlaps(d, gdn->src[6]) || overlaps(d, gdn->src[7]) || overlaps(d, gdn->src[8])) {
                break;
            }
            in_dst[n_in] = (float *) d->data;
            in_nb2[n_in] = d->nb[2] / sizeof(float);
            in_nb3[n_in] = d->nb[3] / sizeof(float);
            skip_in      = j - node_idx;
            ++n_in;
        }
        if (n_in == 4) {
            for (int c = 0; c < 4; ++c) {
                fused_state_cpy.in_dst[c] = in_dst[c];
                fused_state_cpy.in_nb2[c] = in_nb2[c];
                fused_state_cpy.in_nb3[c] = in_nb3[c];
            }
            skip = skip_in;
        }
    }

    return skip;
}

// GGML_SYCL_OP_TIMING (profiling only, off by default): see the comment where it is read
static int ggml_sycl_op_timing_mode() {
    static const int m = [] { const char * e = getenv("GGML_SYCL_OP_TIMING"); return e ? atoi(e) : 0; }();
    return m;
}
static std::atomic<int> g_sycl_op_timing_decode{0};   // the last graph was a decode graph (<= 8 tokens)
struct sycl_op_timing {
    std::mutex                                        mtx;
    std::map<std::string, std::pair<double, int64_t>> acc;  // key -> (seconds, count)
    int                                               graphs = 0;
    static std::string key(int dev, const char * op, const char * name) {
        std::string k = "d" + std::to_string(dev) + " " + op + " ";
        for (const char * c = name; *c; ++c) {
            const char ch = (*c >= '0' && *c <= '9') ? '#' : *c;
            if (!(ch == '#' && !k.empty() && k.back() == '#')) {
                k += ch;
            }
        }
        return k;
    }
    void add(const std::string & k, double sec) {
        std::lock_guard<std::mutex> lock(mtx);
        auto & a = acc[k];
        a.first += sec;
        a.second++;
    }
    void graph_done_dev0() {
        std::lock_guard<std::mutex> lock(mtx);
        // GGML_SYCL_OP_TIMING_GRAPHS=N (profiling only): graphs per report instead of 2048 (mode 3) / 64, for graph
        // shapes that are rare (a 33-token verify: ~75 per 240-line edit); GGML_SYCL_OP_TIMING_KEYS=N: lines per report
        static const int n_report = [] { const char * e = getenv("GGML_SYCL_OP_TIMING_GRAPHS"); return e && atoi(e) > 0 ? atoi(e) : (ggml_sycl_op_timing_mode() == 3 ? 2048 : 64); }();
        static const size_t n_keys = [] { const char * e = getenv("GGML_SYCL_OP_TIMING_KEYS"); return (size_t) (e && atoi(e) > 0 ? atoi(e) : 60); }();
        if (++graphs < n_report) {
            return;
        }
        std::vector<std::pair<std::string, std::pair<double, int64_t>>> v(acc.begin(), acc.end());
        std::sort(v.begin(), v.end(), [](const auto & x, const auto & y) { return x.second.first > y.second.first; });
        double total = 0;
        for (const auto & e : v) {
            total += e.second.first;
        }
        fprintf(stderr, "[op-timing] %d decode graphs on card 0: %.2f ms per graph summed over cards (%s)\n", graphs,
                1e3 * total / graphs, ggml_sycl_op_timing_mode() == 2 ? "host submit time only" :
                ggml_sycl_op_timing_mode() == 3 ? "GPU timestamps, no host waits" : "sync around each op");
        for (size_t j = 0; j < v.size() && j < n_keys; ++j) {
            fprintf(stderr, "[op-timing]   %8.3f ms/graph %5.1f%% %7.1f/graph  %s\n", 1e3 * v[j].second.first / graphs,
                    100.0 * v[j].second.first / total, (double) v[j].second.second / graphs, v[j].first.c_str());
        }
        acc.clear();
        graphs = 0;
    }
};
static sycl_op_timing g_sycl_op_timing;
// mode 3: a profiling barrier after each op (queues need GGML_SYCL_QUEUE_PROFILING=1); the time between consecutive
// barriers on a card is that op's GPU time. Read in batches, so the host never waits per op.
struct sycl_op_marks {
    std::mutex                                       mtx;
    std::vector<std::pair<std::string, sycl::event>> m[GGML_SYCL_MAX_DEVICES];
    uint64_t                                         last_end[GGML_SYCL_MAX_DEVICES] = {};
    void mark(int dev, queue_ptr q, std::string k) {
        sycl::event e = q->ext_oneapi_submit_barrier();
        std::lock_guard<std::mutex> lock(mtx);
        m[dev].emplace_back(std::move(k), e);
    }
    void drain(int dev) {
        std::vector<std::pair<std::string, sycl::event>> v;
        {
            std::lock_guard<std::mutex> lock(mtx);
            v.swap(m[dev]);
        }
        for (auto & x : v) {
            x.second.wait();
            const uint64_t end = x.second.get_profiling_info<sycl::info::event_profiling::command_end>();
            if (last_end[dev] != 0 && end >= last_end[dev]) {
                g_sycl_op_timing.add(x.first, (end - last_end[dev]) / 1e9);
            }
            last_end[dev] = end;
        }
    }
    size_t size(int dev) {
        std::lock_guard<std::mutex> lock(mtx);
        return m[dev].size();
    }
};
static sycl_op_marks g_sycl_op_marks;
struct sycl_op_timer {
    queue_ptr   q;
    std::string k;
    int64_t     t0 = 0;
    bool        on, sync;
    int         dev3 = -1;   // mode 3: mark on this card at the end
    sycl_op_timer(queue_ptr q, bool on, int dev, const ggml_tensor * node) : q(q), on(on), sync(ggml_sycl_op_timing_mode() != 2) {
        if (on && ggml_sycl_op_timing_mode() == 3) {
            k    = sycl_op_timing::key(dev, ggml_op_desc(node), node->name);
            dev3 = dev;
            this->on = false;
            return;
        }
        if (on) {
            k = sycl_op_timing::key(dev, ggml_op_desc(node), node->name);
            if (sync) {
                q->wait();
            }
            t0 = ggml_time_us();
        }
    }
    ~sycl_op_timer() {
        if (dev3 >= 0) {
            g_sycl_op_marks.mark(dev3, q, std::move(k));
        }
        if (on) {
            if (sync) {
                q->wait();
            }
            g_sycl_op_timing.add(k, (ggml_time_us() - t0) / 1e6);
        }
    }
};

// QSA indexer key pooling: get_rows(cache, blk_cells) -> r strided slices (cont) -> left-deep adds -> scale
struct sycl_qsa_pool_match {
    const ggml_tensor *              get_rows = nullptr;
    int                              r        = 0;
    std::vector<const ggml_tensor *> inner;  // nodes the fused kernel replaces (adds, conts, views, reshape, get_rows)
};

static bool ggml_sycl_match_qsa_pool(const ggml_tensor * sc, sycl_qsa_pool_match & m) {
    if (sc->op != GGML_OP_SCALE || sc->type != GGML_TYPE_F32 || !ggml_is_contiguous(sc) || sc->src[0] == nullptr) {
        return false;
    }
    m.inner.clear();
    std::vector<const ggml_tensor *> leaves;
    const ggml_tensor *              t = sc->src[0];
    while (t->op == GGML_OP_ADD) {
        if (t->type != GGML_TYPE_F32 || !ggml_are_same_shape(t, t->src[0]) || !ggml_are_same_shape(t, t->src[1]) ||
            !ggml_is_contiguous(t) || leaves.size() >= 16) {
            return false;
        }
        m.inner.push_back(t);
        leaves.push_back(t->src[1]);
        t = t->src[0];
    }
    leaves.push_back(t);
    std::reverse(leaves.begin(), leaves.end());
    const int r = (int) leaves.size();
    if (r < 2) {
        return false;
    }
    const ggml_tensor * M = nullptr;
    for (int i = 0; i < r; ++i) {
        const ggml_tensor * c = leaves[i];
        if (c->op != GGML_OP_CONT || c->type != GGML_TYPE_F32 || !ggml_is_contiguous(c) || !ggml_are_same_shape(c, sc)) {
            return false;
        }
        const ggml_tensor * v = c->src[0];
        if (v->op != GGML_OP_VIEW || v->src[0] == nullptr) {
            return false;
        }
        if (M == nullptr) {
            M = v->src[0];
            if (M->type != GGML_TYPE_F32 || M->ne[1] != r || !ggml_is_contiguous(M)) {
                return false;
            }
        } else if (v->src[0] != M) {
            return false;
        }
        if (v->ne[0] != M->ne[0] || v->ne[1] != M->ne[2] || v->ne[2] != M->ne[3] || v->ne[3] != 1 ||
            v->nb[1] != M->nb[2] || v->nb[2] != M->nb[3] || v->data != (const char *) M->data + i * M->nb[1]) {
            return false;
        }
        m.inner.push_back(c);
        m.inner.push_back(v);
    }
    const ggml_tensor * G = M;
    if (M->op == GGML_OP_RESHAPE) {
        m.inner.push_back(M);
        G = M->src[0];
    }
    if (G == nullptr || G->op != GGML_OP_GET_ROWS || G->type != GGML_TYPE_F32 || !ggml_is_contiguous(G) ||
        G->data != M->data) {
        return false;
    }
    const ggml_tensor * A = G->src[0];
    const ggml_tensor * B = G->src[1];
    if ((A->type != GGML_TYPE_Q8_0 && A->type != GGML_TYPE_F16 && A->type != GGML_TYPE_F32) ||
        B->type != GGML_TYPE_I32 || A->ne[3] != 1 || B->ne[2] != 1 || G->ne[3] != 1 || A->ne[2] != B->ne[1] ||
        G->ne[0] != M->ne[0] || G->ne[1] != M->ne[1] * M->ne[2] || G->ne[2] != M->ne[3] || A->nb[0] != ggml_type_size(A->type) ||
        (A->type == GGML_TYPE_Q8_0 && A->ne[0] % QK8_0 != 0) || A->ne[0] > INT_MAX) {
        return false;
    }
    m.inner.push_back(G);
    m.get_rows = G;
    m.r        = r;
    return true;
}

template <typename T> static inline float qsa_pool_load(const char * row, int d);

template <> inline float qsa_pool_load<block_q8_0>(const char * row, int d) {
    const block_q8_0 * b = (const block_q8_0 *) row + d / QK8_0;
    return (float) b->d * (float) b->qs[d % QK8_0];
}

template <> inline float qsa_pool_load<sycl::half>(const char * row, int d) {
    return (float) ((const sycl::half *) row)[d];
}

template <> inline float qsa_pool_load<float>(const char * row, int d) {
    return ((const float *) row)[d];
}

template <typename T>
static void qsa_pool_sycl(const char * a, size_t a_nb1, size_t a_nb2, const char * b, size_t b_nb0, size_t b_nb1,
                          float * dst, int D, int64_t n_blocks, int64_t n_stream, int r, float scale, float bias,
                          dpct::queue_ptr stream) {
    const int64_t n  = (int64_t) D * n_blocks * n_stream;
    const int64_t wg = 256;
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + wg - 1) / wg * wg)), sycl::range<1>(wg)),
                         [=](sycl::nd_item<1> it) {
                             const int64_t i = it.get_global_id(0);
                             if (i >= n) {
                                 return;
                             }
                             const int     d   = (int) (i % D);
                             const int64_t blk = (i / D) % n_blocks;
                             const int64_t s   = i / ((int64_t) D * n_blocks);
                             float         acc = 0.0f;
                             for (int j = 0; j < r; ++j) {
                                 const int32_t cell = *(const int32_t *) (b + (blk * r + j) * b_nb0 + s * b_nb1);
                                 const float   v    = qsa_pool_load<T>(a + (size_t) cell * a_nb1 + s * a_nb2, d);
                                 acc               = j == 0 ? v : acc + v;
                             }
                             dst[i] = scale * acc + bias;
                         });
}

// q8_0, D % 32 == 0: 8 dims per work-item
static void qsa_pool_q8_0_x8_sycl(const char * a, size_t a_nb1, size_t a_nb2, const char * b, size_t b_nb0,
                                  size_t b_nb1, float * dst, int D, int64_t n_blocks, int64_t n_stream, int r,
                                  float scale, float bias, dpct::queue_ptr stream) {
    const int     per_row = D / 8;
    const int64_t n       = (int64_t) per_row * n_blocks * n_stream;
    const int64_t wg      = 128;
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + wg - 1) / wg * wg)), sycl::range<1>(wg)),
                         [=](sycl::nd_item<1> it) {
                             const int64_t i = it.get_global_id(0);
                             if (i >= n) {
                                 return;
                             }
                             const int     d0  = (int) (i % per_row) * 8;
                             const int64_t row = i / per_row;
                             const int64_t blk = row % n_blocks;
                             const int64_t s   = row / n_blocks;
                             float         acc[8];
                             for (int j = 0; j < r; ++j) {
                                 const int32_t      cell = *(const int32_t *) (b + (blk * r + j) * b_nb0 + s * b_nb1);
                                 const block_q8_0 * q    = (const block_q8_0 *) (a + (size_t) cell * a_nb1 + s * a_nb2) + d0 / QK8_0;
                                 const float        dd   = (float) q->d;
                                 const int8_t *     qs   = q->qs + d0 % QK8_0;
#pragma unroll
                                 for (int t = 0; t < 8; ++t) {
                                     const float v = dd * (float) qs[t];
                                     acc[t]        = j == 0 ? v : acc[t] + v;
                                 }
                             }
                             float * o = dst + row * D + d0;
#pragma unroll
                             for (int t = 0; t < 8; ++t) {
                                 o[t] = scale * acc[t] + bias;
                             }
                         });
}

static void ggml_sycl_op_qsa_pool(ggml_backend_sycl_context & ctx, const ggml_tensor * sc, const sycl_qsa_pool_match & m) {
    const ggml_tensor * G = m.get_rows;
    const ggml_tensor * A = G->src[0];
    const ggml_tensor * B = G->src[1];
    float scale, bias;
    memcpy(&scale, (const float *) sc->op_params + 0, sizeof(float));
    memcpy(&bias, (const float *) sc->op_params + 1, sizeof(float));
    const int64_t n_blocks = G->ne[1] / m.r;
    const int64_t n_stream = G->ne[2];
    const char *  a        = (const char *) A->data;
    const char *  b        = (const char *) B->data;
    float *       d        = (float *) sc->data;
    switch (A->type) {
        case GGML_TYPE_Q8_0:
            if (A->ne[0] % QK8_0 == 0) {
                qsa_pool_q8_0_x8_sycl(a, A->nb[1], A->nb[2], b, B->nb[0], B->nb[1], d, (int) A->ne[0], n_blocks, n_stream, m.r, scale, bias, ctx.stream());
                break;
            }
            qsa_pool_sycl<block_q8_0>(a, A->nb[1], A->nb[2], b, B->nb[0], B->nb[1], d, (int) A->ne[0], n_blocks, n_stream, m.r, scale, bias, ctx.stream());
            break;
        case GGML_TYPE_F16:
            qsa_pool_sycl<sycl::half>(a, A->nb[1], A->nb[2], b, B->nb[0], B->nb[1], d, (int) A->ne[0], n_blocks, n_stream, m.r, scale, bias, ctx.stream());
            break;
        default:
            qsa_pool_sycl<float>(a, A->nb[1], A->nb[2], b, B->nb[0], B->nb[1], d, (int) A->ne[0], n_blocks, n_stream, m.r, scale, bias, ctx.stream());
            break;
    }
}

// finds the pooling chains of a split whose intermediates nothing else reads; fills skip and the scale -> match map
static void ggml_sycl_find_qsa_pools(const ggml_cgraph * cgraph, std::unordered_set<const ggml_tensor *> & skip,
                                     std::unordered_map<const ggml_tensor *, sycl_qsa_pool_match> & pools) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_SYCL_QSA_POOL");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled) {
        return;
    }
    std::unordered_set<const ggml_tensor *> in_graph;
    sycl_qsa_pool_match                     m;
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * node = cgraph->nodes[i];
        in_graph.insert(node);
        if (node->op != GGML_OP_SCALE || skip.count(node) || !ggml_sycl_match_qsa_pool(node, m)) {
            continue;
        }
        bool ok = true;
        std::unordered_set<const ggml_tensor *> inner(m.inner.begin(), m.inner.end());
        for (const ggml_tensor * t : m.inner) {
            if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) || (!ggml_sycl_is_view_or_noop(t) && in_graph.count(t) == 0)) {
                ok = false;  // an intermediate is a graph output, or ran in another split
            }
        }
        for (int j = 0; ok && j < cgraph->n_nodes; j++) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (n == node || inner.count(n)) {
                continue;
            }
            for (int k = 0; k < GGML_MAX_SRC; k++) {
                if (n->src[k] && inner.count(n->src[k])) {
                    ok = false;  // something else reads an intermediate
                }
            }
            if (n->view_src && inner.count(n->view_src)) {
                ok = false;
            }
        }
        if (ok) {
            skip.insert(m.inner.begin(), m.inner.end());
            pools[node] = m;
        }
    }
}


// ---------------------------------------------------------------------------------------------------------------
// QSA indexer key memo (see patch_qsa_memo.py): keeps rope(rms_norm(mean of r cache rows) * w) per block per layer

static int ggml_sycl_qsa_memo_env(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

struct sycl_qsa_memo {
    int          device  = -1;
    const char * lo      = nullptr;  // the indexer key cache tensor (root of the views)
    const char * hi      = nullptr;
    size_t       row_nb  = 0;
    int64_t      n_rows  = 0;        // cache rows (cells)
    int64_t      cap     = 0;        // blocks the buffers hold
    int          r       = 0;
    float *      out     = nullptr;  // [cap, 128]
    int32_t *    cells   = nullptr;  // [cap, r]   cell ids each block was computed with (-1: never)
    int32_t *    pos     = nullptr;  // [cap, 4]   rope positions each block was computed with
    uint8_t *    dirty   = nullptr;  // [n_rows]   cells written since the last update
    int32_t *    counter = nullptr;  // recomputed blocks (check mode)
    bool         valid   = false;
    std::array<int32_t, 20> params{};  // what the memo was computed with: weights, eps, scale/bias, rope params
};

static std::mutex                     g_qsa_memo_mutex;
static std::vector<sycl_qsa_memo *>   g_qsa_memos;
static std::atomic<int>               g_qsa_memo_count{0};

static void ggml_sycl_qsa_memo_host_write(const void * p, size_t n) {
    if (g_qsa_memo_count.load(std::memory_order_relaxed) == 0 || p == nullptr || n == 0) {
        return;
    }
    const char *                 a = (const char *) p;
    std::lock_guard<std::mutex> lock(g_qsa_memo_mutex);
    for (sycl_qsa_memo * m : g_qsa_memos) {
        if (a < m->hi && a + n > m->lo) {
            m->valid = false;
        }
    }
}

static const ggml_tensor * ggml_sycl_qsa_root(const ggml_tensor * t) {
    while (t->view_src) {
        t = t->view_src;
    }
    return t;
}

// a graph node writes into a cached key buffer: SET_ROWS marks its rows dirty, anything else drops the memo
static void ggml_sycl_qsa_memo_note_node(ggml_backend_sycl_context & ctx, const ggml_tensor * node) {
    if (g_qsa_memo_count.load(std::memory_order_relaxed) == 0 || ggml_sycl_is_view_or_noop(node) || node->data == nullptr) {
        return;
    }
    const char *    a = (const char *) node->data;
    const size_t    n = ggml_nbytes(node);
    sycl_qsa_memo * hit = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_qsa_memo_mutex);
        for (sycl_qsa_memo * m : g_qsa_memos) {
            if (a < m->hi && a + n > m->lo) {
                hit = m;
                break;
            }
        }
    }
    if (hit == nullptr) {
        return;
    }
    const ggml_tensor * idx = node->src[1];
    const bool rows_ok = node->op == GGML_OP_SET_ROWS && hit->device == ctx.device && a == hit->lo &&
                         node->nb[1] == hit->row_nb && idx != nullptr && ggml_is_contiguous(idx) &&
                         (idx->type == GGML_TYPE_I64 || idx->type == GGML_TYPE_I32) && node->ne[2] == 1 && node->ne[3] == 1;
    if (!rows_ok || !hit->valid) {
        hit->valid = false;
        return;
    }
    const int64_t n_idx  = ggml_nelements(idx);
    uint8_t *     dirty  = hit->dirty;
    const int64_t n_rows = hit->n_rows;
    if (idx->type == GGML_TYPE_I64) {
        const int64_t * ip = (const int64_t *) idx->data;
        ctx.stream()->parallel_for(sycl::range<1>((size_t) n_idx), [=](sycl::id<1> i) {
            const int64_t c = ip[i[0]];
            if (c >= 0 && c < n_rows) {
                dirty[c] = 1;
            }
        });
    } else {
        const int32_t * ip = (const int32_t *) idx->data;
        ctx.stream()->parallel_for(sycl::range<1>((size_t) n_idx), [=](sycl::id<1> i) {
            const int32_t c = ip[i[0]];
            if (c >= 0 && c < n_rows) {
                dirty[c] = 1;
            }
        });
    }
}

struct sycl_qsa_rope_p {
    int   n_dims, n_offs, sections[4];
    bool  imrope;
    float theta_scale, freq_scale, ext_factor, attn_factor, corr0, corr1;
};

struct sycl_qsa_memo_match {
    sycl_qsa_pool_match              pool;
    const ggml_tensor *              sc   = nullptr;
    const ggml_tensor *              rms  = nullptr;
    const ggml_tensor *              mul  = nullptr;
    ggml_tensor *                    rope = nullptr;
    std::vector<ggml_tensor *>       views;  // consumers of rope (redirected to the memo); empty = copy mode
};

static bool ggml_sycl_match_qsa_memo(ggml_tensor * rope, sycl_qsa_memo_match & mm, std::vector<const ggml_tensor *> & inner) {
    if (rope->op != GGML_OP_ROPE || rope->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope) || rope->ne[0] != 128 ||
        rope->ne[1] != 1 || rope->ne[3] != 1) {
        return false;
    }
    const int mode   = ((const int32_t *) rope->op_params)[2];
    const int n_dims = ((const int32_t *) rope->op_params)[1];
    const int n_offs = ((const int32_t *) rope->op_params)[15];
    if (!(mode & GGML_ROPE_TYPE_MROPE) || mode == GGML_ROPE_TYPE_VISION || n_dims <= 0 || n_dims % 16 != 0 ||
        n_offs % 8 != 0 || n_offs < 0 || n_offs + n_dims > 128) {
        return false;
    }
    const ggml_tensor * pos = rope->src[1];
    const ggml_tensor * ff  = rope->src[2];
    if (pos == nullptr || pos->type != GGML_TYPE_I32 || ggml_nelements(pos) != 4 * rope->ne[2] ||
        (ff && (ff->type != GGML_TYPE_F32 || !ggml_is_contiguous(ff)))) {
        return false;
    }
    const ggml_tensor * rs2 = rope->src[0];
    if (rs2 == nullptr || rs2->op != GGML_OP_RESHAPE) {
        return false;
    }
    const ggml_tensor * mul = rs2->src[0];
    if (mul == nullptr || mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul)) {
        return false;
    }
    const ggml_tensor * rms = mul->src[0];
    const ggml_tensor * w   = mul->src[1];
    if (rms == nullptr || rms->op != GGML_OP_RMS_NORM || rms->type != GGML_TYPE_F32 || w == nullptr ||
        w->type != GGML_TYPE_F32 || ggml_nelements(w) != 128 || !ggml_is_contiguous(w) || !ggml_is_contiguous(rms)) {
        return false;
    }
    const ggml_tensor * rs1 = rms->src[0];
    if (rs1 == nullptr || rs1->op != GGML_OP_RESHAPE) {
        return false;
    }
    const ggml_tensor * sc = rs1->src[0];
    if (sc == nullptr || !ggml_sycl_match_qsa_pool(sc, mm.pool)) {
        return false;
    }
    const ggml_tensor * G = mm.pool.get_rows;
    const ggml_tensor * A = G->src[0];
    if (A->type != GGML_TYPE_Q8_0 || A->ne[0] != 128 || G->ne[2] != 1 || mm.pool.r > 8 ||
        G->ne[1] / mm.pool.r != rope->ne[2] || A->data != ggml_sycl_qsa_root(A)->data) {
        return false;
    }
    mm.sc   = sc;
    mm.rms  = rms;
    mm.mul  = mul;
    mm.rope = rope;
    inner   = mm.pool.inner;
    inner.push_back(sc);
    inner.push_back(rs1);
    inner.push_back(rms);
    inner.push_back(mul);
    inner.push_back(rs2);
    return true;
}

static void ggml_sycl_find_qsa_memos(ggml_cgraph * cgraph, std::unordered_set<const ggml_tensor *> & skip,
                                     std::unordered_map<const ggml_tensor *, sycl_qsa_memo_match> & memos) {
    static const bool enabled = ggml_sycl_qsa_memo_env("GGML_SYCL_QSA_MEMO", 1) != 0;
    if (!enabled) {
        return;
    }
    struct cand {
        sycl_qsa_memo_match              mm;
        std::vector<const ggml_tensor *> inner;
        bool                             ok       = true;
        bool                             redirect = true;
    };
    std::vector<cand> cands;
    // role: 0 = replaced intermediate, 1 = the rope, 2 = a view of the rope
    std::unordered_map<const ggml_tensor *, std::pair<int, int>> watched;

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_ROPE) {
            continue;
        }
        cand c;
        if (!ggml_sycl_match_qsa_memo(node, c.mm, c.inner)) {
            continue;
        }
        // the replaced nodes must be exactly the ones that run right before the rope (so running all at the rope is
        // equivalent), all in this graph
        std::unordered_set<const ggml_tensor *> iset(c.inner.begin(), c.inner.end());
        int n_compute = 0;
        for (const ggml_tensor * t : c.inner) {
            if (t->flags & GGML_TENSOR_FLAG_OUTPUT) {
                c.ok = false;
            }
            n_compute += ggml_sycl_is_view_or_noop(t) ? 0 : 1;
        }
        int found = 0;
        for (int j = i - 1; c.ok && j >= 0 && found < n_compute; j--) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (ggml_sycl_is_view_or_noop(n)) {
                continue;
            }
            if (!iset.count(n)) {
                c.ok = false;
            }
            found++;
        }
        if (!c.ok || found != n_compute) {
            continue;
        }
        c.redirect = !(node->flags & GGML_TENSOR_FLAG_OUTPUT);
        const int id = (int) cands.size();
        for (const ggml_tensor * t : c.inner) {
            watched[t] = { id, 0 };
        }
        watched[node] = { id, 1 };
        cands.push_back(std::move(c));
    }
    if (cands.empty()) {
        return;
    }

    // one pass over every reader
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * n  = cgraph->nodes[i];
        int           nc = -1;
        int           nr = -1;
        {
            const auto it = watched.find(n);
            if (it != watched.end()) {
                nc = it->second.first;
                nr = it->second.second;
            }
        }
        bool new_view = false;
        int  view_of  = -1;
        for (int k = 0; k <= GGML_MAX_SRC; k++) {
            const ggml_tensor * src = k < GGML_MAX_SRC ? n->src[k] : n->view_src;
            if (src == nullptr || (k == GGML_MAX_SRC && src == n->src[0])) {
                continue;
            }
            const auto it = watched.find(src);
            if (it == watched.end()) {
                continue;
            }
            const int c    = it->second.first;
            const int role = it->second.second;
            if (role == 0) {
                if (nc != c || nr == 2) {
                    cands[c].ok = false;  // something else reads an intermediate
                }
            } else if (role == 1) {
                if ((n->op == GGML_OP_RESHAPE || n->op == GGML_OP_VIEW) && k == 0) {
                    new_view = true;
                    view_of  = c;
                } else {
                    cands[c].redirect = false;
                }
            } else {
                if (!(n->op == GGML_OP_MUL_MAT && k == 0)) {
                    cands[c].redirect = false;  // only the score matmul may read the rope through a view
                }
            }
        }
        if (new_view) {
            if (n->flags & GGML_TENSOR_FLAG_OUTPUT) {
                cands[view_of].redirect = false;
            }
            cands[view_of].mm.views.push_back(n);
            watched[n] = { view_of, 2 };
        }
    }

    for (cand & c : cands) {
        if (!c.ok) {
            continue;
        }
        if (!c.redirect) {
            c.mm.views.clear();
        }
        skip.insert(c.inner.begin(), c.inner.end());
        memos[c.mm.rope] = c.mm;
    }
}

static inline float qsa_rope_yarn_ramp(const float low, const float high, const int i0) {
    const float y = (i0 / 2 - low) / sycl::max(0.001f, high - low);
    return 1.0f - sycl::min(1.0f, sycl::max(0.0f, y));
}

static void qsa_memo_update_sycl(const char * a, size_t a_nb1, const int32_t * bc, const int32_t * bp, const float * w,
                                 const float * ff, float * out, int32_t * m_cells, int32_t * m_pos,
                                 const uint8_t * dirty, int32_t * counter, int64_t n_rows, int64_t n_blocks, int r,
                                 float scale, float bias, float eps, sycl_qsa_rope_p rp, dpct::queue_ptr stream) {
    const int64_t wg = 128;
    const int64_t n  = n_blocks * 16;
    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) ((n + wg - 1) / wg * wg)), sycl::range<1>((size_t) wg)),
        [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            const auto    sg   = it.get_sub_group();
            const int     lane = (int) sg.get_local_linear_id();
            const int64_t blk  = (int64_t) it.get_global_id(0) / 16;
            if (blk >= n_blocks) {
                return;  // whole sub-groups: n_blocks*16 and the work-group are multiples of 16
            }
            bool d = false;
            if (lane < r) {
                const int32_t c = bc[blk * r + lane];
                d = c != m_cells[blk * r + lane] || (c >= 0 && c < n_rows && dirty[c]);
            } else if (lane >= 8 && lane < 12) {
                d = bp[blk + n_blocks * (lane - 8)] != m_pos[blk * 4 + (lane - 8)];
            }
            if (!sycl::any_of_group(sg, d)) {
                return;
            }

            const int d0 = lane * 8;
            float     x[8];
            for (int j = 0; j < r; ++j) {
                const int32_t      cell = bc[blk * r + j];
                const block_q8_0 * q    = (const block_q8_0 *) (a + (size_t) cell * a_nb1) + d0 / QK8_0;
                const float        dd   = (float) q->d;
                const int8_t *     qs   = q->qs + d0 % QK8_0;
#pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const float v = dd * (float) qs[t];
                    x[t]          = j == 0 ? v : x[t] + v;
                }
            }
            float ss = 0.0f;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                x[t] = scale * x[t] + bias;
                ss += x[t] * x[t];
            }
            ss                = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            const float rnorm = sycl::rsqrt(ss / 128.0f + eps);
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                x[t] = rnorm * x[t] * w[d0 + t];
            }

            // rotated pairs are (n_offs + p, n_offs + p + n_dims/2): n_dims/16 lanes apart, same slot
            const int half  = rp.n_dims / 2;
            const int rel0  = d0 - rp.n_offs;
            const int shift = half / 8;
            int       src   = lane;
            if (rel0 >= 0 && rel0 < half) {
                src = lane + shift;
            } else if (rel0 >= half && rel0 < rp.n_dims) {
                src = lane - shift;
            }
            float o[8];
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const float pv  = sycl::select_from_group(sg, x[t], src);
                const int   rel = rel0 + t;
                if (rel < 0 || rel >= rp.n_dims) {
                    o[t] = x[t];
                    continue;
                }
                const bool first = rel < half;
                const int  pp    = first ? rel : rel - half;
                const int  iw    = 2 * pp;
                const int  sect_dims = rp.sections[0] + rp.sections[1] + rp.sections[2] + rp.sections[3];
                const int  sec_w     = rp.sections[1] + rp.sections[0];
                const int  sector    = (iw / 2) % sect_dims;
                const float tp       = dpct::pow(rp.theta_scale, iw / 2.0f);
                float      theta_base = 0.0f;
                if (rp.imrope) {
                    if (sector % 3 == 1 && sector < 3 * rp.sections[1]) {
                        theta_base = bp[blk + n_blocks * 1] * tp;
                    } else if (sector % 3 == 2 && sector < 3 * rp.sections[2]) {
                        theta_base = bp[blk + n_blocks * 2] * tp;
                    } else if (sector % 3 == 0 && sector < 3 * rp.sections[0]) {
                        theta_base = bp[blk] * tp;
                    } else {
                        theta_base = bp[blk + n_blocks * 3] * tp;
                    }
                } else {
                    if (sector < rp.sections[0]) {
                        theta_base = bp[blk] * tp;
                    } else if (sector >= rp.sections[0] && sector < sec_w) {
                        theta_base = bp[blk + n_blocks * 1] * tp;
                    } else if (sector >= sec_w && sector < sec_w + rp.sections[2]) {
                        theta_base = bp[blk + n_blocks * 2] * tp;
                    } else if (sector >= sec_w + rp.sections[2]) {
                        theta_base = bp[blk + n_blocks * 3] * tp;
                    }
                }
                const float freq_factor  = ff ? ff[iw / 2] : 1.0f;
                const float theta_extrap = theta_base / freq_factor;
                float       theta_interp = rp.freq_scale * theta_extrap;
                float       theta        = theta_interp;
                float       mscale       = rp.attn_factor;
                if (rp.ext_factor != 0.0f) {
                    const float ramp_mix = qsa_rope_yarn_ramp(rp.corr0, rp.corr1, iw) * rp.ext_factor;
                    theta                = theta_interp * (1 - ramp_mix) + theta_extrap * ramp_mix;
                    mscale *= 1.0f + 0.1f * sycl::log(1.0f / rp.freq_scale);
                }
                const float cos_theta = sycl::cos(theta) * mscale;
                const float sin_theta = sycl::sin(theta) * mscale;
                if (first) {
                    o[t] = x[t] * cos_theta - pv * sin_theta;
                } else {
                    o[t] = pv * sin_theta + x[t] * cos_theta;
                }
            }
            float * op = out + blk * 128 + d0;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                op[t] = o[t];
            }
            if (lane < r) {
                m_cells[blk * r + lane] = bc[blk * r + lane];
            } else if (lane >= 8 && lane < 12) {
                m_pos[blk * 4 + (lane - 8)] = bp[blk + n_blocks * (lane - 8)];
            }
            if (counter && lane == 0) {
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(*counter)
                    .fetch_add(1);
            }
        });
}

static sycl_qsa_memo * ggml_sycl_qsa_memo_get(ggml_backend_sycl_context & ctx, const ggml_tensor * A, int r, int64_t n_blocks) {
    const ggml_tensor * root = ggml_sycl_qsa_root(A);
    const char *        lo   = (const char *) root->data;
    sycl_qsa_memo *     m    = nullptr;
    {
        std::lock_guard<std::mutex> lock(g_qsa_memo_mutex);
        for (sycl_qsa_memo * x : g_qsa_memos) {
            if (x->lo == lo && x->device == ctx.device) {
                m = x;
                break;
            }
        }
        if (m == nullptr) {
            m         = new sycl_qsa_memo();
            m->device = ctx.device;
            m->lo     = lo;
            m->hi     = lo + ggml_nbytes(root);
            m->row_nb = A->nb[1];
            m->n_rows = (int64_t) (ggml_nbytes(root) / A->nb[1]);
            g_qsa_memos.push_back(m);
            g_qsa_memo_count.fetch_add(1);
        }
    }
    dpct::queue_ptr q = ctx.stream();
    if (m->dirty == nullptr) {
        m->dirty   = sycl::malloc_device<uint8_t>((size_t) m->n_rows, *q);
        m->counter = sycl::malloc_device<int32_t>(1, *q);
        q->memset(m->dirty, 0, (size_t) m->n_rows);
    }
    if (n_blocks > m->cap || r != m->r) {
        // grow by a quarter (rounded to 4096 blocks) and recompute everything once
        int64_t cap = (n_blocks + n_blocks / 4 + 4095) / 4096 * 4096;
        cap         = std::max<int64_t>(n_blocks, std::min<int64_t>(cap, (m->n_rows + r - 1) / r));
        q->wait();
        if (m->out) {
            sycl::free(m->out, *q);
            sycl::free(m->cells, *q);
            sycl::free(m->pos, *q);
        }
        m->out   = sycl::malloc_device<float>((size_t) cap * 128, *q);
        m->cells = sycl::malloc_device<int32_t>((size_t) cap * r, *q);
        m->pos   = sycl::malloc_device<int32_t>((size_t) cap * 4, *q);
        m->cap   = cap;
        m->r     = r;
        m->valid = false;
    }
    return m;
}

// runs at the rope node: brings the memo up to date and points the score matmul (or the rope output) at it
static void ggml_sycl_qsa_memo_run(ggml_backend_sycl_context & ctx, const sycl_qsa_memo_match & mm,
                                   std::vector<std::pair<ggml_tensor *, void *>> & restore) {
    static const int check = ggml_sycl_qsa_memo_env("GGML_SYCL_QSA_MEMO_CHECK", 0);
    const ggml_tensor * G     = mm.pool.get_rows;
    const ggml_tensor * A     = G->src[0];
    const ggml_tensor * B     = G->src[1];
    ggml_tensor *       rope  = mm.rope;
    const ggml_tensor * w     = mm.mul->src[1];
    const ggml_tensor * pos   = rope->src[1];
    const ggml_tensor * ff    = rope->src[2];
    const int           r     = mm.pool.r;
    const int64_t       n_blk = rope->ne[2];

    float scale, bias, eps;
    memcpy(&scale, (const float *) mm.sc->op_params + 0, sizeof(float));
    memcpy(&bias, (const float *) mm.sc->op_params + 1, sizeof(float));
    memcpy(&eps, (const float *) mm.rms->op_params + 0, sizeof(float));

    sycl_qsa_rope_p rp;
    const int32_t * op = (const int32_t *) rope->op_params;
    rp.n_dims          = op[1];
    rp.n_offs          = op[15];
    float freq_base, beta_fast, beta_slow;
    memcpy(&freq_base, op + 5, sizeof(float));
    memcpy(&rp.freq_scale, op + 6, sizeof(float));
    memcpy(&rp.ext_factor, op + 7, sizeof(float));
    memcpy(&rp.attn_factor, op + 8, sizeof(float));
    memcpy(&beta_fast, op + 9, sizeof(float));
    memcpy(&beta_slow, op + 10, sizeof(float));
    memcpy(rp.sections, op + 11, sizeof(int) * 4);
    rp.imrope      = op[2] == GGML_ROPE_TYPE_IMROPE;
    rp.theta_scale = powf(freq_base, -2.0f / rp.n_dims);
    float corr[2];
    ggml_rope_yarn_corr_dims(rp.n_dims, op[4], freq_base, beta_fast, beta_slow, ggml_rope_get_truncate(rope), corr);
    rp.corr0 = corr[0];
    rp.corr1 = corr[1];

    std::array<int32_t, 20> params{};
    const uintptr_t         wp = (uintptr_t) w->data;
    const uintptr_t         fp = ff ? (uintptr_t) ff->data : 0;
    params[0] = (int32_t) wp;
    params[1] = (int32_t) (wp >> 32);
    params[2] = (int32_t) fp;
    params[3] = (int32_t) (fp >> 32);
    memcpy(&params[4], &eps, 4);
    memcpy(&params[5], &scale, 4);
    memcpy(&params[6], &bias, 4);
    for (int k = 0; k < 13; ++k) {
        params[7 + k] = op[1 + k];
    }

    dpct::queue_ptr q = ctx.stream();
    sycl_qsa_memo * m = ggml_sycl_qsa_memo_get(ctx, A, r, n_blk);
    if (m->params != params) {
        m->params = params;
        m->valid  = false;
    }
    const bool was_valid = m->valid;
    if (!m->valid) {
        q->memset(m->cells, 0xff, (size_t) m->cap * r * sizeof(int32_t));
        q->memset(m->dirty, 0, (size_t) m->n_rows);
        m->valid = true;
    }
    if (check) {
        q->memset(m->counter, 0, sizeof(int32_t));
    }
    qsa_memo_update_sycl((const char *) A->data, A->nb[1], (const int32_t *) B->data, (const int32_t *) pos->data,
                         (const float *) w->data, ff ? (const float *) ff->data : nullptr, m->out, m->cells, m->pos,
                         m->dirty, check ? m->counter : nullptr, m->n_rows, n_blk, r, scale, bias, eps, rp, q);
    q->memset(m->dirty, 0, (size_t) m->n_rows);

    if (check) {
        // the original ops, whose result goes downstream; compare the memo against it
        ggml_sycl_op_qsa_pool(ctx, mm.sc, mm.pool);
        ggml_sycl_compute_forward(ctx, const_cast<ggml_tensor *>(mm.rms));
        ggml_sycl_compute_forward(ctx, const_cast<ggml_tensor *>(mm.mul));
        ggml_sycl_compute_forward(ctx, rope);
        const int64_t      n = n_blk * 128;
        std::vector<float> hm(n), hr(n);
        int32_t            h_cnt = 0;
        q->memcpy(hm.data(), m->out, n * sizeof(float));
        q->memcpy(hr.data(), rope->data, n * sizeof(float));
        q->memcpy(&h_cnt, m->counter, sizeof(int32_t));
        q->wait();
        double max_diff = 0.0, se = 0.0, sr = 0.0;
        for (int64_t i = 0; i < n; ++i) {
            const double d = (double) hm[i] - (double) hr[i];
            max_diff       = std::max(max_diff, std::fabs(d));
            se += d * d;
            sr += (double) hr[i] * hr[i];
        }
        fprintf(stderr, "[QSA-MEMO-CHECK] dev=%d n_blocks=%lld recomputed=%d %s max|diff|=%.3g nmse=%.3g\n", ctx.device,
                (long long) n_blk, (int) h_cnt, was_valid ? "incremental" : "full", max_diff, sr > 0 ? se / sr : 0.0);
        return;
    }

    if (!mm.views.empty()) {
        for (ggml_tensor * v : mm.views) {
            restore.emplace_back(v, v->data);
            v->data = (char *) m->out + ((const char *) v->data - (const char *) rope->data);
        }
    } else {
        q->memcpy(rope->data, m->out, (size_t) n_blk * 128 * sizeof(float));
    }
}

// GGML_SYCL_MOE_SUM=1: MUL(experts, weights) -> n_used views -> chain of ADDs as one kernel. Returns nodes to skip.
static int ggml_sycl_moe_weighted_sum_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int node_idx) {
    static const bool on = [] { const char * e = getenv("GGML_SYCL_MOE_SUM"); return e && atoi(e) != 0; }();
    if (!on) {
        return 0;
    }
    const ggml_tensor * mul = cgraph->nodes[node_idx];
    const ggml_tensor * A   = mul->src[0];
    const ggml_tensor * W   = mul->src[1];
    if (mul->type != GGML_TYPE_F32 || A == nullptr || W == nullptr || A->type != GGML_TYPE_F32 ||
        W->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || mul->ne[3] != 1 || A->nb[0] != sizeof(float) ||
        !ggml_are_same_shape(mul, A) || W->ne[0] != 1 || W->ne[1] != mul->ne[1] || W->ne[2] != mul->ne[2] ||
        W->ne[3] != 1) {
        return 0;
    }
    const int64_t D  = mul->ne[0];
    const int64_t NE = mul->ne[1];
    const int64_t T  = mul->ne[2];
    if (NE < 2 || NE > 32 || !ggml_node_has_n_uses(cgraph, node_idx, (int32_t) NE)) {
        return 0;
    }
    auto is_view_k = [&](const ggml_tensor * v, int64_t k) {
        return v != nullptr && v->op == GGML_OP_VIEW && v->view_src == mul && v->type == GGML_TYPE_F32 &&
               v->ne[0] == D && v->ne[1] == T && v->ne[2] == 1 && v->ne[3] == 1 && v->nb[0] == sizeof(float) &&
               v->nb[1] == mul->nb[2] && (const char *) v->data == (const char *) mul->data + (size_t) k * mul->nb[1];
    };
    const ggml_tensor * acc  = nullptr;
    int64_t             k    = 1;
    int                 last = -1;
    for (int j = node_idx + 1; j < cgraph->n_nodes && k < NE; ++j) {
        const ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_is_empty(nj) || nj->op == GGML_OP_RESHAPE || nj->op == GGML_OP_TRANSPOSE ||
            nj->op == GGML_OP_VIEW || nj->op == GGML_OP_PERMUTE || nj->op == GGML_OP_NONE ||
            (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;  // not a launch
        }
        if (nj->op != GGML_OP_ADD || nj->type != GGML_TYPE_F32 || !ggml_is_contiguous(nj) || nj->ne[0] != D ||
            nj->ne[1] != T || nj->ne[2] != 1 || nj->ne[3] != 1) {
            return 0;
        }
        const bool first_ok = acc == nullptr && is_view_k(nj->src[0], 0) && is_view_k(nj->src[1], 1);
        const bool next_ok  = acc != nullptr && nj->src[0] == acc && is_view_k(nj->src[1], k);
        if (!first_ok && !next_ok) {
            return 0;
        }
        k++;
        if (k < NE && !ggml_node_has_n_uses(cgraph, j, 1)) {
            return 0;
        }
        acc  = nj;
        last = j;
    }
    if (k != NE || last < 0) {
        return 0;
    }
    static bool announced = false;
    if (!announced) {
        announced = true;
        fprintf(stderr, "[sycl] GGML_SYCL_MOE_SUM: fused MoE weighted sum in use (first: %s, %lld experts, %lld x %lld)\n",
                acc->name, (long long) NE, (long long) D, (long long) T);
    }
    const char *  a   = (const char *) A->data;
    const char *  w   = (const char *) W->data;
    float *       out = (float *) acc->data;
    const size_t  a1 = A->nb[1], a2 = A->nb[2], w1 = W->nb[1], w2 = W->nb[2];
    const int64_t n   = D * T;
    // The allocator may have put the output in place over A or W (in-place MUL / ADDs): then, with T > 1, one token's
    // write lands in input another token still reads. Write to a temporary and copy it into place in that case.
    const char *  ob    = (const char *) out;
    const size_t  obn   = (size_t) n * sizeof(float);
    auto          ovl   = [&](const ggml_tensor * t) {
        const char * tb = (const char *) t->data;
        return ob < tb + ggml_nbytes(t) && tb < ob + obn;
    };
    const bool    alias = ovl(A) || ovl(W);
    static bool   alias_announced = false;
    if (alias && !alias_announced) {
        alias_announced = true;
        fprintf(stderr, "[sycl] GGML_SYCL_MOE_SUM: output overlaps its input (T=%lld): using a temporary buffer\n",
                (long long) T);
    }
    ggml_sycl_pool_alloc<float> tmp(ctx.pool());
    float *       dst = alias ? tmp.alloc(n) : out;
    const int     ne  = (int) NE;
    constexpr int WG  = 256;
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) ((n + WG - 1) / WG) * WG), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
            const int64_t idx = it.get_global_id(0);
            if (idx >= n) {
                return;
            }
            const int64_t t  = idx / D;
            const int64_t d  = idx - t * D;
            const char *  at = a + t * a2 + d * sizeof(float);
            const char *  wt = w + t * w2;
            float         s  = *(const float *) at * *(const float *) wt;
            for (int kk = 1; kk < ne; ++kk) {
                const float p = *(const float *) (at + kk * a1) * *(const float *) (wt + kk * w1);
                s             = s + p;
            }
            dst[idx] = s;
        });
    if (alias) {
        ctx.stream()->memcpy(out, dst, obn);
    }
    return last - node_idx;
}

// GGML_SYCL_EW_FUSE=1: small consecutive elementwise chains as one kernel (A: SCALE-SIGMOID-SCALE, B: SIGMOID-MUL-ADD,
// C: MUL-ADD), see patch_ew_fuse.py. Returns the nodes to skip.
static int ggml_sycl_next_launch(const ggml_cgraph * cgraph, int i) {
    for (int j = i + 1; j < cgraph->n_nodes; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_is_empty(n) || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_VIEW ||
            n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE || (n->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        return j;
    }
    return -1;
}

struct sycl_ew_bcast {  // a broadcastable F32 operand: element (i0, i1, i2) at data + (i0 % ne0) * nb0 + ...
    const char * data;
    int64_t      ne0, ne1, ne2;
    size_t       nb0, nb1, nb2;
};

static bool ggml_sycl_ew_bcast_of(const ggml_tensor * t, const ggml_tensor * like, sycl_ew_bcast & b) {
    if (t == nullptr || t->type != GGML_TYPE_F32 || t->ne[3] != 1 || like->ne[3] != 1) {
        return false;
    }
    for (int d = 0; d < 3; ++d) {
        if (t->ne[d] != 1 && t->ne[d] != like->ne[d]) {
            return false;
        }
    }
    b = { (const char *) t->data, t->ne[0], t->ne[1], t->ne[2], t->nb[0], t->nb[1], t->nb[2] };
    return true;
}

static int ggml_sycl_ew_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_SYCL_EW_FUSE"); return e && atoi(e) != 0; }();
    if (!on) {
        return 0;
    }
    // decode sizes only (up to 8 tokens of [2560, 4]): on prompt batches the stock broadcast kernels are faster
    constexpr int64_t ew_max = 2560 * 4 * 8;
    ggml_tensor * n0 = cgraph->nodes[i];
    auto f32c = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[3] == 1; };
    if (!f32c(n0) || !ggml_node_has_n_uses(cgraph, i, 1)) {
        return 0;
    }
    const int j1 = ggml_sycl_next_launch(cgraph, i);
    if (j1 < 0) {
        return 0;
    }
    ggml_tensor * n1 = cgraph->nodes[j1];
    constexpr int WG = 256;
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr q = ctx.stream();

    // A: SCALE -> SIGMOID -> SCALE
    if (n0->op == GGML_OP_SCALE && n1->op == GGML_OP_UNARY && ggml_get_unary_op(n1) == GGML_UNARY_OP_SIGMOID &&
        n1->src[0] == n0 && f32c(n1) && ggml_are_same_shape(n0, n1) && ggml_node_has_n_uses(cgraph, j1, 1) &&
        f32c(n0->src[0]) && ggml_are_same_shape(n0, n0->src[0])) {
        const int j2 = ggml_sycl_next_launch(cgraph, j1);
        if (j2 < 0) {
            return 0;
        }
        ggml_tensor * n2 = cgraph->nodes[j2];
        if (n2->op != GGML_OP_SCALE || n2->src[0] != n1 || !f32c(n2) || !ggml_are_same_shape(n2, n1) ||
            ggml_nelements(n2) > ew_max) {
            return 0;
        }
        float s1, b1, s2, b2;
        memcpy(&s1, (const float *) n0->op_params + 0, sizeof(float));
        memcpy(&b1, (const float *) n0->op_params + 1, sizeof(float));
        memcpy(&s2, (const float *) n2->op_params + 0, sizeof(float));
        memcpy(&b2, (const float *) n2->op_params + 1, sizeof(float));
        const float * x   = (const float *) n0->src[0]->data;
        float *       out = (float *) n2->data;
        const int64_t n   = ggml_nelements(n2);
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + WG - 1) / WG) * WG), sycl::range<1>(WG)),
                        [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
                            const int64_t k = it.get_global_id(0);
                            if (k >= n) {
                                return;
                            }
                            const float a = x[k] * s1 + b1;
                            const float g = 1.0f / (1.0f + sycl::exp(-a));
                            out[k]        = g * s2 + b2;
                        });
        return j2 - i;
    }

    // B (SIGMOID -> MUL -> ADD) and C (MUL -> ADD): out = c + x * f(g), f = sigmoid or identity
    const bool          sig = n0->op == GGML_OP_UNARY && ggml_get_unary_op(n0) == GGML_UNARY_OP_SIGMOID;
    const ggml_tensor * gin = nullptr;  // the gate before f
    ggml_tensor *       mul = nullptr;
    int                 jm  = -1;
    if (sig) {
        if (n1->op != GGML_OP_MUL || n1->src[1] != n0 || !f32c(n1) || !ggml_node_has_n_uses(cgraph, j1, 1) ||
            !f32c(n0->src[0]) || !ggml_are_same_shape(n0, n0->src[0])) {
            return 0;
        }
        gin = n0->src[0];
        mul = n1;
        jm  = j1;
    } else if (n0->op == GGML_OP_MUL) {
        gin = n0->src[1];
        mul = n0;
        jm  = i;
    } else {
        return 0;
    }
    const int ja = sig ? ggml_sycl_next_launch(cgraph, j1) : j1;
    if (ja < 0) {
        return 0;
    }
    ggml_tensor * add = cgraph->nodes[ja];
    if (add->op != GGML_OP_ADD || !f32c(add) || !ggml_are_same_shape(add, mul) || ggml_nelements(add) > ew_max ||
        (add->src[0] != mul && add->src[1] != mul) || (add->src[0] == mul && add->src[1] == mul)) {
        return 0;
    }
    const ggml_tensor * c = add->src[0] == mul ? add->src[1] : add->src[0];
    const ggml_tensor * x = mul->src[0];
    sycl_ew_bcast       G;
    if (!f32c(c) || !ggml_are_same_shape(c, add) || !f32c(x) || !ggml_are_same_shape(x, mul) ||
        !ggml_sycl_ew_bcast_of(sig ? n0 : gin, mul, G)) {
        return 0;
    }
    if (sig) {
        G.data = (const char *) gin->data;  // same shape and layout as the sigmoid output
        G.nb0 = gin->nb[0]; G.nb1 = gin->nb[1]; G.nb2 = gin->nb[2];
    }
    {
        // the allocator may place the output over a dead input: harmless for x and c (each element reads and writes
        // its own index), not for the broadcast gate that other work-items still read
        const char * o0 = (const char *) add->data;
        const char * o1 = o0 + ggml_nbytes(add);
        const char * g0 = (const char *) gin->data;
        const char * g1 = g0 + ggml_nbytes(gin);
        if (o0 < g1 && g0 < o1) {
            return 0;
        }
    }
    const bool    c_first = add->src[0] == c;
    const float * xd      = (const float *) x->data;
    const float * cd      = (const float *) c->data;
    float *       out     = (float *) add->data;
    const int64_t ne0 = mul->ne[0], ne1 = mul->ne[1];
    const int64_t n   = ggml_nelements(add);
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + WG - 1) / WG) * WG), sycl::range<1>(WG)),
                    [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
                        const int64_t k = it.get_global_id(0);
                        if (k >= n) {
                            return;
                        }
                        const int64_t i0 = k % ne0;
                        const int64_t i1 = (k / ne0) % ne1;
                        const int64_t i2 = k / (ne0 * ne1);
                        float         g  = *(const float *) (G.data + (i0 % G.ne0) * G.nb0 + (i1 % G.ne1) * G.nb1 +
                                                       (i2 % G.ne2) * G.nb2);
                        if (sig) {
                            g = 1.0f / (1.0f + sycl::exp(-g));
                        }
                        const float p = xd[k] * g;
                        out[k]        = c_first ? cd[k] + p : p + cd[k];
                    });
    static bool announced_b = false, announced_c = false;
    bool & ann = sig ? announced_b : announced_c;
    if (!ann) {
        ann = true;
        fprintf(stderr, "[sycl] GGML_SYCL_EW_FUSE: %s fused (first: %s)\n", sig ? "SIGMOID-MUL-ADD" : "MUL-ADD", add->name);
    }
    return ja - i;
}

// GGML_SYCL_EW_DAG=1 (18 Nov 2026, fuse agent): a run of consecutive element-wise launches (ADD SUB MUL DIV SCALE CLAMP
// SQR SQRT CONT CPY REPEAT and the unary SIGMOID SILU SOFTPLUS ABS SGN NEG EXP TANH RELU, all F32) whose intermediate
// results are used only inside the run becomes one kernel. Each work-item computes one element of the run's last node
// with a small interpreter: the run is laid out as a tree (a node read twice is evaluated twice), operands from outside
// the run are read through their own strides with ggml broadcasting, run nodes are reached directly or through
// RESHAPE views only. Decode sizes only (GGML_SYCL_EW_DAG_MAX elements, default 163840 = [10240, 16]).
// v2: operands live inside their instruction and every array index in the kernel is a compile-time constant (v1 indexed
// the program by run-time values, which put it in private memory: 15-20 us per fused launch); the host caches each
// node's outcome, so a node that does not fuse costs one lookup per token.
// GGML_SYCL_EW_DAG_LOG=N prints the first N fused runs. Returns the nodes to skip (0 = not fused).
#define EWD_MAXI 12
enum ewd_opc : int32_t {
    EWD_ADD, EWD_SUB, EWD_MUL, EWD_DIV, EWD_SCALE, EWD_CLAMP, EWD_SQR, EWD_SQRT, EWD_COPY,
    EWD_SIGMOID, EWD_SILU, EWD_SOFTPLUS, EWD_ABS, EWD_SGN, EWD_NEG, EWD_EXP, EWD_TANH, EWD_RELU,
};
struct ewd_opnd {
    const char * p;       // outside operand: data (child < 0)
    int32_t      nb[3];   // outside operand: byte strides
    int32_t      lne[3];  // shape as the consumer sees it
    int16_t      child;   // >= 0: the instruction that produces it
    int8_t       lin;     // 1: consumer linear index = operand linear index (CONT / CPY to another shape)
    int8_t       rs;      // 1: run node seen through a reshape (its shape differs from lne)
};
struct ewd_ins {
    int32_t  op;
    float    p0, p1;
    int32_t  ne[3];
    int32_t  nsrc;
    ewd_opnd o[2];
};
struct ewd_prog {
    ewd_ins ins[EWD_MAXI];
    int32_t ni;
};

static inline int32_t ewd_lin(int32_t l, const int32_t * ne, const int32_t * lne, int32_t lin) {
    if (lin) {
        return l;
    }
    const int32_t i0 = l % ne[0];
    const int32_t r  = l / ne[0];
    const int32_t i1 = r % ne[1];
    const int32_t i2 = r / ne[1];
    return (i0 % lne[0]) + lne[0] * ((i1 % lne[1]) + lne[1] * (i2 % lne[2]));
}

static bool ewd_op_of(const ggml_tensor * t, int32_t & op, float & p0, float & p1) {
    p0 = p1 = 0.0f;
    switch (t->op) {
        case GGML_OP_ADD: op = EWD_ADD; return true;
        case GGML_OP_SUB: op = EWD_SUB; return true;
        case GGML_OP_MUL: op = EWD_MUL; return true;
        case GGML_OP_DIV: op = EWD_DIV; return true;
        case GGML_OP_SCALE:
            op = EWD_SCALE;
            memcpy(&p0, (const float *) t->op_params + 0, sizeof(float));
            memcpy(&p1, (const float *) t->op_params + 1, sizeof(float));
            return true;
        case GGML_OP_CLAMP:
            op = EWD_CLAMP;
            memcpy(&p0, (const float *) t->op_params + 0, sizeof(float));
            memcpy(&p1, (const float *) t->op_params + 1, sizeof(float));
            return true;
        case GGML_OP_SQR: op = EWD_SQR; return true;
        case GGML_OP_SQRT: op = EWD_SQRT; return true;
        case GGML_OP_CONT:
        case GGML_OP_CPY:
        case GGML_OP_REPEAT: op = EWD_COPY; return true;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(t)) {
                case GGML_UNARY_OP_SIGMOID: op = EWD_SIGMOID; return true;
                case GGML_UNARY_OP_SILU: op = EWD_SILU; return true;
                case GGML_UNARY_OP_SOFTPLUS: op = EWD_SOFTPLUS; return true;
                case GGML_UNARY_OP_ABS: op = EWD_ABS; return true;
                case GGML_UNARY_OP_SGN: op = EWD_SGN; return true;
                case GGML_UNARY_OP_NEG: op = EWD_NEG; return true;
                case GGML_UNARY_OP_EXP: op = EWD_EXP; return true;
                case GGML_UNARY_OP_TANH: op = EWD_TANH; return true;
                case GGML_UNARY_OP_RELU: op = EWD_RELU; return true;
                default: return false;
            }
        default: return false;
    }
}

static bool ewd_small3(const ggml_tensor * t) {
    return t->ne[3] == 1 && t->ne[0] < INT32_MAX && t->ne[1] < INT32_MAX && t->ne[2] < INT32_MAX &&
           t->nb[0] < INT32_MAX && t->nb[1] < INT32_MAX && t->nb[2] < INT32_MAX;
}

// a launch the interpreter can run
static bool ewd_node_ok(const ggml_tensor * t, int64_t max_el) {
    int32_t op; float p0, p1;
    if (!ewd_op_of(t, op, p0, p1) || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || !ewd_small3(t) ||
        ggml_nelements(t) > max_el || ggml_nelements(t) == 0) {
        return false;
    }
    const int nsrc = (op <= EWD_DIV) ? 2 : 1;
    for (int s = 0; s < nsrc; ++s) {
        const ggml_tensor * x = t->src[s];
        if (x == nullptr || x->type != GGML_TYPE_F32 || !ewd_small3(x)) {
            return false;
        }
    }
    if (t->op == GGML_OP_CONT || t->op == GGML_OP_CPY) {
        if (ggml_nelements(t->src[0]) != ggml_nelements(t)) {
            return false;
        }
    } else {
        // binary ops and REPEAT: each source dimension is 1 or divides the output's
        for (int s = 0; s < nsrc; ++s) {
            for (int d = 0; d < 3; ++d) {
                const int64_t a = t->src[s]->ne[d];
                if (a == 0 || t->ne[d] % a != 0) {
                    return false;
                }
            }
        }
    }
    return true;
}

static int32_t ewd_uses(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos)) {
        return -1;
    }
    return cgraph->use_counts[pos];
}

static bool ewd_is_view_op(const ggml_tensor * t) {
    return t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_TRANSPOSE || t->op == GGML_OP_PERMUTE;
}

struct ewd_builder {
    const ggml_tensor * run[2 * EWD_MAXI];
    int                 nrun = 0;
    ewd_prog            P;
    bool                fail = false;
    // small reference counter (tensor -> count)
    const ggml_tensor * rk[8 * EWD_MAXI];
    int                 rc[8 * EWD_MAXI];
    int                 nr = 0;

    bool in_run(const ggml_tensor * t) const {
        for (int k = 0; k < nrun; ++k) {
            if (run[k] == t) {
                return true;
            }
        }
        return false;
    }
    int & ref(const ggml_tensor * t) {
        for (int k = 0; k < nr; ++k) {
            if (rk[k] == t) {
                return rc[k];
            }
        }
        if (nr >= 8 * EWD_MAXI) {
            fail = true;
            static int dummy;
            dummy = 0;
            return dummy;
        }
        rk[nr] = t;
        rc[nr] = 0;
        return rc[nr++];
    }
    int refs_of(const ggml_tensor * t) const {
        for (int k = 0; k < nr; ++k) {
            if (rk[k] == t) {
                return rc[k];
            }
        }
        return 0;
    }

    // the run node an operand chain reaches through RESHAPE (or offset-0 contiguous VIEW) hops only, else nullptr;
    // sets bad when the chain reaches a run node through another kind of view
    const ggml_tensor * reg_of(const ggml_tensor * s, bool & bad) const {
        const ggml_tensor * t     = s;
        bool                plain = true;
        while (true) {
            if (in_run(t)) {
                if (!plain) {
                    bad = true;
                }
                return plain ? t : nullptr;
            }
            if (!ewd_is_view_op(t) || t->src[0] == nullptr) {
                return nullptr;
            }
            const bool ok_hop = t->op == GGML_OP_RESHAPE ||
                                (t->op == GGML_OP_VIEW && t->view_offs == 0 && ggml_is_contiguous(t) &&
                                 ggml_nelements(t) == ggml_nelements(t->src[0]));
            if (!ok_hop) {
                plain = false;
            }
            t = t->src[0];
        }
    }

    // post-order: returns the instruction index of node t
    int enc(const ggml_tensor * t) {
        if (fail) {
            return -1;
        }
        int32_t op; float p0, p1;
        ewd_op_of(t, op, p0, p1);
        const int nsrc = (op <= EWD_DIV) ? 2 : 1;
        ewd_opnd  O[2];
        memset(O, 0, sizeof(O));
        for (int s = 0; s < nsrc; ++s) {
            const ggml_tensor * x   = t->src[s];
            bool                bad = false;
            const ggml_tensor * r   = reg_of(x, bad);
            if (bad) {
                fail = true;
                return -1;
            }
            O[s].child = -1;
            O[s].lin   = ((t->op == GGML_OP_CONT || t->op == GGML_OP_CPY) && !ggml_are_same_shape(t, x)) ? 1 : 0;
            for (int d = 0; d < 3; ++d) {
                O[s].lne[d] = (int32_t) x->ne[d];
                O[s].nb[d]  = (int32_t) x->nb[d];
            }
            O[s].p = (const char *) x->data;
            if (r != nullptr) {
                if (ggml_nelements(r) != ggml_nelements(x)) {
                    fail = true;
                    return -1;
                }
                const int c = enc(r);
                if (fail) {
                    return -1;
                }
                O[s].child = (int16_t) c;
                O[s].p     = nullptr;
                O[s].rs    = (P.ins[c].ne[0] != O[s].lne[0] || P.ins[c].ne[1] != O[s].lne[1] ||
                              P.ins[c].ne[2] != O[s].lne[2]) ? 1 : 0;
            } else if (x->data == nullptr) {
                fail = true;
                return -1;
            }
        }
        if (P.ni >= EWD_MAXI) {
            fail = true;
            return -1;
        }
        const int ii = P.ni++;
        ewd_ins & I  = P.ins[ii];
        memset(&I, 0, sizeof(I));
        I.op = op; I.p0 = p0; I.p1 = p1; I.nsrc = nsrc;
        for (int d = 0; d < 3; ++d) {
            I.ne[d] = (int32_t) t->ne[d];
        }
        I.o[0] = O[0];
        I.o[1] = O[1];
        return ii;
    }
};

// the run nodes[ids[0..len)] as one program; false when a node's result is needed outside the run
static bool ewd_build(const ggml_cgraph * cgraph, const int * ids, int len, ewd_builder & B) {
    B.nrun = 0;
    B.nr   = 0;
    B.fail = false;
    B.P.ni = 0;
    for (int k = 0; k < len; ++k) {
        B.run[B.nrun++] = cgraph->nodes[ids[k]];
    }
    const ggml_tensor * last = cgraph->nodes[ids[len - 1]];
    // uses of every run node except the last must all come from the run (directly or via RESHAPE views)
    const ggml_tensor * views[8 * EWD_MAXI];
    int                 nv = 0;
    for (int k = 0; k < len; ++k) {
        const ggml_tensor * c = B.run[k];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            const ggml_tensor * x = c->src[s];
            if (x == nullptr) {
                continue;
            }
            B.ref(x)++;
            const ggml_tensor * t = x;
            while (ewd_is_view_op(t) && t->src[0] != nullptr && !B.in_run(t)) {
                bool seen = false;
                for (int v = 0; v < nv; ++v) {
                    seen = seen || views[v] == t;
                }
                if (seen || nv >= 8 * EWD_MAXI) {
                    break;
                }
                views[nv++] = t;
                B.ref(t->src[0])++;
                t = t->src[0];
            }
        }
    }
    if (B.fail) {
        return false;
    }
    for (int k = 0; k + 1 < len; ++k) {
        const ggml_tensor * r = B.run[k];
        const int           n = B.refs_of(r);
        if ((r->flags & GGML_TENSOR_FLAG_OUTPUT) || r->view_src != nullptr || n == 0 || ewd_uses(cgraph, r) != n) {
            return false;
        }
    }
    // a view that leads to a run node is only used by the run
    for (int v = 0; v < nv; ++v) {
        const ggml_tensor * t = views[v];
        while (ewd_is_view_op(t) && t->src[0] != nullptr && !B.in_run(t)) {
            t = t->src[0];
        }
        if (B.in_run(t) && t != last) {
            if ((views[v]->flags & GGML_TENSOR_FLAG_OUTPUT) || ewd_uses(cgraph, views[v]) != B.refs_of(views[v])) {
                return false;
            }
        }
    }
    // the last node must not be read by the run itself
    if (B.refs_of(last) != 0) {
        return false;
    }
    B.enc(last);
    if (B.fail || B.P.ni < 2) {
        return false;
    }
    // the output may sit on an outside operand only when that operand is read element for element at the output's
    // own index (in-place allocation); any other overlap is a race between work-items
    const char * o0 = (const char *) last->data;
    const char * o1 = o0 + ggml_nbytes(last);
    char         ident[EWD_MAXI] = {};
    ident[B.P.ni - 1] = 1;
    for (int t = B.P.ni - 1; t >= 0; --t) {
        const ewd_ins & I = B.P.ins[t];
        for (int s = 0; s < I.nsrc; ++s) {
            const ewd_opnd & O = I.o[s];
            if (O.child < 0) {
                continue;
            }
            const ewd_ins & C = B.P.ins[O.child];
            ident[O.child] = ident[t] && !O.lin && O.lne[0] == I.ne[0] && O.lne[1] == I.ne[1] && O.lne[2] == I.ne[2] &&
                             C.ne[0] == I.ne[0] && C.ne[1] == I.ne[1] && C.ne[2] == I.ne[2];  // tree: one parent
        }
    }
    for (int t = 0; t < B.P.ni; ++t) {
        const ewd_ins & I = B.P.ins[t];
        for (int s = 0; s < I.nsrc; ++s) {
            const ewd_opnd & O = I.o[s];
            if (O.child >= 0) {
                continue;
            }
            const char * a0 = O.p;
            const char * a1 = O.p + (int64_t) (O.lne[0] - 1) * O.nb[0] + (int64_t) (O.lne[1] - 1) * O.nb[1] +
                              (int64_t) (O.lne[2] - 1) * O.nb[2] + sizeof(float);
            if (a0 < o1 && o0 < a1) {
                const bool same = a0 == o0 && ident[t] && !O.lin && O.lne[0] == I.ne[0] && O.lne[1] == I.ne[1] &&
                                  O.lne[2] == I.ne[2] && O.nb[0] == (int64_t) last->nb[0] &&
                                  O.nb[1] == (int64_t) last->nb[1] && O.nb[2] == (int64_t) last->nb[2];
                if (!same) {
                    return false;
                }
            }
        }
    }
    return true;
}

static inline float ewd_apply(int32_t op, float x, float y, float p0, float p1) {
    switch (op) {
        case EWD_ADD: return x + y;
        case EWD_SUB: return x - y;
        case EWD_MUL: return x * y;
        case EWD_DIV: return x / y;
        case EWD_SCALE: return p0 * x + p1;
        case EWD_CLAMP: return x < p0 ? p0 : (x > p1 ? p1 : x);
        case EWD_SQR: return x * x;
        case EWD_SQRT: return sycl::sqrt(x);
        case EWD_COPY: return x;
        case EWD_SIGMOID: return 1.0f / (1.0f + sycl::exp(-x));
        case EWD_SILU: return x / (1.0f + sycl::exp(-x));
        case EWD_SOFTPLUS: return sycl::fmax(x, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(x)));
        case EWD_ABS: return sycl::fabs(x);
        case EWD_SGN: return x > 0.0f ? 1.0f : (x < 0.0f ? -1.0f : 0.0f);
        case EWD_NEG: return -x;
        case EWD_EXP: return sycl::exp(x);
        case EWD_TANH: return sycl::tanh(x);
        case EWD_RELU: return sycl::fmax(x, 0.0f);
        default: return 0.0f;
    }
}

// operand coordinates from the consumer's: broadcast per dimension, or through the linear index for CONT / CPY
static inline void ewd_map(const int32_t * c, const int32_t * ne, const ewd_opnd & O, int32_t * a) {
    if (O.lin) {
        int32_t l = c[0] + ne[0] * (c[1] + ne[1] * c[2]);
        a[0]      = l % O.lne[0];
        l /= O.lne[0];
        a[1] = l % O.lne[1];
        a[2] = l / O.lne[1];
        return;
    }
#pragma unroll
    for (int d = 0; d < 3; ++d) {
        a[d] = O.lne[d] == ne[d] ? c[d] : (O.lne[d] == 1 ? 0 : c[d] % O.lne[d]);
    }
}

static void ewd_launch(dpct::queue_ptr q, const ewd_prog * P, float * out, int64_t n, int32_t ne0, int32_t ne1) {
    constexpr int WG = 256;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + WG - 1) / WG) * WG), sycl::range<1>(WG)),
                    [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
                        const int64_t k = it.get_global_id(0);
                        if (k >= n) {
                            return;
                        }
                        int32_t   cc[EWD_MAXI][3];
                        float     val[EWD_MAXI];
                        const int ni = P->ni;
                        {
                            const int32_t kk = (int32_t) k;
                            const int32_t r  = kk / ne0;
                            cc[ni - 1][0]    = kk - r * ne0;
                            cc[ni - 1][1]    = r % ne1;
                            cc[ni - 1][2]    = r / ne1;
                        }
                        // top-down: each child's coordinates from its parent's (children precede their parent)
#pragma nounroll
                        for (int tt = ni - 1; tt > 0; --tt) {
                            const ewd_ins & I = P->ins[tt];
                            for (int s2 = 0; s2 < I.nsrc; ++s2) {
                                const ewd_opnd & O = I.o[s2];
                                const int        ch = O.child;
                                if (ch >= 0) {
                                    int32_t a[3];
                                    ewd_map(cc[tt], I.ne, O, a);
                                    if (O.rs) {
                                        const ewd_ins & C = P->ins[ch];
                                        int32_t         l = a[0] + O.lne[0] * (a[1] + O.lne[1] * a[2]);
                                        cc[ch][0]         = l % C.ne[0];
                                        l /= C.ne[0];
                                        cc[ch][1] = l % C.ne[1];
                                        cc[ch][2] = l / C.ne[1];
                                    } else {
                                        cc[ch][0] = a[0];
                                        cc[ch][1] = a[1];
                                        cc[ch][2] = a[2];
                                    }
                                }
                            }
                        }
                        // bottom-up values
#pragma nounroll
                        for (int tt = 0; tt < ni; ++tt) {
                            const ewd_ins & I     = P->ins[tt];
                            float           xv[2] = { 0.0f, 0.0f };
                            for (int s2 = 0; s2 < I.nsrc; ++s2) {
                                const ewd_opnd & O = I.o[s2];
                                if (O.child >= 0) {
                                    xv[s2] = val[O.child];
                                } else {
                                    int32_t a[3];
                                    ewd_map(cc[tt], I.ne, O, a);
                                    xv[s2] = *(const float *) (O.p + (int64_t) a[0] * O.nb[0] + (int64_t) a[1] * O.nb[1] +
                                                               (int64_t) a[2] * O.nb[2]);
                                }
                            }
                            val[tt] = ewd_apply(I.op, xv[0], xv[1], I.p0, I.p1);
                        }
                        out[k] = val[ni - 1];
                    });
}

// device copies of the programs, by content (the same runs repeat every token); host copies stay alive for the async copy
static const ewd_prog * ewd_device_prog(ggml_backend_sycl_context & ctx, const ewd_prog & P) {
    struct ent { std::string host; ewd_prog * dev; };
    static thread_local std::unordered_map<std::string, ent> progs[GGML_SYCL_MAX_DEVICES];
    static thread_local size_t                               n_total = 0;
    const size_t bytes = offsetof(ewd_prog, ins) + sizeof(ewd_ins) * (size_t) P.ni;
    std::string  key((const char *) &P.ni, sizeof(P.ni));
    key.append((const char *) P.ins, sizeof(ewd_ins) * (size_t) P.ni);
    auto & m  = progs[ctx.device];
    auto   it = m.find(key);
    if (it != m.end()) {
        return it->second.dev;
    }
    if (n_total >= 100000) {
        return nullptr;  // bounded: past this, runs stay unfused
    }
    dpct::queue_ptr q   = ctx.stream();
    ewd_prog *      dev = sycl::malloc_device<ewd_prog>(1, *q);
    if (dev == nullptr) {
        return nullptr;
    }
    ent & e = m[key];
    e.host.assign((const char *) &P, sizeof(ewd_prog));
    e.dev = dev;
    n_total++;
    q->memcpy(dev, e.host.data(), sizeof(ewd_prog));
    GGML_UNUSED(bytes);
    return dev;
}

// per-node outcome cache: a node that did not fuse is skipped next time with one lookup; a fused node retries its
// run length first. The key includes the node's position and data so a reused tensor address is not mistaken.
struct ewd_cache_ent {
    const void * data;
    const void * src0;
    int32_t      idx, n_nodes, len;
};

static int ggml_sycl_ew_dag_fused(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    static const int on = [] { const char * e = getenv("GGML_SYCL_EW_DAG"); return e ? atoi(e) : 0; }();
    if (!on) {
        return 0;
    }
    static const int64_t max_el = [] {
        const char * e = getenv("GGML_SYCL_EW_DAG_MAX");
        return (int64_t) (e ? atoll(e) : 163840);
    }();
    static int log_left = [] { const char * e = getenv("GGML_SYCL_EW_DAG_LOG"); return e ? atoi(e) : 0; }();
    static thread_local std::unordered_map<const ggml_tensor *, ewd_cache_ent> cache;
    const ggml_tensor * n0 = cgraph->nodes[i];
    int                 hint = -1;
    {
        const auto it = cache.find(n0);
        if (it != cache.end() && it->second.data == n0->data && it->second.src0 == n0->src[0] && it->second.idx == i &&
            it->second.n_nodes == cgraph->n_nodes) {
            if (it->second.len < 2) {
                return 0;
            }
            hint = it->second.len;
        }
    }
    if (cache.size() > 200000) {
        cache.clear();
    }
    ewd_cache_ent & ce = cache[n0];
    ce = { n0->data, n0->src[0], i, cgraph->n_nodes, 0 };
    if (!ewd_node_ok(n0, max_el)) {
        return 0;
    }
    int ids[2 * EWD_MAXI];
    int nids = 0;
    for (int j = i; j >= 0 && nids < 2 * EWD_MAXI; j = ggml_sycl_next_launch(cgraph, j)) {
        if (!ewd_node_ok(cgraph->nodes[j], max_el)) {
            break;
        }
        ids[nids++] = j;
    }
    if (nids < 2) {
        return 0;
    }
    static thread_local ewd_builder B;
    int found = 0;
    if (hint >= 2 && hint <= nids && ewd_build(cgraph, ids, hint, B)) {
        found = hint;
    }
    for (int len = nids; found == 0 && len >= 2; --len) {
        if (ewd_build(cgraph, ids, len, B)) {
            found = len;
        }
    }
    if (found == 0) {
        return 0;
    }
    ggml_tensor * last = cgraph->nodes[ids[found - 1]];
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    const ewd_prog * dp = ewd_device_prog(ctx, B.P);
    if (dp == nullptr) {
        return 0;
    }
    ce.len = found;
    ewd_launch(ctx.stream(), dp, (float *) last->data, ggml_nelements(last), (int32_t) last->ne[0], (int32_t) last->ne[1]);
    if (log_left > 0) {
        log_left--;
        std::string s;
        for (int k = 0; k < found; ++k) {
            s += ggml_op_desc(cgraph->nodes[ids[k]]);
            s += k + 1 < found ? "," : "";
        }
        fprintf(stderr, "[sycl] GGML_SYCL_EW_DAG: %d launches -> 1 (%d instr) %s [%s] [%lld,%lld,%lld]\n", found, B.P.ni,
                last->name, s.c_str(), (long long) last->ne[0], (long long) last->ne[1], (long long) last->ne[2]);
    }
    return ids[found - 1] - i;
}

// GGML_SYCL_LAUNCH_DUMP=N (debug, 18 Nov 2026): for the first N graphs of more than 40 nodes, print every launched node
// group (after fusion) in order: "[launch] dev graph idx op name [ne]"
static int                                 g_sycl_launch_dump_left = -1;
static std::mutex                          g_sycl_launch_dump_mx;
static thread_local std::vector<const ggml_tensor *> * g_sycl_launch_rec = nullptr;
static inline void sycl_launch_note(const ggml_tensor * n) {
    if (g_sycl_launch_rec) {
        g_sycl_launch_rec->push_back(n);
    }
}


// pattern G of GGML_SYCL_EW_FUSE2: at a SIGMOID z -> MUL(x, sig) whose result (through one RESHAPE) feeds the stream mean
static int ggml_sycl_gated_stream_mean(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * sig = cgraph->nodes[i];
    auto f32c = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[3] == 1; };
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || !f32c(sig) || !f32c(sig->src[0]) ||
        !ggml_are_same_shape(sig, sig->src[0]) || !ggml_node_has_n_uses(cgraph, i, 1) || ggml_nelements(sig) > 10240 * 16) {
        return 0;
    }
    const int j1 = ggml_sycl_next_launch(cgraph, i);
    if (j1 < 0) {
        return 0;
    }
    ggml_tensor * mul = cgraph->nodes[j1];
    if (mul->op != GGML_OP_MUL || !f32c(mul) || !ggml_are_same_shape(mul, sig) || (mul->src[0] != sig && mul->src[1] != sig) ||
        (mul->src[0] == sig && mul->src[1] == sig) || ewd_uses(cgraph, mul) != 1 || (mul->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    const bool          x_first = mul->src[1] == sig;
    const ggml_tensor * x       = x_first ? mul->src[0] : mul->src[1];
    if (!f32c(x) || !ggml_are_same_shape(x, mul)) {
        return 0;
    }
    const int j2 = ggml_sycl_next_launch(cgraph, j1);
    if (j2 < 0) {
        return 0;
    }
    ggml_tensor *       cont = cgraph->nodes[j2];
    const ggml_tensor * v0   = cont->src[0];
    if (cont->op != GGML_OP_CONT || cont->type != GGML_TYPE_F32 || v0 == nullptr || v0->op != GGML_OP_VIEW ||
        v0->view_src != mul || v0->nb[0] != sizeof(float) || v0->ne[2] != 1 || v0->ne[3] != 1 || !ggml_is_contiguous(cont) ||
        !ggml_are_same_shape(cont, v0) || !ggml_node_has_n_uses(cgraph, j2, 1)) {
        return 0;
    }
    const ggml_tensor * rs = v0->src[0];  // the RESHAPE of mul the views are taken from
    if (rs == nullptr || rs->op != GGML_OP_RESHAPE || rs->src[0] != mul) {
        return 0;
    }
    const int64_t E    = v0->ne[0];
    const int64_t T    = v0->ne[1];
    const size_t  S    = v0->nb[1];
    const size_t  off0 = (size_t) ((const char *) v0->data - (const char *) mul->data);
    if (S % sizeof(float) != 0 || off0 % sizeof(float) != 0) {
        return 0;
    }
    int                 nv    = 1;
    const ggml_tensor * acc   = cont;
    ggml_tensor *       scale = nullptr;
    int                 last  = j2;
    for (int j = j2 + 1; j < cgraph->n_nodes; ++j) {
        ggml_tensor * nj = cgraph->nodes[j];
        if (ggml_is_empty(nj) || nj->op == GGML_OP_RESHAPE || nj->op == GGML_OP_TRANSPOSE || nj->op == GGML_OP_VIEW ||
            nj->op == GGML_OP_PERMUTE || nj->op == GGML_OP_NONE || (nj->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (nj->op == GGML_OP_ADD && nj->src[0] == acc && nj->type == GGML_TYPE_F32 && ggml_is_contiguous(nj) &&
            ggml_are_same_shape(nj, cont)) {
            const ggml_tensor * vj = nj->src[1];
            if (nv >= 8 || vj == nullptr || vj->op != GGML_OP_VIEW || vj->view_src != mul || vj->src[0] != rs ||
                vj->nb[0] != sizeof(float) || vj->nb[1] != S || vj->ne[0] != E || vj->ne[1] != T ||
                (const char *) vj->data != (const char *) v0->data + (size_t) nv * E * sizeof(float) ||
                !ggml_node_has_n_uses(cgraph, j, 1)) {
                return 0;
            }
            acc = nj;
            nv++;
            continue;
        }
        if (nj->op == GGML_OP_SCALE && nj->src[0] == acc && nv >= 2 && nj->type == GGML_TYPE_F32 && ggml_is_contiguous(nj) &&
            ggml_are_same_shape(nj, cont)) {
            scale = nj;
            last  = j;
        }
        break;
    }
    // the reshape must feed only these views (one per stream)
    if (scale == nullptr || ewd_uses(cgraph, rs) != nv || (rs->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return 0;
    }
    {  // the output must not overlap x or z (strided reads by other work-items)
        const char *        o0 = (const char *) scale->data;
        const char *        o1 = o0 + ggml_nbytes(scale);
        const ggml_tensor * ins[2] = { x, sig->src[0] };
        for (const ggml_tensor * t : ins) {
            const char * t0 = (const char *) t->data;
            const char * t1 = t0 + ggml_nbytes(t);
            if (o0 < t1 && t0 < o1) {
                return 0;
            }
        }
    }
    float sc, bias;
    memcpy(&sc, (const float *) scale->op_params + 0, sizeof(float));
    memcpy(&bias, (const float *) scale->op_params + 1, sizeof(float));
    const float * xp  = (const float *) ((const char *) x->data + off0);
    const float * zp  = (const float *) ((const char *) sig->src[0]->data + off0);
    float *       dst = (float *) scale->data;
    const int64_t n   = E * T;
    const int64_t Sf  = (int64_t) (S / sizeof(float));
    const int     nvc = nv;
    const bool    xf  = x_first;
    constexpr int WG  = 256;
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    ctx.stream()->parallel_for(
        sycl::nd_range<1>(sycl::range<1>((size_t) ((n + WG - 1) / WG) * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
            const int64_t idx = it.get_global_id(0);
            if (idx >= n) {
                return;
            }
            const int64_t t = idx / E;
            const int64_t e = idx - t * E;
            float         a = 0.0f;
            for (int c = 0; c < nvc; ++c) {
                const int64_t o  = t * Sf + e + (int64_t) c * E;
                const float   g  = 1.0f / (1.0f + sycl::exp(-zp[o]));
                const float   pr = xf ? xp[o] * g : g * xp[o];
                a                = c == 0 ? pr : a + pr;
            }
            dst[idx] = sc * a + bias;
        });
    static bool announced = false;
    if (!announced) {
        announced = true;
        fprintf(stderr, "[sycl] GGML_SYCL_EW_FUSE2: SIGMOID-MUL-stream mean fused (first: %s, %d streams)\n", scale->name, nv);
    }
    return last - i;
}

// pattern E of GGML_SYCL_EW_FUSE2 as a pure graph check (also used to decide whether a REPEAT may be deferred)
struct ewf_e_match {
    int                 j4;
    ggml_tensor *       n0, *n2, *mul, *add;
    const ggml_tensor * c, *g, *x;
};
static thread_local std::unordered_set<const ggml_tensor *> g_ewf_deferred_repeat;

static bool ewf2_match_e(const ggml_cgraph * cgraph, int i, ewf_e_match & m) {
    constexpr int64_t ew_max = 10240 * 16;
    auto f32c = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[3] == 1; };
    ggml_tensor * n0 = cgraph->nodes[i];
    if (n0->op != GGML_OP_SCALE || !f32c(n0) || ggml_nelements(n0) > ew_max || !ggml_node_has_n_uses(cgraph, i, 1) ||
        !f32c(n0->src[0]) || !ggml_are_same_shape(n0, n0->src[0])) {
        return false;
    }
    const int j1 = ggml_sycl_next_launch(cgraph, i);
    if (j1 < 0) {
        return false;
    }
    ggml_tensor * n1 = cgraph->nodes[j1];
    if (!(n1->op == GGML_OP_UNARY && ggml_get_unary_op(n1) == GGML_UNARY_OP_SIGMOID && n1->src[0] == n0 && f32c(n1) &&
          ggml_are_same_shape(n0, n1) && ggml_node_has_n_uses(cgraph, j1, 1))) {
        return false;
    }
    const int j2 = ggml_sycl_next_launch(cgraph, j1);
    if (j2 < 0) {
        return false;
    }
    ggml_tensor * n2 = cgraph->nodes[j2];
    if (n2->op != GGML_OP_SCALE || n2->src[0] != n1 || !f32c(n2) || !ggml_are_same_shape(n2, n1) ||
        !ggml_node_has_n_uses(cgraph, j2, 1)) {
        return false;
    }
    const int j3 = ggml_sycl_next_launch(cgraph, j2);
    if (j3 < 0) {
        return false;
    }
    ggml_tensor *       mul = cgraph->nodes[j3];
    const ggml_tensor * rg  = mul->src[1];
    if (mul->op != GGML_OP_MUL || !f32c(mul) || ggml_nelements(mul) > ew_max || rg == nullptr || rg->op != GGML_OP_RESHAPE ||
        rg->src[0] != n2 || rg->ne[0] != 1 || rg->ne[1] != mul->ne[1] || rg->ne[2] != mul->ne[2] || rg->ne[3] != 1 ||
        ewd_uses(cgraph, rg) != 1 || (rg->flags & GGML_TENSOR_FLAG_OUTPUT) || !ggml_node_has_n_uses(cgraph, j3, 1) ||
        !f32c(mul->src[0]) || !ggml_are_same_shape(mul->src[0], mul)) {
        return false;
    }
    const int j4 = ggml_sycl_next_launch(cgraph, j3);
    if (j4 < 0) {
        return false;
    }
    ggml_tensor * add = cgraph->nodes[j4];
    if (add->op != GGML_OP_ADD || !f32c(add) || !ggml_are_same_shape(add, mul) || (add->src[0] != mul && add->src[1] != mul) ||
        (add->src[0] == mul && add->src[1] == mul)) {
        return false;
    }
    const ggml_tensor * c = add->src[0] == mul ? add->src[1] : add->src[0];
    if (!f32c(c) || !ggml_are_same_shape(c, add)) {
        return false;
    }
    const ggml_tensor * g = n0->src[0];
    auto overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        const char * a0 = (const char *) a->data;
        const char * b0 = (const char *) b->data;
        return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
    };
    if (overlap(add, g)) {
        return false;
    }
    m = { j4, n0, n2, mul, add, c, g, mul->src[0] };
    return true;
}

// pattern R: at a REPEAT, decide whether E will read its source instead (returns true: do not launch it)
static bool ewf2_defer_repeat(const ggml_cgraph * cgraph, int r) {
    static const int mode = [] { const char * e = getenv("GGML_SYCL_EW_FUSE2"); return e ? atoi(e) : 0; }();
    static const int dag  = [] { const char * e = getenv("GGML_SYCL_EW_DAG"); return e ? atoi(e) : 0; }();
    const ggml_tensor * rp = cgraph->nodes[r];
    const ggml_tensor * x  = rp->src[0];
    if (mode < 2 || dag != 0 || rp->op != GGML_OP_REPEAT || rp->type != GGML_TYPE_F32 || x == nullptr ||
        x->type != GGML_TYPE_F32 || x->ne[3] != 1 || rp->ne[3] != 1 || ewd_uses(cgraph, rp) != 1 ||
        (rp->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    for (int d = 0; d < 3; ++d) {
        if (x->ne[d] != 1 && x->ne[d] != rp->ne[d]) {
            return false;
        }
    }
    const char * x0 = (const char *) x->data;
    const char * x1 = x0 + ggml_nbytes(x);
    int          j  = r;
    for (int step = 0; step < 6; ++step) {
        j = ggml_sycl_next_launch(cgraph, j);
        if (j < 0) {
            return false;
        }
        const ggml_tensor * nj = cgraph->nodes[j];
        ewf_e_match         m;
        if (nj->op == GGML_OP_SCALE && ewf2_match_e(cgraph, j, m)) {
            if (m.x != rp) {
                return false;
            }
            const char * o0 = (const char *) m.add->data;
            if (o0 < x1 && x0 < o0 + ggml_nbytes(m.add)) {
                return false;
            }
            // every computing node between the REPEAT and E (fused groups write later nodes of their run)
            for (int k = r + 1; k < j; ++k) {
                const ggml_tensor * nk = cgraph->nodes[k];
                if (ggml_is_empty(nk) || nk->op == GGML_OP_RESHAPE || nk->op == GGML_OP_TRANSPOSE || nk->op == GGML_OP_VIEW ||
                    nk->op == GGML_OP_PERMUTE || nk->op == GGML_OP_NONE) {
                    continue;
                }
                const char * k0 = (const char *) nk->data;
                if (k0 == nullptr || (k0 < x1 && x0 < k0 + ggml_nbytes(nk))) {
                    return false;
                }
            }
            g_ewf_deferred_repeat.insert(rp);
            return true;
        }
        // a launch between the REPEAT and E must not write over the REPEAT's source
        const char * o0 = (const char *) nj->data;
        if (nj->data == nullptr || (o0 < x1 && x0 < o0 + ggml_nbytes(nj))) {
            return false;
        }
    }
    return false;
}

// GGML_SYCL_EW_FUSE2=1 (18 Nov 2026, fuse agent): D: SCALE-SILU, E: SCALE-SIGMOID-SCALE-MUL-ADD (the gate broadcast over
// dim 0 of the MUL), F: ADD-SOFTPLUS-MUL. Decode sizes only. Returns the nodes to skip.
static int ggml_sycl_ew_fused2(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i) {
    static const bool on = [] { const char * e = getenv("GGML_SYCL_EW_FUSE2"); return e && atoi(e) != 0; }();
    if (!on) {
        return 0;
    }
    constexpr int64_t ew_max = 10240 * 16;
    constexpr int     WG     = 256;
    ggml_tensor *     n0     = cgraph->nodes[i];
    if (n0->op == GGML_OP_UNARY) {
        return ggml_sycl_gated_stream_mean(ctx, cgraph, i);
    }
    auto f32c = [](const ggml_tensor * t) { return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[3] == 1; };
    if (!f32c(n0) || ggml_nelements(n0) > ew_max || !ggml_node_has_n_uses(cgraph, i, 1)) {
        return 0;
    }
    const int j1 = ggml_sycl_next_launch(cgraph, i);
    if (j1 < 0) {
        return 0;
    }
    ggml_tensor * n1 = cgraph->nodes[j1];
    SYCL_CHECK(ggml_sycl_set_device(ctx.device));
    dpct::queue_ptr q = ctx.stream();
    auto            sc = [](const ggml_tensor * t, float & s, float & b) {
        memcpy(&s, (const float *) t->op_params + 0, sizeof(float));
        memcpy(&b, (const float *) t->op_params + 1, sizeof(float));
    };
    static bool ann[3] = { false, false, false };
    auto        tell   = [&](int k, const char * what, const ggml_tensor * t) {
        if (!ann[k]) {
            ann[k] = true;
            fprintf(stderr, "[sycl] GGML_SYCL_EW_FUSE2: %s fused (first: %s)\n", what, t->name);
        }
    };

    if (n0->op == GGML_OP_SCALE && f32c(n0->src[0]) && ggml_are_same_shape(n0, n0->src[0])) {
        // D: SCALE -> SILU
        if (n1->op == GGML_OP_UNARY && ggml_get_unary_op(n1) == GGML_UNARY_OP_SILU && n1->src[0] == n0 && f32c(n1) &&
            ggml_are_same_shape(n0, n1)) {
            float s1, b1;
            sc(n0, s1, b1);
            const float * x   = (const float *) n0->src[0]->data;
            float *       out = (float *) n1->data;
            const int64_t n   = ggml_nelements(n1);
            q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + WG - 1) / WG) * WG), sycl::range<1>(WG)),
                            [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
                                const int64_t k = it.get_global_id(0);
                                if (k >= n) {
                                    return;
                                }
                                const float v = s1 * x[k] + b1;
                                out[k]        = v / (1.0f + sycl::exp(-v));
                            });
            tell(0, "SCALE-SILU", n1);
            return j1 - i;
        }
        // E: SCALE -> SIGMOID -> SCALE -> MUL(x, reshape(gate)) -> ADD(c, mul); x may be a deferred REPEAT (pattern R)
        ewf_e_match m;
        if (n1->op == GGML_OP_UNARY && ewf2_match_e(cgraph, i, m)) {
            const bool          xrep = m.x->op == GGML_OP_REPEAT && g_ewf_deferred_repeat.count(m.x) != 0;
            const ggml_tensor * xs   = xrep ? m.x->src[0] : m.x;
            sycl_ew_bcast       X;
            if (xrep) {
                g_ewf_deferred_repeat.erase(m.x);
                if (!ggml_sycl_ew_bcast_of(xs, m.mul, X)) {
                    GGML_ABORT("EW_FUSE2: deferred REPEAT source not broadcastable");
                }
            } else {
                X = { (const char *) xs->data, xs->ne[0], xs->ne[1], xs->ne[2], xs->nb[0], xs->nb[1], xs->nb[2] };
            }
            float s1, b1, s2, b2;
            sc(m.n0, s1, b1);
            sc(m.n2, s2, b2);
            const bool    c_first = m.add->src[0] == m.c;
            const float * gd      = (const float *) m.g->data;
            const float * cd      = (const float *) m.c->data;
            float *       out     = (float *) m.add->data;
            const int64_t ne0 = m.mul->ne[0], ne1 = m.mul->ne[1];
            const int64_t n   = ggml_nelements(m.add);
            q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + WG - 1) / WG) * WG), sycl::range<1>(WG)),
                            [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
                                const int64_t k = it.get_global_id(0);
                                if (k >= n) {
                                    return;
                                }
                                const int64_t i0 = k % ne0;
                                const int64_t r1 = k / ne0;  // gate element (i1, i2) = linear i1 + ne1 * i2
                                const int64_t i1 = r1 % ne1;
                                const int64_t i2 = r1 / ne1;
                                const float   xv = *(const float *) (X.data + (i0 % X.ne0) * X.nb0 + (i1 % X.ne1) * X.nb1 +
                                                                   (i2 % X.ne2) * X.nb2);
                                const float a  = s1 * gd[r1] + b1;
                                const float sg = 1.0f / (1.0f + sycl::exp(-a));
                                const float gv = s2 * sg + b2;
                                const float p  = xv * gv;
                                out[k]         = c_first ? cd[k] + p : p + cd[k];
                            });
            tell(1, xrep ? "SCALE-SIGMOID-SCALE-MUL-ADD + deferred REPEAT" : "SCALE-SIGMOID-SCALE-MUL-ADD", m.add);
            return m.j4 - i;
        }
        return 0;
    }
    // F: ADD(a, bias) -> SOFTPLUS -> MUL(., w)
    if (n0->op == GGML_OP_ADD && n1->op == GGML_OP_UNARY && ggml_get_unary_op(n1) == GGML_UNARY_OP_SOFTPLUS &&
        n1->src[0] == n0 && f32c(n1) && ggml_are_same_shape(n0, n1) && ggml_node_has_n_uses(cgraph, j1, 1)) {
        const int j2 = ggml_sycl_next_launch(cgraph, j1);
        if (j2 < 0) {
            return 0;
        }
        ggml_tensor * mul = cgraph->nodes[j2];
        if (mul->op != GGML_OP_MUL || !f32c(mul) || !ggml_are_same_shape(mul, n1) || (mul->src[0] != n1 && mul->src[1] != n1) ||
            (mul->src[0] == n1 && mul->src[1] == n1)) {
            return 0;
        }
        const ggml_tensor * a  = n0->src[0];
        const ggml_tensor * bi = n0->src[1];
        const ggml_tensor * w  = mul->src[0] == n1 ? mul->src[1] : mul->src[0];
        const bool          sp_first = mul->src[0] == n1;
        sycl_ew_bcast       A, BI, W;
        if (!ggml_sycl_ew_bcast_of(a, n0, A) || !ggml_sycl_ew_bcast_of(bi, n0, BI) || !ggml_sycl_ew_bcast_of(w, mul, W)) {
            return 0;
        }
        {  // the output must not overlap a broadcast input
            const char *        o0 = (const char *) mul->data;
            const char *        o1 = o0 + ggml_nbytes(mul);
            const ggml_tensor * ins[3] = { a, bi, w };
            for (const ggml_tensor * t : ins) {
                const char * t0 = (const char *) t->data;
                const char * t1 = t0 + ggml_nbytes(t);
                if (o0 < t1 && t0 < o1 && !(t0 == o0 && ggml_are_same_shape(t, mul) && ggml_is_contiguous(t))) {
                    return 0;
                }
            }
        }
        float *       out = (float *) mul->data;
        const int64_t ne0 = mul->ne[0], ne1 = mul->ne[1];
        const int64_t n   = ggml_nelements(mul);
        q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ((n + WG - 1) / WG) * WG), sycl::range<1>(WG)),
                        [=](sycl::nd_item<1> it) {
#pragma clang fp contract(off)
                            const int64_t k = it.get_global_id(0);
                            if (k >= n) {
                                return;
                            }
                            const int64_t i0 = k % ne0;
                            const int64_t i1 = (k / ne0) % ne1;
                            const int64_t i2 = k / (ne0 * ne1);
                            auto ld = [&](const sycl_ew_bcast & B) {
                                return *(const float *) (B.data + (i0 % B.ne0) * B.nb0 + (i1 % B.ne1) * B.nb1 + (i2 % B.ne2) * B.nb2);
                            };
                            const float x  = ld(A) + ld(BI);
                            const float sp = sycl::fmax(x, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(x)));
                            const float wv = ld(W);
                            out[k]         = sp_first ? sp * wv : wv * sp;
                        });
        tell(2, "ADD-SOFTPLUS-MUL", mul);
        return j2 - i;
    }
    return 0;
}

// GGML_SYCL_PROF=1: host time spent submitting each node group; =2: also wait for the queue after each group, so the
// time is submission + execution (serialized). Table to stderr every GGML_SYCL_PROF_SEC seconds (default 10). Debug only.
#include <chrono>
#include <map>
#include <string>
struct sycl_prof_ent { uint64_t n = 0; uint64_t ns = 0; };
static int g_sycl_prof = -1;
static std::map<std::string, sycl_prof_ent> g_sycl_prof_tab;
static uint64_t g_sycl_prof_graphs = 0, g_sycl_prof_graph_ns = 0, g_sycl_prof_sync_ns = 0, g_sycl_prof_sync_n = 0, g_sycl_prof_last = 0;
static std::mutex g_sycl_prof_mx;
static inline uint64_t sycl_prof_now() {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static inline int sycl_prof_mode() {
    if (g_sycl_prof < 0) { const char * e = getenv("GGML_SYCL_PROF"); g_sycl_prof = e ? atoi(e) : 0; }
    return g_sycl_prof;
}
static void sycl_prof_dump_locked(uint64_t now) {
    static const double every = getenv("GGML_SYCL_PROF_SEC") ? atof(getenv("GGML_SYCL_PROF_SEC")) : 10.0;
    if (g_sycl_prof_last == 0) { g_sycl_prof_last = now; return; }
    if ((now - g_sycl_prof_last) / 1e9 < every) return;
    std::vector<std::pair<uint64_t, std::string>> v;
    uint64_t tot = 0, cnt = 0;
    for (auto & kv : g_sycl_prof_tab) { v.push_back({ kv.second.ns, kv.first }); tot += kv.second.ns; cnt += kv.second.n; }
    std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.first > b.first; });
    fprintf(stderr, "[prof] ==== mode %d wall %.2f s: graphs %llu, in-graph %.1f ms, node groups %llu (%.1f ms), synchronize %llu calls %.1f ms\n",
            g_sycl_prof, (now - g_sycl_prof_last) / 1e9, (unsigned long long) g_sycl_prof_graphs, g_sycl_prof_graph_ns / 1e6,
            (unsigned long long) cnt, tot / 1e6, (unsigned long long) g_sycl_prof_sync_n, g_sycl_prof_sync_ns / 1e6);
    int k = 0;
    for (auto & e : v) {
        const auto & t = g_sycl_prof_tab[e.second];
        fprintf(stderr, "[prof] %8.2f ms %5.1f%% n=%-7llu %7.1f us  %s\n", t.ns / 1e6, tot ? 100.0 * t.ns / tot : 0.0,
                (unsigned long long) t.n, t.n ? t.ns / 1e3 / t.n : 0.0, e.second.c_str());
        if (++k >= 400) break;
    }
    g_sycl_prof_tab.clear();
    g_sycl_prof_graphs = g_sycl_prof_graph_ns = g_sycl_prof_sync_ns = g_sycl_prof_sync_n = 0;
    g_sycl_prof_last = now;
}
// GGML_SYCL_HANG_SEC=S: the node ring, the wait registry and the timer thread are defined above sycl_hang_wait_guard; with it
// set every node group is waited for here (like PROF=2) so the ring names the node that does not complete
struct sycl_prof_guard {
    ggml_backend_sycl_context * ctx; const ggml_tensor * node; int idx; uint64_t t0 = 0; bool armed = false;
    sycl_prof_guard(ggml_backend_sycl_context * c, const ggml_tensor * n, int i = -1) : ctx(c), node(n), idx(i) {}
    void arm() { sycl_launch_note(node); if (sycl_prof_mode() > 0 || sycl_hang_sec() > 0) { armed = true; t0 = sycl_prof_now(); if (sycl_hang_sec() > 0) { sycl_hang_note_node(ctx->device, node, idx); } } }
    ~sycl_prof_guard() {
        if (!armed) return;
        if (sycl_hang_sec() > 0) {
            {
                sycl_hang_wait_guard hw(ctx->device, "queue.wait after a node group (graph compute, profiling guard)");
                try { ctx->stream()->wait(); } catch (...) {}
            }
            if (sycl_prof_mode() == 0) return;
        }
        if (g_sycl_prof >= 2) { try { ctx->stream()->wait(); } catch (...) {} }
        const uint64_t dt = sycl_prof_now() - t0;
        char key[256];
        const ggml_tensor * a = node->src[0]; const ggml_tensor * b = node->src[1];
        snprintf(key, sizeof(key), "d%d %-16s %-6s [%lld,%lld,%lld] a=%s[%lld,%lld,%lld] b=%s[%lld,%lld]", ctx->device, ggml_op_desc(node),
                 ggml_type_name(node->type), (long long) node->ne[0], (long long) node->ne[1], (long long) node->ne[2],
                 a ? ggml_type_name(a->type) : "-", a ? (long long) a->ne[0] : 0, a ? (long long) a->ne[1] : 0, a ? (long long) a->ne[2] : 0,
                 b ? ggml_type_name(b->type) : "-", b ? (long long) b->ne[0] : 0, b ? (long long) b->ne[1] : 0);
        std::lock_guard<std::mutex> lk(g_sycl_prof_mx);
        auto & e = g_sycl_prof_tab[key]; e.n++; e.ns += dt;
    }
};

// arc/combine-fixed (GGML_SYCL_TP_P2P_ADDFUSE=1): the ring combine does not submit its add kernel; the card's next
// graph does. If that graph starts with a plain ADD of the combined tensor and another tensor (the residual add), one
// kernel forms the sum exactly as the ring's add kernel does (own partial clamped and rounded to f16, the other cards'
// f16 partials added in ascending card order, in f32), stores it, and writes sum + other to the ADD's output; the ADD
// node is then skipped. Otherwise the ring's add kernel is submitted unchanged before the graph's first node.
struct ggml_sycl_p2p_pending_t {
    bool                            valid = false;
    ggml_backend_sycl_context *     ctx   = nullptr;
    ze_command_list_handle_t        cl    = nullptr;
    ze_event_handle_t               w[64] = {};
    uint32_t                        nw    = 0;
    ze_event_handle_t               done  = nullptr;
    float *                         o     = nullptr;   // the card's partial = the combined tensor
    std::array<const uint8_t *, 16> op{};              // the other cards' f16 partials on this card, ascending card order
    int                             no    = 0;
    int64_t                         nelem = 0;
};
static ggml_sycl_p2p_pending_t g_sycl_p2p_pending[64];   // by device id; written by the all-reduce, taken by the device's next graph
static std::atomic<int>        g_sycl_p2p_pending_n{ 0 };
static std::atomic<uint64_t>   g_sycl_p2p_addfuse_fused{ 0 }, g_sycl_p2p_addfuse_plain{ 0 }, g_sycl_p2p_addfuse_inplace{ 0 };

static bool ggml_sycl_tp_p2p_addfuse() {
    static const bool v = [] { const char * e = getenv("GGML_SYCL_TP_P2P_ADDFUSE"); return e && atoi(e) != 0; }();
    return v;
}

// GGML_SYCL_TP_P2P_K2=1: with two other cards, add kernels without the loop over a pointer table: the two partials are
// named and added in the same order ((own + first) + second), with reassociation switched off in the kernel
static bool ggml_sycl_tp_p2p_k2() {
    static const bool v = [] { const char * e = getenv("GGML_SYCL_TP_P2P_K2"); return e && atoi(e) != 0; }();
    return v;
}

// h == nullptr: the ring's add kernel as it is; else also h = sum + r (h may be the partial's or r's own memory)
static void ggml_sycl_p2p_pending_run(ggml_sycl_p2p_pending_t & p, float * h, const float * r) {
    if (zeCommandListAppendWaitOnEvents(p.cl, p.nw, p.w) != ZE_RESULT_SUCCESS) {
        GGML_ABORT("[sycl-tp] p2p: wait failed");
    }
    queue_ptr     q     = p.ctx->stream();
    float *       o     = p.o;
    const auto    op    = p.op;
    const int     no    = p.no;
    const int64_t nelem = p.nelem;
    if (no == 2 && ggml_sycl_tp_p2p_k2()) {
        const sycl::half * a = (const sycl::half *) op[0];
        const sycl::half * b = (const sycl::half *) op[1];
        if (h == nullptr) {
            q->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
#pragma clang fp reassociate(off)
                float own = o[idx];
                own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
                float acc = (float) (sycl::half) own;
                acc       = acc + (float) a[idx];
                acc       = acc + (float) b[idx];
                o[idx]    = acc;
            });
            g_sycl_p2p_addfuse_plain.fetch_add(1, std::memory_order_relaxed);
        } else if (h == o) {
            q->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
#pragma clang fp reassociate(off)
                float own = o[idx];
                own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
                float acc = (float) (sycl::half) own;
                acc       = acc + (float) a[idx];
                acc       = acc + (float) b[idx];
                o[idx]    = acc + r[idx];
            });
            g_sycl_p2p_addfuse_fused.fetch_add(1, std::memory_order_relaxed);
            g_sycl_p2p_addfuse_inplace.fetch_add(1, std::memory_order_relaxed);
        } else {
            q->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
#pragma clang fp reassociate(off)
                float own = o[idx];
                own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
                float acc = (float) (sycl::half) own;
                acc       = acc + (float) a[idx];
                acc       = acc + (float) b[idx];
                const float rv = r[idx];
                o[idx] = acc;
                h[idx] = acc + rv;
            });
            g_sycl_p2p_addfuse_fused.fetch_add(1, std::memory_order_relaxed);
        }
    } else if (h == nullptr) {
        q->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
            float own = o[idx];
            own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
            float acc = (float) (sycl::half) own;
            for (int s2 = 0; s2 < no; ++s2) {
                acc += (float) ((const sycl::half *) op[s2])[idx];
            }
            o[idx] = acc;
        });
        g_sycl_p2p_addfuse_plain.fetch_add(1, std::memory_order_relaxed);
    } else if (h == o) {
        // the ADD writes in place of the combined tensor: nothing else reads the sum
        q->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
            float own = o[idx];
            own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
            float acc = (float) (sycl::half) own;
            for (int s2 = 0; s2 < no; ++s2) {
                acc += (float) ((const sycl::half *) op[s2])[idx];
            }
            o[idx] = acc + r[idx];
        });
        g_sycl_p2p_addfuse_fused.fetch_add(1, std::memory_order_relaxed);
        g_sycl_p2p_addfuse_inplace.fetch_add(1, std::memory_order_relaxed);
    } else {
        q->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
            float own = o[idx];
            own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
            float acc = (float) (sycl::half) own;
            for (int s2 = 0; s2 < no; ++s2) {
                acc += (float) ((const sycl::half *) op[s2])[idx];
            }
            const float rv = r[idx];
            o[idx] = acc;
            h[idx] = acc + rv;
        });
        g_sycl_p2p_addfuse_fused.fetch_add(1, std::memory_order_relaxed);
    }
    if (zeCommandListAppendSignalEvent(p.cl, p.done) != ZE_RESULT_SUCCESS) {
        GGML_ABORT("[sycl-tp] p2p: signal failed");
    }
    p.valid = false;
    g_sycl_p2p_pending_n.fetch_sub(1, std::memory_order_release);
    const uint64_t nf = g_sycl_p2p_addfuse_fused.load(std::memory_order_relaxed), np = g_sycl_p2p_addfuse_plain.load(std::memory_order_relaxed);
    if ((nf + np) % 15000 == 3000) {
        fprintf(stderr, "[sycl-tp] p2p addfuse: %llu ring adds fused with the next ADD (%llu of them written in place of the combined tensor), %llu submitted alone\n",
                (unsigned long long) nf, (unsigned long long) g_sycl_p2p_addfuse_inplace.load(std::memory_order_relaxed), (unsigned long long) np);
    }
}

// the first node a graph launches (nullptr: the graph launches nothing): a pending ring add of this device goes first.
// Returns true if the node (an ADD) was computed here.
static bool ggml_sycl_p2p_pending_first_node(ggml_backend_sycl_context & ctx, const ggml_tensor * node, bool may_fuse) {
    const int dev = ctx.device;
    if (dev < 0 || dev >= 64 || !g_sycl_p2p_pending[dev].valid) {
        return false;
    }
    ggml_sycl_p2p_pending_t & p = g_sycl_p2p_pending[dev];
    float *       h = nullptr;
    const float * r = nullptr;
    if (may_fuse && node != nullptr && p.ctx == &ctx && node->op == GGML_OP_ADD && node->type == GGML_TYPE_F32 &&
        node->src[0] != nullptr && node->src[1] != nullptr && node->src[0]->type == GGML_TYPE_F32 &&
        node->src[1]->type == GGML_TYPE_F32 && ggml_nelements(node) == p.nelem && ggml_are_same_shape(node, node->src[0]) &&
        ggml_are_same_shape(node, node->src[1]) && ggml_is_contiguous(node) && ggml_is_contiguous(node->src[0]) &&
        ggml_is_contiguous(node->src[1]) && node->data != nullptr &&
        ((node->src[0]->data == (void *) p.o) != (node->src[1]->data == (void *) p.o))) {
        r = (const float *) (node->src[0]->data == (void *) p.o ? node->src[1]->data : node->src[0]->data);
        h = (float *) node->data;
    }
    ggml_sycl_p2p_pending_run(p, h, r);
    return h != nullptr;
}

static void ggml_sycl_p2p_pending_flush_all() {
    for (int d = 0; d < 64; ++d) {
        if (g_sycl_p2p_pending[d].valid) {
            ggml_sycl_p2p_pending_run(g_sycl_p2p_pending[d], nullptr, nullptr);
        }
    }
}

static void ggml_backend_sycl_graph_compute_impl(ggml_backend_sycl_context * sycl_ctx, ggml_cgraph * cgraph) {
    // MERGE (unified/main): this head is the 27B line's (graph epoch, GGML_SYCL_OP_TIMING); the structs it uses are
    // defined above, before sycl_qsa_pool_match. The Flash Next line's head follows.
    if (g_ggml_sycl_graph_epoch_hold.load(std::memory_order_acquire) == 0) {
        g_ggml_sycl_graph_epoch.fetch_add(1, std::memory_order_relaxed);  // fattn.cpp: KV window cache
    }
    bool time_this_graph = false;
    if (ggml_sycl_op_timing_mode()) {
        for (int i = 0; i < cgraph->n_nodes; i++) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (n->op == GGML_OP_MUL_MAT && n->src[1] && n->src[1]->ne[1] > 0) {
                static const int64_t tmin = [] { const char * e = getenv("GGML_SYCL_OP_TIMING_MIN_COLS"); return e ? atoll(e) : 1; }();
                static const int64_t tmax = [] { const char * e = getenv("GGML_SYCL_OP_TIMING_MAX_COLS"); return e ? atoll(e) : 8; }();
                g_sycl_op_timing_decode = n->src[1]->ne[1] >= tmin && n->src[1]->ne[1] <= tmax ? 1 : 0;
                break;
            }
        }
        time_this_graph = g_sycl_op_timing_decode.load() == 1;
    }
    struct graph_end_t {
        bool on;
        int  dev;
        ~graph_end_t() {
            if (on && ggml_sycl_op_timing_mode() == 3 && g_sycl_op_marks.size(dev) > 4096) {
                g_sycl_op_marks.drain(dev);
            }
            if (on && dev == 0) {
                g_sycl_op_timing.graph_done_dev0();
            }
        }
    } graph_end{ time_this_graph, sycl_ctx->device };
    if (time_this_graph && ggml_sycl_op_timing_mode() == 3) {
        // time since this card's previous graph ended: the all-reduce between graphs, plus any idle time
        g_sycl_op_marks.mark(sycl_ctx->device, sycl_ctx->stream(),
                             "d" + std::to_string(sycl_ctx->device) + " (between graphs: all-reduce + idle)");
    }

    const uint64_t prof_g0 = sycl_prof_mode() > 0 ? sycl_prof_now() : 0;
    std::vector<const ggml_tensor *> launch_rec;
    {
        std::lock_guard<std::mutex> lk(g_sycl_launch_dump_mx);
        if (g_sycl_launch_dump_left < 0) {
            const char * e = getenv("GGML_SYCL_LAUNCH_DUMP");
            g_sycl_launch_dump_left = e ? atoi(e) : 0;
        }
        static int skip = [] { const char * e = getenv("GGML_SYCL_LAUNCH_DUMP_SKIP"); return e ? atoi(e) : 0; }();
        if (g_sycl_launch_dump_left > 0 && cgraph->n_nodes > 40 && skip > 0) {
            skip--;
        } else if (g_sycl_launch_dump_left > 0 && cgraph->n_nodes > 40) {
            g_sycl_launch_dump_left--;
            g_sycl_launch_rec = &launch_rec;
        }
    }

    std::unordered_set<const ggml_tensor *>                       qsa_skip;
    std::unordered_map<const ggml_tensor *, sycl_qsa_pool_match> qsa_pools;
    std::unordered_map<const ggml_tensor *, sycl_qsa_memo_match> qsa_memos;
    std::vector<std::pair<ggml_tensor *, void *>>                 qsa_restore;
    ggml_sycl_find_qsa_memos(cgraph, qsa_skip, qsa_memos);
    ggml_sycl_find_qsa_pools(cgraph, qsa_skip, qsa_pools);
    // GGML_SYCL_Q8_CACHE: one cache per graph call (see ggml_sycl_q8c_lookup)
    if (ggml_sycl_q8c_max_rows() > 0) {
        if (!sycl_ctx->q8c) {
            sycl_ctx->q8c = std::make_shared<ggml_sycl_q8c>();
        }
        sycl_ctx->q8c->reset();
        sycl_ctx->q8c->graph = cgraph;
        sycl_ctx->q8c->on    = qsa_memos.empty() && qsa_pools.empty();
    }
    struct q8c_end_t {
        ggml_backend_sycl_context * c;
        ~q8c_end_t() {
            if (c->q8c) {
                c->q8c->reset();
            }
        }
    } q8c_end{ sycl_ctx };
    // GGML_SYCL_DUMP_GRAPH=1 (debug): print the first decode-sized graph of more than 200 nodes once
    {
        static const bool dump = getenv("GGML_SYCL_DUMP_GRAPH") != nullptr;
        static int        done = 0;
        static int        last_n = -1;
        if (dump && done < 6 && cgraph->n_nodes > 40 && cgraph->n_nodes != last_n) {
            done++;
            last_n = cgraph->n_nodes;
            fprintf(stderr, "[graph] ---- graph with %d nodes (device %d)\n", cgraph->n_nodes, sycl_ctx->device);
            for (int i = 0; i < cgraph->n_nodes && i < 700; i++) {
                const ggml_tensor * n = cgraph->nodes[i];
                fprintf(stderr, "[graph] %3d %-14s %-28s [%lld,%lld,%lld] <- %s%s%s\n", i, ggml_op_desc(n), n->name,
                        (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2],
                        n->src[0] ? n->src[0]->name : "-", n->src[1] ? " , " : "", n->src[1] ? n->src[1]->name : "");
            }
        }
    }
    // GGML_SYCL_GDN_STATE_DIRECT=1: one-sequence GATED_DELTA_NETs that take the cache fusion read their state from the
    // cache row the GET_ROWS before them would copy; that GET_ROWS is skipped
    std::unordered_map<const ggml_tensor *, const ggml_tensor *> gdn_direct;  // GDN -> its GET_ROWS
    std::unordered_set<const ggml_tensor *>                      gdn_skip;
    {
        static const bool on = [] { const char * e = getenv("GGML_SYCL_GDN_STATE_DIRECT"); return e && atoi(e) != 0; }();
        static bool       told = false;
        for (int i = 0; on && i < cgraph->n_nodes; i++) {
            const ggml_tensor * g = cgraph->nodes[i];
            if (g->op != GGML_OP_GATED_DELTA_NET || g->src[2] == nullptr || g->src[2]->ne[3] != 1 || g->src[5] == nullptr) {
                continue;
            }
            ggml_sycl_gated_delta_net_fused_cache probe;
            if (ggml_sycl_try_gdn_cache_fusion(cgraph, i, probe) <= 0) {
                continue;
            }
            // src[5] -> RESHAPE / contiguous offset-0 VIEW hops (each used once) -> GET_ROWS (used once)
            const ggml_tensor * t  = g->src[5];
            bool                ok = true;
            while (ok && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
                ok = ewd_uses(cgraph, t) == 1 && !(t->flags & GGML_TENSOR_FLAG_OUTPUT) &&
                     (t->op == GGML_OP_RESHAPE || (t->view_offs == 0 && ggml_is_contiguous(t))) && t->src[0] != nullptr &&
                     ggml_nelements(t) == ggml_nelements(t->src[0]);
                t = t->src[0];
            }
            if (!ok || t->op != GGML_OP_GET_ROWS || ewd_uses(cgraph, t) != 1 || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                continue;
            }
            bool in_graph = false;  // the GET_ROWS must run in this graph (same card), before the GDN
            for (int j = i - 1; j >= 0 && j >= i - 1000 && !in_graph; --j) {
                in_graph = cgraph->nodes[j] == t;
            }
            if (!in_graph) {
                continue;
            }
            const ggml_tensor * rows = t->src[0];
            const ggml_tensor * ids  = t->src[1];
            if (t->type != GGML_TYPE_F32 || rows->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
                ggml_nelements(ids) != 1 || t->ne[1] != 1 || t->ne[2] != 1 || t->ne[3] != 1 ||
                rows->nb[0] != sizeof(float) || rows->ne[0] != t->ne[0] || rows->nb[1] % sizeof(float) != 0 ||
                ggml_nelements(t) != ggml_nelements(g->src[5]) || !ggml_is_contiguous(g->src[5])) {
                continue;
            }
            gdn_direct[g] = t;
            gdn_skip.insert(t);
            if (!told) {
                told = true;
                fprintf(stderr, "[sycl] GGML_SYCL_GDN_STATE_DIRECT: state read from the cache (first: %s <- %s)\n", g->name, t->name);
            }
        }
    }
    // cache writes mark their cells first: fusions below may step over a SET_ROWS, and the marks are only flags
    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_sycl_qsa_memo_note_node(*sycl_ctx, cgraph->nodes[i]);
    }

    // arc/combine-fixed: a ring add left to this graph by the all-reduce (GGML_SYCL_TP_P2P_ADDFUSE) goes before the first
    // node the graph launches; if the graph launches nothing, when it ends
    struct p2p_pending_guard_t {
        ggml_backend_sycl_context * c;
        bool                        checked = false;
        ~p2p_pending_guard_t() {
            if (!checked && g_sycl_p2p_pending_n.load(std::memory_order_acquire) > 0) {
                ggml_sycl_p2p_pending_first_node(*c, nullptr, false);
            }
        }
    } p2p_pending_guard{ sycl_ctx };
    ggml_sycl_conv_window_match conv_window;  // upstream conv-window fusion, see below

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        if (sycl_ctx->q8c) {
            sycl_ctx->q8c->node = i;  // GGML_SYCL_Q8_CACHE: the node the loop is at
        }
        if (!p2p_pending_guard.checked && !ggml_sycl_is_view_or_noop(node) && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0) {
            p2p_pending_guard.checked = true;
            if (g_sycl_p2p_pending_n.load(std::memory_order_acquire) > 0) {
                // only an ADD that the code below would run as a plain ADD
                const bool plain_add =
                    node->op == GGML_OP_ADD && qsa_memos.find(node) == qsa_memos.end() && qsa_skip.count(node) == 0 &&
                    qsa_pools.find(node) == qsa_pools.end() && gdn_skip.count(node) == 0 && getenv("GGML_SYCL_EW_FUSE") == nullptr &&
                    getenv("GGML_SYCL_EW_FUSE2") == nullptr && getenv("GGML_SYCL_EW_DAG") == nullptr &&
                    !ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_ADD }, {}) &&
                    !(i + 2 < cgraph->n_nodes && cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
                      ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL }, { ggml_get_unary_op(cgraph->nodes[i + 1]) }));
                if (ggml_sycl_p2p_pending_first_node(*sycl_ctx, node, plain_add)) {
                    continue;
                }
            }
        }
        sycl_prof_guard prof(sycl_ctx, node, i);
        if (!qsa_memos.empty()) {
            const auto it = qsa_memos.find(node);
            if (it != qsa_memos.end()) {
                prof.arm();
                ggml_sycl_qsa_memo_run(*sycl_ctx, it->second, qsa_restore);
                continue;
            }
        }
        if (!qsa_skip.empty()) {
            if (qsa_skip.count(node)) {
                continue;
            }
            const auto it = qsa_pools.find(node);
            if (it != qsa_pools.end()) {
                prof.arm();
                ggml_sycl_op_qsa_pool(*sycl_ctx, node, it->second);
                continue;
            }
        }
        if (ggml_sycl_is_view_or_noop(node)) {
            continue;
        }
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            continue;
        }
        if (!gdn_skip.empty() && gdn_skip.count(node)) {
            continue;
        }

        // upstream (aee03fbe8, GGML_SYCL_FUSE_CONV_WINDOW, upstream default on, off here): run the window and cache updates at the convolution.
        if (conv_window.concat == nullptr && node->op == GGML_OP_CONCAT &&
            ggml_sycl_match_conv_window(cgraph, i, conv_window)) {
            continue;
        }
        if (conv_window.concat != nullptr) {
            if (std::find(conv_window.cont, conv_window.cont + conv_window.n_slots, node) != conv_window.cont + conv_window.n_slots ||
                std::find(conv_window.cpy, conv_window.cpy + conv_window.n_slots, node) != conv_window.cpy + conv_window.n_slots) {
                continue;
            }
            if (node == conv_window.conv) {
                prof.arm();
                ggml_sycl_ssm_conv_window(*sycl_ctx, conv_window);
                i           = conv_window.last_idx;
                conv_window = {};
                continue;
            }
        }
        sycl_op_timer op_timer(sycl_ctx->stream(), time_this_graph, sycl_ctx->device, node);  // 27B line (OP_TIMING)

        prof.arm();
        const int nodes_to_skip = ggml_sycl_fuse(*sycl_ctx, cgraph, i);
        if (nodes_to_skip != 0) {
            i += nodes_to_skip;
            continue;
        }
        {
            const int dag_skip = ggml_sycl_ew_dag_fused(*sycl_ctx, cgraph, i);
            if (dag_skip > 0) {
                i += dag_skip;
                continue;
            }
        }
#ifndef NDEBUG
        assert(node->buffer->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device));
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (node->src[j] != nullptr) {
                assert(node->src[j]->buffer->buft == ggml_backend_sycl_buffer_type(sycl_ctx->device));
            }
        }
#endif
        // gated_delta_net -> cpy: scatter recurrent-state snapshots into the cache
        if (node->op == GGML_OP_GATED_DELTA_NET) {
            ggml_sycl_gated_delta_net_fused_cache fused_state_cpy;
            const int gdn_nodes_to_skip = ggml_sycl_try_gdn_cache_fusion(cgraph, i, fused_state_cpy);
            if (gdn_nodes_to_skip > 0 && !gdn_direct.empty()) {
                const auto it = gdn_direct.find(node);
                if (it != gdn_direct.end()) {
                    const ggml_tensor * gr = it->second;
                    fused_state_cpy.state_base       = (const float *) gr->src[0]->data;
                    fused_state_cpy.state_ids        = (const int32_t *) gr->src[1]->data;
                    fused_state_cpy.state_row_stride = (int64_t) (gr->src[0]->nb[1] / sizeof(float));
                }
            }
            if (gdn_nodes_to_skip > 0) {
                ggml_sycl_op_gated_delta_net_fused_cache(*sycl_ctx, node, fused_state_cpy);
                i += gdn_nodes_to_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_CONT) {
            const int mean_skip = ggml_sycl_stream_mean_fused(*sycl_ctx, cgraph, i);
            if (mean_skip > 0) {
                i += mean_skip;
                continue;
            }
            // GGML_SYCL_CONT_CPY=1: CONT(view) -> CPY(cont, dst view) as one copy from the view into the destination
            static const bool cc_on = [] { const char * e = getenv("GGML_SYCL_CONT_CPY"); return e && atoi(e) != 0; }();
            const int     j  = cc_on ? ggml_sycl_next_launch(cgraph, i) : -1;
            ggml_tensor * n1 = j >= 0 ? cgraph->nodes[j] : nullptr;
            if (n1 && n1->op == GGML_OP_CPY && n1->src[0] == node && n1->src[1] != nullptr &&
                ggml_node_has_n_uses(cgraph, i, 1) && node->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                n1->src[1]->type == GGML_TYPE_F32 && ggml_nelements(node->src[0]) == ggml_nelements(n1->src[1])) {
                const char * s0 = (const char *) node->src[0]->data;
                const char * s1 = s0 + ggml_nbytes(node->src[0]);
                const char * d0 = (const char *) n1->src[1]->data;
                const char * d1 = d0 + ggml_nbytes(n1->src[1]);
                if (!(s0 < d1 && d0 < s1)) {
                    static bool told = false;
                    if (!told) {
                        told = true;
                        fprintf(stderr, "[sycl] GGML_SYCL_CONT_CPY: fused (first: %s)\n", n1->name);
                    }
                    ggml_sycl_cpy(*sycl_ctx, node->src[0], n1->src[1]);
                    i = j;
                    continue;
                }
            }
        }
        if (node->op == GGML_OP_MUL) {
            const int moe_skip = ggml_sycl_moe_weighted_sum_fused(*sycl_ctx, cgraph, i);
            if (moe_skip > 0) {
                i += moe_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_REPEAT && ewf2_defer_repeat(cgraph, i)) {
            continue;
        }
        if (node->op == GGML_OP_SCALE || node->op == GGML_OP_MUL || node->op == GGML_OP_ADD ||
            (node->op == GGML_OP_UNARY && ggml_get_unary_op(node) == GGML_UNARY_OP_SIGMOID)) {
            const int ew2_skip = ggml_sycl_ew_fused2(*sycl_ctx, cgraph, i);
            if (ew2_skip > 0) {
                i += ew2_skip;
                continue;
            }
            const int ew_skip = ggml_sycl_ew_fused(*sycl_ctx, cgraph, i);
            if (ew_skip > 0) {
                i += ew_skip;
                continue;
            }
        }
        if (node->op == GGML_OP_RMS_NORM) {
            static const bool rs_on = [] { const char * e = getenv("GGML_SYCL_RMS_SCALE"); return e && atoi(e) != 0; }();
            const int     j  = rs_on ? ggml_sycl_next_launch(cgraph, i) : -1;
            ggml_tensor * n1 = j >= 0 ? cgraph->nodes[j] : nullptr;
            if (n1 && n1->op == GGML_OP_SCALE && n1->src[0] == node && ggml_node_has_n_uses(cgraph, i, 1) &&
                node->type == GGML_TYPE_F32 && n1->type == GGML_TYPE_F32 && node->src[0]->type == GGML_TYPE_F32 &&
                ggml_are_same_shape(node, n1) && ggml_is_contiguous(n1) && node->ne[0] < 1024 &&
                node->src[0]->nb[0] == sizeof(float)) {
                ggml_sycl_op_rms_norm_scale(*sycl_ctx, node, n1);
                i = j;
                continue;
            }
        }
        if (node->op == GGML_OP_SSM_CONV) {
            static const bool sc_on = [] { const char * e = getenv("GGML_SYCL_SSM_CONV_SILU"); return e && atoi(e) != 0; }();
            const int     j  = sc_on ? ggml_sycl_next_launch(cgraph, i) : -1;
            ggml_tensor * n1 = j >= 0 ? cgraph->nodes[j] : nullptr;
            if (n1 && n1->op == GGML_OP_UNARY && ggml_get_unary_op(n1) == GGML_UNARY_OP_SILU && n1->src[0] == node &&
                ggml_node_has_n_uses(cgraph, i, 1) && ggml_are_same_shape(node, n1) && ggml_is_contiguous(n1) &&
                ggml_is_contiguous(node) && n1->type == GGML_TYPE_F32) {
                ggml_sycl_ssm_conv_silu(*sycl_ctx, node, n1);
                i = j;
                continue;
            }
        }
        // upstream #31753, GGML_SYCL_FUSE_ADD_RMS_MUL=1 only: its float4 sum order differs from ADD + our RMS_NORM->MUL
        if (g_ggml_sycl_fuse_add_rms_mul && node->op == GGML_OP_ADD &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, {}) &&
            ggml_sycl_op_add_rms_norm_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2])) {
            i += 2;
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD }, {})) {
            ggml_sycl_op_rms_norm_fused_add(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
            ggml_sycl_op_rms_norm_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        // qwen35 GDN l2 norms are emitted as rms_norm + scalar scale (models.h
        // build_gdn_l2_norm), which the rms_norm+mul fusion above cannot match
        if (node->op == GGML_OP_RMS_NORM &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
            ggml_sycl_op_rms_norm_scale_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        if (node->op == GGML_OP_ADD &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_ADD }, {})) {
            ggml_sycl_op_add_add_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        if (node->op == GGML_OP_UNARY &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { ggml_get_unary_op(node) })) {
            ggml_sycl_op_unary_mul_fused(*sycl_ctx, node, cgraph->nodes[i + 1]);
            i++;
            continue;
        }
        // ADD(bias) + UNARY + MUL(scale) with both broadcast over dim 0, the form the branch
        // above cannot take; ggml_get_unary_op() asserts, so check the op first.
        if (node->op == GGML_OP_ADD && i + 2 < cgraph->n_nodes &&
            cgraph->nodes[i + 1]->op == GGML_OP_UNARY &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL },
                               { ggml_get_unary_op(cgraph->nodes[i + 1]) })) {
            ggml_sycl_op_add_unary_mul_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }

        // Batch consecutive independent same-shape F32 L2_NORM siblings (the GDN q/k
        // norms) into one launch; sources are strided views of the fused qkv buffer, so
        // the scan skips the interleaved view nodes instead of breaking on them.
        if (node->op == GGML_OP_L2_NORM) {
            const int l2_batch_skip = ggml_sycl_l2_norm_batch_fused(*sycl_ctx, cgraph, i);
            if (l2_batch_skip > 0) {
                i += l2_batch_skip;
                continue;
            }
        }

        if (node->op == GGML_OP_SSM_CONV &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_ADD, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
            ggml_sycl_ssm_conv_fused(*sycl_ctx, node, cgraph->nodes[i + 1], cgraph->nodes[i + 2]);
            i += 2;
            continue;
        }

        if (node->op == GGML_OP_SSM_CONV &&
            ggml_sycl_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
            ggml_sycl_ssm_conv_fused(*sycl_ctx, node, nullptr, cgraph->nodes[i + 1]);
            i++;
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ggml_sycl_mul_mat_glu_fused(*sycl_ctx, cgraph, i)) {
            i += 2;
            continue;
        }

        if (!g_ewf_deferred_repeat.empty()) {
            for (int sidx = 0; sidx < GGML_MAX_SRC; ++sidx) {
                const ggml_tensor * sr = node->src[sidx];
                if (sr != nullptr && g_ewf_deferred_repeat.count(sr)) {
                    g_ewf_deferred_repeat.erase(sr);
                    ggml_sycl_compute_forward(*sycl_ctx, const_cast<ggml_tensor *>(sr));
                }
            }
        }
        bool ok = ggml_sycl_compute_forward(*sycl_ctx, node);
        if (!ok) {
            GGML_LOG_ERROR("%s: error: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
        }
        GGML_ASSERT(ok);
    }
    if (g_sycl_launch_rec) {
        g_sycl_launch_rec = nullptr;
        std::lock_guard<std::mutex> lk(g_sycl_launch_dump_mx);
        fprintf(stderr, "[launch] ---- device %d: %d nodes, %zu launches\n", sycl_ctx->device, cgraph->n_nodes, launch_rec.size());
        for (size_t k = 0; k < launch_rec.size(); ++k) {
            const ggml_tensor * n = launch_rec[k];
            fprintf(stderr, "[launch] %d %4zu %-14s %-30s [%lld,%lld,%lld] %s\n", sycl_ctx->device, k, ggml_op_desc(n), n->name,
                    (long long) n->ne[0], (long long) n->ne[1], (long long) n->ne[2], n->src[0] ? n->src[0]->name : "-");
        }
    }
    // views pointed at a memo for this graph get their own buffers back
    for (auto & rv : qsa_restore) {
        rv.first->data = rv.second;
    }
    if (prof_g0) {
        const uint64_t now = sycl_prof_now();
        std::lock_guard<std::mutex> lk(g_sycl_prof_mx);
        g_sycl_prof_graphs++; g_sycl_prof_graph_ns += now - prof_g0;
        sycl_prof_dump_locked(now);
    }
}

#ifdef GGML_SYCL_GRAPH
static const void * ggml_sycl_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_sycl_graph_update_required(ggml_sycl_graph * graph, ggml_cgraph * cgraph) {
    bool res = false;

    if (cgraph->uid != 0 && cgraph->uid == graph->uid) {
        GGML_SYCL_DEBUG("[SYCL-GRAPH] graph id %" PRIu64 " reused\n", cgraph->uid);
        GGML_ASSERT((int) graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    if ((int) graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_sycl_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        if (res || memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

// Reports if ggml_sycl_mul_mat() gives this node to oneDNN. oneDNN chains the submission on events
// made before recording started, which SYCL graphs do not allow.
static bool mul_mat_uses_onednn(int device, ggml_tensor * dst) {
#if GGML_SYCL_DNNL
    if (!g_ggml_sycl_enable_dnn) {
        return false;
    }

    ggml_tensor * src0 = dst->src[0];
    ggml_tensor * src1 = dst->src[1];

    // the branch order below follows the dispatch in ggml_sycl_mul_mat(); the F16 branches end in
    // a vector kernel or the batched oneMKL path, neither of which uses oneDNN
    if (!ggml_backend_buffer_is_sycl_split(src0->buffer) && src0->type == GGML_TYPE_F16) {
        if (ggml_is_permuted(src0) && ggml_is_permuted(src1) && src1->ne[1] == 1) {
            return false;
        }
        if (!ggml_is_contiguous(src0) && !ggml_is_transposed(src1) && src1->ne[1] == 1 && src1->ne[3] == 1) {
            return false;
        }
        if (!ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2] * src1->ne[3] > 1) {
            return false;
        }
    }

    // ggml_sycl_op_mul_mat_sycl() is the last resort of the dispatch and the only user of oneDNN.
    // The reorder decision that ggml_sycl_mul_mat() makes between DMMV and MMVQ is left out here:
    // neither uses a library.
    if (can_use_dequantize_mul_mat_vec(src0, src1, dst) || can_use_mul_mat_vec_q(device, src0, src1, dst) ||
        can_use_mul_mat_q(src0, src1, dst)) {
        return false;
    }

    // the branch order below follows ggml_sycl_op_mul_mat_sycl(); graphs are single device only, so
    // row_diff == src0->ne[1] and src1_ncols == src1->ne[1] there
#if defined(GGML_SYCL_HAS_BF16)
    if (src0->type == GGML_TYPE_BF16 && ggml_is_contiguous(src0)) {
        return true;
    }
#endif
#ifdef GGML_SYCL_F16
    if ((src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) && ggml_is_contiguous(src0) &&
        ggml_prec_get_acc(dst) == GGML_PREC_UNDEFINED) {
        return true;
    }
#endif
    // the F32 branch only uses oneDNN for large GEMMs and calls oneMKL directly otherwise
    const int64_t gemm_flops = src0->ne[1] * src1->ne[1] * src0->ne[0];
    return gemm_flops >= SYCL_F32_DNNL_MIN_GEMM_FLOPS;
#else
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#endif
}

// returns true when ggml_sycl_mul_mat_id takes the fallback path that requires stream synchronization:
// neither the fused MMVQ path nor the device-scheduled grouped GEMM (GGML_SYCL_MMID_SCHED) handles dst
static bool ggml_sycl_mul_mat_id_needs_sync(ggml_backend_sycl_context * ctx, const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    if (!src0 || !src1 || !ids || ggml_backend_buffer_is_sycl_split(src0->buffer)) {
        return true;
    }
    const bool reordered = src0->extra && ((const ggml_tensor_extra_gpu *) src0->extra)->optimized_feature.reorder;
    if (ggml_sycl_mul_mat_id_mmvq_eligible(src0, src1, ids, dst)) {
        return reordered ? !ggml_sycl_mul_mat_vec_q_id_reorder_supports_type(src0->type) :
                           !ggml_sycl_mul_mat_vec_q_id_supports_type(src0->type);
    }
    return !ggml_sycl_mul_mat_id_device_sched_eligible(dst) ||
           !ggml_sycl_grouped_dequant_gemm_device_supported(src0->type, reordered, ggml_sycl_src1_prec(dst),
               src0->ne[2], ids->ne[0], ids->ne[1], src0->ne[1], src0->ne[0], ctx->stream());
}

// mirrors the paths in ggml_sycl_mul_mat_id() that call opt_for_reorder_id()
static bool mul_mat_id_reorders_src0(const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    if (ggml_sycl_mul_mat_id_should_use_mmvq(dst) || src0->type == GGML_TYPE_MXFP4) {
        return true;
    }
    return ggml_sycl_mul_mat_id_device_sched_eligible(dst) &&
           g_ggml_sycl_dynamic_precision != GGML_SYCL_DYNAMIC_PRECISION_F32 &&
           ggml_sycl_xmx_gather_type_enabled(src0->type);
}

// true when the node and its SYCL sources live in this device's buffers (no split or other-device buffers)
static bool graph_node_is_in_local_device(ggml_backend_buffer_type_t device_buft, const ggml_tensor * node) {
    if (!node->buffer || node->buffer->buft != device_buft) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        const ggml_tensor * src = node->src[j];
        if (!src || !src->buffer) {
            continue;
        }
        if (ggml_backend_buffer_is_sycl_split(src->buffer) ||
            (ggml_backend_buffer_is_sycl(src->buffer) && src->buffer->buft != device_buft)) {
            return false;
        }
    }
    return true;
}

static bool check_graph_compatibility(ggml_backend_sycl_context * ctx, ggml_cgraph * cgraph) {
    if (ggml_sycl_info().active_device_count > 1) {
        // A sycl_ex::command_graph object can only be created for a single device
        GGML_LOG_DEBUG("%s: disabling SYCL graphs due to multiple devices\n", __func__);
        return false;
    }

    const ggml_backend_buffer_type_t device_buft = ggml_backend_sycl_buffer_type(ctx->device);

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];

        // skip the nodes that ggml_backend_sycl_graph_compute_impl() does not run
        if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0 || ggml_sycl_is_view_or_noop(node)) {
            continue;
        }

        const ggml_op node_op = node->op;

        if (!graph_node_is_in_local_device(device_buft, node)) {
            GGML_LOG_DEBUG("%s: disabling SYCL graphs due to node %s not being device local\n", __func__,
                           ggml_op_name(node_op));
            return false;
        }

        // Reorder expert weights before recording, so the reorder state that
        // ggml_sycl_mul_mat_id_needs_sync() sees is the one the recorded graph runs with.
        if (node_op == GGML_OP_MUL_MAT_ID && mul_mat_id_reorders_src0(node)) {
            opt_for_reorder_id(ctx, node->src[0]);
        }

        switch (node_op) {
            default:
                break;
            case GGML_OP_MUL_MAT_ID:
                // The ggml_sycl_mul_mat_id() fallback path does a blocking host wait on the sycl
                // queue after submitting a memcpy operation, but wait() can't be called on a queue
                // that is recording to a graph.
                if (ggml_sycl_mul_mat_id_needs_sync(ctx, node)) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to host wait in %s\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
                break;
            case GGML_OP_FLASH_ATTN_EXT:
#ifndef GGML_SYCL_GRAPH_DNNL_SUPPORTED
                if (ggml_sycl_flash_attn_ext_uses_onednn(ctx->device, node)) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to %s using oneDNN\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
#endif
                break;
            case GGML_OP_MUL_MAT:
                // We cannot use graphs with ggml_sycl_mul_mat() when SYCL async memory allocation extensions are not available,
                // as SYCL malloc / free and host wait calls are not supported when recording to a graph which are all present
                // in reordering.
                if (!g_ggml_sycl_use_async_mem_op) {
                    GGML_LOG_DEBUG(
                        "%s: disabling SYCL graphs due to unsupported node type when using a compiler without the "
                        "oneAPI async memory allocation extension "
                        "%s\n",
                        __func__, ggml_op_name(node_op));
                    return false;
                }
#ifndef GGML_SYCL_GRAPH_DNNL_SUPPORTED
                if (mul_mat_uses_onednn(ctx->device, node)) {
                    GGML_LOG_DEBUG("%s: disabling SYCL graphs due to %s using oneDNN\n", __func__,
                                   ggml_op_name(node_op));
                    return false;
                }
#endif
                break;
            case GGML_OP_OUT_PROD:
            case GGML_OP_CONV_3D:
            case GGML_OP_SOLVE_TRI:
                // these call oneMKL and wait on the host
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to unsupported node type %s\n", __func__,
                               ggml_op_name(node_op));
                return false;
        }
    }
    return true;
}
#endif

#ifdef GGML_SYCL_GRAPH
// GGML_SYCL_GRAPH_CACHE=1: see ggml_sycl_graph_cache_compute
static bool ggml_sycl_graph_cache_enabled() {
    static const bool on = [] { const char * e = getenv("GGML_SYCL_GRAPH_CACHE"); return e && atoi(e) != 0; }();
    return on;
}
static uint64_t ggml_sycl_graph_signature(const ggml_cgraph * cgraph) {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&h](const void * p, size_t n) {
        const unsigned char * b = (const unsigned char *) p;
        for (size_t i = 0; i < n; ++i) {
            h = (h ^ b[i]) * 1099511628211ull;
        }
    };
    mix(&cgraph->n_nodes, sizeof(cgraph->n_nodes));
    for (int i = 0; i < cgraph->n_nodes; i++) {
        const ggml_tensor * t = cgraph->nodes[i];
        mix(&t->op, sizeof(t->op));
        mix(&t->type, sizeof(t->type));
        mix(t->ne, sizeof(t->ne));
        mix(t->nb, sizeof(t->nb));
        mix(&t->data, sizeof(t->data));
        mix(&t->flags, sizeof(t->flags));
        mix(t->op_params, sizeof(t->op_params));
        mix(&t->view_src, sizeof(t->view_src));
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            const ggml_tensor * s = t->src[j];
            mix(&s, sizeof(s));
            if (s) {
                mix(&s->data, sizeof(s->data));
                mix(&s->type, sizeof(s->type));
                mix(s->ne, sizeof(s->ne));
                mix(s->nb, sizeof(s->nb));
            }
        }
    }
    return h;
}
struct ggml_sycl_graph_cache_entry {
    uint64_t sig      = 0;
    uint64_t pool_gen = 0;
    int      seen     = 0;
    bool     eager    = false;   // recording this signature failed: always run it eagerly
    std::unique_ptr<sycl_ex::command_graph<sycl_ex::graph_state::executable>> exec;
};
struct ggml_sycl_graph_cache_stats {
    int64_t replays = 0, records = 0, eager = 0, failed = 0, sig_changes = 0, calls = 0;
    int64_t us_replay = 0, us_record = 0, us_eager = 0, us_sig = 0;
};
static std::mutex ggml_sycl_graph_cache_mtx;
static std::map<std::pair<const void *, const void *>, ggml_sycl_graph_cache_entry> ggml_sycl_graph_cache;
static ggml_sycl_graph_cache_stats ggml_sycl_graph_cache_st;

static void ggml_backend_sycl_graph_compute_impl(ggml_backend_sycl_context * sycl_ctx, ggml_cgraph * cgraph);

// true when the graph was run (replayed or recorded and run); false: run it eagerly
static bool ggml_sycl_graph_cache_compute(ggml_backend_sycl_context * sycl_ctx, ggml_cgraph * cgraph) {
    const int64_t  t_sig0 = ggml_time_us();
    const uint64_t sig = ggml_sycl_graph_signature(cgraph);
    const uint64_t gen = ggml_sycl_pool_free_events.load();
    std::lock_guard<std::mutex> lock(ggml_sycl_graph_cache_mtx);
    auto & st = ggml_sycl_graph_cache_st;
    st.us_sig += ggml_time_us() - t_sig0;
    if (++st.calls % 2048 == 0) {
        auto avg = [](int64_t us, int64_t n) { return n ? (double) us / n : 0.0; };
        GGML_LOG_INFO("[sycl-graph-cache] %lld calls: %lld replays (%.1f us), %lld recordings (%.1f us incl. run), %lld eager "
                      "(%.1f us), %lld signature changes, %lld failed, signature %.1f us/call, %zu cached\n",
                      (long long) st.calls, (long long) st.replays, avg(st.us_replay, st.replays), (long long) st.records,
                      avg(st.us_record, st.records), (long long) st.eager, avg(st.us_eager, st.eager),
                      (long long) st.sig_changes, (long long) st.failed, avg(st.us_sig, st.calls), ggml_sycl_graph_cache.size());
    }
    auto & e = ggml_sycl_graph_cache[{ sycl_ctx, cgraph }];
    if (e.sig != 0 && e.sig != sig) {
        st.sig_changes++;
    }
    if (e.sig != sig || e.pool_gen != gen) {
        e.sig      = sig;
        e.pool_gen = gen;
        e.seen     = 0;
        e.eager    = false;
        e.exec.reset();
    }
    if (e.exec) {
        const int64_t t0 = ggml_time_us();
        sycl_ctx->stream()->ext_oneapi_graph(*e.exec);
        st.us_replay += ggml_time_us() - t0;
        st.replays++;
        return true;
    }
    if (e.eager || ++e.seen < 2) {
        st.eager++;
        return false;
    }
    queue_ptr q = sycl_ctx->stream();
    const int64_t t_rec0 = ggml_time_us();
    try {
        sycl_ex::command_graph<sycl_ex::graph_state::modifiable> g(*q, { sycl_ex::property::graph::assume_buffer_outlives_graph{} });
        g.begin_recording(*q);
        try {
            ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
        } catch (...) {
            g.end_recording();
            throw;
        }
        g.end_recording();
        e.exec = std::make_unique<sycl_ex::command_graph<sycl_ex::graph_state::executable>>(g.finalize());
    } catch (const sycl::exception & ex) {
        if (st.failed++ < 8) {
            GGML_LOG_WARN("[sycl-graph-cache] recording a %d-node graph failed (%s): it runs eagerly\n", cgraph->n_nodes, ex.what());
        }
        e.eager = true;
        e.exec.reset();
        return false;   // nothing of it ran: the caller runs it eagerly
    }
    q->ext_oneapi_graph(*e.exec);
    st.us_record += ggml_time_us() - t_rec0;
    st.records++;
    return true;
}
#endif

// GGML_SYCL_WORKER: a private copy of a (split) graph: every tensor struct reachable from the nodes except the model's
// own weight tensors, with src / view_src pointing into the copy, and the use counts the fusion checks read.
struct sycl_graph_job {
    std::vector<ggml_tensor>   ts;
    std::vector<ggml_tensor *> nodes;
    std::vector<int32_t>       uc;
    ggml_hash_set              hs = {};
    ggml_cgraph                g;
    ~sycl_graph_job() {
        if (hs.keys != nullptr) {
            ggml_hash_set_free(&hs);
        }
    }
};
static std::shared_ptr<sycl_graph_job> sycl_graph_job_make(const ggml_cgraph * cg) {
    auto job = std::make_shared<sycl_graph_job>();
    std::unordered_map<const ggml_tensor *, size_t> idx;
    std::vector<const ggml_tensor *>                order, stack;
    auto persistent = [](const ggml_tensor * t) {
        return t->buffer != nullptr && t->view_src == nullptr && t->op == GGML_OP_NONE &&
               ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
    };
    for (int i = cg->n_nodes - 1; i >= 0; i--) {
        stack.push_back(cg->nodes[i]);
    }
    while (!stack.empty()) {
        const ggml_tensor * t = stack.back();
        stack.pop_back();
        if (t == nullptr || idx.count(t) != 0 || persistent(t)) {
            continue;
        }
        idx[t] = order.size();
        order.push_back(t);
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            if (t->src[j] != nullptr) {
                stack.push_back(t->src[j]);
            }
        }
        if (t->view_src != nullptr) {
            stack.push_back(t->view_src);
        }
    }
    job->ts.resize(order.size());
    for (size_t i = 0; i < order.size(); i++) {
        job->ts[i] = *order[i];
    }
    auto remap = [&](ggml_tensor * t) -> ggml_tensor * {
        if (t == nullptr) {
            return nullptr;
        }
        auto it = idx.find(t);
        return it == idx.end() ? t : &job->ts[it->second];
    };
    for (auto & t : job->ts) {
        for (int j = 0; j < GGML_MAX_SRC; j++) {
            t.src[j] = remap(t.src[j]);
        }
        t.view_src = remap(t.view_src);
    }
    job->nodes.resize(cg->n_nodes);
    job->hs = ggml_hash_set_new(2 * (size_t) cg->n_nodes + 16);
    job->uc.assign(job->hs.size, 0);
    for (int i = 0; i < cg->n_nodes; i++) {
        job->nodes[i] = remap(cg->nodes[i]);
        const int32_t c   = cg->use_counts != nullptr ? ggml_node_get_use_count(cg, i) : 0;
        const size_t  pos = ggml_hash_find_or_insert(&job->hs, job->nodes[i]);
        job->uc[pos] = c;
    }
    job->g                  = *cg;
    job->g.nodes            = job->nodes.data();
    job->g.leafs            = nullptr;
    job->g.n_leafs          = 0;
    job->g.grads            = nullptr;
    job->g.grad_accs        = nullptr;
    job->g.use_counts       = job->uc.data();
    job->g.visited_hash_set = job->hs;
    return job;
}

// GGML_SYCL_WORKER: device -> device copy as two jobs: the read right behind the source device's work (before its next
// graph overwrites the tensor), the write on the destination device once the read is done
static bool ggml_backend_sycl_cpy_tensor_async2(ggml_backend_t backend_src, ggml_backend_t backend_dst,
                                                const ggml_tensor * src, ggml_tensor * dst) {
    if (!sycl_worker_enabled() || !ggml_backend_is_sycl(backend_src) || !ggml_backend_is_sycl(backend_dst) ||
        src->buffer == nullptr || dst->buffer == nullptr || !ggml_backend_buffer_is_sycl(src->buffer) ||
        !ggml_backend_buffer_is_sycl(dst->buffer) || ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }
    ggml_backend_sycl_context * cs = (ggml_backend_sycl_context *) backend_src->context;
    ggml_backend_sycl_context * cd = (ggml_backend_sycl_context *) backend_dst->context;
    sycl_worker * ws = sycl_worker_get(cs->device, false);
    sycl_worker * wd = sycl_worker_get(cd->device, false);
    if (ws == nullptr || wd == nullptr || ws == wd || ws->on_thread() || wd->on_thread()) {
        return false;
    }
    const size_t    size  = ggml_nbytes(src);
    auto            stage = std::make_shared<std::vector<char>>(size);
    const queue_ptr qs    = cs->stream(cs->device, 0);
    const queue_ptr qd    = cd->stream(cd->device, 0);
    const char *    sp    = (const char *) src->data;
    char *          dp    = (char *) dst->data;
    const int       dev_s = cs->device;
    const int       dev_d = cd->device;
    const uint64_t  rseq  = ws->enqueue([qs, stage, sp, size, dev_s]() {
        sycl_hang_wait_guard hw(dev_s, "cpy_tensor_async read job (queue::memcpy to host staging + event wait)");
        (qs)->memcpy(stage->data(), sp, size).wait();
    });
    sycl_own_note(cs, dev_s, rseq);  // GGML_SYCL_SYNC_OWN: the read belongs to the source backend
    const uint64_t wseq = wd->enqueue([ws, rseq, qd, stage, dp, size, dev_d]() {
        {
            sycl_hang_wait_guard hw(dev_d, "cpy_tensor_async write job: wait for the source device's read job (host wait_seq)");
            ws->wait_seq(rseq);
        }
        ggml_sycl_qsa_memo_host_write(dp, size);
        sycl_hang_wait_guard hw(dev_d, "cpy_tensor_async write job (queue::memcpy from host staging + event wait)");
        (qd)->memcpy(dp, stage->data(), size).wait();
    });
    sycl_own_note(cd, dev_d, wseq);  // GGML_SYCL_SYNC_OWN
    return true;
}

static ggml_status ggml_backend_sycl_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    if (sycl_worker_enabled()) {
        ggml_backend_sycl_context * wctx = static_cast<ggml_backend_sycl_context *>(backend->context);
        sycl_worker *               w    = sycl_worker_get(wctx->device, true);
        if (w != nullptr && !w->on_thread()) {
            auto job = sycl_graph_job_make(cgraph);
            auto own = sycl_own_get(wctx, true);  // GGML_SYCL_SYNC_OWN (nullptr when unset)
            const int own_tag = g_sycl_sync_tag;
            const uint64_t sq = w->enqueue([wctx, job, own, own_tag]() {
                // upstream moved ggml_sycl_set_main_device() out of graph_compute_impl() into graph_compute(), which
                // runs on the calling thread: the worker thread has to set the device itself
                ggml_sycl_set_main_device(wctx->device);
                ggml_backend_sycl_graph_compute_impl(wctx, &job->g);
                if (own) {
                    // GGML_SYCL_SYNC_OWN: completion marker of this graph for this backend's synchronize()
                    sycl::event ev = wctx->stream(wctx->device, 0)->ext_oneapi_submit_barrier();
                    sycl_own_graph_done(own, own_tag, ev);
                }
            });
            sycl_own_note(wctx, wctx->device, sq);
            return GGML_STATUS_SUCCESS;
        }
    }
    auto * sycl_ctx = static_cast<ggml_backend_sycl_context *>(backend->context);
    // set the device on every call: a graph replay does not go through
    // ggml_backend_sycl_graph_compute_impl()
    ggml_sycl_set_main_device(sycl_ctx->device);
#ifdef GGML_SYCL_GRAPH
    if (ggml_sycl_graph_cache_enabled()) {
        if (!ggml_sycl_graph_cache_compute(sycl_ctx, cgraph)) {
            const int64_t t0 = ggml_time_us();
            ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
            std::lock_guard<std::mutex> lock(ggml_sycl_graph_cache_mtx);
            ggml_sycl_graph_cache_st.us_eager += ggml_time_us() - t0;
        }
        return GGML_STATUS_SUCCESS;
    }
#endif

#ifdef GGML_SYCL_GRAPH
    bool              use_sycl_graph = false;
    ggml_sycl_graph * graph          = nullptr;

    if (g_ggml_sycl_enable_graph) {
        if (!ggml_sycl_info().devices[sycl_ctx->device].graph_support) {
            // the device does not change, so report this once
            if (sycl_ctx->graph_compatible != false) {
                GGML_LOG_DEBUG("%s: disabling SYCL graphs due to unsupported graph feature on device\n", __func__);
                GGML_LOG_INFO("%s: disabling SYCL graphs\n", __func__);
                sycl_ctx->graph_compatible = false;
            }
        } else {
            graph = sycl_ctx->sycl_graph(ggml_sycl_graph_get_key(cgraph));

            // The nodes of a cgraph do not change while its uid does not, so the compatibility scan
            // runs again only when the uid changes. A uid of 0 means it is not set.
            if (cgraph->uid == 0 || cgraph->uid != graph->compatible_uid) {
                graph->compatible_uid = cgraph->uid;
                graph->compatible     = check_graph_compatibility(sycl_ctx, cgraph);

                if (sycl_ctx->graph_compatible != graph->compatible) {
                    if (graph->compatible) {
                        GGML_LOG_INFO("%s: enabling SYCL graphs\n", __func__);
                    } else {
                        GGML_LOG_INFO("%s: disabling SYCL graphs\n", __func__);
                    }
                    sycl_ctx->graph_compatible = graph->compatible;
                }
            }

            use_sycl_graph = graph->compatible;
        }
    }
    if (use_sycl_graph) {
        const bool properties_changed = ggml_sycl_graph_update_required(graph, cgraph);
        bool replay_graph = false;
        bool sycl_graph_update_required = false;

        if (!graph->warmup_complete) {
            // Warmup: need at least 2 calls with no property change on the 2nd call.
            if (!properties_changed) {
                graph->warmup_complete = true;
                replay_graph = true;
                sycl_graph_update_required = true;
                GGML_SYCL_DEBUG("[SYCL-GRAPH] warmup complete\n");
            }
        } else {
            // Post-warmup: replay graph while properties remain stable.
            if (properties_changed) {
                graph->warmup_complete = false;
                GGML_SYCL_DEBUG("[SYCL-GRAPH] warmup reset\n");
            } else {
                replay_graph = true;
                sycl_graph_update_required = graph->exec_graph == nullptr;
            }
        }

        if (replay_graph) {
            if (sycl_graph_update_required) {
                const bool graph_update_support = ggml_sycl_info().devices[sycl_ctx->device].graph_update_support;

                sycl_ex::command_graph model_sycl_graph(*(sycl_ctx->stream()), {sycl_ex::property::graph::assume_buffer_outlives_graph{}});

                model_sycl_graph.begin_recording(*(sycl_ctx->stream()));
                ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
                model_sycl_graph.end_recording();

                if (!graph->exec_graph || !graph_update_support) {
                    auto exec_graph = graph_update_support ? model_sycl_graph.finalize(sycl_ex::property::graph::updatable{}) :
                                                             model_sycl_graph.finalize();
                    graph->exec_graph = std::make_unique<
                        sycl_ex::command_graph<sycl_ex::graph_state::executable>>(exec_graph);
                } else {
                    try {
                        graph->exec_graph->update(model_sycl_graph);
                        GGML_SYCL_DEBUG("[SYCL-GRAPH] update success\n");
                    } catch (sycl::exception const & e) {
                        // the executable graph cannot be updated due to violated constraints,
                        // so finalize the recorded graph again
                        GGML_SYCL_DEBUG("[SYCL-GRAPH] Exception when updating graph, %s\n", e.what());
                        auto exec_graph = model_sycl_graph.finalize({sycl_ex::property::graph::updatable{}});
                        graph->exec_graph = std::make_unique<
                            sycl_ex::command_graph<sycl_ex::graph_state::executable>>(exec_graph);
                    }
                }
            }

            sycl_ctx->stream()->ext_oneapi_graph(*(graph->exec_graph));
        } else {
            ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
        }
    } else
#endif
    {
        ggml_backend_sycl_graph_compute_impl(sycl_ctx, cgraph);
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_sycl_event_record(ggml_backend_t backend, ggml_backend_event_t event)
try
{
    ggml_backend_sycl_context *sycl_ctx =
        (ggml_backend_sycl_context *)backend->context;

    sycl::event *sycl_event = static_cast<sycl::event *>(event->context);

    if (sycl_worker * w = sycl_worker_get(sycl_ctx->device, false); w != nullptr) {  // GGML_SYCL_WORKER
        std::lock_guard<std::mutex> lk(g_sycl_event_mx);
        g_sycl_event_seq[(const void *) event] = { sycl_ctx->device, w->seq() };
        return;
    }
    if (g_sycl_direct) {
        // gen-overlap r2: recorded by a direct thread: a barrier on the queue, not an older worker position
        std::lock_guard<std::mutex> lk(g_sycl_event_mx);
        g_sycl_event_seq.erase((const void *) event);
    }
    const queue_ptr &stream = sycl_ctx->stream(sycl_ctx->device, 0);
    // Record the current state of the queue
    SYCL_CHECK(CHECK_TRY_ERROR(*sycl_event = stream->ext_oneapi_submit_barrier()));
}
catch (sycl::exception const &exc)
{
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__
              << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_event_wait(ggml_backend_t backend, ggml_backend_event_t event) try {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    sycl::event* sycl_event = static_cast<sycl::event*>(event->context);
    const int hang_dev = ggml_backend_is_sycl(backend) ? ((ggml_backend_sycl_context *) backend->context)->device : 0;
    sycl_hang_wait_guard hw(hang_dev, "backend event wait (event wait_seq / sycl::event::wait)");
    if (sycl_event_worker_wait((const void *) event)) {  // GGML_SYCL_WORKER
        return;
    }

    if (ggml_backend_is_sycl(backend)) {
        sycl_hw_scope hw(SYCL_HW_EVENT_Q);
        SYCL_CHECK(CHECK_TRY_ERROR(sycl_event->wait()));
    } else
        GGML_ABORT("fatal error");
} catch (sycl::exception const& exc) {
    std::cerr << exc.what() << "Exception caught at file:" << __FILE__
              << ", line:" << __LINE__ << std::endl;
    std::exit(1);
}

static void ggml_backend_sycl_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph,
                                              ggml_backend_graph_optimize_params * params) {
    GGML_UNUSED(backend);
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        ggml_sycl_conv_window_match match;
        if (cgraph->nodes[i]->op != GGML_OP_CONCAT || !ggml_sycl_match_conv_window(cgraph, i, match)) {
            continue;
        }
        // Inputs and delayed cache writes must stay allocated until the fused kernel.
        for (ggml_tensor * t : { match.concat->src[0], match.concat->src[1], match.cpy[0]->src[1] }) {
            params->add_alloc_dep(params->user_data, t->view_src ? t->view_src : t, match.silu);
        }
        i = match.last_idx;
    }
}

static ggml_backend_i ggml_backend_sycl_interface = {
    /* .get_name                = */ ggml_backend_sycl_get_name,
    /* .free                    = */ ggml_backend_sycl_free,
    /* .set_tensor_async        = */ ggml_backend_sycl_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_sycl_get_tensor_async,
    /* .set_tensor_2d_async     = */ NULL,
    /* .get_tensor_2d_async     = */ NULL,
    /* .cpy_tensor_async        = */ ggml_backend_sycl_cpy_tensor_async2, // GGML_SYCL_WORKER; was NULL: ggml_backend_sycl_cpy_tensor_async,
                                           // // TODO: update for the new
                                           // interface
    /* .synchronize             = */ ggml_backend_sycl_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_sycl_graph_compute,
    /* .event_record            = */ ggml_backend_sycl_event_record,
    /* .event_wait              = */ ggml_backend_sycl_event_wait,
    /* .graph_optimize          = */ ggml_backend_sycl_graph_optimize,
};

static ggml_guid_t ggml_backend_sycl_guid() {
    static ggml_guid guid = { 0x58, 0x05, 0x13, 0x8f, 0xcd, 0x3a, 0x61, 0x9d, 0xe7, 0xcd, 0x98, 0xa9, 0x03, 0xfd, 0x7c, 0x53 };
    return &guid;
}

bool ggml_backend_is_sycl(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_sycl_guid());
}

int ggml_backend_sycl_get_device_count(void) {
    return ggml_sycl_info().device_count;
}


// backend device

static const char * ggml_backend_sycl_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_sycl_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ctx->description.c_str();
}

static void ggml_backend_sycl_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *) dev->context;
    if (!sycl_get_mem_info(ctx->device, free, total)) {
        GGML_ABORT("[%s] failed to get device memory size", __func__);
    }
    GGML_SYCL_DEBUG("[SYCL] call %s total %zu free %zu\n", __func__, *total, *free);
    ggml_sycl_memtrace_report_device("device memory query (dev)", ctx->device, *free, *total);
}

static enum ggml_backend_dev_type ggml_backend_sycl_device_get_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    const sycl_device_info & info = ggml_sycl_info().devices[ctx->device];
    if (info.l0_device_type_valid && !info.l0_discrete_gpu) {
        return GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_sycl_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    props->name        = ggml_backend_sycl_device_get_name(dev);
    props->description = ggml_backend_sycl_device_get_description(dev);
    props->type        = ggml_backend_sycl_device_get_type(dev);
    ggml_backend_sycl_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_SYCL_NO_PINNED") == nullptr;
#ifdef GGML_SYCL_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
        /* .mmap_support          = */ true,
        /* .fast_async_host_input = */ false,
    };
}

static ggml_backend_t ggml_backend_sycl_device_init(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ggml_backend_sycl_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_sycl_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *)dev->context;
    return ggml_backend_sycl_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_sycl_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_sycl_device_context * ctx = (ggml_backend_sycl_device_context *) dev->context;
    return ggml_backend_sycl_host_buffer_type_for_device(ctx->device);
}

static ggml_backend_buffer_t ggml_backend_sycl_device_buffer_from_host_ptr(ggml_backend_dev_t dev, void * ptr, size_t size, size_t max_tensor_size) {
    GGML_UNUSED(dev);
    GGML_UNUSED(ptr);
    GGML_UNUSED(size);
    GGML_UNUSED(max_tensor_size);
    return nullptr;
}

// Tensor types the SYCL backend has no code for. Ops that touch them are rejected here so that the scheduler
// falls back to the CPU backend instead of reaching a GGML_ABORT (convert.cpp, binbcast.cpp, cpy.cpp) or a
// kernel that reads the data as the wrong type (flash attention).
//  * F8_E4M3: no kernel, no dequantization, no conversion. Only a plain same-type contiguous copy works (memcpy).
//  * BF16: handled by some ops only (see ggml_sycl_op_bf16_supported below).
static bool ggml_sycl_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F8_E4M3:
            return false;
        default:
            return true;
    }
}

static bool ggml_sycl_is_bf16_f16_f32(enum ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

// Early, general type check for do_ggml_backend_sycl_device_supports_op(). Returns false when the node or one of
// its sources uses a type that the op has no SYCL code for. Only combinations that abort today are rejected.
static bool ggml_sycl_op_types_supported(const ggml_tensor * op) {
    switch (op->op) {
        // no computation, never touch the data
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return true;
        default:
            break;
    }

    // CPY / DUP / CONT: (source, destination) pair
    if (op->op == GGML_OP_CPY || op->op == GGML_OP_DUP || op->op == GGML_OP_CONT) {
        const ggml_tensor * src = op->src[0];
        const ggml_tensor * dst = op->op == GGML_OP_CPY ? op->src[1] : op;
        if (src->type == dst->type && ggml_is_contiguous(src) && ggml_is_contiguous(dst)) {
            return true;  // memcpy path, works for every type
        }
        if (!ggml_sycl_type_supported(src->type) || !ggml_sycl_type_supported(dst->type)) {
            return false;
        }
#ifdef GGML_SYCL_HAS_BF16
        // BF16 source: F32 / F16 / BF16 and the quantized types (cpy.cpp quantize_rows path)
        if (src->type == GGML_TYPE_BF16 && !ggml_sycl_is_bf16_f16_f32(dst->type) && !ggml_is_quantized(dst->type)) {
            return false;
        }
        // BF16 destination: only from F32 / F16 / BF16
        if (dst->type == GGML_TYPE_BF16 && !ggml_sycl_is_bf16_f16_f32(src->type)) {
            return false;
        }
#else
        if (src->type == GGML_TYPE_BF16 || dst->type == GGML_TYPE_BF16) {
            return false;
        }
#endif
        return true;
    }

    // every other op: no F8 anywhere
    if (!ggml_sycl_type_supported(op->type)) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && !ggml_sycl_type_supported(op->src[i]->type)) {
            return false;
        }
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    switch (op->op) {
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            // binbcast.cpp has BF16 only as (bf16, bf16 -> bf16) and (bf16, f32 -> bf16)
            if (src0->type == GGML_TYPE_BF16 || src1->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
#ifdef GGML_SYCL_HAS_BF16
                return src0->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16 &&
                       (src1->type == GGML_TYPE_BF16 || src1->type == GGML_TYPE_F32);
#else
                return false;
#endif
            }
            // the other pairs ggml_sycl_op_bin_bcast dispatches; anything else (e.g. ggml_add_cast F16 + F32 -> F32)
            // reaches its GGML_ABORT
            return (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32) ||
                   (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F16 && op->type == GGML_TYPE_F16) ||
                   (src0->type == GGML_TYPE_F16 && src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F16) ||
                   (src0->type == GGML_TYPE_I32 && src1->type == GGML_TYPE_I32 && op->type == GGML_TYPE_I32) ||
                   (src0->type == GGML_TYPE_I16 && src1->type == GGML_TYPE_I16 && op->type == GGML_TYPE_I16);
        case GGML_OP_REPEAT:
            // bin_bcast<op_repeat>(dst, src0, dst): BF16 only as bf16 -> bf16
            if (src0->type == GGML_TYPE_BF16 || op->type == GGML_TYPE_BF16) {
#ifdef GGML_SYCL_HAS_BF16
                return src0->type == GGML_TYPE_BF16 && op->type == GGML_TYPE_BF16;
#else
                return false;
#endif
            }
            return true;
        case GGML_OP_ADD_ID:
            // add-id.cpp asserts f32, f32, f32 -> f32 with i32 ids
            return op->type == GGML_TYPE_F32 && src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_I32;
        default:
            return true;
    }
}

static bool do_ggml_backend_sycl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    if (ggml_get_src_scale(op, 0)) {
        return false;
    }

    if (!ggml_sycl_op_types_supported(op)) {
        return false;
    }
    ggml_backend_sycl_device_context *sycl_ctx =
        (ggml_backend_sycl_device_context *)dev->context;
    int device = sycl_ctx->device;
    switch (op->op) {
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            }
        case GGML_OP_CONV_2D:
            // WHCN: contiguous [KW,KH,IC,OC] kernel and [W,H,C,N] input
            // CWHN: channel-fastest input (C fastest) and kernel with OC fastest
            return (ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) ||
                   (op->src[1]->nb[2] == ggml_type_size(op->src[1]->type) &&
                    op->src[0]->nb[3] == ggml_type_size(op->src[0]->type));
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_CONV_TRANSPOSE_2D:
            return true;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_CEIL:
                    return true;
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    return true;
                default:
                    return false;
            }
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                case GGML_GLU_OP_SWIGLU_CLAMP:
                    // the fused GLU kernels only have f32/f16 instantiations
                    return ggml_is_contiguous_1(op->src[0]) &&
                           (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
                default:
                    return false;
            }
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];

                if (a->ne[3] != b->ne[3]) {
                    return false;
                }

                ggml_type src0_type = op->src[0]->type;

                // TODO: The configuration below needs more work to be supported with oneDNN
                if (ggml_is_permuted(a) && !ggml_is_contiguous(a) &&
                    a->ne[2] > 1 && a->ne[3] > 1 && src0_type == GGML_TYPE_F16) {
                  return false;
                }

                // TODO: This specific configuration can fail with oneDNN and needs more debugging
                if (!ggml_is_permuted(a) && ggml_is_permuted(b) && b->ne[2] > 1 && b->ne[3] > 1 &&
                    a->ne[0] > 128 && a->ne[2] == 1 && src0_type == GGML_TYPE_F16) {
                    return false;
                }

                if (src0_type == GGML_TYPE_TQ2_0 || src0_type == GGML_TYPE_TQ1_0) {
                    return false;
                }

                // MUL_MAT_ID copies the src1 rows as F32
                if (op->op == GGML_OP_MUL_MAT_ID && b->type != GGML_TYPE_F32) {
                    return false;
                }

                if (op->op == GGML_OP_MUL_MAT &&
                    (ggml_prec_get_src(op, 1) == GGML_PREC_BF16 || ggml_prec_get_src(op, 1) == GGML_PREC_F32)) {
                    return false;
                }

                return true;
            }
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F32 ||
                    (op->src[0]->type == GGML_TYPE_Q1_0 && op->src[0]->ne[2] == op->src[1]->ne[2] &&
                     op->src[0]->ne[3] == op->src[1]->ne[3])) &&
                   op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_I32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_Q1_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_0:
                        return true;
                    default:
                        return false;
                }
            }
        case GGML_OP_GET_ROWS_BACK:
            // return true;
             return op->type == GGML_TYPE_F32 &&
                 (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                 op->src[1]->type == GGML_TYPE_I32 &&
                 op->ne[2] == 1 && op->ne[3] == 1;
         case GGML_OP_SET:
               return (op->type == GGML_TYPE_F32) &&
                      (op->src[0] && op->src[1]) &&
                      (op->src[0]->type == GGML_TYPE_F32) &&
                      (op->src[1]->type == GGML_TYPE_F32);

        case GGML_OP_SET_ROWS:
            {
                if (op->type == GGML_TYPE_TQ2_0 || op->type == GGML_TYPE_TQ1_0) {
                    return false;
                }
                auto res = (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                           (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
                return res;
            }
        case GGML_OP_DSV4_HC_PRE:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_COMB:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_DSV4_HC_POST:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                op->src[2]->type == GGML_TYPE_F32 &&
                (op->src[3] == nullptr || op->src[3]->type == GGML_TYPE_F32) &&
                op->type == GGML_TYPE_F32;
        case GGML_OP_HEAD_SCAN2:
            return ggml_sycl_supports_head_scan2(op);
        case GGML_OP_LIGHTNING_INDEXER:
            return op->src[0]->type == GGML_TYPE_F32 &&
                (op->src[1]->type == GGML_TYPE_F16 || op->src[1]->type == GGML_TYPE_F32 ||
                 op->src[1]->type == GGML_TYPE_BF16 || op->src[1]->type == GGML_TYPE_Q8_0 ||
                 op->src[1]->type == GGML_TYPE_Q5_1 || op->src[1]->type == GGML_TYPE_Q5_0 ||
                 op->src[1]->type == GGML_TYPE_Q4_1 || op->src[1]->type == GGML_TYPE_Q4_0 ||
                 op->src[1]->type == GGML_TYPE_IQ4_NL) &&
                op->src[2]->type == GGML_TYPE_F32 &&
                op->src[3]->type == GGML_TYPE_F16 &&
                op->type == GGML_TYPE_F32 &&
                op->src[0]->ne[0] == WARP_SIZE * 8;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;

                if (src0_type == GGML_TYPE_F16) {
                    if (src1_type == GGML_TYPE_Q2_K ||
                        src1_type == GGML_TYPE_Q3_K ||
                        src1_type == GGML_TYPE_Q4_K ||
                        src1_type == GGML_TYPE_Q5_K ||
                        src1_type == GGML_TYPE_Q6_K ||
                        src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ4_XS) {
                        return false;
                    }
                }

                if (src0_type == GGML_TYPE_BF16) {
                    if (src1_type == GGML_TYPE_Q4_0 || //big error in ut
                        src1_type == GGML_TYPE_Q4_1 || //big error in ut
                        src1_type == GGML_TYPE_Q8_0 || //big error in ut
                        src1_type == GGML_TYPE_Q2_K ||
                        src1_type == GGML_TYPE_Q3_K ||
                        src1_type == GGML_TYPE_Q4_K ||
                        src1_type == GGML_TYPE_Q5_K ||
                        src1_type == GGML_TYPE_Q6_K ||
                        src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ4_XS) {
                        return false;
                    }
                }

                if (src0_type == GGML_TYPE_F32) {
                    if (src1_type == GGML_TYPE_Q2_K ||
                        src1_type == GGML_TYPE_Q3_K ||
                        src1_type == GGML_TYPE_Q4_K ||
                        src1_type == GGML_TYPE_Q5_K ||
                        src1_type == GGML_TYPE_Q6_K ||
                        src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ4_XS) {
                        return false;
                    }
                }

                if (src1_type == GGML_TYPE_F32) {
                    if (src0_type == GGML_TYPE_Q1_0 ||
                        src0_type == GGML_TYPE_NVFP4 ||
                        src0_type == GGML_TYPE_Q2_K ||
                        src0_type == GGML_TYPE_Q3_K ||
                        src0_type == GGML_TYPE_Q4_K ||
                        src0_type == GGML_TYPE_Q5_K ||
                        src0_type == GGML_TYPE_Q6_K ||
                        src0_type == GGML_TYPE_IQ2_XXS ||
                        src0_type == GGML_TYPE_IQ2_XS ||
                        src0_type == GGML_TYPE_IQ2_S ||
                        src0_type == GGML_TYPE_IQ3_XXS ||
                        src0_type == GGML_TYPE_IQ1_S ||
                        src0_type == GGML_TYPE_IQ1_M ||
                        src0_type == GGML_TYPE_IQ3_S ||
                        src0_type == GGML_TYPE_IQ4_NL ||
                        src0_type == GGML_TYPE_IQ4_XS
                    ) {
                        return false;
                    }
                }

                if (src0_type == src1_type) {
                    if (src1_type == GGML_TYPE_IQ2_XXS ||
                        src1_type == GGML_TYPE_IQ2_XS ||
                        src1_type == GGML_TYPE_IQ2_S ||
                        src1_type == GGML_TYPE_IQ3_XXS ||
                        src1_type == GGML_TYPE_IQ3_S ||
                        src1_type == GGML_TYPE_IQ1_S ||
                        src1_type == GGML_TYPE_IQ1_M ||
                        src1_type == GGML_TYPE_TQ2_0 ||
                        src1_type == GGML_TYPE_TQ1_0) {
                        return false;
                    }
                }

                if (src0_type == GGML_TYPE_TQ2_0 || src1_type == GGML_TYPE_TQ2_0 ||
                    src0_type == GGML_TYPE_TQ1_0 || src1_type == GGML_TYPE_TQ1_0) {
                    return false;
                }

                return true;
            }
        case GGML_OP_REPEAT_BACK:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32;
            }
        case GGML_OP_ARGMAX_STRICT:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_I32 &&
                   op->src[0]->nb[0] == sizeof(float) && ggml_is_contiguous(op);
        case GGML_OP_CONCAT:
        case GGML_OP_DUP:
        case GGML_OP_ARGMAX:
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_SUB:
        case GGML_OP_COUNT_EQUAL:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_REPEAT:
            return true;
        case GGML_OP_PAD_REFLECT_1D:
            return ggml_is_contiguous(op->src[0]) && op-> type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
        case GGML_OP_NORM:
        case GGML_OP_L2_NORM:
        case GGML_OP_GROUP_NORM:
            return true;
        case GGML_OP_RMS_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32;
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_SCALE:
            // the scale kernel is f32 only, and reads src0 flat
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_CONT:
            return true;
        case GGML_OP_TRI:
            {
                const ggml_tensor * src0 = op->src[0];
                return src0 &&
                       op->type == GGML_TYPE_F32 &&
                       ggml_is_contiguous(src0);
            }
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16;
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_UPSCALE:
            return true;
        case GGML_OP_COL2IM_1D:
            return ggml_is_contiguous(op->src[0]) &&
                   (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16
#ifdef GGML_SYCL_HAS_BF16
                    || op->type == GGML_TYPE_BF16
#endif
                   ) &&
                   op->src[0]->type == op->type;
        case GGML_OP_CONV_3D: {
            const int32_t * opts = (const int32_t *) op->op_params;
            // zero kernel volume, channels or output makes the im2col GEMM degenerate (k == 0 or m == 0)
            // and MKL BLAS rejects it; let those fall back to the CPU backend
            const int64_t knl_n_total = op->src[0]->ne[0] * op->src[0]->ne[1] * op->src[0]->ne[2] * opts[9];
            const int64_t patch_total = op->ne[0] * op->ne[1] * op->ne[2] * opts[10];
            return op->type == GGML_TYPE_F32 &&
                   (op->src[0]->type == GGML_TYPE_F32 || op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   knl_n_total > 0 && patch_total > 0;
        }
        case GGML_OP_SUM:
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_ARGSORT:
            return true;
        case GGML_OP_TOP_K: {
            const ggml_tensor * src0 = op->src[0];
            const int k = op->ne[0];
            return src0 &&
                op->type == GGML_TYPE_I32 &&
                src0->type == GGML_TYPE_F32 &&
                ggml_is_contiguous(src0) &&
                k > 0 && k <= src0->ne[0];
        }
        case GGML_OP_POOL_2D:
        case GGML_OP_POOL_1D:
        case GGML_OP_ACC:
            return true;
        case GGML_OP_PAD:
            if (ggml_get_op_params_i32(op, 8) != 0) {
                return false;
            }
            // the kernel handles f32 and (arc/prompt-attn) f16, same type in and out
            return op->type == op->src[0]->type && (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16);
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            // replay of pending tokens (src[6..9]) always has a single state slot
            return op->src[6] == nullptr || ggml_get_op_params_i32(op, 0) == 1;
        case GGML_OP_SSM_CONV:
            return op->type == GGML_TYPE_F32 &&
                   op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_ROLL:
            return op->type == GGML_TYPE_F32;
        case GGML_OP_ARANGE:
            return op->type == GGML_TYPE_F32;
        case GGML_OP_SSM_SCAN:
            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % WARP_SIZE == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % WARP_SIZE == 0;
            } else {
                // TODO Mamba-1 not yet ported to SYCL
                return false;
            }
        case GGML_OP_FILL:
            return op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16;
        case GGML_OP_CUMSUM:
        case GGML_OP_DIAG:
            return op->src[0]->type == GGML_TYPE_F32;
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            return true;
        case GGML_OP_SOLVE_TRI:
            return op->src[0]->ne[0] <= SYCL_SOLVE_TRI_MAX_N && op->src[1]->ne[0] <= SYCL_SOLVE_TRI_MAX_K;
        case GGML_OP_FLASH_ATTN_EXT:
            // K/V row lists (ggml_flash_attn_ext_rows), bias (ggml_flash_attn_ext_set_bias, src[6] / src[7]) and the
            // index-list selection (ggml_flash_attn_ext_set_sel, src[8] / src[9], Vulkan only) are not supported
            return op->src[5] == nullptr && !ggml_flash_attn_ext_has_bias(op) && op->src[8] == nullptr &&
                   op->src[9] == nullptr && ggml_sycl_flash_attn_ext_supported(device, op);
        default:
            return false;
    }

    GGML_UNUSED(dev);
}

static bool ggml_backend_sycl_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    bool res = do_ggml_backend_sycl_device_supports_op(dev, op);
    GGML_SYCL_DEBUG("[SYCL] call %s op->op=%s op->type=%s -> %s\n", __func__, ggml_op_name(op->op),
                    ggml_type_name(op->type), res ? "true" : "false");
    return res;
}

static bool ggml_backend_sycl_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    if (buft->iface.get_name != ggml_backend_sycl_buffer_type_get_name) {
        return false;
    }
    ggml_backend_sycl_buffer_type_context * buft_ctx = (ggml_backend_sycl_buffer_type_context *)buft->context;
    ggml_backend_sycl_device_context * sycl_ctx = (ggml_backend_sycl_device_context *)dev->context;
    return buft_ctx->device == sycl_ctx->device;
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_sycl_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_sycl_device_context * sycl_ctx = (ggml_backend_sycl_device_context *)dev->context;
    return get_op_batch_size(op) >= sycl_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t
ggml_backend_sycl_device_event_new(ggml_backend_dev_t dev) {

#ifdef GGML_SYCL_NO_PEER_COPY
    return nullptr;
#else
  sycl::event *event_ptr = new sycl::event();

  return new ggml_backend_event{
      /* .device = */ dev,
      /* .context = */ event_ptr,
  };
#endif
}

static void ggml_backend_sycl_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) try {
  GGML_UNUSED(dev);
  if (event == nullptr) {
    return;
  }

  if (event->context != nullptr) {
    sycl::event *sycl_event = static_cast<sycl::event *>(event->context);
    delete sycl_event;
    event->context = nullptr;
  }

  delete event;
} catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}


static void ggml_backend_sycl_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) try {
  GGML_UNUSED(dev);
  GGML_SYCL_DEBUG("[SYCL] call %s\n", __func__);

  sycl::event *sycl_event = static_cast<sycl::event *>(event->context);
  sycl_hang_wait_guard hw(0, "device event synchronize (event wait_seq / sycl::event::wait)");
  if (sycl_event_worker_wait((const void *) event)) {  // GGML_SYCL_WORKER
    return;
  }
  sycl_hw_scope hw_c(SYCL_HW_EVENT_Q);  // gen-overlap r4
  SYCL_CHECK(CHECK_TRY_ERROR(sycl_event->wait()));
} catch (sycl::exception const &exc) {
  std::cerr << exc.what() << "Exception caught at file:" << __FILE__
            << ", line:" << __LINE__ << std::endl;
  std::exit(1);
}

static const ggml_backend_device_i ggml_backend_sycl_device_interface = {
    /* .get_name                = */ ggml_backend_sycl_device_get_name,
    /* .get_description         = */ ggml_backend_sycl_device_get_description,
    /* .get_memory              = */ ggml_backend_sycl_device_get_memory,
    /* .get_type                = */ ggml_backend_sycl_device_get_type,
    /* .get_props               = */ ggml_backend_sycl_device_get_props,
    /* .init_backend            = */ ggml_backend_sycl_device_init,
    /* .get_buffer_type         = */ ggml_backend_sycl_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_sycl_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ ggml_backend_sycl_device_buffer_from_host_ptr,
    /* .supports_op             = */ ggml_backend_sycl_device_supports_op,
    /* .supports_buft           = */ ggml_backend_sycl_device_supports_buft,
    /* .offload_op              = */ ggml_backend_sycl_device_offload_op,
    /* .event_new               = */ ggml_backend_sycl_device_event_new,
    /* .event_free              = */ ggml_backend_sycl_device_event_free,
    /* .event_synchronize       = */ ggml_backend_sycl_device_event_synchronize,
};

// backend reg

struct ggml_backend_sycl_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_sycl_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_SYCL_NAME;
}

static size_t ggml_backend_sycl_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_sycl_reg_context * ctx = (ggml_backend_sycl_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_sycl_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_sycl_reg_context * ctx = (ggml_backend_sycl_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

// ==========================================================================
// Tensor parallelism (--split-mode tensor) for the SYCL backend.
//
// The meta-backend invokes these three entry points via get_proc_address:
//   * ggml_backend_sycl_comm_init             - one-time per-graph setup
//   * ggml_backend_sycl_comm_allreduce_tensor - per-allreduce step
//   * ggml_backend_sycl_comm_free             - tear-down
//
// For N=2 (dual-GPU), this is a degenerate ring allreduce with dual paths
// chosen by tensor size:
//
//   * Small (nelem < 32K): FP32 direct memcpy + per-device ADD
//     kernel. The kernel depends_on() its corresponding memcpy event
//     so it doesn't read partial data. Both devices run in parallel.
//
//   * Large (nelem >= 32K): BF16-compressed. Each device compresses
//     its FP32 partial to BF16 locally, cross-device memcpys
//     to the peer (half the PCI bandwidth), where it is decompressed
//     and added into the local FP32 partial. 6 SYCL submissions per
//     allreduce (2 compress + 2 memcpy + 2 decompress-add) vs the
//     4 for the small path, but the bandwidth saving > 6 GB/s PCIe x 2
//     dominates for larger tensors.
//
// Storage: A persistent uint8_t buffer per device, sized to
// 4 * nelem bytes. Both paths reinterpret the same bytes (small path
// as nelem floats; large path as outbox + inbox = 2*nelem uint16_t
// each, using the full 4*nelem byte budget either way). Single
// alloc+free per device keeps the SYCL pool's strict-LIFO invariant
// trivial.
//
// For non-(N=2 FP32 contiguous) cases, comm_init or comm_allreduce_tensor
// returns null/false, causing the meta-backend to use its generic
// butterfly all-reduce fallback.
// ==========================================================================

struct ggml_backend_sycl_comm_context {
    std::vector<ggml_backend_t> backends;
    // ONE persistent per-device byte buffer, 4*nelem bytes.  Both the
    // FP32 small-tensor path and the BF16 large-tensor path share it
    // by reinterpreting.
    std::unique_ptr<ggml_sycl_pool_alloc<uint8_t>> buf0;
    std::unique_ptr<ggml_sycl_pool_alloc<uint8_t>> buf1;
    int64_t buf_nelem = 0;

    // pinned host staging per device context, reused across calls (queues are in-order)
    uint8_t * host_out[2] = { nullptr, nullptr };
    uint8_t * host_in[2]  = { nullptr, nullptr };  // only used by the 4-buffer path (separate SYCL contexts)
    size_t    host_bytes  = 0;

    // SYCL_ENABLE_DEFAULT_CONTEXTS=1 sets comm_exchange_fast on Linux - PR #30956
    using exchange_fn_t = void (*)(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                   void * dst0, const void * src1, void * dst1, const void * src0,
                                   size_t nbytes);
    exchange_fn_t comm_exchange = nullptr; // Moves same context check out of hot path; tests only once

    // Host-event mode (v5): one shared pinned host buffer with N slots, per-device scratch for large tensors,
    // and per-device last-use events (shared with direct mode's last_add).
    bool      hostev = false;
    int       hev_parity = 0;  // v11: double-buffered host slots for the small all-reduce
    int64_t   n_calls_since_sync = 0;
    bool      ring   = false;
    uint8_t * hev_host = nullptr;
    size_t    hev_host_bytes = 0;

    // v12 native Level Zero sync state (GGML_SYCL_TP_NATIVE=1)
    int                                   nat_state = 0;  // 0 untried, 1 ready, -1 unavailable
    int                                   nat_slots = 0;  // K: calls per epoch
    int                                   nat_idx   = 0;  // next call's index in the epoch
    std::vector<ze_command_list_handle_t> nat_cl;
    ze_event_pool_handle_t                nat_pool = nullptr;
    std::vector<ze_event_handle_t>        nat_ev;  // [k * n + device], each signaled once per epoch
    std::vector<ze_event_handle_t>        nat_done;  // v12c: [k * n + device], signaled after that device's add
    std::vector<uint8_t>                  nat_used;  // v12c: slot k has been used since its events were reset
    uint8_t *                             nat_host = nullptr;
    size_t                                nat_host_bytes = 0;
    // fa27-up16 mirror: a reduction announced before its segment was submitted (slot reserved, tensors registered)
    int *                                 f16_flag   = nullptr;   // host USM, one int per card: f16 payload overflow seen
    bool                                  prep_valid = false;
    size_t                                prep_k     = 0;
    std::vector<void *>                   prep_data;   // tensors[j]->data of the announced reduction

    // arc/combine-path (GGML_SYCL_TP_P2P=<min bytes>): large all-reduces as a one-way ring of peer pushes, ordered with
    // native Level Zero events (no host memory, no host waits)
    int                                   p2p_state = 0;   // 0 untried, 1 ready, -1 unavailable
    int                                   p2p_sets  = 0;   // event sets in rotation
    int                                   p2p_idx   = 0;   // next set
    int                                   p2p_last  = -1;  // set of the previous call (its add-done events)
    std::vector<ze_command_list_handle_t> p2p_cl;
    ze_event_pool_handle_t                p2p_pool = nullptr;
    std::vector<ze_event_handle_t>        p2p_ev;          // [set][kind][device], see ggml_sycl_comm_p2p_init
    std::vector<ze_command_list_handle_t> p2p_bcs;         // per device: copy-engine immediate list (GGML_SYCL_TP_P2P_BCS)
    int                                   p2p_bcs_pct = 0;
    std::vector<uint8_t>                  p2p_used;
    std::vector<void *>                   p2p_buf;         // per device: n slots (n-1 receive slots + 1 send slot)
    size_t                                p2p_slot_bytes = 0;

    // arc/combine-overlap (GGML_SYCL_TP_P2P_OVL=<chunks>): chunked tail matmul + streamed ring, own event sets and
    // copy-engine lists, scratch slots shared with the plain ring
    int                                   p2p_kind  = 0;   // previous large all-reduce: 0 none, 1 plain ring, 2 overlap
    int                                   ovl_state = 0;   // 0 untried, 1 ready, -1 unavailable
    int                                   ovl_sets  = 0;
    int                                   ovl_idx   = 0;
    int                                   ovl_last  = -1;  // set of the previous overlap call
    bool                                  ovl_armed = false;   // a prepared call waits for its all-reduce
    ze_event_pool_handle_t                ovl_pool  = nullptr;
    std::vector<ze_event_handle_t>        ovl_ev;
    std::vector<uint8_t>                  ovl_used;
    std::vector<ze_command_list_handle_t> ovl_bcs;         // per device: copy-engine immediate list
    uint64_t                              ovl_n_calls = 0, ovl_n_late = 0, ovl_n_other = 0;
    uint64_t                              ovl_pre_n = 0, ovl_pre_stale = 0, ovl_stat_n = 0;
    uint64_t                              ovl_pre_fa_stop = 0;   // arc/pool-margin: look-aheads ended at a deep attention
    double                                ovl_stat[4] = { 0, 0, 0, 0 };
    std::vector<ggml_cgraph *>            ovl_next;        // the sub-graphs that follow the coming all-reduce

    void free_hostev() {
        if (hev_host) {
            sycl::free(hev_host, ((ggml_backend_sycl_context *) backends[0]->context)->stream()->get_context());
            hev_host = nullptr;
        }
        hev_host_bytes = 0;
    }

    // Direct mode (all queues in one SYCL context): per-device scratch with (N-1) slots, and the event of each
    // device's last add (the next peer copies into that scratch must wait for it).
    bool                     direct = false;
    std::vector<void *>      scr;
    size_t                   scr_bytes = 0;
    std::vector<sycl::event> last_add;

    void free_direct() {
        for (size_t i = 0; i < scr.size(); ++i) {
            if (scr[i]) {
                sycl::free(scr[i], ((ggml_backend_sycl_context *) backends[i]->context)->stream()->get_context());
                scr[i] = nullptr;
            }
        }
        scr_bytes = 0;
    }

    // N >= 3: one pinned host buffer per device (in that device's SYCL context) plus an FP32 accumulator.
    std::vector<uint8_t *> hostN;
    size_t                 hostN_bytes = 0;
    std::vector<float>     accN;

    void free_hostN() {
        for (size_t i = 0; i < hostN.size(); ++i) {
            if (hostN[i]) {
                const sycl::context sctx = ((ggml_backend_sycl_context *) backends[i]->context)->stream()->get_context();
                sycl::free(hostN[i], sctx);
                hostN[i] = nullptr;
            }
        }
        hostN_bytes = 0;
    }

    void free_host() {
        for (int i = 0; i < 2; ++i) {
            const sycl::context sctx = ((ggml_backend_sycl_context *) backends[i]->context)->stream()->get_context();
            if (host_out[i]) { sycl::free(host_out[i], sctx); host_out[i] = nullptr; }
            if (host_in[i])  { sycl::free(host_in[i],  sctx); host_in[i]  = nullptr; }
        }
        host_bytes = 0;
    }
};

// dst0 <- src1 and dst1 <- src0 through pinned host memory.
static void ggml_sycl_comm_exchange_fast(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                         void * dst0, const void * src1, void * dst1, const void * src0,
                                         size_t nbytes) {

    // Increases Linux tensor split prompt eval speeds on par with layer split speeds
    // Reallocate host buffers if they are too small
    if (comm->host_bytes < nbytes) {
        q0->wait();
        q1->wait();
        comm->free_host();
        comm->host_out[0] = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_out[1] = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());

        GGML_ASSERT(comm->host_out[0] && comm->host_out[1]);
        comm->host_bytes = nbytes;
    }

    // Step 1: Concurrently copy from GPUs into host buffers (Asynchronous)
    sycl::event e_d2h_0 = q0->memcpy(comm->host_out[0], src0, nbytes);
    sycl::event e_d2h_1 = q1->memcpy(comm->host_out[1], src1, nbytes);

    // Step 2: Asynchronous Barrier Interlocking (NO HOST BLOCKING), wait() causes MTP conflicts
    q0->ext_oneapi_submit_barrier({e_d2h_1}); // q0 waits for q1's device-to-host copy
    q1->ext_oneapi_submit_barrier({e_d2h_0}); // q1 waits for q0's device-to-host copy

    // Step 3: Cross-upload directly from the opposing host buffer.
    sycl::event e_h2d_0 = q0->memcpy(dst0, comm->host_out[1], nbytes); // q0 pulls from host_out[1]
    sycl::event e_h2d_1 = q1->memcpy(dst1, comm->host_out[0], nbytes); // q1 pulls from host_out[0]

    // Step 4: Finalize the exchange before returning to host code
    e_h2d_0.wait();
    e_h2d_1.wait();
}

// dst0 <- src1 and dst1 <- src0 through pinned host memory, with a single host wait
static void ggml_sycl_comm_exchange(ggml_backend_sycl_comm_context * comm, queue_ptr q0, queue_ptr q1,
                                    void * dst0, const void * src1, void * dst1, const void * src0,
                                    size_t nbytes) {
    if (comm->host_bytes < nbytes) {
        q0->wait();
        q1->wait();
        comm->free_host();
        comm->host_out[0] = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_in[0]  = sycl::malloc_host<uint8_t>(nbytes, q0->get_context());
        comm->host_out[1] = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
        comm->host_in[1]  = sycl::malloc_host<uint8_t>(nbytes, q1->get_context());
        GGML_ASSERT(comm->host_out[0] && comm->host_in[0] && comm->host_out[1] && comm->host_in[1]);
        comm->host_bytes = nbytes;
    }

    sycl::event e0 = q0->memcpy(comm->host_out[0], src0, nbytes);
    sycl::event e1 = q1->memcpy(comm->host_out[1], src1, nbytes);
    e0.wait();
    e1.wait();
    std::memcpy(comm->host_in[0], comm->host_out[1], nbytes);
    std::memcpy(comm->host_in[1], comm->host_out[0], nbytes);
    q0->memcpy(dst0, comm->host_in[0], nbytes);
    q1->memcpy(dst1, comm->host_in[1], nbytes);
}

// N >= 3 allreduce, staged through pinned host memory (the devices are in separate SYCL contexts, so a
// direct peer copy is not possible, the same reason the N=2 path stages through the host):
//   1. every device copies its partial to its own pinned host buffer (all devices in parallel),
//   2. the host sums the partials in FP32, skipping devices whose slice was disabled (no COMPUTE flag,
//      stale data; the meta-backend fallback zero-fills those instead),
//   3. the total is written back into every device's tensor.
// Without this, N >= 3 used the meta-backend's generic butterfly fallback, which on SYCL was very slow
// and hung at long context (tested on 3x Arc A770).
// D3 diagnostics (GGML_SYCL_TP_ALLREDUCE_STATS=1 / GGML_SYCL_TP_ALLREDUCE_SKIP=1)
struct ggml_sycl_tp_stats {
    std::atomic<int64_t> calls{0}, ns_total{0}, ns_wait{0}, ns_sum{0}, bytes{0};
    void print(const char * when) {
        const int64_t c = calls.load();
        if (c == 0) {
            return;
        }
        fprintf(stderr, "[sycl-tp-stats %s] calls=%lld avg_total=%.1f us avg_wait_d2h=%.1f us avg_host_sum=%.1f us avg_bytes=%lld\n",
                when, (long long) c, ns_total.load() / 1e3 / c, ns_wait.load() / 1e3 / c, ns_sum.load() / 1e3 / c,
                (long long) (bytes.load() / c));
    }
};
static ggml_sycl_tp_stats g_sycl_tp_stats;
static bool ggml_sycl_tp_stats_on() {
    static const bool on = [] { const char * e = getenv("GGML_SYCL_TP_ALLREDUCE_STATS"); return e && atoi(e) != 0; }();
    return on;
}
static bool ggml_sycl_tp_skip() {
    static const bool on = [] { const char * e = getenv("GGML_SYCL_TP_ALLREDUCE_SKIP"); return e && atoi(e) != 0; }();
    return on;
}
struct ggml_sycl_tp_timer {
    std::chrono::steady_clock::time_point t0 = std::chrono::steady_clock::now();
    int64_t nbytes = 0;
    ~ggml_sycl_tp_timer() {
        if (!ggml_sycl_tp_stats_on()) {
            return;
        }
        g_sycl_tp_stats.ns_total += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
        g_sycl_tp_stats.bytes += nbytes;
        if (++g_sycl_tp_stats.calls % 4096 == 0) {
            g_sycl_tp_stats.print("running");
        }
    }
};

static bool ggml_sycl_comm_allreduce_n(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    static const bool enabled = [] {
        const char * e = getenv("GGML_SYCL_TP_ALLREDUCE_N");
        return e == nullptr || atoi(e) != 0;
    }();
    if (!enabled) {
        return false;
    }

    const size_t    n     = comm->backends.size();
    const ggml_type type  = tensors[0]->type;
    if (type != GGML_TYPE_F32 && type != GGML_TYPE_F16) {
        return false;
    }
    const int64_t nelem = ggml_nelements(tensors[0]);
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != type || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != nelem) {
            return false;
        }
    }
    if (nelem == 0) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);

    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }

    if (comm->hostN_bytes < nbytes) {
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
        }
        comm->free_hostN();
        comm->hostN.assign(n, nullptr);
        for (size_t i = 0; i < n; ++i) {
            comm->hostN[i] = sycl::malloc_host<uint8_t>(nbytes, q[i]->get_context());
            GGML_ASSERT(comm->hostN[i]);
        }
        comm->hostN_bytes = nbytes;
    }

    // 1. device partials -> pinned host (in-order queues: this runs after the kernels that produced them)
    std::vector<sycl::event> ev(n);
    for (size_t i = 0; i < n; ++i) {
        ev[i] = q[i]->memcpy(comm->hostN[i], tensors[i]->data, nbytes);
    }
    const auto t_wait0 = std::chrono::steady_clock::now();
    for (auto & e : ev) {
        e.wait();
    }
    const auto t_wait1 = std::chrono::steady_clock::now();
    if (ggml_sycl_tp_stats_on()) {
        g_sycl_tp_stats.ns_wait += std::chrono::duration_cast<std::chrono::nanoseconds>(t_wait1 - t_wait0).count();
    }

    // 2+3. fused host pass: sum element k over the active devices in FP32 and write the total straight into
    //      every device's host buffer; large tensors (prompt batches) are split across threads.
    std::vector<int> active;
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            active.push_back((int) i);
        }
    }
    uint8_t * const * hb = comm->hostN.data();
    auto reduce_range = [&](int64_t k0, int64_t k1) {
        if (type == GGML_TYPE_F32) {
            for (int64_t k = k0; k < k1; ++k) {
                float acc = 0.0f;
                for (int i : active) {
                    acc += ((const float *) hb[i])[k];
                }
                for (size_t i = 0; i < n; ++i) {
                    ((float *) hb[i])[k] = acc;
                }
            }
        } else {
            for (int64_t k = k0; k < k1; ++k) {
                float acc = 0.0f;
                for (int i : active) {
                    acc += (float) ((const sycl::half *) hb[i])[k];
                }
                const sycl::half h = (sycl::half) acc;
                for (size_t i = 0; i < n; ++i) {
                    ((sycl::half *) hb[i])[k] = h;
                }
            }
        }
    };
    static const int n_threads = [] {
        const char * e = getenv("GGML_SYCL_TP_ALLREDUCE_THREADS");
        return e ? std::max(1, atoi(e)) : 8;
    }();
    constexpr int64_t MT_MIN_NELEM = 1 << 18; // below this, thread start-up costs more than it saves
    if (n_threads > 1 && nelem >= MT_MIN_NELEM) {
        std::vector<std::thread> workers;
        const int64_t chunk = (nelem + n_threads - 1) / n_threads;
        for (int t = 1; t < n_threads; ++t) {
            const int64_t k0 = t * chunk, k1 = std::min(nelem, k0 + chunk);
            if (k0 < k1) {
                workers.emplace_back(reduce_range, k0, k1);
            }
        }
        reduce_range(0, std::min(nelem, chunk));
        for (auto & w : workers) {
            w.join();
        }
    } else {
        reduce_range(0, nelem);
    }

    if (ggml_sycl_tp_stats_on()) {
        g_sycl_tp_stats.ns_sum += std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t_wait1).count();
    }

    // 4. total -> every device (the host buffer is not touched again until this copy has finished:
    //    the next call first waits for a device->host copy queued after it on the same in-order queue)
    for (size_t i = 0; i < n; ++i) {
        q[i]->memcpy(tensors[i]->data, comm->hostN[i], nbytes);
    }
    return true;
}

// Direct all-reduce (see the v4 notes at the top of the tensor-parallel section): peer copies + local add,
// ordered with events only (the host never waits).
template <typename T>
static sycl::event ggml_sycl_tp_direct_add(queue_ptr q, const std::vector<sycl::event> & deps, T * out, const T * scr,
                                           int64_t nelem, const int * slots, int n_slots, bool self_active) {
    std::array<int, 16> sl{};
    for (int s = 0; s < n_slots; ++s) {
        sl[s] = slots[s];
    }
    return q->submit([&](sycl::handler & h) {
        h.depends_on(deps);
        h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> k) {
            float acc = self_active ? (float) out[k] : 0.0f;
            for (int s = 0; s < n_slots; ++s) {
                acc += (float) scr[(int64_t) sl[s] * nelem + k];
            }
            out[k] = (T) acc;
        });
    });
}

static bool ggml_sycl_comm_allreduce_direct(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    const size_t    n    = comm->backends.size();
    const ggml_type type = tensors[0]->type;
    if (n > 16 || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16)) {
        return false;
    }
    const int64_t nelem = ggml_nelements(tensors[0]);
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != type || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != nelem) {
            return false;
        }
    }
    if (nelem == 0) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);

    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }
    if (comm->scr_bytes < (n - 1) * nbytes) {
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
        }
        comm->free_direct();
        comm->scr.assign(n, nullptr);
        for (size_t i = 0; i < n; ++i) {
            comm->scr[i] = sycl::malloc_device((n - 1) * nbytes, *q[i]);
            GGML_ASSERT(comm->scr[i]);
        }
        comm->scr_bytes = (n - 1) * nbytes;
        comm->last_add.assign(n, sycl::event());
    }

    // slot of source j in device i's scratch
    auto slot_of = [](size_t j, size_t i) { return (int) (j < i ? j : j - 1); };
    std::vector<bool> active(n);
    for (size_t j = 0; j < n; ++j) {
        active[j] = (tensors[j]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // 1. peer pushes: device j -> scratch slot on every other device i
    std::vector<std::vector<sycl::event>> incoming(n);
    for (size_t j = 0; j < n; ++j) {
        if (!active[j]) {
            continue; // stale data on a disabled slice contributes nothing
        }
        for (size_t i = 0; i < n; ++i) {
            if (i == j) {
                continue;
            }
            void * dst = (char *) comm->scr[i] + (size_t) slot_of(j, i) * nbytes;
            const void * srcp = tensors[j]->data;
            const sycl::event prev = comm->last_add[i];
            incoming[i].push_back(q[j]->submit([&](sycl::handler & h) {
                h.depends_on(prev);
                h.memcpy(dst, srcp, nbytes);
            }));
        }
    }

    // 2. local adds
    for (size_t i = 0; i < n; ++i) {
        int slots[16];
        int n_slots = 0;
        for (size_t j = 0; j < n; ++j) {
            if (j != i && active[j]) {
                slots[n_slots++] = slot_of(j, i);
            }
        }
        if (type == GGML_TYPE_F32) {
            comm->last_add[i] = ggml_sycl_tp_direct_add<float>(q[i], incoming[i], (float *) tensors[i]->data,
                                                               (const float *) comm->scr[i], nelem, slots, n_slots, active[i]);
        } else {
            comm->last_add[i] = ggml_sycl_tp_direct_add<sycl::half>(q[i], incoming[i], (sycl::half *) tensors[i]->data,
                                                                    (const sycl::half *) comm->scr[i], nelem, slots, n_slots, active[i]);
        }
    }
    return true;
}

static bool ggml_sycl_comm_allreduce_hostev(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    const size_t    n    = comm->backends.size();
    const ggml_type type = tensors[0]->type;
    if (n > 16 || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16)) {
        return false;
    }
    const int64_t nelem = ggml_nelements(tensors[0]);
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != type || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != nelem) {
            return false;
        }
    }
    if (nelem == 0) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);
    static const size_t small_max = [] {
        const char * e = getenv("GGML_SYCL_TP_HOSTEV_SMALL");
        return e ? (size_t) atoll(e) : (size_t) 262144;
    }();
    const bool small = nbytes <= small_max;
    // v6: large all-reduces (prompt batches) go to the host-staged multi-threaded path, which measured faster
    // there (446 vs 292 t/s pp512 on 3x A770); GGML_SYCL_TP_HOSTEV_LARGE=1 keeps them in host-event mode.
    static const bool hostev_large = [] {
        const char * e = getenv("GGML_SYCL_TP_HOSTEV_LARGE");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!small && !hostev_large) {
        return false;
    }

    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }
    const bool need_host = comm->hev_host_bytes < n * nbytes;
    const bool need_scr  = !small && comm->scr_bytes < (n - 1) * nbytes;
    if (need_host || need_scr || comm->last_add.size() != n) {
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
        }
        if (need_host) {
            comm->free_hostev();
            comm->hev_host = sycl::malloc_host<uint8_t>(n * nbytes, q[0]->get_context());
            GGML_ASSERT(comm->hev_host);
            comm->hev_host_bytes = n * nbytes;
        }
        if (need_scr) {
            comm->free_direct();
            comm->scr.assign(n, nullptr);
            for (size_t i = 0; i < n; ++i) {
                comm->scr[i] = sycl::malloc_device((n - 1) * nbytes, *q[i]);
                GGML_ASSERT(comm->scr[i]);
            }
            comm->scr_bytes = (n - 1) * nbytes;
        }
        comm->last_add.assign(n, sycl::event());
    }

    std::vector<bool> active(n);
    for (size_t j = 0; j < n; ++j) {
        active[j] = (tensors[j]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }
    uint8_t * H = comm->hev_host;

    // 1. device j -> host slot j, after every device's previous all-reduce is done with the host buffer
    std::vector<sycl::event> out_ev(n);
    const std::vector<sycl::event> prev_all = comm->last_add;
    for (size_t j = 0; j < n; ++j) {
        if (!active[j]) {
            continue;
        }
        void * dst = H + j * nbytes;
        const void * srcp = tensors[j]->data;
        out_ev[j] = q[j]->submit([&](sycl::handler & h) {
            h.depends_on(prev_all);
            h.memcpy(dst, srcp, nbytes);
        });
    }

    // 2. every device sums the other slots into its own tensor
    for (size_t i = 0; i < n; ++i) {
        std::vector<sycl::event> deps;
        int others[16];
        int n_others = 0;
        for (size_t j = 0; j < n; ++j) {
            if (j != i && active[j]) {
                deps.push_back(out_ev[j]);
                others[n_others++] = (int) j;
            }
        }
        if (small) {
            // 2a. one kernel reading host memory directly
            std::array<int, 16> oj{};
            for (int s2 = 0; s2 < n_others; ++s2) {
                oj[s2] = others[s2];
            }
            const bool self_active = active[i];
            const int  no = n_others;
            if (type == GGML_TYPE_F32) {
                float * out = (float *) tensors[i]->data;
                const float * hf = (const float *) H;
                comm->last_add[i] = q[i]->submit([&](sycl::handler & h) {
                    h.depends_on(deps);
                    h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> k) {
                        float acc = self_active ? out[k] : 0.0f;
                        for (int s2 = 0; s2 < no; ++s2) {
                            acc += hf[(int64_t) oj[s2] * nelem + k];
                        }
                        out[k] = acc;
                    });
                });
            } else {
                sycl::half * out = (sycl::half *) tensors[i]->data;
                const sycl::half * hh = (const sycl::half *) H;
                comm->last_add[i] = q[i]->submit([&](sycl::handler & h) {
                    h.depends_on(deps);
                    h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> k) {
                        float acc = self_active ? (float) out[k] : 0.0f;
                        for (int s2 = 0; s2 < no; ++s2) {
                            acc += (float) hh[(int64_t) oj[s2] * nelem + k];
                        }
                        out[k] = (sycl::half) acc;
                    });
                });
            }
        } else {
            // 2b. host -> local scratch copies, then a local add (reuses the v4 add kernel)
            std::vector<sycl::event> cps;
            int slots[16];
            for (int s2 = 0; s2 < n_others; ++s2) {
                void * dst = (char *) comm->scr[i] + (size_t) s2 * nbytes;
                const void * srcp = H + (size_t) others[s2] * nbytes;
                const sycl::event dep = out_ev[others[s2]];
                cps.push_back(q[i]->submit([&](sycl::handler & h) {
                    h.depends_on(dep);
                    h.memcpy(dst, srcp, nbytes);
                }));
                slots[s2] = s2;
            }
            if (type == GGML_TYPE_F32) {
                comm->last_add[i] = ggml_sycl_tp_direct_add<float>(q[i], cps, (float *) tensors[i]->data,
                                                                   (const float *) comm->scr[i], nelem, slots, n_others, active[i]);
            } else {
                comm->last_add[i] = ggml_sycl_tp_direct_add<sycl::half>(q[i], cps, (sycl::half *) tensors[i]->data,
                                                                        (const sycl::half *) comm->scr[i], nelem, slots, n_others, active[i]);
            }
        }
    }
    return true;
}

static bool ggml_sycl_comm_allreduce_ring(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    const size_t    n    = comm->backends.size();
    const ggml_type type = tensors[0]->type;
    if (n < 3 || n > 16 || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16)) {
        return false;
    }
    const int64_t nelem = ggml_nelements(tensors[0]);
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != type || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != nelem) {
            return false;
        }
    }
    if (nelem == 0) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);

    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }
    if (comm->scr_bytes < (n - 1) * nbytes || comm->last_add.size() != n) {
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
        }
        if (comm->scr_bytes < (n - 1) * nbytes) {
            comm->free_direct();
            comm->scr.assign(n, nullptr);
            for (size_t i = 0; i < n; ++i) {
                comm->scr[i] = sycl::malloc_device((n - 1) * nbytes, *q[i]);
                GGML_ASSERT(comm->scr[i]);
            }
            comm->scr_bytes = (n - 1) * nbytes;
        }
        comm->last_add.assign(n, sycl::event());
    }

    auto slot_of = [](size_t origin, size_t holder) { return (int) (origin < holder ? origin : origin - 1); };
    auto slot_ptr = [&](size_t holder, size_t origin) { return (char *) comm->scr[holder] + (size_t) slot_of(origin, holder) * nbytes; };
    std::vector<bool> active(n);
    for (size_t j = 0; j < n; ++j) {
        active[j] = (tensors[j]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }

    // arrived[i]: event of the copy that delivered data to device i in the previous step
    std::vector<sycl::event> arrived(n);
    std::vector<std::vector<sycl::event>> incoming(n);
    const std::vector<sycl::event> prev_add = comm->last_add;
    for (size_t step = 1; step < n; ++step) {
        std::vector<sycl::event> delivered(n);
        for (size_t j = 0; j < n; ++j) {
            const size_t next   = (j + 1) % n;
            const size_t origin = (j + n - (step - 1)) % n;
            const void * srcp = step == 1 ? tensors[j]->data : (const void *) slot_ptr(j, origin);
            void *       dst  = slot_ptr(next, origin);
            std::vector<sycl::event> deps = { prev_add[next] };
            if (step > 1) {
                deps.push_back(arrived[j]);
            }
            delivered[next] = q[j]->submit([&](sycl::handler & h) {
                h.depends_on(deps);
                h.memcpy(dst, srcp, nbytes);
            });
            incoming[next].push_back(delivered[next]);
        }
        arrived = delivered;
    }

    for (size_t i = 0; i < n; ++i) {
        int slots[16];
        int n_slots = 0;
        for (size_t o = 0; o < n; ++o) {
            if (o != i && active[o]) {
                slots[n_slots++] = slot_of(o, i);
            }
        }
        if (type == GGML_TYPE_F32) {
            comm->last_add[i] = ggml_sycl_tp_direct_add<float>(q[i], incoming[i], (float *) tensors[i]->data,
                                                               (const float *) comm->scr[i], nelem, slots, n_slots, active[i]);
        } else {
            comm->last_add[i] = ggml_sycl_tp_direct_add<sycl::half>(q[i], incoming[i], (sycl::half *) tensors[i]->data,
                                                                    (const sycl::half *) comm->scr[i], nelem, slots, n_slots, active[i]);
        }
    }
    return true;
}


// fa27-up16 all-reduce mirror registry: one entry per card, set by ggml_backend_sycl_comm_allreduce_prepare on the
// main thread before a segment is submitted and cleared by the all-reduce. The MUL_MAT op that computes an announced
// node opens a scope on its submission thread (ggml_sycl_tp_mirror_begin); inside it the kernels that can write a
// second destination ask for it with ggml_sycl_tp_mirror_take. Matching is by node, not by address: the graph
// allocator reuses addresses within a segment.
struct ggml_sycl_tp_mirror_entry {
    std::atomic<const ggml_tensor *> node{ nullptr };   // the announced tensor
    size_t                           nbytes = 0;
    uint8_t *                        host   = nullptr;  // this card's host slot
    std::atomic<size_t>              done{ 0 };         // bytes the matmul kernels mirrored
};
static ggml_sycl_tp_mirror_entry g_sycl_tp_mirror[16];
static std::atomic<int>          g_sycl_tp_mirror_n{ 0 };
static thread_local struct {
    ggml_sycl_tp_mirror_entry * e    = nullptr;
    const uint8_t *             base = nullptr;
} t_sycl_tp_mirror;

void ggml_sycl_tp_mirror_begin(const struct ggml_tensor * node, const void * dst_data) {
    t_sycl_tp_mirror.e = nullptr;
    const int n = g_sycl_tp_mirror_n.load(std::memory_order_acquire);
    for (int j = 0; j < n; ++j) {
        if (g_sycl_tp_mirror[j].node.load(std::memory_order_acquire) == node) {
            t_sycl_tp_mirror.e    = &g_sycl_tp_mirror[j];
            t_sycl_tp_mirror.base = (const uint8_t *) dst_data;
            return;
        }
    }
}

void ggml_sycl_tp_mirror_end() {
    t_sycl_tp_mirror.e = nullptr;
}

float * ggml_sycl_tp_mirror_take(const float * dst, size_t nbytes) {
    ggml_sycl_tp_mirror_entry * e = t_sycl_tp_mirror.e;
    if (e == nullptr) {
        return nullptr;
    }
    const uint8_t * b = t_sycl_tp_mirror.base;
    const uint8_t * d = (const uint8_t *) dst;
    if (d < b || d + nbytes > b + e->nbytes) {
        return nullptr;
    }
    e->done.fetch_add(nbytes, std::memory_order_relaxed);
    return (float *) (e->host + (d - b));
}

static bool ggml_sycl_tp_mirror_enabled() {
    static const bool v = [] { const char * e = getenv("GGML_SYCL_TP_MIRROR"); return e && atoi(e) != 0; }();
    return v;
}

// v11 small all-reduce: device -> host slot copies (no deps), host waits, add kernels read host slots (no deps)
static bool ggml_sycl_comm_native_init(ggml_backend_sycl_comm_context * comm) {
    const size_t n = comm->backends.size();
    std::vector<ze_device_handle_t> zdev(n);
    ze_context_handle_t zctx = nullptr;
    try {
        for (size_t i = 0; i < n; ++i) {
            queue_ptr q = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
            if (q->get_backend() != sycl::backend::ext_oneapi_level_zero) {
                return false;
            }
            auto nat = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*q);
            if (!std::holds_alternative<ze_command_list_handle_t>(nat)) {
                fprintf(stderr, "[sycl-tp] native sync: queue %zu is not an immediate command list (needs SYCL_UR_USE_LEVEL_ZERO_V2=1)\n", i);
                return false;
            }
            comm->nat_cl.push_back(std::get<ze_command_list_handle_t>(nat));
            zdev[i] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q->get_device());
            ze_context_handle_t c = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q->get_context());
            if (i > 0 && c != zctx) {
                fprintf(stderr, "[sycl-tp] native sync: devices are in different contexts (needs GGML_SYCL_SHARED_CONTEXT=1)\n");
                return false;
            }
            zctx = c;
        }
    } catch (const sycl::exception & e) {
        fprintf(stderr, "[sycl-tp] native sync: interop failed: %s\n", e.what());
        return false;
    }
    comm->nat_slots = [] {
        const char * e = getenv("GGML_SYCL_TP_NATIVE_SLOTS");
        const int k = e ? atoi(e) : 64;
        return k < 2 ? 2 : (k > 1024 ? 1024 : k);
    }();
    const size_t K = (size_t) comm->nat_slots;
    ze_event_pool_desc_t pd = { ZE_STRUCTURE_TYPE_EVENT_POOL_DESC };
    pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pd.count = (uint32_t) (2 * K * n);   // v12c: the copy-done events, then the add-done events
    if (zeEventPoolCreate(zctx, &pd, (uint32_t) n, zdev.data(), &comm->nat_pool) != ZE_RESULT_SUCCESS) {
        return false;
    }
    comm->nat_ev.assign(K * n, nullptr);
    comm->nat_done.assign(K * n, nullptr);
    comm->nat_used.assign(K, 0);
    for (size_t k = 0; k < 2 * K * n; ++k) {
        ze_event_desc_t ed = { ZE_STRUCTURE_TYPE_EVENT_DESC };
        ed.index  = (uint32_t) k;
        ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        ed.wait   = ZE_EVENT_SCOPE_FLAG_HOST;
        ze_event_handle_t * dst = k < K * n ? &comm->nat_ev[k] : &comm->nat_done[k - K * n];
        if (zeEventCreate(comm->nat_pool, &ed, dst) != ZE_RESULT_SUCCESS) {
            return false;
        }
    }
    fprintf(stderr, "[sycl-tp] all-reduce: NATIVE Level Zero GPU-to-GPU waits for small tensors (v12b, %zu-call epochs), %zu GPUs\n", K, n);
    return true;
}

// v12 small all-reduce: like v11's hostwait, but devices wait on each other with native L0 events, never the host.
// Part 1 (ggml_sycl_comm_native_slot): the checks and the slot; false = this path does not take the tensors, *empty =
// nothing to reduce. Part 2 (ggml_sycl_comm_allreduce_native): the kernels. fa27-up16 calls part 1 early for the mirror.
static bool ggml_sycl_comm_native_slot(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors, size_t * k_out,
                                       bool * empty) {
    *empty = false;
    static const bool enabled = [] { const char * e = getenv("GGML_SYCL_TP_NATIVE"); return e && atoi(e) != 0; }();
    if (!enabled || comm->nat_state < 0) {
        return false;
    }
    const size_t    n    = comm->backends.size();
    const ggml_type type = tensors[0]->type;
    if (n > 16 || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16)) {
        return false;
    }
    const int64_t nelem = ggml_nelements(tensors[0]);
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != type || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != nelem) {
            return false;
        }
        // the reuse argument needs every device to take part in every call
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
    }
    if (nelem == 0) {
        *empty = true;
        return true;
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);
    static const size_t small_max = [] {
        const char * e = getenv("GGML_SYCL_TP_HOSTEV_SMALL");
        return e ? (size_t) atoll(e) : (size_t) 262144;
    }();
    if (nbytes > small_max) {
        return false;
    }
    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }
    if (comm->nat_state == 0) {
        comm->nat_state = ggml_sycl_comm_native_init(comm) ? 1 : -1;
        if (comm->nat_state < 0) {
            return false;
        }
    }
    const size_t K = (size_t) comm->nat_slots;
    // slots are sized for the largest small tensor (small_max), so one buffer serves every call
    const size_t slot_bytes = GGML_PAD(small_max, 256);
    const bool   realloc    = comm->nat_host_bytes < K * n * slot_bytes;
    static const bool ring = [] { const char * e = getenv("GGML_SYCL_TP_NATIVE_RING"); return e == nullptr || atoi(e) != 0; }();
    if (ring && !realloc && comm->nat_idx >= comm->nat_slots) {
        comm->nat_idx = 0;   // v12c: wrap without draining; each slot is recycled below
    }
    if (realloc || comm->nat_idx >= comm->nat_slots) {
        // epoch wrap (or first use): drain every queue, then no event can still be waited on or signaled
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
        }
        if (realloc) {
            if (comm->nat_host) {
                sycl::free(comm->nat_host, q[0]->get_context());
            }
            comm->nat_host = sycl::malloc_host<uint8_t>(K * n * slot_bytes, q[0]->get_context());
            GGML_ASSERT(comm->nat_host);
            comm->nat_host_bytes = K * n * slot_bytes;
        }
        for (auto e : comm->nat_ev) {
            if (zeEventHostReset(e) != ZE_RESULT_SUCCESS) {
                GGML_ABORT("[sycl-tp] native sync: event host reset failed");
            }
        }
        for (auto e : comm->nat_done) {
            if (zeEventHostReset(e) != ZE_RESULT_SUCCESS) {
                GGML_ABORT("[sycl-tp] native sync: event host reset failed");
            }
        }
        std::fill(comm->nat_used.begin(), comm->nat_used.end(), 0);
        comm->nat_idx = 0;
    }
    const size_t k = (size_t) comm->nat_idx++;
    ze_event_handle_t * E = comm->nat_ev.data() + k * n;
    ze_event_handle_t * D = comm->nat_done.data() + k * n;
    if (comm->nat_used[k]) {
        // v12c: slot k's previous use is over once every device's add of it has run (each add follows that device's
        // wait on the other devices' copy events, so those waits are over too): its buffer and events can be reused
        for (size_t j = 0; j < n; ++j) {
            if (zeEventHostSynchronize(D[j], UINT64_MAX) != ZE_RESULT_SUCCESS) {
                GGML_ABORT("[sycl-tp] native sync: waiting for a slot failed");
            }
        }
        for (size_t j = 0; j < n; ++j) {
            if (zeEventHostReset(E[j]) != ZE_RESULT_SUCCESS || zeEventHostReset(D[j]) != ZE_RESULT_SUCCESS) {
                GGML_ABORT("[sycl-tp] native sync: event host reset failed");
            }
        }
    }
    comm->nat_used[k] = 1;
    *k_out = k;
    return true;
}

static size_t ggml_sycl_comm_native_slot_bytes() {
    static const size_t small_max = [] {
        const char * e = getenv("GGML_SYCL_TP_HOSTEV_SMALL");
        return e ? (size_t) atoll(e) : (size_t) 262144;
    }();
    return GGML_PAD(small_max, 256);
}

static bool ggml_sycl_comm_allreduce_native(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    const size_t n = comm->backends.size();
    size_t       k = 0;
    bool         mirrored[16] = {};
    if (comm->prep_valid) {
        // announced before the segment was submitted: the slot is reserved, the matmul kernels may have filled it
        for (size_t j = 0; j < n; ++j) {
            if (tensors[j]->data != comm->prep_data[j]) {
                GGML_ABORT("[sycl-tp] mirror: the all-reduce is not the announced one");
            }
            auto & e = g_sycl_tp_mirror[j];
            mirrored[j] = e.done.load(std::memory_order_relaxed) == e.nbytes;
            e.node.store(nullptr, std::memory_order_release);
        }
        k = comm->prep_k;
        comm->prep_valid = false;
    } else {
        bool empty = false;
        if (!ggml_sycl_comm_native_slot(comm, tensors, &k, &empty)) {
            return false;
        }
        if (empty) {
            return true;
        }
    }
    const ggml_type type       = tensors[0]->type;
    const int64_t   nelem      = ggml_nelements(tensors[0]);
    const size_t    slot_bytes = ggml_sycl_comm_native_slot_bytes();
    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }
    uint8_t *    H = comm->nat_host + k * n * slot_bytes;
    ze_event_handle_t * E = comm->nat_ev.data() + k * n;
    ze_event_handle_t * D = comm->nat_done.data() + k * n;

    // every device: (reset its event of this parity,) copy its partial into its host slot, signal
    for (size_t j = 0; j < n; ++j) {
        // a kernel, not memcpy: the v2 adapter may route memcpy to a copy-engine list, and the native signal below
        // goes on the compute list under the queue, so it must follow work that runs on that list
        static const int ar_exp_a = [] { const char * e = getenv("GGML_SYCL_TP_AR_EXP"); return e ? atoi(e) : 0; }();
        static const int64_t tp_f16_min = [] { const char * e = getenv("GGML_SYCL_TP_F16"); return e ? atoll(e) : 0; }();
        const bool tp_f16 = tp_f16_min > 0 && type == GGML_TYPE_F32 && (int64_t) ggml_nbytes(tensors[j]) >= tp_f16_min;
        static const bool tp_f16_stats = [] { const char * e = getenv("GGML_SYCL_TP_F16_STATS"); return e && atoi(e) != 0; }();
        if (tp_f16_stats && j == 0 && type == GGML_TYPE_F32) {
            static float  seen_max = 0.0f;
            static size_t seen_n   = 0;
            const float * src = (const float *) tensors[0]->data;
            float         mx  = 0.0f;
            {
                sycl::buffer<float, 1> mb(&mx, sycl::range<1>(1));
                q[0]->submit([&](sycl::handler & cgh) {
                    auto red = sycl::reduction(mb, cgh, sycl::maximum<float>());
                    cgh.parallel_for(sycl::range<1>(nelem), red, [=](sycl::id<1> k, auto & m) { m.combine(sycl::fabs(src[k])); });
                });
            }
            seen_n++;
            if (mx > seen_max * 1.25f || seen_n % 5000 == 0) {
                seen_max = std::max(seen_max, mx);
                fprintf(stderr, "[sycl-tp] f16 stats: reduction %zu, %lld elements, max |partial| %.4g (largest so far %.4g)\n",
                        seen_n, (long long) nelem, (double) mx, (double) seen_max);
            }
        }
        static const int tp_copy = [] { const char * e = getenv("GGML_SYCL_TP_COPY"); return e ? atoi(e) : 0; }();
        static const int64_t tp_copy_min = [] { const char * e = getenv("GGML_SYCL_TP_COPY_MIN"); return e ? atoll(e) : 1048576; }();
        const int64_t nbytes_j = (int64_t) ggml_nbytes(tensors[j]);
        if (mirrored[j] || ar_exp_a == 3) {
            // fa27-up16: this card's matmul kernels wrote the partial into the host slot themselves
        } else if (tp_f16) {
            if (comm->f16_flag == nullptr) {
                comm->f16_flag = sycl::malloc_host<int>(16, q[0]->get_context());
                GGML_ASSERT(comm->f16_flag);
                for (int f = 0; f < 16; ++f) {
                    comm->f16_flag[f] = 0;
                }
            }
            if (comm->f16_flag[j] != 0) {
                // set by an earlier reduction's kernel; a late report is enough, the values were clamped
                static size_t n_over = 0;
                fprintf(stderr, "[sycl-tp] f16 payload OVERFLOW on card %zu (%zu so far): a partial beyond +-65504 was clamped\n",
                        j, ++n_over);
                comm->f16_flag[j] = 0;
            }
            const float * src  = (const float *) tensors[j]->data;
            sycl::half *  dstp = (sycl::half *) (H + j * slot_bytes);
            int *         flag = comm->f16_flag + j;
            q[j]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> k) {
                float v = src[k];
                if (sycl::fabs(v) > 65504.0f) {
                    v     = v > 0.0f ? 65504.0f : -65504.0f;
                    *flag = 1;
                }
                dstp[k] = (sycl::half) v;
            });
        } else if (tp_copy == 1 && nbytes_j >= tp_copy_min) {
            // the driver's copy, appended to the same in-order list as the kernels and the signal below
            if (zeCommandListAppendMemoryCopy(comm->nat_cl[j], H + j * slot_bytes, tensors[j]->data, (size_t) nbytes_j,
                                              nullptr, 0, nullptr) != ZE_RESULT_SUCCESS) {
                GGML_ABORT("[sycl-tp] native sync: memory copy failed");
            }
        } else if (tp_copy == 2 && nbytes_j >= tp_copy_min && nbytes_j % 64 == 0) {
            const sycl::vec<int, 16> * src = (const sycl::vec<int, 16> *) tensors[j]->data;
            sycl::vec<int, 16> *       dstp = (sycl::vec<int, 16> *) (H + j * slot_bytes);
            q[j]->parallel_for(sycl::range<1>((size_t) nbytes_j / 64), [=](sycl::id<1> k) { dstp[k] = src[k]; });
        } else if (type == GGML_TYPE_F32) {
            const float * src = (const float *) tensors[j]->data;
            float *       dstp = (float *) (H + j * slot_bytes);
            q[j]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> k) { dstp[k] = src[k]; });
        } else {
            const sycl::half * src = (const sycl::half *) tensors[j]->data;
            sycl::half *       dstp = (sycl::half *) (H + j * slot_bytes);
            q[j]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> k) { dstp[k] = src[k]; });
        }
        if (zeCommandListAppendSignalEvent(comm->nat_cl[j], E[j]) != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] native sync: signal failed");
        }
    }
    // every device: wait for the others' copies (on the GPU), then add their slots
    for (size_t i = 0; i < n; ++i) {
        ze_event_handle_t w[16];
        int nw = 0;
        std::array<int, 16> oj{};
        int no = 0;
        for (size_t j = 0; j < n; ++j) {
            if (j != i) {
                w[nw++]   = E[j];
                oj[no++]  = (int) j;
            }
        }
        if (zeCommandListAppendWaitOnEvents(comm->nat_cl[i], (uint32_t) nw, w) != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] native sync: wait failed");
        }
        static const int ar_exp_b = [] { const char * e = getenv("GGML_SYCL_TP_AR_EXP"); return e ? atoi(e) : 0; }();
        if (ar_exp_b == 1) {
            no = 0;
        } else if (ar_exp_b == 2 && no > 1) {
            no = 1;
        }
        static const int64_t tp_f16_min_b = [] { const char * e = getenv("GGML_SYCL_TP_F16"); return e ? atoll(e) : 0; }();
        if (tp_f16_min_b > 0 && type == GGML_TYPE_F32 && (int64_t) ggml_nbytes(tensors[i]) >= tp_f16_min_b) {
            // f16 payload: the card's own partial is rounded the same way, so every card computes the same sum
            float * o = (float *) tensors[i]->data;
            const uint8_t * Hb = H;
            const size_t    sb = slot_bytes;
            q[i]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
                float own = o[idx];
                own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
                float acc = (float) (sycl::half) own;
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += (float) ((const sycl::half *) (Hb + (size_t) oj[s2] * sb))[idx];
                }
                o[idx] = acc;
            });
        } else if (type == GGML_TYPE_F32) {
            float * o = (float *) tensors[i]->data;
            const uint8_t * Hb = H;
            const size_t    sb = slot_bytes;
            q[i]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
                float acc = o[idx];
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += ((const float *) (Hb + (size_t) oj[s2] * sb))[idx];
                }
                o[idx] = acc;
            });
        } else {
            sycl::half * o = (sycl::half *) tensors[i]->data;
            const uint8_t * Hb = H;
            const size_t    sb = slot_bytes;
            q[i]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
                float acc = (float) o[idx];
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += (float) ((const sycl::half *) (Hb + (size_t) oj[s2] * sb))[idx];
                }
                o[idx] = (sycl::half) acc;
            });
        }
        if (zeCommandListAppendSignalEvent(comm->nat_cl[i], D[i]) != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] native sync: signal failed");
        }
    }
    return true;
}

// arc/combine-path: GGML_SYCL_TP_P2P=<min bytes> (unset or 0 = off). All-reduces of at least that many bytes go card to
// card as a one-way ring all-gather of peer PUSHES (each card's list copies into the NEXT card's memory: ~19 GB/s per
// link on this box, while a card writes host memory at ~4 GB/s; pulls and all-to-all pushes are excluded on purpose:
// 0.1 GB/s and machine freezes). Ordering uses native Level Zero events on the queues' immediate lists (SYCL cross-queue
// events are not honoured by the v2 adapter). With GGML_SYCL_TP_F16 the payload is f16 and the sum is formed exactly as
// in the native path (own partial rounded to f16, then the others in ascending card order), so the result is the same.
static int64_t ggml_sycl_tp_p2p_min() {
    static const int64_t v = [] { const char * e = getenv("GGML_SYCL_TP_P2P"); return e ? (int64_t) atoll(e) : (int64_t) 0; }();
    return v;
}

// arc/combine-fixed: GGML_SYCL_TP_P2P_NOFLUSH=<mask>. The ring's events are created with signal and wait scope HOST,
// which asks the driver to flush caches at every signal of, and wait on, such an event. Bit 1: the add-done events get no
// scope (they only order commands: the next push into a card's slots waits for that card's add; nothing reads data on
// the strength of them). Bit 2: the copy-done events too (DIAGNOSTIC: these gate reads of data another card wrote).
// Bit 4: the events only the STATS sampler uses.
static int ggml_sycl_tp_p2p_noflush() {
    static const int v = [] { const char * e = getenv("GGML_SYCL_TP_P2P_NOFLUSH"); return e ? atoi(e) : 0; }();
    return v;
}

static bool ggml_sycl_comm_p2p_init(ggml_backend_sycl_comm_context * comm) {
    const size_t n = comm->backends.size();
    std::vector<ze_device_handle_t> zdev(n);
    ze_context_handle_t zctx = nullptr;
    try {
        for (size_t i = 0; i < n; ++i) {
            queue_ptr q = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
            if (q->get_backend() != sycl::backend::ext_oneapi_level_zero) {
                return false;
            }
            auto nat = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(*q);
            if (!std::holds_alternative<ze_command_list_handle_t>(nat)) {
                fprintf(stderr, "[sycl-tp] p2p: queue %zu is not an immediate command list (needs SYCL_UR_USE_LEVEL_ZERO_V2=1)\n", i);
                return false;
            }
            comm->p2p_cl.push_back(std::get<ze_command_list_handle_t>(nat));
            zdev[i] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q->get_device());
            ze_context_handle_t c = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q->get_context());
            if (i > 0 && c != zctx) {
                fprintf(stderr, "[sycl-tp] p2p: devices are in different contexts (needs GGML_SYCL_SHARED_CONTEXT=1)\n");
                return false;
            }
            zctx = c;
        }
    } catch (const sycl::exception & e) {
        fprintf(stderr, "[sycl-tp] p2p: interop failed: %s\n", e.what());
        return false;
    }
    // ring pairs only: card j pushes into card j+1
    for (size_t j = 0; j < n; ++j) {
        ze_bool_t ok = 0;
        if (zeDeviceCanAccessPeer(zdev[j], zdev[(j + 1) % n], &ok) != ZE_RESULT_SUCCESS || !ok) {
            fprintf(stderr, "[sycl-tp] p2p: card %zu cannot access card %zu\n", j, (j + 1) % n);
            return false;
        }
    }
    comm->p2p_sets = [] {
        const char * e = getenv("GGML_SYCL_TP_P2P_SETS");
        const int k = e ? atoi(e) : 32;
        return k < 3 ? 3 : (k > 256 ? 256 : k);
    }();
    // GGML_SYCL_TP_P2P_BCS=<percent>: that share of every push and forward runs on a copy-engine list of the sending card
    // (concurrently with the rest on the compute list); 0 = everything on the compute list
    comm->p2p_bcs_pct = [] {
        const char * e = getenv("GGML_SYCL_TP_P2P_BCS");
        const int p = e ? atoi(e) : 0;
        return p < 0 ? 0 : (p > 100 ? 100 : p);
    }();
    if (comm->p2p_bcs_pct > 0) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t ng = 0;
            zeDeviceGetCommandQueueGroupProperties(zdev[i], &ng, nullptr);
            std::vector<ze_command_queue_group_properties_t> gp(ng, { ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES });
            zeDeviceGetCommandQueueGroupProperties(zdev[i], &ng, gp.data());
            int ord = -1;
            for (uint32_t g = 0; g < ng; ++g) {
                if ((gp[g].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
                    !(gp[g].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
                    ord = (int) g;
                    break;
                }
            }
            ze_command_list_handle_t cl = nullptr;
            ze_command_queue_desc_t  qd = { ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC };
            qd.ordinal = ord < 0 ? 0 : (uint32_t) ord;
            qd.index   = 0;
            qd.flags   = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
            qd.mode    = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
            if (ord < 0 || zeCommandListCreateImmediate(zctx, zdev[i], &qd, &cl) != ZE_RESULT_SUCCESS) {
                fprintf(stderr, "[sycl-tp] p2p: no copy-engine list on card %zu (ordinal %d): pushes stay on the compute list\n", i, ord);
                comm->p2p_bcs_pct = 0;
                break;
            }
            comm->p2p_bcs.push_back(cl);
            fprintf(stderr, "[sycl-tp] p2p: card %zu copy-engine list on queue group %d (%u engines)\n", i, ord, gp[ord].numQueues);
        }
    }
    const size_t K   = (size_t) comm->p2p_sets;
    const size_t per = n * 2 * n;   // kinds: n-1 compute copy steps, n-1 copy-engine copy steps, convert-done, add-done
    ze_event_pool_desc_t pd = { ZE_STRUCTURE_TYPE_EVENT_POOL_DESC };
    pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pd.count = (uint32_t) (K * per);
    if (zeEventPoolCreate(zctx, &pd, (uint32_t) n, zdev.data(), &comm->p2p_pool) != ZE_RESULT_SUCCESS) {
        return false;
    }
    comm->p2p_ev.assign(K * per, nullptr);
    for (size_t k = 0; k < K * per; ++k) {
        ze_event_desc_t ed = { ZE_STRUCTURE_TYPE_EVENT_DESC };
        ed.index  = (uint32_t) k;
        ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        ed.wait   = ZE_EVENT_SCOPE_FLAG_HOST;
        {
            // kinds: [0, n-1) compute-list copies, [n-1, 2n-2) copy-engine copies (without BCS: free, the first is the
            // sampler's segment-done), 2n-2 convert-done (without BCS: sampler only), 2n-1 add-done
            const size_t kind = (k % per) / n;
            const int    nf   = ggml_sycl_tp_p2p_noflush();
            const bool   bcs  = comm->p2p_bcs_pct > 0;
            const bool   none = kind == 2 * n - 1 ? (nf & 1) != 0
                              : kind < n - 1 ? (nf & 2) != 0
                              : bcs ? (kind < 2 * n - 2 && (nf & 2) != 0) : (nf & 4) != 0;
            if (none) {
                ed.signal = 0;
                ed.wait   = 0;
            }
        }
        if (zeEventCreate(comm->p2p_pool, &ed, &comm->p2p_ev[k]) != ZE_RESULT_SUCCESS) {
            return false;
        }
    }
    comm->p2p_used.assign(K, 0);
    comm->p2p_buf.assign(n, nullptr);
    fprintf(stderr, "[sycl-tp] all-reduce: P2P one-way ring of peer pushes for tensors >= %lld bytes (%zu event sets), %zu GPUs\n",
            (long long) ggml_sycl_tp_p2p_min(), K, n);
    if (ggml_sycl_tp_p2p_noflush() != 0) {
        fprintf(stderr, "[sycl-tp] p2p: event scopes dropped, mask %d (1 add-done, 2 copy-done, 4 sampler)\n", ggml_sycl_tp_p2p_noflush());
    }
    return true;
}

// ---- arc/combine-fixed (26 Nov 2026): the fixed cost per ring combine. Every switch is off when unset. ----
// GGML_SYCL_TP_P2P_STATS=<N>  diagnostic: a sampler thread polls the ring's events and prints, every N combines, where
//                             the time of a combine goes on the cards (results unchanged; costs a polling host thread
//                             and two more signals per card and combine)
// GGML_SYCL_TP_P2P_OWN16=1    the add kernel reads the card's own partial as f16 from its send slot (what the convert
//                             kernel wrote: the number the add kernel recomputes today) instead of the f32 tensor:
//                             7.85 MB less to read per card and 768-token combine, same sum
// GGML_SYCL_TP_P2P_CHUNK=<C>    convert, pushes and add in C chunks, with the pushes on a copy-engine list of the sending
//                             card: chunk c is pushed while the compute engine converts chunk c+1, and chunk c is added
//                             while chunk c+1 of the forward hop arrives. Same arithmetic per element, same order.
// GGML_SYCL_TP_P2P_EXP=3/4/5  wrong-output speed probes: 3 no convert kernel, 4 no add kernel, 5 events only
static int ggml_sycl_tp_p2p_stats_every() {
    static const int v = [] { const char * e = getenv("GGML_SYCL_TP_P2P_STATS"); const int x = e ? atoi(e) : 0; return x < 0 ? 0 : x; }();
    return v;
}
static bool ggml_sycl_tp_p2p_own16() {
    static const bool v = [] { const char * e = getenv("GGML_SYCL_TP_P2P_OWN16"); return e && atoi(e) != 0; }();
    return v;
}
static int ggml_sycl_tp_p2p_ovl_chunks() {
    static const int v = [] { const char * e = getenv("GGML_SYCL_TP_P2P_CHUNK"); const int x = e ? atoi(e) : 0; return x < 0 ? 0 : (x > 16 ? 16 : x); }();
    return v;
}

struct ggml_sycl_p2p_stats_t {
    enum { SEG = 0, CV = 1, P1 = 2, P2 = 3, AD = 4, NK = 5, MAXN = 4 };
    struct job {
        ze_event_handle_t ev[NK][MAXN] = {};
        int64_t           t[NK][MAXN]  = {};
        int               n = 0, mode = 0, left = 0;
        int64_t           nelem = 0;
        uint64_t          seq   = 0;
        int64_t           t_enter = 0, t_push = 0;   // host: entry into the ring function, all commands appended
        bool              late = false, swept = false;
    };
    struct agg {
        uint64_t cnt = 0, late = 0, nseg = 0;
        double   skew = 0, conv = 0, push = 0, fwdw = 0, fwd = 0, addw = 0, add = 0, wall = 0, card = 0, seg = 0;
        double   r_cv = 0, r_p1 = 0, r_p2 = 0, r_ad = 0;
        double   slack = 0, bgap = 0;
        uint64_t nbgap = 0;
        double   early[MAXN] = {}, c_seg[MAXN] = {}, c_conv[MAXN] = {}, c_push[MAXN] = {}, c_fwd[MAXN] = {}, c_add[MAXN] = {};
    };
    int                   every = 0;
    std::mutex            m;
    std::deque<job>       pending;
    std::atomic<uint64_t> pushed{ 0 }, done{ 0 };
    std::atomic<int64_t>  host_ns{ 0 }, host_wait_ns{ 0 };
    std::atomic<uint64_t> host_calls{ 0 }, host_waits{ 0 };
    std::atomic<int64_t>  host_gap_ns{ 0 }, host_bgap_ns{ 0 };   // host time between two ring calls (< 20 ms / longer)
    std::atomic<uint64_t> host_gaps{ 0 }, host_bgaps{ 0 };
    int64_t               last_exit = 0, last_enter = 0;   // submitting thread only
    uint64_t              dump_first = 0, dump_n = 0;
    uint64_t              nseq = 0;                 // submitting thread only
    std::vector<uint64_t> set_seq[2];               // submitting thread only: last job that used an event set, per path
    std::map<std::string, uint64_t> shapes;         // submitting thread only
    uint64_t              shape_calls = 0;

    static int64_t now() {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void push(job & jb, int path, size_t set, size_t n_sets) {
        jb.seq    = ++nseq;
        jb.left   = NK * jb.n;
        jb.t_push = now();
        {
            std::lock_guard<std::mutex> l(m);
            pending.push_back(jb);
        }
        pushed.store(nseq, std::memory_order_release);
        if (set_seq[path].size() < n_sets) {
            set_seq[path].resize(n_sets, 0);
        }
        set_seq[path][set] = jb.seq;
    }
    // before an event set is reset: the sampler must be through with the job that used it
    void wait_set(int path, size_t set) {
        const uint64_t seq = set < set_seq[path].size() ? set_seq[path][set] : 0;
        while (done.load(std::memory_order_acquire) < seq) {
            std::this_thread::yield();
        }
    }
    void shape(const ggml_tensor * t) {
        char b[96];
        snprintf(b, sizeof(b), "%s %lldx%lldx%lld", ggml_op_name(t->op), (long long) t->ne[0], (long long) t->ne[1], (long long) t->ne[2]);
        shapes[b]++;
        if (++shape_calls % (uint64_t) every == 0) {
            std::string s;
            for (auto & kv : shapes) {
                s += " [" + kv.first + "] x " + std::to_string(kv.second) + ";";
            }
            fprintf(stderr, "[sycl-tp] p2p shapes (last node of the segment, %llu combines):%s\n", (unsigned long long) shape_calls, s.c_str());
            shapes.clear();
        }
    }
    void run() {
        std::vector<job> act;
        std::map<std::pair<int, int64_t>, agg> aggs;
        int64_t  last_ad[MAXN] = {};
        uint64_t last_seq = 0, taken = 0, n_acc = 0;
        for (;;) {
            if (act.size() < 3 && taken < pushed.load(std::memory_order_acquire)) {
                std::lock_guard<std::mutex> l(m);
                while (act.size() < 3 && !pending.empty()) {
                    act.push_back(pending.front());
                    pending.pop_front();
                    taken++;
                }
            }
            if (act.empty()) {
                std::this_thread::sleep_for(std::chrono::microseconds(100));
                continue;
            }
            for (auto & jb : act) {
                const bool first = !jb.swept;
                for (int k = 0; k < NK; ++k) {
                    for (int j = 0; j < jb.n; ++j) {
                        if (jb.t[k][j] == 0 && zeEventQueryStatus(jb.ev[k][j]) == ZE_RESULT_SUCCESS) {
                            jb.t[k][j] = now();
                            jb.left--;
                            if (first) {
                                jb.late = true;
                            }
                        }
                    }
                }
                jb.swept = true;
            }
            while (!act.empty() && act.front().left == 0) {
                const job & jb = act.front();
                const int   n  = jb.n;
                agg &       a  = aggs[{ jb.mode, jb.nelem }];
                if (jb.late) {
                    a.late++;
                } else {
                    int64_t tl = jb.t[SEG][0], tf = jb.t[SEG][0], te = jb.t[AD][0];
                    for (int j = 1; j < n; ++j) {
                        tl = std::max(tl, jb.t[SEG][j]);
                        tf = std::min(tf, jb.t[SEG][j]);
                        te = std::max(te, jb.t[AD][j]);
                    }
                    a.cnt++;
                    a.skew += (double) (tl - tf);
                    a.wall += (double) (te - tl);
                    for (int j = 0; j < n; ++j) {
                        const int     pj = (j + n - 1) % n;
                        const int64_t fs = std::max(jb.t[P1][j], jb.t[P1][pj]);
                        const int64_t as = std::max(std::max(jb.t[P2][j], jb.t[P2][pj]), jb.t[P1][pj]);
                        a.conv += (double) (jb.t[CV][j] - jb.t[SEG][j]) / n;
                        a.push += (double) (jb.t[P1][j] - jb.t[CV][j]) / n;
                        a.fwdw += (double) (fs - jb.t[P1][j]) / n;
                        a.fwd  += (double) (jb.t[P2][j] - fs) / n;
                        a.addw += (double) (as - jb.t[P2][j]) / n;
                        a.add  += (double) (jb.t[AD][j] - as) / n;
                        a.card += (double) (jb.t[AD][j] - jb.t[SEG][j]) / n;
                        a.r_cv += (double) (jb.t[CV][j] - tl) / n;
                        a.r_p1 += (double) (jb.t[P1][j] - tl) / n;
                        a.r_p2 += (double) (jb.t[P2][j] - tl) / n;
                        a.r_ad += (double) (jb.t[AD][j] - tl) / n;
                    }
                    a.slack += (double) (tf - jb.t_push);
                    for (int j = 0; j < n; ++j) {
                        const int     pj = (j + n - 1) % n;
                        const int64_t fs = std::max(jb.t[P1][j], jb.t[P1][pj]);
                        const int64_t as = std::max(std::max(jb.t[P2][j], jb.t[P2][pj]), jb.t[P1][pj]);
                        a.early[j]  += (double) (tl - jb.t[SEG][j]);
                        a.c_conv[j] += (double) (jb.t[CV][j] - jb.t[SEG][j]);
                        a.c_push[j] += (double) (jb.t[P1][j] - jb.t[CV][j]);
                        a.c_fwd[j]  += (double) (jb.t[P2][j] - fs);
                        a.c_add[j]  += (double) (jb.t[AD][j] - as);
                    }
                    if (last_seq != 0 && jb.seq == last_seq + 1) {
                        int64_t la = last_ad[0];
                        for (int j = 1; j < n; ++j) {
                            la = std::max(la, last_ad[j]);
                        }
                        if (tf - la > 20000000) {
                            a.bgap += (double) (tf - la);   // a batch boundary (or an idle server), not a segment
                            a.nbgap++;
                        } else {
                            for (int j = 0; j < n; ++j) {
                                a.seg      += (double) (jb.t[SEG][j] - last_ad[j]) / n;
                                a.c_seg[j] += (double) (jb.t[SEG][j] - last_ad[j]);
                            }
                            a.nseg++;
                        }
                    }
                }
                if (jb.seq >= dump_first && jb.seq < dump_first + dump_n) {
                    int64_t la = last_ad[0];
                    for (int j = 1; j < n; ++j) {
                        la = std::max(la, last_ad[j]);
                    }
                    char b[512];
                    int  o = snprintf(b, sizeof(b), "[sycl-tp] p2p dump: %llu path %d ne %lld late %d host enter %lld push %lld |",
                                      (unsigned long long) jb.seq, jb.mode, (long long) jb.nelem, (int) jb.late,
                                      (long long) ((jb.t_enter - la) / 1000), (long long) ((jb.t_push - la) / 1000));
                    for (int j = 0; j < n && o < (int) sizeof(b) - 80; ++j) {
                        o += snprintf(b + o, sizeof(b) - o, " c%d seg %lld cv %lld p1 %lld p2 %lld ad %lld |", j,
                                      (long long) ((jb.t[SEG][j] - la) / 1000), (long long) ((jb.t[CV][j] - la) / 1000),
                                      (long long) ((jb.t[P1][j] - la) / 1000), (long long) ((jb.t[P2][j] - la) / 1000),
                                      (long long) ((jb.t[AD][j] - la) / 1000));
                    }
                    fprintf(stderr, "%s\n", b);
                }
                for (int j = 0; j < n; ++j) {
                    last_ad[j] = jb.t[AD][j];
                }
                last_seq = jb.late ? 0 : jb.seq;
                done.store(jb.seq, std::memory_order_release);
                act.erase(act.begin());
                if (++n_acc % (uint64_t) every == 0) {
                    const uint64_t hc = host_calls.exchange(0), hw = host_waits.exchange(0);
                    const int64_t  hn = host_ns.exchange(0), hwn = host_wait_ns.exchange(0);
                    const uint64_t hg = host_gaps.exchange(0), hb = host_bgaps.exchange(0);
                    const int64_t  hgn = host_gap_ns.exchange(0), hbn = host_bgap_ns.exchange(0);
                    fprintf(stderr, "[sycl-tp] p2p stats: %llu combines; host: %.1f us per call in the ring function, of it %.1f us in %llu waits for a free event set; "
                                    "host time between two ring calls %.1f us (n=%llu), longer than 20 ms: %llu x %.1f ms\n",
                            (unsigned long long) n_acc, hc ? hn / 1e3 / hc : 0.0, hc ? hwn / 1e3 / hc : 0.0, (unsigned long long) hw,
                            hg ? hgn / 1e3 / hg : 0.0, (unsigned long long) hg, (unsigned long long) hb, hb ? hbn / 1e6 / hb : 0.0);
                    for (auto & kv : aggs) {
                        const agg &  g = kv.second;
                        const double c = g.cnt ? 1e3 * g.cnt : 1.0;   // -> us
                        fprintf(stderr,
                                "[sycl-tp] p2p stats: path %d, %lld elements x %llu (+%llu seen late): us per combine: skew of the cards %.1f, "
                                "last card ready -> last add done %.1f; per card: convert %.1f, push %.1f, wait for the previous card %.1f, "
                                "forward %.1f, wait before the add %.1f, add %.1f, total %.1f; from the last card ready: convert done %.1f, push done %.1f, "
                                "forward done %.1f, add done %.1f; segment before it %.1f (n=%llu)\n",
                                kv.first.first, (long long) kv.first.second, (unsigned long long) g.cnt, (unsigned long long) g.late,
                                g.skew / c, g.wall / c, g.conv / c, g.push / c, g.fwdw / c, g.fwd / c, g.addw / c, g.add / c, g.card / c,
                                g.r_cv / c, g.r_p1 / c, g.r_p2 / c, g.r_ad / c, g.nseg ? g.seg / 1e3 / g.nseg : 0.0, (unsigned long long) g.nseg);
                        std::string pc;
                        for (int j = 0; j < MAXN; ++j) {
                            if (g.c_push[j] == 0) {
                                continue;
                            }
                            char b[200];
                            snprintf(b, sizeof(b), " card %d: ready %.1f before the last, segment %.1f, convert %.1f, push %.1f, forward %.1f, add %.1f;", j,
                                     g.early[j] / c, g.nseg ? g.c_seg[j] / 1e3 / g.nseg : 0.0, g.c_conv[j] / c, g.c_push[j] / c, g.c_fwd[j] / c, g.c_add[j] / c);
                            pc += b;
                        }
                        fprintf(stderr, "[sycl-tp] p2p stats: path %d, %lld elements, per card (us):%s host commands appended %.1f us before the first card was ready; "
                                        "gaps over 20 ms between two combines: %llu x %.1f ms\n",
                                kv.first.first, (long long) kv.first.second, pc.c_str(), g.slack / c, (unsigned long long) g.nbgap,
                                g.nbgap ? g.bgap / 1e6 / g.nbgap : 0.0);
                    }
                    aggs.clear();
                }
            }
        }
    }
};

static ggml_sycl_p2p_stats_t * ggml_sycl_p2p_stats() {
    static ggml_sycl_p2p_stats_t * s = [] () -> ggml_sycl_p2p_stats_t * {
        if (ggml_sycl_tp_p2p_stats_every() <= 0) {
            return nullptr;
        }
        auto * p  = new ggml_sycl_p2p_stats_t;   // lives until the process ends
        p->every = ggml_sycl_tp_p2p_stats_every();
        if (const char * e = getenv("GGML_SYCL_TP_P2P_STATS_DUMP")) {   // <first combine>:<count>: one raw line per combine
            unsigned long long a = 0, b = 0;
            if (sscanf(e, "%llu:%llu", &a, &b) == 2) {
                p->dump_first = a;
                p->dump_n     = b;
            }
        }
        std::thread([p] { p->run(); }).detach();
        fprintf(stderr, "[sycl-tp] p2p stats: sampler on, a report every %d combines\n", p->every);
        return p;
    }();
    return s;
}

struct ggml_sycl_p2p_ovl_t {
    int    state = 0;   // 0 untried, 1 ready, -1 unavailable
    size_t C = 0, K = 0, per = 0;
    int    idx = 0, last = -1;
    size_t last_c = 1;
    ze_event_pool_handle_t                pool = nullptr;
    std::vector<ze_event_handle_t>        ev;    // [set][kind][device]: C convert-done, (n-1) x C copy-done, add-done, segment-done
    std::vector<uint8_t>                  used;
    std::vector<ze_command_list_handle_t> bcs;   // per device: copy-engine immediate list
};
static ggml_sycl_p2p_ovl_t g_sycl_p2p_ovl;
static int                 g_sycl_p2p_path = 0;   // path of the previous ring call: 1 = whole tensor, 2 = chunked

static bool ggml_sycl_comm_p2p_ovl_init(ggml_backend_sycl_comm_context * comm) {
    auto &       o = g_sycl_p2p_ovl;
    const size_t n = comm->backends.size();
    std::vector<ze_device_handle_t> zdev(n);
    ze_context_handle_t zctx = nullptr;
    try {
        for (size_t i = 0; i < n; ++i) {
            queue_ptr q = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
            zdev[i]     = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q->get_device());
            zctx        = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q->get_context());
        }
    } catch (const sycl::exception & e) {
        fprintf(stderr, "[sycl-tp] p2p chunk: interop failed: %s\n", e.what());
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        uint32_t ng = 0;
        zeDeviceGetCommandQueueGroupProperties(zdev[i], &ng, nullptr);
        std::vector<ze_command_queue_group_properties_t> gp(ng, { ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES });
        zeDeviceGetCommandQueueGroupProperties(zdev[i], &ng, gp.data());
        int ord = -1;
        for (uint32_t g = 0; g < ng; ++g) {
            if ((gp[g].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && !(gp[g].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
                ord = (int) g;
                break;
            }
        }
        ze_command_list_handle_t cl = nullptr;
        ze_command_queue_desc_t  qd = { ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC };
        qd.ordinal = ord < 0 ? 0 : (uint32_t) ord;
        qd.index   = 0;
        qd.flags   = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        qd.mode    = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        if (ord < 0 || zeCommandListCreateImmediate(zctx, zdev[i], &qd, &cl) != ZE_RESULT_SUCCESS) {
            fprintf(stderr, "[sycl-tp] p2p chunk: no copy-engine list on card %zu (ordinal %d)\n", i, ord);
            for (auto c : o.bcs) {
                zeCommandListDestroy(c);
            }
            o.bcs.clear();
            return false;
        }
        o.bcs.push_back(cl);
    }
    o.C   = (size_t) ggml_sycl_tp_p2p_ovl_chunks();
    o.K   = (size_t) comm->p2p_sets;
    o.per = (n * o.C + 2) * n;
    ze_event_pool_desc_t pd = { ZE_STRUCTURE_TYPE_EVENT_POOL_DESC };
    pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pd.count = (uint32_t) (o.K * o.per);
    if (zeEventPoolCreate(zctx, &pd, (uint32_t) n, zdev.data(), &o.pool) != ZE_RESULT_SUCCESS) {
        return false;
    }
    o.ev.assign(o.K * o.per, nullptr);
    for (size_t k = 0; k < o.K * o.per; ++k) {
        ze_event_desc_t ed = { ZE_STRUCTURE_TYPE_EVENT_DESC };
        ed.index  = (uint32_t) k;
        ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        ed.wait   = ZE_EVENT_SCOPE_FLAG_HOST;
        {
            // kinds: [0, C) convert-done (the copy engine reads what the compute engine wrote: scope kept), then the
            // copy-done kinds, n * C add-done, n * C + 1 segment-done (sampler)
            const size_t kind = (k % o.per) / n;
            const int    nf   = ggml_sycl_tp_p2p_noflush();
            const bool   none = kind == n * o.C ? (nf & 1) != 0 : kind == n * o.C + 1 ? (nf & 4) != 0 : (kind >= o.C && (nf & 2) != 0);
            if (none) {
                ed.signal = 0;
                ed.wait   = 0;
            }
        }
        if (zeEventCreate(o.pool, &ed, &o.ev[k]) != ZE_RESULT_SUCCESS) {
            return false;
        }
    }
    o.used.assign(o.K, 0);
    fprintf(stderr, "[sycl-tp] p2p chunk: ring combines in %zu chunks, pushes on the copy engines (%zu event sets of %zu events)\n", o.C, o.K, o.per);
    return true;
}

// the caller has made sure of: f16 payload, scratch large enough, every card takes part, no call of the other path pending
static bool ggml_sycl_comm_p2p_ovl(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors,
                                   const std::vector<queue_ptr> & q, int64_t nelem) {
    auto & o = g_sycl_p2p_ovl;
    if (o.state < 0) {
        return false;
    }
    if (o.state == 0) {
        o.state = ggml_sycl_comm_p2p_ovl_init(comm) ? 1 : -1;
        if (o.state < 0) {
            fprintf(stderr, "[sycl-tp] p2p chunk: unavailable, the ring runs unchunked\n");
            return false;
        }
    }
    const size_t n  = comm->backends.size();
    const size_t sb = comm->p2p_slot_bytes;
    auto slot = [&](size_t holder, size_t origin) -> uint8_t * {
        const size_t s = origin < holder ? origin : origin - 1;
        return (uint8_t *) comm->p2p_buf[holder] + s * sb;
    };
    auto send_slot = [&](size_t holder) -> uint8_t * { return (uint8_t *) comm->p2p_buf[holder] + (n - 1) * sb; };
    const size_t C = std::max<size_t>(1, std::min<size_t>(o.C, (size_t) nelem / 65536));
    auto e_at = [&](size_t c) -> size_t { return c >= C ? (size_t) nelem : (((size_t) nelem * c / C) & ~(size_t) 127); };
    const size_t KCP = o.C, KAD = n * o.C, KSG = n * o.C + 1;   // convert-done of chunk c = kind c; copy step s chunk c = KCP + s * o.C + c
    auto ev = [&](size_t set, size_t kind, size_t dev) { return o.ev[set * o.per + kind * n + dev]; };
    auto chk = [](ze_result_t r, const char * what) {
        if (r != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] p2p chunk: %s failed (%d)", what, (int) r);
        }
    };
    ggml_sycl_p2p_stats_t * st = n <= ggml_sycl_p2p_stats_t::MAXN ? ggml_sycl_p2p_stats() : nullptr;

    const size_t k = (size_t) o.idx;
    o.idx = (o.idx + 1) % (int) o.K;
    if (o.used[k]) {
        const int64_t t0 = st ? ggml_sycl_p2p_stats_t::now() : 0;
        const size_t  k2 = (k + 1) % o.K;
        for (size_t set : { k, k2 }) {
            if (!o.used[set] || (set == k2 && (int) k2 == o.last)) {
                continue;
            }
            for (size_t j = 0; j < n; ++j) {
                chk(zeEventHostSynchronize(ev(set, KAD, j), UINT64_MAX), "waiting for an event set");
            }
        }
        if (st) {
            st->wait_set(1, k);
            st->host_wait_ns += ggml_sycl_p2p_stats_t::now() - t0;
            st->host_waits++;
        }
        for (size_t e = 0; e < o.per; ++e) {
            chk(zeEventHostReset(o.ev[k * o.per + e]), "event reset");
        }
    }
    o.used[k] = 1;
    const int    prev   = o.last;
    const size_t prev_c = o.last_c;
    o.last   = (int) k;
    o.last_c = C;

    if (comm->f16_flag == nullptr) {
        comm->f16_flag = sycl::malloc_host<int>(16, q[0]->get_context());
        GGML_ASSERT(comm->f16_flag);
        for (int f = 0; f < 16; ++f) {
            comm->f16_flag[f] = 0;
        }
    }
    // compute lists: every card converts its partial into its send slot, chunk by chunk
    for (size_t j = 0; j < n; ++j) {
        if (comm->f16_flag[j] != 0) {
            static size_t n_over = 0;
            fprintf(stderr, "[sycl-tp] f16 payload OVERFLOW on card %zu (%zu so far): a partial beyond +-65504 was clamped\n", j, ++n_over);
            comm->f16_flag[j] = 0;
        }
        if (prev >= 0) {
            // the previous call's pushes (copy engine) may still read the send slot
            ze_event_handle_t w = ev((size_t) prev, KCP + prev_c - 1, j);
            chk(zeCommandListAppendWaitOnEvents(comm->p2p_cl[j], 1, &w), "wait");
        }
        if (st) {
            chk(zeCommandListAppendSignalEvent(comm->p2p_cl[j], ev(k, KSG, j)), "signal");
        }
        int * flag = comm->f16_flag + j;
        for (size_t c = 0; c < C; ++c) {
            const size_t  e0 = e_at(c), e1 = e_at(c + 1);
            const float * s  = (const float *) tensors[j]->data + e0;
            sycl::half *  d  = (sycl::half *) send_slot(j) + e0;
            q[j]->parallel_for(sycl::range<1>(e1 - e0), [=](sycl::id<1> i) {
                float v = s[i];
                if (sycl::fabs(v) > 65504.0f) {
                    v     = v > 0.0f ? 65504.0f : -65504.0f;
                    *flag = 1;
                }
                d[i] = (sycl::half) v;
            });
            chk(zeCommandListAppendSignalEvent(comm->p2p_cl[j], ev(k, c, j)), "signal");
        }
    }
    // copy engines, step 1: push each converted chunk into the next card's slot (after that card's add of the previous call)
    for (size_t j = 0; j < n; ++j) {
        const size_t next = (j + 1) % n;
        for (size_t c = 0; c < C; ++c) {
            const size_t      b0 = e_at(c) * sizeof(sycl::half), b1 = e_at(c + 1) * sizeof(sycl::half);
            ze_event_handle_t w[2];
            uint32_t          nw = 0;
            w[nw++] = ev(k, c, j);
            if (c == 0 && prev >= 0) {
                w[nw++] = ev((size_t) prev, KAD, next);
            }
            chk(zeCommandListAppendMemoryCopy(o.bcs[j], slot(next, j) + b0, send_slot(j) + b0, b1 - b0, ev(k, KCP + c, j), nw, w), "push");
        }
    }
    // steps 2..n-1: forward each chunk that arrived from the previous card
    for (size_t step = 2; step < n; ++step) {
        for (size_t j = 0; j < n; ++j) {
            const size_t next   = (j + 1) % n;
            const size_t pj     = (j + n - 1) % n;
            const size_t origin = (j + n - (step - 1)) % n;
            for (size_t c = 0; c < C; ++c) {
                const size_t      b0 = e_at(c) * sizeof(sycl::half), b1 = e_at(c + 1) * sizeof(sycl::half);
                ze_event_handle_t w  = ev(k, KCP + (step - 2) * o.C + c, pj);
                chk(zeCommandListAppendMemoryCopy(o.bcs[j], slot(next, origin) + b0, slot(j, origin) + b0, b1 - b0,
                                                  ev(k, KCP + (step - 1) * o.C + c, j), 1, &w), "forward");
            }
        }
    }
    // compute lists: add chunk c once every copy of chunk c into this card is done (all made by the previous card); the
    // last chunk also waits for the card's own copies, so add-done means nothing reads its slots any more
    const bool own16 = ggml_sycl_tp_p2p_own16();
    for (size_t i = 0; i < n; ++i) {
        const size_t pi = (i + n - 1) % n;
        std::array<const sycl::half *, 16> op{};
        int no = 0;
        for (size_t j = 0; j < n; ++j) {
            if (j != i) {
                op[no++] = (const sycl::half *) slot(i, j);
            }
        }
        {
            // GGML_SYCL_TP_P2P_ADDFUSE: one whole add, left to this card's next graph (see ggml_sycl_p2p_pending_t); it
            // waits for the last chunk of every copy into this card and of the card's own copies (each copy list is in order)
            ggml_backend_sycl_context * bctx = (ggml_backend_sycl_context *) comm->backends[i]->context;
            if (ggml_sycl_tp_p2p_addfuse() && 2 * (n - 1) <= 8 && bctx->device >= 0 && bctx->device < 64 && !sycl_worker_enabled() &&
                !ggml_sycl_graph_cache_enabled() && !g_ggml_sycl_enable_graph && !g_sycl_p2p_pending[bctx->device].valid) {
                ggml_sycl_p2p_pending_t & pd = g_sycl_p2p_pending[bctx->device];
                pd.ctx = bctx;
                pd.cl  = comm->p2p_cl[i];
                pd.nw  = 0;
                for (size_t s = 0; s + 1 < n; ++s) {
                    pd.w[pd.nw++] = ev(k, KCP + s * o.C + C - 1, pi);
                    pd.w[pd.nw++] = ev(k, KCP + s * o.C + C - 1, i);
                }
                pd.done = ev(k, KAD, i);
                pd.o    = (float *) tensors[i]->data;
                for (int x = 0; x < no; ++x) {
                    pd.op[x] = (const uint8_t *) op[x];
                }
                pd.no    = no;
                pd.nelem = nelem;
                pd.valid = true;
                g_sycl_p2p_pending_n.fetch_add(1, std::memory_order_release);
                continue;
            }
        }
        for (size_t c = 0; c < C; ++c) {
            ze_event_handle_t w[64];
            uint32_t          nw = 0;
            for (size_t s = 0; s + 1 < n; ++s) {
                w[nw++] = ev(k, KCP + s * o.C + c, pi);
                if (c == C - 1) {
                    w[nw++] = ev(k, KCP + s * o.C + c, i);
                }
            }
            chk(zeCommandListAppendWaitOnEvents(comm->p2p_cl[i], nw, w), "wait");
            const size_t e0 = e_at(c), e1 = e_at(c + 1);
            float *      ob = (float *) tensors[i]->data + e0;
            if (own16) {
                const sycl::half * own = (const sycl::half *) send_slot(i) + e0;
                q[i]->parallel_for(sycl::range<1>(e1 - e0), [=](sycl::id<1> idx) {
                    float acc = (float) own[idx];
                    for (int s2 = 0; s2 < no; ++s2) {
                        acc += (float) op[s2][e0 + idx];
                    }
                    ob[idx] = acc;
                });
            } else {
                q[i]->parallel_for(sycl::range<1>(e1 - e0), [=](sycl::id<1> idx) {
                    float own = ob[idx];
                    own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
                    float acc = (float) (sycl::half) own;
                    for (int s2 = 0; s2 < no; ++s2) {
                        acc += (float) op[s2][e0 + idx];
                    }
                    ob[idx] = acc;
                });
            }
        }
        chk(zeCommandListAppendSignalEvent(comm->p2p_cl[i], ev(k, KAD, i)), "signal");
    }
    if (st) {
        ggml_sycl_p2p_stats_t::job jb;
        jb.n     = (int) n;
        jb.mode    = 2;
        jb.nelem   = nelem;
        jb.t_enter = st->last_enter;
        for (size_t j = 0; j < n; ++j) {
            jb.ev[ggml_sycl_p2p_stats_t::SEG][j] = ev(k, KSG, j);
            jb.ev[ggml_sycl_p2p_stats_t::CV][j]  = ev(k, C - 1, j);
            jb.ev[ggml_sycl_p2p_stats_t::P1][j]  = ev(k, KCP + C - 1, j);
            jb.ev[ggml_sycl_p2p_stats_t::P2][j]  = ev(k, KCP + (n - 2) * o.C + C - 1, j);
            jb.ev[ggml_sycl_p2p_stats_t::AD][j]  = ev(k, KAD, j);
        }
        st->push(jb, 1, k, o.K);
    }
    return true;
}

static bool ggml_sycl_comm_allreduce_p2p(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    if (g_sycl_p2p_pending_n.load(std::memory_order_acquire) > 0) {
        ggml_sycl_p2p_pending_flush_all();   // a deferred ring add that no graph took (not expected)
    }
    const int64_t p2p_min = ggml_sycl_tp_p2p_min();
    if (p2p_min <= 0 || comm->p2p_state < 0 || comm->prep_valid) {
        return false;
    }
    const size_t    n    = comm->backends.size();
    const ggml_type type = tensors[0]->type;
    if (n < 2 || n > 16 || type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t nelem = ggml_nelements(tensors[0]);
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != type || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != nelem) {
            return false;
        }
        if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;   // every card must take part (the slot reuse below relies on it)
        }
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);
    if (nelem == 0 || (int64_t) nbytes < p2p_min) {
        return false;
    }
    if (comm->p2p_state == 0) {
        comm->p2p_state = ggml_sycl_comm_p2p_init(comm) ? 1 : -1;
        if (comm->p2p_state < 0) {
            fprintf(stderr, "[sycl-tp] p2p: unavailable, using the other paths\n");
            return false;
        }
    }
    static const int64_t tp_f16_min = [] { const char * e = getenv("GGML_SYCL_TP_F16"); return e ? atoll(e) : 0; }();
    const bool   f16   = tp_f16_min > 0 && (int64_t) nbytes >= tp_f16_min;
    const size_t pbyte = f16 ? nelem * sizeof(sycl::half) : nbytes;

    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }
    const size_t K   = (size_t) comm->p2p_sets;
    const size_t per = n * 2 * n;
    // event kinds: [0, n-1) compute-list copy of step s+1; [n-1, 2n-2) copy-engine copy of step s+1; 2n-2 convert done;
    // 2n-1 add done
    const size_t KB = n - 1, KS = 2 * n - 2, KD = 2 * n - 1;
    auto ev = [&](size_t set, size_t kind, size_t dev) { return comm->p2p_ev[set * per + kind * n + dev]; };
    const bool bcs = comm->p2p_bcs_pct > 0;
    // experiments (wrong output, speed only): 1 = no forward steps, 2 = no copies at all, 3 = no convert kernel,
    // 4 = no add kernel, 5 = events only (no convert, no copies, no add)
    static const int p2p_exp = [] { const char * e = getenv("GGML_SYCL_TP_P2P_EXP"); return e ? atoi(e) : 0; }();

    if (comm->p2p_kind == 2) {
        // arc/combine-overlap: the previous large all-reduce went through the overlap path (other event sets):
        // drain everything, then this call has no predecessor to order against
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
        }
        for (auto cl : comm->ovl_bcs) {
            zeCommandListHostSynchronize(cl, UINT64_MAX);
        }
        comm->p2p_last = -1;
    }
    comm->p2p_kind = 1;
    if (comm->p2p_slot_bytes < GGML_PAD(pbyte, 256)) {
        // grow: drain every queue and copy list (no copy or add of an earlier call can still touch the old buffers)
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
            if (bcs) {
                zeCommandListHostSynchronize(comm->p2p_bcs[i], UINT64_MAX);
            }
        }
        for (auto cl : g_sycl_p2p_ovl.bcs) {
            zeCommandListHostSynchronize(cl, UINT64_MAX);
        }
        for (auto cl : comm->ovl_bcs) {
            zeCommandListHostSynchronize(cl, UINT64_MAX);
        }
        const size_t sb = GGML_PAD(pbyte, 256);
        for (size_t i = 0; i < n; ++i) {
            if (comm->p2p_buf[i]) {
                sycl::free(comm->p2p_buf[i], *q[i]);
            }
            comm->p2p_buf[i] = sycl::malloc_device(n * sb, *q[i]);
            GGML_ASSERT(comm->p2p_buf[i]);
        }
        comm->p2p_slot_bytes = sb;
        fprintf(stderr, "[sycl-tp] p2p: scratch %.1f MiB per card\n", n * sb / 1048576.0);
    }
    const size_t sb = comm->p2p_slot_bytes;
    // receive slot of data that originated on card `origin`, held by card `holder`; slot n-1 = holder's send buffer
    auto slot = [&](size_t holder, size_t origin) -> uint8_t * {
        const size_t s = origin < holder ? origin : origin - 1;
        return (uint8_t *) comm->p2p_buf[holder] + s * sb;
    };
    auto send_slot = [&](size_t holder) -> uint8_t * { return (uint8_t *) comm->p2p_buf[holder] + (n - 1) * sb; };
    // payload split: [0, na) on the compute list, [na, pbyte) on the copy-engine list
    const size_t na = bcs ? std::min(pbyte, (size_t) GGML_PAD((size_t) ((double) pbyte * (100 - comm->p2p_bcs_pct) / 100.0), 256)) : pbyte;
    const size_t nb = pbyte - na;

    // arc/combine-fixed: diagnostics and the chunked path
    ggml_sycl_p2p_stats_t * st = (!bcs && n >= 2 && n <= (size_t) ggml_sycl_p2p_stats_t::MAXN) ? ggml_sycl_p2p_stats() : nullptr;
    struct host_timer_t {
        ggml_sycl_p2p_stats_t * st;
        int64_t                 t0;
        ~host_timer_t() {
            if (st) {
                st->last_exit = ggml_sycl_p2p_stats_t::now();
                st->host_ns  += st->last_exit - t0;
                st->host_calls++;
            }
        }
    } host_timer{ st, st ? ggml_sycl_p2p_stats_t::now() : 0 };
    if (st) {
        if (st->last_exit != 0) {
            const int64_t gap = host_timer.t0 - st->last_exit;
            if (gap > 20000000) {
                st->host_bgap_ns += gap;
                st->host_bgaps++;
            } else {
                st->host_gap_ns += gap;
                st->host_gaps++;
            }
        }
        st->last_enter = host_timer.t0;
        st->shape(tensors[0]);
    }
    {
        // a call of the other path may still be running on the cards: its events are not the ones this path waits on
        auto take_path = [&](int path) {
            if (g_sycl_p2p_path != 0 && g_sycl_p2p_path != path) {
                for (size_t i = 0; i < n; ++i) {
                    q[i]->wait();
                }
                for (auto cl : g_sycl_p2p_ovl.bcs) {
                    zeCommandListHostSynchronize(cl, UINT64_MAX);
                }
                comm->p2p_last      = -1;
                g_sycl_p2p_ovl.last = -1;
            }
            g_sycl_p2p_path = path;
        };
        if (ggml_sycl_tp_p2p_ovl_chunks() > 0 && f16 && !bcs && p2p_exp == 0 && g_sycl_p2p_ovl.state >= 0) {
            const int before = g_sycl_p2p_path;
            take_path(2);
            if (ggml_sycl_comm_p2p_ovl(comm, tensors, q, nelem)) {
                return true;
            }
            g_sycl_p2p_path = before;   // not available: nothing was submitted
        }
        if (ggml_sycl_tp_p2p_ovl_chunks() > 0 || g_sycl_p2p_path != 0) {
            take_path(1);
        }
    }
    const bool own16 = f16 && p2p_exp == 0 && ggml_sycl_tp_p2p_own16();

    // pick an event set; before reusing one, its previous call and the call after it (which waited on its add-done
    // events) must be complete
    const size_t k = (size_t) comm->p2p_idx;
    comm->p2p_idx = (comm->p2p_idx + 1) % (int) K;
    if (comm->p2p_used[k]) {
        ggml_sycl_p2p_stats_t * st_w    = ggml_sycl_p2p_stats();
        const int64_t           t_wait0 = st_w ? ggml_sycl_p2p_stats_t::now() : 0;
        const size_t k2 = (k + 1) % K;
        for (size_t set : { k, k2 }) {
            if (!comm->p2p_used[set] || (set == k2 && (int) k2 == comm->p2p_last)) {
                continue;
            }
            for (size_t j = 0; j < n; ++j) {
                if (zeEventHostSynchronize(ev(set, KD, j), UINT64_MAX) != ZE_RESULT_SUCCESS) {
                    GGML_ABORT("[sycl-tp] p2p: waiting for an event set failed");
                }
            }
        }
        if (st_w) {
            st_w->wait_set(0, k);
            st_w->host_wait_ns += ggml_sycl_p2p_stats_t::now() - t_wait0;
            st_w->host_waits++;
        }
        for (size_t e = 0; e < per; ++e) {
            if (zeEventHostReset(comm->p2p_ev[k * per + e]) != ZE_RESULT_SUCCESS) {
                GGML_ABORT("[sycl-tp] p2p: event reset failed");
            }
        }
    }
    comm->p2p_used[k] = 1;
    const int prev = comm->p2p_last;
    comm->p2p_last = (int) k;

    if (f16 && comm->f16_flag == nullptr) {
        comm->f16_flag = sycl::malloc_host<int>(16, q[0]->get_context());
        GGML_ASSERT(comm->f16_flag);
        for (int f = 0; f < 16; ++f) {
            comm->f16_flag[f] = 0;
        }
    }

    auto copy = [&](ze_command_list_handle_t cl, void * dst, const void * src, size_t bytes, ze_event_handle_t sig,
                    std::initializer_list<ze_event_handle_t> waits) {
        ze_event_handle_t w[8];
        uint32_t          nw = 0;
        for (auto e : waits) {
            if (e) {
                w[nw++] = e;
            }
        }
        ze_result_t r;
        if (p2p_exp == 2 || p2p_exp == 5 || bytes == 0) {
            r = nw ? zeCommandListAppendWaitOnEvents(cl, nw, w) : ZE_RESULT_SUCCESS;
            if (r == ZE_RESULT_SUCCESS) {
                r = zeCommandListAppendSignalEvent(cl, sig);
            }
        } else {
            r = zeCommandListAppendMemoryCopy(cl, dst, src, bytes, sig, nw, nw ? w : nullptr);
        }
        if (r != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] p2p: peer copy failed (%d)", (int) r);
        }
    };

    // step 1: every card (f16: converts its partial into its send slot and) pushes it into the next card's slot,
    // after the next card's add of the previous call is done with that slot
    for (size_t j = 0; j < n; ++j) {
        const size_t next = (j + 1) % n;
        const uint8_t * src = (const uint8_t *) tensors[j]->data;
        if (f16) {
            if (comm->f16_flag[j] != 0) {
                static size_t n_over = 0;
                fprintf(stderr, "[sycl-tp] f16 payload OVERFLOW on card %zu (%zu so far): a partial beyond +-65504 was clamped\n",
                        j, ++n_over);
                comm->f16_flag[j] = 0;
            }
            if (bcs && prev >= 0) {
                // the previous call's copy-engine push may still read the send slot
                ze_event_handle_t w = ev((size_t) prev, KB, j);
                if (zeCommandListAppendWaitOnEvents(comm->p2p_cl[j], 1, &w) != ZE_RESULT_SUCCESS) {
                    GGML_ABORT("[sycl-tp] p2p: wait failed");
                }
            }
            if (st && zeCommandListAppendSignalEvent(comm->p2p_cl[j], ev(k, KB, j)) != ZE_RESULT_SUCCESS) {
                GGML_ABORT("[sycl-tp] p2p: signal failed");   // stats: the card's segment is done (kind KB is free without BCS)
            }
            // diagnostic (with STATS only): m more kernel launches of 16 elements before the convert, to read the cost of
            // one launch off the convert time; the convert overwrites what they write
            static const int diag_nop = [] { const char * e = getenv("GGML_SYCL_TP_P2P_DIAG_NOP"); return e ? atoi(e) : 0; }();
            for (int m = 0; st && m < diag_nop; ++m) {
                sycl::half * dn = (sycl::half *) send_slot(j);
                q[j]->parallel_for(sycl::range<1>(16), [=](sycl::id<1> i) { dn[i] = (sycl::half) 0.0f; });
            }
            const float * s    = (const float *) tensors[j]->data;
            sycl::half *  d    = (sycl::half *) send_slot(j);
            int *         flag = comm->f16_flag + j;
            if (p2p_exp != 3 && p2p_exp != 5) {
                q[j]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                    float v = s[i];
                    if (sycl::fabs(v) > 65504.0f) {
                        v     = v > 0.0f ? 65504.0f : -65504.0f;
                        *flag = 1;
                    }
                    d[i] = (sycl::half) v;
                });
            }
            src = send_slot(j);
        } else if (st && zeCommandListAppendSignalEvent(comm->p2p_cl[j], ev(k, KB, j)) != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] p2p: signal failed");
        }
        if (st && zeCommandListAppendSignalEvent(comm->p2p_cl[j], ev(k, KS, j)) != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] p2p: signal failed");       // stats: the convert is done
        }
        ze_event_handle_t wprev = prev >= 0 ? ev((size_t) prev, KD, next) : nullptr;
        if (bcs) {
            // the copy engine starts once the partial (or its f16 copy) is complete on the compute list
            if (zeCommandListAppendSignalEvent(comm->p2p_cl[j], ev(k, KS, j)) != ZE_RESULT_SUCCESS) {
                GGML_ABORT("[sycl-tp] p2p: signal failed");
            }
            copy(comm->p2p_bcs[j], slot(next, j) + na, src + na, nb, ev(k, KB, j), { ev(k, KS, j), wprev });
        }
        copy(comm->p2p_cl[j], slot(next, j), src, na, ev(k, 0, j), { wprev });
    }
    // steps 2..n-1: forward what arrived from the previous card in the step before (each part on the list that carried it)
    if (p2p_exp != 1) {
        for (size_t step = 2; step < n; ++step) {
            for (size_t j = 0; j < n; ++j) {
                const size_t next   = (j + 1) % n;
                const size_t pj     = (j + n - 1) % n;
                const size_t origin = (j + n - (step - 1)) % n;
                if (bcs) {
                    copy(comm->p2p_bcs[j], slot(next, origin) + na, slot(j, origin) + na, nb, ev(k, KB + step - 1, j),
                         { ev(k, KB + step - 2, pj) });
                }
                copy(comm->p2p_cl[j], slot(next, origin), slot(j, origin), na, ev(k, step - 1, j), { ev(k, step - 2, pj) });
            }
        }
    }
    // every card: wait for the copies into it (all made by the previous card) and, with the copy engine, for its own
    // forwards (so add-done also means its slots are no longer read), add, signal add-done
    for (size_t i = 0; i < n; ++i) {
        const size_t      pi = (i + n - 1) % n;
        ze_event_handle_t w[64];
        uint32_t          nw = 0;
        const size_t      ns = p2p_exp == 1 ? 1 : n - 1;
        for (size_t s = 0; s < ns; ++s) {
            w[nw++] = ev(k, s, pi);
            if (bcs) {
                w[nw++] = ev(k, KB + s, pi);
                w[nw++] = ev(k, KB + s, i);   // own copy-engine reads (of the partial or a slot) are over
            }
        }
        std::array<const uint8_t *, 16> op{};
        int no = 0;
        for (size_t j = 0; j < n; ++j) {
            if (j != i) {
                op[no++] = slot(i, j);
            }
        }
        float * o = (float *) tensors[i]->data;
        {
            // arc/combine-fixed: leave the add to this card's next graph (see ggml_sycl_p2p_pending_t)
            ggml_backend_sycl_context * bctx = (ggml_backend_sycl_context *) comm->backends[i]->context;
            if (ggml_sycl_tp_p2p_addfuse() && f16 && !bcs && p2p_exp == 0 && nw <= 64 && bctx->device >= 0 && bctx->device < 64 &&
                !sycl_worker_enabled() && !ggml_sycl_graph_cache_enabled() && !g_ggml_sycl_enable_graph &&
                !g_sycl_p2p_pending[bctx->device].valid) {
                ggml_sycl_p2p_pending_t & pd = g_sycl_p2p_pending[bctx->device];
                pd.ctx = bctx;
                pd.cl  = comm->p2p_cl[i];
                pd.nw  = nw;
                for (uint32_t x = 0; x < nw; ++x) {
                    pd.w[x] = w[x];
                }
                pd.done  = ev(k, KD, i);
                pd.o     = o;
                pd.op    = op;
                pd.no    = no;
                pd.nelem = nelem;
                pd.valid = true;
                g_sycl_p2p_pending_n.fetch_add(1, std::memory_order_release);
                continue;
            }
        }
        if (zeCommandListAppendWaitOnEvents(comm->p2p_cl[i], nw, w) != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] p2p: wait failed");
        }
        if (p2p_exp == 4 || p2p_exp == 5) {
            // speed probe: no add kernel
        } else if (f16 && !own16 && no == 2 && ggml_sycl_tp_p2p_k2()) {
            const sycl::half * a = (const sycl::half *) op[0];
            const sycl::half * b = (const sycl::half *) op[1];
            q[i]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
#pragma clang fp reassociate(off)
                float own = o[idx];
                own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
                float acc = (float) (sycl::half) own;
                acc       = acc + (float) a[idx];
                acc       = acc + (float) b[idx];
                o[idx]    = acc;
            });
        } else if (own16) {
            // arc/combine-fixed: the send slot holds this card's partial clamped and rounded to f16 by the convert
            // kernel, i.e. the value the kernel below recomputes from the f32 tensor
            const sycl::half * own = (const sycl::half *) send_slot(i);
            q[i]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
                float acc = (float) own[idx];
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += (float) ((const sycl::half *) op[s2])[idx];
                }
                o[idx] = acc;
            });
        } else if (f16) {
            q[i]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
                float own = o[idx];
                own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
                float acc = (float) (sycl::half) own;
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += (float) ((const sycl::half *) op[s2])[idx];
                }
                o[idx] = acc;
            });
        } else {
            q[i]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> idx) {
                float acc = o[idx];
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += ((const float *) op[s2])[idx];
                }
                o[idx] = acc;
            });
        }
        if (zeCommandListAppendSignalEvent(comm->p2p_cl[i], ev(k, KD, i)) != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] p2p: signal failed");
        }
    }
    if (st) {
        ggml_sycl_p2p_stats_t::job jb;
        jb.n     = (int) n;
        jb.mode    = 1;
        jb.nelem   = nelem;
        jb.t_enter = host_timer.t0;
        for (size_t j = 0; j < n; ++j) {
            jb.ev[ggml_sycl_p2p_stats_t::SEG][j] = ev(k, KB, j);
            jb.ev[ggml_sycl_p2p_stats_t::CV][j]  = ev(k, KS, j);
            jb.ev[ggml_sycl_p2p_stats_t::P1][j]  = ev(k, 0, j);
            jb.ev[ggml_sycl_p2p_stats_t::P2][j]  = ev(k, p2p_exp == 1 ? 0 : n - 2, j);
            jb.ev[ggml_sycl_p2p_stats_t::AD][j]  = ev(k, KD, j);
        }
        st->push(jb, 0, k, K);
    }
    return true;
}

// arc/combine-overlap: GGML_SYCL_TP_P2P_OVL=<chunks> (2..8; unset or < 2 = off; needs GGML_SYCL_TP_P2P). The P2P ring
// above runs after the segment's last matmul: convert, two hops at the link rate, add, all on the in-order compute
// lists, so the cards wait for the link (~0.8 ms per 768-token combine). Here the matmul that produces the partial
// (the node the meta backend announces through ggml_backend_sycl_comm_allreduce_prepare) is computed in <chunks>
// column ranges by the f16 GEMM route, and after each range its part of the partial is converted and pushed around the
// same one-way ring on copy-engine lists, while the compute engine computes the next range. The all-reduce call then
// only appends: wait for every chunk's arrival, one add kernel, add-done. Same f16 payload, same sum (own partial
// rounded to f16, the others in ascending card order), same scratch slots as the plain ring. Ordering: native Level
// Zero events only. Each card's chunk commands are appended by the thread that submits that card's segment
// (GGML_META_PAR_SUBMIT) and touch only that card's lists; event sets are chosen and reset here, on the main thread,
// before the segment is submitted.
// GGML_SYCL_TP_P2P_OVL=1: no chunking; the whole partial goes to the ring on the copy-engine lists at the all-reduce call
// (any op may end the segment). In every mode the all-reduce call then puts work that does not depend on the sum on
// the compute lists BEFORE the add: the f16 dequantization of the weights of the next segment's first GEMM-route
// matmuls (the meta backend passes the next sub-graphs through ggml_backend_comm_allreduce_next). The matmul finds the
// dequantized weights by pointer and skips its own conversion: same kernels, same data, only the order changes, so
// the ring's hops run while the cards do work they had to do anyway. GGML_SYCL_TP_P2P_OVL_PRE=<MiB> (default 64; 0 =
// off): the most f16 weight data a card holds dequantized ahead (in graph order over the next two sub-graphs, at most
// 8 matrices, none above 128 MiB).
// GGML_SYCL_TP_P2P_OVL_STAT=<n>: every n-th all-reduce is timed with host waits (converts done, copies arrived, adds
// done); averages go to the log.
// GGML_SYCL_TP_P2P_OVL_MINCOLS=<n> (default 257): narrower batches take the plain ring (chunked modes only).
// GGML_SYCL_TP_P2P_OVL_DIAG=1: chunk the GEMM but reduce with the plain ring (cost of the chunking alone).
static int ggml_sycl_tp_ovl_chunks() {
    static const int v = [] {
        const char * e = getenv("GGML_SYCL_TP_P2P_OVL");
        const int    c = e ? atoi(e) : 0;
        return c < 1 ? 0 : (c > 8 ? 8 : c);
    }();
    return v;
}

struct ggml_sycl_tp_predq_entry {
    const void *                                      src0 = nullptr;   // the weight data the matmul will pass
    ggml_type                                         type = GGML_TYPE_COUNT;
    size_t                                            ne   = 0;
    uint64_t                                          gen  = 0;
    std::unique_ptr<ggml_sycl_pool_alloc<sycl::half>> buf;
};
static std::vector<ggml_sycl_tp_predq_entry> g_sycl_tp_predq[GGML_SYCL_MAX_DEVICES];
static std::atomic<uint64_t>                 g_sycl_tp_predq_hits{ 0 };
static uint64_t                              g_sycl_tp_predq_gen = 0;   // main thread only: counts prepare calls of all contexts

// the f16 GEMM route asks for weights that were dequantized during the previous all-reduce; the caller keeps `hold`
// alive as long as it would keep its own conversion buffer
static const sycl::half * ggml_sycl_tp_predq_take(int device, const void * src0, ggml_type type, size_t ne,
                                                  std::unique_ptr<ggml_sycl_pool_alloc<sycl::half>> & hold) {
    if (device < 0 || device >= GGML_SYCL_MAX_DEVICES) {
        return nullptr;
    }
    auto & cache = g_sycl_tp_predq[device];
    for (size_t i = 0; i < cache.size(); ++i) {
        if (cache[i].src0 == src0 && cache[i].type == type && cache[i].ne == ne) {
            g_sycl_tp_predq_bytes[device].fetch_sub((int64_t) (cache[i].ne * sizeof(sycl::half)));
            hold = std::move(cache[i].buf);
            cache.erase(cache.begin() + i);
            g_sycl_tp_predq_hits.fetch_add(1, std::memory_order_relaxed);
            return hold->get();
        }
    }
    return nullptr;
}

// first column of chunk c (c == chunks: one past the last). Equal chunks unless GGML_SYCL_TP_P2P_OVL_SPLIT=<p0,p1,..>
// gives one percentage per chunk (sum 100), e.g. 40,30,20,10: a small last chunk leaves less of the transfer exposed.
static int64_t ggml_sycl_tp_ovl_col(int64_t ncols, int c, int chunks) {
    static const std::vector<int> cum = [] {
        std::vector<int> v;
        const char *     e = getenv("GGML_SYCL_TP_P2P_OVL_SPLIT");
        const int        C = ggml_sycl_tp_ovl_chunks();
        if (e == nullptr || C == 0) {
            return v;
        }
        int sum = 0;
        v.push_back(0);
        for (const char * p = e; *p;) {
            const int x = atoi(p);
            if (x <= 0) {
                break;
            }
            sum += x;
            v.push_back(sum);
            while (*p && *p != ',') {
                ++p;
            }
            if (*p == ',') {
                ++p;
            }
        }
        if ((int) v.size() != C + 1 || sum != 100) {
            fprintf(stderr, "[sycl-tp] ovl: GGML_SYCL_TP_P2P_OVL_SPLIT ignored (needs %d positive percentages that sum to 100)\n", C);
            v.clear();
        } else {
            fprintf(stderr, "[sycl-tp] ovl: chunk split %s percent\n", e);
        }
        return v;
    }();
    if (c >= chunks) {
        return ncols;
    }
    if ((int) cum.size() == chunks + 1) {
        return ncols * cum[c] / 100;
    }
    return ncols * c / chunks;
}

struct ggml_sycl_tp_ovl_reg {
    std::atomic<int>                 n{ 0 };   // cards with an announced node; 0 = nothing announced
    std::atomic<const ggml_tensor *> node[16];
    std::atomic<int>                 sent[16]; // chunks card j has handed to the ring
    float *                          data[16] = {};
    ggml_backend_sycl_comm_context * comm     = nullptr;
    int                              chunks   = 0;
    bool                             stream   = false;
    bool                             f16      = false;
    int64_t                          rows     = 0;
    int64_t                          ncols    = 0;
    size_t                           k        = 0;    // event set of this call
    int                              prev     = -1;   // event set of the previous overlap call, -1 = none
};
static ggml_sycl_tp_ovl_reg g_sycl_tp_ovl;

// event index: per set (n * C + 1) kinds of n events: copy step s (0-based) of chunk c, convert-done of chunk c, add-done
struct ggml_sycl_tp_ovl_ix {
    size_t n, C;
    size_t per() const { return (n * C + 1) * n; }
    size_t cp(size_t set, size_t s, size_t c, size_t dev) const { return set * per() + (s * C + c) * n + dev; }
    size_t sg(size_t set, size_t c, size_t dev) const { return set * per() + ((n - 1) * C + c) * n + dev; }
    size_t dn(size_t set, size_t dev) const { return set * per() + (n * C) * n + dev; }
};

static bool ggml_sycl_tp_ovl_match(const ggml_tensor * dst, const float * dst_dd, int64_t rows, int64_t ncols,
                                   ggml_sycl_tp_ovl_plan * plan) {
    auto &    g = g_sycl_tp_ovl;
    const int n = g.n.load(std::memory_order_acquire);
    for (int j = 0; j < n; ++j) {
        if (g.node[j].load(std::memory_order_acquire) == dst) {
            if (dst_dd != g.data[j] || rows != g.rows || ncols != g.ncols || g.sent[j].load(std::memory_order_acquire) != 0) {
                return false;
            }
            plan->card   = j;
            plan->chunks = g.chunks;
            plan->stream = g.stream;
            return true;
        }
    }
    return false;
}

static void ggml_sycl_tp_ovl_copy(ze_command_list_handle_t cl, void * dst, const void * src, size_t bytes, ze_event_handle_t sig,
                                  std::initializer_list<ze_event_handle_t> waits) {
    ze_event_handle_t w[8];
    uint32_t          nw = 0;
    for (auto e : waits) {
        if (e) {
            w[nw++] = e;
        }
    }
    const ze_result_t r = zeCommandListAppendMemoryCopy(cl, dst, src, bytes, sig, nw, nw ? w : nullptr);
    if (r != ZE_RESULT_SUCCESS) {
        GGML_ABORT("[sycl-tp] ovl: peer copy failed (%d)", (int) r);
    }
}

// card plan.card, phase 0 (right after chunk c's GEMM was submitted): convert chunk c into the send slot and signal
// convert-done, both on the compute list. Phase 1 (after the NEXT chunk's GEMM was submitted, so that the compute
// engine has work even if the driver holds an append until its wait events fire): push chunk c to the next card and
// forward the previous cards' chunk c on the copy-engine list.
static void ggml_sycl_tp_ovl_chunk(const ggml_sycl_tp_ovl_plan & plan, int c, int phase) {
    auto &                           g    = g_sycl_tp_ovl;
    ggml_backend_sycl_comm_context * comm = g.comm;
    const size_t                     n    = comm->backends.size();
    const size_t                     j    = (size_t) plan.card;
    const size_t                     next = (j + 1) % n;
    const size_t                     pj   = (j + n - 1) % n;
    const ggml_sycl_tp_ovl_ix        ix{ n, (size_t) g.chunks };
    const size_t                     k    = g.k;
    const size_t                     sb   = comm->p2p_slot_bytes;
    const int64_t                    e0   = g.rows * ggml_sycl_tp_ovl_col(g.ncols, c, g.chunks);
    const int64_t                    e1   = g.rows * ggml_sycl_tp_ovl_col(g.ncols, c + 1, g.chunks);
    const size_t                     esz  = g.f16 ? sizeof(sycl::half) : sizeof(float);
    const size_t                     off  = (size_t) e0 * esz;
    const size_t                     nb   = (size_t) (e1 - e0) * esz;
    auto slot = [&](size_t holder, size_t origin) -> uint8_t * {
        const size_t s = origin < holder ? origin : origin - 1;
        return (uint8_t *) comm->p2p_buf[holder] + s * sb;
    };
    uint8_t *       send = (uint8_t *) comm->p2p_buf[j] + (n - 1) * sb;
    const uint8_t * src  = (const uint8_t *) g.data[j] + off;
    if (g.f16) {
        src = send + off;
    }
    if (phase == 0) {
      if (g.f16) {
        queue_ptr     q    = ((ggml_backend_sycl_context *) comm->backends[j]->context)->stream();
        const float * s    = g.data[j] + e0;
        sycl::half *  d    = (sycl::half *) send + e0;
        int *         flag = comm->f16_flag + j;
        q->parallel_for(sycl::range<1>((size_t) (e1 - e0)), [=](sycl::id<1> i) {
            float v = s[i];
            if (sycl::fabs(v) > 65504.0f) {
                v     = v > 0.0f ? 65504.0f : -65504.0f;
                *flag = 1;
            }
            d[i] = (sycl::half) v;
        });
      }
      if (zeCommandListAppendSignalEvent(comm->p2p_cl[j], comm->ovl_ev[ix.sg(k, (size_t) c, j)]) != ZE_RESULT_SUCCESS) {
          GGML_ABORT("[sycl-tp] ovl: signal failed");
      }
      return;
    }
    // the next card's slots are free once its add of the previous call is done
    ze_event_handle_t wprev = g.prev >= 0 ? comm->ovl_ev[ix.dn((size_t) g.prev, next)] : nullptr;
    ggml_sycl_tp_ovl_copy(comm->ovl_bcs[j], slot(next, j) + off, src, nb, comm->ovl_ev[ix.cp(k, 0, (size_t) c, j)],
                          { comm->ovl_ev[ix.sg(k, (size_t) c, j)], wprev });
    for (size_t step = 2; step < n; ++step) {
        const size_t origin = (j + n - (step - 1)) % n;
        ggml_sycl_tp_ovl_copy(comm->ovl_bcs[j], slot(next, origin) + off, slot(j, origin) + off, nb,
                              comm->ovl_ev[ix.cp(k, step - 1, (size_t) c, j)],
                              { comm->ovl_ev[ix.cp(k, step - 2, (size_t) c, pj)], wprev });
    }
    g.sent[j].fetch_add(1, std::memory_order_release);
}

static bool ggml_sycl_comm_ovl_init(ggml_backend_sycl_comm_context * comm) {
    const size_t n = comm->backends.size();
    const size_t C = (size_t) ggml_sycl_tp_ovl_chunks();
    std::vector<ze_device_handle_t> zdev(n);
    ze_context_handle_t             zctx = nullptr;
    for (size_t i = 0; i < n; ++i) {
        queue_ptr q = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
        zdev[i]     = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q->get_device());
        zctx        = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q->get_context());
    }
    for (size_t i = 0; i < n; ++i) {
        uint32_t ng = 0;
        zeDeviceGetCommandQueueGroupProperties(zdev[i], &ng, nullptr);
        std::vector<ze_command_queue_group_properties_t> gp(ng, { ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES });
        zeDeviceGetCommandQueueGroupProperties(zdev[i], &ng, gp.data());
        int ord = -1;
        for (uint32_t g = 0; g < ng; ++g) {
            if ((gp[g].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) && !(gp[g].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE)) {
                ord = (int) g;
                break;
            }
        }
        ze_command_list_handle_t cl = nullptr;
        ze_command_queue_desc_t  qd = { ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC };
        qd.ordinal = ord < 0 ? 0 : (uint32_t) ord;
        qd.index   = 0;
        qd.flags   = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        qd.mode    = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        if (ord < 0 || zeCommandListCreateImmediate(zctx, zdev[i], &qd, &cl) != ZE_RESULT_SUCCESS) {
            fprintf(stderr, "[sycl-tp] ovl: no copy-engine list on card %zu (ordinal %d)\n", i, ord);
            return false;
        }
        comm->ovl_bcs.push_back(cl);
    }
    comm->ovl_sets = comm->p2p_sets < 3 ? 32 : comm->p2p_sets;
    const size_t              K = (size_t) comm->ovl_sets;
    const ggml_sycl_tp_ovl_ix ix{ n, C };
    ze_event_pool_desc_t      pd = { ZE_STRUCTURE_TYPE_EVENT_POOL_DESC };
    pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE;
    pd.count = (uint32_t) (K * ix.per());
    if (zeEventPoolCreate(zctx, &pd, (uint32_t) n, zdev.data(), &comm->ovl_pool) != ZE_RESULT_SUCCESS) {
        return false;
    }
    comm->ovl_ev.assign(K * ix.per(), nullptr);
    for (size_t e = 0; e < K * ix.per(); ++e) {
        ze_event_desc_t ed = { ZE_STRUCTURE_TYPE_EVENT_DESC };
        ed.index  = (uint32_t) e;
        ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
        ed.wait   = ZE_EVENT_SCOPE_FLAG_HOST;
        if (zeEventCreate(comm->ovl_pool, &ed, &comm->ovl_ev[e]) != ZE_RESULT_SUCCESS) {
            return false;
        }
    }
    comm->ovl_used.assign(K, 0);
    fprintf(stderr, "[sycl-tp] all-reduce: P2P overlap, tail matmul in %zu column chunks streamed on copy-engine lists (%zu event sets), %zu GPUs\n",
            C, K, n);
    return true;
}

// main thread, before the segment that ends in tensors[] is submitted
static bool ggml_sycl_comm_ovl_prepare(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    auto & g = g_sycl_tp_ovl;
    if (comm->ovl_armed) {
        GGML_ABORT("[sycl-tp] ovl: a prepared all-reduce was never run");
    }
    g.n.store(0, std::memory_order_release);
    // dequantized-ahead weights were meant for the segment after the all-reduce that made them: drop older ones
    ++g_sycl_tp_predq_gen;
    for (auto * b : comm->backends) {
        auto & cache = g_sycl_tp_predq[((ggml_backend_sycl_context *) b->context)->device];
        for (size_t i = cache.size(); i-- > 0;) {
            if (cache[i].gen + 3 < g_sycl_tp_predq_gen) {
                g_sycl_tp_predq_bytes[((ggml_backend_sycl_context *) b->context)->device].fetch_sub((int64_t) (cache[i].ne * sizeof(sycl::half)));
                cache.erase(cache.begin() + i);
                ++comm->ovl_pre_stale;
            }
        }
    }
    const int     C       = ggml_sycl_tp_ovl_chunks();
    const bool    chunked = C >= 2;
    const int64_t p2p_min = ggml_sycl_tp_p2p_min();
    static const bool    tp_events = [] { const char * e = getenv("GGML_SYCL_TP_EVENTS"); return e && atoi(e) != 0; }();
    static const bool    diag      = [] { const char * e = getenv("GGML_SYCL_TP_P2P_OVL_DIAG"); return e && atoi(e) != 0; }();
    static const int64_t mincols   = [] { const char * e = getenv("GGML_SYCL_TP_P2P_OVL_MINCOLS"); return (int64_t) (e ? atoll(e) : 257); }();
    if (C == 0 || p2p_min <= 0 || comm->p2p_state < 0 || comm->ovl_state < 0 || tp_events || ggml_sycl_tp_skip()) {
        return false;
    }
    const size_t n = comm->backends.size();
    if (n < 2 || n > 4 || tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t nelem  = ggml_nelements(tensors[0]);
    const size_t  nbytes = ggml_nbytes(tensors[0]);
    if (nelem == 0 || (int64_t) nbytes < p2p_min) {
        return false;
    }
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != GGML_TYPE_F32 || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != nelem ||
            (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            return false;
        }
    }
    // unchunked: one "chunk" of all elements, no matmul will match it
    // arc/decode-rt2: GGML_SYCL_TP_P2P_OVL_MINBYTES=<bytes> (unset / 0 = off): smaller all-reduces skip the overlap path
    // and take the plain ring of GGML_SYCL_TP_P2P (so the ring can serve decode sizes while prompts keep the overlap)
    static const int64_t ovl_minbytes = [] { const char * e = getenv("GGML_SYCL_TP_P2P_OVL_MINBYTES"); return (int64_t) (e ? atoll(e) : 0); }();
    if (ovl_minbytes > 0 && (int64_t) nbytes < ovl_minbytes) {
        return false;
    }
    const int64_t rows = chunked ? tensors[0]->ne[0] : nelem, ncols = chunked ? tensors[0]->ne[1] : 1;
    if (chunked && (tensors[0]->ne[2] != 1 || tensors[0]->ne[3] != 1 || ncols < mincols || ncols < 16 * C)) {
        return false;
    }
    for (int c = 0; c < C; ++c) {
        if (ggml_sycl_tp_ovl_col(ncols, c + 1, C) <= ggml_sycl_tp_ovl_col(ncols, c, C)) {
            return false;   // an empty chunk
        }
    }
    for (size_t i = 0; chunked && i < n; ++i) {
        if (tensors[i]->op != GGML_OP_MUL_MAT || tensors[i]->ne[0] != rows || tensors[i]->ne[1] != ncols) {
            if (comm->ovl_n_other++ == 0) {
                fprintf(stderr, "[sycl-tp] ovl: a large all-reduce does not end in a 2D MUL_MAT (%s, op %s): plain ring for those\n",
                        tensors[i]->name, ggml_op_name(tensors[i]->op));
            }
            return false;
        }
    }
    auto announce = [&](bool stream) {
        for (size_t j = 0; j < n; ++j) {
            g.node[j].store(tensors[j], std::memory_order_release);
            g.sent[j].store(0, std::memory_order_release);
            g.data[j] = (float *) tensors[j]->data;
        }
        g.comm   = comm;
        g.chunks = C;
        g.stream = stream;
        g.rows   = rows;
        g.ncols  = ncols;
        g.n.store((int) n, std::memory_order_release);
    };
    if (diag && chunked) {
        announce(false);
        return false;
    }
    if (comm->p2p_state == 0) {
        comm->p2p_state = ggml_sycl_comm_p2p_init(comm) ? 1 : -1;
        if (comm->p2p_state < 0) {
            fprintf(stderr, "[sycl-tp] p2p: unavailable, using the other paths\n");
            return false;
        }
    }
    if (comm->ovl_state == 0) {
        comm->ovl_state = ggml_sycl_comm_ovl_init(comm) ? 1 : -1;
        if (comm->ovl_state < 0) {
            fprintf(stderr, "[sycl-tp] ovl: unavailable, plain ring\n");
            return false;
        }
    }
    static const int64_t tp_f16_min = [] { const char * e = getenv("GGML_SYCL_TP_F16"); return e ? atoll(e) : 0; }();
    const bool   f16   = tp_f16_min > 0 && (int64_t) nbytes >= tp_f16_min;
    const size_t pbyte = f16 ? nelem * sizeof(sycl::half) : nbytes;

    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }
    auto drain = [&]() {
        if (g_sycl_p2p_pending_n.load(std::memory_order_acquire) > 0) {
            ggml_sycl_p2p_pending_flush_all();   // arc/read-stack: a ring add left to the next graph (ADDFUSE) goes first
        }
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
        }
        for (auto cl : comm->p2p_bcs) {
            zeCommandListHostSynchronize(cl, UINT64_MAX);
        }
        for (auto cl : g_sycl_p2p_ovl.bcs) {
            zeCommandListHostSynchronize(cl, UINT64_MAX);
        }
        for (auto cl : comm->ovl_bcs) {
            zeCommandListHostSynchronize(cl, UINT64_MAX);
        }
    };
    int prev = comm->ovl_last;
    if (comm->p2p_kind != 2) {
        // first call, or the previous large all-reduce was a plain ring call (other event sets): nothing to order against
        // once everything has drained
        if (comm->p2p_kind == 1) {
            drain();
        }
        prev = -1;
    }
    if (comm->p2p_slot_bytes < GGML_PAD(pbyte, 256)) {
        drain();
        const size_t sb = GGML_PAD(pbyte, 256);
        for (size_t i = 0; i < n; ++i) {
            if (comm->p2p_buf[i]) {
                sycl::free(comm->p2p_buf[i], *q[i]);
            }
            comm->p2p_buf[i] = sycl::malloc_device(n * sb, *q[i]);
            GGML_ASSERT(comm->p2p_buf[i]);
        }
        comm->p2p_slot_bytes = sb;
        fprintf(stderr, "[sycl-tp] p2p: scratch %.1f MiB per card\n", n * sb / 1048576.0);
    }
    // event set: before reusing one, its previous call and the call after it (which waited on its add-done events)
    // must be complete
    const size_t              K = (size_t) comm->ovl_sets;
    const ggml_sycl_tp_ovl_ix ix{ n, (size_t) C };
    const size_t              k = (size_t) comm->ovl_idx;
    comm->ovl_idx = (comm->ovl_idx + 1) % (int) K;
    if (comm->ovl_used[k]) {
        const size_t k2 = (k + 1) % K;
        for (size_t set : { k, k2 }) {
            if (!comm->ovl_used[set]) {
                continue;
            }
            for (size_t j = 0; j < n; ++j) {
                if (zeEventHostSynchronize(comm->ovl_ev[ix.dn(set, j)], UINT64_MAX) != ZE_RESULT_SUCCESS) {
                    GGML_ABORT("[sycl-tp] ovl: waiting for an event set failed");
                }
            }
        }
        for (size_t e = 0; e < ix.per(); ++e) {
            if (zeEventHostReset(comm->ovl_ev[k * ix.per() + e]) != ZE_RESULT_SUCCESS) {
                GGML_ABORT("[sycl-tp] ovl: event reset failed");
            }
        }
    }
    comm->ovl_used[k] = 1;
    if (f16) {
        if (comm->f16_flag == nullptr) {
            comm->f16_flag = sycl::malloc_host<int>(16, q[0]->get_context());
            GGML_ASSERT(comm->f16_flag);
            for (int f = 0; f < 16; ++f) {
                comm->f16_flag[f] = 0;
            }
        }
        for (size_t j = 0; j < n; ++j) {
            if (comm->f16_flag[j] != 0) {
                static size_t n_over = 0;
                fprintf(stderr, "[sycl-tp] f16 payload OVERFLOW on card %zu (%zu so far): a partial beyond +-65504 was clamped\n",
                        j, ++n_over);
                comm->f16_flag[j] = 0;
            }
        }
    }
    g.k    = k;
    g.prev = prev;
    g.f16  = f16;
    comm->ovl_armed = true;
    announce(true);
    return true;
}

// meta backend, before each all-reduce: the per-card sub-graphs that will be submitted after it
// (cgraphs[a * n_backends + j]: sub-graph a + 1 steps ahead for card j)
static void ggml_backend_sycl_comm_allreduce_next(void * comm_ctx_v, struct ggml_cgraph ** cgraphs, int n_ahead) {
    if (comm_ctx_v == nullptr || ggml_sycl_tp_ovl_chunks() == 0) {
        return;
    }
    auto * comm = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    comm->ovl_next.assign(cgraphs, cgraphs + (size_t) n_ahead * comm->backends.size());
}

// main thread, inside the all-reduce call, after the partials were handed to the ring and before the adds: dequantize
// the weights of the next segment's first GEMM-route matmuls on every card's compute list
static void ggml_sycl_comm_ovl_predequant(ggml_backend_sycl_comm_context * comm) {
    static const int64_t pre_bytes = [] { const char * e = getenv("GGML_SYCL_TP_P2P_OVL_PRE"); return (int64_t) (e ? atoll(e) : 64) << 20; }();
    static const bool    gemm_f16  = [] { const char * e = getenv("GGML_SYCL_GEMM_F16"); return e && atoi(e) != 0; }();
    // arc/pool-margin: GGML_SYCL_TP_P2P_OVL_PRE_FA=<n> (unset / 0 = off). The look-ahead ends at a FLASH_ATTN_EXT node whose
    // K holds >= n positions: weights after it are not dequantized ahead. Otherwise the f16 copies of the matrices after
    // the attention (attn_output, the next sub-graph's ffn_gate: ~80 MiB per card at OVL_PRE=128) are held in the pool
    // while the attention allocates its scratch, whose size grows with the window: at a full 475K pool that is ~+80 MiB
    // per card at the peak. Matrices before the attention (q / k / v) still go ahead; the f16 values are the same
    // either way (the matmul dequantizes them itself with the same kernel).
    static const int64_t pre_fa    = [] { const char * e = getenv("GGML_SYCL_TP_P2P_OVL_PRE_FA"); return (int64_t) (e ? atoll(e) : 0); }();
    const size_t n = comm->backends.size();
    const size_t n_ahead = n > 0 ? comm->ovl_next.size() / n : 0;
    if (pre_bytes > 0 && gemm_f16 && n_ahead > 0) {
        for (size_t j = 0; j < n; ++j) {
            ggml_backend_sycl_context * cj    = (ggml_backend_sycl_context *) comm->backends[j]->context;
            auto &                      cache = g_sycl_tp_predq[cj->device];
            int64_t                     total = 0;   // f16 bytes this card holds dequantized ahead
            for (auto & e : cache) {
                total += (int64_t) (e.ne * sizeof(sycl::half));
            }
            bool full = false;
            for (size_t a = 0; a < n_ahead && !full; ++a) {
            ggml_cgraph * cg = comm->ovl_next[a * n + j];
            for (int i = 0; cg != nullptr && i < cg->n_nodes && i < 96 && !full; ++i) {
                ggml_tensor * node = cg->nodes[i];
                if (pre_fa > 0 && node->op == GGML_OP_FLASH_ATTN_EXT && node->src[1] != nullptr && node->src[1]->ne[1] >= pre_fa) {
                    full = true;
                    ++comm->ovl_pre_fa_stop;
                    break;
                }
                if (node->op != GGML_OP_MUL_MAT || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                    continue;
                }
                const ggml_tensor * src0 = node->src[0];
                const ggml_tensor * src1 = node->src[1];
                // the conditions under which ggml_sycl_mul_mat takes the dequantize-to-f16 + GEMM route for this node
                if (src0 == nullptr || src1 == nullptr || !ggml_is_quantized(src0->type) || !ggml_is_contiguous(src0) ||
                    src0->ne[2] != 1 || src0->ne[3] != 1 || src0->data == nullptr || node->type != GGML_TYPE_F32 ||
                    src1->type != GGML_TYPE_F32 || src1->ne[1] < 257 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
                    ggml_backend_buffer_is_sycl_split(src0->buffer)) {
                    continue;
                }
                const size_t ne = (size_t) (src0->ne[0] * src0->ne[1]);
                if (ne == 0 || ne * sizeof(sycl::half) > ((size_t) 128 << 20)) {
                    continue;
                }
                bool have = false;
                for (auto & e : cache) {
                    have = have || e.src0 == src0->data;
                }
                if (have) {
                    continue;
                }
                // in graph order only: the first matrix that does not fit ends the look-ahead (the first one always fits)
                if (cache.size() >= 8 || (!cache.empty() && total + (int64_t) (ne * sizeof(sycl::half)) > pre_bytes)) {
                    full = true;
                    break;
                }
                ggml_sycl_tp_predq_entry e;
                e.src0 = src0->data;
                e.type = src0->type;
                e.ne   = ne;
                e.gen  = g_sycl_tp_predq_gen;
                e.buf  = std::make_unique<ggml_sycl_pool_alloc<sycl::half>>(cj->pool());
                e.buf->alloc(ne);
                const to_fp16_sycl_t to_fp16_sycl = ggml_get_to_fp16_sycl(src0->type, node);
                GGML_ASSERT(to_fp16_sycl != nullptr);
                to_fp16_sycl(src0->data, e.buf->get(), ne, cj->stream());
                total += (int64_t) (ne * sizeof(sycl::half));
                g_sycl_tp_predq_bytes[cj->device].fetch_add((int64_t) (ne * sizeof(sycl::half)));
                cache.push_back(std::move(e));
                ++comm->ovl_pre_n;
            }
            }
        }
    }
    comm->ovl_next.clear();
}

// main thread, after every card's segment has been submitted: the all-reduce of the prepared tensors
static bool ggml_sycl_comm_ovl_finish(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    auto &    g  = g_sycl_tp_ovl;
    const int gn = g.n.load(std::memory_order_acquire);
    if (gn == 0) {
        return false;
    }
    g.n.store(0, std::memory_order_release);   // no more matching
    if (!comm->ovl_armed) {
        return false;   // diagnostic chunking only
    }
    comm->ovl_armed = false;
    const size_t              n = comm->backends.size();
    const size_t              C = (size_t) g.chunks;
    const size_t              k = g.k;
    const ggml_sycl_tp_ovl_ix ix{ n, C };
    for (size_t j = 0; j < n; ++j) {
        if (tensors[j] != g.node[j].load(std::memory_order_acquire) || (float *) tensors[j]->data != g.data[j]) {
            GGML_ABORT("[sycl-tp] ovl: the all-reduce is not the prepared one");
        }
    }
    bool late = false;
    for (size_t j = 0; j < n; ++j) {
        const int sent = g.sent[j].load(std::memory_order_acquire);
        if (sent == 0) {
            // this card's matmul did not take the chunked route: hand the whole partial to the ring now
            ggml_sycl_tp_ovl_plan plan;
            plan.card   = (int) j;
            plan.chunks = (int) C;
            plan.stream = true;
            for (size_t c = 0; c < C; ++c) {
                ggml_sycl_tp_ovl_chunk(plan, (int) c, 0);
                ggml_sycl_tp_ovl_chunk(plan, (int) c, 1);
            }
            late = true;
        } else if (sent != (int) C) {
            GGML_ABORT("[sycl-tp] ovl: card %zu streamed %d of %zu chunks", j, sent, C);
        }
    }
    ggml_sycl_comm_ovl_predequant(comm);
    const size_t sb    = comm->p2p_slot_bytes;
    const int64_t nelem = g.rows * g.ncols;
    const bool    f16   = g.f16;
    for (size_t i = 0; i < n; ++i) {
        const size_t      pi = (i + n - 1) % n;
        ze_event_handle_t w[64];
        uint32_t          nw = 0;
        for (size_t s = 0; s + 1 < n; ++s) {
            for (size_t c = 0; c < C; ++c) {
                w[nw++] = comm->ovl_ev[ix.cp(k, s, c, pi)];   // arrivals
                w[nw++] = comm->ovl_ev[ix.cp(k, s, c, i)];    // own copy-engine reads (partial / send slot / slots)
            }
        }
        {
            // arc/read-stack: GGML_SYCL_TP_P2P_ADDFUSE on this path (see ggml_sycl_p2p_pending_t). Not while
            // GGML_SYCL_TP_P2P_OVL_STAT host-waits for the add-done events right after this call.
            static const bool ovl_stat_on = [] { const char * e = getenv("GGML_SYCL_TP_P2P_OVL_STAT"); return e && atoll(e) > 0; }();
            ggml_backend_sycl_context * bctx = (ggml_backend_sycl_context *) comm->backends[i]->context;
            if (ggml_sycl_tp_p2p_addfuse() && f16 && !ovl_stat_on && nw <= 64 && bctx->device >= 0 && bctx->device < 64 &&
                !sycl_worker_enabled() && !ggml_sycl_graph_cache_enabled() && !g_ggml_sycl_enable_graph &&
                !g_sycl_p2p_pending[bctx->device].valid) {
                ggml_sycl_p2p_pending_t & pd = g_sycl_p2p_pending[bctx->device];
                pd.ctx = bctx;
                pd.cl  = comm->p2p_cl[i];
                pd.nw  = nw;
                for (uint32_t x = 0; x < nw; ++x) {
                    pd.w[x] = w[x];
                }
                pd.done = comm->ovl_ev[ix.dn(k, i)];
                pd.o    = g.data[i];
                pd.no   = 0;
                for (size_t j = 0; j < n; ++j) {
                    if (j != i) {
                        const size_t s = j < i ? j : j - 1;
                        pd.op[pd.no++] = (const uint8_t *) comm->p2p_buf[i] + s * sb;
                    }
                }
                pd.nelem = nelem;
                pd.valid = true;
                g_sycl_p2p_pending_n.fetch_add(1, std::memory_order_release);
                continue;
            }
        }
        if (zeCommandListAppendWaitOnEvents(comm->p2p_cl[i], nw, w) != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] ovl: wait failed");
        }
        std::array<const uint8_t *, 16> op{};
        int no = 0;
        for (size_t j = 0; j < n; ++j) {
            if (j != i) {
                const size_t s = j < i ? j : j - 1;
                op[no++] = (const uint8_t *) comm->p2p_buf[i] + s * sb;
            }
        }
        queue_ptr q = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
        float *   o = g.data[i];
        if (f16) {
            q->parallel_for(sycl::range<1>((size_t) nelem), [=](sycl::id<1> idx) {
                float own = o[idx];
                own       = own > 65504.0f ? 65504.0f : (own < -65504.0f ? -65504.0f : own);
                float acc = (float) (sycl::half) own;
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += (float) ((const sycl::half *) op[s2])[idx];
                }
                o[idx] = acc;
            });
        } else {
            q->parallel_for(sycl::range<1>((size_t) nelem), [=](sycl::id<1> idx) {
                float acc = o[idx];
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += ((const float *) op[s2])[idx];
                }
                o[idx] = acc;
            });
        }
        if (zeCommandListAppendSignalEvent(comm->p2p_cl[i], comm->ovl_ev[ix.dn(k, i)]) != ZE_RESULT_SUCCESS) {
            GGML_ABORT("[sycl-tp] ovl: signal failed");
        }
    }
    comm->ovl_last = (int) k;
    comm->p2p_kind = 2;
    comm->ovl_n_late += late ? 1 : 0;
    const uint64_t nc = ++comm->ovl_n_calls;
    static const int64_t stat_every = [] { const char * e = getenv("GGML_SYCL_TP_P2P_OVL_STAT"); return (int64_t) (e ? atoll(e) : 0); }();
    if (stat_every > 0 && nc % (uint64_t) stat_every == 0) {
        // host waits in stage order: every card's convert, every copy, every add (each span = the slowest card)
        const int64_t t0 = ggml_time_us();
        for (size_t j = 0; j < n; ++j) {
            for (size_t c = 0; c < C; ++c) {
                zeEventHostSynchronize(comm->ovl_ev[ix.sg(k, c, j)], UINT64_MAX);
            }
        }
        const int64_t t1 = ggml_time_us();
        for (size_t j = 0; j < n; ++j) {
            for (size_t s2 = 0; s2 + 1 < n; ++s2) {
                for (size_t c = 0; c < C; ++c) {
                    zeEventHostSynchronize(comm->ovl_ev[ix.cp(k, s2, c, j)], UINT64_MAX);
                }
            }
        }
        const int64_t t2 = ggml_time_us();
        for (size_t j = 0; j < n; ++j) {
            zeEventHostSynchronize(comm->ovl_ev[ix.dn(k, j)], UINT64_MAX);
        }
        const int64_t t3 = ggml_time_us();
        comm->ovl_stat[0] += (double) (t1 - t0);
        comm->ovl_stat[1] += (double) (t2 - t1);
        comm->ovl_stat[2] += (double) (t3 - t2);
        comm->ovl_stat[3] += (double) nelem * (g.f16 ? 2.0 : 4.0);
        if (++comm->ovl_stat_n % 64 == 0) {
            const double m = (double) comm->ovl_stat_n;
            fprintf(stderr, "[sycl-tp] ovl stat: %llu timed all-reduces (mean payload %.1f MB): us from the call's end to converts done %.0f, then to copies arrived %.0f, then to adds done %.0f\n",
                    (unsigned long long) comm->ovl_stat_n, comm->ovl_stat[3] / m / 1e6, comm->ovl_stat[0] / m, comm->ovl_stat[1] / m,
                    comm->ovl_stat[2] / m);
        }
    }
    if (nc == 512 || nc % 65536 == 0) {
        fprintf(stderr, "[sycl-tp] ovl: %llu all-reduces on the copy-engine ring (%llu handed over at the all-reduce call), %llu large ones on the plain ring (not a MUL_MAT); "
                "weights dequantized ahead %llu, used %llu, dropped unused %llu; look-aheads ended at a deep attention %llu\n",
                (unsigned long long) nc, (unsigned long long) comm->ovl_n_late, (unsigned long long) comm->ovl_n_other,
                (unsigned long long) comm->ovl_pre_n, (unsigned long long) g_sycl_tp_predq_hits.load(),
                (unsigned long long) comm->ovl_pre_stale, (unsigned long long) comm->ovl_pre_fa_stop);
    }
    return true;
}

static bool ggml_sycl_comm_allreduce_hostwait(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    const size_t    n    = comm->backends.size();
    const ggml_type type = tensors[0]->type;
    if (n > 16 || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16)) {
        return false;
    }
    const int64_t nelem = ggml_nelements(tensors[0]);
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != type || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != nelem) {
            return false;
        }
    }
    if (nelem == 0) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);
    static const size_t small_max = [] {
        const char * e = getenv("GGML_SYCL_TP_HOSTEV_SMALL");
        return e ? (size_t) atoll(e) : (size_t) 262144;
    }();
    if (nbytes > small_max) {
        return false; // large: ring or host-staged path
    }
    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }
    if (comm->hev_host_bytes < 2 * n * nbytes) {
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
        }
        comm->free_hostev();
        comm->hev_host = sycl::malloc_host<uint8_t>(2 * n * nbytes, q[0]->get_context());
        GGML_ASSERT(comm->hev_host);
        comm->hev_host_bytes = 2 * n * nbytes;
    }
    // Slot reuse is safe with two parities: device j overwrites parity p two calls later, and by then the host has
    // waited for device i's copy of the call in between, which ran after device i's add that read parity p.
    uint8_t * H = comm->hev_host + (size_t) comm->hev_parity * n * nbytes;
    comm->hev_parity ^= 1;

    std::vector<bool> active(n);
    for (size_t j = 0; j < n; ++j) {
        active[j] = (tensors[j]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }
    std::vector<sycl::event> out(n);
    for (size_t j = 0; j < n; ++j) {
        if (active[j]) {
            out[j] = q[j]->memcpy(H + j * nbytes, tensors[j]->data, nbytes);
        }
    }
    for (size_t j = 0; j < n; ++j) {
        if (active[j]) {
            out[j].wait();
        }
    }
    for (size_t i = 0; i < n; ++i) {
        std::array<int, 16> oj{};
        int no = 0;
        for (size_t j = 0; j < n; ++j) {
            if (j != i && active[j]) {
                oj[no++] = (int) j;
            }
        }
        const bool self_active = active[i];
        if (type == GGML_TYPE_F32) {
            float * o = (float *) tensors[i]->data;
            const float * hf = (const float *) H;
            q[i]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> k) {
                float acc = self_active ? o[k] : 0.0f;
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += hf[(int64_t) oj[s2] * nelem + k];
                }
                o[k] = acc;
            });
        } else {
            sycl::half * o = (sycl::half *) tensors[i]->data;
            const sycl::half * hh = (const sycl::half *) H;
            q[i]->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> k) {
                float acc = self_active ? (float) o[k] : 0.0f;
                for (int s2 = 0; s2 < no; ++s2) {
                    acc += (float) hh[(int64_t) oj[s2] * nelem + k];
                }
                o[k] = (sycl::half) acc;
            });
        }
    }
    return true;
}

// v11 large all-reduce: one-way ring all-gather with host waits between steps (no cross-queue events)
static bool ggml_sycl_comm_allreduce_ring_hw(ggml_backend_sycl_comm_context * comm, struct ggml_tensor ** tensors) {
    const size_t    n    = comm->backends.size();
    const ggml_type type = tensors[0]->type;
    if (n < 3 || n > 16 || (type != GGML_TYPE_F32 && type != GGML_TYPE_F16)) {
        return false;
    }
    const int64_t nelem = ggml_nelements(tensors[0]);
    for (size_t i = 0; i < n; ++i) {
        if (tensors[i]->type != type || !ggml_is_contiguous(tensors[i]) || ggml_nelements(tensors[i]) != nelem) {
            return false;
        }
    }
    if (nelem == 0) {
        return true;
    }
    const size_t nbytes = ggml_nbytes(tensors[0]);
    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) comm->backends[i]->context)->stream();
    }
    if (comm->scr_bytes < (n - 1) * nbytes || comm->last_add.size() != n) {
        for (size_t i = 0; i < n; ++i) {
            q[i]->wait();
        }
        if (comm->scr_bytes < (n - 1) * nbytes) {
            comm->free_direct();
            comm->scr.assign(n, nullptr);
            for (size_t i = 0; i < n; ++i) {
                comm->scr[i] = sycl::malloc_device((n - 1) * nbytes, *q[i]);
                GGML_ASSERT(comm->scr[i]);
            }
            comm->scr_bytes = (n - 1) * nbytes;
        }
        comm->last_add.assign(n, sycl::event());
    }
    // every device's previous add must be done reading its scratch before peers write into it again
    for (size_t i = 0; i < n; ++i) {
        comm->last_add[i].wait();
    }
    auto slot_of  = [](size_t origin, size_t holder) { return (int) (origin < holder ? origin : origin - 1); };
    auto slot_ptr = [&](size_t holder, size_t origin) { return (char *) comm->scr[holder] + (size_t) slot_of(origin, holder) * nbytes; };
    std::vector<bool> active(n);
    for (size_t j = 0; j < n; ++j) {
        active[j] = (tensors[j]->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
    }
    for (size_t step = 1; step < n; ++step) {
        std::vector<sycl::event> sent(n);
        for (size_t j = 0; j < n; ++j) {
            const size_t next   = (j + 1) % n;
            const size_t origin = (j + n - (step - 1)) % n;
            const void * srcp = step == 1 ? tensors[j]->data : (const void *) slot_ptr(j, origin);
            sent[j] = q[j]->memcpy(slot_ptr(next, origin), srcp, nbytes);
        }
        for (auto & e : sent) {
            e.wait();
        }
    }
    const std::vector<sycl::event> no_deps;
    for (size_t i = 0; i < n; ++i) {
        int slots[16];
        int n_slots = 0;
        for (size_t o = 0; o < n; ++o) {
            if (o != i && active[o]) {
                slots[n_slots++] = slot_of(o, i);
            }
        }
        if (type == GGML_TYPE_F32) {
            comm->last_add[i] = ggml_sycl_tp_direct_add<float>(q[i], no_deps, (float *) tensors[i]->data,
                                                               (const float *) comm->scr[i], nelem, slots, n_slots, active[i]);
        } else {
            comm->last_add[i] = ggml_sycl_tp_direct_add<sycl::half>(q[i], no_deps, (sycl::half *) tensors[i]->data,
                                                                    (const sycl::half *) comm->scr[i], nelem, slots, n_slots, active[i]);
        }
    }
    return true;
}

static void ggml_sycl_tp_try_direct(ggml_backend_sycl_comm_context * ctx) {
    const char * e_direct = getenv("GGML_SYCL_TP_DIRECT");
    const char * e_hostev = getenv("GGML_SYCL_TP_HOSTEV");
    const bool want_direct = e_direct != nullptr && atoi(e_direct) != 0;
    const bool want_hostev = e_hostev != nullptr && atoi(e_hostev) != 0;
    const char * e_ring = getenv("GGML_SYCL_TP_RING");
    const bool want_ring = e_ring != nullptr && atoi(e_ring) != 0 && ctx->backends.size() >= 3;
    if (!want_direct && !want_hostev && !want_ring) {
        return; // default: host-staged (v2). Direct peer copies froze the test machine; both modes are opt-in.
    }
    const size_t n = ctx->backends.size();
    std::vector<queue_ptr> q(n);
    for (size_t i = 0; i < n; ++i) {
        q[i] = ((ggml_backend_sycl_context *) ctx->backends[i]->context)->stream();
    }
    for (size_t i = 1; i < n; ++i) {
        if (q[i]->get_context() != q[0]->get_context()) {
            fprintf(stderr, "[sycl-tp] all-reduce: host-staged (GPUs are in separate SYCL contexts; set GGML_SYCL_SHARED_CONTEXT=1 for direct copies)\n");
            return;
        }
    }
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < n; ++j) {
            if (i == j) {
                continue;
            }
            sycl::device di = q[i]->get_device(), dj = q[j]->get_device();
            if (!want_direct && !want_ring) {
                continue; // host-event mode needs no peer access
            }
            if (!di.ext_oneapi_can_access_peer(dj, sycl::ext::oneapi::peer_access::access_supported)) {
                fprintf(stderr, "[sycl-tp] all-reduce: host-staged (no peer access %zu -> %zu)\n", i, j);
                return;
            }
            try { di.ext_oneapi_enable_peer_access(dj); } catch (const sycl::exception &) { /* already enabled */ }
        }
    }
    if (want_ring) {
        ctx->ring = true;
        fprintf(stderr, "[sycl-tp] all-reduce: RING peer copies for large tensors (one-way ring, %zu GPUs)\n", n);
    }
    if (want_direct) {
        ctx->direct = true;
        fprintf(stderr, "[sycl-tp] all-reduce: DIRECT peer copies in a shared SYCL context, %zu GPUs (WARNING: froze the test machine)\n", n);
    } else if (want_hostev) {
        ctx->hostev = true;
        fprintf(stderr, "[sycl-tp] all-reduce: HOST-EVENT mode (pinned host buffer, event-ordered, no peer copies), %zu GPUs\n", n);
    }
}

void * ggml_backend_sycl_comm_init(ggml_backend_t * backends, size_t n_backends) try {
    for (size_t i = 0; i < n_backends; ++i) {
        if (!ggml_backend_is_sycl(backends[i])) {
            return nullptr;
        }
    }

    // Initial version: N=2 only. For N!=2, returning null makes the
    // meta-backend skip this backend-specific allreduce entirely.
    if (n_backends < 2) {
        return nullptr;
    }
    if (n_backends > 2) {
        // host-staged N-device allreduce (ggml_sycl_comm_allreduce_n); no device scratch buffers needed
        auto * ctx = new ggml_backend_sycl_comm_context;
        ctx->backends.assign(backends, backends + n_backends);
        ggml_sycl_tp_try_direct(ctx);
        return ctx;
    }

    auto * ctx = new ggml_backend_sycl_comm_context;
    ctx->backends.assign(backends, backends + n_backends);
    auto * sctx0 = (ggml_backend_sycl_context *) backends[0]->context;
    auto * sctx1 = (ggml_backend_sycl_context *) backends[1]->context;
    ctx->buf0 = std::make_unique<ggml_sycl_pool_alloc<uint8_t>>(sctx0->pool());
    ctx->buf1 = std::make_unique<ggml_sycl_pool_alloc<uint8_t>>(sctx1->pool());

#if defined(_WIN32) || defined(_WIN64) // Not supported on Windows
    ctx->comm_exchange = ggml_sycl_comm_exchange;
#else
    // SYCL_ENABLE_DEFAULT_CONTEXTS=1 sets comm_exchange_fast on Linux - PR #30956
    ctx->comm_exchange = (sctx0->stream()->get_context() == sctx1->stream()->get_context())
                       ? ggml_sycl_comm_exchange_fast
                       : ggml_sycl_comm_exchange;
#endif
    ggml_sycl_tp_try_direct(ctx);
    return ctx;
}
catch (const sycl::exception &) { return nullptr; }
catch (...)                     { return nullptr; }

void ggml_backend_sycl_comm_free(void * comm_ctx_v) {
    auto * comm_ctx = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    if (comm_ctx == nullptr) {
        return;
    }
    if (ggml_sycl_tp_stats_on()) {
        g_sycl_tp_stats.print("final");
    }
    if (comm_ctx->direct || comm_ctx->hostev || comm_ctx->ring) {
        try {
            for (auto * b : comm_ctx->backends) {
                ((ggml_backend_sycl_context *) b->context)->stream()->wait();
            }
            comm_ctx->free_direct();
            comm_ctx->free_hostev();
        } catch (...) { /* best effort during shutdown */ }
    }

    // Sync both per-device queues so the pool_alloc destructors don't
    // return memory still in use by the last kernel.
    if (comm_ctx->backends.size() == 2) {
        auto * sctx0 = (ggml_backend_sycl_context *) comm_ctx->backends[0]->context;
        auto * sctx1 = (ggml_backend_sycl_context *) comm_ctx->backends[1]->context;
        try {
            sctx0->stream()->wait();
            sctx1->stream()->wait();
            comm_ctx->free_host();
        } catch (...) { /* best effort during shutdown */ }
    } else if (comm_ctx->backends.size() > 2) {
        try {
            for (auto * b : comm_ctx->backends) {
                ((ggml_backend_sycl_context *) b->context)->stream()->wait();
            }
            comm_ctx->free_hostN();
        } catch (...) { /* best effort during shutdown */ }
    }

    delete comm_ctx;
}


// fa27-up16 (GGML_SYCL_TP_MIRROR=1): the meta backend announces the all-reduce that follows the segment it is about
// to submit. If the native small path takes it, its slot is reserved now and the tensors are registered, so the
// matmul kernels that produce them can write the partials into the host slots (ggml_sycl_tp_mirror_take).
bool ggml_backend_sycl_comm_allreduce_prepare(void * comm_ctx_v, struct ggml_tensor ** tensors) try {
    if (comm_ctx_v != nullptr && ggml_sycl_tp_ovl_chunks() > 0 && !ggml_sycl_tp_mirror_enabled()) {
        return ggml_sycl_comm_ovl_prepare(static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v), tensors);
    }
    if (comm_ctx_v == nullptr || !ggml_sycl_tp_mirror_enabled()) {
        return false;
    }
    auto * comm = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    static const bool tp_events = [] { const char * e = getenv("GGML_SYCL_TP_EVENTS"); return e && atoi(e) != 0; }();
    const size_t n = comm->backends.size();
    if (comm->prep_valid || !comm->hostev || tp_events || ggml_sycl_tp_skip() || n > 16 ||
        tensors[0]->type != GGML_TYPE_F32) {
        return false;
    }
    size_t k     = 0;
    bool   empty = false;
    if (!ggml_sycl_comm_native_slot(comm, tensors, &k, &empty) || empty) {
        return false;
    }
    const size_t slot_bytes = ggml_sycl_comm_native_slot_bytes();
    uint8_t *    H          = comm->nat_host + k * n * slot_bytes;
    comm->prep_data.resize(n);
    for (size_t j = 0; j < n; ++j) {
        auto & e = g_sycl_tp_mirror[j];
        e.nbytes = ggml_nbytes(tensors[j]);
        e.host   = H + j * slot_bytes;
        e.done.store(0, std::memory_order_relaxed);
        e.node.store(tensors[j], std::memory_order_release);
        comm->prep_data[j] = tensors[j]->data;
    }
    g_sycl_tp_mirror_n.store((int) n, std::memory_order_release);
    comm->prep_k     = k;
    comm->prep_valid = true;
    return true;
} catch (const sycl::exception & e) {
    GGML_ABORT("[sycl-tp] mirror: prepare failed: %s", e.what());
}

bool ggml_backend_sycl_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) try {
    if (comm_ctx_v == nullptr) {
        return false;
    }

    auto * comm_ctx = static_cast<ggml_backend_sycl_comm_context *>(comm_ctx_v);
    const size_t n_backends = comm_ctx->backends.size();
    struct ar_timer_t {
        ggml_backend_sycl_comm_context * c;
        bool                             on;
        std::string                      k;
        int64_t                          t0 = 0;
        void drain() {
            if (ggml_sycl_op_timing_mode() != 2) {
                for (auto * b : c->backends) {
                    ((ggml_backend_sycl_context *) b->context)->stream()->wait();
                }
            }
        }
        ar_timer_t(ggml_backend_sycl_comm_context * c, ggml_tensor * t) : c(c) {
            on = ggml_sycl_op_timing_mode() && g_sycl_op_timing_decode.load() == 1;
            if (on) {
                k = "all ALLREDUCE " + std::to_string(ggml_nbytes(t) >> 10) + " KiB";
                drain();
                t0 = ggml_time_us();
            }
        }
        ~ar_timer_t() {
            if (on) {
                drain();
                g_sycl_op_timing.add(k, (ggml_time_us() - t0) / 1e6);
            }
        }
    } ar_timer{ comm_ctx, tensors[0] };

    if (ggml_sycl_tp_skip()) {
        return true; // D3 experiment only: no reduction at all, output is wrong
    }
    ggml_sycl_tp_timer tp_timer;
    tp_timer.nbytes = ggml_nbytes(tensors[0]);

    // v10: periodically cut the cross-queue event chains (see ggml_sycl_tp_maybe_sync)
    struct sync_guard {
        ggml_backend_sycl_comm_context * c;
        ~sync_guard() {
            static const int64_t every = [] {
                const char * e = getenv("GGML_SYCL_TP_SYNC_EVERY");
                return e ? (int64_t) atoll(e) : (int64_t) 256;
            }();
            if (every <= 0 || !(c->hostev || c->ring || c->direct)) {
                return;
            }
            if (++c->n_calls_since_sync >= every) {
                for (auto * b : c->backends) {
                    ((ggml_backend_sycl_context *) b->context)->stream()->wait();
                }
                c->last_add.assign(c->last_add.size(), sycl::event());
                c->n_calls_since_sync = 0;
            }
        }
    } tp_sync_guard{comm_ctx};
    static const bool tp_events = [] { const char * e = getenv("GGML_SYCL_TP_EVENTS"); return e && atoi(e) != 0; }();
    if (ggml_sycl_tp_ovl_chunks() > 0 && ggml_sycl_comm_ovl_finish(comm_ctx, tensors)) {
        return true;
    }
    if (!tp_events && ggml_sycl_comm_allreduce_p2p(comm_ctx, tensors)) {
        return true;
    }
    if (!tp_events) {
        if (comm_ctx->hostev && ggml_sycl_comm_allreduce_native(comm_ctx, tensors)) {
            return true;
        }
        if (comm_ctx->hostev && ggml_sycl_comm_allreduce_hostwait(comm_ctx, tensors)) {
            return true;
        }
        if (comm_ctx->ring && ggml_sycl_comm_allreduce_ring_hw(comm_ctx, tensors)) {
            return true;
        }
    }
    if (comm_ctx->hostev && ggml_sycl_comm_allreduce_hostev(comm_ctx, tensors)) {
        return true;
    }
    if (comm_ctx->ring && ggml_sycl_comm_allreduce_ring(comm_ctx, tensors)) {
        return true;
    }
    if (comm_ctx->direct && ggml_sycl_comm_allreduce_direct(comm_ctx, tensors)) {
        return true;
    }
    if (n_backends > 2) {
        return ggml_sycl_comm_allreduce_n(comm_ctx, tensors);
    }
    // Fast path: N=2, F32/F16, contiguous, matching shapes.
    if (n_backends != 2) {
        return false;
    }
    // Accept F32 or F16 inputs natively (types must match). F16 takes the
    // direct 2-byte memcpy + add path below; other types return false so the
    // meta-backend uses its generic all-reduce.
    if (tensors[0]->type != tensors[1]->type) {
        return false;
    }
    if (tensors[0]->type != GGML_TYPE_F32 && tensors[0]->type != GGML_TYPE_F16) {
        return false;
    }
    if (!ggml_is_contiguous(tensors[0]) || !ggml_is_contiguous(tensors[1])) {
        return false;
    }
    if (ggml_nelements(tensors[0]) != ggml_nelements(tensors[1])) {
        return false;
    }

    const int64_t nelem  = ggml_nelements(tensors[0]);
    const size_t  nbytes = ggml_nbytes(tensors[0]);
    if (nelem == 0) {
        return true;
    }

    auto * ctx0 = (ggml_backend_sycl_context *) comm_ctx->backends[0]->context;
    auto * ctx1 = (ggml_backend_sycl_context *) comm_ctx->backends[1]->context;
    queue_ptr q0 = ctx0->stream();
    queue_ptr q1 = ctx1->stream();

    // Grow per-device byte buffers if needed (4 * nelem bytes each).
    if (comm_ctx->buf_nelem < nelem) {
        comm_ctx->buf0->realloc(nelem * 4);
        comm_ctx->buf1->realloc(nelem * 4);
        comm_ctx->buf_nelem = nelem;
    }
    uint8_t * buf0 = comm_ctx->buf0->get();
    uint8_t * buf1 = comm_ctx->buf1->get();

    // F16 native path: direct 2-byte cross-device copy + add, skipping the
    // F32 round-trip the meta-backend fallback would force. The devices are in separate SYCL
    // contexts (a raw peer-USM q->memcpy would be a silent no-op), so copies go through host memory.
    if (tensors[0]->type == GGML_TYPE_F16) {
        sycl::half * f16_out0 = (sycl::half *) tensors[0]->data;
        sycl::half * f16_out1 = (sycl::half *) tensors[1]->data;
        sycl::half * f16_tmp0 = (sycl::half *) buf0;
        sycl::half * f16_tmp1 = (sycl::half *) buf1;

        comm_ctx->comm_exchange(comm_ctx, q0, q1, f16_tmp0, tensors[1]->data, f16_tmp1, tensors[0]->data, nbytes);

        q0->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                f16_out0[i] = (sycl::half) ((float) f16_out0[i] + (float) f16_tmp0[i]);
            });
        });
        q1->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                f16_out1[i] = (sycl::half) ((float) f16_out1[i] + (float) f16_tmp1[i]);
            });
        });
        return true;
    }

    float * out0 = (float *) tensors[0]->data;
    float * out1 = (float *) tensors[1]->data;

    // BF16 threshold: above this, the PCIe savings from halving the
    // cross-device bytes outweigh the 2 extra compress kernels.
    // Below: stay on the FP32 fast path.  Threshold mirrors the CUDA
    // NCCL allreduce pattern for n_backends=2.
    static constexpr int64_t BF16_THRESHOLD = 32768;

    if (nelem < BF16_THRESHOLD) {
        // FP32 small path: 4 SYCL submissions per allreduce.
        float * tmp0 = (float *) buf0;
        float * tmp1 = (float *) buf1;

        // separate SYCL contexts: a raw peer-USM q->memcpy is a silent no-op, so stage through host memory
        comm_ctx->comm_exchange(comm_ctx, q0, q1, tmp0, tensors[1]->data, tmp1, tensors[0]->data, nbytes);

        q0->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out0[i] += tmp0[i];
            });
        });
        q1->submit([&](sycl::handler & h) {
            h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
                out1[i] += tmp1[i];
            });
        });
        return true;
    }

    // BF16 large path: 6 SYCL submissions per allreduce, but the
    // cross-device memcpy is HALF the bytes. Pure bit-shift
    // conversion (no rounding) — matches ggml's truncating fp32->bf16.
    uint16_t * outbox0 = (uint16_t *) buf0;
    uint16_t * inbox0  = outbox0 + nelem;
    uint16_t * outbox1 = (uint16_t *) buf1;
    uint16_t * inbox1  = outbox1 + nelem;

    // Phase A: compress each device's local partial in parallel.
    q0->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
        outbox0[i] = (uint16_t) (sycl::bit_cast<uint32_t>(out0[i]) >> 16);
    });

    q1->parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
        outbox1[i] = (uint16_t) (sycl::bit_cast<uint32_t>(out1[i]) >> 16);
    });

    // Phase B: exchange the compressed bytes (in-order queues keep this after the compress kernels).
    const size_t bf16_bytes = nelem * sizeof(uint16_t);
    comm_ctx->comm_exchange(comm_ctx, q0, q1, inbox0, outbox1, inbox1, outbox0, bf16_bytes);

    // Phase C: decompress + add into local FP32 partial.
    q0->submit([&](sycl::handler & h) {
        h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
            out0[i] += sycl::bit_cast<float>(((uint32_t) inbox0[i]) << 16);
        });
    });

    q1->submit([&](sycl::handler & h) {
        h.parallel_for(sycl::range<1>(nelem), [=](sycl::id<1> i) {
            out1[i] += sycl::bit_cast<float>(((uint32_t) inbox1[i]) << 16);
        });
    });

    return true;
}
catch (const sycl::exception &) { return false; }
catch (...)                     { return false; }

// LLAMA_DEV_TOPK (arc/decode-step-2, 23 Nov 2026): the candidates of each row of an F32 tensor on this device (one card's
// slice of the logits). Per row, one work-group: maxima of chunks of >= 64 values, the kk-th largest chunk maximum thr
// (bitonic sort in local memory), then every value >= thr is written as (value, col0 + column) into host memory.
// Every value >= thr of the slice is listed (unless flags & 2), and at least kk values are >= thr (if kk <= chunks).
// Row r of out: { int32 n, int32 flags (1 = a NaN in the row, 2 = more than cap values >= thr), float thr, int32 0 },
// then cap x { float value, int32 id }. Enqueued on the backend's queue, valid after the backend synchronizes.
// Returns false (nothing enqueued) when the tensor does not fit.
static bool ggml_backend_sycl_rows_topk(ggml_backend_t backend, const ggml_tensor * t, int64_t nrows, int kk, int cap,
                                        int64_t col0, void ** out) try {
    constexpr int WG  = 512;
    constexpr int NCH = 2048;
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *) backend->context;
    if (t == nullptr || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[1] < nrows || nrows <= 0 ||
            kk <= 0 || cap <= 0 || t->buffer == nullptr || sycl_worker_get(sycl_ctx->device, false) != nullptr) {
        return false;
    }
    const int64_t ne0 = t->ne[0];
    const int64_t ch  = std::max<int64_t>(64, ((ne0 + NCH - 1) / NCH + 15) / 16 * 16);
    const int     nch = (int) ((ne0 + ch - 1) / ch);
    if (nch > NCH) {
        return false;
    }
    kk = std::min(kk, nch);
    const size_t stride = 16 + (size_t) cap * 8;
    const size_t need   = stride * (size_t) nrows;

    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    struct topk_buf { void * p = nullptr; size_t size = 0; };
    static std::mutex mtx;
    static std::unordered_map<const void *, topk_buf> bufs; // per buffer of the tensor (one per context and card)
    void * host = nullptr;
    {
        std::lock_guard<std::mutex> lock(mtx);
        topk_buf & b = bufs[(const void *) t->buffer];
        if (b.size < need) {
            if (b.p) {
                stream->wait();
                sycl::free(b.p, *stream);
            }
            b.p    = sycl::malloc_host(need, *stream);
            b.size = b.p ? need : 0;
        }
        host = b.p;
    }
    if (host == nullptr) {
        return false;
    }

    const char * data = (const char *) t->data;
    const size_t nb1  = t->nb[1];
    char *       base = (char *) host;
    const int    k1   = kk;
    const int    cap1 = cap;
    stream->submit([&](sycl::handler & h) {
        sycl::local_accessor<float, 1> cm(sycl::range<1>(NCH), h);
        sycl::local_accessor<float, 1> srt(sycl::range<1>(NCH), h);
        sycl::local_accessor<int, 1>   cnt(sycl::range<1>(2), h);
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nrows * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
            const int     r   = (int) it.get_group(0);
            const int     tid = (int) it.get_local_id(0);
            const float * x   = (const float *) (data + (size_t) r * nb1);
            if (tid == 0) {
                cnt[0] = 0;
                cnt[1] = 0;
            }
            it.barrier(sycl::access::fence_space::local_space);
            // chunk maxima: one sub-group per chunk, lanes read consecutive values
            auto          sg   = it.get_sub_group();
            const int     sgl  = (int) sg.get_local_linear_id();
            const int     sgn  = (int) sg.get_local_linear_range();
            const int     sgi  = (int) sg.get_group_linear_id();
            const int     nsg  = (int) sg.get_group_linear_range();
            int           nan  = 0;
            for (int c = sgi; c < NCH; c += nsg) {
                float m = -INFINITY;
                if (c < nch) {
                    const int64_t a = (int64_t) c * ch;
                    const int64_t e = sycl::min(ne0, a + ch);
                    for (int64_t i = a + sgl; i < e; i += sgn) {
                        const float v = x[i];
                        nan |= v != v;
                        m = v > m ? v : m;
                    }
                }
                m = sycl::reduce_over_group(sg, m, sycl::maximum<float>());
                if (sgl == 0) {
                    cm[c]  = m;
                    srt[c] = m;
                }
            }
            if (nan) {
                sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(cnt[1]).fetch_or(1);
            }
            it.barrier(sycl::access::fence_space::local_space);
            // bitonic sort, descending
            for (int k = 2; k <= NCH; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    for (int i = tid; i < NCH; i += WG) {
                        const int ixj = i ^ j;
                        if (ixj > i) {
                            const float a    = srt[i];
                            const float b    = srt[ixj];
                            const bool  desc = (i & k) == 0;
                            if (desc ? a < b : a > b) {
                                srt[i]   = b;
                                srt[ixj] = a;
                            }
                        }
                    }
                    it.barrier(sycl::access::fence_space::local_space);
                }
            }
            const float thr = srt[k1 - 1];
            char * o = base + (size_t) r * (16 + (size_t) cap1 * 8);
            for (int c = sgi; c < nch; c += nsg) {
                if (!(cm[c] >= thr)) {
                    continue;
                }
                const int64_t a = (int64_t) c * ch;
                const int64_t e = sycl::min(ne0, a + ch);
                for (int64_t i = a + sgl; i < e; i += sgn) {
                    const float v = x[i];
                    if (v >= thr) {
                        const int p = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                       sycl::access::address_space::local_space>(cnt[0]).fetch_add(1);
                        if (p < cap1) {
                            *(float *)   (o + 16 + (size_t) p * 8)     = v;
                            *(int32_t *) (o + 16 + (size_t) p * 8 + 4) = (int32_t) (col0 + i);
                        }
                    }
                }
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (tid == 0) {
                const int n = cnt[0];
                *(int32_t *) (o + 0)  = n;
                *(int32_t *) (o + 4)  = cnt[1] | (n > cap1 ? 2 : 0);
                *(float *)   (o + 8)  = thr;
                *(int32_t *) (o + 12) = 0;
            }
        });
    });
    *out = host;
    return true;
}
catch (const sycl::exception &) { return false; }
catch (...)                     { return false; }

// arc/draft-chain (LLAMA_MTP_DCHAIN, 26 Nov 2026): the device side of a chained MTP draft under the tensor split. Two
// consecutive decodes of the draft head are linked on the cards, without the host reading anything in between:
//   post (after a pass, per card): the maximum of this card's slice of every logits row, its lowest global id, how many
//         values equal it, a NaN flag and sum(exp(x - max)) go to host memory (one ggml_backend_dchain_rec per row);
//         card 0 also copies the pass's hidden rows (h_nextn) to host memory.
//   pre  (before the next pass's first kernel, per card): the winner of every row over all cards' records (largest
//         maximum, the lowest card on equal maxima), the Q8_0 row of that token from a host copy of token_embd
//         dequantized into the pass's token-embedding input (value = qs * d, as dequantize_row_q8_0), and the hidden
//         rows written by card 0 copied into the pass's hidden-state input: the same bits on every card as the host
//         path uploads. Card 0 notes the token it fed.
// The caller (ggml-backend-meta.cpp) puts an all-reduce between post and pre: it is the cross-card barrier that makes
// every card's records visible before any card's pre kernel runs. Kernels, not memcpy: they must stay on the compute
// list in submission order. Host memory comes from dchain_alloc (USM host, shared context only).
static void * ggml_backend_sycl_dchain_alloc(ggml_backend_t backend, size_t bytes, int kind) try {
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *) backend->context;
    if (bytes == 0 || sycl_worker_get(sycl_ctx->device, false) != nullptr) {
        return nullptr;
    }
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    if (kind == 1) {
        if (dpct::per_device_context_enabled()) {
            return nullptr; // host memory of one context is not visible to the other cards
        }
        void * p = sycl::malloc_host(bytes, *stream);
        if (p != nullptr) {
            memset(p, 0, bytes);
        }
        return p;
    }
    float * p = (float *) sycl::malloc_device(GGML_PAD(bytes, sizeof(float)), *stream);
    if (p != nullptr) {
        const size_t n = GGML_PAD(bytes, sizeof(float)) / sizeof(float);
        stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { p[i] = 0.0f; }).wait();
    }
    return p;
}
catch (const sycl::exception &) { return nullptr; }
catch (...)                     { return nullptr; }

static void ggml_backend_sycl_dchain_free(ggml_backend_t backend, void * p) try {
    if (p == nullptr) {
        return;
    }
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *) backend->context;
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    stream->wait();
    sycl::free(p, *stream);
}
catch (const sycl::exception &) { }
catch (...)                     { }

static bool ggml_backend_sycl_dchain_post(ggml_backend_t backend, const ggml_tensor * logits, int64_t nrows, int64_t col0,
                                          void * rec_host, const ggml_tensor * h_out, void * h_host) try {
    constexpr int WG = 512;
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *) backend->context;
    if (logits == nullptr || logits->type != GGML_TYPE_F32 || !ggml_is_contiguous(logits) || nrows <= 0 || logits->ne[1] < nrows ||
            logits->ne[0] <= 0 || logits->ne[0] > INT32_MAX / 2 || logits->data == nullptr || rec_host == nullptr ||
            sycl_worker_get(sycl_ctx->device, false) != nullptr) {
        return false;
    }
    if (h_out != nullptr && (h_out->type != GGML_TYPE_F32 || !ggml_is_contiguous(h_out) || h_out->ne[1] < nrows ||
                             h_out->data == nullptr || h_host == nullptr)) {
        return false;
    }
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    const int       ne0    = (int) logits->ne[0];
    const char *    data   = (const char *) logits->data;
    const size_t    nb1    = logits->nb[1];
    const int32_t   c0     = (int32_t) col0;
    ggml_backend_dchain_rec * rec = (ggml_backend_dchain_rec *) rec_host;
    stream->submit([&](sycl::handler & h) {
        h.parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nrows * WG), sycl::range<1>(WG)), [=](sycl::nd_item<1> it) {
            const int     r   = (int) it.get_group(0);
            const int     tid = (int) it.get_local_id(0);
            const float * x   = (const float *) (data + (size_t) r * nb1);
            auto          g   = it.get_group();
            float m   = -INFINITY;
            int   nan = 0;
            for (int i = tid; i < ne0; i += WG) {
                const float v = x[i];
                nan |= v != v;
                m = v > m ? v : m;
            }
            m   = sycl::reduce_over_group(g, m, sycl::maximum<float>());
            nan = sycl::reduce_over_group(g, nan, sycl::maximum<int>());
            int   idx = INT32_MAX;
            int   cnt = 0;
            float se  = 0.0f;
            for (int i = tid; i < ne0; i += WG) {
                const float v = x[i];
                if (v == m) {
                    idx = i < idx ? i : idx;
                    cnt++;
                }
                se += sycl::exp(v - m);
            }
            idx = sycl::reduce_over_group(g, idx, sycl::minimum<int>());
            cnt = sycl::reduce_over_group(g, cnt, sycl::plus<int>());
            se  = sycl::reduce_over_group(g, se, sycl::plus<float>());
            if (tid == 0) {
                rec[r].max    = m;
                rec[r].idx    = idx == INT32_MAX ? -1 : c0 + idx;
                rec[r].cnt    = cnt;
                rec[r].flags  = nan;
                rec[r].sumexp = se;
                rec[r].seq    = rec[r].seq + 1;
            }
        });
    });
    if (h_out != nullptr) {
        const int64_t n_embd = h_out->ne[0];
        const char *  hs     = (const char *) h_out->data;
        const size_t  hnb1   = h_out->nb[1];
        float *       hd     = (float *) h_host;
        stream->parallel_for(sycl::range<1>((size_t) (nrows * n_embd)), [=](sycl::id<1> gi) {
            const size_t r = gi[0] / (size_t) n_embd;
            const size_t i = gi[0] % (size_t) n_embd;
            hd[gi[0]] = ((const float *) (hs + r * hnb1))[i];
        });
    }
    return true;
}
catch (const sycl::exception &) { return false; }
catch (...)                     { return false; }

static bool ggml_backend_sycl_dchain_pre(ggml_backend_t backend, ggml_tensor * emb_in, ggml_tensor * h_in, int64_t nrows,
                                         const void * rec_prev, int n_cards, int64_t card_stride, const void * table,
                                         int64_t n_vocab, const void * h_host, void * fed_host, void * win_dev) try {
    ggml_backend_sycl_context * sycl_ctx = (ggml_backend_sycl_context *) backend->context;
    if (emb_in == nullptr || h_in == nullptr || emb_in->type != GGML_TYPE_F32 || h_in->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(emb_in) || !ggml_is_contiguous(h_in) || nrows <= 0 || emb_in->ne[1] < nrows || h_in->ne[1] < nrows ||
            emb_in->ne[0] != h_in->ne[0] || emb_in->ne[0] <= 0 || emb_in->ne[0] % 32 != 0 || emb_in->data == nullptr ||
            h_in->data == nullptr || rec_prev == nullptr || table == nullptr || h_host == nullptr || n_cards <= 0 || n_cards > 16 ||
            win_dev == nullptr || sycl_worker_get(sycl_ctx->device, false) != nullptr) {
        return false;
    }
    const queue_ptr stream = sycl_ctx->stream(sycl_ctx->device, 0);
    const int64_t   n_embd = emb_in->ne[0];
    char *          ed     = (char *) emb_in->data;
    char *          hd     = (char *) h_in->data;
    const size_t    enb1   = emb_in->nb[1];
    const size_t    hnb1   = h_in->nb[1];
    const size_t    row_bytes = (size_t) (n_embd / 32) * 34; // block_q8_0: f16 scale + 32 x int8
    const ggml_backend_dchain_rec * rec = (const ggml_backend_dchain_rec *) rec_prev;
    const uint8_t * tab = (const uint8_t *) table;
    const float *   hs  = (const float *) h_host;
    int32_t *       fed = (int32_t *) fed_host;
    int32_t *       win = (int32_t *) win_dev; // device memory: the winner of each row
    const int       nc  = n_cards;
    const int64_t   cs  = card_stride;
    const int32_t   nv  = (int32_t) n_vocab;
    // the winner of every row, once (the records are in host memory: read them here, not per element below)
    stream->parallel_for(sycl::range<1>((size_t) nrows), [=](sycl::id<1> ri) {
        const size_t r = ri[0];
        float   best = -INFINITY;
        int32_t id   = -1;
        for (int c = 0; c < nc; ++c) {
            const ggml_backend_dchain_rec q = rec[(size_t) c * (size_t) cs + r];
            if (q.idx >= 0 && (id < 0 || q.max > best)) {
                best = q.max;
                id   = q.idx;
            }
        }
        win[r] = id >= 0 && id < nv ? id : -1;
        if (fed != nullptr) {
            fed[r] = id;
        }
    });
    stream->parallel_for(sycl::range<1>((size_t) (nrows * n_embd)), [=](sycl::id<1> gi) {
        const size_t  r  = gi[0] / (size_t) n_embd;
        const size_t  i  = gi[0] % (size_t) n_embd;
        const int32_t id = win[r];
        float v = 0.0f;
        if (id >= 0) {
            const uint8_t * blk = tab + (size_t) id * row_bytes + (i >> 5) * 34;
            const uint16_t  db  = (uint16_t) ((uint16_t) blk[0] | ((uint16_t) blk[1] << 8));
            const float     d   = (float) sycl::bit_cast<sycl::half>(db);
            v = (float) (int8_t) blk[2 + (i & 31)] * d;
        }
        ((float *) (ed + r * enb1))[i] = v;
        ((float *) (hd + r * hnb1))[i] = hs[gi[0]];
    });
    return true;
}
catch (const sycl::exception &) { return false; }
catch (...)                     { return false; }

static void *ggml_backend_sycl_reg_get_proc_address(ggml_backend_reg_t reg, const char *name) {
    GGML_UNUSED(reg);

    // gen-overlap r2 (LLAMA_SRV_STAGGER): per-thread sync tag (GGML_SYCL_SYNC_OWN) and direct mode (no worker)
    if (strcmp(name, "ggml_backend_set_sync_tag") == 0) {
        return (void *) ggml_backend_sycl_set_sync_tag;
    }
    if (strcmp(name, "ggml_backend_set_direct") == 0) {
        return (void *) ggml_backend_sycl_set_direct;
    }
    if (strcmp(name, "ggml_backend_get_whole_wait_count") == 0) {
        return (void *) ggml_backend_sycl_get_whole_wait_count;
    }
    if (strcmp(name, "ggml_backend_get_host_waits") == 0) {
        return (void *) ggml_backend_sycl_get_host_waits;
    }
    if (strcmp(name, "ggml_backend_rows_topk") == 0) {
        return (void *) ggml_backend_sycl_rows_topk;
    }
    // arc/draft-chain (LLAMA_MTP_DCHAIN)
    if (strcmp(name, "ggml_backend_dchain_alloc") == 0) {
        return (void *) ggml_backend_sycl_dchain_alloc;
    }
    if (strcmp(name, "ggml_backend_dchain_free") == 0) {
        return (void *) ggml_backend_sycl_dchain_free;
    }
    if (strcmp(name, "ggml_backend_dchain_post") == 0) {
        return (void *) ggml_backend_sycl_dchain_post;
    }
    if (strcmp(name, "ggml_backend_dchain_pre") == 0) {
        return (void *) ggml_backend_sycl_dchain_pre;
    }

    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        if (dpct::per_device_context_enabled()) {
            // row split copies activations/results between devices and waits on events of other devices' queues:
            // neither works across SYCL contexts
            static bool warned = false;
            if (!warned) {
                warned = true;
                fprintf(stderr, "[sycl] GGML_SYCL_CONTEXT_PER_DEVICE: row split (--split-mode row) is disabled (cross-context copies and events)\n");
            }
            return nullptr;
        }
        return (void *)ggml_backend_sycl_split_buffer_type;
    }

    // Tensor parallelism (--split-mode tensor) entry points.
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_sycl_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_sycl_comm_free;
    }
    if (strcmp(name, "ggml_backend_graph_epoch_hold") == 0) {
        return (void *)ggml_backend_sycl_graph_epoch_hold;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_sycl_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_next") == 0) {
        return (void *)ggml_backend_sycl_comm_allreduce_next;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_prepare") == 0) {
        return (void *)ggml_backend_sycl_comm_allreduce_prepare;
    }

    // SYCL doesn't support registering host memory, left here for reference
    // "ggml_backend_register_host_buffer"
    // "ggml_backend_unregister_host_buffer"
    GGML_UNUSED(name);
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_sycl_reg_interface = {
    /* .get_name          = */ ggml_backend_sycl_reg_get_name,
    /* .get_device_count  = */ ggml_backend_sycl_reg_get_device_count,
    /* .get_device        = */ ggml_backend_sycl_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_sycl_reg_get_proc_address,
};


// backend registry

ggml_backend_reg_t ggml_backend_sycl_reg() {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_reg\n");
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_check_sycl();
            ggml_backend_sycl_reg_context * ctx = new ggml_backend_sycl_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            for (int i = 0; i < ggml_sycl_info().device_count; i++) {
                ggml_backend_sycl_device_context * dev_ctx = new ggml_backend_sycl_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_SYCL_NAME + std::to_string(i);

                ggml_sycl_set_device(i);

                dpct::device_info prop;
                SYCL_CHECK(CHECK_TRY_ERROR(dpct::get_device_info(
                    prop, dpct::dev_mgr::instance().get_device(i))));

                dev_ctx->description = prop.get_name();
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface       = */ ggml_backend_sycl_device_interface,
                    /* .reg         = */ &reg,
                    /* .context     = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_sycl_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

static void set_device_active(int device) {
    ggml_sycl_device_info & info = ggml_sycl_info();
    info.devices[device].active = true;
    int cnt = 0;
    for (int i = 0; i < info.device_count; i++) {
        if (info.devices[i].active)
            cnt++;
    }
    info.active_device_count = cnt;
}

ggml_backend_t ggml_backend_sycl_init(int device) {
    GGML_SYCL_DEBUG("[SYCL] call ggml_backend_sycl_init. device=%d\n", device);
    ggml_check_sycl();

    check_allow_gpu_index(device);

    ggml_backend_sycl_context * ctx = new ggml_backend_sycl_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: error: failed to allocate context\n", __func__);
        return nullptr;
    };

    set_device_active(device);
    ggml_backend_t sycl_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_sycl_guid(),
        /* .iface   = */ ggml_backend_sycl_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_sycl_reg(), device),
        /* .context = */ ctx
    };

    return sycl_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_sycl_reg)
