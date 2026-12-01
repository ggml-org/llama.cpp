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

// Opens one HRX device the owned-group way, for the tests and the HIP smoke tool.
//
// hrx-system 5fbb30ba84 removed the process-wide hrx_gpu_initialize/_shutdown/_device_count/_device_get lifecycle and
// replaced it with runtime -> device_group -> device -> queue -> stream. Every small tool in this tree used the old
// four-call sequence, so the sequence is spelled once here instead of three times: create a runtime, ask it for the
// AMD endpoint inventory, create a group with those URIs, hand back the first device whose ARCHITECTURE reads, and
// keep the queue the device's streams are created on.
//
// The order of destruction is the SDK's: stream, queue, device, group, runtime.

#pragma once

#include "hrx_runtime.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

struct hrx_owned_device {
    hrx_runtime_t      runtime = nullptr;
    hrx_device_group_t group   = nullptr;
    hrx_device_t       device  = nullptr;
    // Family 0, ordinal 0: the provisioned compute queue (dispatch + transfer roles) every HRX stream here uses.
    hrx_queue_t        queue   = nullptr;
    std::string        architecture;

    ~hrx_owned_device() {
        if (queue != nullptr) {
            hrx_queue_release(queue);
        }
        if (device != nullptr) {
            hrx_device_release(device);
        }
        if (group != nullptr) {
            hrx_device_group_release(group);
        }
        if (runtime != nullptr) {
            hrx_runtime_release(runtime);
        }
    }

    // Returns true when a device opened (|architecture| is filled). On failure returns false and, when |error| is not
    // null, leaves a one-line reason there -- the callers print it as their skip message.
    bool open(std::string * error) {
        // Runtime: the owner of the execution services. Devices are discovered from it, never created directly.
        hrx_status_t status = hrx_runtime_create(nullptr, hrx_host_allocator_system(), &runtime);
        if (!hrx_status_is_ok(status)) {
            return fail(error, status, "hrx_runtime_create");
        }
        size_t              info_count = 0;
        hrx_device_info_t * infos      = nullptr;
        status = hrx_runtime_query_available_devices(runtime, "amdgpu", hrx_host_allocator_system(), &info_count,
                                                     &infos);
        if (!hrx_status_is_ok(status)) {
            return fail(error, status, "hrx_runtime_query_available_devices");
        }
        std::vector<hrx_device_create_params_t> params;
        params.reserve(info_count);
        for (size_t i = 0; i < info_count; ++i) {
            const size_t uri_length = infos[i].uri != nullptr ? std::strlen(infos[i].uri) : 0;
            // An entry with no path (scheme + "://") selects nothing.
            if (uri_length == 0 || infos[i].uri[uri_length - 1] == '/') {
                continue;
            }
            params.push_back({ infos[i].uri, HRX_WAIT_FLAG_NONE });
        }
        if (params.empty()) {
            hrx_host_allocator_free(hrx_host_allocator_system(), infos);
            return fail(error, "no AMD GPU endpoint in the HRX inventory");
        }
        // The group borrows the URIs for the duration of the call only, so the inventory is freed afterwards.
        status = hrx_device_group_create(runtime, params.size(), params.data(), &group);
        hrx_host_allocator_free(hrx_host_allocator_system(), infos);
        if (!hrx_status_is_ok(status)) {
            group = nullptr;
            return fail(error, status, "hrx_device_group_create");
        }
        const size_t device_count = hrx_device_group_device_count(group);
        for (size_t i = 0; i < device_count; ++i) {
            hrx_device_t candidate = hrx_device_group_get_device(group, i);
            if (candidate == nullptr) {
                continue;
            }
            hrx_device_retain(candidate);
            if (!read_string_property(candidate, HRX_DEVICE_PROPERTY_ARCHITECTURE, architecture)) {
                hrx_device_release(candidate);
                continue;
            }
            device = candidate;
            queue  = hrx_device_get_queue(device, 0, 0);
            if (queue != nullptr) {
                hrx_queue_retain(queue);
            } else if (!hrx_status_is_ok(hrx_queue_acquire(device, 0, nullptr, &queue))) {
                queue = nullptr;
            }
            return true;
        }
        return fail(error, "no HRX device reported an architecture");
    }

  private:
    static bool fail(std::string * error, const char * what) {
        if (error != nullptr) {
            *error = what;
        }
        return false;
    }

    static bool fail(std::string * error, hrx_status_t status, const char * what) {
        if (error == nullptr) {
            hrx_status_ignore(status);
            return false;
        }
        char * message = nullptr;
        size_t length  = 0;
        if (hrx_status_is_ok(hrx_status_to_string(status, &message, &length)) && message != nullptr) {
            *error = std::string(what) + ": " + std::string(message, length);
            hrx_status_free_message(message);
        } else {
            *error = what;
        }
        hrx_status_ignore(status);
        return false;
    }

    static bool read_string_property(hrx_device_t device, hrx_device_property_t property, std::string & out) {
        std::vector<char> buffer(64);
        while (buffer.size() <= 4096) {
            hrx_status_t status = hrx_device_get_property(device, property, buffer.data(), buffer.size());
            if (hrx_status_is_ok(status)) {
                out = std::string(buffer.data());
                return true;
            }
            if (hrx_status_code(status) != HRX_STATUS_OUT_OF_RANGE) {
                hrx_status_ignore(status);
                return false;
            }
            hrx_status_ignore(status);
            buffer.resize(buffer.size() * 2);
        }
        return false;
    }
};
