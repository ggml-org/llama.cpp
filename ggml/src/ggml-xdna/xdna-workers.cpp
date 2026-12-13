#include "xdna-workers.h"

#ifdef XDNA_OPENMP
#    include <omp.h>
#endif

xdna_workers::~xdna_workers() {
    {
        std::lock_guard<std::mutex> lock(mutex);
        stop = true;
    }
    wake.notify_all();
    for (std::thread & cur_thread : threads_arr) {
        cur_thread.join();
    }
}

void xdna_workers::set_threads(uint32_t threads) {
    const uint32_t wanted = threads < 1 ? 1 : threads;
    {
        std::lock_guard<std::mutex> lock(mutex);
        limit = wanted;
    }
#ifndef XDNA_OPENMP
    // the thread that asks is one of them
    while (threads_arr.size() + 1 < wanted) {
        threads_arr.emplace_back(&xdna_workers::run, this, uint32_t(threads_arr.size()));
    }
#endif
}

void xdna_workers::for_each(uint32_t in_count, const std::function<void(uint32_t)> & in_task) {
    if (in_count == 0) {
        return;
    }
#ifdef XDNA_OPENMP
    if (in_count > 1 && limit > 1) {
        const int threads = int(limit);
        const int count   = int(in_count);
#    pragma omp parallel for schedule(dynamic, 1) num_threads(threads)
        for (int i = 0; i < count; i++) {
            in_task(uint32_t(i));
        }
        return;
    }
#endif
    if (in_count == 1 || limit <= 1 || threads_arr.empty()) {
        for (uint32_t i = 0; i < in_count; i++) {
            in_task(i);
        }
        return;
    }
    {
        std::lock_guard<std::mutex> lock(mutex);
        task  = &in_task;
        count = in_count;
        next  = 0;
        done  = 0;
        loop++;
    }
    wake.notify_all();
    work();
    std::unique_lock<std::mutex> lock(mutex);
    idle.wait(lock, [this] { return done == count; });
    task = nullptr;
}

void xdna_workers::while_parked(const std::function<void()> & fn) {
#ifdef XDNA_OPENMP
    if (limit > 1) {
        std::mutex              park_mutex;
        std::condition_variable park_wake;
        bool                    ended   = false;
        const int               threads = int(limit);
#    pragma omp parallel num_threads(threads)
        {
            if (omp_get_thread_num() == 0) {
                fn();
                {
                    std::lock_guard<std::mutex> lock(park_mutex);
                    ended = true;
                }
                park_wake.notify_all();
            } else {
                std::unique_lock<std::mutex> lock(park_mutex);
                park_wake.wait(lock, [&ended] { return ended; });
            }
        }
        return;
    }
#endif
    fn();
}

void xdna_workers::run(uint32_t index) {
    uint64_t seen = 0;
    for (;;) {
        {
            std::unique_lock<std::mutex> lock(mutex);
            wake.wait(lock, [&] { return stop || loop != seen; });
            if (stop) {
                return;
            }
            seen = loop;
            // the threads beyond the limit stay out
            if (index + 1 >= limit) {
                continue;
            }
        }
        work();
    }
}

void xdna_workers::work() {
    for (;;) {
        const std::function<void(uint32_t)> * cur_function = nullptr;
        uint32_t                              index        = 0;
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (task == nullptr || next >= count) {
                return;
            }
            cur_function = task;
            index        = next++;
        }
        (*cur_function)(index);
        {
            std::lock_guard<std::mutex> lock(mutex);
            done++;
            if (done == count) {
                idle.notify_all();
            }
        }
    }
}
