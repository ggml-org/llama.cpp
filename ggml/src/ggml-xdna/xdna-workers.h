#pragma once

// Host worker pool for parallel packing/unpacking; uses OpenMP when XDNA_OPENMP is enabled so threads are shared with ggml-cpu.

#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class xdna_workers {
  public:
    xdna_workers() = default;
    ~xdna_workers();
    xdna_workers(const xdna_workers &)             = delete;
    xdna_workers & operator=(const xdna_workers &) = delete;

    // How many threads work at once, counting the one that asks: 1 or less leaves it alone. Threads are added when
    // more are asked for than there are; they are not removed when fewer are, they just stay out of the loops.
    void set_threads(uint32_t threads);

    uint32_t get_threads() const { return limit; }

    // Runs task(0) ... task(in_count - 1), each once, in any order and several at once, and returns when all of
    // them have ended. One loop at a time: it is not to be called from two threads, nor from inside a task.
    void for_each(uint32_t in_count, const std::function<void(uint32_t)> & task);

    // Park OpenMP worker threads on a condition variable while waiting for NPU completion so spinning threads do not throttle NPU clocks/bandwidth.
    void while_parked(const std::function<void()> & fn);

  private:
    void run(uint32_t index);  // what a thread of the pool does until the pool is destroyed
    void work();               // takes tasks of the loop that is running until none is left

    std::vector<std::thread>              threads_arr;
    std::mutex                            mutex;
    std::condition_variable               wake;       // a loop has started, or the pool ends
    std::condition_variable               idle;       // the last task of a loop has ended
    const std::function<void(uint32_t)> * task  = nullptr;
    uint32_t                              count = 0;  // tasks of the loop
    uint32_t                              next  = 0;  // the next one to take
    uint32_t                              done  = 0;  // the ones that have ended
    uint64_t                              loop  = 0;  // number of the loop, for the threads to see a new one
    uint32_t                              limit = 1;
    bool                                  stop  = false;
};
