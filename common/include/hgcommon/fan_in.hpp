#pragma once
// A job split into n tasks, of which the last to finish runs the join.
//
// run() stores n, then submits the tasks. Each task decrements the count with acq_rel after its
// work, and the task that takes it to zero runs the join, which therefore reads every task's
// writes. A join may start another FanIn. verification/genmc/fan_in_cascade.cpp checks two
// stages, the second started by the first's join, as StepStatisticsJobs runs a step's pool and
// its finish.
//
// The task and the join are held in the FanIn. Each submitted closure is the FanIn's address and
// the task index, 16 bytes. libstdc++'s std::function stores up to 16 bytes inline (the MSVC and
// libc++ buffers are larger), so a submit allocates nothing on every supported library. Under
// libstdc++ a task or join with more than 16 bytes of captures allocates once per run.
//
// Host only.

#include "hgcommon/namespace.hpp"

#include <atomic>
#include <cassert>
#include <cstddef>
#include <functional>
#include <utility>

namespace HG_NAMESPACE {
namespace common {

class FanIn {
public:
    // Runs task(i) for i < n and then join(), once, on the thread that finishes last. Tasks
    // 1..n-1 go to `submit`; task 0 runs on the calling thread when `first_here`, else it is
    // submitted too. n > 0. The FanIn outlives every task and runs one job at a time: run
    // replaces the stored task and join, so it is called again only after the previous join has
    // returned.
    template <class Submit, class Task, class Join>
    void run(size_t n, Submit&& submit, Task task, Join join, bool first_here) {
        assert(n > 0 && "FanIn::run needs at least one task");
        task_ = std::move(task);
        join_ = std::move(join);
#if !defined(HG_CALIBRATE_FAN_IN_ARM_LATE)
        left_.store(n, std::memory_order_relaxed);
#endif
        for (size_t i = first_here ? 1 : 0; i < n; ++i) submit([this, i] { one(i); });
#if defined(HG_CALIBRATE_FAN_IN_ARM_LATE)
        // Model-checker calibration: the count is stored after the tasks are submitted.
        left_.store(n, std::memory_order_relaxed);
#endif
        if (first_here) one(0);
    }

private:
    void one(size_t i) {
        task_(i);
        if (arrive()) join_();
    }

    bool arrive() {
#if defined(HG_CALIBRATE_FAN_IN_RELAXED)
        // Model-checker calibration: the join does not acquire the other tasks' writes.
        return left_.fetch_sub(1, std::memory_order_relaxed) == 1;
#else
        return left_.fetch_sub(1, std::memory_order_acq_rel) == 1;
#endif
    }

    std::function<void(size_t)> task_;
    std::function<void()> join_;
    std::atomic<size_t> left_{0};
};

}  // namespace common
}  // namespace HG_NAMESPACE
