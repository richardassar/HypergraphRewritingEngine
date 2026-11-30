#pragma once
// A job split into n tasks, of which the last to finish runs the join.
//
// run() stores n, then submits the tasks. Each task decrements the count with acq_rel after its
// work, and the task that takes it to zero runs the join, which therefore reads every task's
// writes. A join may start another FanIn. verification/genmc/fan_in_cascade.cpp checks two
// stages, the second started by the first's join, as StepStatisticsJobs runs a step's pool and
// its finish.
//
// Host only.

#include "hgcommon/namespace.hpp"

#include <atomic>
#include <cstddef>

namespace HG_NAMESPACE {
namespace common {

class FanIn {
public:
    // Runs task(i) for i < n and then join(), once, on the thread that finishes last. Tasks
    // 1..n-1 go to `submit`; task 0 runs on the calling thread when `first_here`, else it is
    // submitted too. n > 0. The FanIn outlives every task.
    template <class Submit, class Task, class Join>
    void run(size_t n, Submit&& submit, Task task, Join join, bool first_here) {
#if !defined(HG_CALIBRATE_FAN_IN_ARM_LATE)
        left_.store(n, std::memory_order_relaxed);
#endif
        auto one = [this, task, join](size_t i) {
            task(i);
            if (arrive()) join();
        };
        for (size_t i = first_here ? 1 : 0; i < n; ++i) submit([one, i] { one(i); });
#if defined(HG_CALIBRATE_FAN_IN_ARM_LATE)
        // Model-checker calibration: the count is stored after the tasks are submitted.
        left_.store(n, std::memory_order_relaxed);
#endif
        if (first_here) one(0);
    }

private:
    bool arrive() {
#if defined(HG_CALIBRATE_FAN_IN_RELAXED)
        // Model-checker calibration: the join does not acquire the other tasks' writes.
        return left_.fetch_sub(1, std::memory_order_relaxed) == 1;
#else
        return left_.fetch_sub(1, std::memory_order_acq_rel) == 1;
#endif
    }

    std::atomic<size_t> left_{0};
};

}  // namespace common
}  // namespace HG_NAMESPACE
