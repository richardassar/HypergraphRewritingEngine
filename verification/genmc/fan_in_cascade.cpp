// GenMC harness: hgcommon::FanIn in two stages, the second started by the first's join, as
// StepStatisticsJobs (paclet_source/paclet_support.cpp) runs a step's pool and then its finish.
//
// THE PROTOCOL. FanIn::run stores the task count, then submits the tasks. Each task decrements
// the count with acq_rel after its work; the task that takes it to zero runs the join, which
// reads every task's writes. StepStatisticsJobs::pool submits every pool task; the last one's
// join builds the StepPoolFinish from the parts and runs the finish tasks with task 0 on its own
// thread; the last finish task writes the pooled record. The overlap rows (rows_join) are one
// stage of the same shape.
//
// THE SHAPE. Each submit starts a thread. Stage 1: two tasks, both submitted, each writing its
// part. Its join sums the parts and runs stage 2: two tasks, task 1 submitted and task 0 run
// by the joining thread, each writing its output from the sum. Stage 2's join writes the result
// from both outputs. Main joins every thread started, including those started by tasks.
//
// THE PROPERTY. Each join runs once, and the result is the one the parts determine. A join that
// reads a part or an output without its writer's release is a race the checker reports.
//
// CALIBRATION. -DHG_CALIBRATE_FAN_IN_ARM_LATE stores the count after submitting the tasks, so a
// task can finish before the count exists. -DHG_CALIBRATE_FAN_IN_RELAXED decrements relaxed, so
// the join does not acquire the other task's writes.
//
// GENMC-ARGS: --disable-estimation
// GENMC-BOUND: no weak compare-exchange; 10 complete executions (exhaustive).
// GENMC-EXPECT: pass
// GENMC-CALIBRATE: -DHG_CALIBRATE_FAN_IN_ARM_LATE
// GENMC-CALIBRATE: -DHG_CALIBRATE_FAN_IN_RELAXED
#include "genmc_support.hpp"
#include "hgcommon/fan_in.hpp"

#include <atomic>
#include <cassert>
#include <functional>
#include <pthread.h>

namespace {

constexpr int kMaxThreads = 4;
pthread_t g_threads[kMaxThreads];
std::atomic<int> g_started{0};

void* run_job(void* arg) {
    auto* f = static_cast<std::function<void()>*>(arg);
    (*f)();
    delete f;
    return nullptr;
}

void submit(std::function<void()> f) {
    const int i = g_started.fetch_add(1, std::memory_order_relaxed);
    assert(i < kMaxThreads);
    pthread_create(&g_threads[i], nullptr, run_job, new std::function<void()>(std::move(f)));
}

// The two FanIns live in main, as a step's live in its Step: a FanIn holds its task and join in
// std::function members, and a global with a destructor registers it through __cxa_atexit, which
// the checker cannot execute.
hgcommon::FanIn* g_pool;
hgcommon::FanIn* g_finish;
int g_part[2];
int g_sum;
int g_out[2];
int g_result;
std::atomic<int> g_pool_joins{0};
std::atomic<int> g_finish_joins{0};

void finish_stage() {
    g_finish->run(
        2, submit, [](size_t t) { g_out[t] = g_sum * static_cast<int>(t + 1); },
        [] {
            g_finish_joins.fetch_add(1, std::memory_order_relaxed);
            g_result = g_out[0] + g_out[1];
        },
        true);
}

}  // namespace

int main() {
    hgcommon::FanIn pool;
    hgcommon::FanIn finish;
    g_pool = &pool;
    g_finish = &finish;
    g_pool->run(
        2, submit, [](size_t t) { g_part[t] = static_cast<int>(t) + 3; },
        [] {
            g_pool_joins.fetch_add(1, std::memory_order_relaxed);
            g_sum = g_part[0] + g_part[1];
            finish_stage();
        },
        false);

    // A thread is started before its starter finishes, so joining in start order reaches every
    // thread: after joining thread i, every thread i started has an index below the count.
    for (int i = 0; i < g_started.load(std::memory_order_relaxed); ++i)
        pthread_join(g_threads[i], nullptr);

    assert(g_pool_joins.load(std::memory_order_relaxed) == 1 && "the pool join ran other than once");
    assert(g_finish_joins.load(std::memory_order_relaxed) == 1 &&
           "the finish join ran other than once");
    assert(g_result == 3 * 7);
    return 0;
}
