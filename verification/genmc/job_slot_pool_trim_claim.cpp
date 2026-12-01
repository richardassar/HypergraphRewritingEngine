// GENMC-LINK: job_system
// GENMC-ARGS: --disable-estimation
// GENMC-BOUND: no weak compare-exchange executed; 5 complete executions (exhaustive).
// GENMC-EXPECT: pass
// GENMC-DEFINES: -DHG_JOB_MAX_POOLS=2 -DHG_JOB_CHUNK_SLOTS=2
// GENMC-CALIBRATE: -DHG_CALIBRATE_TRIM_NO_CLAIM
//
// GenMC harness: JobSlotPool::trim_retired_pools and a thread taking a retired pool never hold
// the same pool at once.
//
// THE PROTOCOL. A thread's pool goes to the registry when the thread exits (release_pool: the
// pool's slot is stored, then occupied[i] = true with release). acquire_pool takes a retired
// pool by winning occupied[i] true -> false. trim_retired_pools, called between a worker
// process's jobs, makes the same claim, frees the pool's chunks, clears its free lists and
// stores occupied[i] = true again. Its contract is quiescence for the retired pools' SLOTS (no
// live job in them); a thread that starts and takes a pool during the trim is not excluded, and
// the claim is what keeps the two apart.
//
// THE SHAPE. main allocates and frees one slot, so its pool holds one chunk, and retires the
// pool with release_pool (the checker runs no thread-exit destructor, so JobSlotPoolHarness
// calls it). Then one thread trims while another allocates a slot, writes it and frees it. The
// taker either claims the retired pool before the trim, finds the slot unclaimed and makes a new
// pool, or claims it after the trim stored it back with no chunks and grows it.
//
// THE PROPERTY. No race on the pool's plain fields (local_free_head_, chunk_list_head_) and no
// access to a freed chunk, which the checker reports by itself; the taker gets a slot.
//
// CALIBRATION. -DHG_CALIBRATE_TRIM_NO_CLAIM makes the trim test occupied[i] with a load and take
// the pool without the claim (in job_pool.cpp); the checker must report the race with the taker.
#include "job_system/job_pool.hpp"

#include <cassert>
#include <pthread.h>

namespace HG_NAMESPACE {
namespace jobs {

struct JobSlotPoolHarness {
    // The calling thread's pool goes to the registry, as TlsGuard's destructor sends it.
    static void retire_own_pool() {
        JobSlotPool::release_pool(JobSlotPool::t_pool_);
        JobSlotPool::t_pool_ = nullptr;
    }
};

}  // namespace jobs
}  // namespace HG_NAMESPACE

namespace {

using HG_NAMESPACE::jobs::JobSlotPool;

void* trimmer(void*) {
    JobSlotPool::trim_retired_pools();
    return nullptr;
}

void* taker(void*) {
    void* s = JobSlotPool::allocate(64);
    assert(s != nullptr && "the taker got no slot");
    *static_cast<int*>(s) = 7;
    JobSlotPool::deallocate(s);
    return nullptr;
}

}  // namespace

int main() {
    JobSlotPool::deallocate(JobSlotPool::allocate(64));
    HG_NAMESPACE::jobs::JobSlotPoolHarness::retire_own_pool();

    pthread_t a, b;
    pthread_create(&a, nullptr, trimmer, nullptr);
    pthread_create(&b, nullptr, taker, nullptr);
    pthread_join(a, nullptr);
    pthread_join(b, nullptr);
    return 0;
}
