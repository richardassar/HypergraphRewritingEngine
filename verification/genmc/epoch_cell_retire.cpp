// GENMC-ARGS: --disable-estimation
// GENMC-BOUND: no weak compare-exchange; 384 complete executions (exhaustive).
// GENMC-EXPECT: pass
// GENMC-CALIBRATE: -DHG_CALIBRATE_EPOCH_RETIRE_OWN_STEP
// GENMC-CALIBRATE: -DHG_CALIBRATE_EPOCH_INSTALL_STORE
//
// GenMC harness: per-step epochs (hgcommon/epoch_cell.hpp) over the depth join
// (hgcommon/depth_join.hpp), as ParallelEvolutionEngine keeps its match epochs. Step t's epoch
// is installed once by the first task that asks for it, and deleted when depth t + 1 settles,
// after every task booked at t or t + 1 has finished.
//
// THE ENGINE'S CALLS. match_epoch(t) is EpochCell::get on depth t's extra; depth_settled(d),
// which the join's report calls for each settled depth in order, deletes the epoch of
// epoch_step_retired_at(d) with EpochCell::drop. This harness's report does the same two calls.
//
// THE SHAPE. Four depths. Main books two tasks at depth 1 and marks the roots seeded. Task A1
// takes epoch 1, writes a value into it, books task B at depth 2, starts B with the epoch, and
// finishes. Task A2 takes epoch 1 and finishes. Task B reads the value and finishes. Each task is
// a thread, booked with push and finished with done, as the engine's DepthTaskGuard does.
//
// THE PROPERTY. A1 and A2 got the same epoch; B read the value A1 wrote; epoch 1 is deleted by
// the settle of depth 2. A read of a deleted epoch is an access to freed memory, which the
// checker reports by itself.
//
// CALIBRATION. -DHG_CALIBRATE_EPOCH_RETIRE_OWN_STEP deletes epoch d at the settle of depth d,
// while B still reads it. -DHG_CALIBRATE_EPOCH_INSTALL_STORE installs with a plain store, so A1
// and A2 can get different epochs.
#include "genmc_support.hpp"
#include "hgcommon/depth_join.hpp"
#include "hgcommon/epoch_cell.hpp"

#include <cassert>
#include <cstdint>
#include <pthread.h>

namespace {

struct Epoch {
    uint64_t value = 0;
};
struct Extra {
    hgcommon::EpochCell<Epoch> epoch;
};
using Join = hgcommon::DepthJoinT<hgcommon::GrowingDepthSlots<Extra>>;

Join* g_join;
Epoch* g_epoch_a1;
Epoch* g_epoch_a2;
pthread_t g_b;
uint64_t g_read;

void settled(uint32_t depth) {
    uint32_t step = 0;
    if (!hgcommon::epoch_step_retired_at(depth, step)) return;
    if (Extra* x = g_join->storage().find_extra(step)) x->epoch.drop();
}

void done(uint32_t depth) { g_join->done(depth, settled); }

void* task_b(void* arg) {
    g_read = static_cast<const Epoch*>(arg)->value;
    done(2);
    return nullptr;
}

void* task_a1(void*) {
    Epoch* e = g_join->storage().find_extra(1)->epoch.get();
    g_epoch_a1 = e;
    e->value = 7;
    g_join->push(2);
    pthread_create(&g_b, nullptr, task_b, e);
    done(1);
    return nullptr;
}

void* task_a2(void*) {
    g_epoch_a2 = g_join->storage().find_extra(1)->epoch.get();
    done(1);
    return nullptr;
}

}  // namespace

int main() {
    Join join;
    g_join = &join;
    join.seat(4);
    join.push(1);
    join.push(1);
    join.mark_roots_seeded(1);

    pthread_t a1, a2;
    pthread_create(&a1, nullptr, task_a1, nullptr);
    pthread_create(&a2, nullptr, task_a2, nullptr);
    pthread_join(a1, nullptr);
    pthread_join(a2, nullptr);
    pthread_join(g_b, nullptr);

    assert(g_epoch_a1 != nullptr && g_epoch_a1 == g_epoch_a2 && "two epochs for one step");
    assert(g_read == 7);
    assert(join.storage().find_extra(1)->epoch.peek() == nullptr &&
           "epoch 1 outlived the settle of depth 2");
    return 0;
}
