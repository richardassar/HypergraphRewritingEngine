// GenMC harness: LockFreeList::for_each_since, called repeatedly with the head it returned while
// other threads push, visits every pushed value exactly once over the sequence of calls.
//
// THE CALLER. CausalGraph::for_each_branchial_edge_since keeps one cursor per worker list, and
// StepStatisticsCollector::take_pairs calls it each time a step completes, while the workers are
// still recording branchial edges for later steps. A value missed by every call is a branchial
// pair the step statistics never count; a value visited twice is a pair counted twice.
//
// THE SHAPE. Two pushers push one value each. A reader thread calls for_each_since twice,
// passing each call the head the previous one returned. After every thread joins, main calls it
// once more from the reader's cursor.
//
// THE PROPERTY. Over the three calls, each pushed value is visited once and nothing else is
// visited. A node's value is a plain field written before the push; the checker reports a
// race on it if a call can reach the node without the push's release.
//
// The allocator is lock_free_list_completeness's stub: one atomic fetch_add per node, so nodes
// are distinct by construction and the harness checks the list alone.
//
// CALIBRATION. -DHG_CALIBRATE_LIST_SINCE_RELAXED reads the head without acquire in
// for_each_since; the checker must report the race on a node's value.
//
// GENMC-ARGS: --disable-estimation --weak-cas-spurious-bound=1
// GENMC-BOUND: weak CAS spurious-failure bound 1: 264 complete executions, K = 30 dropped (bounded, not exhaustive).
// GENMC-EXPECT: pass
// GENMC-CALIBRATE: -DHG_CALIBRATE_LIST_SINCE_RELAXED
#include "genmc_support.hpp"
#include "hypergraph/lock_free_list.hpp"

#include <atomic>
#include <cassert>
#include <new>
#include <pthread.h>

namespace {

using List = hypergraph::LockFreeList<uint64_t>;

struct StubArena {
    static constexpr int kCap = 4;
    alignas(16) unsigned char storage[kCap * 64];
    std::atomic<int> next{0};

    template <typename T, typename... Args>
    T* create(Args&&... args) {
        const int i = next.fetch_add(1, std::memory_order_relaxed);
        assert(i < kCap && sizeof(T) <= 64);
        return new (storage + i * 64) T(static_cast<Args&&>(args)...);
    }
};

constexpr uint64_t kA = 11, kB = 21;

List*      g_list;
StubArena* g_arena;
const List::Node* g_cursor = nullptr;
unsigned g_a = 0, g_b = 0, g_other = 0;

void count(uint64_t v) {
    if (v == kA) ++g_a;
    else if (v == kB) ++g_b;
    else ++g_other;
}

void* pusher(void* arg) {
    g_list->push(reinterpret_cast<long>(arg) == 0 ? kA : kB, *g_arena);
    return nullptr;
}

void* reader(void*) {
    g_cursor = g_list->for_each_since(g_cursor, count);
    g_cursor = g_list->for_each_since(g_cursor, count);
    return nullptr;
}

}  // namespace

int main() {
    StubArena arena;
    List list;
    g_arena = &arena;
    g_list = &list;

    pthread_t p0, p1, r;
    pthread_create(&p0, nullptr, pusher, reinterpret_cast<void*>(0L));
    pthread_create(&p1, nullptr, pusher, reinterpret_cast<void*>(1L));
    pthread_create(&r, nullptr, reader, nullptr);
    pthread_join(p0, nullptr);
    pthread_join(p1, nullptr);
    pthread_join(r, nullptr);

    g_cursor = list.for_each_since(g_cursor, count);
    assert(g_a == 1);
    assert(g_b == 1);
    assert(g_other == 0);
    return 0;
}
