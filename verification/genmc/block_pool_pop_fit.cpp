// GENMC-CALIBRATE: -DHG_CALIBRATE_POP_FIT_DROP_ASIDE
// GENMC-ARGS: --disable-estimation --weak-cas-spurious-bound=1
// GENMC-BOUND: weak CAS spurious-failure bound 1: 50,352 complete executions, K = 36,711 dropped (bounded, not exhaustive).
// GENMC-EXPECT: pass
//
// GenMC harness: the block pool's class search hands every node to exactly one thread and loses
// none, while a thread holds several nodes at once.
//
// THE PROTOCOL. ConcurrentHeterogeneousArena::Block::create takes a pooled block through
// hgcommon::pool_core_pop_fit: it pops the class's blocks until one is large enough, holds the
// smaller ones on a chain of its own (Block::next), and pushes them back before it returns.
// block_pool_exactly_once covers pop and push with one node held per thread. Here a thread holds
// two nodes between its pops and its pushes, and a rival pops and pushes the same list meanwhile,
// so the tag rule runs against heads that the holder's pushes restore in a new order.
//
// THE SHAPE. Three nodes: node 1 has capacity 1, nodes 2 and 3 capacity 2. The list starts
// 1, 2, 3 (node 1 at the head). Two workers each ask for capacity 2: the first pop of either finds
// node 1 too small and holds it. A worker that gets a node marks it owned by CAS 0 -> its id
// (asserted to succeed), checks its capacity, clears the mark and pushes it back.
//
// THE PROPERTY. No node is owned by two threads at once, every returned node fits, and after the
// joins the pool drains to the three nodes, each once.
//
// CALIBRATION. -DHG_CALIBRATE_POP_FIT_DROP_ASIDE returns the found node without pushing back the
// held ones (in pool_core_pop_fit itself); the drain must come up short.
#include "hgcommon/pool_core.hpp"

#include <cassert>
#include <cstdint>
#include <pthread.h>

namespace {

constexpr uint32_t kNodes   = 3;   // node ids 1..kNodes; 0 is the empty list
constexpr uint32_t kWorkers = 2;
constexpr uint64_t kNeed    = 2;

const uint64_t g_cap[kNodes + 1] = {0, 1, 2, 2};
uint64_t g_head;
uint64_t g_link[kNodes + 1];
uint64_t g_aside[kNodes + 1];   // the holder's chain: plain, written only by the node's holder
uint64_t g_owner[kNodes + 1];

struct Ops {
    uint64_t head_load() { return __atomic_load_n(&g_head, __ATOMIC_ACQUIRE); }
    bool head_cas(uint64_t& expected, uint64_t desired) {
        return __atomic_compare_exchange_n(&g_head, &expected, desired, /*weak=*/true,
                                           __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    }
    uint64_t link_load(uint64_t node) { return __atomic_load_n(&g_link[node], __ATOMIC_RELAXED); }
    void link_store(uint64_t node, uint64_t v) { __atomic_store_n(&g_link[node], v, __ATOMIC_RELAXED); }
};

void* worker(void* arg) {
    const uint64_t tid = reinterpret_cast<uint64_t>(arg);
    Ops ops;
    const uint64_t node = hgcommon::pool_core_pop_fit(
        ops,
        [](uint64_t n) { return g_cap[n] >= kNeed; },
        [](uint64_t n, uint64_t next) { g_aside[n] = next; },
        [](uint64_t n) {
            const uint64_t next = g_aside[n];
            g_aside[n] = 0;
            return next;
        });
    if (node == 0) return nullptr;
    assert(node >= 1 && node <= kNodes);
    assert(g_cap[node] >= kNeed && "a node too small was returned");
    uint64_t expected = 0;
    const bool owned = __atomic_compare_exchange_n(&g_owner[node], &expected, tid, /*weak=*/false,
                                                   __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
    assert(owned && "a node was handed to two threads at once");
    __atomic_store_n(&g_owner[node], 0, __ATOMIC_RELEASE);
    hgcommon::pool_core_push(ops, node);
    return nullptr;
}

}  // namespace

int main() {
    Ops ops;
    for (uint64_t n = kNodes; n >= 1; --n) hgcommon::pool_core_push(ops, n);

    pthread_t t[kWorkers];
    for (uint64_t i = 0; i < kWorkers; ++i)
        pthread_create(&t[i], nullptr, worker, reinterpret_cast<void*>(i + 1));
    for (uint32_t i = 0; i < kWorkers; ++i) pthread_join(t[i], nullptr);

    uint32_t seen[kNodes + 1] = {0};
    uint32_t drained = 0;
    while (uint64_t node = hgcommon::pool_core_pop(ops)) {
        assert(node >= 1 && node <= kNodes);
        assert(seen[node] == 0 && "a node came back twice");
        seen[node] = 1;
        ++drained;
    }
    assert(drained == kNodes && "a node was lost");
    return 0;
}
