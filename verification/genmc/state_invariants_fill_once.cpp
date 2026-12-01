// GENMC-LINK: engine
// GENMC-ARGS: --disable-estimation --weak-cas-spurious-total=1 --weak-cas-spurious-concurrent-only
// GENMC-BOUND: weak CAS spurious-failure bound of 1 per execution, none before the first thread: 26,732 complete executions, K = 420 dropped (bounded, not exhaustive).
// GENMC-EXPECT: pass
// GENMC-DEFINES: -DHG_CONCURRENT_MAP_INITIAL_CAPACITY=16 -DHG_MAX_ARENA_WORKERS=8 -DHG_ARENA_BLOCK_SIZE=512
// GENMC-CALIBRATE: -DHG_CALIBRATE_INVARIANTS_PLAIN_PUBLISH
//
// GenMC harness: a class's invariant record ("StepStatistics", RecordSet::state_invariants) is
// published once while the class's claiming worker and a step-statistics job both fill it.
//
// THE PROTOCOL. hg::engine::publish_once (hypergraph/publish_once.hpp), which
// Hypergraph::record_state_invariants calls on Hypergraph::state_invariants_'s map type and the
// arena: the caller that inserts the key's empty cell computes the record and publishes it by
// compare-and-swap. The claiming worker calls it with fill_pending false (from
// create_or_get_canonical_state); a step-statistics job calls it with fill_pending true
// (state_invariants_of), so it computes the record itself when the cell is missing or empty,
// and the first record published stays.
//
// THE SHAPE. Thread A calls publish_once with fill_pending false, thread B with fill_pending
// true, both for one key, each computing a record of its own in the arena (the engine's
// invariant_record_of_form, the IR form and the invariants, is thread-private work and is not
// run here). B reads its returned record's field.
//
// THE PROPERTY. After both join, the key's cell holds one record; B returned it; A returned it
// or null (B inserted the cell); the record's field is the one written. A read of a record
// before its publication is a race the checker reports by itself.
//
// CALIBRATION. -DHG_CALIBRATE_INVARIANTS_PLAIN_PUBLISH publishes with a plain store and returns
// the caller's own record, so the second filler overwrites the first and B can hold a record
// that is not the cell's.
#include "hypergraph/arena.hpp"
#include "hypergraph/concurrent_map.hpp"
#include "hypergraph/publish_once.hpp"

#include <cassert>
#include <cstdint>
#include <pthread.h>

namespace {
using namespace hg::engine;

struct Rec {
    uint32_t num_edges;
};
using Map = ConcurrentMap<uint64_t, const Rec**>;

constexpr uint64_t kKey = 77;
ConcurrentHeterogeneousArena* g_arena;
Map* g_map;
const Rec* g_claimer;
const Rec* g_reader;
uint32_t g_reader_edges;

const Rec* compute() {
    auto* r = static_cast<Rec*>(g_arena->allocate_raw(sizeof(Rec), alignof(Rec)));
    r->num_edges = 2;
    return r;
}

void* claimer(void*) {
    g_claimer = publish_once<Rec>(*g_map, *g_arena, kKey, false, compute);
    return nullptr;
}

void* reader(void*) {
    g_reader = publish_once<Rec>(*g_map, *g_arena, kKey, true, compute);
    g_reader_edges = g_reader ? g_reader->num_edges : 0;
    return nullptr;
}
}  // namespace

int main() {
    ConcurrentHeterogeneousArena arena;
    Map map(Map::DEFAULT_INITIAL_CAPACITY, &arena);
    g_arena = &arena;
    g_map = &map;

    pthread_t a, b;
    pthread_create(&a, nullptr, claimer, nullptr);
    pthread_create(&b, nullptr, reader, nullptr);
    pthread_join(a, nullptr);
    pthread_join(b, nullptr);

    auto cell = map.lookup(kKey);
    assert(cell && "the key has no cell");
    const Rec* rec = **cell;
    assert(rec != nullptr && "the cell holds no record");
    assert(g_reader == rec && "the reader holds a record that is not the cell's");
    assert((g_claimer == nullptr || g_claimer == rec) && "the claimer returned another record");
    assert(g_reader_edges == 2 && rec->num_edges == 2);
    return 0;
}
