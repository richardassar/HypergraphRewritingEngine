// GENMC-LINK: engine
// GENMC-ARGS: --disable-estimation --sc --bound=1 --bound-type=context --weak-cas-spurious-total=1 --weak-cas-spurious-concurrent-only
// GENMC-DEFINES: -DHG_SEGMENTED_ARRAY_MAX_SEGMENTS=8 -DHG_SEGMENTED_ARRAY_MAX_SHIFT=4 -DHG_CONCURRENT_MAP_INITIAL_CAPACITY=16 -DHG_JOB_QUEUE_CAPACITY=16 -DHG_JOB_INJECTOR_CAPACITY=64 -DHG_MAX_ARENA_WORKERS=8 -DHG_KEY_SET_SHARDS=4 -DHG_MAX_PATTERN_EDGES=4 -DHG_ARENA_BLOCK_SIZE=512 -DHG_HARNESS_DEFER_QUOTIENT_CAPTURE=1
// GENMC-CALIBRATE: -DHG_HARNESS_CALIBRATE_END
// GENMC-CALIBRATE: -DHG_CALIBRATE_DEDUP_HASH_ONLY
//
// GenMC harness: the REGISTRATION half of quotient_capture_composition, at the class claim. Two
// rewrites of one parent under quotient reconstruction: main does what Rewriter::apply does
// before the child exists (the edge and vertex allocation, the event id, the produced edge), and
// each thread then registers its child through create_or_get_canonical_state with the arguments
// Rewriter::apply passes (Full canonicalisation, the IR hash and the edge-orbit cache filled at
// creation). The capture half is quotient_capture_frame; the produced edges' publication
// against a concurrent consumer is causal_in_edge_order's.
//
// THE SHAPE. The parent is the path v0-v1-v2 (e0, e1); the rule {x,y} -> {y,z} applied to e0
// and to e1 makes two children that are not isomorphic: {v1->v2, v1->z} (two edges out of v1)
// and {v0->v1, v2->z} (two disjoint edges). The canonical key
// mask is 0, so every state's first probe key is the same key and the two children's class
// claims meet on it: the collision path of the claim runs under contention.
//
// THE PROPERTY. Three raw states; three classes; each child has its canonical hash and its
// orbit table published.
//
// WHAT IS BOUNDED. Sequential consistency with 1 context switch (`--sc --bound=1`). With both
// Rewriter::apply calls in the threads it gave no verdict in 7,200 s at one spurious failure
// per execution (RC11 estimate 2^53).
//
// CALIBRATED. -DHG_CALIBRATE_DEDUP_HASH_ONLY treats any key hit as a duplicate, so with every
// first key equal a child joins another state's class and the class count falls below three.
#include "hypergraph/hypergraph.hpp"
#include "hypergraph/pattern.hpp"

#include <cassert>
#include <pthread.h>

namespace {
using namespace hg::engine;

Hypergraph* g_hg;
StateId g_parent;
EdgeId g_e0, g_e1;
VertexId g_v0, g_v1, g_v2;
StateId g_child[2];

// One rewrite's child as Rewriter::apply has it when it calls create_or_get_canonical_state.
struct Child {
    EdgeId consumed;
    EdgeId produced;
    EventId event;
    EdgeId kept;
};
Child g_in[2];

// Rewriter::apply's steps before the child exists, for the rule {x,y} -> {y,z} on `consumed`.
// Each field is stored on its own: a Child returned by value is stored as two 64-bit words, and
// the checker resolves a 32-bit read of static memory only against a write of that address and
// width.
void prepare(Child& out, EdgeId consumed, VertexId y, EdgeId kept) {
    EdgeId first = 0;
    VertexId fresh = 0;
    g_hg->alloc_edges_and_vertices(1, 1, first, fresh);
    const EventId ev = g_hg->reserve_event_id();
    const VertexId vs[2] = {y, fresh};
    out.consumed = consumed;
    out.produced = g_hg->create_edge_at(first, vs, 2, ev, 1);
    out.event = ev;
    out.kept = kept;
}

void* rewrite(void* arg) {
    const Child& c = g_in[reinterpret_cast<long>(arg)];
    SparseBitset edges;
    edges.set(c.kept, g_hg->arena());
    edges.set(c.produced, g_hg->arena());
    auto r = g_hg->create_or_get_canonical_state(std::move(edges), 1, c.event, g_parent,
                                                 &c.consumed, 1, &c.produced, 1, 0);
    g_child[reinterpret_cast<long>(arg)] = r.created_state_id;
    return nullptr;
}
}  // namespace

int main() {
    Hypergraph hg;
    g_hg = &hg;
    hg.set_state_canonicalization_mode(StateCanonicalizationMode::Full);
    hg.set_quotient_causal(true);
    hg.set_quotient_reconstruction(true);
    hg.set_canonical_key_mask(0);

    g_v0 = hg.alloc_vertex(); g_v1 = hg.alloc_vertex(); g_v2 = hg.alloc_vertex();
    g_e0 = hg.create_edge({g_v0, g_v1});
    g_e1 = hg.create_edge({g_v1, g_v2});
    SparseBitset init; init.set(g_e0, hg.arena()); init.set(g_e1, hg.arena());
    auto r = hg.create_or_get_canonical_state(std::move(init), 0, INVALID_ID, INVALID_ID, nullptr, 0, nullptr, 0);
    g_parent = r.created_state_id;
    hg.quotient_causal_seed(r.canonical_state_id, 2);
    prepare(g_in[0], g_e0, g_v1, g_e1);   // {v1->v2, v1->z}: two edges out of v1
    prepare(g_in[1], g_e1, g_v2, g_e0);   // {v0->v1, v2->z}: two disjoint edges

    pthread_t a, b;
    pthread_create(&a, nullptr, rewrite, reinterpret_cast<void*>(0L));
    pthread_create(&b, nullptr, rewrite, reinterpret_cast<void*>(1L));
    pthread_join(a, nullptr);
    pthread_join(b, nullptr);

    assert(hg.num_states() == 3);
    assert(hg.num_canonical_states() == 3 && "a child joined another state's class");
    for (StateId c : g_child) {
        assert(c != INVALID_ID);
        assert(hg.get_state(c).canonical_hash != 0 && "a child's canonical hash is unpublished");
        assert(hg.state_orbits(c) != nullptr && "a child's orbit table is unpublished");
    }
#if defined(HG_HARNESS_CALIBRATE_END)
    assert(!"the end of the harness is reachable under this bound");
#endif
    return 0;
}
