#pragma once
// A record computed for a key and published once, in a ConcurrentMap of key -> cell, where the
// cell holds the record pointer.
//
// The caller that inserts the key's cell computes the record and publishes it into the cell by
// compare-and-swap. Another caller returns what the cell holds; with `fill_pending` and an empty
// cell it computes the record too and publishes it by the same compare-and-swap, and the first
// record published stays. Returns the published record, or null when the call left an empty
// cell to the caller that inserted it.
//
// Hypergraph::record_state_invariants publishes a class's invariant record this way: the
// claiming worker with fill_pending false, a step-statistics job (state_invariants_of) with
// fill_pending true. verification/genmc/state_invariants_fill_once.cpp checks the two against
// each other.

#include "hgcommon/namespace.hpp"
#include "hypergraph/atomic_compat.hpp"   // hgcommon::atomic_ref

#include <atomic>
#include <cstdint>

namespace HG_NAMESPACE {
namespace engine {

template <class Rec, class Map, class Arena, class Compute>
const Rec* publish_once(Map& map, Arena& arena, uint64_t key, bool fill_pending,
                        Compute&& compute) {
    const Rec** cell = nullptr;
    if (auto found = map.lookup(key)) {
        cell = *found;
        const Rec* have = hgcommon::atomic_ref<const Rec*>(*cell).load(std::memory_order_acquire);
        if (have || !fill_pending) return have;
    } else {
        cell = static_cast<const Rec**>(arena.allocate_raw(sizeof(void*), alignof(void*)));
        *cell = nullptr;
        auto claimed = map.insert_if_absent(key, cell);
        if (!claimed.second) {
            if (!fill_pending) return nullptr;
            cell = claimed.first;
            if (const Rec* have =
                    hgcommon::atomic_ref<const Rec*>(*cell).load(std::memory_order_acquire))
                return have;
        }
    }
    const Rec* rec = compute();
#if defined(HG_CALIBRATE_INVARIANTS_PLAIN_PUBLISH)
    // Model-checker calibration: publish with a plain store, so a second filler overwrites.
    *cell = rec;
    return rec;
#endif
    const Rec* expected = nullptr;
    if (hgcommon::atomic_ref<const Rec*>(*cell).compare_exchange_strong(
            expected, rec, std::memory_order_acq_rel, std::memory_order_acquire))
        return rec;
    return expected;
}

}  // namespace engine
}  // namespace HG_NAMESPACE
