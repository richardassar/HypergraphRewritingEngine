#pragma once
// Per-step storage that lives from the first task that asks for it until the step after it
// settles: ParallelEvolutionEngine's match epochs (the matches, dedup entries and candidates a
// step's match tasks allocate).
//
// EpochCell::get reads the pointer and, when it is null, installs a new Epoch by
// compare-and-swap; a thread that loses deletes its own and takes the winner's. drop exchanges
// the pointer for null and deletes the epoch. epoch_step_retired_at(d) is the step whose epoch
// the settle of depth d deletes: d - 1, because every reader of step t's epoch is a task booked
// at t or t + 1, and depth t + 1 settles after all of them finish.
// verification/genmc/epoch_cell_retire.cpp checks both over hgcommon::DepthJoinT.
//
// Host only.

#include "hgcommon/namespace.hpp"

#include <atomic>
#include <cstdint>

namespace HG_NAMESPACE {
namespace common {

template <class Epoch>
class EpochCell {
public:
    EpochCell() = default;
    EpochCell(const EpochCell&) = delete;
    EpochCell& operator=(const EpochCell&) = delete;
    ~EpochCell() { delete p_.load(std::memory_order_acquire); }

    // The epoch, created on first use; `created` is set when this call installed it.
    Epoch* get(bool* created = nullptr) {
        Epoch* e = p_.load(std::memory_order_acquire);
        if (e) return e;
        auto* fresh = new Epoch();
#if defined(HG_CALIBRATE_EPOCH_INSTALL_STORE)
        // Model-checker calibration: install without a compare-exchange.
        p_.store(fresh, std::memory_order_release);
        if (created) *created = true;
        return fresh;
#endif
        if (p_.compare_exchange_strong(e, fresh, std::memory_order_acq_rel,
                                       std::memory_order_acquire)) {
            if (created) *created = true;
            return fresh;
        }
        delete fresh;
        return e;
    }

    // Deletes the epoch; true when there was one. No task reads or allocates in it.
    bool drop() {
        Epoch* e = p_.exchange(nullptr, std::memory_order_acq_rel);
        if (!e) return false;
        delete e;
        return true;
    }

    Epoch* peek() const { return p_.load(std::memory_order_acquire); }

private:
    std::atomic<Epoch*> p_{nullptr};
};

// The step whose epoch the settle of `depth` deletes; false when there is none.
inline bool epoch_step_retired_at(uint32_t depth, uint32_t& step) {
#if defined(HG_CALIBRATE_EPOCH_RETIRE_OWN_STEP)
    // Model-checker calibration: the settled step's own epoch, which tasks at depth + 1 read.
    step = depth;
    return true;
#else
    if (depth == 0) return false;
    step = depth - 1;
    return true;
#endif
}

}  // namespace common
}  // namespace HG_NAMESPACE
