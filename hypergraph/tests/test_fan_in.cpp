// hgcommon::FanIn, with its assertion live: this file compiles without NDEBUG so that
// FanIn::run's n > 0 check runs in the test build.
#undef NDEBUG
#include "hgcommon/fan_in.hpp"

#include <gtest/gtest.h>

#include <atomic>
#include <functional>
#include <thread>
#include <vector>

namespace {
using hgcommon::FanIn;

// Each submit starts a thread, as the GenMC harness fan_in_cascade does.
struct ThreadSubmit {
    std::vector<std::thread>* threads;
    void operator()(std::function<void()> f) const { threads->emplace_back(std::move(f)); }
};
}  // namespace

// Every task runs once and the join runs once, after all of them, for each placement of task 0.
TEST(FanIn, EveryTaskRunsOnceAndTheJoinRunsOnceAfterThem) {
    for (const bool first_here : {false, true}) {
        constexpr size_t n = 8;
        std::atomic<int> runs[n] = {};
        std::atomic<int> joins{0};
        std::atomic<int> seen_at_join{-1};
        std::vector<std::thread> threads;
        threads.reserve(n);
        FanIn f;
        f.run(
            n, ThreadSubmit{&threads}, [&](size_t i) { runs[i].fetch_add(1); },
            [&] {
                int total = 0;
                for (auto& r : runs) total += r.load();
                seen_at_join.store(total);
                joins.fetch_add(1);
            },
            first_here);
        for (auto& t : threads) t.join();
        for (auto& r : runs) EXPECT_EQ(r.load(), 1);
        EXPECT_EQ(joins.load(), 1);
        EXPECT_EQ(seen_at_join.load(), static_cast<int>(n));
    }
}

// A run of zero tasks would never join; the assertion stops it.
TEST(FanInDeathTest, ZeroTasksIsRefused) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    FanIn f;
    EXPECT_DEATH(f.run(
                     0, [](std::function<void()>) {}, [](size_t) {}, [] {}, true),
                 "at least one task");
}
