// The matchers over every rule (find_delta_matches_indexed, find_matches_indexed) against the
// per-rule full matcher (find_matches) run over every rule, on rule tables of 1,
// 10, 776 and 8,362 rules whose edges take many repetition patterns of arity 1 to 6, over a state
// whose edges take the same patterns; and the pairs the neighbour filter lists against the pairs
// the signatures accept.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

#include "hypergraph/ancestry.hpp"
#include "hypergraph/hypergraph.hpp"
#include "hypergraph/pattern.hpp"
#include "hypergraph/pattern_matcher.hpp"

using namespace hypergraph;

namespace {

// A repetition pattern: position i holds the label of a vertex, labels in order of first use.
using Shape = std::vector<uint8_t>;

uint32_t draw(std::mt19937& rng, uint32_t n) { return static_cast<uint32_t>(rng() % n); }

Shape random_shape(std::mt19937& rng) {
    const uint32_t arity = 1 + draw(rng, 6);
    Shape s;
    uint8_t next = 0;
    for (uint32_t i = 0; i < arity; ++i) {
        // A new label two times in three, else one already used.
        if (next == 0 || draw(rng, 3) != 0) s.push_back(next++);
        else s.push_back(static_cast<uint8_t>(draw(rng, next)));
    }
    return s;
}

// A rule of 1 to 3 left edges with shapes from `shapes`; consecutive edges share a variable.
RewriteRule random_rule(std::mt19937& rng, const std::vector<Shape>& shapes, uint16_t index) {
    RuleBuilder b(index);
    const uint32_t edges = 1 + draw(rng, 3);
    uint8_t next_var = 0;
    std::vector<uint8_t> prev;
    for (uint32_t e = 0; e < edges; ++e) {
        const Shape& sh = shapes[draw(rng, static_cast<uint32_t>(shapes.size()))];
        uint8_t labels = 0;
        for (uint8_t l : sh) labels = std::max<uint8_t>(labels, static_cast<uint8_t>(l + 1));
        std::vector<uint8_t> var_of(labels);
        for (uint8_t l = 0; l < labels; ++l) var_of[l] = next_var++;
        if (!prev.empty()) var_of[draw(rng, labels)] = prev[draw(rng, static_cast<uint32_t>(prev.size()))];
        std::vector<uint8_t> vars;
        for (uint8_t l : sh) vars.push_back(var_of[l]);
        b.lhs(vars);
        prev = vars;
    }
    b.rhs(std::vector<uint8_t>{prev[0]});
    return b.build();
}

struct Found {
    uint16_t rule;
    std::vector<EdgeId> edges;
    std::vector<VertexId> binding;
    bool operator==(const Found& o) const {
        return rule == o.rule && edges == o.edges && binding == o.binding;
    }
    bool operator<(const Found& o) const {
        return std::tie(rule, edges, binding) < std::tie(o.rule, o.edges, o.binding);
    }
};

// One state of 80 edges on 10 vertices, each edge of one of 40 shapes, and the rule tables.
struct World {
    std::mt19937 rng{20261029u};
    std::vector<Shape> shapes;
    std::unique_ptr<Hypergraph> hg = std::make_unique<Hypergraph>();
    std::vector<EdgeId> ids;
    StateId state = INVALID_ID;
    EdgeId outside = INVALID_ID;  // an edge not in the state

    World() {
        for (int i = 0; i < 40; ++i) shapes.push_back(random_shape(rng));
        for (int i = 0; i < 80; ++i) {
            const Shape& sh = shapes[draw(rng, static_cast<uint32_t>(shapes.size()))];
            std::vector<VertexId> v_of(sh.size());
            for (auto& v : v_of) v = draw(rng, 10);
            std::vector<VertexId> verts;
            for (uint8_t l : sh) verts.push_back(v_of[l]);
            ids.push_back(hg->create_edge(verts.data(), static_cast<uint8_t>(verts.size())));
        }
        state = hg->create_state(ids.data(), static_cast<uint32_t>(ids.size()));
        const VertexId out_verts[2] = {0, 1};
        outside = hg->create_edge(out_verts, 2);
    }

    std::vector<RewriteRule> rules(size_t n) {
        std::vector<RewriteRule> out;
        out.reserve(n);
        for (size_t r = 0; r < n; ++r)
            out.push_back(random_rule(rng, shapes, static_cast<uint16_t>(r)));
        return out;
    }
};

auto collector(std::vector<Found>& out, const std::vector<RewriteRule>& rules) {
    return [&out, &rules](uint16_t r, const EdgeId* m, uint8_t c, const VariableBinding& b,
                          StateId) {
        Found f{r, std::vector<EdgeId>(m, m + c), {}};
        for (uint8_t v = 0; v < rules[r].num_lhs_vars; ++v) f.binding.push_back(b.get(v));
        out.push_back(std::move(f));
    };
}

constexpr size_t kRuleCounts[] = {1, 10, 776, 8362};

// By brute force, the sorted pair keys (rule, slot, position) whose lhs signature accepts
// edges[slot], for the edges in the state: every lhs position, or each rule's seed position.
template<typename SigOf>
std::vector<uint64_t> accepted_pairs(const std::vector<RewriteRule>& rules,
                                     const std::vector<EdgeId>& edges, const SparseBitset& state,
                                     SigOf sig_of, bool seeds_only) {
    std::vector<uint64_t> out;
    for (uint32_t s = 0; s < edges.size(); ++s) {
        if (!state.contains(edges[s])) continue;
        for (size_t r = 0; r < rules.size(); ++r)
            for (uint8_t k = 0; k < rules[r].num_lhs_edges; ++k) {
                if (seeds_only && k != rules[r].match_order[0]) continue;
                if (signature_compatible(sig_of(edges[s]), rules[r].lhs_sig[k]))
                    out.push_back(LhsSignatureIndex::pair_key(static_cast<uint16_t>(r), s, k));
            }
    }
    std::sort(out.begin(), out.end());
    return out;
}

}  // namespace

// The indexed delta matcher reports the full matches that hold at least one produced edge: its
// distinct matches equal those of the full per-rule matcher (find_matches, the engine's matcher
// for a state's other edges) restricted to matches holding a produced edge. A match holding two
// produced edges is reported once per produced edge.
TEST(LhsSignatureIndex, DeltaMatchesAreTheFullMatchesHoldingAProducedEdge) {
    World w;
    const SparseBitset& edges = w.hg->get_state(w.state).edges;
    const AncestryCandidates cands{w.hg.get(), w.state, &edges};
    auto get_edge = [&](EdgeId e) -> const Edge& { return w.hg->get_edge(e); };
    auto get_sig = [&](EdgeId e) -> const EdgeSignature& { return w.hg->edge_signature(e); };

    for (const size_t n : kRuleCounts) {
        const std::vector<RewriteRule> rules = w.rules(n);
        LhsSignatureIndex index;
        index.build(rules.data(), rules.size(), LhsSignatureIndex::Positions::All);
        std::vector<Found> full;
        for (size_t r = 0; r < n; ++r)
            find_matches(rules[r], static_cast<uint16_t>(r), w.state, edges, cands, get_edge, get_sig,
                         collector(full, rules));

        size_t total = 0, listed = 0, accepted = 0;
        for (int trial = 0; trial < 12; ++trial) {
            // 1 to 7 produced edges of the state, and one edge outside it on the last trial.
            std::vector<EdgeId> produced;
            const uint32_t k = 1 + draw(w.rng, 7);
            for (uint32_t i = 0; i < k; ++i) produced.push_back(w.ids[draw(w.rng, 80)]);
            if (trial == 11) produced.push_back(w.outside);
            std::vector<Found> indexed, reference;
            std::vector<uint64_t> keys;
            find_delta_matches_indexed(index, rules.data(), w.state, edges, cands, get_edge, get_sig,
                                       collector(indexed, rules), produced.data(),
                                       static_cast<uint8_t>(produced.size()), keys);
            for (const Found& f : full)
                for (EdgeId e : f.edges)
                    if (std::find(produced.begin(), produced.end(), e) != produced.end()) {
                        reference.push_back(f);
                        break;
                    }
            std::sort(indexed.begin(), indexed.end());
            std::sort(reference.begin(), reference.end());
            const size_t reported = indexed.size();
            indexed.erase(std::unique(indexed.begin(), indexed.end()), indexed.end());
            EXPECT_TRUE(indexed == reference) << n << " rules, trial " << trial << ": " << indexed.size()
                                              << " distinct delta matches, " << reference.size()
                                              << " full matches holding a produced edge";
            EXPECT_GE(reported, indexed.size());
            total += reference.size();
            // The neighbour filter lists a subset of the pairs the signatures accept.
            const std::vector<uint64_t> all = accepted_pairs(rules, produced, edges, get_sig, false);
            EXPECT_TRUE(std::includes(all.begin(), all.end(), keys.begin(), keys.end()));
            listed += keys.size();
            accepted += all.size();
        }
        if (n >= 10) EXPECT_GT(total, 0u) << n << " rules";
        if (n >= 776) EXPECT_LT(listed, accepted) << n << " rules";
    }
}

// The indexed matcher seeds a rule in the state's edge order, the per-rule matcher in its own
// candidate order, so the two are compared as sorted lists.
TEST(LhsSignatureIndex, FullMatchesEqualThePerRuleScan) {
    World w;
    const SparseBitset& edges = w.hg->get_state(w.state).edges;
    const AncestryCandidates cands{w.hg.get(), w.state, &edges};
    auto get_edge = [&](EdgeId e) -> const Edge& { return w.hg->get_edge(e); };
    auto get_sig = [&](EdgeId e) -> const EdgeSignature& { return w.hg->edge_signature(e); };

    for (const size_t n : kRuleCounts) {
        const std::vector<RewriteRule> rules = w.rules(n);
        LhsSignatureIndex index;
        index.build(rules.data(), rules.size(), LhsSignatureIndex::Positions::Seed);

        std::vector<Found> per_rule, indexed;
        for (size_t r = 0; r < n; ++r)
            find_matches(rules[r], static_cast<uint16_t>(r), w.state, edges, cands, get_edge,
                         get_sig, collector(per_rule, rules));
        StateEdges state_edges;
        std::vector<uint64_t> keys;
        find_matches_indexed(index, rules.data(), w.state, edges, cands, get_edge, get_sig,
                             collector(indexed, rules), state_edges, keys);
        std::sort(per_rule.begin(), per_rule.end());
        std::sort(indexed.begin(), indexed.end());
        ASSERT_EQ(indexed.size(), per_rule.size()) << n << " rules";
        EXPECT_TRUE(indexed == per_rule) << n << " rules";
        if (n >= 10) EXPECT_GT(per_rule.size(), 0u) << n << " rules";
        // The seeds are a subset of the (rule, state edge) pairs the seed signatures accept, the
        // slot being the edge's place in the state's order, and fewer.
        ASSERT_EQ(state_edges.size(), w.ids.size());
        std::vector<EdgeId> in_order;
        for (uint32_t s = 0; s < state_edges.size(); ++s) in_order.push_back(state_edges.edge(s));
        const std::vector<uint64_t> all = accepted_pairs(rules, in_order, edges, get_sig, true);
        EXPECT_TRUE(std::includes(all.begin(), all.end(), keys.begin(), keys.end()));
        if (n >= 776) EXPECT_LT(keys.size(), all.size()) << n << " rules";
    }
}
