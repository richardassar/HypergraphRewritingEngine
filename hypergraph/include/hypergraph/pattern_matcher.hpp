#pragma once
#include "hgcommon/namespace.hpp"

#include <cstdint>
#include <algorithm>
#include <cstring>
#include <type_traits>
#include <utility>
#include <atomic>
#include <functional>
#include <array>
#include <memory>
#include <vector>

#include "types.hpp"
#include "signature.hpp"
#include "pattern.hpp"
#include "hgcommon/match_core.hpp"
#include "hgcommon/join_core.hpp"
#include "ancestry.hpp"
#include "arena.hpp"
#include "bitset.hpp"
#include "segmented_array.hpp"
#include "lock_free_list.hpp"
#include "concurrent_map.hpp"

namespace HG_NAMESPACE {
namespace engine {

// CANDIDATE-BRANCH COVERAGE. The join reaches candidates three ways and they are not
// interchangeable: an unbound seed edge with no repeated variable scans the state's edges by
// arity, an unbound seed edge WITH a repeated variable scans a signature partition, and a seed
// with bound variables intersects the inverted index. A corpus that never produces a
// repeated-variable seed leaves the middle one unexercised by every bench and every sweep, which
// is what happened until the Repeated shape was added.
//
// Registered as HG_MATCH_BRANCH_STATS in the top-level CMakeLists; never on in a shipping build,
// where HG_MATCH_BRANCH_HIT expands to nothing.
#ifdef HG_MATCH_BRANCH_STATS
inline std::atomic<uint64_t>* match_branch_counters() {
    static std::atomic<uint64_t> c[3];
    return c;
}
#define HG_MATCH_BRANCH_HIT(i) \
    (HG_NAMESPACE::engine::match_branch_counters()[(i)].fetch_add(1, std::memory_order_relaxed))
inline uint64_t match_branch_count(int i) {
    return match_branch_counters()[i].load(std::memory_order_relaxed);
}
#else
#define HG_MATCH_BRANCH_HIT(i) ((void)0)
#endif

// =============================================================================
// Pattern matching on the host
// =============================================================================
//
// The join itself -- recursion, edge-injectivity, binding and unwind, which pattern position is
// bound next -- is hgcommon/join_core.hpp, so the device runs the same one. This file supplies
// the host's half: candidate enumeration from the signature and inverted-vertex indices, and
// what to do with a completed match.
//
// Matching runs synchronously here: the whole depth-first search happens inside one task, and
// only the completed match spawns a job. ParallelEvolutionEngine::execute_scan_task and
// ::execute_expand_task are the other host scheduler, expanding by spawning a task per candidate
// rather than by recursing; they select the next pattern position with the same
// hgcommon::join_next_position this join uses.
//
// =============================================================================
// WHAT THIS JOIN COSTS, AND WHERE IT STOPS BEING OPTIMAL
// =============================================================================
//
// This is an edge-at-a-time backtracking join: the rule's match_order fixes which LHS edge is
// bound at each depth, and each step generates candidates by intersecting the inverted vertex
// index on the variables already bound. In database terms that is a binary join plan executed
// depth-first with index lookups, and compute_match_order picks the best plan of that kind --
// connected, so no step is a cartesian product.
//
// FOR ONE OR TWO LHS EDGES, WHICH IS EVERY RULE IN THE TEST CORPUS, THAT IS OPTIMAL. Every
// two-atom conjunctive query is acyclic (GYO removes each atom's exclusive variables, leaving
// one atom contained in the other), and with a connected order the work is the number of edge
// pairs sharing the bound vertex -- the output size -- plus an O(arity) validation per candidate.
// There is no third atom for a partial match to fail against, so no intermediate result is built
// that the output does not contain.
//
// FOR THREE OR MORE LHS EDGES IT IS NOT OPTIMAL, and MAX_PATTERN_EDGES is 16, so rules can reach
// that. Two separate gaps open:
//
//   Acyclic patterns: a partial match can now fail to extend, so intermediate results are built
//   that never appear in the output. Yannakakis-style semi-join reduction would restore
//   O(input + output); this does not do it.
//
//   Cyclic patterns: no binary plan is optimal at all, whatever the order. The triangle LHS
//   {{x,y},{y,z},{z,x}} over a state of N binary edges has at most N^1.5 matches (the AGM bound),
//   while this join binds N candidates for the first edge and up to N for the second before the
//   third can prune -- Omega(N^2). The gap is polynomial and grows with N. Closing it needs a
//   worst-case-optimal join, which enumerates VARIABLE by variable rather than edge by edge,
//   intersecting the edges that mention the current variable at each step (Leapfrog Triejoin and
//   its relatives). That is a different algorithm class, not a better order: the ordering work
//   already reached the best binary plan, so no further ordering effort can close this.
//
// A worst-case-optimal join would additionally need per-position sorted access -- "given the
// binding so far, seek the next vertex value at this position" -- which the ancestry walk does
// not provide; it answers set containment, not ordered seek.


// =============================================================================
// Candidate Validation
// =============================================================================

// Validate candidate edge against pattern edge, extending binding
// Returns true if validation succeeds, binding is modified in place. `orient` 1 binds a
// two-vertex edge reversed (hgcommon::edge_orientation_mask).
bool validate_candidate(
    const VertexId* edge_vertices,
    uint8_t edge_arity,
    const PatternEdge& pattern_edge,
    VariableBinding& binding,
    uint8_t orient = 0
);

// =============================================================================
// Pattern Matching Context
// =============================================================================
// Shared context for all tasks in a matching session.

template<typename EdgeAccessor, typename SignatureAccessor = std::function<const EdgeSignature&(EdgeId)>>
struct PatternMatchingContext {
    // Rule being matched
    const RewriteRule* rule;
    uint16_t rule_index;

    // State being matched against
    StateId state_id;
    const SparseBitset* state_edges;  // Bitset of edges in this state

    const AncestryCandidates* candidates;  // the state's edges by ancestry (ancestry.hpp)

    // Edge accessor
    EdgeAccessor get_edge;

    // Signature accessor (cached signatures for O(1) lookup)
    SignatureAccessor get_signature;

    // Per-edge pattern signatures are read from `rule` (immutable after
    // RewriteRule::compute_var_counts); the context holds no copy.

    // Coordination
    std::atomic<bool>* should_terminate;
    std::atomic<size_t>* matches_found;
    size_t max_matches;

    // Match callback: called for each complete match
    // Signature: void(rule_index, edges_in_pattern_order, num_edges, binding, state_id)
    using MatchCallback = std::function<void(
        uint16_t, const EdgeId*, uint8_t, const VariableBinding&, StateId)>;
    MatchCallback on_match;

    PatternMatchingContext(
        const RewriteRule* r,
        uint16_t ridx,
        StateId sid,
        const SparseBitset* edges,
        const AncestryCandidates* cands,
        EdgeAccessor accessor,
        SignatureAccessor sig_accessor,
        MatchCallback callback
    )
        : rule(r)
        , rule_index(ridx)
        , state_id(sid)
        , state_edges(edges)
        , candidates(cands)
        , get_edge(accessor)
        , get_signature(sig_accessor)
        , should_terminate(nullptr)
        , matches_found(nullptr)
        , max_matches(SIZE_MAX)
        , on_match(callback)
    {}
};

// =============================================================================
// Candidate Generation (HGMatch Algorithm 4)
// =============================================================================

template<typename EdgeAccessor, typename CandidateCallback>
void generate_candidates(
    const PatternEdge& pattern_edge,
    const EdgeSignature& pattern_sig,
    const VertexId* bindings,                  // indexed by variable; read only where bound
    uint32_t bound_mask,
    const SparseBitset& state_edges,
    const AncestryCandidates& candidates,
    const EdgeAccessor& get_edge,
    bool unordered,                            // two orientations: no position check
    CandidateCallback&& on_candidate
) {
    // Collect bound vertices and their required positions
    VertexId bound_vertices[MAX_ARITY];
    uint8_t bound_positions[MAX_ARITY];
    uint8_t num_bound = 0;

    for (uint8_t i = 0; i < pattern_edge.arity; ++i) {
        uint8_t var = pattern_edge.var_at(i);
        if (bound_mask & (1u << var)) {
            bound_vertices[num_bound] = bindings[var];
            bound_positions[num_bound] = i;
            num_bound++;
        }
    }

    if (num_bound == 0) {
        if (pattern_sig.num_distinct() == pattern_edge.arity) {
            // All-distinct pattern edge: it imposes no vertex-repetition constraint, so
            // every arity-k edge of this state is a candidate. Scan this state's own edges
            // once and keep those of matching arity. validate_candidate re-checks arity
            // downstream.
            HG_MATCH_BRANCH_HIT(0);
            const uint8_t want_arity = pattern_edge.arity;
            state_edges.for_each([&](EdgeId eid) {
                const auto& edge = get_edge(eid);
                if (edge.arity == want_arity) {
                    on_candidate(eid, edge);
                }
            });
        } else {
            // Repeated-variable seed edge: keep the edges whose signature is compatible
            // with the pattern's (signature_compatible, O(arity) per edge).
            HG_MATCH_BRANCH_HIT(1);
            candidates.for_each_edge_compatible(
                pattern_sig,
                [&](EdgeId eid) {
                    const auto& edge = get_edge(eid);
                    return EdgeSignature::from_edge(edge.vertices, edge.arity);
                },
                [&](EdgeId eid) { on_candidate(eid, get_edge(eid)); });
        }
    } else {
        // Have bound variables: use inverted index intersection. The intersection has
        // already fetched each edge to test containment; it hands that edge to us.
        HG_MATCH_BRANCH_HIT(2);
        candidates.for_each_edge_containing_all(
            bound_vertices, num_bound,
            [&](EdgeId eid, const auto& edge) {
                // Check bound vertices at the required positions. No signature test here:
                // validate_candidate (run by on_candidate) binds each variable on first
                // occurrence and checks equality on repeat, which enforces exactly the
                // repetition constraint signature_compatible would — at O(arity) instead
                // of O(arity^2) — and rejects every edge the signature test would.
                // An undirected two-vertex pattern edge holds its bound vertices at either
                // position, and the binding tests them.
                bool valid = true;
                for (uint8_t i = 0; i < num_bound && valid && !unordered; ++i) {
                    if (edge.vertices[bound_positions[i]] != bound_vertices[i]) {
                        valid = false;
                    }
                }

                if (valid) {
                    on_candidate(eid, edge);
                }
            }
        );
    }
}

// =============================================================================
// The join, over this engine's indices
// =============================================================================
// hgcommon/join_core.hpp owns the recursion, the edge-injectivity rule, the binding and its
// unwind, and the order in which pattern positions are bound. This supplies the two things that
// are genuinely host-specific: how candidates are enumerated, and what an emitted match is.

// `Undirected` is the rule's "UndirectedEdges" reading (hgcommon::join_dfs reads undirected()), a
// template parameter so a directed join carries no test of it.
template<typename EdgeAccessor, typename SignatureAccessor, bool Undirected = false>
struct HostJoinContext {
    using JoinState = hgcommon::JoinState<MAX_PATTERN_EDGES, MAX_VARS, EdgeId, VertexId>;

    PatternMatchingContext<EdgeAccessor, SignatureAccessor>* mc;

    explicit HostJoinContext(PatternMatchingContext<EdgeAccessor, SignatureAccessor>* m)
        : mc(m), levels(level_frames().take()) {}
    ~HostJoinContext() { level_frames().give_back(); }
    HostJoinContext(const HostJoinContext&) = delete;
    HostJoinContext& operator=(const HostJoinContext&) = delete;

    // Enumerating a candidate already fetched its edge, so the candidate carries it rather than
    // handing the join an id to look up again.
    //
    // The edge type comes from the accessor, not from types.hpp: the matcher is generic over it
    // (the pattern-matching tests supply their own). The accessor must return a REFERENCE --
    // pointing at a returned temporary would dangle for the whole join.
    using EdgeRef = decltype(std::declval<const EdgeAccessor&>()(EdgeId{}));
    static_assert(std::is_reference_v<EdgeRef>,
                  "edge accessor must return a reference; the join holds the edge across binding");
    using EdgeType = std::remove_cv_t<std::remove_reference_t<EdgeRef>>;

    struct Candidate {
        EdgeId          id;
        const EdgeType* edge;
    };

    uint8_t        num_lhs_edges()          const { return mc->rule->num_lhs_edges; }
    uint8_t        order_at(uint8_t k)      const { return mc->rule->match_order[k]; }
    const uint8_t* pattern_vars(uint8_t p)  const { return mc->rule->lhs[p].vars; }
    uint8_t        pattern_arity(uint8_t p) const { return mc->rule->lhs[p].arity; }

    Candidate candidate_of(EdgeId e) const { return Candidate{e, &mc->get_edge(e)}; }
    EdgeId    candidate_id(const Candidate& c)      const { return c.id; }
    const VertexId* edge_vertices(const Candidate& c) const { return c.edge->vertices; }
    uint8_t         edge_arity(const Candidate& c)    const { return c.edge->arity; }

    // Every enumeration branch in generate_candidates is already filtered by the state's edge
    // bitset, so a candidate reaching the join is in the state by construction. A SEEDED join
    // takes its anchor from the caller, not from the enumerator, so the anchor's membership is
    // checked at the call site (find_delta_matches) instead.
    bool usable(EdgeId) const { return true; }

    bool aborted() const {
        return mc->should_terminate && mc->should_terminate->load();
    }

    bool undirected() const { return Undirected; }

    // A depth's candidates are generated when the depth is opened and read back one at a time.
    // generate_candidates walks its indices through callbacks, so the cursor holds the list the
    // walk produced; each depth has its own buffer, reused across joins on this thread.
    using Cand = Candidate;
    struct Cursor {
        const Candidate* items = nullptr;
        size_t n = 0, i = 0;
    };
    void cursor_open(uint8_t p, const JoinState& st, Cursor& c) const {
        std::vector<Candidate>& buf = (*levels)[st.depth];
        buf.clear();
        generate_candidates(
            mc->rule->lhs[p], mc->rule->lhs_sig[p],
            st.binding, st.bound_mask, *mc->state_edges,
            *mc->candidates, mc->get_edge,
            undirected() && hgcommon::undirected_flippable(mc->rule->lhs[p].vars,
                                                          mc->rule->lhs[p].arity),
            [&](EdgeId eid, const EdgeType& edge) { buf.push_back(Candidate{eid, &edge}); });
        c.items = buf.data();
        c.n = buf.size();
        c.i = 0;
    }
    bool cursor_next(Cursor& c, Candidate& out) const {
        if (c.i >= c.n) return false;
        out = c.items[c.i++];
        return true;
    }

private:
    using Levels = std::array<std::vector<Candidate>, MAX_PATTERN_EDGES>;
    // One Levels per join live on this thread: an emit may run another join before returning.
    struct LevelFrames {
        std::vector<std::unique_ptr<Levels>> frames;
        size_t in_use = 0;
        Levels* take() {
            if (in_use == frames.size()) frames.push_back(std::make_unique<Levels>());
            return frames[in_use++].get();
        }
        void give_back() { --in_use; }
    };
    static LevelFrames& level_frames() {
        HG_THREAD_LOCAL(LevelFrames, frames);
        return frames;
    }
    Levels* levels;
};

// A completed match: deduplicate, report, count. One body for the full scan and the seeded scan.
//
// `scratch` is INVALID_ID in every slot on entry and is left that way on exit. It belongs to
// the session, not the match, so a completed match costs two writes per bound variable rather
// than the 128-byte memset a fresh VariableBinding would zero-fill.
template<typename EdgeAccessor, typename SignatureAccessor, typename JoinState>
void emit_match(PatternMatchingContext<EdgeAccessor, SignatureAccessor>& mc,
                VariableBinding& scratch,
                const JoinState& st) {
    EdgeId edges_in_order[MAX_PATTERN_EDGES];
    std::memset(edges_in_order, 0xFF, sizeof(edges_in_order));
    for (uint8_t d = 0; d < st.depth; ++d) edges_in_order[st.pattern[d]] = st.matched[d];

    // Undirected: the match is emitted under its orientation variant, or not at all when an
    // automorphic match is emitted in its place.
    uint32_t rule_id = mc.rule_index;
    if (mc.rule->und.undirected &&
        !hgcommon::undirected_resolve(
            mc.rule->und, mc.rule_index, mc.rule->num_lhs_edges, edges_in_order, st.binding,
            hgcommon::undirected_mask_of_positions(mc.rule->und, st.reversed_mask),
            [&](EdgeId e) { return mc.get_edge(e).vertices[0]; }, rule_id))
        return;

    if (mc.on_match) {
        // Only the BOUND variables are copied across. The join's unwind restores the mask and
        // leaves behind the vertex a discarded branch wrote, while resolve_rhs_vertices
        // (hgcommon/rewrite_core.hpp) reads bindings[var] directly and takes INVALID_ID to mean
        // "not matched, allocate a fresh vertex" -- it never consults the mask. So an unbound
        // variable MUST carry INVALID_ID here, or a rule whose RHS introduces that variable
        // would build its edge from a vertex belonging to a match that was rejected.
        for (uint32_t m = st.bound_mask; m; m &= m - 1) {
            const uint8_t var = static_cast<uint8_t>(hgcommon::ctz(m));
            scratch.bind(var, st.binding[var]);
        }
        mc.on_match(static_cast<uint16_t>(rule_id), edges_in_order, mc.rule->num_lhs_edges,
                    scratch, mc.state_id);
        // Back to all-INVALID_ID for the next match. Callers copy the binding rather than
        // retaining a reference to it.
        for (uint32_t m = st.bound_mask; m; m &= m - 1) {
            scratch.unbind(static_cast<uint8_t>(hgcommon::ctz(m)));
        }
    }

    if (mc.matches_found) {
        size_t count = mc.matches_found->fetch_add(1) + 1;
        if (count >= mc.max_matches && mc.should_terminate) {
            mc.should_terminate->store(true);
        }
    }
}

// =============================================================================
// SCAN Task
// =============================================================================
// Every match of the rule in the state. Executes synchronously.

template<typename EdgeAccessor, typename SignatureAccessor>
void scan_pattern(
    PatternMatchingContext<EdgeAccessor, SignatureAccessor>& mc
) {
    if (mc.rule->num_lhs_edges == 0) return;

    VariableBinding scratch;
    auto run = [&](auto undirected) {
        HostJoinContext<EdgeAccessor, SignatureAccessor, decltype(undirected)::value> ctx(&mc);
        typename decltype(ctx)::JoinState st;
        st.reset();
        hgcommon::join_dfs(ctx, st, [&](const auto& s) { emit_match(mc, scratch, s); });
    };
    if (mc.rule->und.undirected) run(std::true_type{});
    else run(std::false_type{});
}

// =============================================================================
// Public API
// =============================================================================

// Find all matches for a rule in a state
template<typename EdgeAccessor, typename SignatureAccessor, typename MatchCallback>
void find_matches(
    const RewriteRule& rule,
    uint16_t rule_index,
    StateId state_id,
    const SparseBitset& state_edges,
    const AncestryCandidates& candidates,
    EdgeAccessor get_edge,
    SignatureAccessor get_signature,
    MatchCallback&& on_match,
    std::atomic<bool>* should_terminate = nullptr,
    std::atomic<size_t>* matches_found = nullptr,
    size_t max_matches = SIZE_MAX
) {
    PatternMatchingContext<EdgeAccessor, SignatureAccessor> ctx(
        &rule, rule_index, state_id, &state_edges,
        &candidates, get_edge, get_signature,
        std::forward<MatchCallback>(on_match)
    );

    ctx.should_terminate = should_terminate;
    ctx.matches_found = matches_found;
    ctx.max_matches = max_matches;

    scan_pattern(ctx);
}

// Backward-compatible overload: computes signatures on-the-fly
// Use the version with SignatureAccessor for better performance
template<typename EdgeAccessor, typename MatchCallback>
void find_matches(
    const RewriteRule& rule,
    uint16_t rule_index,
    StateId state_id,
    const SparseBitset& state_edges,
    const AncestryCandidates& candidates,
    EdgeAccessor get_edge,
    MatchCallback&& on_match,
    std::atomic<bool>* should_terminate = nullptr,
    std::atomic<size_t>* matches_found = nullptr,
    size_t max_matches = SIZE_MAX
) {
    // Create a signature accessor that computes on-the-fly
    auto compute_signature = [&get_edge](EdgeId eid) -> EdgeSignature {
        const auto& edge = get_edge(eid);
        return EdgeSignature::from_edge(edge.vertices, edge.arity);
    };

    find_matches(rule, rule_index, state_id, state_edges,
                 candidates, get_edge, compute_signature,
                 std::forward<MatchCallback>(on_match),
                 should_terminate, matches_found, max_matches);
}

// =============================================================================
// Delta Matching - Only find NEW matches involving produced edges
// =============================================================================
// For match forwarding optimization: new matches must include at least one
// produced edge. We start pattern matching from produced edges only, which
// dramatically reduces the search space.
//
// For a k-edge pattern, we try each produced edge at each pattern position.
// Deduplication handles overlaps when multiple produced edges are in one match.

template<typename EdgeAccessor, typename SignatureAccessor>
void scan_pattern_from_edge(
    PatternMatchingContext<EdgeAccessor, SignatureAccessor>& mc,
    EdgeId starting_edge,
    uint8_t pattern_position
) {
    if (mc.rule->num_lhs_edges == 0) return;

    // The anchor bypasses generate_candidates, so the signature test it would have applied is
    // applied here. join_seed binds the anchor, which rejects any edge this would have.
    const EdgeSignature& data_sig = mc.get_signature(starting_edge);
    if (!signature_compatible(data_sig, mc.rule->lhs_sig[pattern_position])) {
        return;
    }

    VariableBinding scratch;
    auto run = [&](auto undirected) {
        HostJoinContext<EdgeAccessor, SignatureAccessor, decltype(undirected)::value> ctx(&mc);
        typename decltype(ctx)::JoinState st;
        hgcommon::join_seed(ctx, st, starting_edge, pattern_position,
                            [&](const auto& s) { emit_match(mc, scratch, s); });
    };
    if (mc.rule->und.undirected) run(std::true_type{});
    else run(std::false_type{});
}

// Find matches that include at least one of the produced edges
// This is used for delta matching: only search for NEW patterns
template<typename EdgeAccessor, typename SignatureAccessor, typename MatchCallback>
void find_delta_matches(
    const RewriteRule& rule,
    uint16_t rule_index,
    StateId state_id,
    const SparseBitset& state_edges,
    const AncestryCandidates& candidates,
    EdgeAccessor get_edge,
    SignatureAccessor get_signature,
    MatchCallback&& on_match,
    const EdgeId* produced_edges,
    uint8_t num_produced,
    std::atomic<bool>* should_terminate = nullptr,
    std::atomic<size_t>* matches_found = nullptr,
    size_t max_matches = SIZE_MAX
) {
    if (num_produced == 0) return;

    PatternMatchingContext<EdgeAccessor, SignatureAccessor> ctx(
        &rule, rule_index, state_id, &state_edges,
        &candidates, get_edge, get_signature,
        std::forward<MatchCallback>(on_match)
    );

    ctx.should_terminate = should_terminate;
    ctx.matches_found = matches_found;
    ctx.max_matches = max_matches;

    // For each produced edge, try it at each pattern position
    // This ensures we find all matches that include at least one produced edge
    for (uint8_t p = 0; p < num_produced; ++p) {
        EdgeId produced = produced_edges[p];

        // Skip if edge not in state (shouldn't happen, but safety check)
        if (!state_edges.contains(produced)) continue;

        for (uint8_t pos = 0; pos < rule.num_lhs_edges; ++pos) {
            if (should_terminate && should_terminate->load()) return;

            scan_pattern_from_edge(ctx, produced, pos);
        }
    }
}

// =============================================================================
// Rule index by left-hand signature
// =============================================================================
// The (rule, lhs position) pairs whose pattern signature accepts a data edge. Built once from the
// rule table, keyed by the distinct lhs signatures: a data edge is tested with
// signature_compatible against the distinct lhs signatures of its own arity, and each accepting
// signature lists its pairs. The key is the pattern side because the data side has Bell(a)
// repetition patterns at arity a (about 1e10 at arity 16).
//
// Built over every lhs position it serves delta matching (an edge a rewrite produced can sit at
// any position); built over each rule's seed position (match_order[0]) it serves full matching.
//
// NEIGHBOUR FILTER (Positions::All). A pair (rule r, position k) of a directed rule with a second
// lhs edge q sharing a variable x with k is filed under a feature (sig k, i, sig q, j): x sits at
// position i of k and position j of q. A match that places data edge e at k places a state edge
// e' at q with e'[j] == e[i], and the signatures of e and e' are accepted by those of k and q, so
// append_pairs lists the pair only when such an e' is at vertex e[i]. q is the edge sharing a
// variable with k whose signature has the fewest lhs positions in the table, the lowest index on
// a tie. Pairs of an undirected rule or of a one-edge rule are listed by signature alone.
class LhsSignatureIndex {
public:
    enum class Positions { All, Seed };

    // Pair key: rule in bits 40-55, a caller's slot (a produced edge, a signature group) in bits
    // 8-39, lhs position in bits 0-7. Ascending keys run one rule after another, and within a
    // rule by slot, then position.
    static uint64_t pair_key(uint16_t rule, uint32_t slot, uint8_t pos) {
        return (uint64_t{rule} << 40) | (uint64_t{slot} << 8) | pos;
    }
    static uint16_t key_rule(uint64_t key) { return static_cast<uint16_t>(key >> 40); }
    static uint32_t key_slot(uint64_t key) { return static_cast<uint32_t>(key >> 8); }
    static uint8_t key_pos(uint64_t key) { return static_cast<uint8_t>(key); }

    void build(const RewriteRule* rules, size_t num_rules, Positions positions) {
        num_rules_ = num_rules;
        sigs_.clear();
        plain_begin_.clear();
        plain_pairs_.clear();
        feature_keys_.clear();
        feature_begin_.clear();
        feature_pairs_.clear();
        position_mask_.clear();

        // The distinct signatures of every lhs position, by (arity, pattern), and the number of
        // positions holding each.
        struct Use { EdgeSignature sig; uint32_t count; };
        std::vector<Use> uses;
        for (size_t r = 0; r < num_rules; ++r)
            for (uint8_t p = 0; p < rules[r].num_lhs_edges; ++p)
                uses.push_back({rules[r].lhs_sig[p], 1u});
        std::sort(uses.begin(), uses.end(), [](const Use& a, const Use& b) { return less(a.sig, b.sig); });
        std::vector<uint32_t> count;
        for (size_t i = 0; i < uses.size(); ++i) {
            if (i == 0 || uses[i].sig != uses[i - 1].sig) {
                sigs_.push_back(uses[i].sig);
                count.push_back(0u);
            }
            ++count.back();
        }
        uint32_t s = 0;
        for (uint32_t a = 0; a <= MAX_ARITY + 1u; ++a) {
            while (s < sigs_.size() && sigs_[s].arity < a) ++s;
            arity_begin_[a] = s;
        }
        position_mask_.assign(sigs_.size(), 0u);

        struct Plain { uint32_t sig; uint32_t pair; };
        struct Feature { uint64_t key; uint32_t pair; };
        std::vector<Plain> plain;
        std::vector<Feature> features;
        for (size_t r = 0; r < num_rules; ++r) {
            const RewriteRule& rule = rules[r];
            for (uint8_t k = 0; k < rule.num_lhs_edges; ++k) {
                if (positions == Positions::Seed && k != rule.match_order[0]) continue;
                const uint32_t pair = static_cast<uint32_t>((r << 8) | k);
                const uint32_t sk = id_of(rule.lhs_sig[k]);
                // The neighbour: the edge sharing a variable with k whose signature is rarest.
                uint8_t best_q = 0, best_i = 0, best_j = 0;
                uint32_t best_count = UINT32_MAX;
                if (positions == Positions::All && !rule.und.undirected) {
                    for (uint8_t q = 0; q < rule.num_lhs_edges; ++q) {
                        if (q == k) continue;
                        uint8_t i = 0, j = 0;
                        if (!shared_position(rule.lhs[k], rule.lhs[q], i, j)) continue;
                        const uint32_t c = count[id_of(rule.lhs_sig[q])];
                        if (c < best_count) { best_count = c; best_q = q; best_i = i; best_j = j; }
                    }
                }
                if (best_count == UINT32_MAX) {
                    plain.push_back({sk, pair});
                    continue;
                }
                features.push_back({feature_key(sk, best_i, id_of(rule.lhs_sig[best_q]), best_j), pair});
                position_mask_[sk] |= 1u << best_i;
            }
        }
        // Plain pairs by signature, each run ascending; features by key, each run ascending.
        std::sort(plain.begin(), plain.end(), [](const Plain& a, const Plain& b) {
            return a.sig != b.sig ? a.sig < b.sig : a.pair < b.pair;
        });
        plain_begin_.assign(sigs_.size() + 1, 0u);
        for (const Plain& p : plain) ++plain_begin_[p.sig + 1];
        for (size_t i = 0; i < sigs_.size(); ++i) plain_begin_[i + 1] += plain_begin_[i];
        for (const Plain& p : plain) plain_pairs_.push_back(p.pair);
        std::sort(features.begin(), features.end(), [](const Feature& a, const Feature& b) {
            return a.key != b.key ? a.key < b.key : a.pair < b.pair;
        });
        for (size_t i = 0; i < features.size(); ++i) {
            if (i == 0 || features[i].key != features[i - 1].key) {
                feature_keys_.push_back(features[i].key);
                feature_begin_.push_back(static_cast<uint32_t>(feature_pairs_.size()));
            }
            feature_pairs_.push_back(features[i].pair);
        }
        feature_begin_.push_back(static_cast<uint32_t>(feature_pairs_.size()));
    }

    size_t num_rules() const { return num_rules_; }

    // Appends pair_key(rule, slot, pos) for every pair whose lhs signature accepts data_sig, with
    // no neighbour filter.
    template<typename KeyVec>
    void append_pairs(const EdgeSignature& data_sig, uint32_t slot, KeyVec& keys) const {
        for_each_accepting(data_sig, [&](uint32_t s) {
            append_plain(s, slot, keys);
            if (position_mask_[s] != 0) append_features_of(s, slot, keys);
        });
    }

    // Appends pair_key(rule, slot, pos) for the pairs whose lhs signature accepts edge `self`
    // (vertices `verts`, signature data_sig) and whose neighbour feature some state edge at its
    // vertices meets. edges_at(v, f) calls f(edge id, const Edge&) for every state edge holding v;
    // sig_of(id) is that edge's signature. A pair can be appended more than once.
    template<typename KeyVec, typename EdgesAt, typename SigOf>
    void append_pairs(EdgeId self, const VertexId* verts, const EdgeSignature& data_sig,
                      uint32_t slot, EdgesAt&& edges_at, SigOf&& sig_of, KeyVec& keys) const {
        uint32_t accepted[kMaxAccepted];
        uint32_t num_accepted = 0;
        uint32_t positions = 0;
        for_each_accepting(data_sig, [&](uint32_t s) {
            append_plain(s, slot, keys);
            if (position_mask_[s] == 0) return;
            positions |= position_mask_[s];
            if (num_accepted < kMaxAccepted) accepted[num_accepted++] = s;
            else append_features_of(s, slot, keys);
        });
        for (uint8_t i = 0; i < data_sig.arity && positions != 0; ++i) {
            if (!((positions >> i) & 1u)) continue;
            const VertexId v = verts[i];
            edges_at(v, [&](EdgeId e, const auto& edge) {
                if (e == self) return;
                const EdgeSignature& sig = sig_of(e);
                for (uint8_t j = 0; j < edge.arity; ++j) {
                    if (edge.vertices[j] != v) continue;
                    for_each_accepting(sig, [&](uint32_t b) {
                        for (uint32_t n = 0; n < num_accepted; ++n) {
                            if (!((position_mask_[accepted[n]] >> i) & 1u)) continue;
                            append_feature(feature_key(accepted[n], i, b, j), slot, keys);
                        }
                    });
                }
            });
        }
    }

private:
    static constexpr uint32_t kMaxAccepted = 64;

    static bool less(const EdgeSignature& a, const EdgeSignature& b) {
        if (a.arity != b.arity) return a.arity < b.arity;
        return std::memcmp(a.pattern, b.pattern, a.arity) < 0;
    }
    uint32_t id_of(const EdgeSignature& sig) const {
        return static_cast<uint32_t>(
            std::lower_bound(sigs_.begin(), sigs_.end(), sig, less) - sigs_.begin());
    }
    static uint64_t feature_key(uint32_t sk, uint8_t i, uint32_t sq, uint8_t j) {
        return (uint64_t{sk} << 40) | (uint64_t{sq} << 16) | (uint64_t{i} << 8) | j;
    }
    // The first position i of k and j of q holding one variable, scanning k's positions in order.
    static bool shared_position(const PatternEdge& k, const PatternEdge& q, uint8_t& i, uint8_t& j) {
        for (i = 0; i < k.arity; ++i)
            for (j = 0; j < q.arity; ++j)
                if (k.vars[i] == q.vars[j]) return true;
        return false;
    }
    template<typename F>
    void for_each_accepting(const EdgeSignature& data_sig, F&& f) const {
        if (data_sig.arity > MAX_ARITY) return;
        for (uint32_t s = arity_begin_[data_sig.arity]; s < arity_begin_[data_sig.arity + 1u]; ++s)
            if (signature_compatible(data_sig, sigs_[s])) f(s);
    }
    template<typename KeyVec>
    void push(uint32_t pair, uint32_t slot, KeyVec& keys) const {
        keys.push_back(pair_key(static_cast<uint16_t>(pair >> 8), slot, static_cast<uint8_t>(pair)));
    }
    template<typename KeyVec>
    void append_plain(uint32_t s, uint32_t slot, KeyVec& keys) const {
        for (uint32_t i = plain_begin_[s]; i < plain_begin_[s + 1]; ++i) push(plain_pairs_[i], slot, keys);
    }
    template<typename KeyVec>
    void append_feature(uint64_t key, uint32_t slot, KeyVec& keys) const {
        const auto it = std::lower_bound(feature_keys_.begin(), feature_keys_.end(), key);
        if (it == feature_keys_.end() || *it != key) return;
        const size_t f = static_cast<size_t>(it - feature_keys_.begin());
        for (uint32_t i = feature_begin_[f]; i < feature_begin_[f + 1]; ++i)
            push(feature_pairs_[i], slot, keys);
    }
    // Every filtered pair of signature s, unfiltered: the features of s are a run of keys.
    template<typename KeyVec>
    void append_features_of(uint32_t s, uint32_t slot, KeyVec& keys) const {
        auto it = std::lower_bound(feature_keys_.begin(), feature_keys_.end(), uint64_t{s} << 40);
        for (; it != feature_keys_.end() && (*it >> 40) == s; ++it) {
            const size_t f = static_cast<size_t>(it - feature_keys_.begin());
            for (uint32_t i = feature_begin_[f]; i < feature_begin_[f + 1]; ++i)
                push(feature_pairs_[i], slot, keys);
        }
    }

    size_t num_rules_ = 0;
    std::vector<EdgeSignature> sigs_;      // distinct signatures of every lhs position, by less()
    uint32_t arity_begin_[MAX_ARITY + 2] = {};  // sigs_ of arity a: [arity_begin_[a], arity_begin_[a + 1])
    std::vector<uint32_t> plain_begin_;    // sigs_.size() + 1 offsets into plain_pairs_
    std::vector<uint32_t> plain_pairs_;    // rule << 8 | position, ascending per signature
    std::vector<uint64_t> feature_keys_;   // distinct feature keys, ascending
    std::vector<uint32_t> feature_begin_;  // feature_keys_.size() + 1 offsets into feature_pairs_
    std::vector<uint32_t> feature_pairs_;  // rule << 8 | position, ascending per feature
    std::vector<uint32_t> position_mask_;  // per signature: the anchor positions i of its features
};

// =============================================================================
// Delta matching over every rule
// =============================================================================

// The pairs to scan for the produced edges, as ascending distinct pair keys in `keys` (cleared
// first), the slot being the produced edge's index. A produced edge outside the state contributes
// none, as in find_delta_matches. `index` is built over Positions::All.
template<typename EdgeAccessor, typename SignatureAccessor, typename KeyVec>
void delta_pairs(const LhsSignatureIndex& index, const SparseBitset& state_edges,
                 const AncestryCandidates& candidates, EdgeAccessor get_edge,
                 SignatureAccessor get_signature, const EdgeId* produced_edges,
                 uint8_t num_produced, KeyVec& keys) {
    keys.clear();
    for (uint8_t p = 0; p < num_produced; ++p) {
        const EdgeId e = produced_edges[p];
        if (!state_edges.contains(e)) continue;
        index.append_pairs(
            e, get_edge(e).vertices, get_signature(e), p,
            [&](VertexId v, auto&& f) { candidates.for_each_edge_at(v, f); }, get_signature, keys);
    }
    std::sort(keys.begin(), keys.end());
    keys.erase(std::unique(keys.begin(), keys.end()), keys.end());
}

// find_delta_matches over the rules [0, index.num_rules()): the same matches in the same order,
// scanning only the pairs delta_pairs lists. One context serves every rule.
template<typename EdgeAccessor, typename SignatureAccessor, typename MatchCallback, typename KeyVec>
void find_delta_matches_indexed(
    const LhsSignatureIndex& index,
    const RewriteRule* rules,
    StateId state_id,
    const SparseBitset& state_edges,
    const AncestryCandidates& candidates,
    EdgeAccessor get_edge,
    SignatureAccessor get_signature,
    MatchCallback&& on_match,
    const EdgeId* produced_edges,
    uint8_t num_produced,
    KeyVec& keys
) {
    delta_pairs(index, state_edges, candidates, get_edge, get_signature, produced_edges,
                num_produced, keys);
    if (keys.empty()) return;

    const uint16_t first = LhsSignatureIndex::key_rule(keys[0]);
    PatternMatchingContext<EdgeAccessor, SignatureAccessor> ctx(
        &rules[first], first, state_id, &state_edges,
        &candidates, get_edge, get_signature,
        std::forward<MatchCallback>(on_match)
    );
    for (const uint64_t key : keys) {
        const uint16_t r = LhsSignatureIndex::key_rule(key);
        ctx.rule = &rules[r];
        ctx.rule_index = r;
        scan_pattern_from_edge(ctx, produced_edges[LhsSignatureIndex::key_slot(key)],
                               LhsSignatureIndex::key_pos(key));
    }
}

// =============================================================================
// Full matching over every rule
// =============================================================================

// A state's edges grouped by signature: group g holds the edges of signature sig(g), ascending.
// One pass over the state's edge set, with signatures from the caller's accessor.
class SignatureGroups {
public:
    template<typename SignatureAccessor>
    void build(const SparseBitset& state_edges, SignatureAccessor get_signature) {
        sigs_.clear();
        begin_.clear();
        edges_.clear();
        group_of_.clear();
        slots_.assign(64, 0u);
        state_edges.for_each([&](EdgeId e) {
            const EdgeSignature& sig = get_signature(e);
            group_of_.push_back(group(sig));
        });
        begin_.assign(sigs_.size() + 1, 0u);
        for (const uint32_t g : group_of_) ++begin_[g + 1];
        for (size_t g = 0; g < sigs_.size(); ++g) begin_[g + 1] += begin_[g];
        edges_.resize(group_of_.size());
        std::vector<uint32_t> fill(begin_.begin(), begin_.end() - 1);
        size_t i = 0;
        state_edges.for_each([&](EdgeId e) { edges_[fill[group_of_[i++]]++] = e; });
    }

    uint32_t num_groups() const { return static_cast<uint32_t>(sigs_.size()); }
    const EdgeSignature& sig(uint32_t g) const { return sigs_[g]; }
    uint32_t group_begin(uint32_t g) const { return begin_[g]; }
    uint32_t group_end(uint32_t g) const { return begin_[g + 1]; }
    const std::vector<EdgeId>& edges() const { return edges_; }

private:
    // The group of `sig`, added on first sight. slots_ is open addressing over
    // EdgeSignature::hash(), an entry being group + 1, kept under half full.
    uint32_t group(const EdgeSignature& sig) {
        if (2 * (sigs_.size() + 1) > slots_.size()) {
            std::vector<uint32_t> old(slots_.size() * 2, 0u);
            old.swap(slots_);
            for (const uint32_t entry : old)
                if (entry != 0) slots_[probe(sigs_[entry - 1])] = entry;
        }
        const size_t at = probe(sig);
        if (slots_[at] == 0) {
            sigs_.push_back(sig);
            slots_[at] = static_cast<uint32_t>(sigs_.size());
        }
        return slots_[at] - 1;
    }
    // The slot holding `sig`, or the empty slot where it goes.
    size_t probe(const EdgeSignature& sig) const {
        const size_t mask = slots_.size() - 1;
        for (size_t at = sig.hash() & mask;; at = (at + 1) & mask)
            if (slots_[at] == 0 || sigs_[slots_[at] - 1] == sig) return at;
    }

    std::vector<EdgeSignature> sigs_;
    std::vector<uint32_t> begin_;     // sigs_.size() + 1 offsets into edges_
    std::vector<EdgeId> edges_;
    std::vector<uint32_t> group_of_;  // the group of each edge, in the state's edge order
    std::vector<uint32_t> slots_;
};

// The (rule, group) pairs of a full match, as ascending pair keys in `keys` (cleared first), the
// slot being the group: every group whose signature the rule's seed signature accepts. `index` is
// built over Positions::Seed.
template<typename KeyVec>
void seed_pairs(const LhsSignatureIndex& index, const SignatureGroups& groups, KeyVec& keys) {
    keys.clear();
    for (uint32_t g = 0; g < groups.num_groups(); ++g) index.append_pairs(groups.sig(g), g, keys);
    std::sort(keys.begin(), keys.end());
}

// find_matches over the rules [0, index.num_rules()): the same matches, each rule's join seeded
// with only the state's edges its seed signature accepts. Within a rule the seeds run group by
// group. One context serves every rule.
template<typename EdgeAccessor, typename SignatureAccessor, typename MatchCallback, typename KeyVec>
void find_matches_indexed(
    const LhsSignatureIndex& index,
    const RewriteRule* rules,
    StateId state_id,
    const SparseBitset& state_edges,
    const AncestryCandidates& candidates,
    EdgeAccessor get_edge,
    SignatureAccessor get_signature,
    MatchCallback&& on_match,
    SignatureGroups& groups,
    KeyVec& keys
) {
    groups.build(state_edges, get_signature);
    seed_pairs(index, groups, keys);
    if (keys.empty()) return;

    const uint16_t first = LhsSignatureIndex::key_rule(keys[0]);
    PatternMatchingContext<EdgeAccessor, SignatureAccessor> ctx(
        &rules[first], first, state_id, &state_edges,
        &candidates, get_edge, get_signature,
        std::forward<MatchCallback>(on_match)
    );
    for (const uint64_t key : keys) {
        const uint16_t r = LhsSignatureIndex::key_rule(key);
        const uint32_t g = LhsSignatureIndex::key_slot(key);
        ctx.rule = &rules[r];
        ctx.rule_index = r;
        for (uint32_t i = groups.group_begin(g); i < groups.group_end(g); ++i)
            scan_pattern_from_edge(ctx, groups.edges()[i], LhsSignatureIndex::key_pos(key));
    }
}

}  // namespace engine
}  // namespace HG_NAMESPACE
