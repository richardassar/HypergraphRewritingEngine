#pragma once
#include "hgcommon/namespace.hpp"
// Directed rule automorphism symmetry breaking ("SymmetryBreaking" -> True), shared by host and device.
//
// A directed rule L -> R can admit nontrivial automorphisms: bijections on LHS variables that map
// the directed LHS edges to a permutation `pos[0..L-1]` of themselves and preserve the directed
// RHS edge multiset (up to a bijection of fresh RHS-only variables). For example, the 3D 4-edge
// reversal rule {{1,5},{2,5},{3,5},{4,5}} -> {{5,1},{5,2},{5,3},{5,4}} has S_4 (24) automorphisms,
// so without symmetry breaking every 4-valent sink enumerates 24 identical rewritings.
//
// Because matched edge IDs in a state are pairwise distinct (edge-injectivity) and globally
// immutable across states, every automorphism orbit of a match has a unique lexicographically least
// tuple of edge IDs. This header extracts two sound pruning layers once at rule registration:
//   1. Pairwise transposition constraints (`lt_mask` / `gt_mask`): when swapping LHS positions
//      p < q (fixing all other LHS positions) is a rule automorphism, the orbit-least match MUST
//      satisfy edge[p] < edge[q]. These constraints prune inside join_dfs at every depth (eliminating
//      23/24ths of the search tree for S_4 and all k!-1 duplicates for any S_k star).
//   2. General orbit-least table (`aut[]`, up to DIRECTED_MAX_AUT non-transposition automorphisms):
//      handles cyclic and block-swap symmetries such as C_3 triangles or paired stars at match
//      completion. Because the true orbit minimum is lexicographically <= every group element,
//      checking lt_mask and any subset of Aut(R) never rejects the unique canonical representative.

#include <cstdint>
#include <type_traits>
#include "hgcommon/core.hpp"

namespace HG_NAMESPACE {
namespace common {

constexpr uint32_t DIRECTED_MAX_AUT = 32;

struct DirectedAut {
    uint8_t pos[MAX_PATTERN_EDGES];
};

struct DirectedSymInfo {
    uint8_t enabled = 0;       // 1 when any nontrivial constraint (lt_mask or aut) exists
    uint8_t has_lt = 0;        // 1 when any lt_mask entry is nonzero (enables early join pruning)
    uint8_t num_aut = 0;       // number of general orbit-least permutations stored in aut[]
    uint8_t pad = 0;
    uint16_t lt_mask[MAX_PATTERN_EDGES] = {};  // bit q in lt_mask[p] (p < q) => edge[p] < edge[q]
    uint16_t gt_mask[MAX_PATTERN_EDGES] = {};  // bit p in gt_mask[q] (p < q) => edge[p] < edge[q]
    DirectedAut aut[DIRECTED_MAX_AUT] = {};
};

namespace detail {

template <typename EdgeT, typename = void>
struct has_tag_member : std::false_type {};
template <typename EdgeT>
struct has_tag_member<EdgeT, std::void_t<decltype(std::declval<const EdgeT&>().tag)>> : std::true_type {};

template <typename EdgeT>
inline uint16_t edge_tag_of(const EdgeT& e) {
    if constexpr (has_tag_member<EdgeT>::value) return static_cast<uint16_t>(e.tag);
    else return 0u;
}

template <typename EdgeT>
inline bool rhs_matches_under_perm(const EdgeT* rhs, uint8_t num_rhs, const uint8_t* var_map,
                                   uint32_t lhs_var_mask, const uint8_t* fresh_vars,
                                   uint8_t num_fresh) {
    if (num_rhs == 0) return true;
    // Fast path when no fresh variables exist: exact multiset match under var_map.
    auto check_with_map = [&](const uint8_t* full_map) -> bool {
        bool used[MAX_PATTERN_EDGES] = {};
        for (uint8_t i = 0; i < num_rhs; ++i) {
            bool found = false;
            for (uint8_t j = 0; j < num_rhs; ++j) {
                if (used[j] || rhs[i].arity != rhs[j].arity ||
                    edge_tag_of(rhs[i]) != edge_tag_of(rhs[j]))
                    continue;
                bool eq = true;
                for (uint8_t k = 0; k < rhs[i].arity; ++k) {
                    if (full_map[rhs[i].vars[k]] != rhs[j].vars[k]) {
                        eq = false;
                        break;
                    }
                }
                if (eq) {
                    used[j] = true;
                    found = true;
                    break;
                }
            }
            if (!found) return false;
        }
        return true;
    };

    uint8_t full_map[MAX_VARS];
    for (uint32_t v = 0; v < MAX_VARS; ++v) full_map[v] = static_cast<uint8_t>(v);
    for (uint32_t v = 0; v < MAX_VARS; ++v) {
        if ((lhs_var_mask >> v) & 1u) full_map[v] = var_map[v];
    }
    if (num_fresh == 0) return check_with_map(full_map);
    // Try identity on fresh variables first (covers almost all rules in O(1)).
    if (check_with_map(full_map)) return true;
    // Backtrack over bijections of fresh variables when num_fresh <= 6.
    if (num_fresh > 6) return false;
    bool fresh_used[8] = {};
    auto dfs_fresh = [&](auto&& self, uint8_t idx) -> bool {
        if (idx == num_fresh) return check_with_map(full_map);
        for (uint8_t k = 0; k < num_fresh; ++k) {
            if (fresh_used[k]) continue;
            fresh_used[k] = true;
            full_map[fresh_vars[idx]] = fresh_vars[k];
            if (self(self, static_cast<uint8_t>(idx + 1))) return true;
            fresh_used[k] = false;
        }
        return false;
    };
    return dfs_fresh(dfs_fresh, 0);
}

// Test whether a given LHS edge permutation `pos[0..L-1]` is induced by a bijection on LHS vars
// that also preserves the RHS multiset.
template <typename EdgeT>
inline bool is_directed_rule_aut(const EdgeT* lhs, uint8_t num_lhs, const EdgeT* rhs,
                                 uint8_t num_rhs, const uint8_t* pos, uint32_t lhs_var_mask,
                                 const uint8_t* fresh_vars, uint8_t num_fresh) {
    uint8_t var_map[MAX_VARS];
    uint8_t inv_map[MAX_VARS];
    for (uint32_t v = 0; v < MAX_VARS; ++v) {
        var_map[v] = 0xFFu;
        inv_map[v] = 0xFFu;
    }
    for (uint8_t i = 0; i < num_lhs; ++i) {
        const uint8_t j = pos[i];
        if (lhs[i].arity != lhs[j].arity || edge_tag_of(lhs[i]) != edge_tag_of(lhs[j]))
            return false;
        for (uint8_t k = 0; k < lhs[i].arity; ++k) {
            const uint8_t u = lhs[i].vars[k];
            const uint8_t v = lhs[j].vars[k];
            if (var_map[u] == 0xFFu) {
                if (inv_map[v] != 0xFFu) return false;  // not injective
                var_map[u] = v;
                inv_map[v] = u;
            } else if (var_map[u] != v) {
                return false;
            }
        }
    }
    return rhs_matches_under_perm(rhs, num_rhs, var_map, lhs_var_mask, fresh_vars, num_fresh);
}

}  // namespace detail

template <typename EdgeT>
inline void compute_directed_sym(const EdgeT* lhs, uint8_t num_lhs, const EdgeT* rhs,
                                 uint8_t num_rhs, DirectedSymInfo& out) {
    out = DirectedSymInfo{};
    if (num_lhs <= 1) return;

    uint32_t lhs_mask = 0;
    for (uint8_t i = 0; i < num_lhs; ++i)
        for (uint8_t k = 0; k < lhs[i].arity; ++k) lhs_mask |= (1u << lhs[i].vars[k]);

    uint32_t rhs_mask = 0;
    for (uint8_t i = 0; i < num_rhs; ++i)
        for (uint8_t k = 0; k < rhs[i].arity; ++k) rhs_mask |= (1u << rhs[i].vars[k]);

    uint8_t fresh_vars[MAX_VARS];
    uint8_t num_fresh = 0;
    const uint32_t fresh_mask = rhs_mask & ~lhs_mask;
    for (uint8_t v = 0; v < MAX_VARS; ++v)
        if ((fresh_mask >> v) & 1u) fresh_vars[num_fresh++] = v;

    // 1. Transposition automorphisms: union-find equivalence classes of pairwise swappable LHS edges.
    uint8_t parent[MAX_PATTERN_EDGES];
    for (uint8_t i = 0; i < num_lhs; ++i) parent[i] = i;
    auto find_root = [&](uint8_t x) {
        while (parent[x] != x) {
            parent[x] = parent[parent[x]];
            x = parent[x];
        }
        return x;
    };

    uint8_t perm[MAX_PATTERN_EDGES];
    for (uint8_t i = 0; i < num_lhs; ++i) perm[i] = i;

    for (uint8_t p = 0; p < num_lhs; ++p) {
        for (uint8_t q = static_cast<uint8_t>(p + 1); q < num_lhs; ++q) {
            if (find_root(p) == find_root(q)) continue;
            if (lhs[p].arity != lhs[q].arity) continue;
            perm[p] = q;
            perm[q] = p;
            if (detail::is_directed_rule_aut(lhs, num_lhs, rhs, num_rhs, perm, lhs_mask,
                                             fresh_vars, num_fresh)) {
                const uint8_t rp = find_root(p);
                const uint8_t rq = find_root(q);
                if (rp < rq) parent[rq] = rp;
                else parent[rp] = rq;
            }
            perm[p] = p;
            perm[q] = q;
        }
    }

    // Chain each equivalence class p_0 < p_1 < ... < p_{k-1} into lt_mask/gt_mask.
    for (uint8_t r = 0; r < num_lhs; ++r) {
        uint8_t prev = 0xFFu;
        for (uint8_t i = 0; i < num_lhs; ++i) {
            if (find_root(i) != r) continue;
            if (prev != 0xFFu) {
                out.lt_mask[prev] |= static_cast<uint16_t>(1u << i);
                out.gt_mask[i] |= static_cast<uint16_t>(1u << prev);
                out.has_lt = 1;
                out.enabled = 1;
            }
            prev = i;
        }
    }

    // 2. General non-transposition automorphisms (e.g. C_3 cycles, block swaps) for num_lhs <= 8.
    // Skip permutations that ONLY permute within transposition equivalence classes (already completely
    // broken by lt_mask!).
    if (num_lhs <= 8) {
        uint8_t cur_pos[MAX_PATTERN_EDGES];
        uint8_t used_mask = 0;
        uint8_t var_map[MAX_VARS];
        uint8_t inv_map[MAX_VARS];
        for (uint32_t v = 0; v < MAX_VARS; ++v) {
            var_map[v] = 0xFFu;
            inv_map[v] = 0xFFu;
        }
        auto dfs = [&](auto&& self, uint8_t i) -> void {
            if (out.num_aut >= DIRECTED_MAX_AUT) return;
            if (i == num_lhs) {
                // Skip if every position stayed in its own transposition class (lt_mask breaks all of those).
                bool crosses_class = false;
                for (uint8_t k = 0; k < num_lhs; ++k) {
                    if (find_root(cur_pos[k]) != find_root(k)) {
                        crosses_class = true;
                        break;
                    }
                }
                if (!crosses_class) return;
                if (detail::rhs_matches_under_perm(rhs, num_rhs, var_map, lhs_mask, fresh_vars,
                                                   num_fresh)) {
                    DirectedAut& a = out.aut[out.num_aut++];
                    for (uint8_t k = 0; k < num_lhs; ++k) a.pos[k] = cur_pos[k];
                    out.enabled = 1;
                }
                return;
            }
            for (uint8_t j = 0; j < num_lhs; ++j) {
                if ((used_mask >> j) & 1u) continue;
                if (lhs[i].arity != lhs[j].arity) continue;
                uint8_t added_u[MAX_ARITY];
                uint8_t added_v[MAX_ARITY];
                uint8_t n_added = 0;
                bool ok = true;
                for (uint8_t k = 0; k < lhs[i].arity; ++k) {
                    const uint8_t u = lhs[i].vars[k];
                    const uint8_t v = lhs[j].vars[k];
                    if (var_map[u] == 0xFFu) {
                        if (inv_map[v] != 0xFFu) {
                            ok = false;
                            break;
                        }
                        var_map[u] = v;
                        inv_map[v] = u;
                        added_u[n_added] = u;
                        added_v[n_added] = v;
                        ++n_added;
                    } else if (var_map[u] != v) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    cur_pos[i] = j;
                    used_mask |= static_cast<uint8_t>(1u << j);
                    self(self, static_cast<uint8_t>(i + 1));
                    used_mask &= static_cast<uint8_t>(~(1u << j));
                }
                for (uint8_t k = 0; k < n_added; ++k) {
                    var_map[added_u[k]] = 0xFFu;
                    inv_map[added_v[k]] = 0xFFu;
                }
            }
        };
        dfs(dfs, 0);
    }
}

// Early pairwise pruning check inside join_dfs when placing candidate edge `cid` at pattern
// position `p`, given already bound depths [0..depth) in (matched_edges, pattern_positions).
template <typename EdgeIdT>
HG_HD inline bool directed_sym_early_ok(const DirectedSymInfo& sym, uint8_t p, EdgeIdT cid,
                                        const EdgeIdT* matched, const uint8_t* pattern,
                                        uint8_t depth) {
    if (!sym.has_lt) return true;
    const uint16_t lt = sym.lt_mask[p];
    const uint16_t gt = sym.gt_mask[p];
    if ((lt | gt) == 0) return true;
    for (uint8_t i = 0; i < depth; ++i) {
        const uint8_t q = pattern[i];
        if ((lt >> q) & 1u) {
            if (!(cid < matched[i])) return false;
        } else if ((gt >> q) & 1u) {
            if (!(matched[i] < cid)) return false;
        }
    }
    return true;
}

// Complete orbit-least check at match completion on pattern-ordered `edges[0..num_lhs)`.
template <typename EdgeIdT>
HG_HD inline bool directed_sym_orbit_least(const DirectedSymInfo& sym, uint8_t num_lhs,
                                           const EdgeIdT* edges) {
    if (!sym.enabled) return true;
    if (sym.has_lt) {
        for (uint8_t p = 0; p < num_lhs; ++p) {
            uint16_t m = sym.lt_mask[p];
            for (uint8_t q = static_cast<uint8_t>(p + 1); m && q < num_lhs; ++q) {
                if ((m >> q) & 1u) {
                    if (!(edges[p] < edges[q])) return false;
                }
            }
        }
    }
    for (uint8_t a = 0; a < sym.num_aut; ++a) {
        const uint8_t* pos = sym.aut[a].pos;
        for (uint8_t i = 0; i < num_lhs; ++i) {
            const EdgeIdT lhs_e = edges[i];
            const EdgeIdT img_e = edges[pos[i]];
            if (lhs_e != img_e) {
                if (img_e < lhs_e) return false;
                break;
            }
        }
    }
    return true;
}

}  // namespace common
}  // namespace HG_NAMESPACE
