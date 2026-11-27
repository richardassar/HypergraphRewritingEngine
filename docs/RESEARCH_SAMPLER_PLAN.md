# Research sampler: long single histories for the GR research (plan, 2026-11-27)

Richard, 2026-11-27: "you should use the engine for the research; we spent over a year building it"; "all the crap that's been written towards ../emergent_spacetime that fits the hypergraph rewriting engine should probably be in the engine, especially if it supports the GR research". Work on this branch is pushed to the remotes `local` and `fork` only.

## What the research runs

emergent_spacetime experiments 033 to 039 (plans/continuum_derivation/STRUCTURAL_GR.md, DIRECT_COMPILE.md): rule sets on unlabeled hypergraphs (ternary hyperedges, unary and binary markers) applied one match at a time, each rule at a rate proportional to its number of matches times a weight; one history of 10^6 to 10^8 events on states of 10^4 to 10^6 hyperedges; readings of the state at given times (pair-graph counts, hop distances, the hyperedge list). The engine's single-history mode ("UniformRandom" -> True, "MatchesPerStep" -> 1) is this process for rules of equal weight.

## Measured gap (emergent_spacetime experiment 039)

- Cost per event grows with the state: 1.37, 2.0, 3.0 ms per event at 11,000, 22,000, 34,000 ternary hyperedges (one rule, 1 thread): every step matches the whole state again. A sweep costs m^2.
- Every intermediate state is stored and returned.
- The research's stand-in (emergent_spacetime experiments/036_rules_on_geometry/code/native/flip3_core.cpp) samples a proposal and tests it locally: about 1 s per sweep at 34,000 hyperedges.

## Items, each with its gate

1. Incremental matching in a single history. Keep the match set of the one live state and update it from the delta of each event (the engine's delta matching on the produced edges, and removal of the matches that read a consumed edge), so an event costs the size of the rewritten neighbourhood. Gate: the same history (fixed seed) as the full rematch on the existing single-history tests and on the 039 rules, event for event; cost per event flat in the state size (11k to 1M hyperedges).
2. A uniform draw from the live match set without enumerating it: per rule, a count and an index of its matches, so a draw is O(log matches). Gate: chi-square of drawn matches against uniform on a small state; the existing `MatchesPerStep` contract (SPEC §5) for equal weights.
3. Rule weights in the single history: a match of rule r is drawn with probability proportional to w_r (the existing `RuleWeights` option, which today thins multiway transitions). Gate: event counts per rule against w_r times match counts.
4. A clock: the time of an event is the number of proposals, or the continuous time of a Gillespie draw (exponential waiting time with rate the sum of w_r times match counts). Reported per event. Gate: the Poisson process of a single rule's events on a state with a fixed match count.
5. Streaming output: no stored history; the state (and the requested readings) written at given clock times. Gate: memory flat in the number of events.
6. Readings computed in the engine on the live state: pair-graph degree and clustering, common neighbours and 3-step walks per pair, hop distances from sample vertices, ball growth (the engine has `VolumeGrowth` and vertex curvature already). Gate: equal to the emergent_spacetime readings (census.py, flip3.py) on the same states.
7. Initial-state builders used by the research: random geometric graphs and 3-hypergraphs of a metric (torus, 3-sphere, diag(1, 1, G(x)), Brill-Lindquist density), as named initial conditions. Gate: counts and the 034 curvature readings equal to the research's builders.
8. GPU: the device path for items 1 to 5 once the CPU path passes its gates (DEVICE_DESIGN.md; the device has no barriers).

## Order and status

1, 2, 5 first (they remove the m^2 cost and the memory), then 3, 4, 6, 7, then 8. State: plan written; nothing built.
