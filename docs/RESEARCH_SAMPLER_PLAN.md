# The engine for the GR research (plan, 2026-11-27)

Richard, 2026-11-27: "you should use the engine for the research; we spent over a year building it"; "all the crap that's been written towards ../emergent_spacetime that fits the hypergraph rewriting engine should probably be in the engine, especially if it supports the GR research". Work on this branch is pushed to the remotes `local` and `fork` only.

## What the research runs

emergent_spacetime experiments 033 to 039 (plans/continuum_derivation/STRUCTURAL_GR.md, DIRECT_COMPILE.md): rule sets on unlabeled hypergraphs (ternary hyperedges, unary and binary markers) applied one match at a time, each rule at a rate proportional to its number of matches times a weight; one history of 10^6 to 10^8 events on states of 10^4 to 10^6 hyperedges; readings of the state at given times.

## What the engine already does (read from the code)

- The single history: "UniformRandom" -> True with "MatchesPerStep" -> 1 applies one transition per step drawn uniformly from all matches of the state (mass action for rules of equal weight).
- Incremental matching in it: match forwarding (SPEC.md section 2), and the draw by selection on an order index (select_positions in hypergraph/src/parallel_evolution.cpp), without enumerating the match set.
- Rule weights: "RuleWeights" with "TransitionRate" (a probability per rule; it switches match forwarding off).
- An event stream for visualisation (visualisation/events/include/events/viz_event_sink.hpp; a ring buffer that drops events on overflow).
- Measured (emergent_spacetime 039, busy machine): 40 to 100 us per event at 34,000 to 115,000 ternary hyperedges, with the reply holding the events and the global edge list (the final state rebuilt from them). Exclusive timing queued.

## Items, each with its gate

1. Weighted draws with forwarding on. A match of rule r drawn with probability proportional to w_r in the single history, without switching forwarding off. Gate: event counts per rule against w_r times the match counts; cost per event equal to the unweighted run.
2. Time. In a single history every step is one event, whatever the number of matches. The research needs the time of an event in units where a rule's rate per match is fixed: the waiting time of a continuous-time draw, exponential with rate the sum over rules of w_r times the match count, or that sum per step. Gate: the events of one rule on a state with a fixed match count form a Poisson process in that time.
3. Readings of the live state at given times without returning the history: the state's edge list, or computed readings, written at chosen steps (a lossless form of the event stream). Gate: equal to the state rebuilt from the events.
4. Readings computed in the engine: pair-graph degree and clustering, common neighbours and 3-step walks per pair, hop distances from sample vertices, ball growth (the engine has "VolumeGrowth" and vertex curvature already). Gate: equal to the emergent_spacetime readings on the same states.
5. Initial-state builders the research uses, if Richard wants them in the engine: geometric graphs and 3-hypergraphs of a metric (torus, 3-sphere, diag(1, 1, G(x)), Brill-Lindquist density). Gate: equal counts to the research's builders.
6. GPU path for 1 to 3 once the CPU path passes.

## Order and status

First the exclusive timing of what exists (q job 7129), then 2 and 1, then 3, 4, 5, 6. State: nothing built.
