# Viva notes

MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)

`python run_all.py` regenerates [report_tables.md](report_tables.md) (Tables I to XIV of the report)
and [tables.md](tables.md) (longer tables with every column). The report is
`CS370_OEL_Report_IEEE_Updated.docx` (and `.pdf`).

## Where things are

| Question | File |
| --- | --- |
| What is a state, an action, a step cost? | `part_b/search_problem.py` |
| How does the heuristic work, and why is it admissible? | `part_b/heuristics.py` (proof in the docstring) |
| How are cycles avoided in DLS and IDS? | `part_b/dls.py`, the set `on_path` |
| What happens in one time step? | `part_c/episode.py`, `DeliveryEpisode.step()` |
| How does the evaluation function work? | `part_c/evaluation.py` |
| How is a slip or a wind push simulated? | `environment/slip_simulator.py` |
| How are the LLM's arguments checked? | `part_d/validator.py` |
| Where is the Thought / Action / Observation loop? | `part_d/dispatcher.py`, `_run_llm_loop` and `_act` |

## Likely questions

**Why is `twist_mst` admissible?** Every way to finish goes from the agent to some first stop and then
along a path through the other stops. The first part costs at least the distance to the nearest
stop. The second part is a spanning tree, so it costs at least the minimum spanning tree. One-way
streets make distances depend on direction; we use the cheaper direction, so each edge is still a
lower bound. Closures and constraints only remove options.

**Is it consistent?** Yes, for planned moves. We also checked every reachable state and transition: no
overestimate, no violation. It is not a bound on what a stochastic run really costs, because a lucky
wind push can cover two cells cheaply.

**Why can A* be fast here although each node costs more?** Each node needs table lookups, and the
tables cost one Dijkstra search per stop. But A* then expands about 200 nodes instead of 9,000.

**When is IDS better than A*?** Only for short routes under a very small memory limit. For all six
stops IDS repeats too much work and never finishes within its node budget.

**Why does Alpha-Beta need move ordering?** It can only cut a branch after it has found a good move.
With our ordering it saves about twice as much as without.

**What does the deterministic assumption get wrong?** Alpha-Beta believes every move succeeds. About
a third of its moves land somewhere else, and most losses happen on exactly such a step.

**What breaks if the slip probability becomes 0.5?** The plans stay correct, but they rarely survive a
few steps. Wins almost disappear and losses rise (see the game table).

**Why does "avoid mud" find no route?** With one-way streets, four of the stops can be reached only
across mud. Without that twist all six are reachable. A stop that itself lies on mud stays allowed.

**Does "avoid ford" also hold near the rival?** Yes. The planner and Alpha-Beta both refuse to choose
avoided terrain (`avoid_cells` in `part_c/episode.py`). A slip or a wind push can still land there,
because no plan controls luck. A stop on avoided terrain may still be served. The rule has a price:
the agent has fewer escape routes near the rival, so it is caught more often.

**Which request is good for the demo?** The interface always uses the same random seed, so each request
ends the same way every time. "Deliver stop 2 first" and an empty box deliver all six parcels. "Deliver
stop 3 first and avoid ford" serves stop 3 first, but the rival catches the agent later.

**What happens after a slip?** The old plan is dropped. Far from the rival the planner makes a new
route at once; near the rival Alpha-Beta searches afresh for the next move. No replan is needed when
the slip ends the game.

**Why did the LLM fail on request 14?** Stop 9 does not exist. Without validation the tool crashes. With
validation the call is rejected and the user is told, which counts as correct.

**Why did it fail on request 20?** It passed "water" instead of ford, and it left out "stop 3 at the very
end". The validator catches only the first mistake, because the order 4, 5, 2 is valid in itself.

**What does the LLM do, and what not?** It picks a tool and its arguments. It never computes a route.
The validator checks that values exist. It cannot know whether they are what the user meant.

**Which results are negative?** Closures at the default rate barely change the cost. Planning with the
wind surcharge is not measurably better than ignoring the wind. The agent wins only about a third
of its games.
