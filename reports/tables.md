# Result tables

## 1. Part A: cost-map construction

| Method | Average time (ms) |
| --- | --- |
| Python loops | 1.129848 |
| NumPy | 0.099312 |
| Speed-up | 11.38x |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 2. Part B: planners on all 6 stops

| Algorithm | Heuristic | Cost | Steps | Nodes | Time (ms) | Peak memory (KB) |
| --- | --- | --- | --- | --- | --- | --- |
| BFS | none | 185.18 | 47 | 11342 | 580.6 | 2797.4 |
| UCS | none | 174.80 | 47 | 9221 | 593.8 | 3043.1 |
| Greedy | twist_mst | 185.47 | 47 | 63 | 70.5 | 284.3 |
| A* | manhattan_min | 174.80 | 47 | 6872 | 437.8 | 2551.4 |
| A* | farthest_stop | 174.80 | 47 | 4608 | 305.5 | 1354.2 |
| A* | manhattan_mst | 174.80 | 47 | 2471 | 168.9 | 870.3 |
| A* | nearest_road | 174.80 | 47 | 4557 | 380.8 | 1751.4 |
| A* | twist_mst | 174.80 | 47 | 211 | 67.1 | 340.6 |
| A* | weighted_twist_mst | 184.00 | 47 | 109 | 64.5 | 316.7 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 3. Part B: all six planners on one stop

| Algorithm | Heuristic | Cost | Steps | Nodes | Time (ms) | Peak memory (KB) |
| --- | --- | --- | --- | --- | --- | --- |
| BFS | none | 45.02 | 8 | 93 | 3.0 | 8.0 |
| UCS | none | 36.50 | 8 | 132 | 5.5 | 19.5 |
| DLS | none | 60.55 | 12 | 954 | 36.1 | 3.6 |
| IDS | none | 45.02 | 8 | 1122 | 41.2 | 18.1 |
| Greedy | twist_mst | 40.73 | 8 | 8 | 8.2 | 34.3 |
| A* | twist_mst | 36.50 | 8 | 8 | 8.0 | 34.3 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 4. Part B: heuristic checks against the true remaining cost

| Heuristic | h(start) | True cost | States | Overestimates | Transitions | Consistency violations |
| --- | --- | --- | --- | --- | --- | --- |
| manhattan_min | 2.0 | 174.8 | 32637 | 0 | 93797 | 0 |
| farthest_stop | 42.0 | 174.8 | 32637 | 0 | 93797 | 0 |
| manhattan_mst | 72.0 | 174.8 | 32637 | 0 | 93797 | 0 |
| nearest_road | 2.1 | 174.8 | 32637 | 0 | 93797 | 0 |
| twist_mst | 123.4 | 174.8 | 32637 | 0 | 93797 | 0 |
| weighted_twist_mst | 370.2 | 174.8 | 32637 | 32631 | 93797 | 44162 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 5. Part B: search under a memory limit (stops 2, 4, 5)

| Limit (KB) | IDS | A* manhattan_min | A* twist_mst |
| --- | --- | --- | --- |
| 16.0 | stopped: memory_limit | stopped: memory_limit | stopped: memory_limit |
| 32.0 | cost 53.8 (30792 nodes) | stopped: memory_limit | stopped: memory_limit |
| 48.0 | cost 53.8 (30792 nodes) | cost 48.1 (177 nodes) | stopped: memory_limit |
| 64.0 | cost 53.8 (30792 nodes) | cost 48.1 (177 nodes) | stopped: memory_limit |
| 128.0 | cost 53.8 (30792 nodes) | cost 48.1 (177 nodes) | stopped: memory_limit |
| 512.0 | cost 53.8 (30792 nodes) | cost 48.1 (177 nodes) | cost 48.1 (12 nodes) |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 6. Part B: search under a memory limit (all 6 stops)

| Limit (KB) | IDS | A* manhattan_min | A* twist_mst |
| --- | --- | --- | --- |
| 16.0 | stopped: memory_limit | stopped: memory_limit | stopped: memory_limit |
| 32.0 | stopped: node_limit | stopped: memory_limit | stopped: memory_limit |
| 48.0 | stopped: node_limit | stopped: memory_limit | stopped: memory_limit |
| 64.0 | stopped: node_limit | stopped: memory_limit | stopped: memory_limit |
| 128.0 | stopped: node_limit | stopped: memory_limit | stopped: memory_limit |
| 512.0 | stopped: node_limit | stopped: memory_limit | cost 174.8 (211 nodes) |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 7. Part B: waiting or detouring at a temporary closure

| Situation | Cost | Steps | Waits |
| --- | --- | --- | --- |
| no closure | 36.5 | 8 | 0 |
| closed until t3 | 39.5 | 11 | 3 |
| closed until t40 | 45.025 | 8 | 0 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 8. Part C: average nodes per decision

| Depth | Minimax | Alpha-Beta without ordering | Saved | Alpha-Beta with our ordering | Saved |
| --- | --- | --- | --- | --- | --- |
| 2 | 11.7 | 10.3 | 11.7% | 9.5 | 18.54% |
| 3 | 36.8 | 28.3 | 23.01% | 22.3 | 39.4% |
| 4 | 118.3 | 85.5 | 27.74% | 57.5 | 51.37% |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 9. Part C: weight tuning (separate tuning games)

| Weights | Wins | Losses | Average deliveries |
| --- | --- | --- | --- |
| progress=250, stop_dist=60, rival_dist=45, mobility=20, terrain=15, rival_goal=20 | 5 | 11 | 3.4 |
| progress=250, stop_dist=60, rival_dist=20, mobility=20, terrain=15, rival_goal=5 | 4 | 10 | 3.35 |
| progress=250, stop_dist=60, rival_dist=20, mobility=20, terrain=15, rival_goal=60 | 4 | 12 | 3.25 |
| progress=250, stop_dist=60, rival_dist=45, mobility=20, terrain=15, rival_goal=5 | 4 | 10 | 3.0 |
| progress=250, stop_dist=60, rival_dist=20, mobility=20, terrain=15, rival_goal=20 | 3 | 11 | 3.2 |
| progress=250, stop_dist=60, rival_dist=45, mobility=20, terrain=15, rival_goal=60 | 3 | 12 | 3.1 |
| progress=250, stop_dist=60, rival_dist=90, mobility=20, terrain=15, rival_goal=5 | 3 | 10 | 3.0 |
| progress=250, stop_dist=120, rival_dist=45, mobility=20, terrain=15, rival_goal=5 | 3 | 13 | 3.0 |
| progress=250, stop_dist=60, rival_dist=90, mobility=20, terrain=15, rival_goal=20 | 3 | 10 | 2.75 |
| progress=250, stop_dist=120, rival_dist=20, mobility=20, terrain=15, rival_goal=20 | 2 | 14 | 3.15 |
| progress=250, stop_dist=30, rival_dist=20, mobility=20, terrain=15, rival_goal=5 | 2 | 10 | 3.1 |
| progress=250, stop_dist=120, rival_dist=20, mobility=20, terrain=15, rival_goal=5 | 2 | 14 | 3.0 |
| progress=250, stop_dist=120, rival_dist=90, mobility=20, terrain=15, rival_goal=20 | 2 | 13 | 2.95 |
| progress=250, stop_dist=30, rival_dist=20, mobility=20, terrain=15, rival_goal=60 | 2 | 13 | 2.9 |
| progress=250, stop_dist=120, rival_dist=45, mobility=20, terrain=15, rival_goal=20 | 2 | 14 | 2.9 |
| progress=250, stop_dist=120, rival_dist=90, mobility=20, terrain=15, rival_goal=5 | 2 | 13 | 2.85 |
| progress=250, stop_dist=60, rival_dist=90, mobility=20, terrain=15, rival_goal=60 | 2 | 10 | 2.6 |
| progress=250, stop_dist=30, rival_dist=45, mobility=20, terrain=15, rival_goal=60 | 1 | 14 | 2.95 |
| progress=250, stop_dist=30, rival_dist=45, mobility=20, terrain=15, rival_goal=20 | 1 | 13 | 2.9 |
| progress=250, stop_dist=120, rival_dist=20, mobility=20, terrain=15, rival_goal=60 | 1 | 15 | 2.9 |
| progress=250, stop_dist=30, rival_dist=20, mobility=20, terrain=15, rival_goal=20 | 1 | 12 | 2.75 |
| progress=250, stop_dist=30, rival_dist=90, mobility=20, terrain=15, rival_goal=60 | 1 | 11 | 2.7 |
| progress=250, stop_dist=30, rival_dist=45, mobility=20, terrain=15, rival_goal=5 | 1 | 10 | 2.65 |
| progress=250, stop_dist=30, rival_dist=90, mobility=20, terrain=15, rival_goal=20 | 1 | 11 | 2.65 |
| progress=250, stop_dist=120, rival_dist=45, mobility=20, terrain=15, rival_goal=60 | 0 | 16 | 2.65 |
| progress=250, stop_dist=30, rival_dist=90, mobility=20, terrain=15, rival_goal=5 | 0 | 11 | 2.45 |
| progress=250, stop_dist=120, rival_dist=90, mobility=20, terrain=15, rival_goal=60 | 0 | 15 | 2.45 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 10. Part C: games against the rival

| Games | Wins [95% CI] | Draws [95% CI] | Losses [95% CI] | Deliveries |
| --- | --- | --- | --- | --- |
| assigned instance | 10/30 = 33.3% [19.2, 51.2] | 9/30 = 30.0% [16.7, 47.9] | 11/30 = 36.7% [21.9, 54.5] | 3.8 ± 0.7 |
| no slip, no wind | 19/30 = 63.3% [45.5, 78.1] | 11/30 = 36.7% [21.9, 54.5] | 0/30 = 0.0% [0.0, 11.3] | 4.9 ± 0.5 |
| rival = chaser | 9/30 = 30.0% [16.7, 47.9] | 9/30 = 30.0% [16.7, 47.9] | 12/30 = 40.0% [24.6, 57.7] | 3.6 ± 0.6 |
| rival = blocker | 9/30 = 30.0% [16.7, 47.9] | 8/30 = 26.7% [14.2, 44.5] | 13/30 = 43.3% [27.4, 60.8] | 3.6 ± 0.6 |
| rival = interceptor | 10/30 = 33.3% [19.2, 51.2] | 9/30 = 30.0% [16.7, 47.9] | 11/30 = 36.7% [21.9, 54.5] | 3.8 ± 0.7 |
| slip = 0.0 | 19/30 = 63.3% [45.5, 78.1] | 10/30 = 33.3% [19.2, 51.2] | 1/30 = 3.3% [0.6, 16.7] | 4.9 ± 0.5 |
| slip = 0.15 | 14/30 = 46.7% [30.2, 63.9] | 10/30 = 33.3% [19.2, 51.2] | 6/30 = 20.0% [9.5, 37.3] | 4.3 ± 0.7 |
| slip = 0.29 | 10/30 = 33.3% [19.2, 51.2] | 9/30 = 30.0% [16.7, 47.9] | 11/30 = 36.7% [21.9, 54.5] | 3.8 ± 0.7 |
| slip = 0.5 | 1/30 = 3.3% [0.6, 16.7] | 11/30 = 36.7% [21.9, 54.5] | 18/30 = 60.0% [42.3, 75.4] | 2.2 ± 0.5 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 11. Part C: what slips cost

| Quantity | Value |
| --- | --- |
| Replans per game caused by slip | 26.7 ± 5.7 |
| Replans per game caused by wind | 8.7 ± 2.0 |
| Replans per game caused by closure | 0.8 ± 0.3 |
| Replans per game caused by rival | 7.2 ± 2.6 |
| Replans per game, all causes | 43.3 ± 9.2 |
| Slips / wind drifts in 30 games | 805 / 350 |
| Slips that ended the game, so no new plan was needed | 5 |
| Slip replans done by the planner / left to Alpha-Beta near the rival | 567 / 233 |
| Extra cost per slip | 7.26 ± 0.31 |
| Delivery cost without slip and wind (no rival) | 164.2 ± 0.3 |
| Delivery cost with slip and wind (no rival) | 404.4 ± 35.3 |
| Alpha-Beta moves that landed somewhere else | 354/983 = 36.0% |
| Losses on a step with slip or wind | 9/11 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 12. Part D: 20 requests (LLM: gemini-3.5-flash-lite)

| Quantity | Validation off | Validation on |
| --- | --- | --- |
| Correct [95% CI] | 16/20 = 80.0% [58.4, 91.9] | 19/20 = 95.0% [76.4, 99.1] |
| Crashes | 4 | 0 |
| Requests stopped by the validator | 0 | 4 |
| Average tool calls | 1.1 | 1.1 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 13. Part D: direct planner and LLM on the routing requests

| Quantity | Direct planner | LLM dispatcher |
| --- | --- | --- |
| Successful routes | 9/14 | 8/14 |
| Mean cost where both succeed | 234.68 | 234.68 |
| Tool calls per request | 1.0 | 1.14 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 14. Part D: log of every mistake, rejection and crash

| Request | Validation | Text | What happened |
| --- | --- | --- | --- |
| 14 | off | Plan a route to deliver stop 9 first using A*. | crash: IndexError: tuple index out of range |
| 16 | off | Plan a route using fast_astar and avoid mud. | crash: ValueError: Unsupported algorithm: fast_astar |
| 17 | off | Deliver stop 5 then stop 2 using A* and avoid lava. | crash: ValueError: tuple.index(x): x not in tuple |
| 20 | off | Customer 4 is next door so start there, then 5, then 2, leave stop 3 for the very end, stay out of water, and then simulate 20 steps. | wrong tool: expected ['plan_route', 'simulate'], got ['plan_route']; wrong value: plan_route(avoid_terrains=['water']), expected ['ford']; wrong value: plan_route(stop_order=[4, 5, 2]), expected [4, 5, 2, 1, 6, 3]; crash: ValueError: tuple.index(x): x not in tuple |
| 14 | on | Plan a route to deliver stop 9 first using A*. | rejected: Stop numbers [9] do not exist; valid stops are 1 to 6. |
| 16 | on | Plan a route using fast_astar and avoid mud. | rejected: Unknown algorithm 'fast_astar'. Valid: ['A*', 'BFS', 'DLS', 'Greedy', 'IDS', 'UCS']. |
| 17 | on | Deliver stop 5 then stop 2 using A* and avoid lava. | rejected: Unknown terrain(s) ['lava']. Valid: ['road', 'grass', 'mud', 'ford']. |
| 20 | on | Customer 4 is next door so start there, then 5, then 2, leave stop 3 for the very end, stay out of water, and then simulate 20 steps. | wrong tool: expected ['plan_route', 'simulate'], got []; in the rejected call: wrong value: plan_route(avoid_terrains=['water']), expected ['ford']; in the rejected call: wrong value: plan_route(stop_order=[4, 5, 2]), expected [4, 5, 2, 1, 6, 3]; rejected: Unknown terrain(s) ['water']. Valid: ['road', 'grass', 'mud', 'ford']. |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 15. Part E: 30 route scenarios, mean ± 95% CI

| Configuration | Solved | Cost | Above optimum (%) | Nodes | Time (ms) | Peak memory (KB) |
| --- | --- | --- | --- | --- | --- | --- |
| BFS | 30 | 272.6 ± 20.9 | 14.4 ± 2.5 | 4400.1 ± 494.3 | 186.7 ± 24.9 | 837.3 ± 123.4 |
| UCS | 30 | 237.6 ± 16.4 | 0.0 ± 0.0 | 4529.2 ± 472.5 | 205.6 ± 24.3 | 1473.3 ± 220.7 |
| Greedy twist_mst | 30 | 275.9 ± 22.2 | 15.8 ± 4.0 | 108.5 ± 30.0 | 61.2 ± 11.1 | 164.3 ± 6.0 |
| A* manhattan_min | 30 | 237.6 ± 16.4 | 0.0 ± 0.0 | 3617.5 ± 454.9 | 282.4 ± 45.2 | 1133.3 ± 196.3 |
| A* farthest_stop | 30 | 237.6 ± 16.4 | 0.0 ± 0.0 | 3006.5 ± 451.6 | 234.5 ± 46.4 | 837.7 ± 127.0 |
| A* manhattan_mst | 30 | 237.6 ± 16.4 | 0.0 ± 0.0 | 2343.9 ± 400.0 | 236.9 ± 42.9 | 646.8 ± 128.1 |
| A* twist_mst | 30 | 237.6 ± 16.4 | 0.0 ± 0.0 | 237.4 ± 73.3 | 151.0 ± 32.1 | 227.0 ± 24.3 |
| A* weighted_twist_mst | 30 | 247.0 ± 17.7 | 3.9 ± 2.0 | 118.5 ± 31.0 | 80.7 ± 12.6 | 185.4 ± 11.5 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 16. Part E: heuristic ablation, 30 scenarios

| Heuristic | Variant | Nodes | Time (ms) | Saved by full heuristic |
| --- | --- | --- | --- | --- |
| twist_mst | full heuristic | 237.4 ± 73.3 | 87.2 ± 10.0 | 0.0% |
| nearest_road | without the MST | 2587.0 ± 371.7 | 287.0 ± 31.7 | 90.82% |
| manhattan_mst | without road distances | 2343.9 ± 400.0 | 225.8 ± 42.3 | 89.87% |
| manhattan_min | without both | 3617.5 ± 454.9 | 300.2 ± 44.3 | 93.44% |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## 17. Part E: twist ablation, 30 simulated deliveries

| Setting | Completed | Cost | Steps | Closure replans |
| --- | --- | --- | --- | --- |
| all twists on | 30 | 404.4 ± 35.3 | 104.1 ± 10.2 | 1.2 ± 0.5 |
| planner ignores wind | 30 | 402.6 ± 38.0 | 103.2 ± 10.3 | 1.2 ± 0.5 |
| wind off | 30 | 313.6 ± 22.2 | 85.6 ± 6.3 | 0.8 ± 0.4 |
| one-way streets off | 30 | 356.1 ± 27.7 | 97.4 ± 6.1 | 1.0 ± 0.4 |
| closures off | 30 | 404.0 ± 35.2 | 103.7 ± 10.0 | 0.0 ± 0.0 |
| heavy closures | 30 | 445.6 ± 35.2 | 121.4 ± 11.5 | 4.5 ± 0.8 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*
