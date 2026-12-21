# Tables and figures of the IEEE report

## Table I. Parameters of Instance 0c94ebfd

| Parameter | Value |
| --- | --- |
| Instance ID | 0c94ebfd |
| Grid | 26×26 |
| Terrain costs | road = 2, grass = 4, mud = 6, ford = 9 |
| Obstacle density | 0.186 |
| Slip probability | 0.29 |
| Rival | Interceptor (depth 4) |
| Twists | wind_drift, one_way_streets, random_temporary_road_blocks |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table II. PEAS Description for Instance 0c94ebfd

| Element | Description |
| --- | --- |
| Performance | Maximize completed parcel deliveries (all 6 stops) while minimizing cumulative terrain travel cost, avoiding permanent obstacles, respecting one-way street directions, adapting to wind drift and temporary road closures, and evading interception by the rival agent. |
| Environment | 26x26 grid city with 4 terrain types (road=2, grass=4, mud=6, ford=9), 18.6% permanent obstacles, 1 depot at (11, 19), 6 delivery stops, slip probability 0.29, interceptor rival (search depth 4, moves every 2nd step), assigned twists (wind_drift, one_way_streets), and proposed twist (random_temporary_road_blocks). |
| Actuators | Cardinal movement actions (UP, DOWN, LEFT, RIGHT) and WAIT in place (cost 1.0) to let temporary road closures expire. A move may end elsewhere because of slips and wind drift, and one-way streets forbid some moves. |
| Sensors | Agent grid coordinates, the full terrain cost map, one-way street orientations, wind direction and drift probability, active temporary road-block coordinates and expiry times, delivered parcel set, and rival interceptor coordinates. |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table III. Environment Classification with Twists

| Property | Class | Justification |
| --- | --- | --- |
| Observable | Fully observable (at each decision step) | Neither assigned twist is fog_partial_observability; the agent observes the 26x26 grid, one-way street directions, active temporary road closures, and the rival's position at each step (though future random events are unknown). |
| Deterministic | Stochastic | Movement has slip probability 0.29, the wind_drift twist randomly pushes the agent in the prevailing wind direction, and random_temporary_road_blocks spawn closures probabilistically over time. |
| Episodic vs Sequential | Sequential | Every move changes the agent's position, delivered parcel set, time step (affecting temporary block expiry), and exposure to one-way street detours. |
| Static vs Dynamic | Dynamic | The interceptor rival moves while the agent drives, and temporary road blocks open and close as time advances, changing traversability during execution. |
| Discrete vs Continuous | Discrete | Positions, the five actions and time steps are discrete, and so are the twists: wind pushes by exactly one cell, streets have one of four directions, and closures last a whole number of steps. |
| Single vs Multi agent | Multi-agent (competitive) | An adversarial interceptor rival (search depth 4) actively predicts and interferes with the delivery agent's route. |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table IV. Where Each Twist Affects the System

| Twist | Where it enters the model | Agent response |
| --- | --- | --- |
| wind_drift | Planning cost (expected surcharge) and simulator | Route on cheaper expected cost; replan after a push |
| one_way_streets | Legal moves and the road distances inside the heuristic | Detours without dead ends |
| random_temporary_ road_blocks | Clock in the search state, WAIT action | Wait or detour, whichever is cheaper |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table V. Properties of the Implemented Planners

| Planner | Complete | Cost-optimal | Time | Space |
| --- | --- | --- | --- | --- |
| BFS | Yes | Unit costs only | O(b^d) | O(b^d) |
| UCS | Yes | Yes | O(b^(1+C*/ε)) | O(b^(1+C*/ε)) |
| DLS | If l ≥ d | No | O(b^l) | O(bl) |
| IDS | Yes | Unit costs only | O(b^d) | O(bd) |
| Greedy | With cycle check | No | O(b^m) | O(b^m) |
| A* | Yes | If h admissible | Exponential | Exponential |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table VI. All Six Stops in One Search

| Alg. | Heuristic | Cost | Nodes | Time (ms) | Mem. (KB) |
| --- | --- | --- | --- | --- | --- |
| BFS | – | 185.2 | 11,342 | 581 | 2,797 |
| UCS | – | 174.8 | 9,221 | 594 | 3,043 |
| Greedy | twist_mst | 185.5 | 63 | 71 | 284 |
| A* | manhattan_min | 174.8 | 6,872 | 438 | 2,551 |
| A* | farthest_stop | 174.8 | 4,608 | 306 | 1,354 |
| A* | nearest_road | 174.8 | 4,557 | 381 | 1,751 |
| A* | manhattan_mst | 174.8 | 2,471 | 169 | 870 |
| A* | twist_mst | 174.8 | 211 | 67 | 341 |
| A* | weighted_twist_mst | 184.0 | 109 | 64 | 317 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table VII. All Six Algorithms on One Stop

| Algorithm | Cost | Steps | Nodes | Mem. (KB) |
| --- | --- | --- | --- | --- |
| BFS | 45.0 | 8 | 93 | 8.0 |
| UCS | 36.5 | 8 | 132 | 19.5 |
| DLS | 60.5 | 12 | 954 | 3.6 |
| IDS | 45.0 | 8 | 1,122 | 18.1 |
| Greedy | 40.7 | 8 | 8 | 34.3 |
| A* | 36.5 | 8 | 8 | 34.3 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table VIII. Route Cost under a Memory Limit (Stops 2, 4, 5)

| Limit (KB) | IDS | A* manhattan_min | A* twist_mst |
| --- | --- | --- | --- |
| 16 | memory | memory | memory |
| 32 | 53.8 | memory | memory |
| 48 | 53.8 | 48.1 | memory |
| 64 | 53.8 | 48.1 | memory |
| 128 | 53.8 | 48.1 | memory |
| 512 | 53.8 | 48.1 | 48.1 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table IX. Average Nodes per Decision

| Depth | Minimax | α-β, no ordering | Saved | α-β, ours | Saved |
| --- | --- | --- | --- | --- | --- |
| 2 | 11.7 | 10.3 | 11.7% | 9.5 | 18.5% |
| 3 | 36.8 | 28.3 | 23.0% | 22.3 | 39.4% |
| 4 | 118.3 | 85.5 | 27.7% | 57.5 | 51.4% |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table X. Outcomes of 30 Games [95% Wilson Interval in %]

| Setting | Win | Draw | Loss |
| --- | --- | --- | --- |
| Our instance | 10 [19.2, 51.2] | 9 [16.7, 47.9] | 11 [21.9, 54.5] |
| No slip, no wind | 19 [45.5, 78.1] | 11 [21.9, 54.5] | 0 [0.0, 11.3] |
| Slip 0.0 | 19 [45.5, 78.1] | 10 [19.2, 51.2] | 1 [0.6, 16.7] |
| Slip 0.15 | 14 [30.2, 63.9] | 10 [19.2, 51.2] | 6 [9.5, 37.3] |
| Slip 0.5 | 1 [0.6, 16.7] | 11 [21.9, 54.5] | 18 [42.3, 75.4] |
| Chaser | 9 [16.7, 47.9] | 9 [16.7, 47.9] | 12 [24.6, 57.7] |
| Blocker | 9 [16.7, 47.9] | 8 [14.2, 44.5] | 13 [27.4, 60.8] |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table XI. Every Mistake, Rejection and Crash in 20 Requests

| No. | Request | Validation off | Validation on |
| --- | --- | --- | --- |
| 14 | Stop 9 does not exist | crash (IndexError) | rejected, user informed |
| 16 | Algorithm fast_astar does not exist | crash (ValueError) | rejected, user informed |
| 17 | Terrain lava does not exist | crash (ValueError) | rejected, user informed |
| 20 | “Stay out of water”, stop 3 last | crash (ValueError); wrong value: avoid_terrains = ['water'], expected ['ford']; wrong value: stop_order = [4, 5, 2], expected [4, 5, 2, 1, 6, 3] | rejected, user informed; wrong value: avoid_terrains = ['water'], expected ['ford']; wrong value: stop_order = [4, 5, 2], expected [4, 5, 2, 1, 6, 3] |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table XII. 30 Scenarios (Mean ± 95% CI)

| Configuration | Cost | Nodes | Time (ms) |
| --- | --- | --- | --- |
| BFS | 272.6 ± 20.9 | 4,400 ± 494 | 186.7 ± 24.9 |
| UCS | 237.6 ± 16.4 | 4,529 ± 473 | 205.6 ± 24.3 |
| Greedy twist_mst | 275.9 ± 22.2 | 109 ± 30 | 61.2 ± 11.1 |
| A* manhattan_min | 237.6 ± 16.4 | 3,618 ± 455 | 282.4 ± 45.2 |
| A* farthest_stop | 237.6 ± 16.4 | 3,006 ± 452 | 234.5 ± 46.4 |
| A* manhattan_mst | 237.6 ± 16.4 | 2,344 ± 400 | 236.9 ± 42.9 |
| A* twist_mst | 237.6 ± 16.4 | 237 ± 73 | 151.0 ± 32.1 |
| A* weighted_twist_mst | 247.0 ± 17.7 | 118 ± 31 | 80.7 ± 12.6 |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table XIII. Stakeholders, Harms, and Safeguards

| Stakeholder | Possible harm | Main safeguard |
| --- | --- | --- |
| Customers | Delayed critical parcels | Reactive replanning |
| Pedestrians and motorists | One-way violations; entering closed roads | Hard transition-model enforcement |
| Fleet operators | Excess wear; liability | Validation; operator transparency |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Table XIV. Summary of Key Results

| Part | Main result |
| --- | --- |
| A | NumPy cost map 11.38× faster than Python loops |
| B | twist_mst: optimal cost 174.8 with 211 nodes; UCS needs 9,221 |
| C | Alpha-Beta saves 51.4% at depth 4; 10 wins, 9 draws, 11 losses |
| D | 19/20 correct with validation, 16/20 without; crashes 4 → 0 |
| E | 30 scenarios: 94.8% fewer nodes than UCS at the same cost |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*

## Figures

| Number | Content | File |
| --- | --- | --- |
| Fig. 1 | The instance | [phase1_grid_0c94ebfd.png](phase1_grid_0c94ebfd.png) |
| Fig. 2 | Cost-map construction | [part_a_benchmark.png](part_a_benchmark.png) |
| Fig. 3 | A* with different heuristics | [part_b_heuristics.png](part_b_heuristics.png) |
| Fig. 4 | Nodes per decision | [part_c_pruning.png](part_c_pruning.png) |
| Fig. 5 | Game outcomes | [part_c_games.png](part_c_games.png) |
| Fig. 6 | 30 route scenarios | [part_e_30_scenarios.png](part_e_30_scenarios.png) |
| Fig. 7 | Ablations | [part_e_ablation.png](part_e_ablation.png) |
| Fig. 8 | Map of the interface | [part_e_ui_snapshot.png](part_e_ui_snapshot.png) |

*MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)*
