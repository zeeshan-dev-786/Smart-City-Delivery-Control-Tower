# CS-370 Semester Project: Smart City Delivery Control Tower

**Group:** MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)
**Instance:** `0c94ebfd` (made by `python oel_instance.py --project 486689 486683 486680`; a test checks that it still matches `config/project_instance.json`).

The OEL code (Parts A to E, described in `README_OEL.md`) is the core. The project adds four tasks on top of it and changes no OEL algorithm.

## Run it

```powershell
python -m pip install -r requirements.txt
python run_all.py                  # every project table and figure (about 7 minutes)
python run_all.py --quick          # small samples, about 1 minute
python run_all.py --task 2         # one task only
python -m pytest -q                # all tests (OEL + project)
streamlit run dashboard/app.py     # the control tower dashboard
python run_all.py --oel            # the OEL experiments, as before
```

Results go to `experiments/results/project/` (JSON, CSV and one JSONL log per simulated day). Figures go to `reports/project/`. Every output carries the group stamp.

### Viva: change one value and rerun

```powershell
python run_all.py --override fleet_size=3
python run_all.py --task 3 --override risk_lambda=1.0
python run_all.py --task 1 --override adversary=chaser --override adversary_search_depth=3
python run_all.py --task 2 --override parcels_per_day=60 --override charging_bays=1
```

The dashboard sidebar does the same live: fleet size, λ, slip, parcels per day, bays, rival type and depth. Values that make the instance impossible (for example `fleet_size=0`) are refused with a message. The instance file itself is never edited.

### The LLM dispatcher (Gemini)

Copy `.env.example` to `.env` and put your key in it. Then run this once to record Gemini's real replies:

```powershell
python run_all.py --task 4 --live
```

After that, `python run_all.py` replays the stored replies (`experiments/results/project/task4_llm_replies.json`), so the results reproduce without a key. Until replies are recorded, the dispatcher uses a rule-based parser and every result says `backend: offline parser`. **Never submit `.env`.**

## Where each requirement is

| Requirement | Code | Result |
|---|---|---|
| `plan(start, goals)` and `cost(a, b)` on the OEL code | `project/api.py` | used by every task |
| **Task 1**: 7×7 window game, Minimax then Alpha-Beta | `task1_rival/window.py`, `games.py` (OEL `part_c` search) | `task1_rival.json` |
| Our evaluation function (6 features), tuned with a grid search | `part_c/evaluation.py`, `tune()` in `task1_rival/games.py` | `tuning` |
| Slips (0.29) and replanning after every slip | OEL engine, counted per cause | `replans_by_cause` |
| Nodes per depth, 30+ games with 95% CIs, replanning | `run_task1` | `depth_comparison`, `games` |
| **Task 2**: CSP model and rules (a)–(f) | `task2_csp/model.py` (`RULES`, `verify`) | `task2_csp.json` → `rules` |
| Backtracking with MRV and forward checking | `task2_csp/backtracking.py` | `daily` |
| Min-conflicts on the 100-parcel stress test | `task2_csp/min_conflicts.py` | `stress`, `scaling` |
| **Task 3**: network with 6 nodes, tables counted from 3,000 runs | `task3_risk/simulator.py`, `network.py` | `task3_risk.json`, `task3_simulator_records.csv` |
| 3+ exact queries in pgmpy, including explaining away | `task3_risk/inference.py` | `queries`, `explaining_away` |
| Our rejection sampling at 1,000 and 100,000 samples | `rejection_sample()` | `queries[*].sampling` |
| Risk-aware costs `c × (1 + λ·P(delay))` and a route that changes | `task3_risk/risk.py`, `project/api.py` | `route_change_example` |
| **Task 4**: daily loop (CSP → risk-aware routes → slips + rival → reschedule on disruptions) | `task4_tower/day.py` | `task4_day_logs/` |
| LLM dispatcher with 4 tools, argument validation, 10 requests, failure log | `task4_tower/tools.py`, `validator.py`, `dispatcher.py`, `llm_experiments.py` | `task4_dispatcher.json` |
| C0 / C1 / C2 over 15 days: on-time rate, route cost, interceptions | `task4_tower/comparison.py` | `task4_comparison.json` |
| Dashboard: map, routes, schedule, risk, rival, dispatcher | `dashboard/app.py` | |
| No library versions of the core algorithms | search, Minimax, Alpha-Beta, backtracking, FC, MRV, min-conflicts, Dijkstra and rejection sampling are ours; pgmpy only holds the network and does exact inference | |

## Our design choices (justified in the report)

- **Time model.** 1 unit of OEL planning cost = 1 unit of time. A slot lasts 400 units, because the farthest customer's round trip takes about 360. Slips make drives longer, so `drive_time = slip_factor × cost(a, b)`. The slip factor is measured with the OEL simulator: 1.91, or 2.57 on rainy days.
- **Rule (f), wind twist.** A trip also needs the measured wind reserve: `trip × (1 + 0.05) ≤ slot`, or `× 1.09` on rainy days.
- **Disruptions** (meanings from `oel_instance.py`):
  - road closure = road segment 0 (the busiest road cells of the north corridor) closed;
  - depot outage = 2 slots without loading;
  - rival swarm = the rival makes 4 moves per turn during that slot.
- **Rival in the day loop.** The rival moves at half a van's speed, as in the OEL. After a catch it leaves until the next slot.
- **C0** = the OEL planner only. Parcels go out in arrival order, each load is routed by the OEL A*, and time windows are ignored.
- **C2's schedule** times the risk-aware routes by their real cost: risk changes the road, not the clock.
