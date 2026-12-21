# CS-370 Artificial Intelligence: Open Ended Lab (OEL)

**Autonomous Delivery Agent under Uncertainty and Competition**

MUHAMMAD TALHA (486689) | Husnain Ishtiaq (486683) | MUHAMMAD Zeeshan Muzaffar (486680)

## Run it

```bash
pip install -r requirements.txt

python run_all.py                      # every table and figure of Parts A to E (13 to 25 minutes)
python run_all.py --live-llm           # the same, but asks the live LLM again (needs an API key)
python run_all.py --part C             # only one part (A, B, C, D or E)
python -m streamlit run part_e/app.py  # the user interface
python -m pytest                       # the tests (about 3 minutes; they never touch saved results)
python reports/generate_report_docx.py # all tables and figures in one Word file
```

Close other programs and plug the laptop in before `run_all.py`, because it measures runtimes.

`run_all.py` writes:

- numbers to `experiments/results/*.json` and all 8 report figures to `reports/*.png`;
- Tables I to XIV of the IEEE report to `reports/report_tables.md`;
- the longer result tables, with every column, to `reports/tables.md`.

Every figure and table carries our names and CMS IDs. Costs, node counts, games and replayed LLM
results are the same in every run; runtimes and the speed-up depend on the computer.

### API key (only for the live LLM)

Create a file `.env` in this folder. It is listed in `.gitignore`; never share or commit it.

```
GEMINI_API_KEY=...
```

Without a key, `run_all.py` replays the real LLM replies stored in
`experiments/results/part_d_llm_replies.json`, and the UI uses a simple rule-based parser. The UI and
the results always say which of the two answered.

## Our instance (`0c94ebfd`)

Generated with the instructor's script: `python oel_instance.py 486689 486683 486680`. The saved copy is
`config/instance.json`; a test checks that the two are identical.

| Property | Value |
| --- | --- |
| Grid | 26 x 26, obstacle density 0.186 |
| Terrain cost | road 2, grass 4, mud 6, ford 9 |
| Depot | (11, 19) |
| Stops 1 to 6 | (2, 7), (18, 24), (3, 8), (11, 20), (15, 23), (2, 18) |
| Rival | interceptor, search depth 4 |
| Slip probability | 0.29 |
| Assigned twists | `wind_drift`, `one_way_streets` |
| Our third twist | `random_temporary_road_blocks` |

### Third twist: `random_temporary_road_blocks`

- Each step, with probability 0.25, one random road cell closes. At most 3 are closed at once.
- A closure lasts 5 steps. The depot, the stops and the agent's cell never close.
- The agent sees active closures and when they reopen. It may wait (cost 1) or take a detour.

### Modelling choices of our own

The instance file does not fix these values, so we chose them (`config/settings.py`):

- The wind blows east and pushes the agent one extra cell with probability 0.15.
- The rival moves on every second step, in the simulator and in the game search.
- Alpha-Beta takes over from A* when the rival is within 5 cells.
- A game ends in a draw after 150 steps.
- Terrain that a user wants to avoid is forbidden for the planner and for Alpha-Beta. A slip or a
  wind push can still land on it, and a stop on that terrain may still be served.

## Structure

| Folder | Content |
| --- | --- |
| `config/` | instance, settings, group stamp, tuned weights |
| `environment/` | world, cost map, legal moves, slip and wind simulator, closures, rival types |
| `part_a/` | NumPy benchmark, PEAS, environment classification |
| `part_b/` | one search problem, six planners from scratch, heuristics, comparisons |
| `part_c/` | game state, Minimax, Alpha-Beta, evaluation function, games; `episode.py` drives every run |
| `part_d/` | LLM dispatcher, three tools, validator, 20-request experiment |
| `part_e/` | Streamlit app, controller, map drawing |
| `experiments/` | 30-scenario study, ablations, statistics, tables, results |
| `tests/` | automatic tests |
| `reports/` | figures, tables, report |

## Viva: changing something live

| Change | In the UI (sidebar) | In code |
| --- | --- | --- |
| Slip probability | "Live viva: probabilities and rival depth" | `world.slip_probability = 0.5` |
| Stop location | "Live viva: stops, twists and rival type" | `world.set_stop(0, (5, 5))` |
| Twist on or off | same section | `world.set_twist("wind_drift", False)` |
| Rival type | same section | `world.set_rival_type("chaser")` |

Probability and depth sliders act immediately. Changes to stops, twists or rival type need the
button "Apply and restart".
