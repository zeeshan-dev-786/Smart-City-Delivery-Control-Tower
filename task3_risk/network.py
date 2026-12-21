"""Task 3: the Bayesian network. Structure by hand, tables by counting simulator records.

    Weather ----> Congestion <---- RushHour
       |              ^
       |              |
       |          Roadworks
       v
     Delay <---- Congestion        Delay <---- SensorOutage

Every table is a count: P(child = x | parents = u) = (N(x, u) + 1) / (N(u) + |child|), i.e. a
relative frequency with Laplace smoothing (+1), so a parent combination that never occurred in
the runs still gets a valid distribution.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np

NODES = ("Weather", "RushHour", "Roadworks", "SensorOutage", "Congestion", "Delay")
STATES = {
    "Weather": ("clear", "rain"),
    "RushHour": ("no", "yes"),
    "Roadworks": ("no", "yes"),
    "SensorOutage": ("no", "yes"),
    "Congestion": ("low", "high"),
    "Delay": ("no", "yes"),
}
PARENTS = {
    "Weather": (),
    "RushHour": (),
    "Roadworks": (),
    "SensorOutage": (),
    "Congestion": ("Weather", "RushHour", "Roadworks"),
    "Delay": ("Weather", "Congestion", "SensorOutage"),
}
EDGES = [(p, c) for c, ps in PARENTS.items() for p in ps]
RECORD_KEY = {"Weather": "rain", "RushHour": "rush", "Roadworks": "roadworks",
              "SensorOutage": "sensor_outage", "Congestion": "congestion", "Delay": "delay"}


def count_cpts(records: list[dict], alpha: float = 1.0) -> dict[str, dict[str, Any]]:
    """Estimate every table by counting. Rows are parent combinations; values P(child = state)."""
    data = {n: np.array([r[RECORD_KEY[n]] for r in records], dtype=int) for n in NODES}
    cpts = {}
    for node in NODES:
        parents = PARENTS[node]
        rows = []
        for combo in itertools.product((0, 1), repeat=len(parents)):
            mask = np.ones(len(records), dtype=bool)
            for p, v in zip(parents, combo):
                mask &= data[p] == v
            n_u = int(mask.sum())
            counts = [int(((data[node] == x) & mask).sum()) for x in (0, 1)]
            probs = [(c + alpha) / (n_u + 2 * alpha) for c in counts]
            rows.append({"parents": dict(zip(parents, (STATES[p][v] for p, v in zip(parents, combo)))),
                         "count": n_u, "counts": counts, "p": [round(x, 6) for x in probs]})
        cpts[node] = {"parents": list(parents), "states": list(STATES[node]), "rows": rows}
    return cpts


def build_pgmpy(cpts: dict[str, dict[str, Any]]):
    """pgmpy model from our counted tables (pgmpy is used only to hold the network and for exact inference)."""
    from pgmpy.factors.discrete import TabularCPD
    from pgmpy.models import DiscreteBayesianNetwork

    model = DiscreteBayesianNetwork(EDGES)
    for node in NODES:
        info = cpts[node]
        parents = info["parents"]
        # pgmpy wants one column per parent combination, ordered like itertools.product.
        values = [[row["p"][x] for row in info["rows"]] for x in (0, 1)]
        model.add_cpds(TabularCPD(
            node, 2, values,
            evidence=parents or None,
            evidence_card=[2] * len(parents) or None,
            state_names={node: list(STATES[node]), **{p: list(STATES[p]) for p in parents}},
        ))
    assert model.check_model()
    return model


def prob_table(cpts: dict, node: str) -> np.ndarray:
    """P(node = 1 | parents) as an array indexed by the parents' 0/1 values."""
    rows = cpts[node]["rows"]
    return np.array([r["p"][1] for r in rows]).reshape([2] * len(cpts[node]["parents"]) or [1])
