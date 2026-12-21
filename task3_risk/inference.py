"""Task 3: exact inference (pgmpy variable elimination) and our own rejection sampling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from task3_risk.network import NODES, PARENTS, STATES, prob_table


@dataclass(frozen=True)
class Query:
    name: str
    target: str            # node asked about
    value: str             # its state whose probability we want
    evidence: dict         # observed node -> state
    meaning: str


QUERIES = [
    Query("Q1", "Delay", "yes", {"Weather": "rain", "RushHour": "yes"},
          "Probability of a delay on a rainy rush-hour leg."),
    Query("Q2", "Delay", "yes", {"Congestion": "high", "SensorOutage": "yes"},
          "Delay when the road is congested and the van's sensors are down (weather, rush hour and roadworks unknown)."),
    Query("Q3a", "Roadworks", "yes", {"Congestion": "high"},
          "Explaining away, step 1: congestion is high, so roadworks become more likely."),
    Query("Q3b", "Roadworks", "yes", {"Congestion": "high", "RushHour": "yes"},
          "Explaining away, step 2: it is also rush hour, which already explains the congestion, so roadworks become less likely again."),
    Query("Q4", "Roadworks", "yes", {"Delay": "yes"},
          "Diagnosis: a leg was late; how likely were roadworks on it?"),
    Query("Q5", "Delay", "yes", {"Roadworks": "yes", "RushHour": "no", "Weather": "clear"},
          "Risk-aware routing input: roadworks announced on a clear, quiet leg."),
]


def exact(model, q: Query) -> float:
    from pgmpy.inference import VariableElimination

    res = VariableElimination(model).query([q.target], evidence=q.evidence, show_progress=False)
    return float(res.get_value(**{q.target: q.value}))


# ---------------------------------------------------------------------------
# Rejection sampling, written by us (vectorised with numpy for speed, no inference library)
# ---------------------------------------------------------------------------
def forward_samples(cpts: dict, n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    """Draw n complete samples, nodes in topological order (parents before children)."""
    out: dict[str, np.ndarray] = {}
    for node in NODES:  # NODES is already topological: four roots, then Congestion, then Delay
        table = prob_table(cpts, node)
        parents = PARENTS[node]
        p_one = table[tuple(out[p] for p in parents)] if parents else np.full(n, float(table.reshape(-1)[0]))
        out[node] = (rng.random(n) < p_one).astype(np.int8)
    return out


def rejection_sample(cpts: dict, q: Query, n: int, rng: np.random.Generator) -> tuple[float | None, int]:
    """Estimate P(target = value | evidence) from n samples; returns (estimate, accepted samples)."""
    s = forward_samples(cpts, n, rng)
    keep = np.ones(n, dtype=bool)
    for node, state in q.evidence.items():
        keep &= s[node] == STATES[node].index(state)
    accepted = int(keep.sum())
    if accepted == 0:
        return None, 0
    hits = int((s[q.target][keep] == STATES[q.target].index(q.value)).sum())
    return hits / accepted, accepted


def delay_given(model, evidence: dict) -> float:
    """P(Delay = yes | evidence), used by the risk-aware planner."""
    return exact(model, Query("risk", "Delay", "yes", evidence, ""))
