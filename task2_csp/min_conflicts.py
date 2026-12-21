"""Task 2: min-conflicts local search, written from scratch.

1. Give every parcel a value from its domain (rules a and b always hold): a complete but messy
   schedule.
2. Repeat: pick a random parcel that breaks a rule; move it to the value that breaks the fewest
   rules (ties at random). With a small probability move it to a random value instead (noise),
   so the search can leave a local minimum.
3. Stop when nothing is broken, or restart from a new random schedule after max_steps.
"""

from __future__ import annotations

import time

import numpy as np

from task2_csp.backtracking import SolveResult
from task2_csp.model import CSPInstance, Schedule, Value, is_valid


def _conflicts_of(sched: Schedule, pid: int, val: Value) -> int:
    """Rules broken if X_pid = val, counting the parcel's own trip and slot (it is unassigned now)."""
    return len(sched.violations(pid, val))


def _total_conflicts(sched: Schedule, inst: CSPInstance) -> tuple[int, list[int]]:
    """Number of broken rules in the whole schedule and the parcels involved in them."""
    bad: set[int] = set()
    total = 0
    cap = inst.settings.vehicle_capacity
    for val, pids in sched.trips.items():
        cells = sched.cells(val)
        if len(pids) > cap:
            total += len(pids) - cap
            bad.update(pids)
        if not inst.tm.fits_f(cells):
            total += 1
            bad.update(pids)
    for slot, vans in sched.vans_in_slot.items():
        extra = len(vans) - inst.bays_in(slot)
        if extra > 0:
            total += extra
            bad.update(p for (v, s), ps in sched.trips.items() if s == slot for p in ps)
    return total, sorted(bad)


def solve_min_conflicts(
    inst: CSPInstance,
    seed: int,
    max_steps: int = 4000,
    restarts: int = 5,
    noise: float = 0.05,
    time_limit_s: float = 20.0,
) -> SolveResult:
    res = SolveResult(method="Min-conflicts", status="timeout")
    rng = np.random.default_rng(seed)
    start, deadline = time.perf_counter(), time.perf_counter() + time_limit_s
    best: tuple[int, dict[int, Value]] | None = None
    res_trace: list[int] = []
    if any(not d for d in inst.domains.values()):
        res.status = "unsolvable"
        return res
    for _restart in range(restarts + 1):
        sched = Schedule(inst)
        for p in inst.parcels:  # greedy random start: least-conflict value, random tie-break
            vals = list(inst.domains[p.pid])
            rng.shuffle(vals)
            val = min(vals, key=lambda w: _conflicts_of(sched, p.pid, w))
            sched.assign(p.pid, val)
            res.assignments_tried += 1
        for _step in range(max_steps):
            total, bad = _total_conflicts(sched, inst)
            res_trace.append(total)
            if best is None or total < best[0]:
                best = (total, dict(sched.value))
            if total == 0 or time.perf_counter() > deadline:
                break
            pid = int(rng.choice(bad))
            sched.unassign(pid)
            vals = list(inst.domains[pid])
            if rng.random() < noise:
                val = vals[int(rng.integers(len(vals)))]
            else:
                scores = [_conflicts_of(sched, pid, w) for w in vals]
                res.checks += len(vals)
                low = min(scores)
                choices = [w for w, sc in zip(vals, scores) if sc == low]
                val = choices[int(rng.integers(len(choices)))]
            sched.assign(pid, val)
            res.assignments_tried += 1
        if best[0] == 0 or time.perf_counter() > deadline:
            break
        res.backtracks += 1  # here: number of restarts used
    res.assignment = best[1] if best else {}
    res.status = "solved" if best and best[0] == 0 else "timeout"
    res.runtime_ms = round((time.perf_counter() - start) * 1000, 3)
    res.verified = res.status == "solved" and is_valid(inst, res.assignment)
    res.trace = res_trace  # type: ignore[attr-defined]
    res.best_conflicts = best[0] if best else None  # type: ignore[attr-defined]
    return res
