"""Task 2: backtracking search, written from scratch, in three strengths.

plain      : parcels in a fixed order (by id), each value checked against the assignment so far.
+FC        : forward checking. After X_p = (v, s), remove from every other parcel's domain the
             values that are now impossible (trip full, too long, no bay left). An empty domain
             means a dead end, found before we ever try that parcel.
+MRV+FC    : as +FC, and always pick the parcel with the Minimum Remaining Values next
             (ties: fewest slots in its window, then id). The hardest parcel goes first.

All three use the same value order: join a trip that is already open first (it costs no extra
bay), then earlier slots, then lower van number.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time

from task2_csp.model import CSPInstance, Schedule, Value, is_valid


@dataclass
class SolveResult:
    method: str
    status: str                       # solved | unsolvable | timeout
    assignment: dict[int, Value] = field(default_factory=dict)
    assignments_tried: int = 0        # values given to a variable (counted as in the lab)
    checks: int = 0                   # consistency checks
    backtracks: int = 0
    runtime_ms: float = 0.0
    verified: bool = False


class _Timeout(Exception):
    pass


def _value_order(sched: Schedule, values: list[Value]) -> list[Value]:
    return sorted(values, key=lambda val: (val not in sched.trips, val[1], val[0]))


def solve_backtracking(
    inst: CSPInstance,
    use_fc: bool = True,
    use_mrv: bool = True,
    time_limit_s: float = 10.0,
) -> SolveResult:
    method = "BT" + ("+MRV" if use_mrv else "") + ("+FC" if use_fc else "")
    res = SolveResult(method=method, status="unsolvable")
    sched = Schedule(inst)
    start, deadline = time.perf_counter(), time.perf_counter() + time_limit_s
    domains = {pid: list(vals) for pid, vals in inst.domains.items()}
    unassigned = [p.pid for p in inst.parcels]
    width = {p.pid: p.window[1] - p.window[0] for p in inst.parcels}

    if any(not d for d in domains.values()):
        res.runtime_ms = (time.perf_counter() - start) * 1000
        return res

    def pick() -> int:
        if use_mrv:
            return min(unassigned, key=lambda q: (len(domains[q]), width[q], q))
        return unassigned[0]

    def forward_check(pid: int, val: Value) -> dict[int, list[Value]] | None:
        """Prune the other domains after X_pid = val; return what was removed, or None if a domain empties."""
        removed: dict[int, list[Value]] = {}
        slot = val[1]
        for q in unassigned:
            keep, gone = [], []
            for w in domains[q]:
                # only values that share this trip or this slot can be affected by the new assignment
                if w[1] == slot:
                    res.checks += 1
                    (keep if sched.ok(q, w) else gone).append(w)
                else:
                    keep.append(w)
            if gone:
                removed[q] = gone
                domains[q] = keep
                if not keep:
                    return _restore(removed) or None
        return removed

    def _restore(removed: dict[int, list[Value]]) -> None:
        for q, gone in removed.items():
            domains[q].extend(gone)
        return None

    def recurse() -> bool:
        if time.perf_counter() > deadline:
            raise _Timeout
        if not unassigned:
            return True
        pid = pick()
        unassigned.remove(pid)
        for val in _value_order(sched, domains[pid]):
            if not use_fc:
                res.checks += 1
                if not sched.ok(pid, val):
                    continue
            res.assignments_tried += 1
            sched.assign(pid, val)
            removed = forward_check(pid, val) if use_fc else {}
            if removed is not None:
                if recurse():
                    return True
                _restore(removed)
            sched.unassign(pid)
            res.backtracks += 1
        unassigned.append(pid)
        if not use_mrv:
            unassigned.sort()
        return False

    try:
        if recurse():
            res.status = "solved"
            res.assignment = dict(sched.value)
    except _Timeout:
        res.status = "timeout"
    res.runtime_ms = round((time.perf_counter() - start) * 1000, 3)
    res.verified = res.status == "solved" and is_valid(inst, res.assignment)
    return res
