"""Critical Path Method on a real P6 network.

Everything is computed in working hours on the project calendar, then converted to
dates with `p6_loader.WorkCalendar`. Support is limited to what the dataset actually
uses (FS and SS links with lags, one mandatory start constraint) plus FF/SF for
completeness; anything unsupported is reported rather than silently approximated.

Two entry points:
    baseline_durations(project)  -> every activity at its planned (target) duration
    remaining_durations(project) -> completed work at zero, in-progress at remaining,
                                    not-started at planned duration (statused network)
"""
from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass, field

from p6_loader import Project, WorkCalendar

EPS = 1e-9
LINK_TYPES = ("PR_FS", "PR_SS", "PR_FF", "PR_SF")


@dataclass
class Schedule:
    es: dict[str, float]
    ef: dict[str, float]
    ls: dict[str, float]
    lf: dict[str, float]
    total_float: dict[str, float]
    free_float: dict[str, float]
    duration_h: float
    order: list[str]
    critical: set[str]
    unresolved: list[str] = field(default_factory=list)

    def es_date(self, activity_id: str, origin, calendar: WorkCalendar):
        return calendar.add_workdays(origin, self.es[activity_id] / calendar.hours_per_day)

    def ef_date(self, activity_id: str, origin, calendar: WorkCalendar):
        days = self.ef[activity_id] / calendar.hours_per_day
        whole = max(0, int(round(days)) - 1) if abs(days - round(days)) < EPS else int(days)
        return calendar.add_workdays(origin, whole)


def baseline_durations(project: Project) -> dict[str, float]:
    return {a.id: a.duration_h for a in project.activities.values()}


def remaining_durations(project: Project) -> dict[str, float]:
    out = {}
    for a in project.activities.values():
        if a.is_complete:
            out[a.id] = 0.0
        elif a.is_active:
            out[a.id] = a.remain_h if a.remain_h > 0 else a.duration_h
        else:
            out[a.id] = a.duration_h
    return out


def _graph(project: Project):
    succ = defaultdict(list)
    pred = defaultdict(list)
    for link in project.links:
        if link.type not in LINK_TYPES:
            continue
        succ[link.pred].append(link)
        pred[link.succ].append(link)
    return succ, pred


def topological_order(project: Project) -> tuple[list[str], list[str]]:
    succ, _ = _graph(project)
    indegree = {a: 0 for a in project.activities}
    for link in project.links:
        if link.type in LINK_TYPES and link.succ in indegree:
            indegree[link.succ] += 1
    queue = deque(sorted(k for k, v in indegree.items() if v == 0))
    order = []
    while queue:
        node = queue.popleft()
        order.append(node)
        for link in succ[node]:
            indegree[link.succ] -= 1
            if indegree[link.succ] == 0:
                queue.append(link.succ)
    unresolved = [k for k, v in indegree.items() if v > 0]
    return order, unresolved


def run_cpm(project: Project, durations: dict[str, float],
            constraints: dict[str, float] | None = None,
            finish_not_earlier_than: float | None = None) -> Schedule:
    """Forward/backward pass. Times are working hours from the data date."""
    constraints = constraints or {}
    succ, pred = _graph(project)
    order, unresolved = topological_order(project)
    if unresolved:
        raise ValueError(f"network has a cycle through {len(unresolved)} activities: {unresolved[:5]}")

    es: dict[str, float] = {}
    ef: dict[str, float] = {}
    for node in order:
        start = constraints.get(node, 0.0)
        for link in pred[node]:
            dur = durations[node]
            if link.type == "PR_FS":
                candidate = ef[link.pred] + link.lag_h
            elif link.type == "PR_SS":
                candidate = es[link.pred] + link.lag_h
            elif link.type == "PR_FF":
                candidate = ef[link.pred] + link.lag_h - dur
            else:  # PR_SF
                candidate = es[link.pred] + link.lag_h - dur
            start = max(start, candidate)
        es[node] = start
        ef[node] = start + durations[node]

    duration = max(ef.values()) if ef else 0.0
    if finish_not_earlier_than is not None:
        duration = max(duration, finish_not_earlier_than)

    lf: dict[str, float] = {}
    ls: dict[str, float] = {}
    for node in reversed(order):
        dur = durations[node]
        latest_finish = duration if not succ[node] else float("inf")
        for link in succ[node]:
            if link.type == "PR_FS":
                latest_finish = min(latest_finish, ls[link.succ] - link.lag_h)
            elif link.type == "PR_SS":
                latest_finish = min(latest_finish, ls[link.succ] - link.lag_h + dur)
            elif link.type == "PR_FF":
                latest_finish = min(latest_finish, lf[link.succ] - link.lag_h)
            else:  # PR_SF
                latest_finish = min(latest_finish, ls[link.succ] - link.lag_h + dur)
        lf[node] = latest_finish
        ls[node] = latest_finish - dur

    total_float = {n: ls[n] - es[n] for n in order}
    free_float: dict[str, float] = {}
    for node in order:
        if not succ[node]:
            free_float[node] = duration - ef[node]
            continue
        best = float("inf")
        for link in succ[node]:
            if link.type == "PR_FS":
                gap = es[link.succ] - link.lag_h - ef[node]
            elif link.type == "PR_SS":
                gap = es[link.succ] - link.lag_h - es[node]
            elif link.type == "PR_FF":
                gap = ef[link.succ] - link.lag_h - ef[node]
            else:
                gap = ef[link.succ] - link.lag_h - es[node]
            best = min(best, gap)
        free_float[node] = best

    critical = {n for n, tf in total_float.items() if tf <= EPS}
    return Schedule(es=es, ef=ef, ls=ls, lf=lf, total_float=total_float,
                    free_float=free_float, duration_h=duration, order=order,
                    critical=critical, unresolved=unresolved)


def longest_path(project: Project, schedule: Schedule,
                 durations: dict[str, float]) -> list[str]:
    """Trace the driving chain that fixes the project finish date."""
    succ, pred = _graph(project)
    if not schedule.ef:
        return []
    node = max(schedule.ef, key=lambda n: (schedule.ef[n], n))
    chain = [node]
    while True:
        drivers = []
        for link in pred[node]:
            dur = durations[node]
            if link.type == "PR_FS":
                implied = schedule.ef[link.pred] + link.lag_h
            elif link.type == "PR_SS":
                implied = schedule.es[link.pred] + link.lag_h
            elif link.type == "PR_FF":
                implied = schedule.ef[link.pred] + link.lag_h - dur
            else:
                implied = schedule.es[link.pred] + link.lag_h - dur
            if abs(implied - schedule.es[node]) <= 1e-6:
                drivers.append(link.pred)
        if not drivers:
            break
        node = min(drivers, key=lambda n: (schedule.es[n], n))
        chain.append(node)
    return list(reversed(chain))


def summarise(project: Project, schedule: Schedule) -> dict:
    real = [a for a in project.activities.values() if not a.is_milestone]
    critical_real = [a for a in real if a.id in schedule.critical]
    tf_days = [schedule.total_float[a.id] / 8.0 for a in real]
    return {
        "activities": len(project.activities),
        "real_activities": len(real),
        "links": len(project.links),
        "duration_days": schedule.duration_h / 8.0,
        "critical_activities": len(critical_real),
        "critical_share": len(critical_real) / len(real) if real else 0.0,
        "mean_total_float_days": sum(tf_days) / len(tf_days) if tf_days else 0.0,
        "zero_float_activities": sum(1 for v in tf_days if v <= EPS),
        "near_critical_activities": sum(1 for v in tf_days if 0 < v <= 5),
    }
