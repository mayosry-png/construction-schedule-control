"""Calibrate the duration-uncertainty model from the dataset's own actuals.

What is measured
----------------
For every completed activity in the dataset that carries both a planned (target)
window and an actual window:

    ratio = actual duration in working days / planned duration in working days

11,600 such activities exist across 17 of the 70 schedules. Their raw spread is very
wide (pooled median 1.12, 75th percentile 2.6, 90th percentile 6.0). Two things inflate
it and neither is really "work taking longer":

* reporting granularity - a one-day activity started on Monday and marked complete at
  the next weekly update shows a five-day duration;
* waiting time - activities sit suspended waiting for access, approvals or a crew, and
  the network logic already models precedence waiting, so applying the raw ratio to
  every activity would count the same delay twice.

What the simulation therefore uses
----------------------------------
A two-level model, both levels measured rather than assumed:

* a correlated project factor - the median ratio of each project, measured across the 14
  projects with enough completed activities (30+). This is how much a whole schedule
  drifts as a unit (productivity, weather, management attention). Median 1.00,
  75th percentile 1.33, worst 3.50. Sampled by bootstrap, so the simulated factor
  distribution is the measured one.
* independent activity noise - a symmetric triangular multiplier with half-width equal
  to the measured within-project interquartile range of the ratios (median half-width
  0.74 across those projects), centred on 1.0 so it adds spread without bias.

The raw distribution is still written out (table5_duration_ratios.csv) so anyone can
check the claim, and the README reports the raw percentiles next to the model.
"""
from __future__ import annotations

import csv
import json
import math
import statistics
from datetime import timedelta

from p6_loader import DEFAULT_DATASET, list_projects, load_project

DATASET = DEFAULT_DATASET
OUT_CSV = "table5_duration_ratios.csv"
OUT_JSON = "duration_calibration.json"
BUCKETS = [(1, 1, "1 day"), (2, 3, "2-3 days"), (4, 10, "4-10 days"),
           (11, 30, "11-30 days"), (31, 10 ** 6, "31+ days")]
MIN_ACTIVITIES_PER_PROJECT = 30


def working_days(start, end) -> int:
    if end <= start:
        return 0
    count, cursor = 0, start
    while cursor.date() < end.date():
        cursor += timedelta(days=1)
        if cursor.weekday() < 5:
            count += 1
    return count


def _p(values: list[float], q: float) -> float:
    if not values:
        return float("nan")
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, int(q * len(ordered))))]


def collect() -> list[dict]:
    records = []
    for name in list_projects(DATASET):
        try:
            project = load_project(DATASET, name)
        except Exception:
            continue
        for activity in project.activities.values():
            if activity.is_milestone or not activity.is_complete:
                continue
            if not (activity.act_start and activity.act_finish
                    and activity.target_start and activity.target_finish):
                continue
            planned = working_days(activity.target_start, activity.target_finish)
            actual = working_days(activity.act_start, activity.act_finish)
            if planned < 1:
                continue
            records.append({
                "project": name,
                "activity": activity.name,
                "planned_working_days": planned,
                "actual_working_days": actual,
                "ratio": round(max(actual, 0.5) / planned, 4),
            })
    return records


def main() -> dict:
    records = collect()
    with open(OUT_CSV, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["project", "activity", "planned_working_days",
                                                    "actual_working_days", "ratio"])
        writer.writeheader()
        writer.writerows(records)

    by_project: dict[str, list[float]] = {}
    for record in records:
        by_project.setdefault(record["project"], []).append(record["ratio"])

    project_medians, half_iqrs = [], []
    for values in by_project.values():
        if len(values) < MIN_ACTIVITIES_PER_PROJECT:
            continue
        project_medians.append(round(statistics.median(values), 4))
        half_iqrs.append(round((_p(values, 0.75) - _p(values, 0.25)) / 2.0, 4))
    project_medians.sort()

    buckets = []
    for low, high, label in BUCKETS:
        values = sorted(r["ratio"] for r in records if low <= r["planned_working_days"] <= high)
        if len(values) < 30:
            continue
        buckets.append({
            "bucket": label, "min_days": low,
            "max_days": None if high > 10 ** 5 else high,
            "n": len(values),
            "p25": round(_p(values, 0.25), 3),
            "median": round(statistics.median(values), 3),
            "p75": round(_p(values, 0.75), 3),
            "p90": round(_p(values, 0.90), 3),
            "mean": round(statistics.fmean(values), 3),
        })

    ratios = sorted(r["ratio"] for r in records)
    summary = {
        "activities": len(records),
        "projects": len(by_project),
        "projects_used_for_calibration": len(project_medians),
        "raw_ratio": {
            "p10": round(_p(ratios, 0.10), 3),
            "p25": round(_p(ratios, 0.25), 3),
            "median": round(statistics.median(ratios), 3),
            "p75": round(_p(ratios, 0.75), 3),
            "p90": round(_p(ratios, 0.90), 3),
            "mean": round(statistics.fmean(ratios), 3),
            "share_slower_than_planned": round(sum(1 for r in ratios if r > 1.0) / len(ratios), 4),
        },
        "buckets": buckets,
        "project_factor_sample": project_medians,
        "project_factor_fit": {
            "median": 1.0,
            "sigma_log": round(statistics.pstdev([math.log(v) for v in project_medians]), 4),
            "max": round(max(project_medians), 3),
        },
        "project_factor": {
            "p25": round(_p(project_medians, 0.25), 3),
            "median": round(statistics.median(project_medians), 3),
            "p75": round(_p(project_medians, 0.75), 3),
            "max": round(max(project_medians), 3),
        },
        "within_project_half_iqr": {
            "median": round(statistics.median(half_iqrs), 3),
            "mean": round(statistics.fmean(half_iqrs), 3),
        },
    }
    with open(OUT_JSON, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
