"""Two checks on the CPM engine, both against dates Primavera itself printed.

1. Engine validation - "katamya air base"
   A schedule whose stored dates are the output of its own logic. Re-running CPM from the
   plan start on the file's durations and links should reproduce those dates. The working
   week is not documented in the export, so four common conventions are tested and the one
   the schedule itself uses is reported alongside the others (no cherry-picking hidden).

2. Schedule-integrity check - "PORTO MATROUH" (the case study)
   The same engine on the case study's remaining network at its data date. How well the
   file's stored early dates can be reproduced says whether those dates are a CPM output
   at all - which decides whether a forecast can be read straight out of the file.
"""
from __future__ import annotations

import csv
import json
from datetime import timedelta

from cpm import baseline_durations, remaining_durations, run_cpm
from p6_loader import DEFAULT_DATASET, load_project

DATASET = DEFAULT_DATASET
VALIDATION_PROJECT = "katamya air base"
CASE_PROJECT = "PORTO MATROUH"
CONVENTIONS = {
    "Mon-Fri": {5, 6},
    "Sun-Thu": {4, 5},
    "6-day (Friday off)": {4},
    "7-day": set(),
}


def add_workdays(start, days: float, weekend: set[int]):
    whole = int(round(days))
    cursor = start
    while whole > 0:
        cursor += timedelta(days=1)
        if cursor.weekday() not in weekend:
            whole -= 1
    return cursor


def compare(project, schedule, origin, weekend, only_not_started: bool = False) -> list[dict]:
    rows = []
    for activity in project.activities.values():
        if activity.early_start is None:
            continue
        if only_not_started and activity.status != "TK_NotStart":
            continue
        computed = add_workdays(origin, schedule.es[activity.id] / 8.0, weekend)
        rows.append({
            "activity": activity.name,
            "p6_early_start": activity.early_start.date().isoformat(),
            "computed_early_start": computed.date().isoformat(),
            "delta_days": (computed.date() - activity.early_start.date()).days,
            "p6_total_float_h": activity.p6_float_h,
            "computed_total_float_h": round(schedule.total_float[activity.id], 1),
        })
    return rows


def score(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}
    exact = sum(1 for r in rows if r["delta_days"] == 0)
    within_one = sum(1 for r in rows if abs(r["delta_days"]) <= 1)
    floats = [r for r in rows if r["p6_total_float_h"] is not None]
    float_exact = sum(1 for r in floats if abs(r["computed_total_float_h"] - r["p6_total_float_h"]) <= 0.5)
    deltas = sorted(r["delta_days"] for r in rows)
    return {
        "n": len(rows),
        "exact_dates": exact,
        "exact_share": round(exact / len(rows), 4),
        "within_1_working_day": within_one,
        "within_1_working_day_share": round(within_one / len(rows), 4),
        "median_abs_delta_days": abs(deltas[len(deltas) // 2]),
        "float_compared": len(floats),
        "float_exact_share": round(float_exact / len(floats), 4) if floats else None,
    }


def main() -> dict:
    results = {"validation_project": VALIDATION_PROJECT, "case_project": CASE_PROJECT, "conventions": {}}

    # --- 1. engine validation on a schedule whose dates come from its own logic
    validation_project = load_project(DATASET, VALIDATION_PROJECT)
    validation_origin = (validation_project.plan_start or validation_project.data_date).replace(hour=8)
    validation_schedule = run_cpm(validation_project, baseline_durations(validation_project))
    detail_rows = {}
    for label, weekend in CONVENTIONS.items():
        rows = compare(validation_project, validation_schedule, validation_origin, weekend)
        results["conventions"][label] = score(rows)
        detail_rows[label] = rows
    best_label = max(results["conventions"], key=lambda k: results["conventions"][k].get("exact_share", 0))
    results["best_convention"] = best_label
    results["validation_cpm_duration_days"] = round(validation_schedule.duration_h / 8.0, 1)

    # --- 2. integrity check on the case study
    case_project = load_project(DATASET, CASE_PROJECT)
    case_origin = case_project.data_date.replace(hour=8)
    case_schedule = run_cpm(case_project, remaining_durations(case_project))
    case_rows = {}
    for label, weekend in CONVENTIONS.items():
        rows = compare(case_project, case_schedule, case_origin, weekend, only_not_started=True)
        case_rows[label] = rows
        results["conventions"].setdefault("case_study", {})[label] = score(rows)
    results["case_remaining_duration_days"] = round(case_schedule.duration_h / 8.0, 1)
    results["case_deterministic_finish"] = (
        add_workdays(case_origin, case_schedule.duration_h / 8.0 - 1, CONVENTIONS["Mon-Fri"]).date().isoformat())

    with open("validation_detail.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dataset", "convention", "activity", "p6_early_start", "computed_early_start",
                         "delta_days", "p6_total_float_h", "computed_total_float_h"])
        for label, rows in detail_rows.items():
            for row in rows:
                writer.writerow([VALIDATION_PROJECT, label, row["activity"], row["p6_early_start"],
                                 row["computed_early_start"], row["delta_days"],
                                 row["p6_total_float_h"], row["computed_total_float_h"]])
        for label, rows in case_rows.items():
            for row in rows:
                writer.writerow([CASE_PROJECT, label, row["activity"], row["p6_early_start"],
                                 row["computed_early_start"], row["delta_days"],
                                 row["p6_total_float_h"], row["computed_total_float_h"]])

    with open("table1_cpm_validation.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["check", "convention", "activities", "exact_dates", "exact_share",
                         "within_1_day_share", "float_exact_share"])
        for label, stats in results["conventions"].items():
            if label == "case_study":
                continue
            writer.writerow([VALIDATION_PROJECT, label, stats["n"], stats["exact_dates"],
                             stats["exact_share"], stats["within_1_working_day_share"],
                             stats["float_exact_share"]])
        for label, stats in results["conventions"]["case_study"].items():
            writer.writerow([CASE_PROJECT, label, stats["n"], stats["exact_dates"],
                             stats["exact_share"], stats["within_1_working_day_share"],
                             stats["float_exact_share"]])

    with open("validation_summary.json", "w") as handle:
        json.dump(results, handle, indent=2)
    print(json.dumps(results, indent=2))
    return results


if __name__ == "__main__":
    main()
