"""Scan every schedule in the dataset: size, logic density, duration, float.

This is the breadth pass. It runs the same CPM engine over all 70 real project
schedules so the case study can be read against the rest of the dataset instead of
standing alone. No dates are converted here, so no calendar assumption is needed:
durations and float stay in working hours and are reported in 8-hour days.
"""
from __future__ import annotations

import csv
import json
import os

from cpm import baseline_durations, run_cpm, summarise
from p6_loader import DEFAULT_DATASET, list_projects, load_project

DATASET = DEFAULT_DATASET
OUT_CSV = "table4_portfolio_scan.csv"
OUT_JSON = "portfolio_scan_summary.json"


def scan() -> list[dict]:
    rows = []
    for name in list_projects(DATASET):
        try:
            project = load_project(DATASET, name)
        except Exception as exc:  # a broken export should not stop the scan
            rows.append({"project": name, "status": f"load error: {exc}"})
            continue
        durations = baseline_durations(project)
        try:
            schedule = run_cpm(project, durations)
        except ValueError as exc:
            rows.append({"project": name, "status": f"cycle: {exc}"})
            continue
        stats = summarise(project, schedule)
        real = [a for a in project.activities.values() if not a.is_milestone]
        completed = [a for a in real if a.is_complete]
        rows.append({
            "project": name,
            "status": "ok",
            "activities": stats["real_activities"],
            "milestones": len(project.activities) - stats["real_activities"],
            "links": stats["links"],
            "cpm_duration_days": round(stats["duration_days"], 1),
            "critical_activities": stats["critical_activities"],
            "critical_share": round(stats["critical_share"], 4),
            "mean_total_float_days": round(stats["mean_total_float_days"], 2),
            "near_critical_activities": stats["near_critical_activities"],
            "completed_activities": len(completed),
            "progress_share": round(len(completed) / len(real), 4) if real else None,
            "cost_coverage": round(project.cost_coverage(), 3),
            "data_date": project.data_date.date().isoformat() if project.data_date else None,
        })
    return rows


def main() -> dict:
    rows = scan()
    ok = [r for r in rows if r["status"] == "ok"]
    fields = ["project", "status", "activities", "milestones", "links", "cpm_duration_days",
              "critical_activities", "critical_share", "mean_total_float_days",
              "near_critical_activities", "completed_activities", "progress_share",
              "cost_coverage", "data_date"]
    with open(OUT_CSV, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    critical_shares = sorted(r["critical_share"] for r in ok)
    floats = sorted(r["mean_total_float_days"] for r in ok)
    sizes = sorted(r["activities"] for r in ok)
    summary = {
        "projects": len(rows),
        "projects_analysed": len(ok),
        "failed": [r["project"] for r in rows if r["status"] != "ok"],
        "total_activities": sum(r["activities"] for r in ok),
        "total_links": sum(r["links"] for r in ok),
        "median_activities": sizes[len(sizes) // 2],
        "largest_project_activities": sizes[-1],
        "median_critical_share": round(critical_shares[len(critical_shares) // 2], 4),
        "median_mean_float_days": floats[len(floats) // 2],
        "projects_with_progress": sum(1 for r in ok if (r["progress_share"] or 0) > 0),
    }
    with open(OUT_JSON, "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
