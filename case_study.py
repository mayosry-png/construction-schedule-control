"""Case study at activity level: the critical path, float, and where the float sits.

The case study is PORTO MATROUH (PMH-REV-4), a coastal resort project in Egypt, exported
from Primavera P6 with a data date of 16 May 2012: 1,057 activities, 1,435 logic links,
422 activities complete and 30 in progress. It is one of 16 schedules in the dataset that
carry real progress, which is why it is the one used for progress and risk analysis.

Outputs the driving path (the chain that fixes the forecast finish), the float
distribution of the remaining network, and a table of the critical activities.
"""
from __future__ import annotations

import csv
import json

from cpm import longest_path, remaining_durations, run_cpm, summarise
from p6_loader import DEFAULT_DATASET, WorkCalendar, load_project

DATASET = DEFAULT_DATASET
PROJECT = "PORTO MATROUH"


def main() -> dict:
    project = load_project(DATASET, PROJECT)
    calendar = WorkCalendar(project.calendar_hours_per_day, int(project.calendar_workdays_per_week))
    origin = project.data_date.replace(hour=8)
    durations = remaining_durations(project)
    schedule = run_cpm(project, durations)
    chain = longest_path(project, schedule, durations)

    rows = []
    for position, activity_id in enumerate(chain, start=1):
        activity = project.activities[activity_id]
        rows.append({
            "sequence": position,
            "activity_id": activity_id,
            "activity": activity.name,
            "status": activity.status,
            "duration_days": round(durations[activity_id] / calendar.hours_per_day, 2),
            "start": schedule.es_date(activity_id, origin, calendar).date().isoformat(),
            "finish": schedule.ef_date(activity_id, origin, calendar).date().isoformat(),
            "total_float_days": round(schedule.total_float[activity_id] / calendar.hours_per_day, 2),
        })
    with open("table8_critical_path.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    with open("table9_float_distribution.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["activity_id", "activity", "status", "duration_days",
                         "total_float_days", "free_float_days", "on_driving_path"])
        for activity in project.activities.values():
            if activity.is_milestone:
                continue
            writer.writerow([activity.id, activity.name, activity.status,
                             round(durations[activity.id] / calendar.hours_per_day, 2),
                             round(schedule.total_float[activity.id] / calendar.hours_per_day, 2),
                             round(schedule.free_float[activity.id] / calendar.hours_per_day, 2),
                             "yes" if activity.id in chain else "no"])

    real = [a for a in project.activities.values() if not a.is_milestone]
    floats = sorted(schedule.total_float[a.id] / calendar.hours_per_day for a in real)
    near_critical = [a for a in real if schedule.total_float[a.id] / calendar.hours_per_day <= 5]

    summary = {
        "project": PROJECT,
        "data_date": project.data_date.date().isoformat(),
        "activities": len(project.activities),
        "real_activities": len(real),
        "links": len(project.links),
        "completed": sum(1 for a in real if a.is_complete),
        "in_progress": sum(1 for a in real if a.is_active),
        "not_started": sum(1 for a in real if a.status == "TK_NotStart"),
        "critical_path_length": len(chain),
        "critical_activities": len(schedule.critical),
        "critical_share": round(len(schedule.critical) / len(real), 4),
        "near_critical_within_5_days": len(near_critical),
        "median_total_float_days": round(floats[len(floats) // 2], 2),
        "zero_float_share": round(sum(1 for f in floats if f <= 1e-9) / len(floats), 4),
        "remaining_duration_days": round(schedule.duration_h / calendar.hours_per_day, 1),
        "portfolio_context": summarise(project, schedule),
        "cost_coverage": round(project.cost_coverage(), 3),
    }
    with open("case_study_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    main()
