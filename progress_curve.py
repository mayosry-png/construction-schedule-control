"""Planned versus as-built progress S-curve, plus a forecast curve.

Weighting: each activity carries its planned duration in working days. Cost weighting
would be better practice, but only 36% of this project's activities carry a cost
assignment in the export (TASKRSRC), so a cost-weighted curve would silently represent
one third of the scope. Duration weighting covers every activity; the README says so.

Planned curve   - each activity's weight spread evenly over its baseline (target) window.
As-built curve  - completed activities spread evenly over their actual window; activities
                  still in progress accrue their earned share (physical % complete) from
                  their actual start to the data date. Nothing is claimed after the data date.
Forecast curve  - the remaining weight spread over the dates the re-run CPM predicts for
                  the remaining network, so the three curves share one scale.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta

from cpm import Schedule, remaining_durations, run_cpm
from p6_loader import DEFAULT_DATASET, Project, WorkCalendar, load_project

DATASET = DEFAULT_DATASET


def workday_grid(start: datetime, end: datetime, calendar: WorkCalendar) -> list[datetime]:
    days, cursor = [], start
    while cursor.date() <= end.date():
        if cursor.weekday() < calendar.workdays_per_week:
            days.append(cursor)
        cursor += timedelta(days=1)
    return days


def _spread(weights: dict[str, float], windows: dict[str, tuple[datetime, datetime]],
            grid: list[datetime], calendar: WorkCalendar) -> list[float]:
    """Distribute each activity's weight evenly across grid days inside its window."""
    index = {day.date(): i for i, day in enumerate(grid)}
    daily = [0.0] * len(grid)
    for activity_id, weight in weights.items():
        window = windows.get(activity_id)
        if not window or weight <= 0:
            continue
        start, end = window
        if end < start:
            end = start
        inside = [index[d.date()] for d in workday_grid(start, end, calendar) if d.date() in index]
        if not inside:
            nearest = min(range(len(grid)), key=lambda i: abs((grid[i] - start).days))
            daily[nearest] += weight
            continue
        share = weight / len(inside)
        for position in inside:
            daily[position] += share
    return daily


def build(project: Project, schedule: Schedule, calendar: WorkCalendar, data_date: datetime) -> dict:
    real = [a for a in project.activities.values() if not a.is_milestone]
    weight = {a.id: max(0.0, a.duration_h / calendar.hours_per_day) for a in real}
    total_weight = sum(weight.values())

    planned_windows = {a.id: (a.target_start, a.target_finish) for a in real
                       if a.target_start and a.target_finish}
    planned_finish = max((a.target_finish for a in real if a.target_finish), default=data_date)

    origin = data_date.replace(hour=8)
    forecast_windows = {a.id: (schedule.es_date(a.id, origin, calendar),
                               schedule.ef_date(a.id, origin, calendar))
                        for a in real if not a.is_complete}
    forecast_finish = max((w[1] for w in forecast_windows.values()), default=data_date)

    grid = workday_grid(project.plan_start.replace(hour=8), max(planned_finish, forecast_finish), calendar)

    planned_daily = _spread(weight, planned_windows, grid, calendar)

    earned: dict[str, float] = {}
    asbuilt_windows: dict[str, tuple[datetime, datetime]] = {}
    for a in real:
        if a.is_complete and a.act_start and a.act_finish:
            earned[a.id] = weight[a.id]
            asbuilt_windows[a.id] = (a.act_start, a.act_finish)
        elif a.is_active and a.act_start and a.pct_complete > 0:
            earned[a.id] = weight[a.id] * a.pct_complete / 100.0
            asbuilt_windows[a.id] = (a.act_start, data_date)
    asbuilt_daily = _spread(earned, asbuilt_windows, grid, calendar)

    remaining = {a.id: weight[a.id] - earned.get(a.id, 0.0) for a in real}
    remaining = {k: v for k, v in remaining.items() if v > 1e-9}
    forecast_daily = _spread(remaining, forecast_windows, grid, calendar)

    def cumulative(daily: list[float]) -> list[float]:
        running, out = 0.0, []
        for value in daily:
            running += value
            out.append(100.0 * running / total_weight if total_weight else 0.0)
        return out

    planned_cum = cumulative(planned_daily)
    asbuilt_cum = cumulative(asbuilt_daily)
    earned_at_data_date = sum(earned.values())
    forecast_cum, running = [], earned_at_data_date
    for value in forecast_daily:
        running += value
        forecast_cum.append(min(100.0, 100.0 * running / total_weight) if total_weight else 0.0)

    rows = []
    for i, day in enumerate(grid):
        after = day.date() > data_date.date()
        rows.append({
            "date": day.date().isoformat(),
            "planned_pct": round(planned_cum[i], 3),
            "asbuilt_pct": None if after else round(asbuilt_cum[i], 3),
            "forecast_pct": None if day.date() < data_date.date() else round(forecast_cum[i], 3),
        })

    def planned_value_on(target: datetime) -> float:
        value = 0.0
        for i, day in enumerate(grid):
            if day.date() <= target.date():
                value = planned_cum[i]
        return value

    data_index = max([i for i, d in enumerate(grid) if d.date() <= data_date.date()] or [0])
    summary = {
        "data_date": data_date.date().isoformat(),
        "planned_finish": planned_finish.date().isoformat(),
        "forecast_finish": forecast_finish.date().isoformat(),
        "planned_pct_at_data_date": round(planned_value_on(data_date), 2),
        "asbuilt_pct_at_data_date": round(asbuilt_cum[data_index], 2),
        "variance_pp": round(asbuilt_cum[data_index] - planned_value_on(data_date), 2),
        "earned_weight_days": round(earned_at_data_date, 1),
        "total_weight_days": round(total_weight, 1),
        "activities_weighted": len(real),
        "completed_activities": sum(1 for a in real if a.is_complete),
        "slip_working_days": calendar.workdays_between(planned_finish, forecast_finish),
    }
    with open("table2_progress_curve.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["date", "planned_pct", "asbuilt_pct", "forecast_pct"])
        writer.writeheader()
        writer.writerows(rows)
    with open("progress_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return {"rows": rows, "summary": summary}


def main() -> dict:
    project = load_project(DATASET, "PORTO MATROUH")
    calendar = WorkCalendar(project.calendar_hours_per_day, int(project.calendar_workdays_per_week))
    schedule = run_cpm(project, remaining_durations(project))
    return build(project, schedule, calendar, project.data_date)


if __name__ == "__main__":
    main()
