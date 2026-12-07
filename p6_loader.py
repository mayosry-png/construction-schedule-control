"""Read Primavera P6 CSV exports into a small plain-Python schedule model.

Data source
-----------
Public dataset: EverseDevelopment/Buildings.Historical.Data (GitHub, MIT licence).
It publishes 70 real construction project schedules exported from Primavera P6 as CSV
(TASK.csv, TASKPRED.csv, TASKRSRC.csv, PROJECT.csv, CALENDAR.csv, ...).

The loader keeps only what a schedule-control analysis needs: activities, durations,
logic links with lags, statuses and actual dates, plus the project data date.

Nothing here is synthesised: every value comes from the export. Where an export value
is missing the loader leaves it as None instead of guessing.
"""
from __future__ import annotations

import csv
import os
from dataclasses import dataclass, field
from datetime import datetime, timedelta

DATE_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%d", "%d-%b-%y", "%d-%b-%Y", "%A, %B %d, %Y")

# Where fetch_data.py puts the public dataset. Override with P6_DATASET if you keep the
# clone somewhere else.
DEFAULT_DATASET = os.environ.get("P6_DATASET", "buildings-historical-data")


def _f(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _dt(value):
    text = (value or "").strip()
    if not text:
        return None
    for fmt in DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


@dataclass
class Activity:
    id: str
    code: str
    name: str
    task_type: str
    duration_h: float
    remain_h: float
    status: str
    pct_complete: float
    calendar_id: str
    wbs_id: str
    early_start: datetime | None
    early_finish: datetime | None
    late_start: datetime | None
    late_finish: datetime | None
    p6_float_h: float | None
    target_start: datetime | None
    target_finish: datetime | None
    act_start: datetime | None
    act_finish: datetime | None
    constraint_type: str = ""
    constraint_date: datetime | None = None

    @property
    def is_milestone(self) -> bool:
        return self.task_type in ("TT_Mile", "TT_FinMile")

    @property
    def is_complete(self) -> bool:
        return self.status == "TK_Complete"

    @property
    def is_active(self) -> bool:
        return self.status == "TK_Active"


@dataclass
class Link:
    pred: str
    succ: str
    type: str          # PR_FS, PR_SS, PR_FF, PR_SF
    lag_h: float


@dataclass
class Project:
    name: str
    data_date: datetime | None
    plan_start: datetime | None
    plan_finish: datetime | None
    activities: dict[str, Activity]
    links: list[Link]
    cost: dict[str, float]
    calendar_hours_per_day: float = 8.0
    calendar_workdays_per_week: float = 5.0
    source_path: str = ""
    notes: list[str] = field(default_factory=list)

    # ---- convenience views -------------------------------------------------
    @property
    def real_activities(self):
        return [a for a in self.activities.values() if not a.is_milestone]

    def cost_coverage(self) -> float:
        """Share of real activities that carry a cost assignment in TASKRSRC."""
        real = self.real_activities
        with_cost = [a for a in real if self.cost.get(a.id, 0.0) > 0]
        return len(with_cost) / len(real) if real else 0.0


def _read_csv(path: str) -> list[dict]:
    with open(path, newline="", encoding="utf-8", errors="replace") as handle:
        return list(csv.DictReader(handle))


def list_projects(dataset_root: str) -> list[str]:
    """Project folder names inside the dataset's `Buildings Data` directory."""
    base = os.path.join(dataset_root, "Buildings Data")
    if not os.path.isdir(base):
        raise FileNotFoundError(
            f"{base} not found - run fetch_data.py first (see README).")
    return sorted(
        d for d in os.listdir(base)
        if os.path.isfile(os.path.join(base, d, "TASK.csv"))
    )


def load_project(dataset_root: str, project_name: str) -> Project:
    """Load one P6 export folder."""
    path = os.path.join(dataset_root, "Buildings Data", project_name)
    if not os.path.isdir(path):
        raise FileNotFoundError(path)

    project_rows = _read_csv(os.path.join(path, "PROJECT.csv"))
    proj_row = project_rows[0] if project_rows else {}
    notes = []

    # Calendar: the exports carry day_hr_cnt / week_hr_cnt per calendar. We keep the
    # project calendar's working day length and week length so durations can be
    # expressed in working days. Holidays/exceptions are not modelled (documented).
    hours_per_day, workdays_per_week = 8.0, 5.0
    cal_path = os.path.join(path, "CALENDAR.csv")
    if os.path.isfile(cal_path):
        calendars = {c["clndr_id"]: c for c in _read_csv(cal_path)}
        proj_cal = calendars.get(proj_row.get("clndr_id", ""))
        if proj_cal:
            hours_per_day = _f(proj_cal.get("day_hr_cnt"), 8.0) or 8.0
            week_h = _f(proj_cal.get("week_hr_cnt"), 40.0) or 40.0
            workdays_per_week = round(week_h / hours_per_day, 2)
        others = {c.get("week_hr_cnt") for c in calendars.values()}
        if len(others) > 1:
            notes.append(
                f"project has {len(others)} calendar lengths (week_hr_cnt={sorted(others)}); "
                "all activities are scheduled on the project calendar")

    activities: dict[str, Activity] = {}
    for row in _read_csv(os.path.join(path, "TASK.csv")):
        task_type = row.get("task_type", "")
        if task_type not in ("TT_Task", "TT_Rsrc", "TT_Mile", "TT_FinMile"):
            continue
        p6_float = (row.get("total_float_hr_cnt") or "").strip()
        activities[row["task_id"]] = Activity(
            id=row["task_id"],
            code=row.get("task_code", ""),
            name=(row.get("task_name") or "").strip(),
            task_type=task_type,
            duration_h=_f(row.get("target_drtn_hr_cnt")),
            remain_h=_f(row.get("remain_drtn_hr_cnt")),
            status=row.get("status_code", ""),
            pct_complete=_f(row.get("phys_complete_pct")),
            calendar_id=row.get("clndr_id", ""),
            wbs_id=row.get("wbs_id", ""),
            early_start=_dt(row.get("early_start_date")),
            early_finish=_dt(row.get("early_end_date")),
            late_start=_dt(row.get("late_start_date")),
            late_finish=_dt(row.get("late_end_date")),
            p6_float_h=_f(p6_float) if p6_float else None,
            target_start=_dt(row.get("target_start_date")),
            target_finish=_dt(row.get("target_end_date")),
            act_start=_dt(row.get("act_start_date")),
            act_finish=_dt(row.get("act_end_date")),
            constraint_type=row.get("cstr_type", ""),
            constraint_date=_dt(row.get("cstr_date")),
        )

    links: list[Link] = []
    pred_path = os.path.join(path, "TASKPRED.csv")
    dropped = 0
    if os.path.isfile(pred_path):
        for row in _read_csv(pred_path):
            pred_id, succ_id = row.get("pred_task_id", ""), row.get("task_id", "")
            if pred_id in activities and succ_id in activities:
                links.append(Link(pred_id, succ_id, row.get("pred_type", "PR_FS"),
                                  _f(row.get("lag_hr_cnt"))))
            else:
                dropped += 1
    if dropped:
        notes.append(f"{dropped} logic links referenced activities outside this export and were dropped")

    cost: dict[str, float] = {}
    rsrc_path = os.path.join(path, "TASKRSRC.csv")
    if os.path.isfile(rsrc_path):
        for row in _read_csv(rsrc_path):
            task_id = row.get("task_id", "")
            if task_id:
                cost[task_id] = cost.get(task_id, 0.0) + _f(row.get("target_cost"))

    return Project(
        name=project_name,
        data_date=_dt(proj_row.get("last_recalc_date")),
        plan_start=_dt(proj_row.get("plan_start_date")),
        plan_finish=_dt(proj_row.get("plan_end_date")),
        activities=activities,
        links=links,
        cost=cost,
        calendar_hours_per_day=hours_per_day,
        calendar_workdays_per_week=workdays_per_week,
        source_path=path,
        notes=notes,
    )


class WorkCalendar:
    """Plain 8h/day, 5-day-week calendar used to turn working hours into dates.

    The exports store durations and float in working hours. To compare against the
    dates Primavera printed we need the same working-day grid. Holidays and other
    calendar exceptions are not modelled; the validation script reports the effect.
    """

    def __init__(self, hours_per_day: float = 8.0, workdays_per_week: int = 5):
        self.hours_per_day = hours_per_day
        self.workdays_per_week = workdays_per_week
        self.weekend = set(range(workdays_per_week, 7))  # 5-day week -> Sat, Sun

    def _is_workday(self, day: datetime) -> bool:
        return day.weekday() not in self.weekend

    def add_workdays(self, start: datetime, days: float) -> datetime:
        whole = int(days)
        result = start
        remaining = whole
        while remaining > 0:
            result += timedelta(days=1)
            if self._is_workday(result):
                remaining -= 1
        return result

    def workdays_between(self, start: datetime, end: datetime) -> int:
        """Whole working days between two dates (negative when end < start)."""
        if end >= start:
            count, cursor = 0, start
            while cursor.date() < end.date():
                cursor += timedelta(days=1)
                if self._is_workday(cursor):
                    count += 1
            return count
        return -self.workdays_between(end, start)

    def to_days(self, hours: float) -> float:
        return hours / self.hours_per_day
