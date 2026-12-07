"""Monte Carlo schedule risk: a distribution of completion dates, not a single date.

Method
------
* Network and remaining durations come from the real schedule (statused at the data
  date): completed work has zero remaining duration, in-progress work keeps its
  remaining duration, not-started work keeps its planned duration.
* Each activity's remaining duration is multiplied by a ratio sampled from the
  distribution calibrated in `calibrate_durations.py` from 11,600 completed activities
  in the same dataset: log-normal per planned-duration bucket, floored at the bucket's
  10th percentile and capped at its 95th.
* The forward pass is re-run for every iteration; the project finish is the latest
  early finish. 10,000 iterations by default (fixed seed, so results reproduce).
* Reported: percentiles of the finish date, the probability of finishing by the planned
  completion date and by a set of reference dates, the criticality index (share of
  iterations in which an activity sits on the driving path) and a duration-sensitivity
  correlation per activity.

Assumption stated in the README: activity durations are sampled independently. Real
projects share causes of delay (weather, approvals, resourcing), so a correlated run
would widen the distribution; independence keeps this run the conservative-low case
for spread and simple to reproduce.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime

import numpy as np

from cpm import remaining_durations, run_cpm, topological_order
from p6_loader import DEFAULT_DATASET, Project, WorkCalendar, load_project

DATASET = DEFAULT_DATASET
PROJECT = "PORTO MATROUH"
SEED = 20261208
ITERATIONS = 10_000
CODE = {"PR_FS": 0, "PR_SS": 1, "PR_FF": 2, "PR_SF": 3}


def load_calibration(path: str = "duration_calibration.json") -> dict:
    with open(path) as handle:
        return json.load(handle)


def bucket_for(planned_days: float, buckets: list[dict]) -> dict:
    for bucket in buckets:
        upper = bucket["max_days"]
        if planned_days >= bucket["min_days"] and (upper is None or planned_days <= upper):
            return bucket
    return buckets[-1]


def _percentile(values: np.ndarray, q: float) -> float:
    return float(np.percentile(values, q))


def simulate(project: Project, calendar: WorkCalendar, calibration: dict,
             iterations: int = ITERATIONS, seed: int = SEED,
             use_project_factor: bool = True, use_activity_noise: bool = True,
             multiplier_clip: tuple[float, float] = (0.2, 4.0)) -> dict:
    """Re-run the forward pass `iterations` times with sampled activity multipliers.

    multiplier_i = project factor (shared, bootstrapped from the measured per-project
    median ratios) x independent activity noise (triangular, half-width = measured
    within-project interquartile range). Both levels come from calibrate_durations.py.
    """
    durations = remaining_durations(project)
    order, unresolved = topological_order(project)
    if unresolved:
        raise ValueError("cyclic network")

    index = {node: i for i, node in enumerate(order)}
    n = len(order)
    base = np.array([durations[node] for node in order], dtype=float)

    fit = calibration["project_factor_fit"]
    factor_sigma = float(fit["sigma_log"])
    factor_cap = float(fit["max"])
    half_width = float(calibration["within_project_half_iqr"]["median"])
    low, high = max(0.25, 1.0 - half_width), 1.0 + half_width

    preds: list[list[tuple[int, int, float]]] = [[] for _ in range(n)]
    for link in project.links:
        if link.type in CODE:
            preds[index[link.succ]].append((index[link.pred], CODE[link.type], link.lag_h))

    rng = np.random.default_rng(seed)
    finishes = np.empty(iterations)
    criticality = np.zeros(n)
    sum_m = np.zeros(n)
    sum_m2 = np.zeros(n)
    sum_mf = np.zeros(n)
    sum_f = 0.0
    sum_f2 = 0.0

    es = np.zeros(n)
    ef = np.zeros(n)
    clip_low, clip_high = multiplier_clip
    for it in range(iterations):
        if use_project_factor:
            factor = min(float(np.exp(rng.normal(0.0, factor_sigma))), factor_cap)
        else:
            factor = 1.0
        noise = rng.triangular(low, 1.0, high, size=n) if use_activity_noise else np.ones(n)
        multiplier = np.clip(factor * noise, clip_low, clip_high)
        d = base * multiplier
        for i in range(n):
            start = 0.0
            for (p, code, lag) in preds[i]:
                if code == 0:
                    candidate = ef[p] + lag
                elif code == 1:
                    candidate = es[p] + lag
                elif code == 2:
                    candidate = ef[p] + lag - d[i]
                else:
                    candidate = es[p] + lag - d[i]
                if candidate > start:
                    start = candidate
            es[i] = start
            ef[i] = start + d[i]
        finish = float(ef.max())
        finishes[it] = finish
        sum_f += finish
        sum_f2 += finish * finish
        sum_m += multiplier
        sum_m2 += multiplier * multiplier
        sum_mf += multiplier * finish

        node = int(np.argmax(ef))
        criticality[node] += 1
        guard = 0
        while guard < n:
            guard += 1
            best = None
            for (p, code, lag) in preds[node]:
                if code == 0:
                    implied = ef[p] + lag
                elif code == 1:
                    implied = es[p] + lag
                elif code == 2:
                    implied = ef[p] + lag - d[node]
                else:
                    implied = es[p] + lag - d[node]
                if abs(implied - es[node]) < 1e-6:
                    if best is None or es[p] < es[best]:
                        best = p
            if best is None:
                break
            criticality[best] += 1
            node = best

    return {
        "finishes": finishes,
        "criticality": criticality,
        "sum_r": sum_m, "sum_r2": sum_m2, "sum_rf": sum_mf,
        "sum_f": sum_f, "sum_f2": sum_f2,
        "order": order, "base": base, "iterations": iterations,
    }


def _correlation(stats: dict) -> np.ndarray:
    n = stats["iterations"]
    sum_r, sum_r2, sum_rf = stats["sum_r"], stats["sum_r2"], stats["sum_rf"]
    sum_f, sum_f2 = stats["sum_f"], stats["sum_f2"]
    cov = sum_rf / n - (sum_r / n) * (sum_f / n)
    var_r = sum_r2 / n - (sum_r / n) ** 2
    var_f = sum_f2 / n - (sum_f / n) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.sqrt(var_r * var_f)
    return np.nan_to_num(corr)



def tornado(project: Project, calendar: WorkCalendar, candidates: list[dict],
            scale: float = 1.25) -> list[dict]:
    """One-at-a-time sensitivity: how much does the finish move if this activity runs long?

    Each candidate activity's remaining duration is scaled by `scale` on its own, the
    network is re-run, and the change in project finish is recorded. This is the classic
    tornado test and it separates activities that genuinely drive the date from activities
    that share variance with everything else.
    """
    base = remaining_durations(project)
    baseline_finish = run_cpm(project, base).duration_h
    out = []
    for row in candidates:
        activity_id = row["activity_id"]
        if activity_id not in base or base[activity_id] <= 0:
            continue
        scaled = dict(base)
        scaled[activity_id] = base[activity_id] * scale
        finish = run_cpm(project, scaled).duration_h
        out.append({
            "activity": row["activity"],
            "activity_id": activity_id,
            "planned_days": row["planned_days"],
            "criticality_index": row["criticality_index"],
            "delay_days_if_25pct_long": round((finish - baseline_finish) / calendar.hours_per_day, 2),
        })
    out.sort(key=lambda r: -r["delay_days_if_25pct_long"])
    return out

def summarise(project: Project, calendar: WorkCalendar, stats: dict,
              plan_finish: datetime, data_date: datetime) -> dict:
    origin = data_date.replace(hour=8)
    finishes = stats["finishes"]
    order = stats["order"]
    hours_per_day = calendar.hours_per_day

    def to_date(hours: float) -> str:
        """Working hours from the data date to the last working day of work."""
        days = hours / hours_per_day
        return calendar.add_workdays(origin, max(0, int(round(days)) - 1)).date().isoformat()

    percentiles = {}
    for q in (10, 50, 80, 90, 95):
        hours = _percentile(finishes, q)
        percentiles[f"P{q}"] = {"working_days": round(hours / hours_per_day, 1), "date": to_date(hours)}

    plan_hours = (calendar.workdays_between(origin, plan_finish) + 1) * hours_per_day
    p_by_plan = float((finishes <= plan_hours).mean())

    reference_dates = ["2012-10-15", "2012-11-15", "2012-12-15", "2013-01-15", "2013-02-15", "2013-03-15"]
    by_date = {}
    for text in reference_dates:
        target = datetime.fromisoformat(text)
        target_hours = (calendar.workdays_between(origin, target) + 1) * hours_per_day
        by_date[text] = round(float((finishes <= target_hours).mean()), 4)

    corr = _correlation(stats)
    criticality = stats["criticality"] / stats["iterations"]
    real_mask = np.array([not project.activities[node].is_milestone for node in order])
    ranked_sensitivity = np.argsort(-np.abs(corr))
    ranked_criticality = np.argsort(-criticality)

    top_sensitivity = []
    for i in ranked_sensitivity:
        if not real_mask[i] or stats["base"][i] <= 0:
            continue
        top_sensitivity.append({
            "activity": project.activities[order[i]].name,
            "activity_id": order[i],
            "planned_days": round(project.activities[order[i]].duration_h / hours_per_day, 1),
            "correlation_with_finish": round(float(corr[i]), 3),
            "criticality_index": round(float(criticality[i]), 3),
        })
        if len(top_sensitivity) >= 15:
            break

    top_criticality = []
    for i in ranked_criticality:
        if not real_mask[i] or stats["base"][i] <= 0:
            continue
        top_criticality.append({
            "activity": project.activities[order[i]].name,
            "activity_id": order[i],
            "planned_days": round(project.activities[order[i]].duration_h / hours_per_day, 1),
            "criticality_index": round(float(criticality[i]), 3),
            "correlation_with_finish": round(float(corr[i]), 3),
        })
        if len(top_criticality) >= 15:
            break

    deterministic = run_cpm(project, remaining_durations(project))
    summary = {
        "project": project.name,
        "data_date": data_date.date().isoformat(),
        "plan_finish": plan_finish.date().isoformat(),
        "deterministic_finish": to_date(deterministic.duration_h),
        "deterministic_working_days": round(deterministic.duration_h / hours_per_day, 1),
        "iterations": stats["iterations"],
        "seed": SEED,
        "percentiles": percentiles,
        "probability_finish_by_plan_date": round(p_by_plan, 4),
        "probability_by_reference_date": by_date,
        "p80_buffer_working_days_beyond_plan": round(
            (_percentile(finishes, 80) - plan_hours) / hours_per_day, 1),
        "mean_working_days": round(float(finishes.mean()) / hours_per_day, 1),
        "std_working_days": round(float(finishes.std()) / hours_per_day, 1),
        "top_criticality": top_criticality,
        "top_sensitivity": top_sensitivity,
    }
    return summary


def main() -> dict:
    project = load_project(DATASET, PROJECT)
    calendar = WorkCalendar(project.calendar_hours_per_day, int(project.calendar_workdays_per_week))
    calibration = load_calibration()
    real = [a for a in project.activities.values() if not a.is_milestone]
    plan_finish = max(a.target_finish for a in real if a.target_finish)

    stats = simulate(project, calendar, calibration)
    summary = summarise(project, calendar, stats, plan_finish, project.data_date)

    robustness = {}
    for label, kwargs in (
        ("both levels (headline)", {}),
        ("project factor only", {"use_activity_noise": False}),
        ("activity noise only", {"use_project_factor": False}),
    ):
        variant = simulate(project, calendar, calibration, iterations=3000, **kwargs)
        robustness[label] = {
            "P50_date": calendar.add_workdays(
                project.data_date.replace(hour=8),
                max(0, _percentile(variant["finishes"], 50) / calendar.hours_per_day - 1)).date().isoformat(),
            "P80_date": calendar.add_workdays(
                project.data_date.replace(hour=8),
                max(0, _percentile(variant["finishes"], 80) / calendar.hours_per_day - 1)).date().isoformat(),
        }
    summary["model_variants"] = robustness
    summary["model"] = {
        "project_factor_sample_size": len(calibration["project_factor_sample"]),
        "project_factor_median": calibration["project_factor_fit"]["median"],
        "project_factor_sigma_log": calibration["project_factor_fit"]["sigma_log"],
        "project_factor_cap": calibration["project_factor_fit"]["max"],
        "activity_noise_half_width": calibration["within_project_half_iqr"]["median"],
        "multiplier_clip": [0.2, 4.0],
    }

    with open("mc_finish_days.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["working_days_from_data_date"])
        for value in np.sort(stats["finishes"]):
            writer.writerow([round(float(value) / calendar.hours_per_day, 3)])

    with open("risk_summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    with open("table3_risk_summary.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["metric", "value"])
        writer.writerow(["data_date", summary["data_date"]])
        writer.writerow(["plan_finish", summary["plan_finish"]])
        writer.writerow(["deterministic_finish", summary["deterministic_finish"]])
        for key, value in summary["percentiles"].items():
            writer.writerow([f"finish_{key}", f"{value['date']} ({value['working_days']} wd)"])
        writer.writerow(["probability_finish_by_plan_date", summary["probability_finish_by_plan_date"]])
        for date, probability in summary["probability_by_reference_date"].items():
            writer.writerow([f"probability_finish_by_{date}", probability])
        writer.writerow(["p80_buffer_working_days_beyond_plan", summary["p80_buffer_working_days_beyond_plan"]])
    with open("table6_criticality.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["activity", "activity_id", "planned_days",
                                                    "criticality_index", "correlation_with_finish"])
        writer.writeheader()
        writer.writerows(summary["top_criticality"])
    candidates = summary["top_criticality"] + summary["top_sensitivity"]
    seen, unique = set(), []
    for row in candidates:
        if row["activity_id"] in seen:
            continue
        seen.add(row["activity_id"])
        unique.append(row)
    tornado_rows = tornado(project, calendar, unique[:25])
    summary["tornado"] = tornado_rows
    with open("table7_sensitivity.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["activity", "activity_id", "planned_days",
                                                    "delay_days_if_25pct_long", "criticality_index"])
        writer.writeheader()
        writer.writerows(tornado_rows)
    print(json.dumps({k: v for k, v in summary.items()
                      if k not in ("top_criticality", "top_sensitivity")}, indent=2))
    return summary


if __name__ == "__main__":
    main()
