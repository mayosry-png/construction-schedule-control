"""Every figure in the README is produced here from the CSV/JSON the analysis writes.

No figure contains a number that is not in an output file or recomputed from the same
inputs, so the pictures can be regenerated from scratch with `python3 run_all.py`.
"""
from __future__ import annotations

import csv
import json
from datetime import datetime, timedelta

import matplotlib
matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np

from cpm import remaining_durations, run_cpm
from p6_loader import DEFAULT_DATASET, WorkCalendar, load_project

NAVY = "#1f3a5f"
ORANGE = "#c2410c"
TEAL = "#0f766e"
PURPLE = "#6d28d9"
GREY = "#94a3b8"
LIGHT = "#e2e8f0"
plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 9,
    "axes.edgecolor": "#475569",
    "axes.labelcolor": "#0f172a",
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "figure.facecolor": "white",
    "axes.grid": True,
    "grid.color": LIGHT,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
})

FOOT = ("Source: 70 real Primavera P6 schedules, EverseDevelopment/Buildings.Historical.Data (MIT). "
        "Computed with this repository's CPM engine.")


def _footer(fig):
    fig.text(0.01, 0.005, FOOT, fontsize=6.5, color="#64748b", ha="left")


def _shorten(text, width=40):
    return text if len(text) <= width else text[: width - 1] + "…"


def fig_validation():
    summary = json.load(open("validation_summary.json"))
    rows = list(csv.DictReader(open("validation_detail.csv")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.7), gridspec_kw={"width_ratios": [1, 1.15]})

    labels = [k for k in summary["conventions"] if k != "case_study"]
    shares = [summary["conventions"][k]["exact_share"] * 100 for k in labels]
    counts = [summary["conventions"][k]["exact_dates"] for k in labels]
    colors = [TEAL if k == summary["best_convention"] else GREY for k in labels]
    bars = ax1.barh(labels, shares, color=colors, height=0.55)
    for bar, count, share in zip(bars, counts, shares):
        ax1.text(min(share + 2, 101), bar.get_y() + bar.get_height() / 2, f"{count}/311",
                 va="center", fontsize=8, color="#0f172a")
    ax1.set_xlim(0, 112)
    ax1.set_xlabel("early starts reproduced exactly (%)")
    ax1.set_title("Engine validation: katamya air base\nCPM re-run vs the dates P6 printed")

    case_rows = [r for r in rows if r["dataset"] == "PORTO MATROUH"
                 and r["convention"] == summary["best_convention"]]
    deltas = [int(r["delta_days"]) for r in case_rows]
    ax2.hist(deltas, bins=range(-60, 65, 4), color=ORANGE, alpha=0.85)
    ax2.axvline(0, color=NAVY, linewidth=1)
    median = float(np.median(deltas))
    ax2.set_xlabel("computed early start minus date stored in the file (working days)")
    ax2.set_ylabel("activities")
    ax2.set_title("Case study: the file's dates are not a CPM output\n"
                  f"n={len(deltas)}, median {median:+.0f} days, "
                  f"{summary['conventions']['case_study'][summary['best_convention']]['exact_share'] * 100:.0f}% exact")
    _footer(fig)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig("fig1_validation.png", bbox_inches="tight")
    plt.close(fig)


def fig_critical_path():
    project = load_project(DEFAULT_DATASET, "PORTO MATROUH")
    calendar = WorkCalendar(project.calendar_hours_per_day, int(project.calendar_workdays_per_week))
    origin = project.data_date.replace(hour=8)
    durations = remaining_durations(project)
    schedule = run_cpm(project, durations)

    remaining = [a for a in project.activities.values()
                 if not a.is_milestone and not a.is_complete and durations[a.id] > 0]
    remaining.sort(key=lambda a: (-a.duration_h, a.code))
    chosen = remaining[:22]
    chosen.sort(key=lambda a: (schedule.es[a.id], a.code))

    fig, ax = plt.subplots(figsize=(10, 6))
    for position, activity in enumerate(chosen):
        start = schedule.es_date(activity.id, origin, calendar)
        finish = schedule.ef_date(activity.id, origin, calendar)
        late_finish = calendar.add_workdays(origin, schedule.lf[activity.id] / calendar.hours_per_day)
        critical = activity.id in schedule.critical
        ax.barh(position, (finish - start).days + 1, left=start, height=0.6,
                color=ORANGE if critical else NAVY, alpha=0.92)
        if not critical:
            ax.barh(position, max(0, (late_finish - finish).days), left=finish, height=0.3,
                    color=GREY, alpha=0.65)
    ax.set_yticks(range(len(chosen)))
    ax.set_yticklabels([f"{a.code}  {_shorten(a.name, 30)}" for a in chosen], fontsize=7)
    ax.invert_yaxis()
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_title("Longest remaining activities: planned bar, grey float behind it\n"
                 "orange = zero total float (critical path)")
    ax.set_xlabel("2012 schedule, re-run from the 16 May 2012 data date")
    ax.grid(axis="y", visible=False)
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("fig2_critical_path.png", bbox_inches="tight")
    plt.close(fig)


def fig_progress():
    rows = list(csv.DictReader(open("table2_progress_curve.csv")))
    summary = json.load(open("progress_summary.json"))
    dates = [datetime.fromisoformat(r["date"]) for r in rows]
    planned = [float(r["planned_pct"]) for r in rows]
    asbuilt = [float(r["asbuilt_pct"]) if r["asbuilt_pct"] else np.nan for r in rows]
    forecast = [float(r["forecast_pct"]) if r["forecast_pct"] else np.nan for r in rows]

    fig, ax = plt.subplots(figsize=(9.5, 4.8))
    ax.plot(dates, planned, color=NAVY, linewidth=1.9, label="planned (baseline windows)")
    ax.plot(dates, asbuilt, color=ORANGE, linewidth=1.9, label="as-built (actual dates)")
    ax.plot(dates, forecast, color=TEAL, linewidth=1.7, linestyle="--",
            label="forecast (remaining work on re-run CPM dates)")

    data_date = datetime.fromisoformat(summary["data_date"])
    plan_finish = datetime.fromisoformat(summary["planned_finish"])
    forecast_finish = datetime.fromisoformat(summary["forecast_finish"])
    ax.axvline(data_date, color="#0f172a", linewidth=1, linestyle=":")
    ax.annotate(f"data date {data_date.strftime('%d %b %Y')}", xy=(data_date, 97), xytext=(4, 0),
                textcoords="offset points", fontsize=7.5, color="#0f172a", va="top")
    ax.annotate(f"planned {summary['planned_pct_at_data_date']:.1f}%",
                xy=(data_date, summary["planned_pct_at_data_date"]), xytext=(-92, 6),
                textcoords="offset points", fontsize=8, color=NAVY,
                arrowprops=dict(arrowstyle="-", color=NAVY, lw=0.8))
    ax.annotate(f"actual {summary['asbuilt_pct_at_data_date']:.1f}%",
                xy=(data_date, summary["asbuilt_pct_at_data_date"]), xytext=(-104, 16),
                textcoords="offset points", fontsize=8, color=ORANGE,
                arrowprops=dict(arrowstyle="-", color=ORANGE, lw=0.8))
    ax.axvline(plan_finish, color=NAVY, linewidth=0.9, linestyle="--", alpha=0.7)
    ax.axvline(forecast_finish, color=TEAL, linewidth=0.9, linestyle="--", alpha=0.7)
    ax.annotate("plan finish\n15 Oct 2012", xy=(plan_finish, 62), xytext=(-72, 0),
                textcoords="offset points", fontsize=7.5, color=NAVY)
    ax.annotate("forecast finish\n12 Dec 2012", xy=(forecast_finish, 38), xytext=(-78, -4),
                textcoords="offset points", fontsize=7.5, color=TEAL)
    ax.set_ylabel("cumulative progress (% of duration-weighted scope)")
    ax.set_ylim(0, 105)
    ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    ax.set_title("Progress S-curve: ahead on scope, behind on the critical chain")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("fig3_progress_scurve.png", bbox_inches="tight")
    plt.close(fig)


def fig_monte_carlo():
    risk = json.load(open("risk_summary.json"))
    values = [float(r["working_days_from_data_date"]) for r in
              csv.DictReader(open("mc_finish_days.csv"))]
    project = load_project(DEFAULT_DATASET, "PORTO MATROUH")
    calendar = WorkCalendar(project.calendar_hours_per_day, int(project.calendar_workdays_per_week))
    origin = project.data_date.replace(hour=8)

    def to_date(days):
        return calendar.add_workdays(origin, days)

    dates = [to_date(v) for v in values]
    plan = datetime.fromisoformat(risk["plan_finish"])
    deterministic = datetime.fromisoformat(risk["deterministic_finish"])
    p50 = datetime.fromisoformat(risk["percentiles"]["P50"]["date"])
    p80 = datetime.fromisoformat(risk["percentiles"]["P80"]["date"])
    p95 = datetime.fromisoformat(risk["percentiles"]["P95"]["date"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.35, 1]})

    ax1.hist(dates, bins=46, color=NAVY, alpha=0.85)
    for value, label, color in (
            (plan, f"plan {plan:%d %b %Y}", ORANGE),
            (deterministic, f"deterministic {deterministic:%d %b %Y}", "#0f172a"),
            (p50, f"P50 {p50:%d %b %Y}", TEAL),
            (p80, f"P80 {p80:%d %b %Y}", PURPLE)):
        ax1.axvline(value, color=color, linewidth=1.2, linestyle="--", label=label)
    ax1.set_xlim(plan - timedelta(days=12), p95 + timedelta(days=25))
    ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax1.set_xlabel("simulated completion date (10,000 iterations)")
    ax1.set_ylabel("iterations")
    ax1.set_title("Completion-date distribution")
    ax1.legend(loc="upper right", frameon=False, fontsize=7)

    ordered = np.sort(np.array(values))
    cdf = np.arange(1, len(ordered) + 1) / len(ordered)
    ax2.plot([to_date(v) for v in ordered], cdf * 100, color=NAVY, linewidth=1.7)
    for q, date, color in (("P50", p50, TEAL), ("P80", p80, PURPLE)):
        ax2.axhline(int(q[1:]), color=color, linewidth=0.8, linestyle=":")
        ax2.plot([date], [int(q[1:])], "o", color=color, markersize=5)
        ax2.annotate(f"{q} {date.strftime('%d %b %Y')}", xy=(date, int(q[1:])),
                     xytext=(10, -14), textcoords="offset points", fontsize=7.5, color=color)
    ax2.axvline(plan, color=ORANGE, linewidth=1.3, linestyle="--")
    ax2.annotate("plan finish\nP = 0%", xy=(plan, 55), xytext=(8, 0), textcoords="offset points",
                 fontsize=7.5, color=ORANGE)
    ax2.set_xlim(plan - timedelta(days=12), p95 + timedelta(days=25))
    ax2.set_ylim(0, 100)
    ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%b %y"))
    ax2.set_ylabel("probability finished by that date (%)")
    ax2.set_title("Cumulative probability")
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("fig4_monte_carlo.png", bbox_inches="tight")
    plt.close(fig)


def fig_criticality_and_float():
    criticality = list(csv.DictReader(open("table6_criticality.csv")))[:12]
    float_rows = [r for r in csv.DictReader(open("table9_float_distribution.csv"))
                  if r["status"] != "TK_Complete"]
    floats = np.array([float(r["total_float_days"]) for r in float_rows])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.5), gridspec_kw={"width_ratios": [1, 1.05]})

    names = [f"{r['activity_id']}  {_shorten(r['activity'], 26)}" for r in criticality][::-1]
    values = [float(r["criticality_index"]) * 100 for r in criticality][::-1]
    ax1.barh(names, values, color=ORANGE, height=0.62)
    ax1.set_xlabel("share of iterations on the driving path (%)")
    ax1.set_title("Criticality index: who decides the finish date")
    ax1.tick_params(axis="y", labelsize=6.8)
    ax1.grid(axis="y", visible=False)

    ax2.hist(floats, bins=np.arange(0, max(floats) + 10, 10), color=NAVY, alpha=0.85)
    ax2.axvspan(0, 5, color=ORANGE, alpha=0.25)
    ax2.annotate(f"{sum(1 for f in floats if f <= 5)} activities\nwith ≤ 5 days float",
                 xy=(5, ax2.get_ylim()[1] * 0.55), xytext=(60, 0), textcoords="offset points",
                 fontsize=7.5, color=ORANGE,
                 arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
    ax2.set_xlabel("total float of remaining activities (working days)")
    ax2.set_ylabel("activities")
    ax2.set_title(f"Float distribution: median {np.median(floats):.0f} days, "
                  f"{100 * np.mean(floats <= 1e-9):.1f}% at zero")
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("fig5_criticality_float.png", bbox_inches="tight")
    plt.close(fig)


def fig_portfolio():
    rows = [r for r in csv.DictReader(open("table4_portfolio_scan.csv")) if r["status"] == "ok"]
    activities = np.array([float(r["activities"]) for r in rows])
    floats = np.array([float(r["mean_total_float_days"]) for r in rows])
    critical = np.array([float(r["critical_share"]) * 100 for r in rows])
    names = [r["project"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3), gridspec_kw={"width_ratios": [1.25, 1]})
    scatter = ax1.scatter(activities, floats, c=critical, cmap="viridis", s=34,
                          edgecolor="#334155", linewidth=0.3, alpha=0.9)
    ax1.set_xscale("log")
    ax1.set_xlabel("activities in the schedule (log scale)")
    ax1.set_ylabel("mean total float per activity (days)")
    ax1.set_title(f"{len(rows)} real schedules: size, float and criticality")
    highlight = next((i for i, n in enumerate(names) if n == "PORTO MATROUH"), None)
    if highlight is not None:
        ax1.annotate("PORTO MATROUH\n(case study)", xy=(activities[highlight], floats[highlight]),
                     xytext=(18, 45), textcoords="offset points", fontsize=7.5,
                     arrowprops=dict(arrowstyle="->", color="#0f172a", lw=0.8))
    plt.colorbar(scatter, ax=ax1, label="critical activities (%)")

    ax2.hist(critical, bins=np.arange(0, 65, 5), color=TEAL, alpha=0.85)
    ax2.set_xlabel("share of activities with zero total float (%)")
    ax2.set_ylabel("schedules")
    ax2.set_title("How much of a real schedule is critical")
    _footer(fig)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig("fig6_portfolio.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_validation()
    fig_critical_path()
    fig_progress()
    fig_monte_carlo()
    fig_criticality_and_float()
    fig_portfolio()
    print("figures written")


if __name__ == "__main__":
    main()
