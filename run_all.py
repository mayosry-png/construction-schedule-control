"""Run the whole analysis end to end.

    python3 fetch_data.py      # once: clones the public dataset
    python3 run_all.py         # regenerates every table, figure and JSON in the repo root

Order matters: the calibration feeds the Monte Carlo, and the figures read the tables.
The Monte Carlo is the slow step (10,000 iterations of a 1,057-activity network, about
15 seconds); everything else is a couple of seconds.
"""
from __future__ import annotations

import json
import os
import time

import calibrate_durations
import case_study
import figures
import monte_carlo
import portfolio_scan
import progress_curve
import validate_cpm
from p6_loader import DEFAULT_DATASET


def main() -> int:
    if not os.path.isdir(os.path.join(DEFAULT_DATASET, "Buildings Data")):
        print(f"dataset not found at {DEFAULT_DATASET}/Buildings Data\n"
              "run:  python3 fetch_data.py")
        return 1

    started = time.time()
    steps = [
        ("calibrate activity duration uncertainty", calibrate_durations.main),
        ("scan all schedules (portfolio)", portfolio_scan.main),
        ("validate the CPM engine", validate_cpm.main),
        ("case study: critical path and float", case_study.main),
        ("progress S-curve", progress_curve.main),
        ("Monte Carlo schedule risk", monte_carlo.main),
        ("figures", figures.main),
    ]
    for label, step in steps:
        clock = time.time()
        print(f"\n=== {label} ===")
        step()
        print(f"--- {label}: {time.time() - clock:.1f}s")

    risk = json.load(open("risk_summary.json"))
    progress = json.load(open("progress_summary.json"))
    validation = json.load(open("validation_summary.json"))
    print("\n=== headline ===")
    print(f"engine validation ({validation['validation_project']}): "
          f"{validation['conventions'][validation['best_convention']]['exact_dates']}"
          f"/{validation['conventions'][validation['best_convention']]['n']} early starts exact "
          f"under the {validation['best_convention']} week")
    print(f"progress at {progress['data_date']}: planned {progress['planned_pct_at_data_date']}%, "
          f"actual {progress['asbuilt_pct_at_data_date']}%")
    print(f"deterministic finish {risk['deterministic_finish']} vs plan {risk['plan_finish']}, "
          f"P(finish by plan) {risk['probability_finish_by_plan_date']}")
    print(f"P50 {risk['percentiles']['P50']['date']}, P80 {risk['percentiles']['P80']['date']}, "
          f"P90 {risk['percentiles']['P90']['date']}")
    print(f"\ntotal {time.time() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
