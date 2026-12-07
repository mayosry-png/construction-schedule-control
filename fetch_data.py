"""Download the public dataset this analysis is built on.

Dataset : EverseDevelopment/Buildings.Historical.Data
Contents: 70 construction project schedules exported from Primavera P6 as CSV
          (TASK, TASKPRED, TASKRSRC, PROJECT, CALENDAR, ...)
Licence : MIT
URL     : https://github.com/EverseDevelopment/Buildings.Historical.Data

The full working tree is about 250 MB. `--sparse` fetches only the two projects used for
the engine validation and the case study (about 700 KB); that is enough for
validate_cpm.py, case_study.py, progress_curve.py, monte_carlo.py and figures.py, but
calibrate_durations.py and portfolio_scan.py need every project.
"""
from __future__ import annotations

import argparse
import os
import subprocess

DATASET_URL = "https://github.com/EverseDevelopment/Buildings.Historical.Data.git"
DEFAULT_TARGET = os.environ.get("P6_DATASET", "buildings-historical-data")
SPARSE_PROJECTS = ["Buildings Data/PORTO MATROUH", "Buildings Data/katamya air base"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default=DEFAULT_TARGET,
                        help=f"where to clone the dataset (default: {DEFAULT_TARGET})")
    parser.add_argument("--sparse", action="store_true",
                        help="fetch only the two projects used by the case study")
    args = parser.parse_args()

    if os.path.isdir(os.path.join(args.target, "Buildings Data")):
        print(f"dataset already present at {args.target}")
        return 0

    command = ["git", "clone", "--depth", "1"]
    if args.sparse:
        command += ["--filter=blob:none", "--sparse"]
    command += [DATASET_URL, args.target]
    print(" ".join(command))
    subprocess.run(command, check=True)

    if args.sparse:
        subprocess.run(["git", "-C", args.target, "sparse-checkout", "set", *SPARSE_PROJECTS],
                       check=True)

    projects = os.listdir(os.path.join(args.target, "Buildings Data"))
    print(f"dataset ready at {args.target}: {len(projects)} project folders")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
