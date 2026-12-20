"""LiteIoT IDS: one command line for every step.

  python main.py prepare --data "C:\\Users\\you\\Downloads\\IOT"   # step 1: make the sample
  python main.py train                 # steps 2-4 + 6: features, teacher, student, router export
  python main.py baselines             # step 5: the 9 comparison models
  python main.py cv                    # 10-fold cross-validation + Wilcoxon tests
  python main.py ablation              # remove one part at a time
  python main.py report                # one RESULTS.md with all tables + figures
  python main.py all --data "<path>"   # everything above in order
  python main.py demo                  # use the SAVED models, no training
  python main.py demo --levels 8 --csv some.csv --rows 10000   # label a CSV

Add --levels 8 to run only one level, --quick for a fast test run.
"""
# On Windows, PyTorch must be imported before pandas/scikit-learn, otherwise it
# can fail with "WinError 1114 ... c10.dll". So it goes first.
import torch  # noqa: F401

import argparse
import sys
from pathlib import Path

from liteiot import config


def main(argv=None):
    p = argparse.ArgumentParser(description="LiteIoT IDS: tiny IoT attack detector for routers")
    p.add_argument("command", choices=["prepare", "train", "baselines", "cv", "ablation", "report",
                                       "all", "demo"])
    p.add_argument("--csv", type=Path, help="demo: a CICIoT2023 CSV file to label with the saved model")
    p.add_argument("--rows", type=int, help="demo: only read the first N rows of --csv")
    p.add_argument("--data", type=Path, default=config.DATA_SOURCE,
                   help="CICIoT2023 CSV folder or zip (default: the folder this project is in)")
    p.add_argument("--rows-per-label", type=int, default=config.ROWS_PER_LABEL)
    p.add_argument("--levels", type=int, nargs="+", default=list(config.LEVELS), choices=[2, 8, 34])
    p.add_argument("--folds", type=int, default=config.CV_FOLDS)
    p.add_argument("--quick", action="store_true", help="few trees/epochs, for a fast test run")
    p.add_argument("--skip-knn", action="store_true", help="KNN is slow to predict; skip it")
    a = p.parse_args(argv)

    from liteiot import pipeline
    from liteiot.data import build_sample

    config.make_dirs()
    cmd = a.command
    if cmd == "demo":
        for lv in a.levels:
            pipeline.demo(lv, csv=a.csv, n_rows=a.rows)
        return
    if cmd in ("prepare", "all"):
        build_sample(a.data, a.rows_per_label)
        for f in config.RESULT_DIR.glob("feature_importance_level*.csv"):
            f.unlink()  # new sample -> rank features again
    if cmd in ("train", "all"):
        for lv in a.levels:
            pipeline.train_teacher_student(lv, quick=a.quick)
    if cmd in ("baselines", "all"):
        for lv in a.levels:
            pipeline.run_baselines(lv, quick=a.quick, skip=("KNN",) if a.skip_knn else ())
    if cmd in ("ablation", "all"):
        for lv in a.levels:
            pipeline.ablation(lv, quick=a.quick)
    if cmd in ("cv", "all"):
        for lv in a.levels:
            pipeline.cross_validate(lv, folds=a.folds, quick=a.quick)
    if cmd in ("report", "train", "baselines", "cv", "ablation", "all"):
        pipeline.summary_table()


if __name__ == "__main__":
    sys.exit(main())
