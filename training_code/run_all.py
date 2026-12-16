#!/usr/bin/env python
"""Run the study: merge the OSSL LUCAS files, run all feature-selection x regression experiments,
and write the tables and figures of the paper.

Examples
    python run_all.py all --quick            # fast check of the whole pipeline (results/quick/)
    python run_all.py all                    # full study (results/)
    python run_all.py experiments --targets N P K --n-jobs 8
    python run_all.py summarize              # tables/figures of the main experiment
    python run_all.py country                # location / country analysis
    python run_all.py shap                   # SHAP analysis of the best model per parameter
Steps: merge -> experiments -> summarize -> country -> shap ("all" runs them in this order).
Experiments are resumable: finished jobs are skipped when the command is run again.
"""
from __future__ import annotations

import argparse
import importlib
import logging
import os
import platform
import sys
import time
from pathlib import Path

from fsml.config import FS_ORDER, INPUT_ORDER, MODEL_ORDER, TARGET_ORDER, Config

STEPS = ["merge", "experiments", "summarize", "country", "shap"]
log = logging.getLogger("run_all")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("step", choices=STEPS + ["all"], help="step to run")
    p.add_argument("--data-dir", default="data", help="folder with the OSSL CSV files (default: data)")
    p.add_argument("--out-dir", default="results", help="output folder (default: results)")
    p.add_argument("--file", action="append", metavar="KEY=NAME",
                   help="file name of one table, KEY in mir, lab, site, visnir "
                        "(e.g. --file visnir=ossl_visnir_v1.3_im.csv); may be repeated")
    p.add_argument("--quick", action="store_true",
                   help="small settings and band subsampling, to check that everything runs")
    p.add_argument("--targets", nargs="+", choices=TARGET_ORDER, help="soil parameters to model")
    p.add_argument("--inputs", nargs="+", choices=INPUT_ORDER, help="spectral inputs")
    p.add_argument("--fs", nargs="+", choices=FS_ORDER, help="feature selection methods")
    p.add_argument("--models", nargs="+", choices=MODEL_ORDER, help="regression models")
    p.add_argument("--n-jobs", type=int, help="parallel jobs (default: all CPU cores)")
    p.add_argument("--repeats", type=int, help="repetitions of the outer cross-validation (default 1)")
    p.add_argument("--folds", type=int, help="outer folds (default 5)")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING"])
    return p.parse_args(argv)


def build_config(args) -> Config:
    cfg = Config(data_dir=Path(args.data_dir), out_dir=Path(args.out_dir))
    for item in args.file or []:
        key, _, name = item.partition("=")
        if key not in cfg.files or not name:
            raise SystemExit(f"--file expects KEY=NAME with KEY in {sorted(cfg.files)}, got {item!r}")
        cfg.files[key] = name
    if args.quick:
        cfg = cfg.quick_version()
        cfg.out_dir = Path(args.out_dir) / "quick"
    if args.targets:
        cfg.targets = {t: cfg.targets[t] for t in TARGET_ORDER if t in args.targets}
    if args.inputs:
        cfg.inputs = [i for i in INPUT_ORDER if i in args.inputs]
    if args.fs:
        cfg.feature_selection = [f for f in FS_ORDER if f in args.fs]
    if args.models:
        cfg.models = [m for m in MODEL_ORDER if m in args.models]
    if args.n_jobs is not None:
        cfg.n_jobs = args.n_jobs
    if args.repeats:
        cfg.repeats = args.repeats
    if args.folds:
        cfg.outer_folds = args.folds
    return cfg


def setup_logging(cfg: Config, level: str) -> None:
    log_dir = Path(cfg.out_dir) / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=getattr(logging, level),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
                        handlers=[logging.StreamHandler(sys.stdout),
                                  logging.FileHandler(log_dir / "run_all.log", encoding="utf-8")],
                        force=True)


def write_versions(cfg: Config) -> None:
    lines = [f"python {platform.python_version()}", f"platform {platform.platform()}",
             f"cpu_count {os.cpu_count()}", f"processor {platform.processor()}"]
    for name in ["numpy", "pandas", "scipy", "sklearn", "xgboost", "torch", "shap", "matplotlib",
                 "joblib", "threadpoolctl"]:
        try:
            mod = importlib.import_module(name)
            lines.append(f"{name} {getattr(mod, '__version__', 'unknown')}")
        except Exception:  # noqa: BLE001
            lines.append(f"{name} not installed")
    try:
        import torch
        lines.append(f"cuda_available {torch.cuda.is_available()}")
    except Exception:  # noqa: BLE001
        pass
    (Path(cfg.out_dir) / "software_versions.txt").write_text("\n".join(lines) + "\n")


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = build_config(args)
    Path(cfg.out_dir).mkdir(parents=True, exist_ok=True)
    setup_logging(cfg, args.log_level)
    write_versions(cfg)
    log.info("targets %s | inputs %s | FS %s | models %s | %d folds x %d repeats%s",
             list(cfg.targets), cfg.inputs, cfg.feature_selection, cfg.models, cfg.outer_folds,
             cfg.repeats, " | QUICK MODE" if cfg.quick else "")

    from fsml import country, data, experiments, reporting, xai

    steps = STEPS if args.step == "all" else [args.step]
    for step in steps:
        t0 = time.time()
        log.info("===== %s =====", step)
        if step == "merge":
            data.prepare(cfg)
        elif step == "experiments":
            experiments.run_all(cfg)
        elif step == "summarize":
            reporting.run(cfg)
        elif step == "country":
            country.run(cfg)
        elif step == "shap":
            xai.run(cfg)
        log.info("%s finished in %.1f min", step, (time.time() - t0) / 60)
    log.info("outputs in %s", 
             Path(cfg.out_dir).resolve())


if __name__ == "__main__":
    main()
