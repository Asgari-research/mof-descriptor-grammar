#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Descriptors Before Algorithms: representation-centric audit of MOF adsorption ML
===============================================================================

Public reproducibility script for a descriptor/model factorial benchmark on
MOF adsorption data. The script is restart-safe and writes auditable outputs for
manuscript figures, tables, quality-control summaries, predictions, and
candidate shortlists.

Workflow overview
-----------------
1. Discover the expected CSV files in the input directory.
2. Audit the input files and validate joins.
3. Build a matched adsorption cohort from adsorption targets, geometric
   descriptors, topology labels, and optional cluster annotations.
4. Define descriptor families: compact geometry, full geometry, topology only,
   compact geometry plus topology, full geometry plus topology, and
   redundancy-reduced geometry.
5. Run a controlled descriptor x model x target x split x seed benchmark.
6. Save job-level checkpoints so interrupted runs can be resumed.
7. Compute prediction metrics, screening metrics, ranking-stability metrics,
   variance decompositions, bootstrap confidence intervals, descriptor-model
   interaction summaries, and quality-control tables.
8. Export manuscript/SI-ready figures, tables, and source data.

Typical commands
----------------
Smoke test:
  python mof_representation_audit_pipeline.py --smoke-test --n-jobs 1

Development run:
  python mof_representation_audit_pipeline.py --fast-test --n-jobs 2

Full run:
  python mof_representation_audit_pipeline.py --run-full --n-jobs 2

Expected input files
--------------------
Place these files in the input directory or pass --input-dir:
  clean_data.csv
  geometric_properties.csv
  all_topology_lists.csv
  geo-clusters.csv
  mc-clusters.csv
  func-clusters.csv
  flig-clusters.csv

Raw data are not bundled with this repository. Obtain them from the original
public data sources and keep their provenance in the project record.
"""

from __future__ import annotations

# =============================================================================
# EARLY STARTUP BLOCK (runs before heavy scientific imports)
# =============================================================================
# Why this block exists:
# On desktop Python environments, if scientific imports are slow, broken, or silently hang,
# the original script may appear to do "nothing" before logging is configured.
# This block prints immediately, provides --help without importing numpy/sklearn,
# and offers a lightweight --check-startup mode for diagnosing path/environment
# issues. It also limits BLAS/OpenMP thread oversubscription before numpy loads.

import os as _early_os
import sys as _early_sys
from pathlib import Path as _EarlyPath
import time as _early_time
import atexit as _early_atexit
import traceback as _early_traceback
try:
    import faulthandler as _early_faulthandler
except Exception:
    _early_faulthandler = None

_EARLY_TRACE_PATH = _EarlyPath(__file__).resolve().with_name("mof_pipeline_v8_publication_lite_quiet_trace.txt")
_EARLY_FAULT_HANDLE = None

def _raw_trace(message: str) -> None:
    """Always print and append to a startup trace file before normal logging exists."""
    stamp = _early_time.strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    try:
        print(line, flush=True)
    except Exception:
        pass
    try:
        with open(_EARLY_TRACE_PATH, "a", encoding="utf-8") as _fh:
            _fh.write(line + "\n")
    except Exception:
        pass

def _early_excepthook(exc_type, exc, tb):
    _raw_trace("UNCAUGHT EXCEPTION BEFORE/OUTSIDE LOGGING: " + repr(exc))
    try:
        with open(_EARLY_TRACE_PATH, "a", encoding="utf-8") as _fh:
            _early_traceback.print_exception(exc_type, exc, tb, file=_fh)
    except Exception:
        pass

_early_sys.excepthook = _early_excepthook

def _early_exit_note() -> None:
    _raw_trace("Python process is exiting normally or after SystemExit.")

_early_atexit.register(_early_exit_note)

if _early_faulthandler is not None:
    try:
        _EARLY_FAULT_HANDLE = open(_EARLY_TRACE_PATH, "a", encoding="utf-8")
        _early_faulthandler.enable(file=_EARLY_FAULT_HANDLE, all_threads=True)
    except Exception:
        pass

_raw_trace("EARLY TRACE INITIALISED. Script has reached the first diagnostic block.")

# Avoid accidental massive thread oversubscription in numpy/scipy/sklearn imports
# and model fitting. Model parallelism can be controlled with --n-jobs.
for _var in [
    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS",
]:
    _early_os.environ.setdefault(_var, "1")

_EARLY_HELP = r"""
Descriptors Before Algorithms: ARC-MOF representation audit pipeline

Common commands
---------------
Smoke test:
  python mof_representation_audit_pipeline.py --smoke-test --n-jobs 1

Fast test:
  python mof_representation_audit_pipeline.py --fast-test --n-jobs 2

Full run:
  python mof_representation_audit_pipeline.py --run-full --n-jobs 2

Startup/environment check only:
  python mof_representation_audit_pipeline.py --check-startup

Important options
-----------------
  --input-dir PATH              Folder containing CSV input files. Default: folder containing this .py file.
  --output-dir PATH             Output folder. Default: ./mof_descriptor_audit_outputs
  --n-jobs N                    CPU jobs for compatible models. Default: 2. Use 1 for safest; 0 = automatic.
  --smoke-test                  Tiny end-to-end check.
  --fast-test                   Smaller but useful development benchmark.
  --run-full                    Expanded benchmark.
  --max-rows N                  Optional row cap for development.
  --force-rebuild-data          Rebuild processed cohort/metadata.
  --force-rerun-models          Rerun model jobs even if checkpoints exist.
  --save-models                 Save fitted model pipelines; uses more disk space.
  --enable-lightgbm             Use LightGBM when available. Default: enabled in this public release.
  --disable-lightgbm            Disable LightGBM and use sklearn HistGradientBoosting fallback.
  --permutation-importance      Optional slower feature-importance analysis.
  --import-diagnostics          Print import-by-import startup diagnostics.
  --min-topology-frequency N    Minimum topology frequency for rare category handling.
  --corr-threshold FLOAT        Correlation threshold for redundancy pruning.
  --test-size FLOAT             Test-set fraction.
  --topk-fracs TEXT             Example: 0.01,0.05,0.10
  --exclude-direct-linear       Disable Ridge/ElasticNet if the local BLAS/LAPACK stack is unstable.
  --bootstrap-repeats N         Bootstrap repeats for CI tables. Default: 500.
  --near-constant-threshold X   Fraction threshold for near-constant feature QC. Default: 0.999.
  --only-descriptors TEXT       Comma-separated descriptor families for a justified slice.
  --only-models TEXT            Comma-separated model names for a justified slice.
  --only-splits TEXT            Comma-separated split names for a justified slice.
  --only-targets TEXT           Comma-separated target short names or exact target columns.
  --only-seeds TEXT             Comma-separated split seeds.
"""

if any(_arg in ("-h", "--help") for _arg in _early_sys.argv[1:]):
    print(_EARLY_HELP, flush=True)
    _early_sys.exit(0)

if "--check-startup" in _early_sys.argv[1:]:
    print("STARTUP CHECK OK", flush=True)
    print(f"Python executable: {_early_sys.executable}", flush=True)
    print(f"Python version: {_early_sys.version.split()[0]}", flush=True)
    print(f"Current working directory: {_early_os.getcwd()}", flush=True)
    print(f"Script path: {_EarlyPath(__file__).resolve()}", flush=True)
    print(f"Script size: {_EarlyPath(__file__).stat().st_size:,} bytes", flush=True)
    print("CSV files seen in this folder:", flush=True)
    for _p in sorted(_EarlyPath(__file__).resolve().parent.glob("*.csv")):
        print(f"  - {_p.name} ({_p.stat().st_size:,} bytes)", flush=True)
    _early_sys.exit(0)

if "--quiet-startup" not in _early_sys.argv[1:]:
    _raw_trace("[startup] MOF descriptor audit script has started.")
    _raw_trace("[startup] Loading scientific Python libraries; this may take a little time on Windows...")

_IMPORT_DIAGNOSTICS = "--import-diagnostics" in _early_sys.argv[1:] or "--verbose-startup" in _early_sys.argv[1:]

def _startup_note(message: str) -> None:
    """Print early import progress so binary-import failures are easy to locate."""
    if _IMPORT_DIAGNOSTICS or "--quiet-startup" not in _early_sys.argv[1:]:
        _raw_trace(f"[startup] {message}")

_raw_trace("ABOUT TO IMPORT standard library block.")
import argparse
import gc
import hashlib
import json
import logging
import math
import os
import pickle
import platform
import re
import shutil
import sys
import time
import traceback
import warnings
from dataclasses import dataclass, asdict
from datetime import datetime
from itertools import product, combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

_startup_note("Standard-library imports OK.")
_startup_note("ABOUT TO IMPORT numpy.")
import numpy as np
_startup_note(f"numpy import OK ({np.__version__}).")
_startup_note("ABOUT TO IMPORT pandas.")
import pandas as pd
_startup_note(f"pandas import OK ({pd.__version__}).")
_startup_note("ABOUT TO IMPORT matplotlib.")

# Matplotlib is used directly rather than seaborn to keep the script lightweight
# and easy to run in most scientific Python environments.
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
_startup_note("matplotlib import OK; Agg backend selected.")

_startup_note("ABOUT TO IMPORT scikit-learn components.")
# Scikit-learn components. Optional imports are handled later.
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import ElasticNet, Ridge, SGDRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, GroupShuffleSplit
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.tree import DecisionTreeRegressor
from sklearn.inspection import permutation_importance
_startup_note("scikit-learn imports OK.")

try:
    _startup_note("ABOUT TO IMPORT scipy.stats.")
    from scipy.stats import spearmanr, kendalltau
    _startup_note("scipy.stats import OK.")
except Exception as _exc:  # pragma: no cover
    spearmanr = None
    kendalltau = None
    _startup_note(f"WARNING: scipy.stats import failed; rank correlations will be limited: {_exc}")

try:
    _startup_note("ABOUT TO IMPORT joblib.")
    import joblib
    _startup_note("joblib import OK.")
except Exception as _exc:  # pragma: no cover
    joblib = None
    _startup_note(f"WARNING: joblib import failed; pickle-only saving will be used: {_exc}")

try:
    _startup_note("ABOUT TO IMPORT statsmodels.formula.api.")
    import statsmodels.formula.api as smf
    _startup_note("statsmodels import OK.")
except Exception as _exc:  # pragma: no cover
    smf = None
    _startup_note(f"WARNING: statsmodels import failed; fallback variance decomposition will be used: {_exc}")

# Important Compiled-package safety note:
# LightGBM is useful but it is a compiled package. On some desktop/conda setups,
# importing it can terminate Python without a normal traceback if OpenMP/DLL files
# conflict. Therefore v4 does NOT import LightGBM at startup. This public release enables LightGBM by default. Use
# --disable-lightgbm if the local Windows/OpenMP stack is unstable; without it,
# the script uses sklearn HistGradientBoosting as the boosting baseline.
LGBMRegressor = None
LIGHTGBM_AVAILABLE = False

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
# Keep logs readable during large factorial runs. These warnings are expected
# for constant predictions from Dummy/degenerate baselines when Spearman rho is
# undefined, and do not indicate failed jobs.
try:
    from scipy.stats import ConstantInputWarning as _ScipyConstantInputWarning
    warnings.filterwarnings("ignore", category=_ScipyConstantInputWarning)
except Exception:
    warnings.filterwarnings("ignore", message="An input array is constant.*")
warnings.filterwarnings("ignore", message="Found Intel OpenMP.*")
_startup_note("Scientific imports completed; entering pipeline setup.")


# =============================================================================
# Configuration data classes
# =============================================================================

@dataclass
class PipelineConfig:
    """Runtime configuration for the benchmark pipeline."""

    project_name: str = "mof_descriptor_representation_audit"
    random_state: int = 42
    n_jobs: int = 2  # Public release: use 2 CPU jobs unless overridden.
    fast_test: bool = False
    run_full: bool = False
    smoke_test: bool = False
    force_rebuild_data: bool = False
    force_rerun_models: bool = False
    save_models: bool = False
    max_rows: Optional[int] = None
    min_topology_frequency: int = 50
    corr_threshold: float = 0.95
    test_size: float = 0.20
    topk_fracs: Tuple[float, ...] = (0.01, 0.05, 0.10)
    permutation_importance: bool = False
    enable_lightgbm: bool = True
    include_direct_linear: bool = True
    exclude_models: Tuple[str, ...] = ()
    permutation_max_features: int = 30
    permutation_repeats: int = 3
    dpi: int = 300
    figure_data_always: bool = True
    bootstrap_repeats: int = 500
    bootstrap_seed: int = 123
    near_constant_threshold: float = 0.999
    only_descriptors: Tuple[str, ...] = ()
    only_models: Tuple[str, ...] = ()
    only_splits: Tuple[str, ...] = ()
    only_targets: Tuple[str, ...] = ()
    only_seeds: Tuple[int, ...] = ()


# =============================================================================
# Global constants: target names, feature names, and expected files
# =============================================================================

EXPECTED_FILES = {
    "clean": "clean_data.csv",
    "geometry": "geometric_properties.csv",
    "topology": "all_topology_lists.csv",
    "geo_clusters": "geo-clusters.csv",
    "mc_clusters": "mc-clusters.csv",
    "func_clusters": "func-clusters.csv",
    "flig_clusters": "flig-clusters.csv",
}

TARGET_COLUMNS = [
    "uptake(mmol/g) CO2 at 0.015 bar",
    "uptake(mmol/g) CO2 at 0.15 bar",
    "uptake(mmol/g) methane at 5.8 bar",
    "uptake(mmol/g) methane at 65 bar",
]

TARGET_SHORT_NAMES = {
    "uptake(mmol/g) CO2 at 0.015 bar": "CO2_0p015bar",
    "uptake(mmol/g) CO2 at 0.15 bar": "CO2_0p15bar",
    "uptake(mmol/g) methane at 5.8 bar": "CH4_5p8bar",
    "uptake(mmol/g) methane at 65 bar": "CH4_65bar",
}

COMPACT_GEOMETRY_CANDIDATES = [
    "Density", "ASA", "AVA", "AVAf", "Df", "Di"
]

# These are the geometric columns present in the clean_data.csv and
# geometric_properties.csv. The script also discovers numeric geometry columns
# automatically so it remains robust to future ARC-MOF exports.
KNOWN_GEOMETRY_COLUMNS = [
    "UC_volume", "Density", "ASA", "vASA", "gASA", "NASA", "gNASA", "vNASA",
    "AVA", "AVAf", "AVAg", "NAVA", "NAVAf", "NAVAg", "POAVA", "POAVAf",
    "POAVAg", "NPOAVA", "NPOAVAf", "NPOAVAg", "Di", "Df", "Dif"
]

CLUSTER_COLUMN_MAP = {
    "geo_clusters": "geo_cluster",
    "mc_clusters": "mc_cluster",
    "func_clusters": "func_cluster",
    "flig_clusters": "flig_cluster",
}


# =============================================================================
# Basic utilities: paths, logging, saving, and safe names
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Restart-safe ARC-MOF descriptor/model representation audit pipeline."
    )
    parser.add_argument("--input-dir", type=str, default=None,
                        help="Folder containing CSV files. Default: folder containing this .py file.")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output folder. Default: ./mof_descriptor_audit_outputs")
    parser.add_argument("--n-jobs", type=int, default=2,
                        help="Number of CPU jobs for compatible models. Default is 2 in the public release; use 1 for safest single-core runs; use 0 for automatic.")
    parser.add_argument("--fast-test", action="store_true",
                        help="Run a quick but still broad test on a smaller subset and fewer jobs.")
    parser.add_argument("--smoke-test", action="store_true",
                        help="Run the smallest possible end-to-end test: 1 target, 2 descriptors, 2 models, random split only.")
    parser.add_argument("--run-full", action="store_true",
                        help="Use expanded seeds, split types, and model panel.")
    parser.add_argument("--max-rows", type=int, default=None,
                        help="Optional maximum number of rows for development runs.")
    parser.add_argument("--force-rebuild-data", action="store_true",
                        help="Rebuild processed cohort and descriptor metadata even if cached files exist.")
    parser.add_argument("--force-rerun-models", action="store_true",
                        help="Rerun model jobs even if job result files already exist.")
    parser.add_argument("--save-models", action="store_true",
                        help="Save fitted model pipelines for each job. This may use substantial disk space.")
    parser.add_argument("--enable-lightgbm", dest="enable_lightgbm", action="store_true", default=True,
                        help="Use LightGBM when available. Default is ON in the public release.")
    parser.add_argument("--disable-lightgbm", dest="enable_lightgbm", action="store_false",
                        help="Disable LightGBM and use sklearn HistGradientBoosting fallback.")
    parser.add_argument("--include-direct-linear", dest="include_direct_linear", action="store_true", default=True,
                        help="Include direct linear-algebra estimators Ridge and ElasticNet. Default is ON in the public release.")
    parser.add_argument("--exclude-direct-linear", dest="include_direct_linear", action="store_false",
                        help="Disable Ridge/ElasticNet if the local BLAS/LAPACK stack is unstable; the regularised SGD linear baseline remains included.")
    parser.add_argument("--exclude-models", type=str, default="",
                        help="Comma-separated list of model names to exclude from execution, e.g. Ridge,ElasticNet,KNN. Useful for crash isolation without editing the file.")
    parser.add_argument("--import-diagnostics", action="store_true",
                        help="Print detailed startup import diagnostics. Parsed early before heavy imports.")
    parser.add_argument("--verbose-startup", action="store_true",
                        help="Alias for --import-diagnostics.")
    parser.add_argument("--quiet-startup", action="store_true",
                        help="Suppress early startup prints.")
    parser.add_argument("--permutation-importance", action="store_true",
                        help="Compute optional permutation importance for selected jobs.")
    parser.add_argument("--min-topology-frequency", type=int, default=50,
                        help="Minimum topology frequency passed to OneHotEncoder for rare-category grouping when supported.")
    parser.add_argument("--corr-threshold", type=float, default=0.95,
                        help="Absolute Spearman correlation threshold for redundancy-pruned geometry descriptors.")
    parser.add_argument("--test-size", type=float, default=0.20,
                        help="Fraction of rows/groups held out for each split.")
    parser.add_argument("--topk-fracs", type=str, default="0.01,0.05,0.10",
                        help="Comma-separated top-k fractions for screening metrics, e.g. 0.01,0.05,0.10.")
    parser.add_argument("--bootstrap-repeats", type=int, default=500,
                        help="Bootstrap repeats for confidence intervals in publication tables. Use 0 to disable.")
    parser.add_argument("--near-constant-threshold", type=float, default=0.999,
                        help="A feature is flagged as near-constant if its most frequent value exceeds this fraction.")
    parser.add_argument("--only-descriptors", type=str, default="",
                        help="Comma-separated descriptor families to run. Empty means all selected by the base mode.")
    parser.add_argument("--only-models", type=str, default="",
                        help="Comma-separated model names to run. Empty means all selected by the base mode.")
    parser.add_argument("--only-splits", type=str, default="",
                        help="Comma-separated split names to run. Empty means all selected by the base mode.")
    parser.add_argument("--only-targets", type=str, default="",
                        help="Comma-separated target short names or exact target columns to run. Empty means all selected by the base mode.")
    parser.add_argument("--only-seeds", type=str, default="",
                        help="Comma-separated integer split seeds to run. Empty means all selected by the base mode.")
    return parser.parse_args()


def make_output_tree(output_dir: Path) -> Dict[str, Path]:
    """Create a standardized output tree and return paths by name."""
    paths = {
        "root": output_dir,
        "logs": output_dir / "logs",
        "processed": output_dir / "processed",
        "checkpoints": output_dir / "checkpoints",
        "models": output_dir / "models",
        "predictions": output_dir / "predictions",
        "shortlists": output_dir / "shortlists",
        "metrics": output_dir / "metrics",
        "tables": output_dir / "tables",
        "figures": output_dir / "figures",
        "main_figures": output_dir / "figures" / "main",
        "si_figures": output_dir / "figures" / "si",
        "figure_data": output_dir / "figure_data",
        "main_figure_data": output_dir / "figure_data" / "main",
        "si_figure_data": output_dir / "figure_data" / "si",
        "qc": output_dir / "qc",
        "manifests": output_dir / "manifests",
    }
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    return paths


def setup_logging(paths: Dict[str, Path]) -> None:
    """Set up logging to both console and a timestamped log file."""
    log_file = paths["logs"] / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8"), logging.StreamHandler(sys.stdout)],
        force=True,
    )
    logging.info("Logging to %s", log_file)



def _env_flag(name: str, default: bool = False) -> bool:
    """Parse a simple boolean environment variable."""
    val = os.environ.get(name)
    if val is None:
        return default
    return str(val).strip().lower() in {"1", "true", "yes", "y", "on"}


# Quiet logging defaults: keep major stages, coarse progress, and failures.
# Set MOF_VERBOSE_JOB_STEPS=1 before running to restore detailed per-job stages.
# Set MOF_LOG_JOB_SUMMARY=1 to restore JOB_START/JOB_DONE one-line summaries.
_VERBOSE_JOB_STEPS = _env_flag("MOF_VERBOSE_JOB_STEPS", False)
_LOG_JOB_SUMMARY = _env_flag("MOF_LOG_JOB_SUMMARY", False)

_SUPPRESSED_JOB_STAGES = {
    "JOB_SPLIT_START", "JOB_SPLIT_DONE",
    "JOB_MATRIX_BUILD_START", "JOB_MATRIX_BUILD_DONE",
    "JOB_PIPELINE_CREATE_START", "JOB_PIPELINE_CREATE_DONE",
    "JOB_FIT_START", "JOB_FIT_DONE",
    "JOB_PREDICT_START", "JOB_PREDICT_DONE",
    "JOB_METRICS_START", "JOB_METRICS_DONE",
    "JOB_SAVE_PREDICTIONS_START", "JOB_SAVE_PREDICTIONS_DONE",
    "JOB_SKIP_COMPLETED", "JOB_RERUN_NONCOMPLETED_CHECKPOINT", "JOB_RERUN_UNREADABLE_CHECKPOINT",
}


def log_stage(stage: str, detail: str = "") -> None:
    """Log a high-level pipeline stage with quiet defaults.

    Very frequent per-job events are suppressed by default because the full
    public-release run has thousands of jobs and each job writes predictions.
    Important startup, QC, benchmark-progress, postprocessing and fatal/failure
    messages are still logged. This keeps the .log and startup trace readable
    while preserving restart safety through per-job JSON checkpoints.
    """
    if not _VERBOSE_JOB_STEPS:
        if stage in _SUPPRESSED_JOB_STAGES:
            return
        if stage == "JOB_START" and not _LOG_JOB_SUMMARY:
            return
        if stage == "JOB_DONE" and not _LOG_JOB_SUMMARY:
            return

    msg = f"STAGE >>> {stage}" + (f" | {detail}" if detail else "")
    try:
        logging.info(msg)
    except Exception:
        pass
    try:
        _raw_trace(msg)
    except Exception:
        try:
            print(msg, flush=True)
        except Exception:
            pass

def safe_name(text: str) -> str:
    """Convert a descriptive string to a filename-safe token."""
    text = str(text)
    text = text.replace("%", "pct")
    text = re.sub(r"[^A-Za-z0-9_\-\.]+", "_", text)
    text = re.sub(r"_+", "_", text).strip("_")
    return text[:180]


def file_hash_short(text: str, n: int = 10) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()[:n]


def save_json(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)


def load_json(path: Path) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_pickle(obj: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)


def load_pickle(path: Path) -> Any:
    with open(path, "rb") as f:
        return pickle.load(f)


def save_table(df: pd.DataFrame, stem: Path, index: bool = False) -> None:
    """Save a table in several reusable forms."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(stem.with_suffix(".csv"), index=index)
    df.to_pickle(stem.with_suffix(".pkl"))
    try:
        df.to_latex(stem.with_suffix(".tex"), index=index, escape=False)
    except Exception as exc:
        logging.warning("Could not save LaTeX table %s: %s", stem, exc)


def save_figure(fig: plt.Figure, stem: Path, dpi: int = 300) -> None:
    """Save a matplotlib figure as both PNG and PDF."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def save_figure_dataset(df: pd.DataFrame, stem: Path, index: bool = False) -> None:
    """Save the exact numeric table used to draw a figure.

    This is separate from the visual figure export. Every main/SI figure should
    have a corresponding CSV/PKL in figure_data/ so the manuscript can be redrawn
    without re-running the benchmark.
    """
    if df is None:
        return
    stem.parent.mkdir(parents=True, exist_ok=True)
    try:
        df.to_csv(stem.with_suffix(".csv"), index=index)
        df.to_pickle(stem.with_suffix(".pkl"))
    except Exception as exc:
        logging.warning("Could not save figure data %s: %s", stem, exc)


def parse_topk_fracs(text: str) -> Tuple[float, ...]:
    """Parse comma-separated top-k fractions robustly."""
    vals: List[float] = []
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        v = float(token)
        if not (0 < v <= 1):
            raise ValueError(f"top-k fraction must be in (0, 1], got {v}")
        vals.append(v)
    return tuple(vals or [0.01, 0.05, 0.10])



def robust_iqr(values: np.ndarray) -> float:
    """Return interquartile range, with NaN protection."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan
    return float(np.percentile(vals, 75) - np.percentile(vals, 25))


def robust_mad(values: np.ndarray) -> float:
    """Return median absolute deviation around the median, with NaN protection."""
    vals = np.asarray(values, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return np.nan
    med = np.median(vals)
    return float(np.median(np.abs(vals - med)))


def safe_divide(numerator: float, denominator: float) -> float:
    """Safe scalar division used for normalized metrics."""
    try:
        if denominator is None or not np.isfinite(denominator) or abs(denominator) < 1e-12:
            return np.nan
        return float(numerator / denominator)
    except Exception:
        return np.nan


def resolve_n_jobs(requested: int, fast_test: bool = False, run_full: bool = False) -> int:
    """Resolve requested n_jobs into a safe effective CPU count.

    Rules:
    - requested > 0: use that exact value.
    - requested == 0/default: choose a conservative automatic value.
    - requested < 0: use max(1, cpu_count + 1 + requested), matching joblib style.
    """
    cpu = os.cpu_count() or 1
    if requested and requested > 0:
        return int(requested)
    if requested and requested < 0:
        return max(1, cpu + 1 + int(requested))
    # Conservative auto defaults to prevent laptop/Windows overload. Full runs use
    # up to half the machine; fast/default runs use at most 2.
    if run_full:
        return max(1, min(8, cpu // 2 if cpu >= 2 else 1))
    if fast_test:
        return 1
    return max(1, min(2, cpu // 2 if cpu >= 2 else 1))


def choose_topology_filename_column(topo: pd.DataFrame, clean_keys: pd.Series) -> str:
    """Choose the topology-table column that actually contains ARC-MOF filenames.

    In the all_topology_lists.csv, column Name contains values such as
    DB0-...cif, while column filename contains topology names such as pcu/bcu.
    This function prevents silent mis-joining by testing candidate columns.
    """
    candidates = [c for c in ["Name", "filename", "Filename", "name"] if c in topo.columns]
    if not candidates:
        raise ValueError("Topology table has no recognisable filename/name column.")
    clean_set = set(clean_keys.astype(str))
    best_col = candidates[0]
    best_hits = -1
    for c in candidates:
        vals = topo[c].map(normalize_filename).astype(str)
        hits = vals.isin(clean_set).sum()
        if hits > best_hits:
            best_hits = int(hits)
            best_col = c
    logging.info("Using topology filename column %s with %d clean-data matches.", best_col, best_hits)
    return best_col


def validate_input_schema_and_joins(tables: Dict[str, pd.DataFrame], paths: Dict[str, Path]) -> pd.DataFrame:
    """Create a practical schema/join report specific to ARC-MOF-style CSV exports."""
    rows: List[Dict[str, Any]] = []
    clean = tables.get("clean")
    if clean is None:
        return pd.DataFrame()
    clean_cols = set(clean.columns)
    clean_keys = clean["filename"].map(normalize_filename) if "filename" in clean.columns else pd.Series(dtype=str)

    required_clean = ["filename", "Crystalnet"] + TARGET_COLUMNS
    for col in required_clean:
        rows.append({
            "check": f"clean_has_{safe_name(col)}",
            "status": "PASS" if col in clean_cols else "FAIL",
            "detail": "required clean_data.csv column",
            "value": col,
        })

    geom_cols = [c for c in KNOWN_GEOMETRY_COLUMNS if c in clean_cols]
    rows.append({"check": "clean_geometry_descriptor_count", "status": "PASS" if len(geom_cols) >= 6 else "WARN", "detail": "known geometry descriptors found in clean_data.csv", "value": len(geom_cols)})

    for key in ["geometry", "topology", "geo_clusters", "mc_clusters", "func_clusters", "flig_clusters"]:
        if key not in tables:
            rows.append({"check": f"{key}_available", "status": "WARN", "detail": "optional file missing", "value": ""})
            continue
        df = tables[key]
        if key == "topology":
            try:
                join_col = choose_topology_filename_column(df, clean_keys)
                joined = clean_keys.isin(df[join_col].map(normalize_filename).astype(str)).sum()
                rows.append({"check": "topology_join_coverage", "status": "PASS" if joined == len(clean_keys) else "WARN", "detail": f"join via topology column {join_col}", "value": f"{joined}/{len(clean_keys)}"})
            except Exception as exc:
                rows.append({"check": "topology_join_coverage", "status": "FAIL", "detail": repr(exc), "value": ""})
        elif "filename" in df.columns:
            joined = clean_keys.isin(df["filename"].map(normalize_filename).astype(str)).sum()
            rows.append({"check": f"{key}_join_coverage", "status": "PASS" if joined > 0 else "WARN", "detail": "join via filename_norm", "value": f"{joined}/{len(clean_keys)}"})
        else:
            rows.append({"check": f"{key}_join_coverage", "status": "WARN", "detail": "no filename column", "value": ""})

    out = pd.DataFrame(rows)
    save_table(out, paths["qc"] / "input_schema_and_join_validation")
    return out


def normalize_filename(x: Any) -> str:
    """Normalize ARC-MOF filenames so CSVs can be joined robustly."""
    if pd.isna(x):
        return ""
    s = str(x).strip()
    s = s.replace("\\", "/").split("/")[-1]
    # The clean_data file often contains names ending in .cif; other files may not.
    if s.lower().endswith(".cif"):
        s = s[:-4]
    return s


def timestamp() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


# =============================================================================
# Input discovery and data audit
# =============================================================================

def discover_inputs(input_dir: Path) -> Dict[str, Path]:
    """Find expected CSV files in the input directory."""
    found = {}
    for key, fname in EXPECTED_FILES.items():
        p = input_dir / fname
        if p.exists():
            found[key] = p
        else:
            logging.warning("Expected input file not found: %s", p)
    required = ["clean"]
    missing_required = [key for key in required if key not in found]
    if missing_required:
        raise FileNotFoundError(f"Missing required files: {missing_required}. Input dir: {input_dir}")
    logging.info("Discovered input files: %s", {k: str(v) for k, v in found.items()})
    return found


def audit_csv_file(path: Path, df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Audit one CSV file without making assumptions about its schema.

    When df is supplied, the already-loaded table is reused; this avoids reading
    large CSVs twice. When df is None, the file is read with low_memory=False to
    reduce mixed-type warnings.
    """
    log_stage("AUDIT_CSV_START", path.name)
    if df is None:
        df = pd.read_csv(path, low_memory=False)
    audit = {
        "file": path.name,
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "memory_mb": round(float(df.memory_usage(deep=True).sum() / 1024**2), 3),
        "numeric_columns": int(df.select_dtypes(include=[np.number]).shape[1]),
        "categorical_columns": int(df.select_dtypes(exclude=[np.number]).shape[1]),
        "total_missing": int(df.isna().sum().sum()),
        "missing_fraction": round(float(df.isna().sum().sum() / max(1, df.size)), 8),
        "columns_list": list(df.columns),
    }
    column_summary = []
    for c in df.columns:
        s = df[c]
        column_summary.append({
            "file": path.name,
            "column": c,
            "dtype": str(s.dtype),
            "missing": int(s.isna().sum()),
            "missing_fraction": float(s.isna().mean()),
            "n_unique": int(s.nunique(dropna=True)),
            "example_values": "; ".join(map(str, s.dropna().head(3).tolist()))[:200],
        })
    log_stage("AUDIT_CSV_DONE", f"{path.name}: rows={audit['rows']}, cols={audit['columns']}, missing_fraction={audit['missing_fraction']}")
    return {"file_audit": audit, "column_summary": column_summary}


def run_input_audit(inputs: Dict[str, Path], paths: Dict[str, Path], tables: Optional[Dict[str, pd.DataFrame]] = None) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Audit all input CSVs and save file-level and column-level summaries."""
    file_rows = []
    col_rows = []
    tables = tables or {}
    for key, path in inputs.items():
        out = audit_csv_file(path, df=tables.get(key))
        file_rows.append(out["file_audit"])
        col_rows.extend(out["column_summary"])
    file_df = pd.DataFrame(file_rows)
    col_df = pd.DataFrame(col_rows)
    save_table(file_df.drop(columns=["columns_list"], errors="ignore"), paths["qc"] / "input_file_audit")
    col_df.to_csv(paths["qc"] / "input_column_audit.csv", index=False)
    save_pickle({row["file"]: row["columns_list"] for row in file_rows}, paths["qc"] / "input_columns_by_file.pkl")
    return file_df, col_df


# =============================================================================
# Cohort construction and descriptor family definition
# =============================================================================

def read_input_tables(inputs: Dict[str, Path]) -> Dict[str, pd.DataFrame]:
    """Read all available CSVs into memory."""
    tables = {}
    for key, path in inputs.items():
        log_stage("READ_CSV_START", f"{key}: {path.name} ({path.stat().st_size:,} bytes)")
        tables[key] = pd.read_csv(path, low_memory=False)
        log_stage("READ_CSV_DONE", f"{key}: shape={tables[key].shape}, memory_mb={tables[key].memory_usage(deep=True).sum()/1024**2:.2f}")
        # Remove accidental unnamed index columns but keep original if useful.
        unnamed = [c for c in tables[key].columns if str(c).startswith("Unnamed") or c == ""]
        if unnamed:
            tables[key] = tables[key].drop(columns=unnamed)
    return tables


def attach_cluster_table(main: pd.DataFrame, cluster_df: pd.DataFrame, new_col: str) -> pd.DataFrame:
    """Attach one cluster table by normalized filename."""
    cdf = cluster_df.copy()
    if "filename" not in cdf.columns or "cluster_id" not in cdf.columns:
        logging.warning("Cluster table for %s lacks filename or cluster_id columns; skipping.", new_col)
        main[new_col] = np.nan
        return main
    cdf["filename_norm"] = cdf["filename"].map(normalize_filename)
    cdf = cdf[["filename_norm", "cluster_id"]].drop_duplicates("filename_norm")
    cdf = cdf.rename(columns={"cluster_id": new_col})
    return main.merge(cdf, on="filename_norm", how="left")


def build_matched_cohort(tables: Dict[str, pd.DataFrame], paths: Dict[str, Path], cfg: PipelineConfig) -> pd.DataFrame:
    """Build the matched ARC-MOF cohort used throughout the paper."""
    cache = paths["processed"] / "matched_arc_mof_cohort.pkl"
    if cache.exists() and not cfg.force_rebuild_data:
        logging.info("Loading cached matched cohort from %s", cache)
        return pd.read_pickle(cache)

    clean = tables["clean"].copy()
    if "filename" not in clean.columns:
        raise ValueError("clean_data.csv must contain a filename column.")
    clean["filename_norm"] = clean["filename"].map(normalize_filename)

    # Add topology table as a cross-check / enrichment source. clean_data.csv already
    # contains Crystalnet, but all_topology_lists.csv includes likely topology.
    # Important schema note for all_topology_lists.csv:
    #   - all_topology_lists.csv: "Name" contains the ARC-MOF filename with .cif.
    #   - all_topology_lists.csv: "filename" contains the topology token itself.
    # Therefore we choose the best filename-like column by join coverage.
    if "topology" in tables:
        topo = tables["topology"].copy()
        topo_filename_col = choose_topology_filename_column(topo, clean["filename_norm"])
        topo["filename_norm"] = topo[topo_filename_col].map(normalize_filename)
        cols = [c for c in ["filename_norm", "Crystalnet", "likely topology"] if c in topo.columns]
        topo = topo[cols].drop_duplicates("filename_norm")
        topo = topo.rename(columns={"Crystalnet": "Crystalnet_topology_file", "likely topology": "likely_topology"})
        clean = clean.merge(topo, on="filename_norm", how="left")
        if "Crystalnet" in clean.columns and "Crystalnet_topology_file" in clean.columns:
            clean["Crystalnet_final"] = clean["Crystalnet"].fillna(clean["Crystalnet_topology_file"])
        elif "Crystalnet" in clean.columns:
            clean["Crystalnet_final"] = clean["Crystalnet"]
        else:
            clean["Crystalnet_final"] = clean["Crystalnet_topology_file"]
        clean["topology_file_joined"] = clean["Crystalnet_topology_file"].notna() if "Crystalnet_topology_file" in clean.columns else False
    else:
        clean["Crystalnet_final"] = clean.get("Crystalnet", np.nan)
        clean["likely_topology"] = np.nan
        clean["topology_file_joined"] = False

    # Attach cluster labels if files are available. These are used as robustness split axes.
    for key, new_col in CLUSTER_COLUMN_MAP.items():
        if key in tables:
            clean = attach_cluster_table(clean, tables[key], new_col)
        else:
            clean[new_col] = np.nan

    # Optional geometry file cross-check. We do not need to duplicate columns, but we
    # record whether every clean-data MOF has a geometry match.
    if "geometry" in tables and "filename" in tables["geometry"].columns:
        geom_keys = tables["geometry"][["filename"]].copy()
        geom_keys["filename_norm"] = geom_keys["filename"].map(normalize_filename)
        geom_keys = geom_keys[["filename_norm"]].drop_duplicates()
        geom_keys["has_geometry_file_match"] = True
        clean = clean.merge(geom_keys, on="filename_norm", how="left")
        clean["has_geometry_file_match"] = clean["has_geometry_file_match"].fillna(False)
    else:
        clean["has_geometry_file_match"] = False

    # Standardize topology column used by descriptor families.
    clean["Crystalnet_clean"] = clean["Crystalnet_final"].astype("object").where(
        clean["Crystalnet_final"].notna(), "UNKNOWN_TOPOLOGY"
    ).astype(str)

    # Convert target and geometry columns to numeric where possible.
    for c in TARGET_COLUMNS + KNOWN_GEOMETRY_COLUMNS:
        if c in clean.columns:
            clean[c] = pd.to_numeric(clean[c], errors="coerce")

    if cfg.max_rows is not None:
        logging.info("Applying max_rows=%d to matched cohort for development.", cfg.max_rows)
        clean = clean.sample(n=min(cfg.max_rows, len(clean)), random_state=cfg.random_state).sort_index()

    clean.to_pickle(cache)
    clean.to_csv(paths["processed"] / "matched_arc_mof_cohort.csv", index=False)
    logging.info("Matched cohort saved: %s rows x %s columns", clean.shape[0], clean.shape[1])
    return clean


def discover_geometry_columns(df: pd.DataFrame) -> List[str]:
    """Discover numeric geometry descriptors present in the cohort."""
    cols = [c for c in KNOWN_GEOMETRY_COLUMNS if c in df.columns]
    cols = [c for c in cols if pd.api.types.is_numeric_dtype(df[c])]
    return cols


def select_correlation_pruned_features(
    df: pd.DataFrame, columns: List[str], threshold: float
) -> Tuple[List[str], List[str]]:
    """Select redundancy-reduced geometry features from *this dataframe only*.

    Revision rule: for D6 the caller must pass the training fold, never the full
    cohort. The deterministic tie rule matches the historical implementation:
    drop the feature with more missingness; if missingness is tied, drop the
    later (column) feature in the upper-triangle traversal.
    """
    columns = [c for c in columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if not columns:
        return [], []
    numeric = df[columns].copy()
    corr = numeric.corr(method="spearman").abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = set()
    for col in upper.columns:
        highly_corr = upper.index[upper[col] > threshold].tolist()
        for row in highly_corr:
            miss_row = numeric[row].isna().mean()
            miss_col = numeric[col].isna().mean()
            drop = row if miss_row > miss_col else col
            to_drop.add(drop)
    selected = [c for c in columns if c not in to_drop]
    return selected, sorted(to_drop)


def correlation_pruned_features(df: pd.DataFrame, columns: List[str], threshold: float, paths: Dict[str, Path]) -> List[str]:
    """Historical compatibility helper. Do not call this on the full cohort for D6 jobs."""
    selected, dropped = select_correlation_pruned_features(df, columns, threshold)
    return selected


def define_descriptor_families(df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> Dict[str, Dict[str, Any]]:
    """Define descriptor families for the factorial benchmark."""
    geometry_cols = discover_geometry_columns(df)
    compact_cols = [c for c in COMPACT_GEOMETRY_CANDIDATES if c in geometry_cols]
    families = {
        "D1_compact_geometry": {
            "numeric": compact_cols,
            "categorical": [],
            "description": "Six chemistry-readable pore metrics: density, surface area, void volume/fraction, PLD/LCD proxies.",
        },
        "D2_full_geometry": {
            "numeric": geometry_cols,
            "categorical": [],
            "description": "Full available ARC-MOF geometric descriptor set.",
        },
        "D3_topology_only": {
            "numeric": [],
            "categorical": ["Crystalnet_clean"],
            "description": "One-hot/frequency-thresholded topology/connectivity label only.",
        },
        "D4_compact_geometry_plus_topology": {
            "numeric": compact_cols,
            "categorical": ["Crystalnet_clean"],
            "description": "Compact pore metrics plus topology label.",
        },
        "D5_full_geometry_plus_topology": {
            "numeric": geometry_cols,
            "categorical": ["Crystalnet_clean"],
            "description": "Full geometry plus topology label.",
        },
        "D6_redundancy_reduced_geometry": {
            # Candidate columns are pruned inside each training fold. Keeping the
            # full candidate list here makes the selection scope explicit and
            # prevents any test-fold information from entering feature choice.
            "numeric": geometry_cols,
            "categorical": [],
            "feature_selection": "train_fold_spearman_prune",
            "corr_threshold": float(cfg.corr_threshold),
            "description": "Geometry subset selected by Spearman-correlation pruning fitted on each training fold only.",
        },
    }

    if cfg.smoke_test:
        families = {k: families[k] for k in ["D1_compact_geometry", "D4_compact_geometry_plus_topology"] if k in families}

    rows = []
    for name, spec in families.items():
        rows.append({
            "descriptor_family": name,
            "n_numeric_features": len(spec["numeric"]),
            "n_categorical_features": len(spec["categorical"]),
            "numeric_features": "; ".join(spec["numeric"]),
            "categorical_features": "; ".join(spec["categorical"]),
            "description": spec["description"],
        })
    save_table(pd.DataFrame(rows), paths["tables"] / "Table_1_descriptor_families")
    save_json(families, paths["processed"] / "descriptor_families.json")
    return families


# =============================================================================
# Split construction
# =============================================================================

def build_split_definitions(df: pd.DataFrame, cfg: PipelineConfig) -> List[Dict[str, Any]]:
    """Build split definitions used as robustness axes."""
    split_defs = [{"name": "random", "group_col": None, "description": "Random train/test split."}]

    # Keep split strategy a robustness axis, not the main scientific variable.
    candidate_group_cols = [
        ("topology_grouped", "Crystalnet_clean"),
        ("geometry_cluster_grouped", "geo_cluster"),
        ("metal_cluster_grouped", "mc_cluster"),
        ("functional_cluster_grouped", "func_cluster"),
        ("linker_cluster_grouped", "flig_cluster"),
    ]

    if cfg.smoke_test:
        wanted = set()
    elif cfg.fast_test:
        wanted = {"topology_grouped"}
    elif cfg.run_full:
        wanted = {name for name, _ in candidate_group_cols}
    else:
        wanted = {"topology_grouped", "geometry_cluster_grouped"}

    for name, col in candidate_group_cols:
        if name not in wanted:
            continue
        if col in df.columns and df[col].notna().sum() > 100 and df[col].nunique(dropna=True) > 5:
            split_defs.append({"name": name, "group_col": col, "description": f"GroupShuffleSplit by {col}."})
        else:
            logging.warning("Skipping split %s because column %s has insufficient usable groups.", name, col)
    return split_defs


def get_train_test_indices(
    df: pd.DataFrame,
    target_col: str,
    split_def: Dict[str, Any],
    seed: int,
    test_size: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return train/test row indices for one target/split/seed."""
    valid_mask = df[target_col].notna().values
    valid_indices = np.where(valid_mask)[0]
    if split_def["group_col"] is None:
        train_idx, test_idx = train_test_split(
            valid_indices, test_size=test_size, random_state=seed, shuffle=True
        )
        return np.array(train_idx), np.array(test_idx)

    group_col = split_def["group_col"]
    # valid_indices are positional indices. Use iloc so a non-consecutive dataframe
    # index cannot redirect a split to the wrong rows.
    groups = df.iloc[valid_indices][group_col].astype("object").fillna("MISSING_GROUP").astype(str).values
    try:
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_pos, test_pos = next(splitter.split(valid_indices, groups=groups))
        return valid_indices[train_pos], valid_indices[test_pos]
    except Exception as exc:
        raise RuntimeError(
            f"Grouped split {split_def['name']} failed for group column {group_col!r}; "
            "revision runs must fail explicitly rather than silently substituting a random split."
        ) from exc


# =============================================================================
# Model definitions and preprocessing
# =============================================================================


class LandmarkKNNRegressor(BaseEstimator):
    """Approximate, public-release KNN regressor using a fixed training landmark subset.

    Standard KNeighborsRegressor is often prohibitively slow on 200k+ ARC-MOF
    training rows, especially when repeated across thousands of benchmark jobs.
    This wrapper keeps the local-interpolation baseline scientifically present,
    but fits KNN on a deterministic, representative landmark subset of the
    training data (5k landmarks in full mode by default). It should be described in the manuscript as an approximate
    local-neighbour baseline, not as an exhaustive nearest-neighbour search over
    every training material.
    """

    def __init__(self, n_neighbors: int = 25, weights: str = "distance", max_train_size: int = 5000, random_state: int = 42, n_jobs: int = 1):
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.max_train_size = max_train_size
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y):
        n = X.shape[0]
        if self.max_train_size is not None and n > self.max_train_size:
            rng = np.random.default_rng(self.random_state)
            idx = rng.choice(n, size=int(self.max_train_size), replace=False)
            X_fit = X[idx]
            y_fit = np.asarray(y)[idx]
            self.landmark_indices_ = idx
        else:
            X_fit = X
            y_fit = y
            self.landmark_indices_ = None
        self.model_ = KNeighborsRegressor(
            n_neighbors=self.n_neighbors,
            weights=self.weights,
            n_jobs=self.n_jobs,
        )
        self.model_.fit(X_fit, y_fit)
        self.n_fit_samples_ = int(X_fit.shape[0])
        return self

    def predict(self, X):
        return self.model_.predict(X)

def make_onehot_encoder(min_frequency: int) -> OneHotEncoder:
    """Create a OneHotEncoder compatible with old and new sklearn versions."""
    try:
        return OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency, sparse_output=True)
    except TypeError:  # older sklearn
        return OneHotEncoder(handle_unknown="ignore", min_frequency=min_frequency, sparse=True)


def make_preprocessor(
    numeric_cols: List[str],
    categorical_cols: List[str],
    model_kind: str,
    min_topology_frequency: int,
) -> ColumnTransformer:
    """Create a preprocessing pipeline appropriate to a model family."""
    transformers = []

    if numeric_cols:
        if model_kind in {"linear", "knn", "mlp"}:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
            ])
        else:
            num_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
            ])
        transformers.append(("num", num_pipe, numeric_cols))

    if categorical_cols:
        if model_kind == "histgb":
            # HistGradientBoosting does not accept sparse one-hot matrices. Ordinal
            # encoding is a pragmatic fallback for topology-containing descriptor
            # families when LightGBM is unavailable. We keep this explicit because
            # topology labels are nominal, not truly ordered.
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ordinal", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
            ])
        else:
            cat_pipe = Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", make_onehot_encoder(min_topology_frequency)),
            ])
        transformers.append(("cat", cat_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def build_model_panel(cfg: PipelineConfig) -> Dict[str, Dict[str, Any]]:
    """Define the controlled model panel."""
    # The model panel is intentionally not a model zoo. It spans linear,
    # local-interpolation, tree, boosting, and shallow neural baselines.
    panel: Dict[str, Dict[str, Any]] = {
        "Dummy_mean": {
            "kind": "linear",
            "estimator": DummyRegressor(strategy="mean"),
            "description": "Mean-only baseline for calibration of difficulty.",
        },
        "Ridge": {
            "kind": "linear",
            # BLAS-safe choice: the default Ridge solver may choose a Cholesky
            # dense linear-algebra path. On some desktop/conda installations this
            # can trigger platform-specific numerical-library failures.
            # solver="lsqr" keeps Ridge in the benchmark while avoiding the
            # dense Cholesky branch used by some default configurations.
            "estimator": Ridge(alpha=1.0, solver="lsqr", random_state=cfg.random_state),
            "description": "Regularized linear baseline using LSQR solver for BLAS/LAPACK robustness.",
        },
        "ElasticNet": {
            "kind": "linear",
            # Coordinate-descent baseline. It remains part of the full panel.
            # If a local BLAS/LAPACK issue appears, run --fast-test first
            # and inspect the last JOB_FIT_START line to identify the estimator.
            "estimator": ElasticNet(alpha=0.0005, l1_ratio=0.20, max_iter=5000, selection="cyclic", random_state=cfg.random_state),
            "description": "Sparse/regularized linear baseline.",
        },
        "SGDRegressor_robust_linear": {
            "kind": "linear",
            "estimator": SGDRegressor(
                loss="squared_error", penalty="l2", alpha=1e-5,
                learning_rate="invscaling", eta0=0.01, power_t=0.25,
                # Publication-lite: enough iterations for a stable linear reference,
                # but not thousands of full passes through 264k rows for every job.
                max_iter=600 if cfg.run_full else 300, tol=1e-4,
                random_state=cfg.random_state,
            ),
            "description": "Iterative linear baseline included as a robust fallback/comparator to direct linear algebra solvers.",
        },
        "DecisionTree_shallow": {
            "kind": "tree",
            "estimator": DecisionTreeRegressor(max_depth=5, min_samples_leaf=100, random_state=cfg.random_state),
            "description": "Chemistry-readable shallow nonlinear baseline.",
        },
        "RandomForest": {
            "kind": "tree",
            "estimator": RandomForestRegressor(
                # Publication-lite setting: still a credible nonlinear ensemble,
                # but much faster than 120 unbounded trees over all rows.
                n_estimators=48 if not cfg.fast_test else 20,
                max_depth=18,
                min_samples_leaf=10,
                max_features=0.75,
                max_samples=0.35,
                bootstrap=True,
                n_jobs=cfg.n_jobs,
                random_state=cfg.random_state,
            ),
            "description": "Publication-lite random-forest baseline: capped trees, subsampling, and bounded depth for feasible full factorial benchmarking.",
        },
        "ExtraTrees": {
            "kind": "tree",
            "estimator": ExtraTreesRegressor(
                # Publication-lite setting: randomized trees remain a strong tabular
                # comparator, but capped depth/subsampling keeps the factorial run feasible.
                n_estimators=48 if not cfg.fast_test else 20,
                max_depth=18,
                min_samples_leaf=10,
                max_features=0.75,
                max_samples=0.35,
                bootstrap=True,
                n_jobs=cfg.n_jobs,
                random_state=cfg.random_state,
            ),
            "description": "Publication-lite extra-trees baseline: randomized trees with bounded depth and row subsampling.",
        },
        "KNN_landmark": {
            "kind": "knn",
            "estimator": LandmarkKNNRegressor(
                n_neighbors=25,
                weights="distance",
                max_train_size=5000 if cfg.run_full else 2000,
                random_state=cfg.random_state,
                n_jobs=cfg.n_jobs,
            ),
            "description": "Approximate local-interpolation baseline using a deterministic 5k landmark subset for feasible full-cohort benchmarking.",
        },
        "MLP_shallow": {
            "kind": "mlp",
            "estimator": MLPRegressor(
                # Smaller network for public-release full factorial runs.
                hidden_layer_sizes=(32,), activation="relu", alpha=1e-4,
                learning_rate_init=1e-3, max_iter=80 if not cfg.fast_test else 30,
                batch_size=4096, early_stopping=True, n_iter_no_change=8,
                validation_fraction=0.1, random_state=cfg.random_state,
            ),
            "description": "Publication-lite shallow neural baseline without deep-learning complexity.",
        },
    }

    if not cfg.include_direct_linear:
        for _unsafe_model in ["Ridge", "ElasticNet"]:
            if _unsafe_model in panel:
                panel.pop(_unsafe_model)
        logging.warning("Direct BLAS/LAPACK linear models Ridge and ElasticNet are excluded by default because this local BLAS/LAPACK stack may be unstable for direct linear solvers. Use --include-direct-linear only after fixing the BLAS/LAPACK stack.")

    if cfg.exclude_models:
        for _model_name in cfg.exclude_models:
            if _model_name in panel:
                panel.pop(_model_name)
                logging.warning("Model excluded by --exclude-models: %s", _model_name)
            else:
                logging.warning("Requested --exclude-models entry not present in panel: %s", _model_name)

    lightgbm_estimator = None
    if cfg.enable_lightgbm:
        try:
            from lightgbm import LGBMRegressor as _LGBMRegressor
            lightgbm_estimator = _LGBMRegressor(
                # Publication-lite gradient boosting: efficient but still competitive.
                n_estimators=160 if not cfg.fast_test else 50,
                learning_rate=0.06,
                num_leaves=31,
                max_depth=10,
                min_child_samples=80,
                subsample=0.75,
                colsample_bytree=0.75,
                reg_lambda=0.1,
                random_state=cfg.random_state,
                n_jobs=cfg.n_jobs,
                verbose=-1,
            )
            logging.info("LightGBM import succeeded and will be included in the model panel.")
        except BaseException as exc:  # BaseException catches rare binary import failures if Python survives.
            logging.warning("LightGBM was requested but could not be imported safely: %r. Using HistGradientBoosting fallback.", exc)
            lightgbm_estimator = None

    if lightgbm_estimator is not None:
        panel["LightGBM"] = {
            "kind": "tree",
            "estimator": lightgbm_estimator,
            "description": "Publication-lite LightGBM baseline with fewer trees and bounded leaves/depth for feasible full-cohort benchmarking.",
        }
    else:
        panel["HistGradientBoosting"] = {
            "kind": "histgb",
            "estimator": HistGradientBoostingRegressor(
                max_iter=120 if not cfg.fast_test else 40,
                learning_rate=0.06,
                max_leaf_nodes=31,
                l2_regularization=0.05,
                random_state=cfg.random_state,
            ),
            "description": "Sklearn histogram gradient boosting fallback; default safer boosting baseline on Windows.",
        }

    # In smoke/quick runs, keep a representative small panel. In the full run, keep all.
    if cfg.smoke_test:
        keep = ["Dummy_mean", "SGDRegressor_robust_linear", "Ridge"]
        panel = {k: panel[k] for k in keep if k in panel}
    elif cfg.fast_test:
        keep = ["Dummy_mean", "SGDRegressor_robust_linear", "DecisionTree_shallow", "RandomForest"]
        if "LightGBM" in panel:
            keep.append("LightGBM")
        elif "HistGradientBoosting" in panel:
            keep.append("HistGradientBoosting")
        panel = {k: panel[k] for k in keep if k in panel}
    elif not cfg.run_full:
        keep = ["Dummy_mean", "SGDRegressor_robust_linear", "DecisionTree_shallow", "RandomForest", "ExtraTrees"]
        if cfg.include_direct_linear:
            keep.extend(["Ridge", "ElasticNet"])
        if "LightGBM" in panel:
            keep.append("LightGBM")
        elif "HistGradientBoosting" in panel:
            keep.append("HistGradientBoosting")
        panel = {k: panel[k] for k in keep if k in panel}

    rows = []
    for name, spec in panel.items():
        rows.append({
            "model": name,
            "model_kind": spec["kind"],
            "description": spec["description"],
            "estimator": repr(spec["estimator"]),
        })
    return panel


def make_pipeline_for_job(
    descriptor_spec: Dict[str, Any],
    model_spec: Dict[str, Any],
    cfg: PipelineConfig,
) -> Pipeline:
    pre = make_preprocessor(
        descriptor_spec["numeric"],
        descriptor_spec["categorical"],
        model_spec["kind"],
        cfg.min_topology_frequency,
    )
    # Clone-like behaviour by re-instantiating via pickle to avoid state reuse.
    estimator = pickle.loads(pickle.dumps(model_spec["estimator"]))
    return Pipeline([("preprocess", pre), ("model", estimator)])


# =============================================================================
# Metrics, screening, and job execution
# =============================================================================

def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute prediction metrics."""
    out: Dict[str, float] = {}
    out["rmse"] = float(math.sqrt(mean_squared_error(y_true, y_pred)))
    out["mae"] = float(mean_absolute_error(y_true, y_pred))
    out["r2"] = float(r2_score(y_true, y_pred))
    if spearmanr is not None:
        try:
            rho, p = spearmanr(y_true, y_pred)
            out["spearman_rho"] = float(rho) if np.isfinite(rho) else np.nan
            out["spearman_p"] = float(p) if np.isfinite(p) else np.nan
        except Exception:
            out["spearman_rho"] = np.nan
            out["spearman_p"] = np.nan
    else:
        out["spearman_rho"] = np.nan
        out["spearman_p"] = np.nan
    return out




def target_scale_metrics(y_true: np.ndarray, rmse: float, mae: float) -> Dict[str, float]:
    """Compute target-scale-normalised error metrics for robustness.

    These metrics make the representation/model effects less sensitive to the
    absolute scale and skew of each adsorption target. They are saved at job
    level and then used in SI robustness decompositions.
    """
    vals = np.asarray(y_true, dtype=float)
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {
            "target_test_mean": np.nan,
            "target_test_std": np.nan,
            "target_test_iqr": np.nan,
            "target_test_mad": np.nan,
            "rmse_over_target_std": np.nan,
            "rmse_over_target_iqr": np.nan,
            "mae_over_target_mad": np.nan,
        }
    std = float(np.std(vals, ddof=1)) if vals.size > 1 else np.nan
    iqr = robust_iqr(vals)
    mad = robust_mad(vals)
    return {
        "target_test_mean": float(np.mean(vals)),
        "target_test_std": std,
        "target_test_iqr": iqr,
        "target_test_mad": mad,
        "rmse_over_target_std": safe_divide(rmse, std),
        "rmse_over_target_iqr": safe_divide(rmse, iqr),
        "mae_over_target_mad": safe_divide(mae, mad),
    }


def topk_screening_metrics(
    ids: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    topk_fracs: Sequence[float],
) -> Tuple[Dict[str, float], pd.DataFrame]:
    """Compute screening metrics and return shortlist rows."""
    rows = []
    metrics = {}
    n = len(y_true)
    if n == 0:
        return metrics, pd.DataFrame()
    global_mean = float(np.mean(y_true))
    true_best = float(np.max(y_true))
    pred_rank = pd.Series((-y_pred)).rank(method="first").values  # rank 1 is best predicted
    true_rank = pd.Series((-y_true)).rank(method="first").values  # rank 1 is best true

    for frac in topk_fracs:
        k = max(1, int(round(frac * n)))
        true_top_idx = np.argsort(-y_true)[:k]
        pred_top_idx = np.argsort(-y_pred)[:k]
        true_set = set(ids[true_top_idx].tolist())
        pred_set = set(ids[pred_top_idx].tolist())
        inter = len(true_set & pred_set)
        union = len(true_set | pred_set)
        jaccard = inter / union if union else np.nan
        hit_rate = inter / k
        selected_true = y_true[pred_top_idx]
        selected_best = float(np.max(selected_true))
        enrichment = float(np.mean(selected_true) / global_mean) if global_mean != 0 else np.nan
        regret = float(true_best - selected_best)
        displacement = float(np.median(np.abs(true_rank[pred_top_idx] - pred_rank[pred_top_idx])))
        prefix = f"top_{int(frac*100)}pct"
        metrics[f"{prefix}_k"] = k
        metrics[f"{prefix}_jaccard_vs_true_top"] = float(jaccard)
        metrics[f"{prefix}_hit_rate_vs_true_top"] = float(hit_rate)
        metrics[f"{prefix}_enrichment_mean_true_over_test_mean"] = float(enrichment)
        metrics[f"{prefix}_regret"] = regret
        metrics[f"{prefix}_median_rank_displacement"] = displacement
        for idx in pred_top_idx:
            rows.append({
                "top_fraction": frac,
                "mof_id": ids[idx],
                "y_true": float(y_true[idx]),
                "y_pred": float(y_pred[idx]),
                "true_rank_in_test": float(true_rank[idx]),
                "predicted_rank_in_test": float(pred_rank[idx]),
                "is_in_true_topk": bool(ids[idx] in true_set),
            })
    return metrics, pd.DataFrame(rows)


def _stable_hash_payload(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _hash_text_values(values: Sequence[Any]) -> str:
    h = hashlib.sha256()
    for value in values:
        h.update(str(value).encode("utf-8", errors="surrogatepass"))
        h.update(b"\0")
    return h.hexdigest()


def _current_code_sha256() -> str:
    try:
        return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    except Exception:
        return "UNAVAILABLE"


def build_job_fingerprint(
    *, target_col: str, descriptor_name: str, model_name: str, split_name: str, seed: int,
    cfg: PipelineConfig, features: Sequence[str], train_ids: Sequence[str], test_ids: Sequence[str],
    estimator_repr: str,
) -> Tuple[str, Dict[str, Any]]:
    """Build a deterministic cache identity for a revision job.

    The fingerprint covers code, relevant configuration, exact train/test ID order,
    selected features and estimator representation. A new revision output root is
    still required; this fingerprint is an additional stale-cache guard.
    """
    payload = {
        "schema": "jmca_h1_job_fingerprint_v1",
        "code_sha256": _current_code_sha256(),
        "target": target_col,
        "descriptor_family": descriptor_name,
        "model": model_name,
        "split": split_name,
        "seed": int(seed),
        "test_size": float(cfg.test_size),
        "corr_threshold": float(cfg.corr_threshold),
        "min_topology_frequency": int(cfg.min_topology_frequency),
        "random_state_estimator": int(cfg.random_state),
        "features": list(features),
        "train_ids_sha256": _hash_text_values(train_ids),
        "test_ids_sha256": _hash_text_values(test_ids),
        "estimator_repr": estimator_repr,
    }
    return _stable_hash_payload(payload), payload


def job_identifier(target: str, descriptor: str, model: str, split: str, seed: int) -> str:
    raw = f"{TARGET_SHORT_NAMES.get(target, safe_name(target))}__{descriptor}__{model}__{split}__seed{seed}"
    return safe_name(raw) + "__" + file_hash_short(raw)


def should_skip_job(
    result_file: Path, cfg: PipelineConfig, expected_fingerprint: str, required_outputs: Sequence[Path]
) -> bool:
    """Reuse a checkpoint only when status, fingerprint and required artifacts match."""
    if cfg.force_rerun_models or not result_file.exists():
        return False
    try:
        data = load_json(result_file)
        status = str(data.get("status", "")).lower()
        stored = str(data.get("job_fingerprint", ""))
        outputs_ok = all(Path(p).exists() and Path(p).stat().st_size > 0 for p in required_outputs)
        if status == "completed" and stored == expected_fingerprint and outputs_ok:
            return True
        log_stage(
            "JOB_RERUN_NONCOMPLETED_CHECKPOINT",
            f"{result_file.name} | status={status} | fingerprint_match={stored == expected_fingerprint} | outputs_ok={outputs_ok}",
        )
        return False
    except Exception as exc:
        log_stage("JOB_RERUN_UNREADABLE_CHECKPOINT", f"{result_file.name} | {exc!r}")
        return False


def run_one_model_job(
    df: pd.DataFrame,
    target_col: str,
    descriptor_name: str,
    descriptor_spec: Dict[str, Any],
    model_name: str,
    model_spec: Dict[str, Any],
    split_def: Dict[str, Any],
    seed: int,
    paths: Dict[str, Path],
    cfg: PipelineConfig,
) -> Optional[Dict[str, Any]]:
    """Run one target x descriptor x model x split x seed job."""
    jid = job_identifier(target_col, descriptor_name, model_name, split_def["name"], seed)
    result_file = paths["metrics"] / "job_results" / f"{jid}.json"
    pred_file = paths["predictions"] / f"predictions__{jid}.csv.gz"
    shortlist_file = paths["shortlists"] / f"shortlist__{jid}.csv.gz"
    model_file = paths["models"] / f"model__{jid}.pkl"
    result_file.parent.mkdir(parents=True, exist_ok=True)

    start = time.time()
    log_stage("JOB_START", f"{jid} | target={TARGET_SHORT_NAMES.get(target_col, target_col)} | descriptor={descriptor_name} | model={model_name} | split={split_def['name']} | seed={seed}")

    try:
        log_stage("JOB_SPLIT_START", jid)
        train_idx, test_idx = get_train_test_indices(df, target_col, split_def, seed, cfg.test_size)
        log_stage("JOB_SPLIT_DONE", f"{jid} | n_train={len(train_idx)} | n_test={len(test_idx)}")

        effective_descriptor_spec = dict(descriptor_spec)
        feature_selection_record = None
        if descriptor_spec.get("feature_selection") == "train_fold_spearman_prune":
            candidates = list(descriptor_spec.get("numeric", []))
            selected, dropped = select_correlation_pruned_features(
                df.iloc[train_idx], candidates, float(descriptor_spec.get("corr_threshold", cfg.corr_threshold))
            )
            effective_descriptor_spec["numeric"] = selected
            feature_selection_record = {
                "method": "train_fold_spearman_prune",
                "threshold": float(descriptor_spec.get("corr_threshold", cfg.corr_threshold)),
                "candidate_features": candidates,
                "selected_features": selected,
                "dropped_features": dropped,
            }

        features = effective_descriptor_spec["numeric"] + effective_descriptor_spec["categorical"]
        if not features:
            raise ValueError(f"Descriptor family {descriptor_name} has no features.")

        train_ids = df.iloc[train_idx]["filename_norm"].astype(str).values
        ids_test = df.iloc[test_idx]["filename_norm"].astype(str).values
        job_fingerprint, fingerprint_payload = build_job_fingerprint(
            target_col=target_col, descriptor_name=descriptor_name, model_name=model_name,
            split_name=split_def["name"], seed=seed, cfg=cfg, features=features,
            train_ids=train_ids, test_ids=ids_test, estimator_repr=repr(model_spec["estimator"]),
        )
        if should_skip_job(result_file, cfg, job_fingerprint, [pred_file]):
            log_stage("JOB_SKIP_COMPLETED", jid)
            return load_json(result_file)

        log_stage("JOB_MATRIX_BUILD_START", f"{jid} | n_features={len(features)} | features={features[:8]}{'...' if len(features)>8 else ''}")
        X_train = df.iloc[train_idx][features].copy()
        X_test = df.iloc[test_idx][features].copy()
        y_train = df.iloc[train_idx][target_col].astype(float).values
        y_test = df.iloc[test_idx][target_col].astype(float).values
        log_stage("JOB_MATRIX_BUILD_DONE", f"{jid} | X_train={X_train.shape} | X_test={X_test.shape}")

        log_stage("JOB_PIPELINE_CREATE_START", jid)
        pipeline = make_pipeline_for_job(effective_descriptor_spec, model_spec, cfg)
        log_stage("JOB_PIPELINE_CREATE_DONE", f"{jid} | pipeline={pipeline}")
        log_stage("JOB_FIT_START", jid)
        pipeline.fit(X_train, y_train)
        log_stage("JOB_FIT_DONE", jid)
        log_stage("JOB_PREDICT_START", jid)
        y_pred = np.asarray(pipeline.predict(X_test), dtype=float)
        log_stage("JOB_PREDICT_DONE", jid)

        log_stage("JOB_METRICS_START", jid)
        met = regression_metrics(y_test, y_pred)
        met.update(target_scale_metrics(y_test, met.get("rmse", np.nan), met.get("mae", np.nan)))
        screening_met, shortlist_df = topk_screening_metrics(ids_test, y_test, y_pred, cfg.topk_fracs)
        met.update(screening_met)
        log_stage("JOB_METRICS_DONE", f"{jid} | rmse={met.get('rmse'):.5g} | r2={met.get('r2'):.5g}")

        pred_df = pd.DataFrame({
            "mof_id": ids_test,
            "target": target_col,
            "target_short": TARGET_SHORT_NAMES.get(target_col, target_col),
            "descriptor_family": descriptor_name,
            "model": model_name,
            "split": split_def["name"],
            "seed": seed,
            "y_true": y_test,
            "y_pred": y_pred,
            "residual": y_test - y_pred,
        })
        log_stage("JOB_SAVE_PREDICTIONS_START", str(pred_file))
        pred_df.to_csv(pred_file, index=False, compression="gzip")
        log_stage("JOB_SAVE_PREDICTIONS_DONE", str(pred_file))
        if not shortlist_df.empty:
            for k, v in {
                "target": target_col,
                "target_short": TARGET_SHORT_NAMES.get(target_col, target_col),
                "descriptor_family": descriptor_name,
                "model": model_name,
                "split": split_def["name"],
                "seed": seed,
            }.items():
                shortlist_df[k] = v
            shortlist_df.to_csv(shortlist_file, index=False, compression="gzip")

        if cfg.save_models and joblib is not None:
            joblib.dump(pipeline, model_file)

        # Optional permutation importance on the test set. This is intentionally
        # disabled by default because it is expensive for a large factorial run.
        if cfg.permutation_importance and model_name in {"Ridge", "RandomForest", "LightGBM", "ExtraTrees"}:
            try:
                pi = permutation_importance(
                    pipeline, X_test, y_test, n_repeats=cfg.permutation_repeats,
                    random_state=seed, n_jobs=cfg.n_jobs, scoring="neg_root_mean_squared_error"
                )
                pi_df = pd.DataFrame({
                    "feature": features[:len(pi.importances_mean)],
                    "importance_mean": pi.importances_mean,
                    "importance_std": pi.importances_std,
                    "target": target_col,
                    "descriptor_family": descriptor_name,
                    "model": model_name,
                    "split": split_def["name"],
                    "seed": seed,
                }).sort_values("importance_mean", ascending=False).head(cfg.permutation_max_features)
                pi_df.to_csv(paths["metrics"] / f"permutation_importance__{jid}.csv", index=False)
            except Exception as exc:
                logging.warning("Permutation importance failed for %s: %s", jid, exc)

        result = {
            "job_id": jid,
            "target": target_col,
            "target_short": TARGET_SHORT_NAMES.get(target_col, target_col),
            "descriptor_family": descriptor_name,
            "model": model_name,
            "split": split_def["name"],
            "seed": seed,
            "n_train": int(len(train_idx)),
            "n_test": int(len(test_idx)),
            "n_numeric_features": int(len(effective_descriptor_spec["numeric"])),
            "n_categorical_features": int(len(effective_descriptor_spec["categorical"])),
            "features": list(features),
            "feature_selection": feature_selection_record,
            "job_fingerprint": job_fingerprint,
            "job_fingerprint_payload": fingerprint_payload,
            "metrics": met,
            "prediction_file": str(pred_file),
            "shortlist_file": str(shortlist_file) if shortlist_file.exists() else None,
            "model_file": str(model_file) if model_file.exists() else None,
            "started_at": timestamp(),
            "elapsed_seconds": round(time.time() - start, 3),
            "status": "completed",
        }
        save_json(result, result_file)
        log_stage("JOB_DONE", f"{jid} | elapsed_seconds={result['elapsed_seconds']}")
        del X_train, X_test, y_train, y_test, y_pred, pred_df, pipeline
        gc.collect()
        return result
    except Exception as exc:
        logging.error("Job failed: %s | %s", jid, exc)
        logging.error(traceback.format_exc())
        result = {
            "job_id": jid,
            "target": target_col,
            "descriptor_family": descriptor_name,
            "model": model_name,
            "split": split_def["name"],
            "seed": seed,
            "status": "failed",
            "error": repr(exc),
            "traceback": traceback.format_exc(),
            "elapsed_seconds": round(time.time() - start, 3),
        }
        save_json(result, result_file)
        return None


def collect_job_results(paths: Dict[str, Path]) -> pd.DataFrame:
    """Collect all completed job JSON files into one metrics table."""
    rows = []
    job_dir = paths["metrics"] / "job_results"
    for fp in sorted(job_dir.glob("*.json")):
        try:
            data = load_json(fp)
        except Exception:
            continue
        base = {k: data.get(k) for k in [
            "job_id", "target", "target_short", "descriptor_family", "model", "split", "seed",
            "n_train", "n_test", "n_numeric_features", "n_categorical_features", "status",
            "elapsed_seconds", "prediction_file", "shortlist_file"
        ]}
        met = data.get("metrics", {}) or {}
        base.update(met)
        rows.append(base)
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df[df["status"].eq("completed")].copy()
    return df


# =============================================================================
# Higher-level analysis: variance decomposition, ranking, screening overlap
# =============================================================================

def aggregate_metrics(metrics_df: pd.DataFrame, paths: Dict[str, Path]) -> pd.DataFrame:
    """Create aggregate mean/std metrics over seeds and splits."""
    if metrics_df.empty:
        return metrics_df
    metric_cols = [c for c in metrics_df.columns if c in [
        "rmse", "mae", "r2", "spearman_rho",
        "rmse_over_target_std", "rmse_over_target_iqr", "mae_over_target_mad",
        "top_1pct_jaccard_vs_true_top", "top_5pct_jaccard_vs_true_top", "top_10pct_jaccard_vs_true_top",
        "top_1pct_enrichment_mean_true_over_test_mean", "top_5pct_enrichment_mean_true_over_test_mean", "top_10pct_enrichment_mean_true_over_test_mean",
        "top_1pct_regret", "top_5pct_regret", "top_10pct_regret",
    ]]
    group_cols = ["target_short", "target", "descriptor_family", "model"]
    agg = metrics_df.groupby(group_cols)[metric_cols].agg(["mean", "std", "count"]).reset_index()
    agg.columns = ["_".join([x for x in col if x]) if isinstance(col, tuple) else col for col in agg.columns]
    save_table(agg, paths["tables"] / "aggregate_model_descriptor_metrics")
    return agg


def compute_variance_decomposition(metrics_df: pd.DataFrame, paths: Dict[str, Path]) -> pd.DataFrame:
    """Estimate ANOVA-style variance fractions for benchmark scores."""
    if metrics_df.empty or "rmse" not in metrics_df.columns:
        return pd.DataFrame()
    df = metrics_df.dropna(subset=["rmse"]).copy()
    if df.empty:
        return pd.DataFrame()

    # Normalize RMSE within target so high-uptake targets do not dominate solely by scale.
    df["normalized_rmse"] = df.groupby("target_short")["rmse"].transform(lambda x: x / x.mean())

    rows = []
    if smf is not None and len(df) > 20:
        try:
            import statsmodels.api as sm
            formula = "normalized_rmse ~ C(target_short) + C(split) + C(descriptor_family) + C(model) + C(descriptor_family):C(model)"
            model = smf.ols(formula, data=df).fit()
            anova = sm.stats.anova_lm(model, typ=2)
            ss_total = float(anova["sum_sq"].sum())
            for term, row in anova.iterrows():
                rows.append({
                    "component": term,
                    "sum_sq": float(row["sum_sq"]),
                    "df": float(row["df"]),
                    "F": float(row.get("F", np.nan)) if pd.notna(row.get("F", np.nan)) else np.nan,
                    "p_value": float(row.get("PR(>F)", np.nan)) if pd.notna(row.get("PR(>F)", np.nan)) else np.nan,
                    "variance_fraction_eta2": float(row["sum_sq"] / ss_total) if ss_total else np.nan,
                    "method": "statsmodels_type2_anova",
                })
        except Exception as exc:
            logging.warning("Statsmodels ANOVA failed; using fallback decomposition: %s", exc)
            rows = []

    if not rows:
        # Fallback: explainable variance by marginal group means. This is not a
        # formal ANOVA but gives a transparent, restart-safe diagnostic.
        y = df["normalized_rmse"].values
        total_var = float(np.var(y))
        for col in ["target_short", "split", "descriptor_family", "model"]:
            pred = df.groupby(col)["normalized_rmse"].transform("mean").values
            frac = float(np.var(pred) / total_var) if total_var > 0 else np.nan
            rows.append({"component": col, "variance_fraction_eta2": frac, "method": "marginal_group_mean_fallback"})
        dm = df.groupby(["descriptor_family", "model"])["normalized_rmse"].transform("mean").values
        rows.append({"component": "descriptor_family:model", "variance_fraction_eta2": float(np.var(dm) / total_var) if total_var > 0 else np.nan, "method": "marginal_group_mean_fallback"})

    out = pd.DataFrame(rows)
    save_table(out, paths["tables"] / "variance_decomposition_normalized_rmse")
    return out


def rank_list(values: pd.Series, ascending: bool = True) -> List[str]:
    return values.sort_values(ascending=ascending).index.astype(str).tolist()


def kendall_tau_between_orders(order1: List[str], order2: List[str]) -> float:
    """Compute Kendall tau between two rankings over common items."""
    common = [x for x in order1 if x in set(order2)]
    if len(common) < 2 or kendalltau is None:
        return np.nan
    r1 = {x: i for i, x in enumerate(order1)}
    r2 = {x: i for i, x in enumerate(order2)}
    a = [r1[x] for x in common]
    b = [r2[x] for x in common]
    tau, _ = kendalltau(a, b)
    return float(tau) if np.isfinite(tau) else np.nan


def compute_ranking_stability(metrics_df: pd.DataFrame, paths: Dict[str, Path]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute model- and descriptor-ranking stability diagnostics."""
    if metrics_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
    df = metrics_df.dropna(subset=["rmse"]).copy()

    model_tau_rows = []
    for (target, split, seed), sub in df.groupby(["target_short", "split", "seed"]):
        orders = {}
        for descriptor, sdf in sub.groupby("descriptor_family"):
            mean_rmse = sdf.groupby("model")["rmse"].mean()
            orders[descriptor] = rank_list(mean_rmse, ascending=True)
        for d1, d2 in combinations(sorted(orders), 2):
            model_tau_rows.append({
                "target_short": target, "split": split, "seed": seed,
                "descriptor_family_1": d1, "descriptor_family_2": d2,
                "kendall_tau_model_rankings": kendall_tau_between_orders(orders[d1], orders[d2]),
            })
    model_tau_df = pd.DataFrame(model_tau_rows)

    descriptor_tau_rows = []
    for (target, split, seed), sub in df.groupby(["target_short", "split", "seed"]):
        orders = {}
        for model, sdf in sub.groupby("model"):
            mean_rmse = sdf.groupby("descriptor_family")["rmse"].mean()
            orders[model] = rank_list(mean_rmse, ascending=True)
        for m1, m2 in combinations(sorted(orders), 2):
            descriptor_tau_rows.append({
                "target_short": target, "split": split, "seed": seed,
                "model_1": m1, "model_2": m2,
                "kendall_tau_descriptor_rankings": kendall_tau_between_orders(orders[m1], orders[m2]),
            })
    descriptor_tau_df = pd.DataFrame(descriptor_tau_rows)

    # Win frequencies: how often each model or descriptor is best under each comparison context.
    model_win_rows = []
    for keys, sub in df.groupby(["target_short", "split", "seed", "descriptor_family"]):
        means = sub.groupby("model")["rmse"].mean().sort_values()
        if not means.empty:
            model_win_rows.append({
                "target_short": keys[0], "split": keys[1], "seed": keys[2], "descriptor_family": keys[3],
                "winning_model": means.index[0], "winning_rmse": float(means.iloc[0]),
            })
    model_win_df = pd.DataFrame(model_win_rows)

    descriptor_win_rows = []
    for keys, sub in df.groupby(["target_short", "split", "seed", "model"]):
        means = sub.groupby("descriptor_family")["rmse"].mean().sort_values()
        if not means.empty:
            descriptor_win_rows.append({
                "target_short": keys[0], "split": keys[1], "seed": keys[2], "model": keys[3],
                "winning_descriptor_family": means.index[0], "winning_rmse": float(means.iloc[0]),
            })
    descriptor_win_df = pd.DataFrame(descriptor_win_rows)

    save_table(model_tau_df, paths["tables"] / "model_ranking_stability_across_descriptors")
    save_table(descriptor_tau_df, paths["tables"] / "descriptor_ranking_stability_across_models")
    save_table(model_win_df, paths["tables"] / "model_win_frequency_raw")
    save_table(descriptor_win_df, paths["tables"] / "descriptor_win_frequency_raw")
    return model_tau_df, descriptor_tau_df, model_win_df, descriptor_win_df


def compute_descriptor_model_interactions(metrics_df: pd.DataFrame, paths: Dict[str, Path]) -> pd.DataFrame:
    """Compute practical interaction contrasts between descriptor families."""
    if metrics_df.empty:
        return pd.DataFrame()
    df = metrics_df.dropna(subset=["rmse"]).copy()
    pivot = df.pivot_table(
        index=["target_short", "split", "seed", "model"],
        columns="descriptor_family", values="rmse", aggfunc="mean"
    ).reset_index()
    rows = []
    contrasts = [
        ("full_geometry_gain_vs_compact", "D1_compact_geometry", "D2_full_geometry"),
        ("compact_topology_gain", "D1_compact_geometry", "D4_compact_geometry_plus_topology"),
        ("full_topology_gain", "D2_full_geometry", "D5_full_geometry_plus_topology"),
        ("redundancy_reduced_penalty_vs_full", "D2_full_geometry", "D6_redundancy_reduced_geometry"),
    ]
    for _, row in pivot.iterrows():
        base = {k: row[k] for k in ["target_short", "split", "seed", "model"]}
        for cname, d_base, d_new in contrasts:
            if d_base in row.index and d_new in row.index and pd.notna(row.get(d_base)) and pd.notna(row.get(d_new)):
                rows.append({**base, "contrast": cname, "rmse_base": row[d_base], "rmse_new": row[d_new], "delta_rmse_new_minus_base": row[d_new] - row[d_base], "improvement_rmse_base_minus_new": row[d_base] - row[d_new]})
    out = pd.DataFrame(rows)
    save_table(out, paths["tables"] / "descriptor_model_interaction_contrasts")
    return out


def compute_shortlist_overlap(paths: Dict[str, Path]) -> pd.DataFrame:
    """Compute pairwise top-k shortlist overlap between pipelines sharing target/split/seed/top-k."""
    files = list(paths["shortlists"].glob("shortlist__*.csv.gz"))
    if not files:
        return pd.DataFrame()
    logging.info("Computing shortlist overlap from %d shortlist files.", len(files))
    chunks = []
    for fp in files:
        try:
            sdf = pd.read_csv(fp, usecols=["target_short", "descriptor_family", "model", "split", "seed", "top_fraction", "mof_id"])
            chunks.append(sdf)
        except Exception as exc:
            logging.warning("Could not read shortlist %s: %s", fp, exc)
    if not chunks:
        return pd.DataFrame()
    all_s = pd.concat(chunks, ignore_index=True)
    rows = []
    for keys, sub in all_s.groupby(["target_short", "split", "seed", "top_fraction"]):
        groups = {}
        for (d, m), sdf in sub.groupby(["descriptor_family", "model"]):
            groups[(d, m)] = set(sdf["mof_id"].astype(str))
        for (d1, m1), (d2, m2) in combinations(groups.keys(), 2):
            s1, s2 = groups[(d1, m1)], groups[(d2, m2)]
            union = len(s1 | s2)
            jac = len(s1 & s2) / union if union else np.nan
            relation = "same_model_diff_descriptor" if m1 == m2 and d1 != d2 else "same_descriptor_diff_model" if d1 == d2 and m1 != m2 else "both_different"
            rows.append({
                "target_short": keys[0], "split": keys[1], "seed": keys[2], "top_fraction": keys[3],
                "descriptor_family_1": d1, "model_1": m1,
                "descriptor_family_2": d2, "model_2": m2,
                "relation": relation,
                "jaccard_overlap": jac,
            })
    out = pd.DataFrame(rows)
    save_table(out, paths["tables"] / "pairwise_shortlist_overlap")
    return out




# =============================================================================
# Publication robustness additions: QC, normalized-score decomposition, bootstrap CIs
# =============================================================================

def run_publication_sanity_checks(df: pd.DataFrame, families: Dict[str, Dict[str, Any]], paths: Dict[str, Path], cfg: PipelineConfig) -> Dict[str, pd.DataFrame]:
    """Run reviewer-facing sanity checks before/after benchmark execution.

    The aim is not to reject the dataset, but to document possible sources of
    leakage or artificial stability: duplicate identifiers, duplicate descriptor
    rows, target missingness, near-constant features, and split-group coverage.
    """
    log_stage("PUBLICATION_SANITY_CHECKS_START", "duplicates, target coverage, near-constant descriptors")
    outputs: Dict[str, pd.DataFrame] = {}

    id_col = "filename_norm" if "filename_norm" in df.columns else "filename"
    duplicate_id = df[id_col].astype(str).value_counts().reset_index()
    duplicate_id.columns = [id_col, "count"]
    duplicate_id = duplicate_id[duplicate_id["count"] > 1].copy()
    duplicate_summary = pd.DataFrame([{
        "check": "duplicate_mof_identifier",
        "identifier_column": id_col,
        "n_duplicate_identifiers": int(duplicate_id.shape[0]),
        "n_rows_in_duplicate_identifier_groups": int(duplicate_id["count"].sum()) if not duplicate_id.empty else 0,
        "status": "PASS" if duplicate_id.empty else "WARN",
    }])
    save_table(duplicate_summary, paths["qc"] / "publication_duplicate_identifier_summary")
    save_table(duplicate_id, paths["qc"] / "publication_duplicate_identifier_details")
    outputs["duplicate_identifier_summary"] = duplicate_summary

    target_rows = []
    for target in TARGET_COLUMNS:
        if target in df.columns:
            vals = pd.to_numeric(df[target], errors="coerce")
            target_rows.append({
                "target": target,
                "target_short": TARGET_SHORT_NAMES.get(target, target),
                "n_total": int(len(vals)),
                "n_nonmissing": int(vals.notna().sum()),
                "missing_fraction": float(vals.isna().mean()),
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "iqr": robust_iqr(vals.dropna().values),
                "mad": robust_mad(vals.dropna().values),
                "min": float(vals.min()),
                "median": float(vals.median()),
                "max": float(vals.max()),
            })
    target_coverage = pd.DataFrame(target_rows)
    save_table(target_coverage, paths["qc"] / "publication_target_coverage_and_scale")
    outputs["target_coverage"] = target_coverage

    # Feature-level QC across union of descriptor-family numeric/categorical inputs.
    feature_set: List[str] = []
    for spec in families.values():
        feature_set.extend(spec.get("numeric", []))
        feature_set.extend(spec.get("categorical", []))
    feature_set = sorted(set([f for f in feature_set if f in df.columns]))
    feature_rows = []
    for col in feature_set:
        ser = df[col]
        row = {
            "feature": col,
            "dtype": str(ser.dtype),
            "missing_fraction": float(ser.isna().mean()),
            "n_unique": int(ser.nunique(dropna=True)),
            "most_frequent_fraction": np.nan,
            "is_constant": False,
            "is_near_constant": False,
        }
        vc = ser.astype("object").where(ser.notna(), "__MISSING__").value_counts(dropna=False)
        if not vc.empty:
            row["most_frequent_fraction"] = float(vc.iloc[0] / max(1, len(ser)))
            row["is_constant"] = bool(row["n_unique"] <= 1)
            row["is_near_constant"] = bool(row["most_frequent_fraction"] >= cfg.near_constant_threshold)
        if pd.api.types.is_numeric_dtype(ser):
            vals = pd.to_numeric(ser, errors="coerce")
            row.update({
                "mean": float(vals.mean()),
                "std": float(vals.std()),
                "iqr": robust_iqr(vals.dropna().values),
                "min": float(vals.min()),
                "max": float(vals.max()),
            })
        feature_rows.append(row)
    feature_qc = pd.DataFrame(feature_rows)
    save_table(feature_qc, paths["qc"] / "publication_feature_quality_checks")
    outputs["feature_quality"] = feature_qc

    # Duplicate descriptor rows are not necessarily leakage, but if many rows share
    # identical compact/full geometry vectors and target values, reviewers may ask.
    duplicate_descriptor_rows = []
    for family_name, spec in families.items():
        numeric = [c for c in spec.get("numeric", []) if c in df.columns]
        categorical = [c for c in spec.get("categorical", []) if c in df.columns]
        cols = numeric + categorical
        if not cols:
            continue
        usable = df[cols].copy()
        dup_mask = usable.duplicated(keep=False)
        duplicate_descriptor_rows.append({
            "descriptor_family": family_name,
            "n_features_used_for_duplicate_check": len(cols),
            "n_rows_with_duplicate_descriptor_vector": int(dup_mask.sum()),
            "fraction_rows_with_duplicate_descriptor_vector": float(dup_mask.mean()),
        })
    dup_desc = pd.DataFrame(duplicate_descriptor_rows)
    save_table(dup_desc, paths["qc"] / "publication_duplicate_descriptor_vector_summary")
    outputs["duplicate_descriptor_vectors"] = dup_desc

    # Split-group coverage summary for transparency.
    group_rows = []
    for col in ["Crystalnet_clean", "geo_cluster", "mc_cluster", "func_cluster", "flig_cluster"]:
        if col in df.columns:
            vc = df[col].astype("object").where(df[col].notna(), "__MISSING__").value_counts(dropna=False)
            group_rows.append({
                "group_column": col,
                "n_groups_including_missing": int(vc.shape[0]),
                "n_groups_excluding_missing": int(df[col].nunique(dropna=True)),
                "missing_fraction": float(df[col].isna().mean()),
                "largest_group_fraction": float(vc.iloc[0] / max(1, len(df))) if not vc.empty else np.nan,
                "median_group_size": float(vc.median()) if not vc.empty else np.nan,
            })
    group_qc = pd.DataFrame(group_rows)
    save_table(group_qc, paths["qc"] / "publication_split_group_coverage")
    outputs["split_group_coverage"] = group_qc

    log_stage("PUBLICATION_SANITY_CHECKS_DONE", "QC tables saved under qc/")
    return outputs


def add_metric_robustness_columns(metrics_df: pd.DataFrame) -> pd.DataFrame:
    """Add within-target normalized columns used for robust decomposition/figures."""
    if metrics_df.empty:
        return metrics_df
    df = metrics_df.copy()
    if "rmse" in df.columns:
        df["rmse_div_target_mean_rmse"] = df.groupby("target_short")["rmse"].transform(lambda x: x / x.mean())
    if "mae" in df.columns:
        df["mae_div_target_mean_mae"] = df.groupby("target_short")["mae"].transform(lambda x: x / x.mean())
    # Job-level target-scale columns are already stored when available.
    return df


def variance_decomposition_for_metric(metrics_df: pd.DataFrame, metric_col: str, paths: Dict[str, Path], label: str) -> pd.DataFrame:
    """ANOVA/fallback decomposition for any scalar benchmark score.

    Lower-is-better metrics should be provided directly. Higher-is-better metrics
    should be transformed before calling this function.
    """
    if metrics_df.empty or metric_col not in metrics_df.columns:
        return pd.DataFrame()
    df = metrics_df.dropna(subset=[metric_col]).copy()
    if df.empty or df[metric_col].nunique(dropna=True) < 2:
        return pd.DataFrame()
    df["score_for_decomposition"] = df[metric_col].astype(float)
    rows = []
    if smf is not None and len(df) > 20:
        try:
            import statsmodels.api as sm
            formula = "score_for_decomposition ~ C(target_short) + C(split) + C(descriptor_family) + C(model) + C(descriptor_family):C(model)"
            model = smf.ols(formula, data=df).fit()
            anova = sm.stats.anova_lm(model, typ=2)
            ss_total = float(anova["sum_sq"].sum())
            for term, row in anova.iterrows():
                rows.append({
                    "metric": label,
                    "component": term,
                    "sum_sq": float(row["sum_sq"]),
                    "df": float(row["df"]),
                    "F": float(row.get("F", np.nan)) if pd.notna(row.get("F", np.nan)) else np.nan,
                    "p_value": float(row.get("PR(>F)", np.nan)) if pd.notna(row.get("PR(>F)", np.nan)) else np.nan,
                    "variance_fraction_eta2": float(row["sum_sq"] / ss_total) if ss_total else np.nan,
                    "method": "statsmodels_type2_anova",
                })
        except Exception as exc:
            logging.warning("ANOVA for %s failed; using fallback: %s", label, exc)
            rows = []
    if not rows:
        y = df["score_for_decomposition"].values
        total_var = float(np.var(y))
        for col in ["target_short", "split", "descriptor_family", "model"]:
            pred = df.groupby(col)["score_for_decomposition"].transform("mean").values
            rows.append({
                "metric": label,
                "component": col,
                "variance_fraction_eta2": float(np.var(pred) / total_var) if total_var > 0 else np.nan,
                "method": "marginal_group_mean_fallback",
            })
        dm = df.groupby(["descriptor_family", "model"])["score_for_decomposition"].transform("mean").values
        rows.append({
            "metric": label,
            "component": "descriptor_family:model",
            "variance_fraction_eta2": float(np.var(dm) / total_var) if total_var > 0 else np.nan,
            "method": "marginal_group_mean_fallback",
        })
    out = pd.DataFrame(rows)
    save_table(out, paths["tables"] / f"variance_decomposition_{safe_name(label)}")
    return out


def compute_metric_robustness_decompositions(metrics_df: pd.DataFrame, paths: Dict[str, Path]) -> pd.DataFrame:
    """Run decomposition under multiple target-scale normalisations."""
    if metrics_df.empty:
        return pd.DataFrame()
    df = add_metric_robustness_columns(metrics_df)
    metric_map = {
        "rmse_div_target_mean_rmse": "target_mean_normalized_rmse",
        "rmse_over_target_std": "test_std_normalized_rmse",
        "rmse_over_target_iqr": "test_iqr_normalized_rmse",
        "mae_div_target_mean_mae": "target_mean_normalized_mae",
        "mae_over_target_mad": "test_mad_normalized_mae",
    }
    chunks = []
    for col, label in metric_map.items():
        if col in df.columns and df[col].notna().sum() > 10:
            chunks.append(variance_decomposition_for_metric(df, col, paths, label))
    out = pd.concat([c for c in chunks if c is not None and not c.empty], ignore_index=True) if chunks else pd.DataFrame()
    if not out.empty:
        save_table(out, paths["tables"] / "variance_decomposition_metric_robustness_all")
        save_figure_dataset(out, paths["main_figure_data"] / "Figure_3_metric_robustness_decomposition_numeric_data")
    return out


def bootstrap_mean_ci(df: pd.DataFrame, value_col: str, group_cols: Sequence[str], n_boot: int, seed: int) -> pd.DataFrame:
    """Bootstrap mean and 95% CI for grouped scalar summaries."""
    if df.empty or value_col not in df.columns or n_boot <= 0:
        return pd.DataFrame()
    rng = np.random.default_rng(seed)
    rows = []
    for keys, sub in df.dropna(subset=[value_col]).groupby(list(group_cols)):
        vals = sub[value_col].astype(float).values
        if vals.size == 0:
            continue
        boot = []
        for _ in range(n_boot):
            sample = rng.choice(vals, size=vals.size, replace=True)
            boot.append(float(np.mean(sample)))
        keys_tuple = keys if isinstance(keys, tuple) else (keys,)
        rows.append({
            **{col: val for col, val in zip(group_cols, keys_tuple)},
            "metric": value_col,
            "n": int(vals.size),
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if vals.size > 1 else 0.0,
            "ci95_low": float(np.percentile(boot, 2.5)),
            "ci95_high": float(np.percentile(boot, 97.5)),
        })
    return pd.DataFrame(rows)


def compute_publication_bootstrap_tables(metrics_df: pd.DataFrame, var_robust_df: pd.DataFrame, model_tau_df: pd.DataFrame, descriptor_tau_df: pd.DataFrame, overlap_df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> Dict[str, pd.DataFrame]:
    """Create bootstrap CI tables for the paper's most reviewer-sensitive claims."""
    log_stage("BOOTSTRAP_CI_START", f"repeats={cfg.bootstrap_repeats}")
    outputs: Dict[str, pd.DataFrame] = {}
    if cfg.bootstrap_repeats <= 0:
        logging.warning("Bootstrap CIs disabled because --bootstrap-repeats <= 0.")
        return outputs

    if not metrics_df.empty:
        metrics_df = add_metric_robustness_columns(metrics_df)
        metric_cols = [c for c in [
            "rmse", "mae", "r2", "spearman_rho", "rmse_over_target_std", "rmse_over_target_iqr",
            "top_1pct_jaccard_vs_true_top", "top_5pct_jaccard_vs_true_top", "top_10pct_jaccard_vs_true_top",
            "top_5pct_enrichment_mean_true_over_test_mean", "top_5pct_regret",
        ] if c in metrics_df.columns]
        chunks = []
        for col in metric_cols:
            ci = bootstrap_mean_ci(metrics_df, col, ["target_short", "descriptor_family", "model"], cfg.bootstrap_repeats, cfg.bootstrap_seed)
            chunks.append(ci)
        metric_ci = pd.concat([c for c in chunks if not c.empty], ignore_index=True) if chunks else pd.DataFrame()
        save_table(metric_ci, paths["tables"] / "bootstrap_ci_model_descriptor_metrics")
        outputs["metric_ci"] = metric_ci

        model_win = []
        for keys, sub in metrics_df.dropna(subset=["rmse"]).groupby(["target_short", "split", "seed", "descriptor_family"]):
            means = sub.groupby("model")["rmse"].mean().sort_values()
            if not means.empty:
                model_win.append({"target_short": keys[0], "split": keys[1], "seed": keys[2], "descriptor_family": keys[3], "winner": means.index[0]})
        model_win_df = pd.DataFrame(model_win)
        if not model_win_df.empty:
            wf = model_win_df["winner"].value_counts(normalize=True).rename("win_frequency").reset_index().rename(columns={"index": "model", "winner": "model"})
            save_table(wf, paths["tables"] / "bootstrap_source_model_win_frequency")
            # Bootstrap categorical win frequencies by resampling contexts.
            rng = np.random.default_rng(cfg.bootstrap_seed)
            rows = []
            winners = sorted(model_win_df["winner"].unique())
            vals = model_win_df["winner"].values
            for w in winners:
                boot = []
                for _ in range(cfg.bootstrap_repeats):
                    sample = rng.choice(vals, size=len(vals), replace=True)
                    boot.append(float(np.mean(sample == w)))
                rows.append({"model": w, "win_frequency": float(np.mean(vals == w)), "ci95_low": float(np.percentile(boot, 2.5)), "ci95_high": float(np.percentile(boot, 97.5)), "n_contexts": int(len(vals))})
            model_win_ci = pd.DataFrame(rows)
            save_table(model_win_ci, paths["tables"] / "bootstrap_ci_model_win_frequency")
            outputs["model_win_ci"] = model_win_ci

    if var_robust_df is not None and not var_robust_df.empty:
        save_table(var_robust_df, paths["tables"] / "bootstrap_context_variance_decomposition_metric_robustness")
        outputs["variance_metric_robustness"] = var_robust_df

    if model_tau_df is not None and not model_tau_df.empty:
        ci = bootstrap_mean_ci(model_tau_df, "kendall_tau_model_rankings", ["target_short"], cfg.bootstrap_repeats, cfg.bootstrap_seed)
        save_table(ci, paths["tables"] / "bootstrap_ci_model_ranking_stability")
        outputs["model_tau_ci"] = ci
    if descriptor_tau_df is not None and not descriptor_tau_df.empty:
        ci = bootstrap_mean_ci(descriptor_tau_df, "kendall_tau_descriptor_rankings", ["target_short"], cfg.bootstrap_repeats, cfg.bootstrap_seed)
        save_table(ci, paths["tables"] / "bootstrap_ci_descriptor_ranking_stability")
        outputs["descriptor_tau_ci"] = ci
    if overlap_df is not None and not overlap_df.empty:
        ci = bootstrap_mean_ci(overlap_df, "jaccard_overlap", ["relation", "top_fraction"], cfg.bootstrap_repeats, cfg.bootstrap_seed)
        save_table(ci, paths["tables"] / "bootstrap_ci_shortlist_overlap")
        outputs["shortlist_overlap_ci"] = ci

    log_stage("BOOTSTRAP_CI_DONE", f"tables={list(outputs.keys())}")
    return outputs


def create_claim_robustness_table(metrics_df: pd.DataFrame, var_df: pd.DataFrame, var_robust_df: pd.DataFrame, model_tau_df: pd.DataFrame, descriptor_tau_df: pd.DataFrame, overlap_df: pd.DataFrame, interaction_df: pd.DataFrame, paths: Dict[str, Path]) -> pd.DataFrame:
    """Create a concise claim-level robustness table for manuscript/SI use."""
    rows = []
    descriptor_frac = model_frac = interaction_frac = np.nan
    if var_df is not None and not var_df.empty and "component" in var_df.columns:
        vf = var_df.set_index("component")["variance_fraction_eta2"].to_dict()
        descriptor_frac = vf.get("C(descriptor_family)", vf.get("descriptor_family", np.nan))
        model_frac = vf.get("C(model)", vf.get("model", np.nan))
        interaction_frac = vf.get("C(descriptor_family):C(model)", vf.get("descriptor_family:model", np.nan))

    robust_descriptor_dominance = "not_tested"
    if var_robust_df is not None and not var_robust_df.empty:
        wide_rows = []
        for metric, sub in var_robust_df.groupby("metric"):
            vv = sub.set_index("component")["variance_fraction_eta2"].to_dict()
            d = vv.get("C(descriptor_family)", vv.get("descriptor_family", np.nan))
            m = vv.get("C(model)", vv.get("model", np.nan))
            wide_rows.append({"metric": metric, "descriptor_fraction": d, "model_fraction": m, "descriptor_exceeds_model": bool(pd.notna(d) and pd.notna(m) and d > m)})
        robust_summary = pd.DataFrame(wide_rows)
        save_table(robust_summary, paths["tables"] / "claim_support_metric_robustness_descriptor_vs_model")
        if not robust_summary.empty:
            n_pass = int(robust_summary["descriptor_exceeds_model"].sum())
            robust_descriptor_dominance = f"{n_pass}/{len(robust_summary)} metric normalisations"

    rows.append({
        "claim": "Descriptor-family effects are a major determinant of benchmark outcomes.",
        "primary_diagnostic": "ANOVA/fallback variance fraction for descriptor_family on normalized RMSE",
        "primary_value": descriptor_frac,
        "robustness_check": "Repeated under mean-, standard-deviation-, IQR-, and MAD-normalised metrics",
        "robustness_status": robust_descriptor_dominance,
        "recommended_wording": "Report representation sensitivity before algorithm-superiority claims; scope to ARC-MOF-derived adsorption tasks.",
    })
    rows.append({
        "claim": "Model rankings are conditional on descriptor representation.",
        "primary_diagnostic": "Kendall tau of model rankings across descriptor families",
        "primary_value": float(model_tau_df["kendall_tau_model_rankings"].mean()) if model_tau_df is not None and not model_tau_df.empty else np.nan,
        "robustness_check": "Repeated across targets, splits, and seeds",
        "robustness_status": "available" if model_tau_df is not None and not model_tau_df.empty else "not_available",
        "recommended_wording": "Discuss ranking volatility rather than claiming a universally best model.",
    })
    rows.append({
        "claim": "Descriptor rankings are conditional on model class.",
        "primary_diagnostic": "Kendall tau of descriptor rankings across model classes",
        "primary_value": float(descriptor_tau_df["kendall_tau_descriptor_rankings"].mean()) if descriptor_tau_df is not None and not descriptor_tau_df.empty else np.nan,
        "robustness_check": "Repeated across targets, splits, and seeds",
        "robustness_status": "available" if descriptor_tau_df is not None and not descriptor_tau_df.empty else "not_available",
        "recommended_wording": "Report descriptor x model interaction instead of treating descriptor families as model-independent.",
    })
    rows.append({
        "claim": "Similar prediction errors can lead to different high-performing MOF shortlists.",
        "primary_diagnostic": "Top-k Jaccard overlap and enrichment/regret metrics",
        "primary_value": float(overlap_df["jaccard_overlap"].mean()) if overlap_df is not None and not overlap_df.empty else np.nan,
        "robustness_check": "Top 1%, 5%, and 10% candidate lists; same-model/different-descriptor and same-descriptor/different-model comparisons",
        "robustness_status": "available" if overlap_df is not None and not overlap_df.empty else "not_available",
        "recommended_wording": "Treat candidate identity stability as a co-primary screening endpoint alongside RMSE.",
    })
    rows.append({
        "claim": "Descriptor-model interactions are practically relevant.",
        "primary_diagnostic": "Contrast table for compact-to-full geometry, topology addition, and redundancy pruning",
        "primary_value": interaction_frac,
        "robustness_check": "Contrasts stratified by target, split, seed, and model",
        "robustness_status": "available" if interaction_df is not None and not interaction_df.empty else "not_available",
        "recommended_wording": "Interpret topology as one representation family rather than as the sole mechanistic hypothesis.",
    })
    out = pd.DataFrame(rows)
    save_table(out, paths["tables"] / "Table_4_claim_robustness_summary")
    return out


def create_figure3b_metric_robustness(var_robust_df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> None:
    """Create an additional main/SI-ready figure showing variance-decomposition robustness."""
    if var_robust_df is None or var_robust_df.empty:
        return
    save_figure_dataset(var_robust_df, paths["main_figure_data"] / "Figure_3b_metric_robustness_numeric_data")
    plot = var_robust_df.copy()
    # Prefer the publication-relevant components.
    keep = ["C(descriptor_family)", "C(model)", "C(descriptor_family):C(model)", "descriptor_family", "model", "descriptor_family:model", "C(split)", "split"]
    plot = plot[plot["component"].isin(keep)].copy()
    if plot.empty:
        return
    pivot = plot.pivot_table(index="component", columns="metric", values="variance_fraction_eta2", aggfunc="mean")
    fig, ax = plt.subplots(figsize=(12, max(5, 0.5 * len(pivot))))
    pivot.plot(kind="barh", ax=ax)
    ax.set_xlabel("variance fraction")
    ax.set_title("Figure 3b. Robustness of variance decomposition to score normalisation")
    ax.grid(axis="x", alpha=0.25)
    save_figure(fig, paths["main_figures"] / "Figure_3b_metric_robustness_variance_decomposition", cfg.dpi)

# =============================================================================
# Figures: main manuscript and supplementary information
# =============================================================================

def heatmap(ax: plt.Axes, data: pd.DataFrame, title: str, cbar_label: str) -> None:
    """Small dependency-free heatmap helper."""
    if data.empty:
        ax.text(0.5, 0.5, "No data", ha="center", va="center")
        ax.set_title(title)
        return
    arr = data.values.astype(float)
    im = ax.imshow(arr, aspect="auto")
    ax.set_xticks(np.arange(data.shape[1]))
    ax.set_yticks(np.arange(data.shape[0]))
    ax.set_xticklabels(data.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(data.index, fontsize=8)
    ax.set_title(title, fontsize=11)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            val = arr[i, j]
            if np.isfinite(val):
                ax.text(j, i, f"{val:.2f}", ha="center", va="center", fontsize=6)
    cbar = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label, fontsize=8)


def create_figure1_conceptual(paths: Dict[str, Path], cfg: PipelineConfig) -> None:
    """Figure 1: conceptual design schematic."""
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis("off")

    boxes = [
        (0.03, 0.62, 0.18, 0.22, "ARC-MOF inputs\ngeometry + topology\nCO$_2$/CH$_4$ targets"),
        (0.28, 0.62, 0.18, 0.22, "Descriptor families\ncompact geometry\nfull geometry\ntopology\ncombined\npruned"),
        (0.53, 0.62, 0.18, 0.22, "Model panel\nlinear\nlocal\ntree\nboosting\nneural"),
        (0.78, 0.62, 0.18, 0.22, "Controlled axes\ntargets\nsplits\nseeds"),
        (0.14, 0.18, 0.20, 0.24, "Prediction outcomes\nRMSE, MAE, R$^2$\nSpearman rank"),
        (0.40, 0.18, 0.20, 0.24, "Benchmark conclusions\nvariance fractions\nrank stability\nwin frequency"),
        (0.66, 0.18, 0.20, 0.24, "Screening outcomes\ntop-k overlap\nelite enrichment\nregret"),
    ]
    save_figure_dataset(pd.DataFrame(boxes, columns=["x", "y", "width", "height", "label"]), paths["main_figure_data"] / "Figure_1_conceptual_design_boxes")
    for x, y, w, h, label in boxes:
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02", linewidth=1.2, facecolor="white", edgecolor="black")
        ax.add_patch(patch)
        ax.text(x + w/2, y + h/2, label, ha="center", va="center", fontsize=10)
    arrows = [((0.21, 0.73), (0.28, 0.73)), ((0.46, 0.73), (0.53, 0.73)), ((0.71, 0.73), (0.78, 0.73)),
              ((0.87, 0.62), (0.76, 0.42)), ((0.62, 0.62), (0.50, 0.42)), ((0.37, 0.62), (0.25, 0.42))]
    for start, end in arrows:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="->", mutation_scale=15, linewidth=1.0))
    ax.text(0.5, 0.95, "Representation-centric audit: benchmark conclusions are the object of study", ha="center", fontsize=14, fontweight="bold")
    save_figure(fig, paths["main_figures"] / "Figure_1_conceptual_design", cfg.dpi)


def create_figure2_performance_matrix(metrics_df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> None:
    """Figure 2: performance heatmaps for four targets.

    Numeric source data are saved under figure_data/main so the heatmaps can be
    redrawn without re-running models.
    """
    if metrics_df.empty:
        return
    df = metrics_df.copy()
    df["normalized_rmse"] = df.groupby("target_short")["rmse"].transform(lambda x: x / x.mean())
    fig_cols = [c for c in ["target_short", "descriptor_family", "model", "split", "seed", "rmse", "normalized_rmse", "rmse_over_target_std", "rmse_over_target_iqr", "mae", "mae_over_target_mad", "r2", "spearman_rho"] if c in df.columns]
    fig_data = df[fig_cols].copy()
    save_figure_dataset(fig_data, paths["main_figure_data"] / "Figure_2_performance_matrix_numeric_data")

    targets = list(TARGET_SHORT_NAMES.values())
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, target in zip(axes.ravel(), targets):
        sub = df[df["target_short"].eq(target)]
        mat = sub.pivot_table(index="descriptor_family", columns="model", values="normalized_rmse", aggfunc="mean")
        save_figure_dataset(mat.reset_index(), paths["main_figure_data"] / f"Figure_2_heatmap_{safe_name(target)}")
        heatmap(ax, mat, target, "mean normalized RMSE")
    fig.suptitle("Figure 2. Descriptor-family x model performance matrix", fontsize=15, fontweight="bold")
    save_figure(fig, paths["main_figures"] / "Figure_2_performance_matrix_normalized_rmse", cfg.dpi)


def create_figure3_variance_decomposition(var_df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> None:
    """Figure 3: variance decomposition."""
    if var_df.empty:
        return
    save_figure_dataset(var_df, paths["main_figure_data"] / "Figure_3_variance_decomposition_numeric_data")
    df = var_df.copy()
    df = df[df["component"].astype(str).str.lower().ne("residual")]
    df = df.sort_values("variance_fraction_eta2", ascending=True)
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(df["component"].astype(str), df["variance_fraction_eta2"].astype(float))
    ax.set_xlabel("Fraction of benchmark score variation")
    ax.set_title("Figure 3. ANOVA-style decomposition of normalized RMSE")
    ax.grid(axis="x", alpha=0.25)
    save_figure(fig, paths["main_figures"] / "Figure_3_variance_decomposition", cfg.dpi)


def create_figure4_ranking_stability(model_tau_df: pd.DataFrame, descriptor_tau_df: pd.DataFrame, model_win_df: pd.DataFrame, descriptor_win_df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> None:
    """Figure 4: ranking stability and win frequencies."""
    save_figure_dataset(model_tau_df, paths["main_figure_data"] / "Figure_4a_model_tau_numeric_data")
    save_figure_dataset(descriptor_tau_df, paths["main_figure_data"] / "Figure_4b_descriptor_tau_numeric_data")
    save_figure_dataset(model_win_df, paths["main_figure_data"] / "Figure_4c_model_win_frequency_numeric_data")
    save_figure_dataset(descriptor_win_df, paths["main_figure_data"] / "Figure_4d_descriptor_win_frequency_numeric_data")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    if not model_tau_df.empty:
        vals = model_tau_df["kendall_tau_model_rankings"].dropna().values
        ax.hist(vals, bins=15)
        ax.axvline(np.nanmedian(vals) if len(vals) else 0, linestyle="--", linewidth=1)
        ax.set_xlabel("Kendall tau")
        ax.set_ylabel("count")
    ax.set_title("a. Model-ranking stability across descriptors")

    ax = axes[0, 1]
    if not descriptor_tau_df.empty:
        vals = descriptor_tau_df["kendall_tau_descriptor_rankings"].dropna().values
        ax.hist(vals, bins=15)
        ax.axvline(np.nanmedian(vals) if len(vals) else 0, linestyle="--", linewidth=1)
        ax.set_xlabel("Kendall tau")
        ax.set_ylabel("count")
    ax.set_title("b. Descriptor-ranking stability across models")

    ax = axes[1, 0]
    if not model_win_df.empty:
        counts = model_win_df["winning_model"].value_counts(normalize=True).sort_values()
        counts_df = counts.rename("win_frequency").reset_index().rename(columns={"index": "model", "winning_model": "model"})
        save_figure_dataset(counts_df, paths["main_figure_data"] / "Figure_4c_model_win_frequency_plot_data")
        ax.barh(counts.index.astype(str), counts.values)
        ax.set_xlabel("win frequency")
    ax.set_title("c. Model win frequency")

    ax = axes[1, 1]
    if not descriptor_win_df.empty:
        counts = descriptor_win_df["winning_descriptor_family"].value_counts(normalize=True).sort_values()
        counts_df = counts.rename("win_frequency").reset_index().rename(columns={"index": "descriptor_family", "winning_descriptor_family": "descriptor_family"})
        save_figure_dataset(counts_df, paths["main_figure_data"] / "Figure_4d_descriptor_win_frequency_plot_data")
        ax.barh(counts.index.astype(str), counts.values)
        ax.set_xlabel("win frequency")
    ax.set_title("d. Descriptor-family win frequency")

    fig.suptitle("Figure 4. Ranking stability of benchmark conclusions", fontsize=15, fontweight="bold")
    save_figure(fig, paths["main_figures"] / "Figure_4_ranking_stability", cfg.dpi)


def create_figure5_screening(metrics_df: pd.DataFrame, overlap_df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> None:
    """Figure 5: screening consequence map."""
    if metrics_df.empty:
        return
    save_figure_dataset(metrics_df, paths["main_figure_data"] / "Figure_5_screening_metrics_numeric_data")
    save_figure_dataset(overlap_df, paths["main_figure_data"] / "Figure_5_shortlist_overlap_numeric_data")

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    ax = axes[0, 0]
    if not overlap_df.empty:
        sub = overlap_df[overlap_df["relation"].eq("same_model_diff_descriptor")]
        p = sub.pivot_table(index="top_fraction", columns="target_short", values="jaccard_overlap", aggfunc="mean")
        save_figure_dataset(p.reset_index(), paths["main_figure_data"] / "Figure_5a_topk_overlap_same_model_diff_descriptor")
        if not p.empty:
            heatmap(ax, p, "a. Top-k overlap across descriptors\n(same model)", "Jaccard")
        else:
            ax.text(0.5, 0.5, "No overlap data", ha="center")
    else:
        ax.text(0.5, 0.5, "No overlap data", ha="center")

    ax = axes[0, 1]
    if not overlap_df.empty:
        sub = overlap_df[overlap_df["relation"].eq("same_descriptor_diff_model")]
        p = sub.pivot_table(index="top_fraction", columns="target_short", values="jaccard_overlap", aggfunc="mean")
        save_figure_dataset(p.reset_index(), paths["main_figure_data"] / "Figure_5b_topk_overlap_same_descriptor_diff_model")
        if not p.empty:
            heatmap(ax, p, "b. Top-k overlap across models\n(same descriptor)", "Jaccard")
        else:
            ax.text(0.5, 0.5, "No overlap data", ha="center")
    else:
        ax.text(0.5, 0.5, "No overlap data", ha="center")

    ax = axes[1, 0]
    cols = ["rmse", "top_5pct_enrichment_mean_true_over_test_mean"]
    if all(c in metrics_df.columns for c in cols):
        plot_df = metrics_df[["target_short", "descriptor_family", "model", "split", "seed"] + cols].dropna()
        save_figure_dataset(plot_df, paths["main_figure_data"] / "Figure_5c_enrichment_versus_rmse")
        ax.scatter(plot_df["rmse"], plot_df["top_5pct_enrichment_mean_true_over_test_mean"], alpha=0.5)
        ax.set_xlabel("RMSE")
        ax.set_ylabel("top-5% enrichment")
    ax.set_title("c. Screening enrichment versus RMSE")

    ax = axes[1, 1]
    regret_col = "top_5pct_regret"
    if regret_col in metrics_df.columns:
        data = metrics_df.groupby("descriptor_family")[regret_col].mean().sort_values()
        save_figure_dataset(data.rename(regret_col).reset_index(), paths["main_figure_data"] / "Figure_5d_top5_regret_by_descriptor")
        ax.barh(data.index.astype(str), data.values)
        ax.set_xlabel("mean top-5% regret")
    ax.set_title("d. Candidate-selection regret by descriptor")

    fig.suptitle("Figure 5. Screening consequences of representation choice", fontsize=15, fontweight="bold")
    save_figure(fig, paths["main_figures"] / "Figure_5_screening_consequence_map", cfg.dpi)


def create_figure6_interaction_atlas(interaction_df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> None:
    """Figure 6: descriptor-model interaction atlas."""
    if interaction_df.empty:
        return
    save_figure_dataset(interaction_df, paths["main_figure_data"] / "Figure_6_descriptor_model_interaction_numeric_data")
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    contrasts = [
        "full_geometry_gain_vs_compact",
        "compact_topology_gain",
        "full_topology_gain",
        "redundancy_reduced_penalty_vs_full",
    ]
    for ax, contrast in zip(axes.ravel(), contrasts):
        sub = interaction_df[interaction_df["contrast"].eq(contrast)]
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center")
        else:
            p = sub.pivot_table(index="model", columns="target_short", values="improvement_rmse_base_minus_new", aggfunc="mean")
            save_figure_dataset(p.reset_index(), paths["main_figure_data"] / f"Figure_6_{safe_name(contrast)}")
            heatmap(ax, p, contrast.replace("_", " "), "RMSE improvement")
    fig.suptitle("Figure 6. Descriptor-model interaction atlas", fontsize=15, fontweight="bold")
    save_figure(fig, paths["main_figures"] / "Figure_6_descriptor_model_interaction_atlas", cfg.dpi)


def create_si_figures(df: pd.DataFrame, metrics_df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> None:
    """Create supplementary diagnostic figures S1--S16 and save their numeric data.

    The SI blueprint intentionally documents not only final performance but also
    data completeness, descriptor distributions, split diagnostics, ranking
    uncertainty, shortlist consequences, and optional feature-attribution outputs.
    """
    geometry_cols = discover_geometry_columns(df)
    cluster_cols = [c for c in ["Crystalnet_clean", "geo_cluster", "mc_cluster", "func_cluster", "flig_cluster"] if c in df.columns]

    # -------------------- S1: missingness and completeness --------------------
    miss_cols = [c for c in TARGET_COLUMNS + geometry_cols + cluster_cols if c in df.columns]
    miss = df[miss_cols].isna().mean().sort_values(ascending=False) if miss_cols else pd.Series(dtype=float)
    miss_df = miss.rename("missing_fraction").reset_index().rename(columns={"index": "column"})
    save_figure_dataset(miss_df, paths["si_figure_data"] / "SI_Figure_S1_missingness_numeric_data")
    fig, ax = plt.subplots(figsize=(10, max(5, 0.22 * max(len(miss), 1))))
    if not miss.empty:
        ax.barh(miss.index[::-1].astype(str), miss.values[::-1])
    ax.set_xlabel("missing fraction")
    ax.set_title("SI Figure S1. Missingness across targets, descriptors, and split labels")
    save_figure(fig, paths["si_figures"] / "SI_Figure_S1_missingness", cfg.dpi)

    # -------------------- S2: target distributions --------------------
    hist_rows = []
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for ax, t in zip(axes.ravel(), TARGET_COLUMNS):
        if t in df.columns:
            vals = df[t].dropna().astype(float).values
            counts, bins = np.histogram(vals, bins=60)
            for i, count in enumerate(counts):
                hist_rows.append({"target": t, "target_short": TARGET_SHORT_NAMES.get(t, t), "bin_left": bins[i], "bin_right": bins[i+1], "count": int(count)})
            ax.hist(vals, bins=60)
            ax.set_title(TARGET_SHORT_NAMES.get(t, t))
            ax.set_xlabel("uptake (mmol/g)")
            ax.set_ylabel("count")
    save_figure_dataset(pd.DataFrame(hist_rows), paths["si_figure_data"] / "SI_Figure_S2_target_distribution_histograms")
    fig.suptitle("SI Figure S2. Adsorption target distributions", fontsize=14, fontweight="bold")
    save_figure(fig, paths["si_figures"] / "SI_Figure_S2_target_distributions", cfg.dpi)

    # -------------------- S3: target-target relationships --------------------
    target_cols = [t for t in TARGET_COLUMNS if t in df.columns]
    if len(target_cols) >= 2:
        target_corr = df[target_cols].corr(method="spearman")
        save_figure_dataset(target_corr.reset_index(), paths["si_figure_data"] / "SI_Figure_S3_target_target_spearman_correlation")
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(target_corr.values, vmin=-1, vmax=1)
        ax.set_xticks(range(len(target_corr.columns)))
        ax.set_yticks(range(len(target_corr.index)))
        labels = [TARGET_SHORT_NAMES.get(c, c) for c in target_corr.columns]
        ax.set_xticklabels(labels, rotation=45, ha="right")
        ax.set_yticklabels(labels)
        for i in range(target_corr.shape[0]):
            for j in range(target_corr.shape[1]):
                ax.text(j, i, f"{target_corr.iloc[i, j]:.2f}", ha="center", va="center", fontsize=9)
        fig.colorbar(im, ax=ax, label="Spearman rho")
        ax.set_title("SI Figure S3. Target--target rank relationships")
        save_figure(fig, paths["si_figures"] / "SI_Figure_S3_target_target_relationships", cfg.dpi)

    # -------------------- S4: numeric descriptor distributions --------------------
    if geometry_cols:
        desc_rows = []
        for c in geometry_cols:
            vals = df[c].dropna().astype(float)
            desc_rows.append({
                "descriptor": c, "n": int(vals.shape[0]), "missing_fraction": float(df[c].isna().mean()),
                "mean": float(vals.mean()), "std": float(vals.std()), "min": float(vals.min()),
                "q05": float(vals.quantile(0.05)), "median": float(vals.median()),
                "q95": float(vals.quantile(0.95)), "max": float(vals.max()),
            })
        save_figure_dataset(pd.DataFrame(desc_rows), paths["si_figure_data"] / "SI_Figure_S4_descriptor_distribution_summary")
        n = len(geometry_cols)
        ncols = 4
        nrows = int(math.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(14, 3 * nrows))
        axes_flat = np.ravel(axes)
        for ax, c in zip(axes_flat, geometry_cols):
            vals = df[c].dropna().astype(float).values
            lo, hi = np.nanpercentile(vals, [1, 99]) if len(vals) else (0, 1)
            vals_plot = vals[(vals >= lo) & (vals <= hi)] if len(vals) else vals
            ax.hist(vals_plot, bins=50)
            ax.set_title(c, fontsize=9)
        for ax in axes_flat[len(geometry_cols):]:
            ax.axis("off")
        fig.suptitle("SI Figure S4. Geometry descriptor distributions", fontsize=14, fontweight="bold")
        save_figure(fig, paths["si_figures"] / "SI_Figure_S4_descriptor_distributions", cfg.dpi)

    # -------------------- S5: descriptor correlation map --------------------
    if len(geometry_cols) > 2:
        corr = df[geometry_cols].corr(method="spearman")
        save_figure_dataset(corr.reset_index(), paths["si_figure_data"] / "SI_Figure_S5_geometry_spearman_correlation")
        fig, ax = plt.subplots(figsize=(11, 9))
        im = ax.imshow(corr.values, aspect="auto", vmin=-1, vmax=1)
        ax.set_xticks(range(len(corr.columns)))
        ax.set_yticks(range(len(corr.index)))
        ax.set_xticklabels(corr.columns, rotation=90, fontsize=7)
        ax.set_yticklabels(corr.index, fontsize=7)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Spearman correlation")
        ax.set_title("SI Figure S5. Geometry descriptor correlation map")
        save_figure(fig, paths["si_figures"] / "SI_Figure_S5_descriptor_correlation_map", cfg.dpi)
        corr.to_csv(paths["tables"] / "SI_Table_geometry_spearman_correlation.csv")

    # -------------------- S6: topology frequency distribution --------------------
    if "Crystalnet_clean" in df.columns:
        top_counts = df["Crystalnet_clean"].astype(str).value_counts().reset_index()
        top_counts.columns = ["topology", "count"]
        top_counts["fraction"] = top_counts["count"] / max(1, len(df))
        save_table(top_counts, paths["tables"] / "SI_Table_topology_frequency")
        save_figure_dataset(top_counts, paths["si_figure_data"] / "SI_Figure_S6_topology_frequency_distribution")
        fig, ax = plt.subplots(figsize=(11, 6))
        plot_counts = top_counts.head(30).iloc[::-1]
        ax.barh(plot_counts["topology"], plot_counts["count"])
        ax.set_xlabel("number of MOFs")
        ax.set_title("SI Figure S6. Most frequent topology labels")
        save_figure(fig, paths["si_figures"] / "SI_Figure_S6_topology_frequency_distribution", cfg.dpi)

    # -------------------- S7: split diagnostics --------------------
    rows = []
    for c in cluster_cols:
        rows.append({
            "group_column": c,
            "nonmissing_fraction": float(df[c].notna().mean()),
            "n_groups": int(df[c].nunique(dropna=True)),
            "largest_group_size": int(df[c].value_counts(dropna=True).max()) if df[c].notna().any() else 0,
            "median_group_size": float(df[c].value_counts(dropna=True).median()) if df[c].notna().any() else np.nan,
        })
    split_diag = pd.DataFrame(rows)
    save_table(split_diag, paths["tables"] / "SI_Table_split_group_diagnostics")
    save_figure_dataset(split_diag, paths["si_figure_data"] / "SI_Figure_S7_split_diagnostics")
    fig, ax = plt.subplots(figsize=(8, 5))
    if not split_diag.empty:
        ax.bar(split_diag["group_column"].astype(str), split_diag["n_groups"].astype(float))
        ax.set_yscale("log")
        ax.tick_params(axis="x", rotation=35)
    ax.set_ylabel("number of groups (log scale)")
    ax.set_title("SI Figure S7. Grouped-split label diversity")
    save_figure(fig, paths["si_figures"] / "SI_Figure_S7_split_diagnostics", cfg.dpi)

    # Remaining SI figures need completed benchmark metrics.
    if metrics_df.empty:
        return

    # -------------------- S8: full RMSE heatmaps for all split types --------------------
    save_figure_dataset(metrics_df, paths["si_figure_data"] / "SI_Figure_S8_S9_full_metrics_numeric_data")
    splits = sorted(metrics_df["split"].dropna().unique())
    targets = sorted(metrics_df["target_short"].dropna().unique())
    rows_n = max(1, len(targets))
    cols_n = max(1, len(splits))
    fig, axes = plt.subplots(rows_n, cols_n, figsize=(5 * cols_n, 3.8 * rows_n), squeeze=False)
    for i, target in enumerate(targets):
        for j, split in enumerate(splits):
            sub = metrics_df[(metrics_df["target_short"].eq(target)) & (metrics_df["split"].eq(split))]
            mat = sub.pivot_table(index="descriptor_family", columns="model", values="rmse", aggfunc="mean")
            heatmap(axes[i, j], mat, f"{target} | {split}", "RMSE")
    fig.suptitle("SI Figure S8. Full RMSE heatmaps for all split types", fontsize=14, fontweight="bold")
    save_figure(fig, paths["si_figures"] / "SI_Figure_S8_full_rmse_heatmaps", cfg.dpi)

    # -------------------- S9: full Spearman heatmaps for all split types --------------------
    if "spearman_rho" in metrics_df.columns:
        fig, axes = plt.subplots(rows_n, cols_n, figsize=(5 * cols_n, 3.8 * rows_n), squeeze=False)
        for i, target in enumerate(targets):
            for j, split in enumerate(splits):
                sub = metrics_df[(metrics_df["target_short"].eq(target)) & (metrics_df["split"].eq(split))]
                mat = sub.pivot_table(index="descriptor_family", columns="model", values="spearman_rho", aggfunc="mean")
                heatmap(axes[i, j], mat, f"{target} | {split}", "Spearman rho")
        fig.suptitle("SI Figure S9. Full Spearman heatmaps for all split types", fontsize=14, fontweight="bold")
        save_figure(fig, paths["si_figures"] / "SI_Figure_S9_full_spearman_heatmaps", cfg.dpi)

    # -------------------- S10: variance-decomposition robustness --------------------
    robust_rows = []
    for metric in ["rmse", "mae", "spearman_rho"]:
        if metric not in metrics_df.columns:
            continue
        sub = metrics_df.dropna(subset=[metric]).copy()
        if sub.empty:
            continue
        if metric in ["rmse", "mae"]:
            sub["metric_norm"] = sub.groupby("target_short")[metric].transform(lambda x: x / x.mean())
        else:
            # Higher is better for Spearman; transform to a loss-like quantity.
            sub["metric_norm"] = 1 - sub[metric]
        total_var = float(np.var(sub["metric_norm"].values))
        for col in ["target_short", "split", "descriptor_family", "model"]:
            pred = sub.groupby(col)["metric_norm"].transform("mean").values
            frac = float(np.var(pred) / total_var) if total_var > 0 else np.nan
            robust_rows.append({"metric": metric, "component": col, "variance_fraction_fallback": frac})
        dm = sub.groupby(["descriptor_family", "model"])["metric_norm"].transform("mean").values
        robust_rows.append({"metric": metric, "component": "descriptor_family:model", "variance_fraction_fallback": float(np.var(dm) / total_var) if total_var > 0 else np.nan})
    robust_df = pd.DataFrame(robust_rows)
    save_table(robust_df, paths["tables"] / "SI_Table_variance_decomposition_robustness")
    save_figure_dataset(robust_df, paths["si_figure_data"] / "SI_Figure_S10_variance_decomposition_robustness")
    if not robust_df.empty:
        fig, ax = plt.subplots(figsize=(10, 6))
        pivot = robust_df.pivot_table(index="component", columns="metric", values="variance_fraction_fallback", aggfunc="mean")
        pivot.plot(kind="barh", ax=ax)
        ax.set_xlabel("fallback variance fraction")
        ax.set_title("SI Figure S10. Variance-decomposition robustness across metrics")
        save_figure(fig, paths["si_figures"] / "SI_Figure_S10_variance_decomposition_robustness", cfg.dpi)

    # -------------------- S11/S12: ranking Kendall matrices --------------------
    model_tau_path = paths["tables"] / "model_ranking_stability_across_descriptors.csv"
    desc_tau_path = paths["tables"] / "descriptor_ranking_stability_across_models.csv"
    if model_tau_path.exists():
        model_tau = pd.read_csv(model_tau_path)
        save_figure_dataset(model_tau, paths["si_figure_data"] / "SI_Figure_S11_model_ranking_kendall_numeric_data")
        if not model_tau.empty:
            mat = model_tau.pivot_table(index="descriptor_family_1", columns="descriptor_family_2", values="kendall_tau_model_rankings", aggfunc="mean")
            fig, ax = plt.subplots(figsize=(9, 7))
            heatmap(ax, mat, "SI Figure S11. Model-ranking Kendall tau across descriptor pairs", "Kendall tau")
            save_figure(fig, paths["si_figures"] / "SI_Figure_S11_model_ranking_kendall_matrices", cfg.dpi)
    if desc_tau_path.exists():
        desc_tau = pd.read_csv(desc_tau_path)
        save_figure_dataset(desc_tau, paths["si_figure_data"] / "SI_Figure_S12_descriptor_ranking_kendall_numeric_data")
        if not desc_tau.empty:
            mat = desc_tau.pivot_table(index="model_1", columns="model_2", values="kendall_tau_descriptor_rankings", aggfunc="mean")
            fig, ax = plt.subplots(figsize=(9, 7))
            heatmap(ax, mat, "SI Figure S12. Descriptor-ranking Kendall tau across model pairs", "Kendall tau")
            save_figure(fig, paths["si_figures"] / "SI_Figure_S12_descriptor_ranking_kendall_matrices", cfg.dpi)

    # -------------------- S13: top-k shortlist overlap --------------------
    overlap_path = paths["tables"] / "pairwise_shortlist_overlap.csv"
    if overlap_path.exists():
        overlap = pd.read_csv(overlap_path)
    else:
        overlap = pd.DataFrame()
    save_figure_dataset(overlap, paths["si_figure_data"] / "SI_Figure_S13_topk_shortlist_overlap_numeric_data")
    if not overlap.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
        for ax, frac in zip(axes, sorted(overlap["top_fraction"].dropna().unique())[:3]):
            sub = overlap[overlap["top_fraction"].eq(frac)]
            mat = sub.pivot_table(index="relation", columns="target_short", values="jaccard_overlap", aggfunc="mean")
            heatmap(ax, mat, f"top {100*frac:.0f}%", "Jaccard")
        fig.suptitle("SI Figure S13. Top-k shortlist overlap at 1%, 5%, and 10%", fontsize=14, fontweight="bold")
        save_figure(fig, paths["si_figures"] / "SI_Figure_S13_topk_shortlist_overlap", cfg.dpi)

    # -------------------- S14: elite recall/enrichment/regret --------------------
    screen_cols = [c for c in metrics_df.columns if any(token in c for token in ["hit_rate", "enrichment", "regret"])]
    screen_df = metrics_df[["target_short", "descriptor_family", "model", "split", "seed"] + screen_cols].copy() if screen_cols else pd.DataFrame()
    save_figure_dataset(screen_df, paths["si_figure_data"] / "SI_Figure_S14_elite_recall_enrichment_regret_numeric_data")
    if not screen_df.empty:
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        plot_cols = ["top_5pct_hit_rate_vs_true_top", "top_5pct_enrichment_mean_true_over_test_mean", "top_5pct_regret"]
        titles = ["top-5% hit rate", "top-5% enrichment", "top-5% regret"]
        for ax, col, title in zip(axes, plot_cols, titles):
            if col in screen_df.columns:
                vals = screen_df.groupby("descriptor_family")[col].mean().sort_values()
                ax.barh(vals.index.astype(str), vals.values)
                ax.set_title(title)
        fig.suptitle("SI Figure S14. Elite recall, enrichment, and regret", fontsize=14, fontweight="bold")
        save_figure(fig, paths["si_figures"] / "SI_Figure_S14_elite_recall_enrichment_regret", cfg.dpi)

    # -------------------- S15: descriptor expansion gains --------------------
    inter_path = paths["tables"] / "descriptor_model_interaction_contrasts.csv"
    interaction_df = pd.read_csv(inter_path) if inter_path.exists() else pd.DataFrame()
    save_figure_dataset(interaction_df, paths["si_figure_data"] / "SI_Figure_S15_descriptor_expansion_gains_numeric_data")
    if not interaction_df.empty:
        contrasts = sorted(interaction_df["contrast"].dropna().unique())
        fig, axes = plt.subplots(len(contrasts), 1, figsize=(12, max(4, 3.2 * len(contrasts))), squeeze=False)
        for ax, contrast in zip(axes.ravel(), contrasts):
            sub = interaction_df[interaction_df["contrast"].eq(contrast)]
            mat = sub.pivot_table(index="model", columns="target_short", values="improvement_rmse_base_minus_new", aggfunc="mean")
            heatmap(ax, mat, contrast.replace("_", " "), "RMSE improvement")
        fig.suptitle("SI Figure S15. Descriptor expansion gains by target and split", fontsize=14, fontweight="bold")
        save_figure(fig, paths["si_figures"] / "SI_Figure_S15_descriptor_expansion_gains", cfg.dpi)

    # -------------------- S16: optional feature attribution summaries --------------------
    pi_files = sorted(paths["metrics"].glob("permutation_importance__*.csv"))
    pi_chunks = []
    for fp in pi_files:
        try:
            pi_chunks.append(pd.read_csv(fp))
        except Exception:
            pass
    pi_df = pd.concat(pi_chunks, ignore_index=True) if pi_chunks else pd.DataFrame()
    save_figure_dataset(pi_df, paths["si_figure_data"] / "SI_Figure_S16_permutation_importance_numeric_data")
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if not pi_df.empty and "feature" in pi_df.columns:
        top = pi_df.groupby("feature")["importance_mean"].mean().sort_values(ascending=False).head(20).iloc[::-1]
        ax.barh(top.index.astype(str), top.values)
        ax.set_xlabel("mean permutation importance")
        ax.set_title("SI Figure S16. Optional feature-attribution summary")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "Permutation importance was not requested or no files were generated.\nRun with --permutation-importance to populate this figure.", ha="center", va="center", fontsize=12)
        ax.set_title("SI Figure S16. Optional feature-attribution summary")
    save_figure(fig, paths["si_figures"] / "SI_Figure_S16_optional_feature_attribution", cfg.dpi)


# =============================================================================
# Tables and manifest exports
# =============================================================================

def create_main_recommendation_table(metrics_df: pd.DataFrame, var_df: pd.DataFrame, interaction_df: pd.DataFrame, paths: Dict[str, Path]) -> pd.DataFrame:
    """Create Table 3: practical benchmarking recommendations."""
    # This table is partially data-driven and partially interpretive. It is saved
    # so manuscript writing can cite exact diagnostics rather than generic advice.
    rows = []

    descriptor_frac = np.nan
    model_frac = np.nan
    interaction_frac = np.nan
    if not var_df.empty:
        vf = var_df.set_index("component")["variance_fraction_eta2"].to_dict()
        descriptor_frac = vf.get("C(descriptor_family)", vf.get("descriptor_family", np.nan))
        model_frac = vf.get("C(model)", vf.get("model", np.nan))
        interaction_frac = vf.get("C(descriptor_family):C(model)", vf.get("descriptor_family:model", np.nan))

    rows.append({
        "diagnostic_finding": "Descriptor-family contribution to normalized-RMSE variation",
        "project_specific_value": descriptor_frac,
        "recommended_reporting_practice": "Report descriptor-family sensitivity before making algorithm-superiority claims.",
    })
    rows.append({
        "diagnostic_finding": "Model-class contribution to normalized-RMSE variation",
        "project_specific_value": model_frac,
        "recommended_reporting_practice": "Report model effects conditional on a clearly specified representation.",
    })
    rows.append({
        "diagnostic_finding": "Descriptor x model interaction contribution",
        "project_specific_value": interaction_frac,
        "recommended_reporting_practice": "Report whether model rankings are stable across descriptor families.",
    })
    if not metrics_df.empty and "top_5pct_jaccard_vs_true_top" in metrics_df.columns:
        rows.append({
            "diagnostic_finding": "Top-5% candidate recovery varies across pipelines",
            "project_specific_value": float(metrics_df["top_5pct_jaccard_vs_true_top"].mean()),
            "recommended_reporting_practice": "Report shortlist overlap and elite enrichment alongside RMSE/MAE.",
        })
    if not interaction_df.empty:
        top_gain = interaction_df.groupby("contrast")["improvement_rmse_base_minus_new"].mean().sort_values(ascending=False)
        if not top_gain.empty:
            rows.append({
                "diagnostic_finding": f"Largest mean descriptor contrast: {top_gain.index[0]}",
                "project_specific_value": float(top_gain.iloc[0]),
                "recommended_reporting_practice": "Separate compact-to-full, topology-addition, and redundancy-pruning effects.",
            })
    out = pd.DataFrame(rows)
    save_table(out, paths["tables"] / "Table_3_practical_benchmarking_recommendations")
    return out


def save_run_manifest(cfg: PipelineConfig, inputs: Dict[str, Path], paths: Dict[str, Path], extra: Dict[str, Any]) -> None:
    manifest = {
        "project": cfg.project_name,
        "timestamp": timestamp(),
        "python_version": sys.version,
        "platform": platform.platform(),
        "lightgbm_enabled": getattr(cfg, "enable_lightgbm", False),
        "config": asdict(cfg),
        "inputs": {k: str(v) for k, v in inputs.items()},
        "outputs_root": str(paths["root"]),
    }
    manifest.update(extra)
    save_json(manifest, paths["manifests"] / "run_manifest.json")


# =============================================================================
# Main orchestration
# =============================================================================

def determine_seeds(cfg: PipelineConfig) -> List[int]:
    if cfg.smoke_test or cfg.fast_test:
        return [cfg.random_state]
    if cfg.run_full:
        return [42, 43, 44, 45, 46]
    return [42, 43, 44]


def maybe_fast_subset(df: pd.DataFrame, cfg: PipelineConfig) -> pd.DataFrame:
    """Apply a fast-test subset after cohort construction."""
    if cfg.fast_test:
        n = min(len(df), 12000 if cfg.max_rows is None else cfg.max_rows)
        logging.info("FAST_TEST_MODE: sampling %d rows from cohort.", n)
        return df.sample(n=n, random_state=cfg.random_state).reset_index(drop=True)
    return df


def run_benchmark(
    df: pd.DataFrame,
    families: Dict[str, Dict[str, Any]],
    model_panel: Dict[str, Dict[str, Any]],
    split_defs: List[Dict[str, Any]],
    paths: Dict[str, Path],
    cfg: PipelineConfig,
) -> pd.DataFrame:
    """Run the full factorial benchmark, with job-level restart safety."""
    seeds = determine_seeds(cfg)
    targets = [t for t in TARGET_COLUMNS if t in df.columns and df[t].notna().sum() > 100]
    if cfg.smoke_test:
        targets = [TARGET_COLUMNS[1]] if TARGET_COLUMNS[1] in targets else targets[:1]
    elif cfg.fast_test:
        # Use two targets in fast mode to check both CO2 and CH4 behaviour.
        targets = [t for t in targets if t in [TARGET_COLUMNS[1], TARGET_COLUMNS[-1]]]

    if cfg.only_targets:
        allowed = set(cfg.only_targets)
        targets = [t for t in targets if t in allowed or TARGET_SHORT_NAMES.get(t) in allowed]
    if cfg.only_descriptors:
        families = {k: v for k, v in families.items() if k in set(cfg.only_descriptors)}
    if cfg.only_models:
        model_panel = {k: v for k, v in model_panel.items() if k in set(cfg.only_models)}
    if cfg.only_splits:
        split_defs = [sd for sd in split_defs if sd["name"] in set(cfg.only_splits)]
    if cfg.only_seeds:
        seeds = [sd for sd in seeds if sd in set(cfg.only_seeds)]

    jobs = list(product(targets, families.keys(), model_panel.keys(), split_defs, seeds))
    total = len(jobs)
    logging.info("Benchmark design: %d targets x %d descriptors x %d models x %d splits x %d seeds = %d jobs",
                 len(targets), len(families), len(model_panel), len(split_defs), len(seeds), total)

    completed = 0
    progress_interval = int(os.environ.get("MOF_PROGRESS_INTERVAL", "200"))
    progress_interval = max(1, progress_interval)
    for i, (target_col, descriptor_name, model_name, split_def, seed) in enumerate(jobs, start=1):
        if i == 1 or i % progress_interval == 0:
            logging.info("Progress: job %d/%d", i, total)
        result = run_one_model_job(
            df=df,
            target_col=target_col,
            descriptor_name=descriptor_name,
            descriptor_spec=families[descriptor_name],
            model_name=model_name,
            model_spec=model_panel[model_name],
            split_def=split_def,
            seed=seed,
            paths=paths,
            cfg=cfg,
        )
        if result is not None:
            completed += 1
        # Update global metrics table frequently so an interrupted run still has
        # an up-to-date summary file.
        if i % progress_interval == 0 or i == total:
            metrics_df = collect_job_results(paths)
            if not metrics_df.empty:
                save_table(metrics_df, paths["metrics"] / "all_completed_job_metrics")
    metrics_df = collect_job_results(paths)
    if not metrics_df.empty:
        save_table(metrics_df, paths["metrics"] / "all_completed_job_metrics")
    logging.info("Benchmark complete or resumed state reached. Completed readable jobs: %d", len(metrics_df))
    return metrics_df


def run_postprocessing(df: pd.DataFrame, metrics_df: pd.DataFrame, paths: Dict[str, Path], cfg: PipelineConfig) -> None:
    """Run all aggregate analyses, tables, and figures."""
    if metrics_df.empty:
        logging.warning("No completed metrics available. Skipping postprocessing.")
        return

    metrics_df = add_metric_robustness_columns(metrics_df)
    save_table(metrics_df, paths["metrics"] / "all_completed_job_metrics_with_robustness_columns")
    aggregate_metrics(metrics_df, paths)
    var_df = compute_variance_decomposition(metrics_df, paths)
    var_robust_df = compute_metric_robustness_decompositions(metrics_df, paths)
    model_tau_df, descriptor_tau_df, model_win_df, descriptor_win_df = compute_ranking_stability(metrics_df, paths)
    interaction_df = compute_descriptor_model_interactions(metrics_df, paths)
    overlap_df = compute_shortlist_overlap(paths)
    create_main_recommendation_table(metrics_df, var_df, interaction_df, paths)
    create_claim_robustness_table(metrics_df, var_df, var_robust_df, model_tau_df, descriptor_tau_df, overlap_df, interaction_df, paths)
    compute_publication_bootstrap_tables(metrics_df, var_robust_df, model_tau_df, descriptor_tau_df, overlap_df, paths, cfg)

    # Main manuscript figures.
    create_figure1_conceptual(paths, cfg)
    create_figure2_performance_matrix(metrics_df, paths, cfg)
    create_figure3_variance_decomposition(var_df, paths, cfg)
    create_figure3b_metric_robustness(var_robust_df, paths, cfg)
    create_figure4_ranking_stability(model_tau_df, descriptor_tau_df, model_win_df, descriptor_win_df, paths, cfg)
    create_figure5_screening(metrics_df, overlap_df, paths, cfg)
    create_figure6_interaction_atlas(interaction_df, paths, cfg)

    # SI figures and tables.
    create_si_figures(df, metrics_df, paths, cfg)

    # Export a compact figure inventory for manuscript/SI assembly.
    fig_rows = []
    for folder, label in [(paths["main_figures"], "main"), (paths["si_figures"], "si")]:
        for fp in sorted(folder.glob("*.png")):
            fig_rows.append({"section": label, "figure_file_png": str(fp), "figure_file_pdf": str(fp.with_suffix(".pdf")), "stem": fp.stem})
    save_table(pd.DataFrame(fig_rows), paths["tables"] / "figure_inventory")


def main() -> None:
    _raw_trace("ENTERED main() before argparse parse_args().")
    args = parse_args()
    _raw_trace("parse_args() completed: " + repr(vars(args)))
    script_dir = Path(__file__).resolve().parent
    input_dir = Path(args.input_dir).resolve() if args.input_dir else script_dir
    output_dir = Path(args.output_dir).resolve() if args.output_dir else script_dir / "mof_descriptor_audit_outputs"
    log_stage("MAKE_OUTPUT_TREE_START", str(output_dir))
    paths = make_output_tree(output_dir)
    log_stage("MAKE_OUTPUT_TREE_DONE", str(output_dir))
    setup_logging(paths)
    log_stage("LOGGING_READY", str(paths["logs"]))

    effective_n_jobs = resolve_n_jobs(args.n_jobs, fast_test=args.fast_test, run_full=args.run_full)
    cfg = PipelineConfig(
        n_jobs=effective_n_jobs,
        fast_test=args.fast_test,
        run_full=args.run_full,
        smoke_test=args.smoke_test,
        force_rebuild_data=args.force_rebuild_data,
        force_rerun_models=args.force_rerun_models,
        save_models=args.save_models,
        max_rows=args.max_rows,
        min_topology_frequency=args.min_topology_frequency,
        corr_threshold=args.corr_threshold,
        test_size=args.test_size,
        topk_fracs=parse_topk_fracs(args.topk_fracs),
        permutation_importance=args.permutation_importance,
        enable_lightgbm=args.enable_lightgbm,
        include_direct_linear=args.include_direct_linear,
        exclude_models=tuple(x.strip() for x in str(args.exclude_models).split(",") if x.strip()),
        bootstrap_repeats=args.bootstrap_repeats,
        near_constant_threshold=args.near_constant_threshold,
        only_descriptors=tuple(x.strip() for x in str(args.only_descriptors).split(",") if x.strip()),
        only_models=tuple(x.strip() for x in str(args.only_models).split(",") if x.strip()),
        only_splits=tuple(x.strip() for x in str(args.only_splits).split(",") if x.strip()),
        only_targets=tuple(x.strip() for x in str(args.only_targets).split(",") if x.strip()),
        only_seeds=tuple(int(x.strip()) for x in str(args.only_seeds).split(",") if x.strip()),
    )

    logging.info("Starting %s", cfg.project_name)
    logging.info("Input directory: %s", input_dir)
    logging.info("Output directory: %s", output_dir)
    logging.info("Configuration: %s", asdict(cfg))

    log_stage("DISCOVER_INPUTS_START", str(input_dir))
    inputs = discover_inputs(input_dir)
    log_stage("DISCOVER_INPUTS_DONE", str({k: v.name for k, v in inputs.items()}))
    save_run_manifest(cfg, inputs, paths, extra={"stage": "initialised"})

    # Read once, then audit the in-memory tables. This avoids expensive double I/O
    # for the larger ARC-MOF CSVs.
    log_stage("READ_INPUT_TABLES_START", "loading all CSVs into memory")
    tables = read_input_tables(inputs)
    log_stage("READ_INPUT_TABLES_DONE", str({k: v.shape for k, v in tables.items()}))
    log_stage("INPUT_AUDIT_START", "file-level and column-level summaries")
    run_input_audit(inputs, paths, tables=tables)
    log_stage("INPUT_AUDIT_DONE", "saved qc input audit tables")
    log_stage("SCHEMA_JOIN_VALIDATION_START", "checking expected columns and joins")
    validate_input_schema_and_joins(tables, paths)
    log_stage("SCHEMA_JOIN_VALIDATION_DONE", "saved qc join report")
    log_stage("BUILD_COHORT_START", "constructing matched ARC-MOF cohort")
    cohort = build_matched_cohort(tables, paths, cfg)
    log_stage("BUILD_COHORT_DONE", f"shape={cohort.shape}")
    log_stage("FAST_SUBSET_CHECK_START", f"before shape={cohort.shape}")
    cohort = maybe_fast_subset(cohort, cfg)
    log_stage("FAST_SUBSET_CHECK_DONE", f"after shape={cohort.shape}")

    # Save a compact cohort summary table for the manuscript/SI.
    cohort_summary_rows = []
    for target in TARGET_COLUMNS:
        if target in cohort.columns:
            cohort_summary_rows.append({
                "target": target,
                "target_short": TARGET_SHORT_NAMES[target],
                "n_nonmissing": int(cohort[target].notna().sum()),
                "mean": float(cohort[target].mean()),
                "std": float(cohort[target].std()),
                "min": float(cohort[target].min()),
                "median": float(cohort[target].median()),
                "max": float(cohort[target].max()),
            })
    save_table(pd.DataFrame(cohort_summary_rows), paths["tables"] / "SI_Table_target_summary_statistics")

    log_stage("DEFINE_DESCRIPTOR_FAMILIES_START", "compact/full/topology/combined/pruned")
    families = define_descriptor_families(cohort, paths, cfg)
    log_stage("DEFINE_DESCRIPTOR_FAMILIES_DONE", str(list(families.keys())))
    run_publication_sanity_checks(cohort, families, paths, cfg)
    log_stage("BUILD_SPLIT_DEFINITIONS_START", "random and grouped split axes")
    split_defs = build_split_definitions(cohort, cfg)
    log_stage("BUILD_SPLIT_DEFINITIONS_DONE", str([s["name"] for s in split_defs]))
    save_json(split_defs, paths["processed"] / "split_definitions.json")

    log_stage("BUILD_MODEL_PANEL_START", "all requested models retained")
    model_panel = build_model_panel(cfg)
    log_stage("BUILD_MODEL_PANEL_DONE", str(list(model_panel.keys())))
    model_rows = []
    for name, spec in model_panel.items():
        model_rows.append({"model": name, "kind": spec["kind"], "description": spec["description"], "estimator": repr(spec["estimator"])})
    save_table(pd.DataFrame(model_rows), paths["tables"] / "Table_2_model_panel")

    log_stage("RUN_BENCHMARK_START", "entering factorial model x descriptor x target x split x seed loop")
    metrics_df = run_benchmark(cohort, families, model_panel, split_defs, paths, cfg)
    log_stage("RUN_BENCHMARK_DONE", f"completed_metrics_rows={len(metrics_df) if metrics_df is not None else 0}")
    log_stage("POSTPROCESSING_START", "aggregate analyses, figure data, figures, SI")
    run_postprocessing(cohort, metrics_df, paths, cfg)
    log_stage("POSTPROCESSING_DONE", "tables and figures saved")

    save_run_manifest(cfg, inputs, paths, extra={
        "stage": "completed",
        "n_completed_jobs": int(len(metrics_df)) if metrics_df is not None else 0,
        "outputs": {
            "metrics": str(paths["metrics"]),
            "tables": str(paths["tables"]),
            "figures": str(paths["figures"]),
            "figure_data": str(paths["figure_data"]),
            "predictions": str(paths["predictions"]),
        },
    })
    logging.info("All done. Outputs are in: %s", output_dir)


if __name__ == "__main__":
    _raw_trace("__main__ guard reached; calling main().")
    try:
        main()
    except SystemExit as _exc:
        _raw_trace(f"SystemExit raised with code={_exc.code!r}.")
        raise
    except BaseException as _exc:
        _raw_trace("FATAL ERROR in main(): " + repr(_exc))
        try:
            with open(_EARLY_TRACE_PATH, "a", encoding="utf-8") as _fh:
                traceback.print_exc(file=_fh)
        except Exception:
            pass
        try:
            logging.exception("FATAL ERROR in main()")
        except Exception:
            pass
        raise
