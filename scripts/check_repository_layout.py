#!/usr/bin/env python3
"""Lightweight repository-layout check for the MOF Descriptor Grammar project."""
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "codemeta.json",
    "requirements.txt",
    "environment.yml",
    "data/README.md",
    "data/raw/arc_mof/REQUIRED_FILES.md",
    "data/raw/arc_mof/clean_data.zip",
    "docs/DATA_AVAILABILITY.md",
    "docs/REPRODUCIBILITY.md",
    "src/README.md",
    "src/mof_representation_audit_pipeline.py",
]

missing = [p for p in REQUIRED if not (ROOT / p).exists()]
if missing:
    print("Missing required files:")
    for p in missing:
        print(f"  - {p}")
    raise SystemExit(1)

zip_path = ROOT / "data/raw/arc_mof/clean_data.zip"
with zipfile.ZipFile(zip_path) as zf:
    names = zf.namelist()
    if "clean_data.csv" not in names:
        print("clean_data.zip exists but does not contain clean_data.csv")
        raise SystemExit(1)

print("Repository layout check passed.")
print(f"Repository root: {ROOT}")
print(f"Included data archive: {zip_path.relative_to(ROOT)}")
