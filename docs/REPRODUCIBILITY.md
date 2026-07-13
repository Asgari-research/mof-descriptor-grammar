# Reproducibility guide

This repository supports a code/data rerun of the descriptor-grammar audit workflow with the data currently present in the repository.

## 1. Environment check

```bash
python scripts/check_repository_layout.py
python src/mof_representation_audit_pipeline.py --check-startup
```

## 2. Smoke test using the included data

The included file `data/raw/arc_mof/clean_data.zip` contains `clean_data.csv`. The pipeline reads this archive directly.

```bash
python src/mof_representation_audit_pipeline.py   --input-dir data/raw/arc_mof   --output-dir outputs/smoke_test   --smoke-test   --n-jobs 1
```

## 3. Full benchmark-style run

```bash
python src/mof_representation_audit_pipeline.py   --input-dir data/raw/arc_mof   --output-dir outputs/mof_descriptor_audit   --run-full   --n-jobs 2
```

For the closest manuscript-level rerun, add the optional support files listed in `data/raw/arc_mof/REQUIRED_FILES.md` before launching the full run.

## 4. Expected limitation of a reduced-input run

If only `clean_data.zip` is present, the run still has geometry descriptors, adsorption targets, and topology labels from the central table. However, auxiliary geometry/topology files and cluster-label split axes may be unavailable. In that case, the run is useful for code inspection and reduced-input reruns, but it should not be described as an exact reproduction of every grouped-split result in the manuscript.

## 5. Outputs

Generated outputs should be written under `outputs/` and are ignored by Git by default. See `docs/OUTPUTS.md` for the expected output tree.
