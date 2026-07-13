# Reproducibility guide

The repository has two reproducibility layers.

## Layer 1 — Figure-level reproducibility

Use this when you want to redraw the final manuscript and SI figures without rerunning ML models.

1. Place source-data CSVs under `figure_regeneration/source_data/`.
2. Run:

```bash
python figure_regeneration/draw_all_figures.py   --input figure_regeneration/source_data   --output figure_regeneration/redrawn_figures   --dpi 450
```

This produces PDF/PNG figures from the already exported numerical figure data.

## Layer 2 — Full benchmark rerun

Use this when the raw ARC--MOF-derived benchmark inputs are available locally.

1. Place required CSVs under `data/raw/arc_mof/`.
2. Run a smoke test:

```bash
python src/mof_representation_audit_pipeline.py   --input-dir data/raw/arc_mof   --output-dir outputs/smoke_test   --smoke-test   --n-jobs 1
```

3. Run the full audit:

```bash
python src/mof_representation_audit_pipeline.py   --input-dir data/raw/arc_mof   --output-dir outputs/mof_descriptor_audit   --run-full   --n-jobs 2
```

The workflow is restart-safe. Completed jobs are skipped unless `--force-rerun-models` is used.

## Important limitation

The numerical results are specific to the supplied ARC--MOF-derived matched cohort and the descriptor/model/split definitions used in the paper. They should not be interpreted as universal constants for all MOF machine-learning tasks.
