# Expected generated outputs

The benchmark pipeline writes outputs under the folder passed with `--output-dir`, for example:

```text
outputs/mof_descriptor_audit/
  logs/
  processed/
  checkpoints/
  models/
  predictions/
  shortlists/
  metrics/
  tables/
  figures/
    main/
    si/
  figure_data/
    main/
    si/
  qc/
  manifests/
```

Important output categories include:

- input audits and join checks;
- processed matched-cohort cache files;
- job-level metrics and checkpoints;
- aggregate descriptor/model performance tables;
- target summary and missingness diagnostics;
- ranking-stability tables;
- shortlist-overlap and elite-recovery tables;
- variance-decomposition tables;
- figure-source CSVs;
- generated manuscript/SI figure candidates.

Generated outputs are excluded from Git tracking by default. Commit only small, curated, documented outputs if a release explicitly requires them.
