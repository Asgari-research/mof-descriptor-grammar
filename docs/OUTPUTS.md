# Expected generated outputs

The full benchmark pipeline writes outputs under the folder passed with `--output-dir`, for example:

```text
outputs/mof_descriptor_audit/
  logs/
  qc/
  metrics/
  predictions/
  shortlists/
  checkpoints/
  figure_data/
  tables/
  figures/
```

Important output categories:

- job-level metrics and checkpoints;
- aggregate descriptor/model performance tables;
- target summary and missingness diagnostics;
- ranking-stability tables;
- shortlist-overlap and elite-recovery tables;
- variance-decomposition tables;
- figure-source CSVs;
- publication figures.

Generated outputs are excluded from Git tracking by default. Commit only curated, documented, release-ready outputs.
