# Figure generation status

This lean repository does not currently contain the separate manuscript figure-regeneration workflow or exported figure-source tables.

The benchmark pipeline can generate figures and figure-source tables during a run under the selected `--output-dir`, typically in:

```text
outputs/<run_name>/figures/
outputs/<run_name>/figure_data/
outputs/<run_name>/tables/
```

If a separate curated figure-redraw package is later added to this repository, document it here with:

1. the exact folder path;
2. the required source-data files;
3. the redraw command;
4. the expected output filenames;
5. how those files map to the manuscript figures.

Current main-figure filenames used in the manuscript draft are:

```text
Figure_1_conceptual_design_elegant.png
Figure_2_performance_matrix_arial.pdf
Figure_3_variance_decomposition_unified_arial.pdf
Figure_4_ranking_stability_arial.pdf
Figure_5_screening_consequence_map_arial.pdf
Figure_6_descriptor_model_interaction_atlas_arial.pdf
Figure_7_structural_representation_audit.pdf
```

Figure 3 is intentionally treated as one unified figure containing both the primary decomposition and the metric-robustness panel.
