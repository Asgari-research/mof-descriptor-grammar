# Figure generation and redraw workflow

The current main figures in `manuscript_assets/figures/main/` are the manuscript-ready versions.

For future redraws:

1. Place the figure-source data under `figure_regeneration/source_data/`.
2. Run `figure_regeneration/draw_all_figures.py`.
3. Compare regenerated files with manuscript figures.
4. Copy final selected outputs into `manuscript_assets/figures/main/` and `manuscript_assets/figures/si/`.

## Current main figure mapping

```text
Figure 1  figures/main/Figure_1_conceptual_design_elegant.png
Figure 2  figures/main/Figure_2_performance_matrix_arial.pdf
Figure 3  figures/main/Figure_3_variance_decomposition_unified_arial.pdf
Figure 4  figures/main/Figure_4_ranking_stability_arial.pdf
Figure 5  figures/main/Figure_5_screening_consequence_map_arial.pdf
Figure 6  figures/main/Figure_6_descriptor_model_interaction_atlas_arial.pdf
Figure 7  figures/main/Figure_7_structural_representation_audit.pdf
```

Figure 3 is intentionally unified as one PDF containing both the primary decomposition and metric-robustness panels.
