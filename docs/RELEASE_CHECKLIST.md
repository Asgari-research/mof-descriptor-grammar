# Release checklist

Before making the repository public or linking it from the manuscript:

- [ ] README title matches manuscript title.
- [ ] `CITATION.cff` has correct author spelling: Andre Hadji-Thomas, Shayan Abaei, Angelo Di Bella, Mehrdad Asgari.
- [ ] ARC--MOF citation is present in README, data docs, and manuscript.
- [ ] `references.bib` contains `burner2023arcmof`.
- [ ] Large files are intentionally included or intentionally excluded.
- [ ] `clean_data.csv` redistribution decision is documented.
- [ ] Figure 3 is unified and manuscript path points to `Figure_3_variance_decomposition_unified_arial.pdf`.
- [ ] Structural panel is Figure 7 if retained in the main manuscript.
- [ ] No local Windows paths remain in public documentation.
- [ ] No personal/private paths, emails, API keys, or unpublished collaborator data are committed.
- [ ] `python scripts/check_repository_layout.py` passes.
- [ ] Main and SI compile from `manuscript_assets/`.
- [ ] Repository URL in the manuscript is correct.
- [ ] Release tag created, e.g. `v1.0.0-submission`.
