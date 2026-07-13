# Release checklist

Before linking this repository from the manuscript or a public release:

- [ ] README title matches the manuscript title.
- [ ] `CITATION.cff` has correct author spelling: Andre Hadji-Thomas, Shayan Abaei, Angelo Di Bella, Mehrdad Asgari.
- [ ] ARC--MOF citation is present in README, data docs, and manuscript.
- [ ] Manuscript bibliography contains `burner2023arcmof`.
- [ ] `data/raw/arc_mof/clean_data.zip` is intentionally included.
- [ ] Optional auxiliary input files are either included or clearly documented as optional.
- [ ] No local Windows paths remain in public documentation.
- [ ] No private data, credentials, unpublished collaborator notes, or local output folders are committed.
- [ ] `python scripts/check_repository_layout.py` passes.
- [ ] `python -m py_compile src/mof_representation_audit_pipeline.py` passes.
- [ ] A smoke test has been run, or the reason it was not run is documented.
- [ ] Repository URL in the manuscript is correct.
- [ ] A release tag is created if required, for example `v1.0.0-submission`.
