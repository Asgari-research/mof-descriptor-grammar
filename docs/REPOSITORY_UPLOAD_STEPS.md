# Manual GitHub update steps

Target repository:

```text
https://github.com/Asgari-research/mof-descriptor-grammar
```

## Option A — GitHub web interface

1. Open the repository in the browser.
2. Create or switch to a working branch, e.g. `submission-repository-update`.
3. Upload the folders/files from this package.
4. Do not upload `outputs/`, checkpoints, predictions, or large raw data unless intentionally released.
5. If uploading `clean_data.csv`, check size and license first.
6. Commit with a clear message:

```text
Prepare descriptor-grammar reproducibility repository
```

7. Open a pull request into `main` if the repository uses branch protection.

## Option B — Git command line

```bash
git clone https://github.com/Asgari-research/mof-descriptor-grammar.git
cd mof-descriptor-grammar
git checkout -b submission-repository-update

# Copy the contents of this package into the cloned repository root.
# Then inspect changes:
git status
git add README.md LICENSE CITATION.cff requirements.txt environment.yml .gitignore .gitattributes codemeta.json
git add src scripts data docs figure_regeneration manuscript_assets supplementary_assets

git commit -m "Prepare descriptor-grammar reproducibility repository"
git push origin submission-repository-update
```

## If adding large CSVs

For large files, use Git LFS:

```bash
git lfs install
git lfs track "*.csv"
git add .gitattributes
git add data/raw/arc_mof/clean_data.csv
git commit -m "Add documented benchmark input table via Git LFS"
git push origin submission-repository-update
```

Do this only if redistribution is allowed and the repository owner agrees.

## Final pre-release checks

```bash
python scripts/check_repository_layout.py
python -m py_compile src/mof_representation_audit_pipeline.py
python -m py_compile figure_regeneration/draw_all_figures.py
```
