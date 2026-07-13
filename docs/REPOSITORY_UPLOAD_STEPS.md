# Manual GitHub update steps

Target repository:

```text
https://github.com/Asgari-research/mof-descriptor-grammar
```

## Browser upload

1. Open the repository in GitHub.
2. Create or switch to a working branch, for example `repository-docs-cleanup`.
3. Replace the repository files with the updated files from this folder.
4. Keep `data/raw/arc_mof/clean_data.zip` if you intend to provide the central data table publicly.
5. Do not upload local `outputs/`, checkpoints, predictions, or private data.
6. Commit with a clear message, for example:

```text
Update repository documentation and data layout
```

## Command-line update

```bash
git clone https://github.com/Asgari-research/mof-descriptor-grammar.git
cd mof-descriptor-grammar
git checkout -b repository-docs-cleanup

# Copy the updated files into this repository root, then inspect:
git status
python scripts/check_repository_layout.py
python -m py_compile src/mof_representation_audit_pipeline.py

git add README.md LICENSE CITATION.cff codemeta.json requirements.txt environment.yml .gitignore MANIFEST.md
git add data docs scripts src

git commit -m "Update descriptor-grammar repository documentation"
git push origin repository-docs-cleanup
```

## Large-file note

`data/raw/arc_mof/clean_data.zip` is a compressed data file. Keep it only if the repository owners intentionally want this input table public. If larger files are added later, use Git LFS or an external data archive rather than normal Git history.
