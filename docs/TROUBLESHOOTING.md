# Troubleshooting

## The pipeline cannot find `clean_data.csv`

The repository stores the central table as:

```text
data/raw/arc_mof/clean_data.zip
```

The updated pipeline can read this ZIP archive directly. If you are using an older script, extract it manually:

```bash
cd data/raw/arc_mof
unzip clean_data.zip
```

Then run the pipeline again from the repository root.

## Optional input files are missing

The files `geometric_properties.csv`, `all_topology_lists.csv`, and the cluster files are optional for startup but needed for the closest manuscript-level rerun. Missing optional files are reported as warnings.

## LightGBM installation fails

Use the sklearn fallback:

```bash
python src/mof_representation_audit_pipeline.py   --input-dir data/raw/arc_mof   --output-dir outputs/smoke_test   --smoke-test   --disable-lightgbm
```

## Python imports are slow or appear frozen

Run:

```bash
python src/mof_representation_audit_pipeline.py --check-startup
```

or:

```bash
python src/mof_representation_audit_pipeline.py --import-diagnostics --smoke-test
```

## GitHub rejects a large file

Use Git LFS or an external archive for large raw/generated files. Do not force large `outputs/`, checkpoints, or prediction folders into normal Git history.
