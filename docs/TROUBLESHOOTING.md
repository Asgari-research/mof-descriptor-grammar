# Troubleshooting

## LightGBM installation fails

Use the sklearn fallback by running the pipeline with:

```bash
python src/mof_representation_audit_pipeline.py --disable-lightgbm --smoke-test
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

## Figure-redraw script cannot find source data

Check that the input folder contains:

```text
figure_data/main/
figure_data/si/
tables/
```

Then pass the folder explicitly with `--input`.

## GitHub rejects a large file

Use Git LFS or an external data archive. Do not force large generated outputs into normal Git history.
