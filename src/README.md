# Source code

`mof_representation_audit_pipeline.py` is the representation-centric benchmark workflow used for the MOF descriptor-grammar audit.

The script expects an input directory containing `clean_data.csv` or `clean_data.zip`; optional geometry/topology/cluster CSV files are used when available. Outputs are written under the path supplied with `--output-dir`.

Useful commands from the repository root:

```bash
python src/mof_representation_audit_pipeline.py --check-startup
python src/mof_representation_audit_pipeline.py --input-dir data/raw/arc_mof --output-dir outputs/smoke_test --smoke-test --n-jobs 1
```
