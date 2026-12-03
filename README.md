# MOF Descriptor Grammar

Code and data documentation for the manuscript:

**The Representation Defines the Evidence: A Descriptor Grammar for Chemically Auditable MOF Adsorption Machine Learning**

This repository supports a representation-centric audit of metal--organic framework (MOF) adsorption machine learning. The central question is not only which model obtains the lowest error, but whether benchmark conclusions remain stable when the structural representation changes.

The workflow compares compact geometry, full geometry, topology-only, geometry-plus-topology, and redundancy-reduced descriptor families across adsorption targets, model families, split definitions, and random seeds.

## Historical and corrected benchmark workflows

This historical implementation uses cohort-level D6 correlation pruning and ordinal ranking positions and should not be treated as the final corrected D6 or tie-aware ranking workflow.

The `reproduction/` directory contains the archived corrected D6 training script, a separate score-level verification program, archived numerical records and input and environment provenance.

The updated benchmark score grid combines 6,000 historical D1–D5 score records with 1,200 corrected D6 score records obtained through training-partition-specific feature selection. The historical six-family variance-decomposition and cross-family screening summaries are retained separately as descriptive evidence.

The score-level verification program calculates tie-aware Kendall tau-b directly from aligned raw RMSE vectors and retains undefined correlations as NA. Mean-error normalisation divides each benchmark error by the mean benchmark error for the corresponding adsorption target, not by mean simulated uptake.

See `reproduction/README.md` for the numerical verification commands, required inputs, workflow versions and limitations.

The supplied reproducibility materials support the documented score-level analyses. They do not constitute a complete raw-data reconstruction, historical material-level prediction archive or end-to-end regeneration workflow for every final publication figure.


## Repository contents

This is the lean public repository for the computational workflow. It currently contains:

```text
README.md
LICENSE
CITATION.cff
codemeta.json
requirements.txt
environment.yml
.gitignore
MANIFEST.md

data/
  README.md
  raw/arc_mof/
    REQUIRED_FILES.md
    clean_data.zip
  processed/
    README.md

docs/
  ARCMOF_CITATION.md
  DATA_AVAILABILITY.md
  FIGURE_GENERATION.md
  FILE_MANIFEST.md
  MANUSCRIPT_CODE_DATA_AVAILABILITY_SECTION.tex
  OUTPUTS.md
  RELEASE_CHECKLIST.md
  REPOSITORY_UPLOAD_STEPS.md
  REPRODUCIBILITY.md
  TROUBLESHOOTING.md

scripts/
  check_repository_layout.py

src/
  README.md
  mof_representation_audit_pipeline.py
```

## Data included here

The repository includes:

```text
data/raw/arc_mof/clean_data.zip
```

This archive contains `clean_data.csv`, the central ARC--MOF-derived table used by the audit. The pipeline accepts either `clean_data.csv` or `clean_data.zip` in `data/raw/arc_mof/`.

The paper-level full benchmark used additional optional ARC--MOF-derived support tables when available:

```text
geometric_properties.csv
all_topology_lists.csv
geo-clusters.csv
mc-clusters.csv
func-clusters.csv
flig-clusters.csv
```

These optional files enable geometry/topology cross-checks and the full set of grouped split axes. If they are not present, the pipeline still reads `clean_data.zip` and runs with the available columns, but the full manuscript-level split coverage cannot be exactly reproduced.

## Original data source to cite

This project uses ARC--MOF-derived data. Please cite the original ARC--MOF source when using the data or this repository:

> Burner, J.; Luo, J.; White, A.; Mirmiran, A.; Kwon, O.; Boyd, P. G.; Maley, S.; Gibaldi, M.; Simrod, S.; Ogden, V.; Woo, T. K. **ARC--MOF: A Diverse Database of Metal--Organic Frameworks with DFT-Derived Partial Atomic Charges and Descriptors for Machine Learning.** *Chemistry of Materials* **2023**, 35, 900--916. DOI: `10.1021/acs.chemmater.2c02485`.

Manuscript citation key:

```tex
\citep{burner2023arcmof}
```

## Installation

Using `pip`:

```bash
python -m venv .venv
source .venv/bin/activate              # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Using `conda`:

```bash
conda env create -f environment.yml
conda activate mof-descriptor-grammar
```

## Quick checks

From the repository root:

```bash
python scripts/check_repository_layout.py
python src/mof_representation_audit_pipeline.py --check-startup
python -m py_compile src/mof_representation_audit_pipeline.py
```

## Smoke test

A lightweight smoke test can be launched with the included `clean_data.zip`:

```bash
python src/mof_representation_audit_pipeline.py   --input-dir data/raw/arc_mof   --output-dir outputs/smoke_test   --smoke-test   --n-jobs 1
```

## Larger benchmark run

To reproduce the full manuscript-level audit as closely as possible, first place any available auxiliary ARC--MOF-derived files in `data/raw/arc_mof/`, then run:

```bash
python src/mof_representation_audit_pipeline.py   --input-dir data/raw/arc_mof   --output-dir outputs/mof_descriptor_audit   --run-full   --n-jobs 2
```

The workflow is restart-safe. Completed job checkpoints are reused unless `--force-rerun-models` is supplied.

## Figure regeneration

The separate score-level verification workflow and archived numerical source tables are documented in `reproduction/README.md`. The complete final figure-generation workflow and all selected candidate-level prediction extracts are not included in this release. Consequently, the supplied materials should not be described as a complete regeneration workflow for every publication figure.

## Citation

If you use this repository, cite:

1. the associated manuscript;
2. the original ARC--MOF publication/data source;
3. this software/data repository.

See `CITATION.cff` for repository-citation metadata.

## License

Code and documentation are released under the MIT License. Data reuse should also follow the original ARC--MOF source terms and citation requirements.
