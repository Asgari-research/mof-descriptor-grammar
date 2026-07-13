# MOF Descriptor Grammar

Code, manuscript assets, and reproducibility documentation for the manuscript:

**The Representation Defines the Evidence: A Descriptor Grammar for Chemically Auditable MOF Adsorption Machine Learning**

This repository supports a representation-centric audit of MOF adsorption machine-learning benchmarks. The central question is not only which model obtains the lowest error, but whether benchmark conclusions remain stable when the structural representation changes. The workflow compares compact geometry, full geometry, topology-only, geometry-plus-topology, and redundancy-reduced descriptor families across a controlled model panel, adsorption targets, split definitions, and random seeds.

## Scientific aim

The repository is built around one practical reliability question:

> Do model rankings, descriptor rankings, and top-candidate shortlists survive chemically defensible changes in what evidence the model is allowed to see?

The manuscript evaluates this question using an ARC--MOF-derived adsorption benchmark. The original ARC--MOF data source must be cited when reusing the benchmark inputs:

> Burner et al., **ARC--MOF: A Diverse Database of Metal--Organic Frameworks with DFT-Derived Partial Atomic Charges and Descriptors for Machine Learning**, *Chemistry of Materials* **35**, 900--916 (2023). DOI: `10.1021/acs.chemmater.2c02485`.

## Repository structure

```text
README.md
LICENSE
CITATION.cff
requirements.txt
environment.yml
.gitignore
.gitattributes

src/
  mof_representation_audit_pipeline.py

figure_regeneration/
  draw_all_figures.py
  README.md
  source_data/                 # place figure/table source CSVs here
  redrawn_figures/             # regenerated output figures

data/
  README.md
  raw/arc_mof/                 # place raw or processed benchmark CSV files here
  processed/

docs/
  DATA_AVAILABILITY.md
  REPRODUCIBILITY.md
  OUTPUTS.md
  FIGURE_GENERATION.md
  MANUSCRIPT_CODE_DATA_AVAILABILITY_SECTION.tex
  REPOSITORY_UPLOAD_STEPS.md
  RELEASE_CHECKLIST.md
  FILE_MANIFEST.md

manuscript_assets/
  main.tex
  supporting_information.tex
  references.bib
  main.pdf
  supporting_information.pdf
  figures/
  tables/
  source_data/            

```
## What is intentionally not included

This package does **not** include large raw or generated data products:

- `clean_data.csv` unless you explicitly add it yourself;
- `geometric_properties.csv`;
- `all_topology_lists.csv`;
- `geo-clusters.csv`, `mc-clusters.csv`, `func-clusters.csv`, `flig-clusters.csv`;
- large figure-source CSV folders;
- model checkpoints;
- prediction files;
- generated output folders.

If you decide to redistribute `clean_data.csv`, first check the ARC--MOF license/citation conditions and GitHub file-size limits. If the file is large, use Git LFS or deposit the data externally and link it from `docs/DATA_AVAILABILITY.md`.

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

## Quick repository check

```bash
python scripts/check_repository_layout.py
```



This does not rerun ML models.

## Rerun the full benchmark

After placing the required ARC--MOF-derived CSV files under `data/raw/arc_mof/`:

```bash
python src/mof_representation_audit_pipeline.py   --input-dir data/raw/arc_mof   --output-dir outputs/mof_descriptor_audit   --run-full   --n-jobs 2
```

For a smoke test:

```bash
python src/mof_representation_audit_pipeline.py   --input-dir data/raw/arc_mof   --output-dir outputs/smoke_test   --smoke-test   --n-jobs 1
```

The pipeline is restart-safe. Completed job checkpoints are reused unless `--force-rerun-models` is supplied.


## Citation

If you use this repository, cite:

1. the associated manuscript;
2. the original ARC--MOF publication/data source;
3. this software repository.

See `CITATION.cff` for repository-citation metadata.

## License

Code and documentation are released under the MIT License. Data are not automatically redistributed by this package; users must follow the original data-source license and citation requirements.
