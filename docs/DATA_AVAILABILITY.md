# Data availability and placement

This project uses ARC--MOF-derived adsorption, geometry, topology, and split-label tables. The prepared GitHub package does not include large raw benchmark input CSVs by default.

## Original data source to cite

Burner, J.; Luo, J.; White, A.; Mirmiran, A.; Kwon, O.; Boyd, P. G.; Maley, S.; Gibaldi, M.; Simrod, S.; Ogden, V.; Woo, T. K. **ARC--MOF: A Diverse Database of Metal--Organic Frameworks with DFT-Derived Partial Atomic Charges and Descriptors for Machine Learning.** *Chemistry of Materials* **2023**, 35, 900--916. DOI: `10.1021/acs.chemmater.2c02485`.

BibTeX key in the manuscript:

```tex
\citep{burner2023arcmof}
```

## Files expected for full benchmark rerun

Place the following files in `data/raw/arc_mof/`:

```text
clean_data.csv
geometric_properties.csv
all_topology_lists.csv
geo-clusters.csv
mc-clusters.csv
func-clusters.csv
flig-clusters.csv
```

## Figure-source data

To enable plotting-only figure reproduction, place the exported figure/table source data under:

```text
figure_regeneration/source_data/
```

Expected structure:

```text
figure_regeneration/source_data/
  figure_data/main/
  figure_data/si/
  tables/
```

## If redistributing `clean_data.csv`

- Confirm the redistribution terms of the original ARC--MOF-derived source files.
- Keep the ARC--MOF citation in the README, manuscript, and data documentation.
- If the file is too large for normal Git tracking, use Git LFS or an external archive.
- If using Zenodo/Figshare, place the DOI here and in the manuscript Data and Code Availability section.

## Files not recommended for normal Git tracking

- raw CIF libraries;
- large CSV tables;
- generated model objects;
- prediction files;
- checkpoint folders;
- `outputs/` folders.
