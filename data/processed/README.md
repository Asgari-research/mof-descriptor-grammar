# Data directory

This directory contains repository data inputs and local generated data folders.

## Included input

```text
raw/arc_mof/clean_data.zip
```

`clean_data.zip` contains `clean_data.csv`, the central ARC--MOF-derived benchmark table used by this project. The benchmark script accepts either `clean_data.zip` or an uncompressed `clean_data.csv` in `data/raw/arc_mof/`.

## Optional inputs for the full manuscript-level audit

The full representation audit can use additional ARC--MOF-derived support tables when available:

```text
raw/arc_mof/geometric_properties.csv
raw/arc_mof/all_topology_lists.csv
raw/arc_mof/geo-clusters.csv
raw/arc_mof/mc-clusters.csv
raw/arc_mof/func-clusters.csv
raw/arc_mof/flig-clusters.csv
```

These files provide geometry/topology cross-checks and grouped split annotations. Without them, the pipeline can still run on the included `clean_data.zip`, but some grouped split axes and provenance cross-checks will be unavailable.

## Local outputs

`processed/` is reserved for local processed data and should not be used for large generated output folders. Use an `outputs/` directory for benchmark outputs; it is ignored by Git by default.

## Citation

The underlying data are ARC--MOF-derived. Cite Burner et al., *Chemistry of Materials* **2023**, 35, 900--916, DOI `10.1021/acs.chemmater.2c02485`.
