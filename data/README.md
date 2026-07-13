# Data placement

This folder is for local benchmark inputs. Large raw/processed benchmark CSV files are not included in this prepared upload package.

## Required files for full benchmark rerun

Place these files in `data/raw/arc_mof/` before running the full pipeline:

```text
clean_data.csv
geometric_properties.csv
all_topology_lists.csv
geo-clusters.csv
mc-clusters.csv
func-clusters.csv
flig-clusters.csv
```

`clean_data.csv` is the central ARC--MOF-derived benchmark table used by this paper. The other files provide geometry, topology, and grouped-split annotations used by the representation audit.

## If you want to publish `clean_data.csv`

1. Confirm that redistribution is allowed by the original source-data terms.
2. Keep the ARC--MOF citation in the README, manuscript, and data documentation.
3. If the file is larger than GitHub's practical limits, use Git LFS or an external archive such as Zenodo/Figshare and link it in `docs/DATA_AVAILABILITY.md`.
4. Never commit private local paths or unpublished collaborator data.

## Figure-source data

Figure/table source CSVs should go under:

```text
figure_regeneration/source_data/
```

or, for archival manuscript packaging:

```text
manuscript_assets/source_data/
```

The figure-redraw script can read either location when passed with `--input`.
