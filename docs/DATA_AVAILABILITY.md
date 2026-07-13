# Data availability and placement

This repository includes a compressed ARC--MOF-derived input table:

```text
data/raw/arc_mof/clean_data.zip
```

The archive contains `clean_data.csv`, with filenames, geometry descriptors, adsorption targets, and topology labels used by the representation-centric audit. The benchmark pipeline accepts either `clean_data.zip` or an extracted `clean_data.csv` in the same folder.

## Original data source

Burner, J.; Luo, J.; White, A.; Mirmiran, A.; Kwon, O.; Boyd, P. G.; Maley, S.; Gibaldi, M.; Simrod, S.; Ogden, V.; Woo, T. K. **ARC--MOF: A Diverse Database of Metal--Organic Frameworks with DFT-Derived Partial Atomic Charges and Descriptors for Machine Learning.** *Chemistry of Materials* **2023**, 35, 900--916. DOI: `10.1021/acs.chemmater.2c02485`.

Manuscript citation command:

```tex
\citep{burner2023arcmof}
```

## Optional support files

For the full paper-level run, place any available auxiliary files in `data/raw/arc_mof/`:

```text
geometric_properties.csv
all_topology_lists.csv
geo-clusters.csv
mc-clusters.csv
func-clusters.csv
flig-clusters.csv
```

These files support join-coverage checks and grouped split axes. Runs without them should be described as reduced-input reruns rather than exact reproduction of all grouped-split analyses.

## Files not tracked by default

The following are intended to remain local unless there is a deliberate release plan:

- raw CIF libraries;
- generated model objects;
- checkpoint folders;
- prediction files;
- shortlist files;
- complete `outputs/` folders;
- external figure-source workflows or tables not explicitly documented here.
