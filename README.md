# Antiviral defence in bacterial genomes

How does the number of antiviral defence systems vary with pseudogene burden and host dependence? These Python scripts compare species on a bacterial reference tree and examine a separate collection of dairy and plant isolates.

The analysis starts with assembly-level counts, ecological records and a species-to-tree mapping. It does not annotate genomes or call defence systems from sequence. This repository contains code and documentation only. Running the full analysis requires the study inputs listed in [inputs.txt](inputs.txt). The [input guide](INPUTS.md) describes how the files fit together.

## Run the analysis

Use Python 3.12 and a POSIX shell. From the project directory, create an environment and install the pinned dependencies.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

Put the study files in a directory named `inputs/` beside `scripts/`. Leave compressed files intact. Then run

```sh
sh reproduce.sh
```

The script checks for missing files before starting. It writes tables and logs to `results/` and plots to `figures/`. A new run replaces files with the same names. Use a separate working copy to keep earlier runs.

## Reading the code

- [scores.py](scripts/scores.py) reconstructs the pseudogene scores. [tree.py](scripts/tree.py) builds the phylogenetic covariance matrix and fits generalised least squares models.
- [analysis.py](scripts/analysis.py) fits count models and pairs species. [regime.py](scripts/regime.py) classifies dairy production settings from source descriptions.
- [extension.py](scripts/extension.py) examines lifestyle definitions, zero medians and sampling depth. [branches.py](scripts/branches.py) finds non-overlapping paths on the tree.
- [taxonomy.py](scripts/taxonomy.py) applies the taxonomic crosswalk and repeats the comparisons within shared genome size ranges. [covariance.py](scripts/covariance.py) checks the standard errors in two count models.
- [panels.py](scripts/panels.py) and [index_tables.py](scripts/index_tables.py) prepare plots and tables.

## Citation

Gurgen Karapetyan and Astghik Pepoyan. *Analysis code for host restriction, pseudogene burden and antiviral defence across 1,164 bacterial species*. Version 1.0.0. [Zenodo](https://doi.org/10.5281/zenodo.25668417).

The code is available under the [MIT License](LICENSE).
