# Input files

Use the original study tables together. The scripts expect the recorded species spellings and group labels. Accession numbers identify assemblies. Genome size in columns named `mb` is in megabases. Columns named `gc` in the comparative assembly tables give percentages.

The list below gives column names only. Assembly tables, the reference tree and computed outputs are excluded from the software release.

## Tables

- `control_families.csv` — `assembly_accession`, `species`, `sp_group`, `n_pseudo_defence`, `n_defence_intact_sym`, `n_pseudo_control`, `n_control_intact`, `rate_defence`, `rate_control`
- `defence_per_genome.csv` — `assembly_accession`, `species`, `sp_group`, `n_systems`, `gc`, `mb`, `sys_per_mb`, `resid`, `submitter`, `isolation_source`
- `gene_counts.csv` — `assembly_accession`, `n_pseudo`, `n_total`, `n_cds`
- `genome_meta.csv.gz` — `assembly_accession`, `species`, `n_total`, `total_len`, `n_pseudo`, `gc`
- `phyla.csv` — `species`, `phylum`
- `phylo_pairs.csv` — `group`, `focal`, `nearest_relative`
- `screen_genomes.csv.gz` — `assembly_accession`, `phylum`, `class`, `order`, `family`, `genus`, `species`, `genome_size`, `gc_percent`, `contig_count`, `amb_rate`, `rs_yr`, `pseudo_count`
- `source_lookup.csv` — `species`, `species_tax_id`, `isolation_source`
- `species_level.csv` — `species`, `resid`
- `species_taxonomy.csv` — `species`, `order`, `family`, `genus`
- `species_tip.csv` — `unnamed species index`, `tip`
- `taxonomy_links.csv` — `species`, `status`, `current_id`, `name_type`, `trait_name`, `trait_id`, `trait_source`
- `validation_pruning.csv` — `acc`, `full`, `pruned`, `identical`, `only_full`, `only_pruned`
- `within_per_genome.csv` — `assembly_accession`, `species`, `n_systems`, `gc`, `mb`, `log_mb`, `dairy`, `submitter`, `bioproject`, `isolation_source`
- `zero_review.csv` — `species`, `reason`, `reference`

## Other files

- `bac120.tree.gz` is the gzipped bacterial Newick tree from [GTDB](https://gtdb.ecogenomic.org/downloads), release R11-RS232. Tip names must match the mapping in `species_tip.csv`.
- `literature.json` maps the ecological evidence identifiers in the classification code to source URLs.
- `Pfam_accessions.txt` lists the control families, one accession per line.

## Provenance

The study uses [RefSeq](https://www.ncbi.nlm.nih.gov/datasets/genome/) assemblies, BioSample metadata and archived defence calls. The ecological source tables use [Madin et al.](https://doi.org/10.1038/s41597-020-0497-4) and [NCBI Taxonomy](https://doi.org/10.1093/database/baaa062). A species-level isolation source may differ from the source of a particular assembly. Unknown sources should remain missing.
