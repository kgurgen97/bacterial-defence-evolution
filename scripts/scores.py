"""Reconstruct the two pseudogene scores from assembly metadata."""

import numpy as np
import pandas as pd
import statsmodels.api as sm

d = pd.read_csv("inputs/screen_genomes.csv.gz")
x = sm.add_constant(
    np.column_stack(
        [
            np.log10(d.genome_size),
            d.gc_percent / 100,
            np.log10(1 + d.contig_count),
            np.log10(d.amb_rate + 1e-7),
            d.rs_yr - d.rs_yr.mean(),
        ]
    )
)
d["score"] = sm.OLS(np.log1p(d.pseudo_count), x).fit().resid
a = (
    d.groupby("phylum class order family genus species".split())
    .score.agg(["size", "median"])
    .reset_index()
    .query("size>=3")
)
s = pd.read_csv("inputs/species_level.csv")
j = s.merge(a, on="species")
print(
    len(j),
    len(j[np.isclose(j.resid, j["median"])]),
    j.loc[~np.isclose(j.resid, j["median"]), ["species", "resid", "median"]].head(),
)
m = (
    pd.read_csv("inputs/genome_meta.csv.gz")
    .query("n_total>0 and total_len>0")
    .dropna(subset=["n_pseudo", "gc"])
)
X = sm.add_constant(np.column_stack([np.log(m.total_len / 1e6), m.gc, m.gc**2]))
est = (
    sm.GLM(m.n_pseudo, X, family=sm.families.NegativeBinomial(alpha=1.0))
    .fit()
    .predict()
)
m["decay"] = np.log((1 + m.n_pseudo) / (1 + est))
u = m.groupby("species").decay.median().reset_index()
print(len(m), len(u))
u.to_csv("results/alternative.csv", index=False)
assert j[np.isclose(j.resid, j["median"])].species.nunique() == len(s) == 1164
