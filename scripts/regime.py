"""Classify production settings from free-text source labels for an exploratory comparison."""

import pathlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

ROOT = pathlib.Path(__file__).resolve().parent.parent
d = pd.read_csv(ROOT / "inputs/defence_per_genome.csv")
w = pd.read_csv(ROOT / "inputs/within_per_genome.csv")
d = d[d.sp_group == "dairy"].assign(src=lambda t: t.isolation_source)
w = w[w.dairy == 1].assign(src=lambda t: t.isolation_source)
cols = ["assembly_accession", "species", "n_systems", "mb", "gc", "src", "submitter"]
x = pd.concat([d[cols], w[cols]]).drop_duplicates("assembly_accession")
x["log_mb"] = np.log(x.mb)
s = x.src.fillna("").str.lower()

RAW = r"raw |raw_|unpasteuri|homemade|home-made|artisan|traditional|koumiss|kefir grain|airag|camel milk|goat milk|mare"
MFG = r"cheese|yogh|yogurt|starter|culture|fermented milk|dairy fermentation|curd|whey|industrial|plant"
x["regime"] = np.where(
    s.str.contains(RAW),
    "raw_or_traditional",
    np.where(s.str.contains(MFG), "manufactured", "unclear"),
)
out = []


def say(*a):
    t = " ".join(str(v) for v in a)
    print(t)
    out.append(t)


say(
    "=== H3, EXPLORATORY. Dairy isolates split by regime, from free-text isolation source"
)
say(x.regime.value_counts().to_string())
y = x[x.regime != "unclear"]
say(f"\nusable {len(y)} genomes of {y.species.nunique()} species")
say(y.groupby("regime")[["n_systems", "mb"]].median().round(3).to_string())
a = y[y.regime == "manufactured"].n_systems
b = y[y.regime == "raw_or_traditional"].n_systems
say(
    f"  one-sided Mann-Whitney manufactured > raw: p="
    f"{stats.mannwhitneyu(a, b, alternative='greater').pvalue:.3g}"
)
if y.species.nunique() > 1:
    m = smf.glm(
        "n_systems ~ C(regime) + C(species) + log_mb + gc",
        data=y,
        family=sm.families.NegativeBinomial(alpha=1.0),
    ).fit(cov_type="HC0")
    k = [c for c in m.params.index if c.startswith("C(regime)")][0]
    say(
        f"  with species, size and GC held: {k} {m.params[k]:+.4f}  p={m.pvalues[k]:.3g}"
    )
say(
    '\n  Note: the source field is unstructured and "cheese" covers both industrial and artisanal '
    "production, so this split is coarse. Reported as exploratory, as prespecified."
)
(ROOT / "results/23_h3_dose.txt").write_text("\n".join(out))
