"""Check the reported uncorrected sandwich and assess sensitivity to leverage."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as sf
from scipy.stats import norm

b = pd.read_csv("results/species.csv").query("sp_group=='other'")
w = pd.read_csv("inputs/within_per_genome.csv").sort_values("assembly_accession")
rows = []
for name, data, rhs, key in [
    ("Background", b, "resid + log_mb + gc", "resid"),
    ("Dairy vs plant", w, "dairy + species + log_mb + gc", "dairy"),
]:
    m = sf.glm(
        "n_systems ~ " + rhs, data=data, family=sm.families.NegativeBinomial(alpha=1.0)
    )
    f = m.fit(cov_type="HC0")
    X = m.exog
    mu = np.asarray(f.fittedvalues)
    y = m.endog
    # NB2, alpha=1, log link. Negative observed Hessian contributions.
    weights = mu * (1 + y) / (1 + mu) ** 2
    A = np.linalg.inv(X.T @ (weights[:, None] * X))
    scores = X * ((y - mu) / (1 + mu))[:, None]
    h = weights * np.sum((X @ A) * X, axis=1)
    assert h.max() < 1 and np.allclose(
        h, f.get_influence(observed=True).hat_matrix_diag
    )
    i = f.params.index.get_loc(key)
    for method, scale in [("HC0", np.ones(len(y))), ("HC3-type", 1 - h)]:
        u = (scores / scale[:, None]) @ A
        cov = u.T @ u
        if method == "HC0":
            np.testing.assert_allclose(cov, f.cov_params(), rtol=1e-6, atol=1e-10)
        se = np.sqrt(cov[i, i])
        est = f.params[key]
        hw = norm.ppf(0.975) * se
        rows.append(
            [
                name,
                method,
                len(y),
                est,
                se,
                est - hw,
                est + hw,
                2 * norm.sf(abs(est / se)),
            ]
        )
pd.DataFrame(rows, columns="model method n beta se low high p".split()).to_csv(
    "results/covariance.csv", index=False
)
