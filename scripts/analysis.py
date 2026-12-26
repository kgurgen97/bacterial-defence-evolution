"""Fit the background and isolate models and construct matched comparisons."""

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as sf
from scipy import optimize, stats
from tree import pgls


def read(name):
    return pd.read_csv("inputs/" + name + ".csv")


def save(x, name):
    x = pd.DataFrame(x)
    x.to_csv("results/" + name + ".csv", index=False)
    print(name, x.round(5).to_string(index=False))


D, H, B = "dairy", "host_restricted", "other"
g = read("defence_per_genome")
s = (
    g.groupby(["species", "sp_group"])[["n_systems", "gc", "mb", "sys_per_mb", "resid"]]
    .median()
    .reset_index()
)
s["log_mb"] = np.log(s.mb)
s = s.merge(
    read("species_taxonomy")[["species", "order", "family", "genus"]], validate="1:1"
)
assert len(s) == 1164
s["y"] = np.log1p(s.n_systems)
s["host"] = (s.sp_group == H) * 1.0
s["milk"] = (s.sp_group == D) * 1.0
A = s.sp_group == D
K = s.sp_group == H
b = s[~(A | K)]
print(s.groupby("sp_group")[["mb", "n_systems", "sys_per_mb", "resid"]].median())
nb = sm.families.NegativeBinomial(alpha=1.0)


def fit(x, formula="n_systems ~ resid + log_mb + gc"):
    return sf.glm(formula, data=x, family=nb).fit(cov_type="HC0")


rows = []
for key, m in [
    ("count", fit(b)),
    ("density", sf.ols("sys_per_mb ~ resid + log_mb + gc", b).fit(cov_type="HC3")),
]:
    r = s.y - np.log1p(m.predict(s)) if key == "count" else s.sys_per_mb - m.predict(s)
    s[key] = r
    print(m.params, m.conf_int(), m.pvalues)
    for i, j in [(D, H), (D, B), (H, B)]:
        x, y = [r[s.sp_group == v] for v in [i, j]]
        rows.append(
            [
                key,
                i,
                j,
                x.median(),
                y.median(),
                stats.mannwhitneyu(
                    x, y, alternative="less" if i == H else "greater"
                ).pvalue,
                stats.mannwhitneyu(x, y).pvalue,
            ]
        )
save(
    pd.DataFrame(
        rows, columns="measure first second med1 med2 directional_p two_sided_p".split()
    ),
    "contrasts",
)
env = "Brucella anthropi,Brucella intermedia,Brucella pituitosa,Brucella pseudogrignonensis,Francisella adeliensis,Francisella opportunistica,Francisella philomiragia,Francisella salimarina".split(
    ","
)
s["strict"] = K & ~s.species.isin(env)
con = s[~A].groupby(["genus", "strict"])["count"].median().unstack().dropna()
save(con.reset_index(), "genera")
s.to_csv("results/species.csv", index=False)


def match(x, y, dist, ok):
    i, j = optimize.linear_sum_assignment(np.where(ok, dist, 1e6))
    z = ok[i, j]
    return x.iloc[i[z]].reset_index(drop=True), y.iloc[j[z]].reset_index(drop=True)


def diff(x, y, col):
    return abs(np.subtract.outer(x[col].values, y[col].values))


for label, u in [("all", s[K]), ("strict", s[s.strict])]:
    v = s[A]
    dx = diff(v, u, "log_mb")
    for cap in [10, 0.2]:
        x, y = match(v, u, dx, (diff(v, u, "resid") < 0.35) & (dx <= cap))
        delta = x.n_systems - y.n_systems
        pd.DataFrame(
            dict(
                dairy=x.species,
                host=y.species,
                d_decay=x.resid - y.resid,
                d_log_mb=x.log_mb - y.log_mb,
                d_systems=delta,
            )
        ).to_csv(f"results/decay_{label}_{cap}.csv", index=False)
        print(
            label,
            cap,
            len(x),
            sum(delta > 0),
            sum(delta == 0),
            delta.median(),
            stats.binomtest(sum(delta > 0), sum(delta != 0), alternative="greater"),
        )
tree = np.load("results/tree.npz")
tips = read("species_tip")
assert (tips.tip == tree["labels"]).all()
t = s.set_index("species").loc[tips.iloc[:, 0]].reset_index()
V = tree["V"]
d = np.diag(V)
dist = d[:, None] + d[None, :] - 2 * V
V = V / d.mean()
pout = []
for name, mask, terms in [
    ("background", t.sp_group == B, ["resid"]),
    ("focal", t.sp_group != B, ["milk"]),
    ("focal_decay", t.sp_group != B, ["milk", "resid"]),
    ("all", t.host >= 0, ["host", "milk", "resid"]),
    ("exclude8", ~t.species.isin(env), ["host", "milk", "resid"]),
]:
    a = t[mask]
    X = sm.add_constant(a[terms + ["log_mb", "gc"]]).to_numpy()
    Y = a.y.values
    C = V[np.ix_(mask, mask)]
    for lam in [None, 1.0]:
        f = pgls(Y, X, C, lam)
        for i, term in enumerate(terms, 1):
            m, e = f["beta"][i], f["se"][i] * stats.t.ppf(0.975, len(Y) - X.shape[1])
            pout.append([name, len(a), term, f["lam"], m, m - e, m + e, f["p"][i]])
        if name.startswith("focal") and lam is None:
            W = C * f["lam"] + np.diag(np.diag(C)) * (1 - f["lam"])
            null = pgls(Y, np.delete(X, 1, axis=1), C, f["lam"])
            L = np.linalg.cholesky(W * null["s2"])
            R = null["fitted"][:, None] + L @ np.random.default_rng(42).standard_normal(
                (len(Y), 10000)
            )

            def test(R):
                bet = np.linalg.pinv(X) @ R
                return abs(bet[1]) / np.linalg.norm(R - X @ bet, axis=0)

            print("sim", name, (1 + sum(test(R) >= test(Y))) / 10001)
save(
    pd.DataFrame(pout, columns="model n term lambda estimate low high p".split()),
    "pgls",
)
pairs = []
for group in [H, D]:
    a = t[t.sp_group == group]
    b = t[t.sp_group == B]
    M = dist[np.ix_(a.index, b.index)]
    for mode in ["legacy", "optimal", "close", "size", "both"]:
        if mode == "legacy":
            q = read("phylo_pairs").query("group==@group")
            x, y = [
                t.set_index("species").loc[q[k]].reset_index()
                for k in ["focal", "nearest_relative"]
            ]
            I = t.set_index("species").index
            z = dist[I.get_indexer(x.species), I.get_indexer(y.species)]
        else:
            ok = M >= 0
            if mode in ["close", "both"]:
                ok &= M <= 0.25
            if mode in ["size", "both"]:
                ok &= diff(a, b, "log_mb") <= 0.2
            x, y = match(a, b, M, ok)
            I = t.set_index("species").index
            z = dist[I.get_indexer(x.species), I.get_indexer(y.species)]
        delta = x.n_systems - y.n_systems
        pd.DataFrame(
            dict(
                focal=x.species,
                partner=y.species,
                distance=z,
                d_log_mb=x.log_mb - y.log_mb,
                focal_count=x.n_systems,
                partner_count=y.n_systems,
            )
        ).to_csv(f"results/{group}_{mode}.csv", index=False)
        n = sum(delta != 0)
        pairs.append(
            [
                group,
                mode,
                len(x),
                sum(delta < 0),
                sum(delta == 0),
                sum(delta > 0),
                np.median(z),
                delta.median(),
                stats.binomtest(sum(delta < 0), n, alternative="greater").pvalue
                if n
                else np.nan,
            ]
        )
save(
    pd.DataFrame(
        pairs,
        columns="group match n below tied above median_dist median_diff nominal_p".split(),
    ),
    "pairs",
)
alt = s.merge(pd.read_csv("results/alternative.csv")[["species", "decay"]])
print("alternative", len(alt), stats.spearmanr(alt.resid, alt.decay))
ma = fit(alt[alt.sp_group == B], "n_systems ~ decay + log_mb + gc")
print(ma.params, ma.pvalues)
w = read("within_per_genome").sort_values("assembly_accession")
print("overlap", len(set(w.assembly_accession) & set(g.assembly_accession)))


def within(x):
    m = fit(
        x,
        "n_systems ~ dairy + species + log_mb"
        + (" + gc" if x.gc.nunique() > 1 else ""),
    )
    assert np.linalg.matrix_rank(m.model.exog) == m.model.exog.shape[1]
    return [
        len(x),
        *np.exp([m.params.dairy, *m.conf_int().loc["dairy"]]),
        m.pvalues.dairy,
    ]


ww = []
for k, x in [("all", w), ("no Listeria", w[w.species != "Listeria monocytogenes"])] + [
    (j, w.drop_duplicates(["species", "dairy", j])) for j in ["submitter", "bioproject"]
]:
    ww.append([k, *within(x)])
save(pd.DataFrame(ww, columns="subset n ratio low high p".split()), "within")
rr = []
for k, x in w.groupby("species"):
    u, v = x[x.dairy == 1], x[x.dairy == 0]
    rr.append(
        [
            k,
            len(u),
            len(v),
            u.n_systems.median(),
            v.n_systems.median(),
            stats.mannwhitneyu(u.n_systems, v.n_systems).pvalue,
            *within(x)[1:],
        ]
    )
rr = pd.DataFrame(
    rr, columns="species dairy plant med_d med_p raw_p ratio low high p".split()
)
for j in ["raw_p", "p"]:
    rr["q_" + j] = sm.stats.multipletests(rr[j], method="fdr_bh")[1]
save(rr, "by_species")
c = read("control_families")
rng = np.random.default_rng(42)
out = []
for k in [D, H]:
    a = c[c.sp_group == k].copy()
    b, i, h, j = [
        a[v].values
        for v in [
            "n_pseudo_defence",
            "n_defence_intact_sym",
            "n_pseudo_control",
            "n_control_intact",
        ]
    ]
    print(
        k,
        len(a),
        b.sum(),
        i.sum(),
        h.sum(),
        j.sum(),
        stats.wilcoxon(a.rate_defence, a.rate_control, alternative="less"),
    )
    N = b + i + h + j
    for method, cols in [("pooled", [b, i, h, j]), ("MH", [b * j / N, h * i / N])]:
        X = pd.DataFrame(np.array(cols).T).groupby(a.species.values).sum().values

        def OR(x):
            return x[0] / x[1] if len(x) == 2 else x[0] * x[3] / x[1] / x[2]

        z = rng.integers(len(X), size=(10000, len(X)))
        q = OR(X[z].sum(axis=1).T)
        out.append(
            [k, method, len(X), OR(X.sum(axis=0)), *np.quantile(q, [0.025, 0.975])]
        )
save(pd.DataFrame(out, columns="group method species OR low high".split()), "pseudo")
print(read("validation_pruning")[["full", "pruned", "identical"]].sum())
grid = []
b = t[t.sp_group == B]
for strict in [False, True]:
    a = t[t.strict] if strict else t[t.host == 1]
    M = dist[np.ix_(a.index, b.index)]
    for lim in [0.1, 0.25, 0.5, 1.0]:
        for size in [0.1, 0.2, 0.35, 0.5]:
            x, y = match(a, b, M, (M <= lim) & (diff(a, b, "log_mb") <= size))
            z = x.n_systems - y.n_systems
            grid.append(
                [
                    strict,
                    lim,
                    size,
                    len(z),
                    sum(z < 0),
                    sum(z == 0),
                    sum(z > 0),
                    z.median(),
                ]
            )
save(
    pd.DataFrame(
        grid,
        columns="exclude8 distance_limit size_limit n below tied above median_diff".split(),
    ),
    "grid",
)
