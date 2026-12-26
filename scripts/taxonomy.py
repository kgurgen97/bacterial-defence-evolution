"""Repeat the comparisons with taxonomic links and shared genome size ranges."""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as sf
from scipy import linalg, optimize, stats
from scipy.special import expit

s = pd.read_csv("results/species.csv").set_index("species")
s["eco"] = pd.read_csv("results/ecology.csv").set_index("species")["class"]
s["zero"] = (s.n_systems == 0).astype(int)
s["zsize"] = s.log_mb - np.log(2)
t = s.loc[pd.read_csv("inputs/species_tip.csv").iloc[:, 0]].copy()
V = np.load("results/tree.npz")["V"]
V = V / V.diagonal().mean()
base = ["host", "milk", "resid", "zsize", "gc"]
rows = []
tests = []


def gls(name, mask, terms=base, lam=None):
    a = t[mask]
    M = V[np.ix_(mask, mask)]
    X = np.column_stack([np.ones(len(a)), a[terms]])
    y = a.y.values
    assert np.linalg.matrix_rank(X) == X.shape[1], name
    n, k = X.shape

    def inner(l, final=False):
        W = M * l
        np.fill_diagonal(W, np.diag(M) + 1e-12)
        L = linalg.cholesky(W, lower=True, check_finite=False)
        D = linalg.solve_triangular(
            L, np.column_stack([X, y]), lower=True, check_finite=False
        )
        x, z = D[:, :-1], D[:, -1]
        b = np.linalg.lstsq(x, z, rcond=None)[0]
        ss = np.sum((z - x @ b) ** 2)
        if not final:
            return n * np.log(ss / n) + 2 * np.log(np.diag(L)).sum()
        return b, np.linalg.inv(x.T @ x) * ss / (n - k)

    if lam is None:
        lam = optimize.minimize_scalar(
            inner, bounds=(0, 1), method="bounded", options={"xatol": 0.001}
        ).x
    b, c = inner(lam, True)

    def report(key, w):
        m = w @ b
        se = np.sqrt(w @ c @ w)
        h = se * stats.t.ppf(0.975, n - k)
        rows.append(
            [
                name,
                n,
                int(a.host.sum()),
                lam,
                key,
                m,
                m - h,
                m + h,
                2 * stats.t.sf(abs(m / se), n - k),
            ]
        )

    for i, v in enumerate(terms, 1):
        report(v, np.eye(k)[i])
    if name in ["score_interaction", "size_interaction"] or name.startswith("test "):
        R = np.eye(k)[-2:]
        z = R @ b
        f = z @ np.linalg.solve(R @ c @ R.T, z) / 2
        tests.append([name, f, 2, n - k, stats.f.sf(f, 2, n - k)])
        for i in [0, 1]:
            report(
                ["host slope", "dairy slope"][i],
                np.eye(k)[
                    terms.index("resid" if name != "size_interaction" else "zsize") + 1
                ]
                + R[i],
            )
    if name == "score_interaction":
        report("background slope", np.eye(k)[3])


allrows = t.host >= 0


def firth(w):
    if not w[a.host.values == 1].sum():
        return np.nan
    b = np.zeros(5)
    for _ in range(100):
        m = expit(X @ b)
        v = w * m * (1 - m)
        A = np.linalg.inv(X.T @ (X * v[:, None]))
        h = v * np.sum((X @ A) * X, axis=1)
        step = A @ X.T @ (w * (z - m) + h * (0.5 - m))
        b += step / max(1, np.max(abs(step)) / 3)
        if max(abs(step)) < 1e-6:
            return b[1]
    return np.nan


C = ~t.order.isin(["Chlamydiales", "Rickettsiales"])
P = t.zero == 0
I = ~t.eco.isin(["I"])
U = ~t.eco.isin(["U"])
S = t.mb < 2

bg = pd.read_csv("results/background_audit.csv").set_index("species")
q = pd.read_csv("inputs/taxonomy_links.csv").set_index("species").loc[bg.index]
bg["new_source"] = q.trait_source.where(
    q.status.isin(["exact", "exact_review", "taxid_link"])
)
bg["new_class"] = np.select(
    [bg.new_source.isna(), bg.new_source.str.startswith("host", na=False)],
    ["unknown", "host"],
    "other",
)
bg["new_doc"] = (bg.new_class == "other") & ~bg.target
bg["new_filter"] = (bg.new_class != "host") & ~bg.target
q.join(
    bg[["target", "on_tree", "source_group", "new_class", "new_doc", "new_filter"]]
).to_csv("results/taxon_audit.csv")
print(pd.crosstab(q.status, bg.new_class))
ranges = []
over = []
rows = []
zs = []
ns = []
ps = []
bs = []
pcs = []
R = np.load("results/tree.npz")["V"]
D = np.diag(R)
dist = D[:, None] + D[None, :] - 2 * R
for label, sel in [
    ("Syn-filter", bg.new_filter),
    ("Syn-doc", bg.new_doc),
    ("Syn-strict", bg.new_doc),
]:
    B = bg.index[sel]
    H = s.index[
        (s.host == 1) & (s.eco.isin(["I", "H"]) if label == "Syn-strict" else True)
    ]
    mask = pd.Series(t.index.isin(B.union(H)) | (t.milk == 1), index=t.index)
    for suffix, sub in [
        ("", allrows),
        (" positive", P),
        (" positive <2", P & S),
        (" positive -CR", P & C),
    ]:
        gls(label + suffix, mask & sub)
    gls(
        label + " BG",
        pd.Series(t.index.isin(B), index=t.index),
        ["resid", "zsize", "gc"],
    )
    m = sf.glm(
        "n_systems ~ resid + log_mb + gc",
        data=s.loc[B],
        family=sm.families.NegativeBinomial(alpha=1.0),
    ).fit(cov_type="HC0")
    res = s.y - np.log1p(m.predict(s))
    ns.append(
        [
            label,
            len(B),
            int(sum(t.index.isin(B) & S)),
            m.params.resid,
            *m.conf_int().loc["resid"],
            res[s.milk == 1].median(),
            res[H].median(),
        ]
    )
    a = t[mask & (t.milk == 0)].copy()
    idx = pd.factorize(a.order.fillna("unknown"))[0]
    K = idx.max() + 1
    X = np.column_stack([np.ones(len(a)), a.host, a.resid, a.zsize, (a.gc - 50) / 10])
    z = a.zero.values
    rng = np.random.default_rng(142)
    draws = np.array(
        [
            firth(np.bincount(rng.integers(K, size=K), minlength=K)[idx])
            for _ in range(2000)
        ]
    )
    o = np.exp([firth(np.ones(len(a))), *np.nanquantile(draws, [0.025, 0.975])])
    counts = [
        str(int(g.zero.sum())) + "/" + str(len(g))
        for _, g in a.groupby("host", sort=True)
    ]
    zs.append([label, *counts[::-1], K, *o, np.isfinite(draws).sum()])
    x = np.where(t.index.isin(H))[0]
    y = np.where(t.index.isin(B))[0]
    M = dist[np.ix_(x, y)]
    ok = (M <= 0.25) & (abs(t.log_mb.values[x, None] - t.log_mb.values[None, y]) <= 0.2)
    ii, jj = optimize.linear_sum_assignment(np.where(ok, M, 1e6))
    diff = []
    for i, j in zip(ii, jj):
        if ok[i, j]:
            h, b = t.index[x[i]], t.index[y[j]]
            diff.append(t.at[h, "n_systems"] - t.at[b, "n_systems"])
            ps.append(
                [label, h, b, t.at[h, "eco"], bg.at[b, "new_class"], M[i, j], diff[-1]]
            )
    pcs.append(
        [
            label,
            len(diff),
            sum(v < 0 for v in diff),
            sum(v == 0 for v in diff),
            sum(v > 0 for v in diff),
        ]
    )
    bs.append((label, set(H), set(B), res))


def emit(name, data, cols):
    pd.DataFrame(data, columns=cols.split()).to_csv(
        "results/" + name + ".csv", index=False
    )


emit("syn_zero", zs, "model hosts background blocks OR low high valid")
emit("syn_bg", ns, "model n small_tree beta low high dairy_median host_median")
emit("syn_pairs", ps, "model focal partner class source distance difference")
emit("syn_pair_n", pcs, "model n lower tied higher")
d = pd.DataFrame(rows, columns="model n hosts lambda term beta lo hi p".split())
d[(d.term == "host") | ((d.term == "resid") & d.model.str.endswith(" BG"))].drop(
    columns="term"
).to_csv("results/syn_gls.csv", index=False)

import dendropy

T = pd.read_csv("inputs/species_tip.csv", index_col=0)
tr = dendropy.Tree.get(
    path="results/cohort.nwk",
    schema="newick",
    preserve_underscores=True,
    rooting="force-rooted",
)
labels = T.tip.to_dict()
rev = {v: k for k, v in labels.items()}
bc = []
for key, focus, controls, res in bs:
    s["count"] = res
    rows = []
    for node in tr.postorder_node_iter():
        if node.is_leaf():
            sp = rev[node.taxon.label]
            g = 1 if sp in focus else 0 if sp in controls else None
            node.cost = np.zeros(2)
            if g != None:
                node.cost[1 - g] = 9999
            node.free = {} if g == None else {g: (0.0, sp)}
        else:
            node.cost = np.zeros(2)
            free = {}
            for kid in node.child_node_iter():
                node.cost += np.minimum(kid.cost, kid.cost[::-1] + 1)
                for g, (d, sp) in kid.free.items():
                    free[g] = min(
                        free.get(g, (1e10, "")), (d + (kid.edge_length or 0), sp)
                    )
            if len(free) == 2:
                h, b = free[1][1], free[0][1]
                rows.append(
                    [
                        h,
                        b,
                        free[0][0] + free[1][0],
                        s.at[h, "log_mb"] - s.at[b, "log_mb"],
                        s.at[h, "n_systems"] - s.at[b, "n_systems"],
                        s.at[h, "count"] - s.at[b, "count"],
                        int(s.at[h, "n_systems"] == 0) - int(s.at[b, "n_systems"] == 0),
                    ]
                )
                node.free = {}
            else:
                node.free = free
    a = pd.DataFrame(
        rows,
        columns="host partner distance log_size_difference raw_difference residual_difference absence_difference".split(),
    )
    a.to_csv("results/synpaths_" + key + ".csv", index=False)
    bc.append(
        [
            key,
            int(min(tr.seed_node.cost)),
            len(a),
            sum(a.raw_difference < 0),
            sum(a.residual_difference < 0),
            a.log_size_difference.median(),
        ]
    )
emit("syn_paths", bc, "model changes paths lower lower_adjusted median_log_difference")

for key, sel in [
    ("Original", bg.zero >= 0),
    ("Targeted", ~bg.target),
    ("Filtered", bg.filtered),
    ("Documented", bg.documented),
    ("Restricted", bg.documented),
    ("Syn-filter", bg.new_filter),
    ("Syn-doc", bg.new_doc),
    ("Syn-strict", bg.new_doc),
]:
    h = (
        t.eco.isin(["I", "H"]) if key in ("Restricted", "Syn-strict") else t.host == 1
    ) & P
    b = t.index.isin(bg.index[sel]) & P
    allpos = h | b | ((t.milk == 1) & P)
    low = max(t.mb[h].min(), t.mb[b].min())
    high = min(t.mb[h].max(), t.mb[b].max())
    shared = allpos & t.mb.between(low, high)
    ranges.append(
        [
            key,
            low,
            high,
            h.sum(),
            sum(h & shared),
            b.sum(),
            sum(b & shared),
            sum((t.milk == 1) & shared),
        ]
    )
    for name, subset in [("All", allpos), ("Shared", shared)]:
        rows = []
        gls(name, subset)
        r = next(z for z in rows if z[4] == "host")
        over.append([key, name, *r[1:4], *r[5:]])
emit(
    "size_ranges",
    ranges,
    "model low high hosts kept_host background kept_bg kept_dairy",
)
emit("size_gls", over, "model subset n hosts lambda beta low high p")
v = pd.read_csv("inputs/validation_pruning.csv").merge(
    pd.read_csv("inputs/defence_per_genome.csv"),
    left_on="acc",
    right_on="assembly_accession",
    validate="1:1",
)
assert len(v) == 33
v.groupby("sp_group").agg(
    n=("acc", "size"),
    same=("identical", "sum"),
    full=("full", "sum"),
    pruned=("pruned", "sum"),
).to_csv("results/validation_groups.csv")
doc = (
    pd.read_csv("results/taxon_audit.csv")
    .set_index("species")
    .new_doc.reindex(t.index)
    .fillna(False)
)
result = []
for key in ["Syn-doc", "Syn-strict"]:
    h = (t.eco.isin(["H", "I"]) if key == "Syn-strict" else t.host == 1) & (t.zero == 0)
    b = doc & (t.zero == 0)
    low = max(t.mb[h].min(), t.mb[b].min())
    high = min(t.mb[h].max(), t.mb[b].max())
    mask = (h | b | ((t.milk == 1) & (t.zero == 0))) & t.mb.between(low, high)
    print(key, t[mask & h].eco.value_counts().to_dict())
    for omit in ["Full"] + sorted(t[mask & h].order.unique()):
        rows = []
        gls(key, mask if omit == "Full" else mask & ~t.order.isin([omit]))
        result.append([omit, *rows[0]])
df = pd.DataFrame(
    result, columns="omitted model n host lambda term beta lower upper p".split()
)
print(df.round(4).to_string(index=False))
df.to_csv(Path("results") / "order_checks.csv", index=False)
