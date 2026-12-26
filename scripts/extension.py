"""Assess the sensitivity of phylogenetic estimates to host labels and sampling."""

import json

import numpy as np
import pandas as pd
from scipy import linalg, optimize, stats
from scipy.special import expit
from statsmodels.stats.multitest import multipletests

links = json.load(open("inputs/literature.json"))


def ecology(s):
    g = s.split()[0]
    if g in "Anaplasma Ehrlichia Orientia Rickettsia Wolbachia".split():
        return "I", 1, "Order", "Intracellular Rickettsiales"
    if g == "Chlamydia":
        return "I", 14, "Genus", "Obligate intracellular genus"
    if g == "Coxiella":
        return "I", 15, "Species", "Intracellular natural cycle"
    if g == "Mycobacterium":
        return "I", 7, "Species", "Intracellular host dependence"
    if g in ["Borrelia", "Borreliella"]:
        return "H", 3, "Clade", "Vector and vertebrate cycle"
    if g == "Treponema":
        return "H", 10, "Species", "Host-dependent spirochaete"
    if "plasm" in g and g != "Spiroplasma":
        return "H", 2, "Clade", "Host-dependent mycoplasmas"
    if g == "Bartonella":
        return "F", 4, "Genus", "Facultative intracellular lifestyle"
    if s == "Brucella melitensis":
        return "F", 13, "Species", "Facultative intracellular lifestyle"
    if g == "Brucella":
        return "U", 5, "Family", "Former Ochrobactrum, mixed ecology"
    if s == "Francisella tularensis":
        return "F", 18, "Species", "Facultative intracellular lifestyle"
    if s == "Francisella orientalis":
        return "F", 12, "Species", "Intracellular fish association"
    if g == "Francisella":
        return "U", 6, "Genus", "Diverse habitats, restriction unresolved"
    if g == "Piscirickettsia":
        return "F", 9, "Species", "Facultative intracellular lifestyle"
    if g == "Serratia":
        return "U", 8, "Species", "Strain-dependent symbiotic status"
    if g == "Spiroplasma":
        return (
            "U",
            11 if "citri" in s else 16,
            "Clade",
            "Host association, dependence uncertain",
        )
    raise ValueError(s)


s = pd.read_csv("results/species.csv").set_index("species")
e = pd.DataFrame(
    [[n, *ecology(n)] for n in s.index[s.host == 1]],
    columns=["species", "class", "source", "scope", "rationale"],
)
assert len(e) == 75
e["url"] = e.source.astype(str).map(links)
e.to_csv("results/ecology.csv", index=False)
s["eco"] = e.set_index("species")["class"]
u = pd.read_csv("inputs/defence_per_genome.csv").merge(
    pd.read_csv("inputs/gene_counts.csv"), validate="1:1"
)
s["frac"] = (u.n_pseudo / u.n_total).groupby(u.species).median() * 100
s["zero"] = (s.n_systems == 0).astype(int)
s["zsize"] = s.log_mb - np.log(2)
s["zsize2"] = s.zsize**2
s["quad"] = s.resid**2
for k in ["host", "milk"]:
    for v in ["resid", "zsize"]:
        s[k + v] = s[k] * s[v]
for k in "IHFU":
    s[k] = (s.eco == k).astype(float)
s["cat"] = s.eco.fillna(s.sp_group)
print(
    s.groupby("cat").agg(
        n=("zero", "size"),
        zeros=("zero", "sum"),
        systems=("n_systems", "median"),
        score=("resid", "median"),
    )
)
s.groupby("cat").agg(
    n=("zero", "size"),
    zeros=("zero", "sum"),
    systems=("n_systems", "median"),
    score=("resid", "median"),
).to_csv("results/groups.csv")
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
gls("full", allrows)
for l in [0, 0.25, 0.5, 0.65, 0.75, 0.9, 1]:
    gls("lambda " + str(l), allrows, lam=l)
for lim in [1.5, 2, 2.5, 3, 4]:
    mask = t.mb < lim
    gls("under " + str(lim), mask, [c for c in base if t.loc[mask, c].nunique() > 1])
for lo, hi in [(0, 1.5), (1.5, 2), (2, 3), (3, 20)]:
    mask = (t.mb >= lo) & (t.mb < hi)
    if sum(t.host[mask]) >= 3:
        gls(f"bin {lo}-{hi}", mask, [c for c in base if t.loc[mask, c].nunique() > 1])
gls("size quadratic", allrows, base + ["zsize2"])
gls("size quadratic <2", t.mb < 2, base + ["zsize2"])
gls("positive", t.zero == 0)
gls("positive quadratic", t.zero == 0, base + ["zsize2"])
gls("score_interaction", allrows, base + ["hostresid", "milkresid"])
gls("size_interaction", allrows, base + ["hostzsize", "milkzsize"])
gls("nonlinear score", allrows, base + ["quad"])
gls("nonlinear background", t.sp_group == "other", ["resid", "quad", "zsize", "gc"])
gls("raw percentage", t.frac.notna(), ["host", "milk", "frac", "zsize", "gc"])
gls("raw background", t.frac.notna() & (t.sp_group == "other"), ["frac", "zsize", "gc"])
gls("four strata", allrows, list("IHFU") + base[1:])
for codes in ["I", "IH", "IHF"]:
    gls(codes, (t.host == 0) | t.eco.isin(list(codes)))
for order in sorted(t.loc[t.host == 1, "order"].unique()):
    gls("omit " + order, t.order.fillna("unknown") != order)
ix = ["hostresid", "milkresid"]
gls("test curvature", allrows, base + ["quad"] + ix)
gls("test strict", t.eco.ne("U") | t.eco.isna(), base + ix)
gls("test Brownian", allrows, base + ix, lam=1.0)
gls("test positive", t.zero == 0, base + ix)
gls("test below 2", t.mb < 2, base + ix)
gls("test both", allrows, base + ["quad", "zsize2", "hostzsize", "milkzsize"] + ix)
ll, hh = t.resid.quantile([0.025, 0.975])
gls("test trimmed", t.resid.between(ll, hh), base + ix)
gls(
    "trimmed background",
    (t.sp_group == "other") & t.resid.between(ll, hh),
    ["resid", "quad", "zsize", "gc"],
)
gls("test without I", ~t.eco.fillna("").eq("I"), base + ix)
gls("test without U and F", ~t.eco.isin(["U", "F"]), base + ix)
r = pd.DataFrame(rows, columns="model n hosts lambda term beta lo hi p".split())
r.to_csv("results/sensitivity.csv", index=False)
p = pd.DataFrame(tests, columns="model F df1 df2 p".split())
p["holm"] = np.nan
p.loc[:1, "holm"] = multipletests(p.p[:2], method="holm")[1]
p.to_csv("results/interactions.csv", index=False)
print(p)
print(
    r[
        r.term.isin(
            ["host", "host slope", "dairy slope", "quad", "frac", "I", "F", "H", "U"]
        )
    ]
    .round(5)
    .to_string(index=False)
)
# Firth logistic component with nonparametric order bootstrap, excluding completely separated dairy category
a = t[t.milk == 0].copy()
idx = pd.factorize(a.order.fillna("unknown"))[0]
K = idx.max() + 1
X = np.column_stack([np.ones(len(a)), a.host, a.resid, a.zsize, (a.gc - 50) / 10])
z = a.zero.values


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


rng = np.random.default_rng(142)
B = np.array(
    [firth(np.bincount(rng.integers(K, size=K), minlength=K)[idx]) for _ in range(2000)]
)
o = np.exp([firth(np.ones(len(a))), *np.nanquantile(B, [0.025, 0.975])])
pd.DataFrame(
    [[len(a), K, *o, np.isfinite(B).sum()]], columns="n blocks OR lo hi valid".split()
).to_csv("results/absence.csv", index=False)
print("absence", o, np.isfinite(B).sum())
w = pd.read_csv("inputs/within_per_genome.csv")
out = []
for sp, x in w.groupby("species"):
    assert not x.submitter.isna().any()
    sub = set(x[x.dairy == 1].submitter) & set(x[x.dairy == 0].submitter)
    y = x[x.submitter.isin(sub)]
    out.append(
        [
            sp,
            x[x.dairy == 1].submitter.nunique(),
            x[x.dairy == 0].submitter.nunique(),
            len(sub),
            y.dairy.sum(),
            len(y) - y.dairy.sum(),
        ]
    )
pd.DataFrame(
    out, columns="species dairy_centres plant_centres shared dairy_n plant_n".split()
).to_csv("results/centres.csv", index=False)
# Independent checks and exposition tables
for name in ["score_interaction", "size_interaction"] + r.model[
    r.model.str.startswith("test ")
].unique().tolist():
    b = r[r.model == name].set_index("term").beta
    term = "zsize" if name == "size_interaction" else "resid"
    assert np.isclose(b[term] + b["host" + term], b["host slope"])
    assert np.isclose(b[term] + b["milk" + term], b["dairy slope"])
print(
    "no calls in any assembly",
    u.groupby(["sp_group", "species"]).n_systems.max().eq(0).groupby(level=0).sum(),
)
print(s.groupby("sp_group").resid.quantile([0.25, 0.5, 0.75]))
print(t.query("mb<2").sp_group.value_counts())
print(t.groupby("cat").resid.agg(["min", "max"]))
co = w.groupby(["species", "submitter"]).filter(lambda g: g.dairy.nunique() == 2).copy()
co["id"] = co.species + "|" + co.submitter
dd = co.groupby(["id", "dairy"]).n_systems.median().unstack()
dd.columns = ["plant", "dairy"]
dd["delta"] = dd.dairy - dd.plant
print(dd)
dd.to_csv("results/shared_centres.csv")
# Alternative zero definition and repeated balanced sampling to assess unequal depth
anycall = u.groupby("species").n_systems.max()
z = anycall.loc[a.index].eq(0).astype(int).values
rng = np.random.default_rng(142)
B = np.array(
    [firth(np.bincount(rng.integers(K, size=K), minlength=K)[idx]) for _ in range(2000)]
)
o = np.exp([firth(np.ones(len(a))), *np.nanquantile(B, [0.025, 0.975])])
print("all-zero sensitivity", o, np.isfinite(B).sum())
# Observed response for a single randomly drawn assembly per focal species at fixed fitted lambda
rng = np.random.default_rng(290)
l = float(r.query("model=='full'").iloc[0]["lambda"])
W = V * l
np.fill_diagonal(W, np.diag(V) + 1e-12)
X = np.column_stack([np.ones(len(t)), t[base]])
P = linalg.solve(W, X, assume_a="pos").T
beta = np.linalg.solve(P @ X, P)[1]
Y = np.stack(
    [
        rng.choice(np.log1p(k.n_systems.values), size=1000)
        for n, k in u.groupby("species")
        if n in t.index
    ]
)
assert sorted(set(u.species) & set(t.index)) == list(t.index)
b = beta @ Y
print("balanced response draws", np.quantile(b, [0.025, 0.5, 0.975]))
pd.DataFrame({"host_beta": b}).to_csv("results/balanced.csv", index=False)
pd.DataFrame(
    [[len(a), K, *o, np.isfinite(B).sum()]], columns="n blocks OR lo hi valid".split()
).to_csv("results/absence_all.csv", index=False)

# Joint exclusions for the median-zero and positive subsets.
rows = []
C = ~t.order.isin(["Chlamydiales", "Rickettsiales"])
P = t.zero == 0
I = ~t.eco.isin(["I"])
U = ~t.eco.isin(["U"])
S = t.mb < 2
for label, mask in [
    ("All", allrows),
    ("Omit C + R", C),
    ("Omit I", I),
    ("Positive", P),
    ("Positive, omit C + R", P & C),
    ("Positive, omit I", P & I),
    ("Positive, omit U", P & U),
    ("Positive, H only", P & ~t.eco.isin(["I", "U", "F"])),
    ("Positive, <2 Mb", P & S),
    ("Positive, <2 Mb, omit U", P & S & U),
    ("Positive, <2 Mb, omit I", P & S & I),
]:
    gls(label, mask)
d = pd.DataFrame(rows, columns="model n hosts lambda term beta lo hi p".split())
d[d.term == "host"].drop(columns="term").to_csv("results/combined.csv", index=False)
out = []
for label, mask in [("All", allrows), ("Omit C + R", C), ("Omit I", I)]:
    a = t[mask & (t.milk == 0)].copy()
    idx = pd.factorize(a.order.fillna("unknown"))[0]
    K = idx.max() + 1
    X = np.column_stack([np.ones(len(a)), a.host, a.resid, a.zsize, (a.gc - 50) / 10])
    z = a.zero.values
    rng = np.random.default_rng(142)
    B = np.array(
        [
            firth(np.bincount(rng.integers(K, size=K), minlength=K)[idx])
            for _ in range(2000)
        ]
    )
    o = np.exp([firth(np.ones(len(a))), *np.nanquantile(B, [0.025, 0.975])])
    counts = [
        str(int(g.zero.sum())) + "/" + str(len(g))
        for _, g in a.groupby("host", sort=True)
    ]
    out.append([label, *counts[::-1], K, *o, np.isfinite(B).sum()])
pd.DataFrame(
    out, columns="subset host background blocks OR lo hi valid".split()
).to_csv("results/combined_zero.csv", index=False)

# Compare the alternative source filters.
import statsmodels.api as sm
import statsmodels.formula.api as sf

bg = pd.read_csv("inputs/source_lookup.csv").set_index("species")
assert len(bg) == 1070 and set(bg.index) == set(s.index[s.sp_group == "other"])
bg["source_group"] = np.select(
    [bg.isolation_source.isna(), bg.isolation_source.str.startswith("host", na=False)],
    ["unknown", "host"],
    "other",
)
bg["target"] = bg.index.isin(
    ["Blattabacterium punctulatus", "Chlamydiifrater volucris", "Bordetella pertussis"]
) | bg.index.str.startswith("Mesomycoplasma ")
bg["on_tree"] = bg.index.isin(t.index)
bg["zero"] = s.zero
bg["documented"] = (bg.source_group == "other") & ~bg.target
bg["filtered"] = (bg.source_group != "host") & ~bg.target
bg.to_csv("results/background_audit.csv")
zrev = pd.read_csv("inputs/zero_review.csv").set_index("species")
assert set(zrev.index) == set(bg.index[bg.zero == 1])
bg.join(zrev).loc[zrev.index].to_csv("results/zero_audit.csv")
print(
    bg.groupby(["source_group", "target"]).agg(
        {"zero": ["sum", "size"], "on_tree": "sum"}
    )
)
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
    ("Original", bg.zero >= 0),
    ("Targeted", ~bg.target),
    ("Filtered", bg.filtered),
    ("Documented", bg.documented),
    ("Restricted", bg.documented),
]:
    B = bg.index[sel]
    H = s.index[
        (s.host == 1) & (s.eco.isin(["I", "H"]) if label == "Restricted" else True)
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
                [
                    label,
                    h,
                    b,
                    t.at[h, "eco"],
                    bg.at[b, "source_group"],
                    M[i, j],
                    diff[-1],
                ]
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


emit("audit_zero", zs, "model hosts background blocks OR low high valid")
emit("audit_bg", ns, "model n small_tree beta low high dairy_median host_median")
emit("audit_pairs", ps, "model focal partner class source distance difference")
emit("audit_pair_n", pcs, "model n lower tied higher")
d = pd.DataFrame(rows, columns="model n hosts lambda term beta lo hi p".split())
d[(d.term == "host") | ((d.term == "resid") & d.model.str.endswith(" BG"))].drop(
    columns="term"
).to_csv("results/audit_gls.csv", index=False)

import gzip

import dendropy

T = pd.read_csv("inputs/species_tip.csv", index_col=0)
tr = dendropy.Tree.get(
    data=gzip.open("inputs/bac120.tree.gz", "rt").read(),
    schema="newick",
    preserve_underscores=True,
    rooting="force-rooted",
)
tr.retain_taxa_with_labels(T.tip.to_list())
tr.ladderize(ascending=True)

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
    a.to_csv("results/paths_" + key + ".csv", index=False)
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
emit(
    "audit_paths", bc, "model changes paths lower lower_adjusted median_log_difference"
)
