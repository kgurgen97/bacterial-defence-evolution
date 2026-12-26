"""Plot the comparative analyses from local model outputs."""

import matplotlib as mpl
import numpy as np
import pandas as pd

mpl.use("Agg")
import matplotlib.pyplot as plt

mpl.rcParams.update(
    {
        "font.size": 11,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#798c98",
        "text.color": "#18344a",
        "axes.labelcolor": "#18344a",
    }
)


def data(n):
    return pd.read_csv("results/" + n + ".csv")


def save(n):
    plt.tight_layout(pad=1.2)
    for ext in ["pdf", "png"]:
        plt.savefig("figures/Figure" + str(n) + "." + ext, dpi=320, bbox_inches="tight")
    plt.close()


teal, red, blue = "#007c77", "#b34824", "#405981"
s = data("species")
f = plt.figure(figsize=(10, 6.35))
grid = f.add_gridspec(2, 2, height_ratios=[3, 1.15])
ax = [f.add_subplot(grid[0, i]) for i in range(2)]
for a, k, title in zip(
    ax,
    ["n_systems", "count"],
    ["A   Systems per genome", "B   Adjusted count residual"],
):
    a.set_title(title, loc="left", fontweight="bold")
    if k == "count":
        a.axhline(0, color="#aaa", ls="--")
    for group, color, label in zip(
        ["other", "host_restricted", "dairy"],
        [blue, red, teal],
        ["Background", "Host-restricted", "Dairy"],
    ):
        r = s[s.sp_group == group]
        a.scatter(
            r.resid,
            r[k],
            s=12 if group == "other" else 42,
            c=color,
            alpha=0.26 if group == "other" else 0.92,
            label=label,
            edgecolors="none" if group == "other" else "white",
            linewidth=0.45,
            marker="D" if group == "dairy" else "o",
        )
    a.set_xlabel("Pseudogene excess (log scale)")
ax[0].legend(frameon=False, fontsize=9)
a = f.add_subplot(grid[1, :])
a.set_title("C   Distribution of pseudogene excess", loc="left", fontweight="bold")
for i, (g, c) in enumerate(
    zip(["other", "host_restricted", "dairy"], [blue, red, teal])
):
    x = s.loc[s.sp_group == g, "resid"].values
    a.boxplot(
        x,
        positions=[2 - i],
        orientation="horizontal",
        widths=0.55,
        patch_artist=True,
        boxprops=dict(facecolor=c, alpha=0.7),
        medianprops=dict(color="black"),
        flierprops=dict(marker=".", markersize=3, markeredgecolor=c),
    )
a.set_yticks([0, 1, 2], ["Dairy (19)", "Host-restricted (75)", "Background (1,070)"])
a.set_xlabel("Pseudogene excess (log scale)")
save(1)
q = data("pairs")
f, ax = plt.subplots(1, 2, figsize=(10, 4.1), sharey=True)
for a, g, title in zip(
    ax, ["host_restricted", "dairy"], ["A   Host-restricted", "B   Dairy"]
):
    a.set_title(title, loc="left", fontweight="bold")
    u = q[q.group == g]
    for i, r in enumerate(u.itertuples()):
        x = 0
        for n, c in zip([r.below, r.tied, r.above], [red, "#c7d3da", teal]):
            a.barh(4 - i, n, left=x, color=c, height=0.62)
            x += n
        a.text(
            x + 0.02 * u.n.max(),
            4 - i,
            f"{r.below}/{r.tied}/{r.above}",
            va="center",
            fontsize=10,
        )
    a.set_xlim(0, 1.32 * u.n.max())
    a.set_yticks(
        range(5), ["Both limits", "Size limit", "Distance limit", "Optimal", "Original"]
    )
    a.set_xlabel("Number of pairs")
save(2)


def forest(a, df, labels, colors, title):
    a.axvline(1, ls="--", color="#939fa5")
    for i, (r, c) in enumerate(zip(df.itertuples(), colors)):
        a.plot([r.low, r.high], [i, i], lw=2.5, c=c)
        a.scatter(r.ratio, i, color=c, s=48, zorder=3)
    a.set_yticks(range(len(df)), labels)
    a.invert_yaxis()
    a.set_xscale("log")
    a.set_title(title, loc="left", fontweight="bold")
    a.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    a.set_xticks([0.3, 0.5, 0.75, 1, 1.5, 2], ["0.3", "0.5", "0.75", "1", "1.5", "2"])
    a.set_ylim(len(df) - 0.5, -0.5)


u = data("by_species")
f, a = plt.subplots(figsize=(9, 4.8))
forest(
    a,
    u,
    [
        f"{r.species[0]}. {r.species.split()[1]}   {r.dairy}/{r.plant}"
        for r in u.itertuples()
    ],
    [teal if r.q_p < 0.1 else blue for r in u.itertuples()],
    "Dairy / plant adjusted count ratio",
)
save(3)
f, a = plt.subplots(figsize=(8, 3.1))
u = data("pseudo").rename(columns={"OR": "ratio"})
forest(
    a,
    u,
    [
        "Dairy, pooled",
        "Dairy, stratified",
        "Host-restricted, pooled",
        "Host-restricted, stratified",
    ],
    [teal, teal, red, red],
    "Defence vs control",
)
a.set_xticks([0.5, 0.6, 0.8, 1, 1.2], ["0.5", "0.6", "0.8", "1", "1.2"])
a.set_xlim(0.49, 1.21)
for i, r in enumerate(u.itertuples()):
    a.text(
        1.04,
        i,
        f"{r.ratio:.3f}  ({r.low:.3f}–{r.high:.3f})",
        va="center",
        transform=a.get_yaxis_transform(),
        fontsize=10,
    )
a.text(
    1.04,
    1.065,
    "OR  (95% interval)",
    transform=a.transAxes,
    fontweight="bold",
    fontsize=10,
)
save(4)
import dendropy
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, TwoSlopeNorm

tree = dendropy.Tree.get(
    path="results/cohort.nwk", schema="newick", preserve_underscores=True
)
rev = (
    pd.read_csv("inputs/species_tip.csv", index_col=0)
    .reset_index()
    .set_index("tip")
    .iloc[:, 0]
)
leaves = list(tree.leaf_node_iter())
names = [rev[n.taxon.label] for n in leaves]
df = s.set_index("species").loc[names]
assert len(df) == 1160
for i, node in enumerate(leaves):
    node.pos = i
for node in tree.preorder_node_iter():
    node.x = 0 if node.parent_node is None else node.parent_node.x + node.edge_length
lines = []
for node in tree.postorder_node_iter():
    if not node.is_leaf():
        yy = [k.pos for k in node.child_node_iter()]
        node.pos = (min(yy) + max(yy)) / 2
        lines.append([(node.x, min(yy)), (node.x, max(yy))])
    if node.parent_node is not None:
        lines.append([(node.parent_node.x, node.pos), (node.x, node.pos)])
f = plt.figure(figsize=(11.2, 11))
g = f.add_gridspec(
    1,
    6,
    width_ratios=[4.9, 0.36, 0.4, 0.4, 2.15, 2.45],
    left=0.045,
    right=0.97,
    top=0.925,
    bottom=0.075,
    wspace=0.09,
)
a = f.add_subplot(g[0, 0])
a.add_collection(LineCollection(lines, colors="#45617a", linewidths=0.34))
a.set_xlim(0, max(n.x for n in leaves) * 1.02)
a.set_ylim(-0.5, len(df) - 0.5)
a.axis("off")
a.set_title(
    "A   GTDB bacterial tree   ·   1,160 species", loc="left", fontweight="bold"
)
a.plot([0, 0.2], [-23, -23], clip_on=False, color="black")
a.text(0.22, -23, "0.2 tree units", va="center", fontsize=9)
maps = [ListedColormap(["#e5eaf0", red, teal]), "PuOr_r", "viridis"]
values = [df.host + 2 * df.milk, df.resid, df.y]
norms = [
    mpl.colors.Normalize(0, 2),
    TwoSlopeNorm(vmin=-2, vcenter=0, vmax=2),
    mpl.colors.Normalize(0, np.log1p(30)),
]
images = []
for j in range(3):
    b = f.add_subplot(g[0, j + 1])
    images.append(
        b.imshow(
            np.array(values[j])[:, None],
            aspect="auto",
            interpolation="nearest",
            origin="lower",
            cmap=maps[j],
            norm=norms[j],
        )
    )
    b.set_title("BCD"[j], fontweight="bold")
    b.axis("off")
# Mark actual tip membership rather than the entire range of non-contiguous groups.
labels = f.add_subplot(g[0, 4])
labels.set(xlim=(0, 1), ylim=(-0.5, len(df) - 0.5))
labels.axis("off")
labels.set_title("Selected taxa", loc="left", fontsize=10, fontweight="bold")
phy = pd.read_csv("inputs/phyla.csv").set_index("species").loc[names].phylum
track = []
for q, yy in [
    ("Chlamydiales", 555),
    ("Rickettsiales", 661),
    ("Mycoplasmatota", 83),
    ("Lactobacillales", 440),
]:
    ix = np.where((phy == q) | (df.order == q))[0]
    assert len(ix) > 0
    labels.hlines(ix, 0, 0.065, color="#162e48", lw=0.8)
    mid = np.median(ix)
    labels.plot([0.07, 0.18, 0.22], [mid, yy, yy], c="#486784", lw=1)
    labels.text(
        0.245,
        yy,
        q + "\n(n = " + str(len(ix)) + ")",
        fontsize=9,
        va="center",
        color="#17364d",
    )
    track.extend([(q, int(i + 1), names[i]) for i in ix])
pd.DataFrame(track, columns=["taxon", "row_from_bottom", "species"]).to_csv(
    "results/figure5_labels.csv", index=False
)
c = f.add_subplot(g[0, -1])
c.axis("off")


def note(y, t, bold=False):
    c.text(
        0.04,
        y,
        t,
        transform=c.transAxes,
        va="top",
        fontsize=10,
        fontweight="bold" if bold else "normal",
    )


note(1, "B   Group", True)
for i, (k, col) in enumerate(
    zip(["Background", "Host-restricted", "Dairy"], ["#e5eaf0", red, teal])
):
    c.scatter([0.1], [0.95 - 0.045 * i], s=68, marker="s", c=col, transform=c.transAxes)
    c.text(0.2, 0.95 - 0.045 * i, k, transform=c.transAxes, va="center", fontsize=10)
for j, top, name, ticks in [
    (1, 0.77, "C   Pseudogene excess", [-2, 0, 2]),
    (2, 0.46, "D   Defence systems", [0, 1, 3, 10, 30]),
]:
    note(top, name, True)
    cb = f.colorbar(images[j], cax=c.inset_axes([0.08, top - 0.245, 0.15, 0.2]))
    cb.set_ticks(ticks if j == 1 else np.log1p(ticks), labels=[str(v) for v in ticks])
    cb.ax.tick_params(labelsize=9)
note(
    0.135,
    "Each row is one tip.\nColours saturate at\nthe ends of the scales.\nCounts use log(1 + n).",
)
for ext in ["png", "pdf"]:
    f.savefig("figures/Figure5." + ext, dpi=400, bbox_inches="tight")
plt.close()
pd.DataFrame({"species": names, "row_from_bottom": np.arange(len(df)) + 1}).to_csv(
    "results/tip_order.csv", index=False
)

# Comparator sensitivity and overlap
g = data("audit_gls").set_index("model")
pairs = data("audit_pair_n").set_index("model")
ids = pairs.index.tolist()
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(9.8, 4.55), gridspec_kw={"width_ratios": [1.7, 1]}
)
for a in [ax, bx]:
    a.set_ylim(-0.6, 4.7)
    for j in [0, 2, 4]:
        a.axhspan(j - 0.47, j + 0.47, color="#eff5f6", zorder=-5)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
ax.axvline(0, color="#82909a", ls="--", lw=1)
for j, k in enumerate(ids):
    for suf, col, dy, marker, lab in [
        ("", blue, 0.13, "s", "All medians"),
        (" positive", teal, -0.13, "o", "Positive medians"),
    ]:
        r = g.loc[k + suf]
        ax.errorbar(
            r.beta,
            4 - j + dy,
            xerr=[[r.beta - r.lo], [r.hi - r.beta]],
            fmt=marker,
            color=col,
            capsize=3,
            lw=1.5,
            label=lab if not j else None,
        )
    n = pairs.at[k, "n"]
    bx.barh(4 - j, n, height=0.4, color=red)
    bx.text(n + 0.16, 4 - j, str(n), va="center", weight="bold")
ax.set_yticks(range(5), ids[::-1])
bx.set_yticks([])
ax.set_xlim(-2.05, 0.12)
bx.set_xlim(0, 8)
bx.set_xticks(range(0, 9, 2))
ax.set_title("A   Adjusted host coefficient", loc="left", weight="bold", fontsize=12)
bx.set_title("B   Eligible pairs", loc="left", weight="bold", fontsize=12)
ax.set_xlabel("Difference in ln(1 + median count)")
bx.set_xlabel("Matched species pairs")
ax.legend(
    frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.58, -0.20), ncol=2
)
save(6)

# Positive medians only. Overlap in range does not imply matched ancestry.
g = data("size_gls").set_index(["model", "subset"])
r = data("size_ranges").set_index("model")
ids = ["Original", "Documented", "Restricted", "Syn-doc", "Syn-strict"]
fig, (ax, bx) = plt.subplots(
    1, 2, figsize=(10.1, 4.9), gridspec_kw={"width_ratios": [1.8, 1]}
)
for a in [ax, bx]:
    a.set_ylim(-0.6, 4.65)
    for j in [0, 2, 4]:
        a.axhspan(j - 0.47, j + 0.47, color="#eff5f6", zorder=-5)
    a.spines["left"].set_visible(False)
    a.tick_params(axis="y", length=0)
ax.axvline(0, color="#82909a", ls="--", lw=1)
for j, k in enumerate(ids):
    for sub, col, dy, sym, lab in [
        ("All", blue, 0.13, "s", "All sizes"),
        ("Shared", teal, -0.13, "o", "Shared size range"),
    ]:
        z = g.loc[(k, sub), :]
        ax.errorbar(
            z.beta,
            4 - j + dy,
            xerr=[[z.beta - z.low], [z.high - z.beta]],
            fmt=sym,
            color=col,
            capsize=3,
            lw=1.5,
            label=lab if not j else None,
        )
    n = r.at[k, "kept_host"]
    m = r.at[k, "hosts"]
    bx.barh(4 - j, m, height=0.42, color="#cbd6e3")
    bx.barh(4 - j, n, height=0.42, color=teal)
    bx.text(m + 1, 4 - j, f"{n}/{m}", va="center", weight="bold", fontsize=10)
ax.set_yticks(range(5), ids[::-1])
bx.set_yticks([])
ax.set_xlim(-1.82, 0.06)
bx.set_xlim(0, 62)
bx.set_xticks(range(0, 51, 10))
ax.set_title("A   Adjusted host coefficient", loc="left", weight="bold", fontsize=12)
bx.set_title("B   Host species retained", loc="left", weight="bold", fontsize=12)
ax.set_xlabel("Difference in ln(1 + median count)")
bx.set_xlabel("Species in shared range / total")
ax.legend(
    frameon=False, fontsize=10, loc="upper center", bbox_to_anchor=(0.52, -0.2), ncol=2
)
save(7)
