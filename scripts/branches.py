"""Count label changes and construct non-overlapping paths on the GTDB tree."""

import gzip

import dendropy
import numpy as np
import pandas as pd

s = pd.read_csv("results/species.csv").set_index("species")
T = pd.read_csv("inputs/species_tip.csv", index_col=0)
tr = dendropy.Tree.get(
    data=gzip.open("inputs/bac120.tree.gz", "rt").read(),
    schema="newick",
    preserve_underscores=True,
    rooting="force-rooted",
)
tr.retain_taxa_with_labels(T.tip.to_list())
tr.ladderize(ascending=True)
tr.write(path="results/cohort.nwk", schema="newick")
labels = T.tip.to_dict()
rev = {v: k for k, v in labels.items()}
cats = pd.read_csv("results/ecology.csv").set_index("species")["class"]
# Equal-cost parsimony on the recorded labels. Other focal categories are uninformative.
for key, focus in [
    ("all", set(cats.index)),
    ("intracellular", set(cats[cats == "I"].index)),
    ("dependent", set(cats[cats.isin(["I", "H"])].index)),
]:
    rows = []
    for node in tr.postorder_node_iter():
        if node.is_leaf():
            sp = rev[node.taxon.label]
            g = 1 if sp in focus else 0 if s.at[sp, "sp_group"] == "other" else None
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
    a.to_csv("results/disjoint_" + key + ".csv", index=False)
    print(
        key,
        tr.seed_node.cost,
        len(a),
        a.median(numeric_only=True).to_dict(),
        [(k, sum(a[k] < 0), sum(a[k] == 0), sum(a[k] > 0)) for k in a.columns[-3:]],
    )
