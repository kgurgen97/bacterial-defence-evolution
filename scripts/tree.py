"""Construct the covariance matrix and fit phylogenetic regressions."""

import numpy as np
from scipy import optimize, stats


def vcv_from_tree(tree, labels):
    """shared root-to-MRCA path length for every pair, and root-to-tip depth on the diagonal"""
    idx = {l: i for i, l in enumerate(labels)}
    n = len(labels)
    V = np.zeros((n, n))
    # depth of every node from the root
    for node in tree.preorder_node_iter():
        node.depth = (
            0.0
            if node.parent_node is None
            else node.parent_node.depth + (node.edge_length or 0.0)
        )
    # post-order: at each node, pairs split across different children have this node as their MRCA
    for node in tree.postorder_node_iter():
        if node.is_leaf():
            node.tipidx = (
                [idx[node.taxon.label]]
                if node.taxon and node.taxon.label in idx
                else []
            )
            continue
        kids = [c.tipidx for c in node.child_node_iter()]
        for a in range(len(kids)):
            for b in range(a + 1, len(kids)):
                if not kids[a] or not kids[b]:
                    continue
                ia, ib = np.array(kids[a]), np.array(kids[b])
                V[np.ix_(ia, ib)] = node.depth
                V[np.ix_(ib, ia)] = node.depth
        node.tipidx = [i for k in kids for i in k]
    for node in tree.leaf_node_iter():
        if node.taxon and node.taxon.label in idx:
            i = idx[node.taxon.label]
            V[i, i] = node.depth
    return V


# ------------------------------------------------------------------ PGLS
def pgls(y, X, V, lam=None):
    """generalised least squares under a phylogenetic covariance, Pagel's lambda by ML if not given"""
    n, p = X.shape
    off = ~np.eye(n, dtype=bool)

    def build(l):
        W = V.copy()
        W[off] *= l
        return W

    def neglogl(l):
        W = build(l)
        try:
            L = np.linalg.cholesky(W + 1e-12 * np.eye(n))
        except np.linalg.LinAlgError:
            return 1e12
        Xs = np.linalg.solve(L, X)
        ys = np.linalg.solve(L, y)
        b, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
        r = ys - Xs @ b
        s2 = float(r @ r) / n
        if s2 <= 0:
            return 1e12
        logdet = 2 * np.sum(np.log(np.diag(L)))
        return 0.5 * (n * np.log(2 * np.pi * s2) + logdet + n)

    if lam is None:
        res = optimize.minimize_scalar(
            neglogl, bounds=(0.0, 1.0), method="bounded", options=dict(xatol=1e-3)
        )
        lam = float(res.x)
    W = build(lam)
    L = np.linalg.cholesky(W + 1e-12 * np.eye(n))
    Xs = np.linalg.solve(L, X)
    ys = np.linalg.solve(L, y)
    b, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
    r = ys - Xs @ b
    s2 = float(r @ r) / (n - p)
    cov = s2 * np.linalg.inv(Xs.T @ Xs)
    se = np.sqrt(np.diag(cov))
    tval = b / se
    pval = 2 * stats.t.sf(np.abs(tval), n - p)
    return dict(
        beta=b,
        se=se,
        t=tval,
        p=pval,
        lam=lam,
        logl=-neglogl(lam),
        n=n,
        s2=s2,
        fitted=X @ b,
    )


if __name__ == "__main__":
    import gzip

    import dendropy
    import pandas as pd

    labels = pd.read_csv("inputs/species_tip.csv").tip.tolist()
    tree = dendropy.Tree.get(
        data=gzip.open("inputs/bac120.tree.gz", "rt").read(),
        schema="newick",
        preserve_underscores=True,
        rooting="force-rooted",
    )
    tree.retain_taxa_with_labels(labels)
    V = vcv_from_tree(tree, labels)
    assert np.linalg.eigvalsh(V).min() > 0
    np.savez_compressed("results/tree.npz", V=V, labels=labels)
