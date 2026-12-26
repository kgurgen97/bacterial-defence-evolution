"""Collect model estimates for the supplementary tables."""

import pandas as pd


def read(k):
    return pd.read_csv("results/" + k + ".csv")


r = read("sensitivity")
part = r[
    (r.term == "host") & ~r.model.str.contains("interaction|test ")
    | ((r.model == "four strata") & r.term.isin(list("IHFU")))
].copy()
part["model"] = part.model.where(part.model != "four strata", "Stratum " + part.term)
part[["model", "n", "hosts", "lambda", "beta", "lo", "hi", "p"]].to_csv(
    "results/robustness.csv", index=False
)
b = read("interactions").merge(
    r[r.term == "host slope"][["model", "beta", "lo", "hi"]], on="model"
)
b.to_csv("results/joint.csv", index=False)
a = pd.concat([read("absence"), read("absence_all")])
a.insert(0, "definition", ["Median zero", "All zero"])
a.to_csv("results/two_part.csv", index=False)
