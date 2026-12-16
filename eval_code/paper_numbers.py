"""Prints the numbers quoted in the text of the paper (Sections 5 and 6)."""
from pathlib import Path

import pandas as pd
from scipy.stats import chi2

RESULTS = Path(__file__).resolve().parents[1] / "results_clip"

summary = pd.read_csv(RESULTS / "summary.csv", keep_default_na=False, na_values=["", "nan", "NaN"])
full = summary[summary["fs"] == "None"]        # full spectrum, no feature selection
selected = summary[summary["fs"] != "None"]

print("== Best FS+ML model per parameter and input")
best = summary.loc[summary.groupby(["target", "input"])["R2"].idxmax()]
print(best[["target", "input", "fs", "model", "R2", "RMSE", "bias", "RPD", "n_features"]].round(4).to_string())

print("\n== Gain in R2 of the best FS+ML model over the best full-spectrum model")
gain = selected.groupby(["target", "input"])["R2"].max() - full.groupby(["target", "input"])["R2"].max()
print(gain.round(3).to_string())

print("\n== (parameter, input, regressor) groups in which some FS method beats the full spectrum")
wins = total = 0
for _, g in summary.groupby(["target", "input", "model"]):
    if "None" in set(g["fs"]) and len(g) > 1:
        total += 1
        wins += g.loc[g["fs"] != "None", "R2"].max() > g.loc[g["fs"] == "None", "R2"].iloc[0]
print(wins, "of", total)

print("\n== CARS + GPR on the fused input (number of bands and R2)")
cars = summary[(summary["fs"] == "CARS") & (summary["model"] == "GPR") & (summary["input"] == "VNIR+MIR")]
print(cars[["target", "R2", "n_features"]].round(4).to_string())

print("\n== Friedman test p-values (statistics from the ranks table)")
print("FS methods:", chi2.sf(285.4, 7), " regressors:", chi2.sf(446.3, 8))

print("\n== Leave-one-country-out (LOCO) / random-CV RMSE ratios")
loco = pd.read_csv(RESULTS / "location" / "loco_summary.csv")
print("mean ratio", round(loco["ratio"].mean(), 3), "| combinations", len(loco),
      "| ratio < 1:", (loco["ratio"] < 1).sum())
print(loco.groupby("target")["ratio"].mean().round(2).to_string())
print(loco.sort_values("ratio", ascending=False)[["target", "country", "ratio"]].head(10).round(2).to_string())
print(loco.sort_values("ratio")[["target", "country", "ratio"]].head(3).round(2).to_string())

print("\n== Per-country RMSE and Kruskal-Wallis p-values")
country = pd.read_csv(RESULTS / "location" / "per_country_cv.csv")
print(country.round(3).to_string())
