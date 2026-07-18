import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.interpolate import make_interp_spline

TIER1_ONLY = False

TIER1 = {"England","Ireland","Scotland","Wales","France","Italy",
         "Australia","New Zealand","South Africa","Argentina"}

df = pd.read_csv("data/output/ELO.csv")
df = df.dropna(subset=["Prob_Home", "Home_Away_Draw"])
if TIER1_ONLY:
    df = df[df["Home_Team"].isin(TIER1) & df["Away_Team"].isin(TIER1)].reset_index(drop=True)

# Only use decisive games (win/loss) for cleaner calibration, or include draws as 0.5
# Bin by predicted probability into ~20 equal-width bins from 0.5 to 1.0
# We only look at the favorite side: P_home >= 0.5
df_fav = df[df["Prob_Home"] >= 0.5].copy()
df_fav["pred"] = df_fav["Prob_Home"]
df_fav["actual"] = df_fav["Home_Away_Draw"]

# Also include cases where away is the favorite
df_und = df[df["Prob_Home"] < 0.5].copy()
df_und["pred"] = df_und["Prob_Away"]
df_und["actual"] = 1 - df_und["Home_Away_Draw"]

df_all = pd.concat([df_fav[["pred", "actual"]], df_und[["pred", "actual"]]], ignore_index=True)

bins = np.linspace(0.5, 1.0, 26)
df_all["bin"] = pd.cut(df_all["pred"], bins=bins, include_lowest=True)

grouped = df_all.groupby("bin", observed=True)
bin_centers = grouped["pred"].mean()
obs_mean = grouped["actual"].mean()
n = grouped["actual"].count()

mask = n >= 10
x = bin_centers[mask].values
y = obs_mean[mask].values

# Bootstrap CI on the spline fit
rng = np.random.default_rng(42)
N_BOOT = 500
x_smooth = np.linspace(x.min(), x.max(), 300)
boot_curves = []
k = min(3, len(x) - 1)
for _ in range(N_BOOT):
    idx = rng.integers(0, len(df_all), size=len(df_all))
    sample = df_all.iloc[idx]
    sample = sample.copy()
    sample["bin"] = pd.cut(sample["pred"], bins=bins, include_lowest=True)
    grp = sample.groupby("bin", observed=True)
    bx = grp["pred"].mean()[mask].values
    by = grp["actual"].mean()[mask].values
    if len(bx) < k + 1 or np.any(np.isnan(by)):
        continue
    try:
        boot_curves.append(make_interp_spline(bx, by, k=k)(x_smooth))
    except Exception:
        continue

boot_curves = np.array(boot_curves)
y_lower = np.clip(np.percentile(boot_curves, 2.5, axis=0), 0, 1)
y_upper = np.clip(np.percentile(boot_curves, 97.5, axis=0), 0, 1)
spl = make_interp_spline(x, y, k=k)
y_smooth = spl(x_smooth)

fig, ax = plt.subplots(figsize=(8, 7))

ax.fill_between(x_smooth, y_lower, y_upper, color="lightgray", alpha=0.6)
ax.plot(x_smooth, y_smooth, color="gray", linewidth=1.2, zorder=2)
ax.scatter(x, y, color="black", s=40, zorder=3)
ax.plot([0.5, 1.0], [0.5, 1.0], color="black", linewidth=0.6, linestyle="--", alpha=0.4)

ax.set_xlim(0.48, 1.02)
ax.set_ylim(0.0, 1.05)
ax.set_xlabel("Predicted Probability of Winning", fontsize=12)
ax.set_ylabel("Observed Probability of Winning", fontsize=12)
ax.set_title("ELOR calibration: predicted vs observed win probability",
             fontsize=13, pad=12)
subtitle = "Tier 1 games only (2,769 games)" if TIER1_ONLY else "All international rugby games from 1893 to present"
ax.text(0.5, 1.07, subtitle,
        transform=ax.get_xaxis_transform(), ha="left", va="top",
        fontsize=10, color="gray")
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)

plt.savefig("data/output/calibration_plot.png", dpi=150, bbox_inches="tight")
print("Saved data/output/calibration_plot.png")
