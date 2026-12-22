"""Static figures, drawn only from the files in reports/."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import MultipleLocator, PercentFormatter

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": GRID, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 12,
    "axes.titlecolor": INK, "axes.axisbelow": True, "legend.frameon": False})


def _name(s):
    return {"games_video": "Games & video", "public_relations": "PR", "network_hosting": "Hosting",
            "ecommerce": "E-commerce"}.get(s, s.replace("_", " ").capitalize())


def _save(fig, path):
    fig.savefig(path, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def sectors(reports):
    t = pd.read_csv(reports / "sectors.csv", index_col="sector").sort_values("exit_5y")
    y = range(len(t))
    fig, ax = plt.subplots(figsize=(8, 0.36 * len(t) + 1.4))
    ax.hlines(y, t.lo, t.hi, color=BLUE, lw=2, alpha=.35)
    ax.scatter(t.v1_rate, y, s=48, color=ORANGE, edgecolor="white", lw=1.5, zorder=3,
               label="v1: share ever exited, all companies")
    ax.scatter(t.exit_5y, y, s=64, color=BLUE, edgecolor="white", lw=1.5, zorder=4,
               label="v2: exit within 5 years of first funding (95% CI)")
    ax.set_yticks(list(y), [_name(s) for s in t.index])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.grid(axis="x", color=GRID)
    ax.set_xlim(0)
    ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.set_title("Exit rate by sector, before and after fixing the cohort", pad=44)
    ax.legend(loc="lower left", bbox_to_anchor=(-.02, 1), ncol=1, borderaxespad=0.2)
    _save(fig, reports / "sectors.png")


def incidence(reports):
    c = pd.read_csv(reports / "cumulative_incidence.csv", index_col="month")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for col, color, label in [("acquisition", BLUE, "Acquired"), ("closed", ORANGE, "Closed"),
                              ("ipo", AQUA, "IPO")]:
        ax.plot(c.index / 12, c[col], color=color, lw=2)
        ax.annotate(f"{label} {c[col].iloc[-1]:.0%}", (c.index[-1] / 12, c[col].iloc[-1]),
                    xytext=(6, 0), textcoords="offset points", va="center")
    ax.set(xlabel="Years since first funding", xlim=(0, 7), ylim=(0, .2))
    ax.yaxis.set_major_locator(MultipleLocator(.05))
    ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
    ax.grid(axis="y", color=GRID)
    ax.set_title("What has happened to funded startups, by years since first funding")
    _save(fig, reports / "cumulative_incidence.png")


def model(reports):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    names = ["sector only", "rounds only", "full"]
    for ax, (key, title) in zip(axes, [("model_3y", "3-year horizon, tested on 2008 cohort"),
                                       ("model_5y", "5-year horizon, tested on 2006 cohort")]):
        m = json.loads((reports / f"{key}.json").read_text())["models"]
        for i, n in enumerate(reversed(names)):
            lo, hi = m[n]["auc_ci"]
            ax.hlines(i, lo, hi, color=BLUE, lw=2, alpha=.35)
            ax.scatter(m[n]["auc"], i, s=64, color=BLUE, edgecolor="white", lw=1.5, zorder=3)
            ax.annotate(f"{m[n]['auc']:.2f}", (m[n]["auc"], i), xytext=(0, 9),
                        textcoords="offset points", ha="center")
        ax.axvline(.5, color=MUTED, lw=1)
        ax.set(xlim=(.42, .75), ylim=(-.5, 2.5), xlabel="AUC (0.5 = coin flip), 95% CI")
        ax.set_yticks(range(3), ["Full model", "Rounds only", "Sector only"])
        ax.tick_params(axis="y", length=0, labelcolor=INK)
        ax.grid(axis="x", color=GRID)
        ax.set_title(title, fontsize=11)
    fig.tight_layout(w_pad=3)
    _save(fig, reports / "model.png")


def draw_all(reports):
    sectors(reports)
    incidence(reports)
    model(reports)
