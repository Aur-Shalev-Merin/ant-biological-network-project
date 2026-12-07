"""
sir.py: SIR simulation on the 3-hour contact networks (report Figure 13).

Model: the class SIR (hw7 run_SIR), discrete time steps, run 2,000 times per network.
  - An edge means the two ants touched at least once in the 3-hour window (contact time and counts ignored).
  - The treated foragers start infected (in the before-treatment networks, the same ants before treatment).
  - Each step, every infected-susceptible edge transmits with probability 1 - exp(-beta) (about beta),
    and each infected ant recovers with probability GAMMA = 0.4 (checked on the state at the start of the step).
  - beta is set once, on the before-treatment networks, so that on average half of the non-treated ants get
    infected; the same beta is then used for every network.
Outcome: percentage of nurses ever infected (queen, untreated foragers, all non-treated ants as context).
Test of pathogen vs sham change, two ways:
  A  every 3-hour window is a data point: the paper's mixed model,
     outcome ~ after * pathogen + colony size, random colony and time of day
  B  each colony counted once: its mean (after - before) over time-of-day-matched windows, permutation test
Colony 248's after-treatment 18:00 window covers only part of the 3 hours and is left out.

Input:   GraphML networks, one per colony x period x 3-hour window, with node attribute "role"
         (queen / nurse / untreated forager / treated forager) and graph attributes colony, treatment, period.
         Built from interaction_lists/3h_bins/; not in the repo (default folder networks/bins).
Outputs: results/sir_by_network.csv, results/sir_tests.csv, results/fig_sir.png

Run from the repo root:
  python analysis/sir.py [networks folder]   simulate + test + figure (about 15 min)
  python analysis/sir.py --figure            figure only, from results/sir_*.csv
"""
import re
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEED = 42
GAMMA = 0.4
N_RUNS = 2000                  # epidemics per network
N_CAL = 300                    # epidemics per network while setting beta
TARGET = 0.5                   # mean share of non-treated ants infected on the before-treatment networks
N_PERM = 20000
INCOMPLETE = {(248, "Post", "TH6_TD18")}
OUTCOMES = ["frac_nonseed_infected", "frac_nurses_infected", "frac_untreated_foragers_infected",
            "p_queen_infected"]
NAME = re.compile(r"colony(\d+)_\w+?_(Pre|Post)_(TH-?\d+_TD(\d+))\.graphml")


# ------------------------------------------------------------------------------------------------ simulation
def load(path):
    G = nx.read_graphml(path, node_type=int)
    nodes = sorted(G)
    roles = np.array([G.nodes[v]["role"] for v in nodes])
    W = nx.to_numpy_array(G, nodelist=nodes, weight=None)          # yes/no contact: every edge = 1
    return dict(colony=int(G.graph["colony"]), treatment=G.graph["treatment"], period=G.graph["period"],
                W=W, roles=roles, seeds=np.flatnonzero(roles == "treated forager"))


def run_sir(W, seeds, beta, gamma, n_runs, rng):
    """n_runs epidemics at once. A susceptible ant escapes infection in a step with probability
    exp(-beta * number of infected neighbours), i.e. one independent trial per infected-susceptible edge.
    Returns t_inf (n_runs x n): step at which each ant was infected, -1 if never."""
    n = W.shape[0]
    I = np.zeros((n_runs, n), bool)
    I[:, seeds] = True
    S = ~I
    t_inf = np.full((n_runs, n), -1, np.int32)
    t_inf[:, seeds] = 0
    t = 0
    while I.any():
        force = I.astype(np.float64) @ W
        new = S & (rng.random((n_runs, n)) < -np.expm1(-beta * force))
        rec = I & (rng.random((n_runs, n)) < gamma)
        S &= ~new
        I = (I & ~rec) | new
        t += 1
        t_inf[new] = t
    return t_inf


def outcomes(t_inf, roles):
    ever = t_inf >= 0
    return dict(frac_nonseed_infected=ever[:, roles != "treated forager"].mean(),
                frac_nurses_infected=ever[:, roles == "nurse"].mean(),
                frac_untreated_foragers_infected=ever[:, roles == "untreated forager"].mean(),
                p_queen_infected=ever[:, roles == "queen"].mean())


def net_rng(net, *extra):
    """Separate, reproducible random stream per network."""
    return np.random.default_rng([SEED, net["colony"], net["period"] == "Post", *extra])


def calibrate(pre_nets, n_iter=30):
    """beta such that the mean share of non-treated ants infected over the before networks = TARGET
    (bisection on log beta, same random numbers at every step)."""
    def mean_frac(beta):
        return np.mean([outcomes(run_sir(n["W"], n["seeds"], beta, GAMMA, N_CAL, net_rng(n, 999)),
                                 n["roles"])["frac_nonseed_infected"] for n in pre_nets])
    lo, hi = -12.0, 4.0
    for _ in range(n_iter):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_frac(np.exp(mid)) < TARGET else (lo, mid)
    return np.exp((lo + hi) / 2)


def simulate(folder):
    nets = []
    for p in sorted(folder.glob("*.graphml")):
        m = NAME.search(p.name)
        if (int(m[1]), m[2], m[3]) in INCOMPLETE:
            continue
        n = load(p)
        n.update(window=m[3], time_of_day=int(m[4]))
        nets.append(n)
    beta = calibrate([n for n in nets if n["period"] == "Pre"])
    print(f"{len(nets)} networks, beta = {beta:.5f}", flush=True)
    rows = []
    for k, n in enumerate(nets):
        t_inf = run_sir(n["W"], n["seeds"], beta, GAMMA, N_RUNS, net_rng(n, 182, k))
        rows.append(dict(colony=n["colony"], treatment=n["treatment"], period=n["period"], window=n["window"],
                         time_of_day=n["time_of_day"], beta=beta, n_ants=len(n["roles"]),
                         **outcomes(t_inf, n["roles"])))
    d = pd.DataFrame(rows)
    d = d.merge(d.groupby("colony").n_ants.max().rename("colony_size"), on="colony")
    return d.sort_values(["colony", "period", "time_of_day"])


# ------------------------------------------------------------------------------------------------ tests
def matched_change(d):
    """Per colony: mean over time-of-day-matched windows of (after - before)."""
    wide = d.pivot_table(index=["colony", "treatment", "time_of_day"], columns="period", values=OUTCOMES)
    return pd.DataFrame({c: (wide[(c, "Post")] - wide[(c, "Pre")]).groupby(level=[0, 1]).mean()
                         for c in OUTCOMES}).reset_index()


def permutation_test(x_path, x_sham):
    """Pathogen mean - sham mean, two-sided permutation p (treatment labels shuffled)."""
    obs = x_path.mean() - x_sham.mean()
    pooled, n = np.concatenate([x_path, x_sham]), len(x_path)
    idx = np.argsort(np.random.default_rng(SEED).random((N_PERM, len(pooled))), axis=1)
    perm = pooled[idx][:, :n].mean(axis=1) - pooled[idx][:, n:].mean(axis=1)
    return (np.sum(np.abs(perm) >= abs(obs) - 1e-12) + 1) / (N_PERM + 1)


def mixed_model_p(d, measure):
    """The paper's model: measure ~ after * pathogen + colony size, random colony and time of day.
    Returns the p-value of the after:pathogen interaction."""
    d = d.dropna(subset=[measure])
    d = d.assign(post=(d.period == "Post").astype(int), pathogen=(d.treatment == "pathogen").astype(int),
                 one=1, size_z=(d.colony_size - d.colony_size.mean()) / d.colony_size.std())
    vc = {"colony": "0 + C(colony)", "tod": "0 + C(time_of_day)"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")      # "MLE on the boundary" from the dummy group needed for crossed effects
        fit = smf.mixedlm(f"{measure} ~ post * pathogen + size_z", d, groups="one", vc_formula=vc).fit(reml=True)
    return fit.pvalues["post:pathogen"]


def tests(d):
    chg = matched_change(d)
    rows = []
    for m in OUTCOMES:
        x_p = chg.loc[chg.treatment == "pathogen", m].dropna().to_numpy(float)
        x_s = chg.loc[chg.treatment == "control", m].dropna().to_numpy(float)
        rows.append(dict(outcome=m, mean_change_sham=x_s.mean(), mean_change_pathogen=x_p.mean(),
                         p_every_window=mixed_model_p(d, m), p_each_colony_once=permutation_test(x_p, x_s),
                         n_pathogen=len(x_p), n_sham=len(x_s)))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------------------------ figure
def figure(d, t):
    col = {"control": "#1b9e77", "pathogen": "#7b3294"}
    ink, muted, grid = "#222222", "#6b6a66", "#d9d8d4"
    plt.rcParams.update({"font.size": 8.5, "axes.titlesize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.edgecolor": muted, "xtick.color": muted, "ytick.color": muted, "text.color": ink,
                         "axes.labelcolor": ink, "axes.spines.top": False, "axes.spines.right": False,
                         "font.family": "DejaVu Sans"})
    d = d.assign(pct=100 * d.frac_nurses_infected)
    t = t.set_index("outcome").loc["frac_nurses_infected"]
    windows = d.pivot_table(index=["colony", "treatment", "time_of_day"], columns="period", values="pct").dropna()
    colonies = windows.groupby(["colony", "treatment"]).mean()
    n_col = colonies.groupby(level="treatment").size()

    fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.3), sharey=True, layout="constrained")
    panels = [(axes[0], windows, 0.10, f"A   Every 3-hour window counted\n"
                                       f"      p = {t.p_every_window:.3f} (paper's mixed model)"),
              (axes[1], colonies, 0.40, f"B   Each colony counted once ({n_col['pathogen']} vs {n_col['control']})\n"
                                        f"      p = {t.p_each_colony_once:.2f} (permutation test)")]
    for ax, w, alpha, title in panels:
        for tr, dx in (("control", -0.03), ("pathogen", 0.03)):
            x = w.xs(tr, level="treatment")
            for _, r in x.iterrows():
                ax.plot([dx, 1 + dx], [r.Pre, r.Post], color=col[tr], alpha=alpha, lw=0.6)
            ax.plot([dx, 1 + dx], [x.Pre.mean(), x.Post.mean()], color=col[tr], lw=2.4, marker="o", ms=5,
                    markeredgecolor="white", markeredgewidth=1, solid_capstyle="round", zorder=3)
        ax.set_xticks([0, 1], ["before\ntreatment", "after\ntreatment"])
        ax.set_xlim(-0.2, 1.2)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=grid, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left")
    axes[0].set_ylabel("Nurses infected in simulated outbreak (%)")
    handles = [Line2D([], [], color=col["control"], lw=2.4, marker="o", ms=5, markeredgecolor="white"),
               Line2D([], [], color=col["pathogen"], lw=2.4, marker="o", ms=5, markeredgecolor="white"),
               Line2D([], [], color=muted, lw=0.8, alpha=0.6)]
    fig.legend(handles, ["Sham average", "Pathogen average", "Thin line: one window (A) or one colony (B)"],
               loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.savefig(RESULTS / "fig_sir.png", dpi=300, facecolor="white")


if __name__ == "__main__":
    if "--figure" in sys.argv:
        d = pd.read_csv(RESULTS / "sir_by_network.csv")
        t = pd.read_csv(RESULTS / "sir_tests.csv")
    else:
        args = [a for a in sys.argv[1:] if not a.startswith("--")]
        d = simulate(Path(args[0]) if args else ROOT / "networks/bins")
        d.to_csv(RESULTS / "sir_by_network.csv", index=False)
        t = tests(d)
        t.to_csv(RESULTS / "sir_tests.csv", index=False)
        print(t.round(4).to_string(index=False))
    figure(d, t)
