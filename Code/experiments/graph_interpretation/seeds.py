"""Trained XOR networks for several seeds and numbers of electrons, for the graph interpretation.

For every N_e in N_ELECTRONS, runs are trained with seeds 1, 2, 3, ... until N_GOOD of them
have learned XOR: training completed all epochs (not stopped by the gap check) and accuracy 100%.
A run that does not learn, or that the gap check stops, is replaced by the next seed.

Each run is saved in runs/Ne<N_e>_seed<seed>/ (summary.json, results.npz, training.png,
outputs.png); a run already there is not trained again.

Figures, in Results/Graph interpretation/figures/seeds/:
    Ne<N_e>_all_seeds.png      one row per learned seed, one column per input, at the end of training
    Ne<N_e>/seed<seed>.png     the same for one seed only, larger (inputs in a 2 x 2 layout)
In every panel: site colour = occupation <n_i>, number inside the site = on-site potential
felt by the electrons (eps_i, plus the input potential x on the input sites), small grey
number = site index, line width proportional to |t_ij| (solid t < 0, dashed t > 0).

Usage:
    python seeds.py          train what is missing, then draw the figures
    python seeds.py plot     only draw the figures from the saved runs
"""

import os
import sys

# one thread per run, since several runs go in parallel
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import json
import re
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
RUNS_DIR = HERE / "runs"
FIG_DIR = HERE.parents[2] / "Results" / "Graph interpretation" / "figures" / "seeds"

# ---- settings (same as simple_grid/main.py) ----
GATE = "XOR"
ROWS, COLS = 4, 4
IN_SITES, OUT_SITES = [0, 3], [13]
X_OFF, X_ON = -1.0, 1.0
Y_OFF, Y_ON = 0.1, 0.5
RULE, BETA, ETA, N_EPOCHS = "ep", 1e-3, 0.1, 50000

N_ELECTRONS = [3, 4, 5, 6]
N_GOOD = 5        # learned seeds wanted for each N_e
MAX_SEED = 60     # give up on an N_e after this many seeds


def run_dir(n_e, seed):
    return RUNS_DIR / f"Ne{n_e}_seed{seed}"


def learned(summary):
    return summary["status"] == "completed" and summary["accuracy"] == 1.0


def run(n_e, seed):
    """Train one network and save it. Returns its summary."""
    import tight_b_net as tb   # imported here so each worker process sets up jax on its own

    n_sites, edges, _ = tb.build_graph("grid", rows=ROWS, cols=COLS)
    X, Y = tb.logic_gate(GATE, X_OFF, X_ON, Y_OFF, Y_ON)
    eps0, t0 = tb.init_params(n_sites, len(edges), seed)

    def train(n_epochs):
        return tb.train(eps0, t0, edges, X, Y, IN_SITES, OUT_SITES, n_e, rule=RULE, beta=BETA,
                        eta=ETA, n_epochs=n_epochs, verbose=False)

    status, stop_message, n_done = "completed", None, N_EPOCHS
    try:
        eps, t, losses, gaps, history = train(N_EPOCHS)
    except RuntimeError as err:
        # the gap check stopped training in epoch n_done: keep the epochs before it
        stop_message = str(err)
        n_done = int(re.search(r"epoch (\d+)", stop_message).group(1))
        status = "stopped by gap"
        eps, t, losses, gaps, history = train(n_done)

    Y_pred = tb.predict(eps, t, edges, X, IN_SITES, OUT_SITES, n_e)
    acc = tb.accuracy(Y_pred, Y, threshold=(Y_OFF + Y_ON) / 2)
    occ = tb.occupation_history([eps], [t], edges, X, IN_SITES, n_e)[0]   # (n_inputs, n_sites)

    out = run_dir(n_e, seed)
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "settings": {
            "gate": GATE, "graph": "grid", "graph_params": {"rows": ROWS, "cols": COLS},
            "in_sites": IN_SITES, "out_sites": OUT_SITES, "n_electrons": n_e,
            "x_off": X_OFF, "x_on": X_ON, "y_off": Y_OFF, "y_on": Y_ON,
            "rule": RULE, "beta": BETA, "eta": ETA, "n_epochs": N_EPOCHS, "seed": seed,
        },
        "status": status,
        "epochs_done": n_done,
        "stop_message": stop_message,
        "final_cost": float(f"{float(losses[-1]):.4g}") if losses else None,
        "min_gap": float(f"{float(min(gaps)):.4g}") if gaps else None,
        "accuracy": float(acc),
        "predictions": [
            {"input": rounded(x), "target": rounded(y), "output": rounded(y_pred)}
            for x, y, y_pred in zip(X, Y, Y_pred)
        ],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    np.savez(out / "results.npz", eps0=eps0, t0=t0, eps=eps, t=t, edges=edges, losses=losses,
             gaps=gaps, X=X, Y=Y, Y_pred=Y_pred, outputs=history["outputs"], occupations=occ)
    if n_done > 0:
        tb.save_figure(tb.plot_training(losses, gaps, beta=BETA), out / "training.png")
        tb.save_figure(tb.plot_outputs(history["outputs"], X, Y), out / "outputs.png")
    return summary


def rounded(values, decimals=4):
    return np.round(np.asarray(values, dtype=float), decimals).tolist()


def load(n_e, seed):
    path = run_dir(n_e, seed) / "summary.json"
    return json.loads(path.read_text()) if path.exists() else None


def report(summary):
    s = summary["settings"]
    cost = f"{summary['final_cost']:.2e}" if summary["final_cost"] is not None else "-"
    return (f"Ne{s['n_electrons']} seed{s['seed']:<3d} {summary['status']:15s} "
            f"epochs {summary['epochs_done']:6d}  cost {cost:9s}  accuracy {summary['accuracy']:.0%}"
            + ("" if learned(summary) else "   -> next seed"))


def train_all():
    """Train seeds for every N_e until N_GOOD of them have learned (or MAX_SEED is reached)."""
    good = {n: set() for n in N_ELECTRONS}
    next_seed = {n: 1 for n in N_ELECTRONS}
    running = {}   # future -> (n_e, seed)
    workers = max(1, (os.cpu_count() or 2) - 2)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        def fill():
            # keep enough seeds of each N_e training to reach N_GOOD learned ones
            for n in N_ELECTRONS:
                busy = sum(1 for v in running.values() if v[0] == n)
                while len(good[n]) + busy < N_GOOD and next_seed[n] <= MAX_SEED:
                    seed = next_seed[n]
                    next_seed[n] += 1
                    summary = load(n, seed)
                    if summary is not None:   # already trained earlier
                        print(report(summary) + "   (saved)", flush=True)
                        if learned(summary):
                            good[n].add(seed)
                        continue
                    running[pool.submit(run, n, seed)] = (n, seed)
                    busy += 1

        fill()
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                n, seed = running.pop(future)
                summary = future.result()
                print(report(summary), flush=True)
                if learned(summary):
                    good[n].add(seed)
            fill()

    for n in N_ELECTRONS:
        print(f"Ne{n}: learned seeds {sorted(good[n])} (tried 1-{next_seed[n] - 1})")


def learned_seeds(n_e):
    """The first N_GOOD seeds of this N_e that learned, from the saved runs."""
    seeds = []
    for seed in range(1, MAX_SEED + 1):
        summary = load(n_e, seed)
        if summary is not None and learned(summary):
            seeds.append(seed)
    return seeds[:N_GOOD]


# ---------------- figures ----------------

def input_text(x):
    return "(" + ", ".join(f"{v:g}" for v in x) + ")"


def draw_panel(ax, tb, data, s, pos, edges, t_max):
    """One trained network for input number s: occupations as colour, potentials as numbers."""
    eps, t, X, Y, Y_pred = data["eps"], data["t"], data["X"], data["Y"], data["Y_pred"]
    occ = data["occupations"][s]
    potential = eps.copy()
    potential[IN_SITES] += X[s]   # potential felt on the input sites
    labels = [f"{v:.2f}" for v in potential]
    tb.plot_graph(eps, t, edges, pos, IN_SITES, OUT_SITES, ax=ax, max_width=6.0, t_max=t_max,
                  title="", colorbar=False, node_values=occ, cmap=tb.plots.OCC_CMAP, clim=(0.0, 1.0),
                  legend=False, labels=labels, radius=0.3)

    # site index, small, upper left of the site (a diagonal, so free of bonds), or lower right
    # when the in/out label is on the upper left
    radius = 0.3
    centre = pos.mean(axis=0)
    io = set(IN_SITES) | set(OUT_SITES)
    size = ax.texts[0].get_fontsize() * 0.75 if ax.texts else 6
    for k, (x, y) in enumerate(pos):
        d = np.array([-1.0, 1.0])
        away = np.array([x, y]) - centre   # the in/out label points away from the centre
        if k in io and away @ d / (np.linalg.norm(away) * np.sqrt(2) + 1e-12) > 0.5:
            d = -d
        ax.text(x + 0.85 * radius * d[0], y + 0.85 * radius * d[1], str(k), fontsize=size,
                color=tb.plots.MUTED, ha="right" if d[0] < 0 else "left",
                va="bottom" if d[1] > 0 else "top", zorder=3)

    out = OUT_SITES[0]
    ok = (Y_pred[s, 0] > (Y_OFF + Y_ON) / 2) == (Y[s, 0] > (Y_OFF + Y_ON) / 2)
    ax.text(0.5, -0.01, rf"$\langle n_{{{out}}}\rangle$ = {occ[out]:.3f}   (target {Y[s, 0]:g})"
            + ("" if ok else "  WRONG"), transform=ax.transAxes, ha="center", va="top",
            fontsize=10, color=tb.plots.TEXT)


def figure(tb, n_e, seeds, panel=3.4):
    """One row per seed, one column per input."""
    import matplotlib.pyplot as plt

    n_sites, edges, _ = tb.build_graph("grid", rows=ROWS, cols=COLS)
    pos = tb.grid_positions(ROWS, COLS)
    runs = {seed: dict(np.load(run_dir(n_e, seed) / "results.npz")) for seed in seeds}
    t_max = max(np.abs(r["t"]).max() for r in runs.values())   # same line width scale everywhere
    X, Y = runs[seeds[0]]["X"], runs[seeds[0]]["Y"]
    n_in = len(X)

    rows = len(seeds)
    fig, axes = plt.subplots(rows, n_in, squeeze=False,
                             figsize=(n_in * panel + 2.6, rows * 0.92 * panel + 1.4))
    top = 1 - 1.15 / fig.get_figheight()
    fig.subplots_adjust(left=2.0 / fig.get_figwidth(), right=1 - 1.1 / fig.get_figwidth(),
                        top=top, bottom=0.25 / fig.get_figheight(), wspace=0.08, hspace=0.18)
    for r, seed in enumerate(seeds):
        summary = load(n_e, seed)
        for s in range(n_in):
            draw_panel(axes[r, s], tb, runs[seed], s, pos, edges, t_max)
        axes[r, 0].text(-0.06, 0.5, f"seed {seed}\ncost {summary['final_cost']:.1e}\n"
                        f"min gap {summary['min_gap']:.1e}", transform=axes[r, 0].transAxes,
                        ha="right", va="center", fontsize=11, color=tb.plots.TEXT)
    for s in range(n_in):
        axes[0, s].set_title(f"input {input_text(X[s])}  ->  target {Y[s, 0]:g}", fontsize=12,
                             color=tb.plots.TEXT, pad=16)

    scale = plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=tb.plots.OCC_CMAP)
    bar = fig.colorbar(scale, ax=axes, shrink=min(0.6, 3.0 / rows + 0.1), pad=0.02, fraction=0.03)
    bar.set_label(r"occupation $\langle n_i \rangle$", fontsize=11)
    fig.suptitle(rf"XOR, $4\times4$ grid, $N_e = {n_e}$, end of training ({N_EPOCHS} epochs)" + "\n"
                 r"number in a site: potential $\varepsilon_i$ (+ input on the input sites),  "
                 r"grey: site index,  line width $\propto |t_{ij}|$"
                 rf" (thickest = {t_max:.2f}),  solid: $t_{{ij}}<0$,  dashed: $t_{{ij}}>0$",
                 fontsize=12, color=tb.plots.TEXT, y=1 - 0.15 / fig.get_figheight(), va="top")
    return fig


def figure_one(tb, n_e, seed, panel=4.6):
    """One seed: the four inputs in a 2 x 2 layout, larger than in figure()."""
    import matplotlib.pyplot as plt

    _, edges, _ = tb.build_graph("grid", rows=ROWS, cols=COLS)
    pos = tb.grid_positions(ROWS, COLS)
    data = dict(np.load(run_dir(n_e, seed) / "results.npz"))
    summary = load(n_e, seed)
    t_max = np.abs(data["t"]).max()
    X, Y = data["X"], data["Y"]

    fig, axes = plt.subplots(2, 2, figsize=(2 * panel + 1.3, 2 * 0.95 * panel + 1.3))
    fig.subplots_adjust(left=0.02, right=1 - 1.2 / fig.get_figwidth(), top=1 - 1.25 / fig.get_figheight(),
                        bottom=0.3 / fig.get_figheight(), wspace=0.06, hspace=0.22)
    for s, ax in enumerate(axes.flat):
        draw_panel(ax, tb, data, s, pos, edges, t_max)
        ax.set_title(f"input {input_text(X[s])}  ->  target {Y[s, 0]:g}", fontsize=13,
                     color=tb.plots.TEXT, pad=16)

    scale = plt.cm.ScalarMappable(norm=plt.Normalize(0, 1), cmap=tb.plots.OCC_CMAP)
    bar = fig.colorbar(scale, ax=axes, shrink=0.6, pad=0.02, fraction=0.04)
    bar.set_label(r"occupation $\langle n_i \rangle$", fontsize=12)
    fig.suptitle(rf"XOR, $4\times4$ grid, $N_e = {n_e}$, seed {seed}, end of training:  "
                 f"cost {summary['final_cost']:.1e},  min gap {summary['min_gap']:.1e}\n"
                 r"number in a site: potential $\varepsilon_i$ (+ input on the input sites),  grey: site index"
                 "\n" rf"line width $\propto |t_{{ij}}|$ (thickest = {t_max:.2f}),  "
                 r"solid: $t_{ij}<0$,  dashed: $t_{ij}>0$",
                 fontsize=12, color=tb.plots.TEXT, y=1 - 0.12 / fig.get_figheight(), va="top")
    return fig


def plot_all():
    import tight_b_net as tb

    for n_e in N_ELECTRONS:
        seeds = learned_seeds(n_e)
        if not seeds:
            print(f"Ne{n_e}: no learned seed, no figure")
            continue
        if len(seeds) < N_GOOD:
            print(f"Ne{n_e}: only {len(seeds)} learned seeds")
        (FIG_DIR / f"Ne{n_e}").mkdir(parents=True, exist_ok=True)
        tb.save_figure(figure(tb, n_e, seeds), FIG_DIR / f"Ne{n_e}_all_seeds.png", dpi=200)
        for seed in seeds:
            tb.save_figure(figure_one(tb, n_e, seed), FIG_DIR / f"Ne{n_e}" / f"seed{seed}.png", dpi=200)
        print(f"Ne{n_e}: figures for seeds {seeds}")


if __name__ == "__main__":
    if sys.argv[1:] != ["plot"]:
        train_all()
    plot_all()
