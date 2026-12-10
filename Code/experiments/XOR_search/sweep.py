"""Parameter search for XOR: which settings let the network learn it.

Every run is the simple_grid experiment with one combination of
    grid size, number of electrons N_e, learning rate eta, input encoding (x_off, x_on)
and is saved in runs/<name>/ with the same files as simple_grid
(summary.json, results.npz, graph.png, training.png, outputs.png, occupations.png).

Run names: XOR_<rows>x<cols>_Ne<N_e>_eta<eta>_x<x_off>to<x_on>, e.g. XOR_4x4_Ne2_eta0.1_x-1to1.

If the gap check of the EP rule stops a run (2 beta max|g_k| >= gap), the run is not lost:
it is trained again up to the last complete epoch before the stop, saved as usual, and
summary.json says "status": "stopped by gap" with the epoch where it stopped.

Usage:
    python sweep.py              the 24 runs on 4x4 (N_e 1-4, eta 0.1 / 0.01, 3 input encodings)
    python sweep.py 3x3 NAME...  the given 4x4 runs again on a 3x3 grid
"""

import os
import sys

# one thread per run, since several runs go in parallel
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")

import json
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from itertools import product
from pathlib import Path

import numpy as np

RUNS_DIR = Path(__file__).parent / "runs"

# ---- fixed settings (same as simple_grid) ----
GATE = "XOR"
Y_OFF, Y_ON = 0.1, 0.5
RULE, BETA, N_EPOCHS = "ep", 1e-3, 50000
SEED = 1
N_SNAPSHOTS, SNAPSHOT_POWER = 5, 2

# ---- what is searched ----
N_ELECTRONS = [1, 2, 3, 4]
ETAS = [0.1, 0.01]
ENCODINGS = [(-1.0, 1.0), (0.0, 1.0), (0.0, 2.0)]   # (x_off, x_on)
# input sites: the two top corners; output site: bottom row, below the middle
GRIDS = {
    "4x4": dict(rows=4, cols=4, in_sites=[0, 3], out_sites=[13]),
    "3x3": dict(rows=3, cols=3, in_sites=[0, 2], out_sites=[7]),
}


def run_name(grid, n_e, eta, x_off, x_on):
    return f"XOR_{grid}_Ne{n_e}_eta{eta:g}_x{x_off:g}to{x_on:g}"


def parse_name(name):
    """Settings from a run name (the inverse of run_name)."""
    m = re.fullmatch(r"XOR_(\dx\d)_Ne(\d+)_eta([\d.e-]+)_x(-?[\d.]+)to(-?[\d.]+)", name)
    if not m:
        raise ValueError(f"not a run name: {name}")
    grid, n_e, eta, x_off, x_on = m.groups()
    return grid, int(n_e), float(eta), float(x_off), float(x_on)


def run(grid, n_e, eta, x_off, x_on):
    import tight_b_net as tb   # imported here so each worker process sets up jax on its own

    name = run_name(grid, n_e, eta, x_off, x_on)
    g = GRIDS[grid]
    n_sites, edges, positions = tb.build_graph("grid", rows=g["rows"], cols=g["cols"])
    in_sites, out_sites = g["in_sites"], g["out_sites"]
    X, Y = tb.logic_gate(GATE, x_off, x_on, Y_OFF, Y_ON)
    eps0, t0 = tb.init_params(n_sites, len(edges), SEED)

    def train(n_epochs):
        return tb.train(eps0, t0, edges, X, Y, in_sites, out_sites, n_e, rule=RULE, beta=BETA,
                        eta=eta, n_epochs=n_epochs, verbose=False,
                        snapshot_epochs=tb.power_spaced_epochs(n_epochs, N_SNAPSHOTS, SNAPSHOT_POWER))

    status, stop_message, n_done = "completed", None, N_EPOCHS
    try:
        eps, t, losses, gaps, history = train(N_EPOCHS)
    except RuntimeError as err:
        # the gap check stopped training in epoch n_done: keep the epochs before it
        stop_message = str(err)
        n_done = int(re.search(r"epoch (\d+)", stop_message).group(1))
        status = "stopped by gap"
        eps, t, losses, gaps, history = train(n_done)

    Y_pred = tb.predict(eps, t, edges, X, in_sites, out_sites, n_e)
    acc = tb.accuracy(Y_pred, Y, threshold=(Y_OFF + Y_ON) / 2)
    # gap of the trained network for every input (also when no epoch was completed)
    final_gaps = [float(tb.ground_state(tb.hamiltonian(eps.at[np.array(in_sites)].add(x), t, edges), n_e)[2])
                  for x in X]

    run_dir = RUNS_DIR / name
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "name": name,
        "date": datetime.now().isoformat(timespec="seconds"),
        "settings": {
            "gate": GATE, "graph": "grid", "graph_params": {"rows": g["rows"], "cols": g["cols"]},
            "n_sites": n_sites, "in_sites": in_sites, "out_sites": out_sites, "n_electrons": n_e,
            "x_off": x_off, "x_on": x_on, "y_off": Y_OFF, "y_on": Y_ON,
            "rule": RULE, "beta": BETA, "eta": eta, "n_epochs": N_EPOCHS, "seed": SEED,
        },
        "status": status,
        "epochs_done": n_done,
        "stop_message": stop_message,
        "final_cost": float(f"{float(losses[-1]):.4g}") if losses else None,
        "min_gap": float(f"{float(min(gaps)):.4g}") if gaps else None,
        "final_gap": float(f"{min(final_gaps):.4g}"),
        "accuracy": float(acc),
        "predictions": [
            {"input": rounded(x), "target": rounded(y), "output": rounded(y_pred)}
            for x, y, y_pred in zip(X, Y, Y_pred)
        ],
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    np.savez(run_dir / "results.npz", eps0=eps0, t0=t0, eps=eps, t=t, edges=edges,
             losses=losses, gaps=gaps, X=X, Y=Y, Y_pred=Y_pred,
             outputs=history["outputs"], snapshot_epochs=history["epochs"],
             snapshot_eps=history["eps"], snapshot_t=history["t"])

    tb.save_figure(tb.plot_before_after(eps0, t0, eps, t, edges, positions, in_sites, out_sites),
                   run_dir / "graph.png")
    if n_done > 0:
        occ = tb.occupation_history(history["eps"], history["t"], edges, X, in_sites, n_e)
        tb.save_figure(tb.plot_training(losses, gaps, beta=BETA), run_dir / "training.png")
        tb.save_figure(tb.plot_outputs(history["outputs"], X, Y), run_dir / "outputs.png")
        tb.save_figure(tb.plot_occupations(history["epochs"], history["t"], occ, edges, positions,
                                           X, Y, in_sites, out_sites), run_dir / "occupations.png")

    cost = f"{losses[-1]:.2e}" if losses else "-"
    return f"{name:32s} {status:15s} epochs {n_done:6d}  cost {cost:9s}  accuracy {acc:.0%}"


def rounded(values, decimals=4):
    return np.round(np.asarray(values, dtype=float), decimals).tolist()


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "3x3":
        configs = [("3x3",) + parse_name(name)[1:] for name in sys.argv[2:]]
    else:
        configs = [("4x4", n_e, eta, x_off, x_on)
                   for n_e, eta, (x_off, x_on) in product(N_ELECTRONS, ETAS, ENCODINGS)]
    workers = min(len(configs), max(1, (os.cpu_count() or 2) - 2))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for line in pool.map(run, *zip(*configs)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
