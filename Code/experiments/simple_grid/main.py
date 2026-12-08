"""Train a tight-binding grid to learn a logic gate.

Change the settings below and run:  python main.py
Each run is saved in results/<date>-<time>_<gate>_<rule>_seed<seed>/ with:
    summary.json  settings, final cost, smallest gap and accuracy
    results.npz   initial and trained parameters, cost and gap per epoch, predictions
    graph.png     network before and after training
    training.png  cost and gap per epoch
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

import tight_b_net as tb

# ---- experiment settings ----
GATE = "XOR"
ROWS, COLS = 5, 5
IN_SITES, OUT_SITES = [1, 4], [22]
N_ELECTRONS = 1
X_OFF, X_ON = 0.0, 1.0     # input potential for bit 0 / 1
Y_OFF, Y_ON = 0.1, 0.5     # target occupation for bit 0 / 1
RULE, BETA, ETA, N_EPOCHS = "ep", 1e-3, 0.1, 10000 
SEED = 1


def main():
    # network and data
    n_sites, edges = tb.grid(ROWS, COLS)
    X, Y = tb.logic_gate(GATE, X_OFF, X_ON, Y_OFF, Y_ON)
    eps0, t0 = tb.init_params(n_sites, len(edges), SEED)

    # training
    eps, t, losses, gaps = tb.train(eps0, t0, edges, X, Y, IN_SITES, OUT_SITES, N_ELECTRONS,
                                    rule=RULE, beta=BETA, eta=ETA, n_epochs=N_EPOCHS)

    # evaluation
    Y_pred = tb.predict(eps, t, edges, X, IN_SITES, OUT_SITES, N_ELECTRONS)
    accuracy = tb.accuracy(Y_pred, Y, threshold=(Y_OFF + Y_ON) / 2)

    # saving
    run_dir = make_run_dir()
    save_results(run_dir, eps0, t0, eps, t, edges, losses, gaps, X, Y, Y_pred, accuracy)
    tb.save_figure(tb.plot_before_after(eps0, t0, eps, t, edges, tb.grid_positions(ROWS, COLS),
                                        IN_SITES, OUT_SITES), run_dir / "graph.png")
    tb.save_figure(tb.plot_training(losses, gaps, beta=BETA if RULE == "ep" else None),
                   run_dir / "training.png")

    print_report(X, Y, Y_pred, losses, gaps, accuracy, run_dir)


def make_run_dir():
    """This is to save the run in a new folder results/<date>-<time>_<gate>_<rule>_seed<seed>/ next to this file."""
    name = f"{datetime.now():%Y%m%d-%H%M%S}_{GATE}_{RULE}_seed{SEED}"
    run_dir = Path(__file__).parent / "results" / name
    run_dir.mkdir(parents=True)
    return run_dir


def save_results(run_dir, eps0, t0, eps, t, edges, losses, gaps, X, Y, Y_pred, accuracy):
    summary = {
        "settings": {
            "gate": GATE, "rows": ROWS, "cols": COLS,
            "in_sites": IN_SITES, "out_sites": OUT_SITES, "n_electrons": N_ELECTRONS,
            "x_off": X_OFF, "x_on": X_ON, "y_off": Y_OFF, "y_on": Y_ON,
            "rule": RULE, "beta": BETA, "eta": ETA, "n_epochs": N_EPOCHS, "seed": SEED,
        },
        "final_cost": losses[-1],
        "min_gap": min(gaps),
        "accuracy": accuracy,
        "date": datetime.now().isoformat(timespec="seconds"),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    np.savez(run_dir / "results.npz", eps0=eps0, t0=t0, eps=eps, t=t, edges=edges,
             losses=losses, gaps=gaps, X=X, Y=Y, Y_pred=Y_pred)


def print_report(X, Y, Y_pred, losses, gaps, accuracy, run_dir):
    print(f"{GATE} on a {ROWS}x{COLS} grid, rule={RULE}, seed={SEED}")
    print(f"final cost {losses[-1]:.3e}   smallest gap {min(gaps):.3e}   accuracy {accuracy:.0%}")
    for x, y, y_pred in zip(X, Y, Y_pred):
        print(f"  input {np.asarray(x)}   target {np.asarray(y)}   output {np.round(y_pred, 3)}")
    print(f"saved in {run_dir}")


if __name__ == "__main__":
    main()
