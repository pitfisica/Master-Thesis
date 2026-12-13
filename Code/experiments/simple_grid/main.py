"""Train a tight-binding network to learn a logic gate.

Change the settings below (including which network, GRAPH) and run:  python main.py
Each run is saved in results/<date>-<time>_<gate>_<graph>_<rule>_seed<seed>/ with:
    summary.json  settings, final cost, smallest gap, accuracy and input/target/output per case
    results.npz   initial and trained parameters, cost and gap per epoch, predictions,
                  output per epoch, parameters and occupations at the snapshot epochs
    graph.png     network before and after training
    training.png  cost and gap per epoch
    outputs.png   output occupation per epoch for each input, with the targets
    occupations.png  occupation of every site for each input at N_SNAPSHOTS moments of training
"""

import json
from datetime import datetime
from pathlib import Path

import numpy as np

import tight_b_net as tb

# ---- experiment settings ----
GATE = "XOR"
GRAPH, GRAPH_PARAMS = "grid", {"rows": 4, "cols": 4}   # "chain", "ring", "grid" or "diamond"
IN_SITES, OUT_SITES = [0,3], [13]
# example diamond: 2 inputs, layers 2-3-4-3-2-1, output is the last site (negative = counted from the end)
#GRAPH, GRAPH_PARAMS = "diamond", {"n_in": 2, "max_width": 6, "n_out": 1}
#IN_SITES, OUT_SITES = [0, 1], [16]
N_ELECTRONS = 4
X_OFF, X_ON = -1.0, 1.0     # input potential for bit 0 / 1
Y_OFF, Y_ON = 0.1, 0.5     # target occupation for bit 0 / 1
RULE, BETA, ETA, N_EPOCHS = "ep", 1e-3, 0.1, 50000 
TRAIN_EPS, TRAIN_T = True, True   # False keeps the potentials eps / the hoppings t fixed
SEED = 2
# ----- plotting -----
N_SNAPSHOTS = 5   # moments in training drawn in occupations.png, from epoch 0 to N_EPOCHS; 0 = off
SNAPSHOT_POWER = 2   # spacing of the snapshots: 1 = even, 2 = quadratic (denser early in training)


def main():
    # network and data
    n_sites, edges, positions = tb.build_graph(GRAPH, **GRAPH_PARAMS)
    in_sites = [i % n_sites for i in IN_SITES] # turns negative indices like -1 into the real site index
    out_sites = [i % n_sites for i in OUT_SITES]
    X, Y = tb.logic_gate(GATE, X_OFF, X_ON, Y_OFF, Y_ON)
    eps0, t0 = tb.init_params(n_sites, len(edges), SEED)

    # training
    eps, t, losses, gaps, history = tb.train(
        eps0, t0, edges, X, Y, in_sites, out_sites, N_ELECTRONS, rule=RULE, beta=BETA, eta=ETA,
        n_epochs=N_EPOCHS, snapshot_epochs=tb.power_spaced_epochs(N_EPOCHS, N_SNAPSHOTS, SNAPSHOT_POWER),
        train_eps=TRAIN_EPS, train_t=TRAIN_T)

    # evaluation
    Y_pred = tb.predict(eps, t, edges, X, in_sites, out_sites, N_ELECTRONS)
    accuracy = tb.accuracy(Y_pred, Y, threshold=(Y_OFF + Y_ON) / 2)
    # occupations of every site at each snapshot, for each input: (n_snapshots, n_inputs, n_sites)
    occ = tb.occupation_history(history["eps"], history["t"], edges, X, in_sites, N_ELECTRONS)

    # saving
    run_dir = make_run_dir()
    save_results(run_dir, n_sites, in_sites, out_sites, eps0, t0, eps, t, edges, losses, gaps,
                 X, Y, Y_pred, accuracy, history, occ)
    tb.save_figure(tb.plot_before_after(eps0, t0, eps, t, edges, positions,
                                        in_sites, out_sites), run_dir / "graph.png")
    tb.save_figure(tb.plot_training(losses, gaps, beta=BETA if RULE == "ep" else None),
                   run_dir / "training.png")
    tb.save_figure(tb.plot_outputs(history["outputs"], X, Y), run_dir / "outputs.png")
    if N_SNAPSHOTS > 0:
        tb.save_figure(tb.plot_occupations(history["epochs"], history["t"], occ, edges, positions,
                                           X, Y, in_sites, out_sites), run_dir / "occupations.png")

    print_report(n_sites, X, Y, Y_pred, losses, gaps, accuracy, run_dir)


def make_run_dir():
    """This is to save the run in a new folder results/<date>-<time>_<gate>_<graph>_<rule>_seed<seed>/ next to this file."""
    name = f"{datetime.now():%Y%m%d-%H%M%S}_{GATE}_{GRAPH}_{RULE}_seed{SEED}"
    run_dir = Path(__file__).parent / "results" / name
    run_dir.mkdir(parents=True)
    return run_dir


def save_results(run_dir, n_sites, in_sites, out_sites, eps0, t0, eps, t, edges, losses, gaps,
                 X, Y, Y_pred, accuracy, history, occ):
    summary = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "settings": {
            "gate": GATE, "graph": GRAPH, "graph_params": GRAPH_PARAMS, "n_sites": n_sites,
            "in_sites": in_sites, "out_sites": out_sites, "n_electrons": N_ELECTRONS,
            "x_off": X_OFF, "x_on": X_ON, "y_off": Y_OFF, "y_on": Y_ON,
            "rule": RULE, "beta": BETA, "eta": ETA, "n_epochs": N_EPOCHS, "seed": SEED,
            "train_eps": TRAIN_EPS, "train_t": TRAIN_T,
            "snapshot_epochs": history["epochs"].tolist(),
        },
        "final_cost": float(f"{float(losses[-1]):.4g}"),
        "min_gap": float(f"{float(min(gaps)):.4g}"),
        "accuracy": float(accuracy),
        "predictions": [
            {"input": rounded(x), "target": rounded(y), "output": rounded(y_pred)}
            for x, y, y_pred in zip(X, Y, Y_pred)
        ],
    }
    (run_dir / "summary.json").write_text(format_json(summary) + "\n")

    np.savez(run_dir / "results.npz", eps0=eps0, t0=t0, eps=eps, t=t, edges=edges,
             losses=losses, gaps=gaps, X=X, Y=Y, Y_pred=Y_pred,
             outputs=history["outputs"], snapshot_epochs=history["epochs"],
             snapshot_eps=history["eps"], snapshot_t=history["t"], occupations=occ)


def rounded(values, decimals=4):
    """This is to turn an array into a plain list of rounded numbers for the json file."""
    return np.round(np.asarray(values, dtype=float), decimals).tolist()


def format_json(obj, level=0):
    """This is to write json with short lists and rows on one line instead of one number per line."""
    one_line = json.dumps(obj)
    if not isinstance(obj, (dict, list)) or (level > 0 and len(one_line) <= 80):
        return one_line
    pad = "  " * (level + 1)
    if isinstance(obj, dict):
        items = [f"{pad}{json.dumps(key)}: {format_json(value, level + 1)}" for key, value in obj.items()]
        start, end = "{", "}"
    else:
        items = [pad + format_json(value, level + 1) for value in obj]
        start, end = "[", "]"
    return start + "\n" + ",\n".join(items) + "\n" + "  " * level + end


def print_report(n_sites, X, Y, Y_pred, losses, gaps, accuracy, run_dir):
    print(f"{GATE} on a {GRAPH} {GRAPH_PARAMS} ({n_sites} sites), rule={RULE}, seed={SEED}")
    print(f"final cost {losses[-1]:.3e}   smallest gap {min(gaps):.3e}   accuracy {accuracy:.0%}")
    for x, y, y_pred in zip(X, Y, Y_pred):
        print(f"  input {np.asarray(x)}   target {np.asarray(y)}   output {np.round(y_pred, 3)}")
    print(f"saved in {run_dir}")


if __name__ == "__main__":
    main()
