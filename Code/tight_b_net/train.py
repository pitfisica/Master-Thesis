import jax
import jax.numpy as jnp
import numpy as np
from tqdm import tqdm

from .model import hamiltonian, ground_state
from .observables import projector, occupations
from .rules import exact_gradient, ep_gradient


def init_params(n_sites, n_edges, seed):
    """Initial parameters: eps_i ~ N(0, 0.1^2), t_ij ~ N(-1, 0.1^2)."""
    k_eps, k_t = jax.random.split(jax.random.PRNGKey(seed)) # one seed two keys
    eps = 0.1 * jax.random.normal(k_eps, (n_sites,)) 
    t = -1 + 0.1 * jax.random.normal(k_t, (n_edges,))
    return eps, t


def train(eps, t, edges, X, Y, in_sites, out_sites, n_electrons,
          rule="ep", beta=1e-3, eta=0.1, n_epochs=100, snapshot_epochs=(), verbose=True,
          train_eps=True, train_t=True):
    """Train eps and t, starting from the given values, by per-sample gradient descent.

    X: (n_samples, n_in) input potentials, Y: (n_samples, n_out) target occupations.
    rule: "ep" for equilibrium propagation, "exact" for the autodiff gradient.
    With rule="ep", training stops with an error if 2 * beta * max_k |g_k| is not smaller
    than the gap, where g_k = y_k - y_k* (the nudge can shift each level by beta * max_k |g_k|).
    snapshot_epochs: epochs at which a copy of eps and t is kept (0 = before training,
    n_epochs = at the end), e.g. from log_spaced_epochs().
    train_eps / train_t: False keeps eps / t fixed at their starting values.
    Returns the trained eps, t, the mean cost of each epoch, the smallest
    gap E_{Ne+1} - E_{Ne} seen in each epoch, and a history dict with
        "epochs"  (n_snapshots,)                 the snapshot epochs
        "eps", "t" (n_snapshots, n_sites / n_edges) the parameters at those epochs
        "outputs" (n_epochs, n_samples, n_out)   output occupations seen during each epoch
    With verbose=True, a tqdm progress bar shows the epochs, the cost and the gap.
    """
    # put everythng in array JAX
    edges = jnp.asarray(edges)
    in_sites, out_sites = jnp.asarray(in_sites), jnp.asarray(out_sites)
    X, Y = jnp.asarray(X), jnp.asarray(Y)

    @jax.jit # jax speed up
    def free_phase(eps, t, x, y):
        """Cost, gap and output errors g_k = y_k - y_k* of the free ground state."""
        _, phi, gap = ground_state(hamiltonian(eps.at[in_sites].add(x), t, edges), n_electrons)
        g = occupations(projector(phi), out_sites) - y
        return 0.5 * jnp.sum(g ** 2), gap, g

    @jax.jit
    def grad(eps, t, x, y):
        if rule == "ep": # either ep or exact
            return ep_gradient(eps, t, edges, x, in_sites, out_sites, y, n_electrons, beta)
        return exact_gradient(eps, t, edges, x, in_sites, out_sites, y, n_electrons)

    losses, gaps, outputs = [], [], []
    snapshot_epochs = sorted(set(int(e) for e in snapshot_epochs))
    snap_eps, snap_t = [], []
    if 0 in snapshot_epochs: # parameters before training
        snap_eps.append(np.asarray(eps))
        snap_t.append(np.asarray(t))

    progress = tqdm(range(n_epochs), desc="training", disable=not verbose) # progress bar over the epochs
    for epoch in progress:
        epoch_loss = 0.0
        epoch_gap = float("inf")
        epoch_outputs = []
        for x, y in zip(X, Y): # one update per sample (this is made for logic doors for now)
            cost_value, gap, g = free_phase(eps, t, x, y)
            epoch_outputs.append(np.asarray(g + y)) # output occupations y_k = g_k + y_k*
            nudge = beta * float(jnp.max(jnp.abs(g))) # calculate the nudge as the maximum of the g
            if rule == "ep" and 2 * nudge >= gap: # gap check: the nudge beta * g_k must not close the gap
                progress.close() # end the progress bar before the error message
                raise RuntimeError(f"2 * beta * max|g_k| = {2 * nudge:.3e} is not smaller than "
                                   f"the gap = {float(gap):.3e} (epoch {epoch})")
            epoch_gap = min(epoch_gap, float(gap)) # smallest gap in the datas

            epoch_loss += cost_value
            # gradient calculation and parametres update
            grad_eps, grad_t = grad(eps, t, x, y) 
            if train_eps:
                eps = eps - eta * grad_eps
            if train_t:
                t = t - eta * grad_t
        losses.append(float(epoch_loss) / len(X))
        gaps.append(epoch_gap)
        outputs.append(epoch_outputs)
        if epoch + 1 in snapshot_epochs: # parameters after epoch + 1 epochs
            snap_eps.append(np.asarray(eps))
            snap_t.append(np.asarray(t))

        progress.set_postfix(cost=f"{losses[-1]:.3e}", gap=f"{epoch_gap:.3e}") # cost and gap next to the bar

    history = {
        "epochs": np.array([e for e in snapshot_epochs if e <= n_epochs], dtype=int),
        "eps": np.array(snap_eps), "t": np.array(snap_t),
        "outputs": np.array(outputs),
    }
    return eps, t, losses, gaps, history


def log_spaced_epochs(n_epochs, n_snapshots):
    """n_snapshots epochs: 0 (before training), then log-spaced from 10 up to n_epochs (end).

    Most of the change happens early in training, so the snapshots are denser there,
    e.g. 10000 epochs and 5 snapshots give 0, 10, 100, 1000, 10000. [] if n_snapshots <= 0.
    Epochs that round to the same value are kept once.
    """
    if n_snapshots <= 0:
        return []
    if n_snapshots == 1:
        return [n_epochs]
    start = min(10, n_epochs)
    later = np.geomspace(start, n_epochs, n_snapshots - 1) if n_snapshots > 2 else [n_epochs]
    return sorted(set([0] + np.round(later).astype(int).tolist()))


def occupation_history(snap_eps, snap_t, edges, X, in_sites, n_electrons):
    """Occupations <n_i> of every site, for every snapshot and every input: (n_snapshots, n_samples, n_sites)."""
    edges, in_sites = jnp.asarray(edges), jnp.asarray(in_sites)

    @jax.jit
    def site_occupations(eps, t, x):
        _, phi, _ = ground_state(hamiltonian(eps.at[in_sites].add(x), t, edges), n_electrons)
        return jnp.diag(projector(phi))

    return np.array([[site_occupations(jnp.asarray(eps), jnp.asarray(t), jnp.asarray(x)) for x in X]
                     for eps, t in zip(snap_eps, snap_t)])


def predict(eps, t, edges, X, in_sites, out_sites, n_electrons):
    """Output occupations (n_samples, n_out) of the network for every input in X."""
    edges = jnp.asarray(edges)
    in_sites, out_sites = jnp.asarray(in_sites), jnp.asarray(out_sites)
    Y_pred = []
    for x in X:
        _, phi, _ = ground_state(hamiltonian(eps.at[in_sites].add(x), t, edges), n_electrons)
        Y_pred.append(occupations(projector(phi), out_sites))
    return jnp.stack(Y_pred) # takes different arrays and puts them in one 


def accuracy(Y_pred, Y, threshold):
    """Fraction of outputs on the same side of the threshold as their target."""
    return float(jnp.mean((jnp.asarray(Y_pred) > threshold) == (jnp.asarray(Y) > threshold))) # same saide of the treshold
