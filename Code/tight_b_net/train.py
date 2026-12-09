import jax
import jax.numpy as jnp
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
          rule="ep", beta=1e-3, eta=0.1, n_epochs=100, verbose=True):
    """Train eps and t, starting from the given values, by per-sample gradient descent.

    X: (n_samples, n_in) input potentials, Y: (n_samples, n_out) target occupations.
    rule: "ep" for equilibrium propagation, "exact" for the autodiff gradient.
    With rule="ep", training stops with an error if 2 * beta * max_k |g_k| is not smaller
    than the gap, where g_k = y_k - y_k* (the nudge can shift each level by beta * max_k |g_k|).
    Returns the trained eps, t, the mean cost of each epoch and the smallest
    gap E_{Ne+1} - E_{Ne} seen in each epoch.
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

    losses, gaps = [], []
    progress = tqdm(range(n_epochs), desc="training", disable=not verbose) # progress bar over the epochs
    for epoch in progress:
        epoch_loss = 0.0
        epoch_gap = float("inf")
        for x, y in zip(X, Y): # one update per sample (this is made for logic doors for now)
            cost_value, gap, g = free_phase(eps, t, x, y)
            nudge = beta * float(jnp.max(jnp.abs(g))) # calculate the nudge as the maximum of the g
            if rule == "ep" and 2 * nudge >= gap: # gap check: the nudge beta * g_k must not close the gap
                progress.close() # end the progress bar before the error message
                raise RuntimeError(f"2 * beta * max|g_k| = {2 * nudge:.3e} is not smaller than "
                                   f"the gap = {float(gap):.3e} (epoch {epoch})")
            epoch_gap = min(epoch_gap, float(gap)) # smallest gap in the datas

            epoch_loss += cost_value
            # gradient calculation and parametres update
            grad_eps, grad_t = grad(eps, t, x, y) 
            eps = eps - eta * grad_eps
            t = t - eta * grad_t
        losses.append(float(epoch_loss) / len(X))
        gaps.append(epoch_gap)

        progress.set_postfix(cost=f"{losses[-1]:.3e}", gap=f"{epoch_gap:.3e}") # cost and gap next to the bar

    return eps, t, losses, gaps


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
