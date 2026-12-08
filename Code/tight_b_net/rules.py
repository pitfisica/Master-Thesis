import jax
import jax.numpy as jnp

from .model import hamiltonian, ground_state
from .observables import projector, occupations, coherences


def cost(eps, t, edges, x, in_sites, out_sites, y_target, n_electrons):
    """C = 1/2 sum_k (y_k - y_k*)^2 with y_k = <n_k> on the output sites."""
    H = hamiltonian(eps.at[in_sites].add(x), t, edges) # hamiltonian with inputs x added to the input potentials
    _, phi, _ = ground_state(H, n_electrons) 
    y = occupations(projector(phi), out_sites) # calculate the predictions 
    return 0.5 * jnp.sum((y - y_target) ** 2)


def exact_gradient(eps, t, edges, x, in_sites, out_sites, y_target, n_electrons):
    """dC/deps and dC/dt by automatic differentiation."""
    return jax.grad(cost, argnums=(0, 1))(eps, t, edges, x, in_sites, out_sites, y_target, n_electrons)
    # Gives derivatives with respect to Arg 0,1 = eps, t and gives a tuple (nan if degenere)

def ep_gradient(eps, t, edges, x, in_sites, out_sites, y_target, n_electrons, beta):
    """dC/deps and dC/dt from equilibrium propagation (free and nudged phase)."""
    all_sites = jnp.arange(eps.shape[0]) # [0, 1, ..., N-1]
    eps_in = eps.at[in_sites].add(x) # We apply the input

    # free phase
    _, phi0, _ = ground_state(hamiltonian(eps_in, t, edges), n_electrons)
    P0 = projector(phi0)
    g = occupations(P0, out_sites) - y_target # Calculate g that is dC/dyk

    # nudged phase:extra potential beta * g_k on the output sites
    _, phib, _ = ground_state(hamiltonian(eps_in.at[out_sites].add(beta * g), t, edges), n_electrons)
    Pb = projector(phib)

    # grad calculation
    grad_eps = (occupations(Pb, all_sites) - occupations(P0, all_sites)) / beta
    grad_t = (coherences(Pb, edges) - coherences(P0, edges)) / beta
    return grad_eps, grad_t
