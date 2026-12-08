import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)


def hamiltonian(eps, t, edges):
    """H_ii = eps_i, H_ij = H_ji = t_ij on each bond (i, j) in edges."""
    H = jnp.diag(eps) # puts epsilon on the diagonal H_ii
    i, j = edges[:, 0], edges[:, 1] # edges is (Bonds,2) tracking different connections
    H = H.at[i, j].set(t)
    H = H.at[j, i].set(t)
    return H


def ground_state(H, n_electrons):
    """Fill the n_electrons lowest orbitals (1 <= n_electrons < N).

    Returns the ground-state energy, the occupied orbitals phi_1..phi_Ne as
    columns of an (N, Ne) matrix, and the gap E_{Ne+1} - E_{Ne}.
    """
    E, phi = jnp.linalg.eigh(H) # diagonalize and returns energies and eigenvectors (eigenvectors are columns of phi)
    energy = jnp.sum(E[:n_electrons]) # total energy
    gap = E[n_electrons] - E[n_electrons - 1] # gap is defined on the last electron 
    return energy, phi[:, :n_electrons], gap
