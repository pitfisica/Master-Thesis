import jax.numpy as jnp


def projector(phi): 
    """P = sum_{n <= Ne} phi_n phi_n^T, i.e. P_ij = <c_i^dag c_j>. phi: (N, Ne) occupied orbitals."""
    return phi @ phi.T # We calculate the projetcor to make it easier for the other observables


def occupations(P, sites):
    """<n_k> = P_kk on the given sites."""
    return jnp.diag(P)[sites] # takes the sites elements of the diagonal of P


def coherences(P, edges):
    """<c_i^dag c_j + c_j^dag c_i> = 2 P_ij on each bond (i, j) in edges."""
    return 2 * P[edges[:, 0], edges[:, 1]]
