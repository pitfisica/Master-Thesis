
import jax.numpy as jnp

"""Each returns (n_sites, edges), with edges an (B, 2) array of bonds (i, j), each listed once."""

def chain(n):
    """Open chain: 0 - 1 - ... - (n-1)."""
    edges = [(i, i + 1) for i in range(n - 1)] # creates couple for each i (site)
    return n, jnp.array(edges)


def ring(n):
    """Closed chain: like chain(n) plus the bond (n-1) - 0."""
    edges = [(i, (i + 1) % n) for i in range(n)] # closes the circle
    return n, jnp.array(edges)


def grid(rows, cols):
    """Square lattice with open boundaries; site (r, c) has index r * cols + c."""
    edges = []
    for r in range(rows):
        for c in range(cols):
            i = r * cols + c
            if c + 1 < cols: # edge of the grid
                edges.append((i, i + 1))     # right neighbour
            if r + 1 < rows: # edge of the grid
                edges.append((i, i + cols))  # neighbour below
    return rows * cols, jnp.array(edges)
