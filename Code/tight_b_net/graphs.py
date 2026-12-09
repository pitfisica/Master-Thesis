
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


def diamond_widths(n_in, max_width, n_out):
    """Number of sites in each layer of diamond(): from n_in up to max_width, then down to n_out, in steps of 1."""
    if max_width < max(n_in, n_out) or max_width == n_in == n_out:
        raise ValueError(f"max_width = {max_width} must be at least n_in = {n_in} and n_out = {n_out}, "
                         "and larger than at least one of them")
    return list(range(n_in, max_width + 1)) + list(range(max_width - 1, n_out - 1, -1))


def diamond(n_in, max_width, n_out):
    """Diamond-shaped network: layers that grow from n_in sites to max_width, then shrink to n_out.

    Sites are numbered layer by layer: the first n_in are the input layer, the last n_out the output layer.
    Each site is bonded to its two nearest sites in the next layer (one at the edges of a shrinking layer),
    so the network is a square lattice turned by 45 degrees, cut into a diamond.
    """
    widths = diamond_widths(n_in, max_width, n_out)
    edges = []
    start = 0 # index of the first site of the current layer
    for width, next_width in zip(widths, widths[1:]):
        next_start = start + width
        shift = 0 if next_width > width else -1 # growing: j -> j, j+1   shrinking: j -> j-1, j
        for j in range(width):
            for k in (j + shift, j + shift + 1):
                if 0 <= k < next_width: # the edge sites of a shrinking layer have only one neighbour below
                    edges.append((start + j, next_start + k))
        start = next_start
    return start + widths[-1], jnp.array(edges)


def build_graph(name, **params):
    """This is to choose the network by name in the experiment settings.

    name: "chain" (n), "ring" (n), "grid" (rows, cols) or "diamond" (n_in, max_width, n_out),
    with its parameters given by keyword, e.g. build_graph("grid", rows=3, cols=3).
    Returns n_sites, edges and the site positions to draw the network with.
    """
    # imported here because plots.py imports diamond_widths from this file
    from .plots import circle_positions, grid_positions, diamond_positions

    graphs = { # name: (function that builds the network, function that places its sites)
        "chain": (chain, lambda n: grid_positions(1, n)),
        "ring": (ring, circle_positions),
        "grid": (grid, grid_positions),
        "diamond": (diamond, diamond_positions),
    }
    if name not in graphs:
        raise ValueError(f"unknown graph {name!r}, choose one of {list(graphs)}")
    make_edges, make_positions = graphs[name]
    n_sites, edges = make_edges(**params)
    return n_sites, edges, make_positions(**params)
