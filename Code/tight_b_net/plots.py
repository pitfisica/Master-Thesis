import numpy as np
import matplotlib.pyplot as plt

from .graphs import diamond_widths

TEXT, MUTED, GRID, BLUE = "#191919", "#666666", "#e5e5e5", "#257de0"


def circle_positions(n):
    """Sites evenly spaced on a circle (default layout)."""
    angle = 2 * np.pi * np.arange(n) / n
    return np.stack([np.cos(angle), np.sin(angle)], axis=1)


def grid_positions(rows, cols):
    """Positions matching graphs.grid: site r * cols + c at (c, -r)."""
    return np.array([(c, -r) for r in range(rows) for c in range(cols)], dtype=float)


def diamond_positions(n_in, max_width, n_out):
    """Positions matching graphs.diamond: one row per layer from top to bottom, each row centred."""
    widths = diamond_widths(n_in, max_width, n_out)
    return np.array([(j - (width - 1) / 2, -layer)
                     for layer, width in enumerate(widths) for j in range(width)], dtype=float)


def plot_graph(eps, t, edges, pos=None, in_sites=(), out_sites=(), ax=None, max_width=8.0,
               eps_lim=None, t_max=None, title=r"Network (line width $\propto |t_{ij}|$)", colorbar=True):
    """Sites coloured by the on-site potential eps_i, bonds as thick as |t_ij|.

    Bonds with t_ij < 0 are solid, t_ij > 0 dashed. Input and output sites are labelled.
    eps_lim (colour scale -eps_lim..eps_lim) and t_max (|t| drawn with max_width) default
    to this network's own values; pass them to put several networks on the same scale.
    """
    eps, t, edges = np.asarray(eps), np.asarray(t), np.asarray(edges)
    pos = circle_positions(len(eps)) if pos is None else np.asarray(pos)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    eps_lim = max(np.abs(eps).max(), 1e-12) if eps_lim is None else eps_lim
    t_max = np.abs(t).max() if t_max is None else t_max

    widths = max_width * np.abs(t) / t_max
    for (i, j), w, tij in zip(edges, widths, t):
        ax.plot(pos[[i, j], 0], pos[[i, j], 1], color=MUTED, lw=w,
                ls="-" if tij < 0 else "--", solid_capstyle="round", zorder=1)

    nodes = ax.scatter(pos[:, 0], pos[:, 1], c=eps, cmap="RdBu_r", vmin=-eps_lim, vmax=eps_lim,
                       s=500, edgecolors="white", linewidths=2, zorder=2)
    if colorbar:
        plt.colorbar(nodes, ax=ax, label=r"on-site potential $\varepsilon_i$")

    for k, (x, y) in enumerate(pos):
        role = " in" if k in list(in_sites) else " out" if k in list(out_sites) else ""
        ax.annotate(f"{k}{role}", (x, y), xytext=(0, 16), textcoords="offset points",
                    ha="center", color=TEXT, fontsize=9,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none"), zorder=3)

    ax.set_aspect("equal")
    ax.margins(0.15)
    ax.axis("off")
    ax.set_title(title, color=TEXT)
    ax.text(0.5, -0.02, r"solid: $t_{ij} < 0$    dashed: $t_{ij} > 0$", transform=ax.transAxes,
            ha="center", va="top", color=MUTED, fontsize=9)
    return ax


def plot_before_after(eps0, t0, eps, t, edges, pos=None, in_sites=(), out_sites=()):
    """Network before and after training, side by side, on the same colour and width scale."""
    eps_lim = max(np.abs(eps0).max(), np.abs(eps).max(), 1e-12)
    t_max = max(np.abs(t0).max(), np.abs(t).max())

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(11, 5))
    for ax, e, tt, title in [(ax0, eps0, t0, "Before training"), (ax1, eps, t, "After training")]:
        plot_graph(e, tt, edges, pos, in_sites, out_sites, ax=ax,
                   eps_lim=eps_lim, t_max=t_max, title=title, colorbar=False)

    scale = plt.cm.ScalarMappable(norm=plt.Normalize(-eps_lim, eps_lim), cmap="RdBu_r")
    fig.colorbar(scale, ax=[ax0, ax1], label=r"on-site potential $\varepsilon_i$", shrink=0.8)
    fig.suptitle(rf"Line width $\propto |t_{{ij}}|$ (thickest = {t_max:.2f})", color=TEXT)
    return fig


def plot_training(losses, gaps, beta=None):
    """Mean cost and smallest gap per epoch, in two panels. beta, if given, is drawn on the gap panel."""
    fig, (ax_loss, ax_gap) = plt.subplots(1, 2, figsize=(10, 4))
    epochs = np.arange(1, len(losses) + 1)

    ax_loss.plot(epochs, losses, color=BLUE, lw=2)
    ax_loss.set_title("Cost", color=TEXT)
    ax_loss.set_ylabel("mean cost per epoch")

    ax_gap.plot(epochs, gaps, color=BLUE, lw=2)
    if beta is not None:
        ax_gap.axhline(beta, color=MUTED, lw=1.5, ls="--")
        ax_gap.annotate(rf"$\beta$ = {beta:g}", (epochs[-1], beta), xytext=(0, 4),
                        textcoords="offset points", ha="right", va="bottom", color=MUTED)
    ax_gap.set_title(r"Gap $E_{N_e+1} - E_{N_e}$", color=TEXT)
    ax_gap.set_ylabel("smallest gap in epoch")

    for ax in (ax_loss, ax_gap):
        ax.set_yscale("log")
        ax.set_xlabel("epoch")
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
    fig.tight_layout()
    return fig


def save_figure(fig, path, dpi=150):
    """Save the figure to path and close it."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
