import numpy as np
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle

from .graphs import diamond_widths

TEXT, MUTED, GRID, BLUE = "#191919", "#666666", "#e5e5e5", "#257de0"
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"] # one colour per input, in this order
OCC_CMAP = LinearSegmentedColormap.from_list( # one-hue blue scale for occupations, light = empty
    "occupation", ["#eef5fe", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"])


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
               eps_lim=None, t_max=None, title=r"Network (line width $\propto |t_{ij}|$)", colorbar=True,
               node_values=None, cmap="RdBu_r", clim=None, value_label=r"on-site potential $\varepsilon_i$",
               legend=True, labels=None, radius=0.2):
    """Sites coloured by the on-site potential eps_i, bonds as thick as |t_ij|.

    To colour the sites by something else (e.g. occupations), pass node_values with its
    cmap, clim = (min, max) and value_label. legend=False hides the solid/dashed note.
    labels: text written inside each site instead of the site number (e.g. potentials).
    radius: site radius as a fraction of the smallest distance between two sites.

    Bonds with t_ij < 0 are solid, t_ij > 0 dashed; a thin light line under each bond shows
    where it is even when |t_ij| is tiny. The site number is written inside each site; input
    and output sites have a dark rim and an "in" / "out" label just outside the network.
    The sites are sized from the distance between neighbours, so they never overlap.
    eps_lim (colour scale -eps_lim..eps_lim) and t_max (|t| drawn with max_width) default
    to this network's own values; pass them to put several networks on the same scale.
    """
    eps, t, edges = np.asarray(eps), np.asarray(t), np.asarray(edges)
    pos = circle_positions(len(eps)) if pos is None else np.asarray(pos, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    if node_values is None: # colour by eps on a scale symmetric around 0
        eps_lim = max(np.abs(eps).max(), 1e-12) if eps_lim is None else eps_lim
        values, clim = eps, (-eps_lim, eps_lim)
    else:
        values = np.asarray(node_values)
        clim = (values.min(), max(values.max(), values.min() + 1e-12)) if clim is None else clim
    cmap = plt.get_cmap(cmap)
    t_max = np.abs(t).max() if t_max is None else t_max
    in_sites, out_sites = [int(k) for k in in_sites], [int(k) for k in out_sites]

    # site radius from the smallest distance between two sites
    dist = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    dist[dist == 0] = np.inf
    spacing = dist.min() if np.isfinite(dist.min()) else 1.0
    radius = radius * spacing

    # bonds: light skeleton line, then a line as thick as |t_ij|
    widths = max_width * np.abs(t) / t_max
    for (i, j), w, tij in zip(edges, widths, t):
        ax.plot(pos[[i, j], 0], pos[[i, j], 1], color=GRID, lw=0.8, zorder=1)
        ax.plot(pos[[i, j], 0], pos[[i, j], 1], color=MUTED, lw=w,
                ls="-" if tij < 0 else (0, (2, 1.5)), solid_capstyle="round", zorder=1.5)

    # sites: circles in data units, so they scale with the network
    is_io = [k in in_sites or k in out_sites for k in range(len(pos))]
    nodes = PatchCollection([Circle(p, radius) for p in pos], cmap=cmap, zorder=2,
                            edgecolors=[TEXT if io else "white" for io in is_io],
                            linewidths=[1.8 if io else 1.0 for io in is_io])
    nodes.set_array(values)
    nodes.set_clim(*clim)
    ax.add_collection(nodes)
    if colorbar:
        plt.colorbar(nodes, ax=ax, label=value_label)

    # axis limits with room for the "in" / "out" labels
    pad = 2.5 * radius
    ax.set_xlim(pos[:, 0].min() - pad, pos[:, 0].max() + pad)
    ax.set_ylim(pos[:, 1].min() - pad, pos[:, 1].max() + pad)
    ax.set_aspect("equal")
    ax.axis("off")

    # font size of the site numbers from the size of a site on the page
    box = ax.get_position()
    x_range, y_range = np.diff(ax.get_xlim())[0], np.diff(ax.get_ylim())[0]
    inch_per_unit = min(box.width * ax.figure.get_figwidth() / x_range,
                        box.height * ax.figure.get_figheight() / y_range)
    radius_pt = radius * inch_per_unit * 72 # 72 points per inch
    texts = [str(k) for k in range(len(pos))] if labels is None else [str(v) for v in labels]
    longest = max(len(s) for s in texts)
    # the text must fit inside the site: a character is about 0.6 font sizes wide
    number_size = min(9.0, 0.8 * radius_pt, 1.7 * radius_pt / (0.6 * max(longest, 2)))

    centre = pos.mean(axis=0)
    for k, (x, y) in enumerate(pos):
        if number_size >= 4: # too small to read otherwise
            r, g, b, _ = cmap((values[k] - clim[0]) / (clim[1] - clim[0])) # colour of this site
            dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.55 # dark site: white number
            ax.text(x, y, texts[k], ha="center", va="center", fontsize=number_size,
                    color="white" if dark else TEXT, zorder=3)
        role = "in" if k in in_sites else "out" if k in out_sites else ""
        if role:
            away = np.array([x, y]) - centre # put the label on the side away from the centre
            norm = np.linalg.norm(away)
            away = away / norm if norm > 1e-9 else np.array([0.0, 1.0])
            lx, ly = np.array([x, y]) + 1.7 * radius * away
            ax.text(lx, ly, role, ha="center", va="center", fontsize=8, color=TEXT,
                    fontweight="bold", zorder=3)

    ax.set_title(title, color=TEXT)
    if legend:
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


def _vector_text(v):
    """This is to write an input or target vector short: (0, 1), or just 0.5 if it has one entry."""
    v = np.atleast_1d(np.asarray(v, dtype=float))
    return f"{v[0]:g}" if len(v) == 1 else "(" + ", ".join(f"{a:g}" for a in v) + ")"


def plot_occupations(epochs, snap_t, occ, edges, pos, X, Y, in_sites=(), out_sites=()):
    """Occupations <n_i> during training: one row per input, one column per snapshot epoch.

    epochs, snap_t: the snapshot epochs and hoppings from train()'s history;
    occ: (n_snapshots, n_samples, n_sites) from occupation_history().
    Sites are coloured by <n_i> on the same scale in every panel, bonds are as thick as
    |t_ij| at that epoch (same width scale everywhere). Under each panel: the output occupation.
    """
    occ, snap_t, pos = np.asarray(occ), np.asarray(snap_t), np.asarray(pos, dtype=float)
    n_snap, n_samples, _ = occ.shape
    out_sites = [int(k) for k in out_sites]

    span = np.ptp(pos, axis=0) + 1.0 # network width and height, with room for the sites
    panel_w = 2.6
    panel_h = panel_w * np.clip(span[1] / span[0], 0.6, 1.6)
    fig, axes = plt.subplots(n_samples, n_snap, squeeze=False,
                             figsize=(n_snap * panel_w + 1.8, n_samples * panel_h + 1.0))
    clim = (0.0, max(occ.max(), 1e-12))
    t_max = np.abs(snap_t).max()

    for s in range(n_samples):
        for c in range(n_snap):
            ax = axes[s, c]
            plot_graph(occ[c, s], snap_t[c], edges, pos, in_sites, out_sites, ax=ax, max_width=5.0,
                       t_max=t_max, title=f"epoch {epochs[c]}" if s == 0 else "", colorbar=False,
                       node_values=occ[c, s], cmap=OCC_CMAP, clim=clim, legend=False)
            ax.text(0.5, -0.02, "output " + ", ".join(f"{v:.3f}" for v in occ[c, s, out_sites]),
                    transform=ax.transAxes, ha="center", va="top", color=TEXT, fontsize=8)
        axes[s, 0].text(-0.08, 0.5, f"input {_vector_text(X[s])}\ntarget {_vector_text(Y[s])}",
                        transform=axes[s, 0].transAxes, ha="right", va="center", color=TEXT, fontsize=9)

    scale = plt.cm.ScalarMappable(norm=plt.Normalize(*clim), cmap=OCC_CMAP)
    fig.colorbar(scale, ax=axes, label=r"occupation $\langle n_i \rangle$", shrink=0.6)
    fig.suptitle("Occupations during training\n"
                 rf"line width $\propto |t_{{ij}}|$ (thickest = {t_max:.2f}),  "
                 r"solid: $t_{ij} < 0$,  dashed: $t_{ij} > 0$", color=TEXT)
    return fig


def plot_outputs(outputs, X, Y):
    """Output occupation per epoch, one line per input, with the target values as dashed lines.

    outputs: (n_epochs, n_samples, n_out) from train()'s history; one panel per output site.
    """
    outputs, Y = np.asarray(outputs), np.asarray(Y)
    n_epochs, n_samples, n_out = outputs.shape
    if n_samples > len(SERIES):
        raise ValueError(f"plot_outputs draws at most {len(SERIES)} inputs, got {n_samples}")
    epochs = np.arange(1, n_epochs + 1)

    fig, axes = plt.subplots(1, n_out, figsize=(7 * n_out, 4.5), squeeze=False)
    for k, ax in enumerate(axes[0]):
        for value in np.unique(Y[:, k]): # target values
            ax.axhline(value, color=MUTED, lw=1, ls="--", zorder=1)
            ax.annotate(f"target {value:g}", (0, value), xycoords=("axes fraction", "data"),
                        xytext=(4, 3), textcoords="offset points", va="bottom", color=MUTED, fontsize=8)
        for s in range(n_samples):
            ax.plot(epochs, outputs[:, s, k], color=SERIES[s], lw=2, zorder=2,
                    label=f"input {_vector_text(X[s])}")

        # names at the end of each line, pushed apart so they do not overlap
        ends = outputs[-1, :, k]
        y_low, y_high = ax.get_ylim()
        min_step = 0.06 * (y_high - y_low)
        order = np.argsort(ends)
        label_y = np.maximum.accumulate(ends[order] - min_step * np.arange(n_samples)) \
            + min_step * np.arange(n_samples) # each label at least min_step above the one below
        label_y += np.mean(ends[order] - label_y) # then centre the labels on the line ends
        for s, y in zip(order, label_y):
            ax.annotate(_vector_text(X[s]), (epochs[-1], y), xytext=(6, 0), textcoords="offset points",
                        va="center", color=TEXT, fontsize=8, annotation_clip=False)

        ax.set_xlim(epochs[0], epochs[-1])
        ax.set_xlabel("epoch")
        ax.set_ylabel("output occupation" + (f" (output {k})" if n_out > 1 else ""))
        ax.grid(color=GRID, lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=MUTED)
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=n_samples, frameon=False, fontsize=8)
    fig.suptitle("Output during training", color=TEXT)
    fig.tight_layout()
    return fig


def save_figure(fig, path, dpi=150):
    """Save the figure to path and close it."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
