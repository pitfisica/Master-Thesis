"""Tight-binding networks trained with equilibrium propagation.

Usage:  import tight_b_net as tb
"""

from .data import logic_gate
from .graphs import chain, ring, grid, diamond, build_graph
from .model import hamiltonian, ground_state
from .observables import projector, occupations, coherences
from .plots import (circle_positions, grid_positions, diamond_positions, plot_graph, plot_before_after,
                    plot_training, plot_occupations, plot_outputs, save_figure)
from .rules import cost, exact_gradient, ep_gradient
from .train import init_params, train, predict, accuracy, power_spaced_epochs, occupation_history
