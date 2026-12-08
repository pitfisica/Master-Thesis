
import jax.numpy as jnp

# logical bits inputs
BITS = jnp.array([[0, 0], [0, 1], [1, 0], [1, 1]])

TRUTH_TABLES = {
    "AND": jnp.array([0, 0, 0, 1]),
    "OR":  jnp.array([0, 1, 1, 1]),
    "XOR": jnp.array([0, 1, 1, 0]),
}


def logic_gate(name, x_off=0.0, x_on=1.0, y_off=0.1, y_on=0.5):
    """Return X (4, 2) input potentials and Y (4, 1) target occupations for the gate.

    x_off/x_on is the potential to apply to input when bit is 0/1
    y_off/y_on is the target occupation when output bit is 0/1
    """
    X = jnp.where(BITS == 1, x_on, x_off) # substitues in Bits the 1 with on and 0 with off
    Y = jnp.where(TRUTH_TABLES[name] == 1, y_on, y_off)[:, None] # same but for the truth table
    return X, Y
