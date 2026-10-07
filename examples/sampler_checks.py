"""Guard the examples against the ensemble-update bug checked by the paper."""

import jax
import jax.numpy as jnp
import numpy as np
from numpyro.infer.ensemble import EnsembleSampler


def check_aies_complementary_update():
    """Fail before sampling if the second ensemble half uses the wrong partners."""
    class Probe(EnsembleSampler):
        def __init__(self):
            super().__init__(potential_fn=lambda z: jnp.array(0.),
                             randomize_split=False, init_strategy=None)

        def init_inner_state(self, rng_key):
            return jnp.array(0)

        def update_active_chains(self, active, inactive, inner_state):
            return active + jnp.mean(inactive, axis=0), inner_state

    sampler = Probe()
    initial = jnp.array([[1.], [2.], [10.], [20.]])
    state = sampler.init(jax.random.split(jax.random.PRNGKey(0), 4), 0, init_params=initial)
    actual = np.asarray(sampler.sample(state, (), {}).z)
    if not np.allclose(actual, [[16.], [17.], [26.5], [36.5]]):
        raise RuntimeError(
            "Installed NumPyro fails the paper's complementary-ensemble regression. "
            "Use the paper environment pinned to NumPyro commit "
            "2fc2fa2924d319eeb5b9f2ffff35686441547a12 (or a version passing this check). "
            "Set PYTHONPATH to this worktree's src directory when using that environment."
        )
