"""Toy IPD population inference with fixed draws and hard latent eligibility.

Run: python examples/patient_records.py
This demonstrates wiring, not posterior recovery or integration convergence.
"""

import jax
import jax.numpy as jnp
from numpyro.infer import AIES, MCMC, init_to_uniform

from bayes_vpop import make_model
from bayes_vpop.integration import population_log_likelihood
from bayes_vpop.observations import (validate_measurements, gaussian_patient_log_likelihood)

if __package__:
    from .sampler_checks import check_aies_complementary_update
else:
    from sampler_checks import check_aies_complementary_update


def main():
    check_aies_complementary_update()
    values = jnp.asarray([[.6], [1.], [1.4], [1.8]])
    validate_measurements(values)
    base_draws = jax.random.normal(jax.random.PRNGKey(10), (512, 1))

    def likelihood(z_mu, z_w):
        patients = z_mu + jnp.exp(z_w) * base_draws
        predictions = patients  # Identity simulator for this toy example.
        conditional = gaussian_patient_log_likelihood(values, predictions, scale=.3)
        # Toy selection on latent state, not on a noisy observed measurement.
        eligible = patients[:, 0] > 0
        return population_log_likelihood(conditional, eligible)

    model = make_model(likelihood, dimension=1)
    kernel = AIES(model, moves={AIES.DEMove(): 1.0},
                  init_strategy=init_to_uniform(radius=.5))
    mcmc = MCMC(kernel, num_warmup=100, num_samples=100, num_chains=8,
                chain_method='vectorized', progress_bar=False)
    mcmc.run(jax.random.PRNGKey(20))
    samples = mcmc.get_samples()
    print('Population parameter sample shapes:', {k: v.shape for k, v in samples.items()})
    print('All samples finite:', all(bool(jnp.all(jnp.isfinite(v))) for v in samples.values()))
    print('Within-chain movement:', {
        k: bool(jnp.any(jnp.diff(v, axis=1) != 0))
        for k, v in mcmc.get_samples(group_by_chain=True).items()
    })


if __name__ == '__main__':
    main()
