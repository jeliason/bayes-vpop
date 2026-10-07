import unittest

import jax.numpy as jnp
import numpy as np
from scipy.stats import multivariate_normal

from examples.validate_population import analytic_records, selected_moments


class ValidationReferenceTests(unittest.TestCase):
    def test_joint_reference_matches_multivariate_normal_density(self):
        z = jnp.array([.6, -.4])
        y = np.array([[.1, .4, -.2], [.2, .3, .1]])
        mean, variance = map(float, selected_moments(z, .6))
        covariance = variance*np.ones((3, 3)) + .2**2*np.eye(3)
        expected = multivariate_normal.logpdf(y, np.repeat(mean, 3), covariance).sum()
        np.testing.assert_allclose(analytic_records(jnp.asarray(y), z, .2, .6), expected, atol=1e-5)

    def test_selected_moments_match_numerical_density_integrals(self):
        from scipy.integrate import quad
        from scipy.stats import norm
        mu, sd, width = .4*.6, .3*np.exp(.35*(-.4)), .15
        density = lambda x: norm.pdf(x, mu, sd)*np.exp(-.5*((x-.25)/width)**2)
        mass = quad(density, -np.inf, np.inf)[0]
        mean = quad(lambda x: x*density(x), -np.inf, np.inf)[0]/mass
        variance = quad(lambda x: (x-mean)**2*density(x), -np.inf, np.inf)[0]/mass
        np.testing.assert_allclose(selected_moments(jnp.array([.6, -.4]), width), [mean, variance], atol=1e-7)


if __name__ == '__main__':
    unittest.main()
