"""NumPyro population prior with a caller-supplied population log-likelihood."""

import numpyro
import numpyro.distributions as dist


def make_model(log_likelihood, dimension, reduction=None, *, record_full=True):
    """Return a NumPyro model; log_likelihood(z_mu, z_w) defines the experiment.

    Coordinates have independent standard-normal priors. The caller maps them
    to population centers/widths and supplies mechanistic predictions, frozen
    patients, cohort resampling, and any omitted-coordinate covariance.
    """
    def model():
        if reduction is None:
            z_mu = numpyro.sample("z_mu", dist.Normal(0, 1).expand([dimension]).to_event(1))
            z_w = numpyro.sample("z_w", dist.Normal(0, 1).expand([dimension]).to_event(1))
        else:
            c_mu = numpyro.sample("c_mu", dist.Normal(0, 1).expand([reduction["K_mu"]]).to_event(1))
            c_w = numpyro.sample("c_w", dist.Normal(0, 1).expand([reduction["K_w"]]).to_event(1))
            z_mu, z_w = reduction["B_mu"] @ c_mu, reduction["B_w"] @ c_w
            if record_full:
                numpyro.deterministic("z_mu", z_mu)
                numpyro.deterministic("z_w", z_w)
        numpyro.factor("likelihood", log_likelihood(z_mu, z_w))
    return model
