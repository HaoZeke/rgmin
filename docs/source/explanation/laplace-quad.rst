=============================================================
Adaptive Laplace, PSIS, and Bridge Quadrature in d Dimensions
=============================================================

.. contents::

Many statistical mechanics, Bayesian hyperparameter marginalization, and
rate-theory calculations require the normalizing constant

.. math::

   Z = \int_{\Omega} \exp\bigl(\ell(x)\bigr)\,dx,
   \qquad \Omega = \prod_{i=1}^{d} [a_i, b_i] \subset \mathbb{R}^d,

where :math:`\ell(x)` is smooth around a local maximum :math:`x_{\mathrm{MAP}}`
but may exhibit boundary truncation, heavy skewness, curved ridges (banana
geometries), or non-Gaussian tails.

1 Factorization around the Laplace baseline
-------------------------------------------

At the mode :math:`x_{\mathrm{MAP}}` with Cholesky-stabilized observed
information :math:`H_{\mathrm{MAP}} = -\nabla^2 \ell(x_{\mathrm{MAP}}) = L_H L_H^\top`,
the local Gaussian integral is

.. math::

   \ln Z_{\mathrm{Lap}} = \frac{d}{2}\ln(2\pi) - \frac{1}{2}\ln\det H_{\mathrm{MAP}} + \ell(x_{\mathrm{MAP}}).

``rgmin::laplace_quad`` expresses the full integral as the dimensionless
non-Gaussian correction :math:`C_{\mathrm{dyn}} = Z / Z_{\mathrm{Lap}}`, so
that all quadrature, importance sampling, and MCMC bridge iterations operate
in numerically well-conditioned log-ratio coordinates.

2 The three self-diagnosing tiers
---------------------------------

.. figure:: ../_static/laplace-quad-tiers.png
   :alt: Comparison of Laplace baseline, Split-Laplace / INLA CCD, PSIS-Laplace, and Slice MCMC + Meng-Wong Bridge across 1D, 2D, and 3D benchmark densities.
   :width: 100%

   Error in :math:`\ln Z` relative to analytic ground truth across four
   canonical benchmark densities (1D skewed Gamma, 1D boundary-truncated
   half-Gaussian, 2D curved Rosenbrock banana, and 3D correlated Gaussian)
   alongside the Vehtari et al. (2024) PSIS tail diagnostic :math:`\hat{k}`.

Tier 1: Split-Laplace (1D) and Rue INLA CCD (:math:`d \ge 2`)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* For :math:`d = 1`, the domain is partitioned into a linear Gauss–Legendre
  core on :math:`[x_{\mathrm{MAP}} - c\sigma, x_{\mathrm{MAP}} + c\sigma]`
  with :math:`c = \sqrt{-2\ln\mathrm{tol}}` (respecting optional interior seams
  ``breakpoints_1d`` such as barrier tops) and arctan-mapped outer tails
  :math:`x = x_{\mathrm{MAP}} + \sigma \tan u`. Adaptive Gauss–Legendre order
  doubling from ``gl_initial_order`` up to ``gl_max_order`` certifies the
  deterministic refinement gap :math:`|\ln C_{2m} - \ln C_m|`.
* For :math:`d \ge 2`, eigen-standardized coordinates
  :math:`x = x_{\mathrm{MAP}} + U \Lambda^{-1/2} z` define a moment-matched
  Rue et al. (2009, §6.5) Central Composite Design (CCD) rule combining
  :math:`1 + 2d` axial points with :math:`2^d` factorial corners (for
  :math:`d \le 5`) and comparing the full CCD estimate against the axial rule.

Tier 2: Multivariate Student-:math:`t` PSIS-Laplace
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Drawing :math:`K` independent samples from the heavy-tailed proposal
:math:`q(x) = t_\nu(x_{\mathrm{MAP}}, s^2 H_{\mathrm{MAP}}^{-1})` gives raw
log importance weights :math:`\ln w_k = \ell(x_k) - \ln q(x_k)`. Fitting the
upper tail exceedances via the Zhang & Stephens (2009) empirical-Bayes
Generalized Pareto estimator yields the Vehtari et al. (2024) diagnostic
:math:`\hat{k}` and smoothed log weights with Kish effective sample size.
Whenever :math:`\hat{k} > 0.7`, importance weighting has infinite or unstable
variance and the gate escalates automatically to Tier 3.

Tier 3: Neal Doubling Slice MCMC + Meng–Wong Optimal Bridge Sampling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

An affine-invariant random-direction Neal (2003, Algorithm 4) doubling slice
sampler explores the exact target inside :math:`\Omega` with zero step-size
tuning and exact ray-box clipping. Its empirical mean and covariance center a
fresh Student-:math:`t_\nu` bridge proposal (Gronau et al. 2020), and the
Meng & Wong (1996) fixed-point iteration recovers :math:`\ln Z_{\mathrm{Bridge}}`
together with the Frühwirth–Schnatter (2004) autocorrelation-adjusted relative
RMSE and per-coordinate posterior moments (mean, standard deviation, skewness,
and excess kurtosis).

3 References
------------

* Meng, X.-L. & Wong, W. H. (1996). Simulating ratios of normalizing constants
  via a simple identity: a theoretical exploration. *Statistica Sinica*, 6, 831–860.
* Neal, R. M. (2003). Slice sampling. *Annals of Statistics*, 31(3), 705–767.
* Frühwirth-Schnatter, S. (2004). Estimating marginal likelihoods for mixture
  and Markov switching models using bridge sampling techniques. *Econometrics Journal*, 7(1), 143–167.
* Rue, H., Martino, S., & Chopin, N. (2009). Approximate Bayesian inference for
  latent Gaussian models by using integrated nested Laplace approximations.
  *JRSS Series B*, 71(2), 319–392.
* Zhang, J. & Stephens, M. A. (2009). A new and efficient estimation method for
  the generalized Pareto distribution. *Technometrics*, 51(3), 316–325.
* Gronau, Q. F., Singmann, H., & Wagenmakers, E.-J. (2020). bridgesampling: An
  R package for estimating normalizing constants. *J. Stat. Softw.*, 92(10).
* Vehtari, A., Simpson, D., Gelman, A., Yao, Y., & Gabry, J. (2024). Pareto
  smoothed importance sampling. *JMLR*, 25(72), 1–58.
