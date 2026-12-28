#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

r"""Initial conditions from GP posterior sample paths via rootfinding.

Gradient-based optimizers struggle with the rugged landscapes of GP posterior
sample paths (e.g. pathwise Thompson-sampling acquisition functions). TSRoots
[Adebiyi2024]_ provides such optimizers with judicious starting points: the
extrema of posterior sample paths, found by GLOBAL rootfinding on their
Chebyshev interpolants (rather than by local gradient-based search), plus a
diversity-selected set of observed points.

The machinery in this module is a port of the reference implementation at
https://github.com/UQUH/TSRoots, reimplemented with numpy/scipy only: the
Chebyshev interpolation and rootfinding that the reference performs with
``chebpy.chebfun`` is implemented here via Chebyshev series coefficients and
companion-matrix root finding (``numpy.polynomial.chebyshev``), and the
full-factorial design uses an inlined implementation instead of ``pyDOE``.

The decoupled sample-path construction follows the reference: basis weight
vectors are drawn from a standard normal and posterior sample paths are
realized as the Mercer-expansion prior path plus the kernel update
(via Matheron's rule), using the hyperparameters of the fitted BoTorch model
in place of the reference's gpytorch-based hyperparameter fitting. Local
refinement of the selected starting points is left to the standard BoTorch
optimization machinery: pass the output of ``gen_x_tsroots`` as
``batch_initial_conditions`` to ``botorch.optim.optimize.optimize_acqf``.

References

.. [Adebiyi2024]
    T. A. Adebiyi, B. Do, and R. Zhang. Optimizing Posterior Samples for
    Bayesian Optimization via Rootfinding. arXiv:2410.22322, 2024.
"""

from __future__ import annotations

import heapq
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
from botorch.exceptions.errors import UnsupportedError
from botorch.exceptions.warnings import BadInitialCandidatesWarning
from botorch.models.model import Model
from botorch.optim.utils import fix_features
from botorch.sampling.pathwise.utils import get_train_inputs, get_train_targets
from botorch.utils.sampling import draw_sobol_samples
from gpytorch.kernels import RBFKernel, ScaleKernel
from numpy.polynomial.chebyshev import chebder, chebroots, chebval
from scipy.linalg import cho_solve, cholesky
from scipy.spatial.distance import cdist
from torch import Tensor

__all__ = ["gen_x_tsroots"]

# Cap on the number of Mercer eigenfunctions per dimension, mirroring the
# reference implementation's safeguard against near-singular ``b / A`` ratios.
MAX_EIGEN_TERMS = 800


# ---------------------------------------------------------------------------
# Chebyshev interpolation and global rootfinding (numpy/scipy; replaces
# the reference's ``chebpy.chebfun`` machinery).
# ---------------------------------------------------------------------------


def _cheb_lobatto_points(lb: float, ub: float, degree: int) -> np.ndarray:
    r"""Chebyshev-Lobatto grid on ``[lb, ub]``, ordered ``cos(pi * j / degree)``.

    Args:
        lb: Lower bound of the interval.
        ub: Upper bound of the interval.
        degree: Degree of the Chebyshev interpolant; the grid has
            ``degree + 1`` points.

    Returns:
        A ``degree + 1``-dim numpy array of grid points.
    """
    t = np.cos(np.pi * np.arange(degree + 1) / degree)
    return lb + (ub - lb) * (1 + t) / 2


def _cheb_coeffs(values: np.ndarray) -> np.ndarray:
    r"""Chebyshev series coefficients from values at Chebyshev-Lobatto points.

    Computes ``c_k = (2 / n) * sum_j'' f_j cos(pi * j * k / n)`` (with the
    first and last summands halved and ``c_0``, ``c_n`` halved afterwards),
    which inverts the values of ``sum_k c_k T_k`` on the Lobatto grid.

    Args:
        values: A ``degree + 1``-dim array of function values at the
            Chebyshev-Lobatto points of the interval.

    Returns:
        A ``degree + 1``-dim array of Chebyshev series coefficients.
    """
    n = values.shape[0] - 1
    weights = np.ones(n + 1)
    weights[0] = weights[-1] = 0.5
    k = np.arange(n + 1)
    cos_matrix = np.cos(np.pi * np.outer(k, k) / n)
    coeffs = 2.0 / n * cos_matrix @ (weights * values)
    coeffs[0] /= 2.0
    coeffs[-1] /= 2.0
    return coeffs


def _cheb_series_roots(coeffs: np.ndarray) -> np.ndarray:
    r"""Roots of a Chebyshev series in ``[-1, 1]`` via companion eigenvalues.

    Args:
        coeffs: Chebyshev series coefficients (in the ``[-1, 1]`` variable).

    Returns:
        A 1-d numpy array of real roots in ``[-1, 1]`` (empty if the series
        is constant).
    """
    if coeffs.size <= 1:
        return np.array([])
    roots = np.atleast_1d(chebroots(np.asarray(coeffs, dtype=float)))
    roots = roots[np.isreal(roots)].real
    return roots[np.abs(roots) <= 1]


def _cheb_to_interval(x: np.ndarray | float, lb: float, ub: float) -> np.ndarray:
    r"""Map points from ``[-1, 1]`` to ``[lb, ub]``."""
    return lb + (np.asarray(x) + 1) * (ub - lb) / 2


def _cheb_from_interval(x: np.ndarray | float, lb: float, ub: float) -> np.ndarray:
    r"""Map points from ``[lb, ub]`` to ``[-1, 1]``."""
    return 2 * (np.asarray(x) - lb) / (ub - lb) - 1


def _multi_func_roots_cheb(
    marginal_path: Callable[[int, np.ndarray], np.ndarray],
    lb: np.ndarray,
    ub: np.ndarray,
    cheb_degree: int,
) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray], int]:
    r"""Find critical points of per-dimension marginal sample paths globally.

    For each dimension, the marginal sample path is evaluated on a Chebyshev
    grid of ``[lb[i], ub[i]]``, interpolated as a Chebyshev series, and the
    roots of its first derivative are computed globally via the companion
    matrix of the differentiated series. The interval endpoints are appended
    to the critical points (in the last two positions, matching the
    reference implementation's ordering).

    Args:
        marginal_path: Callable mapping ``(i, x)`` to the values of the
            marginal sample path of dimension ``i`` at locations ``x``.
        lb: A ``d``-dim array of lower bounds.
        ub: A ``d``-dim array of upper bounds.
        cheb_degree: Degree of the Chebyshev interpolant per dimension.

    Returns:
        Five-tuple of lists (one entry per dimension) with the critical
        points, the interpolated path values, and the interpolated first and
        second derivatives at the critical points, along with the total
        number of cross-dimension combinations.
    """
    d = len(lb)
    x_critical: list[np.ndarray | None] = [None] * d
    func_x_critical: list[np.ndarray | None] = [None] * d
    dfunc_x_critical: list[np.ndarray | None] = [None] * d
    d2func_x_critical: list[np.ndarray | None] = [None] * d
    num_combi = 1
    for i in range(d):
        grid = _cheb_lobatto_points(lb[i], ub[i], cheb_degree)
        coeffs = _cheb_coeffs(np.asarray(marginal_path(i, grid)))
        df_coeffs = chebder(coeffs, m=1)
        d2f_coeffs = chebder(coeffs, m=2)
        # Global roots of the derivative, plus the interval endpoints.
        roots = _cheb_to_interval(_cheb_series_roots(df_coeffs), lb[i], ub[i])
        x_cri = np.hstack((roots, lb[i], ub[i]))
        t_cri = _cheb_from_interval(x_cri, lb[i], ub[i])
        x_critical[i] = x_cri
        func_x_critical[i] = chebval(t_cri, coeffs)
        dfunc_x_critical[i] = chebval(t_cri, df_coeffs)
        d2func_x_critical[i] = chebval(t_cri, d2f_coeffs)
        num_combi *= x_cri.size
    return (
        x_critical,
        func_x_critical,
        dfunc_x_critical,
        d2func_x_critical,
        num_combi,
    )


# ---------------------------------------------------------------------------
# Mercer expansion of the squared-exponential kernel (port of the reference's
# ``SE_Mercer`` machinery, with hyperparameters supplied by the BoTorch model).
# ---------------------------------------------------------------------------


def _se_eigen_parameters(
    sigma: float, length_scale: float
) -> tuple[float, float, float]:
    r"""Parameters ``a, b, c`` of the SE kernel's Mercer eigen-decomposition.

    Args:
        sigma: Standard deviation of the Gaussian measure on the real line.
        length_scale: Length scale of the dimension.

    Returns:
        Three-tuple ``(a, b, c)``.
    """
    a = (2 * sigma**2) ** -1
    b = (2 * length_scale**2) ** -1
    c = np.sqrt(a**2 + 4 * a * b)
    return a, b, c


def _se_n_terms(
    sigma: float,
    length_scale_vec: np.ndarray,
    residual: float = 1e-16,
    max_terms: int = MAX_EIGEN_TERMS,
) -> np.ndarray:
    r"""Number of Mercer eigenfunctions needed per dimension.

    Args:
        sigma: Standard deviation of the Gaussian measure on the real line.
        length_scale_vec: A ``d``-dim array of length scales.
        residual: Residual sum of the truncated eigenvalues.
        max_terms: Cap on the number of eigenfunctions per dimension.

    Returns:
        A ``d``-dim integer array of the number of eigenfunctions per
        dimension (at least one per dimension).
    """
    n_terms = np.zeros(len(length_scale_vec), dtype=int)
    for i, length_scale in enumerate(length_scale_vec):
        a, b, c = _se_eigen_parameters(sigma, length_scale)
        A = 0.5 * a + b + 0.5 * c
        n_terms[i] = int(np.ceil(np.log(residual) / np.log(b / A)))
    # The reference assumes ``n_terms >= 1``; enforce this for numerical
    # robustness when ``b / A`` is close to one.
    return np.clip(np.maximum(n_terms, 1), a_min=1, a_max=max_terms)


def _se_lambda_n(n: int, sigma: float, length_scale: float) -> np.ndarray:
    r"""First ``n`` Mercer eigenvalues of the SE kernel.

    Args:
        n: Number of eigenvalues.
        sigma: Standard deviation of the Gaussian measure on the real line.
        length_scale: Length scale of the dimension.

    Returns:
        An ``n``-dim array of eigenvalues.
    """
    a, b, c = _se_eigen_parameters(sigma, length_scale)
    A = 0.5 * a + b + 0.5 * c
    i_eigen = np.arange(n)
    return np.sqrt(a / A) * (b / A) ** i_eigen


def _se_phi(n: int, x: np.ndarray, sigma: float, length_scale: float) -> np.ndarray:
    r"""First ``n`` Mercer eigenfunctions of the SE kernel at ``x``.

    Args:
        n: Number of eigenfunctions.
        x: An ``N``-dim array of locations.
        sigma: Standard deviation of the Gaussian measure on the real line.
        length_scale: Length scale of the dimension.

    Returns:
        An ``N x n`` array of eigenfunction values.
    """
    x = np.asarray(x, dtype=float)
    a, b, c = _se_eigen_parameters(sigma, length_scale)
    phi = np.zeros((x.shape[0], n))
    phi[:, 0] = (c / a) ** 0.25 * np.exp(-0.5 * (c - a) * x**2)
    if n > 1:
        phi[:, 1] = np.sqrt(2 * c) * x * phi[:, 0]
    for i in range(2, n):
        phi[:, i] = (
            np.sqrt(2 * c) * x * phi[:, i - 1] / np.sqrt(i)
            - np.sqrt((i - 1) / i) * phi[:, i - 2]
        )
    return phi


def _se_diff_phi(
    n: int, x: np.ndarray, sigma: float, length_scale: float, phi: np.ndarray
) -> np.ndarray:
    r"""Derivatives of the first ``n`` Mercer eigenfunctions at ``x``.

    Args:
        n: Number of eigenfunctions.
        x: An ``N``-dim array of locations.
        sigma: Standard deviation of the Gaussian measure on the real line.
        length_scale: Length scale of the dimension.
        phi: An ``N x n`` array of (precomputed) eigenfunction values.

    Returns:
        An ``N x n`` array of eigenfunction derivatives.
    """
    x = np.asarray(x, dtype=float)
    a, b, c = _se_eigen_parameters(sigma, length_scale)
    phi_diff = np.zeros((x.shape[0], n))
    phi_diff[:, 0] = -(c - a) * x * phi[:, 0]
    if n > 1:
        phi_diff[:, 1] = np.sqrt(2 * c) * (phi[:, 0] + x * phi_diff[:, 0])
    for i in range(2, n):
        phi_diff[:, i] = (
            np.sqrt(2 * c / i) * (phi[:, i - 1] + x * phi_diff[:, i - 1])
            - np.sqrt((i - 1) / i) * phi_diff[:, i - 2]
        )
    return phi_diff


def _mercer_marginal_path(
    n: int,
    x: np.ndarray,
    w: np.ndarray,
    sigma: float,
    length_scale: float,
    sigmaf: float,
) -> np.ndarray:
    r"""Marginal prior sample path of one dimension from the Mercer expansion.

    Evaluates ``sigmaf * phi(x) diag(sqrt(lambda)) w`` for the first ``n``
    eigenpairs of the SE kernel, matching the reference's ``uni_GP_path``.

    Args:
        n: Number of Mercer eigenfunctions.
        x: An ``N``-dim array of locations.
        w: An ``n``-dim array of basis weights.
        sigma: Standard deviation of the Gaussian measure on the real line.
        length_scale: Length scale of the dimension.
        sigmaf: Marginal standard deviation of the GP.

    Returns:
        An ``N``-dim array of marginal path values.
    """
    phi = _se_phi(n, np.asarray(x, dtype=float), sigma, length_scale)
    lambda_values = _se_lambda_n(n, sigma, length_scale)
    return sigmaf * ((phi @ np.diag(lambda_values**0.5)) @ w)


def _se_kernel(
    X1: np.ndarray,
    X2: np.ndarray,
    lengthscales: np.ndarray,
    sigmaf: float,
    sigman: float | None = None,
) -> np.ndarray:
    r"""ARD squared-exponential kernel matrix (with optional diagonal nugget).

    Args:
        X1: An ``n1 x d`` array of inputs.
        X2: An ``n2 x d`` array of inputs.
        lengthscales: A ``d``-dim array of length scales.
        sigmaf: Marginal standard deviation of the GP.
        sigman: Observation-noise standard deviation. If provided, a nugget
            of ``sigman**2 + sigmaf**2 * 1e-12`` is added to the diagonal.

    Returns:
        An ``n1 x n2`` kernel matrix.
    """
    X1 = np.asarray(X1, dtype=float).reshape(-1, len(lengthscales))
    X2 = np.asarray(X2, dtype=float).reshape(-1, len(lengthscales))
    sqdist = cdist(X1 / lengthscales, X2 / lengthscales, metric="sqeuclidean")
    K = sigmaf**2 * np.exp(-0.5 * sqdist)
    if sigman is not None:
        K += (sigman**2 + sigmaf**2 * 1e-12) * np.eye(X1.shape[0])
    return K


def _se_cross_covariance_derivative(
    X1: np.ndarray, X2: np.ndarray, lengthscales: np.ndarray, sigmaf: float
) -> np.ndarray:
    r"""Derivative of the SE cross-covariance with respect to ``X2``.

    Args:
        X1: An ``n1 x d`` array of training inputs.
        X2: An ``n2 x d`` array of evaluation inputs.
        lengthscales: A ``d``-dim array of length scales.
        sigmaf: Marginal standard deviation of the GP.

    Returns:
        An ``n1 x (n2 * d)`` array whose ``(i, j * d + k)`` entry is the
        derivative of ``k(X1[i], X2[j])`` w.r.t. the ``k``-th coordinate.
    """
    K_cross = _se_kernel(X1, X2, lengthscales, sigmaf)
    diff = (X1[:, np.newaxis, :] - X2[np.newaxis, :, :]) / (lengthscales**2)
    return (diff * K_cross[..., np.newaxis]).reshape(X1.shape[0], -1)


class _DecoupledGPPath:
    r"""Decoupled construction of posterior sample paths.

    Realizes a posterior sample path as a Mercer-expansion prior path plus a
    kernel update ``k(x, X) C_nn^{-1} (y - f(X) - eps)``, matching the
    reference's ``Decoupled_GP`` (this is Matheron's rule with a spectral
    prior-path representation).

    Args:
        X_data: An ``n x d`` array of training inputs.
        y_data: An ``n``-dim array of training targets (already sign-flipped
            if the underlying problem is a maximization).
        sigma: Standard deviation of the Gaussian measure on the real line.
        lengthscales: A ``d``-dim array of length scales.
        sigmaf: Marginal standard deviation of the GP.
        sigman: Observation-noise standard deviation.
        n_eigen_vec: A ``d``-dim integer array of Mercer eigenfunction counts.
        W: A list of ``d`` weight vectors (one per dimension).
        noise_eps: An ``n``-dim array of white-noise perturbations used in
            the kernel update.
    """

    def __init__(
        self,
        X_data: np.ndarray,
        y_data: np.ndarray,
        sigma: float,
        lengthscales: np.ndarray,
        sigmaf: float,
        sigman: float,
        n_eigen_vec: np.ndarray,
        W: list[np.ndarray],
        noise_eps: np.ndarray,
    ) -> None:
        self.X_data = np.asarray(X_data, dtype=float).reshape(-1, len(lengthscales))
        self.y_data = np.asarray(y_data, dtype=float).reshape(-1)
        self.sigma = sigma
        self.lengthscales = np.asarray(lengthscales, dtype=float)
        self.sigmaf = sigmaf
        self.sigman = sigman
        self.n_eigen_vec = np.asarray(n_eigen_vec, dtype=int)
        self.W = W
        # Prior path values at the training inputs.
        self.F_prior_data = self._multi_gp_path(self.X_data, diff=False)
        # Regularized covariance and its inverse via a Cholesky factorization.
        self.Cnn = _se_kernel(
            self.X_data, self.X_data, self.lengthscales, self.sigmaf, self.sigman
        )
        L = cholesky(self.Cnn, lower=True)
        self.Cnn_inv = cho_solve((L, True), np.eye(self.Cnn.shape[0]))
        # Weights of the kernel update (v_vec in the reference).
        self.v_vec = (
            self.Cnn_inv
            @ (
                self.y_data.reshape(-1, 1)
                - self.F_prior_data.reshape(-1, 1)
                - noise_eps.reshape(-1, 1)
            )
        ).flatten()

    def _multi_gp_path(
        self, X: np.ndarray, diff: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        r"""Separable Mercer prior path (and optionally its derivative)."""
        X = np.asarray(X, dtype=float).reshape(-1, len(self.lengthscales))
        d = len(self.lengthscales)
        separable_f = np.zeros_like(X)
        phi_values = []
        lambda_values = []
        for i in range(d):
            phi_values.append(
                _se_phi(self.n_eigen_vec[i], X[:, i], self.sigma, self.lengthscales[i])
            )
            lambda_values.append(
                _se_lambda_n(self.n_eigen_vec[i], self.sigma, self.lengthscales[i])
            )
            separable_f[:, i] = (
                phi_values[i] @ np.diag(lambda_values[i] ** 0.5)
            ) @ self.W[i]
        f = self.sigmaf * np.prod(separable_f, axis=1)
        if not diff:
            return f
        df = np.zeros_like(X)
        for i in range(d):
            diff_phi = _se_diff_phi(
                self.n_eigen_vec[i],
                X[:, i],
                self.sigma,
                self.lengthscales[i],
                phi_values[i],
            )
            df[:, i] = np.multiply(
                self.sigmaf
                * ((diff_phi @ np.diag(lambda_values[i] ** 0.5)) @ self.W[i]),
                np.prod(np.delete(separable_f, i, 1), axis=1),
            )
        return f, df

    def posterior_path(
        self, X: np.ndarray, diff: bool = False
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        r"""Evaluate the realized posterior sample path at ``X``.

        Args:
            X: An ``N x d`` array of evaluation locations.
            diff: If True, also return the derivative of the path.

        Returns:
            An ``N``-dim array of path values (and an ``N x d`` array of
            derivatives if ``diff`` is True).
        """
        X = np.asarray(X, dtype=float).reshape(-1, len(self.lengthscales))
        d = len(self.lengthscales)
        if diff:
            f1, df1 = self._multi_gp_path(X, diff=True)
        else:
            f1 = self._multi_gp_path(X, diff=False)
        # Cross-covariance between the evaluation points and the training data.
        k_star = _se_kernel(self.X_data, X, self.lengthscales, self.sigmaf)
        f = f1 + k_star.T @ self.v_vec
        if not diff:
            return f
        dk_star = _se_cross_covariance_derivative(
            self.X_data, X, self.lengthscales, self.sigmaf
        )
        df2 = (dk_star.T @ self.v_vec).reshape(X.shape[0], d)
        return f, df1 + df2

    def posterior_mean_at_train_points(self) -> np.ndarray:
        r"""Zero-mean posterior mean values at the training inputs.

        Computes ``k(X, X)^T C_nn^{-1} y`` (no nugget in the cross term),
        matching the reference's exploitation-set ranking.
        """
        K_s = _se_kernel(self.X_data, self.X_data, self.lengthscales, self.sigmaf)
        return K_s.T @ self.Cnn_inv @ self.y_data


# ---------------------------------------------------------------------------
# Candidate selection (exact ports of the reference's ``sort_mixed_mono_final``,
# ``root_combinations``, and max-k-sum based ordering rules).
# ---------------------------------------------------------------------------


def _sort_mixed_mono(
    x_critical: list[np.ndarray],
    func_x_critical: list[np.ndarray],
    dfunc_x_critical: list[np.ndarray],
    d2func_x_critical: list[np.ndarray],
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    list[np.ndarray],
    float,
    float,
    float,
    float,
]:
    r"""Split per-dimension critical points into mono and mixed candidates.

    A critical point is a mono candidate if ``f * h > 0`` and a mixed
    candidate if ``f * h < 0``, where ``h`` is the second derivative at
    interior points and the (sign-adjusted) first derivative at the bounds.

    Args:
        x_critical: Per-dimension arrays of critical points.
        func_x_critical: Per-dimension path values at the critical points.
        dfunc_x_critical: Per-dimension first derivatives at the critical
            points.
        d2func_x_critical: Per-dimension second derivatives at the critical
            points.

    Returns:
        Eight-tuple with per-dimension mono and mixed candidate points and
        values, followed by the scalar metrics ``N_zero``, ``N_one``,
        ``S_zero``, and ``S_one``.
    """
    d = len(x_critical)
    x_critical_mono: list[np.ndarray] = [None] * d  # type: ignore[list-item]
    x_critical_mixed: list[np.ndarray] = [None] * d  # type: ignore[list-item]
    func_x_critical_mono: list[np.ndarray] = [None] * d  # type: ignore[list-item]
    func_x_critical_mixed: list[np.ndarray] = [None] * d  # type: ignore[list-item]
    n_zero = np.zeros(d, dtype=int)
    n_one = np.zeros(d, dtype=int)
    s_zero = np.zeros(d, dtype=int)
    s_one = np.zeros(d, dtype=int)
    for i in range(d):
        h = np.array(d2func_x_critical[i], dtype=float)
        h[-2] = dfunc_x_critical[i][-2]  # lower bound
        h[-1] = -dfunc_x_critical[i][-1]  # upper bound
        fh = func_x_critical[i] * h
        monoidx = np.where(fh > 0)[0]
        mixedidx = np.where(fh < 0)[0]
        x_critical_mono[i] = x_critical[i][monoidx]
        func_x_critical_mono[i] = func_x_critical[i][monoidx]
        x_critical_mixed[i] = x_critical[i][mixedidx]
        func_x_critical_mixed[i] = func_x_critical[i][mixedidx]
        J_i = (fh > 0).astype(int)
        neg_J_i = (fh < 0).astype(int)
        P_i = (func_x_critical[i] > 0).astype(int)
        neg_P_i = (func_x_critical[i] < 0).astype(int)
        n_zero[i] = np.sum(J_i)
        n_one[i] = np.sum(neg_J_i)
        n_plus_zero = np.sum(P_i & J_i)
        n_minus_zero = np.sum(neg_P_i & J_i)
        n_plus_one = np.sum(P_i & neg_J_i)
        n_minus_one = np.sum(neg_P_i & neg_J_i)
        s_zero[i] = n_plus_zero - n_minus_zero
        s_one[i] = n_plus_one - n_minus_one
    N_zero = float(np.prod(n_zero, dtype=np.int64))
    N_one = float(np.prod(n_one, dtype=np.float64))
    S_zero = float(np.prod(s_zero, dtype=np.float64))
    S_one = float(np.prod(s_one, dtype=np.float64))
    return (
        x_critical_mono,
        x_critical_mixed,
        func_x_critical_mono,
        func_x_critical_mixed,
        N_zero,
        N_one,
        S_zero,
        S_one,
    )


def _fullfact(levels: list[int]) -> np.ndarray:
    r"""Full-factorial design matrix with the given per-factor level counts.

    Args:
        levels: A list of per-factor level counts.

    Returns:
        A ``prod(levels) x len(levels)`` integer design matrix.
    """
    n = len(levels)
    nb_lines = np.prod(levels, dtype=np.int64)
    H = np.zeros((nb_lines, n), dtype=np.int64)
    level_repeat = 1
    range_repeat = int(np.prod(levels))
    for i in range(n):
        range_repeat //= levels[i]
        lvl = [j for j in range(levels[i]) for _ in range(level_repeat)]
        H[:, i] = lvl * range_repeat
        level_repeat *= levels[i]
    return H


def _root_combinations(
    multi_roots: list[np.ndarray], func_multi_roots: list[np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    r"""Cross-dimension combinations of critical points and their value products.

    Args:
        multi_roots: Per-dimension arrays of critical points.
        func_multi_roots: Per-dimension path values at the critical points.

    Returns:
        Two-tuple with the ``num_combi x d`` array of cross-dimension root
        combinations and the per-combination product of path values.
    """
    d = len(multi_roots)
    num_roots = [len(multi_roots[i]) for i in range(d)]
    if not np.all(np.array(num_roots) > 0):
        return np.array([]), np.array([])
    idx = _fullfact(num_roots)
    roots_combi = np.zeros((idx.shape[0], d), dtype=float)
    func_roots_combi = np.zeros_like(roots_combi, dtype=float)
    for i in range(d):
        roots_combi[:, i] = multi_roots[i][idx[:, i]]
        func_roots_combi[:, i] = func_multi_roots[i][idx[:, i]]
    return roots_combi, np.prod(func_roots_combi, axis=1)


class _Combination:
    r"""A cross-dimension combination of column indices and summed values."""

    __slots__ = ("indices", "values", "summation")

    def __init__(
        self, indices: list[int], values: list[float], summation: float
    ) -> None:
        self.indices = indices
        self.values = values
        self.summation = summation

    def __lt__(self, other: "_Combination") -> bool:
        return self.summation < other.summation


def _find_max_k_sum(matrix: list[np.ndarray], k: int) -> list[_Combination]:
    r"""Select the ``k`` cross-row combinations with the largest value sums.

    Heap-based implementation of the reference's ``find_max_k_sum_without_dp``,
    which avoids the curse of dimensionality of full enumeration in higher
    dimensions.

    Args:
        matrix: A list of per-row (per-dimension) value arrays.
        k: Number of combinations to retain.

    Returns:
        A list of at most ``k`` combinations, sorted by descending sum.
    """
    combinations: list[_Combination] = []
    for col, num in enumerate(matrix[0]):
        heapq.heappush(combinations, _Combination([int(col)], [num], num))
        if len(combinations) > k:
            heapq.heappop(combinations)
    for row in range(1, len(matrix)):
        next_combinations: list[_Combination] = []
        for comb in combinations:
            for col, num in enumerate(matrix[row]):
                new_comb = _Combination(
                    comb.indices + [int(col)],
                    comb.values + [num],
                    comb.summation + num,
                )
                heapq.heappush(next_combinations, new_comb)
                if len(next_combinations) > k:
                    heapq.heappop(next_combinations)
        combinations = next_combinations
    return sorted(combinations, reverse=True)


def _ordering_summax(
    multi_x_cri: list[np.ndarray],
    multi_f_cri: list[np.ndarray],
    multi_f: list[np.ndarray],
    k: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Select a subset of cross-dimension root combinations via max-k-sum.

    Computes the log-relative magnitudes of the per-dimension candidate
    values, selects the top ``k`` combinations by summed relative magnitude
    (max-k-sum), and reports the sign of each selected combination's value
    product.

    Args:
        multi_x_cri: Per-dimension arrays of candidate critical points.
        multi_f_cri: Per-dimension path values at those candidates.
        multi_f: Per-dimension path values at all critical points (used for
            normalization).
        k: Number of combinations to select.

    Returns:
        Three-tuple with the ``k x d`` array of selected candidate points,
        the ``k``-dim array of per-combination value products, and the
        indices of the selected rows with positive value products.
    """
    d = len(multi_x_cri)
    rela_multi_f = []
    with np.errstate(divide="ignore"):
        for i in range(d):
            rela_multi_f.append(
                np.log(np.abs(multi_f_cri[i]) / np.max(np.abs(multi_f[i])))
            )
    ORD_max = _find_max_k_sum(rela_multi_f, k)
    x_matrix_max = np.zeros((k, d))
    f_matrix = np.zeros((k, d))
    for j in range(min(k, len(ORD_max))):
        x_matrix_max[j, :] = np.array(
            [multi_x_cri[i][ORD_max[j].indices[i]] for i in range(d)]
        )
        f_matrix[j, :] = np.array(
            [multi_f_cri[i][ORD_max[j].indices[i]] for i in range(d)]
        )
    combi_f = np.prod(f_matrix, axis=1)
    posiidx = np.where(combi_f > 0)[0]
    return x_matrix_max, combi_f, posiidx


# ---------------------------------------------------------------------------
# Public entry point.
# ---------------------------------------------------------------------------


def _extract_gp_components(
    model: Model, d: int
) -> tuple[np.ndarray, float, float, np.ndarray, np.ndarray]:
    r"""Extract the SE-kernel hyperparameters and training data from a model.

    Args:
        model: A fitted single-output BoTorch GP model with a
            ``ScaleKernel``-wrapped ``RBFKernel``.
        d: The problem dimensionality.

    Raises:
        UnsupportedError: If the model lacks a Gaussian likelihood or does
            not use a squared-exponential kernel.

    Returns:
        Five-tuple with the ``d``-dim array of length scales, the marginal
        standard deviation, the observation-noise standard deviation, the
        ``n x d`` array of training inputs, and the ``n``-dim array of
        training targets.
    """
    likelihood = getattr(model, "likelihood", None)
    if likelihood is None:
        raise UnsupportedError(
            "gen_x_tsroots requires a model with a Gaussian likelihood."
        )
    covar_module = getattr(model, "covar_module", None)
    if not isinstance(covar_module, ScaleKernel) or not isinstance(
        covar_module.base_kernel, RBFKernel
    ):
        raise UnsupportedError(
            "gen_x_tsroots requires a `ScaleKernel`-wrapped `RBFKernel` "
            "(squared-exponential) covar_module, since the decoupled sample "
            "paths are constructed from the SE kernel's Mercer expansion."
        )
    lengthscales = covar_module.base_kernel.lengthscale.detach().cpu().numpy()
    lengthscales = lengthscales.reshape(-1).astype(np.float64)
    if lengthscales.size == 1:
        lengthscales = np.full(d, float(lengthscales[0]))
    elif lengthscales.size != d:
        raise UnsupportedError(
            f"Number of length scales ({lengthscales.size}) does not match "
            f"the dimensionality of `bounds` ({d})."
        )
    sigmaf = float(covar_module.outputscale.detach().cpu().item()) ** 0.5
    sigman = float(likelihood.noise.detach().cpu().item()) ** 0.5
    (X,) = get_train_inputs(model, transformed=True)
    Y = get_train_targets(model, transformed=True)
    X_data = X.detach().cpu().numpy().astype(np.float64).reshape(-1, d)
    y_data = Y.detach().cpu().numpy().astype(np.float64).reshape(-1)
    return lengthscales, sigmaf, sigman, X_data, y_data


def gen_x_tsroots(
    model: Model,
    bounds: Tensor,
    q: int = 1,
    num_restarts: int = 10,
    fixed_features: dict[int, float] | None = None,
    options: dict[str, Any] | None = None,
) -> Tensor:
    r"""Generate initial conditions from the extrema of GP posterior sample paths.

    This implements the TSRoots initializer [Adebiyi2024]_: posterior sample
    paths are realized via the decoupled (Mercer prior path + kernel update)
    construction using the fitted model's hyperparameters, their per-dimension
    marginals are interpolated as Chebyshev series, and the roots of the
    derivatives are computed globally (no gradient-based local search). Local
    minima of the (sign-flipped) paths are enumerated and cross-dimension
    combinations are ranked, yielding an exploration set; a diversity/
    exploitation set of observed points with large posterior mean values is
    added on top. The returned points are meant to be used as
    ``batch_initial_conditions`` for ``optimize_acqf`` (or any other BoTorch
    gradient-based acquisition optimizer), which performs the local refinement.

    Args:
        model: A fitted single-output BoTorch GP model with a
            ``ScaleKernel``-wrapped ``RBFKernel`` (the decoupled sample paths
            rely on the SE kernel's Mercer expansion).
        bounds: A ``2 x d`` tensor of lower and upper bounds for each column
            of ``X``.
        q: The number of candidates per starting point set. The selected
            starting points are ranked and chunked into ``q``-batches; TSRoots
            is a ``q=1`` method and ``q > 1`` simply groups the ranked
            starting points.
        num_restarts: The number of starting points (sets) to return.
        fixed_features: A map ``{feature_index: value}`` for features that
            should be fixed to a particular value in the returned points.
        options: Options for the initializer:

            - ``"seed"``: Random seed for the basis weights and the white
              noise used in the decoupled path construction (determinism).
            - ``"sigma"``: Standard deviation of the Gaussian measure on the
              real line in the Mercer expansion (default: ``1.0``).
            - ``"residual"``: Eigenvalue residual used to determine the
              number of Mercer terms (default: ``1e-16``).
            - ``"max_eigen_terms"``: Cap on Mercer terms per dimension
              (default: ``800``).
            - ``"cheb_degree"``: Degree of the Chebyshev interpolant of the
              marginal sample paths (default: ``256``).
            - ``"alpha"``: Over-sampling factor for the max-k-sum subset
              selection (default: ``3``).
            - ``"n_o"``: Number of exploitation-oriented optimization
              candidates (default: ``5000``).
            - ``"n_e"``: Size of the exploration set (default: ``50``).
            - ``"n_x"``: Size of the exploitation set (default: ``25``).
            - ``"W"``: Optional list of per-dimension basis weight vectors.
              If omitted, weights are drawn from a standard normal using
              ``seed``. Provided for exact reproducibility / parity checks.
            - ``"eps"``: Optional white-noise vector used in the kernel
              update. If omitted, drawn from ``N(0, sigman^2)`` using
              ``seed``.

    Returns:
        A ``num_restarts x q x d`` tensor of initial conditions.

    Example:
        >>> model = SingleTaskGP(train_X, train_Y)
        >>> fit_gpytorch_mll(mll)
        >>> bounds = torch.tensor([[0.], [1.]])
        >>> X_init = gen_x_tsroots(model, bounds, q=1, num_restarts=10)
        >>> candidate, acq_value = optimize_acqf(
        ...     PosteriorMean(model), bounds, q=1,
        ...     batch_initial_conditions=X_init, num_restarts=10,
        ... )
    """
    options = options or {}
    if bounds.isinf().any():
        raise NotImplementedError(
            "Currently only finite values in `bounds` are supported "
            "for generating initial conditions for optimization."
        )
    if q < 1:
        raise ValueError(f"q must be at least 1. Value: {q}")
    d = bounds.shape[-1]
    seed = options.get("seed")
    sigma = float(options.get("sigma", 1.0))
    residual = float(options.get("residual", 1e-16))
    max_terms = int(options.get("max_eigen_terms", MAX_EIGEN_TERMS))
    cheb_degree = int(options.get("cheb_degree", 256))
    alpha = float(options.get("alpha", 3))
    n_o = int(options.get("n_o", 5000))
    n_e = int(options.get("n_e", 50))
    n_x = int(options.get("n_x", 25))

    lengthscales, sigmaf, sigman, X_data, y_data = _extract_gp_components(model, d)
    rng = np.random.default_rng(seed)
    n_eigen_vec = _se_n_terms(
        sigma, lengthscales, residual=residual, max_terms=max_terms
    )
    W = options.get("W")
    if W is None:
        W = [rng.normal(0, 1, int(n)) for n in n_eigen_vec]
    noise_eps = options.get("eps")
    if noise_eps is None:
        noise_eps = rng.normal(0, sigman, X_data.shape[0])

    # BoTorch maximizes acquisition functions while the TSRoots machinery
    # enumerates minima of the sample paths, so the decoupled paths are built
    # from the negated observations (this leaves the root sets unchanged and
    # negates the path values).
    path = _DecoupledGPPath(
        X_data=X_data,
        y_data=-y_data,
        sigma=sigma,
        lengthscales=lengthscales,
        sigmaf=sigmaf,
        sigman=sigman,
        n_eigen_vec=n_eigen_vec,
        W=W,
        noise_eps=np.asarray(noise_eps, dtype=float),
    )

    lb = bounds[0].detach().cpu().numpy().astype(np.float64)
    ub = bounds[1].detach().cpu().numpy().astype(np.float64)

    def marginal_path(i: int, x: np.ndarray) -> np.ndarray:
        return _mercer_marginal_path(
            int(n_eigen_vec[i]), x, W[i], sigma, float(lengthscales[i]), sigmaf
        )

    multi_roots, multi_f, multi_df, multi_d2f, _ = _multi_func_roots_cheb(
        marginal_path=marginal_path, lb=lb, ub=ub, cheb_degree=cheb_degree
    )
    x_mono, x_mixed, f_mono, f_mixed, N_zero, N_one, S_zero, S_one = _sort_mixed_mono(
        x_critical=multi_roots,
        func_x_critical=multi_f,
        dfunc_x_critical=multi_df,
        d2func_x_critical=multi_d2f,
    )

    num_local_min = int(round(0.5 * (N_one - S_one + N_zero + S_zero), 0))
    num_neg_local_min = int(round(0.5 * (N_one - S_one), 0))

    if n_o <= num_neg_local_min or num_neg_local_min < 0:
        # Select a subset of all possible mixed combinations via max-k-sum.
        combiroots_mixed, _, negaidx = _ordering_summax(
            multi_x_cri=x_mixed,
            multi_f_cri=f_mixed,
            multi_f=multi_f,
            k=int(round(alpha * n_o)),
        )
        x_min = combiroots_mixed[negaidx, :]  # candidates with negative products
        if len(x_min) >= n_o:
            x_min = x_min[:n_o]
    else:
        # Enumerate all mixed combinations and sort the negative local minima.
        combiroots_mixed, combif_mixed = _root_combinations(x_mixed, f_mixed)
        nega_fmixedidx = np.where(combif_mixed < 0)[0]
        nega_fmixedidx_sorted = nega_fmixedidx[np.argsort(combif_mixed[nega_fmixedidx])]
        xmin_mixed = (
            combiroots_mixed[nega_fmixedidx_sorted, :]
            if len(nega_fmixedidx_sorted) > 0
            else np.empty((0, d))
        )
        if n_o <= num_local_min:
            # Select a subset of the mono combinations via max-k-sum.
            k_mono = int(round(alpha * (n_o - num_neg_local_min)))
            combiroots_mono, _, posiidx = _ordering_summax(
                multi_x_cri=x_mono, multi_f_cri=f_mono, multi_f=multi_f, k=k_mono
            )
            x_min_mono = (
                combiroots_mono[posiidx, :] if len(posiidx) > 0 else np.empty((0, d))
            )
            limit = int(round(n_o - num_neg_local_min))
            if len(x_min_mono) >= limit:
                x_min_mono = x_min_mono[:limit]
        else:
            # Enumerate all mono combinations and sort the positive local minima.
            combiroots_mono, combif_mono = _root_combinations(x_mono, f_mono)
            posi_fmonoidx = np.where(combif_mono > 0)[0]
            posi_fmonoidx_sorted = posi_fmonoidx[np.argsort(combif_mono[posi_fmonoidx])]
            xmin_mono = (
                combiroots_mono[posi_fmonoidx_sorted, :]
                if len(posi_fmonoidx_sorted) > 0
                else np.empty((0, d))
            )
        x_min = [x for x in (xmin_mono, xmin_mixed) if len(x) > 0]
        x_min = np.vstack(x_min) if x_min else np.empty((0, d))

    # Exploration set: rank the candidate extrema by their realized posterior
    # sample-path values and keep the best ``n_e``.
    if len(x_min) != 0:
        n_epr = min(len(x_min), n_e)
        fp_c = path.posterior_path(np.asarray(x_min, dtype=float))
        idc = np.argsort(fp_c)[:n_epr]
        x_start_1 = np.asarray(x_min, dtype=float)[idc]
    else:
        x_start_1 = np.empty((0, d))

    # Exploitation set: observed points with the largest posterior mean
    # values (the paths are built from negated observations).
    n_epl = min(X_data.shape[0], n_x)
    mu = path.posterior_mean_at_train_points()
    idx = np.argsort(mu)[:n_epl]
    x_start_2 = X_data[idx]

    x_start = np.vstack((x_start_1, x_start_2)) if x_start_1.size > 0 else x_start_2

    device = bounds.device
    if x_start.shape[0] == 0:
        warnings.warn(
            "TSRoots did not produce any starting points - initial conditions "
            "are being selected by qMC sampling.",
            BadInitialCandidatesWarning,
            stacklevel=2,
        )
        return draw_sobol_samples(bounds=bounds, n=num_restarts, q=q, seed=seed).to(
            device=device
        )

    X_init = torch.as_tensor(x_start, dtype=bounds.dtype, device=device)
    total = num_restarts * q
    n_avail = X_init.shape[0]
    if n_avail < total:
        # Cycle through the ranked starting points if there are fewer
        # candidates than requested starting positions.
        X_init = X_init[torch.arange(total, device=device) % n_avail]
    else:
        X_init = X_init[:total]
    X_init = X_init.reshape(num_restarts, q, d)
    if fixed_features:
        X_init = fix_features(
            X_init, fixed_features=fixed_features, replace_current_value=True
        )
    return X_init
