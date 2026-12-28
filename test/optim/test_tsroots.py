#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from itertools import product
import numpy as np
import pytest
import torch
from botorch.acquisition.analytic import PosteriorMean
from botorch.exceptions.errors import UnsupportedError
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from botorch.optim.initializers import gen_batch_initial_conditions
from botorch.optim.optimize import optimize_acqf
from botorch.optim.tsroots import (
    _cheb_coeffs,
    _cheb_lobatto_points,
    _find_max_k_sum,
    _multi_func_roots_cheb,
    gen_x_tsroots,
)
from botorch.utils.testing import BotorchTestCase, get_max_violation_of_bounds
from gpytorch.kernels import RBFKernel, ScaleKernel
from gpytorch.mlls import ExactMarginalLogLikelihood

# Test function with known stationary points: f = sin(3x) + x^3 / 2 - x on
# [-2, 2], with f'(x) = 3 cos(3x) + 3 x^2 / 2 - 1.
LB, UB = -2.0, 2.0


def _test_func(x: np.ndarray) -> np.ndarray:
    return np.sin(3 * x) + 0.5 * x**3 - x


def _test_func_derivative(x: np.ndarray) -> np.ndarray:
    return 3 * np.cos(3 * x) + 1.5 * x**2 - 1


def _reference_stationary_points() -> np.ndarray:
    """Brute-force the stationary points of ``_test_func`` with brentq."""
    from scipy.optimize import brentq

    x_grid = np.linspace(LB, UB, 20001)
    fprime = _test_func_derivative(x_grid)
    roots = []
    for i in range(len(x_grid) - 1):
        if fprime[i] == 0.0:
            roots.append(x_grid[i])
        elif fprime[i] * fprime[i + 1] < 0:
            roots.append(brentq(_test_func_derivative, x_grid[i], x_grid[i + 1]))
    return np.array(sorted(set(roots)))


def _tsroots_stationary_points(degree: int = 128) -> np.ndarray:
    """Stationary points found by the ported Chebyshev rootfinding."""
    x_critical, _, _, _, _ = _multi_func_roots_cheb(
        marginal_path=lambda i, x: _test_func(x),
        lb=np.array([LB]),
        ub=np.array([UB]),
        cheb_degree=degree,
    )
    # The interval endpoints are appended after the derivative roots.
    return np.sort(x_critical[0][:-2])


class TestChebyshevRootfinding(BotorchTestCase):
    def test_rootfinding_vs_analytic(self) -> None:
        """Known stationary points of an analytic function are recovered."""
        expected = _reference_stationary_points()
        observed = _tsroots_stationary_points()
        self.assertEqual(expected.shape, observed.shape)
        self.assertLessEqual(float(np.max(np.abs(expected - observed))), 1e-6)

    def test_rootfinding_matches_chebpy(self) -> None:
        """Parity with the reference implementation's chebpy machinery."""
        chebpy = pytest.importorskip("chebpy")
        f_cheb = chebpy.chebfun(_test_func, [LB, UB])
        expected = np.sort(f_cheb.diff().roots())
        observed = np.sort(_tsroots_stationary_points())
        self.assertLessEqual(float(np.max(np.abs(expected - observed))), 1e-6)
        # Interpolated function values agree with the chebpy interpolant.
        x_test = np.linspace(LB, UB, 17)
        coeffs = _cheb_coeffs(_test_func(_cheb_lobatto_points(LB, UB, 128)))
        from numpy.polynomial.chebyshev import chebval

        t_test = 2 * (x_test - LB) / (UB - LB) - 1
        self.assertLessEqual(
            float(np.max(np.abs(chebval(t_test, coeffs) - f_cheb(x_test)))), 1e-8
        )

    def test_find_max_k_sum(self) -> None:
        """The max-k-sum selection matches a brute-force enumeration."""
        matrix = [
            np.log(np.array([3.0, 1.0, 2.0, 0.5])),
            np.log(np.array([0.5, 4.0, 1.0, 2.0])),
            np.log(np.array([2.0, 0.25, 8.0, 1.0])),
        ]
        for k in (1, 3, 7):
            observed = [comb.summation for comb in _find_max_k_sum(matrix, k)]
            brute_force = sorted(
                (sum(vals) for vals in product(*[row.tolist() for row in matrix])),
                reverse=True,
            )[:k]
            self.assertLessEqual(
                float(np.max(np.abs(np.sort(observed)[::-1] - np.array(brute_force)))),
                1e-10,
            )


class TestGenXTsroots(BotorchTestCase):
    bounds_1d = torch.tensor([[0.0], [1.0]], dtype=torch.double)
    bounds_2d = torch.tensor([[0.0, 0.0], [1.0, 1.0]], dtype=torch.double)

    def _fit_model(self, d: int = 1, seed: int = 0) -> SingleTaskGP:
        torch.manual_seed(seed)
        if d == 1:
            train_X = torch.linspace(0, 1, 12, dtype=torch.double).reshape(-1, 1)
            train_Y = torch.sin(3 * torch.pi * train_X)
        else:
            train_X = torch.rand(16, 2, dtype=torch.double, generator=None)
            train_X = (
                torch.quasirandom.SobolEngine(dimension=2, scramble=True, seed=seed)
                .draw(16)
                .double()
            )
            train_Y = torch.sin(3 * torch.pi * train_X.sum(dim=-1, keepdim=True))
        model = SingleTaskGP(
            train_X,
            train_Y,
            covar_module=ScaleKernel(RBFKernel(ard_num_dims=d, dtype=torch.double)),
        )
        mll = ExactMarginalLogLikelihood(model.likelihood, model)
        fit_gpytorch_mll(mll)
        return model

    def _options(self, **kwargs) -> dict:
        options = {
            "seed": 0,
            "n_o": 100,
            "n_e": 10,
            "n_x": 5,
            "cheb_degree": 64,
        }
        options.update(kwargs)
        return options

    def test_gen_x_tsroots_shapes_and_bounds(self) -> None:
        """Output shapes follow BoTorch conventions and respect bounds."""
        for d, bounds in ((1, self.bounds_1d), (2, self.bounds_2d)):
            model = self._fit_model(d=d)
            for q in (1, 3):
                X_init = gen_x_tsroots(
                    model=model,
                    bounds=bounds,
                    q=q,
                    num_restarts=5,
                    options=self._options(),
                )
                self.assertEqual(X_init.shape, torch.Size([5, q, d]))
                self.assertEqual(X_init.dtype, bounds.dtype)
                self.assertEqual(X_init.device, bounds.device)
                self.assertLessEqual(get_max_violation_of_bounds(X_init, bounds), 0.0)

    def test_gen_x_tsroots_deterministic(self) -> None:
        """A fixed seed produces identical starting points."""
        model = self._fit_model(d=1)
        kwargs = dict(
            model=model,
            bounds=self.bounds_1d,
            q=1,
            num_restarts=5,
            options=self._options(),
        )
        X_init_1 = gen_x_tsroots(**kwargs)
        X_init_2 = gen_x_tsroots(**kwargs)
        self.assertTrue(torch.equal(X_init_1, X_init_2))

    def test_gen_x_tsroots_fixed_weights_deterministic(self) -> None:
        """Explicit basis weights and noise yield deterministic output."""
        model = self._fit_model(d=1)
        options = self._options(
            max_eigen_terms=32, W=[np.linspace(-1, 1, 32)], eps=np.zeros(12)
        )
        X_init = gen_x_tsroots(
            model=model, bounds=self.bounds_1d, q=1, num_restarts=4, options=options
        )
        X_init_2 = gen_x_tsroots(
            model=model, bounds=self.bounds_1d, q=1, num_restarts=4, options=options
        )
        self.assertTrue(torch.equal(X_init, X_init_2))

    def test_gen_x_tsroots_subset_selection(self) -> None:
        """The max-k-sum subset selection branch returns valid starting points."""
        model = self._fit_model(d=2)
        X_init = gen_x_tsroots(
            model=model,
            bounds=self.bounds_2d,
            q=1,
            num_restarts=5,
            options=self._options(n_o=2),
        )
        self.assertEqual(X_init.shape, torch.Size([5, 1, 2]))
        self.assertLessEqual(
            get_max_violation_of_bounds(X_init, self.bounds_2d), 0.0
        )

    def test_gen_x_tsroots_fixed_features(self) -> None:
        model = self._fit_model(d=2)
        X_init = gen_x_tsroots(
            model=model,
            bounds=self.bounds_2d,
            q=2,
            num_restarts=4,
            fixed_features={0: 0.5},
            options=self._options(),
        )
        self.assertEqual(X_init.shape, torch.Size([4, 2, 2]))
        self.assertTrue(torch.all(X_init[..., 0] == 0.5))

    def test_gen_x_tsroots_requires_se_kernel(self) -> None:
        """Non-SE kernels are rejected with a helpful error."""
        train_X = torch.linspace(0, 1, 12, dtype=torch.double).reshape(-1, 1)
        train_Y = torch.sin(3 * torch.pi * train_X)
        model = SingleTaskGP(train_X, train_Y)  # default Matern kernel
        with self.assertRaisesRegex(UnsupportedError, "RBFKernel"):
            gen_x_tsroots(
                model=model,
                bounds=self.bounds_1d,
                q=1,
                num_restarts=5,
                options=self._options(),
            )

    def test_gen_x_tsroots_inf_bounds(self) -> None:
        model = self._fit_model(d=1)
        bounds = torch.tensor([[-np.inf], [1.0]], dtype=torch.double)
        with self.assertRaises(NotImplementedError):
            gen_x_tsroots(
                model=model, bounds=bounds, q=1, num_restarts=5, options=self._options()
            )

    def test_gen_x_tsroots_optimization_outcome(self) -> None:
        """TSRoots initial conditions find the global optimum with fewer restarts.

        Optimizing the PosteriorMean acquisition of a fitted GP, the TSRoots
        initialization reaches the globally optimal acquisition value with two
        restarts, while a same-budget qMC-based initialization does not do
        (measurably) better than its budget allows. Margins are generous to
        avoid brittleness.
        """
        model = self._fit_model(d=1)
        acq_function = PosteriorMean(model)
        # High-budget reference for the global optimum of the acquisition.
        global_best = optimize_acqf(
            acq_function=acq_function,
            bounds=self.bounds_1d,
            q=1,
            num_restarts=40,
            raw_samples=4096,
        )[1].item()

        X_init = gen_x_tsroots(
            model=model,
            bounds=self.bounds_1d,
            q=1,
            num_restarts=2,
            options=self._options(),
        )
        tsroots_best = optimize_acqf(
            acq_function=acq_function,
            bounds=self.bounds_1d,
            q=1,
            num_restarts=2,
            raw_samples=2,
            batch_initial_conditions=X_init,
        )[1].item()

        X_init_qmc = gen_batch_initial_conditions(
            acq_function=acq_function,
            bounds=self.bounds_1d,
            q=1,
            num_restarts=2,
            raw_samples=128,
        )
        qmc_best = optimize_acqf(
            acq_function=acq_function,
            bounds=self.bounds_1d,
            q=1,
            num_restarts=2,
            raw_samples=128,
            batch_initial_conditions=X_init_qmc,
        )[1].item()

        # TSRoots finds the global optimum (generous margin) and is no worse
        # than the qMC baseline under the same restart budget.
        self.assertGreaterEqual(tsroots_best, global_best - 1e-2)
        self.assertGreaterEqual(tsroots_best, qmc_best - 1e-2)
