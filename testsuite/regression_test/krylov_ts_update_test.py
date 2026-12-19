"""Regression tests for Krylov TS spectral modification and complement curvature."""

import pytest
import torch as th

from BUCToolkit.BatchOptim.TS import KrylovDynamics, KrylovNewton


def _make_solver(cls):
    solver = cls(
        E_threshold=1.e-5,
        Torque_thres=1.e-2,
        Eigen_thres=1.e-2,
        F_threshold=1.e-2,
        maxiter_trans=5,
        maxiter_eig=6,
        steplength=0.05,
        morse_index=1,
        neg_spectra_cutoff=1.e-2,
        pos_spectra_cutoff=1.e-2,
        device='cpu',
        verbose=0,
    )
    solver._extra_krylov_dim = 1
    return solver


@pytest.mark.parametrize('cls', [KrylovNewton, KrylovDynamics])
@pytest.mark.parametrize('dtype', [th.float32, th.float64])
def test_modified_spectra_uses_piecewise_clamp_semantics(cls, dtype):
    """Normal Ritz values pass through; wrong-sign and near-zero values are guarded."""
    solver = _make_solver(cls)
    eigenval = th.tensor(
        [
            [-2.0, 2.0, 2.0],
            [-0.005, 0.005, 2.0],
            [0.5, 0.5, 2.0],
            [-0.5, -0.5, 2.0],
        ],
        dtype=dtype,
    )
    batch_tensor = th.tensor([8, 8, 8, 8], dtype=th.long)

    actual = solver._modified_spectra(eigenval, batch_tensor)
    expected = th.tensor(
        [
            [-2.0, 2.0],
            [-0.01, 0.01],
            [-1.0625, 0.5],
            [-0.5, 1.0625],
        ],
        dtype=dtype,
    )

    assert actual.dtype == eigenval.dtype
    th.testing.assert_close(actual, expected, rtol=1.e-5, atol=1.e-6)


def _ritz_data(dtype):
    eigenvec = th.zeros(4, 4, 3, dtype=dtype)
    for mode in range(4):
        atom_offset = mode // 3
        component = mode % 3
        eigenvec[mode, atom_offset, component] = 1.0
        eigenvec[mode, 2 + atom_offset, component] = 1.0
    eigenval = th.tensor(
        [
            [-2.0, 1.0, 2.0, 3.0],
            [-1.0, 1.0, 4.0, 5.0],
        ],
        dtype=dtype,
    )
    batch_scatter = th.tensor([0, 0, 1, 1], dtype=th.long)
    return eigenval, eigenvec, batch_scatter


def _complement(struct_coefficients, dtype):
    complement = th.zeros(1, 4, 3, dtype=dtype)
    for structure, (mode2, mode3, orthogonal) in enumerate(struct_coefficients):
        atom_start = 2 * structure
        complement[0, atom_start, 2] = mode2
        complement[0, atom_start + 1, 0] = mode3
        complement[0, atom_start + 1, 1] = orthogonal
    return complement


@pytest.mark.parametrize('cls', [KrylovNewton, KrylovDynamics])
@pytest.mark.parametrize('dtype', [th.float32, th.float64])
def test_complement_curvature_is_exact_projected_rayleigh_quotient(cls, dtype):
    """A complement gradient inside the remaining Ritz span gives its exact quotient."""
    solver = _make_solver(cls)
    eigenval, eigenvec, batch_scatter = _ritz_data(dtype)
    complement = _complement(((3.0, 4.0, 0.0), (5.0, 0.0, 0.0)), dtype)

    actual = solver._estimate_complement_curvature(
        eigenval, eigenvec, complement, batch_scatter, 2,
    )
    expected = th.tensor([[2.64], [4.0]], dtype=dtype)

    assert actual.shape == (2, 1)
    assert actual.dtype == eigenval.dtype
    th.testing.assert_close(actual, expected, rtol=1.e-5, atol=1.e-6)


@pytest.mark.parametrize('cls', [KrylovNewton, KrylovDynamics])
@pytest.mark.parametrize('dtype', [th.float32, th.float64])
def test_complement_curvature_uses_best_low_rank_projection(cls, dtype):
    """The orthogonal remainder of the complement gradient is not modeled."""
    solver = _make_solver(cls)
    eigenval, eigenvec, batch_scatter = _ritz_data(dtype)
    complement = _complement(((1.0, 0.0, 100.0), (1.0, 0.0, 100.0)), dtype)

    actual = solver._estimate_complement_curvature(
        eigenval, eigenvec, complement, batch_scatter, 2,
    )
    expected = th.tensor([[2.0], [4.0]], dtype=dtype)

    th.testing.assert_close(actual, expected, rtol=1.e-5, atol=1.e-6)


@pytest.mark.parametrize('cls', [KrylovNewton, KrylovDynamics])
@pytest.mark.parametrize('dtype', [th.float32, th.float64])
def test_complement_curvature_fallbacks(cls, dtype):
    """No support, no remaining modes, and non-positive quotients use max Ritz."""
    solver = _make_solver(cls)
    eigenval, eigenvec, batch_scatter = _ritz_data(dtype)
    zero_complement = th.zeros(1, 4, 3, dtype=dtype)

    no_support = solver._estimate_complement_curvature(
        eigenval, eigenvec, zero_complement, batch_scatter, 2,
    )
    th.testing.assert_close(
        no_support,
        th.tensor([[3.0], [5.0]], dtype=dtype),
        rtol=1.e-5,
        atol=1.e-6,
    )

    no_remaining = solver._estimate_complement_curvature(
        th.tensor([[-2.0, 2.0], [-1.0, 3.0]], dtype=dtype),
        eigenvec[:2],
        zero_complement,
        batch_scatter,
        2,
    )
    th.testing.assert_close(
        no_remaining,
        th.tensor([[2.0], [3.0]], dtype=dtype),
        rtol=1.e-5,
        atol=1.e-6,
    )

    negative_quotient = solver._estimate_complement_curvature(
        th.tensor([[-2.0, 1.0, -1.0, -2.0], [-1.0, 2.0, -3.0, -4.0]], dtype=dtype),
        eigenvec,
        _complement(((1.0, 1.0, 0.0), (1.0, 1.0, 0.0)), dtype),
        batch_scatter,
        2,
    )
    th.testing.assert_close(
        negative_quotient,
        th.tensor([[1.0], [2.0]], dtype=dtype),
        rtol=1.e-5,
        atol=1.e-6,
    )


def _toy_energy(X, counts):
    energies = []
    atom_start = 0
    for count in counts.tolist():
        coordinates = X[:, atom_start:atom_start + count].reshape(1, -1)
        coefficients = th.ones_like(coordinates)
        coefficients[:, 0] = -1.0
        coordinates2 = coordinates.square()
        energies.append(
            (coefficients * coordinates2 + 0.1 * coordinates2.square()).sum()
        )
        atom_start += count
    return th.stack(energies)


def _toy_gradient(X, counts):
    gradients = []
    atom_start = 0
    for count in counts.tolist():
        coordinates = X[:, atom_start:atom_start + count].reshape(1, -1)
        coefficients = th.ones_like(coordinates)
        coefficients[:, 0] = -1.0
        gradients.append(
            (
                2.0 * coefficients * coordinates
                + 0.4 * coordinates.pow(3)
            ).reshape(1, count, 3)
        )
        atom_start += count
    return th.cat(gradients, dim=1)


class _CountsBatchUpdater:
    def initialize(self):
        pass

    def __call__(self, mask, func_args, func_kwargs, grad_func_args, grad_func_kwargs):
        if bool(mask.all()):
            return func_args, func_kwargs, grad_func_args, grad_func_kwargs
        counts = func_args[0]
        selected = (counts[mask.to(counts.device)],)
        return selected, func_kwargs, selected, grad_func_kwargs


def _toy_problem():
    th.manual_seed(42)
    counts = th.tensor([27, 8], dtype=th.long)
    first = th.randn(27, 3) * 0.5
    second = th.randn(8, 3) * 0.5
    X = th.cat((first, second), dim=0).unsqueeze(0)
    return counts, X


def test_krylov_newton_escapes_complement_limit_cycle():
    """f32-realistic thresholds must not leave KrylovNewton in a stuck 2-cycle."""
    counts, X = _toy_problem()
    solver = KrylovNewton(
        E_threshold=1.e-6,
        Torque_thres=1.e-2,
        Eigen_thres=1.e-2,
        F_threshold=1.e-5,
        maxiter_trans=200,
        maxiter_eig=10,
        steplength=0.05,
        steplength_sheme='trust_region',
        device='cpu',
        verbose=0,
    )
    solver.set_batch_updater(_CountsBatchUpdater())
    energies, positions = solver.run(
        _toy_energy,
        X.clone(),
        grad_func=_toy_gradient,
        func_args=(counts,),
        grad_func_args=(counts,),
        is_grad_func_contain_y=False,
        require_grad=False,
        batch_indices=counts.tolist(),
        extra_krylov_dim=1,
    )

    forces = _toy_gradient(positions, counts)
    assert th.all(solver.converge_mask).item()
    assert th.max(th.abs(forces)).item() < solver.F_threshold


def test_krylov_newton_line_newton_uses_dimer_style_steplength():
    """The optional directional Newton step must not stall or overstep."""
    counts, X = _toy_problem()
    solver = KrylovNewton(
        E_threshold=1.e-6,
        Torque_thres=1.e-2,
        Eigen_thres=1.e-2,
        F_threshold=1.e-4,
        maxiter_trans=200,
        maxiter_eig=10,
        steplength=0.5,
        steplength_sheme='line_newton',
        dx=0.02,
        device='cpu',
        verbose=0,
    )
    solver.set_batch_updater(_CountsBatchUpdater())
    energies, positions = solver.run(
        _toy_energy,
        X.clone(),
        grad_func=_toy_gradient,
        func_args=(counts,),
        grad_func_args=(counts,),
        is_grad_func_contain_y=False,
        require_grad=False,
        batch_indices=counts.tolist(),
        extra_krylov_dim=1,
    )

    forces = _toy_gradient(positions, counts)
    assert th.all(solver.converge_mask).item()
    assert th.max(th.abs(forces)).item() < solver.F_threshold


def test_krylov_dynamics_converges_with_spectral_curvature():
    """The FIRE path uses the same complement curvature without losing convergence."""
    counts, X = _toy_problem()
    solver = KrylovDynamics(
        E_threshold=1.e-6,
        Torque_thres=1.e-2,
        Eigen_thres=1.e-2,
        F_threshold=1.e-4,
        maxiter_trans=400,
        maxiter_eig=30,
        steplength=0.1,
        device='cpu',
        verbose=0,
    )
    solver.set_batch_updater(_CountsBatchUpdater())
    energies, positions = solver.run(
        _toy_energy,
        X.clone(),
        grad_func=_toy_gradient,
        func_args=(counts,),
        grad_func_args=(counts,),
        is_grad_func_contain_y=False,
        require_grad=False,
        batch_indices=counts.tolist(),
        extra_krylov_dim=1,
    )

    forces = _toy_gradient(positions, counts)
    assert th.all(solver.converge_mask).item()
    assert th.max(th.abs(forces)).item() < solver.F_threshold
