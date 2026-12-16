#  Copyright (c) 2026.7.20, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: blue_moon.py
#  Environment: Python 3.12
"""Blue-Moon mean forces and free-energy path integration."""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from os import PathLike
from typing import Any, Callable, List, Sequence, Tuple

import numpy as np
import torch as th

from ._collective_variables import resolve_cv_trajectory
from .trajectory import (
    MDTrajectory,
    _require_segment_columns,
    _segment_stack,
    as_md_trajectory,
)


_KB_EV_PER_K = 8.617333262145e-5


class _LegendreBasis:
    """Private adapter for Legendre basis evaluation and analytic integration."""

    @staticmethod
    def vander(t: np.ndarray, fit_order: int) -> np.ndarray:
        """Return Legendre basis values ``P_l(t)`` for ``l=0..fit_order``.

        Args:
            t: Scaled CV nodes on ``[-1, 1]``.
            fit_order: Highest basis order (polynomial degree).

        Returns:
            Matrix with shape ``(len(t), fit_order + 1)``.
        """
        return np.polynomial.legendre.legvander(t, fit_order)

    @staticmethod
    def integrate(coefficients: np.ndarray) -> np.ndarray:
        """Return Legendre coefficients of the analytic antiderivative.

        Args:
            coefficients: Legendre expansion coefficients.

        Returns:
            Legendre coefficients of the antiderivative.
        """
        return np.polynomial.legendre.legint(coefficients)

    @staticmethod
    def evaluate(coefficients: np.ndarray, t: np.ndarray) -> np.ndarray:
        """Evaluate a Legendre series at ``t``.

        Args:
            coefficients: Legendre expansion coefficients.
            t: Scaled CV values.

        Returns:
            Series values at ``t``.
        """
        return np.polynomial.legendre.legval(t, coefficients)


_LEGENDRE_BASIS = _LegendreBasis()


@dataclass(frozen=True)
class BlueMoonResult:
    """Blue-Moon image statistics and reconstructed free-energy path.

    ``collective_variable_path`` and ``mean_force`` retain the sampled image
    nodes and mean forces. The continuous free-energy path is reconstructed
    lazily from these nodes, the stored quadrature weights, the CV interval,
    and the selected basis. Use :meth:`make_fep` for the analytic path
    callable or :meth:`free_energy` for a uniformly resampled curve.

    Args:
        image_order: Applied image permutation.
        collective_variable_path: Mean CV value at every ordered image node.
        mean_force: Mean force at every ordered image node.
        mean_force_standard_error: Optional per-image force standard error.
        weight_sum: Sum of frame statistical weights per image.
    """

    image_order: np.ndarray
    collective_variable_path: np.ndarray
    mean_force: np.ndarray
    mean_force_standard_error: np.ndarray | None
    weight_sum: np.ndarray
    _integral_weights: np.ndarray = field(repr=False, compare=False)
    _cv_interval: Tuple[float, float] = field(repr=False, compare=False)
    _reference_image: int | None = field(
        repr=False, compare=False, default=None
    )
    _basis: Any = field(
        repr=False, compare=False, default=_LEGENDRE_BASIS
    )

    def make_fep(
            self,
            fit_order: int = -1,
    ) -> Callable[[np.ndarray], np.ndarray]:
        """Build an analytic free-energy path callable.

        All sampled CV nodes participate in the Legendre L2 fit. Positive
        ``fit_order`` selects the highest basis order (polynomial degree); the
        basis matrix has shape ``(n_nodes, fit_order + 1)``. Values ``<= 0`` or
        ``>= n_nodes`` select the maximum order ``n_nodes - 1``; values
        strictly greater than ``n_nodes`` emit a warning.

        Args:
            fit_order: Requested Legendre fit order, or non-positive to use the
                maximum order.

        Returns:
            Callable accepting CV values and returning free energies relative
            to the selected reference image (or the lower CV interval endpoint
            when no reference image was selected).

        Raises:
            ValueError: If the stored nodes, forces, and weights cannot form a
                valid weighted L2 fit.
        """
        nodes = np.asarray(
            self.collective_variable_path[:, 0], dtype=np.float64
        )
        mean_force = np.asarray(self.mean_force[:, 0], dtype=np.float64)
        weights = np.asarray(self._integral_weights, dtype=np.float64)

        # Section: Resolve the requested Legendre fit order.
        fit_order = int(fit_order)
        n_nodes = nodes.size
        if fit_order <= 0 or fit_order >= n_nodes:
            if fit_order > n_nodes:
                warnings.warn(
                    f'`fit_order` ({fit_order}) exceeds the number of CV nodes '
                    f'({n_nodes}); using the maximum order {n_nodes - 1}.',
                    RuntimeWarning,
                    stacklevel=2,
                )
            degree = n_nodes - 1
        else:
            degree = fit_order

        # Section: Fit the mean force by weighted Legendre least squares.
        # All sampled nodes are retained; fit_order only changes the number of
        # columns in the basis matrix.
        lower, upper = self._cv_interval
        width = upper - lower
        # Legendre polynomials are orthogonal on [-1, 1], so map the closed CV
        # interval to that coordinate system before fitting.
        scaled_nodes = (2.0 * nodes - (lower + upper)) / width
        basis_values = self._basis.vander(scaled_nodes, degree)
        sqrt_weights = np.sqrt(weights)
        coefficients, _, _, _ = np.linalg.lstsq(
            basis_values * sqrt_weights[:, None],
            mean_force * sqrt_weights,
            rcond=None,
        )

        # Section: Integrate the Legendre series and apply the reference offset.
        antiderivative = self._basis.integrate(coefficients)
        lower_value = self._basis.evaluate(
            antiderivative, np.asarray(-1.0)
        )
        baseline = lower_value
        if self._reference_image is not None:
            baseline = self._basis.evaluate(
                antiderivative,
                np.asarray(scaled_nodes[self._reference_image]),
            )
        # The antiderivative is with respect to the scaled coordinate t, hence
        # the factor (b - a) / 2 converts it back to CV units.
        scale = 0.5 * width

        def fep(cv_values: np.ndarray) -> np.ndarray:
            """Evaluate the analytic free-energy path at CV values.

            Args:
                cv_values: Scalar or array-like CV values.

            Returns:
                Free-energy values with the same shape as ``cv_values``.
            """
            cv_values = np.asarray(cv_values, dtype=np.float64)
            scaled = (2.0 * cv_values - (lower + upper)) / width
            values = self._basis.evaluate(antiderivative, scaled)
            return scale * (values - baseline)

        return fep

    def free_energy(
            self,
            n_points: int = 50,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Evaluate the free-energy path on a uniform CV grid.

        Args:
            n_points: Number of uniformly spaced CV points. It is converted
                explicitly to ``int`` and passed to :func:`numpy.linspace`.

        Returns:
            Tuple ``(cv_grid, free_energy)`` containing the uniformly spaced
            CV values and the corresponding free-energy values.
        """
        # Section: Resample the analytic path on a uniform CV grid.
        # Explicit conversion lets int() and np.linspace() own their input
        # validation instead of duplicating those checks here.
        n_points = int(n_points)
        lower, upper = self._cv_interval
        cv_grid = np.linspace(lower, upper, n_points)
        fep = self.make_fep()
        return cv_grid, fep(cv_grid)


class BlueMoonCalculator:
    """Calculate Blue-Moon free-energy paths from a CMD trajectory file.

    Each structure in an MD batch is interpreted as one constrained image of
    the same physical system at a different point along a collective-variable
    path. Frames provide equilibrium samples inside each image/window. Each
    trajectory segment/batch is independent and is calculated separately.

    With BUCToolkit's sign convention and ``require_fixman=True`` outputs, the
    conditional mean-force estimator is

    ``<w * (Fc + kB*T*G)>_constraint / <w>_constraint``.

    The resulting image mean forces and the stored integration weights are
    used as ordinary closed-interval quadrature weights. The free-energy path
    is reconstructed by an L2 Legendre fit to the mean force and analytic
    integration of the Legendre series, rather than by prefix sums of the
    global quadrature weights. The weights are produced by the image-set
    generator and stored in the trajectory; this calculator does not infer or
    rescale them. No biasing-potential unbiasing is included because this
    calculator is specifically for exact holonomic constraints.

    Args:
        trajectory: Binary constrained-MD path or loaded
            :class:`MDTrajectory`.
    """

    def __init__(
            self,
            trajectory: MDTrajectory | str | PathLike[str],
    ) -> None:
        self.trajectory = as_md_trajectory(trajectory)

    @staticmethod
    def _as_constraint_matrix(values: np.ndarray, name: str) -> np.ndarray:
        """Normalize a dumped constraint field to ``(frame, image, cv)``."""
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 2:
            return values[..., None]
        if values.ndim < 2:
            raise ValueError(
                f'Dumped field {name!r} must retain frame and image axes, '
                f'but got shape {values.shape}.'
            )
        return values.reshape(values.shape[0], values.shape[1], -1)

    @staticmethod
    def _validate_image_order(
            image_order: Sequence[int] | np.ndarray | None,
            n_images: int,
    ) -> np.ndarray:
        """Return a validated image permutation."""
        if image_order is None:
            return np.arange(n_images, dtype=np.int64)
        order = np.asarray(image_order, dtype=np.int64).reshape(-1)
        if order.size != n_images or not np.array_equal(
                np.sort(order), np.arange(n_images, dtype=np.int64)
        ):
            raise ValueError(
                '`image_order` must be a permutation of '
                f'0..{n_images - 1}, but got {order.tolist()}.'
            )
        return order

    @staticmethod
    def _block_standard_error(
            force_samples: np.ndarray,
            weights: np.ndarray,
            block_size: int | None,
    ) -> np.ndarray | None:
        """Estimate per-image mean-force errors from weighted block means.

        Frames with zero weight are allowed and simply do not contribute to
        their block mean. Blocks whose total weight is zero are ignored; if
        fewer than two positive-weight blocks remain, ``None`` is returned.
        """
        if block_size is None:
            return None
        if not isinstance(block_size, int):
            raise TypeError(
                f'`block_size` must be int or None, but got {type(block_size)}.'
            )
        if block_size <= 0:
            raise ValueError(f'`block_size` must be positive, but got {block_size}.')
        n_frame = force_samples.shape[0]
        n_block = n_frame // block_size
        if n_block < 2:
            raise ValueError(
                f'`block_size={block_size}` leaves only {n_block} complete '
                'blocks; at least two are required for a standard error.'
            )
        force_samples = force_samples[:n_block * block_size]
        weights = weights[:n_block * block_size]
        force_blocks = force_samples.reshape(
            n_block, block_size, *force_samples.shape[1:]
        )
        weight_blocks = weights.reshape(n_block, block_size, weights.shape[1])
        denominator = np.sum(weight_blocks, axis=1)
        positive_blocks = denominator > 0.
        if not np.any(positive_blocks):
            raise ValueError('All Blue-Moon blocks have zero total weight.')
        # Mask zero-weight frames so placeholder forces cannot contaminate the
        # block mean (0 * NaN would otherwise still be NaN).
        force_blocks = np.where(
            weight_blocks[..., None] > 0., force_blocks, 0.
        )
        denominator_safe = np.where(positive_blocks, denominator, 1.)
        block_means = np.sum(
            force_blocks * weight_blocks[..., None], axis=1
        ) / denominator_safe[..., None]
        n_images = weights.shape[1]
        standard_error = np.empty(
            (n_images, force_samples.shape[-1]), dtype=np.float64
        )
        for image_index in range(n_images):
            valid_blocks = positive_blocks[:, image_index]
            n_valid_block = int(np.count_nonzero(valid_blocks))
            if n_valid_block < 2:
                return None
            image_means = block_means[valid_blocks, image_index, :]
            standard_error[image_index] = (
                np.std(image_means, axis=0, ddof=1) / np.sqrt(n_valid_block)
            )
        return standard_error

    @staticmethod
    def _calculate_segment(
            segment: dict,
            cv_func: Callable[[th.Tensor], th.Tensor] | None = None,
            cv_values: Any = None,
            cv_column: str | None = None,
            temperature: float | None = None,
            use_fixman: bool = True,
            start: int = 0,
            stop: int | None = None,
            stride: int = 1,
            image_order: Sequence[int] | np.ndarray | None = None,
            integral_weights: Sequence[float] | np.ndarray | None = None,
            reference_image: int | None = None,
            block_size: int | None = None,
    ) -> BlueMoonResult:
        """Estimate mean forces and free energy for one trajectory segment.

        Args:
            segment: Per-segment trajectory data mapping.
            cv_func: CV function evaluated on dumped coordinates.
            cv_values: Explicit CV values or fixed per-image CV targets.
            cv_column: Name of a custom dumped CV/target column.
            temperature: Ensemble temperature in kelvin. Required when
                ``use_fixman=True`` because ``kB*T*G`` enters the estimator.
            use_fixman: Use dumped ``G`` and ``w``. If ``False``, calculate
                ordinary unweighted means of ``Fc``.
            start: First equilibrium frame included.
            stop: Exclusive final frame.
            stride: Positive sampling stride.
            image_order: Optional permutation defining path order.
            integral_weights: Quadrature weights over the closed CV interval.
                When omitted, the segment's ``integral_weights`` column is read
                and must be constant across the selected frames.
            reference_image: Optional image where the free-energy path is
                shifted to zero.
            block_size: Optional number of selected frames per error-analysis
                block.

        Returns:
            :class:`BlueMoonResult` for this segment.

        Raises:
            NotImplementedError: If the CV has more than one component.
            ValueError: If no weights are available, the stored weights vary
                across selected frames, a weight count is inconsistent, or the
                CV nodes and weights cannot define a free-energy path.
        """
        # Section: Collect CV values and constraint forces.
        _require_segment_columns(segment, 'Fc')
        collective_variables = resolve_cv_trajectory(
            segment,
            cv_func=cv_func,
            cv_values=cv_values,
            cv_column=cv_column,
            start=start,
            stop=stop,
            stride=stride,
        )
        constraint_forces = BlueMoonCalculator._as_constraint_matrix(
            _segment_stack(segment, 'Fc', start=start, stop=stop, stride=stride),
            'Fc',
        )
        if constraint_forces.shape != collective_variables.shape:
            raise ValueError(
                'CV and Fc arrays must have identical '
                f'(frame, image, constraint) shapes, but got '
                f'{collective_variables.shape} and {constraint_forces.shape}.'
            )

        # Section: Assemble per-frame force samples and statistical weights.
        if use_fixman:
            _require_segment_columns(segment, 'G', 'w')
            if temperature is None:
                raise ValueError('`temperature` is required when `use_fixman=True`.')
            temperature = float(temperature)
            if not np.isfinite(temperature) or temperature <= 0.:
                raise ValueError(
                    f'`temperature` must be positive and finite, but got {temperature}.'
                )
            geometric_force = BlueMoonCalculator._as_constraint_matrix(
                _segment_stack(segment, 'G', start=start, stop=stop, stride=stride),
                'G',
            )
            if geometric_force.shape != constraint_forces.shape:
                raise ValueError(
                    f'G shape {geometric_force.shape} does not match '
                    f'Fc shape {constraint_forces.shape}.'
                )
            weights = np.asarray(
                _segment_stack(segment, 'w', start=start, stop=stop, stride=stride),
                dtype=np.float64,
            )
            weights = weights.reshape(weights.shape[0], weights.shape[1], -1)
            if weights.shape[-1] != 1:
                raise ValueError(
                    f'Blue-Moon weights must be scalar per frame/image, got {weights.shape}.'
                )
            weights = weights[..., 0]
            force_samples = (
                constraint_forces + _KB_EV_PER_K * temperature * geometric_force
            )
        else:
            weights = np.ones(constraint_forces.shape[:2], dtype=np.float64)
            force_samples = constraint_forces

        # Section: Validate statistical weights and mask inactive frames.
        if not np.all(np.isfinite(weights)) or np.any(weights < 0.):
            raise ValueError('Blue-Moon weights must be non-negative and finite.')

        weight_sum = np.sum(weights, axis=0)
        if np.any(weight_sum <= 0.):
            zero_images = np.flatnonzero(weight_sum <= 0.).tolist()
            raise ValueError(
                f'Blue-Moon images {zero_images} have zero total weight; '
                'select frames with positive `w` or omit those images.'
            )

        active = weights > 0.
        if not np.all(np.isfinite(force_samples[active])):
            raise ValueError(
                'Blue-Moon force samples contain non-finite values on '
                'positive-weight frames.'
            )
        if not np.all(np.isfinite(collective_variables[active])):
            raise ValueError(
                'Blue-Moon collective variables contain non-finite values on '
                'positive-weight frames.'
            )
        # Mask zero-weight frames so their placeholder forces/CVs cannot enter
        # either the weighted means or the block standard error.
        force_samples = np.where(active[..., None], force_samples, 0.)
        collective_variables = np.where(
            active[..., None], collective_variables, 0.
        )

        # Section: Estimate per-image mean force and CV value.
        mean_force = np.sum(
            force_samples * weights[..., None], axis=0
        ) / weight_sum[:, None]
        cv_path = np.sum(
            collective_variables * weights[..., None], axis=0
        ) / weight_sum[:, None]
        standard_error = BlueMoonCalculator._block_standard_error(
            force_samples, weights, block_size
        )

        # Section: Apply path order and select quadrature weights.
        n_images = segment['n_images']
        order = BlueMoonCalculator._validate_image_order(image_order, n_images)
        cv_path = cv_path[order]
        mean_force = mean_force[order]
        weight_sum = weight_sum[order]
        if standard_error is not None:
            standard_error = standard_error[order]

        if cv_path.shape[1] != 1:
            raise NotImplementedError(
                'Blue-Moon quadrature currently supports only a one-dimensional '
                'collective variable.'
            )

        columns = segment['columns']
        if integral_weights is None:
            if 'integral_weights' not in columns:
                raise ValueError(
                    'The trajectory has no `integral_weights` column; pass '
                    '`integral_weights` explicitly.'
                )
            stored_weights = np.asarray(
                _segment_stack(
                    segment, 'integral_weights', start=start, stop=stop, stride=stride
                ),
                dtype=np.float64,
            )
            stored_weights = stored_weights.reshape(
                stored_weights.shape[0], stored_weights.shape[1], -1
            )
            if stored_weights.shape[-1] != 1:
                raise ValueError(
                    '`integral_weights` must be scalar per image, but got '
                    f'{stored_weights.shape}.'
                )
            stored_weights = stored_weights[..., 0]
            if not np.allclose(stored_weights, stored_weights[0], rtol=0., atol=1e-12):
                raise ValueError(
                    'The `integral_weights` column changes within the loaded '
                    'trajectory. Read heterogeneous segments separately or '
                    'pass `integral_weights` explicitly.'
                )
            image_weights = stored_weights[0].copy()
        else:
            if isinstance(integral_weights, str):
                raise TypeError(
                    '`integral_weights` must be a sequence or array, not a '
                    'string.'
                )
            image_weights = np.asarray(
                integral_weights, dtype=np.float64
            ).reshape(-1)

        if image_weights.size != n_images:
            raise ValueError(
                '`integral_weights` must contain one weight per image '
                f'({n_images}), but got {image_weights.size}.'
            )
        if not np.all(np.isfinite(image_weights)):
            raise ValueError('`integral_weights` must be finite.')

        image_weights = image_weights[order]

        # Section: Validate CV nodes and derive the closed CV interval.
        cv_nodes = np.asarray(cv_path[:, 0], dtype=np.float64)
        if n_images < 2:
            raise ValueError(
                'At least two CV nodes are required to define a free-energy path.'
            )
        if not np.all(np.isfinite(cv_nodes)):
            raise ValueError('CV nodes must be finite.')
        if np.unique(cv_nodes).size != n_images:
            raise ValueError(
                'CV nodes must be distinct to approximate the mean force as a '
                'function of the collective variable.'
            )
        if np.any(image_weights <= 0.):
            raise ValueError(
                '`integral_weights` must be positive for the weighted L2 '
                'Legendre fit.'
            )
        interval_width = float(np.sum(image_weights))
        # For ordinary quadrature weights exact for linear functions, the sum
        # gives the interval width and the weighted mean gives its midpoint.
        interval_center = float(
            np.sum(image_weights * cv_nodes) / interval_width
        )
        cv_interval = (
            interval_center - 0.5 * interval_width,
            interval_center + 0.5 * interval_width,
        )

        # Section: Normalize the free-energy reference image.
        if reference_image is not None:
            if not isinstance(reference_image, int):
                raise TypeError(
                    f'`reference_image` must be int or None, but got '
                    f'{type(reference_image)}.'
                )
            if reference_image < 0:
                reference_image += n_images
            if not 0 <= reference_image < n_images:
                raise ValueError(
                    f'`reference_image` must index the ordered path of length '
                    f'{n_images}, but got {reference_image}.'
                )

        # Section: Store canonical reconstruction state.
        return BlueMoonResult(
            image_order=order,
            collective_variable_path=cv_path,
            mean_force=mean_force,
            mean_force_standard_error=standard_error,
            weight_sum=weight_sum,
            _integral_weights=image_weights,
            _cv_interval=cv_interval,
            _reference_image=reference_image,
        )

    def calculate(
            self,
            cv_func: Callable[[th.Tensor], th.Tensor] | None = None,
            cv_values: Any = None,
            cv_column: str | None = None,
            temperature: float | None = None,
            use_fixman: bool = True,
            start: int = 0,
            stop: int | None = None,
            stride: int = 1,
            image_order: Sequence[int] | np.ndarray | None = None,
            integral_weights: Sequence[float] | np.ndarray | None = None,
            reference_image: int | None = None,
            block_size: int | None = None,
    ) -> List[BlueMoonResult]:
        """Estimate image mean forces and combine them with final weights.

        Args:
            cv_func: CV function evaluated on dumped coordinates.
            cv_values: Explicit CV values or fixed per-image CV targets.
            cv_column: Name of a custom dumped CV/target column.
            temperature: Ensemble temperature in kelvin. Required when
                ``use_fixman=True`` because ``kB*T*G`` enters the estimator.
            use_fixman: Use dumped ``G`` and ``w``. If ``False``, calculate
                ordinary unweighted means of ``Fc``.
            start: First equilibrium frame included.
            stop: Exclusive final frame.
            stride: Positive sampling stride.
            image_order: Optional permutation defining path order. By default
                the original batch order is the path order.
            integral_weights: Quadrature weights over the closed CV interval.
                When omitted, the trajectory's ``integral_weights`` column is
                read and must be constant across the selected frames.
            reference_image: Optional image where the free-energy path is
                shifted to zero. If ``None``, no shift is applied.
            block_size: Optional number of selected frames per error-analysis
                block. Incomplete trailing blocks are discarded.

        Returns:
            List of :class:`BlueMoonResult`, one for each trajectory segment
            in file order. Mean forces have units eV per CV unit and
            free energies have units eV.

        Raises:
            NotImplementedError: If the CV has more than one component.
            ValueError: If no weights are available, the stored weights vary
                across selected frames, a weight count is inconsistent, or the
                CV nodes and weights cannot define a free-energy path.
        """
        return [
            self._calculate_segment(
                segment,
                cv_func=cv_func,
                cv_values=cv_values,
                cv_column=cv_column,
                temperature=temperature,
                use_fixman=use_fixman,
                start=start,
                stop=stop,
                stride=stride,
                image_order=image_order,
                integral_weights=integral_weights,
                reference_image=reference_image,
                block_size=block_size,
            )
            for segment in self.trajectory.segments
        ]


__all__ = ['BlueMoonCalculator', 'BlueMoonResult']
