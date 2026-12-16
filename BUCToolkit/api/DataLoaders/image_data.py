#  Copyright (c) 2024-2026.12.11, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: image_data.py
#  Environment: Python 3.12
"""Regular-batch image data used by constrained MD and NEB data loaders.

``ImageData`` stores one whole image set in a single ``Data`` object.  The
leading dimension is the image axis, so ``pos`` has shape ``(n_images,
n_atom, 3)`` instead of the usual ``(n_atom, 3)``.  This is the layout the
low-level motion engines accept directly; the model side uses
:meth:`ImageData.flat_graph`, which returns the equivalent concatenated graph.
"""

from typing import Any, List

import copy

import torch as th

from BUCToolkit.BatchStructures import Data


class ImageData(Data):
    """One regular batch of images with their integration weights.

    Args:
        pos: Image coordinates with shape ``(n_images, n_atom, 3)``.
        atomic_numbers: Atomic numbers with shape ``(n_images, n_atom)``.
        cell: Cell vectors with shape ``(n_images, 3, 3)`` or ``(1, 3, 3)``.
        velocity: Optional velocities with shape ``(n_images, n_atom, 3)`` or
            ``(1, n_atom, 3)``.
        fixed: Optional fixation mask with shape ``(n_images, n_atom, 3)`` or
            ``(1, n_atom, 3)``. One means free and zero means fixed.
        idx: Optional structure names, one per image. Missing names are
            replaced by ``Untitled<i>``.
        integral_weights: Optional integration weights with shape
            ``(n_images,)``. They are final weights for ``sum_i w_i f_i``; the
            producing helper owns any collective-variable coupling.
        graph: Optional concatenated graph with ``n_images * n_atom`` nodes used
            as the model input. When omitted, :meth:`flat_graph` builds a
            minimal graph from the stored arrays.
        **kwargs: Additional ``Data`` attributes forwarded to the base class.

    Raises:
        ValueError: If a required array is missing, has the wrong rank, or its
            image/atom dimensions disagree.
        TypeError: If a required array cannot be converted to a tensor.
    """

    def __init__(
            self,
            pos: Any,
            atomic_numbers: Any,
            cell: Any,
            velocity: Any = None,
            fixed: Any = None,
            idx: List[str] | None = None,
            integral_weights: Any = None,
            graph: Any = None,
            **kwargs,
    ) -> None:
        try:
            pos = th.as_tensor(pos)
            atomic_numbers = th.as_tensor(atomic_numbers)
            cell = th.as_tensor(cell)
            if velocity is not None:
                velocity = th.as_tensor(velocity)
            if fixed is not None:
                fixed = th.as_tensor(fixed)
            if integral_weights is not None:
                integral_weights = th.as_tensor(integral_weights, dtype=th.float64)
        except (TypeError, ValueError, RuntimeError) as error:
            raise TypeError(
                '`ImageData` arrays must be convertible to torch tensors.'
            ) from error

        if pos.ndim != 3:
            raise ValueError(
                f'`pos` must have shape (n_images, n_atom, 3), but got '
                f'{tuple(pos.shape)}.'
            )
        n_images, n_atom = int(pos.shape[0]), int(pos.shape[1])
        if n_images <= 0 or n_atom <= 0:
            raise ValueError(
                f'`pos` must contain at least one image and one atom, but got '
                f'{tuple(pos.shape)}.'
            )
        if atomic_numbers.ndim == 2 and tuple(atomic_numbers.shape) == (1, n_atom) and n_images > 1:
            atomic_numbers = atomic_numbers.expand(n_images, n_atom)
        if atomic_numbers.ndim != 2 or tuple(atomic_numbers.shape) != (n_images, n_atom):
            raise ValueError(
                '`atomic_numbers` must have shape '
                f'({n_images}, {n_atom}) or (1, {n_atom}), but got '
                f'{tuple(atomic_numbers.shape)}.'
            )
        if cell.ndim != 3 or tuple(cell.shape[-2:]) != (3, 3) or cell.shape[0] not in (1, n_images):
            raise ValueError(
                '`cell` must have shape (n_images, 3, 3) or (1, 3, 3), but got '
                f'{tuple(cell.shape)}.'
            )
        for name, value in (('velocity', velocity), ('fixed', fixed)):
            if value is None:
                continue
            if name == 'fixed' and value.ndim == 1:
                if value.numel() != n_atom:
                    raise ValueError(
                        f'`fixed` must contain {n_atom} atom masks, but got '
                        f'{tuple(value.shape)}.'
                    )
                value = value.unsqueeze(-1).expand(n_atom, 3).unsqueeze(0)
            if value.ndim not in (2, 3):
                raise ValueError(
                    f'`{name}` must have shape (n_images, n_atom, 3) or '
                    f'(n_atom, 3), but got {tuple(value.shape)}.'
                )
            if value.ndim == 2:
                value = value.unsqueeze(0)
            if tuple(value.shape[-2:]) != (n_atom, 3) or value.shape[0] not in (1, n_images):
                raise ValueError(
                    f'`{name}` must have shape (n_images, n_atom, 3) or '
                    f'(1, n_atom, 3), but got {tuple(value.shape)}.'
                )
            if name == 'velocity':
                velocity = value
            else:
                fixed = value
        if integral_weights is not None:
            if integral_weights.ndim != 1 or integral_weights.numel() != n_images:
                raise ValueError(
                    '`integral_weights` must be one-dimensional with one weight '
                    f'per image ({n_images}), but got '
                    f'{tuple(integral_weights.shape)}.'
                )
            if not bool(th.all(th.isfinite(integral_weights))):
                raise ValueError('`integral_weights` must be finite.')
        if idx is None:
            idx = [f'Untitled{i}' for i in range(n_images)]
        else:
            idx = [str(name) for name in idx]
            if len(idx) != n_images:
                raise ValueError(
                    f'`idx` must contain {n_images} names, but got {len(idx)}.'
                )

        super().__init__(
            pos=pos,
            atomic_numbers=atomic_numbers,
            cell=cell,
            velocity=velocity,
            fixed=fixed,
            idx=idx,
            integral_weights=integral_weights,
            graph=graph,
            **kwargs,
        )

    @property
    def n_images(self) -> int:
        """Number of images stored in the leading batch dimension."""
        return int(self.pos.shape[0])

    @property
    def n_atom(self) -> int:
        """Number of atoms in one image."""
        return int(self.pos.shape[1])

    @property
    def num_nodes(self) -> int:
        """Number of graph nodes after flattening all images."""
        return self.n_images * self.n_atom

    @num_nodes.setter
    def num_nodes(self, value: int) -> None:
        self.__num_nodes__ = int(value)

    def flat_graph(self) -> Data:
        """Return the concatenated ``(n_images * n_atom)`` model graph.

        The low-level engines consume :attr:`pos` with shape ``(n_images,
        n_atom, 3)``.  Models consume a regular graph whose ``pos`` is
        ``(n_images * n_atom, 3)`` together with ``batch`` and ``ptr``
        assignments.  When the producing helper supplied a template graph, it
        is returned unchanged; otherwise a minimal graph is built from the
        stored arrays.

        Returns:
            A ``Data`` object with flattened ``pos`` and ``atomic_numbers``,
            plus ``batch`` and ``ptr`` node assignments.
        """
        graph = getattr(self, 'graph', None)
        if graph is not None:
            return graph
        n_images, n_atom = self.n_images, self.n_atom
        device = self.pos.device
        return Data(
            pos=self.pos.reshape(-1, 3).contiguous(),
            atomic_numbers=self.atomic_numbers.reshape(-1).contiguous(),
            cell=self.cell,
            batch=th.repeat_interleave(
                th.arange(n_images, device=device), n_atom
            ),
            ptr=th.arange(0, n_images * n_atom + 1, n_atom, device=device),
        )

    _CORE_ATTRS = frozenset({
        'pos', 'atomic_numbers', 'cell', 'velocity', 'fixed', 'idx',
        'integral_weights', 'graph',
    })

    def clone(self):
        """Return an independent copy, including the template graph.

        Returns:
            A new :class:`ImageData` whose tensors, names, weights, template
            graph, and extra attributes do not share storage with this object.
        """
        cloned = ImageData(
            pos=self.pos.clone(),
            atomic_numbers=self.atomic_numbers.clone(),
            cell=self.cell.clone(),
            velocity=None if self.velocity is None else self.velocity.clone(),
            fixed=None if self.fixed is None else self.fixed.clone(),
            idx=list(self.idx) if self.idx is not None else None,
            integral_weights=(
                None if self.integral_weights is None
                else self.integral_weights.clone()
            ),
            graph=copy.deepcopy(getattr(self, 'graph', None)),
        )
        for key, value in self.__dict__.items():
            if key.startswith('__') or key in self._CORE_ATTRS:
                continue
            cloned[key] = copy.deepcopy(value)
        return cloned

    def to(self, device, *keys, **kwargs):
        """Move every tensor attribute (including the template graph) to a device."""
        super().to(device, *keys, **kwargs)
        graph = getattr(self, 'graph', None)
        if isinstance(graph, Data):
            graph.to(device, **kwargs)
        return self


def unpack_image_data(sample: Any, device: str | th.device):
    """Normalize one image set for the low-level motion engines.

    Args:
        sample: Object exposing ``pos``, ``atomic_numbers``, ``cell``,
            ``velocity``, ``fixed``, ``idx``, ``flat_graph``, and
            ``integral_weights``.
        device: Target device for the returned tensors.

    Returns:
        A tuple ``(X, element_rows, cell, velocity, fixed, idx, graph,
        weights)``. ``X`` has shape ``(n_images, n_atom, 3)`` and
        ``element_rows`` contains one atomic-number row per image.

    Raises:
        TypeError: If the sample does not expose the required attributes.
        ValueError: If ranks, leading dimensions, or the image count are
            inconsistent.
    """
    if not hasattr(sample, 'pos'):
        raise TypeError(
            f'Each image set must expose `pos`, but got {type(sample)}.'
        )
    X = th.as_tensor(sample.pos, device=device)
    if X.ndim != 3 or X.shape[-1] != 3:
        raise ValueError(
            f'`pos` must have shape (n_images, n_atom, 3), but got '
            f'{tuple(X.shape)}.'
        )
    n_images, n_atom = int(X.shape[0]), int(X.shape[1])
    if n_images <= 0 or n_atom <= 0:
        raise ValueError(
            f'`pos` must contain at least one image and one atom, but got '
            f'{tuple(X.shape)}.'
        )

    atomic_numbers = th.as_tensor(sample.atomic_numbers, device=device)
    if (
            atomic_numbers.ndim == 2
            and tuple(atomic_numbers.shape) == (1, n_atom)
            and n_images > 1
    ):
        atomic_numbers = atomic_numbers.expand(n_images, n_atom)
    if atomic_numbers.ndim != 2 or tuple(atomic_numbers.shape) != (n_images, n_atom):
        raise ValueError(
            f'`atomic_numbers` must have shape ({n_images}, {n_atom}) or '
            f'(1, {n_atom}), but got {tuple(atomic_numbers.shape)}.'
        )

    cell = th.as_tensor(sample.cell, device=device)
    if cell.ndim == 2:
        cell = cell.unsqueeze(0)
    if (
            cell.ndim != 3
            or tuple(cell.shape[-2:]) != (3, 3)
            or cell.shape[0] not in (1, n_images)
    ):
        raise ValueError(
            '`cell` must have shape (n_images, 3, 3) or (1, 3, 3), but got '
            f'{tuple(cell.shape)}.'
        )
    if cell.shape[0] == 1 and n_images > 1:
        cell = cell.expand(n_images, 3, 3)

    def _normalize_vector(name, value):
        if value is None:
            return None
        value = th.as_tensor(value, device=device)
        if value.ndim == 2:
            value = value.unsqueeze(0)
        if (
                value.ndim != 3
                or tuple(value.shape[-2:]) != (n_atom, 3)
                or value.shape[0] not in (1, n_images)
        ):
            raise ValueError(
                f'`{name}` must have shape (n_images, n_atom, 3) or '
                f'(1, n_atom, 3), but got {tuple(value.shape)}.'
            )
        if value.shape[0] == 1 and n_images > 1:
            value = value.expand(n_images, n_atom, 3)
        return value

    velocity = _normalize_vector('velocity', sample.velocity)
    fixed = _normalize_vector('fixed', sample.fixed)

    idx = list(sample.idx) if sample.idx is not None else [
        f'Untitled{i}' for i in range(n_images)
    ]
    if len(idx) != n_images:
        raise ValueError(
            f'`idx` must contain {n_images} names, but got {len(idx)}.'
        )

    if not hasattr(sample, 'flat_graph'):
        raise TypeError(
            'Each image set must provide `flat_graph()` for model input.'
        )
    graph = sample.flat_graph()

    weights = sample.integral_weights
    if weights is not None:
        weights = th.as_tensor(weights, device=device)
        if weights.ndim != 1 or weights.numel() != n_images:
            raise ValueError(
                '`integral_weights` must be one-dimensional with one weight '
                f'per image ({n_images}), but got {tuple(weights.shape)}.'
            )
        if not bool(th.all(th.isfinite(weights))):
            raise ValueError('`integral_weights` must be finite.')

    return (
        X,
        atomic_numbers.tolist(),
        cell,
        velocity,
        fixed,
        idx,
        graph,
        weights,
    )


__all__ = ['ImageData', 'unpack_image_data']
