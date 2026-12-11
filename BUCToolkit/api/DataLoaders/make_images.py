#  Copyright (c) 2024-2026.12.11, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: make_images.py
#  Environment: Python 3.12
"""Image-set generators used by the CLI and by Python callers.

The motion APIs only consume :class:`ImageData` objects. These helpers turn
initial/final structures into such objects, including the final integration
weights for Blue-Moon postprocessing. They are deliberately outside the API so
that the API stays independent of collective variables, interpolation rules,
and ``N_IMAGES`` configuration.
"""

from typing import Any, Callable, Dict, List, Sequence

import numpy as np
import torch as th

from BUCToolkit.BatchGenerate.coords_interp import (
    coords_interpolation_tens,
    interpolation_points,
)

from .image_data import ImageData
from .pyg_dataloader import pygBatch


def _as_sequence(value: Any, name: str) -> List[Any]:
    """Normalize a single structure or a sequence of structures."""
    if isinstance(value, (list, tuple)):
        if len(value) == 0:
            raise ValueError(f'`{name}` must contain at least one structure.')
        return list(value)
    if hasattr(value, 'pos'):
        return [value]
    raise TypeError(
        f'`{name}` must be a structure or a sequence of structures, but got '
        f'{type(value)}.'
    )


def _structure_pos(data: Any) -> th.Tensor:
    """Return one structure's coordinates as ``(n_atom, 3)``."""
    pos = getattr(data, 'pos', None)
    if pos is None:
        raise ValueError('Each structure must expose a `pos` attribute.')
    pos = th.as_tensor(pos)
    if pos.ndim == 3:
        if pos.shape[0] != 1:
            raise ValueError(
                'Each structure must contain exactly one graph, but got '
                f'`pos` with shape {tuple(pos.shape)}.'
            )
        pos = pos[0]
    if pos.ndim != 2 or pos.shape[-1] != 3:
        raise ValueError(
            f'`pos` must have shape (n_atom, 3), but got {tuple(pos.shape)}.'
        )
    return pos


def _repeat_metadata(
        data: Any,
        n_images: int,
        n_atom: int,
        device: th.device,
) -> tuple[th.Tensor, th.Tensor, th.Tensor | None, th.Tensor | None, List[str]]:
    """Broadcast one structure's metadata over ``n_images`` images."""
    atomic_numbers = getattr(data, 'atomic_numbers', None)
    if atomic_numbers is None:
        raise ValueError('Each structure must expose `atomic_numbers`.')
    atomic_numbers = th.as_tensor(atomic_numbers).reshape(-1)
    if atomic_numbers.numel() != n_atom:
        raise ValueError(
            f'`atomic_numbers` has {atomic_numbers.numel()} entries, but the '
            f'coordinates contain {n_atom} atoms.'
        )
    atomic_numbers = (
        atomic_numbers.unsqueeze(0).expand(n_images, n_atom).to(device)
    )

    cell = getattr(data, 'cell', None)
    if cell is None:
        cell = th.zeros((3, 3), dtype=th.float32)
    cell = th.as_tensor(cell)
    if cell.ndim == 2:
        if tuple(cell.shape) != (3, 3):
            raise ValueError(
                f'`cell` must have shape (3, 3) or (1, 3, 3), but got '
                f'{tuple(cell.shape)}.'
            )
        cell = cell.unsqueeze(0)
    if cell.ndim != 3 or tuple(cell.shape[-2:]) != (3, 3):
        raise ValueError(
            f'`cell` must have shape (3, 3), (1, 3, 3), or (n_images, 3, 3), '
            f'but got {tuple(cell.shape)}.'
        )
    if cell.shape[0] not in (1, n_images):
        raise ValueError(
            f'`cell` contains {cell.shape[0]} cells for {n_images} images.'
        )
    if cell.shape[0] == 1:
        cell = cell.expand(n_images, 3, 3)
    cell = cell.to(device)

    def _repeat_vector(name: str, per_atom_dim: bool) -> th.Tensor | None:
        value = getattr(data, name, None)
        if value is None:
            return None
        value = th.as_tensor(value)
        if per_atom_dim and value.ndim == 1:
            if value.numel() != n_atom:
                raise ValueError(
                    f'`{name}` has {value.numel()} entries, but the coordinates '
                    f'contain {n_atom} atoms.'
                )
            value = value.unsqueeze(-1).expand(n_atom, 3).unsqueeze(0)
        if value.ndim == 2:
            if tuple(value.shape) != (n_atom, 3):
                raise ValueError(
                    f'`{name}` must have shape (n_atom, 3), but got '
                    f'{tuple(value.shape)}.'
                )
            value = value.unsqueeze(0)
        if value.ndim != 3 or tuple(value.shape[-2:]) != (n_atom, 3):
            raise ValueError(
                f'`{name}` must have shape (n_atom, 3) or (n_images, n_atom, 3), '
                f'but got {tuple(value.shape)}.'
            )
        if value.shape[0] not in (1, n_images):
            raise ValueError(
                f'`{name}` contains {value.shape[0]} entries for {n_images} '
                'images.'
            )
        if value.shape[0] == 1:
            value = value.expand(n_images, n_atom, 3)
        return value.to(device)

    velocity = _repeat_vector('velocity', per_atom_dim=False)
    fixed = _repeat_vector('fixed', per_atom_dim=True)

    base = getattr(data, 'idx', None)
    if base is None:
        base = getattr(data, 'sid', 'Untitled')
    if isinstance(base, (list, tuple)):
        base = base[0] if len(base) == 1 else str(base)
    base = str(base)
    idx = [f'{base}_{i}' for i in range(n_images)] if n_images > 1 else [base]
    return atomic_numbers, cell, velocity, fixed, idx


def _repeat_graph(
        data: Any,
        X_images: th.Tensor,
        cell: th.Tensor,
        device: th.device,
) -> Any:
    """Build the concatenated model graph for one image set."""
    n_images = int(X_images.shape[0])
    graph = pygBatch.from_data_list(
        [data] * n_images, exclude_keys=['batch', 'ptr']
    )
    graph.pos = X_images.reshape(-1, 3).to(device).contiguous()
    graph.cell = cell
    return graph


def _build_image_data(
        data: Any,
        X_images: th.Tensor,
        integral_weights: np.ndarray | th.Tensor | None,
        device: th.device,
) -> ImageData:
    """Assemble one :class:`ImageData` from a template and coordinates."""
    n_images, n_atom = int(X_images.shape[0]), int(X_images.shape[1])
    atomic_numbers, cell, velocity, fixed, idx = _repeat_metadata(
        data, n_images, n_atom, device
    )
    X_images = X_images.to(device)
    graph = _repeat_graph(data, X_images, cell, device)
    if integral_weights is not None:
        integral_weights = th.as_tensor(integral_weights, dtype=th.float64)
    return ImageData(
        pos=X_images,
        atomic_numbers=atomic_numbers,
        cell=cell,
        velocity=velocity,
        fixed=fixed,
        idx=idx,
        integral_weights=integral_weights,
        graph=graph,
    )


def _eval_cv(cv_func: Callable, pos: th.Tensor, label: str) -> float:
    """Evaluate a one-dimensional collective variable on one structure."""
    value = cv_func(pos)
    if isinstance(value, (tuple, list)):
        value = th.cat([th.as_tensor(part).reshape(-1) for part in value])
    else:
        value = th.as_tensor(value).reshape(-1)
    if value.numel() != 1:
        raise NotImplementedError(
            f'`{label}` must return a one-dimensional collective variable, '
            f'but got {value.numel()} components.'
        )
    value = float(value[0])
    if not np.isfinite(value):
        raise ValueError(f'`{label}` returned a non-finite value.')
    return value


def _rule_weights(
        n_points: int,
        method: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return nodes and ordinary integration weights for one rule."""
    nodes, weights = interpolation_points(n_points, method)
    normalized = method.strip().lower().replace('-', '_')
    if weights is None:
        if normalized != 'linear':
            raise ValueError(
                f'Integration method {method!r} does not define ordinary '
                'weighting; use linear, gaussian_legendre, lobatto, '
                'gauss_hermite, or gauss_laguerre.'
            )
        if n_points < 2:
            raise ValueError('`linear` weights require at least two images.')
        weights = np.full(n_points, 1.0 / (n_points - 1.0), dtype=np.float64)
        weights[0] = 0.5 / (n_points - 1.0)
        weights[-1] = 0.5 / (n_points - 1.0)
    return np.asarray(nodes, dtype=np.float64), np.asarray(weights, dtype=np.float64)


def make_blue_moon_points(
        dataIS: Sequence[Any] | Any,
        dataFS: Sequence[Any] | Any,
        cv_func: Callable,
        n_points: int,
        method: str = 'gaussian_legendre',
        *,
        device: str | th.device = 'cpu',
) -> Dict[str, List[ImageData]]:
    """Build Blue-Moon image sets with their final integration weights.

    The CV interval is evaluated on the supplied initial/final structures and
    used to scale the rule's node weights, so the returned
    ``integral_weights`` are directly usable for ``sum_i w_i f_i``.

    Args:
        dataIS: One initial structure or a sequence of them.
        dataFS: One final structure or a sequence of them, paired by index with
            ``dataIS``.
        cv_func: Collective-variable callable evaluated on one structure. It
            must return a one-dimensional value.
        n_points: Number of images per pair. It must be at least two.
        method: Integration rule name accepted by
            :func:`~BUCToolkit.BatchGenerate.coords_interp.interpolation_points`.
        device: Device of the returned image data.

    Returns:
        ``{'data': [ImageData, ...]}`` with one image set per input pair.

    Raises:
        TypeError: If ``cv_func`` is not callable or an input is not a
            structure/sequence.
        ValueError: If the pair counts disagree, the CV interval is zero, or
            the rule has no ordinary weights.
        NotImplementedError: If the CV has more than one component.
    """
    if not callable(cv_func):
        raise TypeError(f'`cv_func` must be callable, but got {type(cv_func)}.')
    if not isinstance(n_points, (int, np.integer)) or int(n_points) < 2:
        raise ValueError(f'`n_points` must be an integer >= 2, but got {n_points}.')
    is_list = _as_sequence(dataIS, 'dataIS')
    fs_list = _as_sequence(dataFS, 'dataFS')
    if len(is_list) != len(fs_list):
        raise ValueError(
            f'`dataIS` and `dataFS` must contain the same number of pairs, but '
            f'got {len(is_list)} and {len(fs_list)}.'
        )
    nodes, weights = _rule_weights(int(n_points), method)
    target_device = th.device(device)
    images: List[ImageData] = []
    for index, (is_data, fs_data) in enumerate(zip(is_list, fs_list)):
        X_is = _structure_pos(is_data)
        X_fs = _structure_pos(fs_data)
        if tuple(X_is.shape) != tuple(X_fs.shape):
            raise ValueError(
                f'Pair {index} has mismatched coordinate shapes '
                f'{tuple(X_is.shape)} and {tuple(X_fs.shape)}.'
            )
        cv_is = _eval_cv(cv_func, X_is, 'cv_func(IS)')
        cv_fs = _eval_cv(cv_func, X_fs, 'cv_func(FS)')
        delta = cv_fs - cv_is
        if delta == 0.0:
            raise ValueError(
                f'Pair {index} has a zero collective-variable interval; a '
                'free-energy integral is undefined.'
            )
        X_images = coords_interpolation_tens(X_is, X_fs, nodes)
        images.append(_build_image_data(is_data, X_images, delta * weights, target_device))
    return {'data': images}


def make_slow_growth_images(
        dataIS: Sequence[Any] | Any,
        n_images: int,
        *,
        device: str | th.device = 'cpu',
) -> Dict[str, List[ImageData]]:
    """Build identical copies of each initial structure for slow growth.

    Args:
        dataIS: One initial structure or a sequence of them.
        n_images: Number of parallel copies per structure.
        device: Device of the returned image data.

    Returns:
        ``{'data': [ImageData, ...]}`` with one image set per structure and no
        integration weights.
    """
    if not isinstance(n_images, (int, np.integer)) or int(n_images) < 1:
        raise ValueError(f'`n_images` must be a positive integer, but got {n_images}.')
    target_device = th.device(device)
    images: List[ImageData] = []
    for data in _as_sequence(dataIS, 'dataIS'):
        X = _structure_pos(data)
        X_images = X.unsqueeze(0).expand(int(n_images), *X.shape).clone()
        images.append(_build_image_data(data, X_images, None, target_device))
    return {'data': images}


def make_neb_points(
        dataIS: Sequence[Any] | Any,
        dataFS: Sequence[Any] | Any,
        n_intermediate: int,
        *,
        device: str | th.device = 'cpu',
) -> Dict[str, List[ImageData]]:
    """Build linearly interpolated NEB image sets including both endpoints.

    Args:
        dataIS: One initial structure or a sequence of them.
        dataFS: One final structure or a sequence of them, paired by index.
        n_intermediate: Number of intermediate images between the endpoints.
        device: Device of the returned image data.

    Returns:
        ``{'data': [ImageData, ...]}`` with ``n_intermediate + 2`` images per
        pair and no integration weights.
    """
    if not isinstance(n_intermediate, (int, np.integer)) or int(n_intermediate) < 0:
        raise ValueError(
            f'`n_intermediate` must be a non-negative integer, but got '
            f'{n_intermediate}.'
        )
    is_list = _as_sequence(dataIS, 'dataIS')
    fs_list = _as_sequence(dataFS, 'dataFS')
    if len(is_list) != len(fs_list):
        raise ValueError(
            f'`dataIS` and `dataFS` must contain the same number of pairs, but '
            f'got {len(is_list)} and {len(fs_list)}.'
        )
    n_total = int(n_intermediate) + 2
    nodes = np.linspace(0.0, 1.0, n_total)
    target_device = th.device(device)
    images: List[ImageData] = []
    for index, (is_data, fs_data) in enumerate(zip(is_list, fs_list)):
        X_is = _structure_pos(is_data)
        X_fs = _structure_pos(fs_data)
        if tuple(X_is.shape) != tuple(X_fs.shape):
            raise ValueError(
                f'Pair {index} has mismatched coordinate shapes '
                f'{tuple(X_is.shape)} and {tuple(X_fs.shape)}.'
            )
        X_images = coords_interpolation_tens(X_is, X_fs, nodes)
        images.append(_build_image_data(is_data, X_images, None, target_device))
    return {'data': images}


__all__ = [
    'make_blue_moon_points',
    'make_slow_growth_images',
    'make_neb_points',
]
