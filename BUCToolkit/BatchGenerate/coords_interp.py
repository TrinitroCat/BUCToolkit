"""
Coordinate interpolation and quadrature node generation.
"""

#  Copyright (c) 2024-2025.10.10, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: coords_interp.py
#  Environment: Python 3.12

from typing import Callable, Dict, List, Tuple

import numpy as np
import torch as th


def linear_interpolation(
        coords1: np.ndarray | List,
        coords2: np.ndarray | List,
        n_points: int,

):
    """
    Linear interpolation between `coords1` and `coords2` to generate a series of coordinates, usually used for NEB-like methods.
    Args:
        coords1: the coordinate of 1st structure.
        coords2: the coordinate of 2nd structure.
        n_points: the number of interpolation points.

    Returns:
        np.ndarray[(n_points, n_atoms, 3)], an array of interpolated structures' coordinates.
    """
    # check vars
    if isinstance(coords1, List):
        coords1 = np.asarray(coords1, dtype=np.float32)
    elif not isinstance(coords1, np.ndarray):
        raise TypeError(f'Invalid type of `coord1`: {type(coords1)}')
    if isinstance(coords2, List):
        coords2 = np.asarray(coords2, dtype=np.float32)
    elif not isinstance(coords2, np.ndarray):
        raise TypeError(f'Invalid type of `coord2`: {type(coords2)}')

    # main
    points_indx = np.linspace(0, 1, n_points)  # n_pt
    coord_diff = coords2 - coords1  # n_atom, 3
    interp_struc = coords1[None, :, :] + points_indx[:, None, None] * coord_diff[None, :, :]  # (1, n_atom, 3) + (n_pt, 1, 1) * (1, n_atom, 3)

    return interp_struc

def linear_interpolation_tens(
        coords1: th.Tensor,
        coords2: th.Tensor,
        n_points: int,
        atom_mask: th.Tensor|None = None,
):
    """
    The linear interpolation between `coords1` and `coords2` for torch.Tensor inputs. See `linear_interpolation`.
    Args:
        coords1: the coordinate of 1st structure.
        coords2: the coordinate of 2nd structure.
        n_points: the number of interpolation points.
        atom_mask: the mask of `coords1` and `coords2` that fixes atoms not to move. wherein, 1 is for free and 0 is for fixation.

    Returns:
        th.Tensor[(n_points, n_atoms, n_dim)], an array of interpolated structures' coordinates.
    """
    # check
    if atom_mask is None:
        atom_mask = th.ones_like(coords1)[None, :, :]
    elif (isinstance(atom_mask, th.Tensor)) or isinstance(atom_mask, np.ndarray):
        if atom_mask.shape != coords1.shape:
            raise TypeError(f'Invalid shape of `atom_mask`: {atom_mask.shape}. It should be the same as `coord1`: {coords1.shape}.')
        atom_mask = atom_mask[None, :, :]
    else:
        raise TypeError(f'Invalid type of `atom_mask`: {type(atom_mask)}')
    # main
    points_indx = th.linspace(0, 1, n_points, device=coords1.device, dtype=coords1.dtype)  # n_pt
    coord_diff = coords2 - coords1  # n_atom, 3
    interp_struc = coords1[None, :, :] + points_indx[:, None, None] * coord_diff[None, :, :] * atom_mask  # (1, n_atom, 3) + (n_pt, 1, 1) * (1, n_atom, 3)

    return interp_struc

def direction_for_finite_diff(
        coords1: th.Tensor | np.ndarray,
        coords2: th.Tensor | np.ndarray,
        atom_mask: th.Tensor | np.ndarray | None = None,
        interp_position: float = 0.5,
):
    """
    Generate a direction for finite difference. Usually used for Dimer/Lanczos algo.
    Args:
        coords1: the initial coordinate.
        coords2: the final coordinate.
        atom_mask: the mask of `coords1` and `coords2` that fixes atoms not to move. wherein, 1 is for free and 0 is for fixation.
        interp_position: the interpolation position of returned interp. coordinate. It must be between 0 and 1,
            and gives the coordinate of `coords1 + interp_position * (coords2 - coords1)`.

    Returns:
        interp_coo: th.Tensor[(n_points, n_atoms, n_dim)], an array of interpolated structures' coordinates.
        diff_coo  : the normalized difference between `coords1` and `coords2`, i.e., a unit vector.
    """
    # check
    if not isinstance(coords1, th.Tensor):
        dev = 'cpu'
    else:
        dev = coords1.device
    if atom_mask is None:
        atom_mask = th.ones_like(coords1)[None, :, :]
    elif isinstance(atom_mask, th.Tensor) or isinstance(atom_mask, np.ndarray):
        if atom_mask.shape != coords1.shape:
            raise TypeError(f'Invalid shape of `atom_mask`: {atom_mask.shape}. It should be the same as `coord1`: {coords1.shape}.')
        atom_mask = atom_mask[None, :, :]
        atom_mask = th.as_tensor(atom_mask, dtype=atom_mask.dtype, device=dev)
    else:
        raise TypeError(f'Invalid type of `atom_mask`: {type(atom_mask)}')

    coords1 = th.as_tensor(coords1, dtype=coords1.dtype, device=dev)
    coords2 = th.as_tensor(coords2, dtype=coords2.dtype, device=dev)

    interp_position = float(interp_position)
    if interp_position > 1. or interp_position < 0.:
        raise ValueError(f"`interp_position` should be between 0 and 1.")
    diff_coo = (coords2 - coords1) * atom_mask
    interp_coo = th.add(coords1, diff_coo, alpha=interp_position)
    th.div(diff_coo, th.linalg.norm(diff_coo, dim=(-2, -1), keepdim=True), out=diff_coo)

    return interp_coo, diff_coo


def linear_points(n_points: int) -> Tuple[np.ndarray, None]:
    """Generate uniformly spaced interpolation parameters on ``[0, 1]``.

    Args:
        n_points: Number of points.

    Returns:
        Ascending parameters on ``[0, 1]``, including both endpoints, and
        ``None`` because uniform points do not define an integration rule.
    """
    if not isinstance(n_points, (int, np.integer)):
        raise TypeError(f'`n_points` must be an integer, but got {type(n_points)}.')
    n_points = int(n_points)
    if n_points < 1:
        raise ValueError(f'`n_points` must be positive, but got {n_points}.')
    return np.linspace(0.0, 1.0, n_points), None


def gaussian_legendre_points(n_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate Gauss-Legendre nodes and weights on ``[0, 1]``.

    Args:
        n_points: Number of nodes.

    Returns:
        Ascending interior nodes and weights for the unweighted integral over
        ``[0, 1]``. The weights sum to one.
    """
    if not isinstance(n_points, (int, np.integer)):
        raise TypeError(f'`n_points` must be an integer, but got {type(n_points)}.')
    n_points = int(n_points)
    if n_points < 1:
        raise ValueError(f'`n_points` must be positive, but got {n_points}.')
    nodes, weights = np.polynomial.legendre.leggauss(n_points)
    return 0.5 * (nodes + 1.0), 0.5 * weights


def gauss_hermite_points(n_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate Gauss-Hermite nodes and weights mapped to ``[0, 1]``.

    Args:
        n_points: Number of nodes.

    Returns:
        Ascending nodes and the original Gauss-Hermite weights. The weights
        belong to the ``exp(-x**2)`` measure, not to the ordinary integral.

    Raises:
        TypeError: If ``n_points`` is not an integer.
        ValueError: If ``n_points`` is not positive.

    Notes:
        Only the finite node range is mapped to ``[0, 1]``. For one node the
        map is undefined, so the node is placed at ``0.5``.
    """
    if not isinstance(n_points, (int, np.integer)):
        raise TypeError(f'`n_points` must be an integer, but got {type(n_points)}.')
    n_points = int(n_points)
    if n_points < 1:
        raise ValueError(f'`n_points` must be positive, but got {n_points}.')
    nodes, weights = np.polynomial.hermite.hermgauss(n_points)
    order = np.argsort(nodes)
    nodes, weights = nodes[order], weights[order]
    if n_points == 1:
        return np.asarray([0.5], dtype=np.float64), weights.astype(np.float64)
    return (nodes - nodes[0]) / (nodes[-1] - nodes[0]), weights.astype(np.float64)


def gauss_laguerre_points(n_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate Gauss-Laguerre nodes and weights mapped to ``[0, 1]``.

    Args:
        n_points: Number of nodes.

    Returns:
        Ascending nodes and the original Gauss-Laguerre weights. The weights
        belong to the ``exp(-x)`` measure, not to the ordinary integral.

    Raises:
        TypeError: If ``n_points`` is not an integer.
        ValueError: If ``n_points`` is not positive.

    Notes:
        Only the finite node range is mapped to ``[0, 1]``. For one node the
        map is undefined, so the node is placed at ``0.5``.
    """
    if not isinstance(n_points, (int, np.integer)):
        raise TypeError(f'`n_points` must be an integer, but got {type(n_points)}.')
    n_points = int(n_points)
    if n_points < 1:
        raise ValueError(f'`n_points` must be positive, but got {n_points}.')
    nodes, weights = np.polynomial.laguerre.laggauss(n_points)
    order = np.argsort(nodes)
    nodes, weights = nodes[order], weights[order]
    if n_points == 1:
        return np.asarray([0.5], dtype=np.float64), weights.astype(np.float64)
    return (nodes - nodes[0]) / (nodes[-1] - nodes[0]), weights.astype(np.float64)


def lobatto_points(n_points: int) -> Tuple[np.ndarray, np.ndarray]:
    """Generate Gauss-Lobatto-Legendre nodes and weights on ``[0, 1]``.

    Args:
        n_points: Number of nodes. It must be at least two.

    Returns:
        Ascending nodes and weights for the unweighted integral over ``[0, 1]``.
        Both endpoints are included and the weights sum to one.

    Raises:
        TypeError: If ``n_points`` is not an integer.
        ValueError: If fewer than two nodes are requested.
    """
    if not isinstance(n_points, (int, np.integer)):
        raise TypeError(f'`n_points` must be an integer, but got {type(n_points)}.')
    n_points = int(n_points)
    if n_points < 2:
        raise ValueError(
            f'Gauss-Lobatto requires at least two nodes, but got {n_points}.'
        )
    # Interior nodes are the roots of P'_{n-1}; weights follow from P_{n-1}.
    coefs = np.zeros(n_points, dtype=np.float64)
    coefs[-1] = 1.0
    interior = np.polynomial.legendre.legroots(
        np.polynomial.legendre.legder(coefs)
    )
    interior = np.sort(np.clip(np.real(interior), -1.0, 1.0))
    nodes = np.concatenate(([-1.0], interior, [1.0]))
    p_nodes = np.polynomial.legendre.legval(nodes, coefs)
    weights = 2.0 / (n_points * (n_points - 1.0) * p_nodes ** 2)
    return 0.5 * (nodes + 1.0), 0.5 * weights


def chebyshev_points(n_points: int) -> Tuple[np.ndarray, None]:
    """Generate Gauss-Chebyshev nodes on ``[0, 1]``.

    Args:
        n_points: Number of nodes.

    Returns:
        Ascending roots of the first-kind Chebyshev polynomial, excluding both
        endpoints, and ``None`` because Chebyshev weights belong to a weighted
        measure.

    Raises:
        TypeError: If ``n_points`` is not an integer.
        ValueError: If ``n_points`` is not positive.
    """
    if not isinstance(n_points, (int, np.integer)):
        raise TypeError(f'`n_points` must be an integer, but got {type(n_points)}.')
    n_points = int(n_points)
    if n_points < 1:
        raise ValueError(f'`n_points` must be positive, but got {n_points}.')
    k = np.arange(1, n_points + 1, dtype=np.float64)
    nodes = np.cos((2.0 * k - 1.0) * np.pi / (2.0 * n_points))
    return np.sort(0.5 * (nodes + 1.0)), None


_POINT_BACKENDS: Dict[str, Callable[[int], Tuple[np.ndarray, np.ndarray | None]]] = {
    'linear': linear_points,
    'gaussian_legendre': gaussian_legendre_points,
    'gauss_hermite': gauss_hermite_points,
    'gauss_laguerre': gauss_laguerre_points,
    'lobatto': lobatto_points,
    'chebyshev': chebyshev_points,
}


def interpolation_points(
        n_points: int,
        method: str = 'linear',
) -> Tuple[np.ndarray, np.ndarray | None]:
    """Return interpolation parameters and optional quadrature weights.

    Args:
        n_points: Number of points.
        method: One of ``linear``, ``gaussian_legendre``, ``gauss_hermite``,
            ``gauss_laguerre``, ``lobatto``, or ``chebyshev``. Matching is
            case-insensitive.

    Returns:
        Ascending parameters on ``[0, 1]`` and the method's weights, or
        ``None`` when the method does not define ordinary integration weights.

    Raises:
        TypeError: If ``method`` is not a string.
        ValueError: If the method is unknown or the point count is invalid.
    """
    if not isinstance(method, str):
        raise TypeError(f'`method` must be a string, but got {type(method)}.')
    normalized = method.strip().lower().replace('-', '_')
    if normalized not in _POINT_BACKENDS:
        raise ValueError(
            f'Unknown interpolation method {method!r}. '
            f'Supported methods are {tuple(_POINT_BACKENDS)}.'
        )
    return _POINT_BACKENDS[normalized](n_points)


def coords_interpolation(
        coords1: np.ndarray | List,
        coords2: np.ndarray | List,
        points: np.ndarray | List,
) -> np.ndarray:
    """Interpolate coordinates on the straight segment between two structures.

    Args:
        coords1: Coordinates of the first structure, shape ``(n_atom, n_dim)``.
        coords2: Coordinates of the second structure, shape ``(n_atom, n_dim)``.
        points: Interpolation parameters on ``[0, 1]``, shape ``(n_points,)``.

    Returns:
        Interpolated coordinates with shape ``(n_points, n_atom, n_dim)``.

    Raises:
        TypeError: If the coordinate inputs are not arrays or sequences.
        ValueError: If shapes disagree or the parameters are outside ``[0, 1]``.
    """
    if isinstance(coords1, (list, tuple)):
        coords1 = np.asarray(coords1, dtype=np.float32)
    elif not isinstance(coords1, np.ndarray):
        raise TypeError(f'Invalid type of `coords1`: {type(coords1)}.')
    if isinstance(coords2, (list, tuple)):
        coords2 = np.asarray(coords2, dtype=np.float32)
    elif not isinstance(coords2, np.ndarray):
        raise TypeError(f'Invalid type of `coords2`: {type(coords2)}.')
    if coords1.ndim != 2 or coords2.ndim != 2 or coords1.shape != coords2.shape:
        raise ValueError(
            f'`coords1` and `coords2` must have the same two-dimensional '
            f'shape, but got {coords1.shape} and {coords2.shape}.'
        )
    points = np.asarray(points, dtype=np.float64).reshape(-1)
    if points.size == 0 or np.any(points < 0.0) or np.any(points > 1.0):
        raise ValueError('`points` must be non-empty and lie in [0, 1].')
    return coords1[None, :, :] + points[:, None, None] * (coords2 - coords1)[None, :, :]


def coords_interpolation_tens(
        coords1: th.Tensor,
        coords2: th.Tensor,
        points: th.Tensor | np.ndarray | List,
        atom_mask: th.Tensor | np.ndarray | None = None,
) -> th.Tensor:
    """Tensor version of :func:`coords_interpolation`.

    Args:
        coords1: Coordinates of the first structure, shape ``(n_atom, n_dim)``.
        coords2: Coordinates of the second structure, shape ``(n_atom, n_dim)``.
        points: Interpolation parameters on ``[0, 1]``, shape ``(n_points,)``.
        atom_mask: Optional mask with shape ``(n_atom, n_dim)``. One means free
            and zero means fixed.

    Returns:
        Interpolated coordinates with shape ``(n_points, n_atom, n_dim)``.

    Raises:
        TypeError: If the coordinate or mask types are unsupported.
        ValueError: If shapes disagree or the parameters are outside ``[0, 1]``.
    """
    if not isinstance(coords1, th.Tensor) or not isinstance(coords2, th.Tensor):
        raise TypeError('`coords1` and `coords2` must be torch.Tensor instances.')
    if coords1.ndim != 2 or coords2.ndim != 2 or coords1.shape != coords2.shape:
        raise ValueError(
            f'`coords1` and `coords2` must have the same two-dimensional '
            f'shape, but got {coords1.shape} and {coords2.shape}.'
        )
    points = th.as_tensor(
        points, device=coords1.device, dtype=coords1.dtype
    ).reshape(-1)
    if points.numel() == 0 or bool(th.any(points < 0.0)) or bool(th.any(points > 1.0)):
        raise ValueError('`points` must be non-empty and lie in [0, 1].')
    if atom_mask is None:
        atom_mask = th.ones_like(coords1)[None, :, :]
    elif isinstance(atom_mask, (th.Tensor, np.ndarray)):
        if atom_mask.shape != coords1.shape:
            raise TypeError(
                f'Invalid shape of `atom_mask`: {atom_mask.shape}. It should '
                f'be the same as `coords1`: {coords1.shape}.'
            )
        atom_mask = th.as_tensor(
            atom_mask, device=coords1.device, dtype=coords1.dtype
        )[None, :, :]
    else:
        raise TypeError(f'Invalid type of `atom_mask`: {type(atom_mask)}.')
    return (
        coords1[None, :, :]
        + points[:, None, None] * (coords2 - coords1)[None, :, :] * atom_mask
    )

