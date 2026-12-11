#  Copyright (c) 2024-2026.12.12, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: _custom_images.py
#  Environment: Python 3.12
"""Assembly helpers for the CLI explicit-image batches."""

from __future__ import annotations

import numbers
import warnings
from typing import Any, Callable, Dict, List, Sequence

from BUCToolkit.api.DataLoaders.make_images import make_custom_images


def _is_real_number(value: Any) -> bool:
    """Return whether ``value`` is a real scalar (booleans excluded)."""
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _classify_weights(
        weights: Any,
        n_paths: int,
) -> tuple[str, List[float] | List[List[float]] | None]:
    """Classify ``IMAGES_WEIGHTS`` as none, flat, or nested.

    Args:
        weights: Raw ``IMAGES_WEIGHTS`` value.
        n_paths: Number of ``IMAGES_DATA_PATH_LIST`` entries.

    Returns:
        ``('none', None)``, ``('flat', [w, ...])``, or
        ``('nested', [[w, ...], ...])``.

    Raises:
        TypeError: If ``weights`` is not a list or tuple.
        ValueError: If it is empty, mixes scalars and lists, or a nested list
            does not have one entry per batch path.
    """
    if weights is None:
        return 'none', None
    if not isinstance(weights, (list, tuple)):
        raise TypeError(
            f'`IMAGES_WEIGHTS` must be a list, but got {type(weights)}.'
        )
    if len(weights) == 0:
        raise ValueError('`IMAGES_WEIGHTS` must not be empty.')
    if all(_is_real_number(value) for value in weights):
        return 'flat', [float(value) for value in weights]
    if all(isinstance(value, (list, tuple)) for value in weights):
        nested = [list(value) for value in weights]
        if len(nested) != n_paths:
            raise ValueError(
                '`IMAGES_WEIGHTS` has '
                f'{len(nested)} nested entries, but `IMAGES_DATA_PATH_LIST` '
                f'has {n_paths} entries.'
            )
        return 'nested', nested
    raise ValueError(
        '`IMAGES_WEIGHTS` must contain either all scalars (flat) or all '
        'lists (nested), but got a mixture.'
    )


def assemble_custom_batches(
        paths: Sequence[str],
        read_items: Callable[[str], List[Any]],
        weights: Any = None,
) -> Dict[str, List[Any]]:
    """Read every custom batch path and build one ``ImageData`` per batch.

    Each path is one batch. A batch is skipped with a warning, and the next
    path is still processed, when it cannot be read, contains no structures,
    has inconsistent atom counts, has a weight count that does not match its
    structure count, or has a different number of images than the first
    accepted batch.

    Args:
        paths: One batch path per entry.
        read_items: Callable returning the list of structures for one path.
        weights: ``None``, a flat weight list reused for every batch, or a
            nested list with one weight list per batch.

    Returns:
        ``{'data': [ImageData, ...]}`` with the accepted batches in input
        order.

    Raises:
        ValueError: If ``paths`` is empty, the weight specification is
            malformed, or no batch survives validation.
        TypeError: If ``paths`` or ``read_items`` has an unsupported type.
    """
    if not isinstance(paths, (list, tuple)):
        raise TypeError(f'`IMAGES_DATA_PATH_LIST` must be a list, but got {type(paths)}.')
    if len(paths) == 0:
        raise ValueError('`IMAGES_DATA_PATH_LIST` must not be empty.')
    if not callable(read_items):
        raise TypeError('`read_items` must be callable.')
    mode, parsed_weights = _classify_weights(weights, len(paths))

    images: List[Any] = []
    accepted_batch_size = None
    for index, path in enumerate(paths):
        try:
            items = read_items(path)
        except Exception as error:
            warnings.warn(
                f'Custom image batch {index} ({path!r}) could not be read and '
                f'is skipped: {error}',
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        if not isinstance(items, (list, tuple)) or len(items) == 0:
            warnings.warn(
                f'Custom image batch {index} ({path!r}) contains no structures '
                'and is skipped.',
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        batch_size = len(items)
        if accepted_batch_size is not None and batch_size != accepted_batch_size:
            warnings.warn(
                f'Custom image batch {index} ({path!r}) has {batch_size} '
                f'structures, but the first accepted batch has '
                f'{accepted_batch_size}; it is skipped.',
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        if mode == 'flat':
            batch_weights = parsed_weights
        elif mode == 'nested':
            batch_weights = parsed_weights[index]
        else:
            batch_weights = None
        if batch_weights is not None and len(batch_weights) != batch_size:
            warnings.warn(
                f'Custom image batch {index} ({path!r}) has {batch_size} '
                f'structures but {len(batch_weights)} weights; it is skipped.',
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        try:
            image = make_custom_images(items, batch_weights)['data'][0]
        except Exception as error:
            warnings.warn(
                f'Custom image batch {index} ({path!r}) failed validation and '
                f'is skipped: {error}',
                RuntimeWarning,
                stacklevel=2,
            )
            continue
        images.append(image)
        if accepted_batch_size is None:
            accepted_batch_size = batch_size

    if len(images) == 0:
        raise ValueError(
            'No valid custom image batches remain after validation.'
        )
    return {'data': images}


__all__ = ['assemble_custom_batches']
