#  Copyright (c) 2024-2026.12.11, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: image_data_loader.py
#  Environment: Python 3.12
"""Data loader for explicit :class:`ImageData` image sets.

The loader is a plain consumer: it validates that the dataset provides
``ImageData`` objects and yields one image set per iteration. It deliberately
does not know ``N_IMAGES``, interpolation methods, collective variables, or the
motion scheme; producing those image sets is the responsibility of the caller
(see ``make_blue_moon_points`` and related helpers).
"""

from typing import Any, Self

import torch as th

from .image_data import ImageData


class ImageDataLoader:
    """Iterate over pre-built :class:`ImageData` image sets.

    Args:
        data: Dataset mapping that must contain ``{'data': [ImageData, ...]}``.
        batch_size: Outer sample batch size. The engine consumes one image set
            at a time, so it must be ``1``.
        device: Device to which every yielded image set is moved.
        **kwargs: Ignored compatibility keyword arguments.

    Raises:
        TypeError: If ``data`` is not a mapping, the ``data`` entry is not a
            sequence, or an item is not an :class:`ImageData`.
        ValueError: If the entry is empty, or ``batch_size`` is not ``1``.
    """

    _LOADER_TYPE = 'IMAGES'

    def __init__(
            self,
            data: Any,
            batch_size: int = 1,
            device: str | th.device = 'cpu',
            **kwargs,
    ) -> None:
        if not isinstance(data, dict):
            raise TypeError(
                f'`data` must be a dict, but got {type(data)}.'
            )
        if 'data' not in data:
            raise ValueError(
                "`data` must contain the key `data`: {'data': [ImageData, ...]}."
            )
        items = data['data']
        if not isinstance(items, (list, tuple)):
            raise TypeError(
                f'`data["data"]` must be a list or tuple, but got {type(items)}.'
            )
        if len(items) == 0:
            raise ValueError('`data["data"]` must contain at least one ImageData.')
        for index, item in enumerate(items):
            if not isinstance(item, ImageData):
                raise TypeError(
                    f'`data["data"][{index}]` must be an ImageData, but got '
                    f'{type(item)}.'
                )
        if isinstance(batch_size, bool) or not isinstance(batch_size, int):
            raise TypeError(
                f'`batch_size` must be an integer, but got {type(batch_size)}.'
            )
        if batch_size != 1:
            raise ValueError(
                '`ImageDataLoader` consumes one image set at a time, so '
                f'`batch_size` must be 1, but got {batch_size}.'
            )
        self.data = list(items)
        self.device = th.device(device)
        self._index = 0

    def __iter__(self) -> Self:
        self._index = 0
        return self

    def __next__(self) -> ImageData:
        if self._index >= len(self.data):
            raise StopIteration
        item = self.data[self._index]
        self._index += 1
        return item.to(self.device)

    def __len__(self) -> int:
        return len(self.data)


__all__ = ['ImageDataLoader']
