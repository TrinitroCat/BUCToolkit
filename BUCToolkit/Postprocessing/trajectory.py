#  Copyright (c) 2026.7.20, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: trajectory.py
#  Environment: Python 3.12
"""Shared access to named molecular-dynamics trajectory columns."""

from __future__ import annotations

from os import PathLike
from typing import Any, Dict, Iterator, List, Tuple

import numpy as np

from BUCToolkit.BatchStructures import read_dump_segments
from BUCToolkit.BatchStructures.StructuresIO import _split_dump_columns
from BUCToolkit.utils._Element_info import N_MASS


def _require_segment_columns(segment: Dict[str, Any], *names: str) -> None:
    """Require named dynamic columns in one trajectory segment.

    Args:
        segment: Per-segment data mapping returned by :class:`MDTrajectory`.
        *names: Column names required by a calculation.

    Raises:
        ValueError: If one or more requested columns were not dumped.
    """
    columns = segment['columns']
    missing = [name for name in names if name not in columns]
    if missing:
        raise ValueError(
            f'Trajectory segment does not contain columns {missing}. '
            f'Available columns are {list(columns)}.'
        )


def _segment_frame_indices(
        segment: Dict[str, Any],
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
) -> np.ndarray:
    """Return validated dumped-frame indices for one trajectory segment.

    Args:
        segment: Per-segment data mapping returned by :class:`MDTrajectory`.
        start: First dumped frame included.
        stop: Exclusive final dumped frame, or ``None``.
        stride: Positive dumped-frame stride.

    Returns:
        One-dimensional array of selected frame indices.

    Raises:
        TypeError: If ``start``, ``stop``, or ``stride`` has an invalid type.
        ValueError: If ``stride`` is non-positive or the window is empty.
    """
    if not isinstance(start, int):
        raise TypeError(f'`start` must be int, but got {type(start)}.')
    if stop is not None and not isinstance(stop, int):
        raise TypeError(f'`stop` must be int or None, but got {type(stop)}.')
    if not isinstance(stride, int):
        raise TypeError(f'`stride` must be int, but got {type(stride)}.')
    if stride <= 0:
        raise ValueError(f'`stride` must be positive, but got {stride}.')
    n_frames = segment['n_frames']
    indices = np.arange(n_frames, dtype=np.int64)[slice(start, stop, stride)]
    if indices.size == 0:
        raise ValueError(
            f'The requested frame window start={start}, stop={stop}, '
            f'stride={stride} is empty for {n_frames} frames.'
        )
    return indices


def _segment_by_image(
        segment: Dict[str, Any],
        name: str,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
) -> Tuple[np.ndarray, ...]:
    """Return one stacked trajectory array per image for one segment.

    Args:
        segment: Per-segment data mapping returned by :class:`MDTrajectory`.
        name: Dynamic column name, such as ``'X'``, ``'V'``, or ``'Fc'``.
        start: First dumped frame included in the result.
        stop: Exclusive final dumped frame, or ``None``.
        stride: Positive dumped-frame stride.

    Returns:
        Tuple of length ``segment['n_images']``. Each element is a NumPy array
        whose leading dimension is the selected frame count.

    Raises:
        ValueError: If the column is missing or values belonging to one image
            do not have a consistent shape across frames.
    """
    _require_segment_columns(segment, name)
    frame_indices = _segment_frame_indices(segment, start, stop, stride)
    flat_values = segment['columns'][name]
    n_images = segment['n_images']
    out = []
    for image_index in range(n_images):
        values = [
            np.asarray(flat_values[frame * n_images + image_index])
            for frame in frame_indices
        ]
        try:
            out.append(np.stack(values, axis=0))
        except ValueError as error:
            shapes = [value.shape for value in values]
            raise ValueError(
                f'Column {name!r}, image {image_index} changes shape '
                f'across frames: {shapes}.'
            ) from error
    return tuple(out)


def _segment_stack(
        segment: Dict[str, Any],
        name: str,
        start: int = 0,
        stop: int | None = None,
        stride: int = 1,
) -> np.ndarray:
    """Return a regular frame-major array for one trajectory segment.

    Args:
        segment: Per-segment data mapping returned by :class:`MDTrajectory`.
        name: Dynamic column name.
        start: First dumped frame included.
        stop: Exclusive final dumped frame, or ``None``.
        stride: Positive dumped-frame stride.

    Returns:
        Array with shape ``(frame, image, ...)``.

    Raises:
        ValueError: If images have different trailing shapes.
    """
    by_image = _segment_by_image(segment, name, start, stop, stride)
    try:
        return np.stack(by_image, axis=1)
    except ValueError as error:
        shapes = [value.shape for value in by_image]
        raise ValueError(
            f'Column {name!r} cannot form a regular batch because image '
            f'trajectories have shapes {shapes}. Use per-image access instead.'
        ) from error


class MDTrajectory:
    """Load and organize named BUCToolkit MD binary trajectory segments.

    A dump file contains one or more independent header/data segments, one
    for every batch/run appended to the file. This class reads every segment
    with its own static metadata instead of merging segments. Dynamic arrays
    are ordered as ``segment/cycle/image``: within one segment, the order is
    ``frame0/image0, frame0/image1, ..., frame1/image0, ...``.

    Args:
        path: Binary trajectory written by a BUCToolkit MD runner.
        indices: Frame selection forwarded to :func:`read_dump_segments`. A
            negative integer loads every dumped frame. Lists and slices are
            applied independently to every dynamic group in the file.
        is_copy: Whether arrays are copied out of the underlying mmap. The
            default is strongly recommended because calculators retain the
            arrays after the reader has closed the file.

    Attributes:
        path: Original trajectory path.
        segments: Tuple of per-segment plain dictionaries in file order. Each
            segment exposes ``header``, split ``columns``, ``n_images``,
            ``n_frames``, per-image ``atomic_numbers``, and per-image
            ``masses``.

    Note:
        The legacy single-segment attributes and methods remain available.
        For a multi-segment file they return a tuple aligned with
        :attr:`segments`; use the segment dictionaries for per-batch access.
    """

    def __init__(
            self,
            path: str | PathLike[str],
            indices: List[int] | slice | int = -1,
            is_copy: bool = True,
    ) -> None:
        self.path = str(path)
        raw_segments = read_dump_segments(
            self.path, indices=indices, is_copy=is_copy
        )
        if not raw_segments:
            raise ValueError(
                f'No trajectory segments were found in {self.path!r}.'
            )
        segments = []
        for raw_segment in raw_segments:
            header = raw_segment['header']
            columns, n_frames = _split_dump_columns(header, raw_segment['data'])
            n_images = self._infer_n_images(header)
            atomic_numbers = self._split_atomic_numbers(header)
            masses = tuple(
                np.asarray(
                    [N_MASS[int(number)] for number in numbers],
                    dtype=np.float64,
                )
                for numbers in atomic_numbers
            )
            segments.append({
                'header': header,
                'columns': columns,
                'n_images': n_images,
                'n_frames': n_frames,
                'atomic_numbers': atomic_numbers,
                'masses': masses,
            })
        self._segments = tuple(segments)

    @staticmethod
    def _infer_n_images(header: Dict[str, np.ndarray]) -> int:
        """Infer the real batch size from the static trajectory header."""
        if 'batch_indices' in header:
            n_images = len(np.asarray(header['batch_indices']).reshape(-1))
        else:
            atomic_numbers = np.asarray(header['atomic_numbers'])
            n_images = 1 if atomic_numbers.ndim == 1 else atomic_numbers.shape[0]
        if n_images <= 0:
            raise ValueError(f'Invalid trajectory batch/image count {n_images}.')
        return int(n_images)

    @staticmethod
    def _split_atomic_numbers(header: Dict[str, np.ndarray]) -> Tuple[np.ndarray, ...]:
        """Return one one-dimensional atomic-number array per image."""
        atomic_numbers = np.asarray(header['atomic_numbers'])
        if 'batch_indices' in header:
            counts = np.asarray(header['batch_indices'], dtype=np.int64).reshape(-1)
            split_points = np.cumsum(counts)[:-1]
            return tuple(np.split(atomic_numbers.reshape(-1), split_points))
        if atomic_numbers.ndim == 1:
            return (atomic_numbers.reshape(-1),)
        return tuple(np.asarray(row).reshape(-1) for row in atomic_numbers)

    @property
    def segments(self) -> Tuple[Dict[str, Any], ...]:
        """Per-segment data dictionaries ordered as stored in the file."""
        return self._segments

    def __len__(self) -> int:
        """Return the number of independent trajectory segments."""
        return len(self._segments)

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        """Iterate over per-segment data dictionaries in file order."""
        return iter(self._segments)

    @property
    def columns(self) -> Dict[str, List] | Tuple[Dict[str, List], ...]:
        """Mapping of dynamic column names to cycle-major per-image values."""
        values = tuple(segment['columns'] for segment in self._segments)
        return values[0] if len(values) == 1 else values

    @property
    def available_columns(self) -> Tuple[str, ...] | Tuple[Tuple[str, ...], ...]:
        """Names of all dynamic quantities available to calculators."""
        values = tuple(tuple(segment['columns']) for segment in self._segments)
        return values[0] if len(values) == 1 else values

    @property
    def atomic_numbers(
            self,
    ) -> Tuple[np.ndarray, ...] | Tuple[Tuple[np.ndarray, ...], ...]:
        """Atomic numbers for every image, returned as independent copies.

        Returns:
            Per-image atomic-number arrays for a single segment, or a tuple
            aligned with :attr:`segments` for a multi-segment file.
        """
        values = tuple(
            tuple(numbers.copy() for numbers in segment['atomic_numbers'])
            for segment in self._segments
        )
        return values[0] if len(values) == 1 else values

    @property
    def masses(
            self,
    ) -> Tuple[np.ndarray, ...] | Tuple[Tuple[np.ndarray, ...], ...]:
        """Atomic masses in amu for every image.

        Returns:
            Per-image mass arrays for a single segment, or a tuple aligned with
            :attr:`segments` for a multi-segment file.
        """
        values = tuple(segment['masses'] for segment in self._segments)
        return values[0] if len(values) == 1 else values

    @property
    def n_images(self) -> int | Tuple[int, ...]:
        """Number of structures/images in one dumped frame."""
        values = tuple(segment['n_images'] for segment in self._segments)
        return values[0] if len(values) == 1 else values

    @property
    def n_frames(self) -> int | Tuple[int, ...]:
        """Number of dumped frames."""
        values = tuple(segment['n_frames'] for segment in self._segments)
        return values[0] if len(values) == 1 else values

    def require_columns(self, *names: str) -> None:
        """Require named dynamic columns to exist.

        Args:
            *names: Column names required by a calculation.

        Raises:
            ValueError: If one or more requested columns were not dumped.
        """
        for segment in self._segments:
            _require_segment_columns(segment, *names)

    def frame_indices(
            self,
            start: int = 0,
            stop: int | None = None,
            stride: int = 1,
    ) -> np.ndarray | Tuple[np.ndarray, ...]:
        """Return validated dumped-frame indices for a calculation window.

        Args:
            start: First dumped frame included.
            stop: Exclusive final dumped frame, or ``None``.
            stride: Positive dumped-frame stride.

        Returns:
            Selected indices for a single segment, or a tuple of index arrays
            aligned with :attr:`segments` for a multi-segment file.

        Raises:
            TypeError: If ``start``, ``stop``, or ``stride`` has an invalid
                type.
            ValueError: If ``stride`` is non-positive or the window is empty.
        """
        values = tuple(
            _segment_frame_indices(segment, start, stop, stride)
            for segment in self._segments
        )
        return values[0] if len(values) == 1 else values

    def by_image(
            self,
            name: str,
            start: int = 0,
            stop: int | None = None,
            stride: int = 1,
    ) -> Tuple[np.ndarray, ...] | Tuple[Tuple[np.ndarray, ...], ...]:
        """Return one stacked trajectory array per batch image.

        Args:
            name: Dynamic column name, such as ``'X'``, ``'V'``, or ``'Fc'``.
            start: First dumped frame included in the result.
            stop: Exclusive final dumped frame, or ``None``.
            stride: Positive dumped-frame stride.

        Returns:
            For a single segment, a tuple of length ``n_images`` containing
            one stacked trajectory per image. For a multi-segment file, a
            tuple aligned with :attr:`segments` containing those per-segment
            results.

        Raises:
            ValueError: If the column is missing or values belonging to one
                image do not have a consistent shape across frames.
        """
        values = tuple(
            _segment_by_image(segment, name, start, stop, stride)
            for segment in self._segments
        )
        return values[0] if len(values) == 1 else values

    def stack(
            self,
            name: str,
            start: int = 0,
            stop: int | None = None,
            stride: int = 1,
    ) -> np.ndarray | Tuple[np.ndarray, ...]:
        """Return a regular frame-major array ``(frame, image, ...)``.

        Args:
            name: Dynamic column name.
            start: First dumped frame included.
            stop: Exclusive final dumped frame, or ``None``.
            stride: Positive dumped-frame stride.

        Returns:
            Regular frame-major array for a single segment, or a tuple aligned
            with :attr:`segments` for a multi-segment file.

        Raises:
            ValueError: If images have different trailing shapes.
        """
        values = tuple(
            _segment_stack(segment, name, start, stop, stride)
            for segment in self._segments
        )
        return values[0] if len(values) == 1 else values


def as_md_trajectory(source: MDTrajectory | str | PathLike[str]) -> MDTrajectory:
    """Normalize a trajectory path or existing :class:`MDTrajectory`.

    Args:
        source: Trajectory path or loaded :class:`MDTrajectory`.

    Returns:
        The provided :class:`MDTrajectory` or a newly loaded one.
    """
    if isinstance(source, MDTrajectory):
        return source
    return MDTrajectory(source)


__all__ = ['MDTrajectory', 'as_md_trajectory']
