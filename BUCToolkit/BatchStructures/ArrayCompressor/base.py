#  Copyright (c) 2026.12.29, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.0
#  File: ArrayCompressor/base.py
#  Environment: Python 3.12
"""Abstract base protocol for trajectory column compressors.

A compressor turns one block of a float32 column time series into payload
bytes (``compress``) and back into flat float32 values (``decompress``).
This module fixes only that contract plus the reserved structural tag; every
compression strategy lives in a concrete subclass.  The IO layer
(``CompressedStructuresIO``) accepts subclass instances through
``compressed_dumper``/``CompressedArrayDumper`` (write side, replaceable via
``set_compressor``) and the ``compressors`` mapping or ``set_compressors`` of
``CompressedDumpReader`` (read side), so new compressors plug in without
touching IO code.
"""

from abc import ABC, abstractmethod
from typing import Any

import numpy as np

# The tag of the structural passthrough route: non-float32 columns and blocks
# too short for the codecs are stored as-is under this tag.  It is reserved:
# validate_compressor rejects it for custom compressors.
COMPRESSOR_TAG_RAW: bytes = b'RAW\x00'


class BaseArrayCompressor(ABC):
    """Protocol shared by all array compressors.

    Attributes:
        tag: Unique 4-byte identifier stamped into every payload this
            compressor writes; readers route payloads back to the matching
            decompressor through it.

    Note:
        Subclasses must set ``tag`` to a unique 4-byte ``bytes`` value other
        than :data:`COMPRESSOR_TAG_RAW` and implement both abstract methods.
        ``validate_compressor`` enforces this at the IO boundary, so a
        malformed compressor fails loudly at dumper construction instead of
        at first write.
    """

    tag: bytes

    @abstractmethod
    def compress(self, arr2d: np.ndarray) -> bytes:
        """Compress one block of a column time series into payload bytes.

        Args:
            arr2d: Array of shape ``(n_cycles, ...)``, ``n_cycles >= 3``,
                dtype float32, all values finite.

        Returns:
            Self-describing payload bytes.

        Note:
            Implementations document their own exactness contract in their
            class docstring; the IO layer treats the payload as opaque.
        """

    @abstractmethod
    def decompress(
            self,
            payload: bytes | memoryview,
            n_cycles: int,
            n_values: int,
    ) -> np.ndarray:
        """Reconstruct one compressed payload into flat float32 values.

        Args:
            payload: Payload bytes produced by :meth:`compress` (bytes or a
                buffer view).
            n_cycles: Cycle count of the block (>= 3).
            n_values: Total element count ``n_cycles * n_cols`` of the block.

        Returns:
            Flat float32 array of length ``n_values``, C-order over
            ``(n_cycles, n_cols)``.
        """


def validate_compressor(compressor: Any) -> None:
    """Validate a compressor against the base-class protocol.

    Args:
        compressor: Candidate compressor object.

    Returns:
        None.

    Raises:
        TypeError: If the object is not a :class:`BaseArrayCompressor`
            instance, its ``tag`` is not 4-byte ``bytes``, or a protocol
            method is not callable.
        ValueError: If the tag is the reserved structural passthrough tag.
    """
    if not isinstance(compressor, BaseArrayCompressor):
        raise TypeError(
            f'A compressor must be a BaseArrayCompressor instance, '
            f'got {type(compressor).__name__}.'
        )
    tag = getattr(compressor, 'tag', None)
    if not isinstance(tag, bytes) or len(tag) != 4:
        raise TypeError(f'A compressor tag must be 4-byte bytes, got {tag!r}.')
    if tag == COMPRESSOR_TAG_RAW:
        raise ValueError(
            f'The tag {COMPRESSOR_TAG_RAW!r} is reserved for structural passthrough columns.'
        )
    for member_name in ('compress', 'decompress'):
        if not callable(getattr(compressor, member_name, None)):
            raise TypeError(f'A compressor must provide a callable `{member_name}`.')