#  Copyright (c) 2026.12.29, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.0
#  File: ArrayCompressor/__init__.py
#  Environment: Python 3.12
"""Array compressor plugins for compressed trajectory dumps.

This package holds the compression half of the compressed-dump design: the
:class:`BaseArrayCompressor` protocol, the reserved structural tag, and the
concrete compressors.  It performs array-to-bytes transformation only -- no
file handles, threads, or staging logic live here; those belong to
``CompressedStructuresIO``, which routes blocks to compressors by tag.

Adding a compressor: subclass :class:`BaseArrayCompressor` with a unique
4-byte ``tag``, implement ``compress``/``decompress``, and pass instances
through ``compressed_dumper(..., compressor=...)`` /
``CompressedArrayDumper(..., compressor=...)`` or the ``set_compressor`` /
``set_compressors`` methods, and ``CompressedDumpReader(..., compressors=
{tag: obj})`` on the read side -- no IO-layer change required.
"""

from .base import (
    COMPRESSOR_TAG_RAW,
    BaseArrayCompressor,
    validate_compressor,
)
from .numpy_dod import (
    COMPRESSOR_TAG_NDOD,
    DOD_OFFSET_TRIGGER_SPAN,
    DOD_SPIKE_LIMIT,
    NumpyDodCompressor,
)

__all__ = [
    'COMPRESSOR_TAG_RAW',
    'COMPRESSOR_TAG_NDOD',
    'DOD_SPIKE_LIMIT',
    'DOD_OFFSET_TRIGGER_SPAN',
    'BaseArrayCompressor',
    'NumpyDodCompressor',
    'validate_compressor',
]