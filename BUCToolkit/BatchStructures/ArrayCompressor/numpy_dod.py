#  Copyright (c) 2026.12.29, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.0
#  File: ArrayCompressor/numpy_dod.py
#  Environment: Python 3.12
"""Built-in NDOD codec for float32 trajectory column blocks.

This module provides :class:`NumpyDodCompressor`, the built-in compressor of
the ``ArrayCompressor`` package, implementing the :class:`BaseArrayCompressor`
protocol from ``.base``.  It performs array-to-bytes transformation only -- no
file handles, threads, or staging logic live here; those belong to
``CompressedStructuresIO``, which routes blocks to compressors by tag.

The codec stores second differences of exponent-aligned int64 quanta plus two
exact seed cycles, packed at the block's maximum bit width.  Its contract is
dual-track and documented on the class: columns whose exponent span fits
``DOD_OFFSET_TRIGGER_SPAN`` round-trip bit-for-bit; deeper-tailed columns are
offset-encoded (shifted onto a power-of-two grid recorded in the payload) and
round-trip within an eps-level round-off bound, which keeps zero-crossing
columns at the same compression level as smooth ones instead of paying a bit
width for their full tail depth.

Note:
    All NumPy arithmetic in this module carries explicit scalar dtypes:
    NumPy 1.x value-based promotion can silently change result dtypes (a
    uint8 array times an int64 scalar yields the smallest unsigned type
    holding the scalar, and a uint64 result added to an int64 accumulator
    promotes to float64), so no operation here relies on automatic
    promotion.  Array workloads likewise build each result into a
    preallocated destination and mutate it in place (``out=`` arguments and
    in-place operators), so no unnecessary copy or temporary peak appears.
"""
import math

import numpy as np

from .base import BaseArrayCompressor

COMPRESSOR_TAG_NDOD: bytes = b'NDOD'
# DOD_SPIKE_LIMIT bounds how far the peak exponent may sit above the median
# exponent before the block is rejected as corrupted: a legitimate column
# stays within a few binary orders of its median, while corruption spikes
# (e.g. 1e30 among ~10.0 values) sit tens of orders above it.
DOD_SPIKE_LIMIT: int = 36
# DOD_OFFSET_TRIGGER_SPAN is the exponent span (max minus min biased exponent
# over normal non-zero values) above which a block is offset-encoded.  Typical
# smooth columns (coordinates, energies) span a few bits and stay exact; deep-
# tailed columns (zero-crossing velocities, wide coordinate ranges) shift onto
# a power-of-two grid.  The exact path therefore runs with span <= 8, keeping
# quanta below 2**32 and second differences below 2**34 -- far inside int64 --
# and never needs to drop values.
DOD_OFFSET_TRIGGER_SPAN: int = 8
_NDOD_FORMAT_VERSION: int = 2
# Sentinel for "no offset" in the payload's signed offset-exponent byte; the
# valid encoded range is [-126, 127], so -128 cannot collide with a real C.
_OFFSET_EXP_NONE: int = -128


class NumpyDodCompressor(BaseArrayCompressor):
    r"""
    Bit-exact-or-eps-quantized NumPy compressor for float32 column time
    series (tag NDOD), implementing :class:`BaseArrayCompressor`.

    The codec stores, per block and per float32 column: two exact seed cycles
    (raw float32 bytes) plus second differences
    (``d2[n] = q[n] - 2q[n-1] + q[n-2]``) of exponent-aligned int64 quanta,
    packed at the block's maximum bit width via :func:`numpy.packbits`.  Every
    arithmetic step is exact integer or exact power-of-two float arithmetic
    within the budgets documented below.

    Exactness contract -- dual track (project decision, 2026.12):

    * Normal non-zero values whose biased-exponent span (max minus min) fits
      ``DOD_OFFSET_TRIGGER_SPAN`` round-trip **bit-for-bit**: no cutoff, no
      quantization, no offset.
    * Wider spans (deep-tailed columns such as zero-crossing velocities) are
      **offset-encoded**: the block is shifted by ``C = 2**offset_exp`` (the
      smallest power of two >= 2*peak, stored in the payload as a signed byte)
      before quantization.  The float32 cast of the shifted values is the sole
      rounding point, so the round-trip error is bounded by the C-grid
      round-off: <= ``ulp(C)/2`` <= ~2 eps*peak.  The shifted span collapses
      to ~1-2 bits, so the quantum scale no longer pays for the deep tail and
      such columns reach the same compression level as smooth ones.
    * NaN / Inf, non-zero denormals, a peak exponent deviating from the median
      by more than ``DOD_SPIKE_LIMIT`` (a corruption spike, not physics), a
      peak too large for offset encoding, or a packed bit width reaching 63
      raise :class:`ValueError` with diagnostics.
    * Negative zero normalizes to positive zero (numerically equivalent; the
      bit pattern is not preserved).

    Coverage: float32 only.  The dumper routes float64, integer, bool, and
    unicode columns to the structural ``RAW`` tag; the codec never sees them.

    Note:
        Payload layout (version 2): ``fmt(u8)`` e_floor(u8)`` b(u8)``
        offset_exp(i8, ``-128`` = no offset)`` seed0(k*4B)`` seed1(k*4B)``
        packed d2 bits (ceil(n_d2 * k * b / 8) bytes, C order, two's
        complement in b bits)``.  ``n_cycles`` and ``n_values`` are supplied
        by the caller from the block/group metadata, so the payload stays
        self-contained while the shape knowledge lives in the raw HEAD.

        Budgets: the exact path runs with span <= ``DOD_OFFSET_TRIGGER_SPAN``
        (8), keeping quanta below 2**32 and second differences below 2**34;
        the offset path collapses the span to ~1-2 bits.  Both stay far
        inside int64, and the bit-width-63 guard covers the residual erratic
        case.
    """

    tag: bytes = COMPRESSOR_TAG_NDOD

    def compress(self, arr2d: np.ndarray) -> bytes:
        """Compress one block of a float32 column time series.

        Args:
            arr2d: Array of shape ``(n_cycles, ...)``, ``n_cycles >= 3``,
                dtype float32, all values finite and normal (no denormals).

        Returns:
            Self-describing payload bytes (see the class docstring).

        Raises:
            ValueError: If the dtype/shape contract is violated, non-finite
                or denormal values are present, the peak exponent deviates
                from the median by more than ``DOD_SPIKE_LIMIT``, the peak is
                too large for offset encoding, or the packed bit width would
                reach 63.
        """
        arr = np.asarray(arr2d)
        if arr.dtype != np.float32:
            raise ValueError(
                f'NDOD covers float32 columns only, but got dtype {arr.dtype}. '
                'Non-float32 columns are stored raw by the dumper.'
            )
        if arr.ndim == 0 or arr.shape[0] < 3:
            raise ValueError(f'NDOD requires at least 3 cycles per block, got shape {arr.shape}.')
        if not np.all(np.isfinite(arr)):
            n_bad = int(np.count_nonzero(~np.isfinite(arr)))
            raise ValueError(
                f'NDOD refuses non-finite data: {n_bad} NaN/Inf samples in a block of shape {arr.shape}.'
            )
        flat = np.ascontiguousarray(arr).reshape(arr.shape[0], -1)
        n_cycles, n_cols = flat.shape

        bits = flat.view(np.int32)
        exps = bits & np.int32(0x7FFFFFFF)  # biased exponent of |value|; 0 for zero/denormal
        exps >>= np.int32(23)
        nonzero = flat != 0.0
        normal = exps > 0
        normal &= nonzero
        n_normal = int(np.count_nonzero(normal))
        # Section: denormal guard
        # A denormal in a trajectory column is corruption-class data; the old
        # zero-and-warn path is gone because the offset trigger now routes
        # every deep tail before exactness could demand a denormal grid.
        n_denormal = int(np.count_nonzero(nonzero & (exps == np.int32(0))))
        if n_denormal > 0:
            raise ValueError(
                f'NDOD refuses {n_denormal} non-zero denormal samples in a block of shape '
                f'{arr.shape}; denormals in trajectory columns indicate corrupted data.'
            )
        # Section: spike check (before offset selection so a spike cannot
        # contaminate the offset constant)
        if n_normal > 0:
            normal_exps = exps[normal]
            e_ref = int(np.median(normal_exps))
            e_max = int(normal_exps.max())
            e_min = int(normal_exps.min())
            del normal_exps
            if e_max - e_ref > DOD_SPIKE_LIMIT:
                flat_index = int(np.argmax(exps))
                row, col = divmod(flat_index, n_cols)
                raise ValueError(
                    f'NDOD: value {flat.flat[flat_index]!r} (exponent {int(exps.flat[flat_index])}) exceeds the '
                    f'median exponent {e_ref} by more than DOD_SPIKE_LIMIT={DOD_SPIKE_LIMIT} at row {row}, '
                    f'column {col}; the data is suspected corrupted.'
                )
        else:
            e_ref = 0
            e_max = 0
            e_min = 0
        # Section: offset selection for deep-tailed columns
        offset_exp = _OFFSET_EXP_NONE
        values = flat
        if (e_max - e_min) > DOD_OFFSET_TRIGGER_SPAN:
            # C is the smallest power of two >= 2*peak; math.frexp is exact,
            # unlike a float log2/ceil chain.  C in [2*peak, 4*peak) bounds
            # the quantization round-off at ulp(C)/2 <= ~2 eps*peak.
            peak = float(np.max(np.abs(flat)))
            mantissa, exponent_2 = math.frexp(2.0 * peak)
            offset_exp = exponent_2 - 1 if mantissa == 0.5 else exponent_2
            if offset_exp > 127:
                raise ValueError(
                    f'NDOD: column peak {peak!r} is too large for offset encoding '
                    f'(exponent span {e_max - e_min}, offset exponent {offset_exp}).'
                )
            # The shift is exact in float64; the float32 cast below is the
            # sole rounding point of the whole pipeline (error <= ulp(C)/2).
            shifted = flat.astype(np.float64)
            shifted += math.ldexp(1.0, offset_exp)
            values = shifted.astype(np.float32)
        # Section: exponent floor and quanta
        if offset_exp == _OFFSET_EXP_NONE:
            # Exact path: every normal non-zero value is retained, so the
            # floor is simply the minimum exponent over them.
            e_floor = e_min if n_normal > 0 else 1
        else:
            # Offset path: recompute exponents on the shifted values; their
            # span has collapsed to ~1-2 bits.
            shifted_exps = values.view(np.int32) & np.int32(0x7FFFFFFF)
            shifted_exps >>= np.int32(23)
            shifted_nonzero = values != 0.0
            shifted_normal = shifted_exps > 0
            shifted_normal &= shifted_nonzero
            n_shifted_normal = int(np.count_nonzero(shifted_normal))
            if n_shifted_normal > 0:
                e_floor = int(shifted_exps[shifted_normal].min())
            else:
                e_floor = 1
        # A float32 value equals M * 2**(biased_exp - 150) with an integer
        # M < 2**24; shifting by 150 - e_floor makes every retained value an
        # exact int64 multiple of the alignment quantum 2**(e_floor - 150).
        quanta = values.astype(np.float64)
        np.ldexp(quanta, 150 - e_floor, out=quanta)
        quanta = quanta.astype(np.int64)
        # d2 = q[n] - 2q[n-1] + q[n-2]: one destination allocation plus two
        # in-place subtractions, so no scalar-multiple temporary appears.
        d2 = quanta[2:] + quanta[:-2]
        d2 -= quanta[1:-1]
        d2 -= quanta[1:-1]
        # quanta is dead after d2; freeing it here bounds the packing peak.
        del quanta

        max_abs = max(abs(int(d2.min())), abs(int(d2.max()))) if d2.size > 0 else 0
        bit_width = max(1, (2 * max_abs).bit_length()) if max_abs > 0 else 1
        # The span budgets cap |d2| far below 2**62, so bit_width reaches 63
        # only at that extreme; the guard rejects it instead of overflowing.
        if bit_width >= 63:
            raise ValueError(
                f'NDOD: d2 bit width {bit_width} would overflow the packed representation; '
                'the block data is too erratic, suspected corruption.'
            )
        # Mask in place: the two's-complement bits are all that survives of d2.
        d2 &= np.int64((1 << bit_width) - 1)

        # Section: in-place bit-matrix packing (memory-bounded)
        # The unsafe cast truncates each shifted value to its low 8 bits; bit i
        # of a stored value lands in bit 0 of `d2 >> i`, so the in-place mask
        # extracts exactly that bit.  The truncation is safe ONLY in this
        # order -- reordering or removing the mask would silently corrupt the
        # payload.  Writing straight into the uint8 matrix keeps the peak at
        # one bit-matrix instead of two int64 broadcast temporaries.
        bit_matrix = np.empty(d2.shape + (bit_width,), dtype=np.uint8)
        shifts = np.arange(bit_width, dtype=np.int64)[None, None, :]
        np.right_shift(d2[:, :, None], shifts, out=bit_matrix, casting='unsafe')
        np.bitwise_and(bit_matrix, np.uint8(1), out=bit_matrix)
        packed = np.packbits(bit_matrix)

        # values may be a read-only view of caller-owned bytes, so the seed
        # rows are copied: the copy is writable and never touches the caller.
        seed_rows = values.copy()
        payload = bytearray()
        payload.append(_NDOD_FORMAT_VERSION)
        payload.append(e_floor & 0xFF)
        payload.append(bit_width)
        # offset_exp is stored as a signed byte; bytearray.append needs the
        # unsigned view of the same bit pattern.
        payload.append(offset_exp & 0xFF)
        # memoryview wraps each buffer for bytearray concatenation: a raw
        # ndarray operand is rejected by bytearray.__iadd__ and would fall
        # through to NumPy broadcasting; no tobytes intermediate appears.
        payload += memoryview(seed_rows[0])
        payload += memoryview(seed_rows[1])
        payload += memoryview(packed)
        return bytes(payload)

    def decompress(
            self,
            payload: bytes | memoryview,
            n_cycles: int,
            n_values: int,
    ) -> np.ndarray:
        """Reconstruct one compressed block payload into flat float32 values.

        Args:
            payload: Payload bytes produced by :meth:`compress` (bytes or a
                buffer view; slicing yields zero-copy chunks).
            n_cycles: Cycle count of the block (>= 3).
            n_values: Total element count ``n_cycles * n_cols`` of the block.

        Returns:
            Flat float32 array of length ``n_values``, C-order over
            ``(n_cycles, n_cols)``.

        Raises:
            ValueError: If the payload is malformed, truncated, violates the
                codec contract, or decodes to non-finite values.
        """
        if n_cycles < 3:
            raise ValueError(f'NDOD requires at least 3 cycles per block, got {n_cycles}.')
        if n_values <= 0 or n_values % n_cycles != 0:
            raise ValueError(f'NDOD: n_values {n_values} incompatible with n_cycles {n_cycles}.')
        n_cols = n_values // n_cycles
        minimum_len = 4 + 2 * n_cols * 4
        if len(payload) < minimum_len:
            raise ValueError(f'NDOD payload truncated: {len(payload)} < {minimum_len} bytes.')
        if payload[0] != _NDOD_FORMAT_VERSION:
            raise ValueError(f'Unsupported NDOD payload format version {payload[0]}.')
        e_floor = payload[1]
        bit_width = payload[2]
        # The encoder only produces widths in [1, 62]; anything else is corrupt.
        if bit_width < 1 or bit_width >= 63:
            raise ValueError(f'Corrupt NDOD payload: bit width {bit_width}.')
        offset_exp = int.from_bytes(payload[3:4], byteorder='little', signed=True)
        if offset_exp != _OFFSET_EXP_NONE and not (-126 <= offset_exp <= 127):
            raise ValueError(f'Corrupt NDOD payload: offset exponent {offset_exp}.')
        seed0 = np.frombuffer(payload[4:4 + 4 * n_cols], dtype=np.float32)
        seed1 = np.frombuffer(payload[4 + 4 * n_cols:4 + 8 * n_cols], dtype=np.float32)
        packed = payload[4 + 8 * n_cols:]

        n_d2 = (n_cycles - 2) * n_cols
        needed_bits = n_d2 * bit_width
        available_bits = len(packed) * 8
        if available_bits < needed_bits:
            raise ValueError(
                f'NDOD payload truncated: {available_bits} bits available, {needed_bits} needed.'
            )
        bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8))[:needed_bits]
        bits = bits.reshape(n_d2, bit_width)

        # Section: bounded per-plane accumulation
        # The forced dtype=np.int64 is load-bearing.  Under NumPy 1.x
        # value-based casting, uint8_array * int64_scalar promotes to the
        # smallest UNSIGNED type holding the scalar (uint8 -> uint16 ->
        # uint32 -> uint64 as the plane index grows), and a uint64 plane added
        # to the int64 accumulator promotes to float64, failing the in-place
        # add.  Pinning the computation dtype avoids every promotion rule and
        # keeps the per-plane temporary at one reused int64 buffer instead of
        # materializing a broadcast of the whole matrix.
        powers = np.left_shift(np.int64(1), np.arange(bit_width, dtype=np.int64))
        work = np.empty(n_d2, dtype=np.int64)
        d2_values = np.zeros(n_d2, dtype=np.int64)
        for i in range(bit_width):
            np.multiply(bits[:, i], powers[i], out=work, dtype=np.int64)
            d2_values += work
        overflow_cut = np.int64(1 << (bit_width - 1))
        d2_values[d2_values >= overflow_cut] -= np.int64(1 << bit_width)
        d2 = d2_values.reshape(n_cycles - 2, n_cols)

        # Section: telescoping reconstruction
        # Every accumulation writes into its destination (out= or in-place),
        # so the reconstruction never stacks a second full-size int64 array.
        q0 = seed0.astype(np.float64)
        np.ldexp(q0, 150 - e_floor, out=q0)
        q0 = q0.astype(np.int64)
        q1 = seed1.astype(np.float64)
        np.ldexp(q1, 150 - e_floor, out=q1)
        q1 = q1.astype(np.int64)
        e_diff = np.empty((n_cycles, n_cols), dtype=np.int64)
        e_diff[0] = q0
        e_diff[1] = q1 - q0
        np.cumsum(d2, axis=0, out=e_diff[2:])
        e_diff[2:] += e_diff[1]
        np.cumsum(e_diff, axis=0, out=e_diff)  # e_diff now holds the quanta
        reconstructed = e_diff.astype(np.float64)
        np.ldexp(reconstructed, e_floor - 150, out=reconstructed)
        reconstructed = reconstructed.astype(np.float32)
        if offset_exp != _OFFSET_EXP_NONE:
            # De-offset: the float64 subtraction is exact (both operands are
            # float32 values); the float32 store rounds at most half an ulp
            # of the value itself, negligible against the ulp(C)/2 shift
            # round-off incurred at compression time.
            offset_value = math.ldexp(1.0, offset_exp)
            de_offseted = reconstructed.astype(np.float64)
            de_offseted -= offset_value
            reconstructed = de_offseted.astype(np.float32)
        # A damaged bit pattern can still decode inside the int64 range yet map
        # outside float32; refuse instead of returning silent garbage.
        if not np.all(np.isfinite(reconstructed)):
            raise ValueError(
                'NDOD payload decoded to non-finite values; the payload or its metadata is corrupt.'
            )
        return reconstructed.ravel()