#  Copyright (c) 2026.12.28, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.0
#  File: CompressedStructuresIO.py
#  Environment: Python 3.12
"""
Compressed trajectory dumping and reading with a ring-buffer staging backend.

This module provides a drop-in replacement dumper for :class:`ArrayDumper` that
keeps the simulation-side write path at direct-write speed while moving all
compression and disk staging to a background worker thread.  The architecture
mirrors the producer/consumer arrangement of ``_BaseMD``: the dump consumer
thread produces raw bytes into a shared-memory ring (:class:`RingBuffer`), and
the compression worker consumes those bytes and writes compressed blocks to the
real output file.  Inject it into any motion runner through the reserved
interface ``BaseIO.reset_dumper``::

    runner = NVE(..., output_file='traj.bin')
    runner.reset_dumper(compressed_dumper('traj.bin'))
    runner.run(...)

and read the result with :func:`read_compress_md_traj`,
:func:`read_compress_mc_traj`, :func:`read_compress_opt_structures`, or the
lowest-level :func:`read_compress_dump_segments`.

On-disk format (magic ``BC``, version bytes identical to ``__db_version__``):

    file_head(16B): `head_order(2B utf16)``'BC'(4B utf16)``version 2*u8``n_groups(u64)`
    group (repeated, alternating static header / dynamic data as in DB 2.0):
      HEAD record (raw, byte-identical to the canonical DB 2.0 layout):
        `'HEAD'(8B)``n_cycle(u64)``n_array(u64)``names section``per-array dtype+shape+0`
        `n_cycle` is written as the planned value at group start and patched to
        the final count by the worker when the group is finalized.
      blocks:
        block head: `first_cycle(u64)``n_cycles(u64)``n_array(u16)`
                    then per array: `tag(4B)``raw_len(u64)``comp_len(u64)`
        payloads: concatenated per-array payloads in array order.
      group trailer: `total_compressed_bytes(u64)` for O(1) group-end jumps.

Worker protocol (queue messages are plain tuples, mirroring the runner queues'
positional style and ``None`` shutdown sentinel; a fresh event pair travels
inside every block message):

    ('begin', head_len, group_stride_bytes, n_groups, array_nbytes, array_dtypes)
    ('block', n_cycles, copied_event, compressed_event)
    ('finalize', final_count, archived_event)
    None

Only float32 array columns are compressed, by the exact second-order-difference
codec (tag ``NDOD``) in :mod:`BUCToolkit.BatchStructures.ArrayCompressor`,
whose single-rule exactness contract is documented on
:class:`~BUCToolkit.BatchStructures.ArrayCompressor.NumpyDodCompressor`.  All
other arrays (bool, unicode, integer, float64) are stored as-is under the
structural tag ``RAW``; this is a fixed routing rule, not a fallback.  The
group HEAD metadata stays raw on disk so it remains self-describing; the
readers validate block geometry and raw lengths against it.

Ring staging layout (protected header zone + cycling data zone):

    `file_head_mirror(16B)``current group HEAD``data zone (cycles_per_block * group_stride_bytes)`

The data zone wraps by modulo only; because the zone size is an exact multiple
of the per-cycle stride, no single array write can straddle the wrap boundary.
The worker reads the staging file through its own handle; the dumper flushes
its buffered writes before every handoff so the worker always sees complete
bytes.

Platform: the staging file prefers ``/dev/shm``, then ``$TMPDIR``, then the
system temp directory (with a warning).  Crash semantics match the canonical
dumper: the real file only ever contains finalized groups and finalized
blocks, so a crash leaves a truncated-but-prefix-consistent dump that the
readers report as an EOF-class error.  Staging files are removed at close and
registered with ``atexit``; a SIGKILL can leave one behind (named with a
``mkstemp``-unique suffix under the staging directory).
"""
import atexit
import math
import mmap
import os
import queue
import tempfile
import threading
import warnings
from typing import Any, Dict, List, Literal, Tuple

import numpy as np

from BUCToolkit._version import __db_version__
from BUCToolkit.BatchStructures.ArrayCompressor import (
    COMPRESSOR_TAG_NDOD,
    COMPRESSOR_TAG_RAW,
    BaseArrayCompressor,
    NumpyDodCompressor,
    validate_compressor,
)
from BUCToolkit.BatchStructures.BatchStructuresBase import BatchStructures
# The private segment helpers and the placeholder are imported on purpose:
# re-implementing them here would duplicate ~200 lines of irregular-batch
# splitting and structure reconstruction for zero benefit (project decision,
# 2026.12); the placeholder completes the factory's return annotation.
from BUCToolkit.BatchStructures.StructuresIO import (
    ArrayDumper,
    ArrayDumpReader,
    _ArrayDumperPlaceHolder,
    _append_segment_structures,
    _combine_split_segment_columns,
    _select_final_dump_cycle,
    structures_io_dumper,
)

MAGIC_COMPRESSED: str = 'BC'
DEFAULT_BLOCK_BYTES: int = 32 * 1024 * 1024
HEADER_ZONE_BYTES: int = 16 * 1024
_FILE_HEAD_BYTES: int = 16
_MAX_BLOCK_ARRAYS: int = 65535  # u16 field width of n_array in the block header
_WORKER_WAIT_POLL_SECONDS: float = 60.0
_WORKER_JOIN_TIMEOUT_SECONDS: float = 120.0


def _safe_unlink(path: str) -> None:
    """Remove a staging file, tolerating an already-absent path.

    Shared by ``close`` and the ``atexit`` cleanup, so a failed removal in one
    path never masks the other.

    Args:
        path: File system path of the staging file.

    Returns:
        None.
    """
    try:
        os.unlink(path)
    except OSError:
        pass


class RingBuffer:
    r"""
    A file-backed ring buffer exposing the intersection of the common methods
    of ``BufferedRandom`` and ``mmap.mmap``.

    ``ArrayDumper`` stores its write handle in ``self._mmp_f``, annotated as
    ``BufferedRandom | mmap.mmap | None``.  :class:`CompressedArrayDumper`
    assigns a :class:`RingBuffer` to that attribute (duck-typed; the base
    annotation is intentionally left unchanged), so every inherited method --
    ``start_from_arrays``, ``start``, ``step``, the dynamic-extension branch,
    and the ``seek(8)`` / ``head+8`` patch sequences -- runs against the ring
    without modification.

    Physical layout:

        `[0, 16)                       file head mirror (n_groups patch target)
         [16, header_zone_bytes)       protected header zone (current group HEAD)
         [header_zone_bytes, + data)   cycling data zone, size = ring_data_bytes`

    Logical-to-physical mapping is two-phased per group: ``begin_group`` arms
    the protected mapping for the incoming HEAD write, and ``begin_group_data``
    arms the data-zone modulo mapping once the HEAD length is known.  Because
    ``ring_data_bytes`` is an exact multiple of the per-cycle stride, every
    cycle-aligned write lands inside one contiguous physical slot; accesses
    that would straddle a zone boundary raise :class:`RuntimeError` instead of
    being silently split (stride quantization makes straddling a contract
    violation, and failing loudly protects the invariant).

    Note:
        The worker thread reads this file through its own handle.  The dumper
        must therefore flush (:meth:`flush`) before every block handoff and
        before every group finalization, otherwise buffered bytes would not be
        visible to the worker.
    """

    def __init__(self, staging_path: str, header_zone_bytes: int):
        """Create (or recreate) the staging file with a zero-filled header zone.

        Args:
            staging_path: Path of the backing file, normally under ``/dev/shm``.
            header_zone_bytes: Size of the protected zone holding the file head
                mirror and the current group HEAD record.

        Returns:
            None.
        """
        self._path = str(staging_path)
        self._header_zone_bytes = int(header_zone_bytes)
        self._ring_data_bytes = 0
        self._group_head_logical: int | None = None
        self._data_base_logical: int | None = None
        self._logical_pos = 0
        self._fd = open(self._path, 'w+b')
        self._fd.truncate(self._header_zone_bytes)

    def begin_group(self, head_logical: int) -> None:
        """Arm the protected mapping for a new group's HEAD record.
        Every new arrays group would re-initialise a logical ptr.

        Args:
            head_logical: Logical position where the base class will write the
                group HEAD record (the current ``_ptr``).

        Returns:
            None.
        """
        self._group_head_logical = int(head_logical)
        self._data_base_logical = None

    def begin_group_data(self, data_base: int) -> None:
        """Arm the data-zone mapping once the HEAD record length is known.

        Args:
            data_base: Logical position right after the group HEAD record.

        Returns:
            None.
        """
        self._data_base_logical = int(data_base)

    def resize_data_zone(self, ring_data_bytes: int) -> None:
        """Resize the cycling data zone; legal only while the worker is idle.

        Callers must guarantee the previous group is fully archived before
        invoking this, so no unread staged bytes are destroyed.

        Args:
            ring_data_bytes: New data zone size in bytes; a positive multiple
                of the group stride by construction.

        Returns:
            None.

        Raises:
            ValueError: If the size is not positive.
        """
        if ring_data_bytes <= 0:
            raise ValueError(f'ring_data_bytes must be greater than 0, but got {ring_data_bytes}.')
        self._ring_data_bytes = int(ring_data_bytes)
        self._fd.truncate(self._header_zone_bytes + self._ring_data_bytes)

    def _physical_for(self, logical: int, length: int = 1) -> int:
        """Translate a logical stream position to a physical file offset.

        Args:
            logical: Position in the mirrored raw file stream.
            length: Number of bytes the access spans, for the straddle check.

        Returns:
            Physical offset in the staging file.

        Raises:
            RuntimeError: If the position lies outside every mapped zone, the
                data zone has no capacity, or the access would straddle a zone
                boundary.
        """
        if logical < _FILE_HEAD_BYTES:
            physical = logical
            zone_end = _FILE_HEAD_BYTES
        elif (
            self._data_base_logical is not None
            and logical >= self._data_base_logical
        ):
            if self._ring_data_bytes <= 0:
                raise RuntimeError(
                    'RingBuffer data zone has no capacity; call resize_data_zone first.'
                )
            physical = self._header_zone_bytes + (
                (logical - self._data_base_logical) % self._ring_data_bytes
            )
            zone_end = self._header_zone_bytes + self._ring_data_bytes
        else:
            if self._group_head_logical is None or logical < self._group_head_logical:
                raise RuntimeError(
                    f'RingBuffer logical position {logical} lies outside every mapped zone.'
                )
            physical = _FILE_HEAD_BYTES + (logical - self._group_head_logical)
            zone_end = self._header_zone_bytes
        if physical + length > zone_end:
            raise RuntimeError(
                f'RingBuffer access at logical {logical} (length {length}) crosses a zone '
                'boundary. Stride-quantized rings guarantee cycle writes never straddle; '
                'this indicates a contract violation.'
            )
        return physical

    def write(self, data: bytes | bytearray | memoryview) -> int:
        """Write bytes or a memoryview at the current logical position.

        Args:
            data: Bytes-like object to stage.

        Returns:
            Number of bytes written.

        Raises:
            RuntimeError: If the writing would straddle a zone boundary.
        """
        view = memoryview(data)
        self._fd.seek(self._physical_for(self._logical_pos, view.nbytes))
        written = self._fd.write(view)
        self._logical_pos += written
        return written

    def read(self, size: int = -1) -> bytes:
        """Read bytes at the current logical position.

        Args:
            size: Number of bytes to read; a negative value is rejected because
                compressed access must stay bounded and explicit.

        Returns:
            The requested bytes.

        Raises:
            NotImplementedError: If ``size`` is negative.
            RuntimeError: If the read would straddle a zone boundary.
        """
        if size < 0:
            raise NotImplementedError('RingBuffer requires an explicit read size.')
        self._fd.seek(self._physical_for(self._logical_pos, size))
        buf = self._fd.read(size)
        self._logical_pos += len(buf)
        return buf

    def seek(self, logical: int, whence: int = 0) -> int:
        """Move the logical position; only absolute seeks are supported.

        Args:
            logical: Target logical position.
            whence: Must be 0; the base class only issues absolute seeks.

        Returns:
            The new logical position.

        Raises:
            NotImplementedError: If ``whence`` is not 0.
            RuntimeError: If the target lies outside every mapped zone.
        """
        if whence != 0:
            raise NotImplementedError('RingBuffer only supports absolute seeks (whence=0).')
        self._logical_pos = int(logical)
        self._fd.seek(self._physical_for(self._logical_pos))
        return self._logical_pos

    def tell(self) -> int:
        """Return the current logical position.

        Returns:
            Logical position of the next read or write.
        """
        return self._logical_pos

    def flush(self) -> None:
        """Push buffered staging bytes to the OS so the worker handle sees them.

        Returns:
            None.
        """
        self._fd.flush()

    def close(self) -> None:
        """Close the staging file handle if still open.

        Returns:
            None.
        """
        if not self._fd.closed:
            self._fd.close()

    @property
    def closed(self) -> bool:
        """Whether the staging file handle is closed.

        Returns:
            True when the handle is closed or absent.
        """
        return self._fd.closed


class CompressedArrayDumper(ArrayDumper):
    """
    Ring-staging dumper that writes compressed ``BC`` files.

    The dump consumer thread keeps calling the inherited ``step``/``start``/
    ``start_from_arrays`` machinery, which writes raw bytes into a
    :class:`RingBuffer` assigned to ``self._mmp_f`` (the base annotation
    ``BufferedRandom | mmap.mmap | None`` is intentionally unchanged; the ring
    implements that method intersection by duck typing).  When a block of
    ``cycles_per_block`` cycles fills the data zone, the dumper thread hands
    the block to the ``_do_async_compress`` worker through a request queue and
    waits only until the worker has copied the bytes out, so compression and
    disk latency overlap the next block's staging writes.

    Note:
        Producer/consumer protocol per block: gate on the previous block's
        compressed event (the worker owns a single buffer), flush, enqueue a
        ``('block', ...)`` tuple carrying a fresh event pair, wait for the
        copied event (the ring region is then free and the modulo mapping
        restarts at physical zero for the next block).  Group boundaries
        additionally exchange ``('finalize', ...)`` tuples so the real file
        only ever contains finalized groups.  All worker event sets happen in
        ``finally`` blocks and worker errors are re-raised in the dumper
        thread at the next wait, mirroring ``_BaseMD._do_async_dump``.
    """

    def __init__(
            self,
            path: str,
            mode: Literal['w', 'x', 'a'] = 'x',
            block_bytes: int = DEFAULT_BLOCK_BYTES,
            compressor: BaseArrayCompressor | None = None,
    ):
        """Configure the staged dumper; no file is opened until ``initialize``.

        Args:
            path: Real output file path (the ``BC`` compressed dump).
            mode: File mode passed to the base class; 'a' requires an existing
                ``BC`` file of the canonical database version.
            block_bytes: Target uncompressed bytes per compression block; the
                cycles-per-block count is derived from the group stride.
            compressor: Optional :class:`BaseArrayCompressor` plugin;
                defaults to :class:`NumpyDodCompressor`.

        Returns:
            None.
        """
        self.block_bytes = int(block_bytes)
        if self.block_bytes <= 0:
            raise ValueError(f'block_bytes must be greater than 0, but got {block_bytes}.')
        if compressor is None:
            compressor = NumpyDodCompressor()
        validate_compressor(compressor)
        self.compressor = compressor
        # The dumper owns no logger: runners keep theirs, and the zero-diff
        # commitment forbids wiring one in through BaseIO. The worker falls
        # back to warnings.warn while this stays None; external code may set it.
        self.logger: Any = None
        self._ring_buffer: RingBuffer | None = None
        self._staging_path: str | None = None
        self._compress_request_queue: queue.Queue | None = None
        self._worker_thread: threading.Thread | None = None
        self._worker_error: BaseException | None = None
        self._group_stride_bytes: int | None = None
        self._cycles_per_block: int | None = None
        self._ring_data_bytes: int | None = None
        self._prev_block_compressed_event: threading.Event | None = None
        super().__init__(
            path=path,
            mode=mode,
            cache_size=4096,
            head_order='<',
            use_mmap=False,
        )

    def set_compressor(self, compressor: BaseArrayCompressor) -> None:
        """Replace the compression backend before initialization.

        Args:
            compressor: :class:`BaseArrayCompressor` plugin carrying a unique
                4-byte ``tag``; validated against the protocol here.

        Returns:
            None.

        Raises:
            RuntimeError: If the dumper is already initialized.
            TypeError: If the object violates the compressor protocol.

        Note:
            Files written with a custom tag are only readable when the reader
            receives the matching decompressor through ``compressors``.
        """
        if self._has_initialized:
            raise RuntimeError(
                'Cannot set the compressor after initialize; create a new dumper instead.'
            )
        validate_compressor(compressor)
        self.compressor = compressor

    # Section: lifecycle
    def initialize(self) -> None:
        r"""
        Create the staging ring and start the compression worker.

        Returns:
            None.

        Note:
            Staging layout (physical offsets of the staging file):

                `[0, 16)                 file head mirror (n_groups patch target)
                 [16, HEADER_ZONE_BYTES) protected header zone (group HEAD record)
                 [HEADER_ZONE_BYTES, ... cycling data zone (resize per group)`

            The staging file name comes from ``tempfile.mkstemp``: it
            atomically proves directory writability and guarantees uniqueness
            across dumpers of one process (timestamp names could collide
            within a millisecond, and a second RingBuffer would truncate the
            first one's staged bytes).  The real output file is opened by the
            worker on the first ``'begin'`` message; mode 'x' performs an
            early existence check here so exclusive-create failures surface
            synchronously.  For mode 'a' the existing real header is validated
            here (the base ``_parse_head`` hardcodes the 'BM' magic and stays
            untouched).
        """
        if self._has_initialized:
            warnings.warn('Cannot create a new dumping file because it is already initialized.')
            return
        try:
            # Section: staging directory selection
            candidates: List[str] = []
            if os.path.isdir('/dev/shm'):
                candidates.append('/dev/shm')
            env_tmp = os.environ.get('TMPDIR')
            if env_tmp is not None and env_tmp != '':
                candidates.append(env_tmp)
            candidates.append(tempfile.gettempdir())
            staging_path = None
            staging_directory = None
            for directory in candidates:
                try:
                    probe_fd, candidate_path = tempfile.mkstemp(
                        prefix='buctoolkit_staging_', dir=directory,
                    )
                except OSError:
                    continue
                os.close(probe_fd)
                os.unlink(candidate_path)  # RingBuffer recreates the file itself
                staging_path = candidate_path
                staging_directory = directory
                break
            if staging_path is None:
                raise RuntimeError('No writable staging directory found for the compressed dumper.')
            if staging_directory != '/dev/shm':
                warnings.warn(
                    f'Staging area {staging_directory} is not /dev/shm; '
                    'compression throughput may drop.',
                    RuntimeWarning,
                )
            self._staging_path = staging_path
            self._ring_buffer = RingBuffer(self._staging_path, HEADER_ZONE_BYTES)
            atexit.register(_safe_unlink, self._staging_path)
            # The base class keeps its write handle in `_mmp_f`, annotated as
            # `BufferedRandom | mmap.mmap | None`. A RingBuffer implements that
            # intersection by duck typing, so every inherited write/seek/patch
            # sequence runs against the staging ring unchanged.
            self._mmp_f = self._ring_buffer
            # The base initialize sets this to 0; append mode re-parses it from
            # the existing real header below.
            self._n_groups = 0
            if self.mode == 'x' and os.path.exists(self.path):
                raise FileExistsError(f"The output file '{self.path}' already exists (mode 'x').")
            if self.mode == 'a':
                self._validate_existing_real_header()
                if os.path.isfile(self.path):
                    self._ptr = os.path.getsize(self.path)
                    self._endptr = self._ptr
                else:
                    self._ptr = _FILE_HEAD_BYTES
                    self._endptr = _FILE_HEAD_BYTES
            else:
                self._ptr = _FILE_HEAD_BYTES
                self._endptr = _FILE_HEAD_BYTES
            self._compress_request_queue = queue.Queue()
            self._worker_error = None
            self._prev_block_compressed_event = None
            self._group_stride_bytes = None
            self._cycles_per_block = None
            self._ring_data_bytes = None
            self._worker_thread = threading.Thread(
                target=self._do_async_compress,
                daemon=True,
                name=f'buctoolkit-compress-{os.getpid()}',
            )
            self._worker_thread.start()
            self._has_initialized = True
        except Exception as e:
            raise RuntimeError(f'Failed to initialize compressed dumping file `{self.path}`: {e}') from e

    def _validate_existing_real_header(self) -> None:
        """Validate an existing real file header for append mode.

        Returns:
            None. Sets ``self._n_groups`` from the parsed header.

        Raises:
            ValueError: If the header is incomplete, has foreign endianness or
                magic, or carries a foreign database version.

        Note:
            Mirrors ``ArrayDumper._parse_head`` semantics but accepts the 'BC'
            magic; the base method hardcodes 'BM' and stays untouched.
        """
        with open(self.path, 'rb') as f:
            file_head = f.read(_FILE_HEAD_BYTES)
        if len(file_head) != _FILE_HEAD_BYTES:
            raise ValueError(f'The existing output file `{self.path}` has an incomplete 16-byte header.')
        try_order_le = file_head[:2].decode('utf-16-le')
        try_order_be = file_head[:2].decode('utf-16-be')
        if try_order_le == '<':
            self._str_fmt = 'utf-16-le'
            self._num_fmt = 'little'
        elif try_order_be == '>':
            self._str_fmt = 'utf-16-be'
            self._num_fmt = 'big'
        else:
            raise ValueError(f'Unexpected endianness: {try_order_le}/{try_order_be}.')
        magik = file_head[2:6].decode(self._str_fmt)
        if magik != MAGIC_COMPRESSED:
            raise ValueError(
                f'File `{self.path}` is not a compressed dump (magic {magik!r}); '
                f'append mode requires a "{MAGIC_COMPRESSED}" file.'
            )
        v1 = int.from_bytes(file_head[6:7], self._num_fmt, signed=False)
        v2 = int.from_bytes(file_head[7:8], self._num_fmt, signed=False)
        expected = tuple(int(value) for value in __db_version__.split('.', 2)[:2])
        if (v1, v2) != expected:
            raise ValueError(
                f'Database version {v1}.{v2} cannot be appended by the '
                f'canonical {__db_version__} dumper.'
            )
        self._n_groups = int.from_bytes(file_head[8:16], self._num_fmt, signed=False)

    def close(self) -> None:
        """Finalize the current group, stop the worker, and clean up staging.

        Returns:
            None. Every exit path reclaims the worker: the ``None`` shutdown
            sentinel is enqueued and joined with a timeout even when
            finalization fails, so a worker error can neither hang close() nor
            leak the thread. The staging file is removed and the state is reset
            in the innermost finally block.

        Note:
            If the worker ignores the join timeout (stuck OS-level I/O), a
            warning is emitted: Python cannot kill a thread, so the worker may
            still finish writing the real file after close() returns. Unlinking
            the staging file is safe under POSIX because the worker's own file
            handle remains valid.
        """
        try:
            if self._has_started:
                self.truncate()
        except Exception as e:
            warnings.warn(f'Failed to finalize the group before close: {e}')
        finally:
            try:
                request_queue = self._compress_request_queue
                worker_thread = self._worker_thread
                if request_queue is not None and worker_thread is not None:
                    request_queue.put(None)  # shutdown sentinel, runner convention
                    worker_thread.join(timeout=_WORKER_JOIN_TIMEOUT_SECONDS)
                    if worker_thread.is_alive():
                        warnings.warn(
                            f'Compression worker did not exit within '
                            f'{_WORKER_JOIN_TIMEOUT_SECONDS} s.',
                            RuntimeWarning,
                        )
                    if self._worker_error is not None:
                        warnings.warn(
                            f'Compression worker reported an error: {self._worker_error}',
                            RuntimeWarning,
                        )
            finally:
                self._compress_request_queue = None
                self._worker_thread = None
                if self._ring_buffer is not None:
                    self._ring_buffer.close()
                    self._ring_buffer = None
                if self._staging_path is not None:
                    _safe_unlink(self._staging_path)
                    self._staging_path = None
                self._mmp_f = None
                self._dump_file = None
                self._has_initialized = False
                self._has_started = False
                self._current_group_head_position = None

    # Section: group lifecycle
    def allocate(self, size: int) -> None:
        """Bookkeep logical allocation only; the ring capacity is physical truth.

        Args:
            size: Bytes the base class believes it allocates for this series.

        Returns:
            None.

        Raises:
            ValueError: If ``size`` is not positive.
        """
        if not self._has_initialized:
            self.initialize()
        if size <= 0:
            raise ValueError(f'size must be greater than 0, but got {size}.')
        self._endptr += size
        self._mmp_f.seek(self._ptr)

    def _begin_staged_group(self, force: bool) -> bool:
        """Apply the base blank-space contract, seal the old group, arm the ring.

        Args:
            force: Mirrors the base ``start``/``start_from_arrays`` flag: when
                blank space exists and ``force`` is set, the space is dropped
                (the group is finalized with its actual count); otherwise the
                start aborts.

        Returns:
            False when the base contract aborts the start; True otherwise.
        """
        if not self._has_initialized:
            self.initialize()
        has_blank_space = self._has_started and self._ptr < self._endptr
        if has_blank_space:
            if not force:
                warnings.warn(
                    f'There are still {self._endptr - self._ptr} bytes are blank at the end of the mmap file. '
                    f'starting process aborted.',
                    RuntimeWarning,
                )
                return False
            warnings.warn(
                f'There are still {self._endptr - self._ptr} bytes are blank at the end of the mmap file. '
                f'Now these blanks will be dropped.',
                RuntimeWarning,
            )
            self.truncate()
        elif self._has_started:
            self.truncate()
        self._ring_buffer.begin_group(self._ptr)
        return True

    def _finish_staged_group(self, head_logical: int, array_dtypes: Tuple[str, ...]) -> None:
        """Derive ring geometry after the base wrote the HEAD, then notify worker.

        Args:
            head_logical: Logical position where the group HEAD was written.
            array_dtypes: Per-array NumPy dtype strings for worker routing.

        Returns:
            None.

        Raises:
            RuntimeError: If the group stride is not positive.
        """
        self._group_stride_bytes = int(sum(self._nbytes_list_to_check))
        if self._group_stride_bytes <= 0:
            raise RuntimeError(
                'Group stride must be positive; every dumped array must be non-empty.'
            )
        # round() breaks exact halves to even; either neighbor is a legal cycle
        # count, so the tie direction is immaterial here.
        self._cycles_per_block = max(1, round(self.block_bytes / self._group_stride_bytes))
        self._ring_data_bytes = self._cycles_per_block * self._group_stride_bytes
        head_len = self._ptr - head_logical
        self._ring_buffer.resize_data_zone(self._ring_data_bytes)
        self._ring_buffer.begin_group_data(self._ptr)
        self._prev_block_compressed_event = None
        self._compress_request_queue.put((
            'begin', head_len, self._group_stride_bytes, self._n_groups,
            tuple(self._nbytes_list_to_check), array_dtypes,
        ))

    def start_from_arrays(self, steps: int, *arrays: np.ndarray,
                          force: bool = False, names: list[str] | None = None):
        """Seal the previous group, then run the base prototype-array start.

        Args:
            steps: Iteration count to dump; -1 selects dynamic extension.
            arrays: Prototype arrays defining dtypes and shapes.
            force: Base blank-space contract flag.
            names: Unique non-empty names per array (DB 2.0 requirement).

        Returns:
            None.

        Raises:
            ValueError: If the group carries more arrays than the block header
                can describe.
        """
        if len(arrays) > _MAX_BLOCK_ARRAYS:
            raise ValueError(
                f'A dump group supports at most {_MAX_BLOCK_ARRAYS} arrays '
                f'(block header field width), got {len(arrays)}.'
            )
        if not self._begin_staged_group(force):
            return None
        head_logical = self._ptr
        super().start_from_arrays(steps, *arrays, force=force, names=names)
        if not self._has_started:
            return None
        self._finish_staged_group(head_logical, tuple(str(array.dtype) for array in arrays))

    def start(
            self,
            steps: int,
            dtype_list: list[str],
            shape_list: list[tuple[int, ...]],
            force: bool = False,
            names: list[str] | None = None,
    ):
        """Seal the previous group, then run the base descriptor-based start.

        Args:
            steps: Iteration count to dump; -1 selects dynamic extension.
            dtype_list: NumPy-style dtype strings per array.
            shape_list: Shapes per array.
            force: Base blank-space contract flag.
            names: Unique non-empty names per array.

        Returns:
            None.

        Raises:
            ValueError: If the group carries more arrays than the block header
                can describe.
        """
        if len(dtype_list) > _MAX_BLOCK_ARRAYS:
            raise ValueError(
                f'A dump group supports at most {_MAX_BLOCK_ARRAYS} arrays '
                f'(block header field width), got {len(dtype_list)}.'
            )
        if not self._begin_staged_group(force):
            return None
        head_logical = self._ptr
        super().start(steps, dtype_list, shape_list, force=force, names=names)
        if not self._has_started:
            return None
        self._finish_staged_group(head_logical, tuple(str(dtype) for dtype in dtype_list))

    def step(self, *arrays: np.ndarray) -> None:
        """Run the base direct-write step, then hand off a completed block.

        Args:
            arrays: One cycle of arrays, validated against the group geometry
                by the base class.

        Returns:
            None.

        Note:
            The base step writes through the ring unchanged, including the
            dynamic-extension branch (its ``head+8`` n_cycle read-back hits the
            protected zone and stays valid).  When ``_count`` reaches a multiple
            of ``cycles_per_block``, the block handshake runs before returning,
            so the next step always starts from a freed data zone.
        """
        super().step(*arrays)
        cycles_per_block = self._cycles_per_block
        if cycles_per_block is not None and (self._count % cycles_per_block) == 0:
            self._handoff_block()

    def _handoff_block(self) -> None:
        """Gate on the previous compression, stage the flush, queue, await copy.

        The four-phase block handshake (gate, flush, queue, await) is one
        independently meaningful protocol step, so it stays a helper instead of
        inlining into ``step``.

        Returns:
            None.

        Raises:
            RuntimeError: If the worker reported an error at any wait point.
        """
        previous_event = self._prev_block_compressed_event
        if previous_event is not None:
            self._wait_for_worker(previous_event)
        # The worker reads the staging file through its own handle; buffered
        # bytes must reach the OS before the handoff.
        self._ring_buffer.flush()
        copied_event = threading.Event()
        compressed_event = threading.Event()
        self._compress_request_queue.put((
            'block', self._cycles_per_block, copied_event, compressed_event,
        ))
        self._wait_for_worker(copied_event)
        self._prev_block_compressed_event = compressed_event

    def truncate(self) -> None:
        """Finalize the current group with its actual cycle count.

        Returns:
            None. The ring HEAD keeps the planned n_cycle; the worker patches
            the real file HEAD from the finalize message.

        Raises:
            RuntimeError: If no series was started, or the worker reported an
                error while archiving the group.
        """
        if not self._has_started:
            raise RuntimeError(
                'The dumping series was not started. Please call `self.start(...)/start_from_arrays(...)` first.'
            )
        if self._ptr < self._endptr:
            # Staging holds no physically preallocated blanks; the trim is
            # purely logical bookkeeping inherited from the base contract.
            self._endptr = self._ptr
        self._ring_buffer.flush()
        archive_event = threading.Event()
        self._compress_request_queue.put(('finalize', self._count, archive_event))
        self._wait_for_worker(archive_event)
        self._has_started = False
        self._current_group_head_position = None

    def _wait_for_worker(self, event: threading.Event) -> None:
        """Wait for a worker event with liveness polling, then re-raise errors.

        Shared by the block gate, the block copy wait, and the group finalize
        wait, so the liveness hardening applies to every handshake point.

        Args:
            event: Event the worker sets in its ``finally`` block.

        Returns:
            None.

        Raises:
            RuntimeError: If the worker died without signaling the dump thread
                (defense in depth against any future thread-death path), or
                wrapping the first recorded worker exception.
        """
        worker_thread = self._worker_thread
        while not event.wait(timeout=_WORKER_WAIT_POLL_SECONDS):
            if worker_thread is not None and not worker_thread.is_alive():
                raise RuntimeError(
                    'The compression worker died without signaling the dump thread.'
                ) from self._worker_error
        if self._worker_error is not None:
            raise RuntimeError(
                f'Compression worker failed: {self._worker_error}'
            ) from self._worker_error

    # Section: worker
    def _read_staging_block(self, staging_fd: Any, group: Dict[str, Any], n_cycles: int) -> bytes:
        """Read one block's raw extent from the staging data zone.

        Shared by the full-block and the group-trailing-partial reads.

        Args:
            staging_fd: Worker-side read handle of the staging file.
            group: Group context dict with the 'stride' entry.
            n_cycles: Cycles contained in the block.

        Returns:
            Raw block bytes of length ``n_cycles * stride``.

        Raises:
            RuntimeError: If the staging file yields fewer bytes (corruption).
        """
        extent = n_cycles * group['stride']
        staging_fd.seek(HEADER_ZONE_BYTES)
        raw_block = staging_fd.read(extent)
        if len(raw_block) != extent:
            raise RuntimeError(
                f'Truncated staging block: read {len(raw_block)} of {extent} bytes.'
            )
        return raw_block

    def _write_compressed_block(
            self,
            real_file: Any,
            raw_block: bytes,
            n_cycles: int,
            first_cycle: int,
            group: Dict[str, Any],
    ) -> int:
        """Gather, route, compress, and append one block to the real file.

        Shared by the full-block and the group-trailing-partial writes.

        Args:
            real_file: Worker-owned output file handle at the append position.
            raw_block: Raw cycle-major bytes of the block.
            n_cycles: Cycles in the block.
            first_cycle: Group-relative index of the block's first cycle.
            group: Context with 'stride', 'nbytes', and 'dtypes' entries.

        Returns:
            Total bytes appended (block head plus payloads).
        """
        view = np.frombuffer(raw_block, dtype=np.uint8).reshape(n_cycles, group['stride'])
        offset = 0
        payloads: List[bytes | memoryview] = []
        tags: List[bytes] = []
        per_array_nbytes: List[int] = []
        for array_nbytes, dtype_str in zip(group['nbytes'], group['dtypes']):
            gathered = np.ascontiguousarray(
                view[:, offset:offset + array_nbytes]
            )
            offset += array_nbytes
            per_array_nbytes.append(array_nbytes)
            dt = np.dtype(dtype_str)
            if dt.kind == 'f' and dt.itemsize == 4 and n_cycles >= 3:
                # Zero-copy reinterpretation: the gathered column is already
                # the contiguous float32 block the compressor consumes.
                payloads.append(self.compressor.compress(gathered.view(dt)))
                # The payload's identity travels with the compressor that produced it.
                tags.append(self.compressor.tag)
            else:
                payloads.append(memoryview(gathered))
                tags.append(COMPRESSOR_TAG_RAW)

        header = bytearray()
        header += first_cycle.to_bytes(8, self._num_fmt, signed=False)
        header += n_cycles.to_bytes(8, self._num_fmt, signed=False)
        header += len(payloads).to_bytes(2, self._num_fmt, signed=False)
        for tag, payload, array_nbytes in zip(tags, payloads, per_array_nbytes):
            header += tag
            header += (n_cycles * array_nbytes).to_bytes(8, self._num_fmt, signed=False)
            header += len(payload).to_bytes(8, self._num_fmt, signed=False)
        real_file.write(bytes(header))
        for payload in payloads:
            real_file.write(payload)
        return len(header) + sum(len(payload) for payload in payloads)

    def _do_async_compress(self) -> None:
        """Worker thread: consume ring blocks and write the compressed real file.

        Queue messages are plain tuples in the repository's producer/consumer
        style (compare ``_BaseMD``'s ``(dumper, copy_event, *tensors)`` items
        and its ``None`` shutdown sentinel):

            ('begin', head_len, group_stride_bytes, n_groups,
             array_nbytes, array_dtypes)
            ('block', n_cycles, copied_event, compressed_event)
            ('finalize', final_count, archived_event)
            None

        Structure mirrors ``_BaseMD._do_async_dump``: every work item is
        processed inside try/except/finally, all carried events are set in the
        ``finally`` so the dumper thread can never deadlock, and the first
        worker exception is stored for re-raising in the dumper thread.

        Returns:
            None. The thread exits on the ``None`` sentinel.
        """
        real_file = None
        staging_fd = None
        group: Dict[str, Any] | None = None
        real_head_offset = 0
        archived_cycles = 0
        first_cycle = 0
        total_compressed = 0
        try:
            staging_fd = open(self._staging_path, 'rb')
            while True:
                work = self._compress_request_queue.get()
                if work is None:
                    break
                kind = work[0]
                events: List[threading.Event] = []
                try:
                    if kind == 'begin':
                        # Section: open the real file on the first group and stage the HEAD
                        _, head_len, group_stride_bytes, n_groups, array_nbytes, array_dtypes = work
                        if real_file is None:
                            if self.mode == 'a':
                                real_file = open(self.path, 'rb+')
                                real_file.seek(0, 2)
                            else:
                                open_mode = 'xb+' if self.mode == 'x' else 'wb+'
                                real_file = open(self.path, open_mode)
                                real_file.write(
                                    f'{self.head_order}{MAGIC_COMPRESSED}'.encode(self._str_fmt)
                                )
                                version_parts = __db_version__.split('.', 2)
                                v1 = int(version_parts[0])
                                v2 = int(version_parts[1])
                                if v1 >= 255 or v2 >= 255:
                                    raise NotImplementedError(
                                        f'The version numbers have been reached {version_parts}. '
                                        'How frightful!'
                                    )
                                real_file.write(v1.to_bytes(1, byteorder=self._num_fmt))
                                real_file.write(v2.to_bytes(1, byteorder=self._num_fmt))
                                real_file.write((0).to_bytes(8, byteorder=self._num_fmt))
                        real_file.seek(8)
                        real_file.write(n_groups.to_bytes(8, self._num_fmt, signed=False))
                        # The header patch must not disturb the append position.
                        real_file.seek(0, 2)
                        staging_fd.seek(_FILE_HEAD_BYTES)
                        head_bytes = staging_fd.read(head_len)
                        if len(head_bytes) != head_len:
                            raise RuntimeError('The staged group head is truncated.')
                        real_file.write(head_bytes)
                        real_head_offset = real_file.tell() - head_len
                        group = {
                            'stride': group_stride_bytes,
                            'nbytes': array_nbytes,
                            'dtypes': array_dtypes,
                        }
                        archived_cycles = 0
                        first_cycle = 0
                        total_compressed = 0
                    elif kind == 'block':
                        # Section: copy one block out of the ring, compress, append
                        _, n_cycles, copied_event, compressed_event = work
                        events = [copied_event, compressed_event]
                        raw_block = self._read_staging_block(staging_fd, group, n_cycles)
                        copied_event.set()
                        written = self._write_compressed_block(
                            real_file, raw_block, n_cycles, first_cycle, group,
                        )
                        total_compressed += written
                        archived_cycles += n_cycles
                        first_cycle += n_cycles
                        compressed_event.set()
                    elif kind == 'finalize':
                        # Section: seal the group -- partial block, n_cycle patch, trailer
                        _, final_count, archived_event = work
                        events = [archived_event]
                        partial_cycles = final_count - archived_cycles
                        if partial_cycles > 0:
                            raw_block = self._read_staging_block(staging_fd, group, partial_cycles)
                            written = self._write_compressed_block(
                                real_file, raw_block, partial_cycles, first_cycle, group,
                            )
                            total_compressed += written
                            first_cycle += partial_cycles
                            archived_cycles = final_count
                        real_file.seek(real_head_offset + 8)
                        real_file.write(final_count.to_bytes(8, self._num_fmt, signed=False))
                        # The n_cycle patch must not eat into the sequential payloads.
                        real_file.seek(0, 2)
                        real_file.write(total_compressed.to_bytes(8, self._num_fmt, signed=False))
                    else:
                        raise TypeError(f'Unknown compress work kind {kind!r}.')
                except Exception as e:
                    if self._worker_error is None:
                        self._worker_error = e
                    message = f'Error: Failed to compress dump data due to "{e}"'
                    if self.logger is not None:
                        self.logger.error(message)
                    else:
                        warnings.warn(message, RuntimeWarning)
                finally:
                    for event in events:
                        event.set()
        finally:
            if staging_fd is not None and not staging_fd.closed:
                staging_fd.close()
            if real_file is not None and not real_file.closed:
                real_file.flush()
                real_file.close()


def compressed_dumper(
        path: str | None,
        mode: Literal['w', 'x', 'a'] = 'x',
        block_bytes: int = DEFAULT_BLOCK_BYTES,
        compressor: BaseArrayCompressor | None = None,
        disable: bool = False,
) -> CompressedArrayDumper | _ArrayDumperPlaceHolder:
    """
    Auxiliary factory mirroring :func:`structures_io_dumper` for compressed output.

    Args:
        path: Real output file path; ``None`` yields the inert placeholder.
        mode: File mode ('w', 'x', or 'a').
        block_bytes: Target uncompressed bytes per compression block.
        compressor: Optional custom :class:`BaseArrayCompressor` plugin;
            defaults to :class:`NumpyDodCompressor`.
        disable: If True, force the inert placeholder even when a path is given.

    Returns:
        A :class:`CompressedArrayDumper`, or the placeholder when ``path`` is
        ``None`` or ``disable`` is True.
    """
    if (not disable) and (path is not None):
        return CompressedArrayDumper(
            path=path,
            mode=mode,
            block_bytes=block_bytes,
            compressor=compressor,
        )
    return structures_io_dumper(path, mode, disable)


class CompressedDumpReader(ArrayDumpReader):
    """
    Reader for canonical ``BC`` compressed dumps.

    The file open/header validation, group traversal skeleton (``read``), HEAD
    record parsing (``_parse_arr_head``), name resolution, and close machinery
    are inherited unchanged; only the data-region interpretation differs:

    * ``_read_once`` walks the block sequence, decompresses each block that
      covers a requested cycle (per-array tag dispatch: ``RAW`` passthrough or
      the NDOD codec / a user-supplied decompressor), and validates the group
      trailer;
    * ``_skip_once`` walks block heads and skips payloads without decompressing.

    The parent class hardcodes the 'BM' magic inside ``__init__`` and stays
    untouched (project decision), so this class re-implements the ~30-line
    header validation for 'BC'.

    Note:
        Decompression always produces owned memory, so ``is_copy=False`` is
        rejected with an explicit error rather than silently degrading.
    """

    def __init__(self, path: str, compressors: Dict[bytes, BaseArrayCompressor] | None = None):
        """Validate the BC file head and prepare lazy group parsing.

        Args:
            path: Path to an existing compressed dump.
            compressors: Optional mapping from 4-byte tags to
                :class:`BaseArrayCompressor` plugins; entries extend or
                override the built-in NDOD decompressor. Each key must equal
                the mapped compressor's own ``tag``.

        Returns:
            None.

        Raises:
            RuntimeError: If the file is missing or the head is incomplete.
            ValueError: If endianness/magic/version validation fails, or a
                custom entry claims the reserved RAW tag.
            TypeError: If a custom compressor entry violates the protocol.
        """
        self._path = path
        self._ptr = 0
        self._dump_file = None
        self._mmp_f: mmap.mmap | None = None
        self._group_names: Dict[int, List[str]] = {}
        self._builtin_compressor = NumpyDodCompressor()
        self.set_compressors(compressors)
        try:
            with open(self._path, 'rb') as f:
                file_head = f.read(_FILE_HEAD_BYTES)
        except FileNotFoundError:
            raise RuntimeError(f'File `{self._path}` was not found.')
        if len(file_head) != _FILE_HEAD_BYTES:
            raise RuntimeError(f'The file head is not complete.')
        try_order_le = file_head[:2].decode('utf-16-le')
        try_order_be = file_head[:2].decode('utf-16-be')
        if try_order_le == '<':
            self._str_fmt = 'utf-16-le'
            self._num_fmt: Literal['little', 'big'] = 'little'
        elif try_order_be == '>':
            self._str_fmt = 'utf-16-be'
            self._num_fmt = 'big'
        else:
            raise ValueError(f'Unexpected endianness: {try_order_le}/{try_order_be}.')
        if len('a'.encode(self._str_fmt)) != 2:
            raise NotImplementedError(
                f'You may check here whether the encode format {self._str_fmt} is correct. '
                f'Normally it would not be added BOM at the start of bytes, thus resulting 2 bytes, but here string "a" '
                f'is encoded into {len("a".encode(self._str_fmt))} bytes instead.'
            )
        magik = file_head[2:6].decode(self._str_fmt)
        if magik != MAGIC_COMPRESSED:
            raise ValueError(
                f'File `{self._path}` is not a compressed dump (magic {magik!r}); '
                f'canonical "BM" files must be opened with ArrayDumpReader / read_dump_segments.'
            )
        v1 = int.from_bytes(file_head[6:7], self._num_fmt, signed=False)
        v2 = int.from_bytes(file_head[7:8], self._num_fmt, signed=False)
        self.db_version = (v1, v2)
        if self.db_version != self._SUPPORTED_DB_VERSION:
            expected = '.'.join(str(value) for value in self._SUPPORTED_DB_VERSION)
            raise ValueError(
                f'Database version {v1}.{v2} is not supported by '
                f'{type(self).__name__}; expected {expected}.'
            )
        self.n_groups = int.from_bytes(file_head[8:16], self._num_fmt, signed=False)
        self._ptr += _FILE_HEAD_BYTES

    def set_compressors(self, compressors: Dict[bytes, BaseArrayCompressor] | None) -> None:
        """Replace the tag-to-compressor mapping used for decompression.

        Args:
            compressors: Mapping from 4-byte tags to
                :class:`BaseArrayCompressor` plugins; ``None`` keeps only the
                built-in NDOD decompressor. Each key must equal the mapped
                compressor's own ``tag``.

        Returns:
            None. The new mapping takes effect at the next group read.

        Raises:
            TypeError: If a tag is not 4-byte ``bytes`` or a value violates
                the compressor protocol.
            ValueError: If a tag is the reserved RAW tag or disagrees with
                the mapped compressor's ``tag``.

        Note:
            The built-in NDOD decompressor is always registered first;
            entries extend or override it for their tags.
        """
        validated: Dict[bytes, BaseArrayCompressor] = {
            COMPRESSOR_TAG_NDOD: self._builtin_compressor,
        }
        if compressors is not None:
            for tag, compressor in compressors.items():
                validate_compressor(compressor)
                if not isinstance(tag, bytes) or len(tag) != 4:
                    raise TypeError(f'Compressor tags must be 4-byte bytes objects, got {tag!r}.')
                if tag == COMPRESSOR_TAG_RAW:
                    raise ValueError(
                        f'The tag {COMPRESSOR_TAG_RAW!r} is reserved for structural '
                        'passthrough and cannot be overridden by a custom compressor.'
                    )
                if tag != compressor.tag:
                    raise ValueError(
                        f'Mapping key {tag!r} disagrees with the compressor tag '
                        f'{compressor.tag!r}.'
                    )
                validated[tag] = compressor
        self._compressors = validated

    def _decompress_block(
            self,
            entries: List[Tuple[bytes, int, int]],
            payload: bytes | memoryview,
            n_cycles: int,
            dtypes: List[str],
            shapes: List[Tuple[int, ...]],
            strides: List[int],
            selected_cols: List[int] | None,
    ) -> Dict[int, np.ndarray]:
        """Decompress only the selected columns of one block payload.

        Args:
            entries: Per-array ``(tag, raw_len, comp_len)`` tuples.
            payload: Concatenated block payload (bytes or buffer view;
                slicing yields zero-copy per-column chunks).
            n_cycles: Cycles contained in the block.
            dtypes: Group dtype strings.
            shapes: Group shapes per array.
            strides: Group per-array byte strides (for raw_len validation).
            selected_cols: Column indices to decompress, or None for all.

        Returns:
            Mapping from column index to an array of shape
            ``(n_cycles, *shape)``.

        Raises:
            ValueError: On tag/raw_len/payload inconsistencies or an unknown
                tag without a matching decompressor.
        """
        wanted = set(range(len(entries))) if selected_cols is None else set(selected_cols)
        result: Dict[int, np.ndarray] = {}
        offset = 0
        for col, (tag, raw_len, comp_len) in enumerate(entries):
            chunk = payload[offset:offset + comp_len]
            offset += comp_len
            if col not in wanted:
                continue
            expected_raw = n_cycles * strides[col]
            if raw_len != expected_raw:
                raise ValueError(
                    f'Compressed dump integrity failure: column {col} raw_len {raw_len} '
                    f'disagrees with n_cycles * stride = {expected_raw}.'
                )
            if tag == COMPRESSOR_TAG_RAW:
                arrays = np.frombuffer(chunk, dtype=dtypes[col], count=raw_len // np.dtype(dtypes[col]).itemsize)
                result[col] = arrays.reshape(n_cycles, *shapes[col])
            else:
                compressor = self._compressors.get(tag)
                if compressor is None:
                    available = sorted(repr(key) for key in self._compressors)
                    raise ValueError(
                        f'Unknown compressor tag {tag!r} in file `{self._path}`; '
                        f'available tags: {", ".join(available)}. '
                        f'Pass a matching object via the `compressors` argument.'
                    )
                n_values = n_cycles * math.prod(shapes[col])
                flat = compressor.decompress(chunk, n_cycles, n_values)
                result[col] = np.asarray(flat).reshape(n_cycles, *shapes[col])
        if offset != len(payload):
            raise ValueError(
                f'Compressed dump integrity failure: block payload has {len(payload)} bytes '
                f'but entries account for {offset}.'
            )
        return result

    def _read_once(self, indices=-1, is_copy: bool = True,
                   indices_array: List[int] | None = None,
                   names: List[str] | None = None) -> Dict[str, object]:
        """Read selected cycles of the current group through block decompression.

        Args:
            indices: Cycle selection (list, slice, or int; -1 reads all).
            is_copy: Must be True; compressed dumps always decompress into memory.
            indices_array: Column indices to extract (mutually exclusive with names).
            names: Column names to extract.

        Returns:
            Dictionary with 'arrays' (cycle-major per selected column) and
            'names' entries, identical in shape to the parent implementation.

        Raises:
            ValueError: If ``is_copy`` is False or a selection is invalid.
            RuntimeError: If the block sequence or trailer is inconsistent.
        """
        if not is_copy:
            raise ValueError(
                'Compressed dumps always decompress into memory; `is_copy=False` is '
                'unavailable. Pass `is_copy=True`.'
            )
        try:
            n_cycles, n_arrays, dtypes, shapes, strides, file_names = self._parse_arr_head()
            if names is not None:
                if len(file_names) == 0:
                    raise RuntimeError(
                        f'`names` requested but file `{self._path}` has no array name metadata.'
                    )
                selected_cols = self._resolve_names(names, file_names)
            elif indices_array is not None:
                selected_cols = list(indices_array)
            else:
                selected_cols = None

            # Cycle selection mirrors the inline logic of the parent _read_once;
            # the parent class stays untouched by project decision.
            if isinstance(indices, list):
                if not min(indices) >= 0:
                    raise ValueError(f'elements in the `indices` must be >= 0, got {min(indices)}.')
                if not max(indices) < n_cycles:
                    raise ValueError(f'indices {max(indices)} out of range ({n_cycles} cycles).')
                cycle_indices = indices
            elif isinstance(indices, slice):
                _start, _stop, _step = indices.indices(n_cycles)
                if not (_start >= 0 and _stop <= n_cycles):
                    raise ValueError(f'indices {indices} out of range.')
                cycle_indices = range(_start, _stop, _step)
            elif isinstance(indices, int):
                if not indices < n_cycles:
                    raise ValueError(f'indices {indices} out of range ({n_cycles} cycles).')
                cycle_indices = range(n_cycles) if indices < 0 else [indices]
            else:
                raise TypeError(f'Expected List[int], slice, or int for indices, got {type(indices)}.')

            requested = set(cycle_indices)
            rows: Dict[int, List[np.ndarray]] = {}
            data_start = self._ptr
            pos = data_start
            archived = 0
            block_header_size = 18 + 20 * n_arrays
            # Section: block walk -- decompress only the blocks covering
            # requested cycles, then validate the group trailer against the
            # walked extent.
            while archived < n_cycles:
                self._mmp_f.seek(pos)
                block_first_cycle = int.from_bytes(self._mmp_f.read(8), self._num_fmt, signed=False)
                block_n_cycles = int.from_bytes(self._mmp_f.read(8), self._num_fmt, signed=False)
                block_n_arrays = int.from_bytes(self._mmp_f.read(2), self._num_fmt, signed=False)
                if block_n_arrays != n_arrays:
                    raise RuntimeError(
                        f'Block declares {block_n_arrays} arrays but the group has {n_arrays}.'
                    )
                if block_first_cycle != archived:
                    raise RuntimeError(
                        f'Block first_cycle {block_first_cycle} breaks the sequence (expected {archived}).'
                    )
                if block_n_cycles <= 0 or block_n_cycles > n_cycles - archived:
                    raise RuntimeError(
                        f'Block cycle count {block_n_cycles} exceeds the group remainder '
                        f'({n_cycles - archived}).'
                    )
                entries: List[Tuple[bytes, int, int]] = []
                for _ in range(n_arrays):
                    tag = self._mmp_f.read(4)
                    raw_len = int.from_bytes(self._mmp_f.read(8), self._num_fmt, signed=False)
                    comp_len = int.from_bytes(self._mmp_f.read(8), self._num_fmt, signed=False)
                    entries.append((tag, raw_len, comp_len))
                payload_total = sum(entry[2] for entry in entries)
                covered = sorted(
                    cycle for cycle in requested
                    if block_first_cycle <= cycle < block_first_cycle + block_n_cycles
                )
                if len(covered) > 0:
                    self._mmp_f.seek(pos + block_header_size)
                    payload = self._mmp_f.read(payload_total)
                    if len(payload) != payload_total:
                        raise RuntimeError('Truncated block payload in the compressed dump.')
                    decompressed = self._decompress_block(
                        entries, memoryview(payload), block_n_cycles, dtypes, shapes, strides, selected_cols,
                    )
                    active_cols = selected_cols if selected_cols is not None else list(range(n_arrays))
                    for cycle in covered:
                        row_offset = cycle - block_first_cycle
                        rows[cycle] = [decompressed[col][row_offset] for col in active_cols]
                pos += block_header_size + payload_total
                archived += block_n_cycles
            self._mmp_f.seek(pos)
            total_compressed = int.from_bytes(self._mmp_f.read(8), self._num_fmt, signed=False)
            walked = pos - data_start
            if total_compressed != walked:
                raise RuntimeError(
                    f'Group trailer total {total_compressed} disagrees with the walked block bytes {walked}.'
                )
            pos += 8
            self._ptr = pos
            self._mmp_f.seek(self._ptr)
            ret_names = [file_names[col] for col in selected_cols] if selected_cols is not None else file_names
            return {'arrays': [rows[cycle] for cycle in cycle_indices], 'names': ret_names}
        except Exception as e:
            self._tmp_close()
            raise RuntimeError(f'An error occurred while reading file {self._path}. ERROR: {e}.') from e

    def _skip_once(self) -> None:
        """Advance past the current group by walking block heads.

        Returns:
            None. Payloads are skipped without decompression; the trailer total
            is validated against the walked extent.

        Raises:
            RuntimeError: If the block sequence or trailer is inconsistent.
        """
        try:
            n_cycles, n_arrays, _dtypes, _shapes, _strides, _names = self._parse_arr_head()
            data_start = self._ptr
            pos = data_start
            archived = 0
            block_header_size = 18 + 20 * n_arrays
            while archived < n_cycles:
                self._mmp_f.seek(pos)
                block_first_cycle = int.from_bytes(self._mmp_f.read(8), self._num_fmt, signed=False)
                block_n_cycles = int.from_bytes(self._mmp_f.read(8), self._num_fmt, signed=False)
                block_n_arrays = int.from_bytes(self._mmp_f.read(2), self._num_fmt, signed=False)
                if block_first_cycle != archived:
                    raise RuntimeError(
                        f'Block first_cycle {block_first_cycle} breaks the sequence (expected {archived}).'
                    )
                if block_n_arrays != n_arrays:
                    raise RuntimeError(
                        f'Block declares {block_n_arrays} arrays but the group has {n_arrays}.'
                    )
                if block_n_cycles <= 0 or block_n_cycles > n_cycles - archived:
                    raise RuntimeError(
                        f'Block cycle count {block_n_cycles} exceeds the group remainder.'
                    )
                payload_total = 0
                for _ in range(n_arrays):
                    self._mmp_f.read(4)  # tag
                    self._mmp_f.read(8)  # raw_len
                    payload_total += int.from_bytes(self._mmp_f.read(8), self._num_fmt, signed=False)
                pos += block_header_size + payload_total
                archived += block_n_cycles
            self._mmp_f.seek(pos)
            total_compressed = int.from_bytes(self._mmp_f.read(8), self._num_fmt, signed=False)
            walked = pos - data_start
            if total_compressed != walked:
                raise RuntimeError(
                    f'Group trailer total {total_compressed} disagrees with the walked block bytes {walked}.'
                )
            pos += 8
            self._ptr = pos
            self._mmp_f.seek(self._ptr)
        except Exception as e:
            self._tmp_close()
            raise RuntimeError(f'An error occurred while reading file {self._path}. ERROR: {e}.') from e


def _read_compress_segments(
        path: str,
        indices: List[int] | slice | int = -1,
        is_copy: bool = True,
        compressors: Dict[bytes, BaseArrayCompressor] | None = None,
) -> List[dict]:
    """Read paired header/data groups of a compressed dump as segments.

    Shared by the four public readers, so every entry point enforces the same
    is_copy contract and group pairing.

    Args:
        path: Path to a ``BC`` compressed dump.
        indices: Cycle selection applied to every dynamic data group; header
            groups always read at their single stored cycle.
        is_copy: Must be True; compressed reading always decompresses into memory.
        compressors: Optional tag-to-compressor mapping for custom payloads.

    Returns:
        List of ``{'header': header, 'data': data}`` dictionaries in file order.

    Raises:
        EOFError: If groups cannot be paired or a header has multiple cycles.
        ValueError: If a group lacks stored names (BC files always carry them)
            or ``is_copy`` is False.
    """
    if not is_copy:
        raise ValueError(
            'Compressed dumps always decompress into memory; `is_copy=False` is '
            'unavailable. Pass `is_copy=True`.'
        )
    reader = CompressedDumpReader(path, compressors=compressors)
    if reader.n_groups % 2 != 0:
        raise EOFError(
            f'Expected paired header/data groups, got {reader.n_groups} groups.'
        )
    raw_headers = reader.read(groups=slice(0, None, 2), is_copy=is_copy)
    header_names = reader.names or {}
    raw_data = reader.read(
        groups=slice(1, None, 2), indices=indices, is_copy=is_copy
    )
    data_names = reader.names or {}

    segments = []
    for segment_index in range(reader.n_groups // 2):
        header_group_index = 2 * segment_index
        data_group_index = header_group_index + 1
        header_cycles = raw_headers[f'group{header_group_index}']
        data_cycles = raw_data[f'group{data_group_index}']
        if len(header_cycles) != 1:
            raise EOFError(
                f'Header group {header_group_index} must contain one cycle, '
                f'got {len(header_cycles)}.'
            )
        current_header_names = header_names.get(header_group_index)
        if current_header_names is None:
            raise ValueError(f'Compressed header group {header_group_index} has no names.')
        current_data_names = data_names.get(data_group_index)
        if current_data_names is None:
            raise ValueError(f'Compressed data group {data_group_index} has no names.')
        header = dict(zip(current_header_names, header_cycles[0]))
        data = {
            name: [cycle[column_index] for cycle in data_cycles]
            for column_index, name in enumerate(current_data_names)
        }
        segments.append({'header': header, 'data': data})
    return segments


def read_compress_dump_segments(
        path: str,
        indices: List[int] | slice | int = -1,
        is_copy: bool = True,
        compressors: Dict[bytes, BaseArrayCompressor] | None = None,
) -> List[dict]:
    """Return lossless ``BC`` trajectory segments with their own metadata.

    Lowest-level public reader for compressed dumps; appended runs are never
    merged, so heterogeneous metadata stays associated with its own group.

    Args:
        path: Path to a canonical compressed MD, MC, or optimizer dump.
        indices: Cycle selection applied independently to each dynamic group;
            a negative integer reads all cycles.
        is_copy: Must be True; compressed reading always decompresses into memory.
        compressors: Optional tag-to-compressor mapping for custom payloads.

    Returns:
        List of segment dictionaries in file order, each with a ``header``
        mapping of named static arrays and a ``data`` mapping whose values are
        lists of selected cycle arrays.

    Raises:
        EOFError: If groups cannot be paired or a header has multiple cycles.
        ValueError: If ``is_copy`` is False or a group lacks stored names.
    """
    return _read_compress_segments(
        path, indices=indices, is_copy=is_copy, compressors=compressors,
    )


def read_compress_md_traj(
        path: str,
        indices: List[int] | slice | int = -1,
        is_copy: bool = True,
        out_arrays: bool = False,
        compressors: Dict[bytes, BaseArrayCompressor] | None = None,
) -> BatchStructures | Dict[str, List[Any]]:
    """Read a molecular-dynamics trajectory from a compressed ``BC`` dump.

    Args:
        path: Path to the compressed binary MD dump file.
        indices: Frame indices selected independently in each dynamic group;
            a negative integer reads every frame.
        is_copy: Must be True; compressed reading always decompresses into memory.
        out_arrays: If False, require the standard ``Energy``, ``X``, ``V``,
            ``Force`` columns and construct :class:`BatchStructures`; if True,
            return every available dynamic column after per-sample splitting.
        compressors: Optional tag-to-compressor mapping for custom payloads.

    Returns:
        A :class:`BatchStructures` when ``out_arrays`` is False; otherwise a
        dictionary ``{name: [per_sample_value, ...]}`` in cycle-major order.

    Raises:
        ValueError: If a standard column is missing while ``out_arrays`` is
            False, or ``is_copy`` is False.
        EOFError: If header/data groups or dynamic cycle counts are inconsistent.
    """
    segments = read_compress_dump_segments(
        path, indices=indices, is_copy=is_copy, compressors=compressors,
    )
    if out_arrays:
        return _combine_split_segment_columns(segments)
    return _append_segment_structures(
        segments,
        required_names=('Energy', 'X', 'V', 'Force'),
        include_force=True,
        include_velocity=True,
    )


def read_compress_mc_traj(
        path: str,
        indices: List[int] | slice | int = -1,
        is_copy: bool = True,
        out_arrays: bool = False,
        compressors: Dict[bytes, BaseArrayCompressor] | None = None,
) -> BatchStructures | Dict[str, List[Any]]:
    """Read a Monte-Carlo trajectory from a compressed ``BC`` dump.

    Args:
        path: Path to the compressed binary MC dump file.
        indices: Frame indices selected independently in each dynamic group;
            a negative integer reads every frame.
        is_copy: Must be True; compressed reading always decompresses into memory.
        out_arrays: If False, require ``Energy`` and ``X`` and construct
            :class:`BatchStructures`; if True, return all available dynamic
            columns after per-sample splitting.
        compressors: Optional tag-to-compressor mapping for custom payloads.

    Returns:
        A :class:`BatchStructures` when ``out_arrays`` is False; otherwise a
        dictionary ``{name: [per_sample_value, ...]}`` in cycle-major order.

    Raises:
        ValueError: If ``Energy``/``X`` are missing while ``out_arrays`` is
            False, or ``is_copy`` is False.
        EOFError: If header/data groups or dynamic cycle counts are inconsistent.
    """
    segments = read_compress_dump_segments(
        path, indices=indices, is_copy=is_copy, compressors=compressors,
    )
    if out_arrays:
        return _combine_split_segment_columns(segments)
    return _append_segment_structures(
        segments,
        required_names=('Energy', 'X'),
        include_force=False,
        include_velocity=False,
    )


def read_compress_opt_structures(
        path: str,
        indices: List[int] | slice | int = -1,
        is_copy: bool = True,
        only_opt: bool = False,
        out_arrays: bool = False,
        compressors: Dict[bytes, BaseArrayCompressor] | None = None,
) -> BatchStructures | Dict[str, List[Any]]:
    """Read structures from a compressed optimization trajectory dump.

    Args:
        path: Path to the compressed binary optimization dump file.
        indices: Cycle indices selected independently in each dynamic group;
            a negative integer reads every cycle.
        is_copy: Must be True; compressed reading always decompresses into memory.
        only_opt: If True, retain only the final selected cycle of every
            dynamic column after all data groups have been merged.
        out_arrays: If False, require ``Energy``, ``X``, and ``Force`` and
            construct :class:`BatchStructures`; if True, return all available
            dynamic columns after per-sample splitting.
        compressors: Optional tag-to-compressor mapping for custom payloads.

    Returns:
        A :class:`BatchStructures` of selected snapshots when ``out_arrays``
        is False; otherwise a dictionary ``{name: [per_sample_value, ...]}``.

    Raises:
        ValueError: If ``Energy``/``X``/``Force`` are missing while
            ``out_arrays`` is False, or ``is_copy`` is False.
        EOFError: If header/data groups or dynamic cycle counts are inconsistent.
    """
    segments = read_compress_dump_segments(
        path, indices=indices, is_copy=is_copy, compressors=compressors,
    )
    if only_opt:
        segments = _select_final_dump_cycle(segments)
    if out_arrays:
        return _combine_split_segment_columns(segments)
    return _append_segment_structures(
        segments,
        required_names=('Energy', 'X', 'Force'),
        include_force=True,
        include_velocity=False,
    )


__all__ = [
    'MAGIC_COMPRESSED',
    'DEFAULT_BLOCK_BYTES',
    'HEADER_ZONE_BYTES',
    'RingBuffer',
    'CompressedArrayDumper',
    'compressed_dumper',
    'CompressedDumpReader',
    'read_compress_dump_segments',
    'read_compress_md_traj',
    'read_compress_mc_traj',
    'read_compress_opt_structures',
]