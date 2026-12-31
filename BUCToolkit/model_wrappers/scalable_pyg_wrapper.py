#  Copyright (c) 2026.12.29, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: model_wrappers/scalable_pyg_wrapper.py
#  Environment: Python 3.12
"""Distributed multi-device PyG evaluation wrapper (flat rank-per-device).

All distribution is hidden inside ``Energy``/``Grad``: engines call the
ordinary wrapper protocol ``func(X, *args, **kwargs) -> energies`` of shape
``(n_batch,)`` and ``grad_func(X, *args, **kwargs) -> forces`` in the layout
of ``X``, and receive exactly those two tensor contracts. Ranks,
communication, partitions, and reassembly never leave this module.

The public behavior follows the universal wrapper cache idiom: an ``Energy``
round is a paired evaluation — one model forward per rank produces the
energies and the raw forces together — and ``Grad`` invalidates on coordinate
change, consumes the cached forces when they match (zero communication), and
otherwise runs one distributed grad round.

Architecture:

- Flat ranks: one rank = one device = one evaluator replica. The LPT
  assignment inside ``PygScalableSplitter`` therefore uses plain unit-capacity
  greedy balancing, and heterogeneous device counts per node need no special
  case — a node simply hosts more ranks.
- Rank 0 drives and evaluates: remote requests are dispatched (isend
  pipeline) before rank 0 evaluates its own share, so the remote model work
  overlaps the local model work. Non-zero ranks are diverted by the package
  entry gate and run the ``slave_calc`` command loops.
- Communication goes through ``BaseMPI`` with generation-tagged commands,
  acknowledgements, and status-before-tensor replies. The process group is
  borrowed, never destroyed.
- Rank-0 construction broadcasts the ``construction_info`` envelope (the
  wire format lives in ``Bases/Distribution/WorkerTasks/README.md``): both
  module sources, class names in construction order, per-class data
  arguments — a dependency hole (``ArgsPointer([0])``) names the model
  instance the evaluator receives — plus the heap and the device list. No
  model object is pickled, and no path travels on the wire.

The evaluator must follow the pyg pairing convention (``Energy`` produces the
forces of the same forward); a worker raises when they are missing.
"""
import traceback
from typing import Any, Dict, List, Tuple

import torch as th

from BUCToolkit.Bases.Distribution.MPI import BaseMPI, _SingleRankComm, mpi_init
from BUCToolkit.Bases.Distribution.WorkerTasks import ArgsPointer
from BUCToolkit.utils._CheckModules import read_module_source
from BUCToolkit.utils.exceptions import FatalError
from BUCToolkit.utils.function_utils import _BaseWrapper, compare_tensors

from .multi_devices_wrappers_mp import _slice_shared_attribute


class _ScalablePygWrapper(_BaseWrapper):
    """Expose synchronous PyG energy and gradient calls across distributed ranks.

    Rank 0 owns the simulation-facing state and dispatches model evaluation
    to the other ranks; every rank evaluates its assigned share of the batch
    with its own evaluator replica. The engine only ever sees ``Energy``,
    ``Grad``, ``to``, ``eval``, and ``close``.

    Args:
        evaluator: An instantiated wrapper whose ``Energy``/``Grad`` run on
            rank 0's device; workers rebuild their copies from the envelope.
        devices_list: One device per rank; ``devices_list[0]`` is the master.
        pos_attr_name: Graph attribute containing Cartesian coordinates.
        shared_attr: Ordered synchronized graph attribute names; must include
            the coordinate attribute.
        is_dynamic_workload: Whether active ranks shrink as the workload
            decreases (calibrated once, per splitter).
        model_config: Model construction keywords, broadcast to the workers.
        comm: Backend; ``None`` creates one through :func:`mpi_init` (the
            backend comes from ``BUCTOOLKIT_MPI_BACKEND``).
        master_addr: Optional rank-0 rendezvous address (join state only).
        master_port: Optional rank-0 rendezvous port (join state only).
        dist_timeout: Optional rendezvous and operation timeout in seconds.

    Raises:
        TypeError: If an argument has an invalid type.
        ValueError: If ``shared_attr`` or ``devices_list`` is invalid.
        RuntimeError: If constructed off rank 0, or no launcher process
            group exists and ``comm`` is ``None``.
        FatalError: If a remote rank fails to construct its evaluator.

    Note:
        Non-zero ranks are diverted as workers by the package entry gate.
        The caller owns the rank-0 evaluator's lifecycle: ``close`` stops
        the remote ranks but never closes the evaluator. One wrapper per
        process — ``close`` ends the worker ranks, so a second construction
        finds no worker-side counterpart. No code path destroys the process
        group.
    """

    _WRAPPER_TYPE = 'scalable_pyg'

    def __init__(
            self,
            evaluator: _BaseWrapper,
            devices_list: List[str | th.device],
            pos_attr_name: str = 'pos',
            shared_attr: List[str] | None = None,
            is_dynamic_workload: bool = False,
            model_config: Dict[str, Any] | None = None,
            comm: BaseMPI | None = None,
            master_addr: str | None = None,
            master_port: int | str | None = None,
            dist_timeout: float | None = None,
    ) -> None:
        if not isinstance(evaluator, _BaseWrapper):
            raise TypeError(
                f'`evaluator` must be a `_BaseWrapper`, but got {type(evaluator)}.'
            )
        if type(is_dynamic_workload) is not bool:
            raise TypeError(
                f'is_dynamic_workload must be a bool, but got {type(is_dynamic_workload)}.'
            )
        if shared_attr is None:
            shared_attr = [pos_attr_name]
        if not isinstance(shared_attr, (list, tuple)):
            raise TypeError(
                f'shared_attr must be a list of attribute names, but got {type(shared_attr)}.'
            )
        if len(shared_attr) == 0:
            raise ValueError('shared_attr must contain at least the coordinate attribute.')
        if any(not isinstance(attr_name, str) for attr_name in shared_attr):
            raise TypeError('Every shared_attr entry must be a str.')
        if len(set(shared_attr)) != len(shared_attr):
            raise ValueError('shared_attr contains duplicated attribute names.')
        if pos_attr_name not in shared_attr:
            raise ValueError(
                f'shared_attr must include the coordinate attribute {pos_attr_name!r}.'
            )
        if not isinstance(devices_list, (list, tuple)):
            raise TypeError(
                f'`devices_list` must be a list of devices, but got {type(devices_list)}.'
            )
        # Resolve every entry eagerly: an invalid device must fail here with a
        # clear message, not late on a worker or at the first staging copy.
        # An unsupported entry type keeps its TypeError (DEVELOPMENT.md §9);
        # an invalid device value becomes a ValueError.
        try:
            resolved_devices_list = [str(th.device(device)) for device in devices_list]
        except RuntimeError as exc:
            raise ValueError(
                f'`devices_list` contains an invalid device: {exc}'
            ) from exc
        if comm is None:
            comm = mpi_init(
                master_addr=master_addr,
                master_port=master_port,
                timeout=dist_timeout,
            )
            # The sentinel means "no launcher process group": fail here with
            # the clear message instead of late at the first collective.
            if isinstance(comm, _SingleRankComm):
                raise RuntimeError(
                    '_ScalablePygWrapper requires a distributed launcher process '
                    'group; the launcher environment (RANK, WORLD_SIZE, '
                    'MASTER_ADDR) is incomplete. Launch with torchrun (or an '
                    'equivalent launcher) or pass an explicit comm.'
                )
        # The master broadcasts from rank 0 and dispatches to ranks 1..size-1;
        # a non-zero rank cannot drive those roles. Error loudly instead of
        # running as a fake master (legacy house-style guard).
        if comm.rank != 0:
            raise RuntimeError(
                '_ScalablePygWrapper must be constructed on distributed rank 0; '
                'non-zero ranks are diverted as workers by the package entry '
                'gate.'
            )
        # The flat layout binds one device per rank; the world size is known
        # only after the process group exists, so this check follows comm.
        if len(devices_list) != comm.size:
            raise ValueError(
                f'`devices_list` must provide exactly one device per rank, but '
                f'got {len(devices_list)} devices for world size {comm.size}.'
            )
        super().__init__(evaluator._model)
        self._evaluator = evaluator
        self.devices_list: List[str] = resolved_devices_list
        self.master_device = self.devices_list[0]
        self.pos_attr_name = pos_attr_name
        self.shared_attr = list(shared_attr)
        self._extra_shared_attrs = [
            attr_name for attr_name in self.shared_attr
            if attr_name != pos_attr_name
        ]
        self.is_dynamic_workload = is_dynamic_workload
        self.model_config = dict(model_config) if model_config is not None else dict()
        self._comm = comm
        # ``Energy`` retains the exact input object in X and the paired raw
        # forces; the next matching ``Grad`` consumes those forces once
        # instead of repeating model inference (the universal idiom).
        self.X = None
        self._splitter = None
        self._grad_splitter = None
        # Closing is terminal; a fatal failure is retained so every later
        # public call fails consistently with the original cause chained.
        self._closed = False
        self._close_cause = None
        self._failed_ranks = set()
        self._generation = 0
        # Caches avoiding graph reconstruction and worker reconfiguration:
        # the graph signature guards the atom counts, and the per-rank
        # (signature, structure_indices) key guards the configure commands.
        self._graph_signature_cache = None
        self._atom_counts_cache = None
        self._remote_subgraph_cache: Dict[int, Tuple] = dict()
        # Wake the worker ranks: the construction envelope travels now, and
        # every replica must be confirmed before the first public call.
        # Section: build the construction_info envelope (the wire protocol is
        #   documented in the class docstring): both module sources in
        #   construction order, per-class data arguments, the heap, and the
        #   device list.
        model = evaluator._model
        model_class = type(model)
        evaluator_class = type(evaluator)
        model_source = read_module_source(model_class.__module__)
        evaluator_source = read_module_source(evaluator_class.__module__)
        construction_info = {
            'code': {
                'src': model_source + '\n\n' + evaluator_source,
                'classes': [model_class.__name__, evaluator_class.__name__],
            },
            'data': {
                # The evaluator's first positional argument is the model
                # instance (class index 0): an ArgsPointer hole refilled on
                # every worker from the instances it constructs in order.
                'args': [tuple(), ArgsPointer([0])],
                'kwargs': [
                    dict(self.model_config),
                    {'pos_attr_name': self.pos_attr_name},
                ],
            },
            'heap': {
                'state_dict': {
                    name: tensor.detach().to('cpu')
                    for name, tensor in model.state_dict().items()
                },
                'pos_attr_name': self.pos_attr_name,
                'shared_attr': list(self.shared_attr),
            },
            'environ': {
                'devices_list': list(self.devices_list),
            },
        }
        # Section: broadcast the envelope;
        #  every rank reports its status —
        #  including the failed ones, so the collection never waits for a dead
        #  rank. A failed rank is told nothing further; healthy ranks receive
        #  ``close`` before the fatal error is raised.
        self._comm.bcast_object(construction_info, root=0)
        gathered = self._comm.allgather_object({'status': None})
        init_errors: List[Tuple[int, str]] = list()
        for rank in range(1, self._comm.size):
            item = gathered[rank]
            if not isinstance(item, dict):
                init_errors.append((rank, f'invalid initialization reply {item!r}'))
                continue
            status = item.get('status')
            if status is not None:
                init_errors.append((rank, str(status)))
        if len(init_errors) > 0:
            # close() tells the healthy evaluators to exit (they are already
            # waiting in their command loops) and skips the failed ranks.
            details = '; '.join(
                f'rank {rank}: {message}' for rank, message in init_errors
            )
            raise self._record_fatal_error(
                f'Failed to initialize distributed workers: {details}',
                failed_ranks=[rank for rank, _ in init_errors],
            )

    def set_splitter(self, splitter: Any, grad_splitter: Any = None) -> None:
        """Inject the energy and gradient partitioners.

        ``splitter`` serves the Energy rounds (``kind='structure'``),
        ``grad_splitter`` the Grad rounds (``kind='atom'``); their arguments
        may differ.

        Args:
            splitter: Splitter for the Energy rounds; required by ``Energy``.
            grad_splitter: Splitter for the Grad rounds; required when a
                ``Grad`` call misses the forces cache.

        Raises:
            TypeError: If a non-None candidate misses a protocol method or
                the per-rank index stashes.
            ValueError: If the type tag, world size, or dynamic-workload flag
                disagrees with this wrapper.
        """
        for name, candidate in (('splitter', splitter), ('grad_splitter', grad_splitter)):
            if candidate is None:
                continue
            missing = [
                method_name for method_name in ('reset', 'cut', 'push', 'take_output')
                if not callable(getattr(candidate, method_name, None))
            ]
            if len(missing) > 0:
                raise TypeError(
                    f'`{name}` must implement the splitter protocol (missing: '
                    f'{missing}), but got {type(candidate)}.'
                )
            # The distributed rounds need the full scalable splitter contract:
            # the type tag (the make_block_wrapper idiom), the per-rank index
            # stashes, the rank count, and the dynamic-workload agreement.
            candidate_type = getattr(candidate, '_SPLITTER_TYPE', None)
            if candidate_type != self._WRAPPER_TYPE:
                raise ValueError(
                    f'`{name}._SPLITTER_TYPE` must be {self._WRAPPER_TYPE!r} '
                    f'for this wrapper, but got {candidate_type!r}.'
                )
            for attribute in ('block_structure_indices', 'block_atom_indices'):
                if not hasattr(candidate, attribute):
                    raise TypeError(
                        f'`{name}` must expose the `{attribute}` stashes of '
                        f'the scalable splitter protocol, but got '
                        f'{type(candidate)}.'
                    )
            candidate_world_size = getattr(candidate, 'world_size', None)
            if (candidate_world_size is not None
                    and candidate_world_size != self._comm.size):
                raise ValueError(
                    f'`{name}` was built for world size '
                    f'{candidate_world_size}, but this wrapper runs on '
                    f'{self._comm.size} ranks.'
                )
            candidate_dynamic = getattr(candidate, 'is_dynamic_workload', None)
            if (candidate_dynamic is not None
                    and candidate_dynamic != self.is_dynamic_workload):
                raise ValueError(
                    f'`{name}` has is_dynamic_workload={candidate_dynamic}, '
                    f'but this wrapper was built with '
                    f'is_dynamic_workload={self.is_dynamic_workload}.'
                )
        self._splitter = splitter
        self._grad_splitter = grad_splitter

    def purge_cache(self) -> None:
        """Release the cached coordinates and paired forces."""
        self.X = None
        self.forces = None

    def _raise_closed_error(self, *args: Any, **kwargs: Any) -> None:
        """Raise the terminal closed-state error for any later public call."""
        if self._close_cause is not None:
            raise FatalError(
                'The scalable wrapper was closed after a fatal error.'
            ) from self._close_cause
        raise FatalError('The scalable wrapper has been closed.')

    def _record_fatal_error(
            self, message: str, failed_ranks: List[int] | None = None
    ) -> FatalError:
        """Record a fatal error, close resources, and return the error to raise.

        ``failed_ranks`` names remote ranks skipped when close commands are
        broadcast.
        """
        error = RuntimeError(message)
        self._close_cause = error
        if failed_ranks is not None:
            self._failed_ranks.update(int(rank) for rank in failed_ranks)
        self.close()
        return FatalError(f'An Error Occurred during model calculation: {message}')

    def _recover_after_failure(self) -> None:
        """Reset the splitters and purge the caches after a failed round."""
        try:
            if self._splitter is not None:
                self._splitter.reset()
            if self._grad_splitter is not None:
                self._grad_splitter.reset()
        finally:
            self.purge_cache()

    def _dispatch_command_with_ack(
            self, command: str, payloads: Dict[int, Any]
    ) -> None:
        """Send one command with per-rank payloads and wait for every ack.

        A failure leaves the not-yet-visited ranks' acks unconsumed; they
        are drained best effort before the fatal error is recorded.

        Args:
            command: Command name understood by the remote evaluator.
            payloads: Mapping from remote rank to its command payload; ranks
                absent from the mapping are not contacted.

        Raises:
            FatalError: If a rank fails to receive or acknowledge the command.
        """
        if len(payloads) == 0:
            return
        self._generation += 1
        generation = self._generation
        # Send every request before waiting for any ack so all ranks process
        # the same generation concurrently.
        sent_ranks: List[int] = list()
        for rank, payload in payloads.items():
            try:
                self._comm.send_object((command, generation, payload), rank)
                sent_ranks.append(rank)
            except Exception as exc:
                # The ranks before this one received the command and will
                # reply; the failing rank and the ones after it never saw
                # it and must not be drained.
                self._drain_pending_acks(sent_ranks, generation)
                raise self._record_fatal_error(
                    f'Failed to send {command} to rank {rank}: {exc}',
                    failed_ranks=[rank],
                ) from exc
        payload_ranks = list(payloads)
        for index, rank in enumerate(payload_ranks):
            try:
                ack = self._comm.recv_object(rank)
            except Exception as exc:
                self._drain_pending_acks(payload_ranks[index + 1:], generation)
                raise self._record_fatal_error(
                    f'Failed to receive {command} acknowledgement from rank '
                    f'{rank}: {exc}',
                    failed_ranks=[rank],
                ) from exc
            # The generation check prevents a stale reply from a previous
            # synchronous dispatch being accepted as this command's result.
            if (
                    not isinstance(ack, tuple)
                    or len(ack) < 3
                    or ack[0] != 'ack'
                    or ack[1] != generation
                    or ack[2] is not None
            ):
                self._drain_pending_acks(payload_ranks[index + 1:], generation)
                raise self._record_fatal_error(
                    f'Rank {rank} failed during {command}: {ack!r}',
                    failed_ranks=[rank],
                )

    def _drain_pending_acks(self, ranks: List[int], generation: int) -> None:
        """Best-effort consume the acknowledgements of a failed dispatch.

        Every dispatched rank sends exactly one ack per command; draining
        keeps their sends and exits from depending on transport buffering.

        Args:
            ranks: Ranks whose acks are still unconsumed, in dispatch order.
            generation: The dispatched generation; stale acks are skipped.
        """
        for rank in ranks:
            try:
                ack = self._comm.recv_object(rank)
            except Exception:
                continue
            if (not isinstance(ack, tuple) or len(ack) < 3
                    or ack[0] != 'ack' or ack[1] != generation):
                continue

    def _master_calc(
            self,
            splitter: Any,
            func: Any,
            selector: str,
            X: th.Tensor,
            args: Tuple[Any, ...],
            kwargs: Dict[str, Any],
    ) -> Tuple[Any, List[Any]]:
        """Run one distributed evaluation round.

        The round validates its inputs, computes the graph signature, cuts
        the partition, slices the shared attributes, configures the changed
        ranks, dispatches the run command with the isend pipeline (rank 0's
        local share overlapping the remote work), collects every share
        (status before tensors, rank order), and pushes the outputs into
        ``splitter``.

        Args:
            splitter: Splitter executing this round.
            func: The evaluator callable (``Energy`` or ``Grad``).
            selector: ``'energy'`` or ``'grad'`` — the workers' method and
                reply shapes.
            X: Coordinate batch on the master device.
            args: Positional arguments after ``X``; ``args[0]`` is the graph.
            kwargs: Keyword arguments forwarded to the evaluator.

        Returns:
            ``(local_forces, remote_forces)``: paired raw-force chunks in
            rank order (rank 0 first), ``None`` entries for ``'grad'``.

        Raises:
            TypeError: If an input has an invalid type.
            ValueError: If the counts disagree or the batch is empty.
            FatalError: If any rank fails or the protocol is violated.
        """
        if not th.is_tensor(X):
            raise TypeError(f'X must be a torch.Tensor, but got {type(X)}.')
        if X.ndim < 2 or X.shape[-1] != 3:
            raise ValueError(
                f'X must end in Cartesian dimension 3, but got shape {tuple(X.shape)}.'
            )
        if len(args) == 0:
            raise ValueError(
                '`args` must provide the graph batch at `args[0]` according to the convention of pyg.'
            )
        graph = args[0]
        has_graph_interface = (
            hasattr(graph, 'keys')
            and hasattr(graph, 'to_data_list')
            and hasattr(graph, 'batch')
        )
        if not has_graph_interface:
            raise TypeError(
                f'graph must provide keys, to_data_list(), and batch, but got {type(graph)}.'
            )
        if not th.is_tensor(graph.batch):
            raise TypeError(
                f'graph.batch must be a torch.Tensor, but got {type(graph.batch)}.'
            )
        # pyg wrapper convention: arg[0] should be the PyG Batch object.
        batch_scatter = getattr(args[0], 'batch', None) if len(args) > 0 else None
        batch_scatter = batch_scatter if isinstance(batch_scatter, th.Tensor) else None
        # Section: signature, counts, and staging.
        #   The signature guards the
        #   configuration caches: registered shared attributes are excluded
        #   because they change every step and are synchronized by the run path
        #   instead; every retained tensor is identified by storage, layout,
        #   device, dtype, and version so in-place metadata changes invalidate
        #   the cached partitions.
        keys = graph.keys() if callable(graph.keys) else graph.keys
        graph_attributes = list()
        for key in sorted(keys):
            if key in self.shared_attr:
                continue
            value = getattr(graph, key)
            if th.is_tensor(value):
                value_signature = (
                    value.untyped_storage().data_ptr(), value.storage_offset(),
                    tuple(value.shape), tuple(value.stride()), value.device,
                    value.dtype, value._version,
                )
            elif isinstance(value, (str, int, float, bool, type(None))):
                value_signature = value
            else:
                value_signature = (id(value), type(value))
            graph_attributes.append((key, value_signature))
        graph_signature = (id(graph), type(graph), tuple(graph_attributes))
        if graph_signature != self._graph_signature_cache:
            atom_counts = th.bincount(graph.batch).to('cpu').tolist()
        else:
            atom_counts = self._atom_counts_cache
        n_atom = sum(atom_counts)
        if X.numel() != n_atom * 3:
            raise ValueError(
                f'X and graph contain different atom counts: {X.numel() // 3} and {n_atom}.'
            )
        if len(atom_counts) == 0 or n_atom == 0:
            raise ValueError('ERROR in model wrapper: Got an empty input.')
        setattr(graph, self.pos_attr_name, X.reshape(-1, 3).contiguous())
        x_cpu = X.detach().reshape(-1, 3).to('cpu').contiguous()
        # Section: partition and shared-attribute slicing.
        blocks = splitter.cut(
            x_cpu, None, args, kwargs, batch_scatter,
            split_kwargs={'cache_key': graph_signature},
        )
        self._graph_signature_cache = graph_signature
        self._atom_counts_cache = atom_counts
        extra_values: List[Dict[str, th.Tensor]] = [
            dict() for _ in range(len(splitter.block_atom_indices))
        ]
        structure_indices_list = splitter.block_structure_indices
        atom_indices_list = splitter.block_atom_indices
        for attr_name in self._extra_shared_attrs:
            attr_value = getattr(graph, attr_name, None)
            if not th.is_tensor(attr_value):
                raise TypeError(
                    f'Shared attribute "{attr_name}" must be a torch.Tensor, '
                    f'but got {type(attr_value)}.'
                )
            attr_value_cpu = attr_value.detach().to('cpu').contiguous()
            for rank in range(len(structure_indices_list)):
                extra_values[rank][attr_name] = _slice_shared_attribute(
                    attr_value_cpu, attr_name,
                    structure_indices_list[rank], atom_indices_list[rank],
                    atom_counts,
                )
        # Section: send local graph configuration only when it changed.
        #   The cache key is the legacy (graph_signature, structure_indices) pair,
        #   so alternating Energy and Grad rounds with an unchanged graph reuse
        #   the workers' configured subgraphs even across the two splitters.
        configure_payloads: Dict[int, Dict[str, Any]] = dict()
        for rank in range(1, len(blocks)):
            config_key = (graph_signature, tuple(structure_indices_list[rank]))
            if self._remote_subgraph_cache.get(rank) != config_key:
                configure_payloads[rank] = {
                    'graph': blocks[rank][1][0],
                    'n_atom': blocks[rank][0].shape[0],
                }
        if len(configure_payloads) > 0:
            self._dispatch_command_with_ack('configure', configure_payloads)
            for rank in configure_payloads:
                self._remote_subgraph_cache[rank] = (
                    graph_signature, tuple(structure_indices_list[rank])
                )
        # Section: dispatch, local share, collection, and push.
        dtype = X.dtype
        self._generation += 1
        generation = self._generation
        grad_enabled = th.is_grad_enabled()
        send_requests = list()
        for rank in range(1, len(blocks)):
            block_x, block_args, block_kwargs = blocks[rank]
            try:
                self._comm.send_object(
                    (
                        'run', generation,
                        (
                            grad_enabled, dtype, selector,
                            tuple(block_args[1:]), block_kwargs,
                        ),
                    ),
                    rank,
                )
                send_requests.append(self._comm.isend(block_x.contiguous(), rank))
                for attr_name in self._extra_shared_attrs:
                    send_requests.append(
                        self._comm.isend(
                            extra_values[rank][attr_name].contiguous(), rank
                        )
                    )
            except Exception as exc:
                # The ranks before this one were dispatched and will reply;
                # the ranks after it never saw a command and must not be
                # drained — they wait for a command that never comes.
                self._drain_pending_results(
                    splitter, blocks, selector, dtype, generation, 1, rank
                )
                raise self._record_fatal_error(
                    f'Failed to send evaluation input to rank {rank}: {exc}',
                    failed_ranks=[rank],
                ) from exc
        try:
            self._comm.waitall(send_requests)
        except Exception as exc:
            # Every rank was dispatched; drain all pending replies before
            # recording (replies from unreachable ranks fail inside the
            # drain, where they are swallowed).
            self._drain_pending_results(
                splitter, blocks, selector, dtype, generation, 1, len(blocks)
            )
            raise self._record_fatal_error(
                f'Failed to complete the evaluation input dispatch: {exc}'
            ) from exc

        # Section: rank 0's local share.
        # Rank 0's subgraph never leaves this process, so setting device-resident shared attributes on it is safe.
        local_block_x, local_block_args, local_block_kwargs = blocks[0]
        local_subgraph = local_block_args[0]
        for attr_name, attr_value in extra_values[0].items():
            setattr(local_subgraph, attr_name, attr_value.to(self.master_device))
        local_x = local_block_x.to(self.master_device)
        local_forces = None
        try:
            local_output = func(local_x, *local_block_args, **local_block_kwargs)
            if selector == 'energy':
                local_forces = self._evaluator.forces
                if local_forces is None:
                    raise RuntimeError('Rank 0 local evaluation did not produce forces.')
                local_output = local_output.detach().reshape(-1).to(
                    'cpu', non_blocking=False
                ).contiguous()
                local_forces = local_forces.detach().reshape(-1, 3).to(
                    'cpu', non_blocking=False
                ).contiguous()
            else:
                local_output = local_output.detach().reshape(-1, 3).to(
                    'cpu', non_blocking=False
                ).contiguous()
        except Exception as exc:
            # Every dispatched rank still owes a reply; drain it so the
            # workers' sends and exits never depend on transport buffering.
            self._drain_pending_results(splitter, blocks, selector, dtype, generation, 1, len(blocks))
            raise self._record_fatal_error(
                f'Rank 0 local evaluation failed: {exc}'
            ) from exc
        splitter.push(local_output)

        # Section: collect remote results in rank order. The status object is
        # received before the tensor payloads so a failed evaluator is
        # reported without rank 0 blocking on a tensor receive.
        remote_forces = list()
        for rank in range(1, len(blocks)):
            try:
                status = self._comm.recv_object(rank)
            except Exception as exc:
                self._drain_pending_results(splitter, blocks, selector, dtype, generation, rank + 1, len(blocks))
                raise self._record_fatal_error(
                    f'Failed to receive evaluation result from rank {rank}: {exc}',
                    failed_ranks=[rank],
                ) from exc
            if (
                    not isinstance(status, tuple)
                    or len(status) < 3
                    or status[0] != 'result'
                    or status[1] != generation
            ):
                self._drain_pending_results(splitter, blocks, selector, dtype, generation, rank + 1, len(blocks))
                raise self._record_fatal_error(
                    f'Rank {rank} reported a malformed or mismatched result '
                    f'status: {status!r}',
                    failed_ranks=[rank],
                )
            if status[2] is not None:
                self._drain_pending_results(splitter, blocks, selector, dtype, generation, rank + 1, len(blocks))
                raise self._record_fatal_error(
                    f'Rank {rank} failed during model evaluation:\n{status[2]}',
                    failed_ranks=[rank],
                )
            n_atom_block = blocks[rank][0].shape[0]
            try:
                if selector == 'energy':
                    # Energies are per structure; the block's coordinate rows
                    # count atoms. The two counts differ for every rank.
                    n_struct_block = len(splitter.block_structure_indices[rank])
                    energies_cpu = th.empty(n_struct_block, dtype=dtype)
                    forces_cpu = th.empty((n_atom_block, 3), dtype=dtype)
                    self._comm.recv(energies_cpu, rank)
                    self._comm.recv(forces_cpu, rank)
                    splitter.push(energies_cpu)
                else:
                    gradient_cpu = th.empty((n_atom_block, 3), dtype=dtype)
                    self._comm.recv(gradient_cpu, rank)
                    splitter.push(gradient_cpu)
            except Exception as exc:
                self._drain_pending_results(splitter, blocks, selector, dtype, generation, rank + 1, len(blocks))
                raise self._record_fatal_error(
                    f'Failed to receive evaluation result from rank {rank}: {exc}',
                    failed_ranks=[rank],
                ) from exc
            remote_forces.append(forces_cpu if selector == 'energy' else None)
        return local_forces, remote_forces

    def _drain_pending_results(
            self,
            splitter: Any,
            blocks: List[Tuple[th.Tensor, Tuple[Any, ...], Dict[str, Any]]],
            selector: str,
            dtype: Any,
            generation: int,
            start_rank: int,
            end_rank: int,
    ) -> None:
        """Best-effort consume the result replies of a dispatched round.

        Only ranks in ``[start_rank, end_rank)`` may be drained: earlier
        replies were consumed or the peer is dead, and later ranks were
        never dispatched — draining them would block on a command that
        never comes.

        Args:
            splitter: The round's splitter; its stashes size the replies.
            blocks: The cut blocks, indexed by rank.
            selector: ``'energy'`` or ``'grad'``.
            dtype: The dtype the replies were staged with.
            generation: The dispatched generation; stale replies are skipped.
            start_rank: First rank whose reply is still unconsumed.
            end_rank: One past the last rank to drain.
        """
        for rank in range(start_rank, end_rank):
            try:
                status = self._comm.recv_object(rank)
            except Exception:
                continue
            if (not isinstance(status, tuple) or len(status) < 3
                    or status[0] != 'result' or status[1] != generation
                    or status[2] is not None):
                continue
            n_atom_block = blocks[rank][0].shape[0]
            try:
                if selector == 'energy':
                    energies_cpu = th.empty(
                        len(splitter.block_structure_indices[rank]), dtype=dtype
                    )
                    forces_cpu = th.empty((n_atom_block, 3), dtype=dtype)
                    self._comm.recv(energies_cpu, rank)
                    self._comm.recv(forces_cpu, rank)
                else:
                    gradient_cpu = th.empty((n_atom_block, 3), dtype=dtype)
                    self._comm.recv(gradient_cpu, rank)
            except Exception:
                pass

    def Energy(self, X: th.Tensor, *args: Any, **kwargs: Any) -> th.Tensor:
        """Evaluate and restore one complete batch of structure energies.

        The round is paired: every rank runs ``evaluator.Energy`` once and
        the same forward produces the raw forces, cached for the universal
        ``Grad`` idiom. Distribution is fully internal. Model outputs must
        share the coordinate dtype: every staged tensor is pre-shaped with
        ``X.dtype``.

        Args:
            X: Coordinate batch in regular or irregular layout on the master
                device.
            *args: Positional arguments forwarded to the evaluator; ``args[0]``
                is the PyG graph batch.
            **kwargs: Keyword arguments forwarded to the evaluator.

        Returns:
            The assembled energy tensor ``(n_batch,)`` on the master device
            in original structure order.

        Raises:
            TypeError: If ``X``, the graph interface, or a shared attribute
                has an invalid type.
            ValueError: If no splitter is configured, the coordinate and graph
                atom counts differ, or the batch is empty.
            FatalError: If a rank fails, exits, or the protocol is violated.
        """
        if self._splitter is None:
            raise ValueError(
                'No splitter configured; call `set_splitter` before evaluation.'
            )
        try:
            local_forces, remote_forces = self._master_calc(
                self._splitter, self._evaluator.Energy, 'energy', X, args, kwargs
            )
        except FatalError:
            raise
        except (TypeError, ValueError):
            self._recover_after_failure()
            raise
        except Exception as exc:
            self._recover_after_failure()
            raise self._record_fatal_error(f'Energy evaluation failed: {exc}') from exc
        energies = self._splitter.take_output()
        # Section: scatter the paired raw forces inline.
        #   Whole structures (or their atoms)
        #   are owned by exactly one rank, so index_copy_ restores
        #   the original order without any numerical reduction — the same
        #   restoration the legacy node-level wrapper performs.
        forces_all = th.empty((X.numel() // 3, 3), dtype=X.dtype)
        atom_index_lists = self._splitter.block_atom_indices
        for rank, forces_chunk in enumerate([local_forces] + remote_forces):
            forces_all.index_copy_(
                0, th.as_tensor(atom_index_lists[rank], dtype=th.int64), forces_chunk
            )
        self.X = X
        self.forces = forces_all.to(self.master_device)
        return energies.to(self.master_device)

    def Grad(self, X: th.Tensor, *args: Any, **kwargs: Any) -> th.Tensor:
        """Return the gradient (negative model force) for one coordinate batch.

        The universal wrapper cache idiom: invalidate on coordinate change,
        consume the forces cached by the last ``Energy`` round when they
        match (zero communication), and otherwise run one distributed grad
        round with this call's arguments.

        Args:
            X: Coordinate batch in the layout accepted by :meth:`Energy`.
            *args: Positional arguments forwarded to the evaluator's ``Grad``;
                ``args[0]`` is the PyG graph batch.
            **kwargs: Keyword arguments forwarded to the evaluator.

        Returns:
            A contiguous gradient tensor with the shape of ``X``; the cached
            forces are consumed once.

        Raises:
            TypeError: If ``X`` is not a tensor.
            ValueError: If ``grad_splitter`` is not configured.
            FatalError: If a rank fails during the grad round.
        """
        if not th.is_tensor(X):
            raise TypeError(f'X must be a torch.Tensor, but got {type(X)}.')
        origin_shape = X.shape
        if (self.X is None) or (not compare_tensors(X, self.X)):
            self.forces = None
        if self.forces is not None:
            force = self.forces
            self.forces = None
            return -force.reshape(origin_shape).contiguous()
        if self._grad_splitter is None:
            raise ValueError(
                '`grad_splitter` is required for Grad evaluation; configure it '
                'with `set_splitter`.'
            )
        try:
            self._master_calc(
                self._grad_splitter, self._evaluator.Grad, 'grad', X, args, kwargs
            )
        except FatalError:
            raise
        except (TypeError, ValueError):
            self._recover_after_failure()
            raise
        except Exception as exc:
            self._recover_after_failure()
            raise self._record_fatal_error(f'Grad evaluation failed: {exc}') from exc
        # The evaluator's Grad already returns the gradient (negative forces);
        # scatter it and restore the caller's layout without another negation.
        gradient = self._grad_splitter.take_output()
        return gradient.to(self.master_device).reshape(origin_shape).contiguous()

    def to(self, *args: Any, **kwargs: Any):
        """Apply a model conversion while retaining each rank's assigned device.

        Args:
            *args: Positional arguments accepted by ``torch.nn.Module.to``.
                An explicit device is replaced by the receiver's assigned
                device on every rank.
            **kwargs: Keyword arguments accepted by ``torch.nn.Module.to``.

        Returns:
            The wrapper itself.
        """
        # Rank 0 substitutes its own device argument exactly like the workers
        # substitute theirs, so every rank keeps its assigned device while
        # dtype and other conversion arguments pass through unchanged.
        args = list(args)
        kwargs = dict(kwargs)
        if len(args) > 0 and isinstance(args[0], (str, int, th.device)):
            args[0] = self.master_device
        if 'device' in kwargs:
            kwargs['device'] = self.master_device
        self._evaluator.to(*args, **kwargs)
        remote_ranks = [
            rank for rank in range(1, self._comm.size)
            if rank not in self._failed_ranks
        ]
        self._dispatch_command_with_ack(
            'to',
            {
                rank: (tuple(args), dict(kwargs))
                for rank in remote_ranks
            },
        )
        return self

    def eval(self):
        """Set every rank-owned model replica to evaluation mode.

        Returns:
            The wrapper itself.
        """
        self._evaluator.eval()
        remote_ranks = [
            rank for rank in range(1, self._comm.size)
            if rank not in self._failed_ranks
        ]
        self._dispatch_command_with_ack(
            'eval', {rank: None for rank in remote_ranks}
        )
        return self

    def close(self) -> None:
        """Irreversibly close the wrapper and release the remote ranks.

        The caller-owned evaluator is left open; the workers' replicas are
        released by their own tasks.
        """
        if self._closed:
            return
        self._closed = True
        self.X = None
        self.forces = None
        # Redirect the public API before teardown so a later call fails with a
        # consistent closed-state error instead of touching released resources.
        for name in ('Energy', 'Grad', 'to', 'eval'):
            setattr(self, name, self._raise_closed_error)
        # Best-effort close: a peer that already failed may not be reachable.
        for rank in range(1, self._comm.size):
            if rank in self._failed_ranks:
                continue
            try:
                self._comm.send_object(('close', 0, None), rank)
            except Exception:
                pass
        self._remote_subgraph_cache.clear()

    @staticmethod
    def slave_calc(
            comm: BaseMPI,
            evaluator: _BaseWrapper,
            device: th.device,
            heap: Dict[str, Any],
    ) -> None:
        """Run the stateless evaluator command loop on a worker rank.

        Rank 0 sends configure/run/eval/to and waits for an ack, or sends
        run followed by the coordinate tensor and receives a status followed
        by the output tensors. The loop owns no simulation state.

        Args:
            comm: This worker's communicator.
            evaluator: The rebuilt local evaluator.
            device: This rank's assigned inference device.
            heap: The envelope's heap payload; the round configuration
                (``pos_attr_name``, ``shared_attr``) is read from it.

        Returns:
            None. The loop returns after rank 0 sends ``close`` or a fatal
            communication/configuration error terminates it.

        Raises:
            RuntimeError: If a command is malformed or evaluation is requested
                before configuration.
            ValueError: If an unknown command or run selector arrives.

        Note:
            The evaluator's lifecycle belongs to the calling task, not this
            loop: every exit path returns without closing it.
        """
        pos_attr_name = heap['pos_attr_name']
        extra_shared_attrs = [
            name for name in heap['shared_attr'] if name != pos_attr_name
        ]
        local_graph = None
        n_atom = None
        status: str | None = None
        while True:
            command_items = comm.recv_object(0)
            if not isinstance(command_items, tuple) or len(command_items) < 2:
                raise RuntimeError(f'Received malformed evaluator command {command_items!r}.')
            command = command_items[0]
            generation = command_items[1]
            if command == 'close':
                break
            if command == 'configure':
                status = None
                try:
                    configure_payload = command_items[2]
                    graph = configure_payload['graph']
                    n_atom = int(configure_payload['n_atom'])
                    if graph is None:
                        raise RuntimeError('Received a configure command without a graph.')
                    # The evaluator only needs the graph topology and atom
                    # count; rank 0 sends positions with every run.
                    pos = getattr(graph, pos_attr_name, None)
                    if th.is_tensor(pos) and pos.numel() != n_atom * 3:
                        raise ValueError(
                            f'Received graph position count {pos.numel() // 3}, '
                            f'expected {n_atom}.'
                        )
                    for attr_name in extra_shared_attrs:
                        if not th.is_tensor(getattr(graph, attr_name, None)):
                            raise ValueError(
                                f'Configured graph is missing tensor shared '
                                f'attribute "{attr_name}".'
                            )
                    local_graph = graph.to(device)
                except Exception:
                    status = traceback.format_exc()
                    local_graph = None
                    n_atom = None
                comm.send_object(('ack', generation, status), 0)
                if status is not None:
                    break
            elif command == 'run':
                # Validate the configured contract before waiting for the
                # coordinate tensor that rank 0 sends immediately afterwards.
                if local_graph is None or n_atom is None:
                    raise RuntimeError('Evaluation was requested before configuration.')
                grad_enabled, dtype, selector, remaining_args, func_kwargs = command_items[2]
                coordinates_cpu = th.empty((n_atom, 3), dtype=dtype)
                comm.recv(coordinates_cpu, source=0)
                # Registered non-coordinate shared attributes follow the
                # coordinate tensor in the shared_attr order. The configured
                # graph supplies each attribute's expected shape/dtype.
                extra_values = dict()
                for attr_name in extra_shared_attrs:
                    template = getattr(local_graph, attr_name)
                    extra_tensor = th.empty(template.shape, dtype=template.dtype)
                    comm.recv(extra_tensor, source=0)
                    extra_values[attr_name] = extra_tensor
                status = None
                energies_cpu = None
                forces_cpu = None
                try:
                    th.set_grad_enabled(bool(grad_enabled))
                    for attr_name, attr_value in extra_values.items():
                        setattr(local_graph, attr_name, attr_value.to(device))
                    block_x = coordinates_cpu.to(device)
                    if selector == 'energy':
                        energies = evaluator.Energy(
                            block_x, local_graph, *remaining_args, **func_kwargs
                        )
                        forces = evaluator.forces
                        if forces is None:
                            raise RuntimeError('Local evaluator did not produce forces.')
                        energies_cpu = energies.detach().reshape(-1).to(
                            'cpu', non_blocking=False
                        ).contiguous()
                        forces_cpu = forces.detach().reshape(-1, 3).to(
                            'cpu', non_blocking=False
                        ).contiguous()
                    elif selector == 'grad':
                        gradient = evaluator.Grad(
                            block_x, local_graph, *remaining_args, **func_kwargs
                        )
                        forces_cpu = gradient.detach().reshape(-1, 3).to(
                            'cpu', non_blocking=False
                        ).contiguous()
                    else:
                        raise ValueError(f'Unknown run selector {selector!r}.')
                except Exception:
                    status = traceback.format_exc()
                # Publish the status first so rank 0 can report a failed
                # evaluation instead of blocking forever on a tensor receive.
                comm.send_object(('result', generation, status), 0)
                if status is not None:
                    break
                if selector == 'energy':
                    comm.send(energies_cpu, dest=0)
                    comm.send(forces_cpu, dest=0)
                else:
                    comm.send(forces_cpu, dest=0)
            elif command == 'eval':
                status = None
                try:
                    evaluator.eval()
                except Exception:
                    status = traceback.format_exc()
                comm.send_object(('ack', generation, status), 0)
                if status is not None:
                    break
            elif command == 'to':
                status = None
                try:
                    args, kwargs = command_items[2]
                    args = list(args)
                    kwargs = dict(kwargs)
                    if len(args) > 0 and isinstance(args[0], (str, int, th.device)):
                        args[0] = device
                    if 'device' in kwargs:
                        kwargs['device'] = device
                    evaluator = evaluator.to(*args, **kwargs)
                except Exception:
                    status = traceback.format_exc()
                comm.send_object(('ack', generation, status), 0)
                if status is not None:
                    break
            else:
                raise ValueError(f'Unknown evaluator command {command!r}.')
