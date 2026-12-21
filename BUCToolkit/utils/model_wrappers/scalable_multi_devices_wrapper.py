"""Distributed multi-node PyG model evaluation wrapper.

Rank 0 owns the complete simulation-facing state and dispatches model
evaluation tasks to the other nodes. Every non-zero node is a stateless
evaluator: it receives a model, a local graph, and coordinates, evaluates the
model, and returns energies and forces to rank 0. It holds no simulation state,
random number generator, or integration logic.
"""
import datetime
import os
import traceback
import warnings
from typing import Any, Dict, List, Tuple

import torch as th
import torch.distributed as dist

from BUCToolkit.BatchStructures.batch import Batch
from BUCToolkit.utils.exceptions import FatalError
from BUCToolkit.utils.function_utils import _BaseWrapper, compare_tensors
from BUCToolkit.utils.model_wrappers.multi_devices_wrappers_mp import (
    Model_Wrapper_pyg_MultiDevice,
    _resolve_devices_list,
    _slice_shared_attribute,
)


_DEFAULT_DIST_TIMEOUT = 30.0 * 60.0


def _ensure_process_group(
        backend: str = 'gloo',
        master_addr: str | None = None,
        master_port: int | str | None = None,
        timeout: float | None = None,
) -> None:
    """Initialize the default torch.distributed group when needed.

    Args:
        backend: torch.distributed backend name.
        master_addr: Optional rank-0 host address for TCP rendezvous.
        master_port: Optional rank-0 port for TCP rendezvous.
        timeout: Optional rendezvous and operation timeout in seconds.

    Return:
        None.

    Raise:
        ValueError: If a backend other than Gloo is requested.
        RuntimeError: If torch.distributed is unavailable, the launcher
            environment is incomplete, or rendezvous fails.

    Notes:
        When ``master_addr`` and ``master_port`` are both omitted, standard
        ``RANK``/``WORLD_SIZE``/``MASTER_ADDR``/``MASTER_PORT`` environment
        variables are used through ``env://``. An already initialized default
        process group is reused and its lifecycle belongs to its creator.
    """
    # All cross-node payloads are CPU staging tensors. Gloo is the only
    # PyTorch-native backend that carries them without binding the wrapper to
    # one accelerator vendor; device-specific backends such as NCCL operate on
    # GPU tensors and are intentionally not used for this channel.
    if backend != 'gloo':
        raise ValueError(
            'The scalable evaluator uses CPU staging tensors and currently '
            f'requires the gloo backend, but got {backend!r}.'
        )
    if dist.is_initialized():
        if dist.get_backend() != 'gloo':
            raise RuntimeError(
                'The default process group must use the gloo backend for CPU-staged '
                f'evaluation, but got {dist.get_backend()!r}.'
            )
        # Reusing an existing group keeps ownership with the caller.
        return
    if not dist.is_available():
        raise RuntimeError('torch.distributed is not available in this PyTorch build.')
    rank_env = os.environ.get('RANK')
    world_size_env = os.environ.get('WORLD_SIZE')
    if rank_env is None or world_size_env is None:
        raise RuntimeError(
            'torch.distributed is not initialized and the RANK/WORLD_SIZE '
            'environment variables are missing. Initialize the process group '
            'explicitly or launch nodes with torchrun/srun.'
        )
    try:
        rank = int(rank_env)
        world_size = int(world_size_env)
    except ValueError as exc:
        raise RuntimeError(
            f'RANK and WORLD_SIZE must be integers, but got {rank_env!r} and {world_size_env!r}.'
        ) from exc
    if world_size <= 0 or rank < 0 or rank >= world_size:
        raise RuntimeError(
            f'Invalid distributed rank/world size: rank={rank}, world_size={world_size}.'
        )
    if (master_addr is None) != (master_port is None):
        raise RuntimeError(
            'master_addr and master_port must be provided together or both omitted.'
        )
    # The long default timeout allows rank 0 to finish loading the model and
    # task configuration while the other ranks are already waiting at
    # rendezvous; it is not a per-step command timeout.
    timeout_delta = datetime.timedelta(
        seconds=_DEFAULT_DIST_TIMEOUT if timeout is None else float(timeout)
    )
    if master_addr is not None and master_port is not None:
        dist.init_process_group(
            backend=backend,
            init_method=f'tcp://{master_addr}:{master_port}',
            rank=rank,
            world_size=world_size,
            timeout=timeout_delta,
        )
    else:
        # torchrun and most scheduler wrappers populate the standard
        # environment variables consumed by env://.
        dist.init_process_group(backend=backend, timeout=timeout_delta)


def serve_distributed_evaluator(
        devices_list: List[str | th.device] | None = None,
        dist_backend: str = 'gloo',
        master_addr: str | None = None,
        master_port: int | str | None = None,
        dist_timeout: float | None = None,
) -> None:
    """Serve as a stateless model evaluator on a non-zero distributed rank.

    Args:
        devices_list: Local devices used by this node's executor, or ``None``
            to use the default visible accelerator devices.
        dist_backend: torch.distributed backend name.
        master_addr: Optional rank-0 host address for TCP rendezvous.
        master_port: Optional rank-0 port for TCP rendezvous.
        dist_timeout: Optional rendezvous and operation timeout in seconds.

    Return:
        None. The function returns after rank 0 sends ``close`` or a fatal
        communication/configuration error terminates the evaluator.

    Raises:
        RuntimeError: If called on rank 0, torch.distributed is unavailable, or
            the initialization payload is invalid.

    Notes:
        The evaluator receives the model and wrapper configuration from rank 0,
        then constructs a local :class:`Model_Wrapper_pyg_MultiDevice` executor.
        It only handles ``configure``, ``run``, ``eval``, ``to``, and ``close``
        messages; it owns no simulation state or random-number generator.
        The model and remote graph are pickled once, so their classes must be
        importable on every node.
    """
    _ensure_process_group(dist_backend, master_addr, master_port, dist_timeout)
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    if rank == 0:
        raise RuntimeError('serve_distributed_evaluator must run on a non-zero rank.')
    if world_size < 2:
        raise RuntimeError('Distributed evaluation requires at least two nodes.')

    # Section: receive the initialization payload from rank 0.
    # Every rank must enter this broadcast in the same order as the rank-0
    # wrapper. The payload carries the CPU model plus the options needed to
    # construct the local executor; nothing about the simulation is sent.
    config_list = [None]
    dist.broadcast_object_list(config_list, src=0)
    config = config_list[0]
    if not isinstance(config, dict) or ('model' not in config):
        raise RuntimeError('Rank 0 did not send a valid evaluator initialization payload.')
    model = config['model']
    pos_attr_name = str(config.get('pos_attr_name', 'pos'))
    is_dynamic_workload = bool(config.get('is_dynamic_workload', False))
    shared_attr = list(config.get('shared_attr', [pos_attr_name]))
    extra_shared_attrs = [
        attr_name for attr_name in shared_attr if attr_name != pos_attr_name
    ]
    executor = None
    status: str | None = None
    device_info: Dict[str, Any] = {'devices': list()}
    try:
        # The local executor owns the per-device worker processes. This process
        # only hosts it; it never joins the local worker communication.
        executor = Model_Wrapper_pyg_MultiDevice(
            model,
            pos_attr_name=pos_attr_name,
            devices_list=devices_list,
            is_dynamic_workload=is_dynamic_workload,
            shared_attr=shared_attr,
        )
        device_info['devices'] = list(executor.devices_list)
    except Exception:
        status = traceback.format_exc()
    # Report initialization status and the locally available devices before
    # entering the command loop. Rank 0 must not dispatch evaluation to a node
    # whose local executor failed to initialize.
    gathered = [None] * world_size
    dist.all_gather_object(
        gathered, {'status': status, 'device_info': device_info}
    )
    if status is not None:
        return

    # Section: stateless evaluation command loop.
    # The protocol mirrors the local executor's request/reply barrier: rank 0
    # sends configure/eval/to and waits for an ack, or sends run followed by a
    # coordinate tensor and receives a status followed by energy/force tensors.
    graph = None
    n_atom = None
    try:
        while True:
            command_list = [None]
            dist.recv_object_list(command_list, src=0)
            command_payload = command_list[0]
            if not isinstance(command_payload, tuple) or len(command_payload) < 2:
                raise RuntimeError(f'Received malformed evaluator command {command_payload!r}.')
            command = command_payload[0]
            generation = command_payload[1]
            if command == 'close':
                break
            if command == 'configure':
                status = None
                try:
                    payload = command_payload[2]
                    graph = payload['graph']
                    n_atom = int(payload['n_atom'])
                    if graph is None:
                        raise RuntimeError('Received a configure command without a graph.')
                    # The local executor only needs the graph topology and atom
                    # count; the driver sends positions with every run.
                    pos = getattr(graph, pos_attr_name, None)
                    if th.is_tensor(pos) and pos.numel() != n_atom * 3:
                        raise ValueError(
                            f'Received graph position count {pos.numel() // 3}, expected {n_atom}.'
                        )
                    for attr_name in extra_shared_attrs:
                        if not th.is_tensor(getattr(graph, attr_name, None)):
                            raise ValueError(
                                f'Configured node graph is missing tensor shared attribute "{attr_name}".'
                            )
                except Exception:
                    status = traceback.format_exc()
                    graph = None
                    n_atom = None
                dist.send_object_list([('ack', generation, status)], dst=0)
                if status is not None:
                    break
            elif command == 'run':
                # Validate the configured contract before waiting for the
                # coordinate tensor that rank 0 sends immediately afterwards.
                if executor is None or graph is None or n_atom is None:
                    raise RuntimeError('Evaluation was requested before configuration.')
                grad_enabled, dtype = command_payload[2]
                coordinates_cpu = th.empty((n_atom, 3), dtype=dtype)
                dist.recv(coordinates_cpu, src=0)
                # Registered non-coordinate shared attributes follow the
                # coordinate tensor in the shared_attr order. The configured
                # node graph supplies each attribute's expected shape/dtype.
                extra_values = dict()
                for attr_name in extra_shared_attrs:
                    template = getattr(graph, attr_name)
                    extra_tensor = th.empty(template.shape, dtype=template.dtype)
                    dist.recv(extra_tensor, src=0)
                    extra_values[attr_name] = extra_tensor
                status = None
                energies_cpu = None
                forces_cpu = None
                try:
                    th.set_grad_enabled(bool(grad_enabled))
                    for attr_name, attr_value in extra_values.items():
                        setattr(graph, attr_name, attr_value)
                    # The local executor evaluates on its own master device and
                    # keeps the paired forces in ``forces``; both outputs are
                    # copied back to CPU staging before the network reply.
                    energies = executor.Energy(
                        coordinates_cpu.to(executor.master_device), graph
                    )
                    forces = executor.forces
                    if forces is None:
                        raise RuntimeError('Local executor did not produce forces.')
                    energies_cpu = energies.detach().reshape(-1).to(
                        'cpu', non_blocking=False
                    ).contiguous()
                    forces_cpu = forces.detach().reshape(-1, 3).to(
                        'cpu', non_blocking=False
                    ).contiguous()
                except Exception:
                    status = traceback.format_exc()
                # Publish the status first so rank 0 can report a failed
                # evaluation instead of blocking forever on a tensor receive.
                dist.send_object_list([('result', generation, status)], dst=0)
                if status is not None:
                    break
                dist.send(energies_cpu, dst=0)
                dist.send(forces_cpu, dst=0)
            elif command == 'eval':
                status = None
                try:
                    if executor is not None:
                        executor.eval()
                except Exception:
                    status = traceback.format_exc()
                dist.send_object_list([('ack', generation, status)], dst=0)
                if status is not None:
                    break
            elif command == 'to':
                status = None
                try:
                    args, kwargs = command_payload[2]
                    if executor is not None:
                        executor.to(*args, **dict(kwargs))
                except Exception:
                    status = traceback.format_exc()
                dist.send_object_list([('ack', generation, status)], dst=0)
                if status is not None:
                    break
            else:
                raise ValueError(f'Unknown evaluator command {command!r}.')
    finally:
        # The evaluator owns no simulation resources, only its local executor
        # and worker processes; release them on every exit path.
        if executor is not None:
            try:
                executor.close()
            except Exception:
                pass


class Model_Wrapper_pyg_ScalableMultiDevice(_BaseWrapper):
    """Expose synchronous PyG energy and gradient calls across nodes.

    Rank 0 owns the complete graph, scheduling, buffers, and model-evaluation
    dispatch. Every other node runs :func:`serve_distributed_evaluator` and
    only evaluates the local model replicas it is sent.
    """
    _WRAPPER_TYPE = 'pyg'

    def __init__(
            self,
            model: th.nn.Module,
            pos_attr_name: str = 'pos',
            devices_list: List[str | th.device] | None = None,
            is_dynamic_workload: bool = False,
            master_device_policy: str = 'auto',
            master_device_memory_factor: float = 3.0,
            dist_backend: str = 'gloo',
            master_addr: str | None = None,
            master_port: int | str | None = None,
            dist_timeout: float | None = None,
            shared_attr: List[str] | None = None,
    ) -> None:
        """Create the rank-0 wrapper and connect to the evaluator nodes.

        Args:
            model: Instantiated PyTorch module returning ``energy`` and
                ``forces`` tensors from a PyG batch.
            pos_attr_name: Graph attribute containing Cartesian coordinates.
            devices_list: Candidate inference devices on rank 0. The first
                entry is the master device that owns the simulation-facing
                buffers; it is the device controlled by
                ``master_device_policy``. ``None`` uses the default visible
                accelerator devices.
            is_dynamic_workload: Whether local executors may change their active
                device count dynamically. Node-level assignments are recomputed
                when the graph or node capacities change and on every step in
                dynamic mode.
            master_device_policy: ``'auto'`` decides from available device
                memory whether the master device also runs model evaluation;
                ``'include'`` or ``'exclude'`` forces that choice.
            master_device_memory_factor: Conservative multiplier applied to the
                CPU model parameter/buffer size when estimating the workspace
                needed for the master-device executor in ``'auto'`` mode.
            dist_backend: torch.distributed backend name.
            master_addr: Optional rank-0 host address for TCP rendezvous.
            master_port: Optional rank-0 port for TCP rendezvous.
            dist_timeout: Optional rendezvous and operation timeout in seconds.
            shared_attr: Ordered graph attribute names synchronized to nodes on
                every evaluation. The default ``None`` uses ``[pos_attr_name]``;
                the coordinate attribute must be included. Per-atom tensors are
                sliced by atom indices and per-structure tensors by structure
                indices, matching the default PyG Batch leading-dimension rule.

        Raises:
            TypeError: If ``model``, ``is_dynamic_workload``, or ``shared_attr``
                has an invalid type.
            ValueError: If ``master_device_policy``,
                ``master_device_memory_factor``, a device specification, or the
                shared attribute registration is invalid.
            RuntimeError: If torch.distributed cannot be initialized, this
                wrapper is not constructed on rank 0, or no local device is
                available.
            FatalError: If a remote evaluator fails to initialize.

        Notes:
            The remote evaluators must call :func:`serve_distributed_evaluator`
            with the same process-group configuration. The model is serialized
            once through pickle, so it must be picklable and its classes must be
            importable on every node. Each remote evaluator owns one local
            :class:`Model_Wrapper_pyg_MultiDevice` instance and receives a local
            graph only when the graph or node assignment changes. The caller
            owns the lifecycle of an externally initialized default process
            group.
        """
        if not isinstance(model, th.nn.Module):
            raise TypeError(f'model must be a Pytorch model, but got {type(model)}.')
        if type(is_dynamic_workload) is not bool:
            raise TypeError(f'is_dynamic_workload must be a bool, but got {type(is_dynamic_workload)}.')
        if master_device_policy not in ('auto', 'include', 'exclude'):
            raise ValueError(
                f'master_device_policy must be "auto", "include", or "exclude", '
                f'but got {master_device_policy!r}.'
            )
        if (
                isinstance(master_device_memory_factor, bool)
                or not isinstance(master_device_memory_factor, (int, float))
                or master_device_memory_factor <= 0.
        ):
            raise ValueError(
                'master_device_memory_factor must be a positive number, '
                f'but got {master_device_memory_factor!r}.'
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
        self.shared_attr = list(shared_attr)
        self._extra_shared_attrs = [
            attr_name for attr_name in self.shared_attr
            if attr_name != pos_attr_name
        ]
        _ensure_process_group(dist_backend, master_addr, master_port, dist_timeout)
        self._world_size = dist.get_world_size()
        if dist.get_rank() != 0:
            raise RuntimeError(
                'Model_Wrapper_pyg_ScalableMultiDevice must be constructed on '
                'distributed rank 0; non-zero ranks must call '
                'serve_distributed_evaluator().'
            )
        self._candidate_devices = _resolve_devices_list(devices_list)
        self.master_device = self._candidate_devices[0]
        self._master_device_policy = master_device_policy
        self._master_device_memory_factor = float(master_device_memory_factor)
        self._include_master_device: bool | None = None
        self._local_executor_created = False
        self._local_executor: Model_Wrapper_pyg_MultiDevice | None = None
        self._local_compute_devices: List[str] = list()
        # eval/to calls made before the first batch must be replayed on the
        # lazily created rank-0 executor.
        self._pending_operations: List[Tuple[str, tuple, dict]] = list()
        self._failed_ranks: set[int] = set()
        self._generation = 0
        self._closed = False
        self._close_cause: Exception | None = None
        self._graph_signature_cache = None
        self._atom_counts_cache = None
        self._node_structure_indices_cache = None
        self._node_capacity_cache = None
        self._remote_configs: Dict[int, tuple] = dict()
        self._local_node_key = None
        self._local_node_graph = None
        self._cpu_model: th.nn.Module | None = None

        # Keep the model on CPU for pickling and local-executor spawning.
        model = model.to('cpu')
        # The parameter/buffer footprint feeds the automatic master-device
        # decision; activation workspaces are covered by the conservative
        # multiplier supplied by the caller.
        model_memory_bytes = 0
        for tensor in tuple(model.parameters()) + tuple(model.buffers()):
            model_memory_bytes += tensor.numel() * tensor.element_size()
        self._model_memory_bytes = model_memory_bytes
        self._cpu_model = model
        self.pos_attr_name = pos_attr_name
        self.is_dynamic_workload = is_dynamic_workload
        super().__init__(model)
        self._model = None
        self.X = None
        self.forces = None

        # Section: distribute the model and collect remote device inventories.
        # All ranks enter the broadcast/all_gather in the same order as
        # serve_distributed_evaluator. The CPU model is serialized once; the
        # collected device counts become the capacities used by node-level LPT.
        init_config = {
            'model': model,
            'pos_attr_name': pos_attr_name,
            'is_dynamic_workload': is_dynamic_workload,
            'shared_attr': list(self.shared_attr),
        }
        dist.broadcast_object_list([init_config], src=0)
        gathered = [None] * self._world_size
        dist.all_gather_object(
            gathered,
            {
                'status': None,
                'device_info': {'devices': list(self._candidate_devices)},
            },
        )
        self._node_devices: Dict[int, List[str]] = {0: list(self._candidate_devices)}
        init_errors: List[Tuple[int, str]] = list()
        for node_rank, item in enumerate(gathered):
            if node_rank == 0:
                continue
            if not isinstance(item, dict):
                init_errors.append((node_rank, f'invalid initialization reply {item!r}'))
                continue
            status = item.get('status')
            device_info = item.get('device_info') or {}
            devices = device_info.get('devices') or list()
            if status is not None:
                init_errors.append((node_rank, str(status)))
                continue
            if len(devices) == 0:
                init_errors.append((node_rank, 'no local inference device was reported'))
                continue
            self._node_devices[node_rank] = [str(device) for device in devices]
        if len(init_errors) > 0:
            # Healthy evaluators are already waiting in their command loops;
            # tell them to exit before reporting the failed initialization.
            failed_ranks = {node_rank for node_rank, _ in init_errors}
            for node_rank in range(1, self._world_size):
                if node_rank in failed_ranks:
                    continue
                try:
                    dist.send_object_list([('close', 0, None)], dst=node_rank)
                except Exception:
                    pass
            details = '; '.join(
                f'node {node_rank}: {message}' for node_rank, message in init_errors
            )
            raise FatalError(f'Failed to initialize distributed evaluators: {details}')

    def _raise_closed_error(self, *args: Any, **kwargs: Any) -> None:
        """Raise the terminal closed-state error for any later public call."""
        if self._close_cause is not None:
            raise FatalError(
                'The scalable multi-device model wrapper was closed after a fatal error.'
            ) from self._close_cause
        raise FatalError('The scalable multi-device model wrapper has been closed.')

    def _record_fatal_error(
            self, message: str, failed_ranks: List[int] | None = None
    ) -> FatalError:
        """Record a fatal error, close resources, and return the error to raise.

        Args:
            message: Human-readable failure description.
            failed_ranks: Remote ranks whose failure triggered this error.

        Return:
            The :class:`FatalError` instance the caller should raise.
        """
        error = RuntimeError(message)
        self._close_cause = error
        if failed_ranks is not None:
            self._failed_ranks.update(int(rank) for rank in failed_ranks)
        # Closing here makes every later public call fail consistently; the
        # failed rank is skipped when close commands are broadcast.
        self.close()
        return FatalError(f'An Error Occurred during model calculation: {message}')

    def _ensure_local_executor(self) -> None:
        """Create the rank-0 executor lazily after the master-device policy is known."""
        if self._local_executor_created:
            return
        # Section: choose whether the master device also runs inference.
        # The decision is made once at the first real batch: only then are the
        # X/V/F state tensors resident on the master device, so the free-memory
        # query reflects the actual footprint rather than an empty device.
        if self._include_master_device is None:
            if self._master_device_policy == 'include':
                self._include_master_device = True
            elif self._master_device_policy == 'exclude':
                self._include_master_device = False
            else:
                master_device = th.device(self.master_device)
                memory_info = None
                if master_device.type != 'cpu':
                    backend = getattr(th, master_device.type, None)
                    mem_get_info = getattr(backend, 'mem_get_info', None)
                    if callable(mem_get_info):
                        try:
                            free_bytes, total_bytes = mem_get_info(master_device)
                            memory_info = int(free_bytes), int(total_bytes)
                        except Exception:
                            memory_info = None
                if memory_info is None or self._model_memory_bytes <= 0:
                    # Without a backend memory query the safe default is that
                    # the normal device-0 sharing mode stays enabled.
                    self._include_master_device = True
                else:
                    required_bytes = int(
                        self._model_memory_bytes * self._master_device_memory_factor
                    )
                    # If the state already occupies most of device 0, reserve
                    # it for integration and use only the other devices.
                    self._include_master_device = memory_info[0] >= required_bytes

        selected_devices = (
            list(self._candidate_devices)
            if self._include_master_device
            else list(self._candidate_devices[1:])
        )
        device_attempts = [selected_devices]
        if (
                self._master_device_policy == 'auto'
                and self._include_master_device
                and len(selected_devices) > 1
        ):
            # If the memory estimate was too optimistic and the master-device
            # worker fails, for example on allocation, retry without device 0.
            device_attempts.append(list(self._candidate_devices[1:]))
        executor = None
        for attempt_index, attempt_devices in enumerate(device_attempts):
            try:
                executor = (
                    None
                    if len(attempt_devices) == 0
                    else Model_Wrapper_pyg_MultiDevice(
                        self._cpu_model,
                        pos_attr_name=self.pos_attr_name,
                        devices_list=attempt_devices,
                        is_dynamic_workload=self.is_dynamic_workload,
                        shared_attr=self.shared_attr,
                    )
                )
            except Exception as exc:
                if attempt_index + 1 < len(device_attempts):
                    continue
                raise self._record_fatal_error(
                    f'Failed to initialize the master-node local executor: {exc}'
                ) from exc
            if attempt_index > 0:
                # Fallback changed the rank-0 capacity; node-level LPT will be
                # recomputed from the new capacity key on this energy call.
                self._include_master_device = False
            selected_devices = attempt_devices
            break
        self._local_executor = executor
        self._local_compute_devices = list(selected_devices)
        self._local_executor_created = True
        # The executor now owns the model reference used to spawn its workers.
        self._cpu_model = None
        # Replay queued eval/to calls in order on the newly created executor;
        # remote evaluators already received them when they were dispatched.
        if executor is not None:
            try:
                for command, args, kwargs in self._pending_operations:
                    if command == 'eval':
                        executor.eval()
                    else:
                        executor.to(*args, **kwargs)
            except Exception as exc:
                raise self._record_fatal_error(
                    f'Failed to apply queued model operations on rank 0: {exc}'
                ) from exc
        self._pending_operations.clear()

    def _dispatch_command_with_ack(
            self, command: str, payloads: Dict[int, Any]
    ) -> None:
        """Send one command with per-node payloads and wait for every ack.

        Args:
            command: Command name understood by the remote evaluator.
            payloads: Mapping from remote rank to its command payload. Ranks not
                present in the mapping are not contacted.

        Return:
            None.

        Raise:
            FatalError: If a node fails to receive or acknowledge the command.
        """
        if len(payloads) == 0:
            return
        self._generation += 1
        generation = self._generation
        # Send every request before waiting for any ack so all nodes process
        # the same generation concurrently.
        for node_rank, payload in payloads.items():
            try:
                dist.send_object_list(
                    [(command, generation, payload)], dst=node_rank
                )
            except Exception as exc:
                raise self._record_fatal_error(
                    f'Failed to send {command} to node {node_rank}: {exc}',
                    failed_ranks=[node_rank],
                ) from exc
        for node_rank in payloads:
            ack_list = [None]
            try:
                dist.recv_object_list(ack_list, src=node_rank)
            except Exception as exc:
                raise self._record_fatal_error(
                    f'Failed to receive {command} acknowledgement from node {node_rank}: {exc}',
                    failed_ranks=[node_rank],
                ) from exc
            ack = ack_list[0]
            # The generation check prevents a stale reply from a previous
            # synchronous dispatch being accepted as this command's result.
            if (
                    not isinstance(ack, tuple)
                    or len(ack) < 3
                    or ack[0] != 'ack'
                    or ack[1] != generation
                    or ack[2] is not None
            ):
                raise self._record_fatal_error(
                    f'Node {node_rank} failed during {command}: {ack!r}',
                    failed_ranks=[node_rank],
                )

    def eval(self) -> None:
        """Set every worker-owned model replica to evaluation mode.

        Return:
            None.
        """
        if self._local_executor_created:
            if self._local_executor is not None:
                self._local_executor.eval()
        else:
            # Rank-0 executor is lazy; replay this once it is created.
            self._pending_operations.append(('eval', tuple(), dict()))
        remote_ranks = [
            node_rank for node_rank in range(1, self._world_size)
            if node_rank not in self._failed_ranks
        ]
        self._dispatch_command_with_ack(
            'eval', {node_rank: None for node_rank in remote_ranks}
        )

    def to(self, *args: Any, **kwargs: Any):
        """Apply a model conversion while retaining each worker's assigned device.

        Args:
            *args: Positional arguments accepted by ``torch.nn.Module.to``.
                An explicit device is replaced by the worker's assigned device.
            **kwargs: Keyword arguments accepted by ``torch.nn.Module.to``.

        Return:
            The wrapper itself.
        """
        if self._local_executor_created:
            if self._local_executor is not None:
                self._local_executor.to(*args, **kwargs)
        else:
            self._pending_operations.append(('to', tuple(args), dict(kwargs)))
        remote_ranks = [
            node_rank for node_rank in range(1, self._world_size)
            if node_rank not in self._failed_ranks
        ]
        self._dispatch_command_with_ack(
            'to',
            {
                node_rank: (tuple(args), dict(kwargs))
                for node_rank in remote_ranks
            },
        )
        return self

    def close(self) -> None:
        """Irreversibly close the wrapper and release local and remote resources.

        Return:
            None.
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
        remote_ranks = [
            node_rank for node_rank in range(1, self._world_size)
            if node_rank not in self._failed_ranks
        ]
        # Best-effort close: a peer that already failed may not be reachable.
        for node_rank in remote_ranks:
            try:
                dist.send_object_list([('close', 0, None)], dst=node_rank)
            except Exception:
                pass
        if self._local_executor is not None:
            try:
                self._local_executor.close()
            except Exception as exc:
                warnings.warn(
                    f'An Error Occurred when releasing the master-node local executor: {exc}'
                )
        self._local_executor = None
        self._cpu_model = None
        self._local_node_graph = None
        self._pending_operations.clear()

    def Energy(self, X: th.Tensor, graph: Any) -> th.Tensor:
        """Evaluate and restore one complete batch of structure energies.

        Args:
            X: Coordinate tensor ending in shape ``[..., n_atom, 3]`` on the
                master device.
            graph: PyG Batch whose non-position attributes describe the same
                structures and whose ``batch`` tensor maps atoms to structures.

        Return:
            A detached energy tensor on the master device in original structure
            order. The corresponding forces are retained for one matching
            :meth:`Grad` call.

        Raises:
            TypeError: If ``X`` or the graph interface has an invalid type.
            ValueError: If coordinate and graph atom counts differ or the input
                batch is empty.
            FatalError: If a local or remote evaluator fails.
        """
        if not th.is_tensor(X):
            raise TypeError(f'X must be a torch.Tensor, but got {type(X)}.')
        if X.ndim < 2 or X.shape[-1] != 3:
            raise ValueError(
                f'X must end in Cartesian dimension 3, but got shape {tuple(X.shape)}.'
            )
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
        # Section: cache the graph metadata signature.
        # Registered shared attributes are excluded because they change every
        # step and are synchronized by the run path instead; every retained
        # tensor is identified by storage, layout, device, dtype, and version so
        # in-place metadata changes invalidate the cached node graphs.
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
        graph_signature = id(graph), type(graph), tuple(graph_attributes)
        has_graph_changed = graph_signature != self._graph_signature_cache
        if has_graph_changed:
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

        # The rank-0 executor is created against the actual state footprint;
        # its selected device count also determines node 0's scheduling capacity.
        self._ensure_local_executor()

        # Section: choose the node-level structure partition.
        # The existing local executor performs the second-level LPT over its
        # local devices, so this layer only balances total per-node workload.
        # Capacity weights keep nodes with different local device counts
        # comparable, and the rank tie-break keeps assignments deterministic.
        capacities = [len(self._local_compute_devices)]
        for node_rank in range(1, self._world_size):
            capacities.append(len(self._node_devices.get(node_rank, list())))
        capacity_key = tuple(capacities)
        require_balance = (
            self.is_dynamic_workload
            or self._node_structure_indices_cache is None
            or has_graph_changed
            or self._node_capacity_cache != capacity_key
        )
        if require_balance:
            active_nodes = [
                node_rank for node_rank, capacity in enumerate(capacities)
                if capacity > 0
            ]
            if len(active_nodes) == 0:
                raise self._record_fatal_error('No inference device is available on any node.')
            workloads = [n_structure_atom * 3 for n_structure_atom in atom_counts]
            tasks = [(workloads[index], index) for index in range(len(workloads))]
            tasks.sort(key=lambda item: (-item[0], item[1]))
            loads = [0.0] * len(capacities)
            assignments: List[List[int]] = [list() for _ in capacities]
            for workload, structure_index in tasks:
                node_rank = min(
                    active_nodes,
                    key=lambda candidate: (
                        loads[candidate] / capacities[candidate], candidate
                    ),
                )
                loads[node_rank] += workload
                assignments[node_rank].append(structure_index)
            node_structure_indices = tuple(
                tuple(indices) for indices in assignments
            )
        else:
            node_structure_indices = self._node_structure_indices_cache

        # Atom indices in each node-local graph order are used both to gather
        # its coordinate slice and to restore its disjoint results. Whole
        # structures never cross node boundaries, so no reduction is needed.
        atom_offsets = [0]
        for n_structure_atom in atom_counts:
            atom_offsets.append(atom_offsets[-1] + n_structure_atom)
        node_atom_indices: List[List[int]] = list()
        for indices in node_structure_indices:
            atom_indices = list()
            for structure_index in indices:
                atom_indices.extend(
                    range(
                        atom_offsets[structure_index],
                        atom_offsets[structure_index + 1],
                    )
                )
            node_atom_indices.append(atom_indices)

        # Registered non-coordinate shared attributes are extracted once on
        # CPU and sliced per node with the same PyG leading-dimension rule used
        # by the local executors. Inactive nodes receive no payload.
        node_extra_shared_values: List[Dict[str, th.Tensor]] = [
            dict() for _ in range(self._world_size)
        ]
        if len(self._extra_shared_attrs) > 0:
            for attr_name in self._extra_shared_attrs:
                attr_value = getattr(graph, attr_name, None)
                if not th.is_tensor(attr_value):
                    raise TypeError(
                        f'Shared attribute "{attr_name}" must be a torch.Tensor, '
                        f'but got {type(attr_value)}.'
                    )
                attr_value_cpu = attr_value.detach().to('cpu').contiguous()
                for node_rank in range(self._world_size):
                    if len(node_structure_indices[node_rank]) == 0:
                        continue
                    node_extra_shared_values[node_rank][attr_name] = (
                        _slice_shared_attribute(
                            attr_value_cpu, attr_name,
                            node_structure_indices[node_rank],
                            node_atom_indices[node_rank], atom_counts,
                        )
                    )

        # Section: send local graph configuration only when it changed.
        # Graph positions are excluded from the signature; the per-step run
        # message always carries fresh coordinates, so caching is unaffected by
        # position updates.
        need_local_config = (
            len(node_structure_indices[0]) > 0
            and self._local_node_key
            != (graph_signature, node_structure_indices[0])
        )
        need_remote_ranks = [
            node_rank for node_rank in range(1, self._world_size)
            if len(node_structure_indices[node_rank]) > 0
            and self._remote_configs.get(node_rank)
            != (graph_signature, node_structure_indices[node_rank])
        ]
        configure_payloads: Dict[int, Dict[str, Any]] = dict()
        if need_local_config or len(need_remote_ranks) > 0:
            # Existing graph positions are required by Batch.from_data_list()
            # only when a node graph is actually rebuilt; this mutation matches
            # the local executor's own configure path.
            setattr(graph, self.pos_attr_name, X.reshape(-1, 3).contiguous())
            graph_list = graph.to_data_list()
            if need_local_config:
                local_indices = node_structure_indices[0]
                self._local_node_graph = Batch.from_data_list(
                    [graph_list[index] for index in local_indices]
                ).to('cpu')
                self._local_node_key = (graph_signature, local_indices)
            for node_rank in need_remote_ranks:
                indices = node_structure_indices[node_rank]
                # Each node receives only the structures assigned to it; the
                # complete graph never leaves rank 0.
                node_graph = Batch.from_data_list(
                    [graph_list[index] for index in indices]
                ).to('cpu')
                configure_payloads[node_rank] = {
                    'graph': node_graph,
                    'n_atom': len(node_atom_indices[node_rank]),
                }
        if len(configure_payloads) > 0:
            self._dispatch_command_with_ack('configure', configure_payloads)
            for node_rank in configure_payloads:
                self._remote_configs[node_rank] = (
                    graph_signature, node_structure_indices[node_rank]
                )

        self._graph_signature_cache = graph_signature
        self._atom_counts_cache = atom_counts
        self._node_structure_indices_cache = node_structure_indices
        self._node_capacity_cache = capacity_key

        # Section: dispatch per-step coordinates and evaluate rank 0's share.
        # A single device-to-host copy serves all nodes; each node receives only
        # its own atom rows. Remote requests are sent before rank 0 evaluates
        # locally so their model work overlaps with local model work.
        setattr(graph, self.pos_attr_name, X.reshape(-1, 3).contiguous())
        x_cpu = X.detach().reshape(-1, 3).to(
            'cpu', non_blocking=False
        ).contiguous()
        active_remote_ranks = [
            node_rank for node_rank in range(1, self._world_size)
            if len(node_structure_indices[node_rank]) > 0
        ]
        run_generation = 0
        if len(active_remote_ranks) > 0:
            self._generation += 1
            run_generation = self._generation
            grad_enabled = th.is_grad_enabled()
            for node_rank in active_remote_ranks:
                coords_node = x_cpu[
                    th.as_tensor(node_atom_indices[node_rank], dtype=th.int64)
                ].contiguous()
                try:
                    dist.send_object_list(
                        [
                            (
                                'run',
                                run_generation,
                                (grad_enabled, X.dtype),
                            )
                        ],
                        dst=node_rank,
                    )
                    dist.send(coords_node, dst=node_rank)
                    for attr_name in self._extra_shared_attrs:
                        dist.send(
                            node_extra_shared_values[node_rank][attr_name].contiguous(),
                            dst=node_rank,
                        )
                except Exception as exc:
                    raise self._record_fatal_error(
                        f'Failed to send evaluation input to node {node_rank}: {exc}',
                        failed_ranks=[node_rank],
                    ) from exc

        local_result = None
        local_indices = node_structure_indices[0]
        if len(local_indices) > 0:
            if self._local_executor is None:
                raise self._record_fatal_error(
                    'Structures were assigned to rank 0, but its local executor is missing.'
                )
            local_x = x_cpu[
                th.as_tensor(node_atom_indices[0], dtype=th.int64)
            ].to(self._local_executor.master_device)
            try:
                # Rank 0's local executor reads non-coordinate shared
                # attributes from this graph, so update them before Energy.
                for attr_name, attr_value in node_extra_shared_values[0].items():
                    setattr(self._local_node_graph, attr_name, attr_value)
                # The local executor returns energy on its master device and
                # keeps the matching forces in ``forces``; copy both to CPU so
                # every node result follows the same reassembly path.
                local_energies = self._local_executor.Energy(
                    local_x, self._local_node_graph
                )
                local_forces = self._local_executor.forces
                if local_forces is None:
                    raise RuntimeError('The local executor did not return forces.')
                local_energies_cpu = local_energies.detach().reshape(-1).to(
                    'cpu', non_blocking=False
                ).contiguous()
                local_forces_cpu = local_forces.detach().reshape(-1, 3).to(
                    'cpu', non_blocking=False
                ).contiguous()
            except Exception as exc:
                raise self._record_fatal_error(
                    f'Rank-0 local evaluation failed: {exc}'
                ) from exc
            local_result = (
                tuple(local_indices), local_energies_cpu,
                local_forces_cpu, node_atom_indices[0],
            )

        # Section: collect remote results.
        # The status object is received before the tensor payloads so a failed
        # evaluator is reported without rank 0 blocking on a tensor receive.
        remote_results = list()
        for node_rank in active_remote_ranks:
            indices = node_structure_indices[node_rank]
            try:
                status_list = [None]
                dist.recv_object_list(status_list, src=node_rank)
                status_item = status_list[0]
                if (
                        not isinstance(status_item, tuple)
                        or len(status_item) < 3
                        or status_item[0] != 'result'
                        or status_item[1] != run_generation
                ):
                    raise RuntimeError(
                        f'Node {node_rank} reported a malformed or mismatched result status.'
                    )
                if status_item[2] is not None:
                    raise RuntimeError(
                        f'Node {node_rank} failed during model evaluation:\n{status_item[2]}'
                    )
                node_energies_cpu = th.empty(len(indices), dtype=X.dtype)
                node_forces_cpu = th.empty(
                    (len(node_atom_indices[node_rank]), 3), dtype=X.dtype
                )
                dist.recv(node_energies_cpu, src=node_rank)
                dist.recv(node_forces_cpu, src=node_rank)
            except Exception as exc:
                raise self._record_fatal_error(
                    f'Failed to receive evaluation result from node {node_rank}: {exc}',
                    failed_ranks=[node_rank],
                ) from exc
            remote_results.append(
                (
                    tuple(indices), node_energies_cpu,
                    node_forces_cpu, node_atom_indices[node_rank],
                )
            )

        # Section: restore results into the complete batch.
        # Assignments partition whole structures across nodes, so each index is
        # written by exactly one producer; index_copy_ preserves that invariant
        # and avoids any cross-node floating-point reduction.
        energies_all = th.empty(len(atom_counts), dtype=X.dtype)
        forces_all = th.empty((n_atom, 3), dtype=X.dtype)
        if local_result is not None:
            result_indices, result_energies, result_forces, result_atoms = local_result
            energies_all.index_copy_(
                0, th.as_tensor(result_indices, dtype=th.int64), result_energies
            )
            forces_all.index_copy_(
                0, th.as_tensor(result_atoms, dtype=th.int64), result_forces
            )
        for result_indices, result_energies, result_forces, result_atoms in remote_results:
            energies_all.index_copy_(
                0, th.as_tensor(result_indices, dtype=th.int64), result_energies
            )
            forces_all.index_copy_(
                0, th.as_tensor(result_atoms, dtype=th.int64), result_forces
            )
        energy_tensor = energies_all.to(self.master_device)
        forces_tensor = forces_all.to(self.master_device)
        self.X = X
        self.forces = forces_tensor
        return energy_tensor

    def Grad(self, X: th.Tensor, graph: Any) -> th.Tensor:
        """Return the negative model force for one coordinate batch.

        Args:
            X: Coordinate tensor with the layout accepted by :meth:`Energy`.
            graph: PyG Batch matching ``X``.

        Return:
            A contiguous gradient tensor with the same shape as ``X``. The
            immediately preceding :meth:`Energy` result is consumed once;
            otherwise this method performs one synchronous evaluation.
        """
        origin_shape = X.shape
        if (self.X is None) or (not compare_tensors(X, self.X)):
            self.forces = None
        if self.forces is None:
            self.Energy(X, graph)
        force = self.forces
        self.forces = None
        return -force.reshape(origin_shape).contiguous()
