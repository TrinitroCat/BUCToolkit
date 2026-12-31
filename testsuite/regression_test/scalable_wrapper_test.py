#!/usr/bin/env python3
"""Run two-rank distributed checks for the scalable wrapper.

Every check runs in a fresh process pair because one process owns exactly one
default process group for its lifetime (the group is borrowed, never destroyed).

The worker side is a bare ``import BUCToolkit``: the package entry gate
diverts the non-zero rank, which blocks for the ``construction_info``
envelope, rebuilds its evaluator from the transmitted model source, serves
the round protocol, and exits cleanly on ``close``. The master side runs
this script with the complete launcher triple as well: the worker is
launched first and blocks at the rendezvous, the master's gate joins the
same group during its import, and the wrapper's ``mpi_init`` entry then
reuses that group — no backend is named on either path.

The model fixtures live in ``scalable_wrapper_models.py`` — bare code,
because rank 0 transmits that module's whole source text to the workers,
which execute it into a rank-determined namespace with no file identity.

Example:
    python testsuite/regression_test/scalable_wrapper_test.py
"""
import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path

import torch as th

# Prefer this checkout over any separately installed BUCToolkit version.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
# The model fixtures sit beside this script; direct runs already get the
# script directory on sys.path, pytest collection gets it via its import
# mode — the explicit insert makes both paths unambiguous.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from BUCToolkit.BatchOptim.minimize.FIRE import FIRE
from BUCToolkit.BatchStructures.batch import Batch
from BUCToolkit.BatchStructures.data import Data
from BUCToolkit.utils import FatalError
from BUCToolkit.model_wrappers.pyg_model_wrappers import Model_Wrapper_pyg
from BUCToolkit.model_wrappers.scalable_pyg_wrapper import _ScalablePygWrapper
from BUCToolkit.model_wrappers.splitters.scalable_splitter import PygScalableSplitter
from scalable_wrapper_models import FailingPotential, SimpleSpringPotential


def make_graph(batch_size):
    generator = th.Generator(device='cpu').manual_seed(20261229)
    data_list = list()
    atom_counts = list()
    for i in range(batch_size):
        # Deterministic irregular sizes exercise LPT assignment and restoration.
        n_atom = 8 + (i * 5) % 24
        pos0 = th.randn((n_atom, 3), generator=generator)
        pos = pos0 + 0.1 * th.randn((n_atom, 3), generator=generator)
        data_list.append(Data(pos=pos, pos0=pos0))
        atom_counts.append(n_atom)
    return Batch.from_data_list(data_list), atom_counts


def make_input(graph):
    return graph.pos.detach().clone().unsqueeze(0)


def run_fire(wrapper, graph, atom_counts, steps):
    runner = FIRE(
        E_threshold=0., F_threshold=0., maxiter=steps, steplength=0.01,
        output_file=None, device='cpu', verbose=0, _hold_samples=True,
    )
    return runner.run(
        wrapper.Energy, make_input(graph), grad_func=wrapper.Grad,
        func_args=(graph,), grad_func_args=(graph,),
        is_grad_func_contain_y=False, require_grad=False, output_grad=True,
        batch_indices=atom_counts,
    )


def _make_wrapper(evaluator, world_size):
    # The gate joined the group during this process's import (complete
    # launcher triple), so the wrapper's mpi_init entry reuses it — the
    # reuse state. No backend is named on this path.
    wrapper = _ScalablePygWrapper(evaluator, devices_list=['cpu'] * world_size)
    wrapper.set_splitter(
        PygScalableSplitter(world_size, 'structure'),
        PygScalableSplitter(world_size, 'atom'),
    )
    return wrapper


def _check_correctness(world_size):
    graph, atom_counts = make_graph(8)
    X = make_input(graph)
    wrapper = _make_wrapper(Model_Wrapper_pyg(SimpleSpringPotential()), world_size)
    wrapper.eval()
    try:
        # Reference values from unsplit evaluations.
        reference = Model_Wrapper_pyg(SimpleSpringPotential())
        expected_energy = reference.Energy(X, graph)
        expected_grad = reference.Grad(X, graph)

        energy = wrapper.Energy(X, graph)
        if energy.shape != expected_energy.shape:
            raise AssertionError('Energy shape differs from the reference.')
        if not th.allclose(energy, expected_energy):
            raise AssertionError('Energies differ from the single-device reference.')
        grad = wrapper.Grad(X, graph)
        if grad.shape != X.shape:
            raise AssertionError('Gradient layout differs from X.')
        if not th.allclose(grad, expected_grad):
            raise AssertionError('Cached gradients differ from the reference.')

        # Changed coordinates invalidate the forces cache: the grad round runs.
        X_changed = X + 1.0
        reference_changed = Model_Wrapper_pyg(SimpleSpringPotential())
        reference_changed.Energy(X_changed, graph)
        expected_grad_changed = reference_changed.Grad(X_changed, graph)
        grad_changed = wrapper.Grad(X_changed, graph)
        if not th.allclose(grad_changed, expected_grad_changed):
            raise AssertionError('Grad-round gradients differ from the reference.')

        # Unchanged graph: the second Energy round reuses the configure cache.
        energy_again = wrapper.Energy(X, graph)
        if not th.allclose(energy_again, expected_energy):
            raise AssertionError('The second Energy round differs.')

        # Engine-level end-to-end: FIRE through the distributed wrapper must
        # reproduce the single-device trajectory (the engine never sees ranks).
        dist_fire, dist_X, dist_grad = run_fire(wrapper, graph.clone(), atom_counts, 10)
        single_fire, single_X, single_grad = run_fire(
            Model_Wrapper_pyg(SimpleSpringPotential()), graph.clone(), atom_counts, 10
        )
        energy_error = th.max(th.abs(dist_fire[0] - single_fire[0])).item()
        coordinate_error = th.max(th.abs(dist_X - single_X)).item()
        gradient_error = th.max(th.abs(dist_grad - single_grad)).item()
        if max(energy_error, coordinate_error, gradient_error) > 1.e-5:
            raise AssertionError(
                f'FIRE results differ: energy={energy_error}, '
                f'X={coordinate_error}, grad={gradient_error}.'
            )
    finally:
        wrapper.close()
    print('correctness session passed')


def _check_fatal(world_size):
    graph, _ = make_graph(4)
    X = make_input(graph)
    wrapper = _make_wrapper(Model_Wrapper_pyg(FailingPotential()), world_size)
    try:
        try:
            wrapper.Energy(X, graph)
        except FatalError:
            pass
        else:
            raise AssertionError('A failing evaluator did not raise FatalError.')
        try:
            wrapper.Energy(X, graph)
        except FatalError:
            pass
        else:
            raise AssertionError('A closed wrapper accepted another Energy call.')
    finally:
        wrapper.close()
    print('fatal-error session passed')


def _free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(('127.0.0.1', 0))
        return str(sock.getsockname()[1])


def _launch_session(session):
    """Run one check in a fresh process pair (one process group per process)."""
    port = _free_port()
    script = str(Path(__file__).resolve())
    repo_root = str(Path(__file__).resolve().parents[2])
    # Both sides carry the complete launcher triple. The worker is launched
    # first: its gate diverts it into the task flow and blocks at the
    # rendezvous; the master's gate joins the same group during its import,
    # completing the rendezvous before the test code runs.
    launcher_env = {
        'MASTER_ADDR': '127.0.0.1', 'MASTER_PORT': port, 'WORLD_SIZE': '2',
    }
    master_env = dict(os.environ, **launcher_env, RANK='0')
    worker_env = dict(
        os.environ, **launcher_env, RANK='1',
        PYTHONPATH=repo_root + os.pathsep + os.environ.get('PYTHONPATH', ''),
    )
    worker = subprocess.Popen(
        [sys.executable, '-c', 'import BUCToolkit'],
        env=worker_env,
    )
    master = subprocess.Popen(
        [sys.executable, script, '--session', session],
        env=master_env,
    )
    try:
        worker_status = worker.wait(timeout=600)
        master_status = master.wait(timeout=600)
    except subprocess.TimeoutExpired:
        master.kill()
        worker.kill()
        raise SystemExit(f'Session {session!r} timed out.')
    if worker_status != 0 or master_status != 0:
        raise SystemExit(
            f'Session {session!r} failed '
            f'(master={master_status}, worker={worker_status}).'
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        '--session', choices=('correctness', 'fatal'), default=None,
        help='Internal: run the rank-0 side of one check session.',
    )
    args = parser.parse_args()
    if args.session is not None:
        if args.session == 'correctness':
            _check_correctness(world_size=2)
        else:
            _check_fatal(world_size=2)
        return
    _launch_session('correctness')
    _launch_session('fatal')
    print('scalable wrapper tests passed')


if __name__ == '__main__':
    main()
