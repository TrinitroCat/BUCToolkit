#  Copyright (c) 2026.12.30, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: scalable_wrapper_models.py
#  Environment: Python 3.12
"""Bare-form model fixtures for the scalable wrapper integration test.

This module is the workers' reconstruction source: rank 0 reads its whole
text and broadcasts it inside the ``construction_info`` envelope, and every
worker executes it into a rank-determined namespace with no file identity.
It must therefore stay bare code — no ``__file__`` usage, no ``sys.path``
tricks, and no ``__main__`` blocks; only the torch import and the model
class definitions may live here.
"""
import torch as th


class SimpleSpringPotential(th.nn.Module):
    """Independent harmonic wells with exact energy and force outputs."""
    def forward(self, data):
        displace = data.pos - data.pos0
        energy = th.zeros(data.num_graphs, dtype=data.pos.dtype, device=data.pos.device)
        energy.index_add_(0, data.batch, 0.5 * th.sum(displace ** 2, dim=-1))
        return {'energy': energy, 'forces': -displace}


class FailingPotential(th.nn.Module):
    def forward(self, data):
        raise RuntimeError('intentional evaluator failure')