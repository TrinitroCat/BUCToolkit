#  Copyright (c) 2026.7.20, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: splitters/__init__.py
#  Environment: Python 3.12
"""Stateful batch splitters paired with model wrappers."""

from typing import Any

from .regular_splitter import RegularSplitter
from .pyg_splitter import PygSplitter

SPLITTER_PRESETS = {
    'regular': RegularSplitter,
    'pyg': PygSplitter,
}


def get_splitter(
        name: str,
        file_path: str | None = None,
) -> type[Any]:
    """Return a registered splitter class or load one from a file.

    Args:
        name: Preset keyword (for example ``'regular'`` or ``'pyg'``) when
            ``file_path`` is ``None``; otherwise the class name in the file.
        file_path: Python source file to load the named splitter class from.

    Returns:
        The selected splitter class.

    Raises:
        TypeError: If ``name`` or ``file_path`` has an invalid type, or the
            loaded object is not a class.
        ValueError: If no preset is registered under ``name``.
        FileNotFoundError: If ``file_path`` does not exist.
        ImportError: If the source file cannot be imported.
        AttributeError: If ``name`` is absent from the source file.
    """
    if not isinstance(name, str):
        raise TypeError(f'`name` must be a string, but got {type(name)}.')
    if file_path is None:
        keyword = name.lower()
        try:
            return SPLITTER_PRESETS[keyword]
        except KeyError as error:
            raise ValueError(
                f'Unknown splitter preset {name!r}; available presets are '
                f'{sorted(SPLITTER_PRESETS)}.'
            ) from error
    if not isinstance(file_path, str):
        raise TypeError(
            f'`file_path` must be a string or None, but got {type(file_path)}.'
        )
    from BUCToolkit.cli.main import load_model
    splitter = load_model(file_path, name)
    if not isinstance(splitter, type):
        raise TypeError(
            f'Custom splitter {name!r} in {file_path!r} must be a class, but '
            f'got {type(splitter)}.'
        )
    return splitter


__all__ = ['RegularSplitter', 'PygSplitter', 'SPLITTER_PRESETS', 'get_splitter']
