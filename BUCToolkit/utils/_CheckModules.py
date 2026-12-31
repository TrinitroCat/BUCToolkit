""" check whether an imported module exists, and read its source text """
#  Copyright (c) 2024-2025.7.4, BUCToolkit.
#  Authors: Pu Pengxin, Song Xin
#  Version: 1.0.1
#  File: _CheckModules.py
#  Environment: Python 3.12

import importlib
import sys
import warnings


# Check modules func
def check_module(module_name: str, pkg_name: None | str = None):
    """
    Check whether imported module exists.
    Args:
        module_name: imported module name.
        pkg_name: package name. It is required when performing a relative import.
                  It specifies the package to use as the anchor point from which to resolve the relative import to an absolute import.

    Returns:
        the imported module if it exists, else return None.

    """
    try:
        pkg = importlib.import_module(module_name, pkg_name)
        return pkg
    except ImportError:
        #warnings.warn(f'Package {module_name} was not found, therefore some related methods would be unavailable.')
        return None


def read_module_source(module_name: str) -> str:
    """Read the whole source text of an imported module (looked up in
    ``sys.modules``; nothing is imported here).

    Args:
        module_name: The module's name.

    Raises:
        ValueError: If the module is not imported, or has no file (for
            example a namespace defined in memory).
    """
    module = sys.modules.get(module_name)
    module_file = getattr(module, '__file__', None)
    if module_file is None:
        raise ValueError(
            f'Cannot locate the source file of module {module_name!r}; the '
            f'module is not imported, or has no __file__ (it may be defined '
            f'in memory).'
        )
    with open(module_file, 'r', encoding='utf-8') as source_file:
        return source_file.read()
