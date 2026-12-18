"""pytest plugin: collect the repo root as a plain directory, not a package.

The repo root is the plugin package, as Hermes installs it. pytest would otherwise import its
``__init__.py`` on its own while collecting, where the relative import of ``judge`` has no
parent package. ``tests/conftest.py`` loads the plugin the way Hermes does instead.

pytest asks the parent directory's conftest how to collect a directory, so a conftest in the
repo root cannot change how the root itself is collected. ``pyproject.toml`` loads this module
with ``-p`` instead.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def pytest_collect_directory(path: Path, parent: pytest.Collector) -> pytest.Dir | None:
    if path == ROOT:
        return pytest.Dir.from_parent(parent, path=path)
    return None
