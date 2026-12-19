"""Stand-ins for the Hermes ``providers`` package, so the plugin imports outside Hermes.

The repo root is the plugin package, as Hermes installs it. Load it here under a fixed package
name, the way Hermes's loader does. ``collect_root_as_dir.py`` keeps pytest from importing that
``__init__.py`` on its own.
"""

import importlib.util
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path

REGISTERED: list = []


@dataclass
class ProviderProfile:
    name: str = ""
    display_name: str = ""
    description: str = ""
    env_vars: tuple = field(default_factory=tuple)
    base_url: str = ""
    auth_type: str = "api_key"
    default_aux_model: str = ""
    fallback_models: tuple = field(default_factory=tuple)


providers = types.ModuleType("providers")
providers.register_provider = REGISTERED.append
providers_base = types.ModuleType("providers.base")
providers_base.ProviderProfile = ProviderProfile
providers.base = providers_base
sys.modules.setdefault("providers", providers)
sys.modules.setdefault("providers.base", providers_base)

ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "hermes_snap_judge", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
)
plugin = importlib.util.module_from_spec(SPEC)
sys.modules["hermes_snap_judge"] = plugin
SPEC.loader.exec_module(plugin)
