"""Shared measurements diagnostic."""
from pathlib import Path as _Path
import sys as _sys
_sys.path.insert(0, str(_Path(__file__).resolve().parents[3]))
from diagnostics.common import restricted_measurements as _shared
_sys.modules[__name__] = _shared
