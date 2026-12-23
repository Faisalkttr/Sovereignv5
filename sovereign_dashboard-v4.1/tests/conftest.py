import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


import pytest


@pytest.fixture(autouse=True)
def _clear_profile_cache():
    """The remembered Yahoo profiles are process-wide; keep tests independent."""
    try:
        from engines import valuation_engine
        valuation_engine._PROFILE_CACHE.clear()
    except Exception:
        pass
    yield
