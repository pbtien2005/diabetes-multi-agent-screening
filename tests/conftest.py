"""Keep temporary artifacts in the writable project, not the host sandbox TMP."""
from pathlib import Path
import sys
import uuid
import tempfile

import pytest


def pytest_configure(config):
    if config.option.basetemp is None:
        root = Path(__file__).resolve().parents[1]
        destination = (root / ".test_tmp" / uuid.uuid4().hex).resolve()
        if not destination.is_relative_to(root):
            raise RuntimeError("test temporary directory escaped the project")
        destination.parent.mkdir(parents=True, exist_ok=True)
        runtime_temp=destination.parent/'runtime'
        runtime_temp.mkdir(exist_ok=True)
        tempfile.tempdir=str(runtime_temp)
        config.option.basetemp = str(destination)


@pytest.fixture(autouse=True)
def fresh_streamlit_cache():
    """The page caches its API client, which would otherwise leak from one test into the next."""
    yield
    if "streamlit" in sys.modules:
        sys.modules["streamlit"].cache_resource.clear()
