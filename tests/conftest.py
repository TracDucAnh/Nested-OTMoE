import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    from fixtures import make_data, make_tiny_model

    base = tmp_path_factory.mktemp("tiny")
    return {"model": make_tiny_model(str(base / "model")), "data": make_data(str(base / "data")), "root": str(base)}
