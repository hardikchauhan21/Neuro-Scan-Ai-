import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient

    import api
    with TestClient(api.app) as c:
        yield c


@pytest.fixture(scope="session")
def predictor(client):
    return client.app.state.predictor
