import pytest

from meridian.db import connect, reset
from meridian.market import load
from meridian.security import limiter


@pytest.fixture()
def db_path(tmp_path, monkeypatch):
    path = tmp_path / "meridian.db"
    monkeypatch.setenv("MERIDIAN_DB", str(path))
    monkeypatch.setenv("MERIDIAN_REPORTS", str(tmp_path / "reports"))
    monkeypatch.setenv("MERIDIAN_BACKUPS", str(tmp_path / "backups"))
    monkeypatch.setenv("MERIDIAN_ROLE", "admin")  # stdio default is trader; tests exercise every tool
    monkeypatch.setenv("MERIDIAN_RATE_PER_MIN", "10000")
    monkeypatch.setenv("MERIDIAN_WRITE_RATE_PER_MIN", "10000")
    limiter.reset()
    reset(path)
    return path


@pytest.fixture()
def conn(db_path):
    c = connect(db_path)
    yield c
    c.close()


@pytest.fixture(scope="session")
def market():
    return load()


@pytest.fixture()
def anyio_backend():
    return "asyncio"
