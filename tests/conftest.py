import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).parent))  # lets tests import sec_fixtures
import os
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "sample_docs"


@pytest.fixture(autouse=True)
def _offline_embedder(monkeypatch):
    monkeypatch.setenv("DATASCOUT_EMBEDDER", "hash")


@pytest.fixture
def docs_dir(tmp_path) -> Path:
    d = tmp_path / "docs"
    shutil.copytree(SAMPLE, d)
    return d


@pytest.fixture
def db_path(tmp_path, monkeypatch) -> Path:
    p = tmp_path / "test.db"
    monkeypatch.setenv("DATASCOUT_DB", str(p))
    return p


@pytest.fixture
def indexed(docs_dir, db_path):
    from datascout.embeddings import HashEmbedder
    from datascout.ingest import ingest
    from datascout.store import Store

    store, emb = Store(db_path), HashEmbedder()
    ingest(store, emb, docs_dir)
    return store, emb, docs_dir


# ---- finance fixtures -------------------------------------------------------------
class FakeClock:
    """Deterministic time: sleeping advances the clock, so rate-limit tests run instantly."""

    def __init__(self):
        self.t, self.sleeps = 0.0, []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


@pytest.fixture
def fake_sec():
    from sec_fixtures import FakeSEC
    return FakeSEC()


@pytest.fixture
def clock():
    return FakeClock()


@pytest.fixture
def make_client(tmp_path, clock):
    from datascout.edgar import EdgarClient

    def _make(sec, store=None, **kw):
        return EdgarClient("Test User test@example.com", tmp_path / "raw", transport=sec.transport, sleep=clock.sleep,
                           clock=clock.now, recorder=store.record_raw_file if store else None, **kw)
    return _make


@pytest.fixture
def fin(db_path, fake_sec, make_client):
    """FinStore with ACME/BETA/GAMA already pulled from the fake SEC."""
    from datascout.fin_pipeline import pull_all
    from datascout.fin_store import FinStore

    store = FinStore(db_path)
    client = make_client(fake_sec, store)
    res = pull_all(client, store, ["ACME", "BETA", "GAMA"], log=lambda m: None)
    assert not res["failed"], res
    return store, client, fake_sec


@pytest.fixture
def fin_delt(db_path, fake_sec, make_client):
    """FinStore with only DELT pulled (annual report amended with a 10-K/A)."""
    from datascout.fin_pipeline import pull_all
    from datascout.fin_store import FinStore
    store = FinStore(db_path)
    client = make_client(fake_sec, store)
    assert not pull_all(client, store, ["DELT"], log=lambda m: None)["failed"]
    return store, client
