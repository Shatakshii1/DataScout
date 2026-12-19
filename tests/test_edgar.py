import pytest
from sec_fixtures import FakeSEC

from datascout.edgar import EdgarClient, EdgarError

URL = "https://www.sec.gov/files/company_tickers.json"


def test_user_agent_must_contain_contact_email(tmp_path):
    with pytest.raises(ValueError, match="User-Agent"):
        EdgarClient("just-a-name", tmp_path)


def test_sends_declared_user_agent(fake_sec, make_client):
    make_client(fake_sec).get(URL)
    assert fake_sec.requests[0].headers["user-agent"] == "Test User test@example.com"


def test_second_get_is_served_from_cache(fake_sec, make_client):
    c = make_client(fake_sec)
    first, second = c.get(URL), c.get(URL)
    assert not first.from_cache and second.from_cache
    assert c.network_calls == 1 and len(fake_sec.requests) == 1
    assert first.sha256 == second.sha256


def test_rate_limit_spaces_requests(fake_sec, make_client, clock):
    c = make_client(fake_sec, min_interval=0.5)
    for cik in (1000001, 1000002, 1000003):
        c.company_facts(cik)
    assert clock.sleeps and all(s >= 0.49 for s in clock.sleeps)
    assert len(clock.sleeps) == 2        # no wait before the first request


def test_retries_429_honoring_retry_after(make_client, clock):
    sec = FakeSEC(extra_status={URL: [429, 503]})
    resp = make_client(sec).get(URL)
    assert resp.content and len(sec.requests) == 3
    assert 3.0 in clock.sleeps            # Retry-After: 3 was respected


def test_404_fails_fast_without_retry(make_client):
    sec = FakeSEC()
    with pytest.raises(EdgarError, match="404"):
        make_client(sec).get("https://data.sec.gov/api/xbrl/companyfacts/CIK0000000001.json")
    assert len(sec.requests) == 1


def test_gives_up_after_max_retries(make_client):
    sec = FakeSEC(extra_status={URL: [500] * 10})
    with pytest.raises(EdgarError):
        make_client(sec, max_retries=2).get(URL)
    assert len(sec.requests) == 3


def test_refresh_archives_previous_bytes_instead_of_overwriting(fake_sec, make_client, tmp_path):
    c = make_client(fake_sec)
    first = c.get(URL)
    fake_sec.routes[URL] = b'{"changed": true}'
    c.get(URL, refresh=True)
    archived = [p for p in (tmp_path / "raw").iterdir() if p.name != first.path.name]
    assert len(archived) == 1 and archived[0].read_bytes().startswith(b'{"0"')


def test_ticker_map(fake_sec, make_client):
    m = make_client(fake_sec).ticker_map()
    assert m["ACME"] == (1000001, "ACME SEMICONDUCTOR CORP (FIXTURE)")
