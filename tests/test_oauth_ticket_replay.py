"""One-time OAuth tickets must stay one-time under concurrency."""

import threading
from concurrent.futures import ThreadPoolExecutor
from http.cookies import SimpleCookie
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from api.routes.auth import _oauth_ticket_cipher
from core.config import AppSettings
from services.oauth_ticket_store import OAuthTicketStore
from tests.test_linkedin_oauth import _build_test_app

_TICKET_COOKIE = "openhire_oauth_ticket"


def test_store_allows_only_one_concurrent_consume():
    store = OAuthTicketStore()
    barrier = threading.Barrier(8)

    def attempt(_index: int) -> bool:
        barrier.wait()
        return store.consume("same-ticket", ttl_seconds=60)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(attempt, range(8)))

    assert results.count(True) == 1


def test_store_rejects_a_sequential_replay():
    store = OAuthTicketStore()

    assert store.consume("ticket", ttl_seconds=60) is True
    assert store.consume("ticket", ttl_seconds=60) is False


def test_store_prunes_expired_tickets():
    store = OAuthTicketStore()

    assert store.consume("ticket", ttl_seconds=0) is True
    assert store.consume("ticket", ttl_seconds=60) is True


def _issue_ticket(app) -> tuple[str, str]:
    client = TestClient(app)
    authorize = client.get(
        "/auth/linkedin/authorize?role=candidate", follow_redirects=False
    )
    state = authorize.cookies["oauth_state"]
    callback = client.get(
        f"/auth/linkedin/callback?code=mock_test_code&state={state}:candidate",
        follow_redirects=False,
    )

    location = callback.headers["location"]
    ticket = location.split("ticket=")[1].split("&")[0]
    # httpx preserves cookie quoting; Fernet needs the original token bytes.
    cookies = SimpleCookie()
    cookies.load(f"{_TICKET_COOKIE}={callback.cookies[_TICKET_COOKIE]}")
    encrypted = cookies[_TICKET_COOKIE].value
    return ticket, encrypted


def _client_with_ticket(app, encrypted: str) -> TestClient:
    client = TestClient(app)
    client.cookies.set(_TICKET_COOKIE, encrypted)
    return client


def _settings() -> AppSettings:
    return AppSettings(
        environment="development",
        linkedin_mock_enabled=True,
        auth_enabled=True,
        log_access=False,
    )


def test_exchange_rejects_a_second_request_with_the_same_cookie():
    app, _, _ = _build_test_app(_settings())
    ticket, encrypted = _issue_ticket(app)

    first = _client_with_ticket(app, encrypted).post(
        "/auth/linkedin/exchange", json={"ticket": ticket}
    )
    assert first.status_code == 200

    second = _client_with_ticket(app, encrypted).post(
        "/auth/linkedin/exchange", json={"ticket": ticket}
    )
    assert second.status_code == 401
    assert second.json()["error"] == "unauthorized"


def test_concurrent_exchange_requests_cannot_both_succeed():
    app, _, _ = _build_test_app(_settings())
    ticket, encrypted = _issue_ticket(app)
    start = threading.Barrier(2)

    def exchange() -> int:
        client = _client_with_ticket(app, encrypted)
        start.wait()
        return client.post(
            "/auth/linkedin/exchange", json={"ticket": ticket}
        ).status_code

    with ThreadPoolExecutor(max_workers=2) as pool:
        statuses = sorted(pool.map(lambda _index: exchange(), range(2)))

    assert statuses == [200, 401]


def test_exchange_rejects_replay_during_fernet_final_valid_second():
    settings = _settings()
    app, _, _ = _build_test_app(settings)
    ticket, encrypted = _issue_ticket(app)
    cipher = _oauth_ticket_cipher(settings)
    # The response cookie is quoted (`"gAAAA...="`) because the Fernet token
    # ends in `=`. The server unquotes it when it parses the request cookie,
    # but this test hands the raw value straight to the cipher. cryptography
    # < 51 silently ignored the quotes while base64-decoding; 51's stricter
    # Fernet rejects them with InvalidToken, so unquote first.
    token = encrypted.strip('"').encode()
    issued = cipher.extract_timestamp(token)

    with (
        patch("time.time", return_value=issued + 0.10),
        patch("services.oauth_ticket_store.time.monotonic", return_value=500.0),
    ):
        first = _client_with_ticket(app, encrypted).post(
            "/auth/linkedin/exchange", json={"ticket": ticket}
        )
    assert first.status_code == 200

    # 60.01 seconds have elapsed, but Fernet still accepts this cookie
    # because its integer timestamp age is exactly 60 seconds.
    with (
        patch("time.time", return_value=issued + 60.11),
        patch("services.oauth_ticket_store.time.monotonic", return_value=560.01),
    ):
        cipher.decrypt(token, ttl=60)
        replay = _client_with_ticket(app, encrypted).post(
            "/auth/linkedin/exchange", json={"ticket": ticket}
        )
    assert replay.status_code == 401
    assert replay.json()["error"] == "unauthorized"


def test_store_rejects_non_finite_or_negative_ttl():
    store = OAuthTicketStore()
    for bad_ttl in (float("nan"), float("inf"), float("-inf"), -1.0):
        with pytest.raises(ValueError, match="finite non-negative"):
            store.consume("ticket-value", ttl_seconds=bad_ttl)
