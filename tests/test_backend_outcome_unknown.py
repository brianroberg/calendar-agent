"""api-proxy's ``backend_outcome_unknown`` 502 (issue #13).

The proxy answers 502 both when a request was not sent to Google
(``error: backend_error``) and when it was sent but no complete answer came
back (``error: backend_outcome_unknown``). A write in the second case may have
been applied, so reporting it as failed invites a retry and a duplicate event.

These tests run the real routes and the real proxy client; only the HTTP
transport to the proxy is replaced, by a handler that records what was sent.
"""

import functools
import json

import httpx
import pytest

from calendar_agent import calendar_server
from calendar_agent.proxy_client import CalendarProxyClient

EVENT = {"id": "e1", "status": "confirmed", "summary": "Planning (made up)"}
EVENT_BODY = {
    "summary": "Planning (made up)",
    "start": {"dateTime": "2030-01-15T10:00:00Z"},
    "end": {"dateTime": "2030-01-15T11:00:00Z"},
}

# The bodies api-proxy builds (src/api_proxy/upstream.py, backend_failure_detail).
UNKNOWN_MESSAGE = (
    "No complete response from upstream calendar.example (ReadTimeout); the request "
    "may have reached it, so its outcome is unknown"
)
UNKNOWN = {"error": "backend_outcome_unknown", "message": UNKNOWN_MESSAGE}
NOT_SENT = {
    "error": "backend_error",
    "message": "Could not reach upstream calendar.example (ConnectError); the request was not sent",
}

EVENTS_PATH = "/calendars/primary/events"
EVENT_PATH = f"{EVENTS_PATH}/e1"
# Every route whose answer is one event: (method, path, body).
EVENT_WRITES = {
    "create": ("POST", EVENTS_PATH, EVENT_BODY),
    "update": ("PUT", EVENT_PATH, EVENT_BODY),
    "patch": ("PATCH", EVENT_PATH, {"summary": "Renamed"}),
    "respond": ("POST", f"{EVENT_PATH}/respond", {"response_status": "accepted"}),
}
BULK_OPS = {
    "update": {
        "operation": "update", "event_id": "e1", "calendar_id": "primary", "updates": EVENT_BODY,
    },
    "patch": {
        "operation": "patch", "event_id": "e1", "calendar_id": "primary",
        "updates": {"summary": "Renamed"},
    },
    "delete": {"operation": "delete", "event_id": "e1", "calendar_id": "primary"},
}


class FakeProxy:
    """Answers the client's requests; ``write`` and ``read`` are (status, content)."""

    def __init__(self):
        self.write: tuple[int, object] = (502, UNKNOWN)
        self.read: tuple[int, object] = (200, EVENT)
        self.sent: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(request.method)
        status, content = self.read if request.method == "GET" else self.write
        if isinstance(content, bytes):
            return httpx.Response(status, content=content)
        return httpx.Response(status, content=json.dumps(content))

    @property
    def writes(self) -> list[str]:
        return [method for method in self.sent if method != "GET"]


@pytest.fixture
def proxy(monkeypatch):
    fake = FakeProxy()
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(fake)),
    )
    monkeypatch.setattr(
        calendar_server,
        "get_calendar_client",
        lambda: CalendarProxyClient(proxy_url="http://proxy.invalid", api_key="k"),
    )
    return fake


def send(client, method: str, path: str, body: dict | None = None) -> httpx.Response:
    return client.request(method, path, json=body)


@pytest.mark.parametrize("write", EVENT_WRITES)
class TestSingleEventWrites:
    """These envelopes have no ``outcome`` field: unknown is a 504 whose
    ``error`` starts "Outcome unknown:", as for this server's own timeout."""

    def test_unknown_outcome_is_504_and_sent_once(self, client_no_mocks, proxy, write):
        response = send(client_no_mocks, *EVENT_WRITES[write])
        assert response.status_code == 504
        data = response.json()
        assert set(data) == {"success", "event", "error", "warnings"}
        assert data["success"] is False
        assert data["event"] is None
        assert data["error"].startswith("Outcome unknown: ")
        assert UNKNOWN_MESSAGE in data["error"]
        assert "before retrying" in data["error"]
        assert len(proxy.sent) == 1  # no retry, nothing compensating

    def test_backend_error_is_still_a_definite_failure(self, client_no_mocks, proxy, write):
        proxy.write = (502, NOT_SENT)
        response = send(client_no_mocks, *EVENT_WRITES[write])
        assert response.status_code == 502
        assert "Outcome unknown" not in response.json()["error"]
        assert len(proxy.sent) == 1


class TestDelete:
    """The delete re-reads the event before answering, as after a timeout."""

    def test_event_still_present_is_unknown(self, client_no_mocks, proxy):
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 504
        data = response.json()
        assert data["success"] is False
        assert data["outcome"] == "unknown"
        assert data["error"].startswith("Outcome unknown: ")
        assert proxy.sent == ["DELETE", "GET"]

    def test_message_does_not_blame_a_timeout_or_the_operator(self, client_no_mocks, proxy):
        """The operator has already approved this one; waiting for an approval
        would be the wrong thing to do about it."""
        message = send(client_no_mocks, "DELETE", EVENT_PATH).json()["message"]
        assert message.startswith("Deletion outcome unknown: ")
        assert "timeout" not in message
        assert "operator" not in message

    def test_event_gone_is_success(self, client_no_mocks, proxy):
        proxy.read = (404, {"error": "backend_error", "message": "Not Found"})
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 200
        assert response.json()["outcome"] == "succeeded"
        assert proxy.sent == ["DELETE", "GET"]

    def test_unreadable_re_read_is_unknown(self, client_no_mocks, proxy):
        proxy.read = (502, UNKNOWN)
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 504
        assert response.json()["outcome"] == "unknown"
        assert proxy.sent == ["DELETE", "GET"]

    def test_backend_error_with_event_present_is_failed(self, client_no_mocks, proxy):
        proxy.write = (502, NOT_SENT)
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 502
        assert response.json()["outcome"] == "failed"


class TestBulkActions:
    @pytest.mark.parametrize("operation", BULK_OPS)
    def test_unknown_outcome_is_reported_and_stops_the_batch(
        self, client_no_mocks, proxy, operation
    ):
        operations = [BULK_OPS[operation], BULK_OPS["patch"] | {"event_id": "e2"}]
        response = send(client_no_mocks, "POST", "/bulk-actions", {"operations": operations})
        assert response.status_code == 504
        data = response.json()
        assert [r["outcome"] for r in data["results"]] == ["unknown", "not_attempted"]
        assert data["results"][0]["error"].startswith("Outcome unknown: ")
        assert data["unknown_count"] == 1
        assert data["not_attempted_count"] == 1
        assert data["error_count"] == 0
        assert len(proxy.writes) == 1

    def test_not_attempted_reason_does_not_blame_a_timeout_or_the_operator(
        self, client_no_mocks, proxy
    ):
        operations = [BULK_OPS["update"], BULK_OPS["patch"] | {"event_id": "e2"}]
        response = send(client_no_mocks, "POST", "/bulk-actions", {"operations": operations})
        reason = response.json()["results"][1]["error"]
        assert reason.startswith("Not attempted: ")
        assert "timed out" not in reason
        assert "operator" not in reason

    @pytest.mark.parametrize("operation", BULK_OPS)
    def test_backend_error_is_failed_and_the_batch_goes_on(
        self, client_no_mocks, proxy, operation
    ):
        proxy.write = (502, NOT_SENT)
        operations = [BULK_OPS[operation], BULK_OPS["patch"] | {"event_id": "e2"}]
        response = send(client_no_mocks, "POST", "/bulk-actions", {"operations": operations})
        assert response.status_code == 502
        assert [r["outcome"] for r in response.json()["results"]] == ["failed", "failed"]
        assert len(proxy.writes) == 2


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param((502, {"message": "no error field"}), id="missing"),
        pytest.param((502, {"error": "something_new", "message": "m"}), id="unrecognised"),
        pytest.param((502, {"error": {"code": 502}, "message": "m"}), id="error-not-a-string"),
        pytest.param((502, b"<html>Bad Gateway</html>"), id="not-json"),
        pytest.param((502, b"\xff\xfe"), id="not-text"),
        pytest.param((502, b""), id="empty"),
        pytest.param((500, UNKNOWN), id="other-status"),
    ],
)
def test_any_other_answer_stays_a_failure(client_no_mocks, proxy, answer):
    proxy.write = answer
    response = send(client_no_mocks, *EVENT_WRITES["create"])
    assert response.status_code == 502
    assert "Outcome unknown" not in response.json()["error"]


@pytest.mark.parametrize("path", ["/calendars", "/calendars/primary", EVENTS_PATH, EVENT_PATH])
def test_a_read_is_a_plain_failure(client_no_mocks, proxy, path):
    """A read changes nothing, so it has no outcome to be unknown."""
    proxy.read = (502, UNKNOWN)
    response = send(client_no_mocks, "GET", path)
    assert response.status_code == 502
    data = response.json()
    assert data["success"] is False
    assert not data["error"].startswith("Outcome unknown")
