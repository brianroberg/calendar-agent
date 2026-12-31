"""A write whose answer was lost is unknown, not failed (issue #13).

The proxy answers 502 both when a request was not sent to Google
(``error: backend_error``) and when it was sent but no complete answer came
back (``error: backend_outcome_unknown``). A write in the second case may have
been applied, so reporting it as failed invites a retry and a duplicate event.
The same holds one step nearer, when the connection to the proxy itself breaks
after the write was sent.

An answer that arrives but cannot be read is the same case again (issue #19):
the write went out, so its outcome is unknown.

These tests run the real routes and the real proxy client; the HTTP transport
to the proxy is replaced by a handler that records what was sent, or, in
``TestRealSocket`` and ``TestRealSocketUnreadableAnswer``, the proxy is a
loopback server that takes the request and hangs up or answers unreadably.
``TestTwoWritesOpenAtOnceOnOneClient`` calls the proxy client itself.
"""

import asyncio
import contextlib
import functools
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from calendar_agent import calendar_server
from calendar_agent.exceptions import ProxyForbiddenError, ProxyOutcomeUnknownError
from calendar_agent.proxy_client import CalendarProxyClient
from tests.factories import AUTH_USER_EMAIL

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
LOOKUP_FAILED = {
    "error": "backend_error",
    "message": (
        "The lookup before the write failed, so the write was not sent: " + UNKNOWN_MESSAGE
    ),
}

# The ``message`` of a delete that was sent, got no usable answer, and whose
# event is still there. A delete that timed out has its own wording, which
# tests/test_calendar_server.py pins.
SENT_BUT_UNANSWERED_DELETE = (
    "Deletion outcome unknown: the delete may have reached Google but no answer "
    "that could be read came back, and the event is still present; the deletion "
    "may yet take effect. Re-verify before acting"
)

# The keys of a single-event answer. A create's answer also says what became
# of the id that was asked for (issue #18; tests/test_create_event_id.py).
ENVELOPE_KEYS = {"success", "event", "error", "warnings"}
CREATE_ONLY_KEYS = {"requested_event_id", "event_id_state", "existing_event"}


def envelope_keys(write: str) -> set[str]:
    return ENVELOPE_KEYS | (CREATE_ONLY_KEYS if write == "create" else set())


EVENTS_PATH = "/calendars/primary/events"
EVENT_PATH = f"{EVENTS_PATH}/e1"
# Every route whose answer is one event: (method, path, body).
EVENT_WRITES = {
    "create": ("POST", EVENTS_PATH, EVENT_BODY),
    "update": ("PUT", EVENT_PATH, EVENT_BODY),
    "patch": ("PATCH", EVENT_PATH, {"summary": "Renamed"}),
    "respond": ("POST", f"{EVENT_PATH}/respond", {"response_status": "accepted"}),
}


def requests_for(write: str, read_back: bool = True) -> list[str]:
    """What the proxy receives for one write whose answer was lost, could not
    be read or was a 5xx: the write, once. After a create, one read follows,
    of the event by the id the create was sent under (issue #18)."""
    method = EVENT_WRITES[write][0]
    return [method, "GET"] if write == "create" and read_back else [method]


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
    """Answers the client's requests; ``write`` and ``read`` are (status, content),
    or an httpx error class to raise instead of answering."""

    def __init__(self):
        self.write: tuple[int, object] | type[httpx.HTTPError] = (502, UNKNOWN)
        self.read: tuple[int, object] | type[httpx.HTTPError] = (200, EVENT)
        self.sent: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.sent.append(request.method)
        answer = self.read if request.method == "GET" else self.write
        if isinstance(answer, type):
            raise answer("made-up transport failure")
        status, content = answer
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
        assert set(data) == envelope_keys(write)
        assert data["success"] is False
        assert data["event"] is None
        assert data["error"].startswith("Outcome unknown: ")
        assert UNKNOWN_MESSAGE in data["error"]
        assert "before retrying" in data["error"]
        assert proxy.sent == requests_for(write)  # no retry, nothing compensating

    def test_backend_error_is_still_a_definite_failure(self, client_no_mocks, proxy, write):
        proxy.write = (502, NOT_SENT)
        response = send(client_no_mocks, *EVENT_WRITES[write])
        assert response.status_code == 502
        assert "Outcome unknown" not in response.json()["error"]
        assert proxy.sent == requests_for(write)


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
        assert message == SENT_BUT_UNANSWERED_DELETE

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
    "extra",
    [
        {"message": None},
        {"message": ""},
        {"message": {"code": 1}},
        {"detail": {"code": 1}},
        {"detail": None},
    ],
    ids=["message-null", "message-empty", "message-object", "detail-object", "detail-null"],
)
def test_a_message_that_is_not_text_gets_the_default(client_no_mocks, proxy, extra):
    proxy.write = (502, {"error": "backend_outcome_unknown"} | extra)
    response = send(client_no_mocks, *EVENT_WRITES["create"])
    assert response.status_code == 504
    assert response.json()["error"] == (
        "Outcome unknown: No complete answer from Google; the write may have been "
        "applied. Verify by re-reading the resource before retrying."
    )


def test_a_detail_that_is_not_text_does_not_hide_the_message(client_no_mocks, proxy):
    proxy.write = (502, UNKNOWN | {"detail": {"code": 1}})
    response = send(client_no_mocks, *EVENT_WRITES["create"])
    assert UNKNOWN_MESSAGE in response.json()["error"]


@pytest.mark.parametrize(
    "answer",
    [
        pytest.param((502, {"message": "no error field"}), id="missing"),
        pytest.param((502, {"error": "something_new", "message": "m"}), id="unrecognised"),
        pytest.param((502, {"error": {"code": 502}, "message": "m"}), id="error-not-a-string"),
        pytest.param((502, b"<html>Bad Gateway</html>"), id="not-json"),
        pytest.param((502, b"\xff\xfe"), id="not-text"),
        pytest.param((502, b""), id="empty"),
        pytest.param((502, ["backend_outcome_unknown"]), id="json-list"),
        pytest.param((502, "backend_outcome_unknown"), id="json-string"),
        pytest.param((502, b"null"), id="json-null"),
        # What the proxy sends when a read it makes before the write failed:
        # the message speaks of an unknown outcome, but the write was not sent.
        pytest.param((502, LOOKUP_FAILED), id="lookup-before-the-write-failed"),
        pytest.param(
            (502, NOT_SENT | {"details": "backend_outcome_unknown"}), id="value-in-another-field"
        ),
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


# The connection broke with the request possibly already read by the proxy.
DROPPED = [
    httpx.ReadError, httpx.WriteError, httpx.CloseError, httpx.RemoteProtocolError,
]
# An answer arrived, so the write was sent, but its body could not be decoded
# (issue #19).
UNDECODABLE = [httpx.DecodingError]
# Nothing was written to the proxy.
NOT_CONNECTED = [
    httpx.ConnectError, httpx.ConnectTimeout, httpx.ProxyError,
    httpx.UnsupportedProtocol, httpx.LocalProtocolError,
]
# Each hop answered the write with a redirect instead of acting on it. The
# client does not follow redirects, so httpx does not raise this today; it is
# here so that moving it to the "unknown" side takes a deliberate change to
# this list (issue #19).
REDIRECTED = [httpx.TooManyRedirects]


@pytest.mark.parametrize("error", DROPPED + UNDECODABLE)
class TestNoReadableAnswerToAWrite:
    """The write may have reached the proxy (the connection dropped) or did
    reach it (an answer came back that could not be decoded)."""

    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_single_event_write_is_unknown_and_sent_once(
        self, client_no_mocks, proxy, write, error
    ):
        proxy.write = error
        response = send(client_no_mocks, *EVENT_WRITES[write])
        assert response.status_code == 504
        data = response.json()
        assert data["success"] is False
        assert data["error"].startswith("Outcome unknown: ")
        assert "before retrying" in data["error"]
        assert proxy.sent == requests_for(write)

    def test_delete_with_the_event_still_present_is_unknown(
        self, client_no_mocks, proxy, error
    ):
        proxy.write = error
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 504
        assert response.json()["outcome"] == "unknown"
        assert response.json()["error"].startswith("Outcome unknown: ")
        # Not the wording of a timeout, which tells the caller that the
        # operator may still approve the delete.
        assert response.json()["message"] == SENT_BUT_UNANSWERED_DELETE
        assert proxy.sent == ["DELETE", "GET"]

    def test_delete_with_the_event_gone_is_success(self, client_no_mocks, proxy, error):
        proxy.write = error
        proxy.read = (404, {"error": "backend_error", "message": "Not Found"})
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 200
        assert response.json()["outcome"] == "succeeded"
        assert proxy.sent == ["DELETE", "GET"]

    def test_dropped_re_read_establishes_nothing(self, client_no_mocks, proxy, error):
        proxy.write = (200, {"success": True})
        proxy.read = error
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 504
        assert response.json()["outcome"] == "unknown"
        assert "could not re-read" in response.json()["message"]
        assert proxy.sent == ["DELETE", "GET"]

    @pytest.mark.parametrize("operation", BULK_OPS)
    def test_bulk_item_is_unknown_and_stops_the_batch(
        self, client_no_mocks, proxy, operation, error
    ):
        proxy.write = error
        operations = [BULK_OPS[operation], BULK_OPS["patch"] | {"event_id": "e2"}]
        response = send(client_no_mocks, "POST", "/bulk-actions", {"operations": operations})
        assert response.status_code == 504
        assert [r["outcome"] for r in response.json()["results"]] == ["unknown", "not_attempted"]
        assert len(proxy.writes) == 1

    @pytest.mark.parametrize("path", ["/calendars", "/calendars/primary", EVENTS_PATH, EVENT_PATH])
    def test_a_read_is_a_plain_failure(self, client_no_mocks, proxy, path, error):
        proxy.read = error
        response = send(client_no_mocks, "GET", path)
        assert response.status_code == 502
        assert "Outcome unknown" not in response.json()["error"]

    def test_ownership_read_before_an_rsvp_is_not_attempted(
        self, client_no_mocks, proxy, error
    ):
        proxy.read = error
        response = send(
            client_no_mocks, "POST", f"/calendars/{AUTH_USER_EMAIL}/events/e1/respond",
            {"response_status": "accepted"},
        )
        assert response.status_code == 502
        assert "Outcome unknown" not in response.json()["error"]
        assert "not attempted and nothing was sent" in response.json()["error"]
        assert proxy.sent == ["GET"]


@pytest.mark.parametrize("error", NOT_CONNECTED + REDIRECTED)
class TestWriteThatStaysFailed:
    """The errors that mean "unknown" are named one by one in the client; these
    are not among them."""

    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_single_event_write_stays_failed(self, client_no_mocks, proxy, write, error):
        proxy.write = error
        response = send(client_no_mocks, *EVENT_WRITES[write])
        assert response.status_code == 502
        assert "Outcome unknown" not in response.json()["error"]
        assert len(proxy.sent) == 1

    def test_delete_stays_failed(self, client_no_mocks, proxy, error):
        proxy.write = error
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 502
        assert response.json()["outcome"] == "failed"
        assert proxy.sent == ["DELETE", "GET"]

    def test_bulk_items_stay_failed(self, client_no_mocks, proxy, error):
        proxy.write = error
        response = send(
            client_no_mocks, "POST", "/bulk-actions", {"operations": list(BULK_OPS.values())}
        )
        assert response.status_code == 502
        assert [r["outcome"] for r in response.json()["results"]] == ["failed"] * 3
        assert len(proxy.writes) == 3


class _HangUpHandler(BaseHTTPRequestHandler):
    """Reads the whole request, records it, and hangs up on a write: before
    answering, or part-way through a 200. A GET is answered in full unless
    ``server.hang_up_on_reads``."""

    protocol_version = "HTTP/1.1"

    def _take(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.received.append((self.command, body))
        self.close_connection = True
        content = json.dumps(EVENT).encode()
        whole = self.command == "GET" and not self.server.hang_up_on_reads
        if not whole and not self.server.start_the_answer:
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content if whole else content[:5])

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _take

    def log_message(self, *args):
        pass


@pytest.fixture(params=[False, True], ids=["no-answer", "answer-cut-off"])
def hanging_proxy(request, monkeypatch):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _HangUpHandler)
    server.daemon_threads = True
    server.received = []
    server.hang_up_on_reads = False
    server.start_the_answer = request.param
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(
        calendar_server,
        "get_calendar_client",
        lambda: CalendarProxyClient(
            proxy_url=f"http://127.0.0.1:{server.server_port}", api_key="k"
        ),
    )
    yield server
    server.shutdown()
    server.server_close()
    thread.join()


class TestRealSocket:
    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_single_event_write(self, client_no_mocks, hanging_proxy, write):
        method, path, body = EVENT_WRITES[write]
        response = send(client_no_mocks, method, path, body)
        assert response.status_code == 504
        assert response.json()["error"].startswith("Outcome unknown: ")
        assert [command for command, _ in hanging_proxy.received] == requests_for(write)
        assert json.loads(hanging_proxy.received[0][1])  # the whole body arrived

    def test_delete(self, client_no_mocks, hanging_proxy):
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 504
        assert response.json()["outcome"] == "unknown"
        assert [command for command, _ in hanging_proxy.received] == ["DELETE", "GET"]

    def test_bulk(self, client_no_mocks, hanging_proxy):
        operations = [BULK_OPS["update"], BULK_OPS["delete"]]
        response = send(client_no_mocks, "POST", "/bulk-actions", {"operations": operations})
        assert response.status_code == 504
        assert [r["outcome"] for r in response.json()["results"]] == ["unknown", "not_attempted"]
        assert [command for command, _ in hanging_proxy.received] == ["PUT"]

    def test_read(self, client_no_mocks, hanging_proxy):
        hanging_proxy.hang_up_on_reads = True
        response = send(client_no_mocks, "GET", EVENT_PATH)
        assert response.status_code == 502
        assert "Outcome unknown" not in response.json()["error"]


def test_an_undecodable_answer_is_not_called_a_broken_connection(client_no_mocks, proxy):
    """The proxy answered; telling the caller the connection broke would be untrue."""
    proxy.write = httpx.DecodingError
    error = send(client_no_mocks, *EVENT_WRITES["create"]).json()["error"]
    assert error.startswith("Outcome unknown: ")
    assert "could not be decoded" in error
    assert "connection" not in error


# Bodies of a 2xx that are not the JSON object a write is answered with.
UNREADABLE_BODIES = [
    pytest.param(b"OK", id="not-json"),
    pytest.param(b"", id="empty"),
    pytest.param(b"<html>Done</html>", id="html"),
    pytest.param(b"\xff\xfe", id="not-text"),
    pytest.param(b"[]", id="json-list"),
    pytest.param(b'"done"', id="json-string"),
    pytest.param(b"null", id="json-null"),
    pytest.param(b"7", id="json-number"),
]


class TestSuccessStatusWithAnUnreadableBody:
    """The proxy answered a write 2xx, which says the write was made, but the
    body is not a JSON object. That is not a failure (issue #19)."""

    @pytest.mark.parametrize("body", UNREADABLE_BODIES)
    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_single_event_write_is_unknown_and_sent_once(
        self, client_no_mocks, proxy, write, body
    ):
        proxy.write = (200, body)
        response = send(client_no_mocks, *EVENT_WRITES[write])
        assert response.status_code == 504
        data = response.json()
        assert set(data) == envelope_keys(write)
        assert data["success"] is False
        assert data["event"] is None
        assert data["error"].startswith("Outcome unknown: The proxy answered 200")
        assert "before retrying" in data["error"]
        assert proxy.sent == requests_for(write)

    @pytest.mark.parametrize("status", [201, 202, 203, 204, 206, 299])
    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_any_other_2xx_is_treated_the_same(self, client_no_mocks, proxy, write, status):
        proxy.write = (status, b"")
        response = send(client_no_mocks, *EVENT_WRITES[write])
        assert response.status_code == 504
        assert response.json()["error"].startswith(f"Outcome unknown: The proxy answered {status}")
        assert proxy.sent == requests_for(write)

    @pytest.mark.parametrize("body", UNREADABLE_BODIES)
    def test_delete_with_the_event_still_present_is_unknown(self, client_no_mocks, proxy, body):
        proxy.write = (200, body)
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 504
        data = response.json()
        assert data["outcome"] == "unknown"
        assert data["error"].startswith("Outcome unknown: ")
        assert data["message"] == SENT_BUT_UNANSWERED_DELETE
        assert proxy.sent == ["DELETE", "GET"]

    @pytest.mark.parametrize("body", UNREADABLE_BODIES)
    def test_delete_with_the_event_gone_is_success(self, client_no_mocks, proxy, body):
        proxy.write = (200, body)
        proxy.read = (404, {"error": "backend_error", "message": "Not Found"})
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 200
        assert response.json()["outcome"] == "succeeded"
        assert proxy.sent == ["DELETE", "GET"]

    @pytest.mark.parametrize("body", UNREADABLE_BODIES)
    @pytest.mark.parametrize("operation", BULK_OPS)
    def test_bulk_item_is_unknown_and_stops_the_batch(
        self, client_no_mocks, proxy, operation, body
    ):
        proxy.write = (200, body)
        operations = [BULK_OPS[operation], BULK_OPS["patch"] | {"event_id": "e2"}]
        response = send(client_no_mocks, "POST", "/bulk-actions", {"operations": operations})
        assert response.status_code == 504
        data = response.json()
        assert [r["outcome"] for r in data["results"]] == ["unknown", "not_attempted"]
        assert data["error_count"] == 0
        assert len(proxy.writes) == 1


# The ``error`` for a 2xx that is not a JSON object. It says "may have been":
# on a delete the same envelope can say the event is still present.
UNREADABLE_2XX_ERROR = (
    "Outcome unknown: The proxy answered 200, but the body of its answer could not "
    "be read as a JSON object; the write may have been applied. Verify by "
    "re-reading the resource before retrying."
)


class TestUnreadable2xxWording:
    """The message is as hedged as the other unknown messages (review of pull
    request #20, item 3)."""

    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_single_event_write(self, client_no_mocks, proxy, write):
        proxy.write = (200, b"OK")
        error = send(client_no_mocks, *EVENT_WRITES[write]).json()["error"]
        assert error == UNREADABLE_2XX_ERROR
        assert "probably" not in error

    def test_delete_with_the_event_still_present(self, client_no_mocks, proxy):
        """``message`` says the event is still there, so ``error`` must not
        say the delete was probably applied."""
        proxy.write = (200, b"OK")
        data = send(client_no_mocks, "DELETE", EVENT_PATH).json()
        assert "still present" in data["message"]
        assert data["error"] == UNREADABLE_2XX_ERROR
        assert "probably" not in data["error"]

    def test_bulk_item(self, client_no_mocks, proxy):
        proxy.write = (200, b"OK")
        response = send(
            client_no_mocks, "POST", "/bulk-actions", {"operations": [BULK_OPS["update"]]}
        )
        assert response.json()["results"][0]["error"] == UNREADABLE_2XX_ERROR


class TestAnswersThisLeavesAlone:
    """What the unreadable-2xx rule must not catch."""

    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_a_2xx_with_a_json_object_is_success(self, client_no_mocks, proxy, write):
        proxy.write = (200, EVENT)
        response = send(client_no_mocks, *EVENT_WRITES[write])
        assert response.status_code == 200
        assert response.json()["success"] is True
        assert response.json()["event"] == EVENT

    @pytest.mark.parametrize(
        "body", [{}, {"success": True}, EVENT], ids=["empty-object", "success", "event"]
    )
    @pytest.mark.parametrize("status", [200, 202])
    def test_a_2xx_with_a_json_object_to_a_delete_is_a_claim_of_success(
        self, client_no_mocks, proxy, status, body
    ):
        """The README's delete table: "success | still present | 502 | failed"
        (review of pull request #20, item 7)."""
        proxy.write = (status, body)
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 502
        data = response.json()
        assert data["outcome"] == "failed"
        assert data["message"] == (
            "Proxy reported the deletion complete, but the event is still present"
        )
        assert proxy.sent == ["DELETE", "GET"]

    def test_a_204_to_a_delete_is_a_claim_of_success(self, client_no_mocks, proxy):
        """204 is what a delete is answered with. The event is still there, so
        the claim is contradicted: failed, as before, not unknown."""
        proxy.write = (204, b"")
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 502
        data = response.json()
        assert data["outcome"] == "failed"
        assert data["message"] == (
            "Proxy reported the deletion complete, but the event is still present"
        )

    def test_a_204_to_a_delete_with_the_event_gone_is_success(self, client_no_mocks, proxy):
        proxy.write = (204, b"")
        proxy.read = (404, {"error": "backend_error", "message": "Not Found"})
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 200
        assert response.json()["message"] == "Event deleted successfully"

    @pytest.mark.parametrize("body", UNREADABLE_BODIES)
    @pytest.mark.parametrize("status", [300, 301, 302, 303, 307, 308, 399])
    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_a_3xx_is_not_treated_as_the_2xx_case(
        self, client_no_mocks, proxy, write, status, body
    ):
        """The rule stops at 299. A redirect does not say the write was made,
        and what it is answered with is not changed by this rule (review of
        pull request #20, item 6)."""
        proxy.write = (status, body)
        response = send(client_no_mocks, *EVENT_WRITES[write])
        assert response.status_code != 504
        assert "Outcome unknown" not in (response.json()["error"] or "")
        assert len(proxy.sent) == 1

    @pytest.mark.parametrize("body", UNREADABLE_BODIES)
    @pytest.mark.parametrize("status", [400, 401, 403, 404, 409, 500, 502, 503])
    def test_an_error_status_keeps_its_meaning(self, client_no_mocks, proxy, status, body):
        proxy.write = (status, body)
        response = send(client_no_mocks, *EVENT_WRITES["create"])
        assert response.json()["success"] is False
        if status == 409:
            # The one exception, and it is about the status, not the body: a
            # 409 to a create sent under an id this server chose, when the
            # read by that id does not show the event, is answered as an
            # unknown outcome (issue #18; review of pull request #22, item 1).
            assert response.status_code == 504
            assert response.json()["error"].startswith(
                "Outcome unknown: the proxy answered 409 to this create ("
            )
            return
        assert response.status_code != 504
        assert "Outcome unknown" not in response.json()["error"]

    @pytest.mark.parametrize("body", UNREADABLE_BODIES[:4])
    @pytest.mark.parametrize("path", ["/calendars", "/calendars/primary", EVENTS_PATH, EVENT_PATH])
    def test_a_read_is_not_reported_as_unknown(self, client_no_mocks, proxy, path, body):
        """A read changed nothing; this change leaves its answer as it was."""
        proxy.read = (200, body)
        response = send(client_no_mocks, "GET", path)
        assert response.status_code == 500
        assert response.json()["success"] is False
        assert "Outcome unknown" not in response.json()["error"]

# What a loopback proxy can answer a write with that cannot be read:
# (extra headers, body).
UNREADABLE_ANSWERS = {
    # httpx raises DecodingError while reading it.
    "undecodable": ({"Content-Encoding": "gzip"}, b"this is not gzip"),
    # Read without error, and then not the JSON object a write is answered with.
    "not-json": ({}, b"OK"),
    "empty": ({}, b""),
    "json-list": ({"Content-Type": "application/json"}, b"[]"),
}


class _UnreadableAnswerHandler(BaseHTTPRequestHandler):
    """Reads the whole request, records it, and answers a write with a complete
    answer whose body cannot be read (``server.unreadable``), under the status
    ``server.write_status``. A GET is answered under ``server.read_status``,
    with the event unless ``server.unreadable_reads``."""

    protocol_version = "HTTP/1.1"

    def _take(self):
        body = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        self.server.received.append((self.command, body))
        self.close_connection = True
        readable = self.command == "GET" and not self.server.unreadable_reads
        headers, content = ({}, json.dumps(EVENT).encode()) if readable else self.server.unreadable
        self.send_response(
            self.server.read_status if self.command == "GET" else self.server.write_status
        )
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _take

    def log_message(self, *args):
        pass


@contextlib.contextmanager
def _unreadable_proxy(monkeypatch, kind: str):
    server = ThreadingHTTPServer(("127.0.0.1", 0), _UnreadableAnswerHandler)
    server.daemon_threads = True
    server.received = []
    server.unreadable = UNREADABLE_ANSWERS[kind]
    server.unreadable_reads = False
    server.write_status = 200
    server.read_status = 200
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setattr(
        calendar_server,
        "get_calendar_client",
        lambda: CalendarProxyClient(
            proxy_url=f"http://127.0.0.1:{server.server_port}", api_key="k"
        ),
    )
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


@pytest.fixture(params=UNREADABLE_ANSWERS)
def unreadable_proxy(request, monkeypatch):
    with _unreadable_proxy(monkeypatch, request.param) as server:
        yield server


@pytest.fixture
def undecodable_proxy(monkeypatch):
    with _unreadable_proxy(monkeypatch, "undecodable") as server:
        yield server


class TestRealSocketUnreadableAnswer:
    """A whole 200 came back for a write, over a real connection, and could not
    be read (issue #19)."""

    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_single_event_write(self, client_no_mocks, unreadable_proxy, write):
        method, path, body = EVENT_WRITES[write]
        response = send(client_no_mocks, method, path, body)
        assert response.status_code == 504
        data = response.json()
        assert data["success"] is False
        assert data["event"] is None
        assert data["error"].startswith("Outcome unknown: ")
        assert "before retrying" in data["error"]
        assert [command for command, _ in unreadable_proxy.received] == requests_for(write)
        assert json.loads(unreadable_proxy.received[0][1])  # the whole body arrived

    def test_delete_with_the_event_still_present(self, client_no_mocks, unreadable_proxy):
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 504
        assert response.json()["outcome"] == "unknown"
        assert [command for command, _ in unreadable_proxy.received] == ["DELETE", "GET"]

    def test_bulk_stops_at_the_item(self, client_no_mocks, unreadable_proxy):
        operations = [BULK_OPS["update"], BULK_OPS["patch"] | {"event_id": "e2"}]
        response = send(client_no_mocks, "POST", "/bulk-actions", {"operations": operations})
        assert response.status_code == 504
        assert [r["outcome"] for r in response.json()["results"]] == ["unknown", "not_attempted"]
        assert [command for command, _ in unreadable_proxy.received] == ["PUT"]

    def test_a_read_is_not_reported_as_unknown(self, client_no_mocks, unreadable_proxy):
        """A read changed nothing; this change leaves its answer as it was."""
        unreadable_proxy.unreadable_reads = True
        response = send(client_no_mocks, "GET", EVENT_PATH)
        assert response.status_code in (500, 502)
        assert response.json()["success"] is False
        assert "Outcome unknown" not in response.json()["error"]


# What each "not done" status from the proxy is answered with when its body
# can be read (calendar_server.error_status_code). 502 is not in the table: a
# readable 502 is "failed" or "unknown" by what its body says, so the status
# alone does not say which.
ERROR_STATUSES = {400: 400, 401: 502, 403: 403, 404: 404, 409: 502, 410: 404,
                  500: 502, 503: 502}


class TestRealSocketUndecodableErrorAnswer:
    """The status line arrived with a 4xx or 5xx, and the body could not be
    decoded. The status keeps its meaning (review of pull request #20, item 1),
    except a 502: the proxy sends 502 both for a request it did not send and,
    with ``backend_outcome_unknown`` in the body, for one that may have reached
    Google, so with the body lost a 502 is unknown (second review, item 1)."""

    @pytest.mark.parametrize("status", ERROR_STATUSES)
    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_single_event_write_keeps_the_meaning_of_the_status(
        self, client_no_mocks, undecodable_proxy, write, status
    ):
        undecodable_proxy.write_status = status
        method, path, body = EVENT_WRITES[write]
        response = send(client_no_mocks, method, path, body)
        # A 409 to a create says the id it was sent under is in use. The id
        # was chosen by this server and sent once, and the read that follows
        # here does not show an event under it, so the answer is the one an
        # unknown create gets (issue #18; review of pull request #22, item 1).
        id_in_use = write == "create" and status == 409
        assert response.status_code == (504 if id_in_use else ERROR_STATUSES[status])
        data = response.json()
        assert data["success"] is False
        assert ("Outcome unknown" in data["error"]) == id_in_use
        assert f"answered {status}" in data["error"]
        assert "could not be decoded" in data["error"]
        assert [command for command, _ in undecodable_proxy.received] == requests_for(
            write, read_back=status >= 500 or id_in_use
        )

    @pytest.mark.parametrize("status", [403, 404])
    def test_a_refused_delete_is_failed_and_is_not_re_read(
        self, client_no_mocks, undecodable_proxy, status
    ):
        undecodable_proxy.write_status = status
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == status
        assert response.json()["outcome"] == "failed"
        assert [command for command, _ in undecodable_proxy.received] == ["DELETE"]

    def test_a_delete_answered_500_with_the_event_still_present_is_failed(
        self, client_no_mocks, undecodable_proxy
    ):
        undecodable_proxy.write_status = 500
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 502
        assert response.json()["outcome"] == "failed"
        assert [command for command, _ in undecodable_proxy.received] == ["DELETE", "GET"]

    @pytest.mark.parametrize("write", EVENT_WRITES)
    def test_single_event_write_answered_502_is_unknown(
        self, client_no_mocks, undecodable_proxy, write
    ):
        undecodable_proxy.write_status = 502
        method, path, body = EVENT_WRITES[write]
        response = send(client_no_mocks, method, path, body)
        assert response.status_code == 504
        data = response.json()
        assert data["success"] is False
        assert data["error"].startswith("Outcome unknown: ")
        assert "could not be decoded" in data["error"]
        assert [command for command, _ in undecodable_proxy.received] == requests_for(write)

    def test_a_delete_answered_502_with_the_event_still_present_is_unknown(
        self, client_no_mocks, undecodable_proxy
    ):
        undecodable_proxy.write_status = 502
        response = send(client_no_mocks, "DELETE", EVENT_PATH)
        assert response.status_code == 504
        assert response.json()["outcome"] == "unknown"
        assert [command for command, _ in undecodable_proxy.received] == ["DELETE", "GET"]

    def test_a_bulk_run_stops_at_an_item_answered_502(self, client_no_mocks, undecodable_proxy):
        undecodable_proxy.write_status = 502
        operations = [BULK_OPS["update"], BULK_OPS["patch"] | {"event_id": "e2"}]
        response = send(client_no_mocks, "POST", "/bulk-actions", {"operations": operations})
        assert response.status_code == 504
        assert [r["outcome"] for r in response.json()["results"]] == ["unknown", "not_attempted"]
        assert [command for command, _ in undecodable_proxy.received] == ["PUT"]

    def test_a_bulk_run_goes_on_after_a_rejection(self, client_no_mocks, undecodable_proxy):
        undecodable_proxy.write_status = 403
        response = send(
            client_no_mocks, "POST", "/bulk-actions", {"operations": list(BULK_OPS.values())}
        )
        assert response.status_code == 403
        assert [r["outcome"] for r in response.json()["results"]] == ["failed"] * 3
        assert [command for command, _ in undecodable_proxy.received] == ["PUT", "PATCH", "DELETE"]

    @pytest.mark.parametrize("status", [200, 201, 302])
    def test_any_status_below_400_is_still_unknown(
        self, client_no_mocks, undecodable_proxy, status
    ):
        """A 2xx says the write was made. A 3xx says neither, and stays on the
        cautious side."""
        undecodable_proxy.write_status = status
        response = send(client_no_mocks, *EVENT_WRITES["create"])
        assert response.status_code == 504
        assert response.json()["error"].startswith("Outcome unknown: ")
        assert "could not be decoded" in response.json()["error"]

    @pytest.mark.parametrize("status", [403, 404, 502])
    def test_a_read_answered_with_an_undecodable_error_is_as_before(
        self, client_no_mocks, undecodable_proxy, status
    ):
        undecodable_proxy.unreadable_reads = True
        undecodable_proxy.read_status = status
        response = send(client_no_mocks, "GET", EVENT_PATH)
        assert response.status_code == 502
        assert response.json()["error"].startswith("Proxy error: Proxy connection failed")
        assert [command for command, _ in undecodable_proxy.received] == ["GET"]


class _HeldUndecodableBody(httpx.AsyncByteStream):
    """A body that cannot be decoded and does not arrive until two such bodies
    are being read. httpx runs the response hooks before it reads a body, so by
    then the status of both answers has been noted."""

    def __init__(self, being_read: list[int], both: asyncio.Event):
        self.being_read = being_read
        self.both = both

    async def __aiter__(self):
        self.being_read.append(1)
        if len(self.being_read) == 2:
            self.both.set()
        await self.both.wait()
        yield b"this is not gzip"


class TestTwoWritesOpenAtOnceOnOneClient:
    """The service uses one CalendarProxyClient for every request
    (get_calendar_client), so the status noted for one answer must not be read
    for another (second review of pull request #20, item 4)."""

    async def test_each_undecodable_answer_keeps_its_own_status(self, monkeypatch):
        statuses = {"POST": 200, "PATCH": 403}
        being_read: list[int] = []
        both = asyncio.Event()

        def answer(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                statuses[request.method],
                headers={"Content-Encoding": "gzip"},
                stream=_HeldUndecodableBody(being_read, both),
            )

        monkeypatch.setattr(
            httpx,
            "AsyncClient",
            functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(answer)),
        )
        client = CalendarProxyClient(proxy_url="http://proxy.invalid", api_key="k")
        created, patched = await asyncio.wait_for(
            asyncio.gather(
                client.create_event("primary", EVENT_BODY),
                client.patch_event("primary", "e1", {"summary": "Renamed"}),
                return_exceptions=True,
            ),
            timeout=10,
        )
        # Answered 200: the write may have been made.
        assert type(created) is ProxyOutcomeUnknownError
        # Answered 403: refused.
        assert type(patched) is ProxyForbiddenError
