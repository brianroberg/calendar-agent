"""calendar-agent chooses the event id before a create (issue #18).

Until now the id of a new event was Google's to choose and was known only
from the answer, so a create whose answer was lost left nothing to look up,
and a retry made a second event. The create route now sends an id of its
own choosing (or one the caller names with ``?event_id=``) and names it in
every answer.

Two proxies are in use while this is rolled out, and the route has to be
right against both: api-proxy from its pull request #41 on passes the id to
Google; an older one answers 200 and drops it without a word, and the only
sign is that the event comes back under another id.

These tests run the real route and the real proxy client. ``StandInProxy``
replaces the HTTP transport and plays api-proxy and Google together, in
either of the two behaviours. Nothing is sent anywhere else.
"""

import functools
import itertools
import json
import re

import httpx
import pytest

from calendar_agent import calendar_server
from calendar_agent.proxy_client import CalendarProxyClient

# Google's rule for an id the caller chooses (events.insert, ``id``), as
# api-proxy enforces it: base32hex characters, 5 to 1024 of them.
GOOGLE_ID_RULE = re.compile(r"[0-9a-v]{5,1024}")

EVENTS_PATH = "/calendars/primary/events"
BODY = {
    "summary": "Planning (made up)",
    "start": {"dateTime": "2031-03-04T14:00:00Z"},
    "end": {"dateTime": "2031-03-04T15:00:00Z"},
}
DETAIL_KEYS = {"success", "event", "error", "warnings"}
CREATE_KEYS = DETAIL_KEYS | {"requested_event_id", "event_id_state", "existing_event"}

# What api-proxy answers when Google refuses an insert whose id is in use
# (api-proxy README, "409"; Google's error guide, "The requested identifier
# already exists").
ID_IN_USE = {
    "error": "backend_error",
    "message": "The requested identifier already exists.",
    "details": {
        "error": {
            "errors": [
                {
                    "domain": "global",
                    "reason": "duplicate",
                    "message": "The requested identifier already exists.",
                }
            ],
            "code": 409,
            "message": "The requested identifier already exists.",
        }
    },
}
NOT_FOUND = {"error": "backend_error", "message": "Not Found"}
REJECTED = {"error": "forbidden", "message": "Request rejected by operator"}
OUTCOME_UNKNOWN = {
    "error": "backend_outcome_unknown",
    "message": (
        "No complete response from upstream calendar.example (ReadTimeout); the "
        "request may have reached it, so its outcome is unknown"
    ),
}
GOOGLE_FAILED = {
    "error": "backend_error",
    "message": "Backend Error",
    "details": {"error": {"code": 500, "message": "Backend Error"}},
}


class StandInProxy:
    """api-proxy and Google together, for the creates and reads of one calendar.

    ``passes_ids`` chooses the proxy: True is api-proxy from pull request #41
    on, which sends a create's ``id`` to Google; False is an older one, which
    drops it, so Google chooses.

    A create is carried out unless ``create_applies`` is False, and answered
    truthfully unless ``create_answer`` says otherwise: an httpx error class
    to raise, or (status, content) to send. ``read_answer`` does the same for
    reads.
    """

    def __init__(self, passes_ids: bool):
        self.passes_ids = passes_ids
        self.events: dict[str, dict] = {}
        self.requests: list[tuple[str, str, dict | None]] = []
        self.create_applies = True
        self.create_answer: tuple[int, object] | type[httpx.HTTPError] | None = None
        self.read_answer: tuple[int, object] | type[httpx.HTTPError] | None = None
        self._google_ids = (f"googlechosen{n:03d}" for n in itertools.count(1))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.requests.append((request.method, request.url.path, body))
        if request.method == "GET":
            answer = self._read(request.url.path.rsplit("/", 1)[1])
            forced = self.read_answer
        else:
            answer = self._create(body)
            forced = self.create_answer
        if forced is not None:
            answer = forced
        if isinstance(answer, type):
            raise answer("made-up transport failure")
        status, content = answer
        return httpx.Response(status, content=json.dumps(content))

    def _create(self, body: dict) -> tuple[int, object] | None:
        sent_id = body.get("id") if self.passes_ids else None
        if sent_id is not None and sent_id in self.events:
            return 409, ID_IN_USE
        if not self.create_applies:
            return None
        event_id = sent_id or next(self._google_ids)
        event = {k: v for k, v in body.items() if k != "id"}
        event |= {"id": event_id, "status": "confirmed", "kind": "calendar#event"}
        self.events[event_id] = event
        return 200, event

    def _read(self, event_id: str) -> tuple[int, object]:
        if event_id in self.events:
            return 200, self.events[event_id]
        return 404, NOT_FOUND

    def delete(self, event_id: str) -> None:
        """What Google keeps of a deleted event: readable by id, cancelled."""
        self.events[event_id] = self.events[event_id] | {"status": "cancelled"}

    @property
    def methods(self) -> list[str]:
        return [method for method, _, _ in self.requests]

    @property
    def sent_ids(self) -> list[str | None]:
        return [body.get("id") for method, _, body in self.requests if method == "POST"]


def install(monkeypatch, proxy: StandInProxy) -> StandInProxy:
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        functools.partial(httpx.AsyncClient, transport=httpx.MockTransport(proxy)),
    )
    monkeypatch.setattr(
        calendar_server,
        "get_calendar_client",
        lambda: CalendarProxyClient(proxy_url="http://proxy.invalid", api_key="k"),
    )
    return proxy


@pytest.fixture
def proxy(monkeypatch):
    """api-proxy from pull request #41 on: the id reaches Google."""
    return install(monkeypatch, StandInProxy(passes_ids=True))


@pytest.fixture
def older_proxy(monkeypatch):
    """Today's api-proxy: answers 200 and drops the id."""
    return install(monkeypatch, StandInProxy(passes_ids=False))


def create(client, **params) -> httpx.Response:
    return client.post(EVENTS_PATH, json=BODY, params=params or None)


class TestTheServerChoosesAnId:
    def test_a_create_sends_an_id_that_follows_googles_rule(self, client_no_mocks, proxy):
        create(client_no_mocks)
        (sent_id,) = proxy.sent_ids
        assert isinstance(sent_id, str)
        assert GOOGLE_ID_RULE.fullmatch(sent_id)

    def test_the_rest_of_the_body_is_sent_as_before(self, client_no_mocks, proxy):
        create(client_no_mocks)
        ((method, path, body),) = proxy.requests
        assert (method, path) == ("POST", "/calendar/v3/calendars/primary/events")
        assert {k: v for k, v in body.items() if k != "id"} == BODY

    def test_each_create_gets_its_own_id(self, client_no_mocks, proxy):
        for _ in range(20):
            create(client_no_mocks)
        assert len(set(proxy.sent_ids)) == 20

    def test_the_id_does_not_come_from_the_events_content(self, client_no_mocks, proxy):
        """Two creates of the same event get different ids: an id derived
        from the content would be refused the second time, and after the
        first event was deleted too."""
        first = create(client_no_mocks).json()
        second = create(client_no_mocks).json()
        assert first["success"] and second["success"]
        assert first["event"]["id"] != second["event"]["id"]
        assert len(proxy.events) == 2

    def test_an_id_in_the_body_is_still_dropped(self, client_no_mocks, proxy):
        """A fetched event posted back as a create carries the old event's
        id; that must go on making a new event, not ask for the same id."""
        response = client_no_mocks.post(EVENTS_PATH, json=BODY | {"id": "fetchedevent001"})
        assert response.status_code == 200
        (sent_id,) = proxy.sent_ids
        assert sent_id != "fetchedevent001"
        assert response.json()["requested_event_id"] == sent_id


class TestTheAnswerNamesTheId:
    def test_created_under_the_id(self, client_no_mocks, proxy):
        response = create(client_no_mocks)
        assert response.status_code == 200
        data = response.json()
        assert set(data) == CREATE_KEYS
        (sent_id,) = proxy.sent_ids
        assert data["success"] is True
        assert data["requested_event_id"] == sent_id
        assert data["event"]["id"] == sent_id
        assert data["event_id_state"] == "created"
        assert data["existing_event"] is None
        assert data["error"] is None
        assert data["warnings"] == []
        assert proxy.methods == ["POST"]

    @pytest.mark.parametrize(
        "answer",
        [
            pytest.param((403, REJECTED), id="rejected"),
            pytest.param((400, {"error": "proxy_error", "message": "Invalid calendarId"}), id="400"),
            pytest.param((401, {"error": "auth_error", "message": "Invalid API key"}), id="401"),
            pytest.param((404, NOT_FOUND), id="404"),
            pytest.param((422, {"error": "proxy_error", "message": "bad id"}), id="422"),
            pytest.param(httpx.ConnectError, id="could-not-connect"),
        ],
    )
    def test_a_refused_create_names_the_id_and_claims_nothing_for_it(
        self, client_no_mocks, proxy, answer
    ):
        proxy.create_applies = False
        proxy.create_answer = answer
        response = create(client_no_mocks)
        assert response.status_code in (400, 403, 404, 502)
        data = response.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is False
        assert data["event"] is None
        assert data["requested_event_id"] == proxy.sent_ids[0]
        assert data["event_id_state"] == "unconfirmed"
        assert data["existing_event"] is None
        # Nothing was created and nothing suggests otherwise, so no read follows.
        assert proxy.methods == ["POST"]

    def test_the_answer_has_no_top_level_id(self, client_no_mocks, proxy):
        """The workspace's create wrapper prints ``event id:`` from the
        answer's own ``id`` when ``event`` is null. A top-level ``id`` on a
        failed create would be printed as the id of an event."""
        proxy.create_applies = False
        proxy.create_answer = (403, REJECTED)
        data = create(client_no_mocks).json()
        assert "id" not in data
        assert "event_id" not in data


class TestAnOlderProxyThatDropsTheId:
    """Deployed against today's api-proxy, a create must work as it does now
    and must not pass the id off as the event's."""

    def test_the_create_succeeds_and_the_id_is_reported_as_not_used(
        self, client_no_mocks, older_proxy
    ):
        response = create(client_no_mocks)
        assert response.status_code == 200
        data = response.json()
        assert set(data) == CREATE_KEYS
        assert data["success"] is True
        assert data["error"] is None
        assert data["warnings"] == []
        # The event is the one Google made, under the id Google chose.
        assert data["event"]["id"] == "googlechosen001"
        assert data["event"] == older_proxy.events["googlechosen001"]
        # The id this server asked for names nothing, and the answer says so.
        assert data["requested_event_id"] == older_proxy.sent_ids[0]
        assert data["requested_event_id"] != data["event"]["id"]
        assert data["event_id_state"] == "not_used"
        assert data["existing_event"] is None
        assert older_proxy.methods == ["POST"]
        assert len(older_proxy.events) == 1

    @pytest.mark.parametrize(
        "event",
        [
            pytest.param({"status": "confirmed", "summary": "no id at all"}, id="no-id"),
            pytest.param({"id": None, "status": "confirmed"}, id="null-id"),
            pytest.param({"id": 12345, "status": "confirmed"}, id="id-not-text"),
            pytest.param({}, id="empty-object"),
        ],
    )
    def test_an_event_that_does_not_show_the_id_is_not_taken_to_have_it(
        self, client_no_mocks, proxy, event
    ):
        proxy.create_answer = (200, event)
        data = create(client_no_mocks).json()
        assert data["success"] is True
        assert data["event"] == event
        assert data["event_id_state"] == "not_used"


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("GET", f"{EVENTS_PATH}/e1", None),
        ("PUT", f"{EVENTS_PATH}/e1", BODY),
        ("PATCH", f"{EVENTS_PATH}/e1", {"summary": "Renamed"}),
        ("POST", f"{EVENTS_PATH}/e1/respond", {"response_status": "accepted"}),
    ],
)
def test_the_other_event_answers_gain_no_field(client, mock_proxy_client, method, path, body):
    response = client.request(method, path, json=body)
    assert response.status_code == 200
    assert set(response.json()) == DETAIL_KEYS


GOOD_IDS = [
    pytest.param("0a1v9", id="five-characters"),
    pytest.param("v" * 1024, id="1024-characters"),
    pytest.param("0123456789abcdefghijklmnopqrstuv", id="the-whole-alphabet"),
]
BAD_IDS = [
    pytest.param("", id="empty"),
    pytest.param("0a1v", id="four-characters"),
    pytest.param("v" * 1025, id="1025-characters"),
    pytest.param("0a1vw", id="the-letter-w"),
    pytest.param("0a1vz", id="the-letter-z"),
    pytest.param("0A1V9", id="upper-case"),
    pytest.param("0a1v9\n", id="newline-after"),
    pytest.param("\n0a1v9", id="newline-before"),
    pytest.param("0a1 v9", id="space"),
    pytest.param("0a1v9_20310304", id="underscore"),
    pytest.param("0a1-v9", id="hyphen"),
    pytest.param("０a1v9", id="full-width-digit"),
]


class TestTheCallerNamesTheId:
    """``?event_id=`` repeats a create under the id an earlier answer named."""

    @pytest.mark.parametrize("event_id", GOOD_IDS)
    def test_a_well_formed_id_is_the_one_sent(self, client_no_mocks, proxy, event_id):
        response = create(client_no_mocks, event_id=event_id)
        assert response.status_code == 200
        assert proxy.sent_ids == [event_id]
        data = response.json()
        assert data["requested_event_id"] == event_id
        assert data["event"]["id"] == event_id
        assert data["event_id_state"] == "created"

    @pytest.mark.parametrize("event_id", BAD_IDS)
    def test_a_malformed_id_is_a_422_and_nothing_is_sent(
        self, client_no_mocks, proxy, event_id
    ):
        response = create(client_no_mocks, event_id=event_id)
        assert response.status_code == 422
        data = response.json()
        assert data["success"] is False
        assert data["detail"][0]["loc"] == ["query", "event_id"]
        assert "5 to 1024" in data["error"]
        assert proxy.requests == []

    def test_against_an_older_proxy_the_callers_id_is_reported_as_not_used(
        self, client_no_mocks, older_proxy
    ):
        response = create(client_no_mocks, event_id="0a1v9")
        assert response.status_code == 200
        data = response.json()
        assert older_proxy.sent_ids == ["0a1v9"]
        assert data["requested_event_id"] == "0a1v9"
        assert data["event"]["id"] == "googlechosen001"
        assert data["event_id_state"] == "not_used"

    @pytest.mark.parametrize(
        "method,path,body",
        [
            ("PUT", f"{EVENTS_PATH}/e1", BODY),
            ("PATCH", f"{EVENTS_PATH}/e1", {"summary": "Renamed"}),
            ("DELETE", f"{EVENTS_PATH}/e1", None),
            ("POST", f"{EVENTS_PATH}/e1/respond", {"response_status": "accepted"}),
        ],
    )
    def test_no_other_write_takes_the_parameter(
        self, client, mock_proxy_client, method, path, body
    ):
        response = client.request(method, path, json=body, params={"event_id": "0a1v9"})
        assert response.status_code == 422
        assert response.json()["detail"][0]["loc"] == ["query", "event_id"]
